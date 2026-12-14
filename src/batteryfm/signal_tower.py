"""Small native battery signal encoder; no text serialization or target inputs.

Inputs are four task-approved Q/Q_nom observations on physical voltage supports.
The caller owns the observation-cutoff/lineage audit: this module cannot make an
illegally constructed curve safe merely by masking it after preprocessing.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn


class SignalTower(nn.Module):
    """Encode [batch, 4 views, 64 points] into 32 native state tokens.

    ``mask=True`` means the value and coordinate are physically available.
    ``reconstruction_mask=True`` hides an available raw value *before* any
    convolution. Its physical voltage remains known, as in masked reconstruction
    on a declared observed grid. Unobserved values and coordinates never enter
    the network. Q/Q_nom amplitude is retained; no per-curve scaling is applied.
    """

    views = 4
    points = 64
    patch_size = 8
    state_tokens = 32
    hidden_size = 128
    metadata_dim = 6

    def __init__(self):
        super().__init__()
        # Shared across views, with explicit view identity added after patching.
        # Channels: raw local Q/Q_nom, V/4.2, available mask, visible-value mask.
        self.convolutions = nn.ModuleList([
            nn.Conv1d(4, 32, kernel_size=k, padding=k // 2, bias=False)
            for k in (3, 7, 15)
        ])
        self.stem_projection = nn.Linear(96, self.hidden_size)
        self.activation = nn.GELU()
        self.view_embedding = nn.Embedding(self.views, self.hidden_size)
        self.patch_embedding = nn.Embedding(self.points // self.patch_size, self.hidden_size)
        # Physical voltage mean/span and the available/visible fractions.
        self.coordinate_projection = nn.Linear(4, self.hidden_size, bias=False)
        self.metadata_projection = nn.Linear(2 * self.metadata_dim, self.hidden_size, bias=False)
        layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_size, nhead=4, dim_feedforward=4 * self.hidden_size,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=3, norm=nn.LayerNorm(self.hidden_size),
            enable_nested_tensor=False,
        )
        self.null_token = nn.Parameter(torch.empty(1, 1, self.hidden_size))
        self.queries = nn.Parameter(torch.empty(1, self.state_tokens, self.hidden_size))
        nn.init.normal_(self.null_token, std=0.02)
        nn.init.normal_(self.queries, std=0.02)
        self.query_norm = nn.LayerNorm(self.hidden_size)
        self.memory_norm = nn.LayerNorm(self.hidden_size)
        self.resampler = nn.MultiheadAttention(
            self.hidden_size, num_heads=4, dropout=0.0, batch_first=True,
        )
        self.output_norm = nn.LayerNorm(self.hidden_size)
        self.resampler_ffn = nn.Sequential(
            nn.LayerNorm(self.hidden_size), nn.Linear(self.hidden_size, 4 * self.hidden_size),
            nn.GELU(), nn.Linear(4 * self.hidden_size, self.hidden_size),
        )
        self.reconstruction_head = nn.Linear(self.hidden_size, self.patch_size)

    def _validate(self, signals, mask, voltage, reconstruction_mask):
        if signals.ndim != 3 or signals.shape[1:] != (self.views, self.points):
            raise ValueError("signals must have shape [B,4,64]")
        if mask.shape != signals.shape or mask.dtype != torch.bool:
            raise ValueError("mask must be bool with the same [B,4,64] shape")
        if voltage.shape != signals.shape:
            raise ValueError("voltage must have the same [B,4,64] shape")
        if not signals.is_floating_point() or not voltage.is_floating_point():
            raise TypeError("signals and voltage must be floating point tensors")
        if not (signals.device == mask.device == voltage.device == self.queries.device):
            raise ValueError("inputs and tower must be on the same device")
        if not torch.isfinite(signals[mask]).all() or not torch.isfinite(voltage[mask]).all():
            raise ValueError("physically available signal values and voltage must be finite")
        if reconstruction_mask is None:
            reconstruction_mask = torch.zeros_like(mask)
        if reconstruction_mask.shape != mask.shape or reconstruction_mask.dtype != torch.bool:
            raise ValueError("reconstruction_mask must be bool [B,4,64]")
        if reconstruction_mask.device != mask.device or (reconstruction_mask & ~mask).any():
            raise ValueError("only physically available points can be reconstruction targets")
        return reconstruction_mask

    def forward(
        self, signals: Tensor, mask: Tensor, voltage: Tensor,
        metadata: Tensor | None = None, reconstruction_mask: Tensor | None = None,
    ) -> dict:
        hidden = self._validate(signals, mask, voltage, reconstruction_mask)
        visible = mask & ~hidden
        dtype = self.queries.dtype
        # Hide raw values BEFORE convolution; nan/inf in unavailable entries are
        # discarded with where rather than multiplied by zero.
        values = torch.where(visible, signals, torch.zeros_like(signals)).to(dtype)
        coordinates = torch.where(mask, voltage, torch.zeros_like(voltage)).to(dtype) / 4.2
        batch = signals.shape[0]
        available = mask.to(dtype)
        visible_float = visible.to(dtype)
        features = torch.stack((values, coordinates, available, visible_float), dim=2)
        features = features.reshape(batch * self.views, 4, self.points)
        local = torch.cat([self.activation(conv(features)) for conv in self.convolutions], dim=1)
        # Four views, eight non-overlapping 8-point patches per view.
        local = local.reshape(batch, self.views, 96, 8, self.patch_size).mean(-1)
        local = local.permute(0, 1, 3, 2).reshape(batch, self.state_tokens, 96)
        patches = self.stem_projection(local)

        available_patch = mask.reshape(batch, self.views, 8, self.patch_size)
        coord_patch = coordinates.reshape(batch, self.views, 8, self.patch_size)
        visible_patch = visible_float.reshape(batch, self.views, 8, self.patch_size)
        n_available = available_patch.sum(-1)
        voltage_mean = coord_patch.sum(-1) / n_available.clamp_min(1)
        voltage_max = coord_patch.masked_fill(~available_patch, -torch.inf).amax(-1)
        voltage_min = coord_patch.masked_fill(~available_patch, torch.inf).amin(-1)
        voltage_span = torch.where(n_available > 0, voltage_max - voltage_min,
                                   torch.zeros_like(voltage_mean))
        physical = torch.stack((voltage_mean, voltage_span,
                                n_available.to(dtype) / self.patch_size,
                                visible_patch.mean(-1)), dim=-1)
        physical = physical.reshape(batch, self.state_tokens, 4)
        view_ids = torch.arange(self.views, device=signals.device).repeat_interleave(8)
        patch_ids = torch.arange(8, device=signals.device).repeat(self.views)
        positions = (self.view_embedding(view_ids) + self.patch_embedding(patch_ids))[None]
        positions = positions + self.coordinate_projection(physical)

        if metadata is None:
            metadata = torch.zeros(batch, self.metadata_dim, device=signals.device, dtype=dtype)
            metadata_available = torch.zeros_like(metadata, dtype=torch.bool)
        else:
            if metadata.shape != (batch, self.metadata_dim) or metadata.device != signals.device:
                raise ValueError("metadata must have shape [B,6] on the input device")
            metadata_available = torch.isfinite(metadata)
            metadata = torch.where(metadata_available, metadata, torch.zeros_like(metadata)).to(dtype)
        context = self.metadata_projection(
            torch.cat((metadata, metadata_available.to(dtype)), dim=-1)
        )[:, None]
        tokens = patches + positions + context
        patch_padding = (n_available == 0).reshape(batch, self.state_tokens)
        # An always-valid learned null token prevents an entirely masked key set
        # in the encoder and the query resampler for all-missing observations.
        memory = torch.cat((tokens, self.null_token.expand(batch, -1, -1) + context), dim=1)
        memory_padding = torch.cat((patch_padding, torch.zeros(batch, 1, device=mask.device,
                                                              dtype=torch.bool)), dim=1)
        memory = self.encoder(memory, src_key_padding_mask=memory_padding)
        query = self.queries.expand(batch, -1, -1) + positions + context
        attended, _ = self.resampler(
            self.query_norm(query), self.memory_norm(memory), self.memory_norm(memory),
            key_padding_mask=memory_padding, need_weights=False,
        )
        states = query + attended
        states = self.output_norm(states + self.resampler_ffn(states))
        reconstruction = self.reconstruction_head(states).reshape(batch, self.views, self.points)
        return {"states": states, "pooled": states.mean(dim=1),
                "reconstruction": reconstruction,
                "masks": {"observed": mask, "visible": visible, "reconstruction": hidden,
                          "patch_padding": patch_padding, "memory_padding": memory_padding,
                          "metadata_available": metadata_available,
                          "all_missing": ~mask.flatten(1).any(dim=1)}}


def masked_reconstruction_loss(output: dict, target: Tensor) -> Tensor:
    """MSE only at deliberately hidden, physically observed values.

    Empty target sets give a differentiable zero, not NaN. The unmodified raw
    target is used only here and must never be forwarded as encoder side input.
    """
    prediction = output["reconstruction"]
    selected = output["masks"]["reconstruction"]
    if target.shape != prediction.shape:
        raise ValueError("reconstruction target shape mismatch")
    if not torch.isfinite(target[selected]).all():
        raise ValueError("reconstruction targets must be finite")
    safe_target = torch.where(selected, target, torch.zeros_like(target)).to(prediction.dtype)
    squared = (prediction - safe_target).square().masked_fill(~selected, 0.0)
    return squared.sum() / selected.sum().clamp_min(1)
