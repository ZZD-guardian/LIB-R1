"""Multi-scale Q(V) tower with measured-I/time conditioning and a charge ODE head.

The integral head enforces passed-charge accounting, not an identified SPM/P2D.
Its edge targets are integrated on the original raw grid before resampling. A
counter channel never enters this model, nor does an integral target bypass a
masked reconstruction. All targets are accessed exclusively in the loss.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from .signal_tower import SignalTower


class PhysicalSignalTower(SignalTower):
    def __init__(self, physics_mode="integral", multiscale=True):
        super().__init__()
        if physics_mode not in {"none", "condition", "integral", "smooth"}:
            raise ValueError("unknown physics mode")
        self.physics_mode = physics_mode
        self.multiscale = bool(multiscale)
        if not multiscale:
            self.convolutions = nn.ModuleList([
                nn.Conv1d(4, 32, 7, padding=3, bias=False) for _ in range(3)])
        self.physical_embedding = nn.Sequential(nn.Linear(6, 128), nn.GELU(),
                                               nn.Linear(128, 128, bias=False))
        self.fusion = nn.TransformerEncoderLayer(
            128, 4, 512, dropout=0., activation="gelu", batch_first=True, norm_first=True)
        self.charge_state_head = nn.Sequential(nn.Linear(131, 128), nn.GELU(), nn.Linear(128, 1))

    def config_dict(self):
        return {"physics_mode": self.physics_mode, "multiscale": self.multiscale}

    def _physical_features(self, physics, batch, device, dtype):
        if not physics or self.physics_mode == "none":
            zeros = torch.zeros(batch, 2, 64, device=device, dtype=dtype)
            return zeros[..., None].expand(-1, -1, -1, 6), zeros.bool(), zeros, zeros[..., :-1].bool()
        t, current = physics["time_s"], physics["current_a"]
        tm, cm = physics["time_mask"].bool(), physics["current_mask"].bool()
        if t.shape != (batch, 2, 64) or current.shape != t.shape or tm.shape != t.shape or cm.shape != t.shape:
            raise ValueError("physical I/time support must be [B,2,64]")
        if not torch.isfinite(t[tm]).all() or not torch.isfinite(current[cm]).all():
            raise ValueError("observed physical inputs must be finite")
        qnom = physics["qnom_ah"].double()[:, None, None]
        if qnom.shape != (batch, 1, 1) or not torch.isfinite(qnom).all() or (qnom <= 0).any():
            raise ValueError("one positive static nominal Ah per query is required")
        t = torch.where(tm, t, torch.zeros_like(t)).double()
        current = torch.where(cm, current, torch.zeros_like(current)).double() / qnom
        # Raw packs explicitly provide connected support. Segment boundaries
        # and time masks still guard against accidental malformed edge masks.
        segment = physics["segment_id"]
        delta = t[..., 1:] - t[..., :-1]
        time_edge = (tm[..., :-1] & tm[..., 1:] & (segment[..., :-1] == segment[..., 1:])
                     & (segment[..., :-1] >= 0) & (delta > 0))
        # Time-only sources retain their actual elapsed coordinate. The loss
        # additionally requires measured-current/raw-integral eligibility.
        edge = time_edge & physics["edge_mask"].bool()
        leading = torch.zeros_like(t[..., :1])
        dt = torch.cat((leading, torch.where(time_edge, delta, torch.zeros_like(delta))), -1)
        # A physical window's time is local. Missing fragments get their own
        # zero, rather than implicitly spanning a removed section.
        previous_edge = torch.cat((torch.zeros_like(tm[..., :1]), time_edge), -1)
        start = tm & ~previous_edge
        ids = torch.arange(64, device=device)[None, None].expand(batch, 2, -1)
        start_ids = torch.where(start, ids, torch.zeros_like(ids)).cummax(-1).values
        elapsed = torch.where(tm, t - t.gather(-1, start_ids), torch.zeros_like(t))
        features = torch.stack((current, elapsed / 3600., dt / 3600.,
                                cm.double(), tm.double(), previous_edge.double()), -1).to(dtype)
        valid = tm | cm
        features = torch.where(valid[..., None], features, torch.zeros_like(features))
        return features, valid, elapsed.to(dtype), edge

    def forward(self, signals, mask, voltage, metadata=None, reconstruction_mask=None,
                physics=None):
        output = super().forward(signals, mask, voltage, metadata, reconstruction_mask)
        states = output["states"]
        batch, _, width = states.shape
        features, valid, elapsed, edges = self._physical_features(
            physics, batch, states.device, states.dtype)
        embedding = self.physical_embedding(features)
        embedding = torch.where(valid[..., None], embedding, torch.zeros_like(embedding))
        per_patch = embedding.reshape(batch, 2, 8, 8, width).sum(3)
        count = valid.reshape(batch, 2, 8, 8).sum(3).clamp_min(1)[..., None]
        per_patch = (per_patch / count).reshape(batch, 16, width)
        context = torch.cat((per_patch, torch.zeros_like(per_patch)), 1)
        # Computing the same fusion in every mode provides a fair architecture
        # baseline; absent I/time is a masked zero, not fabricated dynamics.
        states = self.fusion(states + context)
        view_context = states[:, :16].reshape(batch, 2, 8, width).mean(2)
        view_context = view_context[:, :, None].expand(-1, -1, 64, -1)
        known_voltage = torch.where(mask[:, :2], voltage[:, :2], torch.zeros_like(voltage[:, :2]))
        coordinates = torch.stack((elapsed / 3600., known_voltage.to(states.dtype) / 4.2,
                                    features[..., 0]), -1)
        density = F.softplus(self.charge_state_head(torch.cat((view_context, coordinates), -1))[..., 0])
        # A neural solution q_theta(t) with an exact local IC q(t0)=0.
        charge_norm = (elapsed / 3600.) * density
        charge_valid=(physics['time_mask'].bool() & physics['current_mask'].bool()
                      if physics and self.physics_mode!='none' else torch.zeros_like(valid))
        charge_norm = torch.where(charge_valid, charge_norm, torch.zeros_like(charge_norm))
        output.update(states=states, pooled=states.mean(1),
                      reconstruction=self.reconstruction_head(states).reshape(batch, 4, 64),
                      charge_state_norm=charge_norm, charge_state_valid=charge_valid, physical_valid=valid,
                      physical_edges=edges)
        return output


def charge_ode_losses(output, physics, *, edge_scale=.005, endpoint_scale=.1,
                      anchor_weights=None):
    """Weak dq/dt=I/(3600 Qnom), on original-grid integral targets only.

    The known raw-current integral is a training constraint. This is not
    independent verification, capacity truth or unique mechanism identification.
    """
    pred = output["charge_state_norm"].float()
    zero = pred.sum() * 0.
    if not physics:
        return {"integral": zero, "edge": zero, "endpoint": zero,
                "smooth": zero, "valid_edges": zero.detach()}
    target = physics["edge_charge_ah"].float() / physics["qnom_ah"].float()[:, None, None]
    valid = output["physical_edges"].bool() & physics["edge_mask"].bool()
    delta = pred[..., 1:] - pred[..., :-1]
    edge_residual = torch.where(valid, delta - target, torch.zeros_like(delta))
    edge_loss = (edge_residual / edge_scale).square().sum() / valid.sum().clamp_min(1)
    # Telescope independently within each connected fragment. Squaring before
    # pooling prevents opposite residuals in separate fragments cancelling.
    fragment_ids=torch.cat((torch.zeros_like(valid[...,:1],dtype=torch.long),
                            (~valid).long()),-1).cumsum(-1)[...,:-1]
    endpoint=torch.zeros_like(pred).scatter_add(-1,fragment_ids,edge_residual)
    fragment_counts=torch.zeros_like(pred).scatter_add(-1,fragment_ids,valid.float())
    fragments=fragment_counts>0
    endpoint_loss=(endpoint/endpoint_scale).square().sum()/fragments.sum().clamp_min(1)
    consecutive = valid[..., 1:] & valid[..., :-1]
    curvature = delta[..., 1:] - delta[..., :-1]
    smooth = (curvature.masked_fill(~consecutive, 0.) / edge_scale).square().sum() / consecutive.sum().clamp_min(1)
    if anchor_weights is not None:
        weights=anchor_weights.float()
        if weights.shape != (pred.shape[0],) or (weights < 0).any():
            raise ValueError('one nonnegative training weight per anchor is required')
        def mean_per_anchor(values, selected):
            count=selected.flatten(1).sum(1)
            value=values.flatten(1).sum(1)/count.clamp_min(1)
            effective=weights*(count>0)
            return (value*effective).sum()/effective.sum().clamp_min(1.)
        edge_loss=mean_per_anchor((edge_residual/edge_scale).square(),valid)
        endpoint_loss=mean_per_anchor((endpoint/endpoint_scale).square(),fragments)
        smooth=mean_per_anchor((curvature.masked_fill(~consecutive,0.)/edge_scale).square(),consecutive)
    return {"integral": edge_loss + endpoint_loss, "edge": edge_loss,
            "endpoint": endpoint_loss, "smooth": smooth, "valid_edges": valid.sum().detach()}
