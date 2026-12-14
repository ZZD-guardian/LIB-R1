"""Native signal-prefix wrapper around a real HF decoder-only causal LM.

No text-only TRL/vLLM compatibility is implied. Generation delegates to HF with
both dummy prefix IDs and the real prefix embeddings, then removes dummy IDs
from returned text sequences. Embeddings are supplied only during prefill by
the causal LM's standard prepare_inputs_for_generation/cache implementation.
"""
from __future__ import annotations

import math
import inspect
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .signal_tower import SignalTower


@dataclass
class NativeInputs:
    inputs_embeds: Tensor
    attention_mask: Tensor
    position_ids: Tensor
    labels: Tensor | None
    signal_output: dict | None
    prefix_length: int = 32


@dataclass
class NativeGenerationOutput:
    sequences: Tensor  # Original text prompt IDs followed by generated IDs.
    completion_ids: Tensor
    raw_sequences: Tensor  # Includes dummy prefix IDs for explicit cache audit.
    prefix_length: int
    prompt_width: int
    hf_output: Any


@contextmanager
def _temporary_eval(module):
    previous = [(child, child.training) for child in module.modules()]
    module.eval()
    try:
        yield
    finally:
        for child, training in previous:
            child.training = training


class NativeBatteryLM(nn.Module):
    """32 state tokens projected into the HF model's actual embedding width."""

    prefix_length = 32

    def __init__(self, language_model: nn.Module, signal_tower: SignalTower | None = None,
                 initial_prefix_rms: float = 0.02, completion_only_logits: bool = False):
        super().__init__()
        if initial_prefix_rms <= 0:
            raise ValueError("initial_prefix_rms must be positive")
        if getattr(language_model.config, "is_encoder_decoder", False):
            raise ValueError("NativeBatteryLM requires a decoder-only causal LM")
        self.language_model = language_model
        if type(completion_only_logits) is not bool:
            raise ValueError("completion_only_logits must be an explicit boolean")
        self.completion_only_logits = completion_only_logits
        if completion_only_logits:
            self.assert_selected_logits_support()
        self.signal_tower = signal_tower if signal_tower is not None else SignalTower()
        embedding = language_model.get_input_embeddings()
        self.embedding_size = embedding.weight.shape[1]
        self.projection = nn.Linear(self.signal_tower.hidden_size, self.embedding_size, bias=False)
        self.log_prefix_rms = nn.Parameter(torch.tensor(math.log(initial_prefix_rms)))

    def assert_selected_logits_support(self):
        """Require the real reviewed Qwen2 interface through optional PEFT."""
        from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
        base = self.language_model.get_base_model() if hasattr(self.language_model, "get_base_model") else self.language_model
        if (not isinstance(base, Qwen2ForCausalLM) or base.config.model_type != "qwen2"
                or "logits_to_keep" not in inspect.signature(base.forward).parameters):
            raise ValueError("completion-only logits require real Qwen2/PEFT with explicit logits_to_keep support")

    def assert_deterministic_policy_training(self):
        """Reviewed zero-dropout train mode permits non-reentrant checkpointing.

        Other causal architectures or training-state random/running-stat modules
        require an independent review before using this scoring path.
        """
        from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM
        from .physical_tower import PhysicalSignalTower
        self.assert_selected_logits_support()
        base = self.language_model.get_base_model() if hasattr(self.language_model, "get_base_model") else self.language_model
        if type(base) is not Qwen2ForCausalLM or type(self.signal_tower) not in (SignalTower, PhysicalSignalTower):
            raise ValueError("gradient-enabled train-mode LP requires the reviewed Qwen2 and signal-tower architecture")
        if not base.training or any(not layer.training for layer in base.model.layers):
            raise ValueError("mixed decoder train/eval flags cannot certify checkpointed policy scoring")
        for config in getattr(self.language_model, "peft_config", {}).values():
            kind = getattr(getattr(config, "peft_type", None), "value", getattr(config, "peft_type", None))
            if kind != "LORA" or getattr(config, "is_prompt_learning", False) or getattr(config, "use_dora", False):
                raise ValueError("train-mode LP supports only the reviewed ordinary LoRA adapters")
            if getattr(config, "lora_dropout", 0.) != 0:
                raise ValueError("nonzero declared LoRA dropout in deterministic policy LP")
        for name, module in self.named_modules():
            if isinstance(module, nn.modules.dropout._DropoutNd) and module.p != 0:
                raise ValueError(f"nonzero dropout in deterministic policy LP: {name}")
            if isinstance(module, (nn.MultiheadAttention, nn.RNNBase)) and module.dropout != 0:
                raise ValueError(f"nonzero attention/recurrent dropout in deterministic policy LP: {name}")
            if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.RReLU)):
                raise ValueError(f"unreviewed training-state stochastic/running-stat module: {name}")
            if getattr(module, "attention_dropout", 0.) != 0:
                raise ValueError(f"nonzero functional attention dropout in deterministic policy LP: {name}")
        if getattr(base.config, "attention_dropout", 0.) != 0:
            raise ValueError("nonzero Qwen attention-dropout config in deterministic policy LP")

    def encode_signal(self, signals=None, signal_mask=None, voltage=None, metadata=None,
                      signal_states=None, physics=None):
        if signal_states is not None:
            if any(value is not None for value in (signals, signal_mask, voltage, metadata, physics)):
                raise ValueError("supply either raw signal inputs or explicit cached signal_states")
            states, output = signal_states, None
        else:
            if any(value is None for value in (signals, signal_mask, voltage)):
                raise ValueError("signals, signal_mask and voltage are required")
            if physics is None:
                output = self.signal_tower(signals, signal_mask, voltage, metadata)
            else:
                output = self.signal_tower(signals, signal_mask, voltage, metadata, physics=physics)
            states = output["states"]
        if states.ndim != 3 or states.shape[1:] != (self.prefix_length, self.signal_tower.hidden_size):
            raise ValueError("signal states must have shape [B,32,128]")
        projected = self.projection(states)
        # Preserve direction while controlling prefix magnitude relative to
        # typical word embeddings. Compute the norm in float32 for bf16 safety.
        normalised = projected * torch.rsqrt(projected.float().square().mean(-1, keepdim=True) + 1e-8).to(projected.dtype)
        prefix = normalised * self.log_prefix_rms.exp().to(projected.dtype)
        return prefix, output

    def prepare_multimodal_inputs(
        self, input_ids: Tensor, *, signals=None, signal_mask=None, voltage=None,
        metadata=None, signal_states=None, attention_mask=None, labels=None,
        completion_mask=None, prompt_lengths=None, physics=None,
    ) -> NativeInputs:
        if input_ids.ndim != 2 or input_ids.dtype != torch.long or input_ids.shape[1] < 1:
            raise ValueError("input_ids must be nonempty long [B,L]")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if attention_mask.shape != input_ids.shape or not ((attention_mask == 0) | (attention_mask == 1)).all():
            raise ValueError("attention_mask must be binary [B,L]")
        prefix, signal_output = self.encode_signal(signals, signal_mask, voltage, metadata, signal_states, physics)
        if prefix.shape[0] != input_ids.shape[0]:
            raise ValueError("signal and text batch sizes differ")
        text = self.language_model.get_input_embeddings()(input_ids)
        prefix = prefix.to(device=text.device, dtype=text.dtype)
        embeds = torch.cat((prefix, text), dim=1)
        full_attention = torch.cat((torch.ones(input_ids.shape[0], self.prefix_length,
                                              dtype=attention_mask.dtype, device=input_ids.device),
                                    attention_mask), dim=1)
        position_ids = full_attention.long().cumsum(-1) - 1
        position_ids = position_ids.masked_fill(full_attention == 0, 0)
        full_labels = None
        if labels is not None:
            if labels.shape != input_ids.shape or labels.dtype != torch.long:
                raise ValueError("labels must be long and aligned with unshifted text input_ids")
            if completion_mask is not None and prompt_lengths is not None:
                raise ValueError("choose completion_mask or prompt_lengths, not both")
            if completion_mask is None:
                if prompt_lengths is None:
                    raise ValueError("labelled forward requires explicit completion_mask or prompt_lengths")
                lengths = torch.as_tensor(prompt_lengths, device=input_ids.device)
                if lengths.dtype not in (torch.int32, torch.int64) or lengths.shape != (input_ids.shape[0],) or (lengths < 0).any() or (lengths > attention_mask.sum(-1)).any():
                    raise ValueError("prompt_lengths must count valid prompt tokens per row")
                rank = attention_mask.long().cumsum(-1) - 1
                completion_mask = rank >= lengths[:, None]
            if completion_mask.shape != input_ids.shape or completion_mask.dtype != torch.bool:
                raise ValueError("completion_mask must be bool [B,L]")
            text_labels = labels.clone().masked_fill(~(completion_mask & attention_mask.bool()), -100)
            selected = text_labels != -100
            if not selected.any():
                raise ValueError("labelled forward needs at least one scored completion token")
            if not torch.equal(text_labels[selected], input_ids[selected]):
                raise ValueError("causal-LM completion labels must match their unshifted input IDs")
            prefix_labels = torch.full((input_ids.shape[0], self.prefix_length), -100,
                                       device=input_ids.device, dtype=torch.long)
            full_labels = torch.cat((prefix_labels, text_labels), dim=1)
        return NativeInputs(embeds, full_attention, position_ids, full_labels, signal_output,
                            self.prefix_length)

    def forward(self, input_ids, *, signals=None, signal_mask=None, voltage=None,
                metadata=None, signal_states=None, attention_mask=None, labels=None,
                completion_mask=None, prompt_lengths=None, physics=None, **kwargs):
        if any(key in kwargs for key in ("inputs_embeds", "position_ids", "past_key_values")):
            raise ValueError("native forward owns full prefix embeddings/positions; use generate for cached decoding")
        prepared = self.prepare_multimodal_inputs(
            input_ids, signals=signals, signal_mask=signal_mask, voltage=voltage,
            metadata=metadata, signal_states=signal_states, attention_mask=attention_mask,
            labels=labels, completion_mask=completion_mask, prompt_lengths=prompt_lengths, physics=physics,
        )
        return self.language_model(inputs_embeds=prepared.inputs_embeds,
                                   attention_mask=prepared.attention_mask,
                                   position_ids=prepared.position_ids, labels=prepared.labels,
                                   **kwargs)

    @torch.no_grad()
    def generate(self, input_ids, *, signals=None, signal_mask=None, voltage=None,
                 metadata=None, signal_states=None, attention_mask=None,
                 return_dict_in_generate=False, physics=None, **generation_kwargs):
        if "max_new_tokens" not in generation_kwargs or generation_kwargs["max_new_tokens"] < 1:
            raise ValueError("specify positive max_new_tokens; dummy prefix must not alter the text budget")
        if any(key in generation_kwargs for key in ("max_length", "inputs_embeds", "position_ids", "past_key_values")):
            raise ValueError("native generation owns prefix/cache positions and uses max_new_tokens")
        if generation_kwargs.get("temperature", 1.0) != 1.0:
            raise ValueError("reviewed native sampling uses temperature=1.0")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        if not attention_mask[:, -1].bool().all() or (attention_mask[:, 1:] < attention_mask[:, :-1]).any():
            raise ValueError("generation requires unpadded or left-padded text prompts")
        sample = generation_kwargs.get("do_sample", False)
        if sample:
            generation_kwargs.setdefault("temperature", 1.0)
            generation_kwargs.setdefault("top_p", 1.0)
            generation_kwargs.setdefault("top_k", 0)
            generation_kwargs.setdefault("repetition_penalty", 1.0)
        else:
            generation_kwargs.pop("temperature", None)
        generation_kwargs["use_cache"] = True
        with _temporary_eval(self):
            prepared = self.prepare_multimodal_inputs(
                input_ids, signals=signals, signal_mask=signal_mask, voltage=voltage,
                metadata=metadata, signal_states=signal_states, attention_mask=attention_mask, physics=physics,
            )
            pad_id = getattr(self.language_model.config, "pad_token_id", None)
            dummy_id = 0 if pad_id is None else pad_id
            dummy = torch.full((input_ids.shape[0], self.prefix_length), dummy_id,
                               dtype=torch.long, device=input_ids.device)
            tracked_ids = torch.cat((dummy, input_ids), dim=1)
            raw = self.language_model.generate(
                input_ids=tracked_ids, inputs_embeds=prepared.inputs_embeds,
                attention_mask=prepared.attention_mask,
                return_dict_in_generate=return_dict_in_generate, **generation_kwargs,
            )
        sequences = raw.sequences if return_dict_in_generate else raw
        clean = sequences[:, self.prefix_length:]
        if not return_dict_in_generate:
            return clean
        return NativeGenerationOutput(
            sequences=clean, completion_ids=clean[:, input_ids.shape[1]:],
            raw_sequences=sequences, prefix_length=self.prefix_length,
            prompt_width=input_ids.shape[1], hf_output=raw,
        )

    def completion_log_probs(
        self, prompt_input_ids, completion_ids, *, signals=None, signal_mask=None,
        voltage=None, metadata=None, signal_states=None, prompt_attention_mask=None,
        completion_attention_mask=None, physics=None,
    ) -> dict:
        """Teacher-forced, differentiable completion log probabilities at T=1.

        Only completion-token log probabilities are returned/scored; no prefix
        or prompt token is a policy target. Grad-enabled policy training keeps
        reviewed zero-dropout train mode, allowing non-reentrant checkpointing.
        No-grad/reference scoring uses eval and restores prior module flags.
        """
        if prompt_input_ids.ndim != 2 or completion_ids.ndim != 2 or prompt_input_ids.shape[0] != completion_ids.shape[0]:
            raise ValueError("prompt and completion must be batch-aligned [B,L] IDs")
        if prompt_input_ids.shape[1] < 1 or completion_ids.shape[1] < 1:
            raise ValueError("prompt and completion must each have at least one token")
        if prompt_attention_mask is None:
            prompt_attention_mask = torch.ones_like(prompt_input_ids)
        if completion_attention_mask is None:
            completion_attention_mask = torch.ones_like(completion_ids)
        if prompt_attention_mask.shape != prompt_input_ids.shape or completion_attention_mask.shape != completion_ids.shape:
            raise ValueError("prompt/completion attention masks must match their IDs")
        if not ((prompt_attention_mask == 0) | (prompt_attention_mask == 1)).all() or not ((completion_attention_mask == 0) | (completion_attention_mask == 1)).all():
            raise ValueError("prompt/completion attention masks must be binary")
        if not prompt_attention_mask[:, -1].bool().all() or (prompt_attention_mask[:, 1:] < prompt_attention_mask[:, :-1]).any():
            raise ValueError("completion scoring requires unpadded or left-padded prompts")
        if (completion_attention_mask[:, 1:] > completion_attention_mask[:, :-1]).any():
            raise ValueError("completion scoring accepts only right-padded completions")
        ids = torch.cat((prompt_input_ids, completion_ids), dim=1)
        attention = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
        first = self.prefix_length + prompt_input_ids.shape[1] - 1
        selected_kwargs = {}
        if self.completion_only_logits:
            self.assert_selected_logits_support()
            selected_kwargs["logits_to_keep"] = torch.arange(first, first + completion_ids.shape[1], device=ids.device)
        policy_training = torch.is_grad_enabled() and self.training
        if policy_training:
            self.assert_deterministic_policy_training()
        scoring_mode = nullcontext() if policy_training else _temporary_eval(self)
        with scoring_mode:
            output = self.forward(
                ids, signals=signals, signal_mask=signal_mask, voltage=voltage,
                metadata=metadata, signal_states=signal_states,
                attention_mask=attention, use_cache=False, physics=physics, **selected_kwargs,
            )
        if self.completion_only_logits:
            if output.logits.shape[:2] != completion_ids.shape:
                raise ValueError("Qwen/PEFT did not return the requested completion predictor positions")
            predictive_logits = output.logits.float()
        else:
            predictive_logits = output.logits[:, first:first + completion_ids.shape[1]].float()
        log_probs = F.log_softmax(predictive_logits, dim=-1).gather(-1, completion_ids[..., None]).squeeze(-1)
        selected = completion_attention_mask.bool()
        log_probs = log_probs.masked_fill(~selected, 0.0)
        return {"token_log_probs": log_probs, "completion_mask": selected,
                "sequence_log_probs": log_probs.sum(-1), "token_count": selected.sum(-1)}
