# LIB-R1: A Physics-Constrained Dual-Path Signal-to-LLM Reasoning Framework for Partial-Charging Lithium-Ion Battery SOH Estimation and Calibrated Charge Grounding

LIB-R1 estimates the state of health (SOH) of lithium-ion cells from incomplete charging records. It uses the same voltage grid for the current charge and an earlier reference. Availability masks distinguish missing samples from measured zeros.

## Model

| Component | Operation |
| --- | --- |
| [Signal encoder](src/batteryfm/signal_tower.py) | Encodes four 64-point charge windows as 32 tokens of width 128 using multiscale convolutions, masked attention and learned queries. |
| [Physical constraint](src/batteryfm/physical_tower.py) | Fuses current and elapsed time with the signal tokens. The loss compares predicted charge increments with measured current integrals over valid edges and connected fragments. |
| [Language path](src/batteryfm/native_lm.py) | Projects the 32 signal tokens to the decoder width and prepends them to the text embeddings. The language model reads the continuous prefix through causal attention. |
| [Numerical path](src/batteryfm/readout.py) | Combines 1,548 observation features, 128 pooled encoder features and 342 matched-voltage changes for a LightGBM regressor. |

The numerical path uses a frozen encoder. A separate copy is adapted for language decoding. The two paths can be evaluated independently.

## Scope

This release contains the four core modules and their supporting functions. The other directories are empty placeholders. The datasets, data loaders, training and evaluation scripts, and experiment outputs remain outside this repository.

**Model weights.** The authors will provide the trained LIB-R1 weights upon request from the editors or reviewers. The pretrained language backbone is [DeepSeek-R1-Distill-Qwen-1.5B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B). Neither set of weights is bundled here.

## Installation

The core modules require Python 3.10 or later, `numpy>=1.24,<3` and `torch>=2.5,<3`. See [pyproject.toml](pyproject.toml) for the optional dependencies.

```bash
python -m pip install -e .
```

The `tree` extra adds LightGBM, pandas and scikit-learn. The `native` extra adds Transformers and PEFT for the language branch.

```bash
python -m pip install -e ".[tree,native]"
```

## Inspect the model

The following CPU example uses synthetic inputs and a randomly initialized encoder. It checks that changing values inside a masked gap leaves the signal tokens unchanged. It does not measure SOH accuracy.

```python
import torch
from batteryfm.physical_tower import PhysicalSignalTower

tower = PhysicalSignalTower().eval()
voltage = torch.linspace(3.8, 4.05, 64).expand(1, 4, 64)
charge = torch.linspace(0, 0.3, 64).expand_as(voltage).clone()
mask = torch.ones_like(charge, dtype=torch.bool)
mask[:, 0, 24:32] = False

with torch.inference_mode():
    tokens = tower(charge, mask, voltage)["states"]
    charge[~mask] = float("nan")
    masked = tower(charge, mask, voltage)["states"]
    assert tokens.shape == (1, 32, 128)
    torch.testing.assert_close(tokens, masked)
```

For the physical loss, see [`charge_ode_losses`](src/batteryfm/physical_tower.py). The numerical branch uses [`fused_features`](src/batteryfm/readout.py) to assemble 2,018 features per query. The language branch uses [`NativeBatteryLM.prepare_multimodal_inputs`](src/batteryfm/native_lm.py) to prepend 32 signal tokens to the text sequence.
