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

This initial snapshot contains the four model modules and their minimal support functions. The remaining directories reserve the project structure. Datasets, example records, training pipelines, trained weights and evaluation artifacts are excluded.

## Installation

Use Python 3.10 or later.

```bash
python -m pip install -e .
```

The `tree` extra adds LightGBM and scikit-learn. The `native` extra adds Transformers for integration with a separately supplied causal language model.

```bash
python -m pip install -e ".[tree,native]"
```
