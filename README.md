# Toy SAE Demo — Mechanistic Interpretability
### CPSC 7760 Journal Club | Marcelo Green

Minimal from-scratch implementation of a Sparse Autoencoder (SAE) as described in:
- Templeton et al., "Scaling Monosemanticity" (Anthropic, 2024)
- Bricken et al., "Towards Monosemanticity" (Anthropic, 2023)
- Elhage et al., "Toy Models of Superposition" (Anthropic, 2022)

## Setup

```bash
pip install torch matplotlib numpy
```

## Run

```bash
python superposition.py   # Train toy model with superposition
python train.py            # Train SAE, generate sae_demo_results.png
python steer.py            # Run feature steering, generate steering_demo.png
```

## What Each File Does

| File | Purpose |
|------|---------|
| `superposition.py` | Builds a 5-feature → 2-neuron bottleneck model. Demonstrates superposition arising from training. |
| `sae.py` | The SAE class. Core algorithm: encode/decode + L1-sparsity loss |
| `train.py` | Trains SAE on toy model hidden activations. Produces: `sae_demo_results.png` |
| `steer.py` | Feature steering experiment. Clamps an SAE feature and shows causal effect. Produces: `steering_demo.png` |

## Core Algorithm (~60 lines)

The entire SAE is ~60 lines of PyTorch. The key insight:
1. Toy model: 5 features → 2 neurons (superposition forced by bottleneck)
2. SAE input: 2-dim hidden activations from the toy model
3. SAE hidden: 16-dim overcomplete sparse layer
4. Result: SAE recovers the original 5 features from the 2-dim activations

The L1 + reconstruction loss is the entire training signal.
No labels. No supervision. Features emerge from sparsity alone.

## Architecture

```
Encoder: h = ReLU(W_enc @ (x - b_pre) + b_enc)
Decoder: x_hat = W_dec @ h + b_pre
Loss:    L = ||x - x_hat||² + λ * ||h||₁
```

## Connection to the Paper

| Paper concept | Our implementation |
|---|---|
| Residual stream activations (12K-dim) | Toy model hidden layer (2-dim) |
| 1M SAE features | 16 SAE features |
| Monosemantic features emerging | SAE recovers 5 original features from 2-dim soup |
| Golden Gate Claude steering | `steer.py` clamping demo |
| L = ‖x − x̂‖² + λ‖h‖₁ | `sae.py loss()` — identical formula |
| Decoder column normalization | `sae._normalize_decoder()` |
| Pre-encoder bias | `sae.b_pre` |

The only difference is scale. The math is identical.
