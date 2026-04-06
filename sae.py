# sae.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """
    Sparse Autoencoder for mechanistic interpretability.

    Follows the architecture described in:
      Templeton et al., "Scaling Monosemanticity" (Anthropic, 2024)
      Bricken et al., "Towards Monosemanticity" (Anthropic, 2023)

    Architecture:
        encoder: h = ReLU(W_enc @ (x - b_pre) + b_enc)
        decoder: x_hat = W_dec @ h + b_pre

    Training objective:
        L = ||x - x_hat||^2  +  lambda * ||h||_1

    The L1 term forces most hidden units to be zero for any given input.
    When combined with the overcomplete hidden layer (n_features > n_input),
    this pressure forces each unit to specialize on one concept — monosemanticity.

    Key design choices from the paper:
        1. Pre-encoder bias (b_pre): subtract the mean activation before encoding.
           This lets the encoder focus on variations rather than the mean.
        2. Decoder weight normalization: decoder columns are kept unit-norm
           so features are comparable and the L1 penalty is meaningful.
        3. Overcomplete dictionary: n_features >> n_input (expand, don't compress)
    """

    def __init__(self, n_input: int, n_features: int, lambda_l1: float = 1e-3):
        super().__init__()
        self.n_input = n_input
        self.n_features = n_features
        self.lambda_l1 = lambda_l1

        # Pre-encoder bias: subtracted before encoding, added after decoding
        # This is the "mean activation" the encoder doesn't need to model
        self.b_pre = nn.Parameter(torch.zeros(n_input))

        # Encoder: maps input -> overcomplete sparse hidden layer
        self.W_enc = nn.Parameter(torch.randn(n_input, n_features) * 0.01)
        self.b_enc = nn.Parameter(torch.zeros(n_features))

        # Decoder: maps sparse features back to input space
        # Columns are feature directions — what each feature "means" in input space
        self.W_dec = nn.Parameter(torch.randn(n_features, n_input) * 0.01)

        # Normalize decoder columns to unit norm on initialization
        self._normalize_decoder()

    def _normalize_decoder(self):
        """Keep decoder columns unit-norm. Called after each gradient step."""
        with torch.no_grad():
            self.W_dec.data = F.normalize(self.W_dec.data, dim=1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Map input to sparse feature activations."""
        x_centered = x - self.b_pre          # center: remove mean
        h = F.relu(x_centered @ self.W_enc + self.b_enc)  # sparse activations
        return h

    def decode(self, h: torch.Tensor) -> torch.Tensor:
        """Reconstruct input from sparse feature activations."""
        return h @ self.W_dec + self.b_pre   # add mean back

    def forward(self, x: torch.Tensor):
        h = self.encode(x)
        x_hat = self.decode(h)
        return x_hat, h

    def loss(self, x: torch.Tensor):
        """
        Compute the SAE training loss.

        L = reconstruction_loss + lambda * sparsity_loss

          reconstruction_loss = ||x - x_hat||^2   (MSE)
            -> Forces the SAE to faithfully capture all information

          sparsity_loss = ||h||_1   (L1 norm of hidden activations)
            -> Forces most features to be zero; survivors must specialize

        lambda controls the tradeoff. Higher lambda = more sparsity = fewer
        active features per input = each feature is more specific.
        """
        x_hat, h = self.forward(x)

        recon_loss = F.mse_loss(x_hat, x)
        sparsity_loss = h.abs().mean()         # L1 penalty on hidden layer

        total = recon_loss + self.lambda_l1 * sparsity_loss
        return total, recon_loss, sparsity_loss, h
