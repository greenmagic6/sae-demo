# superposition.py
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# Config
N_FEATURES = 5        # ground-truth features
N_NEURONS = 2         # bottleneck — forces superposition
N_SAMPLES = 50_000
SPARSITY = 0.05       # each feature is active only 5% of the time
BATCH_SIZE = 256
LR = 1e-3
EPOCHS = 2000


def generate_data(n_samples: int, n_features: int, sparsity: float) -> torch.Tensor:
    """
    Generate sparse synthetic features.
    Each feature is active with probability `sparsity`.
    This mimics how real concepts in language are sparse:
    most concepts don't appear simultaneously.
    """
    mask = torch.bernoulli(torch.full((n_samples, n_features), sparsity))
    values = torch.rand(n_samples, n_features)
    return mask * values   # sparse: most entries are exactly zero


class ToyModel(nn.Module):
    """
    A tiny bottleneck model that must use superposition.

    Architecture: x (5-dim) -> W (2-dim hidden) -> ReLU -> W^T (5-dim output)

    This is deliberately too small to represent all 5 features faithfully
    without superposition. The model finds a solution by encoding multiple
    features into shared neurons — polysemanticity emerges from training.

    Following: Elhage et al. "Toy Models of Superposition" (2022)
    """
    def __init__(self, n_features: int, n_neurons: int):
        super().__init__()
        # Single weight matrix: each column is a "feature direction" in neuron space
        self.W = nn.Parameter(torch.randn(n_neurons, n_features) * 0.1)
        self.b = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor):
        # Encode: project features into bottleneck neuron space
        h = x @ self.W.T              # (batch, n_neurons)
        # Decode: project back out and add bias
        x_hat = F.relu(h @ self.W + self.b)   # (batch, n_features)
        return x_hat, h               # return reconstruction AND hidden activations


def train_toy_model(model, data):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    for epoch in range(EPOCHS):
        idx = torch.randperm(len(data))[:BATCH_SIZE]
        x = data[idx]
        x_hat, _ = model(x)
        loss = F.mse_loss(x_hat, x)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 200 == 0:
            print(f"  Epoch {epoch:4d} | Reconstruction loss: {loss.item():.4f}")
    return model


if __name__ == "__main__":
    print("=== Step 1: Training Toy Superposition Model ===")
    print(f"  {N_FEATURES} features compressed into {N_NEURONS} neurons")
    print(f"  Feature sparsity: {SPARSITY*100:.0f}%\n")

    data = generate_data(N_SAMPLES, N_FEATURES, SPARSITY)
    model = ToyModel(N_FEATURES, N_NEURONS)
    model = train_toy_model(model, data)

    print("\nLearned weight matrix W (rows = neurons, cols = features):")
    print(model.W.data.round(decimals=3))
    print("\nEach column is a feature direction — notice they overlap (superposition).")

    torch.save(model.state_dict(), "toy_model.pt")
    torch.save(data, "toy_data.pt")
    print("\nSaved toy_model.pt and toy_data.pt")
