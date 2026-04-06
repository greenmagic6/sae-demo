# train.py
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from superposition import ToyModel, N_FEATURES, N_NEURONS
from sae import SparseAutoencoder

torch.manual_seed(42)

# SAE config — overcomplete: more features than neurons
N_SAE_FEATURES = 16   # expand from 2 neurons to 16 SAE features
LAMBDA_L1 = 5e-3      # sparsity pressure
SAE_LR = 2e-4
SAE_EPOCHS = 3000
SAE_BATCH = 512


def collect_activations(model, data, batch_size=1024):
    """Extract hidden layer activations from the toy model."""
    model.eval()
    all_h = []
    with torch.no_grad():
        for i in range(0, len(data), batch_size):
            batch = data[i:i+batch_size]
            _, h = model(batch)
            all_h.append(h)
    return torch.cat(all_h, dim=0)


def train_sae(sae, activations):
    optimizer = torch.optim.Adam(sae.parameters(), lr=SAE_LR)
    for epoch in range(SAE_EPOCHS):
        idx = torch.randperm(len(activations))[:SAE_BATCH]
        x = activations[idx]
        total, recon, sparse, h = sae.loss(x)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        sae._normalize_decoder()   # keep decoder columns unit-norm after each step

        if epoch % 300 == 0:
            avg_active = (h > 0).float().sum(dim=1).mean().item()
            print(f"  Epoch {epoch:4d} | Loss: {total.item():.5f} "
                  f"| Recon: {recon.item():.5f} | Sparsity: {sparse.item():.5f} "
                  f"| Avg active features: {avg_active:.1f}/{N_SAE_FEATURES}")
    return sae


def plot_results(model, sae, activations, data):
    """
    Visualize three things:
      1. The toy model neuron space — show superposition
      2. The SAE feature directions in that space — show recovery
      3. Activation heatmap: which features fire for which inputs
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("SAE Demo: From Superposition to Interpretable Features", fontsize=13)

    # --- Plot 1: Neuron space with superposition visible ---
    ax = axes[0]
    sample_h = activations[:500].detach().numpy()
    ax.scatter(sample_h[:, 0], sample_h[:, 1], alpha=0.3, s=10, color='steelblue')

    # Show the original feature directions W columns in neuron space
    W = model.W.data.numpy()   # shape (n_neurons, n_features)
    colors = plt.cm.Set1(np.linspace(0, 1, N_FEATURES))
    for i in range(N_FEATURES):
        direction = W[:, i]   # the i-th feature direction
        ax.annotate("", xy=direction*0.8, xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=colors[i], lw=2))
        ax.text(direction[0]*0.9, direction[1]*0.9, f"F{i}",
                fontsize=9, color=colors[i], ha='center', fontweight='bold')
    ax.set_title(f"Toy Model: {N_FEATURES} Features in {N_NEURONS} Neurons\n(superposition — features share neurons)")
    ax.set_xlabel("Neuron 0"); ax.set_ylabel("Neuron 1")
    ax.axhline(0, color='gray', linewidth=0.5); ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # --- Plot 2: SAE feature directions in the same neuron space ---
    ax = axes[1]
    ax.scatter(sample_h[:, 0], sample_h[:, 1], alpha=0.2, s=10, color='steelblue')

    # SAE decoder columns: what each SAE feature means in neuron space
    W_dec = sae.W_dec.data.numpy()  # shape (n_sae_features, n_neurons)
    sae_colors = plt.cm.tab20(np.linspace(0, 1, N_SAE_FEATURES))

    # Only plot features that actually activate (non-dead features)
    with torch.no_grad():
        _, h_sae = sae(activations[:2000])
    feature_activity = (h_sae > 0).float().mean(0).numpy()  # activation frequency per feature

    for i in range(N_SAE_FEATURES):
        if feature_activity[i] > 0.005:   # skip dead features
            direction = W_dec[i]          # this SAE feature's direction in neuron space
            scale = 0.6 * (feature_activity[i] / feature_activity.max() + 0.3)
            ax.annotate("", xy=direction*scale, xytext=(0, 0),
                        arrowprops=dict(arrowstyle="->", color=sae_colors[i], lw=1.5))
    ax.set_title(f"SAE: {N_SAE_FEATURES} Feature Directions\n(arrows = decoder columns W_dec)")
    ax.set_xlabel("Neuron 0"); ax.set_ylabel("Neuron 1")
    ax.axhline(0, color='gray', linewidth=0.5); ax.axvline(0, color='gray', linewidth=0.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # --- Plot 3: Feature activation heatmap (like the paper's token heatmaps) ---
    ax = axes[2]
    # For each of the 5 original features, show which SAE features fire for it
    # Generate clean single-feature inputs and run through model + SAE
    feature_sae_response = np.zeros((N_FEATURES, N_SAE_FEATURES))

    with torch.no_grad():
        for fi in range(N_FEATURES):
            x_clean = torch.zeros(100, N_FEATURES)
            x_clean[:, fi] = torch.rand(100) * 0.9 + 0.1  # only feature fi is active
            _, h_toy = model(x_clean)
            _, h_sae = sae(h_toy)
            feature_sae_response[fi] = h_sae.mean(0).numpy()

    im = ax.imshow(feature_sae_response, aspect='auto', cmap='YlOrRd',
                   interpolation='nearest')
    ax.set_title("Which SAE Features Fire\nfor Each Original Feature?")
    ax.set_xlabel("SAE Feature Index")
    ax.set_ylabel("Original Feature (ground truth)")
    ax.set_yticks(range(N_FEATURES))
    ax.set_yticklabels([f"Feature {i}" for i in range(N_FEATURES)])
    plt.colorbar(im, ax=ax, label="Mean activation")

    # Ideal: each row has exactly one dark column (monosemanticity)
    ax.text(0.5, -0.18,
            "Goal: each row should have one dominant column (monosemantic recovery)",
            transform=ax.transAxes, ha='center', fontsize=9, color='gray', style='italic')

    plt.tight_layout()
    plt.savefig("sae_demo_results.png", dpi=150, bbox_inches='tight')
    print("\nSaved visualization to sae_demo_results.png")
    return fig


if __name__ == "__main__":
    # Load toy model and data
    print("=== Step 3: Training SAE on Toy Model Activations ===\n")
    data = torch.load("toy_data.pt")
    toy_model = ToyModel(N_FEATURES, N_NEURONS)
    toy_model.load_state_dict(torch.load("toy_model.pt"))

    print("Collecting hidden activations from toy model...")
    activations = collect_activations(toy_model, data)
    print(f"  Activation shape: {activations.shape}  (samples x neurons)\n")

    print(f"Training SAE: {N_NEURONS} neurons -> {N_SAE_FEATURES} features (overcomplete by {N_SAE_FEATURES//N_NEURONS}x)")
    print(f"  L1 lambda: {LAMBDA_L1}  |  LR: {SAE_LR}  |  Epochs: {SAE_EPOCHS}\n")

    sae = SparseAutoencoder(n_input=N_NEURONS, n_features=N_SAE_FEATURES, lambda_l1=LAMBDA_L1)
    sae = train_sae(sae, activations)

    torch.save(sae.state_dict(), "sae_trained.pt")

    # Evaluation
    print("\n=== Evaluation ===")
    with torch.no_grad():
        total, recon, sparse, h = sae.loss(activations[:5000])
        avg_active = (h > 0).float().sum(dim=1).mean().item()
        print(f"  Final reconstruction loss:  {recon.item():.5f}")
        print(f"  Final sparsity loss:        {sparse.item():.5f}")
        print(f"  Avg active SAE features:    {avg_active:.2f} / {N_SAE_FEATURES}")
        dead = ((h > 0).float().sum(0) == 0).sum().item()
        print(f"  Dead features (never fire): {dead} / {N_SAE_FEATURES}")

    plot_results(toy_model, sae, activations, data)
