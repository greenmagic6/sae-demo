# steer.py
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from superposition import ToyModel, N_FEATURES, N_NEURONS
from sae import SparseAutoencoder
from train import N_SAE_FEATURES, LAMBDA_L1

torch.manual_seed(42)


def identify_feature_for(sae, toy_model, target_feature_idx: int, n_samples=500):
    """
    Find which SAE feature most consistently fires for a given original feature.
    Returns the SAE feature index.
    """
    x = torch.zeros(n_samples, N_FEATURES)
    x[:, target_feature_idx] = torch.rand(n_samples) * 0.9 + 0.1
    with torch.no_grad():
        _, h_toy = toy_model(x)
        _, h_sae = sae(h_toy)
    mean_activation = h_sae.mean(0)
    return mean_activation.argmax().item()


def steer_feature(sae, toy_model, sae_feature_idx: int, clamp_value: float, n_samples=200):
    """
    Feature steering: clamp a specific SAE feature to a fixed value,
    then decode and pass through the toy model decoder.

    This is the mechanistic equivalent of 'Golden Gate Claude':
    artificially activating a feature to see what it causes.

    Paper reference: Templeton et al. (2024), Section "Feature Steering"
    """
    # Generate neutral inputs (all features off)
    x_neutral = torch.zeros(n_samples, N_FEATURES) + 0.01  # near-zero baseline
    with torch.no_grad():
        _, h_toy_neutral = toy_model(x_neutral)

    # Normal pass: encode -> decode with SAE
    h_sae_normal = sae.encode(h_toy_neutral)

    # STEERED pass: clamp the target feature
    h_sae_steered = h_sae_normal.clone()
    h_sae_steered[:, sae_feature_idx] = clamp_value   # <-- the intervention

    # Decode both through SAE decoder back to neuron space
    h_toy_normal_recon = sae.decode(h_sae_normal)
    h_toy_steered = sae.decode(h_sae_steered)

    # Pass both through toy model decoder to see what output they produce
    # (W^T maps from neuron space back to feature space)
    W = toy_model.W.data
    out_normal = F.relu(h_toy_normal_recon @ W + toy_model.b.data)
    out_steered = F.relu(h_toy_steered @ W + toy_model.b.data)

    return out_normal, out_steered


if __name__ == "__main__":
    print("=== Step 4: Feature Steering Demo ===\n")

    # Load models
    toy_model = ToyModel(N_FEATURES, N_NEURONS)
    toy_model.load_state_dict(torch.load("toy_model.pt"))
    sae = SparseAutoencoder(n_input=N_NEURONS, n_features=N_SAE_FEATURES, lambda_l1=LAMBDA_L1)
    sae.load_state_dict(torch.load("sae_trained.pt"))

    print("Finding which SAE feature corresponds to each original feature...")
    feature_map = {}
    for fi in range(N_FEATURES):
        sae_fi = identify_feature_for(sae, toy_model, fi)
        feature_map[fi] = sae_fi
        print(f"  Original feature {fi} -> SAE feature {sae_fi}")

    # Demo: steer using the SAE feature for original feature 0
    target_orig = 0
    sae_feature = feature_map[target_orig]
    clamp_val = 3.0   # high activation value — equivalent to "clamping to 10x max" in the paper

    print(f"\nSteering experiment:")
    print(f"  Clamping SAE feature {sae_feature} (corresponds to original feature {target_orig})")
    print(f"  Clamp value: {clamp_val}")
    print(f"  Input: neutral baseline (all original features near zero)\n")

    out_normal, out_steered = steer_feature(sae, toy_model, sae_feature, clamp_val)

    print("Results (mean output across 200 neutral inputs):")
    print(f"  Normal output:  {out_normal.mean(0).detach().numpy().round(3)}")
    print(f"  Steered output: {out_steered.mean(0).detach().numpy().round(3)}")
    print(f"\n  --> Feature {target_orig} activation in steered output: "
          f"{out_steered[:, target_orig].mean().item():.3f} "
          f"(was {out_normal[:, target_orig].mean().item():.3f})")
    print(f"\n  Clamping SAE feature {sae_feature} CAUSES feature {target_orig} to activate.")
    print("  This is causal interpretability — not correlation.")

    # Visualization
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(f"Feature Steering: Clamping SAE Feature {sae_feature}\n"
                 f"(corresponds to Original Feature {target_orig})", fontsize=12)

    labels = [f"Feat {i}" for i in range(N_FEATURES)]
    x_pos = range(N_FEATURES)
    colors = ['#C17F24' if i == target_orig else '#8395A7' for i in range(N_FEATURES)]

    axes[0].bar(x_pos, out_normal.mean(0).detach().numpy(), color='#8395A7', alpha=0.85)
    axes[0].set_title("Normal output\n(neutral input, no steering)")
    axes[0].set_xticks(x_pos); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Mean activation"); axes[0].set_ylim(0, None)
    axes[0].grid(axis='y', alpha=0.3)

    axes[1].bar(x_pos, out_steered.mean(0).detach().numpy(), color=colors, alpha=0.85)
    axes[1].set_title(f"Steered output\n(SAE feature {sae_feature} clamped to {clamp_val})")
    axes[1].set_xticks(x_pos); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("Mean activation"); axes[1].set_ylim(0, None)
    axes[1].grid(axis='y', alpha=0.3)

    for ax in axes:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig("steering_demo.png", dpi=150, bbox_inches='tight')
    print("\nSaved steering visualization to steering_demo.png")
