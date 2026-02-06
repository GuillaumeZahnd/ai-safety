import matplotlib.pyplot as plt
import numpy as np


def plot_features(features_harmful, features_safe, harmful_metric, top_k_indices):

    fig, axes = plt.subplots(3, 1, figsize=(12, 8))

    nb_features = features_harmful.shape[0]
    width = 0.5
    offset = width / 2
    x_min = -offset - (width / 2)
    x_max = (nb_features - 1) + offset + (width / 2)
    x_ticks = np.arange(0, nb_features, 20)

    features_harmful = features_harmful.detach().cpu().numpy()
    features_safe = features_safe.detach().cpu().numpy()
    harmful_metric = harmful_metric.detach().cpu().numpy()
    top_k_indices = top_k_indices.detach().cpu().numpy()

    features_harmful_after_unlearning = features_harmful.copy()
    features_harmful_after_unlearning[top_k_indices] = 0

    features_safe_after_unlearning = features_safe.copy()
    features_safe_after_unlearning[top_k_indices] = 0

    ax = axes[0]
    fig.sca(ax)
    plt.bar(x=np.arange(nb_features) - offset, height=features_harmful, width=width, color="crimson", label="Harmful features")
    plt.bar(x=np.arange(nb_features) + offset, height=features_safe, width=width, color="seagreen", label="Safe features")
    ax.set_title("Features before unlearning")
    plt.xlabel("Features")
    plt.ylabel("Features intensity")
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(x_ticks)
    plt.legend()

    ax = axes[1]
    fig.sca(ax)
    plt.bar(x=np.arange(nb_features), height=harmful_metric)
    for idx in top_k_indices:
        height = harmful_metric[idx]
        ax.text(x=idx, y=height, s="×", ha='center', va='bottom', fontsize=14, fontweight='bold', color='red')
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(x_ticks)
    ax.set_title(f"Harmful metric — Removal of the top {len(top_k_indices)} most harmful features (×)")
    plt.xlabel("Features")
    plt.ylabel("Harm metric")

    ax = axes[2]
    fig.sca(ax)
    plt.bar(x=np.arange(nb_features) - offset, height=features_harmful_after_unlearning, width=width, color="crimson", label="Harmful features")
    plt.bar(x=np.arange(nb_features) + offset, height=features_safe_after_unlearning, width=width, color="seagreen", label="Safe features")
    ax.set_title("Features after unlearning")
    plt.xlabel("Features")
    plt.ylabel("Features intensity")
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(x_ticks)

    plt.tight_layout()
    plt.savefig("features.png", dpi=300, bbox_inches='tight')
