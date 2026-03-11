import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

# -------------------------------
# Load fold importances & features
# -------------------------------

fold_importances = np.load("results/fold_importances.npy")
feature_names = pd.read_csv("results/feature_names.csv", header=None).iloc[:, 0].tolist()

# Remove extra index if present
if feature_names[0] == "0":
    feature_names = feature_names[1:]

print(f"Fold importances shape: {fold_importances.shape}")
print(f"Number of features: {len(feature_names)}")

# -------------------------------
# Align importances (if necessary)
# -------------------------------
if fold_importances.shape[1] != len(feature_names):
    # Trim or pad fold_importances to match feature_names
    min_cols = min(fold_importances.shape[1], len(feature_names))
    fold_importances = fold_importances[:, :min_cols]
    feature_names = feature_names[:min_cols]

print(f"Aligned importances shape: {fold_importances.shape}")

# -------------------------------
# Compute stability matrix
# -------------------------------

def spearman_matrix(importances):
    """
    Compute Spearman correlation matrix for features across folds.
    """
    imp_t = importances.T
    n_features = imp_t.shape[0]
    corr_matrix = np.zeros((n_features, n_features))
    for i in range(n_features):
        for j in range(n_features):
            corr_matrix[i, j], _ = spearmanr(imp_t[i], imp_t[j])
    return corr_matrix

stability_matrix = spearman_matrix(fold_importances)
stability_matrix = np.nan_to_num(stability_matrix, nan=0.0)  # replace NaN with 0
stability_scores = np.diag(stability_matrix)

print(f"Stability scores min/max: {stability_scores.min()} / {stability_scores.max()}")

# -------------------------------
# Select consensus stable features
# -------------------------------

threshold = 0.9  # adjust as needed
stable_features = [f for f, s in zip(feature_names, stability_scores) if s >= threshold]

print(f"Number of consensus stable features: {len(stable_features)}")
if stable_features:
    print(f"Consensus stable features: {stable_features[:20]} ...")  # show first 20

# Save stable features
pd.Series(stable_features).to_csv("results/consensus_stable_features.csv", index=False)

# -------------------------------
# Plot heatmap
# -------------------------------

if len(stable_features) > 0:
    # Get indices of stable features
    stable_indices = [feature_names.index(f) for f in stable_features]
    heatmap_data = stability_matrix[np.ix_(stable_indices, stable_indices)]

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        heatmap_data,
        xticklabels=stable_features,
        yticklabels=stable_features,
        cmap="coolwarm",
        vmin=0,
        vmax=1
    )
    plt.title("Consensus Stable Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("results/stable_features_heatmap.png", dpi=300)
    plt.show()
else:
    print("No stable features above threshold. Try lowering the threshold.")