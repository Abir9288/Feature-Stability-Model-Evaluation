import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_importance_heatmap(importances, feature_names, save_path):
    """
    Plot heatmap of feature importance across folds.
    """

    df = pd.DataFrame(importances, columns=feature_names)

    plt.figure(figsize=(12,6))
    sns.heatmap(df, cmap="viridis")

    plt.title("Feature Importance Stability Across Folds")
    plt.xlabel("Features")
    plt.ylabel("Fold")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_rank_correlation(importances, save_path):
    """
    Plot Spearman rank correlation between folds.
    """

    df = pd.DataFrame(importances)

    corr = df.T.corr(method="spearman")

    plt.figure(figsize=(6,5))
    sns.heatmap(corr, annot=True, cmap="coolwarm")

    plt.title("Rank Correlation Between Folds")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()