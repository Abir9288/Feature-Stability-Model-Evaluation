import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

models = ["logistic", "random_forest", "xgboost", "mlp"]

for model in models:

    df = pd.read_csv(f"results/{model}_importance.csv")

    # Remove non-numeric column
    if "model" in df.columns:
        df = df.drop(columns=["model"])

    # Compute stability correlation
    corr = df.corr(method="spearman")

    plt.figure(figsize=(8,6))

    sns.heatmap(
        corr,
        cmap="coolwarm",
        center=0
    )

    plt.title(f"{model} Feature Stability Heatmap")

    plt.tight_layout()

    plt.savefig(f"figures/{model}_stability_heatmap.png", dpi=300)

    plt.close()

print("Figure 2 saved.")