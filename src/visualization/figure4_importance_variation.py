import pandas as pd
import matplotlib.pyplot as plt

models = ["logistic", "random_forest", "xgboost", "mlp"]

for model in models:

    df = pd.read_csv(f"results/{model}_importance.csv")

    # keep only numeric columns
    df_numeric = df.select_dtypes(include=["number"])

    plt.figure(figsize=(10,5))

    plt.boxplot(df_numeric.values)

    plt.title(f"{model} Feature Importance Variation")
    plt.xlabel("Feature Index")
    plt.ylabel("Importance")

    plt.tight_layout()

    plt.savefig(f"figures/{model}_importance_variation.png", dpi=300)

    plt.close()

print("Figure 4 saved.")