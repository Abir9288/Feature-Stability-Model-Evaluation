import pandas as pd
import matplotlib.pyplot as plt

summary = pd.read_csv("results/model_summary.csv")
shift = pd.read_csv("results/shift_results.csv")

shift_mean = shift.groupby("model")["auc_drop"].mean().reset_index()

df = summary.merge(shift_mean, on="model")

plt.figure(figsize=(6,6))

plt.scatter(df["stability"], df["auc_drop"])

for i,row in df.iterrows():
    plt.text(row["stability"], row["auc_drop"], row["model"])

plt.xlabel("Feature Stability")
plt.ylabel("AUC Drop")
plt.title("Stability vs Robustness")

plt.tight_layout()

plt.savefig("figures/stability_vs_auc_drop.png", dpi=300)

print("Figure 3 saved.")