import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/model_summary.csv")

plt.figure(figsize=(8,5))

plt.bar(df["model"], df["mean_auc"])

plt.ylabel("Mean AUC")
plt.xlabel("Model")
plt.title("Model Performance Comparison")

plt.tight_layout()
plt.savefig("figures/model_performance.png", dpi=300)

print("Figure 1 saved.")