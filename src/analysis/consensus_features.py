import glob
import pandas as pd

from src.stability.csfs import consensus_stable_features


files = glob.glob("results/*_importance.csv")

stable_features, scores = consensus_stable_features(files)

print("Stable Features:", len(stable_features))

pd.DataFrame({
    "feature_id": stable_features,
    "score": scores[stable_features]
}).to_csv("results/consensus_stable_features.csv", index=False)