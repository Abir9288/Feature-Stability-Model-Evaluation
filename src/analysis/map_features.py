import pandas as pd

# load dataset
df = pd.read_csv("data/application_train.csv")

# remove target
features = df.drop(columns=["TARGET"]).columns

# stable feature ids
stable_ids = [8, 13]

for fid in stable_ids:
    print(fid, "->", features[fid])