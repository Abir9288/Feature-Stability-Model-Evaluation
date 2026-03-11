import pandas as pd


class HomeCreditDataset:

    def __init__(self, path, target="TARGET"):
        self.df = pd.read_csv(path, low_memory=False)
        self.target = target

    def basic_cleaning(self):
        self.df = self.df.replace(365243, None)
        return self.df

    def get_data(self):
        X = self.df.drop(columns=[self.target])
        y = self.df[self.target]
        return X, y


# -------------------------------------------------
# Wrapper function for experiment runner
# -------------------------------------------------

def load_data():
    dataset = HomeCreditDataset(
        path="data/application_train.csv",
        target="TARGET"
    )

    dataset.basic_cleaning()
    return dataset.get_data()