import numpy as np
import pandas as pd


def consensus_stable_features(feature_files, threshold=0.6):
    """
    Compute consensus stability across models.

    Parameters
    ----------
    feature_files : list
        list of importance csv files

    threshold : float
        stability threshold

    Returns
    -------
    stable_features : list
    consensus_scores : array
    """

    matrices = []

    for file in feature_files:

        df = pd.read_csv(file)

        if "model" in df.columns:
            df = df.drop(columns=["model"])

        matrices.append(df.values)

    matrices = np.array(matrices)

    # shape:
    # models × folds × features

    # compute stability across folds
    fold_mean = matrices.mean(axis=1)

    # compute consensus across models
    consensus = fold_mean.mean(axis=0)

    stable_features = np.where(consensus >= threshold)[0]

    return stable_features, consensus