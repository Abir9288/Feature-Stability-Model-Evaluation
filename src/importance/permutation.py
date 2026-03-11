# src/importance/permutation.py

import numpy as np
from sklearn.inspection import permutation_importance


def compute_permutation_importance(
    model,
    X,
    y,
    n_repeats=20,
    scoring="roc_auc",
    random_state=42
):
    """
    Compute permutation importance with configurable scoring.

    Parameters
    ----------
    model : trained model
    X : feature matrix
    y : target vector
    n_repeats : int
        Number of shuffling iterations.
    scoring : str
        Metric used for importance calculation.
    random_state : int

    Returns
    -------
    dict containing:
        - importances_mean
        - importances_std
        - raw_importances
    """

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        scoring=scoring,
        random_state=random_state,
        n_jobs=-1
    )

    return {
        "importances_mean": result.importances_mean,
        "importances_std": result.importances_std,
        "raw_importances": result.importances
    }