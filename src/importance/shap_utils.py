# src/importance/shap_utils.py

import shap
import numpy as np


def shap_importance(model, X):
    """
    Compute mean absolute SHAP values.
    Designed for tree-based models.
    """

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For binary classification, shap_values may be list
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    return np.mean(np.abs(shap_values), axis=0)