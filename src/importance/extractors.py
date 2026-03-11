# src/importance/extractors.py

import numpy as np
from sklearn.inspection import permutation_importance

def get_importance(model, X, y, n_repeats=10, random_state=42):
    """
    Compute feature importance for any model.
    - Tree-based models: use feature_importances_
    - Linear models: use absolute coef_
    - Others (e.g., MLP): use permutation importance
    Returns a 1D numpy array matching the number of features in X.
    """
    # Tree-based
    if hasattr(model, "feature_importances_"):
        return model.feature_importances_

    # Linear
    elif hasattr(model, "coef_"):
        # flatten in case of multi-class
        return np.abs(model.coef_).flatten()

    # Model-agnostic: permutation importance
    else:
        result = permutation_importance(
            model,
            X,
            y,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1
        )
        return result.importances_mean