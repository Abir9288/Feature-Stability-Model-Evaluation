import numpy as np

def compute_fsi(importance_matrix):
    var = np.var(importance_matrix, axis=0)
    max_var = np.max(var)
    return 1 - (var / max_var)