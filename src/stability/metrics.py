import numpy as np
from scipy.stats import spearmanr

def spearman_matrix(importance_matrix):
    corrs = []
    for i in range(len(importance_matrix)):
        for j in range(i+1, len(importance_matrix)):
            corr, _ = spearmanr(importance_matrix[i], importance_matrix[j])
            corrs.append(corr)
    return np.mean(corrs)

def importance_variance(importance_matrix):
    return np.var(importance_matrix, axis=0)