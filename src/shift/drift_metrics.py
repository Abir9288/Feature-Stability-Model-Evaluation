from scipy.stats import wasserstein_distance

def compute_drift(train_col, test_col):
    return wasserstein_distance(train_col, test_col)