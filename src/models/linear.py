from sklearn.linear_model import LogisticRegression

def build_logistic(config):

    return LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        n_jobs=-1
    )