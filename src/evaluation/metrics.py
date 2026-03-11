from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

def evaluate(y_true, y_prob):
    return {
        "auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob)
    }