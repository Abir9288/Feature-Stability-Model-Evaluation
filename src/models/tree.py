from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def build_rf(config):
    return RandomForestClassifier(
        n_estimators=config["n_estimators"],
        max_depth=config["max_depth"],
        random_state=42
    )

def build_xgb(config):
    return XGBClassifier(
        n_estimators=config["n_estimators"],
        learning_rate=config["learning_rate"],
        max_depth=config["max_depth"],
        eval_metric="auc",
        random_state=42
    )