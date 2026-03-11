import yaml
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.datasets.home_credit import HomeCreditDataset
from src.preprocessing.pipeline import build_pipeline

from src.models.linear import build_logistic
from src.models.tree import build_rf, build_xgb
from src.models.neural import build_mlp

from src.importance.extractors import get_importance
from src.stability.metrics import spearman_matrix
from src.stability.fsi import compute_fsi
from src.evaluation.metrics import evaluate

from src.shift.covariate_shift import (
    income_shift,
    age_shift,
    risk_score_shift,
    missingness_shift,
    noise_shift
)

# -------------------------------
# Load YAML config
# -------------------------------
def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# -------------------------------
# Build model
# -------------------------------
def build_model(name, config):
    if name == "logistic":
        return build_logistic(config)
    elif name == "random_forest":
        return build_rf(config)
    elif name == "xgboost":
        return build_xgb(config)
    elif name == "mlp":
        return build_mlp(config)
    else:
        raise ValueError(f"Unknown model: {name}")


# -------------------------------
# Shift dispatcher
# -------------------------------
def apply_shift(df, shift_name, params):
    if shift_name == "income_shift":
        return income_shift(df, **params)
    elif shift_name == "age_shift":
        return age_shift(df, **params)
    elif shift_name == "risk_score_shift":
        return risk_score_shift(df, **params)
    elif shift_name == "missingness_shift":
        return missingness_shift(df, **params)
    elif shift_name == "noise_shift":
        return noise_shift(df, **params)
    else:
        raise ValueError(f"Unknown shift type: {shift_name}")


# -------------------------------
# Helper: get processed feature names after ColumnTransformer
# -------------------------------
def get_processed_feature_names(preprocessor):
    feature_names = []

    for name, transformer, cols in preprocessor.transformers_:
        if name == 'remainder' and transformer == 'drop':
            continue

        # Handle pipeline inside ColumnTransformer
        if hasattr(transformer, 'named_steps'):
            last_step = transformer.named_steps[list(transformer.named_steps.keys())[-1]]
            if hasattr(last_step, 'get_feature_names_out'):
                transformed_names = last_step.get_feature_names_out(cols)
            else:
                transformed_names = cols
        else:
            transformed_names = cols

        feature_names.extend(transformed_names)

    return feature_names


# -------------------------------
# Main experiment function
# -------------------------------
def run_experiment():
    # Load configs
    default_cfg = load_config("config/default.yaml")
    model_cfg = load_config("config/models.yaml")
    shift_cfg = load_config("config/shifts.yaml")

    np.random.seed(default_cfg.get("seed", 42))

    # Load dataset
    dataset = HomeCreditDataset("data/application_train.csv", target=default_cfg["target_column"])
    X, y = dataset.get_data()

    summary_results = []
    shift_results = []

    # -------------------------------
    # Loop over models
    # -------------------------------
    for model_name, cfg in model_cfg.items():
        print("\n" + "=" * 60)
        print(f"Running model: {model_name}")
        print("=" * 60)

        model = build_model(model_name, cfg)

        skf = StratifiedKFold(
            n_splits=default_cfg["n_splits"],
            shuffle=True,
            random_state=default_cfg.get("seed", 42)
        )

        fold_importances = []
        fold_aucs = []

        # -------------------------------
        # Cross-validation
        # -------------------------------
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
            print(f" Fold {fold}")

            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            pipeline = build_pipeline(model, X_train)
            pipeline.fit(X_train, y_train)
            y_prob = pipeline.predict_proba(X_test)[:, 1]
            metrics = evaluate(y_test, y_prob)
            fold_aucs.append(metrics["auc"])

            # Feature importance
            trained_model = pipeline.named_steps["model"]

            try:
                X_processed = pipeline.named_steps["preprocessor"].transform(X_test)
            except:
                X_processed = X_test

            imp = get_importance(trained_model, X_processed, y_test)
            fold_importances.append(imp)

        # Convert fold importances to array
        fold_importances = np.array(fold_importances)

        # Get processed feature names
        preprocessor = pipeline.named_steps["preprocessor"]
        feature_names_processed = get_processed_feature_names(preprocessor)

        # Save fold importances and feature names
        np.save("results/fold_importances.npy", fold_importances)
        pd.Series(feature_names_processed).to_csv("results/feature_names.csv", index=False)
        print("Fold importances and feature names saved.")

        # -------------------------------
        # Stability analysis
        # -------------------------------
        stability_score = spearman_matrix(fold_importances)
        fsi_scores = compute_fsi(fold_importances)

        mean_auc = np.mean(fold_aucs)
        std_auc = np.std(fold_aucs)

        print("Mean AUC:", mean_auc)
        print("Stability Score:", stability_score)

        # -------------------------------
        # Distribution shift experiments
        # -------------------------------
        for shift_name, params in shift_cfg.items():
            print("Testing shift:", shift_name)
            train_df, test_df = apply_shift(dataset.df, shift_name, params)

            X_train_shift = train_df.drop(columns=[default_cfg["target_column"]])
            y_train_shift = train_df[default_cfg["target_column"]]

            X_test_shift = test_df.drop(columns=[default_cfg["target_column"]])
            y_test_shift = test_df[default_cfg["target_column"]]

            shift_pipeline = build_pipeline(model, X_train_shift)
            shift_pipeline.fit(X_train_shift, y_train_shift)
            y_prob_shift = shift_pipeline.predict_proba(X_test_shift)[:, 1]
            shift_metrics = evaluate(y_test_shift, y_prob_shift)
            auc_drop = mean_auc - shift_metrics["auc"]

            shift_results.append({
                "model": model_name,
                "shift": shift_name,
                "shift_auc": shift_metrics["auc"],
                "auc_drop": auc_drop
            })

        # -------------------------------
        # Save summary for the model
        # -------------------------------
        summary_results.append({
            "model": model_name,
            "mean_auc": mean_auc,
            "std_auc": std_auc,
            "stability": stability_score
        })

        # Save fold importances as CSV for figure plotting
        importance_df = pd.DataFrame(fold_importances, columns=feature_names_processed)
        importance_df["model"] = model_name
        importance_df.to_csv(f"results/{model_name}_importance.csv", index=False)

    # -------------------------------
    # Save overall results
    # -------------------------------
    summary_df = pd.DataFrame(summary_results)
    shift_df = pd.DataFrame(shift_results)

    summary_df.to_csv("results/model_summary.csv", index=False)
    shift_df.to_csv("results/shift_results.csv", index=False)

    print("\nAll experiments finished.")