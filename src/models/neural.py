# src/models/neural.py

from sklearn.neural_network import MLPClassifier


def build_mlp(config: dict) -> MLPClassifier:
    """
    Build an MLPClassifier from configuration dictionary.

    Parameters
    ----------
    config : dict
        Dictionary containing model hyperparameters.

    Returns
    -------
    MLPClassifier
        Configured MLP model.
    """

    return MLPClassifier(
        hidden_layer_sizes=config.get("hidden_layer_sizes", (128, 64)),
        activation=config.get("activation", "relu"),
        solver=config.get("solver", "adam"),
        alpha=config.get("alpha", 0.0001),
        learning_rate=config.get("learning_rate", "adaptive"),
        learning_rate_init=config.get("learning_rate_init", 0.001),
        batch_size=config.get("batch_size", "auto"),
        max_iter=config.get("max_iter", 300),
        early_stopping=config.get("early_stopping", True),
        validation_fraction=config.get("validation_fraction", 0.1),
        n_iter_no_change=config.get("n_iter_no_change", 10),
        random_state=42
    )