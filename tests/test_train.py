"""Unit tests for baseline model training and evaluation."""

import numpy as np
import pandas as pd
import pytest

from src.models.train import build_model, evaluate_predictions
from src.utils.config import load_params


@pytest.fixture
def train_params() -> dict:
    return load_params("params.yaml")["train"]


def test_build_model_variants(train_params: dict) -> None:
    for name, cfg in train_params["models"].items():
        model = build_model(name, cfg, random_state=42)
        assert hasattr(model, "fit")
        assert hasattr(model, "predict_proba")


def test_build_model_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown model"):
        build_model("unknown_algo", {}, random_state=42)


def test_evaluate_predictions_metrics_range() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    y_pred = np.array([0, 0, 0, 1, 1])

    metrics = evaluate_predictions(y_true, y_prob, y_pred)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert 0.0 <= metrics["rmse_prob"] <= 1.0


def test_models_fit_and_predict_synthetic(train_params: dict) -> None:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(120, 4)), columns=["f1", "f2", "f3", "f4"])
    y = pd.Series((X["f1"] + X["f2"] > 0.8).astype("int8"))

    for name, cfg in train_params["models"].items():
        model = build_model(name, cfg, random_state=42)
        model.fit(X, y)
        probs = model.predict_proba(X)[:, 1]
        assert probs.shape == (120,)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
