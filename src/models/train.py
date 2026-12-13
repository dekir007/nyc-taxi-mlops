"""Baseline model training, evaluation, and MLflow experiment tracking."""

import argparse
import inspect
import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.config import load_params, setup_logging

logger = setup_logging(__name__)


def build_model(model_name: str, model_cfg: dict[str, Any], random_state: int) -> Any:
    """Construct an sklearn estimator or pipeline by name."""
    if model_name == "dummy":
        return DummyClassifier(strategy=model_cfg.get("strategy", "most_frequent"))

    if model_name == "logreg":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=float(model_cfg.get("C", 1.0)),
                        max_iter=int(model_cfg.get("max_iter", 300)),
                        class_weight=model_cfg.get("class_weight", "balanced"),
                        random_state=random_state,
                    ),
                ),
            ]
        )

    if model_name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=int(model_cfg.get("max_iter", 150)),
            learning_rate=float(model_cfg.get("learning_rate", 0.1)),
            max_depth=int(model_cfg.get("max_depth", 6)),
            class_weight=model_cfg.get("class_weight", "balanced"),
            random_state=random_state,
        )

    raise ValueError(f"Unknown model: {model_name}")


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute classification and probability-error metrics."""
    rmse_prob = float(np.sqrt(np.mean((y_true - y_prob) ** 2)))
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "rmse_prob": round(rmse_prob, 4),
    }


def save_model_plot(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    out_path: Path,
) -> Path:
    """Save ROC curve, PR curve, and confusion matrix for a single model."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=180)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    axes[0].plot(fpr, tpr, lw=2, label=f"ROC-AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set_title(f"{model_name}: ROC-кривая")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    axes[1].plot(rec, prec, lw=2, color="#2980b9", label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].set_title(f"{model_name}: Precision-Recall")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["<=30 мин", ">30 мин"]).plot(
        ax=axes[2], colorbar=False, values_format="d"
    )
    axes[2].set_title(f"{model_name}: Матрица ошибок")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def save_comparison_plot(
    curves_data: dict[str, tuple[np.ndarray, np.ndarray]],
    metrics_summary: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Save combined ROC/PR curves and metric comparison bar chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), dpi=200)

    for name, (y_true, y_prob) in curves_data.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc_val = roc_auc_score(y_true, y_prob)
        axes[0].plot(fpr, tpr, lw=2, label=f"{name} ({auc_val:.3f})")

        prec, rec, _ = precision_recall_curve(y_true, y_prob)
        ap_val = average_precision_score(y_true, y_prob)
        axes[1].plot(rec, prec, lw=2, label=f"{name} ({ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "--", color="gray", lw=1)
    axes[0].set_title("ROC-кривые базовых моделей")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Precision-Recall кривые")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    df_m = pd.DataFrame(metrics_summary)
    x = np.arange(len(df_m))
    w = 0.25
    axes[2].bar(x - w, df_m["roc_auc"], width=w, label="ROC-AUC", color="#2980b9")
    axes[2].bar(x, df_m["pr_auc"], width=w, label="PR-AUC", color="#27ae60")
    axes[2].bar(x + w, df_m["f1"], width=w, label="F1-score", color="#e67e22")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(df_m["model"])
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Сравнение ключевых метрик")
    axes[2].legend(loc="upper left")
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def _log_sklearn_model(model: Any, input_example: pd.DataFrame) -> None:
    """Log sklearn model compatibly across MLflow 2.x and 3.x."""
    sig = inspect.signature(mlflow.sklearn.log_model)
    kwargs: dict[str, Any] = {"input_example": input_example}
    if "skops_trusted_types" in sig.parameters:
        kwargs["skops_trusted_types"] = [
            "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"
        ]
    if "name" in sig.parameters:
        mlflow.sklearn.log_model(model, name="model", **kwargs)
    else:
        mlflow.sklearn.log_model(model, artifact_path="model", **kwargs)


def train_and_log_all(cfg: dict[str, Any]) -> dict[str, Any]:
    """Train all configured baseline models, log to MLflow, and save best model."""
    train_df = pd.read_parquet(cfg["train_path"])
    test_df = pd.read_parquet(cfg["test_path"])
    target_col = cfg["target_column"]

    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col].to_numpy()
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col].to_numpy()

    mlflow.set_tracking_uri(cfg["mlflow_tracking_uri"])
    mlflow.set_experiment(cfg["experiment_name"])

    plots_dir = Path(cfg.get("plots_dir", "lr4/figures"))
    random_state = int(cfg.get("random_state", 42))

    results: list[dict[str, Any]] = []
    curves_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    best_model_name = ""
    best_model_obj = None
    best_roc_auc = -1.0

    for model_name, model_cfg in cfg["models"].items():
        logger.info("Training baseline model: %s", model_name)
        t0 = time.perf_counter()
        model = build_model(model_name, model_cfg, random_state=random_state)
        model.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 2)

        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = model.predict(X_test)
        metrics = evaluate_predictions(y_test, y_prob, y_pred)
        metrics["train_time_sec"] = train_sec
        curves_data[model_name] = (y_test, y_prob)

        plot_path = save_model_plot(
            model_name, y_test, y_prob, y_pred, plots_dir / f"eval_{model_name}.png"
        )

        with mlflow.start_run(run_name=f"baseline_{model_name}") as run:
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("train_rows", len(X_train))
            mlflow.log_param("test_rows", len(X_test))
            mlflow.log_param("n_features", X_train.shape[1])
            for k, v in model_cfg.items():
                mlflow.log_param(k, v)

            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(plot_path), artifact_path="plots")
            _log_sklearn_model(model, X_train.iloc[:5])

            run_id = run.info.run_id

        entry = {"model": model_name, "mlflow_run_id": run_id, **metrics}
        results.append(entry)
        logger.info(
            "Model %s | ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | RMSE=%.4f | Acc=%.4f (%.2fs)",
            model_name,
            metrics["roc_auc"],
            metrics["pr_auc"],
            metrics["f1"],
            metrics["rmse_prob"],
            metrics["accuracy"],
            train_sec,
        )

        if metrics["roc_auc"] > best_roc_auc:
            best_roc_auc = metrics["roc_auc"]
            best_model_name = model_name
            best_model_obj = model

    comparison_plot = save_comparison_plot(
        curves_data, results, plots_dir / "01_baseline_models_comparison.png"
    )
    logger.info("Saved comparison plot -> %s", comparison_plot)

    model_out = Path(cfg["model_output_path"])
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model_obj, model_out)
    logger.info("Saved best model (%s, ROC-AUC=%.4f) -> %s", best_model_name, best_roc_auc, model_out)

    summary = {
        "experiment_name": cfg["experiment_name"],
        "mlflow_tracking_uri": cfg["mlflow_tracking_uri"],
        "best_model": best_model_name,
        "best_roc_auc": best_roc_auc,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "models": results,
    }

    metrics_out = Path(cfg["metrics_output_path"])
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    with metrics_out.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline models and log to MLflow.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    cfg = load_params(args.params)["train"]
    train_and_log_all(cfg)


if __name__ == "__main__":
    main()
