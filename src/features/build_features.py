"""Feature engineering and train/test splitting stage."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import load_params, setup_logging

logger = setup_logging(__name__)

EARTH_RADIUS_KM = 6371.0


def haversine_km(
    lon1: pd.Series | np.ndarray,
    lat1: pd.Series | np.ndarray,
    lon2: pd.Series | np.ndarray,
    lat2: pd.Series | np.ndarray,
) -> np.ndarray:
    """Compute great-circle distance in kilometers between coordinate pairs."""
    lon1_r, lat1_r, lon2_r, lat2_r = np.radians([lon1, lat1, lon2, lat2])
    dlon = lon2_r - lon1_r
    dlat = lat2_r - lat1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return (2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))).astype("float32")


def engineer_features(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Create pre-trip features and target, excluding data-leakage and redundant columns."""
    out = df.copy()
    pickup_dt = pd.to_datetime(out["tpep_pickup_datetime"])

    out["haversine_dist"] = haversine_km(
        out["pickup_longitude"],
        out["pickup_latitude"],
        out["dropoff_longitude"],
        out["dropoff_latitude"],
    )
    out["pickup_hour"] = pickup_dt.dt.hour.astype("int8")
    out["pickup_dayofweek"] = pickup_dt.dt.dayofweek.astype("int8")
    out["is_weekend"] = (out["pickup_dayofweek"] >= 5).astype("int8")

    rush_hours = set(cfg["rush_hours_morning"]) | set(cfg["rush_hours_evening"])
    out["is_rush_hour"] = out["pickup_hour"].isin(rush_hours).astype("int8")

    target_col = cfg["target_column"]
    out[target_col] = (out["duration_min"] > cfg["long_trip_threshold_min"]).astype("int8")

    selected_cols = list(cfg["feature_columns"]) + [target_col]
    return out[selected_cols]


def split_and_save(df_features: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified split into train/test datasets and save as Parquet."""
    target_col = cfg["target_column"]
    train_df, test_df = train_test_split(
        df_features,
        test_size=cfg["test_size"],
        random_state=cfg["random_state"],
        stratify=df_features[target_col],
    )

    train_path = Path(cfg["train_output_path"])
    test_path = Path(cfg["test_output_path"])
    train_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    pos_rate = float(df_features[target_col].mean() * 100.0)
    logger.info(
        "Built %d features | positive class (%s): %.2f%% | train=%s, test=%s",
        len(cfg["feature_columns"]),
        target_col,
        pos_rate,
        f"{len(train_df):,}",
        f"{len(test_df):,}",
    )
    return train_df, test_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build ML features and train/test split.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    cfg = load_params(args.params)["features"]
    df_clean = pd.read_parquet(cfg["input_path"])
    df_features = engineer_features(df_clean, cfg)
    split_and_save(df_features, cfg)


if __name__ == "__main__":
    main()
