"""Data cleaning stage: compute trip physics and filter anomalies based on EDA contract."""

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.config import load_params, setup_logging

logger = setup_logging(__name__)


def compute_trip_physics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute duration_min and speed_kmh safely without mutating caller DataFrame."""
    out = df.copy()
    pickup_dt = pd.to_datetime(out["tpep_pickup_datetime"])
    dropoff_dt = pd.to_datetime(out["tpep_dropoff_datetime"])
    out["duration_min"] = ((dropoff_dt - pickup_dt).dt.total_seconds() / 60.0).astype("float32")

    safe_duration = out["duration_min"].where(out["duration_min"] > 0, np.nan)
    out["speed_kmh"] = ((out["trip_distance"] * 1.60934) / (safe_duration / 60.0)).astype("float32")
    return out


def clean_taxi_dataframe(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Filter out invalid and anomalous taxi trip records according to cfg bounds."""
    df_phys = compute_trip_physics(df)

    mask = (
        df_phys["tpep_pickup_datetime"].notna()
        & df_phys["tpep_dropoff_datetime"].notna()
        & df_phys["passenger_count"].between(cfg["passenger_count_min"], cfg["passenger_count_max"])
        & df_phys["trip_distance"].between(cfg["trip_distance_min"], cfg["trip_distance_max"])
        & df_phys["fare_amount"].between(cfg["fare_amount_min"], cfg["fare_amount_max"])
        & df_phys["pickup_longitude"].between(cfg["pickup_lon_min"], cfg["pickup_lon_max"])
        & df_phys["pickup_latitude"].between(cfg["pickup_lat_min"], cfg["pickup_lat_max"])
        & df_phys["dropoff_longitude"].between(cfg["dropoff_lon_min"], cfg["dropoff_lon_max"])
        & df_phys["dropoff_latitude"].between(cfg["dropoff_lat_min"], cfg["dropoff_lat_max"])
        & df_phys["duration_min"].between(cfg["duration_min_low"], cfg["duration_min_high"])
        & df_phys["speed_kmh"].between(cfg["speed_kmh_min"], cfg["speed_kmh_max"])
        & df_phys["VendorID"].isin(cfg["valid_vendor_ids"])
        & df_phys["payment_type"].isin(cfg["valid_payment_types"])
    )
    return df_phys.loc[mask].reset_index(drop=True)


def run_cleaning(input_path: str | Path, output_path: str | Path, cfg: dict[str, Any]) -> pd.DataFrame:
    """Load interim sample Parquet, apply cleaning filters, and write cleaned Parquet."""
    df_raw = pd.read_parquet(input_path)
    df_clean = clean_taxi_dataframe(df_raw, cfg)

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_parquet(out_file, index=False)

    removed = len(df_raw) - len(df_clean)
    removed_pct = (removed / len(df_raw) * 100.0) if len(df_raw) else 0.0
    logger.info(
        "Cleaned dataset: kept %s / %s rows (filtered %s, %.2f%%) -> %s",
        f"{len(df_clean):,}",
        f"{len(df_raw):,}",
        f"{removed:,}",
        removed_pct,
        out_file,
    )
    return df_clean


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean NYC Taxi dataset.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    cfg = load_params(args.params)["cleaning"]
    run_cleaning(
        input_path=cfg["input_path"],
        output_path=cfg["output_path"],
        cfg=cfg,
    )


if __name__ == "__main__":
    main()
