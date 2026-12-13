"""Data ingestion stage: load raw NYC Taxi CSV with memory downcasting and save as Parquet."""

import argparse
import time
from pathlib import Path

import pandas as pd

from src.utils.config import load_params, setup_logging

logger = setup_logging(__name__)

TAXI_DTYPES: dict[str, str] = {
    "VendorID": "int8",
    "passenger_count": "int8",
    "trip_distance": "float32",
    "pickup_longitude": "float32",
    "pickup_latitude": "float32",
    "RatecodeID": "int8",
    "store_and_fwd_flag": "str",
    "dropoff_longitude": "float32",
    "dropoff_latitude": "float32",
    "payment_type": "int8",
    "fare_amount": "float32",
    "extra": "float32",
    "mta_tax": "float32",
    "tip_amount": "float32",
    "tolls_amount": "float32",
    "improvement_surcharge": "float32",
    "total_amount": "float32",
}


def ingest_raw_data(
    raw_path: str | Path,
    output_path: str | Path,
    sample_size: int | None = None,
) -> pd.DataFrame:
    """Read raw CSV with optimized dtypes, parse timestamps, and write Parquet."""
    raw_file = Path(raw_path)
    if not raw_file.exists():
        raise FileNotFoundError(f"Raw dataset not found: {raw_file}")

    t0 = time.perf_counter()
    logger.info("Loading raw CSV from %s (sample_size=%s)", raw_file, sample_size)
    df = pd.read_csv(raw_file, nrows=sample_size, dtype=TAXI_DTYPES)

    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"])
    df["tpep_dropoff_datetime"] = pd.to_datetime(df["tpep_dropoff_datetime"])

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_file, index=False)

    elapsed = time.perf_counter() - t0
    mem_mb = df.memory_usage(deep=True).sum() / (1024**2)
    logger.info(
        "Ingested %s rows (%.1f MB in RAM) -> %s in %.2fs",
        f"{len(df):,}",
        mem_mb,
        out_file,
        elapsed,
    )
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw NYC Taxi CSV to Parquet.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    params = load_params(args.params)["ingest"]
    ingest_raw_data(
        raw_path=params["raw_path"],
        output_path=params["output_path"],
        sample_size=params.get("sample_size"),
    )


if __name__ == "__main__":
    main()
