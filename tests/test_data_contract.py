"""Data contract tests (Great Expectations from Lab 2) for CI pipeline."""

import pandas as pd
import pytest

from src.data.clean import clean_taxi_dataframe, compute_trip_physics
from src.data.validate import validate_dataframe
from src.features.build_features import engineer_features
from src.utils.config import load_params


@pytest.fixture
def params() -> dict:
    return load_params("params.yaml")


def _make_mixed_batch() -> pd.DataFrame:
    """Create a compact batch containing both valid NYC trips and Lab 2 anomaly types."""
    return pd.DataFrame(
        {
            "VendorID": [1, 2, 1, 1, 1, 2],
            "tpep_pickup_datetime": [
                "2016-01-15 08:15:00",  # valid short trip
                "2016-01-16 17:30:00",  # valid long trip (>30 min)
                "2016-01-15 09:00:00",  # GPS (0.0, 0.0)
                "2016-01-15 10:00:00",  # negative fare_amount
                "2016-01-15 11:00:00",  # zero trip_distance & zero duration
                "2016-01-15 12:00:00",  # invalid passenger_count = 0 & supersonic speed
            ],
            "tpep_dropoff_datetime": [
                "2016-01-15 08:27:00",
                "2016-01-16 18:15:00",
                "2016-01-15 09:10:00",
                "2016-01-15 10:15:00",
                "2016-01-15 11:00:00",
                "2016-01-15 12:01:00",
            ],
            "passenger_count": [1, 2, 1, 1, 1, 0],
            "trip_distance": [2.5, 12.0, 1.5, 2.0, 0.0, 20.0],
            "pickup_longitude": [-73.98, -73.78, 0.0, -73.99, -73.97, -73.98],
            "pickup_latitude": [40.75, 40.64, 0.0, 40.74, 40.76, 40.75],
            "RatecodeID": [1, 2, 1, 1, 1, 1],
            "dropoff_longitude": [-73.95, -73.98, -73.96, -73.97, -73.95, -73.90],
            "dropoff_latitude": [40.77, 40.75, 40.76, 40.75, 40.78, 40.80],
            "payment_type": [1, 1, 1, 1, 1, 2],
            "fare_amount": [12.0, 52.0, 10.0, -5.0, 2.5, 40.0],
            "tip_amount": [2.0, 10.0, 0.0, 0.0, 0.0, 5.0],
            "total_amount": [14.5, 62.5, 10.5, -5.0, 2.5, 45.5],
        }
    )


def test_data_contract_blocks_corrupted_batch(params: dict) -> None:
    df_raw = compute_trip_physics(_make_mixed_batch())
    summary = validate_dataframe(df_raw, params["cleaning"])

    assert summary["success"] is False
    assert summary["failed_expectations"] > 0
    assert summary["rows_checked"] == 6


def test_data_contract_passes_cleaned_batch(params: dict) -> None:
    df_clean = clean_taxi_dataframe(_make_mixed_batch(), params["cleaning"])
    summary = validate_dataframe(df_clean, params["cleaning"])

    assert len(df_clean) == 2
    assert summary["success"] is True
    assert summary["passed_expectations"] == 16
    assert summary["failed_expectations"] == 0


def test_end_to_end_mini_pipeline(params: dict) -> None:
    df_clean = clean_taxi_dataframe(_make_mixed_batch(), params["cleaning"])
    summary = validate_dataframe(df_clean, params["cleaning"])
    assert summary["success"] is True

    df_features = engineer_features(df_clean, params["features"])
    assert len(df_features) == 2
    assert df_features[params["features"]["target_column"]].tolist() == [0, 1]
