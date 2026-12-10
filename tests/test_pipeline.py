"""Unit tests for NYC Taxi modular data pipeline."""

import pandas as pd
import pytest

from src.data.clean import clean_taxi_dataframe
from src.features.build_features import engineer_features, haversine_km
from src.utils.config import load_params


@pytest.fixture
def pipeline_params() -> dict:
    return load_params("params.yaml")


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "VendorID": [1, 2, 1, 1],
            "tpep_pickup_datetime": [
                "2016-01-15 08:15:00",  # valid, rush hour, weekday
                "2016-01-16 12:00:00",  # valid, weekend, long trip (>30 min)
                "2016-01-15 09:00:00",  # invalid GPS (0, 0)
                "2016-01-15 10:00:00",  # invalid negative fare
            ],
            "tpep_dropoff_datetime": [
                "2016-01-15 08:27:00",  # 12 min
                "2016-01-16 12:45:00",  # 45 min
                "2016-01-15 09:10:00",  # 10 min
                "2016-01-15 10:15:00",  # 15 min
            ],
            "passenger_count": [1, 2, 1, 1],
            "trip_distance": [2.5, 12.0, 1.5, 2.0],
            "pickup_longitude": [-73.98, -73.78, 0.0, -73.99],
            "pickup_latitude": [40.75, 40.64, 0.0, 40.74],
            "RatecodeID": [1, 2, 1, 1],
            "dropoff_longitude": [-73.95, -73.98, -73.96, -73.97],
            "dropoff_latitude": [40.77, 40.75, 40.76, 40.75],
            "payment_type": [1, 1, 1, 1],
            "fare_amount": [12.0, 52.0, 10.0, -5.0],
            "tip_amount": [2.0, 10.0, 0.0, 0.0],
            "total_amount": [14.5, 62.5, 10.5, -5.0],
        }
    )


def test_clean_taxi_dataframe_filters_anomalies(pipeline_params: dict) -> None:
    df_raw = _make_sample_df()
    df_clean = clean_taxi_dataframe(df_raw, pipeline_params["cleaning"])

    assert len(df_clean) == 2
    assert (df_clean["duration_min"] >= 1.0).all()
    assert (df_clean["fare_amount"] >= 2.5).all()


def test_engineer_features_excludes_leakage_and_builds_target(pipeline_params: dict) -> None:
    df_raw = _make_sample_df()
    df_clean = clean_taxi_dataframe(df_raw, pipeline_params["cleaning"])
    df_feat = engineer_features(df_clean, pipeline_params["features"])

    expected_cols = set(pipeline_params["features"]["feature_columns"]) | {"is_long_trip"}
    assert set(df_feat.columns) == expected_cols

    # Leakage and redundant columns must not be present
    for forbidden in ("fare_amount", "tip_amount", "total_amount", "duration_min", "speed_kmh", "trip_distance"):
        assert forbidden not in df_feat.columns

    assert df_feat["is_long_trip"].tolist() == [0, 1]
    assert df_feat["is_rush_hour"].tolist() == [1, 0]
    assert df_feat["is_weekend"].tolist() == [0, 1]


def test_haversine_km_positive_distance() -> None:
    dist = haversine_km(
        pd.Series([-73.9855]),
        pd.Series([40.7580]),
        pd.Series([-73.7781]),
        pd.Series([40.6413]),
    )
    # Times Square to JFK is roughly 20-23 km
    assert 18.0 < float(dist[0]) < 25.0
