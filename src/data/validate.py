"""Data quality gate: validate dataset against Great Expectations contract."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd

from src.utils.config import load_params, setup_logging

logger = setup_logging(__name__)


def build_expectation_suite(
    context: Any,
    cfg: dict[str, Any],
    suite_name: str = "nyc_taxi_quality_contract",
) -> gx.ExpectationSuite:
    """Create Great Expectations suite using bounds from cleaning config."""
    suite = context.suites.add(gx.ExpectationSuite(name=suite_name))

    for col in (
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "passenger_count",
        "trip_distance",
        "fare_amount",
    ):
        suite.add_expectation(gxe.ExpectColumnValuesToNotBeNull(column=col))

    between_rules = [
        ("passenger_count", cfg["passenger_count_min"], cfg["passenger_count_max"]),
        ("trip_distance", cfg["trip_distance_min"], cfg["trip_distance_max"]),
        ("fare_amount", cfg["fare_amount_min"], cfg["fare_amount_max"]),
        ("pickup_longitude", cfg["pickup_lon_min"], cfg["pickup_lon_max"]),
        ("pickup_latitude", cfg["pickup_lat_min"], cfg["pickup_lat_max"]),
        ("dropoff_longitude", cfg["dropoff_lon_min"], cfg["dropoff_lon_max"]),
        ("dropoff_latitude", cfg["dropoff_lat_min"], cfg["dropoff_lat_max"]),
        ("duration_min", cfg["duration_min_low"], cfg["duration_min_high"]),
        ("speed_kmh", cfg["speed_kmh_min"], cfg["speed_kmh_max"]),
    ]
    for col, min_val, max_val in between_rules:
        suite.add_expectation(
            gxe.ExpectColumnValuesToBeBetween(column=col, min_value=min_val, max_value=max_val)
        )

    suite.add_expectation(
        gxe.ExpectColumnValuesToBeInSet(column="payment_type", value_set=cfg["valid_payment_types"])
    )
    suite.add_expectation(
        gxe.ExpectColumnValuesToBeInSet(column="VendorID", value_set=cfg["valid_vendor_ids"])
    )
    return suite


def validate_dataframe(
    df: pd.DataFrame,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run Great Expectations validation on a DataFrame and return a structured summary."""
    context = gx.get_context(mode="ephemeral")
    source = context.data_sources.add_pandas("taxi_source")
    asset = source.add_dataframe_asset("taxi_asset")
    batch_def = asset.add_batch_definition_whole_dataframe("taxi_batch_def")

    suite = build_expectation_suite(context, cfg)
    validation_def = context.validation_definitions.add(
        gx.ValidationDefinition(name="taxi_validation_def", data=batch_def, suite=suite)
    )

    res = validation_def.run(batch_parameters={"dataframe": df})
    details = []
    for item in res.results:
        details.append(
            {
                "column": item.expectation_config.kwargs.get("column", "table"),
                "expectation": item.expectation_config.type,
                "success": bool(item.success),
                "unexpected_count": int(item.result.get("unexpected_count", 0) or 0),
                "unexpected_percent": round(float(item.result.get("unexpected_percent", 0.0) or 0.0), 4),
            }
        )

    passed = sum(1 for d in details if d["success"])
    return {
        "success": bool(res.success),
        "rows_checked": int(len(df)),
        "total_expectations": len(details),
        "passed_expectations": passed,
        "failed_expectations": len(details) - passed,
        "results": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate cleaned NYC Taxi dataset.")
    parser.add_argument("--params", default="params.yaml", help="Path to params.yaml")
    args = parser.parse_args()

    all_params = load_params(args.params)
    val_cfg = all_params["validation"]
    clean_cfg = all_params["cleaning"]

    input_path = Path(val_cfg["input_path"])
    logger.info("Running Great Expectations validation on %s", input_path)
    df = pd.read_parquet(input_path)

    summary = validate_dataframe(df, clean_cfg)

    report_path = Path(val_cfg["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    logger.info(
        "Validation %s: %d/%d expectations passed (%s rows) -> %s",
        "PASSED" if summary["success"] else "FAILED",
        summary["passed_expectations"],
        summary["total_expectations"],
        f"{summary['rows_checked']:,}",
        report_path,
    )

    if not summary["success"]:
        logger.error("Data quality gate blocked the dataset!")
        sys.exit(1)


if __name__ == "__main__":
    main()
