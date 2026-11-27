"""Load generated Parquet datasets and display Spark sales analytics."""

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

from pyspark.sql import DataFrame, SparkSession

from src import config
from src.spark_analytics import SalesAnalytics

LOGGER: logging.Logger = logging.getLogger(__name__)
_Result = TypeVar("_Result")


def _time_operation(name: str, operation: Callable[[], _Result]) -> _Result:
    """Run an operation, print its duration, and return its result."""
    started_at = time.perf_counter()
    try:
        return operation()
    finally:
        print(f"{name}: {time.perf_counter() - started_at:.2f} seconds")


def _show_timed(name: str, operation: Callable[[], DataFrame]) -> None:
    """Run a DataFrame analysis, display its result, and print its duration."""
    started_at = time.perf_counter()
    try:
        operation().show()
    finally:
        print(f"{name}: {time.perf_counter() - started_at:.2f} seconds")


def run_analytics(settings: config.Settings = config.DEFAULT_SETTINGS) -> None:
    """Load configured Parquet files, show each report, and stop Spark."""
    analytics = SalesAnalytics()
    spark: SparkSession | None = None
    try:
        spark = _time_operation("Create Spark session", analytics.create_spark_session)
        customers = _time_operation(
            "Load customers",
            lambda: analytics.load_parquet(settings.customers_parquet_file),
        )
        products = _time_operation(
            "Load products",
            lambda: analytics.load_parquet(settings.products_parquet_file),
        )
        orders = _time_operation(
            "Load orders",
            lambda: analytics.load_parquet(settings.orders_parquet_file),
        )

        _show_timed(
            "Top customers by revenue",
            lambda: analytics.top_customers_by_revenue(orders, products),
        )
        _show_timed(
            "Sales by category",
            lambda: analytics.sales_by_category(orders, products),
        )
        _show_timed(
            "Monthly trends",
            lambda: analytics.monthly_trends(orders, products),
        )
    finally:
        if spark is not None:
            _time_operation("Stop Spark session", spark.stop)


def main() -> None:
    """Configure logging and run the analytics script."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        run_analytics()
    except Exception:
        LOGGER.exception("Sales analytics failed")
        raise


if __name__ == "__main__":
    main()
