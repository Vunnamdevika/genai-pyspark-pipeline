"""Analyze generated e-commerce data with PySpark."""

import csv
import logging
import os
from pathlib import Path
import sys

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import (
    DecimalType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.config import DEFAULT_SETTINGS, Settings

LOGGER: logging.Logger = logging.getLogger(__name__)


class SalesAnalytics:
    """Run e-commerce sales analysis with a local PySpark session."""

    def __init__(self) -> None:
        """Create an analytics helper without starting Spark eagerly."""
        self.spark: SparkSession | None = None

    def create_spark_session(self) -> SparkSession:
        """Create a configured local Spark session with 4 GB and Kryo serialization."""
        os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
        self.spark = (
            SparkSession.builder.appName("EcommerceSalesAnalytics")
            .master("local[*]")
            .config("spark.driver.memory", "4g")
            .config("spark.executor.memory", "4g")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .getOrCreate()
        )
        return self.spark

    def load_parquet(self, path: str | Path) -> DataFrame:
        """Load a Parquet dataset from a file or directory into a Spark DataFrame."""
        if self.spark is None:
            self.create_spark_session()
        if self.spark is None:
            raise RuntimeError("Spark session could not be created")
        LOGGER.info("Loading Parquet dataset from %s", path)
        return self.spark.read.parquet(str(path))

    def top_customers_by_revenue(
        self, orders_df: DataFrame, products_df: DataFrame, n: int = 10
    ) -> DataFrame:
        """Return the top N customers by summed order-line revenue."""
        if n < 1:
            raise ValueError("n must be at least 1")
        order_revenue = orders_df.join(
            products_df.select("product_id", "price"), on="product_id", how="inner"
        ).withColumn("revenue", F.col("price") * F.col("quantity"))
        return (
            order_revenue.groupBy("customer_id")
            .agg(F.sum("revenue").alias("total_spend"))
            .orderBy(F.desc("total_spend"), F.asc("customer_id"))
            .limit(n)
        )

    def sales_by_category(
        self, orders_df: DataFrame, products_df: DataFrame
    ) -> DataFrame:
        """Return revenue and units sold grouped by product category."""
        order_details = orders_df.join(
            products_df.select("product_id", "category", "price"),
            on="product_id",
            how="inner",
        ).withColumn("revenue", F.col("price") * F.col("quantity"))
        return order_details.groupBy("category").agg(
            F.sum("revenue").alias("revenue"),
            F.sum("quantity").alias("units_sold"),
        ).orderBy(F.desc("revenue"), F.asc("category"))

    def monthly_trends(
        self, orders_df: DataFrame, products_df: DataFrame
    ) -> DataFrame:
        """Return monthly revenue and growth percentage versus the prior month.

        Months with no orders are included with zero revenue so growth compares
        adjacent calendar months. Growth is null when there is no prior revenue
        or the prior month's revenue is zero.
        """
        order_details = orders_df.join(
            products_df.select("product_id", "price"), on="product_id", how="inner"
        ).withColumn("revenue", F.col("price") * F.col("quantity"))
        monthly_revenue = order_details.withColumn(
            "month", F.date_trunc("month", F.to_date("order_date"))
        ).groupBy("month").agg(F.sum("revenue").alias("revenue"))

        month_bounds = monthly_revenue.agg(
            F.min("month").alias("first_month"),
            F.max("month").alias("last_month"),
        )
        month_spine = month_bounds.select(
            F.explode(
                F.sequence(
                    F.col("first_month"),
                    F.col("last_month"),
                    F.expr("INTERVAL 1 MONTH"),
                )
            ).alias("month")
        )
        complete_months = (
            month_spine.join(monthly_revenue, on="month", how="left")
            .withColumn("revenue", F.coalesce(F.col("revenue"), F.lit(0.0)))
        )
        month_window = Window.orderBy("month")
        with_previous_month = complete_months.withColumn(
            "previous_month_revenue", F.lag("revenue").over(month_window)
        )
        return (
            with_previous_month.withColumn(
                "revenue_growth_pct",
                F.when(
                    F.col("previous_month_revenue").isNull()
                    | (F.col("previous_month_revenue") == 0),
                    F.lit(None).cast("double"),
                ).otherwise(
                    (
                        (F.col("revenue") - F.col("previous_month_revenue"))
                        / F.col("previous_month_revenue")
                        * 100.0
                    ).cast("double")
                ),
            )
            .select("month", "revenue", "previous_month_revenue", "revenue_growth_pct")
            .orderBy("month")
        )


CUSTOMER_SCHEMA: StructType = StructType(
    [
        StructField("customer_id", StringType(), nullable=False),
        StructField("name", StringType(), nullable=False),
        StructField("email", StringType(), nullable=False),
        StructField("age", IntegerType(), nullable=False),
        StructField("city", StringType(), nullable=False),
        StructField("country", StringType(), nullable=False),
        StructField("registration_date", StringType(), nullable=False),
    ]
)
PRODUCT_SCHEMA: StructType = StructType(
    [
        StructField("product_id", StringType(), nullable=False),
        StructField("name", StringType(), nullable=False),
        StructField("category", StringType(), nullable=False),
        StructField("price", DecimalType(10, 2), nullable=False),
        StructField("stock", IntegerType(), nullable=False),
        StructField("rating", IntegerType(), nullable=False),
    ]
)
ORDER_SCHEMA: StructType = StructType(
    [
        StructField("order_id", StringType(), nullable=False),
        StructField("customer_id", StringType(), nullable=False),
        StructField("product_id", StringType(), nullable=False),
        StructField("quantity", IntegerType(), nullable=False),
        StructField("order_date", StringType(), nullable=False),
    ]
)


def _read_csv(spark: SparkSession, path: Path, schema: StructType) -> DataFrame:
    """Read one headered CSV file with its supplied Spark schema."""
    return spark.read.option("header", True).schema(schema).csv(str(path))


def _read_inputs(
    spark: SparkSession, settings: Settings
) -> tuple[DataFrame, DataFrame, DataFrame]:
    """Read generated Parquet inputs, or CSV inputs when Parquet is unavailable."""
    parquet_files = (
        settings.customers_parquet_file,
        settings.products_parquet_file,
        settings.orders_parquet_file,
    )
    if all(path.is_file() for path in parquet_files):
        customers = spark.read.parquet(str(settings.customers_parquet_file))
        products = spark.read.parquet(str(settings.products_parquet_file))
        orders = spark.read.parquet(str(settings.orders_parquet_file))
        return customers, products, orders

    input_files = (
        settings.customers_file,
        settings.products_file,
        settings.orders_file,
    )
    missing_files = [str(path) for path in input_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Missing generated input file(s): " + ", ".join(missing_files)
        )

    customers = _read_csv(spark, settings.customers_file, CUSTOMER_SCHEMA)
    products = _read_csv(spark, settings.products_file, PRODUCT_SCHEMA)
    orders = _read_csv(spark, settings.orders_file, ORDER_SCHEMA).withColumn(
        "order_date", F.to_date("order_date", "yyyy-MM-dd")
    )
    return customers, products, orders


def _build_reports(
    customers: DataFrame, products: DataFrame, orders: DataFrame
) -> dict[str, DataFrame]:
    """Build the four revenue and sales summary reports."""
    order_details = (
        orders.join(
            products.select("product_id", "name", "category", "price"), "product_id"
        )
        .join(
            customers.select(
                "customer_id",
                F.col("name").alias("customer_name"),
                "email",
            ),
            "customer_id",
        )
        .withColumn(
            "revenue",
            (F.col("price") * F.col("quantity")).cast(DecimalType(12, 2)),
        )
    )

    return {
        "revenue_by_category": order_details.groupBy("category").agg(
            F.sum("revenue").alias("revenue"),
            F.sum("quantity").alias("units_sold"),
        ).orderBy(F.desc("revenue")),
        "top_products": order_details.groupBy("product_id", "name", "category").agg(
            F.sum("quantity").alias("units_sold"),
            F.sum("revenue").alias("revenue"),
        ).orderBy(F.desc("revenue")),
        "monthly_revenue": order_details.withColumn(
            "month", F.date_format("order_date", "yyyy-MM")
        ).groupBy("month").agg(
            F.countDistinct("order_id").alias("order_count"),
            F.sum("revenue").alias("revenue"),
        ).orderBy("month"),
        "top_customers": order_details.groupBy(
            "customer_id", "customer_name", "email"
        ).agg(
            F.countDistinct("order_id").alias("order_count"),
            F.sum("revenue").alias("revenue"),
        ).orderBy(F.desc("revenue")),
    }


def _write_report(report: DataFrame, output_path: Path) -> None:
    """Stream an aggregated Spark report to a single local CSV file."""
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=report.columns)
        writer.writeheader()
        writer.writerows(row.asDict() for row in report.toLocalIterator())


def run_analytics(settings: Settings = DEFAULT_SETTINGS) -> dict[str, Path]:
    """Run Spark analyses and return the CSV file path for each report."""
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    analytics = SalesAnalytics()
    spark = analytics.create_spark_session()
    try:
        customers, products, orders = _read_inputs(spark, settings)
        reports = _build_reports(customers, products, orders)
        output_paths: dict[str, Path] = {}
        for report_name, report in reports.items():
            output_path = settings.processed_dir / f"{report_name}.csv"
            _write_report(report, output_path)
            LOGGER.info("Wrote %s report to %s", report_name, output_path)
            output_paths[report_name] = output_path
        return output_paths
    finally:
        spark.stop()


def main() -> None:
    """Run the analytics job using the default project settings."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_analytics()


if __name__ == "__main__":
    main()
