"""Tests for PySpark sales analytics."""

from datetime import date
from decimal import Decimal

from pyspark.sql import SparkSession

from src.spark_analytics import SalesAnalytics


def test_sales_analytics_aggregations_and_monthly_growth() -> None:
    """Sales reports should aggregate revenue and compare adjacent months."""
    analytics = SalesAnalytics()
    spark = analytics.create_spark_session()
    try:
        orders = spark.createDataFrame(
            [
                ("O1", "C1", "P1", 2, date(2025, 1, 10)),
                ("O2", "C1", "P2", 2, date(2025, 2, 10)),
                ("O3", "C2", "P1", 1, date(2025, 4, 10)),
            ],
            ["order_id", "customer_id", "product_id", "quantity", "order_date"],
        )
        products = spark.createDataFrame(
            [
                ("P1", "Electronics", Decimal("10.00")),
                ("P2", "Books", Decimal("5.00")),
            ],
            ["product_id", "category", "price"],
        )

        assert spark.conf.get("spark.sql.adaptive.enabled") == "true"
        assert spark.conf.get("spark.driver.memory") == "4g"
        assert spark.conf.get("spark.executor.memory") == "4g"
        assert spark.conf.get("spark.serializer") == (
            "org.apache.spark.serializer.KryoSerializer"
        )
        assert spark.sparkContext.master == "local[*]"

        top_customers = analytics.top_customers_by_revenue(orders, products, n=1)
        assert top_customers.first().asDict() == {
            "customer_id": "C1",
            "total_spend": Decimal("30.00"),
        }

        categories = {
            row["category"]: row.asDict()
            for row in analytics.sales_by_category(orders, products).collect()
        }
        assert categories["Electronics"]["revenue"] == Decimal("30.00")
        assert categories["Electronics"]["units_sold"] == 3
        assert categories["Books"]["revenue"] == Decimal("10.00")

        months = analytics.monthly_trends(orders, products).collect()
        assert len(months) == 4
        assert months[0]["revenue"] == Decimal("20.00")
        assert months[0]["revenue_growth_pct"] is None
        assert months[1]["revenue_growth_pct"] == -50.0
        assert months[2]["revenue"] == 0.0
        assert months[2]["revenue_growth_pct"] == -100.0
        assert months[3]["revenue_growth_pct"] is None
    finally:
        spark.stop()
