"""Tests for synthetic e-commerce data generation."""

import csv
from pathlib import Path

from src.config import Settings
from src.data_generator import SyntheticDataGenerator, generate_data


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Read a CSV file into a list of dictionaries."""
    with path.open(newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def test_generate_data_writes_expected_rows_and_valid_references(tmp_path: Path) -> None:
    """Generated CSVs should have requested row counts and valid foreign keys."""
    settings = Settings(
        root_dir=tmp_path,
        random_seed=7,
        customer_count=3,
        product_count=2,
        order_count=8,
    )

    output_files = generate_data(settings)
    customers = _read_csv(output_files["customers"])
    products = _read_csv(output_files["products"])
    orders = _read_csv(output_files["orders"])
    customer_ids = {row["customer_id"] for row in customers}
    product_ids = {row["product_id"] for row in products}

    assert len(customers) == 3
    assert len(products) == 2
    assert len({row["order_id"] for row in orders}) == 8
    assert all(row["customer_id"] in customer_ids for row in orders)
    assert all(row["product_id"] in product_ids for row in orders)


def test_generate_data_is_repeatable_for_the_same_seed(tmp_path: Path) -> None:
    """Using the same seed and counts should generate identical CSV contents."""
    first_settings = Settings(
        root_dir=tmp_path / "first",
        random_seed=12,
        customer_count=2,
        product_count=2,
        order_count=3,
    )
    second_settings = Settings(
        root_dir=tmp_path / "second",
        random_seed=12,
        customer_count=2,
        product_count=2,
        order_count=3,
    )

    first_output = generate_data(first_settings)
    second_output = generate_data(second_settings)

    for key in first_output:
        assert first_output[key].read_bytes() == second_output[key].read_bytes()


def test_synthetic_generator_returns_required_columns_and_ranges() -> None:
    """DataFrames should have the requested fields and valid generated values."""
    generator = SyntheticDataGenerator(seed=23)
    customers, products, orders = generator.generate_all(
        n_customers=50,
        n_products=10,
        n_orders=1_000,
    )

    assert list(customers.columns) == [
        "customer_id",
        "name",
        "email",
        "age",
        "city",
        "country",
        "registration_date",
    ]
    assert list(products.columns) == [
        "product_id",
        "name",
        "category",
        "price",
        "stock",
        "rating",
    ]
    assert list(orders.columns) == [
        "order_id",
        "customer_id",
        "product_id",
        "quantity",
        "order_date",
    ]
    assert customers["age"].between(18, 90).all()
    assert products["category"].isin(
        {"Electronics", "Clothing", "Home", "Sports", "Books"}
    ).all()
    assert products["price"].between(10, 500).all()
    assert products["rating"].between(1, 5).all()
    assert orders["quantity"].between(1, 10).all()
    assert orders["customer_id"].isin(customers["customer_id"]).all()
    assert orders["product_id"].isin(products["product_id"]).all()


def test_pareto_distribution_assigns_at_least_eighty_percent_to_top_fifth() -> None:
    """The most-ordered fifth of customers should account for at least 80%."""
    generator = SyntheticDataGenerator(seed=31)
    customers = generator.generate_customers(n_customers=50)
    products = generator.generate_products(n_products=10)
    orders = generator.generate_orders(customers, products, n_orders=1_000)

    customer_order_counts = orders["customer_id"].value_counts()
    top_fifth_order_count = customer_order_counts.nlargest(10).sum()

    assert top_fifth_order_count >= 800
