"""Generate synthetic e-commerce data as pandas DataFrames."""

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from faker import Faker
from tqdm import tqdm

from src.config import DEFAULT_SETTINGS, Settings

LOGGER: logging.Logger = logging.getLogger(__name__)

PRODUCT_CATEGORIES: tuple[str, ...] = (
    "Electronics",
    "Clothing",
    "Home",
    "Sports",
    "Books",
)
_ORDER_BATCH_SIZE: int = 100_000


class SyntheticDataGenerator:
    """Create reproducible synthetic customers, products, and orders."""

    def __init__(self, seed: int | None = 42) -> None:
        """Initialize Faker and NumPy random generators with an optional seed."""
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.fake: Faker = Faker()
        if seed is not None:
            self.fake.seed_instance(seed)

    def generate_customers(self, n_customers: int = 100_000) -> pd.DataFrame:
        """Generate customers with demographic and registration-date fields."""
        if n_customers < 1:
            raise ValueError("n_customers must be at least 1")

        ages = np.clip(
            np.rint(self.rng.normal(loc=35, scale=12, size=n_customers)),
            18,
            90,
        ).astype(np.int8)
        customer_ids: list[str] = []
        names: list[str] = []
        emails: list[str] = []
        cities: list[str] = []
        countries: list[str] = []
        registration_dates: list[str] = []

        for index in tqdm(
            range(1, n_customers + 1), desc="Generating customers", unit="customer"
        ):
            customer_ids.append(f"CUST-{index:06d}")
            names.append(self.fake.name())
            emails.append(self.fake.unique.email())
            cities.append(self.fake.city())
            countries.append(self.fake.country())
            registration_dates.append(
                self.fake.date_between(
                    start_date=date(2018, 1, 1), end_date=date.today()
                ).isoformat()
            )

        customers = pd.DataFrame(
            {
                "customer_id": customer_ids,
                "name": names,
                "email": emails,
                "age": ages,
                "city": cities,
                "country": countries,
                "registration_date": registration_dates,
            }
        )
        LOGGER.info("Generated %d customers", len(customers))
        return customers

    def generate_products(self, n_products: int = 10_000) -> pd.DataFrame:
        """Generate products with category, price, stock, and rating fields."""
        if n_products < 1:
            raise ValueError("n_products must be at least 1")

        product_ids: list[str] = []
        names: list[str] = []
        for index in tqdm(
            range(1, n_products + 1), desc="Generating products", unit="product"
        ):
            product_ids.append(f"PROD-{index:05d}")
            names.append(f"{self.fake.word().title()} {self.fake.word().title()}")

        products = pd.DataFrame(
            {
                "product_id": product_ids,
                "name": names,
                "category": self.rng.choice(
                    PRODUCT_CATEGORIES, size=n_products
                ),
                "price": np.round(self.rng.uniform(10.0, 500.0, n_products), 2),
                "stock": self.rng.integers(0, 1_001, size=n_products),
                "rating": self.rng.integers(1, 6, size=n_products),
            }
        )
        LOGGER.info("Generated %d products", len(products))
        return products

    def generate_orders(
        self,
        customers: pd.DataFrame,
        products: pd.DataFrame,
        n_orders: int = 1_000_000,
    ) -> pd.DataFrame:
        """Generate orders with a Pareto-weighted 80/20 customer split.

        The highest-weighted 20% of customers receive 80% of orders. Pareto
        weights determine customer order probabilities within each group.
        """
        if n_orders < 1:
            raise ValueError("n_orders must be at least 1")
        if customers.empty or "customer_id" not in customers.columns:
            raise ValueError("customers must contain at least one customer_id")
        if products.empty or "product_id" not in products.columns:
            raise ValueError("products must contain at least one product_id")

        customer_ids = customers["customer_id"].to_numpy()
        product_ids = products["product_id"].to_numpy()
        n_customers = len(customer_ids)
        top_customer_count = max(1, int(np.ceil(n_customers * 0.2)))

        customer_weights = self.rng.pareto(a=1.5, size=n_customers) + 1.0
        ranked_indices = np.argsort(customer_weights)[::-1]
        top_indices = ranked_indices[:top_customer_count]
        remaining_indices = ranked_indices[top_customer_count:]
        top_order_count = min(n_orders, int(round(n_orders * 0.8)))
        remaining_order_count = n_orders - top_order_count

        sampled_customer_indices = self.rng.choice(
            top_indices,
            size=top_order_count,
            replace=True,
            p=customer_weights[top_indices] / customer_weights[top_indices].sum(),
        )
        if remaining_order_count:
            fallback_indices = remaining_indices if remaining_indices.size else top_indices
            fallback_weights = customer_weights[fallback_indices]
            remaining_customer_indices = self.rng.choice(
                fallback_indices,
                size=remaining_order_count,
                replace=True,
                p=fallback_weights / fallback_weights.sum(),
            )
            sampled_customer_indices = np.concatenate(
                (sampled_customer_indices, remaining_customer_indices)
            )
        self.rng.shuffle(sampled_customer_indices)

        sampled_product_ids = np.empty(n_orders, dtype=object)
        quantities = np.empty(n_orders, dtype=np.int8)
        order_dates = np.empty(n_orders, dtype="datetime64[D]")
        first_date = np.datetime64("2022-01-01", "D")
        today = np.datetime64(date.today(), "D")
        day_count = int((today - first_date).astype(np.int64)) + 1

        batch_starts = range(0, n_orders, _ORDER_BATCH_SIZE)
        for batch_start in tqdm(
            batch_starts, desc="Generating orders", unit="batch"
        ):
            batch_end = min(batch_start + _ORDER_BATCH_SIZE, n_orders)
            batch_size = batch_end - batch_start
            sampled_product_ids[batch_start:batch_end] = self.rng.choice(
                product_ids, size=batch_size, replace=True
            )
            quantities[batch_start:batch_end] = self.rng.integers(
                1, 11, size=batch_size
            )
            order_dates[batch_start:batch_end] = first_date + self.rng.integers(
                0, day_count, size=batch_size
            ).astype("timedelta64[D]")

        orders = pd.DataFrame(
            {
                "order_id": [
                    f"ORD-{index:09d}" for index in range(1, n_orders + 1)
                ],
                "customer_id": customer_ids[sampled_customer_indices],
                "product_id": sampled_product_ids,
                "quantity": quantities,
                "order_date": pd.to_datetime(order_dates),
            }
        )
        LOGGER.info("Generated %d orders", len(orders))
        return orders

    def generate_all(
        self,
        n_customers: int = 100_000,
        n_products: int = 10_000,
        n_orders: int = 1_000_000,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Generate and return customer, product, and order DataFrames."""
        customers = self.generate_customers(n_customers)
        products = self.generate_products(n_products)
        orders = self.generate_orders(customers, products, n_orders)
        return customers, products, orders


def generate_data(settings: Settings = DEFAULT_SETTINGS) -> dict[str, Path]:
    """Generate configured data and save the three DataFrames as raw CSV files."""
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    generator = SyntheticDataGenerator(seed=settings.random_seed)
    customers, products, orders = generator.generate_all(
        n_customers=settings.customer_count,
        n_products=settings.product_count,
        n_orders=settings.order_count,
    )

    output_frames = {
        "customers": (customers, settings.customers_file),
        "products": (products, settings.products_file),
        "orders": (orders, settings.orders_file),
    }
    for frame, path in output_frames.values():
        frame.to_csv(path, index=False)
        LOGGER.info("Wrote %d rows to %s", len(frame), path)
    return {name: path for name, (_, path) in output_frames.items()}


def main() -> None:
    """Generate configured CSV files and display progress in the terminal."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    generate_data()


if __name__ == "__main__":
    main()
