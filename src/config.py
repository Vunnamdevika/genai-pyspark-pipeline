"""Project paths and default synthetic-data generation settings."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    """Paths and sizes used by the e-commerce data pipeline."""

    root_dir: Path = PROJECT_ROOT
    random_seed: int = 42
    customer_count: int = 100_000
    product_count: int = 10_000
    order_count: int = 1_000_000

    @property
    def raw_dir(self) -> Path:
        """Return the directory containing generated input CSV files."""
        return self.root_dir / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        """Return the directory containing Spark analysis outputs."""
        return self.root_dir / "data" / "processed"

    @property
    def customers_file(self) -> Path:
        """Return the customer CSV path."""
        return self.raw_dir / "customers.csv"

    @property
    def products_file(self) -> Path:
        """Return the product CSV path."""
        return self.raw_dir / "products.csv"

    @property
    def orders_file(self) -> Path:
        """Return the orders CSV path."""
        return self.raw_dir / "orders.csv"

    @property
    def customers_parquet_file(self) -> Path:
        """Return the customer Parquet path."""
        return self.raw_dir / "customers.parquet"

    @property
    def products_parquet_file(self) -> Path:
        """Return the product Parquet path."""
        return self.raw_dir / "products.parquet"

    @property
    def orders_parquet_file(self) -> Path:
        """Return the order Parquet path."""
        return self.raw_dir / "orders.parquet"


DEFAULT_SETTINGS: Settings = Settings()
