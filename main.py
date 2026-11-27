"""Generate e-commerce data and save the datasets as Parquet files."""

import logging
import time
from pathlib import Path

from pandas import DataFrame

from src import config
from src.data_generator import SyntheticDataGenerator

LOGGER: logging.Logger = logging.getLogger(__name__)


def run_pipeline(
    settings: config.Settings = config.DEFAULT_SETTINGS,
) -> dict[str, Path]:
    """Generate configured datasets, save them as Parquet, and report sizes."""
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    generator = SyntheticDataGenerator(seed=settings.random_seed)

    generation_started = time.perf_counter()
    customers, products, orders = generator.generate_all(
        n_customers=settings.customer_count,
        n_products=settings.product_count,
        n_orders=settings.order_count,
    )
    generation_seconds = time.perf_counter() - generation_started
    print(f"Data generation completed in {generation_seconds:.2f} seconds.")

    datasets: tuple[tuple[str, DataFrame, Path], ...] = (
        ("customers", customers, settings.customers_parquet_file),
        ("products", products, settings.products_parquet_file),
        ("orders", orders, settings.orders_parquet_file),
    )
    output_paths: dict[str, Path] = {}
    for name, dataframe, output_path in datasets:
        dataframe.to_parquet(output_path, index=False)
        size_mib = output_path.stat().st_size / (1024 * 1024)
        print(f"{name}: {output_path} ({size_mib:.2f} MiB)")
        LOGGER.info("Saved %d %s rows to %s", len(dataframe), name, output_path)
        output_paths[name] = output_path

    return output_paths


def main() -> None:
    """Run the generator and report expected operational errors."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        run_pipeline()
    except (ImportError, OSError, ValueError) as error:
        LOGGER.exception("E-commerce data generation failed: %s", error)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
