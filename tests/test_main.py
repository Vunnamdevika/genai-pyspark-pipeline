"""Tests for the Parquet generation entry point."""

from pathlib import Path

from pytest import CaptureFixture

from src.config import Settings
from main import run_pipeline


def test_run_pipeline_writes_parquet_files_and_reports_sizes(
    tmp_path: Path, capsys: CaptureFixture[str]
) -> None:
    """The runner should save all generated DataFrames and print file sizes."""
    settings = Settings(
        root_dir=tmp_path,
        random_seed=5,
        customer_count=3,
        product_count=2,
        order_count=8,
    )

    output_paths = run_pipeline(settings)
    output = capsys.readouterr().out

    assert set(output_paths) == {"customers", "products", "orders"}
    assert all(path.is_file() and path.stat().st_size > 0 for path in output_paths.values())
    assert "Data generation completed in" in output
    assert all(name in output for name in output_paths)
