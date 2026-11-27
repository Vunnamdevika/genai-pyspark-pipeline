"""Tests for the analytics command-line runner."""

from pathlib import Path

import pytest

import run_analytics
from src.config import Settings


class _FakeDataFrame:
    """Minimal DataFrame substitute for testing the runner lifecycle."""

    def __init__(self) -> None:
        self.shown = False

    def show(self) -> None:
        """Record that the result display was requested."""
        self.shown = True


class _FakeSparkSession:
    """Minimal Spark session substitute with stop tracking."""

    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        """Record that the session was stopped."""
        self.stopped = True


class _FakeAnalytics:
    """Analytics substitute that records Parquet loads and report calls."""

    def __init__(self) -> None:
        self.spark = _FakeSparkSession()
        self.loaded_paths: list[Path] = []
        self.results = [_FakeDataFrame(), _FakeDataFrame(), _FakeDataFrame()]

    def create_spark_session(self) -> _FakeSparkSession:
        """Return the fake Spark session."""
        return self.spark

    def load_parquet(self, path: str | Path) -> _FakeDataFrame:
        """Record a Parquet path and return a fake DataFrame."""
        self.loaded_paths.append(Path(path))
        return _FakeDataFrame()

    def top_customers_by_revenue(
        self, orders: _FakeDataFrame, products: _FakeDataFrame
    ) -> _FakeDataFrame:
        """Return a fake top-customers result."""
        return self.results[0]

    def sales_by_category(
        self, orders: _FakeDataFrame, products: _FakeDataFrame
    ) -> _FakeDataFrame:
        """Return a fake category-sales result."""
        return self.results[1]

    def monthly_trends(
        self, orders: _FakeDataFrame, products: _FakeDataFrame
    ) -> _FakeDataFrame:
        """Return a fake monthly-trends result."""
        return self.results[2]


def test_runner_loads_data_shows_reports_and_stops_spark(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The runner should load all datasets, show reports, and stop Spark."""
    settings = Settings(root_dir=tmp_path)
    fake_analytics = _FakeAnalytics()
    monkeypatch.setattr(run_analytics, "SalesAnalytics", lambda: fake_analytics)

    run_analytics.run_analytics(settings)

    assert fake_analytics.loaded_paths == [
        settings.customers_parquet_file,
        settings.products_parquet_file,
        settings.orders_parquet_file,
    ]
    assert all(result.shown for result in fake_analytics.results)
    assert fake_analytics.spark.stopped
    output = capsys.readouterr().out
    assert "Top customers by revenue:" in output
    assert "Sales by category:" in output
    assert "Monthly trends:" in output
    assert "Stop Spark session:" in output


def test_runner_stops_spark_if_an_analysis_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Spark session must still stop when an analysis raises an error."""
    settings = Settings(root_dir=tmp_path)
    fake_analytics = _FakeAnalytics()

    def fail_analysis(
        orders: _FakeDataFrame, products: _FakeDataFrame
    ) -> _FakeDataFrame:
        """Raise a representative analysis error."""
        raise RuntimeError("analytics failed")

    fake_analytics.top_customers_by_revenue = fail_analysis
    monkeypatch.setattr(run_analytics, "SalesAnalytics", lambda: fake_analytics)

    with pytest.raises(RuntimeError, match="analytics failed"):
        run_analytics.run_analytics(settings)

    assert fake_analytics.spark.stopped
