"""Tests for ``scripts/compile_results._merge_csv_shards``.

Ensures that:

* Per-dataset shard files are concatenated into a canonical aggregate file.
* Re-running the merge is idempotent (no duplicated rows).
* Missing shards do not crash the merge.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest


@pytest.fixture
def tmp_repo(tmp_path):
    """Create a minimal repo layout the compile_results helpers expect."""
    (tmp_path / "outputs" / "results").mkdir(parents=True)
    (tmp_path / "configs").mkdir(parents=True)
    return tmp_path


def _write_csv(path: Path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_merge_csv_shards_combines_per_dataset(tmp_repo):
    from scripts.compile_results import _merge_csv_shards

    results_dir = tmp_repo / "outputs" / "results"
    _write_csv(results_dir / "regression_performance_dayside_north.csv",
               [{"model": "Ridge", "sector": "dayside_north", "RMSE": 1.0}])
    _write_csv(results_dir / "regression_performance_global_south.csv",
               [{"model": "Ridge", "sector": "global_south", "RMSE": 2.0}])

    _merge_csv_shards(tmp_repo, "regression_performance_table.csv", "regression_performance")
    merged = pd.read_csv(results_dir / "regression_performance_table.csv")
    assert len(merged) == 2
    assert set(merged["sector"]) == {"dayside_north", "global_south"}


def test_merge_csv_shards_is_idempotent(tmp_repo):
    from scripts.compile_results import _merge_csv_shards

    results_dir = tmp_repo / "outputs" / "results"
    _write_csv(results_dir / "regression_performance_dayside_north.csv",
               [{"model": "Ridge", "sector": "dayside_north", "RMSE": 1.0}])

    for _ in range(3):
        _merge_csv_shards(tmp_repo, "regression_performance_table.csv", "regression_performance")
    merged = pd.read_csv(results_dir / "regression_performance_table.csv")
    assert len(merged) == 1, "Merge should dedupe rows when re-run"


def test_merge_csv_shards_handles_missing_gracefully(tmp_repo, caplog):
    from scripts.compile_results import _merge_csv_shards

    _merge_csv_shards(tmp_repo, "missing.csv", "no_such_prefix")
    assert not (tmp_repo / "outputs" / "results" / "missing.csv").exists()


def test_merge_json_shards_combines_dicts(tmp_repo):
    from scripts.compile_results import _merge_json_shards

    cfg_dir = tmp_repo / "configs"
    (cfg_dir / "best_regression_hyperparameters_dayside_north.json").write_text(
        json.dumps({"dayside_north": {"Ridge": {"alpha": 0.1}}})
    )
    (cfg_dir / "best_regression_hyperparameters_global_south.json").write_text(
        json.dumps({"global_south": {"XGBoost": {"max_depth": 4}}})
    )

    _merge_json_shards(
        tmp_repo,
        "best_regression_hyperparameters.json",
        "best_regression_hyperparameters",
        "configs",
    )
    merged = json.loads((cfg_dir / "best_regression_hyperparameters.json").read_text())
    assert "dayside_north" in merged
    assert "global_south" in merged
    assert merged["global_south"]["XGBoost"]["max_depth"] == 4
