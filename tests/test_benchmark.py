from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from edge_traffic_vision.evaluation.benchmark import (
    calculate_statistics,
    load_config,
)


def create_config(
    tmp_path: Path,
    *,
    warmup_runs: int = 5,
    timed_runs: int = 30,
    save_predictions: bool = False,
) -> Path:
    """Create a temporary benchmark configuration."""
    config: dict[str, Any] = {
        "model": {
            "weights": "models/checkpoints/yolo26n.pt",
            "device": "cpu",
            "image_size": 640,
        },
        "input": {
            "source": "data/external/smoke/bus.jpg",
        },
        "inference": {
            "confidence_threshold": 0.25,
            "iou_threshold": 0.45,
            "max_detections": 300,
        },
        "road_classes": [0, 1, 2, 3, 5, 7, 9, 11],
        "benchmark": {
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "save_predictions": save_predictions,
            "verbose": False,
        },
        "output": {
            "directory": "reports/metrics",
            "json_filename": "benchmark.json",
            "csv_filename": "benchmark.csv",
        },
    }

    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    return config_path


def test_calculate_statistics_returns_expected_values() -> None:
    """Calculate correct descriptive statistics."""
    statistics = calculate_statistics([10.0, 20.0, 30.0])

    assert statistics == {
        "mean": 20.0,
        "median": 20.0,
        "standard_deviation": 10.0,
        "minimum": 10.0,
        "maximum": 30.0,
        "p95": 29.0,
    }


def test_calculate_statistics_rejects_empty_values() -> None:
    """Reject an empty collection."""
    with pytest.raises(
        ValueError,
        match="empty collection",
    ):
        calculate_statistics([])


def test_load_config_accepts_valid_configuration(tmp_path: Path) -> None:
    """Load a valid benchmark configuration."""
    config_path = create_config(tmp_path)

    config = load_config(config_path)

    assert config["benchmark"]["warmup_runs"] == 5
    assert config["benchmark"]["timed_runs"] == 30
    assert config["model"]["device"] == "cpu"
    assert len(config["road_classes"]) == 8


def test_load_config_rejects_negative_warmup_runs(tmp_path: Path) -> None:
    """Reject a negative warm-up count."""
    config_path = create_config(
        tmp_path,
        warmup_runs=-1,
    )

    with pytest.raises(
        ValueError,
        match="warmup_runs cannot be negative",
    ):
        load_config(config_path)


def test_load_config_requires_two_timed_runs(tmp_path: Path) -> None:
    """Require enough measurements for sample standard deviation."""
    config_path = create_config(
        tmp_path,
        timed_runs=1,
    )

    with pytest.raises(
        ValueError,
        match="timed_runs must be at least 2",
    ):
        load_config(config_path)


def test_load_config_rejects_prediction_saving(tmp_path: Path) -> None:
    """Prevent file-writing overhead during latency measurement."""
    config_path = create_config(
        tmp_path,
        save_predictions=True,
    )

    with pytest.raises(
        ValueError,
        match="file writing distorts latency",
    ):
        load_config(config_path)

def test_load_config_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    """Reject YAML content whose root value is not a mapping."""
    config_path = tmp_path / "benchmark.yaml"
    config_path.write_text(
        "- first_item`n- second_item`n",
        encoding="utf-8",
    )

    with pytest.raises(
        TypeError,
        match="must be a YAML mapping",
    ):
        load_config(config_path)