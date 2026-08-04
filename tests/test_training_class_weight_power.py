from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from edge_traffic_vision import training_cli

_OMITTED = object()


def _write_config(
    tmp_path: Path,
    class_weight_power: object = _OMITTED,
) -> Path:
    dataset_yaml = tmp_path / "dataset.yaml"
    dataset_yaml.write_text("names: []\n", encoding="utf-8")

    training: dict[str, Any] = {
        "epochs": 1,
        "image_size": 320,
        "batch_size": 4,
        "device": "cpu",
        "workers": 0,
        "fraction": 1.0,
        "seed": 42,
        "deterministic": True,
        "amp": False,
        "cache": False,
        "validate": True,
        "plots": False,
    }

    if class_weight_power is not _OMITTED:
        training["class_weight_power"] = class_weight_power

    payload = {
        "model": {
            "weights": "yolo11n.pt",
            "task": "detect",
        },
        "dataset": {
            "yaml": str(dataset_yaml),
        },
        "training": training,
        "output": {
            "project_directory": str(tmp_path / "reports"),
            "run_name": "test_run",
            "exist_ok": False,
        },
    }

    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        yaml.safe_dump(payload),
        encoding="utf-8",
    )
    return config_path


@pytest.mark.parametrize(
    ("configured_value", "expected_value"),
    [
        (_OMITTED, 0.0),
        (0.25, 0.25),
        (1.0, 1.0),
    ],
)
def test_class_weight_power_is_forwarded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    configured_value: object,
    expected_value: float,
) -> None:
    captured: dict[str, Any] = {}

    class FakeYOLO:
        def __init__(
            self,
            weights: str,
            *,
            task: str,
        ) -> None:
            captured["weights"] = weights
            captured["task"] = task

        def train(self, **kwargs: Any) -> None:
            captured["training"] = kwargs

    monkeypatch.setattr(training_cli, "YOLO", FakeYOLO)

    config_path = _write_config(
        tmp_path,
        configured_value,
    )

    training_cli.run_ultralytics_training(config_path)

    assert captured["training"]["cls_pw"] == pytest.approx(
        expected_value
    )


@pytest.mark.parametrize(
    "invalid_value",
    [True, "invalid", -0.01, 1.01],
)
def test_invalid_class_weight_power_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    invalid_value: object,
) -> None:
    def unexpected_yolo(
        *args: Any,
        **kwargs: Any,
    ) -> None:
        raise AssertionError("YOLO must not be created.")

    monkeypatch.setattr(
        training_cli,
        "YOLO",
        unexpected_yolo,
    )

    config_path = _write_config(
        tmp_path,
        invalid_value,
    )

    with pytest.raises(
        (TypeError, ValueError),
        match="class_weight_power",
    ):
        training_cli.run_ultralytics_training(config_path)
