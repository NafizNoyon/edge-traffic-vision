from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from edge_traffic_vision.evaluation import robustness


def corruption_config() -> dict[str, object]:
    """Return a complete controlled corruption configuration."""
    return {
        "low_light": {"factors": [0.7, 0.45, 0.25]},
        "gaussian_blur": {
            "kernel_sizes": [3, 5, 9],
            "sigmas": [0.8, 1.5, 3.0],
        },
        "gaussian_noise": {"sigmas": [8.0, 16.0, 32.0]},
    }


def test_parse_arguments_uses_default_config() -> None:
    args = robustness.parse_arguments([])
    assert args.config == robustness.DEFAULT_CONFIG_PATH
    assert args.preflight_only is False


def test_build_conditions_creates_ten_conditions() -> None:
    conditions = robustness.build_conditions(corruption_config())

    assert len(conditions) == 10
    assert conditions[0].name == "clean"
    assert conditions[-1].name == "gaussian_noise_s3"


def test_build_conditions_requires_three_severities() -> None:
    config = corruption_config()
    low_light = config["low_light"]

    assert isinstance(low_light, dict)
    low_light["factors"] = [0.5]

    with pytest.raises(ValueError, match="exactly three"):
        robustness.build_conditions(config)


def test_stable_image_seed_is_deterministic() -> None:
    condition = robustness.ConditionSpec(
        name="gaussian_noise_s1",
        corruption="gaussian_noise",
        severity=1,
        parameters={"sigma": 8.0},
    )

    first = robustness.stable_image_seed(42, "image.jpg", condition)
    second = robustness.stable_image_seed(42, "image.jpg", condition)

    assert first == second


def test_stable_image_seed_changes_with_condition() -> None:
    first_condition = robustness.ConditionSpec(
        name="gaussian_noise_s1",
        corruption="gaussian_noise",
        severity=1,
        parameters={"sigma": 8.0},
    )
    second_condition = robustness.ConditionSpec(
        name="gaussian_noise_s2",
        corruption="gaussian_noise",
        severity=2,
        parameters={"sigma": 16.0},
    )

    assert robustness.stable_image_seed(
        42,
        "image.jpg",
        first_condition,
    ) != robustness.stable_image_seed(
        42,
        "image.jpg",
        second_condition,
    )


def test_low_light_reduces_pixel_values() -> None:
    image = np.full((4, 4, 3), 200, dtype=np.uint8)
    condition = robustness.ConditionSpec(
        name="low_light_s1",
        corruption="low_light",
        severity=1,
        parameters={"factor": 0.5},
    )

    result = robustness.apply_corruption(image, condition, seed=42)

    assert result.dtype == np.uint8
    assert np.all(result == 100)


def test_gaussian_blur_preserves_shape() -> None:
    image = np.zeros((9, 9, 3), dtype=np.uint8)
    image[4, 4] = 255
    condition = robustness.ConditionSpec(
        name="gaussian_blur_s1",
        corruption="gaussian_blur",
        severity=1,
        parameters={"kernel_size": 3, "sigma": 0.8},
    )

    result = robustness.apply_corruption(image, condition, seed=42)

    assert result.shape == image.shape
    assert not np.array_equal(result, image)


def test_gaussian_noise_is_deterministic() -> None:
    image = np.full((8, 8, 3), 128, dtype=np.uint8)
    condition = robustness.ConditionSpec(
        name="gaussian_noise_s1",
        corruption="gaussian_noise",
        severity=1,
        parameters={"sigma": 8.0},
    )

    first = robustness.apply_corruption(image, condition, seed=123)
    second = robustness.apply_corruption(image, condition, seed=123)

    assert np.array_equal(first, second)
    assert not np.array_equal(first, image)


def test_percentage_drop() -> None:
    assert robustness.percentage_drop(0.2, 0.15) == pytest.approx(25.0)


def test_build_plan_validates_dataset(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    image_directory = dataset_root / "images" / "val"
    label_directory = dataset_root / "labels" / "val"
    image_directory.mkdir(parents=True)
    label_directory.mkdir(parents=True)

    image = np.full((16, 16, 3), 128, dtype=np.uint8)
    assert cv2.imwrite(str(image_directory / "sample.jpg"), image)
    (label_directory / "sample.txt").write_text(
        "0 0.5 0.5 0.5 0.5\n",
        encoding="utf-8",
    )

    dataset_yaml = tmp_path / "dataset.yaml"
    dataset_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(dataset_root),
                "train": "images/val",
                "val": "images/val",
                "names": {0: "object"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    weights = tmp_path / "model.pt"
    weights.write_bytes(b"weights")

    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "weights": str(weights),
                    "task": "detect",
                },
                "dataset": {
                    "yaml": str(dataset_yaml),
                    "split": "val",
                },
                "evaluation": {
                    "image_size": 320,
                    "batch_size": 4,
                    "device": "cpu",
                    "workers": 0,
                    "seed": 42,
                    "confidence": 0.001,
                    "iou": 0.6,
                    "max_detections": 300,
                },
                "corruptions": corruption_config(),
                "output": {
                    "workspace_directory": str(tmp_path / "workspace"),
                    "report_directory": str(tmp_path / "reports"),
                    "json_filename": "summary.json",
                    "csv_filename": "metrics.csv",
                    "overwrite": False,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    plan = robustness.build_plan(config)

    assert len(plan["images"]) == 1
    assert len(plan["labels"]) == 1
    assert len(plan["conditions"]) == 10
    assert plan["names"] == {0: "object"}


def test_materialize_condition_writes_png_and_label(
    tmp_path: Path,
) -> None:
    source_images = tmp_path / "source" / "images"
    source_labels = tmp_path / "source" / "labels"
    source_images.mkdir(parents=True)
    source_labels.mkdir(parents=True)

    source_image = source_images / "sample.jpg"
    source_label = source_labels / "sample.txt"
    image = np.full((8, 8, 3), 200, dtype=np.uint8)

    assert cv2.imwrite(str(source_image), image)
    source_label.write_text(
        "0 0.5 0.5 0.5 0.5\n",
        encoding="utf-8",
    )

    condition = robustness.ConditionSpec(
        name="low_light_s1",
        corruption="low_light",
        severity=1,
        parameters={"factor": 0.5},
    )
    plan = {
        "workspace_directory": tmp_path / "workspace",
        "source_images": source_images,
        "source_labels": source_labels,
        "images": [source_image],
        "names": {0: "object"},
        "seed": 42,
        "overwrite": False,
    }

    dataset_yaml = robustness.materialize_condition(plan, condition)

    assert dataset_yaml.is_file()
    assert (
        tmp_path
        / "workspace"
        / "low_light_s1"
        / "images"
        / "val"
        / "sample.png"
    ).is_file()
    assert (
        tmp_path
        / "workspace"
        / "low_light_s1"
        / "labels"
        / "val"
        / "sample.txt"
    ).is_file()


def test_main_returns_two_for_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        robustness,
        "run_command",
        lambda path, preflight_only: (_ for _ in ()).throw(
            ValueError("invalid")
        ),
    )

    assert robustness.main(["--preflight-only"]) == 2
    assert (
        "Robustness evaluation error: invalid"
        in capsys.readouterr().err
    )


def test_main_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        robustness,
        "run_command",
        lambda path, preflight_only: 0,
    )

    assert robustness.main(["--preflight-only"]) == 0
