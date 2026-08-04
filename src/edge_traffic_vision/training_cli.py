from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO

from edge_traffic_vision.training_readiness import (
    build_readiness_report,
    resolve_project_path,
    write_readiness_reports,
)

DEFAULT_CONFIG_PATH = Path("configs/training_smoke.yaml")


def parse_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse training command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate a training-readiness report and optionally run "
            "an Ultralytics object-detection training job."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to the training YAML configuration. "
            f"Default: {DEFAULT_CONFIG_PATH.as_posix()}"
        ),
    )

    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Generate readiness reports without starting model training."
        ),
    )

    return parser.parse_args(arguments)


def _load_config(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Training configuration not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("Training configuration must be a mapping.")

    return config


def _mapping_section(
    config: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    value = config.get(name)

    if not isinstance(value, dict):
        raise TypeError(f"Training section must be a mapping: {name}")

    return value


def _required_value(
    section: dict[str, Any],
    name: str,
) -> Any:
    if name not in section:
        raise ValueError(f"Required training value is missing: {name}")

    return section[name]


def _optional_float_in_range(
    section: dict[str, Any],
    name: str,
    *,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    value = section.get(name, default)

    if isinstance(value, bool):
        raise TypeError(f"Training value must be numeric: {name}")

    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"Training value must be numeric: {name}"
        ) from error

    if not minimum <= parsed <= maximum:
        raise ValueError(
            f"Training value {name} must be between "
            f"{minimum} and {maximum}."
        )

    return parsed

def run_ultralytics_training(
    config_path: str | Path,
) -> Path:
    """Execute the configured Ultralytics training job."""
    resolved_config = resolve_project_path(config_path)
    config = _load_config(resolved_config)

    model_config = _mapping_section(config, "model")
    dataset_config = _mapping_section(config, "dataset")
    training = _mapping_section(config, "training")
    output = _mapping_section(config, "output")

    weights = str(_required_value(model_config, "weights"))
    task = str(_required_value(model_config, "task"))

    if task != "detect":
        raise ValueError("Only the detect training task is supported.")

    dataset_yaml = resolve_project_path(
        str(_required_value(dataset_config, "yaml"))
    )
    project_directory = resolve_project_path(
        str(_required_value(output, "project_directory"))
    )
    run_name = str(_required_value(output, "run_name"))
    class_weight_power = _optional_float_in_range(
        training,
        "class_weight_power",
        default=0.0,
        minimum=0.0,
        maximum=1.0,
    )

    if not dataset_yaml.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_yaml}")

    model = YOLO(weights, task=task)

    model.train(
        data=str(dataset_yaml),
        epochs=int(_required_value(training, "epochs")),
        imgsz=int(_required_value(training, "image_size")),
        batch=int(_required_value(training, "batch_size")),
        device=str(_required_value(training, "device")),
        workers=int(_required_value(training, "workers")),
        fraction=float(_required_value(training, "fraction")),
        seed=int(_required_value(training, "seed")),
        deterministic=bool(
            _required_value(training, "deterministic")
        ),
        amp=bool(_required_value(training, "amp")),
        cache=bool(_required_value(training, "cache")),
        val=bool(_required_value(training, "validate")),
        plots=bool(_required_value(training, "plots")),
        cls_pw=class_weight_power,
        project=str(project_directory),
        name=run_name,
        exist_ok=bool(_required_value(output, "exist_ok")),
    )

    return project_directory / run_name


def run_training_command(
    config_path: str | Path,
    *,
    preflight_only: bool,
) -> int:
    """Generate readiness reports and optionally start training."""
    payload, output_directory = build_readiness_report(config_path)
    report_paths = write_readiness_reports(
        payload,
        output_directory,
    )

    summary = payload["summary"]
    warnings = payload["warnings"]

    print()
    print("Training readiness completed.")
    print(f"Status: {payload['status'].upper()}")
    print(f"Images: {summary['image_count']}")
    print(f"Labels: {summary['label_count']}")
    print(f"Annotations: {summary['annotation_count']}")
    print(f"Classes: {summary['class_count']}")
    print(f"Imbalance ratio: {summary['imbalance_ratio']}")
    print(f"Warnings: {len(warnings)}")
    print(f"JSON report: {report_paths.json_path}")
    print(f"CSV report: {report_paths.csv_path}")

    if preflight_only:
        print("Training was not started because --preflight-only was used.")
        return 0

    run_directory = run_ultralytics_training(config_path)

    print()
    print("Training completed.")
    print(f"Run directory: {run_directory}")

    return 0


def main(
    arguments: Sequence[str] | None = None,
) -> int:
    """Run the training-readiness and training CLI."""
    args = parse_arguments(arguments)

    try:
        return run_training_command(
            args.config,
            preflight_only=args.preflight_only,
        )
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        print(f"Training error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
