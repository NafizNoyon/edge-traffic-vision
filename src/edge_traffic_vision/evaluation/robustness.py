from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import ultralytics
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = Path("configs/robustness_evaluation.yaml")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ConditionSpec:
    """One deterministic robustness evaluation condition."""

    name: str
    corruption: str
    severity: int
    parameters: dict[str, float | int]


@dataclass(frozen=True)
class RobustnessEvaluationResult:
    """Reports produced by a completed robustness evaluation."""

    json_path: Path
    csv_path: Path
    report: dict[str, Any]


def parse_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse robustness evaluation command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate detection robustness under deterministic "
            "low-light, Gaussian blur, and Gaussian noise."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to the robustness YAML configuration. "
            f"Default: {DEFAULT_CONFIG_PATH.as_posix()}"
        ),
    )
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="Validate and print the evaluation plan without running it.",
    )
    return parser.parse_args(arguments)


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value)

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def load_yaml_mapping(path: Path, description: str) -> dict[str, Any]:
    """Load one YAML mapping from disk."""
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        payload = yaml.safe_load(file)

    if not isinstance(payload, dict):
        raise TypeError(f"{description} must be a mapping.")

    return payload


def mapping_section(
    payload: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    """Return one required configuration section."""
    section = payload.get(name)

    if not isinstance(section, dict):
        raise TypeError(f"Robustness section must be a mapping: {name}")

    return section


def required_value(section: dict[str, Any], name: str) -> Any:
    """Return one required configuration value."""
    if name not in section:
        raise ValueError(f"Required robustness value is missing: {name}")

    return section[name]


def non_empty_string(section: dict[str, Any], name: str) -> str:
    """Parse a required non-empty string."""
    value = required_value(section, name)

    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"Robustness value must be a string: {name}")

    return value.strip()


def strict_boolean(section: dict[str, Any], name: str) -> bool:
    """Parse a required boolean without coercion."""
    value = required_value(section, name)

    if not isinstance(value, bool):
        raise TypeError(f"Robustness value must be boolean: {name}")

    return value


def positive_integer(section: dict[str, Any], name: str) -> int:
    """Parse a required positive integer."""
    value = required_value(section, name)

    if isinstance(value, bool):
        raise TypeError(f"Robustness value must be an integer: {name}")

    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"Robustness value must be an integer: {name}"
        ) from error

    if parsed <= 0:
        raise ValueError(f"Robustness value must be positive: {name}")

    return parsed


def non_negative_integer(section: dict[str, Any], name: str) -> int:
    """Parse a required non-negative integer."""
    value = required_value(section, name)

    if isinstance(value, bool):
        raise TypeError(f"Robustness value must be an integer: {name}")

    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"Robustness value must be an integer: {name}"
        ) from error

    if parsed < 0:
        raise ValueError(
            f"Robustness value cannot be negative: {name}"
        )

    return parsed


def positive_float(section: dict[str, Any], name: str) -> float:
    """Parse a required positive floating-point value."""
    value = required_value(section, name)

    if isinstance(value, bool):
        raise TypeError(f"Robustness value must be numeric: {name}")

    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"Robustness value must be numeric: {name}"
        ) from error

    if parsed <= 0.0:
        raise ValueError(f"Robustness value must be positive: {name}")

    return parsed


def float_list(section: dict[str, Any], name: str) -> list[float]:
    """Parse a required list of floating-point values."""
    value = required_value(section, name)

    if not isinstance(value, list) or not value:
        raise TypeError(f"Robustness value must be a list: {name}")

    values: list[float] = []

    for item in value:
        if isinstance(item, bool):
            raise TypeError(f"Robustness list must be numeric: {name}")

        try:
            values.append(float(item))
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"Robustness list must be numeric: {name}"
            ) from error

    return values


def integer_list(section: dict[str, Any], name: str) -> list[int]:
    """Parse a required list of integers."""
    value = required_value(section, name)

    if not isinstance(value, list) or not value:
        raise TypeError(f"Robustness value must be a list: {name}")

    values: list[int] = []

    for item in value:
        if isinstance(item, bool):
            raise TypeError(f"Robustness list must use integers: {name}")

        try:
            parsed = int(item)
        except (TypeError, ValueError) as error:
            raise TypeError(
                f"Robustness list must use integers: {name}"
            ) from error

        values.append(parsed)

    return values


def output_filename(
    section: dict[str, Any],
    name: str,
    suffix: str,
) -> str:
    """Validate a report filename."""
    value = non_empty_string(section, name)
    path = Path(value)

    if path.name != value:
        raise ValueError(
            f"Robustness output must be a filename only: {name}"
        )

    if path.suffix.lower() != suffix:
        raise ValueError(
            f"Robustness filename {name} must end with {suffix}."
        )

    return value


def parse_class_names(value: Any) -> dict[int, str]:
    """Normalize dataset class names into an integer-keyed mapping."""
    if isinstance(value, list):
        names = {index: str(name) for index, name in enumerate(value)}
    elif isinstance(value, dict):
        try:
            names = {int(key): str(name) for key, name in value.items()}
        except (TypeError, ValueError) as error:
            raise TypeError("Dataset class keys must be integers.") from error
    else:
        raise TypeError("Dataset names must be a list or mapping.")

    expected_keys = list(range(len(names)))

    if sorted(names) != expected_keys:
        raise ValueError("Dataset class indices must be contiguous.")

    return names


def labels_split_path(
    dataset_root: Path,
    split_path: Path,
) -> Path:
    """Derive a YOLO labels directory from an images split path."""
    parts = list(split_path.parts)

    try:
        image_index = parts.index("images")
    except ValueError as error:
        raise ValueError(
            "Dataset split path must contain an images directory."
        ) from error

    parts[image_index] = "labels"
    return dataset_root.joinpath(*parts)


def collect_images(directory: Path) -> list[Path]:
    """Collect supported images in deterministic order."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def build_conditions(
    corruptions: dict[str, Any],
) -> list[ConditionSpec]:
    """Build the controlled clean and corruption conditions."""
    low_light = mapping_section(corruptions, "low_light")
    gaussian_blur = mapping_section(corruptions, "gaussian_blur")
    gaussian_noise = mapping_section(corruptions, "gaussian_noise")

    light_factors = float_list(low_light, "factors")
    blur_kernels = integer_list(gaussian_blur, "kernel_sizes")
    blur_sigmas = float_list(gaussian_blur, "sigmas")
    noise_sigmas = float_list(gaussian_noise, "sigmas")

    if not all(
        len(values) == 3
        for values in (
            light_factors,
            blur_kernels,
            blur_sigmas,
            noise_sigmas,
        )
    ):
        raise ValueError(
            "Each corruption must define exactly three severity values."
        )

    for factor in light_factors:
        if not 0.0 < factor < 1.0:
            raise ValueError("Low-light factors must be between 0 and 1.")

    for kernel_size in blur_kernels:
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "Gaussian blur kernel sizes must be positive and odd."
            )

    conditions = [
        ConditionSpec(
            name="clean",
            corruption="clean",
            severity=0,
            parameters={},
        )
    ]

    for index, factor in enumerate(light_factors, start=1):
        conditions.append(
            ConditionSpec(
                name=f"low_light_s{index}",
                corruption="low_light",
                severity=index,
                parameters={"factor": factor},
            )
        )

    for index, (kernel_size, sigma) in enumerate(
        zip(blur_kernels, blur_sigmas, strict=True),
        start=1,
    ):
        conditions.append(
            ConditionSpec(
                name=f"gaussian_blur_s{index}",
                corruption="gaussian_blur",
                severity=index,
                parameters={
                    "kernel_size": kernel_size,
                    "sigma": sigma,
                },
            )
        )

    for index, sigma in enumerate(noise_sigmas, start=1):
        conditions.append(
            ConditionSpec(
                name=f"gaussian_noise_s{index}",
                corruption="gaussian_noise",
                severity=index,
                parameters={"sigma": sigma},
            )
        )

    return conditions


def stable_image_seed(
    base_seed: int,
    relative_path: str,
    condition: ConditionSpec,
) -> int:
    """Create a process-independent deterministic image seed."""
    payload = (
        f"{base_seed}|{relative_path}|{condition.name}"
    ).encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") % (2**32)


def apply_corruption(
    image: np.ndarray,
    condition: ConditionSpec,
    *,
    seed: int,
) -> np.ndarray:
    """Apply one deterministic corruption to a uint8 image."""
    if image.dtype != np.uint8:
        raise TypeError("Robustness input image must use uint8.")

    if condition.corruption == "clean":
        return image.copy()

    if condition.corruption == "low_light":
        factor = float(condition.parameters["factor"])
        return np.clip(
            image.astype(np.float32) * factor,
            0.0,
            255.0,
        ).astype(np.uint8)

    if condition.corruption == "gaussian_blur":
        kernel_size = int(condition.parameters["kernel_size"])
        sigma = float(condition.parameters["sigma"])
        return cv2.GaussianBlur(
            image,
            (kernel_size, kernel_size),
            sigmaX=sigma,
            sigmaY=sigma,
        )

    if condition.corruption == "gaussian_noise":
        sigma = float(condition.parameters["sigma"])
        generator = np.random.default_rng(seed)
        noise = generator.normal(
            loc=0.0,
            scale=sigma,
            size=image.shape,
        )
        return np.clip(
            image.astype(np.float32) + noise,
            0.0,
            255.0,
        ).astype(np.uint8)

    raise ValueError(
        f"Unsupported corruption type: {condition.corruption}"
    )


def build_plan(config_path: str | Path) -> dict[str, Any]:
    """Validate configuration and build the evaluation plan."""
    resolved_config = resolve_project_path(config_path)
    config = load_yaml_mapping(
        resolved_config,
        "Robustness configuration",
    )

    model_section = mapping_section(config, "model")
    dataset_section = mapping_section(config, "dataset")
    evaluation = mapping_section(config, "evaluation")
    corruptions = mapping_section(config, "corruptions")
    output = mapping_section(config, "output")

    weights = resolve_project_path(
        non_empty_string(model_section, "weights")
    )
    task = non_empty_string(model_section, "task")

    if task != "detect":
        raise ValueError(
            "Only the detect robustness task is supported."
        )

    if not weights.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {weights}")

    dataset_yaml = resolve_project_path(
        non_empty_string(dataset_section, "yaml")
    )
    split = non_empty_string(dataset_section, "split")
    dataset_config = load_yaml_mapping(dataset_yaml, "Dataset YAML")

    dataset_root_value = dataset_config.get("path", ".")
    dataset_root = resolve_project_path(str(dataset_root_value))
    split_value = dataset_config.get(split)

    if not isinstance(split_value, str) or not split_value.strip():
        raise ValueError(f"Dataset split is missing or invalid: {split}")

    split_path = Path(split_value)
    source_images = (dataset_root / split_path).resolve()
    source_labels = labels_split_path(
        dataset_root,
        split_path,
    ).resolve()

    if not source_images.is_dir():
        raise FileNotFoundError(
            f"Dataset images directory not found: {source_images}"
        )

    if not source_labels.is_dir():
        raise FileNotFoundError(
            f"Dataset labels directory not found: {source_labels}"
        )

    names = parse_class_names(dataset_config.get("names"))
    images = collect_images(source_images)

    if not images:
        raise ValueError("No source validation images were found.")

    labels: list[Path] = []

    for image in images:
        relative_path = image.relative_to(source_images)
        label_path = source_labels / relative_path.with_suffix(".txt")

        if not label_path.is_file():
            raise FileNotFoundError(
                f"Validation label not found: {label_path}"
            )

        labels.append(label_path)

    conditions = build_conditions(corruptions)

    report_directory = resolve_project_path(
        non_empty_string(output, "report_directory")
    )
    workspace_directory = resolve_project_path(
        non_empty_string(output, "workspace_directory")
    )

    return {
        "config_path": resolved_config,
        "weights": weights,
        "task": task,
        "dataset_yaml": dataset_yaml,
        "split": split,
        "dataset_root": dataset_root,
        "source_images": source_images,
        "source_labels": source_labels,
        "images": images,
        "labels": labels,
        "names": names,
        "conditions": conditions,
        "image_size": positive_integer(evaluation, "image_size"),
        "batch_size": positive_integer(evaluation, "batch_size"),
        "device": non_empty_string(evaluation, "device"),
        "workers": non_negative_integer(evaluation, "workers"),
        "seed": non_negative_integer(evaluation, "seed"),
        "confidence": positive_float(evaluation, "confidence"),
        "iou": positive_float(evaluation, "iou"),
        "max_detections": positive_integer(
            evaluation,
            "max_detections",
        ),
        "workspace_directory": workspace_directory,
        "report_directory": report_directory,
        "json_path": report_directory / output_filename(
            output,
            "json_filename",
            ".json",
        ),
        "csv_path": report_directory / output_filename(
            output,
            "csv_filename",
            ".csv",
        ),
        "overwrite": strict_boolean(output, "overwrite"),
    }


def materialize_condition(
    plan: dict[str, Any],
    condition: ConditionSpec,
) -> Path:
    """Materialize one deterministic corrupted validation dataset."""
    condition_root = plan["workspace_directory"] / condition.name

    if condition_root.exists():
        if not plan["overwrite"]:
            raise FileExistsError(
                f"Robustness condition already exists: {condition_root}"
            )

        shutil.rmtree(condition_root)

    output_images = condition_root / "images" / "val"
    output_labels = condition_root / "labels" / "val"
    output_images.mkdir(parents=True)
    output_labels.mkdir(parents=True)

    for source_image in plan["images"]:
        relative_path = source_image.relative_to(plan["source_images"])
        source_label = (
            plan["source_labels"]
            / relative_path.with_suffix(".txt")
        )
        output_image = (
            output_images
            / relative_path.with_suffix(".png")
        )
        output_label = (
            output_labels
            / relative_path.with_suffix(".txt")
        )

        output_image.parent.mkdir(parents=True, exist_ok=True)
        output_label.parent.mkdir(parents=True, exist_ok=True)

        image = cv2.imread(str(source_image), cv2.IMREAD_COLOR)

        if image is None:
            raise ValueError(f"OpenCV could not read: {source_image}")

        seed = stable_image_seed(
            plan["seed"],
            relative_path.as_posix(),
            condition,
        )
        transformed = apply_corruption(
            image,
            condition,
            seed=seed,
        )

        written = cv2.imwrite(
            str(output_image),
            transformed,
            [cv2.IMWRITE_PNG_COMPRESSION, 3],
        )

        if not written:
            raise OSError(f"Could not write image: {output_image}")

        shutil.copy2(source_label, output_label)

    dataset_yaml = condition_root / "dataset.yaml"
    dataset_payload = {
        "path": str(condition_root),
        "train": "images/val",
        "val": "images/val",
        "names": plan["names"],
    }
    dataset_yaml.write_text(
        yaml.safe_dump(dataset_payload, sort_keys=False),
        encoding="utf-8",
    )

    return dataset_yaml


def percentage_drop(reference: float, observed: float) -> float:
    """Calculate a positive percentage degradation from a reference."""
    if reference <= 0.0:
        return 0.0

    return ((reference - observed) / reference) * 100.0


def evaluate_condition(
    model: YOLO,
    plan: dict[str, Any],
    condition: ConditionSpec,
    dataset_yaml: Path,
) -> dict[str, Any]:
    """Evaluate one clean or corrupted dataset condition."""
    start_time = time.perf_counter()
    metrics = model.val(
        data=str(dataset_yaml),
        split="val",
        imgsz=plan["image_size"],
        batch=plan["batch_size"],
        device=plan["device"],
        workers=plan["workers"],
        conf=plan["confidence"],
        iou=plan["iou"],
        max_det=plan["max_detections"],
        plots=False,
        save_json=False,
        verbose=False,
        project=str(plan["report_directory"] / "ultralytics"),
        name=condition.name,
        exist_ok=plan["overwrite"],
    )
    duration = time.perf_counter() - start_time

    return {
        "condition": condition.name,
        "corruption": condition.corruption,
        "severity": condition.severity,
        "parameters": condition.parameters,
        "image_count": len(plan["images"]),
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "duration_seconds": duration,
        "speed_ms": {
            key: float(value)
            for key, value in metrics.speed.items()
        },
    }


def write_csv_report(path: Path, records: list[dict[str, Any]]) -> None:
    """Write condition-level robustness metrics."""
    fieldnames = [
        "condition",
        "corruption",
        "severity",
        "parameters",
        "image_count",
        "precision",
        "recall",
        "map50",
        "map50_95",
        "map50_delta",
        "map50_95_delta",
        "map50_drop_percent",
        "map50_95_drop_percent",
        "duration_seconds",
    ]

    temporary_path = path.with_name(path.name + ".tmp")

    with temporary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for record in records:
            row = {key: record[key] for key in fieldnames}
            row["parameters"] = json.dumps(
                record["parameters"],
                sort_keys=True,
            )
            writer.writerow(row)

    os.replace(temporary_path, path)


def run_robustness_evaluation(
    plan: dict[str, Any],
) -> RobustnessEvaluationResult:
    """Materialize conditions and run the full robustness evaluation."""
    for output_path in (
        plan["workspace_directory"],
        plan["report_directory"],
    ):
        if output_path.exists():
            if not plan["overwrite"]:
                raise FileExistsError(
                    f"Robustness output already exists: {output_path}"
                )

            shutil.rmtree(output_path)

    plan["report_directory"].mkdir(parents=True)
    model = YOLO(str(plan["weights"]), task=plan["task"])
    records: list[dict[str, Any]] = []

    for condition in plan["conditions"]:
        if condition.corruption == "clean":
            dataset_yaml = plan["dataset_yaml"]
        else:
            dataset_yaml = materialize_condition(plan, condition)

        records.append(
            evaluate_condition(
                model,
                plan,
                condition,
                dataset_yaml,
            )
        )

    clean = records[0]

    for record in records:
        record["map50_delta"] = record["map50"] - clean["map50"]
        record["map50_95_delta"] = (
            record["map50_95"] - clean["map50_95"]
        )
        record["map50_drop_percent"] = percentage_drop(
            clean["map50"],
            record["map50"],
        )
        record["map50_95_drop_percent"] = percentage_drop(
            clean["map50_95"],
            record["map50_95"],
        )

    worst_map50 = max(
        records[1:],
        key=lambda record: record["map50_drop_percent"],
    )
    worst_map50_95 = max(
        records[1:],
        key=lambda record: record["map50_95_drop_percent"],
    )

    report = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "configuration": str(plan["config_path"]),
        "environment": {
            "ultralytics_version": ultralytics.__version__,
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
        },
        "model": {
            "weights": str(plan["weights"]),
            "task": plan["task"],
        },
        "dataset": {
            "yaml": str(plan["dataset_yaml"]),
            "split": plan["split"],
            "image_count": len(plan["images"]),
            "label_count": len(plan["labels"]),
            "class_count": len(plan["names"]),
        },
        "evaluation": {
            "image_size": plan["image_size"],
            "batch_size": plan["batch_size"],
            "device": plan["device"],
            "workers": plan["workers"],
            "seed": plan["seed"],
            "confidence": plan["confidence"],
            "iou": plan["iou"],
            "max_detections": plan["max_detections"],
        },
        "conditions": [
            asdict(condition)
            for condition in plan["conditions"]
        ],
        "results": records,
        "summary": {
            "clean_map50": clean["map50"],
            "clean_map50_95": clean["map50_95"],
            "worst_map50_condition": worst_map50["condition"],
            "worst_map50_drop_percent": (
                worst_map50["map50_drop_percent"]
            ),
            "worst_map50_95_condition": worst_map50_95["condition"],
            "worst_map50_95_drop_percent": (
                worst_map50_95["map50_95_drop_percent"]
            ),
        },
    }

    temporary_json = plan["json_path"].with_name(
        plan["json_path"].name + ".tmp"
    )
    temporary_json.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_json, plan["json_path"])
    write_csv_report(plan["csv_path"], records)

    return RobustnessEvaluationResult(
        json_path=plan["json_path"],
        csv_path=plan["csv_path"],
        report=report,
    )


def print_preflight(plan: dict[str, Any]) -> None:
    """Print the validated robustness evaluation plan."""
    corrupted_conditions = [
        condition
        for condition in plan["conditions"]
        if condition.corruption != "clean"
    ]
    generated_image_count = (
        len(plan["images"]) * len(corrupted_conditions)
    )

    print()
    print("Robustness evaluation preflight completed.")
    print(f"Checkpoint: {plan['weights']}")
    print(f"Validation images: {len(plan['images'])}")
    print(f"Validation labels: {len(plan['labels'])}")
    print(f"Classes: {len(plan['names'])}")
    print(f"Conditions: {len(plan['conditions'])}")
    print(f"Corrupted conditions: {len(corrupted_conditions)}")
    print(f"Generated corrupted images: {generated_image_count}")

    for condition in plan["conditions"]:
        print(
            f"- {condition.name}: "
            f"{json.dumps(condition.parameters, sort_keys=True)}"
        )

    print(f"Workspace: {plan['workspace_directory']}")
    print(f"JSON report: {plan['json_path']}")
    print(f"CSV report: {plan['csv_path']}")
    print("Evaluation was not started because --preflight-only was used.")


def run_command(
    config_path: str | Path,
    *,
    preflight_only: bool,
) -> int:
    """Run the robustness preflight or full evaluation."""
    plan = build_plan(config_path)

    if preflight_only:
        print_preflight(plan)
        return 0

    result = run_robustness_evaluation(plan)
    summary = result.report["summary"]

    print()
    print("Robustness evaluation completed.")
    print(f"JSON report: {result.json_path}")
    print(f"CSV report: {result.csv_path}")
    print(f"Clean mAP50: {summary['clean_map50']}")
    print(f"Clean mAP50-95: {summary['clean_map50_95']}")
    print(
        "Worst mAP50 condition: "
        f"{summary['worst_map50_condition']}"
    )
    print(
        "Worst mAP50 drop: "
        f"{summary['worst_map50_drop_percent']}%"
    )

    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the robustness evaluation CLI."""
    args = parse_arguments(arguments)

    try:
        return run_command(
            args.config,
            preflight_only=args.preflight_only,
        )
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        print(f"Robustness evaluation error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
