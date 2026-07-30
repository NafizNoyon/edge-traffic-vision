from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import psutil
import torch
import ultralytics
import yaml
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark repeated road-object inference runs."
    )
    parser.add_argument(
        "--config",
        default="configs/benchmark.yaml",
        help="Path to the benchmark YAML configuration.",
    )
    return parser.parse_args()


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value)

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate the benchmark configuration."""
    if not config_path.exists():
        raise FileNotFoundError(
            f"Benchmark configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("The benchmark configuration must be a YAML mapping.")

    required_sections = {
        "model",
        "input",
        "inference",
        "road_classes",
        "benchmark",
        "output",
    }
    missing_sections = required_sections.difference(config)

    if missing_sections:
        missing = ", ".join(sorted(missing_sections))
        raise ValueError(f"Missing configuration sections: {missing}")

    warmup_runs = int(config["benchmark"]["warmup_runs"])
    timed_runs = int(config["benchmark"]["timed_runs"])

    if warmup_runs < 0:
        raise ValueError("warmup_runs cannot be negative.")

    if timed_runs < 2:
        raise ValueError("timed_runs must be at least 2.")

    if bool(config["benchmark"].get("save_predictions", False)):
        raise ValueError(
            "save_predictions must be false because file writing distorts latency."
        )

    return config


def synchronize_device(device: str) -> None:
    """Synchronize CUDA operations when a CUDA device is used."""
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def calculate_statistics(values: list[float]) -> dict[str, float]:
    """Calculate descriptive statistics for a collection of values."""
    if not values:
        raise ValueError("Cannot calculate statistics for an empty collection.")

    return {
        "mean": round(statistics.mean(values), 3),
        "median": round(statistics.median(values), 3),
        "standard_deviation": round(statistics.stdev(values), 3),
        "minimum": round(min(values), 3),
        "maximum": round(max(values), 3),
        "p95": round(float(np.percentile(values, 95)), 3),
    }


def load_image(source_path: Path) -> np.ndarray:
    """Load the benchmark image into memory before timing begins."""
    image = cv2.imread(str(source_path))

    if image is None:
        raise ValueError(f"OpenCV could not read the input image: {source_path}")

    return image


def create_predict_arguments(
    image: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Create the shared Ultralytics prediction arguments."""
    model_config = config["model"]
    inference_config = config["inference"]

    return {
        "source": image,
        "device": str(model_config["device"]),
        "imgsz": int(model_config["image_size"]),
        "conf": float(inference_config["confidence_threshold"]),
        "iou": float(inference_config["iou_threshold"]),
        "max_det": int(inference_config["max_detections"]),
        "classes": sorted(int(value) for value in config["road_classes"]),
        "save": False,
        "save_txt": False,
        "verbose": bool(config["benchmark"].get("verbose", False)),
    }


def run_warmup(
    model: YOLO,
    predict_arguments: dict[str, Any],
    warmup_runs: int,
    device: str,
) -> None:
    """Run untimed model warm-up iterations."""
    for _ in range(warmup_runs):
        model.predict(**predict_arguments)
        synchronize_device(device)


def run_timed_iterations(
    model: YOLO,
    predict_arguments: dict[str, Any],
    timed_runs: int,
    device: str,
) -> list[dict[str, float | int]]:
    """Run repeated timed inference iterations."""
    records: list[dict[str, float | int]] = []

    for run_index in range(1, timed_runs + 1):
        synchronize_device(device)
        start_time = time.perf_counter_ns()

        results = model.predict(**predict_arguments)

        synchronize_device(device)
        end_time = time.perf_counter_ns()

        if not results:
            raise RuntimeError(
                f"The model returned no result during timed run {run_index}."
            )

        result = results[0]
        speed = result.speed or {}

        preprocess_ms = float(speed.get("preprocess", 0.0))
        inference_ms = float(speed.get("inference", 0.0))
        postprocess_ms = float(speed.get("postprocess", 0.0))
        pipeline_ms = preprocess_ms + inference_ms + postprocess_ms
        wall_clock_ms = (end_time - start_time) / 1_000_000

        detection_count = (
            len(result.boxes)
            if result.boxes is not None
            else 0
        )

        records.append(
            {
                "run": run_index,
                "wall_clock_ms": round(wall_clock_ms, 3),
                "preprocess_ms": round(preprocess_ms, 3),
                "inference_ms": round(inference_ms, 3),
                "postprocess_ms": round(postprocess_ms, 3),
                "model_pipeline_ms": round(pipeline_ms, 3),
                "detection_count": detection_count,
            }
        )

    return records


def create_report(
    config: dict[str, Any],
    config_path: Path,
    model_path: Path,
    source_path: Path,
    records: list[dict[str, float | int]],
) -> dict[str, Any]:
    """Create the complete benchmark report."""
    wall_clock_values = [
        float(record["wall_clock_ms"])
        for record in records
    ]
    preprocess_values = [
        float(record["preprocess_ms"])
        for record in records
    ]
    inference_values = [
        float(record["inference_ms"])
        for record in records
    ]
    postprocess_values = [
        float(record["postprocess_ms"])
        for record in records
    ]
    pipeline_values = [
        float(record["model_pipeline_ms"])
        for record in records
    ]

    wall_clock_statistics = calculate_statistics(wall_clock_values)
    mean_wall_clock_ms = wall_clock_statistics["mean"]
    throughput_fps = (
        round(1000.0 / mean_wall_clock_ms, 3)
        if mean_wall_clock_ms > 0
        else None
    )

    return {
        "benchmark_metadata": {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "configuration": str(config_path),
            "model": str(model_path),
            "source": str(source_path),
            "device": str(config["model"]["device"]),
            "image_size": int(config["model"]["image_size"]),
            "warmup_runs": int(config["benchmark"]["warmup_runs"]),
            "timed_runs": int(config["benchmark"]["timed_runs"]),
            "road_class_ids": [
                int(value)
                for value in config["road_classes"]
            ],
        },
        "environment": {
            "operating_system": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "total_memory_gb": round(
                psutil.virtual_memory().total / (1024 ** 3),
                3,
            ),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "ultralytics_version": ultralytics.__version__,
            "opencv_version": cv2.__version__,
            "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
        },
        "summary": {
            "wall_clock_latency_ms": wall_clock_statistics,
            "preprocess_latency_ms": calculate_statistics(preprocess_values),
            "inference_latency_ms": calculate_statistics(inference_values),
            "postprocess_latency_ms": calculate_statistics(postprocess_values),
            "model_pipeline_latency_ms": calculate_statistics(pipeline_values),
            "throughput_fps_from_mean_wall_clock": throughput_fps,
            "detection_counts": sorted(
                {
                    int(record["detection_count"])
                    for record in records
                }
            ),
        },
        "runs": records,
    }


def write_json_report(report: dict[str, Any], output_path: Path) -> None:
    """Write the complete benchmark report as JSON."""
    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )


def write_csv_records(
    records: list[dict[str, float | int]],
    output_path: Path,
) -> None:
    """Write individual timed-run measurements as CSV."""
    if not records:
        raise ValueError("No benchmark records are available for CSV export.")

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(records[0].keys()),
        )
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    """Execute the scientific inference benchmark."""
    args = parse_arguments()

    config_path = resolve_project_path(args.config)
    config = load_config(config_path)

    model_path = resolve_project_path(config["model"]["weights"])
    source_path = resolve_project_path(config["input"]["source"])
    output_directory = resolve_project_path(config["output"]["directory"])

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    if not source_path.exists():
        raise FileNotFoundError(f"Input image not found: {source_path}")

    output_directory.mkdir(parents=True, exist_ok=True)

    device = str(config["model"]["device"])
    warmup_runs = int(config["benchmark"]["warmup_runs"])
    timed_runs = int(config["benchmark"]["timed_runs"])

    image = load_image(source_path)
    model = YOLO(str(model_path))
    predict_arguments = create_predict_arguments(image, config)

    print(f"Device: {device}")
    print(f"Warm-up runs: {warmup_runs}")
    print(f"Timed runs: {timed_runs}")
    print("Running warm-up iterations...")

    run_warmup(
        model=model,
        predict_arguments=predict_arguments,
        warmup_runs=warmup_runs,
        device=device,
    )

    print("Running timed iterations...")

    records = run_timed_iterations(
        model=model,
        predict_arguments=predict_arguments,
        timed_runs=timed_runs,
        device=device,
    )

    report = create_report(
        config=config,
        config_path=config_path,
        model_path=model_path,
        source_path=source_path,
        records=records,
    )

    json_path = output_directory / config["output"]["json_filename"]
    csv_path = output_directory / config["output"]["csv_filename"]

    write_json_report(report, json_path)
    write_csv_records(records, csv_path)

    summary = report["summary"]
    wall_clock = summary["wall_clock_latency_ms"]

    print()
    print("Benchmark completed.")
    print(f"Mean wall-clock latency: {wall_clock['mean']:.3f} ms")
    print(f"Median wall-clock latency: {wall_clock['median']:.3f} ms")
    print(f"P95 wall-clock latency: {wall_clock['p95']:.3f} ms")
    print(
        "Throughput from mean wall-clock latency: "
        f"{summary['throughput_fps_from_mean_wall_clock']:.3f} FPS"
    )
    print(f"JSON report: {json_path}")
    print(f"CSV report: {csv_path}")


if __name__ == "__main__":
    main()