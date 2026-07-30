from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run baseline road-object detection using an Ultralytics model."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to an input image or video.",
    )
    parser.add_argument(
        "--config",
        default="configs/baseline_inference.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional output run name.",
    )
    return parser.parse_args()


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value)
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def load_config(config_path: Path) -> dict[str, Any]:
    """Load and validate the YAML configuration."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    required_sections = {"model", "inference", "output", "road_classes"}
    missing_sections = required_sections.difference(config)

    if missing_sections:
        missing = ", ".join(sorted(missing_sections))
        raise ValueError(f"Missing configuration sections: {missing}")

    return config


def get_class_name(names: dict[int, str] | list[str], class_id: int) -> str:
    """Return the readable class name for a class ID."""
    if isinstance(names, dict):
        return names[class_id]
    return names[class_id]


def create_result_summary(
    result: Any,
    model_names: dict[int, str] | list[str],
    source_path: Path,
    model_path: Path,
    device: str,
) -> dict[str, Any]:
    """Convert one Ultralytics result into a JSON-serializable summary."""
    detections: list[dict[str, Any]] = []
    class_counter: Counter[str] = Counter()

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = get_class_name(model_names, class_id)
            confidence = float(box.conf.item())
            coordinates = [round(float(value), 2) for value in box.xyxy[0].tolist()]

            class_counter[class_name] += 1
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(confidence, 4),
                    "bounding_box_xyxy": coordinates,
                }
            )

    speed = {
        key: round(float(value), 3)
        for key, value in result.speed.items()
    }

    total_time_ms = round(sum(speed.values()), 3)
    estimated_fps = round(1000.0 / total_time_ms, 3) if total_time_ms > 0 else None

    return {
        "source": str(source_path),
        "model": str(model_path),
        "device": device,
        "image_shape": list(result.orig_shape),
        "number_of_detections": len(detections),
        "class_counts": dict(class_counter),
        "speed_ms": speed,
        "total_processing_time_ms": total_time_ms,
        "single_image_estimated_fps": estimated_fps,
        "detections": detections,
    }


def main() -> None:
    """Run baseline inference and save structured results."""
    args = parse_arguments()

    config_path = resolve_project_path(args.config)
    source_path = resolve_project_path(args.source)
    config = load_config(config_path)

    if not source_path.exists():
        raise FileNotFoundError(f"Input source not found: {source_path}")

    model_config = config["model"]
    inference_config = config["inference"]
    output_config = config["output"]

    model_path = resolve_project_path(model_config["weights"])
    output_directory = resolve_project_path(output_config["project_directory"])
    run_name = args.run_name or output_config["run_name"]
    device = str(model_config["device"])

    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    road_class_ids = sorted(int(class_id) for class_id in config["road_classes"])

    model = YOLO(str(model_path))

    results = model.predict(
        source=str(source_path),
        device=device,
        imgsz=int(model_config["image_size"]),
        conf=float(inference_config["confidence_threshold"]),
        iou=float(inference_config["iou_threshold"]),
        max_det=int(inference_config["max_detections"]),
        classes=road_class_ids,
        save=bool(inference_config["save_images"]),
        save_txt=bool(inference_config["save_labels"]),
        save_conf=bool(inference_config["save_confidence"]),
        project=str(output_directory),
        name=run_name,
        exist_ok=True,
    )

    run_directory = output_directory / run_name
    run_directory.mkdir(parents=True, exist_ok=True)

    summaries = [
        create_result_summary(
            result=result,
            model_names=model.names,
            source_path=source_path,
            model_path=model_path,
            device=device,
        )
        for result in results
    ]

    summary_path = run_directory / "summary.json"
    summary_path.write_text(
        json.dumps(summaries, indent=2),
        encoding="utf-8",
    )

    print(f"Processed files: {len(results)}")
    print(f"Results directory: {run_directory}")
    print(f"Summary file: {summary_path}")


if __name__ == "__main__":
    main()
