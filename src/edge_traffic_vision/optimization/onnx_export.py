from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnx
import onnxruntime as ort
import ultralytics
import yaml
from onnx import TensorProto, checker
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG_PATH = Path("configs/onnx_export.yaml")


@dataclass(frozen=True)
class OnnxExportResult:
    """Paths and metadata produced by one ONNX export."""

    onnx_path: Path
    manifest_path: Path
    manifest: dict[str, Any]


def parse_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse ONNX export command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Export an Ultralytics detection checkpoint to a "
            "validated ONNX artifact."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to the ONNX export YAML configuration. "
            f"Default: {DEFAULT_CONFIG_PATH.as_posix()}"
        ),
    )
    return parser.parse_args(arguments)


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value)

    if path.is_absolute():
        return path.resolve()

    return (PROJECT_ROOT / path).resolve()


def load_config(path: Path) -> dict[str, Any]:
    """Load an ONNX export configuration."""
    if not path.is_file():
        raise FileNotFoundError(
            f"ONNX export configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8-sig") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise TypeError("ONNX export configuration must be a mapping.")

    return config


def mapping_section(
    config: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    """Return one required configuration mapping."""
    section = config.get(name)

    if not isinstance(section, dict):
        raise TypeError(f"ONNX export section must be a mapping: {name}")

    return section


def required_value(section: dict[str, Any], name: str) -> Any:
    """Return one required configuration value."""
    if name not in section:
        raise ValueError(f"Required ONNX export value is missing: {name}")

    return section[name]


def non_empty_string(section: dict[str, Any], name: str) -> str:
    """Parse a required non-empty string."""
    value = required_value(section, name)

    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"ONNX export value must be a string: {name}")

    return value.strip()


def positive_integer(section: dict[str, Any], name: str) -> int:
    """Parse a required positive integer."""
    value = required_value(section, name)

    if isinstance(value, bool):
        raise TypeError(f"ONNX export value must be an integer: {name}")

    try:
        parsed = int(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"ONNX export value must be an integer: {name}"
        ) from error

    if parsed <= 0:
        raise ValueError(
            f"ONNX export value must be positive: {name}"
        )

    return parsed


def strict_boolean(section: dict[str, Any], name: str) -> bool:
    """Parse a required boolean without coercion."""
    value = required_value(section, name)

    if not isinstance(value, bool):
        raise TypeError(f"ONNX export value must be boolean: {name}")

    return value


def output_filename(
    section: dict[str, Any],
    name: str,
    suffix: str,
) -> str:
    """Validate an output filename and its required suffix."""
    value = non_empty_string(section, name)
    path = Path(value)

    if path.name != value:
        raise ValueError(
            f"ONNX export output must be a filename only: {name}"
        )

    if path.suffix.lower() != suffix:
        raise ValueError(
            f"ONNX export filename {name} must end with {suffix}."
        )

    return value


def file_sha256(path: Path) -> str:
    """Calculate the SHA-256 digest of a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def display_project_path(path: Path) -> str:
    """Display project paths without unnecessary machine prefixes."""
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def dimension_value(dimension: Any) -> int | str | None:
    """Return an ONNX tensor dimension value."""
    if dimension.HasField("dim_value"):
        return int(dimension.dim_value)

    if dimension.HasField("dim_param"):
        return str(dimension.dim_param)

    return None


def value_info_record(value_info: Any) -> dict[str, Any]:
    """Convert ONNX value information into serializable metadata."""
    tensor_type = value_info.type.tensor_type

    return {
        "name": value_info.name,
        "element_type": TensorProto.DataType.Name(
            tensor_type.elem_type
        ),
        "shape": [
            dimension_value(dimension)
            for dimension in tensor_type.shape.dim
        ],
    }


def inspect_onnx_model(path: Path) -> dict[str, Any]:
    """Validate an ONNX graph and inspect its public tensors."""
    model = onnx.load(str(path))
    checker.check_model(model)

    session = ort.InferenceSession(
        str(path),
        providers=["CPUExecutionProvider"],
    )

    if "CPUExecutionProvider" not in session.get_providers():
        raise RuntimeError("ONNX Runtime CPU provider is unavailable.")

    return {
        "checker_passed": True,
        "providers": session.get_providers(),
        "inputs": [
            value_info_record(value)
            for value in model.graph.input
        ],
        "outputs": [
            value_info_record(value)
            for value in model.graph.output
        ],
    }


def export_onnx(config_path: str | Path) -> OnnxExportResult:
    """Export and validate one configured ONNX artifact."""
    resolved_config = resolve_project_path(config_path)
    config = load_config(resolved_config)

    model_section = mapping_section(config, "model")
    export_section = mapping_section(config, "export")
    output_section = mapping_section(config, "output")

    weights = resolve_project_path(
        non_empty_string(model_section, "weights")
    )
    task = non_empty_string(model_section, "task")

    if task != "detect":
        raise ValueError("Only the detect ONNX export task is supported.")

    if not weights.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {weights}")

    image_size = positive_integer(export_section, "image_size")
    batch_size = positive_integer(export_section, "batch_size")
    opset = positive_integer(export_section, "opset")
    dynamic = strict_boolean(export_section, "dynamic")
    simplify = strict_boolean(export_section, "simplify")
    device = non_empty_string(export_section, "device")

    output_directory = resolve_project_path(
        non_empty_string(output_section, "directory")
    )
    onnx_filename = output_filename(
        output_section,
        "onnx_filename",
        ".onnx",
    )
    manifest_filename = output_filename(
        output_section,
        "manifest_filename",
        ".json",
    )
    overwrite = strict_boolean(output_section, "overwrite")

    onnx_path = output_directory / onnx_filename
    manifest_path = output_directory / manifest_filename

    if not overwrite:
        for existing_path in (onnx_path, manifest_path):
            if existing_path.exists():
                raise FileExistsError(
                    f"ONNX export output already exists: {existing_path}"
                )

    output_directory.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix=".onnx-export-",
        dir=output_directory,
    ) as temporary_value:
        temporary_directory = Path(temporary_value)
        temporary_checkpoint = temporary_directory / "source.pt"
        shutil.copy2(weights, temporary_checkpoint)

        model = YOLO(str(temporary_checkpoint), task=task)
        exported_value = model.export(
            format="onnx",
            imgsz=image_size,
            batch=batch_size,
            dynamic=dynamic,
            simplify=simplify,
            opset=opset,
            device=device,
        )

        exported_path = Path(str(exported_value)).resolve()

        if not exported_path.is_file():
            raise RuntimeError(
                f"Exported ONNX artifact was not found: {exported_path}"
            )

        if exported_path.parent != temporary_directory.resolve():
            raise RuntimeError(
                f"Unexpected ONNX export location: {exported_path}"
            )

        graph_metadata = inspect_onnx_model(exported_path)

        manifest: dict[str, Any] = {
            "created_at_utc": datetime.now(UTC).isoformat(),
            "configuration": display_project_path(resolved_config),
            "source": {
                "checkpoint": display_project_path(weights),
                "bytes": weights.stat().st_size,
                "sha256": file_sha256(weights),
                "task": task,
            },
            "export": {
                "format": "onnx",
                "image_size": image_size,
                "batch_size": batch_size,
                "dynamic": dynamic,
                "simplify": simplify,
                "opset": opset,
                "device": device,
            },
            "artifact": {
                "path": display_project_path(onnx_path),
                "bytes": exported_path.stat().st_size,
                "sha256": file_sha256(exported_path),
            },
            "validation": graph_metadata,
            "environment": {
                "ultralytics_version": ultralytics.__version__,
                "onnx_version": onnx.__version__,
                "onnxruntime_version": ort.__version__,
            },
        }

        temporary_manifest = temporary_directory / "manifest.json"
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2) + "\n",
            encoding="utf-8",
        )

        os.replace(exported_path, onnx_path)
        os.replace(temporary_manifest, manifest_path)

    return OnnxExportResult(
        onnx_path=onnx_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def run_export_command(config_path: str | Path) -> int:
    """Execute an ONNX export and print its summary."""
    result = export_onnx(config_path)
    artifact = result.manifest["artifact"]
    validation = result.manifest["validation"]

    print()
    print("ONNX export completed.")
    print(f"ONNX artifact: {result.onnx_path}")
    print(f"Manifest: {result.manifest_path}")
    print(f"Artifact size: {artifact['bytes']} bytes")
    print(f"Artifact SHA-256: {artifact['sha256']}")
    print(
        "Providers: "
        f"{', '.join(validation['providers'])}"
    )
    print(f"Inputs: {validation['inputs']}")
    print(f"Outputs: {validation['outputs']}")

    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    """Run the ONNX export CLI."""
    args = parse_arguments(arguments)

    try:
        return run_export_command(args.config)
    except (
        KeyError,
        OSError,
        RuntimeError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        print(f"ONNX export error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
