from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from edge_traffic_vision.inference import video


def create_plan_files(tmp_path: Path) -> Path:
    """Create a minimal valid video-inference configuration."""
    model = tmp_path / "model.onnx"
    model.write_bytes(b"model-bytes")
    model_hash = hashlib.sha256(model.read_bytes()).hexdigest()

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"artifact": {"sha256": model_hash}}),
        encoding="utf-8",
    )

    dataset = tmp_path / "dataset.yaml"
    dataset.write_text(
        yaml.safe_dump({"names": {0: "car", 1: "person"}}),
        encoding="utf-8",
    )

    config = tmp_path / "video.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model": {
                    "onnx_model": str(model),
                    "manifest": str(manifest),
                    "dataset_yaml": str(dataset),
                    "image_size": 320,
                    "class_count": 2,
                },
                "source": {"value": "0"},
                "runtime": {
                    "provider": "CPUExecutionProvider",
                    "threads": 2,
                    "confidence": 0.2,
                    "iou": 0.6,
                    "max_detections": 100,
                    "max_frames": 0,
                    "warmup_frames": 5,
                },
                "output": {
                    "save_video": True,
                    "video_path": str(tmp_path / "output.mp4"),
                    "report_path": str(tmp_path / "report.json"),
                    "codec": "mp4v",
                    "display": False,
                    "draw_labels": True,
                    "draw_fps": True,
                    "line_thickness": 2,
                    "overwrite": False,
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    return config


def test_parse_arguments_uses_default_config() -> None:
    args = video.parse_arguments([])

    assert args.config == video.DEFAULT_CONFIG_PATH
    assert args.preflight_only is False
    assert args.source is None


def test_parse_arguments_accepts_overrides() -> None:
    args = video.parse_arguments(
        [
            "--source",
            "1",
            "--max-frames",
            "24",
            "--preflight-only",
        ]
    )

    assert args.source == "1"
    assert args.max_frames == 24
    assert args.preflight_only is True


def test_positive_integer_rejects_boolean() -> None:
    with pytest.raises(TypeError, match="integer"):
        video.positive_integer({"value": True}, "value")


def test_non_negative_integer_accepts_zero() -> None:
    assert video.non_negative_integer({"value": 0}, "value") == 0


def test_parse_class_names_accepts_list() -> None:
    assert video.parse_class_names(["car", "person"]) == {
        0: "car",
        1: "person",
    }


def test_parse_class_names_rejects_non_contiguous_mapping() -> None:
    with pytest.raises(ValueError, match="contiguous"):
        video.parse_class_names({0: "car", 2: "person"})


def test_parse_source_value_accepts_camera() -> None:
    source, kind = video.parse_source_value("0")

    assert source == 0
    assert kind == "camera"


def test_parse_source_value_rejects_missing_file(
    tmp_path: Path,
) -> None:
    with pytest.raises(FileNotFoundError):
        video.parse_source_value(tmp_path / "missing.mp4")


def test_preprocess_frame_returns_normalized_tensor() -> None:
    frame = np.full((240, 320, 3), 128, dtype=np.uint8)
    tensor = video.preprocess_frame(frame, 320)

    assert tensor.shape == (1, 3, 320, 320)
    assert tensor.dtype == np.float32
    assert float(tensor.min()) >= 0.0
    assert float(tensor.max()) <= 1.0


def test_channel_first_output_transposes_anchor_first() -> None:
    array = np.zeros((1, 10, 6), dtype=np.float32)
    normalized = video.channel_first_output(array, class_count=2)

    assert normalized.shape == (1, 6, 10)


def test_postprocess_output_returns_detection() -> None:
    prediction = np.zeros((1, 6, 1), dtype=np.float32)
    prediction[0, :4, 0] = [160.0, 160.0, 80.0, 60.0]
    prediction[0, 4, 0] = 0.9
    prediction[0, 5, 0] = 0.1

    detections = video.postprocess_output(
        prediction,
        original_shape=(240, 320),
        image_size=320,
        class_count=2,
        confidence=0.2,
        iou=0.6,
        max_detections=100,
    )

    assert detections.shape == (1, 6)
    assert detections[0, 4] == pytest.approx(0.9)
    assert int(detections[0, 5]) == 0


def test_draw_detections_changes_frame() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detections = np.array(
        [[10.0, 10.0, 60.0, 60.0, 0.9, 0.0]],
        dtype=np.float32,
    )

    annotated = video.draw_detections(
        frame,
        detections,
        {0: "car"},
        line_thickness=2,
        draw_labels=True,
    )

    assert annotated.shape == frame.shape
    assert not np.array_equal(annotated, frame)


def test_calculate_latency_statistics() -> None:
    summary = video.calculate_latency_statistics([10.0, 20.0])

    assert summary["mean_ms"] == pytest.approx(15.0)
    assert summary["throughput_fps"] == pytest.approx(1000.0 / 15.0)


def test_calculate_running_fps_uses_running_total() -> None:
    fps = video.calculate_running_fps(
        measured_total_ms=10.0,
        measured_frames=1,
        current_frame_ms=10.0,
    )

    assert fps == pytest.approx(100.0)


def test_calculate_running_fps_rejects_negative_count() -> None:
    with pytest.raises(ValueError, match="cannot be negative"):
        video.calculate_running_fps(
            measured_total_ms=10.0,
            measured_frames=-1,
            current_frame_ms=10.0,
        )


def test_build_plan_rejects_negative_warmup(
    tmp_path: Path,
) -> None:
    config = create_plan_files(tmp_path)
    payload = yaml.safe_load(config.read_text(encoding="utf-8"))
    payload["runtime"]["warmup_frames"] = -1
    config.write_text(
        yaml.safe_dump(payload, sort_keys=False),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="cannot be negative"):
        video.build_plan(config)


def test_validate_video_path_rejects_text_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must use one of"):
        video.validate_video_path(tmp_path / "output.txt", "Output")


def test_build_plan_accepts_camera_without_opening_it(
    tmp_path: Path,
) -> None:
    config = create_plan_files(tmp_path)
    plan = video.build_plan(config)

    assert plan["source"] == 0
    assert plan["source_kind"] == "camera"
    assert plan["class_count"] == 2
    assert plan["max_frames"] == 0
    assert plan["warmup_frames"] == 5


def test_build_plan_rejects_manifest_hash_mismatch(
    tmp_path: Path,
) -> None:
    config = create_plan_files(tmp_path)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"artifact": {"sha256": "incorrect"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="SHA-256"):
        video.build_plan(config)


def test_main_returns_two_for_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_command(*args: object, **kwargs: object) -> int:
        raise RuntimeError("failed")

    monkeypatch.setattr(video, "run_command", fail_command)

    assert video.main(["--preflight-only"]) == 2
    assert "Video inference error: failed" in capsys.readouterr().err


def test_main_returns_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        video,
        "run_command",
        lambda *args, **kwargs: 0,
    )

    assert video.main(["--preflight-only"]) == 0
