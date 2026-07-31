from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import yaml

from edge_traffic_vision.data.engine import run_validation
from edge_traffic_vision.data.reporting import write_validation_reports
from edge_traffic_vision.data.validator import load_config

DEFAULT_CONFIG_PATH = Path(
    "configs/dataset_validation.yaml"
)


def parse_arguments(
    arguments: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Parse dataset validation command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Validate a YOLO object-detection dataset and "
            "generate JSON and CSV quality reports."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=(
            "Path to the dataset validation YAML configuration. "
            f"Default: {DEFAULT_CONFIG_PATH.as_posix()}"
        ),
    )

    return parser.parse_args(arguments)


def _print_issue_summary(
    issue_codes: Counter[str],
) -> None:
    """Print validation issue counts grouped by code."""
    if not issue_codes:
        return

    print("Issue summary:")

    for code, count in sorted(issue_codes.items()):
        print(f"  {code}: {count}")


def run_dataset_check(
    config_path: str | Path,
) -> int:
    """Run dataset validation and return a process exit code."""
    config = load_config(config_path)
    result = run_validation(config)

    report_paths = write_validation_reports(
        result,
        config,
    )

    status = (
        "VALID"
        if result.is_valid
        else "INVALID"
    )

    print()
    print("Dataset validation completed.")
    print(f"Status: {status}")
    print(
        f"Images: {result.inventory.image_count}"
    )
    print(
        f"Labels: {result.inventory.label_count}"
    )
    print(
        f"Matched pairs: "
        f"{result.inventory.matched_count}"
    )
    print(
        f"Annotations: {result.annotation_count}"
    )
    print(f"Issues: {result.issue_count}")
    print(f"Errors: {result.error_count}")

    _print_issue_summary(
        Counter(
            issue.code
            for issue in result.issues
        )
    )

    print(
        f"JSON report: {report_paths.json_path}"
    )
    print(
        f"CSV report: {report_paths.csv_path}"
    )

    if (
        not result.is_valid
        and config.reporting.fail_on_error
    ):
        return 1

    return 0


def main(
    arguments: Sequence[str] | None = None,
) -> int:
    """Run the dataset validation CLI."""
    args = parse_arguments(arguments)

    try:
        return run_dataset_check(args.config)
    except (
        OSError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as error:
        print(
            f"Dataset validation error: {error}",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())