from __future__ import annotations

import argparse
import ast
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

DISTRIBUTION_NAME = "edge-traffic-vision"
LICENSE_FILENAME = "LICENSE"

FORBIDDEN_ARTIFACT_SUFFIXES = {
    ".avi",
    ".engine",
    ".mov",
    ".mp4",
    ".onnx",
    ".pt",
    ".tflite",
}


class ReleaseContractError(RuntimeError):
    """Raised when release source or artifacts violate the contract."""


def normalize_line_endings(text: str) -> str:
    """Normalize platform-specific text line endings."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def load_project_metadata(project_root: Path) -> dict:
    """Load project metadata from pyproject.toml."""
    pyproject = project_root / "pyproject.toml"

    return tomllib.loads(
        pyproject.read_text(encoding="utf-8")
    )["project"]


def load_source_version(project_root: Path) -> str:
    """Read the package version without importing runtime dependencies."""
    package_init = (
        project_root
        / "src"
        / "edge_traffic_vision"
        / "__init__.py"
    )

    module = ast.parse(
        package_init.read_text(encoding="utf-8")
    )

    assignments = [
        node
        for node in module.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name)
            and target.id == "__version__"
            for target in node.targets
        )
    ]

    if len(assignments) != 1:
        raise ReleaseContractError(
            "Expected exactly one __version__ assignment."
        )

    version = ast.literal_eval(assignments[0].value)

    if not isinstance(version, str):
        raise ReleaseContractError(
            "__version__ must be a string literal."
        )

    return version


def verify_source_contract(
    project_root: Path,
    expected_tag: str | None,
) -> str:
    """Verify source metadata, version, license, and optional tag."""
    project = load_project_metadata(project_root)
    metadata_version = project["version"]
    source_version = load_source_version(project_root)

    if source_version != metadata_version:
        raise ReleaseContractError(
            f"Source version {source_version} does not match "
            f"metadata version {metadata_version}."
        )

    if project.get("license") != "MIT":
        raise ReleaseContractError(
            "Project license expression must be MIT."
        )

    if project.get("license-files") != [LICENSE_FILENAME]:
        raise ReleaseContractError(
            "Project license-files must contain only LICENSE."
        )

    license_path = project_root / LICENSE_FILENAME

    if not license_path.is_file():
        raise ReleaseContractError("LICENSE file is missing.")

    license_text = normalize_line_endings(
        license_path.read_text(encoding="utf-8")
    )

    if not license_text.startswith("MIT License\n"):
        raise ReleaseContractError(
            "LICENSE does not contain the MIT License text."
        )

    if expected_tag is not None:
        expected = f"v{metadata_version}"

        if expected_tag != expected:
            raise ReleaseContractError(
                f"Tag mismatch: expected {expected}, "
                f"received {expected_tag}."
            )

    print("SOURCE RELEASE CONTRACT: PASS")
    print(f"Version: {metadata_version}")
    print("License expression: MIT")

    if expected_tag is not None:
        print(f"Release tag: {expected_tag}")

    return metadata_version


def forbidden_artifacts(names: list[str]) -> list[str]:
    """Return bundled model and video artifacts that are forbidden."""
    return sorted(
        name
        for name in names
        if Path(name).suffix.lower()
        in FORBIDDEN_ARTIFACT_SUFFIXES
    )


def verify_distribution_contract(
    project_root: Path,
    dist_dir: Path,
    expected_version: str,
) -> None:
    """Verify wheel and source-distribution release contents."""
    wheels = sorted(dist_dir.glob("*.whl"))
    source_distributions = sorted(dist_dir.glob("*.tar.gz"))

    if len(wheels) != 1:
        raise ReleaseContractError(
            f"Expected one wheel, found {len(wheels)}."
        )

    if len(source_distributions) != 1:
        raise ReleaseContractError(
            "Expected one source distribution, found "
            f"{len(source_distributions)}."
        )

    source_license = normalize_line_endings(
        (
            project_root / LICENSE_FILENAME
        ).read_text(encoding="utf-8")
    )

    wheel = wheels[0]

    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()

        metadata_names = [
            name
            for name in wheel_names
            if name.endswith(".dist-info/METADATA")
        ]
        license_names = [
            name
            for name in wheel_names
            if name.endswith(
                ".dist-info/licenses/LICENSE"
            )
        ]

        if len(metadata_names) != 1:
            raise ReleaseContractError(
                "Wheel must contain exactly one METADATA file."
            )

        if len(license_names) != 1:
            raise ReleaseContractError(
                "Wheel must contain exactly one LICENSE file."
            )

        metadata_text = archive.read(
            metadata_names[0]
        ).decode("utf-8")

        metadata = Parser().parsestr(metadata_text)

        if metadata["Name"] != DISTRIBUTION_NAME:
            raise ReleaseContractError(
                f"Unexpected distribution name: "
                f"{metadata['Name']}."
            )

        if metadata["Version"] != expected_version:
            raise ReleaseContractError(
                f"Unexpected wheel version: "
                f"{metadata['Version']}."
            )

        if metadata["License-Expression"] != "MIT":
            raise ReleaseContractError(
                "Wheel License-Expression must be MIT."
            )

        if metadata["License-File"] != LICENSE_FILENAME:
            raise ReleaseContractError(
                "Wheel License-File must be LICENSE."
            )

        bundled_license = normalize_line_endings(
            archive.read(
                license_names[0]
            ).decode("utf-8")
        )

        if bundled_license != source_license:
            raise ReleaseContractError(
                "Wheel LICENSE differs from source LICENSE."
            )

        forbidden = forbidden_artifacts(wheel_names)

        if forbidden:
            raise ReleaseContractError(
                f"Forbidden wheel artifacts: {forbidden}"
            )

    source_distribution = source_distributions[0]

    with tarfile.open(
        source_distribution,
        "r:gz",
    ) as archive:
        source_names = archive.getnames()

        license_names = [
            name
            for name in source_names
            if name.endswith("/LICENSE")
        ]

        if len(license_names) != 1:
            raise ReleaseContractError(
                "Source distribution must contain one LICENSE."
            )

        extracted = archive.extractfile(license_names[0])

        if extracted is None:
            raise ReleaseContractError(
                "Could not read source-distribution LICENSE."
            )

        bundled_license = normalize_line_endings(
            extracted.read().decode("utf-8")
        )

        if bundled_license != source_license:
            raise ReleaseContractError(
                "Source-distribution LICENSE differs "
                "from source LICENSE."
            )

        forbidden = forbidden_artifacts(source_names)

        if forbidden:
            raise ReleaseContractError(
                f"Forbidden source artifacts: {forbidden}"
            )

    print("DISTRIBUTION RELEASE CONTRACT: PASS")
    print(f"Wheel: {wheel.name}")
    print(
        "Source distribution: "
        f"{source_distribution.name}"
    )
    print("Bundled model and video artifacts: none")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Verify Edge Traffic Vision release source "
            "and distribution artifacts."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--expected-tag",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--dist-dir",
        type=Path,
        default=None,
    )

    return parser.parse_args()


def main() -> int:
    """Run release contract validation."""
    args = parse_args()
    project_root = args.project_root.resolve()

    version = verify_source_contract(
        project_root,
        args.expected_tag,
    )

    if args.dist_dir is not None:
        verify_distribution_contract(
            project_root,
            args.dist_dir.resolve(),
            version,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
