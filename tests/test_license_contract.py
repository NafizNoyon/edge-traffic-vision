import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LICENSE_FILE = PROJECT_ROOT / "LICENSE"
PYPROJECT = PROJECT_ROOT / "pyproject.toml"
README = PROJECT_ROOT / "README.md"
CHANGELOG = PROJECT_ROOT / "CHANGELOG.md"
RELEASE_CHECKLIST = (
    PROJECT_ROOT
    / "docs"
    / "release_checklist.md"
)
RELEASE_NOTES = (
    PROJECT_ROOT
    / "docs"
    / "releases"
    / "v0.1.0.md"
)


EXPECTED_LICENSE = """MIT License

Copyright (c) 2026 Nafiz Noyon

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def load_metadata() -> dict:
    return tomllib.loads(
        PYPROJECT.read_text(encoding="utf-8")
    )


def test_license_file_matches_mit_contract() -> None:
    assert LICENSE_FILE.is_file()
    assert (
        LICENSE_FILE.read_text(encoding="utf-8")
        == EXPECTED_LICENSE
    )


def test_package_declares_pep639_mit_metadata() -> None:
    project = load_metadata()["project"]

    assert project["license"] == "MIT"
    assert project["license-files"] == ["LICENSE"]
    assert not any(
        classifier.startswith("License ::")
        for classifier in project["classifiers"]
    )


def test_readme_exposes_license_and_external_terms() -> None:
    text = README.read_text(encoding="utf-8")

    assert "- Repository license: MIT" in text
    assert "## License" in text
    assert "[MIT License](LICENSE)" in text
    assert "third-party resources" in text
    assert "license selection: pending" not in text.lower()


def test_changelog_records_resolved_license_work() -> None:
    text = CHANGELOG.read_text(encoding="utf-8")

    assert "MIT License and SPDX package metadata" in text
    assert "Repository license selection and addition" not in text
    assert (
        "repository license has not yet been selected"
        not in text.lower()
    )


def test_release_documents_resolve_license_blocker() -> None:
    checklist = RELEASE_CHECKLIST.read_text(encoding="utf-8")
    notes = RELEASE_NOTES.read_text(encoding="utf-8")

    assert "- [x] Select and add the MIT License" in checklist
    assert "SPDX license expression `MIT`" in checklist
    assert "Built distributions include the `LICENSE` file" in checklist

    assert "## License" in notes
    assert "distributed under the MIT License" in notes
    assert "Select and add a repository license" not in notes
