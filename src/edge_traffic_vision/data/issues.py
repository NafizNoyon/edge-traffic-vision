from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One dataset validation problem."""

    code: str
    message: str
    path: Path
    line_number: int | None = None
    raw_line: str | None = None
    severity: str = "error"