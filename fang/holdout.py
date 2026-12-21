"""Shaula release exclusions, keyed by mission and numeric catalogue ID."""

import csv
import re
from pathlib import Path

from .errors import DataValidationError


def canonical_star(star: str, mission: str | None = None) -> str:
    match = re.fullmatch(r"(TIC|KIC)\s*([0-9]+)", star.strip().upper())
    if not match or not (digits := match[2].lstrip("0")):
        raise DataValidationError(f"Ambiguous star ID {star!r}")
    expected = "TESS" if match[1] == "TIC" else "KEPLER"
    if mission is not None and mission.strip().upper() != expected:
        raise DataValidationError(f"Mission conflicts with {star!r}")
    return match[1] + digits


def read_exclusions(path: Path) -> set[str]:
    stars = set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            fields = rows.fieldnames or []
            if "star" not in fields or len(set(fields)) != len(fields):
                raise DataValidationError("Invalid holdout manifest header")
            for row in rows:
                if None in row or None in row.values():
                    raise DataValidationError(f"Malformed holdout row {rows.line_num}")
                stars.add(canonical_star(row["star"], row.get("mission")))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError(f"Cannot read holdout manifest {path}: {exc}") from exc
    if not stars:
        raise DataValidationError("Empty holdout manifest")
    return stars
