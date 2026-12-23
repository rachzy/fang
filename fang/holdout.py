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


SEEN_OVERLAPS_NAME = "holdout_seen_overlaps.csv"


class CrossIds:
    """Shaula's ``data/stars/cross_ids.csv``: which TIC, KIC and EPIC IDs name one physical star.

    IDs joined through any shared alias form one physical star, keyed by its smallest TIC
    alias when it has one. Stars absent from the table are their own physical star.
    """

    def __init__(self, links: dict[str, set[str]]) -> None:
        parent: dict[str, str] = {}

        def find(node: str) -> str:
            parent.setdefault(node, node)
            while parent[node] != node:
                parent[node] = parent[parent[node]]
                node = parent[node]
            return node

        for star, aliases in links.items():
            for alias in aliases:
                parent[find(alias)] = find(star)
        members: dict[str, list[str]] = {}
        for node in list(parent):
            members.setdefault(find(node), []).append(node)
        self._key: dict[str, str] = {}
        for nodes in members.values():
            tics = sorted((n for n in nodes if n.startswith("TIC")), key=lambda n: int(n[3:]))
            key = tics[0] if tics else sorted(nodes)[0]
            for node in nodes:
                self._key[node] = key

    def key(self, star: str) -> str:
        """Physical-star key for ``star``; ``star`` itself when the table doesn't know it."""
        try:
            canonical = canonical_star(star)
        except DataValidationError:
            return star
        return self._key.get(canonical, canonical)


def _alias(prefix: str, value: str) -> str | None:
    value = value.strip()
    if not value:
        return None
    if not value.isdigit() or not (digits := value.lstrip("0")):
        raise DataValidationError(f"Invalid {prefix} ID {value!r} in cross-ID table")
    return prefix + digits


def read_cross_ids(path: Path) -> CrossIds:
    links: dict[str, set[str]] = {}
    columns = {"tic_id": "TIC", "kic_id": "KIC", "epic_id": "EPIC", "epic_alt": "EPIC"}
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            fields = set(rows.fieldnames or [])
            if not {"star", "tic_id", "kic_id"} <= fields:
                raise DataValidationError("Invalid cross-ID table header")
            for row in rows:
                if None in row or None in row.values():
                    raise DataValidationError(f"Malformed cross-ID row {rows.line_num}")
                star = canonical_star(row["star"])
                aliases = links.setdefault(star, {star})
                for column, prefix in columns.items():
                    if column in row and (alias := _alias(prefix, row[column])):
                        aliases.add(alias)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError(f"Cannot read cross-ID table {path}: {exc}") from exc
    if not links:
        raise DataValidationError("Empty cross-ID table")
    return CrossIds(links)


def read_seen_overlaps(path: Path) -> set[tuple[str, str]]:
    """Approved (holdout star, training star) pairs that are one physical star."""
    pairs = set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            if not {"holdout_star", "store_star"} <= set(rows.fieldnames or []):
                raise DataValidationError("Invalid seen-overlap list header")
            for row in rows:
                if None in row or None in row.values():
                    raise DataValidationError(f"Malformed seen-overlap row {rows.line_num}")
                pairs.add((canonical_star(row["holdout_star"]), canonical_star(row["store_star"])))
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DataValidationError(f"Cannot read seen-overlap list {path}: {exc}") from exc
    return pairs
