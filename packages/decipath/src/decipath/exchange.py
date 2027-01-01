"""Protocol adapters. Importing this module never imports the upstream packages."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .inputs import Evidence, labels

CellKey = tuple[str, str]


def select_states(matrix: Any, cells: Mapping[str, CellKey]) -> dict[str, Evidence]:
    """Map true states to directed cells. Only requested cells are computed."""
    if not isinstance(cells, Mapping):
        raise TypeError("cells must map state names to (reference, test) keys")
    result = {}
    for state in labels(tuple(cells), "states"):
        key = cells[state]
        if not isinstance(key, tuple) or len(key) != 2:
            raise TypeError("Expected an ordered (reference_id, test_id) tuple")
        for value in key:
            labels([value], "sample ID")
        cell = matrix[key]
        if hasattr(cell, "evidence"):
            cell = Evidence(**cell.evidence())
        if not isinstance(cell, Evidence):
            cell = Evidence(cell)
        for field, value in zip(("reference", "test"), key):
            if field in cell.metadata and cell.metadata[field] != value:
                raise ValueError(f"Cell {key} has inconsistent {field} metadata")
        result[state] = cell
    return result


def read_cells(path: str | Path) -> dict[CellKey, Evidence]:
    """Read empirical evidence from one UDwave Indicator long table.

    Fit names are provenance only. No distribution is silently reconstructed.
    """
    required = {"indicator", "reference_id", "test_id", "value", "weight"}
    origins = ("reference_test", "test_measurement", "reference_item", "test_item")
    config = (
        "protocol",
        "unit",
        "dt_s",
        "processing",
        "groups",
        "pairing",
        "self_pairs",
        "weighting",
        "parameters",
        "domain",
        "callback",
    )
    groups = defaultdict(list)
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"Expected unique column names including {sorted(required)}")
        if any(k in fields for k in origins) and not all(k in fields for k in origins):
            raise ValueError("Incomplete measurement origin columns")
        settings = None
        sampling = None
        for line, row in enumerate(reader, 2):
            if None in row or None in row.values():
                raise ValueError(f"Malformed row {line}")
            for label in required - {"value", "weight"}:
                labels([row[label]], label)
            if "dt_s" in fields:
                step = float(row["dt_s"])
                if sampling is None:
                    sampling = step
                if (
                    not np.isfinite(step)
                    or step <= 0
                    or not np.isclose(step, sampling, rtol=1e-6, atol=0)
                ):
                    raise ValueError(f"Unusable or inconsistent sampling interval at row {line}")
            signature = tuple(row.get(k) for k in ("indicator", *config) if k != "dt_s")
            if settings is None:
                settings = signature
            if signature != settings:
                raise ValueError(f"Mixed indicators or configurations at row {line}")
            groups[row["reference_id"], row["test_id"]].append(row)
    if not groups:
        raise ValueError("No observations in CSV")
    out = {}
    for (a, b), rows in groups.items():
        weights = np.asarray([float(r["weight"]) for r in rows])
        if not np.isclose(weights.sum(), 1, rtol=0, atol=1e-10):
            raise ValueError(f"Cell {(a, b)} weights must sum to one. Check incomplete exports")
        meta = {
            "indicator": rows[0]["indicator"],
            "reference": a,
            "test": b,
            "fit": rows[0].get("fit"),
            "source": "csv",
            "configuration": {k: rows[0][k] for k in config if k in fields},
        }
        if origins[0] in fields:
            meta["pairs"] = [
                (
                    (a, r["reference_test"], r["reference_item"]),
                    (b, r["test_measurement"], r["test_item"]),
                )
                for r in rows
            ]
        out[a, b] = Evidence(
            [float(r["value"]) for r in rows], sample_weight=weights, metadata=meta
        )
    return out
