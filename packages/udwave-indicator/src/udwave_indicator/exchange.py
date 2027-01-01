"""Read the udwave-signal/1 exchange format without depending on its producer."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path

import numpy as np

from .data import group, index


def _key(row):
    return (
        row["sample_id"],
        row["test_id"],
        *group((int(row["tx"]), int(row["rx"]), float(row["frequency_hz"]))),
        index(int(row["pulse"])),
    )


def _read(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f)
        if not set(fields) <= set(rows.fieldnames or ()):
            raise ValueError(f"Required columns missing in {path.name}")
        yield from rows


def read_windows(directory: str | Path) -> Iterator[dict]:
    """Yield one dictionary per pulse, preserving failed detections and string IDs."""
    path = Path(directory)
    plan = json.loads((path / "plan.json").read_text(encoding="utf-8"))
    if plan.get("schema") != "udwave-signal/1":
        raise ValueError("Unknown signal exchange schema")
    names = ("sample_id", "test_id", "tx", "rx", "frequency_hz", "pulse")
    tests = {}
    expected = set()
    for row in _read(path / "tests.csv", ("sample_id", "test_id", "protocol", "unit", "mask")):
        name = (row["sample_id"], row["test_id"])
        if name in tests:
            raise ValueError("Duplicate test ID")
        mask = np.asarray(json.loads(row["mask"]))
        if mask.ndim != 2 or not np.isin(mask, [0, 1]).all() or not mask.any():
            raise ValueError("Invalid mask")
        if not np.array_equal(mask, plan["mask"]) or any(
            plan[k] != row[k] for k in ("protocol", "unit")
        ):
            raise ValueError("Test protocol, mask or unit differs from plan")
        tests[name] = row
        expected.update((*name, *group(g["group"])) for g in plan["groups"])
    windows = {}
    for r in _read(
        path / "windows.csv", (*names, "start", "stop", "status", "zero_s", "arrival_s", "center_s")
    ):
        key = _key(r)
        if key in windows or key[:5] not in expected or not plan["mask"][key[2]][key[3]]:
            raise ValueError(f"Duplicate or unknown window {key}")
        windows[key] = r
    if not tests or {k[:5] for k in windows} != expected:
        raise ValueError("Missing test or path/frequency group")
    rows = _read(path / "signals.csv", (*names, "time_s", "received", "sent"))
    for key, chunk in groupby(rows, key=_key):
        if key not in windows:
            raise ValueError(f"Unexpected or noncontiguous signal {key}")
        info = windows.pop(key)
        test = tests[key[:2]]
        row = dict(zip(names, key))
        row.update(
            protocol=test["protocol"],
            unit=test["unit"],
            status=info["status"],
            start=None,
            stop=None,
            time_s=None,
            sent=None,
            received=None,
        )
        for field in ("zero_s", "center_s", "arrival_s"):
            row[field] = None if info[field] == "" else float(info[field])
        if info["status"] in ("ok", "fixed"):
            a, b = index(int(info["start"])), index(int(info["stop"]))
            segment = [r for i, r in enumerate(chunk) if a <= i < b]
            if b <= a or len(segment) != b - a or row["zero_s"] is None:
                raise ValueError(f"Invalid selected interval for {key}")
            t = np.array([float(r["time_s"]) for r in segment]) - row["zero_s"]
            y = np.array([float(r["received"]) for r in segment])
            x = [float(r["sent"]) for r in segment if r["sent"] != ""]
            if x and len(x) != len(y):
                raise ValueError("Incomplete transmitted window")
            row.update(start=a, stop=b, time_s=t, received=y, sent=np.array(x) if x else None)
        yield row
    if windows:
        raise ValueError("Missing signals for one or more windows")
