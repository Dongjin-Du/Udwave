"""Versioned, non-executable exchange files for independent downstream packages."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from types import MappingProxyType

from .data import Group, Key, TestSet, Trace
from .detect import Settings
from .dispersion import Dispersion, ModeMatch
from .stability import Track
from .workflow import PacketPlan, Selection, WaveformSet, _check

VERSION = "udwave-signal/1"
KEY_FIELDS = ("sample_id", "test_id", "tx", "rx", "frequency_hz", "pulse")
SIGNALS = (*KEY_FIELDS, "trigger_s", "time_s", "sent", "received")
TESTS = ("sample_id", "test_id", "protocol", "unit", "mask")
WINDOWS = (
    *KEY_FIELDS,
    "status",
    "zero_s",
    "center_s",
    "arrival_s",
    "start",
    "stop",
    "distance_m",
    "velocity_m_s",
    "peaks",
    "matches",
)


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False)


def save_plan(plan: PacketPlan, path: str | Path) -> None:
    groups = []
    for group, selection in plan.groups.items():
        data = asdict(selection)
        data["group"] = list(group)
        data["matches"] = [m._asdict() for m in selection.matches]
        groups.append(data)
    item = {
        "schema": VERSION,
        "reference_id": plan.reference_id,
        "test_ids": plan.test_ids,
        "protocol": plan.protocol,
        "unit": plan.unit,
        "mask": plan.mask,
        "groups": groups,
        "dispersion": None if plan.dispersion is None else plan.dispersion.rows,
        "mode_tolerance_s": plan.mode_tolerance_s,
        "selector_name": plan.selector_name,
    }
    Path(path).write_text(
        json.dumps(item, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def _track(data):
    return Track(**{**data, "test_delays": tuple(tuple(pair) for pair in data["test_delays"])})


def load_plan(path: str | Path) -> PacketPlan:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != VERSION:
        raise ValueError("Unknown plan schema")
    groups = {}
    for row in data["groups"]:
        group = Group(*row["group"])
        candidates = tuple(_track(t) for t in row["candidates"])
        selected = _track(row["selected"]) if row["selected"] is not None else None
        if group in groups or (selected is not None and selected not in candidates):
            raise ValueError("Duplicate group or unknown selection in plan")
        groups[group] = Selection(
            Settings(**row["settings"]),
            candidates,
            selected,
            row["distance_m"],
            tuple(ModeMatch(**m) for m in row["matches"]),
            row["dt_s"],
        )
    table = None if data["dispersion"] is None else Dispersion(data["dispersion"])
    return PacketPlan(
        data["reference_id"],
        tuple(data["test_ids"]),
        data["protocol"],
        data["unit"],
        tuple(tuple(row) for row in data["mask"]),
        MappingProxyType(groups),
        table,
        data["mode_tolerance_s"],
        data["selector_name"],
    )


def write_tests(tests: Iterable[TestSet], directory: str | Path) -> None:
    """Write tests.csv and signals.csv for an entire compatible cohort."""
    tests = _check(tests)
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    with (
        (path / "tests.csv").open("w", encoding="utf-8", newline="") as meta,
        (path / "signals.csv").open("w", encoding="utf-8", newline="") as signals,
    ):
        a, b = csv.writer(meta), csv.writer(signals)
        a.writerow(TESTS)
        b.writerow(SIGNALS)
        for test in tests:
            name = (test.sample_id, test.test_id)
            a.writerow((*name, test.protocol, test.unit, _json(test.mask.astype(int).tolist())))
            for key, trace in test.traces.items():
                prefix = (*name, *key, trace.trigger_s)
                b.writerows(
                    (*prefix, t, None if trace.sent is None else trace.sent[n], trace.received[n])
                    for n, t in enumerate(trace.time_s)
                )


def _rows(f, fields):
    reader = csv.DictReader(f)
    if not reader.fieldnames or not set(fields) <= set(reader.fieldnames):
        raise ValueError(f"Missing CSV columns in {f.name}. Required: {fields}")
    return reader


def _key(row):
    return (
        row["sample_id"],
        row["test_id"],
        Key(int(row["tx"]), int(row["rx"]), float(row["frequency_hz"]), int(row["pulse"])),
    )


def read_tests(directory: str | Path) -> tuple[TestSet, ...]:
    """Load contiguous time rows per trace. Refuse missing paths and interleaved records."""
    path = Path(directory)
    meta = {}
    with (path / "tests.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in _rows(f, TESTS):
            name = row["sample_id"], row["test_id"]
            if name in meta:
                raise ValueError(f"Duplicate test {name}")
            meta[name] = row
    data = {k: {} for k in meta}
    with (path / "signals.csv").open(encoding="utf-8-sig", newline="") as f:
        for (sample, test, key), records in groupby(_rows(f, SIGNALS), key=_key):
            if (sample, test) not in data:
                raise ValueError("Unregistered measurement in signals.csv")
            store = data[sample, test]
            if key in store:
                raise ValueError("Each pulse must occupy a single contiguous block of rows")
            t, y, x = [], [], []
            triggers = set()
            for row in records:
                t.append(float(row["time_s"]))
                y.append(float(row["received"]))
                if row["sent"] != "":
                    x.append(float(row["sent"]))
                triggers.add(float(row["trigger_s"]) if row["trigger_s"] != "" else None)
            if len(triggers) != 1:
                raise ValueError("Conflicting trigger values within a pulse")
            store[key] = Trace(t, y, sent=x or None, trigger_s=triggers.pop())
    return _check(
        TestSet(*name, json.loads(m["mask"]), data[name], protocol=m["protocol"], unit=m["unit"])
        for name, m in meta.items()
    )


def export(result: WaveformSet, directory: str | Path) -> None:
    """Export full time series, calibrated rules, per-pulse windows and matching diagnostics."""
    path = Path(directory)
    write_tests(result.tests, path)
    result.plan.save(path / "plan.json")
    with (path / "windows.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(WINDOWS)
        for r in result.records:
            writer.writerow(
                (
                    r.sample_id,
                    r.test_id,
                    *r.key,
                    r.status,
                    r.zero_s,
                    r.center_s,
                    r.arrival_s,
                    r.start,
                    r.stop,
                    r.distance_m,
                    r.velocity_m_s,
                    _json([p._asdict() for p in r.peaks]),
                    _json([m._asdict() for m in r.matches]),
                )
            )
