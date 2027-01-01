"""Runs in the integration CI job only. Signal is never required by the wheel."""

import csv
import json

import numpy as np
import pytest

from udwave_indicator import compare, prepare, read_windows

signal = pytest.importorskip("udwave_signal")


def cohort():
    t = np.arange(1200) * 0.25e-6
    rows = []
    for sample, n in (("A", 4), ("B", 3)):
        for i in range(n):
            d = t - 120e-6 - (i - 1) * 0.25e-6
            x = np.cos(2 * np.pi * 128000 * d) * np.exp(-0.5 * (d / 6e-6) ** 2)
            traces = {}
            for pulse in range(7):
                y = x * (1 + 0.02 * i) * (0.8 if sample == "B" else 1.0)
                if (sample, i, pulse) == ("B", 2, 6):
                    y = np.zeros_like(x)
                traces[0, 0, 128000, pulse] = signal.Trace(t, y, trigger_s=0.0)
            rows.append(signal.TestSet(sample, f"{i:02}", [[1]], traces, protocol="pulse-v1"))
    cfg = signal.Settings((60e-6, 180e-6), 36e-6, min_height=0.4)
    return signal.fit(rows[:4], cfg).apply(rows)


def test_direct_vs_csv(tmp_path):
    result = cohort()
    result.export(tmp_path)
    with pytest.raises(ValueError, match="no_packet"):
        prepare(read_windows(tmp_path))
    direct = prepare(result.iter_windows(), on_failure="drop_pulse")
    exported = prepare(read_windows(tmp_path), on_failure="drop_pulse")
    assert direct.rejected == exported.rejected
    assert len(direct) == len(exported) == 7
    assert len(direct[-1].sources) == 6
    for a, b in zip(direct, exported):
        assert a.key == b.key and a.sources == b.sources
        np.testing.assert_array_equal(a.values, b.values)
        assert a.test_id in {"00", "01", "02", "03"}
    a, b = (compare(z, "EMI", fit="normal")["A", "B"] for z in (direct, exported))
    assert len(a.samples) == 12
    np.testing.assert_array_equal(a.samples, b.samples)
    assert a.fitted.mean() == b.fitted.mean()


def test_reject_misaligned_exports(tmp_path):
    result = cohort()
    result.export(tmp_path)
    file = tmp_path / "windows.csv"
    with file.open() as f:
        reader = csv.DictReader(f)
        data = list(reader)
    data[0]["stop"] = "9000"
    with file.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(data)
    with pytest.raises(ValueError, match="interval"):
        list(read_windows(tmp_path))
    (tmp_path / "plan.json").write_text(json.dumps({"schema": "unknown/100"}))
    with pytest.raises(ValueError, match="schema"):
        list(read_windows(tmp_path))
