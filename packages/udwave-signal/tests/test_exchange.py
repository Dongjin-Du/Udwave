import csv
import json
from pathlib import Path

import numpy as np
import pytest

from udwave_signal import (
    Dispersion,
    PacketPlan,
    Settings,
    TestSet,
    Trace,
    fit,
    read_tests,
    write_tests,
)

GROUP = (0, 0, 128000)
T = np.arange(500) * 1e-6
S = Settings((50e-6, 200e-6), 32e-6, min_height=0.4)


def test_mode_table(tmp_path):
    p = tmp_path / "safe.tsv"
    p.write_text(
        "Export\nbranch\tf\tvg\nL(0,2)\t120\t4.9\nL(0,2)\t136\t5.1\nB\t128\t5\n", encoding="utf-8"
    )
    d = Dispersion.from_csv(
        p,
        mode="branch",
        frequency="f",
        velocity="vg",
        frequency_unit="kHz",
        velocity_unit="mm/us",
        delimiter="\t",
        skiprows=1,
    )
    matches = d.match(128000, 0.6, 120e-6, tolerance_s=1e-6)
    assert {m.mode for m in matches} == {"L(0,2)", "B"}
    assert matches[0].velocity_m_s == pytest.approx(5000)
    assert not d.match(140000, 0.6, 120e-6, tolerance_s=0.01)
    assert not d.match(128000, 0.6, 140e-6, tolerance_s=1e-6)
    with pytest.raises(ValueError, match="Duplicate"):
        Dispersion([("A", 10, 5), ("A", 10, 6)])
    with pytest.raises(ValueError):
        Dispersion([("A", 10, -4)])
    with pytest.raises(ValueError, match="Missing dispersion"):
        Dispersion.from_csv(p)


def tests_data():
    x = np.zeros(len(T))
    x[120] = 1
    return [
        TestSet("实验A", "001", [[1]], {(*GROUP, 3): Trace(T, x, trigger_s=0)}),
        TestSet("实验A", "002", [[1]], {(*GROUP, 5): Trace(T, x, sent=x * 2, trigger_s=0)}),
    ]


tests_data.__test__ = False


def test_exchange_round_trip(tmp_path):
    tests = tests_data()
    table = Dispersion.from_csv(Path(__file__).parents[1] / "examples/dispersion.csv")
    with pytest.raises(ValueError, match="distances"):
        fit(tests, S, dispersion=table)
    plan = fit(tests, S, distances_m={(0, 0): 0.6}, dispersion=table, mode_tolerance_s=3e-6)
    before = plan.apply(tests)
    before.export(tmp_path)
    after = PacketPlan.load(tmp_path / "plan.json").apply(read_tests(tmp_path))
    assert len(after.records[0].matches) == 2
    assert plan == after.plan
    assert after.records[0].trace.sent is None
    np.testing.assert_array_equal(after.records[1].trace.sent, tests[1].traces[(*GROUP, 5)].sent)
    np.testing.assert_array_equal(before.matrix(GROUP)[0], after.matrix(GROUP)[0])
    assert before.matrix(GROUP)[1] == after.matrix(GROUP)[1]
    with (tmp_path / "windows.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["test_id"] == "001"
    assert int(rows[0]["stop"]) - int(rows[0]["start"]) == 32
    assert json.loads(rows[0]["matches"])[0]["mode"] == "L(0,2)"
    assert after.records[0].velocity_m_s == pytest.approx(5000)


def test_bad_plan_or_trace(tmp_path):
    out = tmp_path / "plan.json"
    out.write_text('{"schema":"other"}')
    with pytest.raises(ValueError, match="schema"):
        PacketPlan.load(out)
    write_tests(tests_data(), tmp_path)
    f = tmp_path / "signals.csv"
    lines = f.read_text(encoding="utf-8").splitlines()
    f.write_text("\n".join(lines + [lines[1]]), encoding="utf-8")
    with pytest.raises(ValueError, match="contiguous"):
        read_tests(tmp_path)
