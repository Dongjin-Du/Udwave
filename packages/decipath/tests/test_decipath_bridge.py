from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from decipath import DecisionWeights, Study, read_cells, select_states

pytest.importorskip("udwave_signal")
pytest.importorskip("udwave_indicator")

BRIDGE = Path(__file__).parents[1] / "examples" / "udwave_bridge.py"


def test_full_path(tmp_path):
    module = run_path(str(BRIDGE))
    report = module["run"](tmp_path)
    assert len(report.results) == 6 and report.best
    for r in report.results.values():
        assert np.isfinite(r.risk) and r.re_evaluated
        np.testing.assert_allclose(r.probabilities.sum(axis=1), 1)
    for part in ("train", "validation"):
        cells = read_cells(tmp_path / part / "EMI.csv")
        states = select_states(cells, module["CELLS"])
        assert all(len(c.samples) == 12 for c in states.values())
        for x, y in states["healthy"].metadata["pairs"]:
            assert x[1] != y[1] and x[1].startswith(part + "-") and y[1].startswith(part + "-")


def test_fitted_and_empirical_bayesian_from_indicator():
    from udwave_indicator import compare, from_arrays

    a = from_arrays("A", [[1, -1], [2, -2], [1.5, -1.5]], dt_s=1e-6)
    b = from_arrays("B", [[0.2, -0.2], [0.4, -0.4]], dt_s=1e-6)
    matrix = compare(a + b, "EMI", fit="normal")
    states = select_states(matrix, {"ok": ("A", "A"), "bad": ("A", "B")})
    study = Study("EMI").add_decision(
        "q",
        states=states,
        actions=["go", "stop"],
        weights=DecisionWeights.from_weights(false_positive=2, false_negative=5),
        rule="bayesian",
        source="both",
    )
    for r in study.solve("q").values():
        assert 0 <= r.risk <= 2.01
