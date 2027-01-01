import csv
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from decipath import DecisionWeights, Evidence, Study, compare_risk, read_cells, select_states

PROBLEM = {
    "name": "alarm",
    "states": ("ok", "bad"),
    "actions": ("pass", "check"),
    "weights": [[0, 2], [9, 0]],
}
DATA = {
    "a": {"ok": [0, 1], "bad": [1, 2]},
    "b": {"bad": [1, 1], "ok": [0, 0]},
}


def test_reorder_and_validate_locked_results(tmp_path):
    fit = compare_risk(DATA, **PROBLEM)
    assert fit.best == ("b",)
    assert fit.results["a"].risk == 1
    assert fit.results["b"].states == ("ok", "bad")
    holdout = {"a": {"ok": [0], "bad": [1]}, "b": {"bad": [0], "ok": [1]}}
    out = compare_risk(DATA, validation=holdout, **PROBLEM)
    assert out.best == ("a",)
    assert out.results["b"].risk == 11
    for name, r in out.results.items():
        assert r.thresholds == fit.results[name].thresholds and r.re_evaluated
    out.to_csv(tmp_path / "table.csv")
    with (tmp_path / "table.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and {r["di_name"] for r in rows} == {"a", "b"}


def test_priors_applied_once_risk_matches_eii():
    w = DecisionWeights.from_costs([[0, 20], [90, 0]], [0.9, 0.1])
    fit = compare_risk(DATA, **{**PROBLEM, "weights": w})
    r = fit.results["a"]
    np.testing.assert_array_equal(r.weights, [[0, 18], [9, 0]])
    assert r.risk == 18 * r.probabilities[0, 1] + 9 * r.probabilities[1, 0]


def test_candidate_grid_and_fitted_training():
    data = {
        n: {k: Evidence(v, fitted=norm(np.mean(v), 0.1)) for k, v in d.items()}
        for n, d in DATA.items()
    }
    result = compare_risk(
        data, grids={"a": [1], "b": [0.5]}, source="fitted", validation=DATA, **PROBLEM
    )
    assert result.best == ("b",)
    for r in result.results.values():
        assert r.source == "fitted" and r.evaluation_source == "empirical"


def test_actions_can_outnumber_states():
    study = Study()
    study.add_decision(
        "triage",
        states={"ok": [0, 1], "bad": [1, 2]},
        weights=[[0, 1, 50], [100, 2, 0]],
        actions=["pass", "repeat", "stop"],
    )
    r = study.solve("triage")["empirical"]
    assert r.predict_many([0, 1, 2]) == ["pass", "repeat", "stop"]
    assert r.risk == 1.5


def test_rare_loss_survives_in_three_actions():
    states = {"ok": Evidence([0, 1], sample_weight=[1, 1e-20]), "maybe": [1], "bad": [2]}
    study = Study().add_decision(
        "q",
        states=states,
        actions=["go", "watch", "stop"],
        weights=[[0, 1e20, 1e20], [1.5, 0, 1.5], [50, 50, 0]],
    )
    r = study.solve("q")["empirical"]
    assert r.predict_many([0, 1, 2]) == ["go", "watch", "stop"]
    assert r.risk == pytest.approx(1)


@pytest.mark.parametrize(
    "args",
    [
        {"validation": {}},
        {"grids": {"a": [1]}},
        {"states": ["ok", "fail"]},
        {"source": "both"},
        {"evaluation_source": "fitted"},
        {"weights": [[0, 1]]},
    ],
)
def test_compare_mismatch(args):
    with pytest.raises(ValueError):
        compare_risk(DATA, **{**PROBLEM, **args})


def test_selection_protocol_and_direction():
    content = {
        "samples": [0.1, 0.2],
        "sample_weight": [0.25, 0.75],
        "fitted": norm(),
        "metadata": {"reference": "A", "test": "B"},
    }
    d = {("A", "B"): SimpleNamespace(evidence=lambda: content), ("B", "A"): [4, 5]}
    data = select_states(d, {"front": ("A", "B"), "back": ("B", "A")})
    assert data["front"].fitted is content["fitted"]
    assert data["front"].sample_weight[0] == 0.25
    assert data["back"].samples[0] == 4
    d["B", "A"] = d["A", "B"]
    with pytest.raises(ValueError):
        select_states(d, {"invalid": ("B", "A")})
    with pytest.raises(TypeError):
        select_states(d, {"invalid": "AB"})


def test_csv_preserves_ids_and_mass(tmp_path):
    f = tmp_path / "in.csv"
    f.write_text(
        "indicator,reference_id,test_id,value,weight,fit,dt_s\n"
        "A,001,00X,1,.3,gamma,0.1\nA,001,00X,2,.7,gamma,0.100000001\n"
        "A,00X,001,0,1,point_mass,0.1\n"
    )
    cells = read_cells(f)
    assert len(cells) == 2
    e = cells["001", "00X"]
    assert e.metadata["fit"] == "gamma" and e.fitted is None
    np.testing.assert_allclose(e.sample_weight, [0.3, 0.7])


@pytest.mark.parametrize(
    "rows",
    [
        "",
        "A,1,1,0,.7",
        "A,1,1,0,1\nB,1,2,0,1",
        "A,1,1,nan,1",
        "A,1,1,0,2\nA,1,1,0,-1",
        "A,1,,0,1",
        "A,1,1,0",
        "A,1,1,0,1,2",
    ],
)
def test_bad_csv(tmp_path, rows):
    f = tmp_path / "bad.csv"
    f.write_text("indicator,reference_id,test_id,value,weight\n" + rows)
    with pytest.raises(ValueError):
        read_cells(f)
