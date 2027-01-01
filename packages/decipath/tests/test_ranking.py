import csv
import json

import numpy as np
import pytest
from scipy import stats

from decipath import DEFAULT_METRICS, METRICS, Evidence, Metric, rank

PAIR = ("ok", "bad")
DATA = {"clean": {"ok": [0, 0], "bad": [2, 2]}, "noise": {"ok": [1, 2], "bad": [1, 2]}}


def score(a, b, **kwargs):
    return rank({"di": {"ok": a, "bad": b}}, states=PAIR, strict=True, **kwargs).rows["di"]


def test_hand_values_disjoint_and_identical():
    r = rank(DATA, states=PAIR)
    assert r.best == ("clean",)
    assert r.rows["clean"].scores == pytest.approx(dict(zip(DEFAULT_METRICS, [0, 1, 1, 1])))
    assert r.rows["noise"].scores == pytest.approx(dict(zip(DEFAULT_METRICS, [1, 0, 0, 0])))
    assert r.rows["clean"].aggregate == 1
    assert r.rows["noise"].aggregate == 2


def test_uneven_discrete_all_metrics():
    a = Evidence([0, 0, 1, -50], sample_weight=[1, 2, 1, 0])
    b = Evidence([0, 1], sample_weight=[1, 3])
    x = score(a, b, metrics=tuple(METRICS), cuts=[1])
    expected = {
        "overlap": 0.5,
        "js": 0.75 * np.log2(1.5) + 0.25 * np.log2(0.5),
        "hellinger": (0.75**0.5 - 0.25**0.5),
        "total_variation": 0.5,
        "bhattacharyya": -np.log(np.sqrt(0.75)),
        "kl": 0.5 * np.log(3),
        "reverse_kl": 0.5 * np.log(3),
        "triangular": 0.5,
        "cosine": 0.6,
        "ks": 0.5,
        "cvm": 0.125,
        "auc": 0.75,
        "auc_separation": 0.5,
        "wasserstein": 0.5,
        "energy": np.sqrt(0.5),
        "standardized_gap": 0.5 / np.sqrt(0.1875),
    }
    assert x.scores == pytest.approx(expected)
    assert x.cuts == (1.0,)


def test_directional_metrics_and_ties():
    a = [0, 0, 0, 1]
    b = [0, 1]
    keys = ("kl", "reverse_kl", "auc", "auc_separation")
    left = score(a, b, metrics=keys).scores
    right = score(b, a, metrics=keys).scores
    assert left["kl"] != left["reverse_kl"]
    assert left["kl"] == pytest.approx(right["reverse_kl"])
    assert left["auc"] == 1 - right["auc"]
    assert left["auc_separation"] == right["auc_separation"]
    assert score(a, a, metrics=["auc"]).scores["auc"] == 0.5


@pytest.mark.parametrize("method", ["mean", "median", "worst", lambda ranks: max(ranks.values())])
def test_average_rank_and_tied_winners(method):
    d = {**DATA, "also": DATA["clean"]}
    r = rank(d, states=PAIR, method=method)
    assert r.best == ("clean", "also")
    assert r.rows["clean"].aggregate == 1.5
    assert set(r.rows["noise"].ranks.values()) == {3}


def test_custom_metric_weights_context_and_aggregation():
    def extra(c):
        assert c.source == "empirical" and c.states == PAIR
        assert c.left.samples.size == 2
        assert c.masses[0].sum() == pytest.approx(1)
        with pytest.raises(ValueError):
            c.measures[0][0][0] = 1
        return float(c.name == "clean")

    m = Metric("external", extra, "min")
    result = rank(
        DATA,
        states=PAIR,
        metrics=["ks", m],
        method="weighted",
        metric_weights={"external": 3, "ks": 1},
    )
    assert result.best == ("noise",)
    assert result.rows["noise"].aggregate == 1.25
    result = rank(DATA, states=PAIR, metrics=["ks", m], method=lambda r: r["ks"])
    assert result.best == ("clean",)


def test_invalid_results_retained_and_never_win(tmp_path):
    d = {**DATA, "missing": {"ok": [1]}}
    r = rank(d, states=PAIR, metrics=["ks", "kl"])
    assert r.best == ("noise",)
    bad = r.rows["clean"]
    assert bad.scores["ks"] == 1 and np.isposinf(bad.scores["kl"])
    assert bad.errors["kl"] and not bad.ranks and bad.aggregate is None
    assert r.rows["missing"].errors.keys() == {"ks", "kl"}
    assert r.rows["noise"].aggregate == 1
    r.to_csv(tmp_path / "scores.csv")
    with (tmp_path / "scores.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and rows[1]["error"] and not rows[1]["rank"]
    assert len(json.loads(rows[0]["cuts"])) == 15
    with pytest.raises(ValueError, match="Infinite"):
        rank(d, states=PAIR, metrics=["kl"], strict=True)


def test_missing_metrics_no_winner():
    r = rank(DATA, states=PAIR, source="fitted")
    assert r.best == () and all(v.errors for v in r.rows.values())
    for bad in (np.nan, [2], "two"):
        r = rank(DATA, states=PAIR, metrics=[Metric("bad", lambda c, value=bad: value)])
        assert r.best == ()
    with pytest.raises(ValueError):
        rank(DATA, states=PAIR, method=lambda r: np.nan)


def test_fitted_tail_and_analytic_ks_auc():
    a, b = Evidence(fitted=stats.norm(-1)), Evidence(fitted=stats.norm(1))
    r = score(
        a,
        b,
        source="fitted",
        points=4096,
        cuts=[0],
        metrics=["overlap", "ks", "auc", "wasserstein"],
    )
    assert r.scores["overlap"] == pytest.approx(2 * stats.norm.cdf(-1))
    assert r.scores["ks"] == pytest.approx(1 - 2 * stats.norm.cdf(-1), abs=0.0005)
    assert r.scores["auc"] == pytest.approx(stats.norm.cdf(np.sqrt(2)), abs=0.0005)
    assert r.scores["wasserstein"] == pytest.approx(2)


def test_just_cdf_when_cuts_supplied():
    class Model:
        def cdf(self, x):
            return stats.norm.cdf(x)

    a = Evidence(fitted=Model())
    assert score(a, a, source="fitted", cuts=[0], metrics=["overlap"]).scores["overlap"] == 1
    with pytest.raises(TypeError, match="ppf"):
        score(a, a, source="fitted", metrics=["ks"])


def test_discrete_fitted_equality_at_cut():
    a, b = Evidence(fitted=stats.bernoulli(0.25)), Evidence(fitted=stats.bernoulli(0.75))
    x = score(a, b, source="fitted", points=100, cuts=[1])
    assert x.scores["overlap"] == pytest.approx(0.5)
    assert x.scores["auc_separation"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    "params",
    [
        {"bins": 1},
        {"points": 0},
        {"cuts": [1, 0]},
        {"cuts": []},
        {"metrics": "ks"},
        {"metrics": ["js", "js"]},
        {"metrics": ["unknown"]},
        {"metrics": []},
        {"method": "invalid"},
        {"method": "weighted"},
        {"metric_weights": {"ks": 1}},
        {"metrics": ["ks"], "method": "weighted", "metric_weights": {"ks": 0}},
        {"source": "both"},
    ],
)
def test_invalid_config(params):
    with pytest.raises((ValueError, TypeError)):
        rank(DATA, states=PAIR, **params)
