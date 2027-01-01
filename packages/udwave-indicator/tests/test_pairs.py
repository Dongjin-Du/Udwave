import csv
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from udwave_indicator import Batch, DIInput, compare, from_arrays, prepare

A = from_arrays("A", np.array([[1.0, -1], [2.0, -2], [3.0, -3], [4.0, -4]]), dt_s=0.1)
B = from_arrays("B", np.array([[1.0, -1], [2.0, -2], [4.0, -4]]), dt_s=0.1)
GROUP = (0, 0, 1000)
T = np.arange(80) * 1e-5


def rows(n=7):
    for s, k in [("A", 4), ("B", 3)]:
        for j in range(k):
            for p in range(n):
                x = np.sin(2 * np.pi * 1000 * T) * (1 + 0.01 * p + j)
                yield {
                    "sample_id": s,
                    "test_id": str(j),
                    "tx": 0,
                    "rx": 0,
                    "frequency_hz": 1000,
                    "pulse": p,
                    "protocol": "bench",
                    "unit": "V",
                    "status": "ok",
                    "time_s": T,
                    "received": x,
                    "sent": x * 2,
                    "start": 15,
                    "stop": 95,
                }


def test_full_directed_matrix():
    matrix = compare(A + B, "EMI")
    assert matrix.shape == (2, 2) and matrix.ids == ("A", "B")
    cells = matrix.compute()
    assert [len(c.samples) for c in cells.values()] == [16, 12, 12, 9]
    assert cells["A", "B"] is matrix["A", "B"]
    assert cells["A", "B"].samples[1] == pytest.approx(1)
    assert cells["B", "A"].samples[4] == pytest.approx(0.5)
    assert cells["A", "A"].samples.reshape(4, 4).diagonal().sum() == 0
    with pytest.raises(KeyError):
        matrix["A", "missing"]
    with pytest.raises(ValueError):
        cells["A", "B"].samples[0] = 1


def test_pairing_policies_preserve_real_zeros():
    matrix = compare(A + B, "SC", self_pairs="exclude")
    assert len(matrix["A", "A"].samples) == 12
    assert np.allclose(matrix["A", "A"].samples, 0)
    assert len(compare(A + B, "SC", self_pairs="unique")["A", "A"].samples) == 6
    assert len(compare(A + B, "EMI", pairing="matched")["A", "B"].samples) == 3
    assert len(compare(A + B, "EMI", pairing=lambda a, b: [(1, 2)])["A", "B"].samples) == 1
    with pytest.raises(ValueError, match="symmetric"):
        compare(A + B, "EDR", self_pairs="unique")
    with pytest.raises(ValueError, match="No eligible"):
        compare(A[:1], "SC", self_pairs="exclude")["A", "A"]


def test_pulse_count_and_provenance(tmp_path):
    avg = prepare(rows())
    raw = prepare(rows(), pulses="each")
    assert len(avg) == 7 and len(raw) == 49
    assert len(avg[0].sources) == 7 and len(raw[0].sources) == 1
    d = compare(avg, "EMI")
    assert len(d["A", "B"].samples) == 12
    m = compare(raw, "EMI", self_pairs="exclude")
    assert len(m["A", "B"].samples) == 588
    assert len(m["A", "A"].samples) == 12 * 49
    assert all(p.reference.test_id != p.test.test_id for p in m["A", "A"].pairs)
    assert len(m["A", "B"].evidence()["metadata"]["pairs"]) == 588
    path = tmp_path / "results.csv"
    d.to_csv(path, keys=[("A", "B")])
    with path.open(encoding="utf-8-sig") as f:
        data = list(csv.DictReader(f))
    assert len(data) == 12
    assert sum(float(r["weight"]) for r in data) == pytest.approx(1)
    assert len(json.loads(data[0]["reference_sources"])) == 7


def test_unbalanced_pulse_counts():
    data = prepare((r for r in rows(3) if r["test_id"] != "0" or r["pulse"] == 0), pulses="each")
    a = compare(data, "EMI")["A", "B"]
    assert len(a.samples) == 70
    assert a.sample_weight[0] == pytest.approx(1 / 12)
    assert compare(data, "EMI", weights="uniform")["A", "B"].sample_weight[0] == pytest.approx(
        1 / 70
    )


def test_custom_callbacks_and_scoring():
    def score(a, b):
        return np.abs(a.values - b.values).max()

    def custom_fit(x, w):
        return stats.norm(np.dot(x, w), 1.0)

    d = compare(
        A + B, score, name="peak", fit=custom_fit, weights=lambda a, b: 1 if a.test_id == "0" else 0
    )
    c = d["A", "B"]
    assert c.fitted.mean() == pytest.approx(4 / 3)
    assert c.samples[1] == 1
    assert c.empirical.cdf(1) == pytest.approx(2 / 3)

    def batch(l, r, idx):
        return Batch([1, 2, 3], [(0, 0), (0, 0), (0, 1)], [1, 1, 2])

    e = compare(A + B, name="vector", batch=batch)["A", "B"]
    np.testing.assert_allclose(e.sample_weight, [1 / 6, 1 / 6, 2 / 3])
    assert e.pairs[2].test is B[1]


@pytest.mark.parametrize(
    "params",
    [
        {"indicator": lambda a, b: [1], "name": "bad"},
        {"indicator": lambda a, b: float("nan"), "name": "bad"},
        {"indicator": "EMI", "pairing": lambda a, b: [(0, 99)]},
        {"indicator": "EMI", "weights": lambda a, b: -1},
        {"batch": lambda a, b, p: Batch([1], [(4, 0)]), "name": "bad"},
        {"batch": lambda a, b, p: Batch([1, 2], [(0, 0)]), "name": "bad"},
        {"indicator": "EMI", "fit": lambda x, w: 0},
    ],
)
def test_bad_callbacks(params):
    with pytest.raises((TypeError, ValueError)):
        compare(A + B, **params)["A", "B"]


def test_protocol_and_shapes():
    for other in [
        replace(B[0], dt_s=0.2),
        replace(B[0], unit="mV"),
        replace(B[0], protocol="other"),
        replace(B[0], values=np.ones(3)),
        replace(B[0], processing="different"),
    ]:
        with pytest.raises(ValueError):
            compare(A + (other,), "EMI")
    with pytest.raises(ValueError, match="unique"):
        compare(A + A, "SC")
    with pytest.raises(ValueError):
        DIInput("A", "t", [0, np.inf], 1.0)


def test_custom_processor_and_alignment():
    def own(m):
        assert m.received.shape == (1, 3, 80)
        return m.item(m.received.max(axis=1), processing="max")

    a = prepare(rows(3), processor=own)
    data = list(rows(3))
    np.testing.assert_allclose(a[0].values[0], np.maximum(data[0]["received"], data[2]["received"]))
    r = list(rows(2))[:2]
    x = np.zeros(80)
    x[25] = 1
    r[0]["received"] = x
    r[1]["received"] = np.roll(x, 2)
    aligned = prepare(r, pulses="aligned_mean", max_lag=4)
    np.testing.assert_array_equal(aligned[0].values[0], x[4:-4])
    assert prepare(r, pulses="first")[0].sources[0].pulse == 0
    assert len(prepare(r, pulses="last")[0].sources) == 1
    assert prepare(r, pulses="last")[0].sources[0].pulse == 1
    assert prepare(r, pulses="stack")[0].values.shape == (2, 80)


def test_filter_and_failures():
    raw = list(rows(2))
    group2 = [dict(r, rx=1) for r in raw]
    group2[0]["status"] = "target_missing"
    with pytest.raises(ValueError, match="target_missing"):
        prepare(raw + group2)
    data = prepare(raw + group2, on_failure="drop_pulse", pulses="each")
    assert len(data) == 13 and len(data.rejected) == 1
    assert data[0].item_id == "1"
    assert data[0].values.shape == (2, 80)
    assert len(prepare(raw + group2, on_failure="drop_test")) == 6
    assert len(prepare(raw + group2, groups=[GROUP])) == 7
    with pytest.raises(ValueError, match="Duplicate pulse"):
        prepare(raw + raw)
    with pytest.raises(ValueError, match="Incomplete"):
        prepare(raw + group2[1:])
    with pytest.raises(ValueError, match="same time axis"):
        compare(prepare(raw + [dict(r, rx=1, time_s=T + 0.00001) for r in raw]), "CSDI")["A", "B"]


@pytest.mark.parametrize(
    "op",
    [
        "demean",
        "detrend",
        "hann",
        "hamming",
        "blackman",
        "tukey",
        "envelope",
        "zscore",
        "rms_normalize",
        "peak_normalize",
        "diff",
        "rectify",
        "power",
        "spectrum",
    ],
)
def test_transforms(op):
    prepared = prepare(rows(1), steps=[op])
    assert np.isfinite(prepared[0].values).all()
    if op in ("power", "spectrum"):
        with pytest.raises(ValueError, match="time series"):
            compare(prepared, "EMI")["A", "B"]
