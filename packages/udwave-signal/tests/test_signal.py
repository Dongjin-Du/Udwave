"""Synthetic ground truth on a 0.25 us clock. All checks use the public API."""

from dataclasses import replace

import numpy as np
import pytest

from udwave_signal import (
    Group,
    PacketPlan,
    Settings,
    TestSet,
    Trace,
    detect,
    fit,
    process,
    split_train,
)

U = 1.0e-6
T = np.arange(1600) * 0.25 * U
F = 128_000.0
GROUP = Group(0, 0, F)
KEY = (*GROUP, 0)


def packet(center, t=T):
    d = t - center * U
    return np.exp(-0.5 * (d / (5 * U)) ** 2) * np.cos(2 * np.pi * F * d)


def record(
    number=0, *, sample="A", delay=110.0, echo=200.0, count=1, blank=False, trigger=20 * U, **kwargs
):
    x = packet(20)
    y = x + packet(20 + delay) + 2 * packet(20 + echo) + 9 * packet(325)
    if blank:
        y = np.zeros_like(x)
    tr = Trace(T, y, sent=x, trigger_s=trigger)
    return TestSet(sample, str(number), [[1]], {(*GROUP, p): tr for p in range(count)}, **kwargs)


CFG = Settings((60 * U, 250 * U), 32 * U, min_height=0.3, tolerance_s=9 * U)
REF = [
    record(i, delay=a, echo=b)
    for i, (a, b) in enumerate([(110, 198), (109, 202), (111, 200), (110, 206)])
]


def test_matrix_input_sweep():
    y = np.ones((2, 3, 2, 7, len(T)))
    y[0, 1] = np.nan
    x = np.ones((2, 2, 7, len(T)))
    active = [[1, 0, 1], [0, 1, 0]]
    m = TestSet.from_arrays(
        "A",
        "01",
        active,
        time_s=T,
        frequencies_hz=[F, 155000],
        sent=x,
        received=y,
        trigger_s=20 * U,
    )
    assert len(m.traces) == 42
    assert m.traces[1, 1, 155000, 6].sent.shape == T.shape
    assert (0, 1, F, 0) not in m.traces
    cfg = {k.group: replace(CFG, method="fixed", fixed_s=(90 + k.rx) * U) for k in m.traces}
    result = process([m], cfg)
    assert len(result.plan.groups) == 6
    assert result.matrix((0, 2, F))[0].shape == (7, 128)
    y[:] = 2
    assert result.records[0].window[0] == 1
    assert not m.mask.flags.writeable
    assert result.records[0].status == "fixed" and result.records[0].arrival_s is None


@pytest.mark.parametrize("mask", [[[0]], [[1, 1]], [[0, 1]], [[2]], [[0.2]], [1]])
def test_bad_mask(mask):
    with pytest.raises(ValueError):
        TestSet("A", "a", mask, record().traces)


def test_data_validation():
    for t, y in [
        ([0, 1, 1], [1, 2, 3]),
        ([0, 1, 3], [1, 2, 3]),
        ([0, 1, 2], [1, np.nan, 2]),
        (T, T[1:]),
    ]:
        with pytest.raises(ValueError):
            Trace(t, y)
    with pytest.raises(ValueError, match="Nyquist"):
        TestSet("A", "x", [[1]], {(0, 0, 4e6, 0): record().traces[KEY]})
    with pytest.raises(ValueError):
        TestSet.from_arrays(
            "A", "x", [[1]], time_s=T, frequencies_hz=[F], received=np.ones((1, 1, 10))
        )
    with pytest.raises(ValueError):
        record().traces[KEY].received[0] = 0


@pytest.mark.parametrize("zero", ["trigger", "manual", "sent", "crosstalk"])
def test_zero_and_timing(zero):
    options = {}
    if zero == "manual":
        options["manual_zero_s"] = 20 * U
    if zero in ("sent", "crosstalk"):
        options["zero_search_s"] = (0, 40 * U)
    cfg = replace(CFG, zero=zero, method="first", offset_s=U, **options)
    r = process([record()], cfg, distances_m={(0, 0): 0.545}).records[0]
    assert r.zero_s == pytest.approx(21 * U)
    assert r.arrival_s == pytest.approx(109 * U)
    assert r.velocity_m_s == pytest.approx(5000.0)
    assert r.time_s[0] == pytest.approx(93 * U)


def test_no_implicit_zero_and_no_signal():
    assert detect(record(trigger=None).traces[KEY], CFG).status == "zero_missing"
    missing = Trace(T, T)
    assert (
        detect(missing, replace(CFG, zero="sent", zero_search_s=(0, 40 * U))).status
        == "zero_missing"
    )
    silent = record(blank=True).traces[KEY]
    assert detect(silent, CFG).status == "no_packet"
    assert (
        detect(silent, replace(CFG, zero="crosstalk", zero_search_s=(0, 40 * U))).status
        == "zero_missing"
    )


@pytest.mark.parametrize(("method", "at"), [("first", 110), ("peak", 200)])
def test_stronger_echo_outside_gate(method, at):
    r = process([record()], replace(CFG, method=method)).records[0]
    assert r.arrival_s == pytest.approx(at * U)
    assert all(60 * U <= p.delay_s < 250 * U for p in r.peaks)
    assert r.stop - r.start == 128
    np.testing.assert_array_equal(r.window, r.trace.received[r.start : r.stop])


def test_absolute_gate_isolation_and_bandpass():
    trace = record().traces[KEY]
    y = trace.received.copy()
    y[T > 275 * U] = 1.0e12
    other = Trace(T, y, trigger_s=trace.trigger_s)
    cfg = replace(CFG, band_hz=(70_000, 190_000), method="peak")
    assert detect(other, cfg) == detect(trace, cfg)
    assert detect(other, cfg).peaks
    with pytest.raises(ValueError, match="Nyquist"):
        detect(trace, replace(cfg, band_hz=(10.0, 3e6)))


def test_template_match_polarity_and_position():
    template = packet(0, np.arange(-48, 49) * 0.25 * U)
    tr = Trace(T, -0.9 * packet(130), trigger_s=20 * U)
    s = replace(CFG, method="template", template=template, min_height=0.05)
    result = process([TestSet("A", "0", [[1]], {KEY: tr})], s)
    r = result.records[0]
    assert r.arrival_s == pytest.approx(110 * U)
    assert max(p.score for p in r.peaks) == pytest.approx(1.0)
    assert r.window[64] == pytest.approx(-0.9)


def test_no_partial_window():
    r = process(
        [record()],
        replace(CFG, method="fixed", search_s=(0.0, 60 * U), fixed_s=5 * U, width_s=70 * U),
    )
    assert r.records[0].status == "invalid_window"
    assert r.records[0].window is None
    assert (
        detect(record().traces[KEY], replace(CFG, search_s=(0, 500 * U))).status == "invalid_gate"
    )


def test_stable_weak_packet_and_locked_shift():
    plan = fit(REF, CFG)
    sel = plan.groups[GROUP]
    assert len(sel.candidates) == 2
    assert sel.selected.center_s == pytest.approx(110 * U)
    assert sel.selected.std_s / U == pytest.approx(np.std([110, 109, 111, 110], ddof=1))
    observed = plan.apply([record(sample="B", delay=114, count=7)])
    r = observed.records[0]
    assert r.center_s == pytest.approx(110 * U)
    assert r.arrival_s == pytest.approx(114 * U)
    assert r.time_s[64] == pytest.approx(110 * U)
    windows, ids = observed.matrix(GROUP)
    assert windows.shape == (7, 128) and ids[-1] == ("B", "0", 6)
    assert np.argmax(r.window) == 80


def test_duplicate_pulses_are_not_installations():
    a = record(count=49)
    assert fit([a], CFG).groups[GROUP].selected is None
    r = fit(
        [a, record(1, delay=112), record(2, blank=True)],
        replace(CFG, min_coverage=0.6),
        selector=lambda g, ts: min(ts, key=lambda t: t.center_s),
    )
    s = r.groups[GROUP].selected
    assert (s.hits, s.total, s.pulse_hits) == (2, 3, 50)
    assert s.center_s == pytest.approx(111 * U)
    assert s.coverage == pytest.approx(2 / 3)
    assert fit([a, record(1, delay=112), record(2, blank=True)], CFG).groups[GROUP].selected is None


def test_failure_cannot_fall_back_to_louder_echo():
    r = fit(REF, CFG).apply([record(0), record(1, delay=165)])
    assert r.records[1].status == "target_missing"
    assert r.records[1].window is None
    with pytest.raises(ValueError, match="Failed records"):
        r.matrix(GROUP)
    assert r.matrix(GROUP, drop_failed=True)[1] == (("A", "0", 0),)


def test_incompatible_cases():
    plan = fit(REF, CFG)
    with pytest.raises(ValueError, match="one sample"):
        fit([record(), record(sample="B")], CFG)
    with pytest.raises(ValueError, match="Duplicate"):
        fit([record(), record()], CFG)
    with pytest.raises(ValueError, match="Protocol"):
        plan.apply([record(protocol="different")])
    tr = Trace(T[::2], packet(130)[::2], trigger_s=20 * U)
    with pytest.raises(ValueError, match="Sampling"):
        plan.apply([TestSet("A", "2", [[1]], {KEY: tr})])
    with pytest.raises(ValueError, match="groups"):
        plan.apply([TestSet("A", "2", [[1]], {(0, 0, F + 1, 0): tr})])
    with pytest.raises(ValueError, match="Settings"):
        fit(REF, {})


def test_custom_selection_and_abstention(tmp_path):
    plan = fit(REF, CFG, selector=lambda group, ts: max(ts, key=lambda t: t.center_s))
    assert plan.groups[GROUP].center_s / U == pytest.approx(201.0)
    plan.save(tmp_path / "plan.json")
    loaded = PacketPlan.load(tmp_path / "plan.json")
    assert loaded.groups[GROUP] == plan.groups[GROUP]
    assert (
        fit(REF, CFG, selector=lambda g, ts: None).apply(REF).records[0].status == "no_stable_track"
    )
    with pytest.raises(ValueError, match="eligible"):
        fit(REF, CFG, selector=lambda g, ts: 1)


@pytest.mark.parametrize("source", ["sent", "crosstalk"])
def test_split_continuous_train(source):
    x = packet(30) + packet(160) + packet(300)
    tr = Trace(T, x, sent=x)
    kw = {
        "source": source,
        "search_s": (0, 350 * U),
        "min_height": 0.6,
        "separation_s": 70 * U,
        "segment_s": (-20 * U, 60 * U),
    }
    cuts = split_train(tr, **kw)
    assert len(cuts) == 3
    assert [r.trigger_s / U for r in cuts] == pytest.approx([30, 160, 300])
    assert all(len(r.received) == 320 for r in cuts)
    with pytest.raises(ValueError, match="overlap"):
        split_train(tr, **{**kw, "segment_s": (-20 * U, 115 * U)})


def test_portable_rows_without_package_types():
    result = fit(REF, CFG).apply([record(), record(1, blank=True)])
    a, b = result.iter_windows()
    assert a["sample_id"] == "A" and a["pulse"] == 0
    np.testing.assert_array_equal(a["received"], result.records[0].window)
    assert a["sent"].shape == a["received"].shape == a["time_s"].shape
    assert b["status"] == "no_packet" and b["received"] is b["time_s"] is b["sent"] is None


def test_two_peaks_share_an_unobserved_center():
    cfg = replace(CFG, search_s=(70 * U, 160 * U))
    r = process([record(delay=104), record(1, delay=116)], cfg)
    assert r.plan.groups[GROUP].center_s == pytest.approx(110 * U)
    assert all(row.status == "ok" for row in r.records)


def test_small_gate_with_filter_is_flagged():
    s = replace(CFG, search_s=(110 * U, 112 * U), band_hz=(50_000, 175_000))
    assert detect(record().traces[KEY], s).status == "invalid_gate"
