"""Independent numerical checks for all six damage indicators."""

from dataclasses import replace
from inspect import signature

import numpy as np
import pytest
import pywt
from PyEMD import EMD
from scipy import integrate, signal

from udwave_indicator import DIInput, Indicator, compare, from_arrays

WAVELET_KW = {"precision": 10} if "precision" in signature(pywt.cwt).parameters else {}
DT = 5e-7
T = np.arange(90) * DT
X = np.sin(2 * np.pi * 128000 * T) * np.exp(-(((T - 21e-6) / 11e-6) ** 2))
Y = np.cos(2 * np.pi * 119000 * T) * np.exp(-(((T - 21e-6) / 15e-6) ** 2))


def item(x):
    return DIInput("A", "1", x, DT)


def test_emi_complex_and_magnitude():
    r, t = item(X), item(-X)
    assert Indicator("EMI")(r, t) == pytest.approx(2)
    assert Indicator("EMI", emi_mode="magnitude")(r, t) == pytest.approx(0)
    use = np.fft.rfftfreq(len(X), DT) <= 256000
    xr, xt = np.fft.rfft(X)[use], np.fft.rfft(Y)[use]
    assert Indicator("emi", band_hz=(0, 256000))(r, item(Y)) == pytest.approx(
        abs(xr - xt).sum() / abs(xr).sum()
    )


def test_edr_test_denominator_and_reverse():
    r, t = item(X), item(X * 0.8)
    edr = Indicator("EDR")
    assert edr(r, t) == pytest.approx(0.25)
    assert edr(t, r) == pytest.approx(0.20)
    cr, ct = [np.abs(pywt.cwt(x, np.arange(1, 41), "morl", **WAVELET_KW)[0]).sum() for x in (X, Y)]
    assert edr(r, item(Y)) == pytest.approx(abs(ct - cr) / ct)


def test_idc_blocked_vs_column_correlations():
    scales = tuple(range(2, 9))
    r, t = [pywt.cwt(x, scales, "morl", **WAVELET_KW)[0] for x in (X, Y)]
    corr = np.corrcoef(np.column_stack([r, t]).T)[: len(X), len(X) :]
    actual = Indicator("IDC", scales=scales, block_size=13)(item(X), item(Y))
    assert actual == pytest.approx(1 - corr.max(axis=1).mean(), abs=1e-12)


def test_sc_both_conventions():
    corr = np.corrcoef(X, Y)[0, 1]
    assert Indicator("SC")(item(X), item(Y)) == pytest.approx(1 - corr)
    assert Indicator("SC", sc_mode="literal")(item(X), item(Y)) == pytest.approx(
        1 / np.std(X) ** 2 - corr / (np.std(X) * np.std(Y))
    )
    assert Indicator("SC")(item(X), item(X * 0.5 + 2)) == pytest.approx(0, abs=1e-12)


def test_miem_energy_integrals():
    r = np.array([X, Y])
    t = np.array([0.9 * X + 0.1 * Y, 0.65 * Y])

    def iem(m):
        energies = []
        for v in m:
            imf = EMD().emd(v, max_imf=1)[0]
            amplitude = np.abs(signal.hilbert(imf)) ** 2
            energies.append(integrate.trapezoid(amplitude, x=T))
        return np.outer(energies, energies)

    a, b = iem(r), iem(t)
    miem = Indicator("MIEM")
    assert miem(item(r), item(t)) == pytest.approx(abs(a - b).max() / max(a.max(), b.max()))
    assert miem(item(r), item(0.8 * r)) == pytest.approx(1 - 0.8**4, abs=1e-8)


def test_csdi_spectral_ratio_and_paper_window():
    rng = np.random.default_rng(200)
    x = np.stack((X, Y + 0.05 * rng.normal(size=len(Y))))
    y = np.stack((X, X + 0.15 * rng.normal(size=len(Y))))

    def coherence(z):
        kwargs = {"fs": 1 / DT, "window": "hann", "nperseg": 47, "noverlap": 23, "nfft": 512}
        f, xy = signal.csd(*z, **kwargs)
        xx, yy = [signal.welch(v, **kwargs)[1] for v in z]
        return (abs(xy) ** 2 / (xx * yy))[(f >= 115e3) & (f <= 141e3)]

    a, b = coherence(x), coherence(y)
    csdi = Indicator("CSDI", band_hz=(115000, 141000), nperseg=47, noverlap=23, nfft=512)
    assert csdi(item(x), item(y)) == pytest.approx(np.sqrt(np.sum((a - b) ** 2) / np.sum(a * a)))


@pytest.mark.parametrize(
    ("kind", "bad"),
    [
        ("SC", np.ones(90)),
        ("EDR", np.zeros(90)),
        ("EMI", np.zeros(90)),
        ("IDC", np.zeros(90)),
        ("MIEM", X),
        ("CSDI", X),
        ("CSDI", np.zeros((2, 90))),
        ("MIEM", np.zeros((2, 90))),
        ("SC", np.array([X, Y])),
    ],
)
def test_invalid_data_fail(kind, bad):
    with pytest.raises(ValueError):
        Indicator(kind)(item(bad), item(bad))


def test_csdi_rejects_single_segment_and_bad_band():
    dual = item([X, Y])
    with pytest.raises(ValueError, match="two Welch"):
        Indicator("CSDI", nperseg=90)(dual, dual)
    with pytest.raises(ValueError, match="bin"):
        Indicator("CSDI", band_hz=(1e8, 2e8))(dual, dual)
    with pytest.raises(ValueError, match="two groups"):
        Indicator("CSDI").feature(replace(dual, groups=((0, 0, 1000), (0, 1, 2000))))


def test_long_record_cached_features(monkeypatch):
    count = 0
    orig = pywt.cwt

    def watched(*args, **kwargs):
        nonlocal count
        count += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(pywt, "cwt", watched)
    a = from_arrays("A", np.array([X, Y, X + Y]), dt_s=DT)
    b = from_arrays("B", [X + 0.3 * Y, Y + 0.2 * X], dt_s=DT)
    matrix = compare(a + b, "EDR")
    assert count == 0
    assert matrix["A", "A"].samples.size == 9
    assert count == 3
    matrix.compute()
    assert count == 5
    matrix.clear()
    matrix["B", "B"]
    assert count == 7


def test_precision_is_explicit():
    if not WAVELET_KW:
        with pytest.raises(ValueError, match="precision"):
            Indicator("EDR", precision=12)
    else:
        c = Indicator("EDR", precision=12).feature(item(X))
        expected = abs(pywt.cwt(X, np.arange(1, 41), "morl", precision=12)[0]).sum()
        assert c == pytest.approx(expected)
