"""Pairwise ΔDI definitions and reusable per-observation transforms."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature

import numpy as np
import pywt
from scipy import integrate, signal

from .data import DIInput, index, real

_CWT_PRECISION = "precision" in signature(pywt.cwt).parameters
BUILTINS = ("EMI", "EDR", "IDC", "SC", "MIEM", "CSDI")


def _positive(x, what):
    if not np.isfinite(x) or x <= 0:
        raise ValueError(f"{what} must be finite and positive")
    return x


def _bins(freqs, band):
    if band is None:
        return np.ones(len(freqs), dtype=bool)
    a, b = (real(f, "band_hz") for f in band)
    margin = 8 * np.finfo(float).eps * max(a, b)
    keep = (freqs >= a - margin) & (freqs <= b + margin)
    if a < 0 or b <= a or not keep.any():
        raise ValueError("band_hz must be increasing and contain a frequency bin")
    return keep


def _cwt(y, dt, scales, wavelet, precision):
    # Older PyWavelets fixed the quadrature precision at 10. Newer versions default to 12.
    params = {"precision": precision} if _CWT_PRECISION else {}

    scales = np.asarray(scales, dtype=float)
    if scales.ndim != 1 or not scales.size or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("scales must be a vector of positive numbers")
    mat, _ = pywt.cwt(y, scales, wavelet, sampling_period=dt, **params)
    return mat


def _iem(matrix, dt):
    from PyEMD import EMD

    energies = []
    for y in matrix:
        engine = EMD()
        engine.emd(y.copy(), max_imf=1)
        imfs, _ = engine.get_imfs_and_residue()
        if not len(imfs):
            raise ValueError("MIEM needs at least one intrinsic mode per channel")
        env = abs(signal.hilbert(imfs[0]))
        energies.append(integrate.trapezoid(env * env, dx=dt))
    return np.outer(energies, energies)


def _coherence(matrix, dt, nperseg, noverlap, nfft, band_hz):
    n = matrix.shape[-1]
    length = min(256, n // 2) if nperseg is None else index(nperseg)
    overlap = length // 2 if noverlap is None else index(noverlap)
    fft = length if nfft is None else index(nfft)
    if length < 4 or overlap >= length or fft < length or 2 * length - overlap > n:
        raise ValueError("CSDI requires at least two Welch segments and valid overlap/FFT sizes")
    with np.errstate(invalid="ignore", divide="ignore"):
        freq, g = signal.coherence(
            *matrix,
            fs=1 / dt,
            window="hann",
            nperseg=length,
            noverlap=overlap,
            nfft=fft,
            detrend="constant",
        )
    values = g[_bins(freq, band_hz)]
    if not np.isfinite(values).all():
        raise ValueError("CSDI is undefined at zero-power frequency bins")
    return values


@dataclass(frozen=True)
class Indicator:
    """A reusable built-in. No thresholds, weighting or damage decisions are made here."""

    name: str
    band_hz: tuple[float, float] | None = None
    scales: tuple[float, ...] = tuple(range(1, 41))
    wavelet: str = "morl"
    precision: int = 10
    nperseg: int | None = None
    noverlap: int | None = None
    nfft: int | None = None
    emi_mode: str = "complex"
    sc_mode: str = "pearson"
    block_size: int = 256

    def __post_init__(self):
        name = self.name.upper()
        if name not in BUILTINS:
            raise ValueError(f"Unknown indicator {name!r}")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "scales", tuple(real(x, "scale") for x in self.scales))
        object.__setattr__(self, "precision", index(self.precision))
        if self.name in ("EDR", "IDC"):
            if not 8 <= self.precision <= 20:
                raise ValueError("Use a CWT precision between 8 and 20")
            if not _CWT_PRECISION and self.precision != 10:
                raise ValueError(
                    "This PyWavelets version fixes precision at 10. Upgrade to change it"
                )
        if self.band_hz is not None:
            if name not in ("EMI", "CSDI"):
                raise ValueError("Use band_hz with EMI or CSDI")
            object.__setattr__(self, "band_hz", tuple(real(x, "band_hz") for x in self.band_hz))
        if self.emi_mode not in ("complex", "magnitude") or self.sc_mode not in (
            "pearson",
            "literal",
        ):
            raise ValueError("Invalid EMI or SC convention")
        object.__setattr__(self, "block_size", index(self.block_size))
        if not self.block_size:
            raise ValueError("block_size must be positive")
        for key in ("nperseg", "noverlap", "nfft"):
            if getattr(self, key) is not None:
                if name != "CSDI":
                    raise ValueError("Welch parameters apply only to CSDI")
                object.__setattr__(self, key, index(getattr(self, key)))

    @property
    def symmetric(self):
        return self.name == "MIEM" or (self.name == "SC" and self.sc_mode == "pearson")

    def feature(self, item: DIInput):
        x = item.values
        dt = item.dt_s
        if item.domain != "time":
            raise ValueError("Built-in indicators require time series. Use a custom DI for spectra")
        if self.name == "MIEM":
            if len(x) < 2:
                raise ValueError("MIEM needs at least two paths")
            if item.groups and (
                len(item.groups) != len(x) or len({g[:2] for g in item.groups}) != len(x)
            ):
                raise ValueError("MIEM requires distinct sensor paths, one matrix row per path")
            return _iem(x, dt)
        if self.name == "CSDI":
            if len(x) != 2:
                raise ValueError("CSDI needs exactly two simultaneous paths")
            if item.groups and (len(item.groups) != 2 or item.groups[0][2] != item.groups[1][2]):
                raise ValueError("CSDI requires two groups at the same frequency")
            if item.groups and item.sources:
                for pulse in {s.pulse for s in item.sources}:
                    starts = [s.start_s for s in item.sources if s.pulse == pulse]
                    if np.ptp(starts) > dt * 1e-6:
                        raise ValueError(
                            "CSDI channels need synchronized windows on the same time axis"
                        )
            return _coherence(x, dt, self.nperseg, self.noverlap, self.nfft, self.band_hz)
        if len(x) != 1:
            raise ValueError(f"{self.name} needs one input channel")
        y = x[0]
        if self.name == "EMI":
            spectrum = np.fft.rfft(y)
            freq = np.fft.rfftfreq(len(y), dt)
            chosen = spectrum[_bins(freq, self.band_hz)]
            return chosen if self.emi_mode == "complex" else np.abs(chosen)
        if self.name == "SC":
            centered = y - y.mean()
            norm = _positive(np.linalg.norm(centered), "Centered signal norm")
            return centered / norm, norm / np.sqrt(len(y))
        mat = _cwt(y, dt, self.scales, self.wavelet, self.precision)
        if self.name == "EDR":
            return float(np.abs(mat).sum())
        if np.iscomplexobj(mat):
            raise ValueError(
                "IDC uses Pearson correlations on real CWT columns. Use a real wavelet"
            )
        mat -= mat.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(mat, axis=0)
        if (norms == 0).any():
            raise ValueError("IDC is undefined for constant CWT columns")
        return mat / norms

    def difference(self, r, t) -> float:
        if self.name == "EMI":
            return float(np.sum(abs(r - t)) / _positive(np.abs(r).sum(), "EMI reference spectrum"))
        if self.name == "EDR":
            return float(abs(t - r) / _positive(t, "EDR test CWT magnitude"))
        if self.name == "MIEM":
            scale = _positive(max(r.max(), t.max()), "MIEM joint scale")
            return float(np.max(abs(r - t)) / scale)
        if self.name == "CSDI":
            return float(
                np.linalg.norm(r - t) / _positive(np.linalg.norm(r), "Reference coherence norm")
            )
        if self.name == "SC":
            if r is t:
                return 0.0
            corr = float(np.clip(r[0] @ t[0], -1, 1))
            if self.sc_mode == "literal":
                return float(1 / r[1] ** 2 - corr / (r[1] * t[1]))
            return 1.0 - corr
        # Every reference column searches every test column. Block the time
        # axis to avoid materializing an N-by-N score matrix for long pulses.
        if r is t:
            return 0.0
        n = r.shape[1]
        score = 0.0
        for i in range(0, n, self.block_size):
            corr = r[:, i : i + self.block_size].T @ t
            score += np.clip(corr.max(axis=1), -1, 1).sum()
        return float(max(0.0, 1.0 - score / n))

    def __call__(self, reference: DIInput, test: DIInput) -> float:
        reference.compatible(test)
        first = self.feature(reference)
        return self.difference(first, first if test is reference else self.feature(test))
