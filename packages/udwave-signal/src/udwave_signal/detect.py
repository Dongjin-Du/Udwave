"""Time gates and waveform inspection. No filtering is applied to exported voltages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import numpy as np
from scipy import signal

from .data import Array, Trace, index, real, vector

Window = tuple[float, float]


def bounds(window: Window, name: str) -> Window:
    a, b = (real(x, name) for x in window)
    if a >= b:
        raise ValueError(f"{name} must increase")
    return a, b


def span(trace: Trace, start: float, end: float) -> tuple[int, int]:
    """Half-open sample indices. Snap tiny clock roundoff at a sample boundary."""
    positions = (np.asarray([start, end]) - trace.time_s[0]) / trace.dt_s
    i, j = np.ceil(positions - 1e-7).astype(np.int64)
    return int(i), int(j)


def _envelope(y: Array) -> Array:
    # Zero padding prevents the periodic FFT boundary from joining both ends.
    return np.abs(signal.hilbert(y, N=2 * len(y))[: len(y)])


def _peaks(values: Array, threshold: float, gap: float, dt: float) -> np.ndarray:
    if not values.size or values.max() <= 0:
        return np.empty(0, dtype=int)
    idx = signal.find_peaks(
        np.r_[-np.inf, values, -np.inf],
        height=max(threshold, np.finfo(float).tiny),
        distance=max(1.0, gap / dt - 1e-7),
    )[0]
    return idx - 1


@dataclass(frozen=True)
class Settings:
    """All times are seconds. Search and extraction windows are half-open."""

    search_s: Window
    width_s: float
    method: Literal["stable", "peak", "first", "template", "fixed"] = "stable"
    zero: Literal["trigger", "sent", "crosstalk", "manual"] = "trigger"
    zero_search_s: Window | None = None
    manual_zero_s: float | None = None
    offset_s: float = 0.0
    zero_min_height: float = 0.0
    min_height: float = 0.0
    relative_height: float = 0.15
    separation_s: float | None = None
    tolerance_s: float | None = None
    min_coverage: float = 0.8
    min_tests: int = 2
    fixed_s: float | None = None
    template: tuple[float, ...] | None = None
    min_correlation: float = 0.7
    band_hz: Window | None = None

    def __post_init__(self):
        if self.method not in {"stable", "peak", "first", "template", "fixed"}:
            raise ValueError("Unknown selection method")
        if self.zero not in {"trigger", "sent", "crosstalk", "manual"}:
            raise ValueError("Unknown zero method")
        for field in ("search_s", "zero_search_s", "band_hz"):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, bounds(value, field))
        if self.search_s is None or self.search_s[0] < 0:
            raise ValueError("search_s must contain nonnegative delays")
        if self.band_hz and self.band_hz[0] <= 0:
            raise ValueError("Bandpass frequencies must be positive")
        if (self.zero in {"sent", "crosstalk"}) != (self.zero_search_s is not None):
            raise ValueError("zero_search_s is required only for sent or crosstalk")
        if (self.zero == "manual") != (self.manual_zero_s is not None):
            raise ValueError("Set manual_zero_s only with zero='manual'")
        if (self.method == "fixed") != (self.fixed_s is not None):
            raise ValueError("Set fixed_s only with method='fixed'")
        for field in (
            "manual_zero_s",
            "offset_s",
            "fixed_s",
            "width_s",
            "min_height",
            "zero_min_height",
            "relative_height",
            "min_correlation",
            "min_coverage",
            "separation_s",
            "tolerance_s",
        ):
            value = getattr(self, field)
            if value is not None:
                object.__setattr__(self, field, real(value, field))
        if self.fixed_s is not None and not self.search_s[0] <= self.fixed_s < self.search_s[1]:
            raise ValueError("fixed_s must lie in search_s")
        if self.width_s <= 0 or min(self.zero_min_height, self.min_height) < 0:
            raise ValueError("width_s must be positive and height floors must be nonnegative")
        for field, frac in (("separation_s", 0.5), ("tolerance_s", 0.25)):
            if getattr(self, field) is None:
                object.__setattr__(self, field, self.width_s * frac)
            elif getattr(self, field) <= 0:
                raise ValueError(f"{field} must be positive")
        if (
            not 0 < self.min_coverage <= 1
            or not 0 <= self.relative_height <= 1
            or not 0 < self.min_correlation <= 1
        ):
            raise ValueError("Invalid coverage, height fraction or correlation")
        if index(self.min_tests) < 2:
            raise ValueError("Stability needs at least two complete measurements")
        object.__setattr__(self, "min_tests", int(self.min_tests))
        if self.method == "template" and self.template is None:
            raise ValueError("template method requires a pulse template")
        if self.template is not None:
            if self.method not in ("stable", "template"):
                raise ValueError("Use templates with stable or template selection")
            ref = vector(self.template, "template")
            if ref.size < 3 or ref.size % 2 == 0 or np.ptp(ref) == 0:
                raise ValueError("A template needs odd length >=3 and nonzero variation")
            object.__setattr__(self, "template", tuple(map(float, ref)))


class Peak(NamedTuple):
    delay_s: float
    score: float


class Detection(NamedTuple):
    zero_s: float | None
    peaks: tuple[Peak, ...]
    status: str


def _zero(trace: Trace, cfg: Settings) -> float | None:
    if cfg.zero == "trigger":
        return trace.trigger_s
    if cfg.zero == "manual":
        return cfg.manual_zero_s
    x = trace.sent if cfg.zero == "sent" else trace.received
    if x is None:
        return None
    i, j = span(trace, *cfg.zero_search_s)
    if i < 0 or j > len(x) or j - i < 3:
        return None
    z = x[i:j]
    env = _envelope(z - np.median(z))
    k = int(np.argmax(env))
    if env[k] <= 0 or env[k] < cfg.zero_min_height:
        return None
    return float(trace.time_s[i + k])


def _matched(y: Array, template: tuple[float, ...], floor: float) -> Array:
    """Absolute local normalized cross correlation at full-overlap centers."""
    ref = np.asarray(template) - np.mean(template)
    n = len(ref)
    if n > y.size:
        return np.empty(0)
    kernel = np.ones(n)
    power = signal.convolve(y * y, kernel, mode="valid")
    power -= signal.convolve(y, kernel, mode="valid") ** 2 / n
    denom = np.linalg.norm(ref) * np.sqrt(np.maximum(0, power))
    ok = (denom > np.max(denom) * 1e-10) & (power >= n * floor**2)
    scores = np.divide(
        np.abs(signal.correlate(y, ref, mode="valid")), denom, out=np.zeros_like(power), where=ok
    )
    return np.clip(scores, 0.0, 1.0)


def detect(trace: Trace, settings: Settings) -> Detection:
    """Detect candidates only inside the requested delay gate, with no data from later echoes."""
    c = settings
    t0 = _zero(trace, c)
    if t0 is None:
        return Detection(None, (), "zero_missing")
    t0 += c.offset_s
    if c.method == "fixed":
        return Detection(t0, (), "fixed")
    i, j = span(trace, t0 + c.search_s[0], t0 + c.search_s[1])
    if i < 0 or j > trace.time_s.size or j - i < 3:
        return Detection(t0, (), "invalid_gate")
    y = trace.received[i:j]
    y = y - np.median(y)
    if c.band_hz is not None:
        if c.band_hz[1] >= 0.5 / trace.dt_s:
            raise ValueError("The upper band edge must be below Nyquist")
        sos = signal.butter(4, c.band_hz, btype="bandpass", fs=1 / trace.dt_s, output="sos")
        # SciPy requires more samples than the default SOS padding.
        if y.size <= 3 * (2 * len(sos) + 1):
            return Detection(t0, (), "invalid_gate")
        y = signal.sosfiltfilt(sos, y)
    if c.template is None:
        score = _envelope(y)
        limit = max(c.min_height, c.relative_height * score.max())
        shift = 0
    else:
        if len(c.template) > len(y):
            return Detection(t0, (), "invalid_gate")
        score = _matched(y, c.template, c.min_height)
        shift = len(c.template) // 2
        limit = c.min_correlation
    idx = _peaks(score, limit, c.separation_s, trace.dt_s)
    peaks = tuple(Peak(float(trace.time_s[i + shift + k] - t0), float(score[k])) for k in idx)
    return Detection(t0, peaks, "ok" if peaks else "no_packet")


def split_train(
    trace: Trace,
    *,
    source: Literal["sent", "crosstalk"],
    search_s: Window,
    min_height: float,
    separation_s: float,
    segment_s: Window,
) -> tuple[Trace, ...]:
    """Split a continuous sweep at peaks of transmitted bursts or electromagnetic pickup.

    Returns full, non-overlapping segments on the original clock. Each detected
    center is stored as trigger_s. The caller assigns frequency and pulse IDs.
    """
    if source not in ("sent", "crosstalk"):
        raise ValueError("source must be sent or crosstalk")
    x = trace.sent if source == "sent" else trace.received
    if x is None:
        raise ValueError("No sent channel")
    i, j = span(trace, *bounds(search_s, "search_s"))
    a, b = bounds(segment_s, "segment_s")
    if i < 0 or j > len(x) or j - i < 3 or not a <= 0 < b:
        raise ValueError("Invalid train gate or segment bounds")
    y = x[i:j]
    positions = (
        _peaks(
            _envelope(y - np.median(y)),
            real(min_height, "min_height", positive=True),
            real(separation_s, "separation_s", positive=True),
            trace.dt_s,
        )
        + i
    )
    records = []
    end = 0
    for k in positions:
        t = trace.time_s[k]
        start, stop = span(trace, t + a, t + b)
        if start < end or stop > len(x):
            raise ValueError("Pulse segments overlap or extend outside the record")
        records.append(
            Trace(
                trace.time_s[start:stop],
                trace.received[start:stop],
                sent=None if trace.sent is None else trace.sent[start:stop],
                trigger_s=t,
            )
        )
        end = stop
    return tuple(records)
