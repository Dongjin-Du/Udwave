"""Acquisition data with explicit axes and SI time units."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def real(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (float, int, np.floating, np.integer)
    ):
        raise TypeError(f"{name} must be a real number")
    x = float(value)
    if not np.isfinite(x) or (positive and x <= 0):
        raise ValueError(f"Invalid {name}: {value}")
    return x


def index(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("Channel and pulse indices must be nonnegative integers")
    return int(value)


def vector(values: ArrayLike, name: str) -> Array:
    raw = np.asarray(values)
    if raw.dtype.kind not in "iuf" or raw.ndim != 1 or not raw.size or not np.isfinite(raw).all():
        raise ValueError(f"{name} must be a nonempty, finite, real vector")
    return np.frombuffer(raw.astype(float, copy=False).tobytes(), dtype=float)


def _mask(mask: ArrayLike) -> NDArray[np.bool_]:
    a = np.asarray(mask)
    if a.dtype.kind not in "biuf" or a.ndim != 2 or not np.isin(a, [0, 1]).all() or not a.any():
        raise ValueError("mask must be a nonempty binary Tx × Rx matrix with an active path")
    return np.frombuffer(a.astype(bool).tobytes(), dtype=bool).reshape(a.shape)


class Group(NamedTuple):
    """One path at one excitation frequency."""

    tx: int
    rx: int
    frequency_hz: float


class Key(NamedTuple):
    tx: int
    rx: int
    frequency_hz: float
    pulse: int

    @property
    def group(self) -> Group:
        return Group(*self[:3])


@dataclass(frozen=True, init=False, eq=False)
class Trace:
    """A single pulse record. Channels share a uniform clock in seconds."""

    time_s: Array
    received: Array
    sent: Array | None
    trigger_s: float | None

    def __init__(
        self,
        time_s: ArrayLike,
        received: ArrayLike,
        *,
        sent: ArrayLike | None = None,
        trigger_s: float | None = None,
    ):
        t = vector(time_s, "time_s")
        y = vector(received, "received")
        x = None if sent is None else vector(sent, "sent")
        if t.size < 3 or t.shape != y.shape or (x is not None and x.shape != t.shape):
            raise ValueError("All channels must have the same length, at least 3 samples")
        dt = (t[-1] - t[0]) / (len(t) - 1)
        if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-6, atol=0):
            raise ValueError("time_s must be increasing and uniformly sampled")
        object.__setattr__(self, "time_s", t)
        object.__setattr__(self, "received", y)
        object.__setattr__(self, "sent", x)
        object.__setattr__(
            self, "trigger_s", None if trigger_s is None else real(trigger_s, "trigger_s")
        )

    @property
    def dt_s(self) -> float:
        return float((self.time_s[-1] - self.time_s[0]) / (self.time_s.size - 1))


@dataclass(frozen=True, init=False, eq=False)
class TestSet:
    """One complete measurement. A path can have a different number of pulses."""

    __test__ = False
    sample_id: str
    test_id: str
    mask: NDArray[np.bool_]
    traces: Mapping[Key, Trace]
    protocol: str
    unit: str

    def __init__(
        self,
        sample_id: str,
        test_id: str,
        mask: ArrayLike,
        traces: Mapping[tuple[int, int, float, int], Trace],
        *,
        protocol: str = "default",
        unit: str = "V",
    ):
        for name, value in {
            "sample_id": sample_id,
            "test_id": test_id,
            "protocol": protocol,
            "unit": unit,
        }.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
            object.__setattr__(self, name, value)
        active = _mask(mask)
        paths = set(zip(*np.nonzero(active)))
        clean = {}
        for (tx, rx, f, p), trace in traces.items():
            key = Key(index(tx), index(rx), real(f, "frequency_hz", positive=True), index(p))
            if not isinstance(trace, Trace):
                raise TypeError("Every trace must be a Trace")
            if key[:2] not in paths:
                raise ValueError(f"Inactive or unknown path {key[:2]}")
            if key.frequency_hz >= 0.5 / trace.dt_s:
                raise ValueError(f"Excitation must be below Nyquist for {key}")
            if key in clean:
                raise ValueError(f"Duplicate trace {key}")
            clean[key] = trace
        missing = paths - {key[:2] for key in clean}
        if missing:
            raise ValueError(f"Missing traces on active paths {sorted(missing)}")
        object.__setattr__(self, "mask", active)
        object.__setattr__(self, "traces", MappingProxyType(dict(sorted(clean.items()))))

    @classmethod
    def from_arrays(
        cls,
        sample_id: str,
        test_id: str,
        mask: ArrayLike,
        *,
        time_s: ArrayLike,
        frequencies_hz: ArrayLike,
        received: ArrayLike,
        sent: ArrayLike | None = None,
        trigger_s: float | None = None,
        protocol: str = "default",
        unit: str = "V",
    ) -> TestSet:
        """Dense received[tx,rx,freq,pulse,time]. Sent may omit the receiver axis."""
        active = _mask(mask)
        freqs = vector(frequencies_hz, "frequencies_hz")
        if len(np.unique(freqs)) != freqs.size:
            raise ValueError("Frequencies must be distinct")
        y = np.asarray(received)
        x = None if sent is None else np.asarray(sent)
        if y.ndim != 5 or y.shape[:3] != (*active.shape, len(freqs)) or not y.shape[3]:
            raise ValueError("received must have axes (tx,rx,freq,pulse,time)")
        if x is not None and x.shape not in (y.shape, (y.shape[0], *y.shape[2:])):
            raise ValueError("sent shape must match received or omit the rx axis")
        traces = {}
        for tx, rx in zip(*np.nonzero(active)):
            for j, f in enumerate(freqs):
                for p in range(y.shape[3]):
                    send = None if x is None else (x[tx, j, p] if x.ndim == 4 else x[tx, rx, j, p])
                    traces[tx, rx, f, p] = Trace(
                        time_s, y[tx, rx, j, p], sent=send, trigger_s=trigger_s
                    )
        return cls(sample_id, test_id, active, traces, protocol=protocol, unit=unit)
