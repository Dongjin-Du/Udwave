"""Translate portable signal windows into comparable indicator inputs."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import signal, stats

from .data import (
    Array,
    DIInput,
    Group,
    Origin,
    Prepared,
    Rejection,
    freeze,
    group,
    index,
    label,
    validate,
)


@dataclass(frozen=True, eq=False)
class Measurement:
    """A complete, validated test presented to an optional custom processor."""

    sample_id: str
    test_id: str
    protocol: str
    unit: str
    groups: tuple[Group, ...]
    pulses: tuple[int, ...]
    dt_s: float
    time_s: Array
    received: Array
    sent: Array | None
    sources: tuple[Origin, ...]

    def item(
        self,
        values,
        *,
        item_id: str = "0",
        processing: str = "custom",
        pulse: int | None = None,
        dt_s: float | None = None,
        domain: str = "time",
    ) -> DIInput:
        if pulse is not None and pulse not in self.pulses:
            raise ValueError("Unknown source pulse")
        sources = tuple(s for s in self.sources if pulse is None or s.pulse == pulse)
        return DIInput(
            self.sample_id,
            self.test_id,
            values,
            self.dt_s if dt_s is None else dt_s,
            item_id,
            self.protocol,
            self.unit,
            self.groups,
            sources,
            processing,
            domain,
        )


Processor = Callable[[Measurement], DIInput | Iterable[DIInput]]


def _aligned(x: Array, max_lag: int) -> Array:
    # Estimate a common lag across channels to preserve relative path delays.
    if not 0 < max_lag < x.shape[-1] // 2:
        raise ValueError("aligned_mean needs 0 < max_lag < half the record length")
    ref = x[:, 0, :] - x[:, 0, :].mean(axis=-1, keepdims=True)
    if not np.any(ref):
        raise ValueError("Cannot align a constant waveform")
    n = x.shape[-1]
    aligned = []
    for row in x.transpose(1, 0, 2):
        centered = row - row.mean(axis=-1, keepdims=True)
        if not np.any(centered):
            raise ValueError("Cannot align a constant waveform")
        score = sum(signal.correlate(a, b, mode="full") for a, b in zip(centered, ref))
        local = score[n - 1 - max_lag : n + max_lag]
        lag = int(np.argmax(local)) - max_lag
        aligned.append(row[:, max_lag + lag : n - max_lag + lag])
    return np.mean(aligned, axis=0)


def _scale(x: Array, den: Array) -> Array:
    if np.any(den == 0):
        raise ValueError("Cannot normalize zero scale")
    return x / den


def _step(x: Array, method: str) -> Array:
    if method == "demean":
        return x - x.mean(axis=-1, keepdims=True)
    if method == "detrend":
        return signal.detrend(x, axis=-1)
    if method in ("hann", "hamming", "blackman", "tukey"):
        return x * signal.get_window(method, x.shape[1], fftbins=False)
    if method == "envelope":
        return np.abs(signal.hilbert(x, axis=-1))
    if method == "zscore":
        return _scale(x - x.mean(axis=-1, keepdims=True), x.std(axis=-1, keepdims=True))
    if method == "peak_normalize":
        return _scale(x, np.max(np.abs(x), axis=-1, keepdims=True))
    if method == "rms_normalize":
        return _scale(x, np.sqrt(np.mean(x * x, axis=-1, keepdims=True)))
    if method == "diff":
        return np.diff(x, axis=-1)
    if method == "rectify":
        return np.abs(x)
    if method == "spectrum":
        return np.abs(np.fft.rfft(x, axis=-1))
    if method == "power":
        return np.abs(np.fft.rfft(x, axis=-1)) ** 2
    raise ValueError(f"Unknown preprocessing step {method!r}")


def _items(
    m: Measurement, pulses: str, layout: str, steps: tuple[str, ...], max_lag: int, channel: str
):
    x = m.received if channel == "received" else m.sent
    if x is None:
        raise ValueError(f"Missing transmitted channel in {m.test_id}")
    if pulses == "each":
        data = list(zip(m.pulses, x.transpose(1, 0, 2)))
    elif pulses == "aligned_mean":
        data = [(None, _aligned(x, index(max_lag)))]
    elif pulses == "stack":
        data = [(None, x.reshape(-1, x.shape[-1]))]
    else:
        methods = {
            "mean": np.mean,
            "median": np.median,
            "rms": lambda a, axis: np.sqrt(np.mean(a * a, axis=axis)),
            "first": lambda a, axis: a[:, 0],
            "last": lambda a, axis: a[:, -1],
            "trimmed_mean": lambda a, axis: stats.trim_mean(a, 0.1, axis=axis),
        }
        if pulses not in methods:
            raise ValueError(f"Unknown pulse operation {pulses!r}")
        data = [(None, methods[pulses](x, axis=1))]
    for p, values in data:
        for step in steps:
            values = _step(values, step)
        if layout == "concat":
            values = values.reshape(1, -1)
        trace = f"{channel}/{pulses}/{layout}/lag={max_lag}/" + ",".join(steps)
        if pulses == "stack":
            trace += f"/ids={m.pulses}"
        selected = {"first": m.pulses[0], "last": m.pulses[-1]}.get(pulses, p)
        domain = "spectrum" if steps and steps[-1] in ("power", "spectrum") else "time"
        yield m.item(
            values,
            pulse=selected,
            item_id=str(p) if p is not None else "0",
            processing=trace,
            domain=domain,
        )


def _assemble(name, rows, keys, on_failure, rejected):
    sample, test = name
    available = {k for k, _ in rows}
    if not set(keys) <= available:
        raise ValueError(f"Missing path/frequency for {name}")
    pulses = sorted({p for k, p in rows if k in keys})
    bad = set()
    labels = set()
    for k in keys:
        for p in pulses:
            if (k, p) not in rows:
                raise ValueError(f"Incomplete pulse grid at {name}, {k}, {p}")
            r = rows[k, p]
            labels.add((label(r["protocol"], "protocol"), label(r["unit"], "unit")))
            if r["status"] not in ("ok", "fixed"):
                if on_failure == "raise":
                    raise ValueError(f"Failed window at {name}, {k}, {p}: {r['status']}")
                bad.add(p)
                rejected.append(Rejection(sample, test, k, p, r["status"]))
    if len(labels) != 1:
        raise ValueError(f"Mixed protocol or unit in {name}")
    if bad and on_failure == "drop_test":
        return None
    pulses = tuple(p for p in pulses if p not in bad)
    if not pulses:
        return None
    t, y, x, sources = [], [], [], []
    dt = None
    for k in keys:
        for p in pulses:
            r = rows[k, p]
            axis = freeze(r["time_s"], "time_s")
            values = freeze(r["received"], "received")
            if axis.ndim != 1 or axis.size < 2 or values.shape != axis.shape:
                raise ValueError("Expected matching time and signal vectors")
            if dt is None:
                dt = float((axis[-1] - axis[0]) / (axis.size - 1))
            if dt <= 0 or not np.allclose(np.diff(axis), dt, rtol=1e-6, atol=0):
                raise ValueError("Window sample intervals must be uniform and equal")
            if t and t[0].shape != axis.shape:
                raise ValueError("Window lengths differ within a measurement")
            sent = r.get("sent")
            if sent is not None:
                sent = freeze(sent, "sent")
                if sent.shape != axis.shape:
                    raise ValueError("Sent and received window lengths differ")
                x.append(sent)
            start, stop = r.get("start"), r.get("stop")
            if start is not None or stop is not None:
                if index(stop) - index(start) != len(values):
                    raise ValueError("Inconsistent source window indices")
                start, stop = int(start), int(stop)
            t.append(axis)
            y.append(values)
            sources.append(Origin(*k, p, start, stop, float(axis[0])))
    shape = (len(keys), len(pulses), -1)
    protocol, unit = labels.pop()
    return Measurement(
        sample,
        test,
        protocol,
        unit,
        keys,
        pulses,
        dt,
        freeze(t).reshape(shape),
        freeze(y).reshape(shape),
        freeze(x).reshape(shape) if len(x) == len(y) else None,
        tuple(sources),
    )


def prepare(
    rows: Iterable[Mapping],
    *,
    groups: Sequence[Group] | None = None,
    pulses: str = "mean",
    layout: str = "channels",
    steps: Sequence[str] = (),
    max_lag: int = 0,
    channel: str = "received",
    on_failure: str = "raise",
    processor: Processor | None = None,
) -> Prepared:
    """Consume WaveformSet.iter_windows() or equivalent dictionaries, never importing UDwave Signal."""
    if on_failure not in ("raise", "drop_test", "drop_pulse") or layout not in (
        "channels",
        "concat",
    ):
        raise ValueError("Unknown failure policy or layout")
    if channel not in ("received", "sent"):
        raise ValueError("channel must be received or sent")
    if processor is not None and (
        pulses != "mean" or steps or layout != "channels" or max_lag or channel != "received"
    ):
        raise ValueError("A processor replaces pulse, channel, layout and step settings")
    if max_lag and pulses != "aligned_mean":
        raise ValueError("max_lag is only used with aligned_mean")
    if isinstance(steps, str):
        raise TypeError("steps must be a sequence of names")
    steps = tuple(steps)
    if any(s in ("spectrum", "power") for s in steps[:-1]):
        raise ValueError("Spectral transforms must be last")
    tests = defaultdict(dict)
    all_groups = set()
    for r in rows:
        name = label(r["sample_id"], "sample_id"), label(r["test_id"], "test_id")
        k = group((r["tx"], r["rx"], r["frequency_hz"]))
        key = (k, index(r["pulse"]))
        if key in tests[name]:
            raise ValueError(f"Duplicate pulse {name} {key}")
        tests[name][key] = r
        all_groups.add(k)
    keys = tuple(sorted(all_groups)) if groups is None else tuple(group(k) for k in groups)
    if not keys or len(set(keys)) != len(keys):
        raise ValueError("Select at least one distinct group")
    result = []
    rejected = []
    for name, block in tests.items():
        measurement = _assemble(name, block, keys, on_failure, rejected)
        if measurement is None:
            continue
        output = (
            processor(measurement)
            if processor is not None
            else _items(measurement, pulses, layout, steps, max_lag, channel)
        )
        items = (output,) if isinstance(output, DIInput) else tuple(output)
        if not items or any(not isinstance(x, DIInput) or x.key[:2] != name for x in items):
            raise ValueError(
                "Processor must preserve sample and test IDs and return DIInput objects"
            )
        result.extend(items)
    if not result:
        raise ValueError("No valid measurements remain")
    return Prepared(validate(result), tuple(rejected))
