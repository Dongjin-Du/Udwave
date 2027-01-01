"""Fit on reference installations once. Apply the same timing plan to other specimens."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

from .data import Array, Group, Key, TestSet, Trace, real
from .detect import Peak, Settings, detect, span
from .dispersion import Dispersion, ModeMatch
from .stability import Track, tracks

Selector = Callable[[Group, tuple[Track, ...]], Track | None]


@dataclass(frozen=True)
class Selection:
    settings: Settings
    candidates: tuple[Track, ...]
    selected: Track | None
    distance_m: float | None
    matches: tuple[ModeMatch, ...]
    dt_s: float

    @property
    def center_s(self) -> float | None:
        return self.settings.fixed_s if self.selected is None else self.selected.center_s


@dataclass(frozen=True)
class Waveform:
    sample_id: str
    test_id: str
    key: Key
    trace: Trace
    status: str
    zero_s: float | None
    center_s: float | None
    arrival_s: float | None
    start: int | None
    stop: int | None
    peaks: tuple[Peak, ...]
    matches: tuple[ModeMatch, ...]
    distance_m: float | None

    @property
    def window(self) -> Array | None:
        """Original received voltage in [start, stop), or None on failure."""
        if self.start is None:
            return None
        return self.trace.received[self.start : self.stop]

    @property
    def time_s(self) -> Array | None:
        """Window time relative to the corrected launch time."""
        if self.zero_s is None or self.start is None:
            return None
        return self.trace.time_s[self.start : self.stop] - self.zero_s

    @property
    def velocity_m_s(self) -> float | None:
        if self.distance_m is None or self.arrival_s is None or self.arrival_s <= 0:
            return None
        return self.distance_m / self.arrival_s


@dataclass(frozen=True)
class WaveformSet:
    """Results of applying one plan. Failed records stay in the original order."""

    plan: PacketPlan
    tests: tuple[TestSet, ...]
    records: tuple[Waveform, ...]

    def matrix(
        self, group: Group | tuple[int, int, float], *, drop_failed: bool = False
    ) -> tuple[Array, tuple[tuple[str, str, int], ...]]:
        """Stack raw windows for one path/frequency. Return row IDs with the matrix."""
        rows = [r for r in self.records if r.key.group == group]
        if not rows:
            raise KeyError(group)
        if not drop_failed and any(r.window is None for r in rows):
            raise ValueError("Failed records present. Inspect statuses or set drop_failed=True")
        good = [r for r in rows if r.window is not None]
        if not good:
            raise ValueError("No usable windows in the group")
        if len({len(r.window) for r in good}) != 1:
            raise ValueError(
                "Unequal lengths. Use individual records or choose an integer-sample width"
            )
        return np.stack([r.window for r in good]), tuple(
            (r.sample_id, r.test_id, r.key.pulse) for r in good
        )

    def iter_windows(self) -> Iterator[dict]:
        """Yield independent-package inputs as dictionaries of scalars and array views.

        Each row keeps its full measurement key. A failed record has no signal
        or time array. The returned arrays can be consumed without this package.
        """
        for row in self.records:
            yield {
                "sample_id": row.sample_id,
                "test_id": row.test_id,
                **row.key._asdict(),
                "protocol": self.plan.protocol,
                "unit": self.plan.unit,
                "status": row.status,
                "zero_s": row.zero_s,
                "center_s": row.center_s,
                "arrival_s": row.arrival_s,
                "start": row.start,
                "stop": row.stop,
                "time_s": row.time_s,
                "received": row.window,
                "sent": None
                if row.trace.sent is None or row.start is None
                else row.trace.sent[row.start : row.stop],
            }

    def export(self, directory: str | Path) -> None:
        from .exchange import export

        export(self, directory)


def _check(tests: Iterable[TestSet]) -> tuple[TestSet, ...]:
    tests = tuple(tests)
    if not tests or not all(isinstance(t, TestSet) for t in tests):
        raise ValueError("Provide one or more TestSet objects")
    if len({(t.sample_id, t.test_id) for t in tests}) != len(tests):
        raise ValueError("Duplicate (sample_id, test_id)")
    sample = tests[0]
    for t in tests[1:]:
        if (t.protocol, t.unit) != (sample.protocol, sample.unit) or not np.array_equal(
            t.mask, sample.mask
        ):
            raise ValueError("Measurements need compatible protocol, channel unit and path mask")
    return tests


def _match(
    table: Dispersion | None, group: Group, distance: float | None, t: float | None, tol: float
) -> tuple[ModeMatch, ...]:
    if table is None or distance is None or t is None or t <= 0:
        return ()
    return table.match(group.frequency_hz, distance, t, tolerance_s=tol)


def _extract(
    test: TestSet,
    key: Key,
    trace: Trace,
    sel: Selection,
    dispersion: Dispersion | None,
    mode_tol: float | None,
) -> Waveform:
    cfg = sel.settings
    if not np.isclose(trace.dt_s, sel.dt_s, rtol=1e-6, atol=0):
        raise ValueError(f"Sampling interval changed for {key.group}")
    detection = detect(trace, cfg)
    t0, peaks, status = detection
    center = sel.center_s
    arrival = start = stop = None
    if status == "ok":
        if cfg.method == "stable":
            if center is None:
                status = "no_stable_track"
            else:
                near = min(peaks, key=lambda p: (abs(p.delay_s - center), -p.score, p.delay_s))
                eps = trace.dt_s * 1e-7
                if (
                    abs(near.delay_s - center) > cfg.tolerance_s + eps
                    or not center - cfg.width_s / 2 - eps
                    <= near.delay_s
                    < center + cfg.width_s / 2 - eps
                ):
                    status = "target_missing"
                else:
                    arrival = near.delay_s
        else:
            best = peaks[0] if cfg.method == "first" else max(peaks, key=lambda p: p.score)
            center = arrival = best.delay_s
    if status in ("ok", "fixed") and center is not None and t0 is not None:
        a, b = span(trace, t0 + center - cfg.width_s / 2, t0 + center + cfg.width_s / 2)
        if a < 0 or b > trace.time_s.size or b <= a:
            status = "invalid_window"
        else:
            start, stop = a, b
    matches = _match(dispersion, key.group, sel.distance_m, arrival, mode_tol or cfg.tolerance_s)
    return Waveform(
        test.sample_id,
        test.test_id,
        key,
        trace,
        status,
        t0,
        center,
        arrival,
        start,
        stop,
        peaks,
        matches,
        sel.distance_m,
    )


@dataclass(frozen=True)
class PacketPlan:
    """Calibrated rules and SAFE evidence, independent of the training voltages."""

    reference_id: str
    test_ids: tuple[str, ...]
    protocol: str
    unit: str
    mask: tuple[tuple[int, ...], ...]
    groups: Mapping[Group, Selection]
    dispersion: Dispersion | None
    mode_tolerance_s: float | None
    selector_name: str

    def apply(self, tests: Iterable[TestSet]) -> WaveformSet:
        """Apply with no re-fitting, preserving delays relative to the common zero."""
        tests = _check(tests)
        records = []
        for test in tests:
            if (test.protocol, test.unit) != (self.protocol, self.unit) or not np.array_equal(
                test.mask, self.mask
            ):
                raise ValueError("Protocol, unit or path mask differs from the calibration plan")
            observed = {k.group for k in test.traces}
            if observed != set(self.groups):
                raise ValueError(
                    f"{test.test_id}: unexpected or missing path/frequency groups: {observed ^ set(self.groups)}"
                )
            for key, tr in test.traces.items():
                records.append(
                    _extract(
                        test,
                        key,
                        tr,
                        self.groups[key.group],
                        self.dispersion,
                        self.mode_tolerance_s,
                    )
                )
        return WaveformSet(self, tests, tuple(records))

    def save(self, path: str | Path) -> None:
        from .exchange import save_plan

        save_plan(self, path)

    @classmethod
    def load(cls, path: str | Path) -> PacketPlan:
        from .exchange import load_plan

        return load_plan(path)


def fit(
    tests: Iterable[TestSet],
    settings: Settings | Mapping[Group, Settings],
    *,
    distances_m: Mapping[tuple[int, int], float] | None = None,
    dispersion: Dispersion | None = None,
    mode_tolerance_s: float | None = None,
    selector: Selector | None = None,
) -> PacketPlan:
    """Calibrate on a single reference sample, independently by (tx,rx,frequency_hz)."""
    tests = _check(tests)
    first = tests[0]
    if any(t.sample_id != first.sample_id for t in tests):
        raise ValueError("Fit on one sample ID at a time. Apply the locked plan to the others")
    observed = {k.group for k in first.traces}
    if any({k.group for k in t.traces} != observed for t in tests):
        raise ValueError("Missing or unexpected path/frequency groups across measurements")
    if not isinstance(settings, Settings) and set(settings) != observed:
        raise ValueError("Settings must cover exactly the observed path/frequency groups")
    distances = {} if distances_m is None else dict(distances_m)
    paths = {g[:2] for g in observed}
    if not set(distances) <= paths or (dispersion is not None and set(distances) != paths):
        raise ValueError("Specify distances for all and only active paths when using dispersion")
    if mode_tolerance_s is not None:
        mode_tolerance_s = real(mode_tolerance_s, "mode_tolerance_s", positive=True)
    by_group = {g: [] for g in observed}
    for test in tests:
        for key, tr in test.traces.items():
            by_group[key.group].append((test.test_id, key.pulse, tr))
    groups = {}
    for g in sorted(observed):
        cfg = settings if isinstance(settings, Settings) else settings[g]
        if not isinstance(cfg, Settings):
            raise TypeError("Each group needs Settings")
        intervals = [tr.dt_s for _, _, tr in by_group[g]]
        if not np.allclose(intervals, intervals[0], rtol=1e-6, atol=0):
            raise ValueError(f"Inconsistent sampling interval for {g}")
        dist = real(distances[g[:2]], "distance_m", positive=True) if g[:2] in distances else None
        selected = None
        proposals = ()
        if cfg.method == "stable":
            proposals = tracks(by_group[g], len(tests), cfg)
            eligible = tuple(
                t for t in proposals if t.hits >= cfg.min_tests and t.coverage >= cfg.min_coverage
            )
            if eligible:
                selected = eligible[0] if selector is None else selector(g, eligible)
                if selected is not None and (
                    not isinstance(selected, Track) or selected not in eligible
                ):
                    raise ValueError("selector must return an eligible Track or None")
        matched = _match(
            dispersion,
            g,
            dist,
            selected.center_s if selected else None,
            mode_tolerance_s or cfg.tolerance_s,
        )
        groups[g] = Selection(cfg, proposals, selected, dist, matched, intervals[0])
    return PacketPlan(
        first.sample_id,
        tuple(t.test_id for t in tests),
        first.protocol,
        first.unit,
        tuple(tuple(map(int, row)) for row in first.mask),
        MappingProxyType(groups),
        dispersion,
        mode_tolerance_s,
        "variance"
        if selector is None
        else getattr(selector, "__qualname__", type(selector).__qualname__),
    )


def process(
    tests: Iterable[TestSet], settings: Settings | Mapping[Group, Settings], **kwargs
) -> WaveformSet:
    """Calibrate and inspect one reference sample. For other samples use fit(...).apply(...)."""
    tests = tuple(tests)
    return fit(tests, settings, **kwargs).apply(tests)
