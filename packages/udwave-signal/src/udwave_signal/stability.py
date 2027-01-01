"""Matching with equal influence per complete measurement, independent of pulse count."""

from __future__ import annotations

import itertools
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .data import Trace
from .detect import Settings, detect


@dataclass(frozen=True)
class Track:
    center_s: float
    variance_s2: float
    coverage: float
    hits: int
    total: int
    pulse_hits: int
    test_delays: tuple[tuple[str, float], ...]

    @property
    def std_s(self) -> float:
        return self.variance_s2**0.5


def tracks(
    records: list[tuple[str, int, Trace]], total: int, config: Settings
) -> tuple[Track, ...]:
    """Match at most one peak per pulse. A valid track must reproduce itself
    when extraction is repeated at its final, fixed reference delay.
    """
    events = [
        (peak.delay_s, test_id, pulse, peak.score)
        for test_id, pulse, trace in records
        for peak in detect(trace, config).peaks
    ]
    events.sort()
    delays = [e[0] for e in events]
    tol = config.tolerance_s
    # Include a boundary within a tiny fraction of one sample.
    epsilon = records[0][2].dt_s * 1e-7
    proposals = {}
    seeds = set(delays)
    # Even two installations separated by up to twice the tolerance can
    # share one center when neither measured peak is at the midpoint.
    seeds.update((a + b) / 2 for a, b in itertools.pairwise(delays) if tol < b - a <= 2 * tol)
    visited = set()
    for seed in sorted(seeds):
        center = seed
        for _ in range(32):
            if center in visited:
                break
            visited.add(center)
            local = {}
            lo = bisect_left(delays, center - tol - epsilon)
            hi = bisect_right(delays, center + tol + epsilon)
            for t, test_id, pulse, height in events[lo:hi]:
                if (
                    not center - config.width_s / 2 - epsilon
                    <= t
                    < center + config.width_s / 2 - epsilon
                ):
                    continue
                key = (test_id, pulse)
                entry = (abs(t - center), -height, t)
                if key not in local or entry < local[key]:
                    local[key] = entry
            groups = defaultdict(list)
            for (test_id, _), (_, _, t) in local.items():
                groups[test_id].append(t)
            if not groups:
                break
            by_test = tuple(sorted((m, float(np.median(values))) for m, values in groups.items()))
            times = [t for _, t in by_test]
            target = float(np.median(times))
            if center == target:
                if len(groups) >= 2 and by_test not in proposals:
                    proposals[by_test] = Track(
                        center,
                        float(np.var(times, ddof=1)),
                        len(groups) / total,
                        len(groups),
                        total,
                        len(local),
                        by_test,
                    )
                break
            center = target
    # A candidate at the edge of a neighborhood must not win by discarding
    # the noisier observations of that same packet.
    unique = []
    for tr in sorted(
        proposals.values(), key=lambda x: (-x.hits, -x.pulse_hits, x.variance_s2, x.center_s)
    ):
        if all(abs(tr.center_s - prev.center_s) > tol for prev in unique):
            unique.append(tr)
    return tuple(
        sorted(unique, key=lambda t: (t.variance_s2, -t.coverage, -t.pulse_hits, t.center_s))
    )
