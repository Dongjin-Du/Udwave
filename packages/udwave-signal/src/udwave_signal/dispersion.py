"""External group-velocity tables. No dispersion solver or mode attribution."""

from __future__ import annotations

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .data import real


class ModeMatch(NamedTuple):
    mode: str
    velocity_m_s: float
    predicted_s: float
    residual_s: float


@dataclass(frozen=True, init=False)
class Dispersion:
    """Each row contains (mode, frequency_hz, group_velocity_m_s)."""

    rows: tuple[tuple[str, float, float], ...]

    def __init__(self, rows: Iterable[tuple[str, float, float]]):
        values = {}
        for mode, f, v in rows:
            if not isinstance(mode, str) or not mode.strip():
                raise ValueError("A mode needs a nonempty label")
            key = (mode.strip(), real(f, "frequency_hz", positive=True))
            if key in values:
                raise ValueError(
                    f"Duplicate mode and frequency {key}. Give distinct branches unique labels"
                )
            values[key] = real(v, "group velocity", positive=True)
        if not values:
            raise ValueError("Empty group-velocity table")
        object.__setattr__(self, "rows", tuple((m, f, v) for (m, f), v in sorted(values.items())))

    @classmethod
    def from_csv(
        cls,
        path: str | Path,
        *,
        mode: str = "mode",
        frequency: str = "frequency_hz",
        velocity: str = "group_velocity_m_s",
        frequency_unit: str = "Hz",
        velocity_unit: str = "m/s",
        delimiter: str = ",",
        skiprows: int = 0,
    ) -> Dispersion:
        """Map headers and units from a long-form SAFE result export."""
        fscale = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6}
        vscale = {"m/s": 1.0, "km/s": 1e3, "mm/us": 1e3}
        if frequency_unit not in fscale or velocity_unit not in vscale or skiprows < 0:
            raise ValueError("Unsupported units or skiprows")
        with Path(path).open(encoding="utf-8-sig", newline="") as f:
            for _ in range(skiprows):
                next(f, None)
            reader = csv.DictReader(f, delimiter=delimiter)
            if not {mode, frequency, velocity}.issubset(reader.fieldnames or ()):
                raise ValueError(
                    "Missing dispersion columns. Supply mode, frequency and group velocity headers"
                )
            return cls(
                (
                    r[mode],
                    float(r[frequency]) * fscale[frequency_unit],
                    float(r[velocity]) * vscale[velocity_unit],
                )
                for r in reader
            )

    def match(
        self, frequency_hz: float, distance_m: float, delay_s: float, *, tolerance_s: float
    ) -> tuple[ModeMatch, ...]:
        """Return every compatible branch, sorted by absolute time residual."""
        freq = real(frequency_hz, "frequency_hz", positive=True)
        length = real(distance_m, "distance_m", positive=True)
        observed = real(delay_s, "delay_s", positive=True)
        tol = real(tolerance_s, "tolerance_s", positive=True)
        curves = {}
        for m, f, v in self.rows:
            curves.setdefault(m, []).append((f, v))
        matches = []
        for mode, curve in curves.items():
            f, v = zip(*curve)
            if f[0] <= freq <= f[-1]:
                speed = float(np.interp(freq, f, v))
                predicted = length / speed
                if abs(observed - predicted) <= tol:
                    matches.append(ModeMatch(mode, speed, predicted, observed - predicted))
        return tuple(sorted(matches, key=lambda m: abs(m.residual_s)))
