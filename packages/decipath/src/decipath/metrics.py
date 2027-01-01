"""Distribution contrasts with explicitly shared bins and sampling weights."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import Literal

import numpy as np
from scipy import special, stats

from .inputs import Array, Evidence, Source, frozen, labels
from .policies import _atoms, _call, _intervals

Direction = Literal["min", "max"]


@dataclass(frozen=True, eq=False)
class Contrast:
    """Inputs for one candidate and the common observation operators for its metrics."""

    name: str
    states: tuple[str, str]
    left: Evidence
    right: Evidence
    source: Source
    bins: int
    cuts: Array | None
    points: int

    def _measure(self, cell: Evidence) -> tuple[Array, Array]:
        if self.source == "empirical":
            x, mass = _atoms(cell)
        else:
            q = (np.arange(self.points) + 0.5) / self.points
            x = _call(cell.fitted, "ppf", q)
            if np.any(x[1:] < x[:-1]):
                raise ValueError("ppf must be nondecreasing")
            x, counts = np.unique(x, return_counts=True)
            mass = counts / self.points
        return frozen(x), frozen(mass / mass.sum())

    @cached_property
    def measures(self):
        """Two (sorted support, probability mass) pairs. Fitted inputs use midpoint quantiles."""
        return self._measure(self.left), self._measure(self.right)

    @cached_property
    def edges(self) -> Array:
        """Interior bin boundaries. Both unbounded tails always contribute."""
        if self.cuts is not None:
            return self.cuts
        (x, _), (y, _) = self.measures
        low, high = min(x[0], y[0]), max(x[-1], y[-1])
        if low == high:
            return frozen([low])
        return frozen(np.unique(np.linspace(low, high, self.bins + 1)[1:-1]))

    @cached_property
    def masses(self) -> tuple[Array, Array]:
        def binned(cell):
            return frozen(_intervals(cell, self.edges, self.source, "upper"))

        return binned(self.left), binned(self.right)

    @cached_property
    def cdfs(self):
        """Two right-continuous CDFs and masses on the union of supports."""
        (x, a), (y, b) = self.measures
        grid = np.union1d(x, y)
        p, q = np.zeros_like(grid), np.zeros_like(grid)
        p[np.searchsorted(grid, x)], q[np.searchsorted(grid, y)] = a, b
        return tuple(frozen(v) for v in (grid, p, q, np.cumsum(p), np.cumsum(q)))

    @cached_property
    def auc(self) -> float:
        _, p, q, f, _ = self.cdfs
        value = float(np.clip((f - 0.5 * p) @ q, 0, 1))
        return 0.5 if abs(value - 0.5) < 1e-15 else value


@dataclass(frozen=True)
class Metric:
    name: str
    function: Callable[[Contrast], float]
    direction: Direction = "max"

    def __post_init__(self):
        labels([self.name], "metric name")
        if not callable(self.function):
            raise TypeError("Metric requires a callable")
        if self.direction not in ("min", "max"):
            raise ValueError("direction must be min or max")


def _js(p, q):
    m = (p + q) / 2
    value = (special.rel_entr(p, m) + special.rel_entr(q, m)).sum() / (2 * np.log(2))
    return np.clip(value, 0, 1)


def _gap(c):
    (x, a), (y, b) = c.measures
    m, n = x @ a, y @ b
    sd = np.sqrt((a @ ((x - m) ** 2) + b @ ((y - n) ** 2)) / 2)
    if sd == 0:
        raise ValueError("Zero within-state variance")
    return abs(m - n) / sd


def _transport(fn):
    def metric(c):
        (x, a), (y, b) = c.measures
        return fn(x, y, a, b)

    return metric


def _binned(name, fn, direction="max"):
    return Metric(name, lambda c: fn(*c.masses), direction)


def _cvm(c):
    _, p, q, f, g = c.cdfs
    return ((p + q) / 2) @ ((f - g) ** 2)


def _bhattacharyya(p, q):
    coefficient = np.minimum(1.0, np.sqrt(p * q).sum())
    return -np.log(coefficient) if coefficient > 0 else np.inf


DEFAULT_METRICS = ("overlap", "js", "ks", "auc_separation")
METRICS = MappingProxyType(
    {
        m.name: m
        for m in (
            _binned("overlap", lambda p, q: np.minimum(p, q).sum(), "min"),
            _binned("js", _js),
            _binned("hellinger", lambda p, q: np.linalg.norm(np.sqrt(p) - np.sqrt(q)) / np.sqrt(2)),
            _binned("total_variation", lambda p, q: np.abs(p - q).sum() / 2),
            _binned("bhattacharyya", _bhattacharyya),
            _binned("kl", lambda p, q: special.rel_entr(p, q).sum()),
            _binned("reverse_kl", lambda p, q: special.rel_entr(q, p).sum()),
            _binned(
                "triangular",
                lambda p, q: np.divide(
                    (p - q) ** 2, p + q, where=(p + q) > 0, out=np.zeros_like(p)
                ).sum(),
            ),
            _binned(
                "cosine", lambda p, q: (p @ q) / (np.linalg.norm(p) * np.linalg.norm(q)), "min"
            ),
            Metric("ks", lambda c: np.max(np.abs(c.cdfs[3] - c.cdfs[4]))),
            Metric("cvm", _cvm),
            Metric("auc", lambda c: c.auc),
            Metric("auc_separation", lambda c: abs(2 * c.auc - 1)),
            Metric("wasserstein", _transport(stats.wasserstein_distance)),
            Metric("energy", _transport(stats.energy_distance)),
            Metric("standardized_gap", _gap),
        )
    }
)
