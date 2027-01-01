"""Rank indicator separation independently of any operational loss matrix."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import rankdata

from .api import _check_source, _points
from .inputs import Source, StateInput, as_states, frozen, labels, numeric
from .metrics import DEFAULT_METRICS, METRICS, Contrast, Metric

Aggregator = Callable[[Mapping[str, float]], float]


@dataclass(frozen=True)
class RankRow:
    scores: Mapping[str, float]
    ranks: Mapping[str, float]
    aggregate: float | None
    errors: Mapping[str, str]
    cuts: tuple[float, ...] | None


@dataclass(frozen=True)
class Ranking:
    states: tuple[str, str]
    source: Source
    directions: Mapping[str, str]
    method: str
    metric_weights: Mapping[str, float]
    points: int
    rows: Mapping[str, RankRow]
    best: tuple[str, ...]

    def to_csv(self, path: str | Path) -> None:
        """One row per indicator and metric, including failures."""
        with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                (
                    "indicator",
                    "left",
                    "right",
                    "source",
                    "metric",
                    "direction",
                    "score",
                    "rank",
                    "method",
                    "metric_weight",
                    "aggregate",
                    "best",
                    "error",
                    "cuts",
                    "points",
                )
            )
            for name, row in self.rows.items():
                cuts = "" if row.cuts is None else json.dumps(row.cuts)
                for metric, direction in self.directions.items():
                    writer.writerow(
                        (
                            name,
                            *self.states,
                            self.source,
                            metric,
                            direction,
                            row.scores.get(metric),
                            row.ranks.get(metric),
                            self.method,
                            self.metric_weights.get(metric),
                            row.aggregate,
                            name in self.best,
                            row.errors.get(metric),
                            cuts,
                            self.points if self.source == "fitted" else None,
                        )
                    )


def _scalar(value):
    raw = numeric(value, "metric or aggregate", infinity=True)
    if raw.ndim:
        raise ValueError("Expected a scalar")
    return float(raw)


def _aggregation(method, weights, names):
    if method == "weighted":
        if not isinstance(weights, Mapping) or set(weights) != set(names):
            raise ValueError("Supply metric_weights for every selected metric")
        a = numeric([weights[k] for k in names], "metric weights")
        if a.ndim != 1 or (a <= 0).any():
            raise ValueError("Metric weights must be positive scalars")
        a = a / a.max()
        normalized = dict(zip(names, map(float, a / a.sum())))
        return "weighted", normalized, lambda r: sum(normalized[k] * r[k] for k in names)
    if weights is not None:
        raise ValueError("metric_weights requires method='weighted'")
    if callable(method):
        return getattr(method, "__name__", "custom"), {}, method
    functions = {"mean": np.mean, "worst": np.max, "median": np.median}
    if method not in functions:
        raise ValueError("Unknown aggregation method")
    return method, {}, lambda r: functions[method](list(r.values()))


def _resolve(metrics):
    if isinstance(metrics, (set, str, bytes)):
        raise TypeError("metrics must be an ordered sequence of names or Metric objects")
    items = []
    for metric in metrics:
        if isinstance(metric, str):
            if metric not in METRICS:
                raise ValueError(f"Unknown metric {metric!r}")
            metric = METRICS[metric]
        if not isinstance(metric, Metric):
            raise TypeError("Expected metric name or Metric")
        items.append(metric)
    labels([m.name for m in items], "metrics")
    return items


def _positions(values, direction):
    # Collapse roundoff-sized differences against the first value of each tie.
    ordered = values.copy() if direction == "min" else -values
    anchor = None
    for i in np.argsort(ordered):
        if anchor is None or abs(ordered[i] - anchor) > 1e-12 * abs(anchor):
            anchor = ordered[i]
        ordered[i] = anchor
    return rankdata(ordered, method="average")


def rank(
    candidates: Mapping[str, StateInput],
    *,
    states: tuple[str, str],
    metrics: Sequence[str | Metric] = DEFAULT_METRICS,
    source: Source = "empirical",
    bins: int = 16,
    cuts: ArrayLike | None = None,
    points: int = 4096,
    method: str | Aggregator = "mean",
    metric_weights: Mapping[str, float] | None = None,
    strict: bool = False,
) -> Ranking:
    """Rank a named state contrast across indicators. Lower aggregate rank wins.

    Each candidate must have both states and every requested score to enter ranking.
    Domain failures are retained by metric. Set strict=True to raise immediately.
    """
    if not isinstance(candidates, Mapping):
        raise TypeError("Expected a mapping of indicators to state mappings")
    names = labels(tuple(candidates), "indicator names")
    pair = labels(states, "states")
    if len(pair) != 2:
        raise ValueError("Choose exactly two states")
    if source not in ("empirical", "fitted"):
        raise ValueError("Unknown source")
    items = _resolve(metrics)
    directions = {m.name: m.direction for m in items}
    rule, weights, combine = _aggregation(method, metric_weights, tuple(directions))
    points = _points(points)
    if isinstance(bins, bool) or not isinstance(bins, (int, np.integer)) or bins < 2:
        raise ValueError("bins must be an integer >= 2")
    if cuts is not None:
        cuts = frozen(numeric(cuts, "cuts"))
        if cuts.ndim != 1 or not cuts.size or np.any(cuts[1:] <= cuts[:-1]):
            raise ValueError("cuts must be a strictly increasing finite vector")
    scores, errors, ranks, used = {}, {}, {}, {}
    for name in names:
        scores[name], errors[name], ranks[name], used[name] = {}, {}, {}, None
        try:
            cells = candidates[name]
            if not isinstance(cells, Mapping):
                raise TypeError("Expected a mapping of state names to evidence")
            subset = as_states({s: cells[s] for s in pair})
            _check_source(subset, source)
        except (KeyError, TypeError, ValueError) as exc:
            if strict:
                raise
            errors[name] = dict.fromkeys(directions, f"Invalid state evidence: {exc}")
            continue
        contrast = Contrast(name, pair, *subset.values(), source, bins, cuts, points)
        for metric in items:
            try:
                score = _scalar(metric.function(contrast))
                scores[name][metric.name] = score
                if not np.isfinite(score):
                    raise ValueError("Infinite score. Check distribution support")
            except (ValueError, TypeError, ArithmeticError) as exc:
                if strict:
                    raise
                errors[name][metric.name] = str(exc) or type(exc).__name__
        if "edges" in vars(contrast):
            used[name] = tuple(map(float, contrast.edges))

    eligible = [n for n in names if not errors[n]]
    for key, direction in directions.items():
        values = np.asarray([scores[n][key] for n in eligible])
        positions = _positions(values, direction)
        for n, pos in zip(eligible, positions):
            ranks[n][key] = float(pos)
    aggregate = {n: _scalar(combine(MappingProxyType(ranks[n]))) for n in eligible}
    if not all(np.isfinite(list(aggregate.values()))):
        raise ValueError("Nonfinite aggregate")
    minimum = min(aggregate.values(), default=None)
    rows = {
        n: RankRow(
            MappingProxyType(scores[n]),
            MappingProxyType(ranks[n]),
            aggregate.get(n),
            MappingProxyType(errors[n]),
            used[n],
        )
        for n in names
    }
    best = tuple(n for n in eligible if np.isclose(aggregate[n], minimum, rtol=1e-12, atol=0))
    return Ranking(
        pair,
        source,
        MappingProxyType(directions),
        rule,
        MappingProxyType(weights),
        points,
        MappingProxyType(rows),
        best,
    )
