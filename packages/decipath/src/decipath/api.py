"""Public orchestration, scoring and portable tabular output."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from .inputs import (
    Array,
    Context,
    CustomRule,
    DecisionWeights,
    Evidence,
    Rule,
    Source,
    StateInput,
    as_states,
    frozen,
    labels,
    numeric,
)
from .policies import (
    Boundary,
    Predictor,
    bayesian,
    custom_policy,
    interval_matrix,
    score_policy,
    threshold,
)


def _check_source(states: Mapping[str, Evidence], source: Source) -> None:
    if source not in ("empirical", "fitted"):
        raise ValueError("Expected source='empirical' or 'fitted'")
    for label, cell in states.items():
        if (cell.samples if source == "empirical" else cell.fitted) is None:
            raise ValueError(f"State {label!r} has no {source} evidence")


def _points(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("points must be a positive integer")
    return int(n)


@dataclass(frozen=True, eq=False)
class DecisionResult:
    """One locked policy scored on one set of distributions."""

    name: str
    di_name: str
    states: tuple[str, ...]
    actions: tuple[str, ...]
    rule: Rule
    source: Source
    evaluation_source: Source
    re_evaluated: bool
    method: str
    points: int | None
    boundary: Boundary | None
    thresholds: tuple[float, ...] | None
    weights: Array
    probabilities: Array
    contributions: Array
    risk: float
    _predict: Predictor = field(repr=False)
    _context: Context = field(repr=False)
    _budget: int = field(repr=False)

    def predict(self, x: float) -> str:
        """Choose a named action for one finite scalar DI."""
        a = numeric(x, "x")
        if a.ndim != 0:
            raise ValueError("predict expects a scalar. For a vector use predict_many")
        return self.actions[int(self._predict(a.reshape(1))[0])]

    def predict_many(self, x: ArrayLike) -> list[str]:
        """Choose one named action per observation, preserving order."""
        v = numeric(x, "x")
        if v.ndim != 1:
            raise ValueError("predict_many expects a 1-D vector")
        return [self.actions[j] for j in self._predict(v)]

    def evaluate(
        self, states: StateInput, *, source: Source = "empirical", points: int | None = None
    ) -> DecisionResult:
        """Re-score this policy on new evidence by state name without re-optimizing."""
        other = as_states(states)
        if set(other) != set(self.states):
            raise ValueError(f"Evaluation state names must match {self.states}")
        ordered = {s: other[s] for s in self.states}
        return _score(
            self._context,
            self.rule,
            self._predict,
            self.thresholds,
            self.boundary,
            ordered,
            source,
            self._budget if points is None else _points(points),
            True,
        )

    def to_csv(self, path: str | PathLike[str]) -> None:
        """Export one row per true-state/action pair."""
        export_csv([self], path)


def _score(
    ctx: Context,
    rule: Rule,
    predict: Predictor,
    cuts: tuple[float, ...] | None,
    boundary: Boundary | None,
    states: Mapping[str, Evidence],
    source: Source,
    budget: int,
    new_data: bool = False,
) -> DecisionResult:
    _check_source(states, source)
    method = "empirical"
    if cuts is not None and boundary is not None:
        p = interval_matrix(states, np.asarray(cuts), source, boundary)
        if source == "fitted":
            method = "cdf"
    else:
        p = np.stack(
            [score_policy(c, source, predict, len(ctx.actions), budget) for c in states.values()]
        )
        if source == "fitted":
            method = "midpoint"
    contributions = p * ctx.weights
    with np.errstate(over="raise"):
        risk = float(contributions.sum())
    return DecisionResult(
        ctx.name,
        ctx.di_name,
        tuple(ctx.states),
        ctx.actions,
        rule,
        ctx.source,
        source,
        new_data,
        method,
        budget if method == "midpoint" else None,
        boundary,
        cuts,
        ctx.weights,
        frozen(p),
        frozen(contributions),
        risk,
        predict,
        ctx,
        budget,
    )


@dataclass(frozen=True)
class _Problem:
    contexts: tuple[Context, ...]
    rule: Rule
    grid: Array | None
    thresholds: Array | None
    boundary: Boundary
    custom: CustomRule | None
    points: int

    def solve(self, ctx: Context) -> DecisionResult:
        cuts = boundary = None
        if self.rule == "threshold":
            predict, t = threshold(ctx, self.grid, self.thresholds, self.boundary)
            cuts = tuple(float(v) for v in t)
            boundary = self.boundary
        elif self.rule == "bayesian":
            predict = bayesian(ctx)
        else:
            assert self.custom is not None
            predict = custom_policy(ctx, self.custom)
        return _score(ctx, self.rule, predict, cuts, boundary, ctx.states, ctx.source, self.points)


class Study:
    """A collection of independent decisions for the same scalar DI."""

    def __init__(self, di_name: str = "DI"):
        self.di_name = labels((di_name,), "di_name")[0]
        self._problems: dict[str, _Problem] = {}

    def add_decision(
        self,
        name: str,
        *,
        states: StateInput,
        actions: tuple[str, ...] | list[str],
        weights: DecisionWeights | ArrayLike,
        rule: Rule = "threshold",
        source: Literal["empirical", "fitted", "both"] = "empirical",
        grid: ArrayLike | None = None,
        thresholds: ArrayLike | None = None,
        boundary: Boundary = "upper",
        custom: CustomRule | None = None,
        points: int = 4096,
    ) -> Study:
        """Register without solving. The order of states and actions defines W."""
        labels((name,), "name")
        if name in self._problems:
            raise ValueError(f"Decision {name!r} already exists")
        if rule not in ("threshold", "bayesian", "custom"):
            raise ValueError("Unknown rule")
        if source not in ("empirical", "fitted", "both"):
            raise ValueError("Unknown source")
        if boundary not in ("upper", "lower"):
            raise ValueError("boundary must be 'upper' or 'lower'")
        if rule != "threshold" and (
            grid is not None or thresholds is not None or boundary != "upper"
        ):
            raise ValueError("grid, thresholds and boundary are specific to threshold rules")
        if grid is not None and thresholds is not None:
            raise ValueError("Use either grid or thresholds")
        if rule == "custom" and not callable(custom):
            raise TypeError("A custom rule requires custom(x, ctx) -> action label")
        if rule != "custom" and custom is not None:
            raise ValueError("Supply custom only for rule='custom'")
        cells = as_states(states)
        cols = labels(actions, "actions")
        w = (weights if isinstance(weights, DecisionWeights) else DecisionWeights(weights)).matrix
        if w.shape != (len(cells), len(cols)):
            raise ValueError(f"Expected weights shape {(len(cells), len(cols))}, got {w.shape}")
        sources = ("empirical", "fitted") if source == "both" else (source,)
        for src in sources:
            _check_source(cells, src)
        contexts = tuple(Context(name, self.di_name, cells, cols, w, src) for src in sources)
        self._problems[name] = _Problem(
            contexts,
            rule,
            None if grid is None else frozen(numeric(grid, "grid")),
            None
            if thresholds is None
            else frozen(numeric(thresholds, "thresholds", infinity=True)),
            boundary,
            custom,
            _points(points),
        )
        return self

    def solve(self, name: str) -> dict[str, DecisionResult]:
        """Always keyed by training source, even for a single source."""
        spec = self._problems[name]
        return {ctx.source: spec.solve(ctx) for ctx in spec.contexts}

    def solve_all(self) -> dict[str, dict[str, DecisionResult]]:
        """Return independent results keyed by decision name, then source."""
        return {name: self.solve(name) for name in self._problems}


def export_csv(results: Iterable[DecisionResult], path: str | PathLike[str]) -> None:
    """Write a long table in UTF-8 with a BOM for spreadsheet import."""
    fields = (
        "di_name",
        "decision",
        "rule",
        "source",
        "evaluation_source",
        "re_evaluated",
        "method",
        "points",
        "boundary",
        "thresholds",
        "state_index",
        "state",
        "action_index",
        "action",
        "weight",
        "probability",
        "contribution",
        "risk",
    )
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for r in results:
            cuts = (
                ""
                if r.thresholds is None
                else json.dumps(
                    [x if np.isfinite(x) else str(x) for x in r.thresholds], allow_nan=False
                )
            )
            info = (
                r.di_name,
                r.name,
                r.rule,
                r.source,
                r.evaluation_source,
                r.re_evaluated,
                r.method,
                r.points,
                r.boundary,
                cuts,
            )
            for i, state in enumerate(r.states):
                for j, action in enumerate(r.actions):
                    writer.writerow(
                        (
                            *info,
                            i,
                            state,
                            j,
                            action,
                            r.weights[i, j],
                            r.probabilities[i, j],
                            r.contributions[i, j],
                            r.risk,
                        )
                    )
