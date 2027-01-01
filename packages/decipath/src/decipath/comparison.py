"""Train policies under the same objective for different scalar indicators."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .api import DecisionResult, Study, export_csv
from .inputs import CustomRule, DecisionWeights, Rule, Source, StateInput, labels
from .policies import Boundary


@dataclass(frozen=True)
class RiskComparison:
    results: Mapping[str, DecisionResult]
    best: tuple[str, ...]

    def to_csv(self, path: str | Path) -> None:
        export_csv(self.results.values(), path)


def compare_risk(
    candidates: Mapping[str, StateInput],
    *,
    name: str,
    states: Sequence[str],
    actions: Sequence[str],
    weights: DecisionWeights | ArrayLike,
    rule: Rule = "threshold",
    source: Source = "empirical",
    grids: Mapping[str, ArrayLike] | None = None,
    boundary: Boundary = "upper",
    points: int = 4096,
    custom: CustomRule | None = None,
    validation: Mapping[str, StateInput] | None = None,
    evaluation_source: Source = "empirical",
) -> RiskComparison:
    """Compare the same decision on a common state order. Optionally score locked rules."""
    if not isinstance(candidates, Mapping):
        raise TypeError("Expected a mapping of indicators to state mappings")
    names = labels(tuple(candidates), "indicator names")
    order = labels(states, "states")
    columns = labels(actions, "actions")
    if source not in ("empirical", "fitted") or evaluation_source not in ("empirical", "fitted"):
        raise ValueError("Choose a single source per risk comparison")
    if validation is None and evaluation_source != "empirical":
        raise ValueError("evaluation_source applies only to validation")
    for arg, key in [(grids, "grids"), (validation, "validation")]:
        if arg is not None and (not isinstance(arg, Mapping) or set(arg) != set(names)):
            raise ValueError(f"{key} must cover exactly the candidate names")

    def ordered(mapping, indicator):
        if not isinstance(mapping, Mapping) or not set(order).issubset(mapping):
            raise ValueError(f"Missing decision states in {indicator!r}")
        return {s: mapping[s] for s in order}

    results = {}
    for indicator, data in candidates.items():
        study = Study(indicator)
        study.add_decision(
            name,
            states=ordered(data, indicator),
            actions=columns,
            weights=weights,
            rule=rule,
            source=source,
            grid=None if grids is None else grids[indicator],
            boundary=boundary,
            points=points,
            custom=custom,
        )
        locked = study.solve(name)[source]
        if validation is not None:
            locked = locked.evaluate(
                ordered(validation[indicator], indicator), source=evaluation_source
            )
        results[indicator] = locked
    best = min(r.risk for r in results.values())
    # The reported losses remain unrounded. Only roundoff-scale relative differences tie.
    return RiskComparison(
        MappingProxyType(results),
        tuple(n for n, r in results.items() if np.isclose(r.risk, best, atol=0, rtol=1e-12)),
    )
