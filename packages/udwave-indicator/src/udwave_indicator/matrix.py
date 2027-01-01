"""Lazy, directed matrices of pairwise differences."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .data import Array, DIInput, Prepared, Rejection, freeze, index, label, real, validate
from .distributions import (
    DEFAULT_CANDIDATES,
    Empirical,
    FitResult,
    Fitter,
    fit_distribution,
    normalize,
)
from .indicators import Indicator

Items = tuple[DIInput, ...]
Indices = tuple[tuple[int, int], ...]
Pairing = Callable[[Items, Items], Iterable[tuple[int, int]]]
Metric = Callable[[DIInput, DIInput], float]
Weight = Callable[[DIInput, DIInput], float]


@dataclass(frozen=True)
class Batch:
    """A vectorized callback may emit multiple scalar samples for each allowed pair."""

    samples: ArrayLike
    indices: Sequence[tuple[int, int]]
    weights: ArrayLike | None = None


@dataclass(frozen=True)
class Pair:
    reference: DIInput
    test: DIInput


@dataclass(frozen=True, eq=False)
class Cell:
    indicator: str
    reference_id: str
    test_id: str
    samples: Array
    sample_weight: Array
    pairs: tuple[Pair, ...]
    empirical: Empirical
    fit: FitResult
    rejected: tuple[Rejection, ...]

    @property
    def fitted(self):
        return self.fit.model

    def evidence(self) -> dict[str, Any]:
        """Plain keyword arguments for the decision API, with no shared class dependency."""
        return {
            "samples": self.samples,
            "sample_weight": self.sample_weight,
            "fitted": self.fitted,
            "metadata": {
                "indicator": self.indicator,
                "reference": self.reference_id,
                "test": self.test_id,
                "pairs": [(p.reference.key, p.test.key) for p in self.pairs],
                "fit": self.fit.family,
                "rejected": [tuple(r) for r in self.rejected],
            },
        }


def _indices(left, right, pairing, self_pairs):
    if callable(pairing):
        proposed = pairing(left, right)
    elif pairing == "cartesian":
        proposed = product(range(len(left)), range(len(right)))
    elif pairing == "matched":
        proposed = (
            (i, j)
            for i, a in enumerate(left)
            for j, b in enumerate(right)
            if a.test_id == b.test_id
        )
    else:
        raise ValueError("Unknown pairing")
    order = {s: i for i, s in enumerate(dict.fromkeys(a.test_id for a in left))}
    diagonal = left[0].sample_id == right[0].sample_id
    seen = set()
    for i, j in proposed:
        i, j = index(i), index(j)
        if i >= len(left) or j >= len(right):
            raise ValueError("Pair index outside input block")
        if (i, j) in seen:
            raise ValueError("Repeated index pair. Use weights or Batch for multiple outputs")
        seen.add((i, j))
        if diagonal:
            a, b = left[i].test_id, right[j].test_id
            if self_pairs == "exclude" and a == b:
                continue
            if self_pairs == "unique" and order[a] >= order[b]:
                continue
        yield i, j


def _weights(pairs, weights, extra):
    if weights == "measurement":
        counts = Counter((p.reference.test_id, p.test.test_id) for p in pairs)
        raw = [1 / counts[p.reference.test_id, p.test.test_id] for p in pairs]
    elif weights == "uniform":
        raw = np.ones(len(pairs))
    else:
        raw = [real(weights(p.reference, p.test), "pair weight") for p in pairs]
    raw = normalize(raw, len(pairs))
    if extra is not None:
        raw = normalize(raw * normalize(extra, len(pairs)), len(pairs))
    return raw


def _describe(fn):
    return fn if isinstance(fn, str) else getattr(fn, "__qualname__", type(fn).__name__)


class DIMatrix:
    """Compute exactly the requested cells and cache input features across pairs."""

    def __init__(
        self,
        inputs: Iterable[DIInput],
        indicator: str | Indicator | Metric | None = None,
        *,
        name: str | None = None,
        batch: Callable[[Items, Items, Indices], Batch] | None = None,
        symmetric: bool = False,
        pairing: str | Pairing = "cartesian",
        self_pairs: str = "all",
        weights: str | Weight = "measurement",
        fit: str | Fitter = "empirical",
        candidates: Sequence[str] = DEFAULT_CANDIDATES,
        bins: int = 16,
    ):
        items = validate(inputs)
        self.rejected = inputs.rejected if isinstance(inputs, Prepared) else ()
        groups = defaultdict(list)
        for item in items:
            groups[item.sample_id].append(item)
        self._groups = {k: tuple(g) for k, g in groups.items()}
        self.ids = tuple(self._groups)
        self._features = {}
        self._cells = {}
        if isinstance(indicator, str):
            indicator = Indicator(indicator)
        if (indicator is None) == (batch is None) or not callable(
            indicator if batch is None else batch
        ):
            raise TypeError("Provide one built-in name, Indicator, pair callback or batch callback")
        if self_pairs not in ("all", "exclude", "unique"):
            raise ValueError("Unknown self-pair policy")
        if not callable(weights) and weights not in ("measurement", "uniform"):
            raise ValueError("Unknown weighting")
        if not callable(pairing) and pairing not in ("cartesian", "matched"):
            raise ValueError("Unknown pairing")
        if isinstance(indicator, Indicator):
            symmetric = indicator.symmetric
            name = indicator.name
        if self_pairs == "unique" and not symmetric:
            raise ValueError("Unique self pairs require a symmetric indicator")
        self.name = label(name, "name")
        self.indicator = indicator
        self.batch = batch
        self.pairing = pairing
        self.self_pairs = self_pairs
        self.weights = weights
        self.fit = fit
        self.candidates = tuple(candidates)
        self.bins = bins

    @property
    def shape(self):
        return (len(self.ids), len(self.ids))

    def _feature(self, x):
        if x.key not in self._features:
            self._features[x.key] = self.indicator.feature(x)
        return self._features[x.key]

    def _evaluate(self, a, b):
        if isinstance(self.indicator, Indicator):
            return self.indicator.difference(self._feature(a), self._feature(b))
        return real(self.indicator(a, b), "custom DI result")

    def _cell(self, ref, test):
        left, right = self._groups[ref], self._groups[test]
        pairs = tuple(_indices(left, right, self.pairing, self.self_pairs))
        if not pairs:
            raise ValueError(f"No eligible pairs for {(ref, test)}")
        extra = None
        if self.batch is not None:
            result = self.batch(left, right, pairs)
            if not isinstance(result, Batch):
                raise TypeError("The vectorized callback must return Batch")
            allowed = set(pairs)
            pairs = tuple((index(i), index(j)) for i, j in result.indices)
            if not set(pairs) <= allowed:
                raise ValueError("Batch returned an ineligible pair")
            samples = freeze(result.samples, "batch samples")
            if samples.shape != (len(pairs),):
                raise ValueError("Batch requires one index pair per scalar sample")
            extra = result.weights
        else:
            samples = freeze([self._evaluate(left[i], right[j]) for i, j in pairs])
        mapping = tuple(Pair(left[i], right[j]) for i, j in pairs)
        w = _weights(mapping, self.weights, extra)
        fitted = fit_distribution(
            samples, self.fit, sample_weight=w, candidates=self.candidates, bins=self.bins
        )
        rejected = tuple(r for r in self.rejected if r.sample_id in (ref, test))
        return Cell(
            self.name, ref, test, samples, w, mapping, Empirical(samples, w), fitted, rejected
        )

    def __getitem__(self, key: tuple[str, str]) -> Cell:
        if not isinstance(key, tuple) or len(key) != 2:
            raise KeyError("Use matrix[reference_id, test_id]")
        if key not in self._cells:
            self._cells[key] = self._cell(*key)
        return self._cells[key]

    def compute(self, keys: Iterable[tuple[str, str]] | None = None) -> dict[tuple[str, str], Cell]:
        """Return a dictionary of the requested cells or the full ordered square."""
        return {k: self[k] for k in (product(self.ids, repeat=2) if keys is None else keys)}

    def clear(self):
        """Release cached cells and per-input features while retaining the input data."""
        self._cells.clear()
        self._features.clear()

    def to_csv(self, path: str | Path, *, keys: Iterable[tuple[str, str]] | None = None):
        """Write all raw samples with row provenance and fit diagnostics to a long table."""
        cells = self.compute(keys)
        with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                (
                    "indicator",
                    "reference_id",
                    "test_id",
                    "reference_test",
                    "test_measurement",
                    "reference_item",
                    "test_item",
                    "value",
                    "weight",
                    "fit",
                    "js_bits",
                    "skipped",
                    "protocol",
                    "unit",
                    "dt_s",
                    "processing",
                    "groups",
                    "reference_sources",
                    "test_sources",
                    "pairing",
                    "self_pairs",
                    "weighting",
                    "parameters",
                    "bins",
                    "domain",
                    "callback",
                )
            )
            config = asdict(self.indicator) if isinstance(self.indicator, Indicator) else {}
            for cell in cells.values():
                for pair, value, w in zip(cell.pairs, cell.samples, cell.sample_weight):
                    a, b = pair.reference, pair.test
                    writer.writerow(
                        (
                            self.name,
                            a.sample_id,
                            b.sample_id,
                            a.test_id,
                            b.test_id,
                            a.item_id,
                            b.item_id,
                            value,
                            w,
                            cell.fit.family,
                            json.dumps(cell.fit.divergence),
                            json.dumps(cell.fit.skipped),
                            a.protocol,
                            a.unit,
                            a.dt_s,
                            a.processing,
                            json.dumps(a.groups),
                            json.dumps(a.sources),
                            json.dumps(b.sources),
                            _describe(self.pairing),
                            self.self_pairs,
                            _describe(self.weights),
                            json.dumps(config),
                            cell.fit.bins,
                            a.domain,
                            ""
                            if isinstance(self.indicator, Indicator)
                            else _describe(
                                self.batch if self.batch is not None else self.indicator
                            ),
                        )
                    )


def compare(
    inputs: Iterable[DIInput], indicator: str | Indicator | Metric | None = None, **kwargs
) -> DIMatrix:
    """Construct a lazy distribution matrix. Index it by (reference ID, test ID)."""
    return DIMatrix(inputs, indicator, **kwargs)
