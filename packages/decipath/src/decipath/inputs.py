"""Validated inputs shared by all decision policies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Source = Literal["empirical", "fitted"]
Rule = Literal["threshold", "bayesian", "custom"]
Array = NDArray[np.float64]


def numeric(values: ArrayLike, name: str, *, infinity: bool = False) -> Array:
    a = np.asarray(values)
    if a.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    x = a.astype(float, copy=False)
    if np.isnan(x).any() or (not infinity and np.isinf(x).any()):
        raise ValueError(f"Invalid number in {name}")
    return x


def frozen(x: ArrayLike) -> Array:
    """A copy with an immutable backing buffer."""
    a = np.asarray(x, dtype=float)
    return np.frombuffer(a.tobytes(), dtype=float).reshape(a.shape)


def labels(items: Sequence[str], name: str) -> tuple[str, ...]:
    if isinstance(items, (bytes, str, set, frozenset)):
        raise TypeError(f"{name} must be an ordered sequence")
    names = tuple(items)
    if not names or any(not isinstance(s, str) or not s.strip() for s in names):
        raise ValueError(f"{name} must be nonempty strings")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {name}")
    return names


@dataclass(frozen=True, init=False, eq=False)
class Evidence:
    """One DI cell. Flatten samples and normalize sampling mass within this state."""

    samples: Array | None
    sample_weight: Array | None
    fitted: Any
    metadata: Mapping[str, Any]

    def __init__(
        self,
        samples: ArrayLike | None = None,
        *,
        sample_weight: ArrayLike | None = None,
        fitted: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ):
        if samples is None:
            if sample_weight is not None or fitted is None:
                raise ValueError("Provide samples with any sample_weight, or provide fitted")
            x = w = None
        else:
            x = numeric(samples, "samples")
            if x.ndim == 0 or x.size == 0:
                raise ValueError("samples must be a nonempty array")
            w = (
                np.ones_like(x)
                if sample_weight is None
                else numeric(sample_weight, "sample_weight")
            )
            if w.shape != x.shape or np.any(w < 0) or w.max() == 0:
                raise ValueError(
                    "sample_weight must match samples, be nonnegative and have positive mass"
                )
            w = w / w.max()
            x, w = frozen(x.ravel()), frozen((w / w.sum()).ravel())
        object.__setattr__(self, "samples", x)
        object.__setattr__(self, "sample_weight", w)
        object.__setattr__(self, "fitted", fitted)
        object.__setattr__(self, "metadata", MappingProxyType(dict(metadata or {})))


@dataclass(frozen=True, init=False, eq=False)
class DecisionWeights:
    """Effective state-by-action loss W. It already includes any state priors."""

    matrix: Array

    def __init__(self, matrix: ArrayLike):
        w = numeric(matrix, "weights")
        if w.ndim != 2 or not w.size or np.any(w < 0) or not w.any():
            raise ValueError("weights must be a nonnegative 2-D matrix with a positive entry")
        object.__setattr__(self, "matrix", frozen(w))

    @classmethod
    def from_weights(cls, *, false_positive: float, false_negative: float) -> DecisionWeights:
        """Binary order: healthy, damaged by negative, positive."""
        return cls([[0, false_positive], [false_negative, 0]])

    @classmethod
    def from_costs(cls, costs: ArrayLike, priors: ArrayLike) -> DecisionWeights:
        """Combine costs C and priors once: W[i,j] = priors[i] * C[i,j]."""
        c, p = numeric(costs, "costs"), numeric(priors, "priors")
        if c.ndim != 2 or (c < 0).any():
            raise ValueError("costs must be a nonnegative 2-D matrix")
        if p.shape != (len(c),) or (p < 0).any() or not np.isclose(p.sum(), 1, rtol=0, atol=1e-10):
            raise ValueError(
                "priors must contain one nonnegative probability per state and sum to 1"
            )
        return cls(p[:, None] * c)


StateInput = Mapping[str, Evidence | ArrayLike]


def as_states(states: StateInput) -> Mapping[str, Evidence]:
    if not isinstance(states, Mapping):
        raise TypeError("states must map ordered state names to Evidence or arrays")
    names = labels(tuple(states), "states")
    return MappingProxyType(
        {s: states[s] if isinstance(states[s], Evidence) else Evidence(states[s]) for s in names}
    )


@dataclass(frozen=True, eq=False)
class Context:
    """Read-only training inputs. A policy is never given the current true state."""

    name: str
    di_name: str
    states: Mapping[str, Evidence]
    actions: tuple[str, ...]
    weights: Array
    source: Source


CustomRule = Callable[[float, Context], str]
