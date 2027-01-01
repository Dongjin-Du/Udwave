"""Policies return action indices. Only the scorer knows which state generated x."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .inputs import Array, Context, CustomRule, Evidence, Source, frozen, numeric

Boundary = Literal["upper", "lower"]
Predictor = Callable[[Array], NDArray[np.intp]]


def _call(model: Any, method: str, x: Array, *, allow_inf: bool = False) -> Array:
    fn = getattr(model, method, None)
    if not callable(fn):
        raise TypeError(f"Fitted model requires a vectorized {method}(x)")
    out = numeric(fn(x), method, infinity=allow_inf)
    if out.shape != x.shape:
        raise ValueError(f"{method}(x) must return shape {x.shape}, got {out.shape}")
    return out


def _atoms(cell: Evidence) -> tuple[Array, Array]:
    """Merge duplicate observations and remove zero-mass atoms."""
    x, w = cell.samples, cell.sample_weight
    if x is None or w is None:
        raise ValueError("Missing empirical samples")
    v, inv = np.unique(x, return_inverse=True)
    mass = np.bincount(inv, weights=w)
    return v[mass > 0], mass[mass > 0]


def _intervals(cell: Evidence, cuts: Array, source: Source, boundary: Boundary) -> Array:
    """Probability below each cut, differenced to include both unbounded tails."""
    if source == "empirical":
        x, w = _atoms(cell)
        side = "right" if boundary == "upper" else "left"
        counts = np.bincount(
            np.searchsorted(cuts, x, side=side), weights=w, minlength=len(cuts) + 1
        )
        return counts / counts.sum()
    model = cell.fitted
    finite = np.isfinite(cuts)
    t = cuts[finite]
    cum = np.where(cuts > 0, 1.0, 0.0)
    survival = None
    if t.size:
        if boundary == "upper" and callable(getattr(model, "cdf_left", None)):
            cum[finite] = _call(model, "cdf_left", t)
        else:
            if boundary == "upper" and not any(
                callable(getattr(model, k, None)) for k in ("pdf", "logpdf")
            ):
                t = np.nextafter(t, -np.inf)
            cum[finite] = _call(model, "cdf", t)
            if callable(getattr(model, "sf", None)):
                survival = 1 - cum
                survival[finite] = _call(model, "sf", t)
                if not np.allclose(survival + cum, 1.0, atol=1e-10, rtol=0):
                    raise ValueError("Inconsistent CDF and survival probabilities")
    masses = np.diff(np.r_[0.0, cum, 1.0])
    if survival is not None:
        # Avoid cancellation when two CDF values are both very close to one.
        high = np.r_[0.0, cum] >= 0.5
        masses[high] = -np.diff(np.r_[1.0, survival, 0.0])[high]
    if np.min(masses) < -1.0e-12:
        raise ValueError("Invalid CDF: expected nondecreasing values in [0,1]")
    masses = np.maximum(masses, 0.0)
    return masses / masses.sum()


def interval_matrix(states, cuts: Array, source: Source, boundary: Boundary) -> Array:
    return np.stack([_intervals(cell, cuts, source, boundary) for cell in states.values()])


def _optimal_cuts(grid: Array, losses: Array) -> Array:
    """Minimize total bin loss over every nondecreasing assignment of actions.

    D[k,j] is the best cost ending at bin k with action j. Each row
    adds the next bin to the prefix minima over actions of the previous row.
    This avoids subtracting two large, nearly equal cumulative costs.
    """
    n, m = losses.shape
    if m == 2:
        # Independent tail sums preserve rare events with disproportionately high cost.
        left = np.r_[0.0, losses[:, 0].cumsum()]
        right = np.r_[losses[::-1, 1].cumsum()[::-1], 0.0]
        cost = left + right
        idx = n - int(np.argmin(cost[::-1]))
        return np.r_[-np.inf, grid, np.inf][[idx]]
    if m == 1:
        return np.empty(0)
    best = losses[0]
    previous = np.empty((n - 1, m), dtype=np.intp)
    actions = np.arange(m)
    for k in range(1, n):
        minima = np.minimum.accumulate(best)
        # Strict improvements only. Earlier actions win exact ties.
        changed = np.r_[True, minima[1:] < minima[:-1]]
        previous[k - 1] = np.maximum.accumulate(np.where(changed, actions, 0))
        best = minima + losses[k]
    positions = np.full(m - 1, n, dtype=np.intp)
    current = int(np.argmin(best))
    for k in range(n - 1, 0, -1):
        before = previous[k - 1, current]
        positions[before:current] = k
        current = before
    positions[:current] = 0
    return np.r_[-np.inf, grid, np.inf][positions]


def threshold(
    ctx: Context, grid: ArrayLike | None, fixed: ArrayLike | None, boundary: Boundary
) -> tuple[Predictor, Array]:
    if fixed is not None:
        cuts = numeric(fixed, "thresholds", infinity=True)
        if cuts.shape != (len(ctx.actions) - 1,) or np.any(cuts[1:] < cuts[:-1]):
            raise ValueError("thresholds must have len(actions)-1 nondecreasing entries")
    else:
        if grid is None:
            if ctx.source == "fitted":
                raise ValueError(
                    "Fitted threshold optimization needs a finite grid or fixed thresholds"
                )
            atoms = np.unique(np.concatenate([_atoms(c)[0] for c in ctx.states.values()]))
            g = atoms[1:] if boundary == "upper" else atoms[:-1]
        else:
            g = numeric(grid, "grid")
            if g.ndim != 1 or not g.size or np.any(g[1:] <= g[:-1]):
                raise ValueError("grid must be nonempty, 1-D and strictly increasing")
        p = interval_matrix(ctx.states, g, ctx.source, boundary)
        cuts = _optimal_cuts(g, p.T @ (ctx.weights / ctx.weights.max()))
    cuts = frozen(cuts)
    side = "right" if boundary == "upper" else "left"
    return lambda x: np.searchsorted(cuts, x, side=side), cuts


def _empirical_bayes(ctx: Context) -> Predictor:
    obs = [_atoms(c) for c in ctx.states.values()]
    support = np.unique(np.concatenate([v for v, _ in obs]))
    losses = np.zeros((support.size, len(ctx.actions)))
    for (v, mass), row in zip(obs, ctx.weights):
        losses[np.searchsorted(support, v)] += mass[:, None] * (row / ctx.weights.max())
    decisions = losses.argmin(axis=1)

    def predict(x: Array) -> NDArray[np.intp]:
        idx = np.searchsorted(support, x)
        if np.any(idx == len(support)) or np.any(support[idx] != x):
            raise ValueError("DI outside empirical support. Use a fitted model or a threshold rule")
        return decisions[idx]

    return predict


def _kind(model: Any) -> str:
    for kind in ("logpdf", "pdf", "logpmf", "pmf"):
        if callable(getattr(model, kind, None)):
            return kind
    raise TypeError(
        "Fitted Bayes needs logpdf/pdf for continuous models or logpmf/pmf for discrete models"
    )


def bayesian(ctx: Context) -> Predictor:
    """Minimize sum_i W[i,j] f_i(x) at every x with common observation measure."""
    if ctx.source == "empirical":
        return _empirical_bayes(ctx)
    models = [cell.fitted for cell in ctx.states.values()]
    methods = [_kind(m) for m in models]
    if len({k.endswith("pdf") for k in methods}) > 1:
        raise TypeError("Bayesian prediction cannot mix mass functions and densities")
    with np.errstate(divide="ignore"):
        log_weights = np.log(ctx.weights)

    def predict(x: Array) -> NDArray[np.intp]:
        scores = np.full((len(x), len(ctx.actions)), -np.inf)
        supported = np.zeros(x.shape, dtype=bool)
        for model, method, row in zip(models, methods, log_weights):
            values = _call(model, method, x, allow_inf=True)
            if not method.startswith("log"):
                if np.any(values < 0):
                    raise ValueError("Negative density or mass")
                with np.errstate(divide="ignore"):
                    values = np.log(values)
            if np.any(np.isposinf(values)):
                raise ValueError("Infinite likelihood at observation")
            supported |= np.isfinite(values)
            np.logaddexp(scores, values[:, None] + row, out=scores)
        if not supported.all():
            raise ValueError("All state likelihoods vanish at a DI value")
        return scores.argmin(axis=1)

    return predict


def custom_policy(ctx: Context, custom: CustomRule) -> Predictor:
    columns = {a: j for j, a in enumerate(ctx.actions)}

    def one(value: float) -> int:
        label = custom(float(value), ctx)
        if not isinstance(label, str) or label not in columns:
            raise ValueError(f"{ctx.name}: custom must return one of {ctx.actions}, got {label!r}")
        return columns[label]

    def predict(x: Array) -> NDArray[np.intp]:
        return np.fromiter((one(value) for value in x), dtype=np.intp, count=len(x))

    return predict


def score_policy(
    cell: Evidence, source: Source, predict: Predictor, n_actions: int, points: int
) -> Array:
    """Integrate each state independently, before applying any loss or prior."""
    if source == "empirical":
        x, mass = _atoms(cell)
    else:
        u = (np.arange(points) + 0.5) / points
        x = _call(cell.fitted, "ppf", u)
        if np.any(x[1:] < x[:-1]):
            raise ValueError("ppf must be nondecreasing")
        mass = None
    counts = np.bincount(predict(x), weights=mass, minlength=n_actions)
    return counts / counts.sum()
