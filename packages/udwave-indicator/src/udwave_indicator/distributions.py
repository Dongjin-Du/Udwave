"""Weighted empirical measures and optional scalar distribution models."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize, special, stats

from .data import Array, freeze, index

Fitter = Callable[[Array, Array], Any]
FAMILIES = ("normal", "lognormal", "gamma", "weibull", "kde", "histogram")
DEFAULT_CANDIDATES = ("normal", "lognormal", "gamma", "weibull")


def normalize(weights, n):
    w = np.ones(n) if weights is None else freeze(weights, "sample_weight")
    if w.shape != (n,) or (w < 0).any() or not w.any():
        raise ValueError("Weights must be a nonnegative vector with positive total mass")
    w = w / w.max()
    return freeze(w / w.sum())


def _probability(q):
    q = np.asarray(q, dtype=float)
    if not np.isfinite(q).all() or np.any((q < 0) | (q > 1)):
        raise ValueError("Quantiles require probabilities in [0,1]")
    return q


@dataclass(frozen=True, init=False, eq=False)
class Empirical:
    """A discrete measure. Repeated observations retain their combined mass."""

    support: Array
    mass: Array
    cumulative: Array

    def __init__(self, samples, weights=None):
        a = freeze(samples)
        if a.ndim != 1:
            raise ValueError("Expected one-dimensional samples")
        w = normalize(weights, len(a))
        x, inv = np.unique(a, return_inverse=True)
        mass = np.bincount(inv, weights=w)
        x, mass = x[mass > 0], mass[mass > 0]
        cum = mass.cumsum()
        object.__setattr__(self, "support", freeze(x))
        object.__setattr__(self, "mass", freeze(mass / cum[-1]))
        object.__setattr__(self, "cumulative", freeze(np.r_[0.0, cum / cum[-1]]))

    def cdf(self, x):
        return self.cumulative[np.searchsorted(self.support, x, side="right")]

    def cdf_left(self, x):
        return self.cumulative[np.searchsorted(self.support, x, side="left")]

    def pmf(self, x):
        pos = np.minimum(np.searchsorted(self.support, x), len(self.support) - 1)
        return np.where(self.support[pos] == x, self.mass[pos], 0.0)

    def ppf(self, q):
        return self.support[np.searchsorted(self.cumulative[1:], _probability(q), side="left")]

    def rvs(self, size=None, *, seed=None):
        return np.random.default_rng(seed).choice(self.support, size=size, p=self.mass)


class GaussianKDE:
    """Weighted Gaussian kernels with a common Scott bandwidth and vectorized CDF."""

    def __init__(self, x, w):
        model = stats.gaussian_kde(x, weights=w)
        self.bandwidth = float(np.sqrt(model.covariance[0, 0]))
        self.support, self.weights = freeze(x), freeze(w)

    def _blocks(self, values, fn):
        values = np.asarray(values, dtype=float)
        a = values.ravel()
        block = max(1, 256_000 // len(self.support))
        out = np.empty_like(a)
        for i in range(0, len(a), block):
            z = (a[i : i + block, None] - self.support) / self.bandwidth
            out[i : i + block] = fn(z)
        return out.reshape(values.shape)

    def cdf(self, x):
        return self._blocks(x, lambda z: np.sum(special.ndtr(z) * self.weights, axis=1))

    def sf(self, x):
        return self._blocks(x, lambda z: np.sum(special.ndtr(-z) * self.weights, axis=1))

    def logpdf(self, x):
        c = np.log(self.bandwidth * np.sqrt(2 * np.pi))
        return self._blocks(
            x, lambda z: special.logsumexp(-0.5 * z * z, b=self.weights, axis=1) - c
        )

    def pdf(self, x):
        return np.exp(self.logpdf(x))

    def ppf(self, q):
        q = _probability(q)
        z = special.ndtri(np.where((q == 0) | (q == 1), 0.5, q)) * self.bandwidth
        lo, hi = z + self.support.min(), z + self.support.max()
        for _ in range(52):
            mid = (lo + hi) / 2
            before = self.cdf(mid) < q
            lo, hi = np.where(before, mid, lo), np.where(before, hi, mid)
        return np.where(q == 0, -np.inf, np.where(q == 1, np.inf, (lo + hi) / 2))


def _fit(x, w, kind, n_bins):
    if kind == "normal":
        mean = np.average(x, weights=w)
        return stats.norm(mean, np.sqrt(np.average((x - mean) ** 2, weights=w)))
    if kind == "kde":
        return GaussianKDE(x, w)
    if kind == "histogram":
        return stats.rv_histogram(np.histogram(x, weights=w, bins=n_bins), density=False)
    if np.any(x <= 0):
        raise ValueError(f"{kind} with zero location requires strictly positive observations")
    logs = np.log(x)
    mean_log = np.average(logs, weights=w)
    if kind == "lognormal":
        return stats.lognorm(
            np.sqrt(np.average((logs - mean_log) ** 2, weights=w)), scale=np.exp(mean_log)
        )
    if kind == "gamma":
        mean = np.average(x, weights=w)
        delta = np.log(mean) - mean_log
        shape = optimize.brentq(lambda a: np.log(a) - special.digamma(a) - delta, 1e-9, 1e12)
        return stats.gamma(shape, scale=mean / shape)
    if kind == "weibull":

        def score(k):
            v = special.softmax(np.log(w) + k * (logs - logs.max()))
            return 1 / k + mean_log - np.dot(v, logs)

        shape = optimize.brentq(score, 1e-9, 1e12)
        scale = np.exp(special.logsumexp(shape * logs, b=w) / shape)
        return stats.weibull_min(shape, scale=scale)
    raise ValueError(f"Unknown fit family {kind}")


@dataclass(frozen=True)
class FitResult:
    model: Any
    family: str
    divergence: dict[str, float]
    skipped: dict[str, str]
    bins: int


def fit_distribution(
    samples,
    method: str | Fitter = "empirical",
    *,
    sample_weight=None,
    candidates: Sequence[str] = DEFAULT_CANDIDATES,
    bins: int = 16,
) -> FitResult:
    """Fit raw weighted observations. Auto compares common-bin Jensen-Shannon divergences in bits."""
    x = freeze(samples, "samples")
    if x.ndim != 1:
        raise ValueError("Expected one-dimensional samples")
    w = normalize(sample_weight, len(x))
    bins = index(bins)
    if bins < 2:
        raise ValueError("bins must be >=2")
    if callable(method):
        model = method(x, w)
        if not callable(getattr(model, "cdf", None)):
            raise TypeError("Custom fitter must return a model with cdf(x)")
        return FitResult(
            model, getattr(method, "__qualname__", type(method).__name__), {}, {}, bins
        )
    if method == "empirical":
        return FitResult(None, method, {}, {}, bins)
    if method not in (*FAMILIES, "auto"):
        raise ValueError(f"Unknown fit method {method!r}")
    kinds = tuple(candidates) if method == "auto" else (method,)
    if not kinds or any(k not in FAMILIES for k in kinds) or len(set(kinds)) != len(kinds):
        raise ValueError("Choose distinct supported candidate families")
    x, w = x[w > 0], w[w > 0]
    if np.ptp(x) == 0:
        return FitResult(
            Empirical(x, w), "point_mass", {}, dict.fromkeys(kinds, "constant sample"), bins
        )
    hist, edges = np.histogram(x, bins=bins, weights=w)
    empirical = np.r_[0.0, hist, 0.0]
    scores, skipped, models = {}, {}, {}
    for kind in kinds:
        try:
            model = _fit(x, w, kind, bins)
            mass = np.diff(np.r_[0.0, model.cdf(edges), 1.0])
            if not np.isfinite(mass).all() or mass.min() < -1e-10:
                raise ValueError("Invalid fitted probabilities")
            p = empirical / empirical.sum()
            q = np.maximum(0.0, mass)
            q /= q.sum()
            midpoint = (p + q) / 2
            # kl_div includes the -p+q term and is numerically stable near equality.
            js = max(
                float(
                    (special.kl_div(p, midpoint) + special.kl_div(q, midpoint)).sum()
                    / (2 * np.log(2))
                ),
                0.0,
            )
            if not np.isfinite(js):
                raise ValueError("Invalid divergence")
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            if method != "auto":
                raise
            skipped[kind] = str(exc)
        else:
            models[kind] = model
            scores[kind] = js
    if not scores:
        raise ValueError(f"No applicable candidate. Reasons: {skipped}")
    best = min(scores, key=scores.get)
    return FitResult(models[best], best, scores, skipped, bins)
