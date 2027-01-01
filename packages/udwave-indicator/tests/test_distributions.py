import numpy as np
import pytest
from scipy import stats
from scipy.spatial.distance import jensenshannon

from udwave_indicator import FAMILIES, Empirical, fit_distribution

X = np.array([0.2, 0.25, 0.29, 0.3, 0.38, 0.47, 0.49, 0.6, 0.7, 0.75, 0.8, 0.85, 0.98, 1.04, 1.2])
W = np.arange(1.0, len(X) + 1)


def test_step_function_preserves_mass():
    d = Empirical([3, 1, 0, 1, 2], [1, 1, 0, 2, 2])
    np.testing.assert_allclose(d.mass, [0.5, 1 / 3, 1 / 6])
    np.testing.assert_allclose(d.pmf([0.0, 1.0, 4.0]), [0, 0.5, 0])
    np.testing.assert_allclose(d.cdf([0.0, 1.0, 1.5, 3.0, 4.0]), [0, 0.5, 0.5, 1, 1])
    np.testing.assert_allclose(d.cdf_left([1.0, 2.0, 3.0]), [0, 0.5, 5 / 6])
    np.testing.assert_allclose(d.ppf([0.0, 0.49, 0.51, 1]), [1, 1, 2, 3])
    np.testing.assert_array_equal(d.rvs(20, seed=87), d.rvs(20, seed=87))
    with pytest.raises(ValueError):
        d.ppf(1.01)


@pytest.mark.parametrize("family", FAMILIES)
def test_each_fit(family):
    result = fit_distribution(X, family, sample_weight=W, bins=7)
    assert result.family == family
    m = result.model
    probs = np.array([0.05, 0.15, 0.28, 0.8, 0.999])
    np.testing.assert_allclose(m.cdf(m.ppf(probs)), probs, atol=1e-7)
    np.testing.assert_allclose(m.cdf(X) + m.sf(X), np.ones(len(X)), atol=1e-9)
    assert np.isfinite(m.logpdf(X[1:-1])).all()
    assert 0 <= result.divergence[family] <= 1


@pytest.mark.parametrize(
    ("family", "dist"),
    [
        ("normal", stats.norm),
        ("lognormal", stats.lognorm),
        ("gamma", stats.gamma),
        ("weibull", stats.weibull_min),
    ],
)
def test_weighted_likelihood_vs_frequency_replication(family, dist):
    fitted = fit_distribution(X, family, sample_weight=W).model
    repeated = np.repeat(X, W.astype(int))
    params = dist.fit(repeated, **({} if family == "normal" else {"floc": 0}))
    np.testing.assert_allclose(fitted.cdf(X), dist.cdf(X, *params), atol=7e-5)


def test_diagnostic_bins_and_tails():
    a = fit_distribution(X, "auto", sample_weight=W, bins=8)
    assert a.family == min(a.divergence, key=a.divergence.get)
    hist, edges = np.histogram(X, weights=W, bins=8)
    score = jensenshannon(np.r_[0, hist, 0], np.diff(np.r_[0, a.model.cdf(edges), 1]), base=2) ** 2
    assert score == pytest.approx(a.divergence[a.family])
    assert fit_distribution(X).model is None
    z = fit_distribution([0, 0.2, 1], "auto")
    assert z.family == "normal" and len(z.skipped) == 3
    with pytest.raises(ValueError, match="positive"):
        fit_distribution([0, 0.2, 1], "gamma")


def test_constant_and_weights():
    fit = fit_distribution([0, 0, 2], "auto", sample_weight=[1, 1, 0])
    assert fit.family == "point_mass"
    assert fit.model.cdf_left(0) == 0
    assert fit.model.cdf(0) == 1
    for w in [[0, 0], [-1, 1], [np.nan, 0.5], [1]]:
        with pytest.raises(ValueError):
            fit_distribution([1, 2], "normal", sample_weight=w)
