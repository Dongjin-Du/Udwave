from __future__ import annotations

import csv
import itertools
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import bernoulli, norm, uniform

from decipath import Context, DecisionWeights, Evidence, Study, export_csv


def solve(**changes):
    params = {
        "states": {"ok": [0, 1, 1, 2], "bad": [1, 2, 3]},
        "actions": ["pass", "alarm"],
        "weights": DecisionWeights.from_weights(false_positive=2, false_negative=7),
    }
    params.update(changes)
    return Study().add_decision("example", **params).solve("example")


class TestInputs(unittest.TestCase):
    def test_weights(self):
        w = DecisionWeights.from_costs([[1, 6], [20, 2]], [0.9, 0.1])
        np.testing.assert_allclose(w.matrix, [[0.9, 5.4], [2, 0.2]])
        r = solve(weights=w, thresholds=[2])["empirical"]
        self.assertAlmostEqual(r.risk, 0.9 * 0.75 + 5.4 * 0.25 + 2 / 3 + 0.2 * 2 / 3)
        self.assertAlmostEqual(r.contributions.sum(), r.risk)
        np.testing.assert_allclose(r.probabilities.sum(1), 1)

    def test_no_implicit_weights(self):
        with self.assertRaises(TypeError):
            Study().add_decision("q", states={"a": [1]}, actions=["a"])

    def test_invalid_weights(self):
        for w in ([[1]], [[1, -1], [0, 1]], np.zeros((2, 2)), [[1, np.inf], [9, 0]], [0, 1]):
            with self.assertRaises(ValueError):
                solve(weights=w)
        for p in ([1], [-1, 2], [0.8, 0.3]):
            with self.assertRaises(ValueError):
                DecisionWeights.from_costs([[0, 1], [7, 0]], p)

    def test_samples(self):
        cell = Evidence([[0.1, 0.2], [0.3, 0.4]], sample_weight=[[1, 1], [0, 2]])
        np.testing.assert_allclose(cell.samples, [0.1, 0.2, 0.3, 0.4])
        np.testing.assert_allclose(cell.sample_weight, [0.25, 0.25, 0, 0.5])
        for x, w in [
            ([], None),
            ([0, np.nan], None),
            (0, None),
            ([0, 1], [1]),
            ([0, 1], [0, 0]),
            ([0, 1], [-1, 2]),
        ]:
            with self.assertRaises(ValueError):
                Evidence(x, sample_weight=w)

    def test_copy(self):
        x = np.array([0.0, 1.0])
        c = Evidence(x)
        x[:] = 7
        self.assertEqual(c.samples[0], 0)
        with self.assertRaises(ValueError):
            c.samples[0] = 7
        with self.assertRaises(ValueError):
            c.samples.setflags(write=True)

    def test_malformed_rules(self):
        for kwargs in (
            {"rule": "unknown"},
            {"source": "both"},
            {"rule": "bayesian", "grid": [0.1]},
            {"thresholds": [1, 2]},
            {"grid": [1, 2], "thresholds": [1]},
            {"grid": [1, 1]},
            {"actions": ["x", "x"]},
            {"points": 1.3},
            {"source": "unknown"},
            {"rule": "threshold", "custom": lambda x, ctx: "pass"},
        ):
            with self.assertRaises(ValueError):
                solve(**kwargs)


class TestThreshold(unittest.TestCase):
    def test_binary_paper(self):
        r = solve(thresholds=[1])["empirical"]
        self.assertAlmostEqual(r.risk, 2 * 0.75 + 7 * 0)
        self.assertEqual(r.predict(1), "alarm")
        r = solve(thresholds=[1], boundary="lower")["empirical"]
        self.assertEqual(r.predict(1), "pass")
        self.assertAlmostEqual(r.risk, 2 * 0.25 + 7 / 3)

    def test_grid_vs_exhaustive(self):
        rng = np.random.default_rng(451)
        for boundary, m in itertools.product(["upper", "lower"], [1, 2, 3, 4]):
            for _ in range(10):
                vals = [rng.integers(0, 6, size=n) for n in (4, 6, 8)]
                weights = rng.random((3, m))
                grid = [1, 2, 3, 4]
                result = solve(
                    states=dict(zip("ABC", vals)),
                    weights=weights,
                    grid=grid,
                    actions=list("abcd"[:m]),
                    boundary=boundary,
                )["empirical"]

                def cost(cuts, boundary=boundary, weights=weights, vals=vals):
                    side = "right" if boundary == "upper" else "left"
                    return sum(
                        np.mean(row[np.searchsorted(cuts, v, side=side)])
                        for row, v in zip(weights, vals)
                    )

                candidates = itertools.combinations_with_replacement(
                    [-np.inf, *grid, np.inf], m - 1
                )
                self.assertAlmostEqual(result.risk, min(map(cost, candidates)))
                self.assertAlmostEqual(result.risk, cost(result.thresholds))

    def test_skip_and_constant(self):
        r = solve(actions=["a", "b", "c"], weights=[[0, 99, 1], [1, 99, 0]])["empirical"]
        self.assertEqual(r.thresholds[0], r.thresholds[1])
        for w, label, t in [
            ([[1, 0], [1, 0]], "alarm", -np.inf),
            ([[0, 1], [0, 1]], "pass", np.inf),
        ]:
            r = solve(weights=w)["empirical"]
            self.assertEqual(r.thresholds, (t,))
            self.assertEqual(r.predict_many([-1e4, 1e4]), [label, label])

    def test_weighted_atoms_and_tie(self):
        r = solve(
            states={"a": Evidence([0.1, 0.1, 0.5], sample_weight=[1, 2, 1]), "b": [0.2, 0.5]},
            thresholds=[0.5],
        )["empirical"]
        np.testing.assert_allclose(r.probabilities, [[0.75, 0.25], [0.5, 0.5]])
        r = solve(states={"a": [2], "b": [2]}, weights=[[0, 2], [2, 0]])["empirical"]
        self.assertEqual(r.predict(2), "pass")

    def test_continuous_cdf(self):
        s = {"ok": Evidence(fitted=norm(-1)), "bad": Evidence(fitted=norm(1))}
        r = solve(
            states=s, weights=[[0, 0.5], [0.5, 0]], source="fitted", grid=np.linspace(-5, 5, 51)
        )["fitted"]
        self.assertEqual(r.thresholds, (0.0,))
        self.assertAlmostEqual(r.risk, norm.cdf(-1))
        self.assertEqual(r.method, "cdf")
        with self.assertRaises(ValueError):
            solve(states=s, source="fitted")

    def test_discrete_cdf(self):
        s = {"ok": Evidence(fitted=bernoulli(0.2)), "bad": Evidence(fitted=bernoulli(0.9))}
        for t, boundary in [(1.0, "upper"), (0.0, "lower")]:
            r = solve(states=s, thresholds=[t], boundary=boundary, source="fitted")["fitted"]
            np.testing.assert_allclose(r.probabilities, [[0.8, 0.2], [0.1, 0.9]])

    def test_small_upper_tail(self):
        s = {"ok": Evidence(fitted=norm()), "bad": Evidence(fitted=norm(10))}
        r = solve(states=s, thresholds=[9], weights=[[0, 1.0e20], [0, 0]], source="fitted")[
            "fitted"
        ]
        self.assertAlmostEqual(r.risk, 1.0e20 * norm.sf(9))
        r = solve(
            states={"ok": Evidence([0, 10], sample_weight=[1, 1.0e-20]), "bad": [10]},
            thresholds=[9],
            weights=[[0, 1.0e20], [0, 0]],
        )["empirical"]
        self.assertAlmostEqual(r.risk, 1.0)

    def test_bad_cdf(self):
        class Bad:
            def cdf(self, x):
                return np.array([0.6, 0.3])

        with self.assertRaisesRegex(ValueError, "CDF"):
            solve(
                states={"ok": Evidence(fitted=Bad()), "bad": Evidence(fitted=Bad())},
                source="fitted",
                grid=[0.0, 1.0],
            )


class TestOtherPolicies(unittest.TestCase):
    def test_empirical_bayes(self):
        r = solve(states={"ok": [0, 1, 2, 3], "bad": [0, 0, 3, 3]}, rule="bayesian")["empirical"]
        self.assertEqual(r.predict_many([0, 1, 2, 3]), ["alarm", "pass", "pass", "alarm"])
        with self.assertRaisesRegex(ValueError, "support"):
            r.predict(0.5)
        with self.assertRaisesRegex(ValueError, "support"):
            r.predict(9)

    def test_bayes_no_double_prior(self):
        s = {"ok": Evidence([1], fitted=norm(0)), "bad": Evidence([1], fitted=norm(0))}
        w = DecisionWeights.from_costs([[0, 1], [12, 0]], [0.9, 0.1])
        for r in solve(states=s, rule="bayesian", weights=w, source="both").values():
            self.assertEqual(r.predict(1), "alarm")
            self.assertAlmostEqual(r.risk, 0.9)

    def test_midpoint(self):
        s = {"ok": Evidence(fitted=norm(-1)), "bad": Evidence(fitted=norm(1))}
        r = solve(
            states=s, weights=[[0, 0.5], [0.5, 0]], rule="bayesian", points=8192, source="fitted"
        )["fitted"]
        self.assertAlmostEqual(r.risk, norm.cdf(-1), delta=1 / 8192)
        self.assertEqual(r.predict_many([-1200, 0, 1200]), ["pass", "pass", "alarm"])
        self.assertEqual(r.points, 8192)

    def test_discrete_and_missing_support(self):
        s = {"ok": Evidence(fitted=bernoulli(0.01)), "bad": Evidence(fitted=bernoulli(0.95))}
        r = solve(states=s, rule="bayesian", source="fitted", points=100)["fitted"]
        np.testing.assert_allclose(r.probabilities, [[0.99, 0.01], [0.05, 0.95]])
        with self.assertRaisesRegex(ValueError, "vanish"):
            r.predict(3)
        s["bad"] = Evidence(fitted=uniform())
        with self.assertRaisesRegex(TypeError, "mix"):
            solve(states=s, rule="bayesian", source="fitted")

    def test_custom_and_bad_output(self):
        class Procedure:
            def __call__(self, x: float, ctx: Context) -> str:
                self.info = (
                    ctx.source,
                    ctx.actions,
                    tuple(ctx.states),
                    ctx.weights.shape,
                    ctx.name,
                )
                return ctx.actions[int(x <= 0 or x > 2)]

        policy = Procedure()
        r = solve(rule="custom", custom=policy)["empirical"]
        self.assertEqual(
            policy.info, ("empirical", ("pass", "alarm"), ("ok", "bad"), (2, 2), "example")
        )
        self.assertEqual(r.predict_many([0, 1, 3]), ["alarm", "pass", "alarm"])
        np.testing.assert_allclose(r.probabilities, [[0.75, 0.25], [2 / 3, 1 / 3]])
        with self.assertRaisesRegex(ValueError, "custom"):
            solve(rule="custom", custom=lambda x, c: 1)
        with self.assertRaises(TypeError):
            solve(rule="custom")

    def test_custom_can_use_original_context(self):
        r = solve(
            rule="custom", custom=lambda x, c: c.actions[int(x > c.states["ok"].samples.max())]
        )["empirical"]
        s = r.evaluate({"bad": [3], "ok": [4]})
        self.assertEqual(s.predict(3), "alarm")
        self.assertEqual(s.risk, 2)

    def test_lock_and_rescore(self):
        original = solve()["empirical"]
        checked = original.evaluate({"bad": [-1], "ok": [4]})
        self.assertEqual(original.thresholds, checked.thresholds)
        self.assertTrue(checked.re_evaluated)
        self.assertEqual(checked.risk, 9.0)
        self.assertFalse(original.re_evaluated)
        with self.assertRaises(ValueError):
            original.evaluate({"ok": [1]})
        with self.assertRaises(ValueError):
            original.predict(np.nan)

    def test_two_decisions_and_csv(self):
        study = Study("示例")
        s = {
            "健康": Evidence([0, 0.2], fitted=norm(0.1, 0.1)),
            "损伤": Evidence([0.2, 0.5], fitted=norm(0.3, 0.1)),
        }
        spec = {"states": s, "actions": ["继续", "复测"], "source": "both", "grid": [0.1, 0.2, 0.3]}
        study.add_decision("预警", weights=[[0, 1], [5, 0]], **spec)
        study.add_decision("复核", weights=[[0, 4], [1, 0]], **spec)
        with self.assertRaises(ValueError):
            study.add_decision("预警", weights=[[0, 1], [5, 0]], **spec)
        out = study.solve_all()
        self.assertNotEqual(
            out["预警"]["empirical"].thresholds, out["复核"]["empirical"].thresholds
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "table.csv"
            export_csv((r for group in out.values() for r in group.values()), path)
            with path.open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 16)
            self.assertEqual(rows[0]["decision"], "预警")
            self.assertEqual(rows[0]["action"], "继续")
            self.assertEqual({r["source"] for r in rows}, {"empirical", "fitted"})
            self.assertAlmostEqual(
                sum(float(r["contribution"]) for r in rows[:4]), float(rows[0]["risk"])
            )


if __name__ == "__main__":
    unittest.main()
