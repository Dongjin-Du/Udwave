"""A deterministic synthetic example. Each decision has its own costs."""

from pathlib import Path

import numpy as np
from scipy.stats import norm

from decipath import Context, DecisionWeights, Evidence, Study, export_csv


def inspection(x: float, ctx: Context) -> str:
    """Example of a field procedure that also flags unusually small readings."""
    if x < 0.08 or 0.37 <= x < 0.60:
        return "retest"
    if x >= 0.60:
        return "inspect"
    return "continue"


def make_study() -> Study:
    # D stands in for an indicator matrix. The normal models are illustrative inputs.
    D = {
        ("A", "A"): Evidence(
            [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55], fitted=norm(0.30, 0.12)
        ),
        ("A", "B"): Evidence(
            [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65], fitted=norm(0.48, 0.12)
        ),
        ("A", "C"): Evidence(
            [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90], fitted=norm(0.69, 0.14)
        ),
    }
    states = {"healthy": D["A", "A"], "mild": D["A", "B"], "severe": D["A", "C"]}
    priors = [0.80, 0.15, 0.05]
    study = Study("synthetic_delta")
    study.add_decision(
        "screen",
        states=states,
        actions=["pass", "flag"],
        weights=DecisionWeights.from_costs([[0, 3], [8, 1], [80, 2]], priors),
        rule="threshold",
        grid=np.arange(101) / 100,
        source="both",
    )
    study.add_decision(
        "shutdown",
        states=states,
        actions=["run", "stop"],
        weights=DecisionWeights.from_costs([[0, 25], [1, 20], [200, 4]], priors),
        rule="bayesian",
        source="both",
        points=16384,
    )
    study.add_decision(
        "inspection",
        states=states,
        actions=["continue", "retest", "inspect"],
        weights=DecisionWeights.from_costs([[0, 2, 12], [12, 3, 6], [150, 40, 4]], priors),
        rule="custom",
        custom=inspection,
        source="both",
        points=16384,
    )
    return study


def main():
    results = make_study().solve_all()
    rows = [r for group in results.values() for r in group.values()]
    for r in rows:
        print(
            f"{r.name:11}  {r.source:9}  risk={r.risk:.6f}  "
            f"action(0.50)={r.predict(0.50):8}  thresholds={r.thresholds}"
        )
    export_csv(rows, Path("decisions.csv"))
    # Use fresh evidence, keeping the original policy fixed.
    new = {"healthy": [0.14, 0.25, 0.52], "mild": [0.33, 0.49], "severe": [0.52, 0.68, 0.83]}
    check = results["screen"]["fitted"].evaluate(new)
    print(f"screen, locked fitted threshold on new samples: risk={check.risk:.6f}")
    check.to_csv("new_samples.csv")


if __name__ == "__main__":
    main()
