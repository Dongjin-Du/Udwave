"""Two synthetic indicators. Same data, two different cost-sensitive selections."""

from __future__ import annotations

import argparse
from pathlib import Path

from decipath import DecisionWeights, compare_risk, rank

STATES = ("healthy", "damaged")
DATA = {
    "Precise": {"healthy": [0] * 10, "damaged": [0] * 2 + [1] * 8},
    "Sensitive": {"healthy": [0] * 7 + [1] * 3, "damaged": [1] * 10},
}


def decision(miss):
    return compare_risk(
        DATA,
        name="screen",
        states=STATES,
        actions=("pass", "alarm"),
        weights=DecisionWeights.from_weights(false_positive=2, false_negative=miss),
    )


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    result = rank(DATA, states=STATES)
    print("Best mean rank:", *result.best)
    result.to_csv(out / "ranking.csv")
    for miss in (1, 3, 8):
        report = decision(miss)
        print(f"Miss weight {miss}. Lowest risk:", *report.best)
        for name, rule in report.results.items():
            print(f"  {name:12s} risk={rule.risk:.2f}   action(1)={rule.predict(1)}")
        report.to_csv(out / f"risk-{miss}.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("decision-output"))
    main(parser.parse_args().out)
