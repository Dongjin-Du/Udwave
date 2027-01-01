"""Show how one threshold changes with the effective miss weight."""

from decipath import DecisionWeights, Study

STATES = {
    "healthy": [0.1, 0.2, 0.2, 0.3, 0.3, 0.3, 0.4, 0.4, 0.5, 0.6],
    "damaged": [0.2, 0.3, 0.4, 0.4, 0.5, 0.5, 0.6, 0.6, 0.7, 0.8],
}


def sensitivity():
    study = Study("demo")
    for fn in (0.5, 1.5, 3.0, 4.0, 8.0):
        study.add_decision(
            str(fn),
            states=STATES,
            actions=["pass", "alarm"],
            weights=DecisionWeights.from_weights(false_positive=2, false_negative=fn),
        )
    for name, group in study.solve_all().items():
        r = group["empirical"]
        yield [float(name), r.thresholds[0], r.probabilities[0, 1], r.probabilities[1, 0], r.risk]


if __name__ == "__main__":
    print("wFN, threshold, false positive, false negative, EII")
    for row in sensitivity():
        print(", ".join(f"{x:.2f}" for x in row))
