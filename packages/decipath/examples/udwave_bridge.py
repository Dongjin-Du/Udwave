"""Synthetic two-path acquisitions through all three packages. No experimental data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from udwave_indicator import BUILTINS, Indicator, compare, prepare
from udwave_signal import Settings, TestSet, Trace, fit

from decipath import compare_risk, rank, read_cells, select_states

CELLS = {"healthy": ("A", "A"), "damaged": ("A", "B")}
FREQUENCY = 128000
STEP = 0.5e-6
PATHS = [(0, 0, FREQUENCY), (0, 1, FREQUENCY)]


def waveforms(seed, prefix):
    rng = np.random.default_rng(seed)
    time = np.arange(500) * STEP
    for group, levels in [("A", [0.95, 1.04, 0.96, 1.01]), ("B", [0.84, 0.90, 0.94])]:
        for number, level in enumerate(levels):
            signals = {}
            shift = rng.normal(0, 0.08e-6)
            for pulse in range(7):
                for tx, rx, f in PATHS:
                    t = time - 120e-6 - shift - rx * 1.3e-6
                    burst = np.cos(2 * np.pi * f * t) * np.exp(-0.5 * (t / 6.5e-6) ** 2)
                    shape = (
                        0.06 * np.sin(2 * np.pi * 1.3 * f * t) if group == "B" and rx == 0 else 0.0
                    )
                    y = level * (1 - 0.22 * rx) * burst + shape + rng.normal(0, 0.006, len(time))
                    signals[tx, rx, f, pulse] = Trace(time, y, trigger_s=0.0)
            yield TestSet(group, f"{prefix}-{number}", [[1, 1]], signals, protocol="demo")


def candidates(output, directory, fitted):
    records = list(output.iter_windows())
    single, dual = prepare(records, groups=PATHS[:1]), prepare(records, groups=PATHS)
    params = {
        "EMI": {"band_hz": (0, 256000)},
        "CSDI": {"band_hz": (115000, 141000), "nperseg": 47, "noverlap": 23, "nfft": 512},
    }
    data, files = {}, {}
    for name in BUILTINS:
        inputs = dual if name in ("CSDI", "MIEM") else single
        matrix = compare(
            inputs,
            Indicator(name, **params.get(name, {})),
            self_pairs="exclude",
            fit="auto" if fitted else "empirical",
        )
        data[name] = select_states(matrix, CELLS)
        path = directory / f"{name}.csv"
        matrix.to_csv(path, keys=CELLS.values())
        files[name] = select_states(read_cells(path), CELLS)
        for state, original in data[name].items():
            restored = files[name][state]
            np.testing.assert_array_equal(original.samples, restored.samples)
            np.testing.assert_allclose(original.sample_weight, restored.sample_weight)
            assert original.metadata["pairs"] == restored.metadata["pairs"]
    return data, files


def run(out):
    train = list(waveforms(532, "train"))
    holdout = list(waveforms(734, "validation"))
    plan = fit(
        [t for t in train if t.sample_id == "A"],
        Settings((70e-6, 180e-6), 90 * STEP, method="fixed", fixed_s=120e-6),
    )
    for name in ("train", "validation"):
        (out / name).mkdir(parents=True, exist_ok=True)
    original, files = candidates(plan.apply(train), out / "train", True)
    validation, validation_files = candidates(plan.apply(holdout), out / "validation", False)
    for source in ("empirical", "fitted"):
        report = rank(original, states=tuple(CELLS), source=source, strict=True)
        print(f"{source} calibration rank:", *report.best)
        report.to_csv(out / f"ranking-{source}.csv")
    problem = {
        "name": "screen",
        "states": tuple(CELLS),
        "actions": ("pass", "alarm"),
        "weights": [[0, 2], [9, 0]],
    }
    # The thresholds are locked before scoring the validation records.
    a = compare_risk(original, validation=validation, **problem)
    b = compare_risk(files, validation=validation_files, **problem)
    for key, r in a.results.items():
        np.testing.assert_allclose(r.probabilities, b.results[key].probabilities)
        np.testing.assert_allclose(r.risk, b.results[key].risk)
    a.to_csv(out / "validation-risk.csv")
    print("Lowest validation risk:", *a.best)
    return a


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("decision-output/udwave"))
    run(parser.parse_args().out)
