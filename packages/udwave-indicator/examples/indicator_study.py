"""Standalone, deterministic two-path example. No signal package required."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from udwave_indicator import BUILTINS, Indicator, compare, prepare

DT = 0.5e-6
F = 128_000
GROUPS = [(0, 0, F), (0, 1, F)]


def windows():
    rng = np.random.default_rng(532)
    axis = (np.arange(90) - 45) * DT
    for sample, levels in [("A", [0.95, 1.04, 0.96, 1.01]), ("B", [0.84, 0.90, 0.94])]:
        for test, level in enumerate(levels):
            shift = rng.normal(0, 0.08e-6)
            for pulse in range(7):
                for tx, rx, f in GROUPS:
                    t = axis - shift - rx * 1.3e-6
                    burst = np.cos(2 * np.pi * f * t) * np.exp(-0.5 * (t / 6.5e-6) ** 2)
                    shape = (
                        0.06 * np.sin(2 * np.pi * 1.3 * f * t) if sample == "B" and rx == 0 else 0.0
                    )
                    y = level * (1 - 0.22 * rx) * burst + shape + rng.normal(0, 0.006, len(axis))
                    yield {
                        "sample_id": sample,
                        "test_id": f"{test:02}",
                        "tx": tx,
                        "rx": rx,
                        "frequency_hz": f,
                        "pulse": pulse,
                        "protocol": "synthetic-v1",
                        "unit": "V",
                        "status": "ok",
                        "received": y,
                        "time_s": axis + 120e-6,
                        "start": 195,
                        "stop": 285,
                        "zero_s": 0.0,
                        "center_s": 120e-6,
                    }


def study():
    data = list(windows())
    single = prepare(data, groups=GROUPS[:1])
    dual = prepare(data, groups=GROUPS)
    parameters = {
        "EMI": {"band_hz": (0, 256000)},
        "CSDI": {"band_hz": (115000, 141000), "nperseg": 47, "noverlap": 23, "nfft": 512},
    }
    matrices = {}
    for name in BUILTINS:
        inputs = dual if name in ("CSDI", "MIEM") else single
        matrices[name] = compare(inputs, Indicator(name, **parameters.get(name, {})), fit="auto")
    return matrices


def main(out=None):
    print("Synthetic example. A = 4 tests, B = 3 tests, 7 pulses per path.")
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
    for name, matrix in study().items():
        ab = matrix["A", "B"]
        aa = matrix["A", "A"]
        print(
            f"{name:4s}   AA n={len(aa.samples):2d}   AB n={len(ab.samples):2d}   "
            f"AB median={ab.empirical.ppf(0.5):.6f}   fit={ab.fit.family}"
        )
        if out is not None:
            matrix.to_csv(out / f"{name}.csv")
    pulses = prepare(windows(), groups=GROUPS[:1], pulses="each")
    cell = compare(pulses, "EMI")["A", "B"]
    print(f"Individual pulses: {len(cell.samples)} values from 12 complete measurement pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Export all ordered cells for each indicator")
    main(parser.parse_args().out)
