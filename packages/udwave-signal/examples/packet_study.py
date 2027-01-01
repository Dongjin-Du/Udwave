"""A weak repeatable packet, a stronger wandering echo and an intentionally missing target."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from udwave_signal import Dispersion, PacketPlan, Settings, TestSet, Trace, fit, read_tests

HERE = Path(__file__).resolve().parent
US = 1.0e-6
FREQ = 128_000
GROUP = (0, 0, FREQ)


def burst(t, center_us, width_us=5.0, freq=FREQ):
    delta = t - center_us * US
    return np.cos(2 * np.pi * freq * delta) * np.exp(-0.5 * (delta / (width_us * US)) ** 2)


def measurement(sample, number, jitter_us, strong_us, *, missing=False):
    t = np.arange(1600) * 0.25 * US
    traces = {}
    for pulse in range(7):
        onset = 24 + (pulse - 3) * 0.5
        sent = burst(t, onset, 3)
        received = 0.8 * sent + 2.0 * burst(t, onset + strong_us) + 6 * burst(t, onset + 310)
        if not missing:
            received += burst(t, onset + 120 + jitter_us)
        traces[0, 0, FREQ, pulse] = Trace(t, received, sent=sent)
    return TestSet(sample, str(number), [[1]], traces, protocol="bench-128")


def calibration():
    reference = [
        measurement("A", n, j, s)
        for n, (j, s) in enumerate([(-0.5, 202), (0.25, 211), (-0.25, 205), (0.0, 207), (0.5, 201)])
    ]
    config = Settings(
        zero="crosstalk",
        zero_search_s=(10 * US, 38 * US),
        search_s=(70 * US, 245 * US),
        width_s=36 * US,
        min_height=0.35,
        tolerance_s=9 * US,
        separation_s=30 * US,
        min_coverage=0.8,
    )
    plan = fit(
        reference,
        config,
        distances_m={(0, 0): 0.60},
        dispersion=Dispersion.from_csv(HERE / "dispersion.csv"),
        mode_tolerance_s=3 * US,
    )
    return reference, plan


def example(out):
    _, plan = calibration()
    selection = plan.groups[GROUP]
    track = selection.selected
    if track is None:
        raise RuntimeError("Expected the repeatable packet")
    print(
        f"Calibration: {track.center_s / US:.2f} us, SD {track.std_s / US:.3f} us, {track.hits}/{track.total} tests"
    )
    print("Compatible modes:", [m.mode for m in selection.matches])
    unknown = [measurement("B", 0, 3.0, 205), measurement("B", 1, 0.0, 207, missing=True)]
    result = plan.apply(unknown)
    row = result.records[0]
    print(f"New arrival: {row.arrival_s / US:.2f} us; locked center: {row.center_s / US:.2f} us")
    values, ids = result.matrix(GROUP, drop_failed=True)
    print("Matrix:", values.shape, "first ID:", ids[0], "last status:", result.records[-1].status)
    result.export(out)
    replay = PacketPlan.load(out / "plan.json").apply(read_tests(out))
    np.testing.assert_array_equal(replay.matrix(GROUP, drop_failed=True)[0], values)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, help="Keep exchange files in this directory")
    args = parser.parse_args()
    if args.out is None:
        with TemporaryDirectory() as temp:
            example(Path(temp))
    else:
        example(args.out)
