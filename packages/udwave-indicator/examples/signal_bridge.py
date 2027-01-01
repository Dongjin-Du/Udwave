"""Optional integration test. Run after installing both local packages."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from indicator_study import DT, GROUPS, F, windows
from udwave_signal import Settings, TestSet, Trace, fit

from udwave_indicator import compare, prepare, read_windows


def signal_output():
    t = np.arange(500) * DT
    records = {}
    for row in windows():
        y = np.zeros_like(t)
        y[row["start"] : row["stop"]] = row["received"]
        key = (row["sample_id"], row["test_id"])
        records.setdefault(key, {})[0, row["rx"], F, row["pulse"]] = Trace(t, y, trigger_s=0.0)
    tests = [
        TestSet(s, n, [[1, 1]], traces, protocol="synthetic-v1")
        for (s, n), traces in records.items()
    ]
    # Common fixed gate for two simultaneous paths.
    cfg = Settings((70e-6, 180e-6), 90 * DT, method="fixed", fixed_s=120e-6)
    plan = fit([m for m in tests if m.sample_id == "A"], cfg)
    return plan.apply(tests)


def main():
    output = signal_output()
    with TemporaryDirectory() as folder:
        output.export(Path(folder))
        sources = [windows(), output.iter_windows(), read_windows(folder)]
        cells = [compare(prepare(rows, groups=GROUPS[:1]), "EMI")["A", "B"] for rows in sources]
        for other in cells[1:]:
            np.testing.assert_array_equal(cells[0].samples, other.samples)
            np.testing.assert_array_equal(cells[0].sample_weight, other.sample_weight)
        print("Direct input, in-memory windows and CSV agree on all 12 A/B samples and weights.")


if __name__ == "__main__":
    main()
