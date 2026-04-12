"""
example_single_sensor.py
------------------------
End-to-end example for single-sensor data  (N, L).

Steps
-----
1. Load data from CSV folders (or use synthetic data below)
2. Select best DI via overlap method
3. Optimise threshold via EII
4. Detect damage on unknown pipe
5. Plot results
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from udwave import select_best_di, optimise_threshold, detect
from udwave.plotting import plot_distribution, plot_eii, plot_detection

# ── synthetic data (replace with your real data) ──────────────────
rng = np.random.default_rng(0)
L   = 90     # signal length
N   = 25     # measurements per condition

ref     = rng.standard_normal((N, L))                           # undamaged
damaged = rng.standard_normal((N, L)) + 0.4 * rng.standard_normal((N, L))
unknown = rng.standard_normal((N, L)) + 0.3 * rng.standard_normal((N, L))

# ── step 1: select best DI ────────────────────────────────────────
result = select_best_di(ref, damaged)

# ── step 2: optimise threshold ────────────────────────────────────
opt = optimise_threshold(result, w1=0.5, w2=0.5)

# ── step 3: detect on unknown pipe ────────────────────────────────
report = detect(
    ref       = ref,
    unknown   = unknown,
    di_name   = result['best'],
    threshold = opt['best_T'],
)

# ── step 4: plot ──────────────────────────────────────────────────
best = result['best']
plot_distribution(
    di_ref       = result['di_ref'][best],
    di_test_list = [result['di_test'][best]],
    di_name      = best,
    test_labels  = ['Damaged'],
)
plot_eii(opt)
plot_detection(report)
