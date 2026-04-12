"""
example_dual_sensor.py
----------------------
End-to-end example for dual-sensor data  (N, L, 2).

The third axis holds the two sensor channels:
    data[:, :, 0]  →  sensor 1 (front)
    data[:, :, 1]  →  sensor 2 (back)

This enables CSDI and MIEM in addition to the single-sensor DIs.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from udwave import select_best_di, optimise_threshold, detect
from udwave.plotting import plot_distribution, plot_eii, plot_detection

# ── synthetic data (replace with your real data) ──────────────────
rng = np.random.default_rng(0)
L, N = 90, 25

def make_dual(noise_scale):
    d = np.zeros((N, L, 2))
    d[:, :, 0] = rng.standard_normal((N, L))
    d[:, :, 1] = rng.standard_normal((N, L)) + noise_scale
    return d

ref     = make_dual(0.0)
damaged = make_dual(0.4)
unknown = make_dual(0.3)

# time vector required for MIEM
t = np.arange(L) * (1 / (2e6))

# ── step 1: select best DI (includes CSDI and MIEM) ───────────────
result = select_best_di(ref, damaged, t=t, fs=2e6)

# ── step 2: optimise threshold ────────────────────────────────────
opt = optimise_threshold(result, w1=0.75, w2=0.25)

# ── step 3: detect on unknown pipe ────────────────────────────────
report = detect(
    ref       = ref,
    unknown   = unknown,
    di_name   = result['best'],
    threshold = opt['best_T'],
    t         = t,
    fs        = 2e6,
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
