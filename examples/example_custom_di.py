"""
example_custom_di.py
--------------------
Shows how to plug a user-defined DI into the selection framework.

Requirements for a custom DI function
--------------------------------------
    def my_di(ref, test, **kwargs) -> np.ndarray:
        # ref  : (N, L) or (N, L, 2)
        # test : (M, L) or (M, L, 2)
        # must return (N, M) ndarray of non-negative ΔDI values
        ...
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from udwave import select_best_di, optimise_threshold, detect


# ── define a custom DI ────────────────────────────────────────────

def mean_absolute_diff(ref, test):
    """
    Example custom DI: mean absolute difference of time-domain signals.
    Works on single-sensor input (N, L).
    """
    ref  = np.atleast_2d(ref)
    test = np.atleast_2d(test)
    N, M = ref.shape[0], test.shape[0]
    out  = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            out[i, j] = np.mean(np.abs(ref[i] - test[j]))
    return out


# ── synthetic data ────────────────────────────────────────────────
rng = np.random.default_rng(0)
L, N = 90, 25
ref     = rng.standard_normal((N, L))
damaged = rng.standard_normal((N, L)) + 0.5
unknown = rng.standard_normal((N, L)) + 0.3

# ── run with custom DI included ───────────────────────────────────
result = select_best_di(
    ref, damaged,
    custom_dis={'MAD': mean_absolute_diff}
)

opt = optimise_threshold(result, w1=0.5, w2=0.5)

report = detect(
    ref       = ref,
    unknown   = unknown,
    di_name   = result['best'],
    threshold = opt['best_T'],
    # if best is your custom DI, pass di_fn instead:
    di_fn     = mean_absolute_diff if result['best'] == 'MAD' else None,
)
