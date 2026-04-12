"""
optimise_threshold.py
---------------------
Given the output of select_best_di(), find the optimal detection
threshold for the best DI using the Error Influence Index (EII).

EII = (w1 * EII_I + w2 * EII_II) / (w1 + w2)

where
    EII_I  = P(ΔDI >= T | undamaged)  — Type I  / false positive rate
    EII_II = P(ΔDI <  T | damaged)    — Type II / false negative rate
    w1, w2 = user-supplied weights

The threshold T* that minimises EII is returned as the optimal threshold.

Usage
-----
    from select_di           import select_best_di
    from optimise_threshold  import optimise_threshold

    result   = select_best_di(ref, test)
    opt      = optimise_threshold(result, w1=0.5, w2=0.5)

    print(opt['best_T'])    # optimal threshold
    print(opt['best_eii'])  # EII at optimal threshold

    # custom threshold search range
    opt = optimise_threshold(result, w1=0.75, w2=0.25,
                             T_min=0.0, T_max=0.5, n_steps=200)
"""

import numpy as np


# ── EII components ────────────────────────────────────────────────

def _eii_I(T, di_ref):
    """Fraction of reference ΔDI values >= T  (false positive rate)."""
    return float(np.mean(di_ref.flatten() >= T))


def _eii_II(T, di_test):
    """Fraction of test ΔDI values < T  (false negative rate)."""
    return float(np.mean(di_test.flatten() < T))


# ── main function ─────────────────────────────────────────────────

def optimise_threshold(select_result, w1=0.5, w2=0.5,
                       T_min=None, T_max=None, n_steps=100,
                       di_name=None):
    """
    Find the optimal ΔDI threshold by minimising EII.

    Parameters
    ----------
    select_result : dict returned by select_best_di()
    w1            : float, weight for Type I  error (false positive).
                    Default 0.5.
    w2            : float, weight for Type II error (false negative).
                    Default 0.5.
    T_min         : float or None, lower bound of threshold search range.
                    Default: min of all ΔDI values.
    T_max         : float or None, upper bound of threshold search range.
                    Default: max of all ΔDI values.
    n_steps       : int, number of threshold candidates to evaluate.
                    Default 100. Increase for finer resolution.
    di_name       : str or None, DI to use. Default: select_result['best'].
                    Pass a name to override and use a different DI.

    Returns
    -------
    dict with keys:
        'di_name'     : str, DI used
        'best_T'      : float, optimal threshold
        'best_eii'    : float, EII at optimal threshold
        'best_eii_I'  : float, Type I  error at optimal threshold
        'best_eii_II' : float, Type II error at optimal threshold
        'w1'          : float
        'w2'          : float
        'thresholds'  : (n_steps,) array of swept thresholds
        'eii_curve'   : (n_steps,) array of EII values
        'eii_I_curve' : (n_steps,) array of Type I  error values
        'eii_II_curve': (n_steps,) array of Type II error values
    """
    # ── pick DI ───────────────────────────────────────────────────
    name     = di_name if di_name is not None else select_result['best']
    di_ref   = select_result['di_ref'][name]
    di_test  = select_result['di_test'][name]

    all_vals = np.concatenate([di_ref.flatten(), di_test.flatten()])

    # ── threshold range ───────────────────────────────────────────
    lo = T_min if T_min is not None else float(all_vals.min())
    hi = T_max if T_max is not None else float(all_vals.max())
    thresholds = np.linspace(lo, hi, n_steps)

    # ── sweep ─────────────────────────────────────────────────────
    eii_I_curve  = np.array([_eii_I(T,  di_ref)  for T in thresholds])
    eii_II_curve = np.array([_eii_II(T, di_test) for T in thresholds])
    eii_curve    = (w1 * eii_I_curve + w2 * eii_II_curve) / (w1 + w2)

    best_idx = int(np.argmin(eii_curve))
    best_T   = float(thresholds[best_idx])

    # ── print summary ─────────────────────────────────────────────
    print('\n' + '=' * 46)
    print(f'  Threshold optimisation — {name}')
    print('=' * 46)
    print(f'  Weights          w1={w1}  w2={w2}')
    print(f'  Search range     [{lo:.4f}, {hi:.4f}]  '
          f'({n_steps} steps)')
    print(f'  Optimal threshold  T* = {best_T:.4f}')
    print(f'  EII at T*             = {eii_curve[best_idx]:.4f}')
    print(f'  Type I  error at T*   = {eii_I_curve[best_idx]:.4f}')
    print(f'  Type II error at T*   = {eii_II_curve[best_idx]:.4f}')
    print('=' * 46 + '\n')

    return {
        'di_name'     : name,
        'best_T'      : best_T,
        'best_eii'    : float(eii_curve[best_idx]),
        'best_eii_I'  : float(eii_I_curve[best_idx]),
        'best_eii_II' : float(eii_II_curve[best_idx]),
        'w1'          : w1,
        'w2'          : w2,
        'thresholds'  : thresholds,
        'eii_curve'   : eii_curve,
        'eii_I_curve' : eii_I_curve,
        'eii_II_curve': eii_II_curve,
    }
