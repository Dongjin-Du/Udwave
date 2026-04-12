"""
select_di.py
------------
Given a reference dataset and a test (damaged) dataset, compute all
applicable DIs and rank them by KDE overlap area.

Smaller overlap → better separability → better DI.

Input rules
-----------
Single-sensor  :  ref / test shape  (N, L)
Dual-sensor    :  ref / test shape  (N, L, 2)

The function auto-detects which DIs are applicable from the input shape.
If input is (N, L)    → evaluates EMI, EDR, IDC, SDC
If input is (N, L, 2) → evaluates EMI, EDR, IDC, SDC (using sensor 0)
                         + CSDI, MIEM

For MIEM a time vector t of shape (L,) must be supplied via the
keyword argument t=...

Usage
-----
    from select_di import select_best_di

    # single-sensor
    result = select_best_di(ref, test)

    # dual-sensor
    result = select_best_di(ref, test, t=t_vector)

    print(result['ranking'])        # DIs ranked best to worst
    print(result['best'])           # name of best DI
    print(result['overlap_scores']) # dict {name: overlap_area}
"""

import numpy as np
from scipy.stats import gaussian_kde
from scipy.integrate import simps

from .damage_indicators import compute_DI


# ── KDE overlap ───────────────────────────────────────────────────

def _overlap_kde(a, b):
    """
    KDE-based overlap area between two distributions.

    Parameters
    ----------
    a, b : 1-D arrays

    Returns
    -------
    float in [0, 1], smaller = better separability
    """
    a = np.asarray(a).flatten()
    b = np.asarray(b).flatten()
    x = np.linspace(min(a.min(), b.min()),
                    max(a.max(), b.max()), 1000)
    kde_a = gaussian_kde(a)(x)
    kde_b = gaussian_kde(b)(x)
    return float(simps(np.minimum(kde_a, kde_b), x))


# ── main function ─────────────────────────────────────────────────

def select_best_di(ref, test, t=None, fs=1.0, n_emi=20, custom_dis=None):
    """
    Rank all applicable DIs by KDE overlap between reference and test
    ΔDI distributions.

    The reference ΔDI distribution p(x) is built from the N×N pairwise
    matrix of ref vs ref.
    The test ΔDI distribution q(x) is built from the N×M pairwise
    matrix of ref vs test.
    Overlap area A = ∫ min(p(x), q(x)) dx.

    Parameters
    ----------
    ref        : ndarray, shape (N, L) or (N, L, 2)
    test       : ndarray, shape (M, L) or (M, L, 2)
    t          : ndarray, shape (L,), time vector — required for MIEM
    fs         : float, sampling frequency for CSDI (default 1.0)
    n_emi      : int, number of FFT bins for EMI (default 20)
    custom_dis : dict, optional — user-defined DI functions of the form
                     {name: fn}
                 where fn(ref, test) -> (N, M) ndarray.
                 The function receives the same ref/test arrays as
                 select_best_di (shape (N,L) or (N,L,2) — your choice).
                 Names must not clash with built-in DI names unless you
                 intentionally want to override them.

                 Example
                 -------
                 def my_di(ref, test):
                     # ref : (N, L), test : (M, L)
                     # returns (N, M)
                     ...

                 result = select_best_di(ref, test,
                                         custom_dis={'MyDI': my_di})

    Returns
    -------
    dict with keys:
        'best'           : str, name of best DI
        'ranking'        : list of (name, overlap_area) sorted best→worst
        'overlap_scores' : dict {name: overlap_area}
        'di_ref'         : dict {name: (N,N) ΔDI matrix, ref vs ref}
        'di_test'        : dict {name: (N,M) ΔDI matrix, ref vs test}
    """
    ref  = np.asarray(ref)
    test = np.asarray(test)

    # ── decide which DIs to evaluate ─────────────────────────────
    dual = ref.ndim == 3 and ref.shape[2] == 2

    single_kwargs = {'EMI': {'n': n_emi}, 'EDR': {}, 'IDC': {}, 'SDC': {}}

    dual_kwargs = {}
    if dual:
        dual_kwargs['CSDI'] = {'fs': fs}
        if t is not None:
            dual_kwargs['MIEM'] = {'t': np.asarray(t)}

    # for single-sensor DIs on dual input, use sensor 0
    ref_1d  = ref[:, :, 0]  if dual else ref
    test_1d = test[:, :, 0] if dual else test

    # ── compute ΔDI matrices ─────────────────────────────────────
    di_ref  = {}
    di_test = {}

    for name, kw in single_kwargs.items():
        di_ref[name]  = compute_DI(name, ref_1d,  ref_1d,  **kw)
        di_test[name] = compute_DI(name, ref_1d,  test_1d, **kw)

    for name, kw in dual_kwargs.items():
        di_ref[name]  = compute_DI(name, ref,  ref,  **kw)
        di_test[name] = compute_DI(name, ref,  test, **kw)

    # ── user-supplied custom DIs ──────────────────────────────────
    if custom_dis:
        for name, fn in custom_dis.items():
            try:
                di_ref[name]  = fn(ref, ref)
                di_test[name] = fn(ref, test)
            except Exception as e:
                print(f'  Warning: custom DI "{name}" failed — {e}')
                continue

    # ── compute overlap scores ────────────────────────────────────
    overlap_scores = {}
    for name in di_ref:
        overlap_scores[name] = _overlap_kde(di_ref[name], di_test[name])

    # ── rank ──────────────────────────────────────────────────────
    ranking = sorted(overlap_scores.items(), key=lambda x: x[1])
    best    = ranking[0][0]

    # ── print summary ─────────────────────────────────────────────
    print('\n' + '=' * 40)
    print(f'  DI selection — overlap scores')
    print('=' * 40)
    print(f'  {"DI":<8}  {"Overlap area":>14}')
    print('-' * 40)
    for name, score in ranking:
        marker = ' ← best' if name == best else ''
        print(f'  {name:<8}  {score:>14.4f}{marker}')
    print('=' * 40 + '\n')

    return {
        'best'          : best,
        'ranking'       : ranking,
        'overlap_scores': overlap_scores,
        'di_ref'        : di_ref,
        'di_test'       : di_test,
    }
