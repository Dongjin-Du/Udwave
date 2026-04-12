"""
detect.py
---------
Given a trained DI and threshold (from select_best_di + optimise_threshold),
assess the damage status of an unknown pipe.

For each of the M unknown test measurements, computes N ΔDI values
(one per reference measurement), then reports:

    - Binary damage status per measurement  DS = H(ΔDI - T)
    - Probability of damage  P(damaged) = fraction of ΔDI values > T
    - Overall pipe-level probability across all M measurements

The probability interpretation follows directly from the EII framework:
rather than a single ΔDI value, we have N pairwise values per measurement,
and the fraction exceeding T is an empirical probability of damage.

Usage
-----
    from detect import detect

    report = detect(
        ref       = ref,           # (N, L) or (N, L, 2)
        unknown   = unknown,       # (M, L) or (M, L, 2)
        di_name   = 'EDR',         # best DI from select_best_di
        threshold = 0.12,          # best_T from optimise_threshold
        di_fn     = None,          # None = use built-in, or pass custom fn
    )

    print(report['pipe_probability'])   # overall P(damaged) for the pipe
    print(report['per_measurement'])    # P(damaged) for each of M measurements
"""

import numpy as np
from .damage_indicators import compute_DI


# ── main function ─────────────────────────────────────────────────

def detect(ref, unknown, di_name, threshold,
           di_fn=None, **di_kwargs):
    """
    Estimate the probability of damage for an unknown-status pipe.

    Parameters
    ----------
    ref       : ndarray, (N, L) or (N, L, 2)
                Reference measurements from a known undamaged pipe.
    unknown   : ndarray, (M, L) or (M, L, 2)
                Measurements from the pipe with unknown damage status.
    di_name   : str
                Name of the DI to use (e.g. 'EDR', 'CSDI').
                Ignored if di_fn is provided.
    threshold : float
                Detection threshold T* (from optimise_threshold).
    di_fn     : callable or None
                Custom DI function with signature fn(ref, test) -> (N, M).
                If None, the built-in DI named di_name is used.
    **di_kwargs
                Extra keyword arguments passed to the DI function
                (e.g. fs=2e6, t=t_vec, n=20).

    Returns
    -------
    dict with keys:
        'di_name'          : str
        'threshold'        : float
        'di_matrix'        : (N, M) ndarray of ΔDI values
        'per_measurement'  : (M,) array, P(damaged) for each measurement
        'damage_status'    : (M,) bool array, True = likely damaged
        'pipe_probability' : float, overall P(damaged) for the pipe
        'pipe_status'      : str, 'Damaged' or 'Undamaged'
    """
    ref     = np.asarray(ref)
    unknown = np.asarray(unknown)

    # ── compute ΔDI matrix (N, M) ────────────────────────────────
    if di_fn is not None:
        di_matrix = di_fn(ref, unknown, **di_kwargs)
    else:
        di_matrix = compute_DI(di_name, ref, unknown, **di_kwargs)

    # di_matrix shape: (N, M)
    # each column j contains N ΔDI values for measurement j
    # P(damaged | measurement j) = fraction of those N values > threshold

    per_measurement = np.mean(di_matrix >= threshold, axis=0)  # (M,)
    damage_status   = per_measurement > 0.5                     # (M,) bool

    # overall pipe probability = mean across all M measurements
    pipe_probability = float(np.mean(per_measurement))
    pipe_status      = 'Damaged' if pipe_probability > 0.5 else 'Undamaged'

    # ── print summary ─────────────────────────────────────────────
    name = di_name if di_fn is None else di_fn.__name__
    print('\n' + '=' * 50)
    print(f'  Damage detection report — {name}')
    print('=' * 50)
    print(f'  Threshold T*           : {threshold:.4f}')
    print(f'  Reference measurements : {ref.shape[0]}')
    print(f'  Unknown measurements   : {unknown.shape[0]}')
    print()
    print(f'  {"Measurement":>13}  {"P(damaged)":>12}  {"Status":>10}')
    print('  ' + '-' * 40)
    for j, (p, ds) in enumerate(zip(per_measurement, damage_status)):
        status = 'Damaged' if ds else 'Undamaged'
        print(f'  {j+1:>13}  {p:>12.4f}  {status:>10}')
    print('  ' + '-' * 40)
    print(f'  {"Overall pipe":>13}  {pipe_probability:>12.4f}  '
          f'{pipe_status:>10}')
    print('=' * 50 + '\n')

    return {
        'di_name'         : name,
        'threshold'       : threshold,
        'di_matrix'       : di_matrix,
        'per_measurement' : per_measurement,
        'damage_status'   : damage_status,
        'pipe_probability': pipe_probability,
        'pipe_status'     : pipe_status,
    }
