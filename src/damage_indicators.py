"""
damage_indicators.py
--------------------
Compute damage indicator (DI) matrices for ultrasonic guided wave
pitch-catch measurements.

Two input types
---------------
Single-sensor DIs  (EMI, EDR, IDC, SDC)
    ref  : (N, L)     — N reference signals, each of length L
    test : (M, L)     — M test signals
    → returns (N, M)

Dual-sensor DIs  (CSDI, MIEM)
    ref  : (N, L, 2)  — N reference measurements, each a (L, 2) array
    test : (M, L, 2)  — M test measurements
    → returns (N, M)

N=1 is the "one vs many" case; the output is simply (1, M).

References
----------
Du et al. (2024). Selective leaching detection in metal pipes using
ultrasonic guided wave testing.
Welch, P.D. (1967). IEEE Trans. Audio Electroacoust., 15(2), 70-73.
"""

import numpy as np
from scipy import signal as scipy_signal
from scipy.signal import csd, welch
from scipy import fftpack
import cmath
import emd


# ══════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════

def _phase_align(a, b):
    """Align two 1-D signals by their peak locations."""
    d = np.argmax(a) - np.argmax(b)
    if d >= 0:
        return a[d:], b[:len(b) - d]
    else:
        return a[:len(a) + d], b[-d:]


def _cwt(x):
    """Ricker CWT of a 1-D signal, scales 1-20."""
    return np.flipud(scipy_signal.cwt(x, scipy_signal.ricker, np.arange(1, 21)))


def _hht(sig):
    """EMD decomposition → IMFs, shape (n_imfs, L)."""
    return emd.sift.sift(sig).T


def _get_amplitude(t, imf):
    """Instantaneous amplitude of one IMF via Hilbert transform."""
    ht = -fftpack.hilbert(imf)
    amplitude = []
    phase = []
    for n in range(len(imf)):
        c = complex(imf[n], ht[n])
        amplitude.append(abs(c))
        phase.append(cmath.phase(c) + 0.5 * np.pi)
    dimf_y = np.zeros(len(imf))
    dimf_y[:-1] = np.diff(phase)
    if dimf_y[0] < 0:
        dimf_y[0] = dimf_y[1]
    for k in range(1, len(dimf_y) - 1):
        if dimf_y[k] < 0:
            dimf_y[k] = dimf_y[k - 1]
    dimf_y[-1] = dimf_y[-2]
    return np.array(amplitude)


def _ide(sig, t):
    """Instantaneous Dynamic Energy of a 1-D signal."""
    imfs = _hht(sig)
    amp = _get_amplitude(t, imfs[0])
    space = t[3] - t[2]
    R = sum((amp[i] ** 2) / 2 * space for i in range(1, t.shape[0] - 1))
    R += ((amp[0] ** 2 / 2) + (amp[t.shape[0] - 1] ** 2 / 2)) * space / 2
    return R


def _ide_matrix(meas, t):
    """
    Build the n_sen x n_sen IDE cross-matrix for one (L, n_sen) measurement.
    """
    n_sen = meas.shape[1]
    R = np.zeros((n_sen, n_sen))
    for i in range(n_sen):
        for j in range(n_sen):
            e1 = _ide(meas[:, i], t)
            e2 = _ide(meas[:, j], t)
            R[i, j] = (e1 * e2) ** 0.5
    return R


def _gamma(x, y, fs=1.0):
    """Magnitude-squared coherence γ²(f) between two 1-D signals."""
    nperseg = max(len(x) // 2, 4)
    noverlap = nperseg // 2
    _, Sxx = welch(x, fs=fs, nperseg=nperseg, noverlap=noverlap)
    _, Syy = welch(y, fs=fs, nperseg=nperseg, noverlap=noverlap)
    _, Sxy = csd(x, y, fs=fs, nperseg=nperseg, noverlap=noverlap)
    Cxy = np.abs(Sxy) ** 2 / (Sxx * Syy + 1e-12)
    return np.clip(Cxy, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════════
# Single-sensor DI functions  (N, L) x (M, L) → (N, M)
# ══════════════════════════════════════════════════════════════════

def compute_EMI(ref, test, n=20):
    """
    Energy Magnitude Indicator.
    Normalised area under difference of Fourier amplitude spectra.

    Parameters
    ----------
    ref  : (N, L)
    test : (M, L)
    n    : int, number of frequency bins to use

    Returns
    -------
    (N, M) ndarray
    """
    ref  = np.atleast_2d(ref)
    test = np.atleast_2d(test)
    N, M = ref.shape[0], test.shape[0]
    out = np.zeros((N, M))
    for i in range(N):
        r = np.abs(np.fft.fft(ref[i]))
        for j in range(M):
            t = np.abs(np.fft.fft(test[j]))
            out[i, j] = np.sum(np.abs(r[:n] - t[:n])) / (np.sum(r) + 1e-12)
    return out


def compute_EDR(ref, test):
    """
    Energy Deviation Ratio.
    Normalised ratio of CWT energy between test and reference.

    Parameters
    ----------
    ref  : (N, L)
    test : (M, L)

    Returns
    -------
    (N, M) ndarray
    """
    ref  = np.atleast_2d(ref)
    test = np.atleast_2d(test)
    N, M = ref.shape[0], test.shape[0]
    out = np.zeros((N, M))
    for i in range(N):
        u1 = np.sum(np.abs(_cwt(ref[i])))
        for j in range(M):
            u2 = np.sum(np.abs(_cwt(test[j])))
            out[i, j] = abs(1 - u2 / (u1 + 1e-12))
    return out


def compute_IDC(ref, test):
    """
    Instantaneous Deviation Coefficient.
    CWT-domain cross-correlation based indicator.

    Parameters
    ----------
    ref  : (N, L)
    test : (M, L)

    Returns
    -------
    (N, M) ndarray
    """
    ref  = np.atleast_2d(ref)
    test = np.atleast_2d(test)
    N, M = ref.shape[0], test.shape[0]
    out = np.zeros((N, M))
    for i in range(N):
        A = _cwt(ref[i])
        for j in range(M):
            B = _cwt(test[j])
            n_t = A.shape[1]
            rho = [max(np.corrcoef(A[:, k], B[:, l])[0, 1]
                       for l in range(n_t))
                   for k in range(n_t)]
            out[i, j] = 1 - np.mean(rho)
    return out


def compute_SDC(ref, test):
    """
    Signal Difference Coefficient.
    Phase-aligned Pearson correlation based indicator.

    Parameters
    ----------
    ref  : (N, L)
    test : (M, L)

    Returns
    -------
    (N, M) ndarray
    """
    ref  = np.atleast_2d(ref)
    test = np.atleast_2d(test)
    N, M = ref.shape[0], test.shape[0]
    out = np.zeros((N, M))
    for i in range(N):
        for j in range(M):
            r, t = _phase_align(ref[i], test[j])
            sdc_val   = min(1 - np.corrcoef(r, t)[0, 1], 1.0)
            sdc_stand = min(1 - np.corrcoef(r, r)[0, 1], 1.0)
            out[i, j] = abs(sdc_val - sdc_stand)
    return out


# ══════════════════════════════════════════════════════════════════
# Dual-sensor DI functions  (N, L, 2) x (M, L, 2) → (N, M)
# ══════════════════════════════════════════════════════════════════

def compute_CSDI(ref, test, fs=1.0):
    """
    Coherence-Based Signal Deviation Index.
    Normalised RMSD between Welch coherence spectra of two-sensor pairs.

    Parameters
    ----------
    ref  : (N, L, 2)
    test : (M, L, 2)
    fs   : float, sampling frequency (Hz)

    Returns
    -------
    (N, M) ndarray
    """
    ref  = np.atleast_3d(ref)   # ensure (N, L, 2)
    test = np.atleast_3d(test)
    N, M = ref.shape[0], test.shape[0]
    out = np.zeros((N, M))
    for i in range(N):
        g_ref = _gamma(ref[i, :, 0], ref[i, :, 1], fs)
        for j in range(M):
            g_test = _gamma(test[j, :, 0], test[j, :, 1], fs)
            out[i, j] = np.sqrt(
                np.sum((g_ref - g_test) ** 2) /
                (np.sum(g_ref ** 2) + 1e-12)
            )
    return out


def compute_MIEM(ref, test, t):
    """
    Matrix-based Instantaneous Energy Method (MIEM).
    Normalised max deviation between IDE cross-matrices of two-sensor pairs.

    Parameters
    ----------
    ref  : (N, L, 2)
    test : (M, L, 2)
    t    : (L,) time vector

    Returns
    -------
    (N, M) ndarray
    """
    ref  = np.atleast_3d(ref)
    test = np.atleast_3d(test)
    N, M = ref.shape[0], test.shape[0]
    out = np.zeros((N, M))
    for i in range(N):
        mat_ref = _ide_matrix(ref[i], t)
        for j in range(M):
            mat_test = _ide_matrix(test[j], t)
            VS = np.abs(mat_ref - mat_test)
            denom = max(np.max(mat_ref), np.max(mat_test))
            out[i, j] = np.max(VS) / (denom + 1e-12)
    return out


# ══════════════════════════════════════════════════════════════════
# Convenience wrapper
# ══════════════════════════════════════════════════════════════════

SINGLE_SENSOR_DIs = {
    'EMI' : compute_EMI,
    'EDR' : compute_EDR,
    'IDC' : compute_IDC,
    'SDC' : compute_SDC,
}

DUAL_SENSOR_DIs = {
    'CSDI': compute_CSDI,
    'MIEM': compute_MIEM,
}

ALL_DIs = {**SINGLE_SENSOR_DIs, **DUAL_SENSOR_DIs}


def compute_DI(name, ref, test, **kwargs):
    """
    Compute any DI by name.

    Parameters
    ----------
    name : str, one of 'EMI', 'EDR', 'IDC', 'SDC', 'CSDI', 'MIEM'
    ref  : (N, L)    for single-sensor DIs
           (N, L, 2) for dual-sensor DIs
    test : (M, L)    for single-sensor DIs
           (M, L, 2) for dual-sensor DIs
    **kwargs : passed to the DI function (e.g. fs=, t=, n=)

    Returns
    -------
    (N, M) ndarray
    """
    if name not in ALL_DIs:
        raise ValueError(f"Unknown DI '{name}'. "
                         f"Choose from {list(ALL_DIs.keys())}")
    return ALL_DIs[name](ref, test, **kwargs)
