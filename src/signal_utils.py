"""
signal_utils.py
---------------
Utilities for loading and extracting individual ultrasonic pulses
from raw CSV recordings.

CSV format assumed
------------------
- No header row
- Column 0 : trigger / reference channel (used for pulse detection)
- Column 1 : sensor signal
"""

import numpy as np
import pandas as pd
import os


# ── pulse detection ───────────────────────────────────────────────

def _first_start(R, TH):
    for i in range(R.shape[0]):
        if R[i] > TH:
            return i
    return 0


def _total_pulse(R, TH, signal_len):
    RR  = []
    RCR = R.copy()
    C1  = _first_start(RCR, TH)
    while C1 < R.shape[0]:
        C1 = _first_start(RCR, TH)
        RR.append(C1)
        RCR = RCR[C1 + signal_len:]
        if C1 == 0:
            break
    return RR[:-1]


def _sumup(R, SL):
    RR, C = [], 0
    for i in range(len(R)):
        C = R[i] + C
        RR.append(C + i * SL)
    return RR


def find_pulse_starts(trigger, threshold=0.03, signal_len=200):
    """
    Detect start indices of individual pulses in a trigger channel.

    Parameters
    ----------
    trigger    : 1-D array, trigger channel
    threshold  : float, amplitude threshold for pulse detection
    signal_len : int,   minimum samples between pulses

    Returns
    -------
    list of int, pulse start indices
    """
    return _sumup(_total_pulse(np.asarray(trigger), threshold, signal_len),
                  signal_len)


# ── single-file loaders ───────────────────────────────────────────

def load_phase_adjusted(path, start, end, threshold=0.03, signal_len=200):
    """
    Load one CSV, extract pulses, align each pulse to its own peak.

    Returns ndarray of shape (n_pulses, end - start).
    """
    R = np.array(pd.read_csv(path, header=None))
    S = find_pulse_starts(R[:, 0], threshold, signal_len)
    window = end - start
    RR     = np.zeros((len(S), window))
    count  = 0
    for i in S:
        if i < R.shape[0] - end:
            peak = np.argmax(R[i + start:i + end, 1])
            loc  = peak + start
            half = window // 2
            RR[count] = R[i + loc - half:i + loc + half, 1]
            count += 1
    return RR[:count]


def load_fixed_window(path, start, end, threshold=0.03, signal_len=200):
    """
    Load one CSV, extract pulses with a fixed sample window [start, end].

    Returns ndarray of shape (n_pulses, end - start).
    """
    R     = np.array(pd.read_csv(path, header=None))
    S     = find_pulse_starts(R[:, 0], threshold, signal_len)
    RR    = np.zeros((len(S), end - start))
    count = 0
    for i in S:
        if i < R.shape[0] - end:
            RR[count] = R[i + start:i + end, 1]
            count += 1
    return RR[:count]


# ── folder loader ─────────────────────────────────────────────────

def load_folder(folder, start, end, phase_adjust=True,
                threshold=0.03, signal_len=200):
    """
    Load all CSV files in a folder and extract pulses.

    Parameters
    ----------
    folder       : str
    start, end   : int, pulse window sample indices
    phase_adjust : bool, peak-align each pulse (default True)
    threshold    : float, pulse detection threshold
    signal_len   : int,   minimum samples between pulses

    Returns
    -------
    list of (n_pulses, end-start) ndarrays, one per CSV file
    """
    loader = load_phase_adjusted if phase_adjust else load_fixed_window
    result = []
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith('.csv'):
            result.append(
                loader(os.path.join(folder, f), start, end,
                       threshold, signal_len))
    return result


# ── averaging ─────────────────────────────────────────────────────

def signal_prepare(recordings, s_length):
    """
    Average all pulses within each recording.

    Parameters
    ----------
    recordings : list of (n_pulses, s_length) ndarrays
    s_length   : int

    Returns
    -------
    (N, s_length) ndarray — one averaged signal per recording
    """
    out = np.zeros((len(recordings), s_length))
    for i, rec in enumerate(recordings):
        out[i] = np.mean(rec[:, :s_length], axis=0)
    return out


def stack_sensors(sensor1_recordings, sensor2_recordings, s_length):
    """
    Stack two averaged sensor datasets into dual-sensor format.

    Parameters
    ----------
    sensor1_recordings : list of ndarrays  (front sensor)
    sensor2_recordings : list of ndarrays  (back  sensor)
    s_length           : int

    Returns
    -------
    (N, s_length, 2) ndarray
    """
    s1 = signal_prepare(sensor1_recordings, s_length)
    s2 = signal_prepare(sensor2_recordings, s_length)
    N  = min(s1.shape[0], s2.shape[0])
    out = np.zeros((N, s_length, 2))
    out[:, :, 0] = s1[:N]
    out[:, :, 1] = s2[:N]
    return out
