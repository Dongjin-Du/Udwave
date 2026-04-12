"""
test_udwave.py
--------------
Basic unit tests for udwave.
Run with:  pytest tests/test_udwave.py -v
"""

import numpy as np
import pytest
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from udwave.damage_indicators import (
    compute_EMI, compute_EDR, compute_IDC, compute_SDC,
    compute_CSDI, compute_DI, ALL_DIs
)
from udwave.select_di          import select_best_di
from udwave.optimise_threshold import optimise_threshold
from udwave.detect             import detect

rng = np.random.default_rng(42)
L, N, M = 90, 5, 4


# ── fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def single_data():
    ref  = rng.standard_normal((N, L))
    test = rng.standard_normal((M, L)) + 0.5
    return ref, test


@pytest.fixture
def dual_data():
    ref  = rng.standard_normal((N, L, 2))
    test = rng.standard_normal((M, L, 2)) + 0.5
    t    = np.arange(L) * (1 / 2e6)
    return ref, test, t


# ── shape tests ───────────────────────────────────────────────────

def test_emi_shape(single_data):
    ref, test = single_data
    assert compute_EMI(ref, test).shape == (N, M)


def test_edr_shape(single_data):
    ref, test = single_data
    assert compute_EDR(ref, test).shape == (N, M)


def test_sdc_shape(single_data):
    ref, test = single_data
    assert compute_SDC(ref, test).shape == (N, M)


def test_csdi_shape(dual_data):
    ref, test, _ = dual_data
    assert compute_CSDI(ref, test).shape == (N, M)


def test_one_vs_many_shape(single_data):
    """N=1 should give (1, M)."""
    ref, test = single_data
    assert compute_EMI(ref[:1], test).shape == (1, M)


def test_compute_di_dispatch(single_data):
    ref, test = single_data
    for name in ['EMI', 'EDR', 'SDC']:
        out = compute_DI(name, ref, test)
        assert out.shape == (N, M), f'{name} shape mismatch'


def test_unknown_di_raises(single_data):
    ref, test = single_data
    with pytest.raises(ValueError):
        compute_DI('BOGUS', ref, test)


# ── non-negativity ────────────────────────────────────────────────

@pytest.mark.parametrize('name', ['EMI', 'EDR', 'SDC'])
def test_non_negative(name, single_data):
    ref, test = single_data
    assert np.all(compute_DI(name, ref, test) >= 0)


def test_csdi_non_negative(dual_data):
    ref, test, _ = dual_data
    assert np.all(compute_CSDI(ref, test) >= 0)


# ── self-comparison ───────────────────────────────────────────────

def test_edr_self_zero(single_data):
    """EDR of a signal against itself should be ~0."""
    ref, _ = single_data
    out = compute_EDR(ref[:1], ref[:1])
    assert float(out[0, 0]) < 1e-6


# ── select_best_di ────────────────────────────────────────────────

def test_select_returns_best(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    assert 'best' in result
    assert result['best'] in ALL_DIs
    assert len(result['ranking']) >= 1


def test_select_overlap_in_range(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    for score in result['overlap_scores'].values():
        assert 0.0 <= score <= 1.0


def test_select_custom_di(single_data):
    ref, test = single_data

    def my_di(r, t):
        return np.abs(np.mean(r, axis=1, keepdims=True) -
                      np.mean(t, axis=1, keepdims=True).T)

    result = select_best_di(ref, test, custom_dis={'MyDI': my_di})
    assert 'MyDI' in result['overlap_scores']


# ── optimise_threshold ────────────────────────────────────────────

def test_optimise_returns_threshold(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    opt    = optimise_threshold(result, w1=0.5, w2=0.5)
    assert 'best_T' in opt
    assert 0.0 <= opt['best_eii'] <= 1.0


def test_optimise_custom_range(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    opt    = optimise_threshold(result, T_min=0.0, T_max=0.5, n_steps=50)
    assert opt['best_T'] <= 0.5


# ── detect ────────────────────────────────────────────────────────

def test_detect_shape(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    opt    = optimise_threshold(result)
    report = detect(ref, test, di_name=result['best'],
                    threshold=opt['best_T'])
    assert report['per_measurement'].shape == (M,)
    assert len(report['damage_status']) == M


def test_detect_probability_range(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    opt    = optimise_threshold(result)
    report = detect(ref, test, di_name=result['best'],
                    threshold=opt['best_T'])
    assert all(0.0 <= p <= 1.0 for p in report['per_measurement'])
    assert 0.0 <= report['pipe_probability'] <= 1.0


def test_detect_pipe_status_string(single_data):
    ref, test = single_data
    result = select_best_di(ref, test)
    opt    = optimise_threshold(result)
    report = detect(ref, test, di_name=result['best'],
                    threshold=opt['best_T'])
    assert report['pipe_status'] in ('Damaged', 'Undamaged')
