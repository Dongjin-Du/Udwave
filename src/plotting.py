"""
plotting.py
-----------
Visualisation utilities for DI distributions, DET curves, and EII curves.
Figure style matches Du et al. (2024).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy.stats import gaussian_kde
from scipy.integrate import simps
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


# ── distribution ──────────────────────────────────────────────────

def plot_distribution(di_ref, di_test_list, di_name,
                      test_labels=None, save_path=None):
    """
    KDE distribution plot: reference vs one or more test ΔDI distributions.

    Parameters
    ----------
    di_ref       : (N, N) ndarray, reference ΔDI matrix
    di_test_list : list of (N, M) ndarrays
    di_name      : str, x-axis label
    test_labels  : list of str
    save_path    : str or None, saves as EPS if provided
    """
    if test_labels is None:
        test_labels = [f'Test {i+1}' for i in range(len(di_test_list))]

    all_vals = np.concatenate(
        [di_ref.flatten()] + [d.flatten() for d in di_test_list])
    x = np.linspace(all_vals.min(), all_vals.max(), 1000)

    kde_ref   = gaussian_kde(di_ref.flatten())
    kde_tests = [gaussian_kde(d.flatten()) for d in di_test_list]

    fig = plt.figure(figsize=(16, 21))
    gs  = gridspec.GridSpec(2, 1, height_ratios=[1, 1.5], hspace=0.4)

    # top: seaborn KDE
    ax = fig.add_subplot(gs[0])
    sns.kdeplot(di_ref.flatten(), label='Undamaged', cut=0, linewidth=4, ax=ax)
    for lbl, d in zip(test_labels, di_test_list):
        sns.kdeplot(d.flatten(), label=lbl, cut=0, linewidth=4, ax=ax)
    ax.set_xlabel(di_name, fontsize=50)
    ax.set_ylabel('PDF', fontsize=50)
    ax.legend(loc=0, fontsize=30)
    ax.tick_params(axis='x', labelsize=40)
    ax.tick_params(axis='y', labelsize=40)
    ax.text(0.5, -0.25, '(a)', transform=ax.transAxes,
            ha='center', va='top', fontsize=50)

    # bottom: manual KDE + inset
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(x, kde_ref(x), label='Undamaged', linewidth=8)
    for lbl, kde in zip(test_labels, kde_tests):
        ax2.plot(x, kde(x), label=lbl, linewidth=8)
    ax2.set_xlabel(di_name, fontsize=50)
    ax2.set_ylabel('PDF', fontsize=50)
    ax2.tick_params(axis='both', labelsize=40)
    ax2.legend(fontsize=35)
    ax2.text(0.5, -0.2, '(b)', transform=ax2.transAxes,
             ha='center', va='top', fontsize=50)

    peak_x = x[np.argmax(kde_ref(x))]
    span   = (x.max() - x.min()) * 0.15
    axins  = inset_axes(ax2, width='50%', height='50%', loc='center')
    axins.plot(x, kde_ref(x), linewidth=6)
    for kde in kde_tests:
        axins.plot(x, kde(x), linewidth=6)
    axins.set_xlim(peak_x - span, peak_x + span)
    axins.set_xlabel(di_name, fontsize=30)
    axins.set_ylabel('PDF', fontsize=30)
    axins.tick_params(axis='both', labelsize=25)
    axins.legend(['Undamaged'] + test_labels, fontsize=20, loc='upper left')
    mark_inset(ax2, axins, loc1=2, loc2=3, fc='none', ec='0.3')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, format='eps', dpi=1200)
    plt.show()


# ── DET curve ─────────────────────────────────────────────────────

def plot_det(type1_ref, type2_test_list, best_indices,
             labels=None, subplot_tags=None, save_path=None):
    """
    Detection Error Tradeoff (DET) curves.

    Parameters
    ----------
    type1_ref       : list, Type I error curve (x-axis)
    type2_test_list : list of lists, one Type II curve per panel
    best_indices    : list of int
    labels          : list of str
    subplot_tags    : list of str
    save_path       : str or None
    """
    n = len(type2_test_list)
    if labels       is None: labels       = [f'Test {i+1}' for i in range(n)]
    if subplot_tags is None: subplot_tags = [f'({chr(97+i)})' for i in range(n)]

    fig, axs = plt.subplots(1, n, figsize=(10 * n, 10))
    if n == 1: axs = [axs]

    for i, (y, best_idx, lbl) in enumerate(
            zip(type2_test_list, best_indices, labels)):
        ax = axs[i]
        ax.plot(type1_ref, y, label=lbl, linewidth=4)
        ax.scatter(type1_ref[best_idx], y[best_idx],
                   s=100, color='red', label='Best performance')
        ax.set_xlabel('Probability of Type I error',  fontsize=25)
        ax.set_ylabel('Probability of Type II error', fontsize=25)
        ax.legend(fontsize=30)
        ax.tick_params(axis='both', labelsize=20)
        ax.text(0.5, -0.1, subplot_tags[i], transform=ax.transAxes,
                ha='center', va='top', fontsize=30)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, format='eps', dpi=1200)
    plt.show()


# ── EII curve ─────────────────────────────────────────────────────

def plot_eii(opt_result, save_path=None):
    """
    Plot EII, Type I, and Type II error curves from optimise_threshold output.

    Parameters
    ----------
    opt_result : dict returned by optimise_threshold()
    save_path  : str or None
    """
    thresholds = opt_result['thresholds']
    best_T     = opt_result['best_T']
    name       = opt_result['di_name']
    w1         = opt_result['w1']
    w2         = opt_result['w2']

    fig, ax = plt.subplots(figsize=(20, 10))
    ax.plot(thresholds, opt_result['eii_curve'],
            label=f'EII (w\u2081={w1}, w\u2082={w2})',
            color='blue', linewidth=6)
    ax.plot(thresholds, opt_result['eii_I_curve'],
            label='Type I error', color='orange',
            linewidth=4, linestyle='--')
    ax.plot(thresholds, opt_result['eii_II_curve'],
            label='Type II error', color='green',
            linewidth=4, linestyle='--')
    ax.axvline(best_T, color='red', linewidth=4, linestyle=':',
               label=f'Optimal T* = {best_T:.4f}')
    ax.set_xlabel('Threshold (T)', fontsize=40)
    ax.set_ylabel('EII', fontsize=40)
    ax.legend(fontsize=25)
    ax.tick_params(axis='both', labelsize=40)
    ax.set_title(f'EII curve — {name}', fontsize=30)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, format='eps', dpi=1200)
    plt.show()


# ── detection result ──────────────────────────────────────────────

def plot_detection(detect_result, save_path=None):
    """
    Bar chart of per-measurement P(damaged) from detect() output.

    Parameters
    ----------
    detect_result : dict returned by detect()
    save_path     : str or None
    """
    probs  = detect_result['per_measurement']
    T      = detect_result['threshold']
    name   = detect_result['di_name']
    M      = len(probs)

    colors = ['red' if p > 0.5 else 'steelblue' for p in probs]

    fig, ax = plt.subplots(figsize=(max(10, M), 6))
    ax.bar(range(1, M + 1), probs, color=colors, edgecolor='black',
           linewidth=0.8)
    ax.axhline(0.5, color='black', linewidth=2, linestyle='--',
               label='Decision boundary (P=0.5)')
    ax.set_xlabel('Measurement index', fontsize=16)
    ax.set_ylabel('P(damaged)', fontsize=16)
    ax.set_title(f'Damage probability per measurement — {name}  '
                 f'(T*={T:.4f})', fontsize=14)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=13)
    ax.tick_params(axis='both', labelsize=13)

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color='red',      label='Likely damaged'),
        Patch(color='steelblue', label='Likely undamaged'),
        plt.Line2D([0], [0], color='black', linewidth=2,
                   linestyle='--', label='Decision boundary'),
    ], fontsize=13)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, format='eps', dpi=1200)
    plt.show()
