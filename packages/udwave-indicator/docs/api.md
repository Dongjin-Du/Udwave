# UDwave Indicator API

[中文](api.zh-CN.md) · [Install and run](../README.md) · [Worked example](../examples/indicator_study.py)

Version 0.1.0. Import public names from **udwave_indicator**. Use one measurement
protocol per matrix. An input represents one observation within a complete
measurement. A pair of observations produces a scalar ΔDI. A matrix cell holds
the distribution of those differences for one ordered pair of sample IDs.

![Synthetic example showing four directional empirical CDFs](distribution-matrix.svg)

## 1. From measurements to inputs

**from_arrays(sample_id, values, *, dt_s, test_ids=None, ...)** returns a tuple of
DIInput objects. Shape is (tests, time) or (tests, channels, time). Set the
sampling interval in seconds. Test IDs default to strings "0", "1", etc.
Additional keywords pass to DIInput.

~~~python
from udwave_indicator import compare, from_arrays

a = from_arrays("A", [[1, -1, 1, -1], [2, -2, 2, -2]], dt_s=0.5e-6)
b = from_arrays("B", [[.75, -.75, .75, -.75]], dt_s=0.5e-6)
d = compare(a + b, "EMI", fit="normal")
print(d["A", "B"].samples)  # [0.25  0.625]
~~~

**DIInput(sample_id, test_id, values, dt_s, item_id="0", protocol="default",
unit="V", groups=(), sources=(), processing="direct", domain="time")** accepts a
vector or matrix, stored as read-only float64 (channels, samples). IDs are nonempty
strings. The key (sample_id, test_id, item_id) must be unique. A sample is a
specimen or condition group, a test is a complete measurement, an item may be one
of its pulses. Domain is time, spectrum or features. Each group is a zero-based
(tx, rx, frequency_hz) triple. Each Origin records tx, rx, frequency_hz, pulse,
start, stop and start_s. Start and stop are zero-based source slice boundaries,
with stop excluded. start_s is the first time relative to launch.

Inputs in one matrix must have matching shape, group order, protocol, unit,
processing, domain and sampling interval (relative tolerance 1e-6). Test counts
may differ. Use distinct protocol IDs for materially different acquisition or
window conventions. The caller remains responsible for physical comparability.

### UDwave Signal and portable dictionaries

Use either form below. The first operates on an existing WaveformSet. The second
reads a directory produced by WaveformSet.export. The indicator package never
imports udwave_signal. See [the bridge example](../examples/signal_bridge.py).

~~~python
from udwave_indicator import prepare, read_windows

chosen = [(0, 0, 128000)]
inputs = prepare(output.iter_windows(), groups=chosen)
inputs_from_disk = prepare(read_windows(folder), groups=chosen)
~~~

**read_windows(directory)** joins tests.csv, signals.csv, windows.csv and plan.json
from schema udwave-signal/1. Each raw pulse must occupy a contiguous block.
It slices the original voltage by [start, stop) and subtracts zero_s from the
time axis. Test IDs retain leading zeros.

**prepare(rows, *, groups=None, pulses="mean", layout="channels", steps=(),
max_lag=0, channel="received", on_failure="raise", processor=None)** consumes
any iterable of dictionaries with the following fields.

| Fields | Contract |
| --- | --- |
| sample_id, test_id, protocol, unit | Nonempty strings |
| tx, rx, pulse, frequency_hz | Nonnegative integer indices and a positive frequency in Hz |
| status | ok or fixed for usable windows. Other statuses are recorded failures |
| received, time_s | Matching finite vectors for successful records. Use uniform relative times in seconds |
| sent, start, stop | Optional sent vector and original sample boundaries. Supply both boundaries or neither |

Use one row per pulse per path and frequency. Select groups in the desired order,
or use the sorted union. Inside one test, selected groups must have the same set of
pulse IDs and sample grids of the same length and spacing. Missing structural keys
or duplicate rows are errors. Give a failed detection its own status row.
When processing multiple files, chain their rows **before** calling prepare.

**Prepared** is an iterable sequence of DIInput objects. Its rejected attribute
lists (sample_id, test_id, group, pulse, status) for every failed source window.
The default raises on a failure. **drop_test** removes the entire measurement.
**drop_pulse** removes that pulse number across all selected groups, dropping the
measurement if nothing remains. If all measurements fail, processing stops.
Audit failures by specimen before interpreting the remaining distribution.
Keep the Prepared object when passing inputs to compare so its rejection log survives.

### Built-in preparation

The selected channel is received or sent. An incomplete sent channel is unavailable.
Operations run in the following order.

| Stage | Choices and effect |
| --- | --- |
| Pulse reduction | mean, median, trimmed_mean (10% each tail), rms, first, last. Produce one row per group |
| Pulse alignment | aligned_mean needs a positive integer max_lag below half the trace length. Integer cross-correlation against the first pulse estimates a shared lag across channels. Crop max_lag samples at each end. No alignment between tests |
| Retaining pulses | each emits one item per pulse. stack flattens groups then pulses into matrix rows and requires matching pulse IDs across tests |
| Ordered steps | demean, detrend, hann, hamming, blackman, tukey, envelope, zscore, rms_normalize, peak_normalize, diff, rectify, spectrum, power |
| Layout | channels keeps rows separate. concat joins rows end to end in group order for a sweep or custom feature |

Steps operate along each row. Spectrum is one-sided absolute FFT and power its
square. Either must come last and is reserved for a custom DI. Normalization
can erase real amplitude loss. Concatenation introduces artificial boundaries.
Check both against the physical meaning of your metric.

### Custom preparation

Pass a function or callable object as processor. It replaces the built-in channel,
pulse, layout and step options. Use groups and on_failure as usual.
Measurement holds **received, sent, time_s** as (groups, pulses, samples)
arrays, plus groups, pulses, dt_s, sample_id, test_id, protocol, unit and sources.
sent is None unless all selected pulses have a sent channel.

~~~python
def custom(m):
    return m.item(m.received.mean(axis=1), processing="my-average-v1")

inputs = prepare(rows, processor=custom)
~~~

Return one DIInput or an iterable with unique item IDs. **m.item(values, *,
item_id="0", processing="custom", pulse=None, dt_s=None, domain="time")**
retains the measurement identity and provenance. Supply pulse to select one
source pulse across groups. If resampling, update dt_s. Custom code may use
features or spectra, but must return finite real matrices of compatible shape.

## 2. Built-in differences

Use compare(inputs, "EMI") or configure an **Indicator** and call it on two
DIInput objects. Built-ins require the time domain. Each feature is computed
once per input per matrix and reused across requested pairs. R denotes reference,
T denotes test. The conventions below document practical choices where the
selective-leaching study leaves implementation details open.

| Indicator | Required rows | Definition |
| --- | --- | --- |
| EMI | 1 | Eq. 9. Sum of absolute differences of complex one-sided FFT coefficients divided by the sum of reference magnitudes. Set emi_mode="magnitude" to compare magnitudes instead |
| EDR | 1 | Eq. 11. Absolute difference between total absolute CWT coefficients divided by the **test** total |
| IDC | 1 | Eq. 12. For each reference CWT time column take the largest Pearson correlation with any test column. Subtract the mean of these maxima from one |
| SC | 1 | Eq. 13. By default use one minus Pearson correlation. The description and the displayed normalization admit different readings. sc_mode="literal" uses 1/σR² − corr(R,T)/(σR σT) with population standard deviations. That option is scale dependent and may be negative |
| MIEM | 2 or more | Eqs. 14–16. First empirical mode from PyEMD, Hilbert envelope squared integrated by the trapezoid rule in seconds, outer product of the energy vector, maximum absolute matrix difference divided by the larger matrix maximum |
| CSDI | 2 | Eqs. 17–18. Estimate magnitude-squared coherence using Hann-windowed Welch segments, then divide the Euclidean norm of the spectral difference by the reference norm |

**Indicator(name, *, ...)** accepts the following options by keyword.
EMI and CSDI use all one-sided bins by default, including DC. Select a closed
band with band_hz. EDR and IDC use PyWavelets with scales 1 through 40 and the
real Morlet wavelet "morl" by default. CWT precision is explicitly 10 for consistency
with older PyWavelets releases. Choose precision=12 for a finer wavelet grid if the
installed version supports this parameter (range 8–20). Choose wavelet and scales explicitly for
other setups. IDC requires real columns and processes up to block_size=256
reference columns at once. MIEM needs distinct paths. CSDI needs simultaneous
channels, a matching frequency and synchronized time origins. Direct array
users must establish synchrony. Welch defaults are nperseg=min(256, N//2),
noverlap=nperseg//2 and nfft=nperseg. At least two segments are required.

~~~python
from udwave_indicator import Indicator

emi = Indicator("EMI", band_hz=(0, 256000))
csdi = Indicator("CSDI", nperseg=47, noverlap=23, nfft=512,
                 band_hz=(115000, 141000))
~~~

These are the frequency ranges and Welch parameters described for the 90-point
study window. The example uses a synthetic acquisition. No setting guarantees
reproduction of an experimental result. Undefined quantities such as a zero
denominator, a constant correlation input, no extractable IMF or a zero-power
coherence bin raise errors instead of silently changing the observation count.

## 3. Ordered pair construction and custom metrics

**compare(inputs, indicator=None, ...)** returns a lazy **DIMatrix**.
Index with **d[reference_id, test_id]** to evaluate one Cell. Use d.ids, d.shape,
d.compute() for all cells, d.compute(keys) for a subset and d.clear() to release
cached features and cells. Treat a matrix configuration as fixed. Construct another
matrix when changing a callback or its parameters.

| Option | Behavior |
| --- | --- |
| pairing="cartesian" | Every left item with every right item. "matched" keeps equal test IDs only, including all item pairs within matched tests. A function (left, right) may return distinct zero-based index pairs |
| self_pairs="all" | Include same-test comparisons and both directions. "exclude" removes every pair from the same complete test. "unique" keeps one orientation of distinct tests in first-seen order |
| symmetric=False | Only declare true for symmetric custom indicators. Of the built-ins only MIEM and default SC allow unique. A custom pairing policy must supply the orientation to retain |
| weights="measurement" | Each ordered pair of complete tests has the same total mass before any batch multipliers. "uniform" gives each output value equal mass. A callable (reference, test) returns a nonnegative raw weight |
| name | Required for custom metrics, automatically derived for built-ins |

Self-pair exclusions apply on diagonal cells only. Distinct records with equal
values always remain distinct. Combining matched and exclude on a diagonal leaves
no pairs and raises an error. Use keys to request meaningful cells.
For 4 and 3 tests, each with 7 pulses, mean produces 12 A/B samples and each
produces 588. They share data. Split by specimen or installation **before**
pairing or learning a window. A row count is not an independent sample size.

### Scalar and batch callbacks

~~~python
import numpy as np
from udwave_indicator import Batch, compare

def peak_gap(ref, test):
    return np.max(np.abs(ref.values - test.values))

def vectorized(left, right, indices):
    values = [peak_gap(left[i], right[j]) for i, j in indices]
    return Batch(values, indices)

scalar = compare(a + b, peak_gap, name="peak-gap", symmetric=True)
batch = compare(a + b, name="batch-gap", batch=vectorized)
np.testing.assert_allclose(scalar["A","B"].samples, batch["A","B"].samples)
~~~

A scalar callback returns one finite real number. A batch callback receives
two tuples of DIInput and the allowed index pairs. Return **Batch(samples,
indices, weights=None)** with one allowed index pair per finite sample.
A pair can recur when producing several values. Optional weights multiply
the base weights before renormalization. A distribution without traceable
samples cannot reconstruct the required sample matrix.

## 4. Distributions and decisions

**Cell** exposes indicator, reference_id, test_id, samples, sample_weight, pairs,
empirical, fit, fitted and rejected. samples and sample_weight are read-only.
Each Pair has reference and test inputs, with their source indices. The test_id
on Cell is the test-side **sample** ID. Use pair.test.test_id for an installation.

The weighted Empirical object exposes support, mass, cdf(x), cdf_left(x), pmf(x),
ppf(q) and rvs(size, seed=...). ppf is the lower inverse CDF, including at a
jump. Repeated values combine only in this probability representation.

**fit_distribution(samples, method="empirical", *, sample_weight=None,
candidates=("normal","lognormal","gamma","weibull"), bins=16)** returns
FitResult(model, family, divergence, skipped, bins). In compare, use **fit**
for the method. Raw observations and the empirical distribution are retained.

- empirical leaves fitted as None. normal uses weighted maximum likelihood.
  lognormal, gamma and weibull use weighted maximum likelihood at zero location
  and require strictly positive observations. No offset is silently added.
- kde uses Gaussian kernels with Scott bandwidth. histogram fits a piecewise
  uniform density. The Gaussian models may assign mass to negative values.
  Check whether that is acceptable. Constant samples produce a point mass
  when a built-in fit is requested.
- auto compares candidates using Jensen–Shannon divergence in bits. Common
  equal-width bins span the observations, with explicit lower and upper tail
  probabilities. Inapplicable candidates are recorded in skipped. The minimum
  wins, with input order breaking ties. This is an in-sample diagnostic,
  sensitive to bin count. Including histogram among the candidates can give
  it a near-zero score by construction.
- A custom fitter receives (samples, normalized_weights) and returns a model
  with a vectorized cdf. For fitted downstream decisions also provide ppf and,
  for Bayes, a density or mass function, preferably logpdf or logpmf. Use
  cdf_left for a discrete upper-inclusive decision boundary. Validate any
  model family and support against independent data.

**cell.evidence()** returns a dictionary with samples, sample_weight, fitted
and metadata, suitable for the decision prototype's Evidence(**cell.evidence()).
The metadata includes source IDs, directed pairs, fit family and failed windows.
DeciPath is not required to use this package. Observation weights are unrelated
to decision costs.

**d.to_csv(path, keys=None)** writes all ordered cells or an explicit subset
to a UTF-8 CSV with BOM, overwriting the chosen file. Every row represents one
sample and its normalized mass. It includes both sample IDs, both measurement
IDs, item IDs, protocol, unit, sampling interval, processing and source records,
pair policy, domain, callback and indicator settings, fit family and diagnostics.
Nested values are JSON. Archive the rejected log, raw measurements, calibration
plan, callback code, fit options and software versions separately. CSV does
not contain executable models or the raw voltages.
