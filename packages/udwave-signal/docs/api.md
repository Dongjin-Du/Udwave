# UDwave Signal API

[中文](api.zh-CN.md) · [First trace](../README.md) · [Complete study](../examples/packet_study.py)

This guide describes udwave-signal 0.1.0. Import public names from **udwave_signal**.
Use seconds, Hz, metres and m/s throughout. Index channels and pulses from zero.
Times refer to the acquisition clock unless called delays, which are relative to the corrected launch time.

## 1. Register a measurement

**Trace(time_s, received, *, sent=None, trigger_s=None)** contains one pulse record.
Provide at least three finite real samples on a strictly increasing uniform time axis
(relative sampling tolerance 1e-6). Both channels share that axis and length.
Inputs are copied into immutable float64 vectors. The sampling interval is **dt_s**.
Use a relative clock origin for sub-microsecond work.

**TestSet(sample_id, test_id, mask, traces, *, protocol="default", unit="V")**
represents one complete measurement. Give repeated installations distinct test IDs.
Keep the same sample ID if the specimen and condition are unchanged. The four string
fields are nonempty. Use a meaningful protocol ID to distinguish acquisition settings.
The library cannot verify that two experiments described as identical were physically identical.

- **mask** is a binary N × M matrix, rows transmitters and columns receivers. Every active
  path needs a trace. Inactive paths cannot have dictionary entries.
- **traces** maps **Key(tx, rx, frequency_hz, pulse)** or equivalent tuples to Trace.
  Frequency must be positive and below Nyquist. Arbitrary pulse counts are valid.
- **Group(tx, rx, frequency_hz)** is Key without the pulse number. One configuration
  and calibration target is used per group. For example, (0, 2, 128000) means the
  first transmitter and third receiver at 128 kHz.

For dense acquisitions use **TestSet.from_arrays**. Here a sweep has two transmitters,
three receivers, two frequencies and seven pulses. Only the three active paths are read.

~~~python
import numpy as np
from udwave_signal import TestSet

t = np.arange(1600) * 0.25e-6
# Substitute measured voltages for the shape-only arrays below.
rx = np.zeros((2, 3, 2, 7, len(t)))
tx = np.zeros((2, 2, 7, len(t)))
test = TestSet.from_arrays(
    "A", "run-01", [[1, 0, 1], [0, 1, 0]], time_s=t,
    frequencies_hz=[128000, 160000], received=rx, sent=tx,
    trigger_s=0., protocol="bench-v1", unit="V",
)
assert len(test.traces) == 42
~~~

The final three axes are frequency, pulse and time. The sent channel can have
the same five axes as received or omit the receiver axis. The optional scalar
trigger applies to every record. Use the dictionary input for per-pulse triggers,
ragged sweeps or different clocks across paths.

### Split continuous recordings

**split_train(trace, *, source, search_s, min_height, separation_s, segment_s)**
finds envelope maxima in the sent or crosstalk channel using the absolute search
interval. A positive height floor in channel units and a positive minimum spacing
are required. The segment interval is relative to each maximum and must include
zero. The returned tuple retains the original clocks and sets each trigger_s.
No detections gives an empty tuple. Segments cannot overlap or run off the record.

~~~python
from udwave_signal import split_train
# continuous is a Trace containing a train of excitations.
pulses = split_train(continuous, source="sent", search_s=(0, 0.010),
                     min_height=0.4, separation_s=0.001,
                     segment_s=(-20e-6, 400e-6))
traces = {(0, 0, 128000, p): trace for p, trace in enumerate(pulses)}
~~~

Assign frequencies from the excitation log. With crosstalk, use a validated floor
and spacing to avoid counting echoes as launches. Inspect the trigger list before
continuing. Electromagnetic pickup is a timing proxy. Instrument and cable delays
may require calibration.

## 2. Configure detection

**Settings(search_s, width_s, ...)** uses half-open intervals [start, end).
Detection is confined to the search gate. Extraction has its own width and may
extend beyond the gate, never beyond the recorded data. The gate must cover enough
of the packet for meaningful envelope or correlation scores.

| Setting | Default | Meaning |
| --- | --- | --- |
| search_s | required | Pair of nonnegative delays in seconds, relative to the corrected launch time |
| width_s | required | Full duration of the symmetric extraction interval |
| method | stable | One of the five choices below |
| zero | trigger | trigger takes Trace.trigger_s, manual takes manual_zero_s, sent and crosstalk use the strongest gated envelope peak of the sent and received channel, respectively |
| zero_search_s | None | Absolute gate required only for sent or crosstalk |
| manual_zero_s | None | Absolute timestamp required only for manual |
| offset_s | 0 | Corrected launch time equals the marker **plus** this signed offset |
| zero_min_height | 0 | Minimum launch envelope peak in channel units |
| min_height | 0 | Minimum envelope peak or, for template matching, minimum local demeaned RMS |
| relative_height | 0.15 | Envelope floor as a fraction of the largest gated peak, between 0 and 1. The larger of both floors applies |
| separation_s | width_s / 2 | Minimum spacing between peaks in the same trace |
| tolerance_s | width_s / 4 | Maximum delay deviation for associating a peak to a stable target |
| min_coverage | 0.8 | Required fraction of complete reference measurements with a detection, in (0,1] |
| min_tests | 2 | Required number of distinct complete measurements, at least two |
| fixed_s | None | Required delay for fixed, inside search_s |
| template | None | Odd, nonconstant pulse vector on the trace sampling grid, at least three values |
| min_correlation | 0.7 | Absolute normalized correlation threshold in (0,1] |
| band_hz | None | Optional positive passband below Nyquist. A fourth-order Butterworth prototype is applied forward and backward within the detection gate |

**detect(trace, settings)** returns Detection(zero_s, peaks, status).
Each Peak has delay_s and score. The gated trace is median-centered. An optional
bandpass affects candidates only. Envelope scores are magnitudes of the analytic
signal using a zero-padded Hilbert transform. Template scores use absolute,
locally normalized cross-correlation and full overlap. Supply a template compatible
with any filtering. In noisy data, calibrate a positive absolute floor using
noise-only records. Zero as an absolute floor can admit noise.

| Method | Rule |
| --- | --- |
| stable | Learn a common center from repeated measurements using envelope candidates or, when supplied, a template. Preserve arrival shifts within the gate |
| peak | Strongest qualifying envelope peak in each pulse |
| first | Earliest qualifying envelope peak in each pulse, distinct from a waveform onset |
| template | Best absolute correlation in each pulse, allowing either polarity |
| fixed | Extract at fixed_s without looking for a peak. No inferred arrival, velocity or measured mode match |

### Stability and custom selection

Calibrate on one sample ID before analyzing other specimens. Candidate neighborhoods
are seeded at observed delays and eligible adjacent gap midpoints. At most one
nearby peak per pulse contributes. Each complete measurement supplies its median
delay. The center is their median. Recenter up to 32 times and retain self-consistent
tracks. Nearby proposals favor more distinct measurements and then more pulse
hits. This is a local association heuristic. A wide tolerance may merge overlapping
packets. Review competing tracks and adjust the gate for close arrivals.

The default selector minimizes the sample variance of measurement medians
(ddof=1), after enforcing min_tests and min_coverage. Break ties by greater
coverage, more pulse hits and then earlier delay. A measurement contributes one
hit if at least one of its pulses matches. Missing detections remain in the
denominator. Structural omissions, such as missing paths, instead raise errors.
A repeatable packet still needs independent validation for damage sensitivity.

~~~python
from udwave_signal import Settings, fit

def prefer_earliest(group, eligible):
    return min(eligible, key=lambda track: track.center_s)

cfg = Settings((70e-6, 245e-6), 36e-6, zero="crosstalk",
               zero_search_s=(10e-6, 38e-6), min_height=0.35)
plan = fit(reference_tests, cfg, selector=prefer_earliest)
result = plan.apply(new_tests)
~~~

The callback receives a Group and a nonempty tuple of eligible Track objects,
sorted in default order. Return one of those tracks or None to abstain. Each track
exposes **center_s, variance_s2, std_s, coverage, hits, total, pulse_hits,
test_delays**. The last field contains (test_id, median delay) pairs. Save the
callback source separately if you plan to recalibrate.

## 3. Reuse a calibrated plan

**fit(tests, settings, *, distances_m=None, dispersion=None, mode_tolerance_s=None,
selector=None)** returns a PacketPlan. Settings may be shared or a mapping covering
every Group. The group settings may differ between paths and frequencies.
**plan.groups[group]** is a Selection containing settings, candidates, selected,
center_s, dt_s, distance_m and matches. A missing stable selection stays explicit.

**plan.apply(tests)** returns WaveformSet. Match the mask, protocol, unit, groups
and sampling interval within each group. The number of measurements, pulses and
samples per trace may differ. The stable center stays locked, with arrival_s
measured separately. A target outside the tolerance or extraction interval is
flagged. Peak, first and template methods re-center on each new detection.

**process(tests, settings, ...)** combines fit and apply on one sample for inspection.
For validation, split by independent installations or specimens before calibrating.
**plan.save(path)** writes JSON. **PacketPlan.load(path)** restores the chosen rules
without executing callback code. Replaying a plan does not require original training voltages.

### External dispersion information

**Dispersion(rows)** accepts (mode, frequency_hz, group_velocity_m_s) triples.
**Dispersion.from_csv** reads a long-form exported table. Convert wide or proprietary
SAFEDC or GUIGUW output to one row per branch and frequency first. Use group velocity.
Label distinct branches separately. Quote names containing delimiters.

~~~python
from udwave_signal import Dispersion
table = Dispersion.from_csv("modes.tsv", delimiter="\t", skiprows=1,
    mode="branch", frequency="f", velocity="vg",
    frequency_unit="kHz", velocity_unit="mm/us")
plan = fit(reference_tests, cfg, distances_m={(0, 0): 0.60},
           dispersion=table, mode_tolerance_s=3e-6)
~~~

Default columns are mode, frequency_hz, group_velocity_m_s. The defaults are
comma separation, zero skipped lines, Hz and m/s. Other supported units include
kHz, MHz, km/s and mm/us. Positive distances must cover every active path when
using a dispersion table. Without a table, distances alone provide apparent speeds.
Use the actual propagation length for the candidate path, including any reflection.

**table.match(frequency_hz, distance_m, delay_s, *, tolerance_s)** linearly
interpolates group velocity within each branch, without extrapolation.
The predicted delay is length divided by speed. The signed residual is observed
minus predicted delay. All matches within tolerance are returned, sorted by
absolute residual. **ModeMatch** fields are mode, velocity_m_s, predicted_s and
residual_s. The mode tolerance defaults to the association tolerance. Matching is
performed after timing selection. A match does not identify a unique mode, its
contribution or the cause of stability. The bundled dispersion values are synthetic.

## 4. Exchange time series

**result.records** contains one Waveform per pulse, sorted by test input order
then Key. **result.tests** and **result.plan** retain the raw measurements and rules.
Each row retains sample_id, test_id, key, trace, status, zero_s, center_s,
arrival_s, start, stop, distance_m, velocity_m_s, peaks and matches.
**row.window** is a read-only slice of the original received signal.
**row.time_s** is its time axis relative to the corrected launch.

| Status | Action |
| --- | --- |
| ok | A target was detected and a complete window extracted |
| fixed | A complete manual window was extracted without a detection |
| zero_missing | The launch reference is missing, outside the record or below its floor |
| invalid_gate | The delay gate is incomplete or too short |
| no_packet | No qualifying candidate |
| no_stable_track | No eligible calibration target or the selector abstained |
| target_missing | Other candidates exist but the locked target is absent |
| invalid_window | The extracted interval is incomplete or empty |

A failed window is None. Never turn missing observations into zeros.
**result.matrix(group, drop_failed=False)** returns a two-dimensional array
(pulse records × time samples) and matching (sample_id, test_id, pulse) row IDs.
Unequal lengths and no valid windows raise errors. Specify drop_failed=True
explicitly to exclude failures. Always examine the missing fraction by specimen.

**result.iter_windows()** yields dictionaries, ready for independent Python tools.
Each has sample_id, test_id, tx, rx, frequency_hz, pulse, protocol, unit, status,
zero_s, center_s, arrival_s, start, stop, time_s, received and sent.
The last three are window vectors or None. No pulse averaging occurs here.

### File contract udwave-signal/1

**write_tests(tests, directory)** writes the two UTF-8 input tables.
**read_tests(directory)** returns a tuple of TestSet objects. **result.export(directory)**
writes those same tables and two analysis files. Existing files with the same names
are overwritten. Missing values are empty CSV fields. Use a CSV reader for quoted fields.

| File | Contents |
| --- | --- |
| tests.csv | sample_id, test_id, protocol, unit, mask. The mask is a JSON matrix in one field |
| signals.csv | sample_id, test_id, tx, rx, frequency_hz, pulse, trigger_s, time_s, sent, received. One row per time sample, ordered and contiguous per pulse. Keep trigger_s constant per pulse and either fill or omit sent for the entire pulse |
| windows.csv | Same first six keys, then status, zero_s, center_s, arrival_s, start, stop, distance_m, velocity_m_s, peaks, matches. The last two fields hold JSON arrays |
| plan.json | Schema, reference ID, calibration test IDs, protocol, unit, mask, selector name, group settings, candidate diagnostics, chosen track, distances and optional dispersion data |

Join on the first six signal keys. Within that trace, take the zero-based slice
[start, stop). Subtract zero_s from its time_s values. This reproduces the selected
time series in any language. Preserve IDs as strings, including leading zeros.
For full reproducibility archive the calibration tests separately with write_tests,
the settings, package version and any custom selection code.
