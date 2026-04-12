# API Reference

## `udwave.compute_DI`

```python
compute_DI(name, ref, test, **kwargs) -> np.ndarray
```

Compute any built-in DI by name.

| Parameter | Type | Description |
|-----------|------|-------------|
| `name` | str | One of `'EMI'`, `'EDR'`, `'IDC'`, `'SDC'`, `'CSDI'`, `'MIEM'` |
| `ref` | `(N, L)` or `(N, L, 2)` | Reference measurements |
| `test` | `(M, L)` or `(M, L, 2)` | Test measurements |
| `**kwargs` | — | Passed to the DI function (see below) |

**Returns** `(N, M)` ndarray of ΔDI values.

### DI-specific kwargs

| DI | Extra kwargs | Default |
|----|-------------|---------|
| `EMI` | `n` — number of FFT bins | `20` |
| `CSDI` | `fs` — sampling frequency (Hz) | `1.0` |
| `MIEM` | `t` — time vector `(L,)` | required |

### Input shapes

| DI type | `ref` / `test` shape |
|---------|----------------------|
| Single-sensor (`EMI`, `EDR`, `IDC`, `SDC`) | `(N, L)` |
| Dual-sensor (`CSDI`, `MIEM`) | `(N, L, 2)` — axis 2 = [sensor1, sensor2] |

`N=1` gives a `(1, M)` output (one-vs-many case).

---

## `udwave.select_best_di`

```python
select_best_di(ref, test, t=None, fs=1.0, n_emi=20,
               custom_dis=None) -> dict
```

Rank all applicable DIs by KDE overlap area between the reference and
test ΔDI distributions. Smaller overlap = better separability.

| Parameter | Type | Description |
|-----------|------|-------------|
| `ref` | `(N, L)` or `(N, L, 2)` | Reference measurements |
| `test` | `(M, L)` or `(M, L, 2)` | Test (damaged) measurements |
| `t` | `(L,)` or None | Time vector — required for MIEM |
| `fs` | float | Sampling frequency for CSDI |
| `n_emi` | int | FFT bins for EMI |
| `custom_dis` | dict `{name: fn}` or None | User-defined DI functions |

**Custom DI function signature:**
```python
def my_di(ref, test) -> np.ndarray:   # returns (N, M)
```

**Returns** dict:

| Key | Type | Description |
|-----|------|-------------|
| `best` | str | Name of best DI |
| `ranking` | list of `(name, score)` | Sorted best → worst |
| `overlap_scores` | dict | `{name: overlap_area}` |
| `di_ref` | dict | `{name: (N,N) matrix}` — ref vs ref |
| `di_test` | dict | `{name: (N,M) matrix}` — ref vs test |

---

## `udwave.optimise_threshold`

```python
optimise_threshold(select_result, w1=0.5, w2=0.5,
                   T_min=None, T_max=None, n_steps=100,
                   di_name=None) -> dict
```

Find the optimal detection threshold by minimising the Error Influence
Index (EII):

$$\text{EII}(T) = \frac{w_1 \cdot \text{EII}_\text{I}(T) + w_2 \cdot \text{EII}_\text{II}(T)}{w_1 + w_2}$$

| Parameter | Type | Description |
|-----------|------|-------------|
| `select_result` | dict | Output of `select_best_di()` |
| `w1` | float | Weight for Type I error (false positive) |
| `w2` | float | Weight for Type II error (false negative) |
| `T_min` | float or None | Lower bound of threshold search range |
| `T_max` | float or None | Upper bound of threshold search range |
| `n_steps` | int | Number of threshold candidates |
| `di_name` | str or None | Override DI (default: `select_result['best']`) |

**Returns** dict:

| Key | Type | Description |
|-----|------|-------------|
| `best_T` | float | Optimal threshold T* |
| `best_eii` | float | EII at T* |
| `best_eii_I` | float | Type I error at T* |
| `best_eii_II` | float | Type II error at T* |
| `thresholds` | `(n_steps,)` | Swept threshold values |
| `eii_curve` | `(n_steps,)` | EII values |
| `eii_I_curve` | `(n_steps,)` | Type I error values |
| `eii_II_curve` | `(n_steps,)` | Type II error values |

---

## `udwave.detect`

```python
detect(ref, unknown, di_name, threshold,
       di_fn=None, **di_kwargs) -> dict
```

Estimate the probability of damage for an unknown-status pipe.

For each of the M unknown measurements, N ΔDI values are computed
(one per reference measurement). The fraction exceeding `threshold`
gives `P(damaged)` for that measurement.

| Parameter | Type | Description |
|-----------|------|-------------|
| `ref` | `(N, L)` or `(N, L, 2)` | Reference (undamaged) measurements |
| `unknown` | `(M, L)` or `(M, L, 2)` | Unknown-status measurements |
| `di_name` | str | DI to use |
| `threshold` | float | Detection threshold T* |
| `di_fn` | callable or None | Custom DI function (overrides `di_name`) |
| `**di_kwargs` | — | Passed to DI function (e.g. `fs=`, `t=`) |

**Returns** dict:

| Key | Type | Description |
|-----|------|-------------|
| `per_measurement` | `(M,)` | P(damaged) per measurement |
| `damage_status` | `(M,)` bool | True = likely damaged |
| `pipe_probability` | float | Overall P(damaged) for the pipe |
| `pipe_status` | str | `'Damaged'` or `'Undamaged'` |
| `di_matrix` | `(N, M)` | Raw ΔDI values |

---

## `udwave.plotting`

| Function | Description |
|----------|-------------|
| `plot_distribution(di_ref, di_test_list, di_name, ...)` | KDE distribution comparison |
| `plot_det(type1_ref, type2_test_list, best_indices, ...)` | DET curves |
| `plot_eii(opt_result, ...)` | EII + error curves |
| `plot_detection(detect_result, ...)` | Per-measurement damage probability bar chart |

All plot functions accept an optional `save_path` argument to save as EPS at 1200 dpi.

---

## `udwave.signal_utils`

| Function | Description |
|----------|-------------|
| `load_folder(folder, start, end, ...)` | Load all CSVs in a folder, extract pulses |
| `load_phase_adjusted(path, start, end)` | Load one CSV, peak-align pulses |
| `load_fixed_window(path, start, end)` | Load one CSV, fixed window |
| `signal_prepare(recordings, s_length)` | Average pulses → `(N, L)` |
| `stack_sensors(s1, s2, s_length)` | Combine two sensor lists → `(N, L, 2)` |
| `find_pulse_starts(trigger, ...)` | Detect pulse start indices |
