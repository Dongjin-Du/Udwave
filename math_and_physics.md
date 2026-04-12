# udwave — Mathematical and Physical Foundations

This document provides a detailed account of the physics of ultrasonic
guided wave damage detection and the mathematics underlying every
component of the `udwave` toolkit.

---

## 1. Physical background

### 1.1 Ultrasonic guided waves in pipes

In a pitch-catch test, an actuator generates a broadband ultrasonic
pulse that propagates along the pipe wall as a guided wave. The wave
travels through the pipe material and is recorded by a sensor at a
different location. Because a broadband source simultaneously excites
all guided wave modes whose dispersion curves fall within the excitation
bandwidth, the measured time-domain signal is a superposition of
multiple propagating modes, each with its own phase velocity and
dispersion characteristics.

### 1.2 Wave–damage interaction

When the propagating wave encounters a damaged region, three physical
mechanisms alter the received signal.

**Reflection.** The acoustic impedance of a material is

$$Z = \rho c$$

where $\rho$ is the material density and $c$ is the phase velocity of
the wave. Leaching damage reduces both $\rho$ and $c$ in the corroded
region, so the local impedance $Z_d$ is lower than the intact impedance
$Z_0$. At the boundary between intact and damaged material, the fraction
of wave energy that is reflected is

$$R = \frac{Z_0 - Z_d}{Z_0 + Z_d}$$

This reflected energy does not reach the sensor, reducing the amplitude
of the received signal.

**Mode conversion.** At a structural discontinuity, the boundary
conditions of displacement and stress continuity cause the incident
modal energy to be redistributed among other admissible guided wave
modes. These redistributed modes have different phase velocities and
dispersion characteristics, altering the waveform shape even when the
total elastic energy is conserved.

**Scattering.** Leaching changes the elastic modulus of the material.
The spatial variation in elastic properties scatters wave energy in all
directions, reducing the coherent energy arriving at the sensor and
broadening the received pulse.

All three mechanisms together cause changes in **wave energy**,
**wave shape**, and **frequency content** of the received signal.
The damage indicators in `udwave` quantify these changes in different
domains.

---

## 2. Signal acquisition and processing

### 2.1 Pulse detection

The raw CSV recording contains a trigger channel and a sensor channel
sampled at fixed time intervals. Individual ultrasonic pulses are
detected in the trigger channel by a threshold crossing algorithm.
Starting from the first sample exceeding threshold $\theta = 0.03$, the
algorithm advances by a minimum inter-pulse gap of 200 samples to find
each subsequent pulse start index $s_k$.

### 2.2 Phase alignment

For each detected pulse, the window $[s_k + \text{start},\;
s_k + \text{end}]$ is extracted. Phase-adjusted extraction shifts this
window so that the peak of the pulse is always centred:

$$\text{LOC} = \arg\max_{j \in [\text{start},\,\text{end}]} x[s_k + j]$$

$$\text{extracted signal} = x\!\left[s_k + \text{LOC} - \tfrac{W}{2}
\;:\; s_k + \text{LOC} + \tfrac{W}{2}\right]$$

where $W = \text{end} - \text{start}$ is the window length.

### 2.3 Signal averaging

Repeated pulses within one recording are averaged sample-by-sample to
reduce measurement noise:

$$\bar{x}[j] = \frac{1}{P} \sum_{p=1}^{P} x_p[j], \quad j = 1, \ldots, L$$

where $P$ is the number of pulses in the recording and $L$ is the window
length. The averaged signal $\bar{x}$ is the input to all damage
indicators.

---

## 3. Damage indicators

All damage indicators follow the same framework. Let $x_r[t]$ denote
the $i$-th reference signal from the undamaged pipe and $x_t[t]$ the
$j$-th signal from the test pipe. The damage indicator quantifies the
difference between the two signals as a scalar $\Delta DI(i,j) \geq 0$.
Damage status is then determined by comparing $\Delta DI$ against a
threshold $T$:

$$DS = H(\Delta DI - T)$$

where $H$ is the Heaviside step function. $DS = 1$ (damaged) when
$\Delta DI > T$, and $DS = 0$ (undamaged) otherwise.

### 3.1 Energy Magnitude Indicator (EMI)

**Physical basis.** Damage reduces the mechanical energy reaching the
sensor. This energy loss is visible as a reduction in the area under the
Fourier amplitude spectrum.

**Mathematics.** The Discrete Fourier Transform (DFT) of the reference
signal $x_r$ is $X_r[f_k]$ and of the test signal $x_t$ is $X_t[f_k]$,
where $k$ indexes frequency. $\Delta DI$ is the normalised absolute
difference of the two amplitude spectra:

$$\Delta DI_{\text{EMI}}(i,j) = \frac{\displaystyle\sum_{k=1}^{n}
\bigl|\,|X_r[f_k]| - |X_t[f_k]|\,\bigr|}
{\displaystyle\sum_{k=1}^{n} |X_r[f_k]|}$$

where $n$ is the number of frequency bins below the cut-off frequency.
A value of zero indicates identical spectra; larger values indicate
greater energy deviation.

### 3.2 Energy Deviation Ratio (EDR)

**Physical basis.** Unlike the Fourier transform, the Continuous
Wavelet Transform (CWT) captures time-varying frequency content,
making it sensitive to localised energy changes caused by damage.

**Mathematics.** The CWT of a signal $x(t)$ with mother wavelet
$\varphi$ is

$$X_w(a, b) = \frac{1}{|a|^{0.5}}
\int_{-\infty}^{\infty} x(t)\,
\overline{\varphi}\!\left(\frac{t-b}{a}\right) dt$$

where $a$ is the scale parameter and $b$ is the translation parameter.
Using $n$ scales and $m$ translations gives an $n \times m$ CWT matrix.
Let $R_{ij}$ and $T_{ij}$ denote the CWT matrices of the reference and
test signals respectively. $\Delta DI$ is the normalised difference of
their total absolute energy:

$$\Delta DI_{\text{EDR}}(i,j) =
\left|\frac{\displaystyle\sum_{i=1}^{n}\sum_{j=1}^{m}|T_{ij}|
- \displaystyle\sum_{i=1}^{n}\sum_{j=1}^{m}|R_{ij}|}
{\displaystyle\sum_{i=1}^{n}\sum_{j=1}^{m}|T_{ij}|}\right|$$

### 3.3 Image Difference Coefficient (IDC)

**Physical basis.** Damage changes the wave shape across different time
windows. Each column of the CWT matrix represents the wavelet
decomposition at a specific translation (time), so comparing columns
between reference and test quantifies localised shape changes.

**Mathematics.** Let $R_i$ denote the $i$-th column of the reference
CWT matrix and $T_j$ the $j$-th column of the test CWT matrix. The
Pearson correlation coefficient between column $i$ of the reference and
the most correlated column in the test matrix is

$$\rho_i = \max_{j=1,\ldots,N} \rho(R_i, T_j)$$

$\Delta DI$ is then defined as one minus the mean of these maximum
correlations across all $N$ time windows:

$$\Delta DI_{\text{IDC}}(i,j) = 1 - \frac{1}{N}
\sum_{i=1}^{N} \max_{j=1:N}\, \rho(R_i, T_j)$$

A value of zero means the test CWT structure is identical to the
reference; larger values indicate greater shape deviation.

### 3.4 Signal Difference Coefficient (SDC)

**Physical basis.** The Pearson correlation coefficient measures wave
shape similarity independently of amplitude, making it sensitive to
damage-induced shape changes while being invariant to simple amplitude
scaling.

**Mathematics.** After phase alignment of the two signals, $\Delta DI$
is the absolute difference between the self-correlation of the reference
and the cross-correlation between reference and test:

$$\Delta DI_{\text{SDC}}(i,j) =
\left|\frac{\text{corr}(x_r, x_r)}{\sigma_r \sigma_r}
- \frac{\text{corr}(x_r, x_t)}{\sigma_r \sigma_t}\right|$$

where $\sigma$ denotes standard deviation and $\text{corr}$ is the
unnormalised correlation. Since $\text{corr}(x_r, x_r)/\sigma_r^2 = 1$,
this simplifies to $\Delta DI_{\text{SDC}} = |1 - \rho(x_r, x_t)|$
after phase alignment, with $\rho$ the Pearson coefficient. The
self-comparison term anchors the baseline at zero for identical signals.

### 3.5 Coherence-Based Signal Deviation Index (CSDI)

**Physical basis.** The magnitude-squared coherence measures the linear
dependence between two simultaneously recorded sensor signals across
frequency. Damage along the wave path disrupts the causal relationship
between the two sensors, reducing coherence at damage-sensitive
frequencies. CSDI quantifies how much the coherence spectrum of a test
measurement deviates from that of a reference measurement.

**Mathematics.** For a signal pair $(x, y)$, the magnitude-squared
coherence is estimated via Welch's averaged periodogram method:

$$\gamma^2[f] = \frac{|S_{xy}[f]|^2}{S_{xx}[f] \cdot S_{yy}[f]}$$

where $S_{xy}[f]$ is the cross-power spectral density and $S_{xx}[f]$,
$S_{yy}[f]$ are the auto-power spectral densities, estimated by
averaging over overlapping windowed segments. $\gamma^2[f] \in [0,1]$.

Let $\gamma^2_r[f_k]$ be the coherence of the $i$-th reference pair and
$\gamma^2_t[f_k]$ be the coherence of the $j$-th test pair. $\Delta DI$
is the normalised root mean square deviation between the two coherence
spectra:

$$\Delta DI_{\text{CSDI}}(i,j) = \sqrt{
\frac{\displaystyle\sum_{k=1}^{n}
\bigl(\gamma^2_r[f_k] - \gamma^2_t[f_k]\bigr)^2}
{\displaystyle\sum_{k=1}^{n} \bigl(\gamma^2_r[f_k]\bigr)^2}}$$

Normalisation by the reference coherence energy ensures invariance to
absolute coherence level, analogous to the normalisation used in EMI
and EDR.

**Reference:** Welch, P.D. (1967). *IEEE Trans. Audio Electroacoust.*,
15(2), 70–73. Michaels & Michaels (2007). *Wave Motion*, 44, 482–492.

### 3.6 Maximum of Instantaneous Energy Matrix (MIEM)

**Physical basis.** The Hilbert-Huang Transform (HHT) provides a
data-adaptive time-frequency decomposition via Empirical Mode
Decomposition (EMD) followed by the Hilbert Transform. Unlike the
Fourier or wavelet transforms, EMD makes no assumption about the
stationarity or linearity of the signal, making it particularly suited
to the non-stationary ultrasonic waveforms. MIEM uses instantaneous
energy from two or more sensor locations simultaneously, capturing
spatially distributed damage information.

**Mathematics.** Each signal $x_i(t)$ is decomposed by EMD into
Intrinsic Mode Functions (IMFs). The first IMF captures the
highest-frequency component. The Hilbert Transform is applied to the
first IMF to obtain the instantaneous amplitude $A_i(t)$. The
Instantaneous Energy Integral (IEI) for signal $i$ is

$$\text{IEI}_i = \int_0^{t_{\max}} A_i(t)^2 \, dt$$

discretised via the trapezoidal rule. Using $n_{sen}$ sensor signals,
the Instantaneous Energy Matrix (IEM) is an $n_{sen} \times n_{sen}$
matrix whose $(i,j)$-th element is the geometric mean of the two IEIs:

$$\text{IEM}(i,j) = \sqrt{\text{IEI}_i \times \text{IEI}_j}$$

Let $\text{IEM}_r$ and $\text{IEM}_t$ denote the energy matrices of the
reference and test measurements respectively. $\Delta DI$ is the
normalised maximum absolute difference between corresponding elements:

$$\Delta DI_{\text{MIEM}}(i,j) =
\frac{\max_{p,q}\,|\text{IEM}_r(p,q) - \text{IEM}_t(p,q)|}
{\max\!\bigl(\max(\text{IEM}_r),\, \max(\text{IEM}_t)\bigr)}$$

The normalisation ensures $\Delta DI_{\text{MIEM}} \in [0,1]$.

---

## 4. Input data structures

All DIs share a unified pairwise computation model.

| DI | Sensors | Input per measurement | Extra parameters |
|----|---------|----------------------|-----------------|
| EMI | 1 | $(L,)$ | `n` — FFT bins |
| EDR | 1 | $(L,)$ | — |
| IDC | 1 | $(L,)$ | — |
| SDC | 1 | $(L,)$ | — |
| CSDI | 2 | $(L, 2)$ — axis 1 = sensors | `fs` — sampling frequency |
| MIEM | 2 | $(L, 2)$ — axis 1 = sensors | `t` — time vector $(L,)$ |

Given $N$ reference measurements and $M$ test measurements, any DI
produces an $(N, M)$ matrix where element $(i,j) = \Delta DI(i,j)$.
Setting $N=1$ gives the one-vs-many case.

---

## 5. DI selection via distribution overlap

### 5.1 Motivation

Due to NDE test variability (measurement noise, transducer attachment
variability), $\Delta DI$ is non-zero even for an undamaged pipe. Both
the reference distribution $p(x)$ and the test distribution $q(x)$ are
therefore probability distributions over positive reals, and they may
overlap. A DI with large overlap is a poor discriminator; one with small
overlap separates the two conditions well.

### 5.2 ΔDI distributions

The reference distribution $p(x)$ is approximated from the $N \times N$
pairwise matrix of reference vs reference $\Delta DI$ values:

$$\Delta DI_{R}(i,j) = \Delta DI(x_{r,i},\, x_{r,j}),
\quad i,j = 1,\ldots,N$$

The test distribution $q(x)$ is approximated from the $N \times M$
pairwise matrix of reference vs test:

$$\Delta DI_{T}(i,j) = \Delta DI(x_{r,i},\, x_{t,j}),
\quad i = 1,\ldots,N;\; j = 1,\ldots,M$$

### 5.3 Overlap area

Kernel Density Estimation (KDE) with a Gaussian kernel is applied to
both sets of values to obtain smooth density estimates $\hat{p}(x)$ and
$\hat{q}(x)$. The overlap area is

$$A = \int_0^{\infty} \min\!\bigl(\hat{p}(x),\, \hat{q}(x)\bigr)\, dx$$

computed numerically by Simpson's rule on a 1000-point grid spanning
the full range of observed values. The DI with the smallest $A$ is
selected as the best DI.

---

## 6. Threshold optimisation via EII

### 6.1 Error types

For a given threshold $T$ and damage indicator:

- **Type I error (false positive):** the pipe is undamaged but
  $\Delta DI > T$. Probability:
  $$\text{EII}_\text{I}(T) = P(\Delta DI_R \geq T)
  \approx \frac{1}{N^2}\sum_{i,j} \mathbf{1}[\Delta DI_R(i,j) \geq T]$$

- **Type II error (false negative):** the pipe is damaged but
  $\Delta DI < T$. Probability:
  $$\text{EII}_\text{II}(T) = P(\Delta DI_T < T)
  \approx \frac{1}{NM}\sum_{i,j} \mathbf{1}[\Delta DI_T(i,j) < T]$$

### 6.2 Error Influence Index

The EII is a weighted sum of the two error probabilities:

$$\text{EII}(T) = \frac{w_1 \cdot \text{EII}_\text{I}(T)
+ w_2 \cdot \text{EII}_\text{II}(T)}{w_1 + w_2}$$

where $w_1$ and $w_2$ are user-supplied weights that reflect the
relative cost of each error type in the application. For example:

| Setting | Interpretation |
|---------|----------------|
| $w_1 = w_2$ | Equal importance of false alarms and missed detections |
| $w_1 > w_2$ | False alarms are more costly (conservative detection) |
| $w_2 > w_1$ | Missed detections are more costly (safety-critical) |

### 6.3 Optimal threshold

The optimal threshold $T^*$ minimises EII over a swept range:

$$T^* = \arg\min_{T \in [T_{\min}, T_{\max}]} \text{EII}(T)$$

The range $[T_{\min}, T_{\max}]$ defaults to the full range of observed
$\Delta DI$ values and is subdivided into `n_steps` equally spaced
candidates.

---

## 7. Damage probability estimation

### 7.1 Per-measurement probability

For a new unknown-status pipe with $M$ measurements, each measurement
$j$ is compared against all $N$ reference measurements, yielding $N$
values of $\Delta DI$. The empirical probability of damage for
measurement $j$ is

$$P_j(\text{damaged}) = \frac{1}{N}
\sum_{i=1}^{N} \mathbf{1}[\Delta DI(i,j) \geq T^*]$$

This is a frequency-based probability that inherits the NDE test
variability characterised during the training phase.

### 7.2 Pipe-level probability

The overall pipe-level probability of damage is the mean across all $M$
measurements:

$$P_{\text{pipe}}(\text{damaged}) = \frac{1}{M}
\sum_{j=1}^{M} P_j(\text{damaged})$$

The pipe is classified as damaged if $P_{\text{pipe}} > 0.5$.

---

## 8. References

- Welch, P.D. (1967). The use of fast Fourier transform for the
  estimation of power spectra. *IEEE Transactions on Audio and
  Electroacoustics*, 15(2), 70–73.
- Farrar, C.R. and Worden, K. (2007). An introduction to structural
  health monitoring. *Philosophical Transactions of the Royal Society A*,
  365, 303–315.
- Worden, K. and Manson, G. (2007). The application of machine learning
  to structural health monitoring. *Philosophical Transactions of the
  Royal Society A*, 365, 515–537.
- Michaels, J.E. and Michaels, T.E. (2007). Guided wave signal
  processing and image fusion for in situ damage detection in plates.
  *Wave Motion*, 44, 482–492.
- Lu, Y. and Michaels, J.E. (2005). A methodology for structural health
  monitoring with diffuse ultrasonic waves in the presence of temperature
  variations. *Ultrasonics*, 43, 717–731.
- Sohn, H., Farrar, C.R., Hemez, F.M., et al. (2004). *A Review of
  Structural Health Monitoring Literature 1996–2001*. Los Alamos
  National Laboratory Report LA-13976-MS.
- Farrar, C.R. and Worden, K. (2012). *Structural Health Monitoring:
  A Machine Learning Perspective*. Wiley, Chichester.
- Du, D., Karve, P.M., Rubin, S., Mahadevan, S., and Lawrence, S.
  (2024). Selective leaching detection in metal pipes using ultrasonic
  guided wave testing.
