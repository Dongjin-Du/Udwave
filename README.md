# Wave2Decision

**Python tools for structural health monitoring with ultrasonic guided waves.**

Which echo repeats across sensor installations? Which damage indicator separates healthy and damaged specimens? When should a reading trigger an inspection?

Wave2Decision helps engineers select repeatable wave packets, compare damage indicators and evaluate inspection rules on new measurements. Use all three packages together or start with the signals, indicators or distributions you already have.

[Run the example](#run-the-example) · [Choose a package](#choose-a-package) · [Methods and validation](#methods-and-validation) · [MIT license](LICENSE)

## What changes when missing damage costs more?

Two indicators screen the same ten healthy and ten damaged specimens. **Precise** misses two damaged specimens and raises no false alarms. **Sensitive** catches all ten but raises three false alarms. Which would you deploy?

![Synthetic screening example. The two indicators have equal risk at a missed detection weight of 3. Sensitive has lower risk above 3.](packages/decipath/docs/cost-sensitivity.svg)

In this synthetic example, a false alarm has weight 2. Both indicators have a weighted risk of 0.60 when a miss has weight 3. Raise that weight to 8 and the risk becomes **1.60 for Precise** and **0.60 for Sensitive**. The measurements and separation rankings stay the same.

You can also [keep the indicator and adjust its threshold](packages/decipath/examples/sensitivity.py), or [use the same reading to decide whether to flag, retest or stop](packages/decipath/examples/three_decisions.py).

## Run the example

From the repository root, use Python 3.10 or newer. All examples generate their own data.

~~~sh
python -m pip install ./packages/decipath
python packages/decipath/examples/indicator_choice.py
~~~

Open `decision-output/ranking.csv` to see the scores and ranks. Compare `risk-1.csv`, `risk-3.csv` and `risk-8.csv` to see how false alarms and missed detections contribute to each decision.

To start with raw signals, add the other two packages to the same environment and run the [full example](packages/decipath/examples/udwave_bridge.py).

~~~sh
python -m pip install ./packages/udwave-signal ./packages/udwave-indicator
python packages/decipath/examples/udwave_bridge.py
~~~

This example extracts two synchronized paths, compares six indicators and fits alarm thresholds on a training batch. It then applies the fixed thresholds to a separate batch. Inspect `decision-output/udwave/validation-risk.csv` for conditional action probabilities and risk contributions.

## Choose a package

Each package installs independently. You can exchange data in memory or through files.

| Start with | Package | Get | API guides |
| --- | --- | --- | --- |
| Repeated ultrasonic traces | [UDwave Signal](packages/udwave-signal/) | Time windows, arrival times, quality flags and candidate modes | [English](packages/udwave-signal/docs/api.md) · [中文](packages/udwave-signal/docs/api.zh-CN.md) |
| Windowed signals or arrays | [UDwave Indicator](packages/udwave-indicator/) | Pairwise distributions of damage indicator differences, with measurement IDs and weights | [English](packages/udwave-indicator/docs/api.md) · [中文](packages/udwave-indicator/docs/api.zh-CN.md) |
| Scalar observations or fitted distributions | [DeciPath](packages/decipath/) | Indicator rankings, thresholds, actions and expected losses under explicit costs | [English](packages/decipath/docs/api.md) · [中文](packages/decipath/docs/api.zh-CN.md) |

## Methods and validation

<details>
<summary><strong>How do you select a repeatable wave packet?</strong></summary>

In the [packet selection example](packages/udwave-signal/examples/packet_study.py), the weaker packet has an arrival-time standard deviation of 0.40 µs across five installations. The stronger echo varies by 4.02 µs. Fixing the window on the reference measurements preserves a later arrival shift on the next specimen.

![The weaker early packet is more repeatable across installations. A missing target is flagged.](packages/udwave-signal/docs/packet-selection.svg)

You can supply an external dispersion table to identify plausible modes. The software reports matches and timing residuals. A match alone does not establish which modes produced the packet.

</details>

<details>
<summary><strong>How many independent measurements do the comparisons represent?</strong></summary>

The [six-indicator example](packages/udwave-indicator/examples/indicator_study.py) compares four measurements of A with three of B. Averaging seven pulses per measurement yields 12 differences. Comparing all pulse pairs yields 588 differences from the same seven measurements. The matrix preserves the source IDs and comparison direction.

![The four directed EDR distributions for reference and test groups A and B.](packages/udwave-indicator/docs/distribution-matrix.svg)

The package includes EMI, EDR, IDC, SC, MIEM and CSDI. You can supply your own signal preparation function, indicator or distribution model.

</details>

<details>
<summary><strong>How do you compare decision rules?</strong></summary>

DeciPath includes 16 distribution metrics. The default ranking averages ranks for overlap, Jensen–Shannon divergence, Kolmogorov–Smirnov distance and direction-independent AUC separation.

Each decision requires a matrix of costs weighted by state probabilities, or equivalent weights supplied directly. Rows represent true states and columns represent available actions. Choose ordered thresholds, a Bayesian rule or a custom policy. Compare candidate indicators under the same costs and validation split.

</details>

For experimental work, split data by independent specimens or installations before selecting windows, constructing pairs or fitting models. All results shown here use synthetic data.

## Research history

The [original research implementation and setup instructions](https://github.com/Dongjin-Du/Wave2Decision/tree/legacy/paper-5c47b6f) remain available on the legacy branch. The three current packages have separate Python APIs.
