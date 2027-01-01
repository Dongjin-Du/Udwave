# UDwave

**From guided-wave measurements to cost-sensitive decisions.**

Choose a repeatable wave packet, estimate how a damage indicator changes across
specimens, then select an action using the consequences of each possible error.
All three Python packages work independently.

[01 Signal](packages/udwave-signal/) · [02 Indicator](packages/udwave-indicator/) · [03 DeciPath](packages/decipath/)

## From repeated measurements to a packet

A large echo can move between installations. Which smaller packet stays in place?
UDwave Signal learns a time window from repeated reference measurements and applies it to
new specimens. It retains both the locked window and the measured arrival, so changes
in transit time remain visible.

![Five synthetic measurements showing the more repeatable early packet and a stronger later echo](packages/udwave-signal/docs/packet-selection.svg)

The synthetic example uses five installations with seven pulses each. The earlier
packet has a timing standard deviation of 0.40 µs, compared with 4.02 µs for the
larger echo. On the next specimen the packet shifts to 123 µs while the window
stays centered at 120 µs. A missing target is flagged.

## From packets to indicator distributions

UDwave Indicator compares repeated measurements in both directions, including
each sample against itself. Each matrix entry retains the observed differences,
pair identifiers, probability weights and an optional fitted model.

![Synthetic EDR distributions for two sample groups](packages/udwave-indicator/docs/distribution-matrix.svg)

Four measurements of A and three of B produce 12 A/B comparisons. With seven
pulses per measurement you can instead keep 588 pulse pairs. Their shared
measurement IDs matter when assessing uncertainty.

## From distributions to decisions

DeciPath ranks indicators by how well they separate states. A second calculation
compares their expected losses for one specific decision. Each additional decision
can reuse those distributions with its own costs and actions.

![Changing a miss weight changes which indicator minimizes risk](packages/decipath/docs/cost-sensitivity.svg)

In this synthetic example, the false alarm weight stays at 2. Once the weight of
a missed detection exceeds 3, the preferred indicator changes. The measurements
and their separation ranks stay the same.

## Get started

From this repository's root, using Python 3.10 or newer:

~~~sh
python -m pip install ./packages/udwave-signal ./packages/udwave-indicator ./packages/decipath
python packages/udwave-signal/examples/packet_study.py --out study-output
python packages/udwave-indicator/examples/indicator_study.py --out indicator-output
python packages/decipath/examples/indicator_choice.py
python packages/decipath/examples/udwave_bridge.py
~~~

[Signal package](packages/udwave-signal/) · [API and data format](packages/udwave-signal/docs/api.md) · [中文手册](packages/udwave-signal/docs/api.zh-CN.md) · [Example](packages/udwave-signal/examples/packet_study.py)

[Indicator package](packages/udwave-indicator/) · [Indicator API](packages/udwave-indicator/docs/api.md) · [指标中文手册](packages/udwave-indicator/docs/api.zh-CN.md) · [Example](packages/udwave-indicator/examples/indicator_study.py)

[DeciPath package](packages/decipath/) · [Decision API](packages/decipath/docs/api.md) · [决策中文手册](packages/decipath/docs/api.zh-CN.md) · [All three packages](packages/decipath/examples/udwave_bridge.py)

## Project layout

Each package has its own installation and public interface. Measurements cross package
boundaries as arrays with row IDs or as CSV and JSON files.

| Package | Role | Status in this repository |
| --- | --- | --- |
| **udwave-signal** | Repeated Tx/Rx traces to packet windows, quality flags and candidate modes | Available from source |
| **udwave-indicator** | Signal preparation, six indicators, user-defined metrics and pairwise distributions | Available from source |
| **decipath** | Distribution comparison, indicator ranking and cost-sensitive decisions | Available from source |

Signal processing has no dependency on either downstream project. The measurement
example and dispersion table are synthetic. Use independent experimental records to
validate a window before interpreting damage.

## Earlier research implementation

The original research code and its setup instructions remain on
[legacy/paper-5c47b6f](https://github.com/Dongjin-Du/Udwave/tree/legacy/paper-5c47b6f).
The new packages use separate import names and APIs.

[MIT license](LICENSE)
