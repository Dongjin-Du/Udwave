# UDwave

**Guided-wave measurements, repeatable packet selection and traceable time series.**

A large echo can move between installations. Which smaller packet stays in place?
UDwave Signal learns a time window from repeated reference measurements and applies it to
new specimens. It retains both the locked window and the measured arrival, so changes
in transit time remain visible.

![Five synthetic measurements showing the more repeatable early packet and a stronger later echo](packages/udwave-signal/docs/packet-selection.svg)

The synthetic example uses five installations with seven pulses each. The earlier
packet has a timing standard deviation of 0.40 µs, compared with 4.02 µs for the
larger echo. On the next specimen the packet shifts to 123 µs while the window
stays centered at 120 µs. A missing target is flagged.

## Get started

From this repository's root, using Python 3.10 or newer:

~~~sh
python -m pip install ./packages/udwave-signal
python packages/udwave-signal/examples/packet_study.py --out study-output
~~~

[Signal package](packages/udwave-signal/) · [API and data format](packages/udwave-signal/docs/api.md) · [中文手册](packages/udwave-signal/docs/api.zh-CN.md) · [Example](packages/udwave-signal/examples/packet_study.py)

## Project layout

Each package has its own installation and public interface. Measurements cross package
boundaries as arrays with row IDs or as CSV and JSON files.

| Package | Role | Status in this repository |
| --- | --- | --- |
| **udwave-signal** | Repeated Tx/Rx traces to packet windows, quality flags and candidate modes | Available from source |
| udwave-indicator | Signal preparation, damage indicators and pairwise distributions | Planned |
| DeciPath | Distribution comparison and cost-sensitive decisions | Planned integration |

Signal processing has no dependency on either downstream project. The measurement
example and dispersion table are synthetic. Use independent experimental records to
validate a window before interpreting damage.

## Earlier research implementation

The original research code and its setup instructions remain on
[legacy/paper-5c47b6f](https://github.com/Dongjin-Du/Udwave/tree/legacy/paper-5c47b6f).
The new packages use separate import names and APIs.

[MIT license](LICENSE)
