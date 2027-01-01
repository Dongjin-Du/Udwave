# UDwave Indicator

Turn repeated measurements into distributions of damage indicator differences.
Give the package NumPy arrays, portable window records or a UDwave Signal export.
It works independently of the signal and decision packages.

[English API](docs/api.md) · [中文 API 手册](docs/api.zh-CN.md) · [Six-indicator example](examples/indicator_study.py) · [Signal integration](examples/signal_bridge.py)

![Four weighted empirical distributions from a synthetic two-sample study](docs/distribution-matrix.svg)

The rows select the reference sample and the columns select the test sample.
A has four installations, B has three. The EDR formula uses the test side as
the denominator. Reversing the comparison changes the distribution.

## Install locally

From this directory, with Python 3.10 or newer:

~~~sh
python -m pip install .
python examples/indicator_study.py --out indicator-output
~~~

Or install the package from the repository:

~~~sh
python -m pip install "udwave-indicator @ git+https://github.com/Dongjin-Du/Wave2Decision.git@main#subdirectory=packages/udwave-indicator"
~~~

## A hand-checkable example

~~~python
from udwave_indicator import compare, from_arrays

a = from_arrays("A", [[1, -1, 1, -1], [2, -2, 2, -2]], dt_s=0.5e-6)
b = from_arrays("B", [[0.75, -0.75, 0.75, -0.75]], dt_s=0.5e-6)
matrix = compare(a + b, "EMI", fit="normal")
cell = matrix["A", "B"]
print(cell.samples)               # [0.25  0.625]
print(cell.empirical.cdf(0.4))    # 0.5
print(cell.fitted.mean())         # 0.4375
matrix.to_csv("indicator.csv")
~~~

The full example computes EMI, EDR, IDC, SC, MIEM and CSDI from synthetic
128 kHz acquisitions with seven pulses per installation. Averaging the pulses
produces 12 A/B differences. Comparing every pulse produces 588. Both use the
same seven complete measurements. The matrix retains the origins of each value.
Use independent installations or specimens for validation.

## Development

~~~sh
python -m pip install ".[test,plot]"
python -m pytest -q
python examples/plot_matrix.py
~~~

For optional cross-package tests, install udwave-signal from its sibling directory
and run the tests again. The bridge example checks the in-memory and exported-file
paths against direct inputs.

~~~sh
python -m pip install ../udwave-signal
python examples/signal_bridge.py
python -m pytest -q tests/test_bridge.py
~~~

See the API guide for formula conventions, undefined values, weighted fits, custom
processors, pairwise and vectorized indicators, and decision inputs.
