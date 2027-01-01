# UDwave Signal

Select a repeatable guided-wave packet across installations and preserve its original
time series for downstream analysis. Works with any active subset of a transmitter ×
receiver array and any number of repeated pulses.

[English API](docs/api.md) · [中文 API 手册](docs/api.zh-CN.md) · [Example](examples/packet_study.py)

![Synthetic pulse envelopes and selected gate](docs/packet-selection.svg)

## Install from source

Run from the directory containing this file in Python 3.10 or newer.

~~~sh
python -m pip install .
python examples/packet_study.py --out example-output
~~~

Or install directly from this repository:

~~~sh
python -m pip install "udwave-signal @ git+https://github.com/Dongjin-Du/Wave2Decision.git@main#subdirectory=packages/udwave-signal"
~~~

The example generates known synthetic packets and a missing target. It exports an
exchange directory, reloads the plan and confirms that the voltage matrix is
unchanged. Omit --out for a temporary run. The only runtime dependencies are NumPy and SciPy.

## Read a trace

~~~python
import numpy as np
from udwave_signal import Settings, TestSet, Trace, process

time = np.arange(1500) * 0.25e-6
delta = time - 120e-6
voltage = np.cos(2*np.pi*128000*delta) * np.exp(-0.5*(delta/5e-6)**2)
trace = Trace(time, voltage, trigger_s=0.0)
test = TestSet("specimen-A", "run-01", [[1]], {(0, 0, 128000, 0): trace})
config = Settings(search_s=(80e-6, 180e-6), width_s=36e-6, method="peak")
result = process([test], config)
matrix, ids = result.matrix((0, 0, 128000))
print(matrix.shape, ids)  # (1, 144), specimen-A / run-01 / pulse 0
~~~

Use **stable** for repeated measurements. Fit on one reference sample and apply to
other samples with the same acquisition protocol. See the complete synthetic study
for a crosstalk reference, fixed calibration center, several plausible modes,
failure handling and export.

## Development

~~~sh
python -m pip install ".[test,plot]"
python -m pytest -q
python examples/plot_packets.py
~~~

Matplotlib is needed only to regenerate the figure. Time values are in seconds,
frequencies in Hz, lengths in metres and group speeds in m/s.
The package imports tabulated dispersion results. It does not solve the SAFE
eigenproblem, infer a damage state or prove which modes produced a packet.
