# DeciPath

Choose an indicator and an action when different mistakes have different costs.

A signal can separate healthy and damaged specimens well and still be a poor choice for screening. DeciPath compares scalar distributions, then lets you ask how much each decision would cost. It accepts weighted observations or fitted distributions from any domain. It can also read UDwave Indicator matrices directly.

[English API](docs/api.md) · [中文 API 手册](docs/api.zh-CN.md) · [Cost example](examples/indicator_choice.py) · [Three decisions](examples/three_decisions.py) · [UDwave integration](examples/udwave_bridge.py)

![A change in the cost of a miss changes the preferred indicator](docs/cost-sensitivity.svg)

In this synthetic example, Precise misses two of ten damaged specimens. Sensitive flags three of ten healthy specimens. With a false alarm weight of 2, their risks are equal when a miss carries weight 3. Above that point Sensitive wins, even though Precise has the better average separation rank.

## Run locally

Use Python 3.10 or later and run from this directory.

~~~sh
python -m pip install .
python examples/indicator_choice.py
python examples/three_decisions.py
~~~

Or install just this package from the repository.

~~~sh
python -m pip install "decipath @ git+https://github.com/Dongjin-Du/Wave2Decision.git@main#subdirectory=packages/decipath"
~~~

## Compare two indicators

~~~python
from decipath import compare_risk, rank

data = {
    "Precise": {"healthy": [0]*10, "damaged": [0]*2 + [1]*8},
    "Sensitive": {"healthy": [0]*7 + [1]*3, "damaged": [1]*10},
}
states = ("healthy", "damaged")
ranking = rank(data, states=states)
screen = compare_risk(data, name="screen", states=states,
                      actions=("pass", "alarm"), weights=[[0, 2], [8, 0]])
print(ranking.best)  # ('Precise',)
print(screen.best)   # ('Sensitive',)
print(screen.results["Sensitive"].predict(1))  # alarm
ranking.to_csv("ranking.csv")
screen.to_csv("screen.csv")
~~~

- **Separation** uses 16 built-in metrics and custom scores. The default averages the ranks for overlap, Jensen–Shannon divergence, KS distance and direction-free AUC separation. Ties are retained.
- **Decisions** require a state-by-action matrix of effective weights. Each scenario can use its own matrix, including rectangular ones. Choose ordered thresholds, Bayesian actions or a custom policy.
- **Validation** keeps the original policy fixed. Split independent specimens or installations before selecting windows, constructing pairs or fitting models. The examples use synthetic observations and hypothetical losses.

## Test and reproduce the figure

~~~sh
python -m pip install ".[test,plot]"
python -m pytest -q
python examples/plot_costs.py
~~~

For the optional three-package study, install the siblings from this monorepo. It exercises all six indicators through both memory and CSV and scores the trained thresholds on a separate synthetic batch.

~~~sh
python -m pip install ../udwave-signal ../udwave-indicator
python -m pytest -q tests/test_decipath_bridge.py
python examples/udwave_bridge.py
~~~

DeciPath runs independently with NumPy and SciPy. Its public import is **decipath**. This supersedes the earlier development prototype under udwave.decision.
