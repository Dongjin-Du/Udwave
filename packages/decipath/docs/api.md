# DeciPath API guide

[中文手册](api.zh-CN.md) · [Indicator selection](../examples/indicator_choice.py) · [Three decisions](../examples/three_decisions.py) · [UDwave integration](../examples/udwave_bridge.py)

Version 0.1.0 uses Python 3.10 or later, NumPy and SciPy. Run the commands from the package root. Python snippets below share one session. Users of the earlier development prototype should change imports from udwave.decision to decipath.

~~~sh
python -m pip install .
python examples/indicator_choice.py
python examples/three_decisions.py
~~~

## 1. A ranking and a decision can favor different indicators

For ten healthy and ten damaged specimens, two synthetic instruments return either 0 or 1. When 1 triggers an alarm, Precise misses two damaged specimens but never raises a false alarm. Sensitive detects every damaged specimen but flags three healthy ones.

![Indicator risks cross when a missed detection has weight 3](cost-sensitivity.svg)

~~~python
from decipath import DecisionWeights, Study, compare_risk, rank

order = ("healthy", "damaged")
data = {
    "Precise": {"healthy": [0]*10, "damaged": [0]*2 + [1]*8},
    "Sensitive": {"healthy": [0]*7 + [1]*3, "damaged": [1]*10},
}
ranking = rank(data, states=order)
print(ranking.best)                     # ('Precise',)
ranking.to_csv("ranking.csv")
for miss in (1, 3, 8):
    decision = compare_risk(
        data, name="screen", states=order, actions=("pass", "alarm"),
        weights=DecisionWeights.from_weights(false_positive=2, false_negative=miss),
    )
    print(miss, decision.best)
    decision.to_csv(f"risk-{miss}.csv")
~~~

| Effective miss weight | Precise risk | Sensitive risk | Lowest risk |
| --- | --- | --- | --- |
| 1 | 0.20 | 0.60 | Precise |
| 3 | 0.60 | 0.60 | Both |
| 8 | 1.60 | 0.60 | Sensitive |

The threshold is optimized at each point. Across the plotted range, Precise incurs 0.2 times the miss weight and Sensitive incurs 0.3 × 2. Beyond this range, the optimizer might instead recommend always raising the alarm. The costs are hypothetical.

Use **rank** for separation between two states, **compare_risk** for a common decision across indicators, or **Study** to apply several policies to one indicator. An indicator can go straight into a decision without ranking.

## 2. Evidence and interchange

Supply one ordered mapping of true state names to arrays or Evidence objects per indicator. For several indicators, nest these mappings under indicator names. Use unique nonempty strings for labels. Interpret specimen IDs explicitly. The software cannot infer a health state from a specimen ID.

~~~python
from scipy.stats import norm
from decipath import Evidence, read_cells, select_states

mapping = {"healthy": ("A", "A"), "damaged": ("A", "B")}
matrix = {
    ("A", "A"): Evidence([.1, .2, .3], sample_weight=[1, 2, 1],
                         fitted=norm(.2, .08)),
    ("A", "B"): Evidence([.2, .5], fitted=norm(.35, .12)),
}
samples = select_states(matrix, mapping)
# samples = select_states(read_cells("EMI.csv"), mapping)
~~~

**Evidence(samples=None, *, sample_weight=None, fitted=None, metadata=None)**

| Field | Contract |
| --- | --- |
| samples | Finite scalar observations. Arrays are flattened in row-major order. Repeated values are preserved. Each observation is one scalar |
| sample_weight | Nonnegative finite values matching the samples' shape, at least one positive. Normalized within this state. Defaults to uniform observation mass. Zero-mass points do not affect scoring |
| fitted | A distribution object. Provide samples, a fitted distribution, or both. DeciPath does no fitting |
| metadata | Optional mapping of provenance such as pair IDs. Arrays are copied into immutable buffers, metadata is shallow-copied and fitted models are held by reference |

**select_states(matrix, cells)** selects only the requested directed (reference ID, test ID) keys in the order of the state mapping. Pass a UDwave Indicator DIMatrix, a plain dictionary, or an equivalent indexable object. Entries may be arrays, Evidence, or objects whose evidence() returns keyword arguments for Evidence. For a single upstream cell, use `Evidence(**D["A","B"].evidence())`. For self-comparisons, decide whether a measurement paired with itself belongs in the analysis.

**read_cells(path)** returns an empirical dictionary keyed by (reference_id, test_id). Use a single-indicator UTF-8 table from UDwave Indicator. Required columns are indicator, reference_id, test_id, value and weight. Weights must sum to one per cell within absolute tolerance 1e-10. The reader preserves leading zeros, optional measurement and item IDs, and accepts a BOM. Keep one analysis configuration per file. The relative tolerance for sampling intervals is 1e-6. Fit names in metadata are descriptive. To use fitted distributions, keep the objects in memory or supply explicit models.

## 3. Comparing distributions

**rank(candidates, *, states, metrics=DEFAULT_METRICS, source="empirical", bins=16, cuts=None, points=4096, method="mean", metric_weights=None, strict=False)**

Choose two state names in order. For more states, call rank separately for each scientific contrast of interest. Keep the same split and direction for each candidate. Run empirical and fitted comparisons separately by setting source.

Below p and q are probability vectors over shared bins for the left and right state of one indicator. F and G are right-continuous CDFs. The defaults are overlap, js, ks and auc_separation. Inspect tuple(METRICS) for all registered names.

| Metric | Prefer | Definition |
| --- | --- | --- |
| overlap | min | Σ min(p,q), the binned overlap mass |
| js | max | Jensen–Shannon divergence in bits, between 0 and 1 |
| hellinger | max | Euclidean distance between square roots of mass vectors divided by √2 |
| total_variation | max | 1 − overlap |
| bhattacharyya | max | −ln Σ√(pq) |
| kl / reverse_kl | max | KL(p‖q) and KL(q‖p), respectively, using natural logs |
| triangular | max | Σ(p−q)²/(p+q), with zero contribution from empty bins |
| cosine | min | Cosine similarity of mass vectors |
| ks | max | Maximum absolute CDF difference |
| cvm | max | Expected (F−G)² under the equal mixture of the two states |
| auc | max | Probability of right exceeding left, plus half the probability of ties |
| auc_separation | max | Absolute value of 2 × AUC − 1, either direction |
| wasserstein | max | Weighted first Wasserstein distance in the original units |
| energy | max | SciPy one-dimensional weighted energy distance, scale dependent |
| standardized_gap | max | Absolute difference of means divided by the root mean of the two population variances. Undefined at zero denominator |

The first nine metrics, counting both KL directions, use bins. Default interior cuts divide the pooled range for each indicator into equal widths. The outer bins extend to infinity. Override bins using a finite, strictly increasing vector of internal cuts. A value on a boundary enters the bin to its right. With fitted evidence, default cuts use midpoint quantiles and bin masses use CDFs. Other scores use weighted empirical atoms or a deterministic approximation with points equally weighted midpoint quantiles. These descriptive scores have no p-value interpretation. Check sensitivity to bin counts for small datasets. Avoid comparing raw distances between unlike scales or giving redundant metrics extra votes.

**Aggregation** assigns average ranks to tied scores after applying each direction. Use mean (default), weighted, median, worst (maximum rank), or a function taking a read-only mapping of metric names to ranks and returning a finite scalar. Smaller aggregates win. Ties allow a relative tolerance of 1e-12. For weighted aggregation, provide one positive metric_weights entry per selected metric. Weights are normalized internally.

~~~python
from decipath import Metric

def gap(c):
    (x, a), (y, b) = c.measures
    return abs(x @ a - y @ b)

weighted = rank(data, states=order, metrics=["ks", Metric("gap", gap, "max")],
                method="weighted", metric_weights={"ks": 2, "gap": 1})
robust = rank(data, states=order, method=lambda ranks: max(ranks.values()))
print(weighted.rows["Precise"].scores, robust.best)
~~~

**Metric(name, function, direction="max")** accepts a callable and a direction of min or max. The function receives one Contrast and returns a real scalar. Read c.name, states, left, right, source, points, bins or cuts for the indicator name, ordered state names, both Evidence objects and configuration. c.measures supplies two (sorted support, mass) pairs. c.edges contains actual internal cuts and c.masses gives binned mass vectors. c.cdfs contains the union support, both atom-mass vectors and both CDF vectors in that order. c.auc is the weighted AUC. Shared terms are computed on demand.

**Ranking.best** is a tuple of all winners. rows[name] gives a RankRow with scores, ranks, aggregate, errors and any cuts used. Invalid candidates keep available scores and are excluded from all ranks. An empty best tuple indicates no eligible candidate. Disjoint support may yield infinite KL. This stays in the raw scores with a diagnostic and no implicit smoothing. Set strict=True to raise on the first failure.

## 4. Specify costs per decision

**Study(di_name="DI")** registers independent decisions using the same scalar indicator. Each decision may have different states, actions and costs. Matrix rows follow state insertion order and columns follow action order. S states and K actions require an S × K matrix. Rectangular matrices, costs for correct actions and individual zero weights are allowed.

| Input | Meaning |
| --- | --- |
| Direct weights or DecisionWeights(matrix) | Effective weights W, finite, nonnegative, with at least one positive entry. Priors are already included |
| DecisionWeights.from_weights(false_positive=…, false_negative=…) | Binary order healthy, damaged by pass, alarm. Off-diagonal entries are the two effective error weights. Diagonal entries are zero |
| DecisionWeights.from_costs(costs, priors) | Multiply each cost row by its prior exactly once, Wᵢⱼ = πᵢ Cᵢⱼ. Priors are nonnegative and sum to one |

Pᵢⱼ is the probability of choosing action j given true state i. Each row sums to one. **R = Σᵢⱼ Wᵢⱼ Pᵢⱼ**. For two states with zero correct-action costs, EII equals the false alarm weight times the false alarm rate plus the miss weight times the miss rate. Decision weights are mandatory. Observation mass and ranking weights serve separate purposes. Risks for different objectives do not have a common ordering.

~~~python
import numpy as np

study = Study("example")
study.add_decision(
    "screen", states=samples, actions=["pass", "flag"],
    weights=DecisionWeights.from_costs([[0, 2], [80, 1]], [.9, .1]),
    source="both", grid=np.linspace(-.2, .9, 111),
)
study.add_decision("stop", states=samples, actions=["run", "stop"],
                   weights=[[0, 9], [14, 0]], rule="bayesian", source="fitted")

def procedure(x, ctx):
    if x >= .45:
        return "inspect"
    return "repeat" if x >= .2 else "pass"

study.add_decision("field", states=samples, actions=["pass", "repeat", "inspect"],
                   weights=[[0, 1, 8], [12, 2, 1]], rule="custom", custom=procedure)
results = study.solve_all()
print(results["field"]["empirical"].predict(.3))  # repeat
~~~

## 5. Policies

**study.add_decision(name, *, states, actions, weights, rule="threshold", source="empirical", grid=None, thresholds=None, boundary="upper", custom=None, points=4096)** registers a uniquely named problem and returns the study. solve(name) returns results keyed by source. solve_all() keys first by decision name and then by source. Use source="both" for separate empirical and fitted results.

**threshold** assumes actions are ordered from lower to higher observations. Give K−1 nondecreasing thresholds to fix them or a strictly increasing finite grid for optimization. Empirical optimization otherwise searches every distinct observation split. Fitted thresholds require a grid or fixed cuts. The search includes ±infinity and coincident cuts to allow constant actions or skipped actions. Two actions use forward and reverse cumulative sums. More actions use dynamic programming over ordered bins. Exact ties favor earlier actions. With boundary="upper", an observation on a cut moves to the higher action. Use lower to keep it below.

**bayesian** minimizes Σᵢ Wᵢⱼ fᵢ(x) over actions j for each observation x. The empirical version rejects values outside the training support and can memorize essentially continuous observations. Fitted likelihoods must all be densities or all probability masses. If every likelihood vanishes at an observation, prediction fails.

**custom** calls custom(x, ctx) with a single float and a Context. Return a declared action name. The context contains name, di_name, states, actions, weights and source from training. It does not receive the current observation's true state. Keep callbacks and models unchanged after fitting. Bayesian and custom policies do not take threshold options.

| Model use | Required vector methods |
| --- | --- |
| Thresholds and bin masses | cdf(x), optionally sf(x) for upper-tail accuracy. Prefer cdf_left(x) for discrete models. Otherwise the preceding float approximates the left limit for models without densities |
| Unbinned metrics, automatic bin placement and scoring Bayesian or custom policies | ppf(q) returning finite, nondecreasing quantiles with the same shape as q |
| Bayesian prediction | logpdf or pdf for densities, logpmf or pmf for masses. Log forms are preferred |

Threshold scoring uses CDFs directly. Bayesian and custom scoring of fitted distributions uses q=(k+0.5)/points. Increase points to check convergence. The default of 4096 quantiles can miss costly rare events. Estimated zero risk does not certify safety.

## 6. Validation and export

~~~python
from decipath import export_csv

locked = results["screen"]["fitted"]
check = locked.evaluate({"damaged": [.31, .47], "healthy": [.13, .19, .24]})
assert check.thresholds == locked.thresholds
print(check.risk, check.probabilities)
export_csv([locked, check], "validation.csv")
~~~

**DecisionResult** exposes predict(x) for one action, predict_many(x) for a one-dimensional vector, and evaluate(states, source="empirical", points=None) for a new result with the original policy. Evaluation aligns states by name and can score fitted policies on raw observations.

**compare_risk(candidates, *, name, states, actions, weights, rule="threshold", source="empirical", grids=None, boundary="upper", points=4096, custom=None, validation=None, evaluation_source="empirical")** applies one objective using the requested state sequence as row order. Supply per-indicator grids as a mapping. Optional validation data must include exactly the same candidate names and all required states. Policies are locked before scoring those data with evaluation_source. Choose a single training source per call. RiskComparison.results maps indicator names to results. best contains all minimum-risk names. Omit validation for training risk. After selecting indicators with validation data, use a separate test set for final performance estimates.

| Output | Interpretation |
| --- | --- |
| DecisionResult | name, di_name, states, actions, rule, source, evaluation_source and re_evaluated identify the problem and evaluation |
| Policy details | boundary, thresholds, method and points. Methods are empirical, cdf or midpoint. Only midpoint integration records points |
| Results | weights, probabilities and contributions give W, P and their elementwise product. risk sums the contributions |
| Ranking.to_csv(path) | One row per candidate and metric with state order, source, metric direction, score, rank, method, metric weight, aggregate, winner flag, error, cuts and points |
| DecisionResult.to_csv(path), RiskComparison.to_csv(path), export_csv(results, path) | One row per state and action with the decision and policy identifiers, zero-based row and column indices, weight, conditional probability, contribution and risk. The total risk repeats on every row. Sum only the contribution column within a result |

Exports overwrite the target in UTF-8 with a BOM. Thresholds use JSON lists with strings for infinities. CSV contains no executable model, callback or raw waveform.

[Full integration](../examples/udwave_bridge.py) uses separate synthetic training and validation acquisitions. It removes pairs of each individual measurement with itself, fixes a common time gate, computes six indicators and checks observations, weights, pair IDs, probabilities and risk across memory and CSV. In real studies split by independent specimens or installations before window selection, pairing and fitting. Multiple pairs sharing measurements do not constitute independent experiments.
