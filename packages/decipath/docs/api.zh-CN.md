# DeciPath 指标比较与代价决策

[English API](api.md) · [选型例子](../examples/indicator_choice.py) · [三种决策](../examples/three_decisions.py) · [三包联调](../examples/udwave_bridge.py)

0.1.0 版。Python 3.10 及以上，运行依赖为 NumPy 和 SciPy。在解压后的项目目录运行下列命令。手册中的 Python 代码按先后顺序执行。旧原型用户将导入路径从 udwave.decision 改为 decipath。

~~~sh
python -m pip install .
python examples/indicator_choice.py
python examples/three_decisions.py
~~~

## 1　为什么排名第一的指标可能落选

同一批合成试件有 10 个健康件和 10 个损伤件。两个指标都只输出 0 或 1。以 1 为报警阈值时，Precise 从不误报，但会漏掉 2 个损伤件。Sensitive 能发现全部损伤件，但会误报 3 个健康件。

![漏报权重变化时两个指标的风险交叉](cost-sensitivity.svg)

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

| 漏报有效权重 | Precise 风险 | Sensitive 风险 | 最低风险方案 |
| --- | --- | --- | --- |
| 1 | 0.20 | 0.60 | Precise |
| 3 | 0.60 | 0.60 | 两者并列 |
| 8 | 1.60 | 0.60 | Sensitive |

图中每个点都重新求过最优阈值。漏报权重在 1 到 8 之间时，Precise 的风险是 0.2 乘以漏报权重，Sensitive 的风险是 0.3 × 2。两条线在 3 相交。若把权重继续扩大，始终报警也可能更划算。示例的代价是假设值。

**rank** 比较两种状态下的分布区分能力。**compare_risk** 在同一个决策目标下比较各指标能达到的损失。**Study** 让一个指标服务多个独立决策。知道要用哪个指标时，可以直接做决策。

## 2　输入与数据交换

每个指标的输入是有序字典，键为真实状态名，值为数组或 **Evidence**。多个指标再用外层字典按名称组织。样本 ID 由实验给出，健康、轻伤、重伤等状态由用户指定。状态名和动作名须分别唯一，均用非空字符串。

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

| 参数 | 约定 |
| --- | --- |
| samples | 一组有限标量。多维数组按行展平。保留相同数值。每个观测只对应一个标量 DI |
| sample_weight | 与 samples 同形的非负有限数组，至少一个正数，在当前状态内归一化。省略时每个观测等权。零质量点不参与计算 |
| fitted | 拟合好的分布对象。samples 与 fitted 至少提供一项，可以同时保留。DeciPath 不替用户重拟合 |
| metadata | 选填字典，可记录试件、来源配对和拟合方法。数组以只读副本保存，元数据浅复制，拟合对象按引用保存 |

**select_states(matrix, cells)** 按有序映射读取指定的 (参考 ID, 被测 ID)。matrix 可以是第二包的 DIMatrix、普通字典，或者支持相同索引的对象。单元可为 Evidence、原始数组，或带 evidence() 方法的对象。该方法返回 Evidence 的关键字字典。第二包中取单格的用法为 `Evidence(**D["A","B"].evidence())`。方向不能自行交换。采用自比较时，请主动决定是否移除同一测量和自身配对产生的零值。

**read_cells(path)** 读取第二包每项指标单独导出的 UTF-8 CSV，返回以 (reference_id, test_id) 为键的经验单元字典。至少有 indicator、reference_id、test_id、value、weight 五列。每格总质量须为 1，允许 1e-10 绝对误差。支持带 BOM 的文件和有前导零的 ID。若有来源列，则保留测量、脉冲项编号。每个文件只允许一种指标配置，采样间隔相对容差为 1e-6。拟合名称保存在 metadata 中。需要拟合对象时，请直接传内存单元或另行提供模型。

## 3　两种状态的区分能力

**rank(candidates, *, states, metrics=DEFAULT_METRICS, source="empirical", bins=16, cuts=None, points=4096, method="mean", metric_weights=None, strict=False)**

states 是有序的两个状态名。多状态时可针对需要回答的问题多次调用，例如分别比较健康与轻伤、健康与重伤。source 每次选 empirical 或 fitted。用相同划分和状态方向比较所有候选项。

下表中 p 和 q 是同一指标左右两组在共同分箱上的概率，F 和 G 是各自的累积分布函数。默认用 overlap、js、ks、auc_separation，完整名称还可以用 tuple(METRICS) 查看。

| 度量 | 方向 | 定义与解释 |
| --- | --- | --- |
| overlap | 小 | Σ min(p,q)，分箱后的重叠概率 |
| js | 大 | 以 2 为底的 Jensen–Shannon 散度，单位 bit，范围 0 至 1 |
| hellinger | 大 | 两个概率向量分别开平方，欧氏距离除以 √2 |
| total_variation | 大 | 总变差距离，等于 1 − overlap |
| bhattacharyya | 大 | −ln Σ√(pq) |
| kl / reverse_kl | 大 | 分别为 KL(p‖q) 和 KL(q‖p)，使用自然对数 |
| triangular | 大 | Σ(p−q)²/(p+q)，两项均为零时贡献为零 |
| cosine | 小 | 分箱概率向量之间的余弦相似度 |
| ks | 大 | 两条 CDF 的最大绝对差 |
| cvm | 大 | (F−G)² 在两分布各占一半的混合分布下的期望 |
| auc | 大 | 右侧观测大于左侧的概率，加上相等概率的一半 |
| auc_separation | 大 | 2 × AUC − 1 的绝对值，允许反向区分 |
| wasserstein | 大 | 加权一阶 Wasserstein 距离，保留原单位 |
| energy | 大 | SciPy 一维加权能量距离，随量纲改变 |
| standardized_gap | 大 | 两均值差的绝对值除以两总体方差平均值的平方根，分母为零时无定义 |

前九项含双向 KL，使用分箱。程序按每项指标左右合并范围等宽划分，最外箱延伸到正负无穷。cuts 可传严格递增的有限内部分界值替代 bins，每个边界上的值进右箱。拟合分布的默认分箱范围取自中点分位数，箱内质量由 CDF 给出。其余度量使用带权经验点，拟合模式下用 points 个等质量中点分位数近似。以上都是描述性度量，不能作为显著性检验的 p 值。样本少时请改变分箱数检查稳定性。避免在不同量纲间直接比较原尺度距离，也要避免重复计入数学上等价的度量。

**排名规则** 每项度量按指定方向排名，并列取平均名次。mean 为平均名次，weighted 按 metric_weights 加权，median 取中位名次，worst 取最差名次。均取综合值最小者。数值并列使用约 1e-12 的相对容差。加权时须为所有选中度量提供正权重，内部归一化。自定义汇总函数接收只读的度量名到名次映射，返回一个有限标量，越小越好。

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

**Metric(name, function, direction="max")** 接收函数或可调用对象。direction 为 max 或 min。function(c) 接收一个 Contrast，返回一个实数。c.name 是指标名，states 是状态名对，left、right 是两侧 Evidence。还可读取 source、points、bins、cuts。c.measures 给出两个 (有序支持点, 概率质量) 对，c.edges 是实际采用的内部分界，c.masses 是两个分箱质量向量。c.cdfs 依次给出联合支持点、两侧点质量和两侧右连续 CDF。c.auc 为带权 AUC。以上数据按需计算。

**Ranking.best** 是全部最优名称组成的元组。rows[name] 是 RankRow，含原始 scores、单项 ranks、综合值 aggregate、诊断 errors 和实际用过的 cuts。无效项保留可用分数，整项退出排名。所有候选无效时 best 为空元组。支持集不相交可能产生无穷 KL，程序保留无穷分数和原因，不做隐式平滑。strict=True 时立即抛出异常。

## 4　为每项决策单独定价

**Study(di_name="DI")** 管理一个标量指标的多个独立问题。各问题可以选取不同状态、动作和代价。状态顺序取 states 字典插入顺序，动作顺序取 actions 列表。真实状态 i 对应行，动作 j 对应列。S 个状态与 K 个动作需要 S × K 的矩阵。允许非方阵、正确动作也有代价、单独的零权重项。

| 入口 | 含义 |
| --- | --- |
| 直接给 weights 或 DecisionWeights(matrix) | 提供非负、有限且至少一项为正的有效权重 W。程序不再乘先验 |
| DecisionWeights.from_weights(false_positive=…, false_negative=…) | 行为健康、损伤，列为放行、报警，对角为零，其余两项为误报和漏报有效权重 |
| DecisionWeights.from_costs(costs, priors) | 每行原始代价 C 乘一次该状态先验概率，Wᵢⱼ = πᵢ Cᵢⱼ。先验非负，和为 1 |

规则在真实状态 i 下选择动作 j 的概率为 Pᵢⱼ。每行概率和为 1。风险 **R = Σᵢⱼ Wᵢⱼ Pᵢⱼ**。二分类且正确动作代价为零时，EII = 误报权重 × 误报率 + 漏报权重 × 漏报率。每项决策都必须给出权重。sample_weight 表示观测质量，metric_weights 表示排名偏好，二者都不能代替误判后果。不要跨不同目标直接比较风险大小。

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

## 5　阈值、贝叶斯和自定义规则

**study.add_decision(name, *, states, actions, weights, rule="threshold", source="empirical", grid=None, thresholds=None, boundary="upper", custom=None, points=4096)** 注册问题并返回 study。问题名称须唯一。solve(name) 返回按来源索引的字典，solve_all() 先按问题名、再按来源索引。source="both" 分别计算经验和拟合结果。

**threshold** 假设动作随观测值从小到大依次排列。指定 thresholds 可锁定 K−1 个非递减阈值。传入严格递增的有限 grid 可搜索最优阈值。两项互斥。经验模式默认搜索所有不同观测值形成的分割。拟合模式须给出网格或固定阈值。优化还会考虑正负无穷和相同阈值，允许恒定动作和跳过某个动作。二动作使用前后累加，多动作使用动态规划。在给定分箱内寻找最小风险的有序规则。相等时优先序号较小的动作。默认 upper 使落在阈值上的点进入高一档，lower 则留在低一档。

**bayesian** 对每个 x 选择使 Σᵢ Wᵢⱼ fᵢ(x) 最小的动作。经验模式只接受训练支持集内的观测，未见值会报错。连续测量上直接使用经验贝叶斯容易记住样本。拟合模式要求全为密度或全为概率质量函数，二者不能混用。所有状态的似然都为零时拒绝预测。

**custom** 用 custom(x, ctx) 返回一个已声明的动作名称。x 是单个浮点数。Context 中有 name、di_name、states、actions、weights、source，只有训练时的各状态资料。不会传入当前观测的真实标签。用户应保持回调和拟合对象不变以确保规则锁定。贝叶斯与自定义规则不接收阈值选项。

| 拟合对象的用途 | 所需向量方法 |
| --- | --- |
| 阈值与分箱 | cdf(x)，可选 sf(x) 提高尾部精度。离散模型建议给 cdf_left(x) 表示严格小于，否则使用相邻较小浮点数近似左极限 |
| 非分箱度量、自动确定箱界、贝叶斯或自定义规则积分 | ppf(q)，返回同形且随 q 非递减的有限分位数 |
| 贝叶斯预测 | logpdf 或 pdf，离散时用 logpmf 或 pmf。优先对数形式 |

拟合阈值概率直接用分布函数。拟合的贝叶斯和自定义规则用 q=(k+0.5)/points 的中点积分。增加 points 并检查收敛。默认 4096 点可能遗漏低概率高代价事件。估计为零不能作为安全证明。

## 6　验证、结果和 CSV

~~~python
from decipath import export_csv

locked = results["screen"]["fitted"]
check = locked.evaluate({"damaged": [.31, .47], "healthy": [.13, .19, .24]})
assert check.thresholds == locked.thresholds
print(check.risk, check.probabilities)
export_csv([locked, check], "validation.csv")
~~~

**DecisionResult** 的 predict(x) 返回动作名，predict_many(x) 接收一维向量并返回动作列表。evaluate(states, source="empirical", points=None) 按原状态名重新对齐，保持训练规则不变，返回新的结果。可用经验观测验证拟合规则。

**compare_risk(candidates, *, name, states, actions, weights, rule="threshold", source="empirical", grids=None, boundary="upper", points=4096, custom=None, validation=None, evaluation_source="empirical")** 对全部候选使用同一个决策。states 为指定行序的状态名序列。grids 是每项指标各自的网格字典。传入 validation 时须包含同名候选和所需状态，按 evaluation_source 重新计分。一次只选择一种训练来源。返回 RiskComparison，results 按指标名索引，best 含风险最低的全部名称。没有验证集时报告训练风险。用验证集选过指标后，最终性能评估还需要独立测试集。

| 输出 | 字段与解释 |
| --- | --- |
| DecisionResult | name、di_name、states、actions、rule、source、evaluation_source、re_evaluated，区分训练与重评分 |
| 规则记录 | boundary、thresholds、method、points。method 为 empirical、cdf 或 midpoint，只有中点积分记录 points |
| 计算结果 | weights、probabilities、contributions 分别为 W、P 和逐元素乘积。risk 为全部贡献之和 |
| Ranking.to_csv(path) | 每个指标和度量一行，含状态方向、来源、度量方向、分数、单项名次、汇总规则和权重、综合分、最优标记、错误、箱界和积分点数 |
| DecisionResult.to_csv(path)、RiskComparison.to_csv(path)、export_csv(results, path) | 每个状态与动作组合一行。含指标、决策和规则标识、从 0 开始的行列编号、权重、条件概率、贡献和总风险。总风险在每行重复，汇总时只累加 contribution |

输出使用带 BOM 的 UTF-8，同名文件会覆盖。阈值为 JSON 列表，无穷值以字符串记录。CSV 不保存可执行回调、模型或原始波形。

[完整联调](../examples/udwave_bridge.py) 使用独立生成的训练和验证测量，排除同次测量与自身的比较。先固定公共时间窗，依次计算六个 DI，检查内存与 CSV 的观测、权重、配对、概率和风险。实际研究应先按试件或独立安装划分，再选窗、配对和拟合。共享测量的多个配对不能当作独立实验。所有示例使用合成数据。
