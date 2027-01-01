# UDwave Indicator 损伤指标与分布矩阵

[英文 API](api.md) · [完整示例](../examples/indicator_study.py) · [第一包联调示例](../examples/signal_bridge.py)

版本 0.1.0。使用 **udwave_indicator** 导入。对每个 DI，用户可以给出任意两个样本 ID，取回逐对计算的 ΔDI、来源记录、权重、经验分布和可选拟合模型。每一项指标各有一张矩阵。

![两组样本构成的四个有向 EDR 经验分布](distribution-matrix.svg)

图中横轴是 EDR 差异，纵轴是累计概率。每次测量包含七个脉冲，先在测量内部平均。参考件 A 有四次完整测量，B 有三次。A 与自身比较产生 16 个值，A 与 B 比较产生 12 个。EDR 的分母取被测端，所以调换参考端和被测端后，两个分布可能不同。图中使用合成信号。

## 1　先做一个可以手算的例子

在解压后的项目目录运行。需要 Python 3.10 或更高版本。

~~~sh
python -m pip install .
python examples/indicator_study.py --out indicator-output
~~~

该示例会生成两条收发路径的合成波形，按六个内置指标分别导出 CSV。使用自己的数据时可以跳过整个信号处理包。

~~~python
from udwave_indicator import compare, from_arrays

a = from_arrays("A", [[1, -1, 1, -1], [2, -2, 2, -2]], dt_s=0.5e-6)
b = from_arrays("B", [[.75, -.75, .75, -.75]], dt_s=0.5e-6)
d = compare(a + b, "EMI", fit="normal")
cell = d["A", "B"]
print(cell.samples)             # [0.25  0.625]
print(cell.empirical.cdf(.4))   # 0.5
print(cell.fitted.mean())       # 0.4375
d.to_csv("indicator.csv")
~~~

B 的幅值分别是 A 两次测量的 75% 和 37.5%。EMI 的分母取参考侧，所以两次差异是 0.25 和 0.625。要取得反方向的结果，使用 d["B", "A"] 即可。

## 2　输入方式

### 直接传入整理好的数组

**from_arrays(sample_id, values, *, dt_s, test_ids=None, ...)** 接受形状为 (测量次数, 时间点数) 或 (测量次数, 通道数, 时间点数) 的数组。每次完整测量生成一个 DIInput，返回元组。dt_s 是以秒为单位的采样间隔，test_ids 默认从字符串 "0" 开始。其他参数传给 DIInput。

**DIInput(sample_id, test_id, values, dt_s, item_id="0", protocol="default", unit="V", groups=(), sources=(), processing="direct", domain="time")** 也可逐条构造。

| 字段 | 约定 |
| --- | --- |
| sample_id | 试件或状态组的字符串编号 |
| test_id | 该样本内一次完整测量的字符串编号 |
| item_id | 同一次测量内一个 DI 输入的字符串编号，例如脉冲编号。以上三项共同构成唯一键 |
| values | 一维向量或二维矩阵，程序保存为只读的 float64 数组，行是通道，列是采样点 |
| dt_s、unit | 正的采样间隔与信号单位 |
| protocol、processing | 测量协议和预处理方法标识，实际条件变化时应更新 |
| groups | 有序的 (发射端编号, 接收端编号, 频率 Hz) 元组序列。通道和脉冲从 0 编号 |
| sources | Origin 元组，依次记录 tx、rx、frequency_hz、pulse、start、stop、start_s。原始区间左闭右开，start_s 为相对发射时刻的窗口起点 |
| domain | time 表示时序，spectrum 表示频谱，features 表示其他特征 |

一个分布矩阵内，各输入的形状、通道顺序、协议、单位、处理方式和数据域须一致。采样间隔相对容差为 1e-6。两边的测量次数可以不同。用户需确认物理测量协议是否可比，并为不同选窗和处理参数使用不同标识。

### 从 UDwave Signal 传递

假定 output 是第一包产生的 WaveformSet，folder 指向同一批导出的数据。两种读取方法任选其一。

~~~python
from udwave_indicator import prepare, read_windows

chosen = [(0, 0, 128000)]
inputs = prepare(output.iter_windows(), groups=chosen)
inputs_from_disk = prepare(read_windows(folder), groups=chosen)
~~~

**read_windows(directory)** 读取 udwave-signal/1 格式的 tests.csv、signals.csv、windows.csv 和 plan.json。按样本、测量、发射端、接收端、频率、脉冲六项关联。每个原始脉冲在表里连续排列，读取 [start, stop) 区间并从时间列减去 zero_s。保留字符串 ID 的前导零。

如果参考组和被测组分别导出，可以用 itertools.chain 串起两个 read_windows 迭代器，统一调用一次 prepare。已有自定义采集系统的用户可按下表直接生成普通字典，无需安装第一包。

| 字典字段 | 类型与要求 |
| --- | --- |
| sample_id、test_id、protocol、unit | 非空字符串 |
| tx、rx、pulse、frequency_hz | 前三个是非负整数索引，最后一个是正频率 |
| status | ok 或 fixed 表示可用窗口。其他值视为失败原因 |
| received、time_s | 成功记录需有等长有限向量，时间轴等间距，以秒为单位，相对于校正后的发射时刻 |
| sent、start、stop | 可选的发射信号和原始切片边界。边界同时提供或同时省略 |

失败与结构缺失分开处理。每次测量中，各选中通道应有相同的脉冲编号集合、窗口长度和采样间隔。重复编号、漏掉整条通道或漏一条脉冲记录会报错。检测失败时保留一行并填 status。

## 3　怎样把七个脉冲整理为 DI 的输入

**prepare(rows, *, groups=None, pulses="mean", layout="channels", steps=(), max_lag=0, channel="received", on_failure="raise", processor=None)** 输出可迭代的 Prepared 对象。groups 可显式指定顺序，默认选全部并按编号和频率排序。处理顺序为选通道、合并或保留脉冲、逐行变换、排列矩阵。

| 选择 | 行为 |
| --- | --- |
| channel | received 取接收信号，sent 取发射信号。只要所选记录中有一条缺少发射通道，该次测量的 sent 就不可用 |
| pulses="mean" | 每次测量内对同路径同频率的脉冲做算术平均 |
| median、trimmed_mean、rms | 分别取中位数、两端各去掉 10% 后取均值、逐点均方根 |
| first、last | 只取本次测量中编号最小或最大的脉冲 |
| aligned_mean | 在同一次测量内，用互相关估计相对首脉冲的整数位移，各路径共享位移。max_lag 必须大于 0 且小于一半记录长度，两端各截去 max_lag 点 |
| each | 每个脉冲单独产生一个 DIInput。多路径按相同脉冲 ID 配套 |
| stack | 各脉冲直接叠为矩阵行，先按组再按脉冲排列，各次测量要求相同的脉冲编号 |
| layout | channels 保持各行独立，concat 按组的顺序首尾拼接，适用于需要单行输入的扫频策略 |

**steps** 是有序的名称序列。可用 demean、detrend、hann、hamming、blackman、tukey、envelope、zscore、rms_normalize、peak_normalize、diff、rectify、spectrum、power。频谱和功率谱分别取单侧 FFT 的模及模平方，只能放在最后一步，供自定义 DI 使用。对幅值归一化可能抹去实际能量损失，拼接也可能引入边界突变。

**on_failure** 默认 raise，报告失败的位置和原因。drop_test 去掉含失败项的整次测量。drop_pulse 在全部选中路径中同步去掉有问题的脉冲编号。若一次测量的脉冲全部失效则移除该次测量。没有任何可用记录时会报错。

**inputs.rejected** 按失败源窗口列出样本、测量、路径频率组、脉冲和原因。把完整 Prepared 传给 compare 可保留此日志。若损伤本身可能让波包消失，请按试件检查缺失率。只分析剩余窗口可能带来偏差。

### 自定义整理函数

用户可传入普通函数、闭包或可调用实例，替代内置的 channel、pulses、steps 和 layout。groups 和 on_failure 仍生效。

~~~python
def custom(m):
    return m.item(m.received.mean(axis=1), processing="my-average-v1")

inputs = prepare(rows, processor=custom)
~~~

回调每次接收一个完整的 **Measurement**。m.received、m.sent 和 m.time_s 的轴顺序均为 (组, 脉冲, 时间点)。另有 groups、pulses、dt_s、sample_id、test_id、protocol、unit、sources。没有完整发射通道时 sent 为 None。

返回单个 DIInput，或包含多个 DIInput 的可迭代对象。**m.item(values, *, item_id="0", processing="custom", pulse=None, dt_s=None, domain="time")** 自动带上来源标识。给 pulse 时仅记录该编号的来源。若改变采样率，需相应指定 dt_s。一次测量返回多项时，须为每项给不同 item_id。

## 4　内置的六个 DI

与选择性浸出研究稿对照，R 表示参考，T 表示被测。内置 DI 使用时序。传字符串名称即可使用默认参数，也可以传入配置好的 Indicator。计算结果是逐对的标量 ΔDI。

| 指标 | 要求 | 计算约定 |
| --- | --- | --- |
| EMI | 一行 | 式（9）。单侧复数 FFT 对应频点之差的模求和，除以参考侧幅值之和。emi_mode="magnitude" 改为先取模再求差的绝对值 |
| EDR | 一行 | 式（11）。两侧各自对连续小波变换系数的模求和，取两总量之差的绝对值，除以**被测侧**总量 |
| IDC | 一行 | 式（12）。每个参考时刻的小波列与全部被测列求 Pearson 相关，取最大相关后对所有参考列求均值，再用 1 减去该均值 |
| SC | 一行 | 式（13）的文字与公式对标准差归一化存在两种读法。默认按文字使用 1 − corr(R,T)。sc_mode="literal" 按式面计算 1/σR² − corr(R,T)/(σR σT)，取总体标准差，结果受尺度影响且可能为负 |
| MIEM | 至少两条不同路径 | 式（14）至（16）。用 PyEMD 提取第一本征模态，取 Hilbert 包络平方，用梯形法按秒积分。积分向量与自身做外积，取两矩阵元素差的最大绝对值，除以两矩阵最大值中较大者 |
| CSDI | 两条同步路径 | 式（17）至（18）。用 Welch 方法和 Hann 窗计算两路径幅值平方相干谱。两侧相干谱之差的二范数除以参考谱二范数 |

EMI 和 CSDI 的 band_hz 是频率闭区间，默认全单侧频点，包含直流。EDR 和 IDC 默认在 PyWavelets 中采用实 Morlet 小波 morl，scales 为 1 到 40 的整数。可按实验修改 wavelet 和 scales。为保证跨版本一致性，小波积分精度 precision 默认固定为 10。支持该参数的 PyWavelets 版本可设为 8 至 20，例如改成 12 加密网格。IDC 要求实数小波列，按 block_size=256 个参考列分块处理，避免生成整张时间点平方大小的临时矩阵。

CSDI 需要同频率、同时间起点的同步窗口。直接传矩阵时由用户确认同步。默认 nperseg 取 256 和记录长度整除 2 中的较小值，noverlap 取 nperseg 整除 2，nfft 取 nperseg。至少需要两段有效的 Welch 分段。

~~~python
from udwave_indicator import Indicator

emi = Indicator("EMI", band_hz=(0, 256000))
csdi = Indicator("CSDI", nperseg=47, noverlap=23, nfft=512,
                 band_hz=(115000, 141000))
~~~

以上采用研究稿针对 90 点分析窗给出的频带和 Welch 设置。其他仪器和采样率请重新检查参数。遇到分母为零、常量相关向量、无法提取 IMF 或相干谱存在零功率频点等情形，程序报错，便于追查。合成示例用于数值与接口验证，不代表原始实验的复现。

## 5　配对和矩阵查询

**compare(inputs, indicator=None, ...)** 返回 DIMatrix。d.ids 给出样本 ID 顺序，d.shape 为样本数的平方矩阵尺寸。d["A","B"] 只计算这一格。d.compute() 返回所有有序单元组成的字典，也可以指定键列表。每个输入的 FFT、小波矩阵或其他中间结果按需缓存。d.clear() 释放特征和单元缓存。若改规则或参数，请创建另一张矩阵。

| 参数 | 说明 |
| --- | --- |
| pairing="cartesian" | 全部输入交叉比较。matched 仅匹配相同的 test_id，同一测量对内部仍对每个 item 交叉比较。也可传函数 (left, right)，返回不重复的零基索引对 |
| self_pairs="all" | 仅影响样本与自身的比较。all 保留全部有序对。exclude 移除同一次完整测量与自身的所有比较。unique 依测量首次出现顺序只保留不同测量的一种方向 |
| symmetric=False | 仅对确实对称的自定义指标声明为 True。内置只允许 MIEM 和默认 SC 采用 unique。自定义配对需提供待保留的方向 |
| weights="measurement" | 默认让每个完整测量对获得同样的总概率质量。uniform 则每个输出值等权。可提供接收两个 DIInput 的函数，返回非负权重 |

相同数值不会被丢弃。例如不同次测量完全相同，仍保留这个真实的零差异。matched 与 exclude 同时使用时，对角格没有可用配对，查询该格会报错。此时可只指定有意义的键。

四次参考和三次被测，七个脉冲平均后得到 4 × 3 = 12 个 ΔDI，改成 each 时有 4 × 3 × 7 × 7 = 588 个。两者来自同一批七次完整测量。不能把 588 当作独立实验次数。做独立验证时，在选窗和配对前先按试件或独立安装划分数据。

### 自定义 DI

~~~python
import numpy as np
from udwave_indicator import Batch, compare

def peak_gap(ref, test):
    return np.max(np.abs(ref.values - test.values))

def vectorized(left, right, indices):
    values = [peak_gap(left[i], right[j]) for i, j in indices]
    return Batch(values, indices)

scalar = compare(a + b, peak_gap, name="peak-gap", symmetric=True)
batch = compare(a + b, name="batch-gap", batch=vectorized)
np.testing.assert_allclose(scalar["A","B"].samples, batch["A","B"].samples)
~~~

标量函数接收两个 DIInput，返回一个有限实数。批量函数接收左右两组 DIInput 元组和允许的索引对。返回 **Batch(samples, indices, weights=None)**，每个数值必须有一个合法来源对。一对输入可以产生多个 ΔDI，按输出次序重复其索引。批量可选权重乘入原配对权重后再归一化。两种函数均需给出 name。

## 6　经验分布、拟合与下游接口

| Cell 字段 | 内容 |
| --- | --- |
| indicator、reference_id、test_id | 指标名及这一格的两个样本 ID。具体某次测量的编号应读取 pair.reference.test_id 和 pair.test.test_id |
| samples、sample_weight | 原始 ΔDI 一维数组，以及相同长度、总和为 1 的概率权重，均为只读 |
| pairs、rejected | 逐条来源 Pair 以及当前两组的失败窗口记录 |
| empirical | 加权经验分布，可读 support、mass，调用 cdf、cdf_left、pmf、ppf、rvs |
| fit、fitted | 前者为完整拟合诊断，后者为可调用的分布对象或 None |

**cdf(x)** 表示 P(X ≤ x)，**cdf_left(x)** 表示 P(X < x)。**ppf(q)** 取首个累计概率达到 q 的观测值。**rvs(size, seed=...)** 支持固定随机种子抽样。经验分布在相同取值上累加概率，samples 及原始配对仍全部保留。

**fit_distribution(samples, method="empirical", *, sample_weight=None, candidates=("normal","lognormal","gamma","weibull"), bins=16)** 可独立调用。返回 FitResult(model, family, divergence, skipped, bins)。在 compare 内用 fit 指定方法。

- empirical 为默认，只保留经验分布。normal、lognormal、gamma 和 weibull 使用加权极大似然。后三种将位置固定为零，要求有效样本严格为正，不会暗中加偏移。
- kde 使用高斯核与 Scott 带宽，histogram 使用分段均匀密度。正态和高斯核可能给负值分配概率，请结合指标的取值范围判断。请求内置拟合时，常量样本返回单点分布 point_mass。
- auto 用统一等宽分箱，额外纳入两端尾部概率，比较以 2 为底的 Jensen–Shannon 散度。选择分数最小的候选，并列时按候选顺序选择。divergence 保存各项分数，skipped 说明排除原因。该比较使用拟合数据本身，受分箱数影响。把 histogram 放入候选可能因复用了分箱而得到接近零的散度。
- 自定义拟合函数接收 (samples, normalized_weights)，返回支持向量化 cdf 的分布。拟合后若需数值积分，请提供 ppf。贝叶斯规则另需密度或概率质量函数，优先提供 logpdf 或 logpmf。离散分布建议另给 cdf_left。

**cell.evidence()** 输出普通字典，含 samples、sample_weight、fitted、metadata。可直接传给决策原型的 Evidence(**cell.evidence())。原始样本和拟合对象同时保留。这里的观测权重只决定样本质量，误报、漏报和行动代价由决策端另行定义。

**d.to_csv(path, keys=None)** 导出带 BOM 的 UTF-8 长表，同名文件会覆盖。默认导出全部方向，也可指定 keys=[("A","A"), ("A","B")]。每行记录一个 ΔDI 和权重，以及两端的测量、脉冲来源、协议、单位、采样间隔、处理方式、参数和拟合诊断。嵌套字段用 JSON。CSV 不含可执行对象和原始电压。复现实验时还需保存原始数据、选窗计划、失败日志、拟合配置、回调代码以及版本。
