# UDwave Signal 信号处理与数据接口

[English API](api.md) · [可运行示例](../examples/packet_study.py) · [群速度表样例](../examples/dispersion.csv)

本手册适用于 udwave-signal 0.1.0。给定每次实验的发射和接收信号，程序按收发路径和激励频率选取波包。输出保留原信号、截取区间、实际到达时间以及质量标记。后续 DI 程序可以自行选择平均、逐对计算或其他处理方式。

## 1　运行已知答案的合成实验

在含有 pyproject.toml 的包目录中使用 Python 3.10 或更高版本。

~~~sh
python -m pip install .
python examples/packet_study.py --out example-output
~~~

![合成实验中的早到波包和更强的晚到回波](packet-selection.svg)

参考件 A 有 5 次安装，每次 7 个脉冲。发射零点取接收通道的电磁串扰峰。只在发射后 70 至 245 微秒内寻找波包，排除 310 微秒附近的强回波。图中每次安装画一条代表性脉冲包络，统计用到了全部 35 条记录。

| 检查项 | 预期结果 |
| --- | --- |
| 参考件 | 选中中心 120 µs 的波包，5 次均检出，到达时间样本标准差约 0.395 µs |
| 群速度对照 | 在给定的合成表和容差下，L(0,2) 与 F(1,3) 均相容 |
| 待测件 B 的首次测量 | 窗口保持在 120 µs，实际到达时间为 123 µs，保留 3 µs 的时移 |
| 待测件 B 的第二次测量 | 目标消失，另有更强回波，标记 target_missing |
| 数据交接 | 过滤失败项后，矩阵有 7 行、144 列。导出再读回的矩阵逐值一致 |

示例和波速表均为合成数据。此测试验证处理逻辑。实际设备的时延、噪声阈值、波包可重复性和损伤敏感性需要另行校准。

## 2　把测量交给程序

所有公开对象均从 **udwave_signal** 导入。时间用秒，频率用 Hz，长度用 m，速度用 m/s。数组和传感器编号从 0 开始。一个 TestSet 表示一次完整测量，多次安装分别给不同 test_id。

~~~python
import numpy as np
from udwave_signal import Trace, TestSet, Settings, process

t = np.arange(1500) * 0.25e-6
d = t - 120e-6
y = np.cos(2*np.pi*128000*d) * np.exp(-0.5*(d/5e-6)**2)
trace = Trace(t, y, trigger_s=0.0)
test = TestSet("A", "run-01", [[1]], {(0, 0, 128000, 0): trace})
cfg = Settings((80e-6, 180e-6), 36e-6, method="peak")
result = process([test], cfg)
values, ids = result.matrix((0, 0, 128000))
print(values.shape, ids)
~~~

### 输入结构

- **Trace(time_s, received, *, sent=None, trigger_s=None)** 保存一个脉冲的记录。时间和各通道是一维有限实数数组，等长、至少三个点。时间严格递增且等间隔，采样间隔的相对容差为 1e-6。输入复制为只读 float64，dt_s 为采样间隔。高精度计时建议使用相对时间轴。
- **TestSet(sample_id, test_id, mask, traces, *, protocol="default", unit="V")** 中 sample_id 是样本或试件状态组，test_id 是一次测量。两者组合唯一。protocol 标记测量协议，unit 标记信号单位。四项均为非空字符串。实际测量条件是否一致由使用者确认。
- **mask** 为 N × M 的 0/1 矩阵，行代表发射端，列代表接收端。启用路径必须有记录，关闭路径不传记录。缺失数据不能用零填充。
- **traces** 是字典。键为 Key(tx, rx, frequency_hz, pulse) 或等价元组，值为 Trace。各路径和频率可有不同的脉冲数。频率为正且低于奈奎斯特频率。**Group(tx, rx, frequency_hz)** 是少了脉冲编号的分组键。

### 多通道矩阵入口

~~~python
import numpy as np
from udwave_signal import TestSet

# 示例仅演示形状，使用时替换为真实测量
t = np.arange(1600) * 0.25e-6
rx = np.zeros((2, 3, 2, 7, len(t)))
tx = np.zeros((2, 2, 7, len(t)))
# rx 的轴依次为发射端、接收端、频率、脉冲、时间
# tx 可以同形，也可以省略接收端这一轴
test = TestSet.from_arrays(
    "A", "01", [[1, 0, 1], [0, 1, 0]],
    time_s=t, frequencies_hz=[128000, 160000],
    received=rx, sent=tx, trigger_s=0.0, protocol="bench-v1", unit="V",
)
~~~

例如 rx 形状为 (2,3,2,7,T)，tx 形状为 (2,2,7,T)。只读取 3 条启用路径，共 42 条脉冲记录。这里只能给统一的触发时刻。若每条记录的触发时刻、长度或脉冲数不同，使用前述字典。

### 连续记录切分

~~~python
from udwave_signal import split_train

pulses = split_train(continuous, source="sent", search_s=(0, 0.010),
                     min_height=0.4, separation_s=0.001,
                     segment_s=(-20e-6, 400e-6))
traces = {(0, 0, 128000, p): tr for p, tr in enumerate(pulses)}
~~~

continuous 是含多次激励的 Trace。source 可选 sent 或 crosstalk。这里的 search_s 是原始记录上的绝对区间。程序搜索包络峰，要求最小峰高和峰间隔为正。segment_s 相对峰值，必须包含零。返回的 Trace 元组沿用原时钟，各峰时刻写入 trigger_s。无峰返回空元组，分段重叠或越界会报错。扫频时按激励日志给每个脉冲分配实际频率。使用串扰切分前请核对触发次数，避免把强回波误认为下一次发射。

## 3　定义发射零点与波包搜索

所有窗口采用左闭右开区间。**Settings(search_s, width_s, ...)** 控制单条记录的检测。搜索窗限制候选峰，提取窗可超出搜索窗，但不能超出原记录。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| search_s | 必填 | 相对校正后发射零点的延迟区间，起点非负 |
| width_s | 必填 | 以窗口中心为对称点的完整宽度 |
| method | stable | 稳定性、最大峰、首峰、模板或固定窗，见下表 |
| zero | trigger | trigger 取 Trace.trigger_s，manual 用人工时刻，sent 取发送通道峰，crosstalk 取接收通道的串扰峰 |
| zero_search_s | None | 只在 sent 或 crosstalk 时提供，必填，使用原记录绝对时间 |
| manual_zero_s | None | 只在 manual 时提供，必填，使用绝对时间 |
| offset_s | 0 | 校正后零点等于识别出的时刻加这个有符号偏移 |
| zero_min_height | 0 | 发射标记最小包络峰高，与信号同单位 |
| min_height | 0 | 回波最小包络峰高，模板匹配时为去局部均值后的最小均方根幅值 |
| relative_height | 0.15 | 取窗内最大包络峰的一定比例，范围 0 到 1。与绝对门槛取较大者 |
| separation_s | width_s / 2 | 单个脉冲内候选波包的最小间隔 |
| tolerance_s | width_s / 4 | 同一目标在重复测量之间允许的最大延迟偏差 |
| min_coverage | 0.8 | 完整参考测量中至少有多少比例检出该目标，范围 (0,1] |
| min_tests | 2 | 至少多少次不同的完整测量检出目标，不能小于 2 |
| fixed_s | None | 只在 fixed 模式给出，中心延迟须位于 search_s 内 |
| template | None | 同采样间隔的一维非恒定模板，奇数长度，至少 3 点 |
| min_correlation | 0.7 | 绝对归一化相关系数的门槛，范围 (0,1] |
| band_hz | None | 检测时可用四阶原型的巴特沃斯带通滤波器前后向滤波，通带在零与奈奎斯特频率之间 |

**detect(trace, settings)** 返回 Detection(zero_s, peaks, status)。每个 Peak 包含 delay_s 和 score。串扰只提供时间基准，电缆和仪器的延迟需实测校正。发射搜索窗内取最强包络峰，务必把后续导波排除在该窗外。

提取回波候选时先截取搜索窗并去中位数，可选滤波，再使用补零希尔伯特变换提取包络。模板模式仅在完全重叠处计算局部归一化互相关绝对值，容许极性反转。模板须与滤波设置兼容。检测处理不改写导出的原始电压。含噪实验建议先用纯噪声段估计正的绝对峰高门槛，避免在纯噪声里选出假峰。

| method | 选择方法 |
| --- | --- |
| stable | 按相同条件的重复测量学习共同窗口。可选提供模板寻找候选 |
| peak | 逐脉冲取合格的最大包络峰 |
| first | 取最早的合格包络峰。峰时刻与起振时刻可能不同 |
| template | 逐脉冲选择相关系数绝对值最大的模板中心 |
| fixed | 直接使用指定窗口。无实测峰时刻、表观速度或实测模态匹配 |

### 选择最稳定的波包

1. 按路径、频率分组，以实测候选延迟和相邻候选的合适中点作为初值。每个脉冲最多贡献一个与当前中心最接近的候选，要求落在容差和提取窗内。
2. 每次完整测量取命中脉冲的延迟中位数，再取各次测量中位数的中位数作为中心。最多更新 32 次，仅保留中心自洽的候选组。相近的重复候选优先保留命中测量次数更多者，再看脉冲命中数。
3. 一次测量至少有一个脉冲匹配即视为该次检出。先满足 min_tests 与 min_coverage，再按测量级中位数的样本方差从小到大选。方差相同时依次偏好覆盖率高、命中脉冲多、时刻早的候选。没有检出目标的测量保留在分母中。
4. 这是一种局部匹配方法。相邻波包靠得太近时，过宽容差可能合并目标。请检查候选记录，必要时缩小搜索窗。稳定性与损伤敏感性应分别验证。

## 4　校准一次，复用窗口

~~~python
from udwave_signal import Settings, fit, PacketPlan

cfg = Settings((70e-6, 245e-6), 36e-6, zero="crosstalk",
               zero_search_s=(10e-6, 38e-6), min_height=0.35)
plan = fit(reference_tests, cfg)
plan.save("plan.json")
loaded = PacketPlan.load("plan.json")
result = loaded.apply(new_tests)
~~~

**fit(tests, settings, *, distances_m=None, dispersion=None, mode_tolerance_s=None, selector=None)** 要求校准测量来自同一个 sample_id。可以共享一个 Settings，也可以传按 Group 索引、覆盖全部路径与频率的配置字典。**plan.groups[group]** 返回 Selection，含 settings、candidates、selected、center_s、dt_s、distance_m 和 matches。没有合格候选时 selected 为 None。

**plan.apply(tests)** 可用于其他试件，要求路径掩码、协议、单位、路径与频率集合、各组采样间隔一致。两侧测量次数、脉冲数和记录长度可以不同。stable 模式保留参考中心，实际到达时间另存。peak、first、template 会按每条新记录重新定位。**process(tests, settings, ...)** 在同一个样本组上连续执行校准和应用，适合检查。独立验证时，应在选窗前按试件或安装分组划分数据。

### 自定义稳定性准则

~~~python
def earliest(group, eligible):
    return min(eligible, key=lambda track: track.center_s)

plan = fit(reference_tests, cfg, selector=earliest)
~~~

回调接收 Group 和已过覆盖率筛选、按默认规则排好的非空 Track 元组。返回其中一个 Track，或返回 None 放弃选择。可读字段为 center_s、variance_s2、std_s、coverage、hits、total、pulse_hits 和 test_delays。最后一项是 (test_id, 该次延迟中位数) 对。计划只保存选择结果和回调名称，读取 JSON 不执行外部代码。重新校准需另存回调源码。

### 对照外部 SAFE 结果

**Dispersion(rows)** 接收 (模态名, 频率 Hz, 群速度 m/s) 三元组。使用 SAFEDC 或 GUIGUW 时，先将其导出结果整理为每个模态分支、每个频率一行的表。程序不解析专有工程文件。模态名含逗号的 CSV 字段应加双引号。

~~~python
from udwave_signal import Dispersion
table = Dispersion.from_csv("modes.tsv", delimiter="\t", skiprows=1,
    mode="branch", frequency="f", velocity="vg",
    frequency_unit="kHz", velocity_unit="mm/us")
plan = fit(reference_tests, cfg, distances_m={(0, 0): 0.60},
           dispersion=table, mode_tolerance_s=3e-6)
~~~

默认表头是 mode、frequency_hz、group_velocity_m_s，逗号分隔，跳过 0 行。支持 Hz、kHz、MHz 及 m/s、km/s、mm/us。每个分支应有独立名称。要求正的群速度和实际传播长度，反射路径要计入全程。提供频散表时需为所有启用路径提供长度。只给长度可以计算表观速度。

**table.match(frequency_hz, distance_m, delay_s, *, tolerance_s)** 对各分支的群速度做线性插值，不外推。预测延迟等于长度除以群速度，残差等于观测值减预测值。返回容差内的全部 ModeMatch，按残差绝对值排序，字段为 mode、velocity_m_s、predicted_s、residual_s。未指定 mode_tolerance_s 时采用对应组的 tolerance_s。先按测量选窗，再看可能匹配的模态。允许多个或零个结果，无法由此证明模态成分、占比或稳定原因。

## 5　读取原始时间序列与质量信息

**WaveformSet** 保留 tests、plan 和 records。记录按传入的测量顺序排列，每次测量内部按 Key 排序。每个 Waveform 含 sample_id、test_id、key、完整 trace、status、zero_s、center_s、arrival_s、start、stop、distance_m、velocity_m_s、peaks 及 matches。window 为原始接收信号切片，time_s 为相对校正后零点的时间轴。

| 状态 | 含义 |
| --- | --- |
| ok | 成功识别目标并截取完整窗口 |
| fixed | 人工固定窗口已截取，未经峰值确认 |
| zero_missing | 无发射基准、基准窗越界或峰高不足 |
| invalid_gate | 回波搜索窗越界或太短 |
| no_packet | 没有合格的回波候选 |
| no_stable_track | 校准没有合格目标，或回调放弃选择 |
| target_missing | 存在其他候选，锁定目标缺失 |
| invalid_window | 截取窗越界或为空 |

失败记录的 window 为 None。请按试件统计缺失情况。若损伤本身会导致波包消失，直接丢弃可能改变后续 DI 分布。

- **result.matrix(group, drop_failed=False)** 返回原始接收矩阵及逐行 (sample_id, test_id, pulse) 标识。每行为一个脉冲，列为时间采样点。遇到失败默认报错，显式 drop_failed=True 才可过滤。长度不齐或无可用窗口会报错。
- **result.iter_windows()** 逐条输出普通字典，键为 sample_id、test_id、tx、rx、frequency_hz、pulse、protocol、unit、status、zero_s、center_s、arrival_s、start、stop、time_s、received、sent。最后三项为截取后的数组或 None。下游代码无需导入任何 UDwave 类。

### 文件约定 udwave-signal/1

**write_tests(tests, directory)** 写出两张 UTF-8 输入表。**read_tests(directory)** 读回 TestSet 元组。**result.export(directory)** 另外写出窗口表和计划。目标目录下同名文件会覆盖。空字段表示缺失。

| 文件 | 字段与用途 |
| --- | --- |
| tests.csv | sample_id、test_id、protocol、unit、mask。最后一列为 JSON 矩阵 |
| signals.csv | sample_id、test_id、tx、rx、frequency_hz、pulse、trigger_s、time_s、sent、received。每采样点一行，每个脉冲连续排列，触发时刻全段相同，sent 整段填写或整段留空 |
| windows.csv | 与 signals.csv 前六列相同，再加 status、zero_s、center_s、arrival_s、start、stop、distance_m、velocity_m_s、peaks、matches。后两列为 JSON 数组 |
| plan.json | 格式版本、参考样本和测量编号、协议、单位、掩码、选择器名称、每组参数、候选统计、选中目标、传播距离与可选频散表 |

其他程序按前六列关联信号和窗口。在每个脉冲内部，从下标 0 开始取 [start, stop)，再从时间列减去 zero_s，即可复原选中的时序。样本和测量 ID 以字符串读取，保留前导零。若需完整复现实验，请另外保存校准数据、程序版本和自定义函数。
