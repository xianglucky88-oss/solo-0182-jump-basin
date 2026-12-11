# 连续时间跳转过程推演

给定有限状态生成元和初始概率，计算首达、停留和阶段传播；由稀疏快照平滑隐路径并估计绑定速率。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q jumpbasin examples
python3 -m examples.workflows all
```

`Generator` 按状态和物理边定义跳率，`evolve` 和 `evolve_schedule` 返回瞬时概率与时域累计停留。`first_passage`、`stationary`、`simulate` 和 `fit_observed` 处理首达、平稳、物理路径和暴露拟合。 `smooth_snapshots` 处理带硬状态或软传感权重的时点序列。`fit_snapshots` 使用同一生成元的多条观测序列拟合受界或绑定的物理边。

运行单个场景时将 `all` 替换为下面的名称。

分布式周期批查询的最小用法：

```python
from jumpbasin import (
    Generator, Rate, Phase, PeriodicSchedule, BatchSegment,
    PeriodicQuery, run_partition,
)

cycle = PeriodicSchedule(
    "physical-cycle",
    (Phase(1.0, Generator(("work", "ready"),
                          (Rate("work", "ready", 0.7),))),),
)
# 批界可以落在周期内部；所有时间坐标都相对于同一周期原点。
segments = (
    BatchSegment("batch-0", cycle, 0.0, 2_300_000.3),
    BatchSegment("batch-1", cycle, 2_300_000.3, 10_000_000.0),
)
queries = (
    PeriodicQuery("q0", "batch-0", cycles=10**6, phase=0.25,
                  probability_tolerance=1e-8, occupancy_tolerance=1e-6),
    PeriodicQuery("q1", "batch-1", cycles=9_000_000, phase=0.5),
)
result = run_partition(segments, queries, initial="work",
                       shuffle_reports=True, seed=1)
answer = result.answers[0]
print(answer.probability, answer.probability_interval)
print(answer.occupancy, answer.occupancy_interval)
print(answer.probability_valid, answer.occupancy_valid)
```

`BatchWorker(segment, queries).prepare()` 可在交接状态到达前预建查询所需的周期块；`worker.run(handoff)` 产出 `SegmentReport`，`ReplyAggregator` 可按任意顺序接收报告。若某一误差半径超过该查询对应上限，`probability_valid` 或 `occupancy_valid` 为 `False`，但读数与区间仍会返回。

| 场景 | 可核对结果 |
| --- | --- |
| `transient` | 一向链的概率与停留量符合解析结果 |
| `passages` | 首达概率与截尾均值落在级数区间 |
| `chronology` | 非交换阶段顺序改变首达或终点概率 |
| `spatial-flow` | 物理跃迁次数和签名奖励可由停留量复算 |
| `communicating` | 唯一闭类可得平稳分布并标注可达性 |
| `physical-trace` | 物理记录回放一致，停留时间含右截尾 |
| `fitted-rates` | 估计已暴露速率并标记无暴露状态 |
| `exact-boundary` | 边界时刻跳转使用新阶段速率 |
| `checkpoints` | 重复时标返回同一快照且保留请求顺序 |
| `tiny-rate` | 极小正速率下保留有效停留时间 |
| `window-budget` | 超限时按预检结果退出 |
| `snapshot-likelihood` | 边缘化两个观测时刻之间的所有路径，提供绝对似然尾项 |
| `conditional-dwell` | 从端点证据计算条件驻留时长和物理跳数，排除虚跳 |
| `snapshot-smoothing` | 后续观测回传到早期状态，并保留软观测的权重 |
| `grouped-snapshot-fit` | 用条件统计量估计绑定边的共同速率，用真实似然检查迭代 |
| `periodic-batch` | 跨周期批界保持相位，对数平方级压缩长周期，并返回概率/停留误差区间与失效标记 |

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。新的分布式周期批查询入口见 `jumpbasin/periodic_batch.py`：`PeriodicSchedule`、`BatchSegment`、`PeriodicQuery`、`BatchWorker.prepare/run`、`ReplyAggregator` 与 `run_partition`。
