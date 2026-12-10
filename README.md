# 连续时间跳转过程推演

由有限状态稀疏速率、日程及初始分布计算瞬态、首达和占据奖励，带离散跳数截断误差、分段结果及事件轨迹。

## 运行

需要 Python **3.11.2**，仅使用标准库。在仓库根目录运行。

```sh
python3 -m compileall -q jumpbasin examples
python3 -m examples.workflows all
```

`Generator` 按状态和物理边定义跳率，`evolve` 和 `evolve_schedule` 返回瞬时概率与时域累计停留。`first_passage`、`stationary`、`simulate` 和 `fit_observed` 处理首达、平稳、物理路径和暴露拟合。

运行单个场景时将 `all` 替换为下面的名称。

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

见 [计算规格](PROJECT_SPEC.md) 中的输入约定、数值与资源边界。
