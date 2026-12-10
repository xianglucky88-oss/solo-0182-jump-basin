# 连续时间跳转过程推演

给定有限状态生成元和初始概率，计算首达、停留和阶段传播；由稀疏快照平滑隐路径并估计绑定速率。

## 输入与输出

`Generator` 按状态和物理边定义跳率，`evolve` 和 `evolve_schedule` 返回瞬时概率与时域累计停留。`first_passage`、`stationary`、`simulate` 和 `fit_observed` 处理首达、平稳、物理路径和暴露拟合。 `smooth_snapshots` 处理带硬状态或软传感权重的时点序列。`fit_snapshots` 使用同一生成元的多条观测序列拟合受界或绑定的物理边。

## 计算约定

最多 256 个命名状态，跳率为有限正值，离开率由物理边求和。分段生成元使用同一状态顺序，路径的边界跳转归入新阶段。首次进入目标通过吸收模型计算，路径采样只发出物理跳转。 时点以零为起点且严格递增。快照似然权重取值 [0,1]，用于前向归一与后向证据传播。窗口截断上界作用在未归一似然上，条件驻留和跳数是有限级数估计。EM 保留迭代似然上下界，组外边保持原速率，未接受的迭代保留最后一组已接受速率。

## 数值及资源边界

泊松均匀化的每个窗口均值至多 12。瞬时质量和停留值保留未归一的级数截断结果。`mass_error` 和 `occupancy_error` 分别描述对应的级数截断，浮点舍入另有数值误差。`stationary` 要求唯一闭类。

## 模块职责

| 模块 | 职责 | 定义 |
| --- | --- | --- |
| `jumpbasin/absorb.py` | Install absorbing goals without renumbering the original states. | absorb |
| `jumpbasin/advance.py` | Propagate state and integrate occupation in the same jump-number sweep. | advance |
| `jumpbasin/balance_solve.py` | Solve normalized balance equations with scaled partial pivoting. | solve |
| `jumpbasin/bridge_series.py` | Forward and reverse uniformization with sufficient statistics for each short window. | action, window_statistics |
| `jumpbasin/classes.py` | Kosaraju decomposition of generator support and recurrent classes. | classes |
| `jumpbasin/counterfactual.py` | Compare normalized state-axis scenarios with signed probability changes. | compare_schedules |
| `jumpbasin/distribution.py` | Convert external probability labels into the canonical coordinates. | distribution, labeled |
| `jumpbasin/evidence.py` | Numerical truncation evidence belongs to the specific propagated mass. | Evolution |
| `jumpbasin/exposure.py` | Compute observed holding time and physical transition counts. | path_statistics |
| `jumpbasin/flow.py` | Expected physical jump counts from residence time and source rates. | expected_flows |
| `jumpbasin/generators.py` | Canonical rate rows; holding rate is the sum of outward edges. | Generator |
| `jumpbasin/hitting.py` | Treat first visits as target occupation of an absorbed chain. | FirstPassage, summarize, first_passage, scheduled_passage |
| `jumpbasin/integral_weights.py` | Integrated Poisson coefficients from positive, time-scaled reverse sums. | integral_weights |
| `jumpbasin/itinerary.py` | Carry unnormalized lower mass across generator changes. | Itinerary, evolve_schedule |
| `jumpbasin/kernel.py` | Build the embedded discrete chain without inventing physical self-jumps. | Kernel, uniformize, multiply |
| `jumpbasin/labels.py` | Stable state coordinates independent of edge insertion order. | index_states |
| `jumpbasin/landmarks.py` | Read requested horizons in caller order using sequential evolution. | landmarks |
| `jumpbasin/likelihood.py` | Density of observed exact jumps with right-censored final holding time. | path_likelihood |
| `jumpbasin/observation_plan.py` | Split each observation gap while bounding the work of the full path. | Work, ObservationWindow, ObservationPlan, make_plan |
| `jumpbasin/occupancy.py` | Expose conditional mean occupation fractions and the lost time budget. | occupation_fraction |
| `jumpbasin/paths.py` | Sampled or externally reported paths with explicit right censoring. | Path |
| `jumpbasin/poisson.py` | Build full prefix weights with a geometric upper bound on the tail. | Window, window |
| `jumpbasin/rates.py` | Physical jumps carry a rate and a pair of distinct state identities. | Rate |
| `jumpbasin/rewards.py` | Signed state rewards with a bound on absent occupancy contributions. | expected_reward |
| `jumpbasin/schedule.py` | A schedule has strictly positive durations and one shared state axis. | Phase, validate_schedule |
| `jumpbasin/schedule_exposure.py` | Score exact paths against chronological changes in transition rates. | scheduled_likelihood |
| `jumpbasin/segments.py` | Keep local Poisson means in a stable forward-recurrence range. | subdivision |
| `jumpbasin/simulation.py` | Exact exponential holding, followed by a physical jump lottery. | simulate |
| `jumpbasin/smoothing.py` | Infer hidden state probabilities, dwell times and physical jumps from snapshots. | NoSnapshotSupport, SnapshotEvidence, smooth_snapshots |
| `jumpbasin/snapshot_fit.py` | EM for unobserved CTMC paths with shared and bounded physical rates. | RateGroup, SnapshotFitStep, SnapshotFit, fit_snapshots |
| `jumpbasin/snapshots.py` | Discrete observations of a continuous path, with optional soft sensors. | Snapshot, SnapshotPath |
| `jumpbasin/stationary.py` | Return stationary mass with a physically meaningful balance residual. | stationary |
| `jumpbasin/support.py` | Reachability of physical jumps, excluding virtual self-loops. | reachable |
| `jumpbasin/tracefit.py` | Estimate observed physical rates separately from unidentifiable states. | fit_observed |
| `jumpbasin/transient.py` | Finite-horizon transient and occupation with explicit truncation budgets. | evolve, propagate |
