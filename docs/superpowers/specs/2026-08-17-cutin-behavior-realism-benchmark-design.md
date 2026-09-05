# Cut-in Natural Driving Behavior Realism Benchmark Design

Date: 2026-08-17

## 1. Goal

建立一个面向 SMART 及同类交通流生成模型的 cut-in 自然驾驶行为真实性评价基准。基准不只比较单条预测轨迹与真值的距离，而是比较模型在以下方面与真实驾驶行为分布的一致性：

1. 在什么条件下发生 cut-in；
2. cut-in 如何执行；
3. 如何选择目标间隙；
4. 如何影响目标车道后车；
5. 行为完成后产生什么结果；
6. 危险尾部和安全结果是否合理。

第一版只覆盖非路口、非汇入、非分流、相邻同向车道之间的 cut-in。匝道汇入、路口换道、连续跨越多车道等行为作为后续独立行为类型处理。

本设计的评价对象是背景交通生成模型，而不是单一 ego planner。所有模型使用同一训练数据、同一评测上下文和同一行为提取器进行比较。

## 2. Research Claim Boundary

本基准计划支持的核心结论是：

> 给定相同真实驾驶上下文，可以在行为发生、执行、间隙选择、交互响应和结果分布上，量化不同交通流生成模型与 held-out 人类驾驶分布的一致性。

本基准不把以下命题作为默认结论：

- 分布更接近真实数据的模型必然更安全；
- attention 等同于人类注意力；
- 通过有限 cut-in 指标即可证明模型在所有驾驶行为上更真实；
- 在 site7 上表现更好即可证明跨城市、跨道路和跨 ODD 泛化更好。

自然性与安全性必须分开报告。模型可能安全但过度保守，也可能行为分布接近人类但危险尾部过多。

## 3. Standards And Project Alignment

### 3.1 SAKURA

SAKURA 是本基准的主要场景组织方法来源。采用其功能场景、逻辑参数、真实数据分布和具体场景的分层思路，并保留数据来源、道路条件、处理版本和事件参数的可追溯性。

SAKURA cut-in No.4 提供的基础参数包括被测车辆速度、切入车辆速度、相对速度、初始纵向距离、初始横向距离和最大横向速度。第一版 benchmark 在此基础上扩展 cut-in 执行、目标后车响应和结果指标。

参考：

- https://www.sakura-prj.go.jp/project_info/tabid84.html
- https://www.sakura-prj.go.jp/Portals/0/e/tutorial/Foreseeable.html

### 3.2 UN Regulation No. 157

UN R157 用于提供 cut-in 安全关键时点和风险参数的规范参考，包括横向运动可观察性、车道侵入时点、相对速度和 TTC。它不被解释为自然驾驶真实性标准。

本基准同时记录：

- 基于车辆轮廓与车道边界的几何接触时点；
- R157 风格的 lane-intrusion 时点；
- 车辆中心跨越车道边界的时点。

参考：

- https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks

### 3.3 ISO 26262

ISO 26262 用于借鉴危害分析、暴露度、可控性、配置管理和结果追溯流程。它不直接定义自然驾驶行为分布，也不用于把自然性和安全性合并成单一总分。

参考：

- https://www.iso.org/publication/PUB200262.html

### 3.4 ISO 34502 And ISO 21448

ISO 34502 的场景化安全评价框架与本工作直接相关，用于规范场景、ODD、测试对象和测试目的之间的关系。ISO 21448 用于补充预期功能不足、触发条件和可合理预见场景的论证。

参考：

- https://www.iso.org/standard/78951.html
- https://www.iso.org/standard/77490.html

## 4. Cut-in Behavior Contract

### 4.1 Functional Definition

标准 cut-in 定义为：

> 切入车辆 CV 从相邻同向源车道进入目标车道，并在切入后成为目标后车 TF 的直接前车。

事件不能只由 `lane_id` 跳变定义。一个标准事件必须同时满足：

1. 源车道与目标车道相邻且方向一致；
2. 事件不位于路口、汇入、分流或车道拓扑异常区域；
3. CV 在行为前稳定处于源车道；
4. TF 在目标车道稳定行驶；
5. CV 产生了连续、真实的横向位移，而非地图匹配抖动；
6. CV 进入目标车道后位于 TF 前方，并成为其直接前车；
7. CV 和 TF 在所需观测区间内轨迹连续有效；
8. 车辆角色和目标车道能够从地图与轨迹中一致恢复。

### 4.2 Participant Roles

每个事件至少记录以下角色：

| Role | Meaning | Required |
|---|---|---|
| `CV` | cut-in vehicle | yes |
| `TF` | target-lane follower affected by CV | yes |
| `TL` | target-lane leader ahead of the accepted gap | when observable |
| `SF` | source-lane follower | optional context |
| `SL` | source-lane leader | optional context |

如果目标车道存在多个候选 TF，则选择切入后与 CV 纵向相邻且中间没有其他车辆的最近后车。角色变化必须保留时间戳，不能只依据单帧最近距离确定。

### 4.3 Keyframes

关键时点使用带方向的目标车道 Frenet 坐标、车道边界和车辆矩形轮廓定义：

| Keyframe | Definition |
|---|---|
| `T0 Opportunity` | 相邻同向目标车道和目标间隙可观测，CV 尚未出现明确横向意图 |
| `T1 Intent` | CV 朝目标车道的持续横向运动首次达到经验证阈值 |
| `T2 BoundaryContact` | CV 车轮或车身轮廓首次接触目标车道边界 |
| `T3 Intrusion` | R157 风格的 lane-intrusion 时点；同时记录中心跨线时点 |
| `T4 BodyIn` | CV 车辆轮廓完全进入目标车道 |
| `T5 Stable` | CV 在目标车道中心附近稳定，横向速度在持续窗口内回落 |

横向速度阈值、持续窗口、中心稳定带和最短行为时长不在实现前凭经验永久固定。它们在人工标注集上进行灵敏度分析后冻结，并写入带版本号的 detector contract。

### 4.4 Exclusions And Boundary Labels

以下情况不混入标准 cut-in 分布，但必须记录为单独状态，避免被静默删除：

- 地图匹配不连续或车道边界不可恢复；
- 轨迹进入或离开航测视野；
- 路口换道、匝道汇入、车道分流；
- 连续跨越两个及以上车道；
- 中止后返回源车道；
- 8 秒内尚未开始或完成；
- 车辆角色无法可靠确认；
- 明显静止、停车或异常轨迹。

中止 cut-in、超时未完成和错误方向 cut-in 是 opportunity protocol 的有效结果类别，不应全部排除。

## 5. Dual Evaluation Protocols

### 5.1 Protocol O: Opportunity-conditioned Generation

目的：评价模型在存在合理换道机会时，是否以与真实驾驶员相近的概率、等待时间、方向和目标间隙执行 cut-in。

Opportunity 的定义独立于真实未来是否发生 cut-in：

1. CV 稳定处于当前车道；
2. 存在相邻同向目标车道；
3. 目标车道前后车和间隙可观测；
4. 历史中尚未出现明确横向意图；
5. 当前不位于排除区域。

真实 opportunity 集同时包含后续发生 cut-in 的正样本和未发生 cut-in 的负样本。若为控制计算量进行分层抽样，最终发生率必须按真实 prevalence 恢复权重。

主要输出：

- `P(cut-in | context)`；
- time-to-initiation；
- 左/右方向选择；
- 目标间隙选择；
- 完成率、中止率、未切入率；
- 不合理切入和多车道横跨比例。

### 5.2 Protocol E: Event-conditioned Continuation

目的：评价模型在 cut-in 意图已经出现后，能否自然地完成行为，并产生合理的多车交互响应。

事件在 `T1` 后的固定短延迟处截断，模型续写同一 CV 和目标方向。截断偏移在 metric-development 数据上确定后冻结。

主要输出：

- compatible cut-in reproduction rate；
- `T1-T5` 阶段时长；
- 横向运动与轨迹形状；
- intrusion 时的前后间隙与相对运动；
- TF 响应、最大制动、速度损失与恢复；
- 最终稳定状态和安全尾部。

### 5.3 Controlled-response Diagnostic

额外保留一个不进入主自然性总览的诊断协议：固定 GT CV cut-in 轨迹，只让模型生成 TF。该协议隔离后车响应能力，不能代替模型自身生成 cut-in 的主协议。

## 6. Metric Taxonomy

### 6.1 Scored Dimensions

| Dimension | Question | Candidate metrics |
|---|---|---|
| `O Occurrence` | 模型是否在合理条件下切入 | conditional cut-in rate, direction, time-to-initiation, completion, abort |
| `M Maneuver` | 横向动作是否自然 | phase durations, lateral velocity/acceleration/jerk, yaw rate, normalized shape, overshoot |
| `G Gap` | 间隙选择是否自然 | front/rear gap, relative speed, THW, inverse TTC, DRAC at defined keyframes |
| `I Interaction` | 周围车辆响应是否自然 | TF response delay, peak deceleration, jerk, speed loss, minimum gap, recovery time |
| `R Outcome` | 行为结果是否稳定合理 | stabilized offset, post-cut-in THW, disturbance integral, invalid/off-road outcome |

### 6.2 Existing Nine-parameter Candidate Set

当前 `cutin_params.py` 中的以下参数作为第一批候选，而不是未经验证的最终指标：

- `t_cutin`
- `lat_v_max`
- `a_lat_max`
- `d_lon_cross`
- `thw_cross`
- `inv_ttc`
- `drac`
- `dv`
- `v_cutin`

第一版新增候选至少包括：

- conditional occurrence rate；
- time-to-initiation；
- target-front gap；
- TF response delay；
- TF speed loss；
- TF recovery time；
- normalized lateral trajectory shape；
- completion/abort/invalid outcome；
- post-cut-in traffic disturbance。

### 6.3 Context Variables

以下变量用于条件化和分层，不直接作为模型得分：

- CV、TF、TL 初始速度；
- 前后间隙和相对速度；
- 交通密度；
- 车道曲率和车道宽度；
- 车辆尺寸与类型；
- 时间、天气、数据采集方式；
- opportunity 左/右方向；
- ODD 和道路类型。

主比较应尽可能评价条件分布，例如：

```text
p(lat_v_max | speed_bin, rear_gap_bin, density_bin)
```

不能把所有交通状态混合后仅比较单一边缘分布。

## 7. Metric Admission Gates

指标不要求服从正态分布。真实驾驶指标可以是偏态、截断、长尾或多峰分布。候选指标进入正式 benchmark 前必须通过以下门槛。

### 7.1 Definition Validity

- 单位、车辆角色、计算区间和关键时点明确；
- 缺失、右删失、无 closing speed 等情况有确定语义；
- GT 与模型输出使用同一测量管线；
- 物理量程和异常处理可追溯。

### 7.2 Detection Reliability

- cut-in event precision、recall、F1；
- CV/TF/TL 角色识别准确率；
- `T1-T5` 关键帧误差；
- 两名标注者的事件与关键帧一致性；
- hard-negative 混淆矩阵。

### 7.3 Measurement Robustness

- 平滑窗口敏感性；
- 轨迹噪声敏感性；
- 地图偏移和车道边界误差敏感性；
- 检测阈值扰动敏感性；
- 采样频率和重采样方法敏感性。

### 7.4 Distribution Stability

- 按原始 clip、日期和交通状态拆分的 GT split-half 距离；
- cluster bootstrap 置信区间；
- 随样本量增长的分布和分位数收敛；
- 不同条件层中的稳定规律；
- 危险尾部的有效样本量。

### 7.5 Discriminative Validity

指标应能够把以下对照放在合理顺序或合理区域：

1. GT-vs-GT split-half 噪声地板；
2. 待评模型；
3. 规则模型；
4. 人工时间缩放、间隙缩小、反应延迟和 jerk 注入负对照。

受控扰动强度增加时，对应指标应单调恶化。如果指标不能识别针对其语义设计的扰动，则不能成为核心指标。

### 7.6 Non-redundancy And Joint Value

- 对高相关指标进行 Spearman correlation、mutual information 或聚类分析；
- 高度冗余的指标只保留更稳定、标准依据更明确或更易解释的代表项；
- 边缘分布指标需配合 Energy Distance、MMD 或其他联合分布度量；
- 安全尾部指标不因与均值指标相关而自动删除。

### 7.7 Parametric Distribution Audit

候选指标可比较 normal、log-normal、gamma、Weibull、mixture 和非参数 KDE。使用 held-out likelihood、AIC/BIC、QQ 图和 bootstrap 稳定性选择描述方式。参数分布拟合用于解释和范围估计，不作为指标是否有效的唯一条件。

## 8. Data Separation Contract

数据划分单位必须是原始飞行视频或完整 clip，不能按重叠 PKL 窗口随机划分。

| Split | Purpose | Prohibited use |
|---|---|---|
| `D_train` | 训练 BC、CAT-K、RFT 等生成模型 | 不能作为最终人类参考分布 |
| `D_metric_dev` | 开发 detector、关键帧与候选指标 | 不能用于最终模型排名 |
| `D_calibration` | 校准指标稳定性、阈值、bin 和噪声地板 | 不能修改模型参数 |
| `D_blind_test` | 最终比较与论文主结果 | 不能调 detector、reward、指标或模型 |

`D_blind_test` 一旦冻结，不得查看中间模型得分。只有在 detector、指标、采样预算、模型 checkpoint 和统计代码全部冻结后才能解封。

唯一物理事件 ID 建议使用：

```text
clip + global_vehicle_id + target_lane + T3
```

用于防止同一事件因重叠窗口被重复统计。

## 9. Manual Annotation Design

在 `D_metric_dev` 中建立约 600 个候选的分层人工标注集：

- detector positive；
- lane-id jump、弯道、地图错误等 hard negative；
- 有机会但未切入的普通片段；
- 中止切入、多车道横跨、进出视野等边界案例。

两名标注者至少交叉标注 20% 样本。标注内容包括事件类别、CV/TF/TL、源/目标车道、`T0-T5`、排除原因和置信度。

600 是首轮工程规模，不是预先宣称充分的统计结论。如果低频边界类别置信区间过宽，应继续补标到预注册的误差目标满足为止。

## 10. Statistical Evaluation

### 10.1 Marginal Metrics

- Jensen-Shannon divergence；
- Wasserstein distance；
- empirical CDF and quantile error；
- KS statistic 作为灵敏度参考，不把 p-value 当作实践效应量。

### 10.2 Joint Metrics

- Energy Distance；
- MMD；
- 相关矩阵或 copula 差异；
- 条件分层下的局部分布距离。

### 10.3 Occurrence And Censoring

- 条件 cut-in 率及 cluster-bootstrap CI；
- time-to-initiation 和 time-to-completion 使用 survival/censoring-aware 方法；
- 8 秒内未开始或未完成不能从分母中删除；
- opportunity 抽样需要 prevalence 权重。

### 10.4 Model Comparison

- 相同 opportunity/event、相同随机种子集合和相同采样预算；
- 按原始 clip 进行 cluster bootstrap；
- 报告差异、置信区间和模型 A 优于模型 B 的 bootstrap 概率；
- 不使用未经校准的固定 A/B/C/D 阈值；
- 多重指标推断需报告多重比较控制或明确区分主指标与探索指标。

## 11. Training And Evaluation Isolation

第一阶段不把候选 cut-in 指标加入 reward。先用冻结 benchmark 比较：

- BC；
- CAT-K；
- 当前 RFT；
- Recovery；
- 原始 SMART 或可运行的同类模型；
- constant-velocity、lane-following 等规则基线；
- 受控负对照；
- GT split-half。

第二阶段若训练 behavior-aware RFT，则建立两个指标库：

```text
Reward Bank A
  coarse completion, physical validity, coarse smoothness, basic safety

Evaluation Bank B
  occurrence calibration, trajectory shape, TF response, joint distribution,
  conditional behavior and dangerous tails
```

模型不能访问 `Evaluation Bank B` 在 `D_blind_test` 上的得分。最终结果需要证明跨指标、跨条件和跨数据切分的泛化，而不是只证明 reward 指标得到优化。

## 12. Benchmark Execution Contract

所有模型必须使用相同的：

- held-out 历史和地图；
- 1.1 秒历史与 8 秒预测范围；
- opportunity/event manifest；
- 随机种子集合；
- 每场景采样预算；
- 10 Hz 统一输出；
- 车辆角色、关键帧和指标提取器版本。

采样预算通过 `K=5/10/20/50` 收敛实验确定，再冻结能够稳定估计主要行为分布的最小 K。

失败和删失规则：

- 未生成 cut-in：进入 occurrence/reproduction 分母；
- 错误方向或错误目标车道：单独记录；
- 超时未完成：right-censored；
- 驶出道路、无效轨迹或车辆异常消失：进入 validity/outcome；
- 只对成功 cut-in 计算的执行分布必须同时报告成功覆盖率；
- 任何过滤步骤都需输出过滤前后分母和原因。

## 13. Output Contract

第一版输出五维自然性 profile、独立安全 profile 和统计证据，不输出未经验证的单一排行榜总分。

```text
A. Coverage and Validity
   opportunity coverage / rollout validity / reproduction / censoring

B. Naturalness Profile
   Occurrence / Maneuver / Gap / Interaction / Outcome

C. Safety Profile
   collision / close approach / inverse TTC / DRAC / dangerous-tail coverage

D. Statistical Evidence
   GT noise floor / confidence intervals / paired comparisons / seed stability

E. Failure Diagnosis
   behavior / phase / metric / context stratum / representative cases
```

报告必须先展示 coverage 和分母，再展示成功样本的分布距离。每项距离都需要给出 GT split-half 噪声地板和不确定性。

## 14. Existing Code Reuse Map

### 14.1 Reuse With Limited Changes

| Existing code | Reusable responsibility |
|---|---|
| `tools/dji_adapter/scenario_cutin_mvp.py` | CV/TF 初始角色筛选、10 Hz 运动学预处理、旧版 12 参数参考 |
| `tools/dji_adapter/scenario_lib/cutin_params.py` | GT/pred 对称提参接口、SG 派生量、现有 9 参数 |
| `tools/dji_adapter/scenario_lib/realism_report.py` | JSD、配对偏差、边缘分布报告骨架 |
| `tools/dji_adapter/scenario_lib/discriminative.py` | GT split-half 和受控负对照骨架 |
| `tools/dji_adapter/human_likeness/representativeness.py` | 样本量收敛和 bootstrap 代表性分析骨架 |
| `tools/dji_adapter/closed_loop/runner.py` | 外部 ego 与 SMART 背景交通闭环接口 |

### 14.2 Required Refactors

1. 把基于 `lane_id` 跳变的 detector 升级为 signed Frenet、车道边界和车辆轮廓 detector；
2. 把最近车道中心绝对 offset 升级为源/目标车道一致的有符号横向坐标；
3. 从 `T1/Tcross/T5` 扩展到 `T0-T5`；
4. 加入 TL、SF、SL 角色与目标间隙；
5. 加入 opportunity negatives、occurrence denominator 和 censoring；
6. 区分 full-generation 与 GT-CV-anchored response diagnostic；
7. 用 calibrated GT noise floor 取代固定 JSD A/B/C/D 阈值；
8. 加入联合分布和条件分布评估；
9. 对所有输出记录 detector、metric、map 和 data split 版本。

### 14.3 Legacy Compatibility

旧 detector 保留为 `v0` 基线，不直接覆盖。新 detector 作为 `v1` 并行实现。二者在同一人工标注集上比较，只有 v1 达到冻结条件后才成为 benchmark 默认 detector。

## 15. Error Handling And Traceability

每个事件和每次 rollout 必须保留：

- raw clip and global track ids；
- map and detector version；
- source/target lane ids；
- keyframes and confidence；
- exclusion or censoring reason；
- model config, checkpoint, seed and sampling parameters；
- metric extractor version；
- source data split and manifest hash。

错误不应只写日志。事件级输出必须包含机器可读的 `status` 和 `reason_code`，便于分母审计和复现。

## 16. Testing Strategy

### 16.1 Unit Tests

- signed Frenet and vehicle-footprint boundary crossing；
- role assignment and immediate-follower selection；
- `T0-T5` detection on synthetic trajectories；
- cut-in, abort, no-cut-in, wrong-direction and multi-lane cases；
- censoring and invalid outcome；
- distribution metrics and cluster bootstrap；
- event deduplication and manifest hashing。

### 16.2 Integration Tests

- v0/v1 detector on a small labeled set；
- GT and generated trajectories through the same extractor；
- Protocol O with positive and negative opportunities；
- Protocol E with success, failure and right-censoring；
- one BC/CAT-K paired smoke with fixed seeds；
- report denominator consistency。

### 16.3 Statistical Validation Tests

- GT split-half floor；
- sample-size convergence；
- controlled perturbation monotonicity；
- bin/range/smoothing sensitivity；
- seed and checkpoint stability；
- condition-stratified effective sample size。

## 17. Acceptance Criteria For The Benchmark MVP

第一版 benchmark 只有同时满足以下条件才算完成：

1. v0/v1 detector 都能在同一人工标注集上运行并输出可审计结果；
2. v1 的事件、角色和关键帧性能达到预注册目标；
3. opportunity manifest 同时包含正样本、负样本和边界状态；
4. Protocol O 和 Protocol E 都能在至少两个模型上端到端运行；
5. 任何未完成、无效或过滤样本都有明确分母和 reason code；
6. 核心指标通过 GT split-half、样本收敛和受控扰动验证；
7. 自然性与安全性分开报告；
8. 模型比较具有 clip-level bootstrap CI；
9. blind test 在 detector、指标、采样预算和模型冻结前未被使用；
10. 报告能够定位到行为阶段、指标、条件分层和代表事件。

## 18. Recommended Implementation Sequence

1. 冻结数据分离与 manifest schema；
2. 建立人工标注 schema 和小规模 gold set；
3. 封装 legacy v0 detector；
4. 实现 signed-Frenet + footprint v1 detector；
5. 进行 v0/v1 detector validation；
6. 构建 opportunity manifest 和 event manifest；
7. 扩展 metric extractor 和 censoring semantics；
8. 实现 GT split-half、受控扰动和指标准入审计；
9. 接入 BC/CAT-K 等模型的统一多样本 rollout；
10. 构建五维自然性、安全性和失败诊断报告；
11. 冻结 calibration artifacts；
12. 最后解封 blind test 并运行正式比较。

## 19. Main Risks And Mitigations

Detector circularity: detector 和模型可能共同偏好平滑、易检测的行为。通过人工 gold set、v0/v1 对照、扰动测试和失败分母降低风险。

Success-only bias: 只比较成功 cut-in 会奖励不愿切入的模型。Protocol O、reproduction rate 和 censoring 明确纳入分母。

Data leakage: 重叠窗口和同一飞行视频会造成虚假样本量。所有划分、bootstrap 和去重都按 raw clip/physical event 执行。

Context confounding: 不同速度和密度混合会制造假分布差异。使用条件分层和配对 opportunity/event。

Metric gaming: 后续 reward 可能直接优化 benchmark。Reward Bank A 与 Evaluation Bank B 分离，blind test 永久冻结。

Single-site validity: site7 可以建立内部有效性，但跨 ODD 结论需要未来外部数据验证。第一版结论明确限定于 site7-like ODD。

Scalar-score masking: 单一总分会掩盖安全与自然性的冲突。MVP 只发布分维度 profile 和置信区间。
