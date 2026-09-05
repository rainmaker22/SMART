# Site7 Cut-in Condition Clustering Design

Date: 2026-09-05

## 1. Goal

在不使用切入后结果的前提下，对 site7 的有效 cut-in 事件进行条件空间聚类，回答“CV 在开始切入时面对哪些典型交通状态”。聚类结果用于组织人类驾驶行为分布，并在后续 SMART 及其他背景交通生成模型评价中作为固定条件分层。

本阶段只建立第一层条件簇。`d_Tcross`、`d_T5`、动作、响应和安全尾部仅用于聚类后的簇画像，不参与簇形成。

## 2. Scope And Inclusion

输入为当前 site7 CI 提取器生成的事件集。仅以功能场景有效性和测量质量作为硬门槛：

- 纳入 `membership_status=pass` 且 `qc_status=pass` 的事件；
- 不按连续变道、转向、上下文车辆变道、角色复杂或人工“非常规”备注预先删除事件；
- 人工审核结果仅用于聚类后的解释与核查，不作为监督标签；
- HDBSCAN 的 `noise` 表示暂时无法稳定归类，不表示错误事件，也不得自动删除。

当前 Pilot 使用全部 32,704 条 QC-pass 事件探索条件空间，只产生方法判断，不直接用于模型优劣的确认性结论。进入正式模型评价前，必须按 `clip_id` 划分 clustering-development 与 held-out evaluation；预处理器和聚类器只在 development clips 上拟合，随后冻结并为 held-out clips 分配条件簇。

## 3. Temporal Contract

第一层特征只能来自 `T1` 或严格早于 `T1` 的历史。`T1` 表示 CV 开始持续横向偏离源车道的切入起点。

当前单帧 `cv_a_lon_T1` 替换为：

\[
a^{pre}_{CV}=\operatorname{median}(a_{CV}[T1-1\,s,T1))
\]

若前置轨迹不足 1 s，则记录有效历史长度和缺失原因，不用切入后的帧补齐。速度、邻车关系和密度使用 `T1` 快照。

## 4. First-layer Feature Contract

聚类向量包含 20 个输入维度：

\[
\mathbf X_i=[v_{CV},v_{TF},a^{pre}_{CV},\rho,
\mathbf z_{OL},\mathbf z_{OF},\mathbf z_{TL},\mathbf z_{TF}]
\]

其中每个邻车角色使用：

\[
\mathbf z_r=[I_r,d_r,c_r,\mathrm{invTTC}_r]
\]

基础状态特征：

| Feature | Definition |
|---|---|
| `cv_speed_T1` | CV 在 `T1` 的纵向速度 |
| `tf_speed_T1` | TF 在 `T1` 的纵向速度 |
| `cv_a_lon_pre1s_median` | CV 在 `[T1-1 s, T1)` 的纵向加速度中位数 |
| `local_density_100m_T1` | `T1` 时以 CV 为中心、100 m 欧氏半径内除 CV 外的车辆数 |

对 `OL/OF/TL/TF` 分别构造：

| Feature suffix | Definition |
|---|---|
| `_present` | 角色在 `T1` 存在且可观测时为 1，否则为 0 |
| `_clearance_T1` | CV 与该角色的沿行驶方向车身净间距 |
| `_closing_speed_T1` | 正值表示间距缩小，负值表示间距扩大 |
| `_inv_ttc_T1` | 仅在净间距为正且正在接近时取 `closing_speed/clearance`，否则为 0 |

`d_T1`、`closing_T1` 和 `invTTC_T1` 分别与 TF 的三个关系量重复，不再作为额外维度。`TTC`、`THW` 和 `DRAC` 不与 `invTTC` 同时进入第一层，避免同一风险关系被重复加权。

## 5. Excluded From Clustering

以下变量不得参与第一层聚类：

- `d_Tcross`、`d_T5`、`delta_d_1`、`delta_d_2`；
- `phase1_s`、`phase2_s`、`t_cutin_s`、`offset_peak`；
- `T1` 之后的 CV 加速度、横向加速度、jerk；
- TF 响应时延、制动、速度损失与恢复；
- TTC/DRAC 安全尾部和最小间距结果；
- `event_id`、`clip_id`、车辆 ID、日期、原始位置和原始 `lane_id`；
- 人工备注、人工标签以及上一轮规则标签；
- `cv_speed_stratum`、`tf_speed_stratum` 和 `speed_cell` 等由连续输入重复派生的分档。

`target_side` 通过左右镜像归一化处理，不作为聚类维度。具体车道、道路位置和采集批次只用于聚类后的偏差审计。

## 6. Missingness And Preprocessing

角色的 `observed-absent` 是真实场景状态，使用 `_present=0` 表达。`unobservable` 是数据可观测性状态，单独记录并在聚类质量审计中报告，不能与真实无车混为一类。

预处理顺序固定为：

1. 检查单位、有限值、角色状态与关系量的一致性；
2. `clearance` 使用 `log1p(max(clearance, 0))`；
3. `invTTC` 在训练数据 P99 截断；其余连续变量在 P1–P99 截断；
4. 连续变量使用训练数据中位数和 IQR 进行 robust scaling；
5. 角色不存在时，其三个关系量在缩放后填 0，并保留 `_present=0`；
6. 对基础运动、交通密度和四角色关系实施组权重，使角色维度数量不会单方面主导距离。

组权重固定为六个等权语义组：基础运动 `{cv_speed, tf_speed, cv_acceleration}`、交通密度，以及 OL、OF、TL、TF 四个角色组。一个包含 `k` 个维度的组，其每个已缩放特征乘以 `1/sqrt(k)`，使各组对平方欧氏距离的名义总权重相同。

当前 32,704 条 QC-pass 事件中，OL、OF、TL、TF 均不存在 `unobservable` 状态；TF 全部为 `present`，其他角色只包含 `present` 和 `observed-absent`。若未来数据出现 `unobservable`，必须作为特征不完整状态单独报告并执行敏感性分析，不得自动当作真实无车。

正式评价的预处理参数只在 clustering-development split 上估计并保存。不得使用 held-out 数据或第二层结果变量选择缩放方式、权重或聚类参数。

## 7. Clustering And Validation

主算法为 HDBSCAN。最小 Pilot 在预先声明的参数网格中比较：

- `min_cluster_size ∈ {50, 100, 200, 400}`；
- `min_samples ∈ {10, 20, 50}`。

参数选择综合使用非噪声覆盖率、簇稳定度、bootstrap 一致性、最小簇规模和条件特征可解释性，不单独以 silhouette score 决定。

GMM 用于软成员和分布形状验证，通过 BIC 选择候选簇数；K-Means 使用对应簇数作为传统基线。PCA 和 UMAP 只用于诊断或展示，不以二维 UMAP 坐标形成主聚类。

若 HDBSCAN 在合理参数范围内不能得到稳定、可解释且具有足够覆盖率的簇，允许得出“该条件空间更接近连续谱而非离散类型”的结论，不为获得预期簇数修改特征或样本。

## 8. Cluster Interpretation

每个簇必须报告所有第一层特征的样本数、中位数、IQR 和相对总体的标准化差异，并检查它是否主要由角色缺失、采集批次或道路位置驱动。

第二层画像使用但不限于：

- `d_Tcross`、`d_T5` 和间距演化；
- 切入持续时间与轨迹形状；
- CV 横纵向加速度和 jerk；
- TF 响应时延、减速度和速度损失；
- 最小 TTC、DRAC 和其他安全尾部。

所有簇先给出统一摘要，再按预先声明的研究维度深入分析高 TF 压力、原车道前方受阻、目标车道开放、高密度小间隙及稀有稳定簇，避免只选择支持预期叙事的簇。

## 9. Model Evaluation Contract

人类条件特征只聚类一次并冻结簇定义。将同一批历史场景输入 SMART 时，沿用每个输入场景已经确定的条件簇编号，不对 SMART 输出重新聚类。

模型评价比较：

\[
P(Y_{model}\mid C_k)\quad\text{vs.}\quad P(Y_{human}\mid C_k)
\]

其中 `C_k` 只由第一层条件特征决定，`Y` 为第二层行为和安全结果。

## 10. Outputs And Traceability

Pilot 至少产出：

- 带版本号的特征矩阵和事件键；
- 预处理参数与特征顺序；
- HDBSCAN 参数扫描及稳定性统计；
- 每个事件的簇编号、成员概率和 `noise` 状态；
- GMM、K-Means 对照结果；
- 簇条件画像、第二层结果画像和二维诊断图；
- 数据泄漏审计与道路位置/采集批次偏差审计。

所有产物保存在仓库内，不覆盖现有 CI 原始事件集。

## 11. Failure Handling And Tests

实现必须显式报告：输入列缺失、重复事件、非有限值、角色状态冲突、前置历史不足、空簇、过小簇和算法失败。任何失败不得静默删除样本。

测试至少覆盖：

- 只选择有效 QC-pass 事件且不使用人工备注筛选；
- `T1` 后数据不会进入第一层特征；
- TF 重复指标不会进入两次；
- 正向 closing-speed 语义对四个角色一致；
- 缺失角色的掩码与填充值一致；
- 预处理可复现并且不会在全数据上泄漏拟合；
- 固定随机种子时 GMM/K-Means 结果可复现；
- HDBSCAN `noise` 样本保留在输出中；
- 每个聚类标签都能追溯到原始 `event_id`。
