# Site7 Activity 预提取与区间索引 Demo 设计

- 日期：2026-09-01
- 状态：对话设计已确认，等待书面规范复核
- 规则版本：`site7-activity-v0.1`

## 1. 目标

为结构化道路上的车辆轨迹建立可复用的基础 Activity 索引，使后续
Cut-in、Cut-out、Car-following、连锁制动等 Interaction 可以通过时间区间、
车辆关系和地图拓扑组合查询，而不必在每次 Interaction 提取时重新扫描和
解释完整轨迹。

本 Demo 完成以下工作：

1. 用 Site7 大范围数据标定纵向 Activity 阈值；
2. 从约 2 小时 Site7 原始轨迹中预提取六类基础 Activity；
3. 使用 OpenDRIVE 确定 Lane Change 的车道拓扑与左右方向；
4. 将 Event 和 Activity 保存为单个 SQLite 区间索引；
5. 支持按 Activity 类型、车辆、clip 和时间重叠进行查询；
6. 支持随机抽样后按需回读原始轨迹进行人工验证。

## 2. 范围与非目标

### 2.1 本版 Activity

纵向维度：

- `stationary`
- `speed_keeping`
- `accelerating`
- `decelerating`
- `longitudinal_unknown`

空间维度：

- `lane_following`
- `lane_change`
- `spatial_unknown`

同一车辆在同一时刻可以同时具有一个纵向 Activity 和一个空间 Activity，
但同一维度内部不得重叠。`stationary` 本质上是持续 State，本系统将连续
静止 State 包装为区间 Activity，并设置 `derived_from_state=1`，以统一查询。

### 2.2 本版不实现

以下概念依赖多个参与者及关系 State，不作为基础 Activity：

- Cut-in、Cut-out、Overtaking；
- Car-following；
- Hard-braking Interaction；
- 多车连锁反应；
- 全量车辆关系图和 N-hop 关系查询。

`hard_decelerating` 暂不作为独立 Activity。它将在普通 `decelerating`
区间提取稳定后，依据减速度峰值分布成为强度子类。

## 3. 数据边界

### 3.1 权威输入

- 最新样本清单：`data/dji_split_site7_v2/split_manifest.csv`
- 原始轨迹根目录：
  `/mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7/`
- OpenDRIVE：
  `outputs/paper_teaser_stabilization/all_gif_remaining/mapfiles/007.xodr`

当前清单包含 1,454 个唯一 clip、约 83.85 小时轨迹。典型 clip 时长约
228.5 秒。

### 3.2 STD-only 数据源

正式提取器读取 `STD_TRK.csv`：

- `id`
- `frame`
- `x`
- `y`
- `heading`
- `lonVelocity`
- `latVelocity`
- `lonAcceleration`
- `latAcceleration`
- `laneId`

同时读取同目录的小型 `STD_TRK_META.csv` 中的：

- `id`
- `class`

`STD_TRK_META.class == 0` 用于选择车辆；META 不参与逐帧计算。

其中：

```text
speed = hypot(lonVelocity, latVelocity)
v_lon = lonVelocity
a_lon = lonAcceleration
```

速度分量和加速度字段已经处理过。代码不再次滤波、不通过速度差分重算加速度。
`offset` 不从 MPM 读取，而是由 STD 的 `x/y/heading` 匹配 OpenDRIVE 后计算。

在 100,000 个 actor-frame 对齐样本中，STD 的四个速度/加速度字段与 MPM 对应
字段的中位绝对差均为 0，最大绝对差约 0.005，属于 CSV 表示精度差。抽样 clip
的 STD 文件为 44.16 MB，MPM 为 170.88 MB，因此同时读取两者没有额外信息收益，
反而增加约四倍输入体积和一次内存关联。

STD 坐标到 OpenDRIVE 车道中心线的抽样中位距离为 0.691 m、P95 为 1.003 m，
可直接用于 OpenDRIVE lane snap。

### 3.3 数据规模分工

阈值标定与 Demo 提取分离：

- 阈值标定：覆盖最新清单中的完整 Site7；
- Demo 提取：跨日期确定性分层抽取完整 clip，累计原始视频时长不低于
  7,200 秒；
- 人工验证：从 SQLite 中按 Activity 类型和质量状态确定性随机抽样，
  不预先渲染所有图片。

## 4. 总体架构

```text
最新 Site7 manifest
        |
        +--> 全 Site7 STD + 低频 OpenDRIVE 流式统计
        |         |
        |         +--> 冻结 site7-activity-v0.1 阈值
        |
        +--> 2h Demo clip 选择
                  |
                  +--> STD：直接运动学 + x/y/heading
                  +--> OpenDRIVE：offset + lane snap + topology
                                  |
                                  +--> Event anchors
                                  +--> Activity intervals
                                               |
                                               +--> activity_index.sqlite
```

运行采用两阶段：先标定并冻结规则版本，再在整个 Demo 中使用同一版本提取。
禁止边提取边更新阈值。

## 5. 轨迹预处理

1. 只处理 `STD_TRK_META.class == 0` 的车辆；
2. 按车辆和帧排序；
3. 帧号不连续时切分为独立观测段；
4. 非有限速度、加速度或坐标对应的维度标记为 `unknown`；
5. 不对 STD 速度和加速度做任何再次滤波；
6. 滞回、持续时间和短间隙连接属于 Activity 语义规则，不属于信号滤波。

## 6. 全局阈值标定

### 6.1 统计方式

全量标定程序按 clip 流式读取 STD 必要列。为降低同一长轨迹的时间相关性，
统计阶段每 30 帧取一个原始观测值；这只是去相关抽样，不修改字段值。

程序维护固定大小的速度和纵向加速度直方图，并分别累计：

- 全局计数；
- 分日期计数；
- 有效车辆数、clip 数和观测块数；
- 超出直方图范围的上下溢出计数。

不落盘保存逐帧样本或校准 CSV。分日期分布用于检查站点日期偏差，冻结阈值
使用合并后的全局分布。

### 6.2 稳定运动校准样本

加速度噪声带从直接 STD 字段中选择以下样本：

```text
speed = hypot(lonVelocity, latVelocity) > 0.5 m/s
并且前后 0.5 秒之间的 lonVelocity 净变化绝对值 <= 0.3 m/s
```

这里的速度变化只用于选取统计样本，不用于计算或替换 STD `lonAcceleration`。

冻结阈值为：

```text
a_acc_on  = max(P95(a_lon | stable_motion), +0.3 m/s²)
a_acc_off = max(P75(a_lon | stable_motion), +0.1 m/s²)
a_dec_on  = min(P05(a_lon | stable_motion), -0.3 m/s²)
a_dec_off = min(P25(a_lon | stable_motion), -0.1 m/s²)
```

标定要求至少覆盖 10 个不同日期并得到 100,000 个有效稳定运动块；不足时中止
并报告，不静默使用不可靠统计值。

静止滞回阈值在 v0.1 固定为：

```text
v_stop_on  = 0.3 m/s
v_stop_off = 0.5 m/s
```

所有阈值、样本计数、分位值、manifest 路径和哈希、OpenDRIVE SHA256、代码
版本及生成时间写入 SQLite 的 `rule_versions` 表。

### 6.3 OpenDRIVE 车道中心区域标定

空间阈值也不只使用 2 小时 Demo。全量标定按每 30 帧一个观测块读取 STD
坐标并匹配 OpenDRIVE，只保留以下稳定样本：

```text
STD laneId 有效且在前后 90 帧内没有车道变化
OpenDRIVE 匹配到 driving lane
地图匹配距离不超过车道半宽加 0.5 m
```

程序流式累计这些原始中心线距离的直方图，以 P50 作为 T1/T5 使用的
`lane_center_threshold`。该过程不保存逐帧 lane snap 或校准 CSV；每个日期的
样本量和分位值写入规则版本，便于审计地图对齐是否随日期变化。

## 7. 纵向 Activity 定义

### 7.1 Stationary

进入条件：

```text
speed <= v_stop_on
连续至少 30 帧（1.0 秒）
```

退出条件：

```text
speed >= v_stop_off
连续至少 15 帧（0.5 秒）
```

Event：

- `stop_reached`
- `motion_start`

### 7.2 Accelerating

进入条件：

```text
speed > v_stop_off
a_lon >= a_acc_on
连续至少 15 帧（0.5 秒）
```

退出条件：

```text
a_lon <= a_acc_off
连续至少 9 帧（0.3 秒）
```

区间还必须满足 `v_lon_end - v_lon_start >= 0.3 m/s`。不满足时不接受为加速，相关短
区间回到纵向状态机重新归并。

Event：

- `acceleration_onset`
- `acceleration_peak`，直接取区间内 STD `a_lon` 最大值所在帧
- `acceleration_end`

### 7.3 Decelerating

进入条件：

```text
speed > v_stop_on
a_lon <= a_dec_on
连续至少 15 帧（0.5 秒）
```

退出条件：

```text
a_lon >= a_dec_off
连续至少 9 帧（0.3 秒）
```

区间还必须满足 `v_lon_start - v_lon_end >= 0.3 m/s`。

Event：

- `deceleration_onset`
- `deceleration_peak`，直接取区间内 STD `a_lon` 最小值所在帧
- `deceleration_end`

### 7.4 Speed Keeping

状态机按以下优先级分配纵向模式：

```text
stationary > accelerating/decelerating > speed_keeping > unknown
```

剩余满足 `speed > v_stop_off` 且连续至少 30 帧的有效运动区间定义
为 `speed_keeping`。

Event：

- `speed_stabilized`
- `speed_departure`

同类型 Activity 之间小于等于 9 帧的短缺口可以连接。连接不得跨越另一个已经
确认的纵向 Activity、帧缺失或无效观测。

## 8. OpenDRIVE 空间 Activity 定义

### 8.1 车道匹配

使用 STD 的 `x/y/heading` 和已有 `LaneGraph` 进行批量车道匹配。匹配结果包含：

- OpenDRIVE global lane ID；
- 到车道中心线距离；
- 车道存储方向是否需要反转；
- 地图匹配质量。

`STD.laneId` 只用于候选预筛和一致性审计；正式 lane ID、offset、左右方向与
拓扑有效性均来自 OpenDRIVE。

地图匹配有效条件是匹配到 `driving` lane，且中心线距离不超过当前位置车道半宽
加 0.5 m 容差。无法确定车道宽度时，使用 2.5 m 保守上限并记录
`width_fallback=1`。

### 8.2 OpenDRIVE 拓扑变化分类

```text
同一 global lane
    -> lane_following

source -> successor/predecessor
    -> lane_following，表示纵向进入下一 lane section

source -> same-direction left_neighbor
    -> lane_change，direction=LEFT

source -> same-direction right_neighbor
    -> lane_change，direction=RIGHT

没有以上拓扑连接
    -> spatial_unknown / map_match_error
```

因此 OpenDRIVE 中因为 lane section 切换而产生的 lane ID 变化不会被错误识别为
Lane Change。

### 8.3 Lane Change Event

候选 Lane Change 必须满足：

1. 源、目标车道都是有效 driving lane；
2. 两者是同向左或右相邻车道；
3. Tcross 前源车道至少持续 5 帧；
4. Tcross 后目标车道至少持续 5 帧；
5. 在 Tcross 前后各 90 帧窗口内找到 T1 和 T5；
6. `T1 < Tcross < T5`。

锚点定义：

- `T1 / lateral_departure`：Tcross 前最后一个结束“连续 5 帧位于源车道中心
  区域”的帧；
- `Tcross / lane_boundary_cross`：匹配车道第一次持续转为目标车道的首帧；
- `T5 / target_lane_settled`：Tcross 后第一个开始“连续 5 帧位于目标车道
  中心区域”的帧。

车道中心区域阈值从全量标定阶段的稳定 OpenDRIVE 匹配样本距离分布 P50 得到，
并写入规则版本。`crossing_peak` 作为描述性证据保存，不作为成立或否决条件。

质量状态：

- `accepted`：拓扑有效、三个锚点完整、匹配稳定；
- `borderline`：拓扑有效，但轨迹在边界处截断或存在不影响主拓扑的短暂抖动；
- `rejected`：非左右相邻车道、锚点不完整或地图匹配失败。Rejected 候选只写入
 诊断计数，不进入正式 Activity 表。

### 8.4 Lane Following

以下连续空间区间定义为 `lane_following`：

- 地图匹配有效；
- 未处于已确认 Lane Change 的 T1--T5 区间；
- global lane 保持不变，或只沿 successor/predecessor 连续前进；
- 持续至少 30 帧。

短于 30 帧的有效空间碎片和无法确认的拓扑跳变归入 `spatial_unknown`。

## 9. Event 与 Activity 数据模型

SQLite 是唯一正式输出，默认位置：

`data/activity_demo_v01/activity_index.sqlite`

### 9.1 核心表

`source_clips`：

```text
clip_key INTEGER PRIMARY KEY
clip_id TEXT UNIQUE
std_path TEXT
std_meta_path TEXT
fps REAL
frame_count INTEGER
duration_s REAL
source_date TEXT
selection_role TEXT       # calibration / demo / both
```

`rule_versions`：

```text
rule_version TEXT PRIMARY KEY
definition_json TEXT
threshold_json TEXT
manifest_path TEXT
manifest_sha256 TEXT
xodr_path TEXT
xodr_sha256 TEXT
created_at TEXT
```

`events`：

```text
event_id INTEGER PRIMARY KEY
clip_key INTEGER
actor_id INTEGER
event_type INTEGER
frame INTEGER
value REAL
source_lane_key INTEGER
target_lane_key INTEGER
quality_status INTEGER
rule_version TEXT
```

`activities`：

```text
activity_id INTEGER PRIMARY KEY
clip_key INTEGER
actor_id INTEGER
family INTEGER             # LONGITUDINAL / SPATIAL
activity_type INTEGER
start_frame INTEGER
end_frame INTEGER
start_event_id INTEGER
key_event_id INTEGER
end_event_id INTEGER
source_lane_key INTEGER
target_lane_key INTEGER
direction INTEGER          # NONE / LEFT / RIGHT
quality_status INTEGER
derived_from_state INTEGER
left_censored INTEGER
right_censored INTEGER
rule_version TEXT
```

`map_lanes` 使用 `lane_key INTEGER PRIMARY KEY` 和唯一 `lane_id TEXT` 保存
OpenDRIVE global lane ID。Event 和 Activity 只保存整数 lane key，避免重复存储
较长的 global lane ID；查询层负责将 key 解析回字符串。

`validation_samples` 只保存随机抽中的 `activity_id`、抽样种子和人工标签，不保存
轨迹副本或预渲染图片。

枚举使用整数和小型字典表，避免在每个 Activity 行中重复长文本。

### 9.2 索引

```sql
CREATE INDEX idx_activity_type_time
ON activities(activity_type, clip_key, start_frame);

CREATE INDEX idx_actor_timeline
ON activities(clip_key, actor_id, family, start_frame);

CREATE INDEX idx_event_type_time
ON events(event_type, clip_key, frame);
```

区间重叠使用 SQLite R-tree：

```text
activity_interval_rtree(
    activity_id,
    clip_min, clip_max,
    frame_start, frame_end
)
```

其中 `clip_min == clip_max == clip_key`。这样可以查询同一 clip 中相交的不同
Activity 区间，而不扫描逐帧数据。

## 10. 空间与原子性约束

1. 不生成 `state_frames.parquet`；
2. 不生成带 OpenDRIVE lane snap 的逐帧 CSV；
3. 不保存全量校准样本；
4. 不默认生成人工验证 PNG；
5. 不为每个 Activity 类型创建独立数据库；
6. SQLite 构建按 clip 事务提交，最终只保留一个数据库；
7. 2 小时 Demo 的最终 SQLite 目标大小小于 100 MB；超过时必须先审计字段重复、
   索引和区间切分，再决定是否放宽限制。

原始证据通过 `(clip_id, actor_id, frame)` 回查 STD，而不是复制进入数据库。

## 11. 代码边界

计划新增或扩展以下模块：

- `tools/dji_adapter/activity_rules.py`：规则数据结构、阈值标定和版本序列化；
- `tools/dji_adapter/activity_longitudinal.py`：纵向状态机和 Event；
- `tools/dji_adapter/activity_spatial.py`：OpenDRIVE 空间状态机和 Event；
- `tools/dji_adapter/activity_index.py`：SQLite schema、写入和查询；
- `tools/dji_adapter/run_activity_preextract_demo.py`：Smoke、标定和 2h Demo CLI；
- `tools/dji_adapter/tests/test_activity_*.py`：合成序列与索引测试。

已有 `lane_change_activity_fit.py` 中可复用的锚点逻辑应迁移到空间模块或通过兼容
包装调用；新的正式提取器不继续输出其 Pilot CSV。

## 12. 错误处理与质量审计

- 单个 clip 文件缺失或解析失败：记录到 `clip_runs`，继续其他 clip；
- STD 运动学字段缺失：该 clip 纵向提取失败，但空间提取可继续；
- STD META 缺失或无法确定车辆类别：该 clip 中止，不把未知类别默认为车辆；
- OpenDRIVE 解析或哈希变化：整个空间提取中止，禁止混用地图版本；
- 阈值标定样本不足：中止冻结规则版本；
- 同一 actor、family 出现 Activity 区间重叠：数据库完整性验证失败；
- Track 边界截断的 Activity 设置 `left_censored/right_censored`，不伪造语义 Event；
- 所有失败原因以枚举计数写入数据库运行摘要，不输出大型诊断 CSV。

## 13. 验证策略

### 13.1 单元测试

使用合成轨迹覆盖：

- Stationary 的进入/退出滞回；
- Accelerating/Decelerating 的持续时间、净速度变化和峰值 Event；
- Speed Keeping 的补集与短缺口连接；
- 同维度 Activity 不重叠；
- OpenDRIVE successor 变化保持 Lane Following；
- 左右邻接变化形成带方向的 Lane Change；
- 非邻接车道跳变被拒绝；
- T1/Tcross/T5 顺序和边界截断；
- SQLite 索引、R-tree 时间重叠查询和原始引用完整性。

### 13.2 实验漏斗

1. Smoke：2 个 clip，验证读取、地图匹配、状态机、SQLite 写入和查询；
2. Calibration Pilot：跨日期子集，验证直方图、分日期分布及阈值稳定性；
3. Full calibration：全 Site7 流式标定并冻结规则；
4. 2h Demo：约 32 个完整 clip，生成正式 Activity 索引；
5. Manual validation：每种正式 Activity 随机抽取 10 个区间，按需生成视图。

超过 5 分钟的 Calibration 和 2h Demo 必须在 tmux 中执行并记录 session、日志与
输出路径。

### 13.3 完成判据

- 六类正式 Activity 均可查询；
- 每个有效车辆观测帧在每个维度最多属于一个 Activity；
- Lane Change 只来自同向 OpenDRIVE 左右邻接变化；
- successor/predecessor lane section 变化不被识别为 Lane Change；
- 规则版本和 OpenDRIVE 哈希可追溯；
- R-tree 返回正确的区间重叠结果；
- 最终正式输出不包含逐帧轨迹副本；
- 2h SQLite 小于 100 MB；
- 单元测试、Smoke 和数据库完整性检查通过。

## 14. 后续 Interaction 接口

本 Demo 完成后，Cut-in 不再自行检测 Lane Change，而是查询：

```text
lane_change(CV)
+ relation_state(CV, TF): adjacent_lane -> same_lane
+ relation_state(CV, TF): CV becomes TF rank-1 leader
= cut_in(CV, TF)
```

关系 State 和多车 Interaction 是后续独立阶段，不改变本规范中 Event、Activity
和时间区间索引的接口。
