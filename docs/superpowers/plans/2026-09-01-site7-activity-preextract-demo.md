# Site7 Activity Pre-extraction Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a STD-only, OpenDRIVE-aware offline extractor that calibrates Site7 Activity rules and stores six basic Activity types plus Event anchors in one compact SQLite interval index for a two-hour demo.

**Architecture:** Read `STD_TRK.csv` and the small `STD_TRK_META.csv` only. Use direct STD kinematics for the longitudinal state machine, derive lane assignment and offset from OpenDRIVE for the spatial state machine, and write run-length encoded Event/Activity records through a single SQLite writer with an R-tree interval index. Calibration streams decorrelated observations into fixed-size histograms so no frame-level intermediate dataset is created.

**Tech Stack:** Python 3, NumPy, pandas, SciPy `cKDTree` through the existing `LaneGraph`, stdlib `sqlite3` with R-tree, pytest.

**Spec:** `docs/superpowers/specs/2026-09-01-site7-activity-preextract-demo-design.md`

## Global Constraints

- Read data only from `/mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7/`; write only inside `/home/stu1/Projects/SMART/`.
- Use `STD_TRK.csv` plus `STD_TRK_META.csv`; the runtime must not read `MPM_TRK.csv`.
- Use direct `lonVelocity`, `latVelocity`, and `lonAcceleration`; do not smooth or recompute acceleration.
- Compute `speed = hypot(lonVelocity, latVelocity)`.
- Compute lane ID, offset, lateral direction, and topology validity from `outputs/paper_teaser_stabilization/all_gif_remaining/mapfiles/007.xodr`.
- Store no frame-level derived table, calibration CSV, joined CSV, or default validation PNG.
- The formal output is `data/activity_demo_v01/activity_index.sqlite`, with a target size below 100 MB.
- The six formal Activity types are `stationary`, `speed_keeping`, `accelerating`, `decelerating`, `lane_following`, and `lane_change`; unknown intervals may also be stored for audit.
- Same-actor intervals may overlap across longitudinal/spatial families, but must not overlap within one family.
- Commands expected to exceed five minutes must run in tmux and log under `logs/`.
- Preserve all unrelated dirty-worktree changes; every commit stages only files named by its task.

---

## File Structure

- Create `tools/dji_adapter/activity_types.py`: integer enums and immutable Event/Activity result records shared by all extractors.
- Create `tools/dji_adapter/activity_rules.py`: fixed histograms, calibration accumulator, frozen `ActivityThresholds`, and rule serialization.
- Create `tools/dji_adapter/activity_longitudinal.py`: longitudinal hysteresis state machine and Event generation.
- Create `tools/dji_adapter/activity_spatial.py`: OpenDRIVE lane observations, topology classification, Lane Change anchors, and spatial interval generation.
- Create `tools/dji_adapter/activity_index.py`: SQLite schema, enum dictionaries, lane dictionary, clip/rule insertion, interval insertion, queries, validation, and deterministic sample selection.
- Create `tools/dji_adapter/activity_data.py`: STD/META discovery, vehicle filtering, deterministic clip selection, and per-clip calibration/extraction inputs.
- Create `tools/dji_adapter/run_activity_preextract_demo.py`: calibration and demo orchestration CLI; parallel readers with one SQLite writer.
- Create `tools/dji_adapter/tests/test_activity_types.py`.
- Create `tools/dji_adapter/tests/test_activity_rules.py`.
- Create `tools/dji_adapter/tests/test_activity_longitudinal.py`.
- Create `tools/dji_adapter/tests/test_activity_spatial.py`.
- Create `tools/dji_adapter/tests/test_activity_index.py`.
- Create `tools/dji_adapter/tests/test_activity_data.py`.
- Create `tools/dji_adapter/tests/test_run_activity_preextract_demo.py`.

---

### Task 1: Domain Records and Streaming Rule Calibration

**Files:**
- Create: `tools/dji_adapter/activity_types.py`
- Create: `tools/dji_adapter/activity_rules.py`
- Test: `tools/dji_adapter/tests/test_activity_types.py`
- Test: `tools/dji_adapter/tests/test_activity_rules.py`

**Interfaces:**
- Produces: `Family`, `ActivityType`, `EventType`, `QualityStatus`, `Direction`, `EventRecord`, `ActivityRecord`, `ExtractionResult`.
- Produces: `FixedHistogram.create(start: float, stop: float, step: float)`, `FixedHistogram.update(values: np.ndarray)`, `FixedHistogram.quantile(q: float)`, `FixedHistogram.merge(other)`.
- Produces: `ActivityThresholds`, `CalibrationAccumulator`, `freeze_thresholds(acc: CalibrationAccumulator, rule_version: str, production_ready: bool = True) -> ActivityThresholds`.
- Consumes: only NumPy and stdlib dataclasses/enums.

- [ ] **Step 1: Write failing enum and record tests**

```python
from tools.dji_adapter.activity_types import (
    ActivityRecord,
    ActivityType,
    Direction,
    Family,
)


def test_activity_record_carries_event_keys_and_censoring() -> None:
    row = ActivityRecord(
        actor_id=7,
        family=Family.SPATIAL,
        activity_type=ActivityType.LANE_CHANGE,
        start_frame=100,
        end_frame=150,
        start_event_key="7:lateral_departure:100",
        key_event_key="7:lane_boundary_cross:125",
        end_event_key="7:target_lane_settled:150",
        source_lane="r1_s0_l-2",
        target_lane="r1_s0_l-3",
        direction=Direction.RIGHT,
    )
    assert row.start_frame < row.end_frame
    assert row.direction is Direction.RIGHT
    assert row.left_censored is False
```

- [ ] **Step 2: Run the record test and verify the import fails**

Run: `pytest -q tools/dji_adapter/tests/test_activity_types.py`

Expected: FAIL with `ModuleNotFoundError: tools.dji_adapter.activity_types`.

- [ ] **Step 3: Implement the shared enum and dataclass surface**

```python
class Family(IntEnum):
    LONGITUDINAL = 1
    SPATIAL = 2


class ActivityType(IntEnum):
    STATIONARY = 1
    SPEED_KEEPING = 2
    ACCELERATING = 3
    DECELERATING = 4
    LANE_FOLLOWING = 5
    LANE_CHANGE = 6
    LONGITUDINAL_UNKNOWN = 7
    SPATIAL_UNKNOWN = 8


class EventType(IntEnum):
    STOP_REACHED = 1
    MOTION_START = 2
    ACCELERATION_ONSET = 3
    ACCELERATION_PEAK = 4
    ACCELERATION_END = 5
    DECELERATION_ONSET = 6
    DECELERATION_PEAK = 7
    DECELERATION_END = 8
    SPEED_STABILIZED = 9
    SPEED_DEPARTURE = 10
    LATERAL_DEPARTURE = 11
    LANE_BOUNDARY_CROSS = 12
    TARGET_LANE_SETTLED = 13


class QualityStatus(IntEnum):
    ACCEPTED = 1
    BORDERLINE = 2
    REJECTED = 3


class Direction(IntEnum):
    NONE = 0
    LEFT = 1
    RIGHT = 2


@dataclass(frozen=True)
class EventRecord:
    event_key: str
    actor_id: int
    event_type: EventType
    frame: int
    value: float | None = None
    source_lane: str | None = None
    target_lane: str | None = None
    quality_status: QualityStatus = QualityStatus.ACCEPTED


@dataclass(frozen=True)
class ActivityRecord:
    actor_id: int
    family: Family
    activity_type: ActivityType
    start_frame: int
    end_frame: int
    start_event_key: str | None = None
    key_event_key: str | None = None
    end_event_key: str | None = None
    source_lane: str | None = None
    target_lane: str | None = None
    direction: Direction = Direction.NONE
    quality_status: QualityStatus = QualityStatus.ACCEPTED
    derived_from_state: bool = False
    left_censored: bool = False
    right_censored: bool = False


@dataclass(frozen=True)
class ExtractionResult:
    events: tuple[EventRecord, ...]
    activities: tuple[ActivityRecord, ...]
    diagnostics: dict[str, int | float | str]
```

- [ ] **Step 4: Run the record test and verify it passes**

Run: `pytest -q tools/dji_adapter/tests/test_activity_types.py`

Expected: PASS.

- [ ] **Step 5: Write failing histogram and threshold tests**

```python
def test_fixed_histogram_quantiles_and_merge_are_bounded() -> None:
    left = FixedHistogram.create(-2.0, 2.0, 1.0)
    right = FixedHistogram.create(-2.0, 2.0, 1.0)
    left.update(np.array([-1.8, -0.8, 0.2]))
    right.update(np.array([0.8, 1.8, 9.0]))
    left.merge(right)
    assert left.total == 6
    assert left.overflow == 1
    assert -1.0 <= left.quantile(0.5) <= 1.0


def test_freeze_thresholds_uses_percentiles_and_engineering_floors() -> None:
    acc = CalibrationAccumulator.for_site7()
    acc.stable_acceleration.update(
        np.repeat(np.array([-0.4, -0.1, 0.0, 0.1, 0.4]), 30_000)
    )
    acc.lane_offset.update(np.repeat(np.array([0.2, 0.4, 0.6]), 40_000))
    acc.dates.update({"20250802", "20250803", "20250804", "20250805",
                      "20250806", "20250818", "20250819", "20250820",
                      "20250821", "20250822"})
    rules = freeze_thresholds(acc, "site7-activity-v0.1")
    assert rules.a_acc_on >= 0.3
    assert rules.a_dec_on <= -0.3
    assert 0.2 <= rules.lane_center_threshold <= 0.6
```

- [ ] **Step 6: Run rule tests and verify they fail**

Run: `pytest -q tools/dji_adapter/tests/test_activity_rules.py`

Expected: FAIL because histogram/calibration classes do not exist.

- [ ] **Step 7: Implement bounded histograms and frozen thresholds**

Use fixed edges and integer counts; never append frame samples. `CalibrationAccumulator.for_site7()` creates:

```python
stable_acceleration = FixedHistogram.create(-15.0, 15.0, 0.01)
speed = FixedHistogram.create(0.0, 60.0, 0.02)
lane_offset = FixedHistogram.create(0.0, 5.0, 0.005)
```

`freeze_thresholds` must reject fewer than 100,000 stable acceleration blocks, fewer than 100,000 stable lane-offset blocks, or fewer than 10 dates, then compute:

```python
a_acc_on = max(stable_acceleration.quantile(0.95), 0.3)
a_acc_off = max(stable_acceleration.quantile(0.75), 0.1)
a_dec_on = min(stable_acceleration.quantile(0.05), -0.3)
a_dec_off = min(stable_acceleration.quantile(0.25), -0.1)
lane_center_threshold = lane_offset.quantile(0.50)
```

Include `to_json_dict()`/`from_json_dict()` so the exact rule can be stored in SQLite.
`ActivityThresholds` contains `rule_version`, `production_ready`, `v_stop_on`,
`v_stop_off`, `a_acc_on`, `a_acc_off`, `a_dec_on`, `a_dec_off`,
`lane_center_threshold`, `enter_frames=15`, `exit_frames=9`,
`stationary_enter_frames=30`, `stationary_exit_frames=15`,
`lane_persistence_frames=5`, `lane_anchor_half_window=90`, and `fps=30.0`.
Smoke rules set `production_ready=False`; formal extraction rejects them.

- [ ] **Step 8: Run Task 1 tests**

Run: `pytest -q tools/dji_adapter/tests/test_activity_types.py tools/dji_adapter/tests/test_activity_rules.py`

Expected: PASS.

- [ ] **Step 9: Commit Task 1**

```bash
git add tools/dji_adapter/activity_types.py tools/dji_adapter/activity_rules.py \
  tools/dji_adapter/tests/test_activity_types.py tools/dji_adapter/tests/test_activity_rules.py
git commit -m "Add activity records and calibration rules"
```

---

### Task 2: Longitudinal Activity State Machine

**Files:**
- Create: `tools/dji_adapter/activity_longitudinal.py`
- Test: `tools/dji_adapter/tests/test_activity_longitudinal.py`

**Interfaces:**
- Consumes: `ActivityThresholds`, shared records/enums.
- Produces: `extract_longitudinal_activities(*, actor_id: int, frames: np.ndarray, lon_velocity: np.ndarray, lat_velocity: np.ndarray, lon_acceleration: np.ndarray, rules: ActivityThresholds) -> ExtractionResult`.
- Guarantees: intervals are inclusive `[start_frame, end_frame]`, ordered, and non-overlapping within `Family.LONGITUDINAL`.

The test module defines a local `rules()` fixture returning a production-ready
`ActivityThresholds` with `a_acc_on=0.3`, `a_acc_off=0.1`,
`a_dec_on=-0.3`, `a_dec_off=-0.1`, and `lane_center_threshold=0.3`.

- [ ] **Step 1: Write failing stationary hysteresis test**

```python
def test_stationary_uses_speed_magnitude_and_hysteresis() -> None:
    frames = np.arange(70)
    lon_v = np.r_[np.ones(10), np.full(35, 0.2), np.full(25, 0.7)]
    result = extract_longitudinal_activities(
        actor_id=1,
        frames=frames,
        lon_velocity=lon_v,
        lat_velocity=np.zeros_like(lon_v),
        lon_acceleration=np.zeros_like(lon_v),
        rules=rules(),
    )
    stopped = [a for a in result.activities if a.activity_type is ActivityType.STATIONARY]
    assert [(a.start_frame, a.end_frame) for a in stopped] == [(10, 44)]
    assert stopped[0].derived_from_state
```

- [ ] **Step 2: Run the stationary test and verify failure**

Run: `pytest -q tools/dji_adapter/tests/test_activity_longitudinal.py::test_stationary_uses_speed_magnitude_and_hysteresis`

Expected: FAIL because the extractor is absent.

- [ ] **Step 3: Implement generic persistence and stationary state**

Implement `_runs(mask)`, `_hysteresis_mask(enter_mask, stay_mask, enter_frames, exit_frames)`, and compute speed with `np.hypot(lon_velocity, lat_velocity)`. A stationary episode begins at the first frame of the persistent enter run and ends immediately before the persistent moving exit run.

- [ ] **Step 4: Run the stationary test and verify pass**

Run: same command as Step 2.

Expected: PASS.

- [ ] **Step 5: Add failing acceleration/deceleration tests**

Test direct STD acceleration, 15-frame entry persistence, 9-frame exit persistence, net `lonVelocity` change of at least 0.3 m/s, and peak Event placement:

```python
assert event_by_type(result, EventType.ACCELERATION_PEAK).frame == 24
assert event_by_type(result, EventType.ACCELERATION_PEAK).value == 1.2
assert event_by_type(result, EventType.DECELERATION_PEAK).value == -1.4
```

Also add a candidate with 15 acceleration frames but only `0.1 m/s` net speed change and assert that it does not produce `ACCELERATING`.

- [ ] **Step 6: Run the new tests and verify failure**

Run: `pytest -q tools/dji_adapter/tests/test_activity_longitudinal.py`

Expected: FAIL on missing acceleration/deceleration intervals.

- [ ] **Step 7: Implement acceleration/deceleration and Event anchors**

Apply priority `stationary > accelerating/decelerating > speed_keeping > unknown`. Build acceleration and deceleration hysteresis masks only on non-stationary finite observations, validate net speed change, then generate onset/peak/end events with deterministic keys `"{actor_id}:{event_type.name.lower()}:{frame}"`.

- [ ] **Step 8: Add and pass complement, gap, censoring, and non-overlap tests**

Add tests asserting:

- valid moving frames not assigned to acceleration/deceleration become `SPEED_KEEPING` after 30 frames;
- same-type intervals separated by at most 9 unlabeled frames merge unless another confirmed Activity or frame discontinuity intervenes;
- track-boundary episodes set censoring flags and do not invent missing boundary Events;
- no pair of longitudinal intervals for one actor overlaps.

Run: `pytest -q tools/dji_adapter/tests/test_activity_longitudinal.py`

Expected: PASS.

- [ ] **Step 9: Commit Task 2**

```bash
git add tools/dji_adapter/activity_longitudinal.py \
  tools/dji_adapter/tests/test_activity_longitudinal.py
git commit -m "Add longitudinal activity state machine"
```

---

### Task 3: OpenDRIVE Spatial Activity State Machine

**Files:**
- Create: `tools/dji_adapter/activity_spatial.py`
- Test: `tools/dji_adapter/tests/test_activity_spatial.py`
- Reuse without modification: `tools/dji_adapter/closed_loop/lane_graph.py`
- Reuse without modification: `tools/dji_adapter/site7_cutin_logical_extract.py::batch_snap_lane_graph`

**Interfaces:**
- Consumes: STD track DataFrame with `frame/x/y/heading`, `LaneGraph`, `ActivityThresholds`.
- Produces: `LaneObservation(frame, lane_id, offset, valid, reversed)`.
- Produces: `snap_std_track(track: pd.DataFrame, graph: LaneGraph) -> list[LaneObservation]`.
- Produces: `topology_relation(graph, source_lane: str, target_lane: str) -> TopologyRelation`.
- Produces: `extract_spatial_activities(*, actor_id: int, observations: Sequence[LaneObservation], topology: LaneTopology, rules: ActivityThresholds) -> ExtractionResult`.

`LaneTopology` is a Protocol exposing
`relation(source_lane: str, target_lane: str) -> TopologyRelation`.
`OpenDriveLaneTopology` implements it for `LaneGraph`; the tests implement a
local `FakeTopology` and local `lane_obs`/`lane_change_obs` factories.

- [ ] **Step 1: Write failing topology tests with a fake graph**

```python
def test_successor_transition_remains_lane_following() -> None:
    topology = FakeTopology(successors={"A": {"B"}})
    obs = lane_obs(["A"] * 30 + ["B"] * 30, offsets=[0.2] * 60)
    result = extract_spatial_activities(actor_id=4, observations=obs,
                                        topology=topology, rules=rules())
    assert not activities_of(result, ActivityType.LANE_CHANGE)
    assert coverage(activities_of(result, ActivityType.LANE_FOLLOWING)) == (0, 59)


def test_left_neighbor_transition_produces_t1_tcross_t5() -> None:
    topology = FakeTopology(left_neighbors={"A": "L"})
    obs = lane_change_obs(source="A", target="L", cross_frame=20)
    result = extract_spatial_activities(actor_id=4, observations=obs,
                                        topology=topology, rules=rules())
    change = only_activity(result, ActivityType.LANE_CHANGE)
    assert change.direction is Direction.LEFT
    assert change.start_frame < 20 < change.end_frame
```

- [ ] **Step 2: Run spatial tests and verify import failure**

Run: `pytest -q tools/dji_adapter/tests/test_activity_spatial.py`

Expected: FAIL because the module is absent.

- [ ] **Step 3: Implement observations and topology adapter**

`TopologyRelation` must distinguish `SAME`, `SUCCESSOR`, `PREDECESSOR`, `LEFT`, `RIGHT`, and `UNRELATED`. For lateral relations, verify both lanes are `driving` and their driving headings differ by no more than 45 degrees. `snap_std_track` calls existing vectorized lane snap and marks a point valid when the lane is driving and offset is at most lane half-width plus 0.5 m; derive width from `_piecewise_eval(lane.width_polys, local_s)`, with a 2.5 m distance fallback when no width polynomial exists.

- [ ] **Step 4: Run topology tests and verify the successor case passes**

Run: `pytest -q tools/dji_adapter/tests/test_activity_spatial.py::test_successor_transition_remains_lane_following`

Expected: PASS.

- [ ] **Step 5: Implement debounced transitions and Lane Change anchors**

Require five source-lane frames and five target-lane frames. For a LEFT/RIGHT transition, set `Tcross` to the first frame of the persistent target run, search at most 90 frames on each side, set T1 to the end of the nearest pre-cross five-frame `offset <= lane_center_threshold` run, and T5 to the start of the first post-cross five-frame center run. `crossing_peak` may be recorded in diagnostics but must not reject an otherwise valid topology change.

- [ ] **Step 6: Add tests for right change, unrelated jump, missing anchors, and boundary censoring**

Assertions must cover:

- RIGHT direction from right-neighbor topology;
- unrelated transition becomes `SPATIAL_UNKNOWN` and does not enter the formal Lane Change table;
- incomplete T1/T5 is diagnostic rejected/borderline, not accepted;
- accepted interval is carved out of Lane Following so same-family intervals never overlap;
- successor/predecessor chains remain one Lane Following activity when no unknown gap occurs.

- [ ] **Step 7: Run all spatial tests**

Run: `pytest -q tools/dji_adapter/tests/test_activity_spatial.py`

Expected: PASS.

- [ ] **Step 8: Commit Task 3**

```bash
git add tools/dji_adapter/activity_spatial.py \
  tools/dji_adapter/tests/test_activity_spatial.py
git commit -m "Add OpenDRIVE spatial activity extractor"
```

---

### Task 4: Compact SQLite Activity Index

**Files:**
- Create: `tools/dji_adapter/activity_index.py`
- Test: `tools/dji_adapter/tests/test_activity_index.py`

**Interfaces:**
- Consumes: shared records, one clip at a time, one frozen rule version.
- Produces: `ActivityIndex.create(path: Path)`, context manager close/checkpoint behavior.
- Produces: `insert_rule_version`, `insert_source_clip`, `insert_extraction`, `sample_for_validation`, `query_overlaps`, `validate_integrity`, `summary`.

- [ ] **Step 1: Write failing schema and R-tree tests**

```python
def test_index_inserts_events_activities_and_queries_overlap(tmp_path: Path) -> None:
    db = ActivityIndex.create(tmp_path / "activity.sqlite")
    clip_key = db.insert_source_clip(source_clip())
    ids = db.insert_extraction(clip_key, "site7-activity-v0.1", extraction())
    overlaps = db.query_overlaps(clip_key=clip_key, start_frame=110, end_frame=120)
    assert set(overlaps["activity_id"]) == set(ids)
    assert db.validate_integrity()["same_family_overlap_count"] == 0
```

- [ ] **Step 2: Run index test and verify failure**

Run: `pytest -q tools/dji_adapter/tests/test_activity_index.py`

Expected: FAIL because `ActivityIndex` is absent.

- [ ] **Step 3: Implement schema and integer dictionaries**

Create `source_clips`, `rule_versions`, `enum_values`, `map_lanes`, `events`, `activities`, `validation_samples`, `clip_runs`, and `run_summary`. Enable foreign keys. Create the three B-tree indexes in the spec and:

```sql
CREATE VIRTUAL TABLE activity_interval_rtree USING rtree(
  activity_id,
  clip_min, clip_max,
  frame_start, frame_end
);
```

Use one transaction per clip. Resolve Event string keys to inserted integer IDs and lane strings to `map_lanes.lane_key` before inserting activities.

- [ ] **Step 4: Run schema test and verify pass**

Run: same command as Step 2.

Expected: PASS.

- [ ] **Step 5: Add failing integrity and deterministic-sampling tests**

Test that same-family overlap is detected, cross-family overlap is allowed, R-tree rows match formal Activity rows, orphan Event references fail validation, and `sample_for_validation(per_type=10, seed=20260901)` returns the same IDs across repeated calls.

- [ ] **Step 6: Implement integrity, summary, and validation sample queries**

`validate_integrity()` must return named counts and raise only when `strict=True`. `summary()` returns clip count, actor count, Event/Activity count, per-type counts/duration quantiles, database bytes, and all clip failure-reason counts without writing CSV.

- [ ] **Step 7: Run all index tests**

Run: `pytest -q tools/dji_adapter/tests/test_activity_index.py`

Expected: PASS.

- [ ] **Step 8: Commit Task 4**

```bash
git add tools/dji_adapter/activity_index.py \
  tools/dji_adapter/tests/test_activity_index.py
git commit -m "Add compact SQLite activity index"
```

---

### Task 5: STD Data Access, Calibration Sampling, and 2h Selection

**Files:**
- Create: `tools/dji_adapter/activity_data.py`
- Test: `tools/dji_adapter/tests/test_activity_data.py`

**Interfaces:**
- Produces: `SourceClip(clip_id, std_path, std_meta_path, frame_count, duration_s, source_date)`.
- Produces: `discover_source_clips(manifest: Path, tracks_root: Path) -> list[SourceClip]`.
- Produces: `select_demo_clips(clips, target_seconds: float, seed: int) -> list[SourceClip]`.
- Produces: `load_vehicle_tracks(source: SourceClip, usecols: Sequence[str]) -> dict[int, pd.DataFrame]`.
- Produces: `collect_clip_calibration(source, graph, sample_stride=30) -> CalibrationAccumulator`.
- Guarantees: no reference to an MPM filename or field.

- [ ] **Step 1: Write failing discovery and selection tests using temporary STD/META fixtures**

```python
def test_discovery_uses_only_std_and_meta(tmp_path: Path) -> None:
    source = make_clip_fixture(tmp_path, clip_id="DJI_20250802072117_0001_V")
    clips = discover_source_clips(source.manifest, source.tracks_root)
    assert clips[0].std_path.name.endswith("_STD_TRK.csv")
    assert clips[0].std_meta_path.name.endswith("_STD_TRK_META.csv")
    assert "MPM" not in str(clips[0])


def test_demo_selection_is_deterministic_date_stratified_and_reaches_target() -> None:
    selected = select_demo_clips(clips_across_dates(), target_seconds=7200, seed=20260901)
    assert sum(c.duration_s for c in selected) >= 7200
    assert selected == select_demo_clips(clips_across_dates(), 7200, 20260901)
    assert len({c.source_date for c in selected}) >= 10
```

- [ ] **Step 2: Run data tests and verify failure**

Run: `pytest -q tools/dji_adapter/tests/test_activity_data.py`

Expected: FAIL because `activity_data` is absent.

- [ ] **Step 3: Implement source discovery and deterministic selection**

Deduplicate manifest `clip_id`, obtain frames from each clip `_benchmark.json`, derive duration as `frames / 30.0`, stable-hash clip IDs with the seed, then round-robin through sorted dates until accumulated duration reaches the target. Resolve only STD and META paths and raise a precise missing-file error.

- [ ] **Step 4: Implement vehicle-only loading**

Read META `id,class`, select class 0 IDs, read only requested STD columns, filter `id` against the vehicle set, split each actor whenever `np.diff(frame) != 1`, and return ordered segments without changing numeric values.

- [ ] **Step 5: Add calibration tests and implementation**

Fixtures must prove that:

- only every 30th frame per actor enters histogram statistics;
- stable acceleration uses direct `lonAcceleration` where `speed > 0.5` and one-second `lonVelocity` change is at most 0.3;
- STD `laneId` stable windows are snapped to OpenDRIVE for offset calibration;
- returned accumulator contains counts only, not arrays of frame samples.

Implement `collect_clip_calibration` to update fixed histograms and date/clip counters.

- [ ] **Step 6: Run all data tests**

Run: `pytest -q tools/dji_adapter/tests/test_activity_data.py`

Expected: PASS.

- [ ] **Step 7: Commit Task 5**

```bash
git add tools/dji_adapter/activity_data.py \
  tools/dji_adapter/tests/test_activity_data.py
git commit -m "Add STD-only activity data pipeline"
```

---

### Task 6: End-to-End CLI and Single-Writer Orchestration

**Files:**
- Create: `tools/dji_adapter/run_activity_preextract_demo.py`
- Test: `tools/dji_adapter/tests/test_run_activity_preextract_demo.py`

**Interfaces:**
- Consumes: Tasks 1--5.
- Produces CLI phases: `calibrate`, `extract`, `all`, and `summarize`.
- Produces: `run_calibration(...) -> ActivityThresholds`, `process_demo_clip(...) -> ClipExtraction`, `run_demo(...) -> dict[str, object]`.

`ClipExtraction` is an immutable CLI-layer dataclass containing
`source: SourceClip`, `extraction: ExtractionResult`,
`actor_count: int`, `track_row_count: int`, `elapsed_s: float`, and
`error: str | None`. Workers return this dataclass; only the parent process
owns `ActivityIndex` and writes SQLite.

- [ ] **Step 1: Write failing parser and no-MPM contract tests**

```python
def test_parser_defaults_to_std_only_site7_paths() -> None:
    args = build_arg_parser().parse_args(["all"])
    assert args.tracks_root == Path("/mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7")
    assert args.output == Path("data/activity_demo_v01/activity_index.sqlite")


def test_runtime_source_does_not_reference_mpm() -> None:
    source = Path(run_activity_preextract_demo.__file__).read_text()
    assert "MPM_TRK" not in source
```

- [ ] **Step 2: Run CLI tests and verify failure**

Run: `pytest -q tools/dji_adapter/tests/test_run_activity_preextract_demo.py`

Expected: FAIL because the CLI module is absent.

- [ ] **Step 3: Implement parser and atomic output setup**

Required options:

```text
phase: calibrate | extract | all | summarize
--manifest data/dji_split_site7_v2/split_manifest.csv
--tracks-root /mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7
--xodr outputs/paper_teaser_stabilization/all_gif_remaining/mapfiles/007.xodr
--output data/activity_demo_v01/activity_index.sqlite
--calibration-mode smoke | pilot | full
--calibration-limit-clips
--demo-hours 2.0
--workers
--seed 20260901
```

Build a new database at `<output>.building`, close and validate it, then atomically replace `<output>`. Refuse to overwrite an existing formal output unless `--overwrite` is supplied.

- [ ] **Step 4: Implement calibration orchestration**

Workers read clips and return only histogram counts/diagnostics. The parent merges accumulators, freezes thresholds, writes `rule_versions`, source clip provenance, and calibration summary to SQLite. Smoke mode may bypass production minimum-count checks only when it creates `ActivityThresholds(production_ready=False)`; formal extraction must reject that rule.

- [ ] **Step 5: Implement demo extraction orchestration**

Select at least 7,200 seconds of clips, load STD/META, extract longitudinal and spatial timelines per vehicle segment, and return records to the parent. Only the parent opens SQLite for writes. Insert one clip per transaction, record failures in `clip_runs`, then populate deterministic validation samples.

- [ ] **Step 6: Add integration tests with fake two-clip data and fake topology**

The test must run `all` into a temporary SQLite database and assert:

- `source_clips`, `rule_versions`, `events`, `activities`, and R-tree contain rows;
- all six formal Activity enum values are queryable from suitable fixtures;
- no MPM file is created or opened;
- summary reports zero same-family overlaps;
- no CSV or Parquet appears next to the database.

- [ ] **Step 7: Run all focused tests**

Run:

```bash
pytest -q \
  tools/dji_adapter/tests/test_activity_types.py \
  tools/dji_adapter/tests/test_activity_rules.py \
  tools/dji_adapter/tests/test_activity_longitudinal.py \
  tools/dji_adapter/tests/test_activity_spatial.py \
  tools/dji_adapter/tests/test_activity_index.py \
  tools/dji_adapter/tests/test_activity_data.py \
  tools/dji_adapter/tests/test_run_activity_preextract_demo.py
```

Expected: PASS.

- [ ] **Step 8: Commit Task 6**

```bash
git add tools/dji_adapter/run_activity_preextract_demo.py \
  tools/dji_adapter/tests/test_run_activity_preextract_demo.py
git commit -m "Add Site7 activity pre-extraction CLI"
```

---

### Task 7: Real Smoke, Calibration Funnel, and 2h Demo

**Files:**
- Create at runtime: `tmp/activity_demo_v01_smoke.sqlite`
- Create at runtime: `data/activity_demo_v01/activity_index.sqlite`
- Create at runtime: `logs/activity_calibration_pilot.log`
- Create at runtime: `logs/activity_demo_v01.log`
- Modify only if a real defect is exposed: the Task 1--6 modules and their matching tests.

**Interfaces:**
- Consumes: the completed CLI.
- Produces: validated formal SQLite database and reported threshold/count/size evidence.

- [ ] **Step 1: Run the complete focused test suite fresh**

Run the Task 6 Step 7 command.

Expected: PASS with zero failures.

- [ ] **Step 2: Run a two-clip real Smoke**

Run:

```bash
python -m tools.dji_adapter.run_activity_preextract_demo all \
  --calibration-mode smoke \
  --calibration-limit-clips 2 \
  --demo-hours 0.12 \
  --workers 1 \
  --output tmp/activity_demo_v01_smoke.sqlite \
  --overwrite
```

Expected: database created; at least one longitudinal and one spatial Activity; integrity summary has zero same-family overlaps and zero orphan Event/R-tree rows.

- [ ] **Step 3: Inspect Smoke database size and query examples**

Run:

```bash
python -m tools.dji_adapter.run_activity_preextract_demo summarize \
  --output tmp/activity_demo_v01_smoke.sqlite
```

Expected: JSON printed to stdout only; no CSV/Parquet/PNG generated.

- [ ] **Step 4: Start a cross-date Calibration Pilot in tmux**

Run:

```bash
tmux new -d -s smart_activity_calib_pilot \
  "cd /home/stu1/Projects/SMART && python -m tools.dji_adapter.run_activity_preextract_demo calibrate \
   --calibration-mode pilot --calibration-limit-clips 120 --workers 8 \
   --output tmp/activity_calibration_pilot.sqlite --overwrite \
   2>&1 | tee logs/activity_calibration_pilot.log"
```

Immediately verify with `tmux ls` and report session/log/output. Pilot succeeds when dates and stable sample counts are sufficient for a production-quality rule and per-date P05/P95 values do not reveal a parser or unit-scale split. If not sufficient, increase the Pilot clip count before Full.

- [ ] **Step 5: Start Full calibration plus 2h extraction in tmux**

Run:

```bash
tmux new -d -s smart_activity_demo_v01 \
  "cd /home/stu1/Projects/SMART && python -m tools.dji_adapter.run_activity_preextract_demo all \
   --calibration-mode full --demo-hours 2.0 --workers 8 \
   --output data/activity_demo_v01/activity_index.sqlite --overwrite \
   2>&1 | tee logs/activity_demo_v01.log"
```

Immediately verify with `tmux ls` and report session/log/output. Poll at bounded intervals without blocking longer than 60 seconds.

- [ ] **Step 6: Verify the formal database**

After completion, run:

```bash
python -m tools.dji_adapter.run_activity_preextract_demo summarize \
  --output data/activity_demo_v01/activity_index.sqlite

du -h data/activity_demo_v01/activity_index.sqlite
```

Required evidence:

- selected duration is at least 7,200 seconds;
- six formal Activity types are present or any absent type is explicitly reported as an empirical limitation rather than fabricated;
- same-family overlap count is zero;
- orphan Event and R-tree counts are zero;
- Lane Change source/target lanes are lateral OpenDRIVE neighbors;
- final database is below 100 MB;
- no frame-level derived CSV/Parquet exists in `data/activity_demo_v01/`.

- [ ] **Step 7: Run regression tests after real-data execution**

Run the Task 6 Step 7 test command again.

Expected: PASS.

- [ ] **Step 8: Commit only code/test corrections exposed by real data**

If no correction was required, do not create an empty commit. If corrections were required, stage only the exact matching module/test pairs and commit:

```bash
git commit -m "Harden Site7 activity extraction on real data"
```

Do not commit the SQLite database, logs, or other runtime outputs unless the user explicitly requests it.
