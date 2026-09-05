# Site7 Cut-in Condition Clustering Pilot Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reproducible Pilot that clusters all 32,704 valid site7 cut-in events from 20 pre-`T1` condition features, validates HDBSCAN against GMM/K-Means, and profiles behavior outcomes without using them to form clusters.

**Architecture:** A feature builder creates a traceable event-level raw matrix and backfills only the one-second pre-`T1` CV acceleration statistic. A serializable preprocessing layer applies the frozen transforms and group weights. A clustering runner performs the declared HDBSCAN grid, bootstrap stability checks, and two baselines; a report builder produces static diagnostics and cluster profiles while keeping every event, including HDBSCAN noise.

**Tech Stack:** Python 3.9, pandas 2.0.3, NumPy 1.26.4, SciPy 1.10.1, matplotlib 3.9.2, scikit-learn 1.5.2, hdbscan 0.8.40, pytest.

**Spec:** `docs/superpowers/specs/2026-09-05-site7-cutin-condition-clustering-design.md`

## Global Constraints

- Read raw trajectories only from `/mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7/`; write all products inside `/home/stu1/Projects/SMART/`.
- Install new packages only into the `SMART` conda environment; do not modify base or system packages.
- Select events only with `membership_status=pass` and `qc_status=pass`; do not use audit notes or routine-rule labels for selection.
- First-layer inputs contain only `T1` snapshots or frames strictly earlier than `T1`; no outcome variable may enter preprocessing or clustering.
- Preserve HDBSCAN label `-1` as `noise`; never treat it as deletion or QC failure.
- Do not overwrite `outputs/reports/site7_v2_cutin/cutin_events_raw.csv`.
- Run any command expected to exceed five minutes in tmux session `smart_site7_ci_cluster_pilot`, logging to `logs/site7_ci_cluster_pilot.log`.
- Store Pilot outputs in `outputs/reports/site7_v2_cutin/condition_clustering_pilot/`.

---

### Task 1: Build the leakage-safe 20-feature raw matrix

**Files:**
- Create: `tools/dji_adapter/site7_cutin_cluster_features.py`
- Create: `tools/dji_adapter/tests/test_site7_cutin_cluster_features.py`
- Modify: `requirements.txt`

**Interfaces:**
- Consumes: `cutin_events_raw.csv`, clip-level `STD_TRK.csv`, `event_id`, `clip_id`, `cv_track_id`, `T1_30hz`, role status and role relation columns.
- Produces: `FEATURE_COLUMNS: tuple[str, ...]`, `select_cluster_events(events: pd.DataFrame) -> pd.DataFrame`, `pre_t1_acceleration(track: pd.DataFrame, t1: int, fps: float = 30.0, window_s: float = 1.0) -> dict[str, object]`, and `build_condition_features(events: pd.DataFrame, tracks_root: Path) -> tuple[pd.DataFrame, dict[str, object]]`.

- [ ] **Step 1: Add failing selection, temporal-boundary, and feature-contract tests**

```python
def test_selection_ignores_manual_and_routine_labels():
    events = pd.DataFrame([
        {"event_id": "keep", "membership_status": "pass", "qc_status": "pass",
         "manual_notes": "复杂", "routine_context_status": "exclude"},
        {"event_id": "drop", "membership_status": "fail", "qc_status": "reject",
         "manual_notes": "", "routine_context_status": "pass"},
    ])
    assert select_cluster_events(events)["event_id"].tolist() == ["keep"]

def test_pre_t1_acceleration_never_reads_t1_or_future():
    track = pd.DataFrame({"frame": [68, 69, 70, 71],
                          "lonAcceleration": [1.0, 3.0, 999.0, 999.0]})
    result = pre_t1_acceleration(track, t1=70, fps=2.0, window_s=1.0)
    assert result["cv_a_lon_pre1s_median"] == 2.0
    assert result["pre_history_last_frame"] == 69

def test_feature_contract_has_twenty_unique_inputs_without_tf_duplicates():
    assert len(FEATURE_COLUMNS) == len(set(FEATURE_COLUMNS)) == 20
    assert "d_T1" not in FEATURE_COLUMNS
    assert "closing_T1" not in FEATURE_COLUMNS
    assert "invTTC_T1" not in FEATURE_COLUMNS
```

- [ ] **Step 2: Run the new tests and verify RED**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_cluster_features.py
```

Expected: import or assertion failure because the feature module does not exist.

- [ ] **Step 3: Add clustering dependencies in the project environment contract**

Append exactly these lines to `requirements.txt` and install them only in `SMART`:

```text
scikit-learn==1.5.2
hdbscan==0.8.40
```

Run:

```bash
conda run -n SMART python -m pip install scikit-learn==1.5.2 hdbscan==0.8.40
conda run -n SMART python -c "import sklearn,hdbscan; print(sklearn.__version__)"
```

Expected: `1.5.2` and a successful `hdbscan` import.

- [ ] **Step 4: Implement event selection, role masks, and pre-`T1` acceleration**

Define the feature order exactly as:

```python
BASE_FEATURES = (
    "cv_speed_T1", "tf_speed_T1", "cv_a_lon_pre1s_median",
    "local_density_100m_T1",
)
ROLE_FEATURES = tuple(
    f"{role}_{suffix}"
    for role in ("OL", "OF", "TL", "TF")
    for suffix in ("present", "clearance_T1", "closing_speed_T1", "inv_ttc_T1")
)
FEATURE_COLUMNS = BASE_FEATURES + ROLE_FEATURES
```

`select_cluster_events` must validate unique `event_id` and select solely from `membership_status` and `qc_status`. For each role, derive `ROLE_present = int(ROLE_status == "present")`. `pre_t1_acceleration` must use frames in `[T1-30, T1)` and return `complete` for 30 frames, `partial` for 15–29 frames, and `missing` for fewer than 15 finite samples. Partial histories use their observed median; missing histories remain `NaN` for the preprocessor to impute and are never silently dropped.

`build_condition_features` must read each clip once with only `id`, `frame`, and `lonAcceleration`, group events by clip/CV, merge results one-to-one on `event_id`, and emit an audit containing selected count, duplicate count, history-status counts, non-finite counts, and role-status counts.

- [ ] **Step 5: Run tests and a 50-event smoke build**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_cluster_features.py

conda run -n SMART python -m tools.dji_adapter.site7_cutin_cluster_features \
  --events-csv outputs/reports/site7_v2_cutin/cutin_events_raw.csv \
  --tracks-root /mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7 \
  --output-dir outputs/reports/site7_v2_cutin/condition_clustering_pilot/smoke \
  --limit 50
```

Expected: tests pass; smoke output contains 50 unique event rows, 20 feature columns, and no field whose name contains `Tcross`, `T5`, `phase`, `response`, `rear_min`, or `manual`.

- [ ] **Step 6: Commit Task 1**

```bash
git add requirements.txt \
  tools/dji_adapter/site7_cutin_cluster_features.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_features.py
git commit -m "Build leakage-safe cut-in clustering features"
```

---

### Task 2: Implement the frozen robust preprocessing contract

**Files:**
- Create: `tools/dji_adapter/site7_cutin_cluster_preprocess.py`
- Create: `tools/dji_adapter/tests/test_site7_cutin_cluster_preprocess.py`

**Interfaces:**
- Consumes: DataFrame containing `event_id`, role statuses, and `FEATURE_COLUMNS` from Task 1.
- Produces: `PreprocessorState`, `fit_condition_preprocessor(frame: pd.DataFrame) -> PreprocessorState`, `transform_condition_features(frame: pd.DataFrame, state: PreprocessorState) -> np.ndarray`, `save_preprocessor(state: PreprocessorState, path: Path) -> None`, and `load_preprocessor(path: Path) -> PreprocessorState`.

- [ ] **Step 1: Add failing tests for transformations, missing roles, and serialization**

```python
def test_absent_role_uses_mask_zero_and_neutral_scaled_relations():
    frame = make_complete_feature_frame()
    frame.loc[0, ["OL_present", "OL_clearance_T1",
                  "OL_closing_speed_T1", "OL_inv_ttc_T1"]] = [0, np.nan, np.nan, np.nan]
    state = fit_condition_preprocessor(frame)
    matrix = transform_condition_features(frame, state)
    columns = list(state.feature_columns)
    assert matrix[0, columns.index("OL_present")] == 0.0
    assert np.allclose(matrix[0, [columns.index("OL_clearance_T1"),
                                  columns.index("OL_closing_speed_T1"),
                                  columns.index("OL_inv_ttc_T1")]], 0.0)

def test_preprocessor_round_trip_is_exact(tmp_path):
    frame = make_complete_feature_frame()
    state = fit_condition_preprocessor(frame)
    expected = transform_condition_features(frame, state)
    save_preprocessor(state, tmp_path / "preprocessor.json")
    actual = transform_condition_features(frame, load_preprocessor(tmp_path / "preprocessor.json"))
    assert np.array_equal(expected, actual)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_cluster_preprocess.py
```

Expected: import failure because the preprocessing module does not exist.

- [ ] **Step 3: Implement transform fitting and JSON state**

`PreprocessorState` must store feature order, P1/P99 caps, medians, IQRs, `invTTC` P99 caps, log-clearance flags, imputation values, and weights. Apply transforms in this order: role-aware missingness, clearance `log1p(max(x, 0))`, clipping, median/IQR scaling, scaled-zero imputation, group weights.

Use these fixed groups and weights:

```python
GROUPS = {
    "kinematics": ("cv_speed_T1", "tf_speed_T1", "cv_a_lon_pre1s_median"),
    "density": ("local_density_100m_T1",),
    "OL": tuple(c for c in FEATURE_COLUMNS if c.startswith("OL_")),
    "OF": tuple(c for c in FEATURE_COLUMNS if c.startswith("OF_")),
    "TL": tuple(c for c in FEATURE_COLUMNS if c.startswith("TL_")),
    "TF": tuple(c for c in FEATURE_COLUMNS if c.startswith("TF_")),
}
weight = 1.0 / math.sqrt(len(GROUPS[group]))
```

Reject duplicate events, missing required columns, infinite transformed values, and non-positive IQR without a deterministic fallback. For a zero-IQR feature, use scale `1.0` and record it in `constant_features`.

- [ ] **Step 4: Run the branch-owned Task 1–2 regression set**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_cluster_features.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_preprocess.py
```

Expected: all tests pass and serialization produces byte-stable JSON for the same input.

- [ ] **Step 5: Commit Task 2**

```bash
git add tools/dji_adapter/site7_cutin_cluster_preprocess.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_preprocess.py
git commit -m "Add reproducible cut-in cluster preprocessing"
```

---

### Task 3: Run HDBSCAN discovery and GMM/K-Means validation

**Files:**
- Create: `tools/dji_adapter/site7_cutin_condition_cluster.py`
- Create: `tools/dji_adapter/tests/test_site7_cutin_condition_cluster.py`

**Interfaces:**
- Consumes: raw feature DataFrame, transformed `np.ndarray`, and `PreprocessorState` from Tasks 1–2.
- Produces: `scan_hdbscan(matrix: np.ndarray, event_ids: Sequence[str], seed: int = 20260905) -> tuple[pd.DataFrame, dict[str, np.ndarray]]`, `bootstrap_stability(matrix: np.ndarray, params: Mapping[str, int], seed: int = 20260905) -> dict[str, float]`, `fit_baselines(matrix: np.ndarray, candidate_k: Sequence[int], seed: int = 20260905) -> tuple[pd.DataFrame, dict[str, np.ndarray]]`, and one assignment row for every selected event.

- [ ] **Step 1: Add failing algorithm-contract tests**

```python
def test_hdbscan_noise_rows_are_preserved():
    matrix = np.array([[0, 0], [0.1, 0], [10, 10], [10.1, 10], [100, -100]], dtype=float)
    metrics, assignments = scan_hdbscan(
        matrix, [f"e{i}" for i in range(len(matrix))],
        parameter_grid=[{"min_cluster_size": 2, "min_samples": 1}],
    )
    labels = next(iter(assignments.values()))
    assert len(labels) == len(matrix)
    assert metrics.iloc[0]["n_events"] == len(matrix)

def test_baselines_are_reproducible():
    matrix = make_three_cluster_matrix(seed=5)
    first, first_labels = fit_baselines(matrix, candidate_k=[2, 3, 4], seed=11)
    second, second_labels = fit_baselines(matrix, candidate_k=[2, 3, 4], seed=11)
    pd.testing.assert_frame_equal(first, second)
    assert all(np.array_equal(first_labels[k], second_labels[k]) for k in first_labels)
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_condition_cluster.py
```

Expected: import failure because the clustering runner does not exist.

- [ ] **Step 3: Implement the declared HDBSCAN grid and metrics**

Use `hdbscan.HDBSCAN(metric="euclidean", cluster_selection_method="eom", prediction_data=True)` for all 12 combinations of `min_cluster_size={50,100,200,400}` and `min_samples={10,20,50}`. For every run record number of events, non-noise clusters, noise fraction, smallest/largest cluster, mean cluster persistence, and silhouette on a fixed seeded sample of at most 5,000 non-noise events.

Rank only configurations with 2–12 non-noise clusters, coverage at least 0.70, and smallest cluster at least 50. Take the top three by mean persistence and run five 80% seeded bootstrap refits; calculate pairwise adjusted Rand index on overlapping sampled events. Select the highest mean bootstrap ARI, then mean persistence, then coverage. If no configuration passes the gates, emit `selection_status=no_stable_discrete_solution` and keep every grid result without forcing a winner.

- [ ] **Step 4: Implement GMM and K-Means baselines**

Fit full-covariance GMM for `K=2..12` with `random_state=20260905`, `n_init=3`, and `reg_covar=1e-6`; select the lowest BIC. Fit K-Means with `n_init=20` for the GMM-selected K and, when available, the selected HDBSCAN non-noise cluster count. Record BIC, inertia, sampled silhouette, cluster sizes, and seed. Baselines may validate structure but cannot replace failed HDBSCAN gates silently.

- [ ] **Step 5: Run unit and synthetic stability tests**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_condition_cluster.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_preprocess.py
```

Expected: all tests pass; synthetic three-cluster data produces three stable groups for at least one declared configuration; all label arrays retain their input length.

- [ ] **Step 6: Commit Task 3**

```bash
git add tools/dji_adapter/site7_cutin_condition_cluster.py \
  tools/dji_adapter/tests/test_site7_cutin_condition_cluster.py
git commit -m "Add cut-in condition clustering pilot"
```

---

### Task 4: Produce auditable cluster profiles and execute the Pilot

**Files:**
- Create: `tools/dji_adapter/site7_cutin_cluster_report.py`
- Create: `tools/dji_adapter/tests/test_site7_cutin_cluster_report.py`
- Create at runtime: `outputs/reports/site7_v2_cutin/condition_clustering_pilot/*`

**Interfaces:**
- Consumes: original event table, raw/scaled features, assignments, algorithm metrics, and the 120-row audit Pilot table when available.
- Produces: `build_cluster_profiles(events: pd.DataFrame, assignments: pd.DataFrame, feature_columns: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]`, static PNG figures, `summary.json`, and dependency-free `index.html`.

- [ ] **Step 1: Add failing report and leakage-audit tests**

```python
def test_every_event_appears_once_in_assignments_and_profiles():
    events, assignments = make_report_fixture_with_noise()
    condition, outcome = build_cluster_profiles(events, assignments, FEATURE_COLUMNS)
    assert assignments["event_id"].is_unique
    assert set(assignments["event_id"]) == set(events["event_id"])
    assert -1 in set(assignments["hdbscan_cluster"])
    assert condition.groupby("cluster")["n"].first().sum() == len(events)

def test_leakage_audit_rejects_post_t1_columns():
    with pytest.raises(ValueError, match="post-T1"):
        audit_feature_names((*FEATURE_COLUMNS, "d_Tcross"))
```

- [ ] **Step 2: Run tests and verify RED**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_cluster_report.py
```

Expected: import failure because the report module does not exist.

- [ ] **Step 3: Implement profiles, bias audits, and static report**

Condition profiles must report per-cluster `n`, feature median, IQR, and robust standardized difference from the full population. Outcome profiles must use exactly this list; none may be passed back to the clusterer:

```python
OUTCOME_COLUMNS = (
    "d_Tcross", "d_T5", "t_cutin_s", "phase1_s", "phase2_s",
    "cv_p1_a_lon_min", "cv_p1_a_lon_max", "cv_p1_a_lon_mean",
    "cv_p1_a_lon_rms", "cv_p1_a_lat_abs_peak",
    "cv_p1_jerk_lon_rms", "cv_p1_jerk_lat_rms",
    "cv_p2_a_lon_min", "cv_p2_a_lon_max", "cv_p2_a_lon_mean",
    "cv_p2_a_lon_rms", "cv_p2_a_lat_abs_peak",
    "cv_p2_jerk_lon_rms", "cv_p2_jerk_lat_rms",
    "tf_response_latency_s", "tf_a_lon_min", "tf_jerk_lon_rms",
    "tf_speed_loss", "rear_min_clearance", "rear_min_thw",
    "rear_min_ttc", "rear_max_inv_ttc", "rear_max_drac",
    "rear_tet_ttc3_s", "rear_tit_inv_ttc_excess",
)
```

Generate:

- PCA diagnostic scatter with `noise` displayed rather than hidden;
- cluster-size and membership-probability plots;
- condition-profile heatmap;
- per-cluster distributions of `d_Tcross`, `d_T5`, `t_cutin_s`, `cv_p1_a_lon_mean`, `cv_p1_a_lat_abs_peak`, `tf_response_latency_s`, `tf_a_lon_min`, `rear_min_ttc`, and `rear_max_drac`;
- crosstabs against `clip_id`, `prev_lane_id|new_lane_id`, `target_side`, and the 120 audit note categories;
- explicit warnings when one clip or lane pair accounts for more than 50% of a cluster.

Write pure static HTML with relative local PNG paths and no CDN dependency. Include the exact feature list, transforms, selected parameters, all rejected parameter configurations, noise count, and failure status.

- [ ] **Step 4: Run the 50-event end-to-end smoke test**

Run:

```bash
conda run -n SMART python -m tools.dji_adapter.site7_cutin_condition_cluster \
  --events-csv outputs/reports/site7_v2_cutin/cutin_events_raw.csv \
  --tracks-root /mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7 \
  --output-dir outputs/reports/site7_v2_cutin/condition_clustering_pilot/smoke \
  --limit 50 --smoke
```

Expected: exit code 0; 50 raw feature rows and 50 assignment rows; report opens without external resources; the smoke run is labelled non-inferential and does not select final parameters.

- [ ] **Step 5: Run the canonical branch-owned regression gate**

Run:

```bash
TMPDIR=/home/stu1/Projects/SMART/outputs/tmp/pytest \
conda run -n SMART python -m pytest -q \
  tools/dji_adapter/tests/test_site7_cutin_cluster_features.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_preprocess.py \
  tools/dji_adapter/tests/test_site7_cutin_condition_cluster.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_report.py
```

Expected: all 109 branch-owned tests pass with no test silently skipped. The
upstream workspace-only `test_site7_cutin_logical_extract.py` is absent from
this branch's `HEAD` and is therefore not part of the canonical gate.

- [ ] **Step 6: Start the full Pilot in tmux**

Run:

```bash
tmux new-session -d -s smart_site7_ci_cluster_pilot \
  "cd /home/stu1/Projects/SMART && \
   conda run -n SMART python -m tools.dji_adapter.site7_cutin_condition_cluster \
     --events-csv outputs/reports/site7_v2_cutin/cutin_events_raw.csv \
     --tracks-root /mnt/Expansion/ADSafety_Data/site7/output/ADS_2_7 \
     --audit-csv outputs/reports/site7_v2_cutin/routine_filter_pilot/routine_filter_pilot_events.csv \
     --output-dir outputs/reports/site7_v2_cutin/condition_clustering_pilot \
   2>&1 | tee logs/site7_ci_cluster_pilot.log"
tmux ls | rg smart_site7_ci_cluster_pilot
```

Expected: tmux session is online and progress is written to `logs/site7_ci_cluster_pilot.log`.

- [ ] **Step 7: Verify full Pilot artifacts before interpreting clusters**

Run:

```bash
conda run -n SMART python -m tools.dji_adapter.site7_cutin_cluster_report \
  --verify outputs/reports/site7_v2_cutin/condition_clustering_pilot
```

Acceptance conditions:

- `feature_matrix_raw.csv` has exactly 32,704 unique event rows and 20 declared features;
- `assignments.csv` has the same 32,704 event IDs, including every `noise` event;
- `preprocessor.json`, `hdbscan_grid.csv`, `bootstrap_stability.csv`, `baselines.csv`, condition/outcome profiles, `summary.json`, `index.html`, and local PNG assets exist;
- leakage audit reports zero post-`T1`, ID, manual-label, location, or duplicate-derived input features;
- `summary.json` reports either a selected stable configuration or `no_stable_discrete_solution` without fabricating cluster names.

- [ ] **Step 8: Commit Task 4 implementation only**

Do not commit large generated outputs. Run:

```bash
git add tools/dji_adapter/site7_cutin_cluster_report.py \
  tools/dji_adapter/tests/test_site7_cutin_cluster_report.py
git commit -m "Report site7 cut-in condition clusters"
```
