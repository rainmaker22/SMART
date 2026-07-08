# SMART Attention in ADSafety Visualization Design

Date: 2026-07-08

## Goal

Build a clip-level workflow that automatically finds the top 10 candidate ego vehicles whose high-attention neighbors are often occluded, especially known-occluded, then visualizes "who ego attends to" inside the existing ADSafety `web_data_check` app and exports short review videos for the selected candidates.

The first target clip is:

```text
/mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V/
```

## Existing System Context

`SMART` already exposes opt-in agent-to-agent attention tracing through `smart/layers/attention_layer.py` and `smart/modules/agent_decoder.py`. Existing analysis code in `tools/dji_adapter/scenario_lib/attention_influence.py` ranks sources by contribution into an ego agent and computes visibility-derived quantities such as `hidden_attention` and `known_occluded_attention`.

`SMART` also already has DJI/ADSafety adapters that can build SMART-compatible pickles for a chosen clip, center frame, and ego track id. The most relevant entry points are `tools/dji_adapter/make_demo_scenario.py`, `tools/dji_adapter/dji_tracks.py`, and `tools/dji_adapter/build_smart_pkl.py`.

`ADSafety` already has a suitable visualization host in `apps/web_data_check`. It scans ADSafety output directories, loads `STD_TRK.csv`, plays the stabilized video, draws the OpenDRIVE map, supports frame-synchronized track selection, and has client-side geometry for ego visibility in `apps/web_data_check/static/visibility_geometry.js`.

## Architecture

The implementation is split into an offline analysis layer and an ADSafety viewing layer.

```text
ADSafety clip directory
  -> SMART offline attention scanner
  -> result package with top10 ego ranking and per-frame attention timelines
  -> ADSafety web_data_check loads result package
  -> synchronized video/map attention overlay
  -> optional offline MP4 export from the same package
```

This keeps SMART responsible for model inference and attention extraction, while ADSafety remains responsible for visual inspection and video playback. SMART inference is not run inside the FastAPI request path for the first version.

## Offline Analysis Design

The offline scanner will run in the SMART repository and produce an output directory under `outputs/smart_attention_viz/<clip_name>/`.

Inputs:

```text
--clip-dir /mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V
--xodr /mnt/nas/Processing_data/ADSafety_Data/site7/input/mapfiles/007.xodr
--config configs/train/dji_barrier_full.yaml
--ckpt outputs/dji_barrier_full/ckpt/last.ckpt
--out-dir outputs/smart_attention_viz/DJI_20250802094816_0005_V
```

The scanner will:

1. Load `STD_TRK.csv` and `STD_TRK_META.csv`.
2. Apply the existing DJI track filters for static and very short tracks.
3. Sample candidate center frames on the 10 Hz SMART grid, initially every 1 second.
4. For each candidate ego track id present at the sampled current frame, construct a SMART data object using the existing DJI adapter logic.
5. Run SMART with `a2a` attention tracing enabled.
6. Aggregate all incoming `source -> ego` a2a messages into user-facing `ego attends to source` records.
7. Evaluate current occlusion and historical visibility for high-attention sources.
8. Aggregate per-ego scores and select the top 10 candidate ego vehicles.

The first pass uses sparse temporal sampling to keep runtime manageable. If the first pass is too noisy, a second pass can rescan only the best candidate intervals with a denser stride.

## Scoring Design

The ranking unit is one ego `track_id` over the clip. The per-source signal starts from the same contribution-based attention share already used by `attention_influence.py`: source contribution norm divided by total contribution norm into the ego for the same layer and token.

Visibility labels:

```text
visible: current source vehicle is visible from ego by OBB line-of-sight geometry
occluded: current source vehicle is not visible from ego
known_occluded: source is currently occluded and was visible from ego within the previous 5 seconds
```

The main score is:

```text
source_score = attention_share * status_weight

status_weight:
  known_occluded = 2.0
  occluded_only = 1.0
  visible = 0.0

ego_score = sum(source_score across sampled frames and high-attention sources)
```

Tie-break fields:

```text
ego_score descending
known_occluded_attention_sum descending
occluded_attention_sum descending
known_occluded_frame_count descending
valid_frame_count descending
```

The primary memory window is 5 seconds. The scanner will also record 3-second and 8-second known-occluded variants for audit and sensitivity checks.

## Result Package

The offline scanner will emit a self-describing directory:

```text
outputs/smart_attention_viz/DJI_20250802094816_0005_V/
├── manifest.json
├── top10_candidates.json
├── attention_sources.csv
├── ego_<track_id>/
│   ├── summary.json
│   ├── timeline.json
│   ├── frames.jsonl
│   └── preview.mp4
└── index.html
```

`top10_candidates.json` contains one row per selected ego:

```json
{
  "rank": 1,
  "track_id": "123",
  "ego_score": 4.82,
  "known_occluded_attention_sum": 3.10,
  "occluded_attention_sum": 1.72,
  "known_occluded_frame_count": 18,
  "occluded_frame_count": 31,
  "best_frame": 1455,
  "best_interval": [1185, 1725]
}
```

`timeline.json` contains frame-keyed records for one ego:

```json
{
  "ego_track_id": "123",
  "frames": {
    "1455": [
      {
        "source_track_id": "456",
        "attention_share": 0.23,
        "rank": 1,
        "visibility": "known_occluded",
        "blocker_track_ids": ["789"],
        "last_seen_dt_s": 2.4
      }
    ]
  }
}
```

`frames.jsonl` is reserved for larger per-frame payloads if `timeline.json` becomes too large for convenient browser loading. The first version can use `timeline.json` directly for the target clip unless file size becomes a bottleneck.

## ADSafety Integration Design

The ADSafety integration will extend `apps/web_data_check`, not `nds_code/postproc-visu`.

Backend additions:

1. Add an endpoint that loads a SMART attention result package from a local path.
2. Validate that the result package clip name matches the currently loaded ADSafety case.
3. Return `manifest`, `top10_candidates`, and selected ego timeline data as JSON.

Frontend additions:

1. Add a `SMART Attention` control group near the existing `Ego 视角` controls.
2. Add an attention result path input or auto-discovery hook for `outputs/smart_attention_viz/<clip_name>/`.
3. Add a top10 ego selector populated from `top10_candidates.json`.
4. Add toggles for attention overlay and known-occluded emphasis.
5. Add an `Attention` inspector tab for candidate ranking and current-frame source details.

Canvas overlay rules:

```text
ego: existing yellow ego highlight
visible attention source: thin ego-to-source line with alpha scaled by attention
occluded source: dashed muted line
known-occluded source: stronger orange-red line plus source ring
top3 source labels: append compact attention score such as A=0.23
blocker vehicles: subtle outline when they block a highlighted source
```

Although the model trace direction is `source -> ego`, the visualization arrow should point `ego -> source`, because the user-facing meaning is "ego attends to this source".

## Video Export Design

The first implementation priority is interactive page replay. Video export will use the same result package and can be implemented as a separate offline renderer.

The offline renderer will produce one short MP4 per top10 ego. Each video defaults to the candidate's `best_interval`, with an initial target duration of 20 to 30 seconds. The renderer should write `preview.mp4` under each `ego_<track_id>/` directory and include those videos in `index.html`.

The export implementation can use Python with OpenCV or Matplotlib. If the page overlay is accepted first, video export should reuse the same colors, labels, and scoring fields to keep visual semantics consistent.

## Testing And Verification

SMART-side tests:

1. Unit-test score aggregation on synthetic attention and visibility records.
2. Unit-test known-occluded labeling with simple visibility timelines.
3. Smoke-test the scanner on a small frame/ego limit for the target clip.
4. Verify output JSON schema and that top10 records reference valid track ids from `STD_TRK.csv`.

ADSafety-side tests:

1. Add backend contract tests for loading a minimal attention result package.
2. Add frontend helper tests for selecting the correct frame attention rows and applying visual status priority.
3. Reuse existing visibility geometry tests as a guard for occlusion behavior.
4. Manually open `web_data_check` and verify map/video synchronization with one generated result package.

Environment constraints:

```text
SMART Python commands use the SMART conda environment.
ADSafety Python tests use conda run -n nds python ...
Long SMART scans expected to exceed 5 minutes run in tmux.
```

## Risks And Mitigations

Runtime risk: scanning every ego at every frame may be expensive. The first version uses 1-second stride and top-source filtering, then optionally densifies only selected intervals.

Coordinate risk: SMART data, ADSafety STD tracks, and video overlay must agree on frame and coordinate conventions. The design reuses existing DJI adapter conversions and `web_data_check` drawing helpers rather than duplicating coordinate transforms.

Interpretation risk: raw attention weights alone can be misleading. The score uses contribution-normalized attention and separately exposes current occlusion, known-occluded status, blockers, and sensitivity windows.

UI clutter risk: dense traffic can create too many lines. The overlay labels only top3 sources by default and should cap drawn sources per frame.

Cross-repository risk: implementation touches both SMART and ADSafety. The result package is the contract boundary, so each side can be tested independently.

## Implementation Sequence

1. Add a SMART offline scanner that emits `manifest.json`, `top10_candidates.json`, and per-ego `timeline.json` for a small smoke limit.
2. Add SMART tests for scoring and known-occluded labeling.
3. Add ADSafety backend endpoint for loading the result package.
4. Add ADSafety frontend controls, top10 selector, and attention overlay.
5. Run the scanner on the target clip in tmux if runtime exceeds 5 minutes.
6. Verify the page replay manually.
7. Add offline MP4 export and generate top10 short videos.
8. Add or update the SMART HTML report index for the generated artifact.

## Acceptance Criteria

The first complete version is accepted when:

1. The target clip produces a valid `top10_candidates.json`.
2. `web_data_check` can load the attention package and switch among top10 ego candidates.
3. The map/video view shows ego attention sources with distinct visible, occluded, and known-occluded styling.
4. The current-frame inspector lists source ids, attention scores, visibility status, blockers, and last-seen time.
5. At least one exported MP4 preview exists for a selected ego, with the same overlay semantics as the page.
