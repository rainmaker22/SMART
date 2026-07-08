# SMART Attention ADSafety Visualization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline SMART attention scanner for ADSafety clips, load its top10 ego results in `ADSafety/apps/web_data_check`, render ego-attention overlays, and export short MP4 previews.

**Architecture:** SMART performs model inference, attention tracing, known-occluded scoring, and artifact generation under `outputs/smart_attention_viz/DJI_20250802094816_0005_V/` for the first target clip. ADSafety only loads the result package and renders it alongside the existing STD/video/map playback. The JSON package is the contract boundary between repositories.

**Tech Stack:** Python, PyTorch, SMART DJI adapters, FastAPI, browser JavaScript canvas, Node test runner, OpenCV or Matplotlib for MP4 export.

## Global Constraints

SMART edits stay under `/home/stu1/Projects/SMART/`.

ADSafety edits stay under `/home/stu1/Projects/ADSafety/`.

Target clip: `/mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V/`.

Target map: `/mnt/nas/Processing_data/ADSafety_Data/site7/input/mapfiles/007.xodr`.

Primary known-occluded lookback: `5.0` seconds.

SMART long scans expected to exceed 5 minutes must run in tmux.

ADSafety Python tests must run with `conda run -n nds python ...`.

Do not run `git push` or other remote write operations.

---

## File Structure

SMART files:

```text
/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_scan.py
  New offline scanner and pure scoring helpers.

/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_scan.py
  Unit tests for scoring, known-occluded labels, interval selection, and package schema.

/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_render.py
  New offline MP4 renderer that consumes the scanner package.

/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_render.py
  Lightweight tests for render payload selection and color/status mapping.

/home/stu1/Projects/SMART/outputs/smart_attention_viz/DJI_20250802094816_0005_V/
  Generated artifacts, created by smoke/full runs rather than committed.
```

ADSafety files:

```text
/home/stu1/Projects/ADSafety/apps/web_data_check/attention_package.py
  New backend loader and validator for SMART attention packages.

/home/stu1/Projects/ADSafety/apps/web_data_check/app.py
  Add `/api/smart_attention/package` and `/api/smart_attention/ego` routes.

/home/stu1/Projects/ADSafety/apps/web_data_check/tests/test_smart_attention_package.py
  Backend contract tests for package loading and case mismatch handling.

/home/stu1/Projects/ADSafety/apps/web_data_check/static/attention_overlay.js
  New browser helper for selecting per-frame attention rows and deriving draw styles.

/home/stu1/Projects/ADSafety/apps/web_data_check/tests/attention_overlay.test.js
  Node tests for frontend attention helper behavior.

/home/stu1/Projects/ADSafety/apps/web_data_check/static/index.html
  Add SMART Attention controls and inspector tab.

/home/stu1/Projects/ADSafety/apps/web_data_check/static/app.js
  Load attention package, synchronize top10 ego selector, draw overlay, update inspector.

/home/stu1/Projects/ADSafety/apps/web_data_check/static/style.css
  Style controls, badges, and attention inspector rows.
```

---

### Task 1: SMART Pure Scoring And Package Types

**Files:**
- Create: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_scan.py`
- Create: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_scan.py`

**Interfaces:**
- Produces: `score_source_record(record: Mapping[str, Any]) -> float`
- Produces: `aggregate_ego_candidates(records: Iterable[Mapping[str, Any]], *, top_n: int = 10) -> List[Dict[str, Any]]`
- Produces: `choose_best_interval(frame_scores: Mapping[int, float], *, fps: float = 30.0, duration_s: float = 24.0) -> Tuple[int, int, int]`
- Produces: `build_manifest(clip_dir: str, xodr_path: str, config_path: str, ckpt_path: str, stride_frames: int, lookback_s: float) -> Dict[str, Any]`

- [ ] **Step 1: Write failing tests for source scoring and top10 aggregation**

Add this test file:

```python
# /home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_scan.py
from tools.dji_adapter.scenario_lib.attention_clip_scan import (
    aggregate_ego_candidates,
    choose_best_interval,
    score_source_record,
)


def test_score_source_record_prioritizes_known_occluded():
    assert score_source_record({"attention_share": 0.5, "visibility": "known_occluded"}) == 1.0
    assert score_source_record({"attention_share": 0.5, "visibility": "occluded"}) == 0.5
    assert score_source_record({"attention_share": 0.5, "visibility": "visible"}) == 0.0


def test_aggregate_ego_candidates_sorts_with_known_occluded_tiebreak():
    records = [
        {"ego_track_id": "10", "frame": 100, "attention_share": 0.4, "visibility": "occluded"},
        {"ego_track_id": "10", "frame": 130, "attention_share": 0.3, "visibility": "known_occluded"},
        {"ego_track_id": "20", "frame": 100, "attention_share": 0.9, "visibility": "occluded"},
        {"ego_track_id": "30", "frame": 100, "attention_share": 0.1, "visibility": "known_occluded"},
    ]
    rows = aggregate_ego_candidates(records, top_n=2)
    assert [row["track_id"] for row in rows] == ["20", "10"]
    assert rows[0]["rank"] == 1
    assert rows[0]["ego_score"] == 0.9
    assert rows[1]["known_occluded_attention_sum"] == 0.6
    assert rows[1]["known_occluded_frame_count"] == 1


def test_choose_best_interval_centers_on_highest_scoring_region():
    start, best, end = choose_best_interval(
        {0: 0.1, 30: 0.2, 300: 2.0, 330: 2.0, 360: 1.0},
        fps=30.0,
        duration_s=10.0,
    )
    assert best in {300, 330}
    assert start <= best <= end
    assert end - start == 300
```

- [ ] **Step 2: Run tests and verify missing module failure**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py -q
```

Expected: FAIL with `ModuleNotFoundError` or import errors for `attention_clip_scan`.

- [ ] **Step 3: Implement minimal scoring helpers**

Create:

```python
# /home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_scan.py
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple


KNOWN_OCCLUDED_LOOKBACK_S = 5.0
STATUS_WEIGHTS = {
    "known_occluded": 2.0,
    "occluded": 1.0,
    "occluded_only": 1.0,
    "visible": 0.0,
}


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def score_source_record(record: Mapping[str, Any]) -> float:
    attention = _finite_float(record.get("attention_share"), 0.0)
    visibility = str(record.get("visibility", "visible"))
    return attention * STATUS_WEIGHTS.get(visibility, 0.0)


def _frame_value(row: Mapping[str, Any]) -> int:
    return int(row.get("frame", row.get("best_frame", 0)))


def choose_best_interval(
    frame_scores: Mapping[int, float],
    *,
    fps: float = 30.0,
    duration_s: float = 24.0,
) -> Tuple[int, int, int]:
    if not frame_scores:
        return 0, 0, 0
    duration_frames = max(1, int(round(float(fps) * float(duration_s))))
    best_frame = max(frame_scores.items(), key=lambda kv: (float(kv[1]), int(kv[0])))[0]
    start = max(0, int(best_frame) - duration_frames // 2)
    end = start + duration_frames
    return int(start), int(best_frame), int(end)


def aggregate_ego_candidates(
    records: Iterable[Mapping[str, Any]],
    *,
    top_n: int = 10,
) -> List[Dict[str, Any]]:
    by_ego: Dict[str, Dict[str, Any]] = {}
    frame_scores: Dict[str, Dict[int, float]] = defaultdict(dict)
    for record in records:
        ego_id = str(record["ego_track_id"])
        score = score_source_record(record)
        row = by_ego.setdefault(
            ego_id,
            {
                "track_id": ego_id,
                "ego_score": 0.0,
                "known_occluded_attention_sum": 0.0,
                "occluded_attention_sum": 0.0,
                "known_occluded_frame_count": 0,
                "occluded_frame_count": 0,
                "valid_frame_count": 0,
            },
        )
        visibility = str(record.get("visibility", "visible"))
        attention = _finite_float(record.get("attention_share"), 0.0)
        frame = _frame_value(record)
        row["ego_score"] += score
        row["valid_frame_count"] += 1
        frame_scores[ego_id][frame] = frame_scores[ego_id].get(frame, 0.0) + score
        if visibility == "known_occluded":
            row["known_occluded_attention_sum"] += attention * STATUS_WEIGHTS["known_occluded"]
            row["known_occluded_frame_count"] += 1
        if visibility in {"known_occluded", "occluded", "occluded_only"}:
            row["occluded_attention_sum"] += attention
            row["occluded_frame_count"] += 1

    rows = list(by_ego.values())
    for row in rows:
        start, best, end = choose_best_interval(frame_scores[row["track_id"]])
        row["best_frame"] = best
        row["best_interval"] = [start, end]
        for key in ("ego_score", "known_occluded_attention_sum", "occluded_attention_sum"):
            row[key] = round(float(row[key]), 6)

    rows.sort(
        key=lambda row: (
            row["ego_score"],
            row["known_occluded_attention_sum"],
            row["occluded_attention_sum"],
            row["known_occluded_frame_count"],
            row["valid_frame_count"],
        ),
        reverse=True,
    )
    rows = rows[:top_n]
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def build_manifest(
    clip_dir: str,
    xodr_path: str,
    config_path: str,
    ckpt_path: str,
    stride_frames: int,
    lookback_s: float,
) -> Dict[str, Any]:
    clip_name = os.path.basename(os.path.abspath(clip_dir))
    return {
        "schema_version": 1,
        "clip_name": clip_name,
        "clip_dir": clip_dir,
        "xodr_path": xodr_path,
        "config_path": config_path,
        "ckpt_path": ckpt_path,
        "stride_frames": int(stride_frames),
        "lookback_s": float(lookback_s),
        "top10_path": "top10_candidates.json",
    }
```

- [ ] **Step 4: Run tests and verify pass**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

Run:

```bash
cd /home/stu1/Projects/SMART
git add tools/dji_adapter/scenario_lib/attention_clip_scan.py tools/dji_adapter/scenario_lib/test_attention_clip_scan.py
git commit -m "Add SMART attention clip scoring helpers"
```

Expected: commit succeeds and includes only the two Task 1 files.

---

### Task 2: SMART Scanner CLI Smoke Mode

**Files:**
- Modify: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_scan.py`
- Modify: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_scan.py`

**Interfaces:**
- Consumes: `aggregate_ego_candidates(...)` and `build_manifest(...)` from Task 1.
- Produces: `write_package(out_dir: Path, manifest: Mapping[str, Any], source_rows: List[Mapping[str, Any]]) -> Dict[str, Any]`
- Produces: CLI `python -m tools.dji_adapter.scenario_lib.attention_clip_scan --clip-dir ... --xodr ... --out-dir ... --smoke-json ...`

- [ ] **Step 1: Write failing package writer test**

Append to `test_attention_clip_scan.py`:

```python
import json

from tools.dji_adapter.scenario_lib.attention_clip_scan import build_manifest, write_package


def test_write_package_emits_manifest_top10_and_timelines(tmp_path):
    manifest = build_manifest(
        clip_dir="/data/DJI_TEST",
        xodr_path="/data/007.xodr",
        config_path="configs/train/dji_barrier_full.yaml",
        ckpt_path="outputs/dji_barrier_full/ckpt/last.ckpt",
        stride_frames=30,
        lookback_s=5.0,
    )
    source_rows = [
        {
            "ego_track_id": "10",
            "source_track_id": "20",
            "frame": 90,
            "attention_share": 0.4,
            "rank": 1,
            "visibility": "known_occluded",
            "blocker_track_ids": ["30"],
            "last_seen_dt_s": 1.2,
        }
    ]
    result = write_package(tmp_path, manifest, source_rows)
    assert result["top10"][0]["track_id"] == "10"
    assert (tmp_path / "manifest.json").exists()
    assert (tmp_path / "top10_candidates.json").exists()
    assert (tmp_path / "ego_10" / "timeline.json").exists()
    timeline = json.loads((tmp_path / "ego_10" / "timeline.json").read_text())
    assert timeline["frames"]["90"][0]["source_track_id"] == "20"
```

- [ ] **Step 2: Run test and verify missing function failure**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py::test_write_package_emits_manifest_top10_and_timelines -q
```

Expected: FAIL with import error for `write_package`.

- [ ] **Step 3: Implement package writer and smoke CLI**

Append to `attention_clip_scan.py`:

```python
def _json_default(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _write_json(path: Path, payload: Mapping[str, Any] | List[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_default), encoding="utf-8")


def write_package(
    out_dir: Path,
    manifest: Mapping[str, Any],
    source_rows: List[Mapping[str, Any]],
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    top10 = aggregate_ego_candidates(source_rows, top_n=10)
    manifest_payload = dict(manifest)
    manifest_payload["top10_count"] = len(top10)
    manifest_payload["source_row_count"] = len(source_rows)
    _write_json(out_dir / "manifest.json", manifest_payload)
    _write_json(out_dir / "top10_candidates.json", top10)

    rows_by_ego: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for row in source_rows:
        rows_by_ego[str(row["ego_track_id"])].append(row)

    for candidate in top10:
        ego_id = str(candidate["track_id"])
        frames: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for row in rows_by_ego.get(ego_id, []):
            frames[str(_frame_value(row))].append(
                {
                    "source_track_id": str(row.get("source_track_id")),
                    "attention_share": _finite_float(row.get("attention_share"), 0.0),
                    "rank": int(row.get("rank", 0)),
                    "visibility": str(row.get("visibility", "visible")),
                    "blocker_track_ids": [str(x) for x in row.get("blocker_track_ids", [])],
                    "last_seen_dt_s": row.get("last_seen_dt_s"),
                }
            )
        timeline = {"ego_track_id": ego_id, "frames": dict(sorted(frames.items(), key=lambda kv: int(kv[0])))}
        ego_dir = out_dir / f"ego_{ego_id}"
        _write_json(ego_dir / "summary.json", candidate)
        _write_json(ego_dir / "timeline.json", timeline)

    return {"manifest": manifest_payload, "top10": top10}


def _load_smoke_rows(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict):
        return list(payload.get("rows", []))
    return list(payload)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip-dir", required=True)
    parser.add_argument("--xodr", required=True)
    parser.add_argument("--config", default="configs/train/dji_barrier_full.yaml")
    parser.add_argument("--ckpt", default="outputs/dji_barrier_full/ckpt/last.ckpt")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stride-frames", type=int, default=30)
    parser.add_argument("--lookback-s", type=float, default=KNOWN_OCCLUDED_LOOKBACK_S)
    parser.add_argument("--smoke-json", default="", help="Use precomputed rows instead of running SMART.")
    args = parser.parse_args(argv)

    manifest = build_manifest(
        args.clip_dir,
        args.xodr,
        args.config,
        args.ckpt,
        args.stride_frames,
        args.lookback_s,
    )
    if args.smoke_json:
        rows = _load_smoke_rows(args.smoke_json)
    else:
        raise SystemExit("Full SMART scanning is implemented in Task 3. Use --smoke-json in Task 2.")
    result = write_package(Path(args.out_dir), manifest, rows)
    print(json.dumps({"out_dir": args.out_dir, "top10_count": len(result["top10"])}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run package writer tests**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py -q
```

Expected: PASS.

- [ ] **Step 5: Run smoke CLI with synthetic rows**

Run:

```bash
cd /home/stu1/Projects/SMART
python - <<'PY'
import json
from pathlib import Path
p = Path("/tmp/smart_attention_smoke_rows.json")
p.write_text(json.dumps([
  {"ego_track_id": "10", "source_track_id": "20", "frame": 90, "attention_share": 0.4, "rank": 1, "visibility": "known_occluded", "blocker_track_ids": ["30"], "last_seen_dt_s": 1.2}
]), encoding="utf-8")
print(p)
PY
python -m tools.dji_adapter.scenario_lib.attention_clip_scan \
  --clip-dir /mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V \
  --xodr /mnt/nas/Processing_data/ADSafety_Data/site7/input/mapfiles/007.xodr \
  --out-dir /tmp/smart_attention_smoke_pkg \
  --smoke-json /tmp/smart_attention_smoke_rows.json
test -f /tmp/smart_attention_smoke_pkg/top10_candidates.json
```

Expected: CLI prints `{"out_dir": "/tmp/smart_attention_smoke_pkg", "top10_count": 1}` and `test -f` exits 0.

- [ ] **Step 6: Commit Task 2**

Run:

```bash
cd /home/stu1/Projects/SMART
git add tools/dji_adapter/scenario_lib/attention_clip_scan.py tools/dji_adapter/scenario_lib/test_attention_clip_scan.py
git commit -m "Add SMART attention package writer"
```

Expected: commit includes only Task 2 changes.

---

### Task 3: SMART Full Clip Scanner

**Files:**
- Modify: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_scan.py`
- Modify: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_scan.py`

**Interfaces:**
- Consumes: `write_package(...)` from Task 2.
- Produces: `scan_clip(args: argparse.Namespace) -> List[Dict[str, Any]]`
- Produces: CLI flags `--max-frames`, `--max-egos-per-frame`, `--top-sources-per-frame`, and full scanner path without `--smoke-json`.

- [ ] **Step 1: Add non-GPU candidate frame tests**

Append to `test_attention_clip_scan.py`:

```python
from tools.dji_adapter.scenario_lib.attention_clip_scan import iter_center_frames


def test_iter_center_frames_respects_history_future_and_stride():
    frames = list(iter_center_frames(first_frame=0, last_frame=300, stride_frames=30))
    assert frames[0] == 30
    assert all(frame % 3 == 0 for frame in frames)
    assert frames[-1] <= 60
```

- [ ] **Step 2: Run candidate frame test and verify failure**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py::test_iter_center_frames_respects_history_future_and_stride -q
```

Expected: FAIL with import error for `iter_center_frames`.

- [ ] **Step 3: Implement frame iterator and scanner scaffold**

Add imports and functions to `attention_clip_scan.py`:

```python
import pickle
import tempfile

import numpy as np
import pandas as pd
import torch

from smart.datasets.scalable_dataset import MultiDataset
from smart.model import SMART
from smart.transforms import WaymoTargetBuilder
from smart.utils.config import load_config_act
from smart.utils.log import Logging
from tools.dji_adapter.build_smart_pkl import assemble_pickle, build_map_data
from tools.dji_adapter.dji_tracks import (
    DOWNSAMPLE,
    NUM_FUTURE_STEPS,
    NUM_HISTORICAL_STEPS,
    NUM_STEPS,
    _build_agent_dict,
    downsample_30hz_to_10hz,
    filter_tracks,
    load_scenario_folder,
)
from tools.dji_adapter.scenario_lib.attention_influence import (
    _adapt_map_embeddings_from_ckpt,
    _rank_sources_for_event,
    _select_device,
    EventSpec,
)
from tools.dji_adapter.xodr_parser import parse_xodr
```

Add:

```python
def iter_center_frames(first_frame: int, last_frame: int, stride_frames: int = 30) -> Iterable[int]:
    min_center = int(first_frame) + (NUM_HISTORICAL_STEPS - 1) * DOWNSAMPLE
    max_center = int(last_frame) - NUM_FUTURE_STEPS * DOWNSAMPLE
    if max_center < min_center:
        return []
    first = min_center + ((DOWNSAMPLE - min_center % DOWNSAMPLE) % DOWNSAMPLE)
    return range(first, max_center + 1, max(DOWNSAMPLE, int(stride_frames)))


def _prepare_model(config_path: str, ckpt_path: str, device: torch.device):
    cfg = load_config_act(config_path)
    model = SMART(cfg.Model)
    _adapt_map_embeddings_from_ckpt(model, ckpt_path)
    if ckpt_path:
        model.load_params_from_file(filename=ckpt_path, logger=Logging().log(level="DEBUG"))
    model = model.to(device).eval()
    model.encoder.agent_encoder.set_attention_tracing(True, kinds=("a2a",))
    return model, cfg


def _prepare_single_data(model, cfg, raw_data: Dict[str, Any], device: torch.device):
    tmp_dir = Path(tempfile.mkdtemp(prefix="smart_attention_one_"))
    pkl_path = tmp_dir / f"{raw_data['scenario_id']}.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(raw_data, f)
    ds = MultiDataset(
        root=None,
        split="val",
        raw_dir=[str(tmp_dir)],
        processed_dir=None,
        transform=WaymoTargetBuilder(cfg.Model.num_historical_steps, cfg.Model.decoder.num_future_steps),
    )
    data = ds.get(0).to(device)
    data = model.match_token_map(data)
    data = model.sample_pt_pred(data)
    return data
```

- [ ] **Step 4: Run tests**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py -q
```

Expected: PASS.

- [ ] **Step 5: Implement full scanner loop**

Add:

```python
def _candidate_ego_ids(sub_10hz: pd.DataFrame, *, max_egos: int) -> List[int]:
    cur = sub_10hz[sub_10hz["step"] == NUM_HISTORICAL_STEPS - 1]
    if cur.empty:
        return []
    ids = sorted(int(v) for v in cur["id"].unique().tolist())
    if max_egos > 0:
        ids = ids[:max_egos]
    return ids


def _convert_rank_row(center_frame: int, row: Mapping[str, Any]) -> Dict[str, Any]:
    visibility = "visible"
    if _finite_float(row.get("known_occluded_ratio"), 0.0) > 0:
        visibility = "known_occluded"
    elif _finite_float(row.get("occlusion_deficit"), 0.0) > 0:
        visibility = "occluded"
    blockers = []
    return {
        "ego_track_id": str(row.get("ego_id", row.get("ego_idx"))),
        "source_track_id": str(row.get("source_id", row.get("source_idx"))),
        "frame": int(center_frame),
        "attention_share": _finite_float(row.get("event_score"), 0.0),
        "rank": int(row.get("rank_in_event", 0)),
        "visibility": visibility,
        "blocker_track_ids": blockers,
        "last_seen_dt_s": row.get("last_seen_dt_min_s"),
        "source_idx": int(row.get("source_idx", -1)),
        "ego_idx": int(row.get("ego_idx", -1)),
    }


def scan_clip(args: argparse.Namespace) -> List[Dict[str, Any]]:
    device = _select_device(getattr(args, "device", "auto"))
    model, cfg = _prepare_model(args.config, args.ckpt, device)
    pmap = parse_xodr(args.xodr)
    map_data = build_map_data(pmap)
    df, meta = load_scenario_folder(args.clip_dir)
    df, meta, _stats = filter_tracks(df, meta)
    first_frame = int(df["frame"].min())
    last_frame = int(df["frame"].max())
    df10 = downsample_30hz_to_10hz(df)
    rows: List[Dict[str, Any]] = []
    frames = list(iter_center_frames(first_frame, last_frame, args.stride_frames))
    if args.max_frames > 0:
        frames = frames[: args.max_frames]
    for center_frame in frames:
        center_step = center_frame // DOWNSAMPLE
        s0 = center_step - (NUM_HISTORICAL_STEPS - 1)
        sub = df10[(df10["step"] >= s0) & (df10["step"] < s0 + NUM_STEPS)].copy()
        if sub.empty:
            continue
        sub["step"] = sub["step"] - s0
        for av_id in _candidate_ego_ids(sub, max_egos=args.max_egos_per_frame):
            agent_dict = _build_agent_dict(sub, meta, av_id)
            if agent_dict is None:
                continue
            scenario_id = f"{Path(args.clip_dir).name}_attention_f{center_frame}_av{av_id}"
            raw_data = assemble_pickle(scenario_id, agent_dict, map_data)
            data = _prepare_single_data(model, cfg, raw_data, device)
            model.encoder.agent_encoder.set_attention_tracing(True, kinds=("a2a",))
            with torch.no_grad():
                model(data)
            traces = model.encoder.agent_encoder.get_attention_traces("a2a")
            ev = EventSpec(
                event_id=scenario_id,
                behavior_type="clip_scan",
                pkl_name=f"{scenario_id}.pkl",
                ego_idx=int(data["agent"]["av_index"]),
                token_start=0,
                token_end=int(data["agent"]["token_pos"].shape[1]) - 1,
                anchor_token=0,
            )
            ranked = _rank_sources_for_event(data, traces, ev, top_k=args.top_sources_per_frame)
            ranked = ranked[: args.top_sources_per_frame]
            rows.extend(_convert_rank_row(center_frame, row) for row in ranked)
    return rows
```

Update `main()`:

```python
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-egos-per-frame", type=int, default=0)
    parser.add_argument("--top-sources-per-frame", type=int, default=5)
```

Replace the non-smoke branch:

```python
    if args.smoke_json:
        rows = _load_smoke_rows(args.smoke_json)
    else:
        rows = scan_clip(args)
```

- [ ] **Step 6: Run a very small SMART smoke scan**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m tools.dji_adapter.scenario_lib.attention_clip_scan \
  --clip-dir /mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V \
  --xodr /mnt/nas/Processing_data/ADSafety_Data/site7/input/mapfiles/007.xodr \
  --config configs/train/dji_barrier_full.yaml \
  --ckpt outputs/dji_barrier_full/ckpt/last.ckpt \
  --out-dir /tmp/smart_attention_scan_smoke \
  --max-frames 1 \
  --max-egos-per-frame 1 \
  --top-sources-per-frame 3 \
  --device auto
```

Expected: command exits 0 and writes `/tmp/smart_attention_scan_smoke/manifest.json`.

- [ ] **Step 7: Commit Task 3**

Run:

```bash
cd /home/stu1/Projects/SMART
git add tools/dji_adapter/scenario_lib/attention_clip_scan.py tools/dji_adapter/scenario_lib/test_attention_clip_scan.py
git commit -m "Add SMART attention clip scanner"
```

Expected: commit succeeds.

---

### Task 4: ADSafety Backend Package Loader

**Files:**
- Create: `/home/stu1/Projects/ADSafety/apps/web_data_check/attention_package.py`
- Create: `/home/stu1/Projects/ADSafety/apps/web_data_check/tests/test_smart_attention_package.py`
- Modify: `/home/stu1/Projects/ADSafety/apps/web_data_check/app.py`

**Interfaces:**
- Produces: `load_attention_package(package_path: str, case_name: str | None = None) -> dict`
- Produces: `load_attention_ego(package_path: str, ego_track_id: str) -> dict`
- Produces: `GET /api/smart_attention/package?path=...&case_name=...`
- Produces: `GET /api/smart_attention/ego?path=...&ego_track_id=...`

- [ ] **Step 1: Write backend contract tests**

Create:

```python
# /home/stu1/Projects/ADSafety/apps/web_data_check/tests/test_smart_attention_package.py
import json
import tempfile
import unittest
from pathlib import Path

from apps.web_data_check.attention_package import load_attention_ego, load_attention_package


class SmartAttentionPackageTests(unittest.TestCase):
    def test_load_attention_package_validates_case_name_and_top10(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({"clip_name": "clip_a"}), encoding="utf-8")
            (root / "top10_candidates.json").write_text(json.dumps([{"track_id": "7", "rank": 1}]), encoding="utf-8")
            ego_dir = root / "ego_7"
            ego_dir.mkdir()
            (ego_dir / "timeline.json").write_text(json.dumps({"ego_track_id": "7", "frames": {}}), encoding="utf-8")
            payload = load_attention_package(str(root), case_name="clip_a")
            self.assertEqual(payload["manifest"]["clip_name"], "clip_a")
            self.assertEqual(payload["top10"][0]["track_id"], "7")

    def test_load_attention_package_rejects_case_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text(json.dumps({"clip_name": "clip_a"}), encoding="utf-8")
            (root / "top10_candidates.json").write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_attention_package(str(root), case_name="clip_b")

    def test_load_attention_ego_returns_timeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ego_dir = root / "ego_7"
            ego_dir.mkdir()
            (ego_dir / "timeline.json").write_text(json.dumps({"ego_track_id": "7", "frames": {"10": []}}), encoding="utf-8")
            payload = load_attention_ego(str(root), "7")
            self.assertEqual(payload["ego_track_id"], "7")
            self.assertIn("10", payload["frames"])


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run tests and verify missing module failure**

Run:

```bash
cd /home/stu1/Projects/ADSafety
conda run -n nds python -m unittest apps.web_data_check.tests.test_smart_attention_package -v
```

Expected: FAIL with `ModuleNotFoundError` for `attention_package`.

- [ ] **Step 3: Implement package loader**

Create:

```python
# /home/stu1/Projects/ADSafety/apps/web_data_check/attention_package.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"missing SMART attention file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _normalize_case_name(value: Optional[str]) -> str:
    return Path(str(value or "")).name


def load_attention_package(package_path: str, case_name: Optional[str] = None) -> Dict[str, Any]:
    root = Path(package_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"SMART attention package directory not found: {package_path}")
    manifest = _read_json(root / "manifest.json")
    top10 = _read_json(root / "top10_candidates.json")
    expected = _normalize_case_name(case_name)
    actual = _normalize_case_name(manifest.get("clip_name"))
    if expected and actual and expected != actual:
        raise ValueError(f"SMART attention package clip mismatch: expected {expected}, got {actual}")
    return {
        "package_path": str(root),
        "manifest": manifest,
        "top10": top10,
    }


def load_attention_ego(package_path: str, ego_track_id: str) -> Dict[str, Any]:
    root = Path(package_path).expanduser().resolve()
    ego_id = str(ego_track_id)
    timeline = _read_json(root / f"ego_{ego_id}" / "timeline.json")
    if str(timeline.get("ego_track_id")) != ego_id:
        raise ValueError(f"timeline ego mismatch: expected {ego_id}, got {timeline.get('ego_track_id')}")
    return timeline
```

- [ ] **Step 4: Add FastAPI routes**

Modify `app.py` imports:

```python
from apps.web_data_check.attention_package import (
    load_attention_ego,
    load_attention_package,
)
```

Add routes after `/api/case_stream`:

```python
@app.get("/api/smart_attention/package")
async def api_smart_attention_package(
    path: str = Query(..., description="SMART attention package directory"),
    case_name: str = Query("", description="Expected ADSafety case name"),
):
    try:
        return JSONResponse(
            content=sanitize_for_json(load_attention_package(path, case_name or None))
        )
    except Exception as exc:
        log.exception("load SMART attention package failed: %s", path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/smart_attention/ego")
async def api_smart_attention_ego(
    path: str = Query(..., description="SMART attention package directory"),
    ego_track_id: str = Query(..., description="Ego track id"),
):
    try:
        return JSONResponse(content=sanitize_for_json(load_attention_ego(path, ego_track_id)))
    except Exception as exc:
        log.exception("load SMART attention ego failed: %s #%s", path, ego_track_id)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
```

- [ ] **Step 5: Run backend tests**

Run:

```bash
cd /home/stu1/Projects/ADSafety
conda run -n nds python -m unittest apps.web_data_check.tests.test_smart_attention_package apps.web_data_check.tests.test_web_data_check_contracts -v
```

Expected: PASS.

- [ ] **Step 6: Commit Task 4**

Run:

```bash
cd /home/stu1/Projects/ADSafety
git add apps/web_data_check/attention_package.py apps/web_data_check/app.py apps/web_data_check/tests/test_smart_attention_package.py
git commit -m "Add SMART attention package API"
```

Expected: commit succeeds and includes only Task 4 files.

---

### Task 5: ADSafety Frontend Attention Helper

**Files:**
- Create: `/home/stu1/Projects/ADSafety/apps/web_data_check/static/attention_overlay.js`
- Create: `/home/stu1/Projects/ADSafety/apps/web_data_check/tests/attention_overlay.test.js`
- Modify: `/home/stu1/Projects/ADSafety/apps/web_data_check/static/index.html`

**Interfaces:**
- Produces browser global: `window.AttentionOverlay`
- Produces Node exports: `sourcesForFrame(timeline, frame)`, `styleForSource(source, options)`, `candidateLabel(candidate)`

- [ ] **Step 1: Write Node tests**

Create:

```javascript
// /home/stu1/Projects/ADSafety/apps/web_data_check/tests/attention_overlay.test.js
const test = require("node:test");
const assert = require("node:assert/strict");
const overlay = require("../static/attention_overlay.js");

test("sourcesForFrame returns sorted rows for the current frame", () => {
    const timeline = {
        frames: {
            "30": [
                { source_track_id: "2", attention_share: 0.1, visibility: "visible" },
                { source_track_id: "3", attention_share: 0.9, visibility: "known_occluded" },
            ],
        },
    };
    const rows = overlay.sourcesForFrame(timeline, 30);
    assert.deepEqual(rows.map(row => row.source_track_id), ["3", "2"]);
});

test("styleForSource prioritizes known occluded", () => {
    const style = overlay.styleForSource({ visibility: "known_occluded", attention_share: 0.5 });
    assert.equal(style.status, "known_occluded");
    assert.equal(style.dashed, false);
    assert.ok(style.lineWidth > 2);
});

test("candidateLabel formats ranking compactly", () => {
    assert.equal(
        overlay.candidateLabel({ rank: 2, track_id: "17", ego_score: 1.23456 }),
        "#2 ego 17 | score 1.235",
    );
});
```

- [ ] **Step 2: Run tests and verify missing module failure**

Run:

```bash
cd /home/stu1/Projects/ADSafety
node --test apps/web_data_check/tests/attention_overlay.test.js
```

Expected: FAIL because `attention_overlay.js` does not exist.

- [ ] **Step 3: Implement frontend helper**

Create:

```javascript
// /home/stu1/Projects/ADSafety/apps/web_data_check/static/attention_overlay.js
(function (root, factory) {
    if (typeof module === "object" && module.exports) {
        module.exports = factory();
    } else {
        root.AttentionOverlay = factory();
    }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
    function asNumber(value, fallback = 0) {
        const n = Number(value);
        return Number.isFinite(n) ? n : fallback;
    }

    function sourcesForFrame(timeline, frame) {
        const rows = timeline?.frames?.[String(Math.round(Number(frame)))] || [];
        return [...rows].sort((a, b) => asNumber(b.attention_share) - asNumber(a.attention_share));
    }

    function styleForSource(source, options = {}) {
        const status = String(source?.visibility || "visible");
        const attention = Math.max(0, Math.min(1, asNumber(source?.attention_share)));
        const alpha = Math.max(0.24, Math.min(0.96, 0.28 + attention * 1.8));
        if (status === "known_occluded") {
            return { status, color: "#ff7a45", alpha, lineWidth: 3.4, dashed: false, ring: true };
        }
        if (status === "occluded" || status === "occluded_only") {
            return { status: "occluded", color: "#d66f66", alpha, lineWidth: 2.2, dashed: true, ring: false };
        }
        return { status: "visible", color: options.visibleColor || "#6ee7b7", alpha, lineWidth: 1.5, dashed: false, ring: false };
    }

    function candidateLabel(candidate) {
        const rank = candidate?.rank ?? "--";
        const trackId = candidate?.track_id ?? "--";
        const score = asNumber(candidate?.ego_score).toFixed(3);
        return `#${rank} ego ${trackId} | score ${score}`;
    }

    return { candidateLabel, sourcesForFrame, styleForSource };
});
```

- [ ] **Step 4: Include helper script in page**

Modify `static/index.html` before `app.js` script:

```html
    <script src="/static/attention_overlay.js"></script>
```

- [ ] **Step 5: Run frontend helper tests**

Run:

```bash
cd /home/stu1/Projects/ADSafety
node --test apps/web_data_check/tests/attention_overlay.test.js apps/web_data_check/tests/visibility_geometry.test.js
```

Expected: PASS.

- [ ] **Step 6: Commit Task 5**

Run:

```bash
cd /home/stu1/Projects/ADSafety
git add apps/web_data_check/static/attention_overlay.js apps/web_data_check/static/index.html apps/web_data_check/tests/attention_overlay.test.js
git commit -m "Add SMART attention overlay helper"
```

Expected: commit succeeds.

---

### Task 6: ADSafety UI Controls, Overlay Rendering, And Inspector

**Files:**
- Modify: `/home/stu1/Projects/ADSafety/apps/web_data_check/static/index.html`
- Modify: `/home/stu1/Projects/ADSafety/apps/web_data_check/static/app.js`
- Modify: `/home/stu1/Projects/ADSafety/apps/web_data_check/static/style.css`
- Modify: `/home/stu1/Projects/ADSafety/apps/web_data_check/tests/attention_overlay.test.js`

**Interfaces:**
- Consumes: backend routes from Task 4.
- Consumes: `window.AttentionOverlay` from Task 5.
- Produces: page state variables `smartAttentionPackage`, `smartAttentionTimeline`, `selectedAttentionEgoId`.
- Produces: UI controls `smartAttentionPathInput`, `smartAttentionLoadBtn`, `smartAttentionEgoSelector`, `showSmartAttention`, `showKnownOccludedOnly`, `smartAttentionStat`.

- [ ] **Step 1: Add HTML controls and inspector pane**

Modify `static/index.html` controls row by adding after `layer-group-ego`:

```html
                <div class="layer-group layer-group-attention">
                    <span class="layer-group-label">SMART Attention</span>
                    <input type="text" id="smartAttentionPathInput" class="attention-path-input" aria-label="SMART attention package path">
                    <button id="smartAttentionLoadBtn" class="btn btn-small" type="button">载入</button>
                    <select id="smartAttentionEgoSelector" class="compact-select" title="选择 top10 ego"></select>
                    <label class="toggle"><input type="checkbox" id="showSmartAttention" checked><span>关注</span></label>
                    <label class="toggle"><input type="checkbox" id="showKnownOccludedOnly"><span>known</span></label>
                    <span class="badge badge-dim" id="smartAttentionStat">--</span>
                </div>
```

Modify inspector tabs:

```html
            <button class="inspector-tab" data-inspector-tab="attention" role="tab" type="button">Attention</button>
```

Add inspector card after overview card:

```html
        <section class="inspector-card attention-card" data-inspector-pane="attention">
            <div class="section-head">
                <h3>SMART Attention</h3>
                <div class="section-actions">
                    <span class="badge badge-dim" id="attentionInspectorBadge">No Data</span>
                    <button class="inspector-toggle" type="button" aria-label="收起 SMART Attention" aria-expanded="true">⌃</button>
                </div>
            </div>
            <div class="attention-ranking" id="attentionRanking"></div>
            <div class="attention-frame-list" id="attentionFrameList"></div>
        </section>
```

- [ ] **Step 2: Add app.js state and DOM bindings**

Add near existing DOM bindings:

```javascript
const smartAttentionPathInput = $("smartAttentionPathInput");
const smartAttentionLoadBtn = $("smartAttentionLoadBtn");
const smartAttentionEgoSelector = $("smartAttentionEgoSelector");
const showSmartAttention = $("showSmartAttention");
const showKnownOccludedOnly = $("showKnownOccludedOnly");
const smartAttentionStat = $("smartAttentionStat");
const attentionInspectorBadge = $("attentionInspectorBadge");
const attentionRanking = $("attentionRanking");
const attentionFrameList = $("attentionFrameList");
```

Add near state variables:

```javascript
let smartAttentionPackage = null;
let smartAttentionTimeline = null;
let selectedAttentionEgoId = null;
```

- [ ] **Step 3: Add load and selection functions**

Add after `loadCase`:

```javascript
function inferAttentionPackagePath() {
    const clip = caseData?.name || currentCaseTitle?.textContent || "";
    if (!clip) return "";
    return `/home/stu1/Projects/SMART/outputs/smart_attention_viz/${clip}`;
}

function resetSmartAttentionState() {
    smartAttentionPackage = null;
    smartAttentionTimeline = null;
    selectedAttentionEgoId = null;
    if (smartAttentionEgoSelector) smartAttentionEgoSelector.innerHTML = "";
    if (smartAttentionStat) {
        smartAttentionStat.textContent = "--";
        smartAttentionStat.className = "badge badge-dim";
    }
    renderAttentionInspector(currentFrame());
}

async function loadSmartAttentionPackage() {
    if (!caseData) return;
    const path = (smartAttentionPathInput?.value || inferAttentionPackagePath()).trim();
    if (!path) return;
    const caseName = caseData.name || "";
    const resp = await fetch(`/api/smart_attention/package?path=${encodeURIComponent(path)}&case_name=${encodeURIComponent(caseName)}`);
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.statusText);
    smartAttentionPackage = await resp.json();
    smartAttentionPathInput.value = smartAttentionPackage.package_path || path;
    populateSmartAttentionEgos();
    const first = smartAttentionPackage.top10?.[0]?.track_id;
    if (first !== undefined && first !== null) {
        await setSelectedAttentionEgo(String(first));
    }
}

function populateSmartAttentionEgos() {
    if (!smartAttentionEgoSelector) return;
    smartAttentionEgoSelector.innerHTML = "";
    const candidates = smartAttentionPackage?.top10 || [];
    candidates.forEach(candidate => {
        const option = document.createElement("option");
        option.value = String(candidate.track_id);
        option.textContent = window.AttentionOverlay.candidateLabel(candidate);
        smartAttentionEgoSelector.appendChild(option);
    });
    smartAttentionEgoSelector.disabled = candidates.length === 0;
}

async function setSelectedAttentionEgo(egoId) {
    if (!smartAttentionPackage?.package_path || !egoId) return;
    selectedAttentionEgoId = String(egoId);
    if (smartAttentionEgoSelector) smartAttentionEgoSelector.value = selectedAttentionEgoId;
    setSelectedEgo(selectedAttentionEgoId, { syncSelectedTrack: true });
    const resp = await fetch(`/api/smart_attention/ego?path=${encodeURIComponent(smartAttentionPackage.package_path)}&ego_track_id=${encodeURIComponent(selectedAttentionEgoId)}`);
    if (!resp.ok) throw new Error((await resp.json()).detail || resp.statusText);
    smartAttentionTimeline = await resp.json();
    renderAttentionInspector(currentFrame());
    requestMapRedraw();
}
```

Call `resetSmartAttentionState()` inside `resetCaseState()`. After `caseData = data;` in `loadCase`, set:

```javascript
if (smartAttentionPathInput) smartAttentionPathInput.value = inferAttentionPackagePath();
```

- [ ] **Step 4: Add overlay drawing functions**

Add before `renderMap(frame)`:

```javascript
function getCurrentAttentionSources(frame) {
    if (!showSmartAttention?.checked || !smartAttentionTimeline || !window.AttentionOverlay) return [];
    const rows = window.AttentionOverlay.sourcesForFrame(smartAttentionTimeline, frame);
    if (showKnownOccludedOnly?.checked) {
        return rows.filter(row => row.visibility === "known_occluded");
    }
    return rows.slice(0, 8);
}

function drawSmartAttentionOverlay(frame) {
    if (!selectedAttentionEgoId || !smartAttentionTimeline || !window.AttentionOverlay) return;
    const ego = getTrackAtFrame(selectedAttentionEgoId, frame);
    if (!ego) return;
    const egoPoint = getStdTrackPoint(ego.track, ego.idx);
    if (!egoPoint) return;
    const egoCanvas = alignedWorldToCanvas(egoPoint.x, egoPoint.y, "track");
    const rows = getCurrentAttentionSources(frame);
    rows.forEach((source, index) => {
        const sourceId = String(source.source_track_id);
        const current = getTrackAtFrame(sourceId, frame);
        if (!current) return;
        const sourcePoint = getStdTrackPoint(current.track, current.idx);
        if (!sourcePoint) return;
        const sourceCanvas = alignedWorldToCanvas(sourcePoint.x, sourcePoint.y, "track");
        const style = window.AttentionOverlay.styleForSource(source);
        mapCtx.save();
        mapCtx.globalAlpha = style.alpha;
        mapCtx.strokeStyle = style.color;
        mapCtx.lineWidth = style.lineWidth;
        mapCtx.setLineDash(style.dashed ? [8, 5] : []);
        mapCtx.beginPath();
        mapCtx.moveTo(egoCanvas.x, egoCanvas.y);
        mapCtx.lineTo(sourceCanvas.x, sourceCanvas.y);
        mapCtx.stroke();
        mapCtx.setLineDash([]);
        mapCtx.fillStyle = style.color;
        mapCtx.beginPath();
        mapCtx.arc(sourceCanvas.x, sourceCanvas.y, style.ring ? 9 : 5, 0, Math.PI * 2);
        mapCtx.stroke();
        mapCtx.restore();
        if (index < 3) {
            drawMapLabel(sourceCanvas.x, sourceCanvas.y - 18, `#${sourceId} A=${fmt(source.attention_share, 2)}`, style.color, true);
        }
    });
}
```

Call `drawSmartAttentionOverlay(frame);` in `renderMap(frame)` after `drawStdBox(...)` and before selected marker.

- [ ] **Step 5: Add inspector rendering and events**

Add:

```javascript
function renderAttentionInspector(frame) {
    if (!attentionRanking || !attentionFrameList) return;
    const candidates = smartAttentionPackage?.top10 || [];
    attentionRanking.innerHTML = "";
    candidates.forEach(candidate => {
        const row = document.createElement("button");
        row.type = "button";
        row.className = "attention-rank-row";
        if (String(candidate.track_id) === String(selectedAttentionEgoId)) row.classList.add("is-active");
        row.textContent = window.AttentionOverlay
            ? window.AttentionOverlay.candidateLabel(candidate)
            : `ego ${candidate.track_id}`;
        row.addEventListener("click", () => setSelectedAttentionEgo(String(candidate.track_id)).catch(console.error));
        attentionRanking.appendChild(row);
    });

    const rows = getCurrentAttentionSources(frame);
    attentionFrameList.innerHTML = "";
    if (attentionInspectorBadge) {
        attentionInspectorBadge.textContent = rows.length ? `${rows.length} sources` : "No Sources";
        attentionInspectorBadge.className = rows.length ? "badge badge-green" : "badge badge-dim";
    }
    if (smartAttentionStat) {
        const known = rows.filter(row => row.visibility === "known_occluded").length;
        smartAttentionStat.textContent = smartAttentionTimeline ? `${rows.length} src / known ${known}` : "--";
        smartAttentionStat.className = smartAttentionTimeline ? "badge badge-green" : "badge badge-dim";
    }
    rows.forEach(source => {
        const div = document.createElement("div");
        div.className = `attention-source-row status-${source.visibility || "visible"}`;
        const blockers = (source.blocker_track_ids || []).join(",") || "--";
        div.innerHTML = `
            <span>#${source.source_track_id}</span>
            <span>A=${fmt(source.attention_share, 3)}</span>
            <span>${source.visibility || "visible"}</span>
            <span>blk ${blockers}</span>
        `;
        attentionFrameList.appendChild(div);
    });
}
```

Call `renderAttentionInspector(frame);` in `updateForFrame(frame)`.

Add event listeners:

```javascript
smartAttentionLoadBtn?.addEventListener("click", () => {
    loadSmartAttentionPackage().catch(err => {
        scanStatus.textContent = `SMART Attention 加载失败: ${err.message}`;
        scanStatus.className = "scan-status";
    });
});

smartAttentionEgoSelector?.addEventListener("change", () => {
    setSelectedAttentionEgo(smartAttentionEgoSelector.value).catch(console.error);
});

showSmartAttention?.addEventListener("change", () => {
    requestMapRedraw();
    renderAttentionInspector(currentFrame());
});

showKnownOccludedOnly?.addEventListener("change", () => {
    requestMapRedraw();
    renderAttentionInspector(currentFrame());
});
```

- [ ] **Step 6: Add CSS**

Append to `style.css`:

```css
.layer-group-attention {
    min-width: 360px;
}

.attention-path-input {
    width: 210px;
    min-width: 160px;
}

.attention-ranking,
.attention-frame-list {
    display: grid;
    gap: 6px;
}

.attention-rank-row {
    width: 100%;
    border: 1px solid var(--line);
    background: rgba(255, 255, 255, 0.04);
    color: var(--text);
    text-align: left;
    padding: 7px 8px;
    border-radius: var(--radius-sm);
    cursor: pointer;
}

.attention-rank-row.is-active {
    border-color: rgba(255, 122, 69, 0.55);
    background: rgba(255, 122, 69, 0.12);
}

.attention-source-row {
    display: grid;
    grid-template-columns: 64px 82px 1fr 80px;
    gap: 8px;
    align-items: center;
    padding: 6px 8px;
    border: 1px solid var(--line);
    border-radius: var(--radius-sm);
    color: var(--text-muted);
    font-family: var(--mono);
    font-size: 11px;
}

.attention-source-row.status-known_occluded {
    color: #ffd6c2;
    border-color: rgba(255, 122, 69, 0.36);
    background: rgba(255, 122, 69, 0.10);
}

.attention-source-row.status-occluded {
    color: #f4c1bd;
    border-color: rgba(214, 111, 102, 0.28);
    background: rgba(214, 111, 102, 0.08);
}
```

- [ ] **Step 7: Run frontend tests**

Run:

```bash
cd /home/stu1/Projects/ADSafety
node --test apps/web_data_check/tests/attention_overlay.test.js apps/web_data_check/tests/visibility_geometry.test.js
```

Expected: PASS.

- [ ] **Step 8: Start ADSafety server for manual check**

Run:

```bash
cd /home/stu1/Projects/ADSafety
conda run -n nds python -m uvicorn apps.web_data_check.app:app --host 127.0.0.1 --port 8011
```

Expected: server starts at `http://127.0.0.1:8011`. Load the target clip root and verify controls render.

- [ ] **Step 9: Commit Task 6**

Run:

```bash
cd /home/stu1/Projects/ADSafety
git add apps/web_data_check/static/index.html apps/web_data_check/static/app.js apps/web_data_check/static/style.css apps/web_data_check/tests/attention_overlay.test.js
git commit -m "Add SMART attention controls and overlay"
```

Expected: commit succeeds.

---

### Task 7: SMART Offline MP4 Renderer

**Files:**
- Create: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_render.py`
- Create: `/home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_render.py`

**Interfaces:**
- Consumes: result package from Tasks 2 and 3.
- Produces: CLI `python -m tools.dji_adapter.scenario_lib.attention_clip_render --package-dir ... --clip-dir ... --ego-id ...`
- Produces: `ego_{track_id}/preview.mp4`

- [ ] **Step 1: Write renderer helper tests**

Create:

```python
# /home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/test_attention_clip_render.py
from tools.dji_adapter.scenario_lib.attention_clip_render import status_color, select_render_frames


def test_status_color_matches_overlay_semantics():
    assert status_color("known_occluded") == (69, 122, 255)
    assert status_color("occluded") == (102, 111, 214)
    assert status_color("visible") == (183, 231, 110)


def test_select_render_frames_uses_best_interval():
    assert select_render_frames({"best_interval": [10, 20]}, fallback_range=[0, 100]) == list(range(10, 21))
    assert select_render_frames({}, fallback_range=[3, 5]) == [3, 4, 5]
```

- [ ] **Step 2: Run tests and verify missing module failure**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_render.py -q
```

Expected: FAIL with missing module.

- [ ] **Step 3: Implement renderer skeleton**

Create:

```python
# /home/stu1/Projects/SMART/tools/dji_adapter/scenario_lib/attention_clip_render.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Tuple


def status_color(status: str) -> Tuple[int, int, int]:
    if status == "known_occluded":
        return (69, 122, 255)
    if status in {"occluded", "occluded_only"}:
        return (102, 111, 214)
    return (183, 231, 110)


def select_render_frames(summary: Mapping[str, Any], fallback_range: Iterable[int]) -> List[int]:
    interval = summary.get("best_interval")
    if isinstance(interval, list) and len(interval) == 2:
        start, end = int(interval[0]), int(interval[1])
    else:
        values = list(fallback_range)
        if not values:
            return []
        start, end = int(values[0]), int(values[-1])
    if end < start:
        start, end = end, start
    return list(range(start, end + 1))


def _read_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def render_preview(package_dir: Path, clip_dir: Path, ego_id: str, *, fps: float = 30.0) -> Path:
    import cv2
    import numpy as np

    ego_dir = package_dir / f"ego_{ego_id}"
    summary = _read_json(ego_dir / "summary.json")
    timeline = _read_json(ego_dir / "timeline.json")
    video_dir = clip_dir / "Video4Visualization"
    videos = sorted(video_dir.glob("*_STB_ALN.MP4"))
    if not videos:
        raise FileNotFoundError(f"no stabilized video in {video_dir}")
    cap = cv2.VideoCapture(str(videos[0]))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {videos[0]}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = [f for f in select_render_frames(summary, [0, max(0, total - 1)]) if 0 <= f < total]
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1920)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1080)
    out_path = ego_dir / "preview.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    for frame in frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = cap.read()
        if not ok:
            continue
        rows = timeline.get("frames", {}).get(str(frame), [])
        label = f"ego {ego_id} frame {frame} sources {len(rows)}"
        cv2.putText(image, label, (32, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        y = 86
        for row in rows[:5]:
            color = status_color(str(row.get("visibility", "visible")))
            text = f"#{row.get('source_track_id')} A={float(row.get('attention_share', 0.0)):.2f} {row.get('visibility', 'visible')}"
            cv2.putText(image, text, (32, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)
            y += 32
        writer.write(image)
    cap.release()
    writer.release()
    return out_path


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-dir", required=True)
    parser.add_argument("--clip-dir", required=True)
    parser.add_argument("--ego-id", required=True)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args(argv)
    out = render_preview(Path(args.package_dir), Path(args.clip_dir), str(args.ego_id), fps=args.fps)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run renderer tests**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_render.py -q
```

Expected: PASS.

- [ ] **Step 5: Render one smoke preview after a package exists**

Run after Task 3 has produced a package with at least one ego:

```bash
cd /home/stu1/Projects/SMART
python -m tools.dji_adapter.scenario_lib.attention_clip_render \
  --package-dir outputs/smart_attention_viz/DJI_20250802094816_0005_V \
  --clip-dir /mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V \
  --ego-id "$(python - <<'PY'
import json
print(json.load(open('outputs/smart_attention_viz/DJI_20250802094816_0005_V/top10_candidates.json'))[0]['track_id'])
PY
)"
```

Expected: prints a path ending in `preview.mp4`; the file exists and has nonzero size.

- [ ] **Step 6: Commit Task 7**

Run:

```bash
cd /home/stu1/Projects/SMART
git add tools/dji_adapter/scenario_lib/attention_clip_render.py tools/dji_adapter/scenario_lib/test_attention_clip_render.py
git commit -m "Add SMART attention preview renderer"
```

Expected: commit succeeds.

---

### Task 8: Target Clip Run, Report, And End-To-End Verification

**Files:**
- Generated: `/home/stu1/Projects/SMART/outputs/smart_attention_viz/DJI_20250802094816_0005_V/`
- Modify: `/home/stu1/Projects/SMART/outputs/reports/index.html`
- Create: `/home/stu1/Projects/SMART/outputs/reports/smart_attention_adsafety_viz/index.html`

**Interfaces:**
- Consumes: full scanner from Task 3 and renderer from Task 7.
- Produces: browser report with links to top10 JSON and preview MP4 files.

- [ ] **Step 1: Start full target scan in tmux**

Run:

```bash
cd /home/stu1/Projects/SMART
mkdir -p logs outputs/smart_attention_viz
tmux new -d -s smart_attention_site7_0005 "cd /home/stu1/Projects/SMART && python -m tools.dji_adapter.scenario_lib.attention_clip_scan \
  --clip-dir /mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V \
  --xodr /mnt/nas/Processing_data/ADSafety_Data/site7/input/mapfiles/007.xodr \
  --config configs/train/dji_barrier_full.yaml \
  --ckpt outputs/dji_barrier_full/ckpt/last.ckpt \
  --out-dir outputs/smart_attention_viz/DJI_20250802094816_0005_V \
  --stride-frames 30 \
  --top-sources-per-frame 5 \
  --device auto 2>&1 | tee logs/smart_attention_site7_0005.log"
tmux ls | grep smart_attention_site7_0005
```

Expected: tmux session exists and log path is `logs/smart_attention_site7_0005.log`.

- [ ] **Step 2: Poll scan completion**

Run:

```bash
cd /home/stu1/Projects/SMART
tmux capture-pane -pt smart_attention_site7_0005 | tail -n 40
test -f outputs/smart_attention_viz/DJI_20250802094816_0005_V/top10_candidates.json
```

Expected: when complete, `test -f` exits 0. If session is still running, wait and re-run this step.

- [ ] **Step 3: Render previews for all top10 candidates**

Run:

```bash
cd /home/stu1/Projects/SMART
python - <<'PY'
import json
import subprocess
from pathlib import Path
pkg = Path("outputs/smart_attention_viz/DJI_20250802094816_0005_V")
clip = "/mnt/nas/Processing_data/ADSafety_Data/site7/output/ADS_2_7/DJI_20250802094816_0005_V"
for row in json.load(open(pkg / "top10_candidates.json")):
    subprocess.check_call([
        "python", "-m", "tools.dji_adapter.scenario_lib.attention_clip_render",
        "--package-dir", str(pkg),
        "--clip-dir", clip,
        "--ego-id", str(row["track_id"]),
    ])
PY
```

Expected: each `ego_{track_id}/preview.mp4` exists and has nonzero size.

- [ ] **Step 4: Create static report**

Create `/home/stu1/Projects/SMART/outputs/reports/smart_attention_adsafety_viz/index.html` with this structure:

```html
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>SMART Attention ADSafety Visualization</title>
  <style>
    body { margin: 0; font-family: system-ui, sans-serif; background: #101418; color: #edf2f7; }
    main { max-width: 1180px; margin: 0 auto; padding: 32px; }
    table { width: 100%; border-collapse: collapse; margin-top: 20px; }
    th, td { border-bottom: 1px solid rgba(255,255,255,.14); padding: 8px; text-align: left; }
    a { color: #8bd3ff; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }
    video { width: 100%; background: #000; }
  </style>
</head>
<body>
<main>
  <h1>SMART Attention ADSafety Visualization</h1>
  <p>目标 clip: DJI_20250802094816_0005_V。该报告汇总 top10 ego、known-occluded attention 分数和预览视频。</p>
  <p><a href="../../smart_attention_viz/DJI_20250802094816_0005_V/top10_candidates.json">top10_candidates.json</a></p>
  <div class="grid" id="videos"></div>
</main>
<script>
fetch("../../smart_attention_viz/DJI_20250802094816_0005_V/top10_candidates.json")
  .then(r => r.json())
  .then(rows => {
    const root = document.getElementById("videos");
    rows.forEach(row => {
      const card = document.createElement("article");
      card.innerHTML = `<h2>#${row.rank} ego ${row.track_id}</h2>
        <p>score ${row.ego_score} · known ${row.known_occluded_attention_sum}</p>
        <video controls src="../../smart_attention_viz/DJI_20250802094816_0005_V/ego_${row.track_id}/preview.mp4"></video>`;
      root.appendChild(card);
    });
  });
</script>
</body>
</html>
```

- [ ] **Step 5: Update report index**

Add a link to `/home/stu1/Projects/SMART/outputs/reports/index.html`:

```html
<li><a href="smart_attention_adsafety_viz/">SMART Attention ADSafety Visualization</a></li>
```

If `outputs/reports/index.html` does not exist, create a minimal static index with the link.

- [ ] **Step 6: Run verification commands**

Run:

```bash
cd /home/stu1/Projects/SMART
python -m pytest tools/dji_adapter/scenario_lib/test_attention_clip_scan.py tools/dji_adapter/scenario_lib/test_attention_clip_render.py -q
test -f outputs/smart_attention_viz/DJI_20250802094816_0005_V/top10_candidates.json
find outputs/smart_attention_viz/DJI_20250802094816_0005_V -name preview.mp4 -size +1k | wc -l
```

Expected: pytest PASS, JSON exists, MP4 count is at least 1 and ideally 10.

Run:

```bash
cd /home/stu1/Projects/ADSafety
conda run -n nds python -m unittest apps.web_data_check.tests.test_smart_attention_package apps.web_data_check.tests.test_web_data_check_contracts -v
node --test apps/web_data_check/tests/attention_overlay.test.js apps/web_data_check/tests/visibility_geometry.test.js
```

Expected: all ADSafety tests PASS.

- [ ] **Step 7: Commit report artifacts that should be tracked**

Run:

```bash
cd /home/stu1/Projects/SMART
git add outputs/reports/smart_attention_adsafety_viz/index.html outputs/reports/index.html
git commit -m "Add SMART attention ADSafety visualization report"
```

Expected: commit includes report HTML only. Generated MP4 and large JSON artifacts stay uncommitted unless the user explicitly asks to track them.
