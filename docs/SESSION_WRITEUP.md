# Session Writeup — Eye-Tracking Overlay Pipeline

## Overview

This session built a complete eye-tracking data pipeline that takes raw Tobii XDF recordings and OBS screen captures and produces:
- Synchronized gaze data (CSV)
- Cropped dashcam video
- Gaze overlay visualizations (video with gaze circles)
- Per-frame object detection with gaze intersection labels (CSV for downstream AI)

The pipeline is designed to be portable across recording sessions — switch the `PREFIX` variable and a handful of config values, and everything re-derives.

---

## Pipeline Scripts (execution order)

### 1. `eyetracking.py` — XDF to Gaze CSV
**Status:** Modified from earlier version

Parses a raw Tobii XDF file and extracts the gaze stream. Key improvements this session:
- Auto-selects the stream by `type='Gaze'` (robust to multi-stream XDF files with OBS-Timestamp, video, and gaze streams)
- Derives filenames from `XDF_FILE` automatically
- Added **`gaze_x` / `gaze_y` columns**: NaN-safe mean of left and right eye coordinates, normalised to [0, 1]

**Output:** `ET_260226_Dashcams_Gaze.csv` — 122,948 rows, 26 columns, 95.5% valid gaze coverage.

### 2. `crop_obs_video.py` — Trim and Crop OBS Recording
**Status:** New

The raw OBS recording is a full-screen capture (2560x720) with the dashcam video embedded in one region. This script trims to the relevant time range and crops to just the video player area using ffmpeg.

**Output:** `ET_260226_Dashcams_Crop.mp4` — 1134x640, 30 fps, 188 seconds.

### 3. `gaze_overlay.py` — Gaze Visualization on Video
**Status:** Modified from earlier version

Renders gaze position circles onto the cropped dashcam video. Produces two modes in a single run:
- `_Overlay.mp4` — single red circle (averaged binocular gaze)
- `_Overlay_LeftRight.mp4` — blue (left eye) + green (right eye) circles with legend

Key changes: reads from `_Gaze.csv` instead of re-parsing XDF; uses `VIDEO_START_LSL` for temporal sync; removed PIL dependency in favour of pure OpenCV.

### 4. `gaze_overlay_pupil.py` — Pupil Diameter Variant
**Status:** New

A variant of the gaze overlay that additionally visualizes pupil diameter. Produces:
- `_Overlay_Pupil.mp4`
- `_Overlay_LeftRight_Pupil.mp4`

### 5. `object_detection.py` — YOLO Detection + Gaze Intersection
**Status:** New

Runs YOLOv8-nano on each frame and checks whether the gaze point falls inside any detected bounding box. Per frame:
1. Compute LSL timestamp from frame index
2. Find nearest gaze sample via binary search
3. Convert normalised gaze to pixel coordinates
4. Run YOLO, check gaze point against all detected boxes
5. Label = highest-confidence matching class, `"Background"`, or `"No Gaze Data"`

**Output:** `ET_260226_Dashcams_Step1_Fixation_Labels.csv` — 5,640 rows (one per frame).

---

## Key Technical Decisions

| Decision | Rationale |
|---|---|
| **LSL temporal sync** via `frame_lsl = VIDEO_START_LSL + i / fps` | Maps video frames to absolute LSL timestamps; `np.searchsorted` finds the nearest gaze sample in O(log n) |
| **Normalised [0,1] gaze coordinates** | Tobii native format; convert to pixels only at point of use (`gx_px = gaze_x * width`) |
| **PREFIX-based file naming** | All inputs/outputs for a session share a prefix — change it once to switch datasets |
| **Configuration-at-top pattern** | Every script has a clearly marked config block at the top; nothing else needs editing between sessions |
| **Self-contained scripts** | Each script reads files and writes files — no shared imports, no framework, just run them in order |

---

## Documentation Created

- **`CLAUDE.md`** — Pipeline architecture diagram, file naming convention, config reference per script, dependency list, temporal sync explanation, gaze coordinate system docs
- **`session_2026-02-26.md`** — Detailed session notes including gaze data structure, YOLO label distribution from first run, and open items

---

## Cleanup Candidates Before GitHub Upload

These files are in the project directory but should be reviewed before committing:

### Remove (unrelated to the pipeline)
- `robot_folding_laundry.mov` / `robot_folding_laundry_gaze.mp4` — test data from a different project
- `test-ytvideo-lea.xdf` — unrelated test XDF file

### Remove (superseded)
- `object_labeling.py` — legacy GPT-4o-based approach, replaced by `object_detection.py`
- `fixation_labels.csv` / `gaze_with_objects.csv` — outputs from the legacy approach

### Consider removing
- `eyetracking.ipynb` — exploratory Jupyter notebook (may be useful as a tutorial/demo, or may be redundant)
- `ET_260226_Dashcams_Overlay_16s.mp4` / `ET_260226_Dashcams_Overlay_81s.mp4` — intermediate test clips

### Add to `.gitignore` (large/generated files)
```
*.xdf
*.mp4
*.mov
*.pt
*_Gaze.csv
*_Step1_Fixation_Labels.csv
.DS_Store
```

---

## Open Items

- **Exact `VIDEO_START_LSL` value** — Currently set to `500.0` (approximate). The precise value should be extracted from the `OBS-Timestamp` stream in the XDF file for sub-second sync accuracy.
- **YOLO false positives** — At confidence threshold 0.25, some implausible detections occur (e.g., 101 frames labelled "airplane" in dashcam footage). Consider raising `YOLO_CONF` to 0.35–0.40.
- **Downstream AI integration** — `_Step1_Fixation_Labels.csv` is ready to be consumed by an LLM or analysis script for reasoning about driver attention patterns.
