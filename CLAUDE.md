# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project structure

```
data/             ← raw input files (XDF + OBS .mp4), tracked via Git LFS
scripts/          ← pipeline scripts (run from project root)
output/           ← generated files (gitignored)
docs/             ← session notes and writeups
```

## Running scripts

All scripts run from the **project root** directory:

```bash
python3 scripts/01_eyetracking_xdf_to_csv.py   # parse XDF → output/PREFIX_Gaze.csv
python3 scripts/02_crop_obs_video.py            # crop OBS recording → output/PREFIX_Crop.mp4
python3 scripts/03_gaze_overlay.py              # render gaze overlays → output/*.mp4
python3 scripts/04_object_detection.py          # YOLO + gaze intersection → output/*_Step1_Fixation_Labels.csv
```

## Pipeline architecture

Sequential pipeline. Each script reads from `data/` or `output/` and writes to `output/`.

```
data/PREFIX.xdf              data/PREFIX.mp4
       │                            │
  01_eyetracking_xdf_to_csv.py   02_crop_obs_video.py
       │                            │
  output/_Gaze.csv             output/_Crop.mp4
       │                            │
       └────────────┬───────────────┘
        03_gaze_overlay.py       04_object_detection.py
                │                         │
    output/_Overlay.mp4          output/_Step1_Fixation_Labels.csv
    output/_Overlay_LeftRight.mp4
```

## File naming convention

All data files share a common `PREFIX` (e.g. `ET_260226_Dashcams`) that ties a recording session's inputs and outputs together.

| Suffix | Location | Produced by | Consumed by |
|---|---|---|---|
| `.xdf` | `data/` | Tobii eye-tracker (raw) | `01_eyetracking_xdf_to_csv.py` |
| `.mp4` (OBS raw) | `data/` | OBS Studio | `02_crop_obs_video.py` |
| `_Gaze.csv` | `output/` | `01_eyetracking_xdf_to_csv.py` | `03_gaze_overlay.py`, `04_object_detection.py` |
| `_Crop.mp4` | `output/` | `02_crop_obs_video.py` | `03_gaze_overlay.py`, `04_object_detection.py` |
| `_Overlay.mp4` | `output/` | `03_gaze_overlay.py` | — |
| `_Overlay_LeftRight.mp4` | `output/` | `03_gaze_overlay.py` | — |
| `_Step1_Fixation_Labels.csv` | `output/` | `04_object_detection.py` | downstream AI |

## Key configuration values (per script)

Every script has a `# ── Configuration` block at the top. Only those blocks need to change when switching recording sessions.

### 01_eyetracking_xdf_to_csv.py
- `XDF_FILE` — path to raw XDF file in `data/`
- Selects the stream with `type='Gaze'` automatically (robust to multi-stream XDFs)

### 02_crop_obs_video.py
- `T_START` — required, seconds into the raw OBS recording where the interesting content begins
- `T_END` — optional time trim end in seconds (default `None` = end of recording)
- `CROP_X`, `CROP_Y`, `CROP_W`, `CROP_H` — pixel crop rectangle in the original OBS frame
- Uses `ffmpeg` via subprocess (must be installed: `brew install ffmpeg`)

### 03_gaze_overlay.py
- `VIDEO_START_LSL` — the absolute LSL timestamp corresponding to Frame 0 of `_Crop.mp4`
- `RENDER_AVERAGED` / `RENDER_LEFT_RIGHT` — toggle which overlay modes to produce
- `SCALE_BY_PUPIL` — scale marker size by pupil diameter (adds `_Pupil` suffix)

### 04_object_detection.py
- `VIDEO_START_LSL` — same sync timestamp as above
- `YOLO_CONF` — detection confidence threshold (default 0.25; raise if too many false positives)

## Temporal synchronisation

Gaze data uses absolute LSL timestamps (seconds, e.g. `500.0`–`692.0`).
The crop video starts at `VIDEO_START_LSL`; frame `i` maps to LSL time:

```
frame_lsl = VIDEO_START_LSL + i / fps
```

The nearest gaze sample is found via `np.searchsorted` on the sorted `timestamp` column of `_Gaze.csv`.

## Gaze coordinate system

Gaze coordinates (`gaze_x`, `gaze_y`) are **normalised [0, 1]** fractions of screen width/height. Convert to pixels before comparing with YOLO bounding boxes:

```python
gx_px = gaze_x * video_width
gy_px = gaze_y * video_height
```

## Dependencies

```bash
uv sync                       # install Python dependencies
brew install ffmpeg            # for 02_crop_obs_video.py
brew install git-lfs && git lfs install  # for cloning data files
```

`yolov8n.pt` is auto-downloaded by ultralytics on first run of `04_object_detection.py`.

## XDF stream structure

The Tobii XDF files used here contain multiple streams. `01_eyetracking_xdf_to_csv.py` selects by `type='Gaze'`; the relevant stream is named `tobii_gaze_fixation` and has 22 channels including `left_gaze_x`, `left_gaze_y`, `right_gaze_x`, `right_gaze_y`, `left_fixated`, etc. There is also an `OBS-Timestamp` stream (type `timestamp`) that can be used for precise video sync.
