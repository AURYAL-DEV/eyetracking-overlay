# Eye-Tracking Overlay Pipeline

A pipeline for synchronising Tobii eye-tracking data with OBS screen recordings, producing gaze overlay visualisations and per-frame object fixation labels.

## What it does

Given a raw eye-tracking file (XDF) and an OBS screen recording (MP4), this pipeline:

1. **Extracts gaze data** from the XDF file into a clean CSV
2. **Crops the video** to the region of interest (e.g. a video player within a full-screen OBS capture)
3. **Renders gaze overlays** onto the cropped video (averaged gaze, per-eye, with optional pupil scaling)
4. **Labels fixated objects** per frame using YOLO object detection + gaze intersection. This script is still experimental and hasn't been fully evaluated yet.

## Eye-tracking setup and data format

The XDF files consumed by this pipeline are recorded with a **Tobii Spectrum Pro** eye-tracker using [pyETA-toolbox](https://pypi.org/project/pyETA-toolbox/), a Python package developed at BTU Cottbus-Senftenberg for real-time eye-tracking visualisation and passive BCI research. pyETA handles the connection to the Tobii hardware, performs real-time fixation/saccade detection, and pushes the data as an LSL stream with 22 channels (9 per eye + 4 screen channels), covering gaze coordinates, pupil diameter, fixation status, velocity, and timestamps. This LSL stream is recorded into an XDF file alongside an OBS-Timestamp stream for video synchronisation.

The 22-channel structure is what `01_eyetracking_xdf_to_csv.py` expects when it parses the XDF. If your XDF was recorded with different software or a different eye-tracker, the channel names and layout may differ and the script will need adjustment.

## Project structure

```
data/             Raw input files (XDF + OBS .mp4), tracked via Git LFS
scripts/          Pipeline scripts (run from project root)
output/           Generated files (gitignored)
docs/             Session notes and writeups
```

## Pipeline

```
data/PREFIX.xdf              data/PREFIX.mp4
       |                            |
  01_eyetracking_xdf_to_csv.py   02_crop_obs_video.py
       |                            |
  output/_Gaze.csv             output/_Crop.mp4
       |                            |
       +------------+---------------+
                    |
        03_gaze_overlay.py       04_object_detection.py
                    |                       |
        output/_Overlay.mp4        output/_Step1_Fixation_Labels.csv
        output/_Overlay_LeftRight.mp4
```

## User-defined parameters

Every script has a `# -- Configuration` block at the top. Before running the pipeline on a new recording, you need to set these parameters manually.

### Step 1: XDF file path

| Parameter | Script | Description |
|---|---|---|
| `XDF_FILE` | `01_eyetracking_xdf_to_csv.py` | Path to your `.xdf` file in `data/` |

No guesswork here -- just point it at your file.

### Step 2: Video crop parameters

| Parameter | Script | Description |
|---|---|---|
| `VIDEO_IN` | `02_crop_obs_video.py` | Path to your OBS `.mp4` in `data/` |
| `T_START` | `02_crop_obs_video.py` | **Required.** Start time in seconds — when the interesting content begins |
| `T_END` | `02_crop_obs_video.py` | Optional end time in seconds (default: `None` = end of recording) |
| `CROP_X` | `02_crop_obs_video.py` | Left edge of crop rectangle (pixels) |
| `CROP_Y` | `02_crop_obs_video.py` | Top edge of crop rectangle (pixels) |
| `CROP_W` | `02_crop_obs_video.py` | Width of crop rectangle (pixels) |
| `CROP_H` | `02_crop_obs_video.py` | Height of crop rectangle (pixels) |

**How to determine these values:**

1. Open the raw OBS `.mp4` in **LosslessCut** (or similar frame-by-frame scrubber)
2. Scrub to the frame where the interesting content begins
3. Note the **video timestamp** (seconds into the recording) → this is your `T_START`
4. Note the **LSL timestamp visible at the bottom of the screen** → this becomes `VIDEO_START_LSL` (see Step 3)
5. Optionally note where the content ends → `T_END`

For the crop rectangle: take a screenshot of the OBS recording, open it in an image editor (or Preview on macOS), and measure the pixel coordinates of the video player region. Run `02_crop_obs_video.py`, check the output, and adjust until the crop looks right.

### Step 3: LSL synchronisation timestamp

| Parameter | Script(s) | Description |
|---|---|---|
| `VIDEO_START_LSL` | `03_gaze_overlay.py`, `04_object_detection.py` | The absolute LSL timestamp that corresponds to frame 0 of the cropped video |

This is the critical sync parameter. It tells the pipeline *when* in the eye-tracking timeline the cropped video begins. Since the video is trimmed to `T_START`, this is the LSL time at that trim point.

**How to determine this value:**

When you scrub through the raw OBS recording in LosslessCut (Step 2), there will be an **LSL timestamp visible at the bottom of the screen**. Copy that value at the `T_START` frame into `VIDEO_START_LSL`.

If your OBS recording does not have a visible LSL timestamp, you can also:
- Check whether your XDF file contains an **OBS-Timestamp stream** whose data values map OBS frames to LSL times
- Start with an approximate value, run `03_gaze_overlay.py`, and adjust until the gaze markers land where you'd expect

**This value must be the same** in both `03_gaze_overlay.py` and `04_object_detection.py`.

**Note:** If you set `T_START` in step 2, `VIDEO_START_LSL` must correspond to the LSL time at that trimmed start point, not the beginning of the raw recording.

### Step 4: Optional tuning

| Parameter | Script | Description |
|---|---|---|
| `PREFIX` | `03_gaze_overlay.py`, `04_object_detection.py` | Filename prefix for your session (e.g. `ET_260226_Dashcams`) |
| `RENDER_AVERAGED` | `03_gaze_overlay.py` | Produce `_Overlay.mp4` with averaged binocular gaze (default: `True`) |
| `RENDER_LEFT_RIGHT` | `03_gaze_overlay.py` | Produce `_Overlay_LeftRight.mp4` with per-eye markers (default: `True`) |
| `SCALE_BY_PUPIL` | `03_gaze_overlay.py` | Scale marker size by pupil diameter (default: `False`). Adds `_Pupil` suffix to output filenames |
| `YOLO_CONF` | `04_object_detection.py` | YOLO detection confidence threshold (default 0.25). Raise to 0.35-0.40 if you see too many false positives |

## Scripts

### `scripts/01_eyetracking_xdf_to_csv.py`

Parses a Tobii XDF file, auto-selects the gaze stream (by `type='Gaze'`), and exports all channels to a CSV. Adds `gaze_x`/`gaze_y` columns as the NaN-safe mean of left and right eye coordinates (normalised 0-1). Falls back to whichever eye has data if the other is missing.

### `scripts/02_crop_obs_video.py`

Crops the raw OBS screen recording to just the video player region using ffmpeg. Optionally trims to a time range. The full OBS capture is typically much larger than the area of interest (e.g. 2560x720 for a dual-monitor setup).

### `scripts/03_gaze_overlay.py`

Renders gaze markers onto the cropped video. Maps each video frame to an LSL timestamp and looks up the corresponding gaze position. Configurable modes:
- **Averaged** -- red x cross at the binocular mean gaze point (`_Overlay.mp4`)
- **Left/Right** -- blue (left eye) and green (right eye) circles with legend (`_Overlay_LeftRight.mp4`)
- **Pupil scaling** -- marker size proportional to pupil diameter (optional, adds `_Pupil` suffix)

### `scripts/04_object_detection.py`

Runs YOLOv8-nano on every frame, converts the normalised gaze coordinates to pixels, and checks whether the gaze point falls inside any detected bounding box. Each frame is labelled with the highest-confidence matching object class, `"Background"`, or `"No Gaze Data"`.

Output CSV columns: `Frame_Number`, `LSL_Timestamp`, `Gaze_X`, `Gaze_Y`, `Gaze_X_Px`, `Gaze_Y_Px`, `Fixated_Object_Label`, `Confidence_Score`, `Bounding_Box`.

## Setup

```bash
# Clone (includes data files via Git LFS)
git clone <repo-url>
cd eyetracking-overlay
git lfs pull

# Install dependencies
uv sync
brew install ffmpeg
```

The repository includes example data in `data/` (an XDF file and OBS recording from a dashcam viewing session) with all script parameters pre-configured to match. After setup, you can run the full pipeline immediately to verify everything works before adapting it to your own recordings.

## Usage

Run the scripts in order from the project root:

```bash
uv run python3 scripts/01_eyetracking_xdf_to_csv.py
uv run python3 scripts/02_crop_obs_video.py
uv run python3 scripts/03_gaze_overlay.py
uv run python3 scripts/04_object_detection.py
```

All outputs go to `output/`.
