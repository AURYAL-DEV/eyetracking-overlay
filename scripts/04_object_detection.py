import cv2
import pandas as pd
import numpy as np
import sys
import os
from ultralytics import YOLO

# ── Configuration ─────────────────────────────────────────────────────────────
# The only section you need to edit between recording sessions.

PREFIX          = "ET_260226_Dashcams"
GAZE_CSV        = f"output/{PREFIX}_Gaze.csv"
VIDEO_IN        = f"output/{PREFIX}_Crop.mp4"
OUT_CSV         = f"output/{PREFIX}_Step1_Fixation_Labels.csv"

# LSL timestamp that corresponds to Frame 0 of VIDEO_IN.
# ↓ HARDCODE your exact sync timestamp here.
VIDEO_START_LSL = 500.0

YOLO_MODEL = "yolov8n.pt"   # lightweight model; auto-downloaded on first run
YOLO_CONF  = 0.25           # minimum detection confidence (0–1)

# ── 1. Load gaze data ─────────────────────────────────────────────────────────

print(f"Loading gaze data from {GAZE_CSV} …")
if not os.path.exists(GAZE_CSV):
    print(f"ERROR: {GAZE_CSV} not found. Run eyetracking.py first.", file=sys.stderr)
    sys.exit(1)

gaze_df = pd.read_csv(GAZE_CSV)

# Extract arrays used for per-frame lookup (must be sorted by timestamp, which they are)
t_lsl  = gaze_df["timestamp"].values   # absolute LSL timestamps
gaze_x = gaze_df["gaze_x"].values      # normalized [0, 1]
gaze_y = gaze_df["gaze_y"].values      # normalized [0, 1]

print(f"  {len(gaze_df)} gaze samples  |  LSL range: {t_lsl[0]:.3f} – {t_lsl[-1]:.3f}")
print(f"  Video start LSL: {VIDEO_START_LSL}")

# ── 2. Open video ─────────────────────────────────────────────────────────────

print(f"\nOpening video {VIDEO_IN} …")
cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    print(f"ERROR: Cannot open {VIDEO_IN}", file=sys.stderr)
    sys.exit(1)

fps      = cap.get(cv2.CAP_PROP_FPS)
width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print(f"  {width}×{height} @ {fps:.2f} fps  |  {n_frames} frames")

# ── 3. Load YOLO model ────────────────────────────────────────────────────────

print(f"\nLoading YOLO model ({YOLO_MODEL}) …")
model = YOLO(YOLO_MODEL)
print("  Model ready.")

# ── 4. Helper: find nearest gaze sample for a given LSL timestamp ─────────────

def nearest_gaze(frame_lsl):
    """
    Return (gx, gy) for the gaze sample whose LSL timestamp is closest to
    frame_lsl. Uses binary search — O(log n) per call.
    Returns (nan, nan) if the gaze values at that sample are NaN.
    """
    # searchsorted gives the insertion point; we compare the neighbours
    idx = np.searchsorted(t_lsl, frame_lsl)
    idx = np.clip(idx, 0, len(t_lsl) - 1)

    # Pick the closer of idx-1 and idx
    if idx > 0 and abs(t_lsl[idx - 1] - frame_lsl) < abs(t_lsl[idx] - frame_lsl):
        idx -= 1

    return float(gaze_x[idx]), float(gaze_y[idx])

# ── 5. Helper: find the highest-confidence YOLO box that contains the gaze point

def find_fixated_object(results, gx_px, gy_px):
    """
    Given YOLO results and a gaze position in pixel coordinates, return the
    detected object whose bounding box contains the point. If multiple boxes
    match, the one with the highest confidence is returned.

    Returns (label, confidence, bbox_str) or ("Background", 0.0, "") if none match.

    Boundary condition (strict, as specified):
        x_min <= gx_px <= x_max  AND  y_min <= gy_px <= y_max
    """
    best_label = "Background"
    best_conf  = 0.0
    best_bbox  = ""

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            x_min, y_min, x_max, y_max = box.xyxy[0].tolist()
            conf  = float(box.conf[0])
            label = model.names[int(box.cls[0])]

            # Strict point-in-rectangle check
            if x_min <= gx_px <= x_max and y_min <= gy_px <= y_max:
                if conf > best_conf:
                    best_label = label
                    best_conf  = conf
                    best_bbox  = f"[{int(x_min)},{int(y_min)},{int(x_max)},{int(y_max)}]"

    return best_label, best_conf, best_bbox

# ── 6. Process frames ─────────────────────────────────────────────────────────

print(f"\nProcessing {n_frames} frames …")
records     = []
frame_idx   = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Temporal sync: map this frame to an LSL timestamp ---
    frame_lsl = VIDEO_START_LSL + frame_idx / fps

    # --- Gaze lookup ---
    gx_norm, gy_norm = nearest_gaze(frame_lsl)

    # Handle missing gaze data
    if np.isnan(gx_norm) or np.isnan(gy_norm):
        records.append({
            "Frame_Number":         frame_idx,
            "LSL_Timestamp":        round(frame_lsl, 6),
            "Gaze_X":               np.nan,
            "Gaze_Y":               np.nan,
            "Gaze_X_Px":            np.nan,
            "Gaze_Y_Px":            np.nan,
            "Fixated_Object_Label": "No Gaze Data",
            "Confidence_Score":     0.0,
            "Bounding_Box":         "",
        })
        frame_idx += 1
        continue

    # Guard: clamp gaze to valid frame bounds before pixel conversion
    gx_norm = float(np.clip(gx_norm, 0.0, 1.0))
    gy_norm = float(np.clip(gy_norm, 0.0, 1.0))
    gx_px   = gx_norm * width
    gy_px   = gy_norm * height

    # --- YOLO object detection ---
    results = model(frame, conf=YOLO_CONF, verbose=False)

    # --- Geometric intersection ---
    label, conf, bbox = find_fixated_object(results, gx_px, gy_px)

    records.append({
        "Frame_Number":         frame_idx,
        "LSL_Timestamp":        round(frame_lsl, 6),
        "Gaze_X":               round(gx_norm, 6),
        "Gaze_Y":               round(gy_norm, 6),
        "Gaze_X_Px":            round(gx_px, 1),
        "Gaze_Y_Px":            round(gy_px, 1),
        "Fixated_Object_Label": label,
        "Confidence_Score":     round(conf, 4),
        "Bounding_Box":         bbox,
    })

    frame_idx += 1

    if frame_idx % 300 == 0:
        pct = 100 * frame_idx / n_frames
        print(f"  {frame_idx}/{n_frames} frames ({pct:.0f}%)")

cap.release()

# ── 7. Save CSV ───────────────────────────────────────────────────────────────

out_df = pd.DataFrame(records)
out_df.to_csv(OUT_CSV, index=False)

print(f"\nSaved → {OUT_CSV}  ({len(out_df)} rows)")
print("\nLabel distribution:")
print(out_df["Fixated_Object_Label"].value_counts().to_string())
