import pandas as pd
import numpy as np
import cv2
import sys
import os

# ── Configuration ────────────────────────────────────────────────────────────

PREFIX = "ET_260226_Dashcams"

GAZE_CSV = f"output/{PREFIX}_Gaze.csv"
VIDEO_IN = f"output/{PREFIX}_Crop.mp4"

# LSL timestamp at which the first frame of VIDEO_IN occurs.
# Determine this by scrubbing through the raw OBS recording in LosslessCut
# and reading the LSL timestamp visible at the bottom of the screen.
VIDEO_START_LSL = 500.0

# ── Render modes ─────────────────────────────────────────────────────────────
# Toggle which output videos to produce.

RENDER_AVERAGED   = True    # _Overlay.mp4 — red × cross at averaged binocular gaze
RENDER_LEFT_RIGHT = True    # _Overlay_LeftRight.mp4 — blue/green per-eye circles
SCALE_BY_PUPIL    = False   # scale marker size by pupil diameter (adds _Pupil suffix)

# ── Visual settings ──────────────────────────────────────────────────────────

ALPHA = 0.4   # transparency of filled circles (0=invisible, 1=solid)

# BGR colours (OpenCV uses BGR not RGB)
COLOR_LEFT   = (255, 80,  80)   # blue
COLOR_RIGHT  = (80,  200, 80)   # green
COLOR_INTERP = (0,   0,  255)   # red

# Legend
LEGEND_BG_ALPHA = 0.75
LEGEND_MARGIN   = 10

# Fixed marker sizes (used when SCALE_BY_PUPIL = False)
CIRCLE_RADIUS = 40   # px — for left/right mode
CROSS_ARM     = 22   # px half-length — for averaged mode
CROSS_THICKNESS = 3  # px

# ── Pupil-size scaling (only used when SCALE_BY_PUPIL = True) ────────────────
# Expected pupil diameter range (mm). Values outside are clamped.
PUPIL_MIN_MM = 3.5
PUPIL_MAX_MM = 4.5

# Pixel radius range for circles (left/right mode)
CIRCLE_RADIUS_MIN = 20
CIRCLE_RADIUS_MAX = 65

# Cross arm range for × marker (averaged mode)
CROSS_ARM_MIN = 12
CROSS_ARM_MAX = 35

# ── 1. Load gaze data from CSV ───────────────────────────────────────────────

print(f"Loading gaze data from {GAZE_CSV} …")
if not os.path.exists(GAZE_CSV):
    print(f"ERROR: {GAZE_CSV} not found. Run 01_eyetracking_xdf_to_csv.py first.", file=sys.stderr)
    sys.exit(1)

df = pd.read_csv(GAZE_CSV)

t_lsl = df['timestamp'].values
lx    = df['left_gaze_x'].values
ly    = df['left_gaze_y'].values
rx    = df['right_gaze_x'].values
ry    = df['right_gaze_y'].values

if SCALE_BY_PUPIL:
    lpd = df['left_pupil_diameter'].values
    rpd = df['right_pupil_diameter'].values

print(f"  {len(df)} samples  |  LSL range: {t_lsl[0]:.3f} – {t_lsl[-1]:.3f}")
print(f"  Video start LSL:  {VIDEO_START_LSL}")
print(f"  Scale by pupil:   {SCALE_BY_PUPIL}")

# ── 2. Open input video ──────────────────────────────────────────────────────

cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    print(f"ERROR: Cannot open {VIDEO_IN}", file=sys.stderr)
    sys.exit(1)

fps      = cap.get(cv2.CAP_PROP_FPS)
width    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
duration = n_frames / fps

print(f"Video: {width}x{height} @ {fps:.2f} fps, {n_frames} frames ({duration:.1f}s)")

# ── 3. Helpers ───────────────────────────────────────────────────────────────

def pupil_to_radius(pupil_mm, px_min, px_max):
    """Linearly map pupil diameter (mm) to pixel size, clamped to expected range."""
    t = (pupil_mm - PUPIL_MIN_MM) / (PUPIL_MAX_MM - PUPIL_MIN_MM)
    t = float(np.clip(t, 0.0, 1.0))
    return int(round(px_min + t * (px_max - px_min)))

def interp_pupil(frame_lsl):
    """Return (left_mm, right_mm, avg_mm) pupil diameters at frame_lsl."""
    l = float(np.interp(frame_lsl, t_lsl, lpd))
    r = float(np.interp(frame_lsl, t_lsl, rpd))
    l = l if np.isfinite(l) else np.nan
    r = r if np.isfinite(r) else np.nan
    valid = [v for v in (l, r) if np.isfinite(v)]
    avg   = float(np.mean(valid)) if valid else np.nan
    return l, r, avg

def draw_gaze_circle(frame, cx, cy, color, radius, alpha=ALPHA):
    """Semi-transparent filled disc with outline."""
    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), radius, color, -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
    cv2.circle(frame, (cx, cy), 6, color, -1)
    cv2.circle(frame, (cx, cy), radius, color, 2)

def draw_gaze_cross(frame, cx, cy, arm, color=COLOR_INTERP, thickness=CROSS_THICKNESS):
    """Rotated × cross at the gaze point."""
    cv2.line(frame, (cx - arm, cy - arm), (cx + arm, cy + arm),
             color, thickness, cv2.LINE_AA)
    cv2.line(frame, (cx + arm, cy - arm), (cx - arm, cy + arm),
             color, thickness, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 3, color, -1, cv2.LINE_AA)

def _draw_legend(frame):
    font       = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.55
    thickness  = 1
    padding    = 8
    dot_r      = 6
    gap        = 8

    pupil_note = "  (size=pupil)" if SCALE_BY_PUPIL else ""
    rows = [(f"Left eye{pupil_note}", COLOR_LEFT),
            (f"Right eye{pupil_note}", COLOR_RIGHT)]

    (tw, th), _ = cv2.getTextSize(rows[0][0], font, font_scale, thickness)
    row_h = max(dot_r * 2, th) + 6
    box_w = padding * 2 + dot_r * 2 + gap + tw
    box_h = padding * 2 + row_h * len(rows)

    x0, y0 = LEGEND_MARGIN, LEGEND_MARGIN
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, LEGEND_BG_ALPHA, frame, 1 - LEGEND_BG_ALPHA, 0, frame)

    for i, (label, color) in enumerate(rows):
        row_top = y0 + padding + i * row_h
        dot_cy  = row_top + row_h // 2
        dot_cx  = x0 + padding + dot_r
        cv2.circle(frame, (dot_cx, dot_cy), dot_r, color, -1)
        text_x  = x0 + padding + dot_r * 2 + gap
        text_y  = row_top + row_h // 2 + th // 2
        cv2.putText(frame, label, (text_x, text_y), font, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)

# ── 4. Build pass list ───────────────────────────────────────────────────────

pupil_suffix = "_Pupil" if SCALE_BY_PUPIL else ""
passes = []
if RENDER_AVERAGED:
    passes.append(("averaged", f"output/{PREFIX}_Overlay{pupil_suffix}.mp4"))
if RENDER_LEFT_RIGHT:
    passes.append(("left_right", f"output/{PREFIX}_Overlay_LeftRight{pupil_suffix}.mp4"))

if not passes:
    print("Nothing to render — set RENDER_AVERAGED and/or RENDER_LEFT_RIGHT to True.")
    sys.exit(0)

# ── 5. Render ────────────────────────────────────────────────────────────────

fourcc = cv2.VideoWriter_fourcc(*'mp4v')

for mode, video_out in passes:
    print(f"\nRendering {video_out!r}  (mode={mode!r}) …")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out = cv2.VideoWriter(video_out, fourcc, fps, (width, height))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_lsl = VIDEO_START_LSL + frame_idx / fps

        left_x  = np.interp(frame_lsl, t_lsl, lx)
        left_y  = np.interp(frame_lsl, t_lsl, ly)
        right_x = np.interp(frame_lsl, t_lsl, rx)
        right_y = np.interp(frame_lsl, t_lsl, ry)

        if SCALE_BY_PUPIL:
            l_pupil, r_pupil, avg_pupil = interp_pupil(frame_lsl)

        if mode == "averaged":
            valid_l = np.isfinite(left_x)  and np.isfinite(left_y)
            valid_r = np.isfinite(right_x) and np.isfinite(right_y)
            if valid_l and valid_r:
                gx = (left_x + right_x) / 2.0
                gy = (left_y + right_y) / 2.0
            elif valid_l:
                gx, gy = left_x, left_y
            elif valid_r:
                gx, gy = right_x, right_y
            else:
                gx, gy = np.nan, np.nan

            if np.isfinite(gx) and np.isfinite(gy):
                cx = int(np.clip(gx, 0, 1) * width)
                cy = int(np.clip(gy, 0, 1) * height)
                if SCALE_BY_PUPIL and np.isfinite(avg_pupil):
                    arm = pupil_to_radius(avg_pupil, CROSS_ARM_MIN, CROSS_ARM_MAX)
                else:
                    arm = CROSS_ARM
                draw_gaze_cross(frame, cx, cy, arm)

        else:  # "left_right"
            if np.isfinite(left_x) and np.isfinite(left_y):
                cx = int(np.clip(left_x, 0, 1) * width)
                cy = int(np.clip(left_y, 0, 1) * height)
                if SCALE_BY_PUPIL and np.isfinite(l_pupil):
                    r = pupil_to_radius(l_pupil, CIRCLE_RADIUS_MIN, CIRCLE_RADIUS_MAX)
                else:
                    r = CIRCLE_RADIUS
                draw_gaze_circle(frame, cx, cy, COLOR_LEFT, r)

            if np.isfinite(right_x) and np.isfinite(right_y):
                cx = int(np.clip(right_x, 0, 1) * width)
                cy = int(np.clip(right_y, 0, 1) * height)
                if SCALE_BY_PUPIL and np.isfinite(r_pupil):
                    r = pupil_to_radius(r_pupil, CIRCLE_RADIUS_MIN, CIRCLE_RADIUS_MAX)
                else:
                    r = CIRCLE_RADIUS
                draw_gaze_circle(frame, cx, cy, COLOR_RIGHT, r)

            _draw_legend(frame)

        out.write(frame)
        frame_idx += 1

        if frame_idx % 300 == 0:
            pct = 100 * frame_idx / n_frames
            print(f"  {frame_idx}/{n_frames} frames ({pct:.0f}%)")

    out.release()
    print(f"  Saved → {video_out}")

cap.release()
print("\nAll done!")
