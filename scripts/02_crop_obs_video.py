import subprocess
import json
import sys

# ── Configuration ─────────────────────────────────────────────────────────────

VIDEO_IN  = "data/ET_260226_Dashcams.mp4"
VIDEO_OUT = "output/ET_260226_Dashcams_Crop.mp4"

# Time trim (seconds into the raw OBS recording).
# T_START is required — the point where the interesting content begins.
# T_END is optional — set to None to go until the end of the recording.
T_START = 26     # seconds — when the interesting content begins
T_END   = None   # seconds — when it ends (None = end of recording)

# Crop rectangle in original frame coordinates (2560×721)
# Derived from visual inspection of OBS recording screenshot
CROP_X = 1365   # left edge of video player
CROP_Y = 0      # top edge
CROP_W = 1135   # width  (right edge = x=2400)
CROP_H = 640    # height (above the timestamp bar at bottom)

# ── Helpers ───────────────────────────────────────────────────────────────────

def probe_video(path):
    """Return a dict with width, height, fps, codec for the first video stream."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,codec_name",
        "-of", "json",
        path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ffprobe error:\n{result.stderr}", file=sys.stderr)
        sys.exit(1)
    data = json.loads(result.stdout)
    s = data["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    fps = round(int(num) / int(den), 3)
    return {
        "width":   s["width"],
        "height":  s["height"],
        "fps":     fps,
        "codec":   s["codec_name"],
    }

# ── 1. Probe input ────────────────────────────────────────────────────────────

print(f"Probing input: {VIDEO_IN} …")
info = probe_video(VIDEO_IN)
print(f"  Resolution : {info['width']}×{info['height']}")
print(f"  FPS        : {info['fps']}")
print(f"  Codec      : {info['codec']}")

# ── 2. Run ffmpeg: trim + crop ────────────────────────────────────────────────

crop_filter = f"crop={CROP_W}:{CROP_H}:{CROP_X}:{CROP_Y}"
print(f"\nCrop filter : {crop_filter}")
print(f"Time range  : {T_START}s → {T_END or 'end'}")
print(f"\nRendering {VIDEO_OUT} …")

cmd = [
    "ffmpeg", "-y",
    "-ss", str(T_START),
]
if T_END is not None:
    cmd += ["-to", str(T_END)]
cmd += [
    "-i", VIDEO_IN,
    "-vf", crop_filter,
    "-c:v", "libx264",
    "-preset", "fast",
    "-crf", "18",
    "-an",
    VIDEO_OUT,
]

result = subprocess.run(cmd)
if result.returncode != 0:
    print("ffmpeg failed.", file=sys.stderr)
    sys.exit(1)

# ── 3. Verify output ──────────────────────────────────────────────────────────

print(f"\nVerifying output …")
out_info = probe_video(VIDEO_OUT)
print(f"  Resolution : {out_info['width']}×{out_info['height']}")
print(f"  FPS        : {out_info['fps']}")

# Also get duration via format probe
dur_cmd = [
    "ffprobe", "-v", "error",
    "-show_entries", "format=duration",
    "-of", "json",
    VIDEO_OUT,
]
dur_result = subprocess.run(dur_cmd, capture_output=True, text=True)
dur_data = json.loads(dur_result.stdout)
duration = float(dur_data["format"]["duration"])
print(f"  Duration   : {duration:.1f}s")

print(f"\nDone! Saved to: {VIDEO_OUT}")
