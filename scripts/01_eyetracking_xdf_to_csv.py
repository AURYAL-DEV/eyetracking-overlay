import pyxdf
import pandas as pd
import numpy as np
import os

# ── Configuration ────────────────────────────────────────────────────────────

XDF_FILE = "data/ET_260226_Dashcams.xdf"

# Output CSV: same prefix as XDF file, suffix _gaze.csv
PREFIX   = os.path.splitext(os.path.basename(XDF_FILE))[0]
OUT_CSV  = f"output/{PREFIX}_Gaze.csv"

# ── 1. Load the XDF File ────────────────────────────────────────────────────

streams, header = pyxdf.load_xdf(XDF_FILE)

print(f"Number of streams: {len(streams)}")
for i, s in enumerate(streams):
    print(f"  Stream {i}: name='{s['info']['name'][0]}', "
          f"type='{s['info']['type'][0]}', "
          f"channels={s['info']['channel_count'][0]}, "
          f"samples={len(s['time_stamps'])}")

# ── 2. Inspect Stream Metadata ───────────────────────────────────────────────

# Select the Gaze stream by type (robust against stream ordering)
gaze_streams = [s for s in streams if s['info']['type'][0] == 'Gaze']
if not gaze_streams:
    raise RuntimeError("No stream with type='Gaze' found in XDF file.")
stream = gaze_streams[0]
info = stream['info']

print("\nStream name:      ", info['name'][0])
print("Stream type:      ", info['type'][0])
print("Channel count:    ", info['channel_count'][0])
print("Nominal srate:    ", info['nominal_srate'][0], "Hz")
print("Sample format:    ", info['channel_format'][0])
print("Total samples:    ", len(stream['time_stamps']))
print("Duration (s):     ", round(stream['time_stamps'][-1] - stream['time_stamps'][0], 2))

# ── 3. Extract Channel Labels ────────────────────────────────────────────────

try:
    channels = info['desc'][0]['channels'][0]['channel']
    channel_labels = [ch['label'][0] for ch in channels]
except (KeyError, TypeError, IndexError):
    n = int(info['channel_count'][0])
    channel_labels = [f"ch_{i}" for i in range(n)]

print("\nChannel labels:")
for i, label in enumerate(channel_labels):
    print(f"  [{i}] {label}")

# ── 4. Build the DataFrame ───────────────────────────────────────────────────

df = pd.DataFrame(stream['time_series'], columns=channel_labels)

# Rename any existing 'timestamp' channel to avoid collision with LSL timestamps
if 'timestamp' in df.columns:
    df.rename(columns={'timestamp': 'timestamp_device'}, inplace=True)

# Insert LSL timestamp and relative time
df.insert(0, 'timestamp', stream['time_stamps'])
df.insert(1, 'time_s', df['timestamp'] - df['timestamp'].iloc[0])

print(f"\nDataFrame shape: {df.shape}")
print(df.head(10).to_string())

# ── 5. Basic Statistics ──────────────────────────────────────────────────────

print("\nBasic statistics:")
print(df.describe().to_string())

# ── 6. Check for Missing / Invalid Data ─────────────────────────────────────

print("\nNaN counts per column:")
print(df.isna().sum().to_string())

# ── 7. Add interpolated gaze columns ────────────────────────────────────────

# NaN-safe mean: if one eye is missing, falls back to the other
df['gaze_x'] = df[['left_gaze_x', 'right_gaze_x']].mean(axis=1)
df['gaze_y'] = df[['left_gaze_y', 'right_gaze_y']].mean(axis=1)

print(f"\nInterpolated gaze coverage: {df['gaze_x'].notna().sum()} / {len(df)} samples with valid position")

# ── 8. Save to CSV ───────────────────────────────────────────────────────────

df.to_csv(OUT_CSV, index=False)
print(f"\nSaved → {OUT_CSV}  ({len(df)} rows × {len(df.columns)} columns)")
