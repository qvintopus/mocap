# Multi-camera capture — how to prepare footage

Current pipeline is monocular per video. Multi-view improves occluded hands/limbs and depth. Plan:
phase 1 = run each view separately + pick/fuse best (works today); phase 2 = calibrated triangulation fusion
(EasyMocap-style), added once your test footage exists.

## Hardware / setup
- **2–4 identical cameras** (same model, lens, settings). Different phones = OK but match fps & resolution.
- Same **fps (exact, e.g. 29.97 everywhere), resolution, shutter (≥1/250), exposure, WB**; disable stabilization.
- Placement: around the subject at 60–90° spacing (front, front-left, front-right, side), chest height, 3–5 m,
  full body in every view. Hands-critical takes: one camera close-ish (2–3 m) front.
- Tripods, never move cameras within a session. If moved → recalibrate.

## Sync (pick one, best first)
1. Genlock / timecode (pro cams) or a multi-cam app with shared clock.
2. **Clap + flash**: at the start (and end) of each take, clap sharply in view of all cameras while
   flashing a phone light → audio peak + visual frame used to align (pipeline will auto-align on audio peak).
3. Keep audio recording ON in all cameras (needed for 2).

## Calibration (needed for phase 2 fusion)
- Print a **ChArUco board** (e.g. 5×7, 40 mm squares, A3, mounted flat on card).
- Per session, before takes: record a 30–60 s clip in all cameras simultaneously, slowly moving the board through the
  shared volume at different angles/heights (intrinsics + extrinsics).
- Also record 5 s of empty scene (background reference) and the subject in T-pose at the capture centre.

## Folder layout
```
shots/<take>/
  cam1/raw.mp4  cam2/raw.mp4  cam3/raw.mp4      # original files, untouched
  calib/cam1.mp4 calib/cam2.mp4 ...              # ChArUco clip per camera (same session)
  notes.txt                                      # camera positions, lens, fps, anything odd
```
Ingest each view as its own shot for now: `pipeline/run.sh ingest <take>_cam1 shots/<take>/cam1/raw.mp4` etc.

## What phase 2 will add
`sync` (audio cross-correlation offset per camera) → `calib` (ChArUco intrinsics/extrinsics) → per-view 2D keypoints
(SAM3D / ViTPose) → multi-view triangulation + SMPL-X fit (body + hands) → same `merge/export` outputs.
