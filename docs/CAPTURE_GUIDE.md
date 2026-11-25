# Capture guide (single camera)

Quality of the result is decided at capture. Checklist:

**Camera**
- Locked-off tripod (static camera = no visual-odometry error). Handheld → `body --moving-camera`.
- 30 fps minimum; 60 fps is fine (ingest keeps ≤30 → frames resampled to 30 for GVHMR; hands benefit from sharper frames).
- **Shutter ≥ 1/250 s** (1/500 for fast hand motion). Motion blur kills finger detection. Add light rather than lowering shutter.
- 1080p or 4K. Lock exposure, focus, white balance. Disable stabilization (warps geometry).
- Lens: 24–35 mm equiv., avoid wide-angle distortion. If known, pass `body --focal-mm <35mm-equiv>`.
- Camera at ~chest height, 3–5 m away, whole body in frame **at all times** incl. feet and raised hands, ~10% margin.

**Subject**
- Fitted clothing, contrasting with background; sleeves short or tight (wrists visible). No gloves.
- Start every take with 1–2 s **T-pose / A-pose facing camera**, hands open, fingers spread (calibration + easy first-frame pick).
- Keep hands facing camera when finger detail matters; hands behind body/occluded = interpolated.
- One person in frame ideally; others are OK if you mask the subject (`pick` negative points on them).

**Scene**
- Even, soft lighting; avoid hard shadows on floor and backlight.
- Plain background helps SAM2; for green/blue screen: evenly lit screen, subject ≥1.5 m in front, no green clothing,
  ingest with `--chroma` and run `key` (CorridorKey) after `mask`.
- Visible flat floor (GVHMR estimates gravity/ground from body; feet contacts matter).

**Files**
- Keep the original files; `ingest` makes a normalized copy. Name takes `shotname_take##`.
