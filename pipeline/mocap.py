#!/usr/bin/env python3
"""Mocap pipeline CLI. Run via pipeline/run.sh (uses envs/tools python).

  run.sh ingest <shot> <video> [--fps 30] [--max-h 1080] [--chroma]
  run.sh pick   <shot>                         click subject points on frame 0 (L=+, R=-, Enter=save)
  run.sh mask   <shot> [--chunk 120] [--mask-h 512]
  run.sh key    <shot>                         CorridorKey (green/blue screen) using SAM2 mask as hint
  run.sh body   <shot> [--moving-camera] [--focal-mm 0]
  run.sh hands  <shot> [--every 1]
  run.sh merge  <shot> [--no-wrist]
  run.sh export <shot> [--up Y|Z]
  run.sh all    <shot> <video> [...]           ingest -> mask -> (key) -> body -> hands -> merge -> export

Shot layout: shots/<shot>/{input,masks,key,body,hands,merged,export}
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import comfy_api as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SHOTS = ROOT / "shots"
CE_ENVS = ROOT / "envs/ce/.pixi/envs"


def sh(cmd, **kw):
    print("  $", " ".join(map(str, cmd))[:300], flush=True)
    subprocess.run(list(map(str, cmd)), check=True, **kw)


def shot_dir(name):
    d = SHOTS / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def meta(d):
    return json.loads((d / "meta.json").read_text())


def probe(video):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                   "-show_entries", "stream=width,height,r_frame_rate,nb_read_packets",
                                   "-of", "json", str(video)])
    s = json.loads(out)["streams"][0]
    num, den = map(int, s["r_frame_rate"].split("/"))
    return {"width": s["width"], "height": s["height"], "fps": num / den, "frames": int(s["nb_read_packets"])}


# ------------------------------------------------------------------ ingest
def cmd_ingest(a):
    d = shot_dir(a.shot)
    (d / "input").mkdir(exist_ok=True)
    src = Path(a.video).resolve()
    orig = probe(src)
    if not a.fps:  # auto: keep source rate up to 30 (GVHMR is trained at 30fps; never duplicate frames)
        a.fps = round(orig["fps"], 3) if orig["fps"] <= 30.5 else 30
    out = d / "input/src.mp4"
    fpsf = "" if abs(orig["fps"] - a.fps) < 0.01 else f"fps={a.fps},"
    vf = f"{fpsf}scale=-2:'min({a.max_h},ih)':flags=lanczos,format=yuv420p"
    sh(["ffmpeg", "-y", "-v", "error", "-stats", "-i", src, "-vf", vf, "-fps_mode", "cfr", "-r", str(a.fps), "-c:v", "libx264", "-crf", "12",
        "-preset", "slow", "-g", "1" if a.intra else "30", "-an", out])
    m = probe(out)
    m.update(source=str(src), source_probe=orig, chroma=a.chroma, fps=float(a.fps))
    (d / "meta.json").write_text(json.dumps(m, indent=1))
    sh(["ffmpeg", "-y", "-v", "error", "-i", out, "-frames:v", "1", d / "input/first.png"])
    print(f"[ingest] {m['frames']} frames {m['width']}x{m['height']} @ {a.fps}fps -> {out.relative_to(ROOT)}")
    if orig["fps"] < a.fps - 0.5:
        print(f"  !! source {orig['fps']:.2f}fps < target {a.fps}: frames duplicated; prefer shooting ≥30fps")


# ------------------------------------------------------------------ pick
def cmd_pick(a):
    import cv2
    d = shot_dir(a.shot)
    img = cv2.imread(str(d / "input/first.png"))
    pos, neg = [], []
    scale = min(1.0, 1000 / img.shape[0])
    win = "pick subject: L-click=+  R-click=-  u=undo  Enter=save  Esc=cancel"

    def draw():
        v = cv2.resize(img, None, fx=scale, fy=scale)
        for (x, y) in pos:
            cv2.circle(v, (int(x * scale), int(y * scale)), 7, (0, 255, 0), -1)
        for (x, y) in neg:
            cv2.circle(v, (int(x * scale), int(y * scale)), 7, (0, 0, 255), -1)
        cv2.imshow(win, v)

    def on(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pos.append((x / scale, y / scale))
        elif ev == cv2.EVENT_RBUTTONDOWN:
            neg.append((x / scale, y / scale))
        draw()

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on)
    draw()
    while True:
        k = cv2.waitKey(30) & 0xFF
        if k in (13, 10):
            break
        if k == 27:
            return 1
        if k == ord("u"):
            (neg or pos) and (neg.pop() if neg else pos.pop())
            draw()
    cv2.destroyAllWindows()
    if not pos:
        print("no positive points"); return 1
    (d / "prompt.json").write_text(json.dumps({"positive": pos, "negative": neg}, indent=1))
    print(f"[pick] {len(pos)}+ {len(neg)}- points -> prompt.json")


def seed_points_from_mask(m, n=3):
    """Interior points of mask (distance-transform maxima spread vertically) for chunk re-seeding."""
    import cv2
    b = (m > 127).astype(np.uint8)
    if b.sum() < 50:
        return None
    dt = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    ys = np.nonzero(b.any(1))[0]
    pts = []
    for q in np.linspace(0.2, 0.8, n):
        y0 = int(ys[0] + q * (ys[-1] - ys[0]))
        band = dt[max(0, y0 - 5):y0 + 6]
        yy, xx = np.unravel_index(band.argmax(), band.shape)
        if band.max() > 2:
            pts.append((float(xx), float(yy + max(0, y0 - 5))))
    return pts or None


# ------------------------------------------------------------------ mask (SAM2 via ComfyUI, chunked for 8GB)
def cmd_mask(a):
    import cv2
    d = shot_dir(a.shot)
    m = meta(d)
    src = d / "input/src.mp4"
    W, H, N = m["width"], m["height"], m["frames"]
    mh = min(a.mask_h, H)
    mw = int(round(W * mh / H / 2) * 2)
    s = mh / H
    pj = d / "prompt.json"
    if pj.exists():
        p = json.loads(pj.read_text())
        pos = [(x * s, y * s) for x, y in p["positive"]]
        neg = [(x * s, y * s) for x, y in p.get("negative", [])]
    else:
        print("  !! no prompt.json (run: run.sh pick <shot>) — assuming subject at frame centre")
        pos, neg = [(mw / 2, mh * 0.45), (mw / 2, mh * 0.6)], []
    C.ensure_server()
    tmp_prefix = f"mocap_{a.shot}_mask"
    outdir = C.OUTPUT_DIR / "mocap" / a.shot
    shutil.rmtree(outdir, ignore_errors=True)
    png = d / "masks/png"
    shutil.rmtree(png, ignore_errors=True)
    png.mkdir(parents=True)
    start, ci, written = 0, 0, 0
    while start < N:
        cap = min(a.chunk, N - start)
        g = C.Graph()
        vid = g.add("VHS_LoadVideoPath", video=str(src), force_rate=0, custom_width=mw, custom_height=mh,
                    frame_load_cap=cap, skip_first_frames=start, select_every_nth=1)
        model = g.add("DownloadAndLoadSAM2Model", model=a.model, segmentor="video", device="cuda",
                      precision="bf16")
        ps = g.add("PrimitiveString", value=json.dumps([{"x": x, "y": y} for x, y in pos]))
        kw = {}
        if neg:
            kw["coordinates_negative"] = g.add("PrimitiveString",
                                               value=json.dumps([{"x": x, "y": y} for x, y in neg]))[0]
        seg = g.add("Sam2Segmentation", sam2_model=model[0], image=vid[0], keep_model_loaded=False,
                    coordinates_positive=ps[0], **kw)
        img = g.add("MaskToImage", mask=seg[0])
        g.add("SaveImage", images=img[0], filename_prefix=f"mocap/{a.shot}/c{ci:04d}")
        if ci == 0:
            g.save(ROOT / "workflows/comfyui/mask_sam2_chunk.api.json")
        C.run(g, label=f"sam2 chunk {ci} frames {start}-{start + cap - 1}")
        files = sorted(outdir.glob(f"c{ci:04d}_*.png"))
        if len(files) != cap:
            raise RuntimeError(f"chunk {ci}: expected {cap} masks got {len(files)}")
        # keep all frames except the overlapping first frame of later chunks
        last_good = None
        for j, f in enumerate(files):
            mm = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if ci > 0 and j == 0:
                continue
            up = cv2.resize(mm, (W, H), interpolation=cv2.INTER_LINEAR)
            up = np.where(up > 127, 255, 0).astype(np.uint8)
            cv2.imwrite(str(png / f"{written:06d}.png"), up)
            written += 1
            if mm.max() > 127:
                last_good = mm
        if start + cap >= N:
            break
        seeds = seed_points_from_mask(last_good) if last_good is not None else None
        if seeds is None:
            print("  !! subject lost in chunk — re-using previous prompt points")
        else:
            pos, neg = seeds, []
        start += cap - 1  # 1-frame overlap: next chunk's frame 0 is seeded from this chunk's last mask
        ci += 1
    C.free_memory()
    assert written == N, f"wrote {written} masks for {N} frames"
    cover = np.mean([cv2.imread(str(f), 0).mean() > 1 for f in sorted(png.glob("*.png"))[:: max(1, N // 50)]])
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", m["fps"], "-i", png / "%06d.png", "-c:v", "libx264",
        "-crf", "0", "-pix_fmt", "yuv420p", d / "masks/mask.mp4"])
    shutil.copy2(d / "masks/mask.mp4", d / "masks/mask_sam2.mp4")  # kept as CorridorKey hint
    # preview: subject composited over grey (also useful as clean input)
    sh(["ffmpeg", "-y", "-v", "error", "-i", src, "-i", d / "masks/mask.mp4", "-filter_complex",
        "[0:v]format=gbrp[v];[1:v]format=gray,format=gbrp[m];color=gray:s=%dx%d:r=%s,format=gbrp[bg];"
        "[bg][v][m]maskedmerge,format=yuv420p" % (W, H, m["fps"]),
        "-frames:v", str(N), "-c:v", "libx264", "-crf", "18", d / "masks/preview_masked.mp4"])
    print(f"[mask] {written} masks, subject present in {cover:.0%} of sampled frames -> masks/mask.mp4"
          f" (check masks/preview_masked.mp4)")


# ------------------------------------------------------------------ key (CorridorKey, chroma shots)
def cmd_key(a):
    d = shot_dir(a.shot)
    m = meta(d)
    out = d / "key"
    shutil.rmtree(out, ignore_errors=True)
    ck = ROOT / "tools/CorridorKey2.0"
    hint = d / "masks/mask_sam2.mp4"  # never the key output itself (re-run safe)
    if not hint.exists() and (d / "masks/mask.mp4").exists():
        shutil.copy2(d / "masks/mask.mp4", hint)
    cmd = [ROOT / "envs/corridorkey/bin/python", "infer.py", "--input", d / "input/src.mp4", "--output_dir", out,
           "--outputs", "alpha", "fg", "checker"]
    if hint.exists():
        cmd += ["--hint_video", hint, "--hint_quality", str(a.hint_quality)]
    if a.hann_chunk:  # default: CorridorKey auto-picks window/low-VRAM from free GPU memory
        cmd += ["--low_vram", "--hann_chunk", str(a.hann_chunk), "--hann_stride", str(max(1, a.hann_chunk // 2))]
    if a.frames:
        cmd += ["--num_frames", str(a.frames)]
    sh(cmd, cwd=ck, env={**os.environ, "PYTORCH_ALLOC_CONF": "expandable_segments:True"})
    alpha = next(iter(sorted(out.rglob("*alpha*.mp4"))), None) or next(iter(sorted(out.rglob("*alpha*"))))
    print(f"[key] alpha: {alpha}")
    # CorridorKey alpha -> binary mask frames (replaces SAM2 mask for body/hands)
    png = d / "masks/png"
    shutil.rmtree(png, ignore_errors=True)
    png.mkdir(parents=True)
    sh(["ffmpeg", "-y", "-v", "error", "-i", alpha, "-vf", "format=gray,lut=y='if(gt(val,%d),255,0)'" % a.thresh,
        png / "%06d.png"])
    sh(["ffmpeg", "-y", "-v", "error", "-framerate", m["fps"], "-i", png / "%06d.png", "-c:v", "libx264",
        "-crf", "0", "-pix_fmt", "yuv420p", d / "masks/mask.mp4"])
    print("[key] masks/mask.mp4 now from CorridorKey alpha; full-quality alpha/fg kept in key/")


# ------------------------------------------------------------------ body (GVHMR via ComfyUI)
def link_input(path, name):
    dst = C.INPUT_DIR / name
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:  # ComfyUI rejects symlinks leaving input/ -> hardlink, else copy
        os.link(Path(path).resolve(), dst)
    except OSError:
        shutil.copy2(path, dst)
    return name


def cmd_body(a):
    d = shot_dir(a.shot)
    m = meta(d)
    smplx = ROOT / "models/comfy/motion_capture/body_models/smplx/SMPLX_NEUTRAL.npz"
    smpl = ROOT / "models/comfy/motion_capture/body_models/smpl/SMPL_NEUTRAL.npz"
    if not (smplx.exists() and smpl.exists()) and os.environ.get("MOCAP_ALLOW_SMPL_MIRROR") != "1":
        sys.exit("SMPL/SMPL-X body models missing (see manifest smpl-body-models; run scripts/install.sh --only models).\n"
                 "GVHMR node would otherwise fetch them from a 3rd-party mirror; set MOCAP_ALLOW_SMPL_MIRROR=1 to allow.")
    C.ensure_server()
    v = link_input(d / "input/src.mp4", f"mocap_{a.shot}.mp4")
    mk = link_input(d / "masks/mask.mp4", f"mocap_{a.shot}_mask.mp4")
    before = set(C.OUTPUT_DIR.glob("smpl_params*.npz")) | set(C.OUTPUT_DIR.glob("camera_trajectory*.npz"))
    g = C.Graph()
    lv = g.add("LoadVideo", file=v)
    lm = g.add("LoadVideo", file=mk)
    cfg = g.add("LoadGVHMRModels", precision="auto", attention="sdpa", load_dpvo=bool(a.moving_camera and a.dpvo))
    inf = g.add("GVHMRInference", video=lv[0], video_mask=lm[0], config=cfg[0], moving_camera=a.moving_camera,
                focal_length_mm=a.focal_mm, bbox_scale=1.2, vo_method="dpvo" if a.dpvo else "simple_vo",
                chunk_size=a.chunk)
    g.add("SMPLtoBVH", npz_path=inf[0], filename=f"mocap/{a.shot}/body.bvh", fps=int(round(m["fps"])), scale=1.0)
    g.save(ROOT / "workflows/comfyui/gvhmr_body.api.json")
    C.run(g, label="gvhmr")
    C.free_memory()
    new = sorted((set(C.OUTPUT_DIR.glob("smpl_params*.npz")) | set(C.OUTPUT_DIR.glob("camera_trajectory*.npz"))) - before,
                 key=lambda p: p.stat().st_mtime)
    (d / "body").mkdir(exist_ok=True)
    for p in new:
        dst = d / "body" / ("gvhmr_smplx.npz" if p.name.startswith("smpl_params") else "camera.npz")
        shutil.move(p, dst)
    bvh = next(iter(C.OUTPUT_DIR.glob(f"mocap/{a.shot}/body*.bvh")), None) or next(iter(C.OUTPUT_DIR.rglob("body*.bvh")), None)
    if bvh:
        shutil.move(bvh, d / "body/body.bvh")
    z = np.load(d / "body/gvhmr_smplx.npz")
    print(f"[body] {z['body_pose'].shape[0]} frames -> body/gvhmr_smplx.npz" + (" + body.bvh" if bvh else ""))


# ------------------------------------------------------------------ hands (SAM 3D Body standalone in its pixi env)
def cmd_hands(a):
    d = shot_dir(a.shot)
    py = CE_ENVS / "sam3dbody-nodes/bin/python"
    env = dict(os.environ, HOME=str(ROOT / "envs/home"), HF_HOME=str(ROOT / "cache/hf"))
    if C.alive():
        C.free_memory()  # give the GPU to SAM3D (8GB)
    sh([py, ROOT / "pipeline/hands_sam3d.py", "--video", d / "input/src.mp4", "--masks", d / "masks/png",
        "--out", d / "hands/sam3d.npz", "--precision", a.precision, "--every", a.every]
       + (["--use-mask"] if a.use_mask else []), env=env)


# ------------------------------------------------------------------ merge
def cmd_merge(a):
    sys.path.insert(0, str(ROOT / "pipeline"))
    from fit_hands import fit
    d = shot_dir(a.shot)
    out = d / "merged/motion_smplx.npz"
    out.parent.mkdir(exist_ok=True)
    fit(d / "body/gvhmr_smplx.npz", d / "hands/sam3d.npz", out, fps=meta(d)["fps"],
        model_dir=ROOT / "models/comfy/motion_capture/body_models", refine_wrist=not a.no_wrist,
        smooth=a.smooth, iters=a.iters)


# ------------------------------------------------------------------ export (Blender headless)
def cmd_export(a):
    d = shot_dir(a.shot)
    src = d / "merged/motion_smplx.npz"
    if not src.exists():
        src = d / "body/gvhmr_smplx.npz"
        print("  !! no merged hands — exporting body only")
    (d / "export").mkdir(exist_ok=True)
    sh([ROOT / "tools/blender/blender", "-b", "--factory-startup", "-noaudio", "--python-exit-code", "1",
        "--python", ROOT / "pipeline/blender_export.py", "--",
        "--motion", src, "--model", ROOT / "models/comfy/motion_capture/body_models/smplx/SMPLX_NEUTRAL.npz",
        "--out", d / "export" / a.shot, "--fps", meta(d)["fps"], "--up", a.up])


def cmd_all(a):
    cmd_ingest(a)
    cmd_mask(argparse.Namespace(**{**vars(a), "chunk": a.mask_chunk}))
    if a.chroma:
        cmd_key(a)
    cmd_body(argparse.Namespace(**{**vars(a), "chunk": 32}))
    cmd_hands(a)
    cmd_merge(a)
    cmd_export(a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    def p(name, fn, video=False):
        s = sp.add_parser(name)
        s.add_argument("shot")
        if video:
            s.add_argument("video")
        s.set_defaults(fn=fn)
        return s

    def ingest_args(s):
        s.add_argument("--fps", type=float, default=0, help="0=auto (source fps, capped at 30)")
        s.add_argument("--max-h", type=int, default=1080)
        s.add_argument("--chroma", action="store_true", help="green/blue screen shot -> CorridorKey masks")
        s.add_argument("--intra", action="store_true", help="all-intra encode (faster seeking)")

    def mask_args(s, chunk="chunk"):
        s.add_argument(f"--{chunk.replace('_', '-')}", dest=chunk, type=int, default=120)
        s.add_argument("--mask-h", type=int, default=512)
        s.add_argument("--model", default="sam2.1_hiera_base_plus.safetensors")

    def key_args(s):
        s.add_argument("--hint-quality", type=float, default=0.95)
        s.add_argument("--thresh", type=int, default=128)
        s.add_argument("--hann-chunk", type=int, default=0, help="force low-VRAM window (0=auto; OOM -> try 4, 2, 1)")
        s.add_argument("--frames", type=int, default=0, help="test only: key first N frames (mask.mp4 then shorter than video)")

    def body_args(s, chunk=True):
        s.add_argument("--moving-camera", action="store_true")
        s.add_argument("--dpvo", action="store_true")
        s.add_argument("--focal-mm", type=int, default=0, help="35mm-equiv focal length (0=auto)")
        if chunk:
            s.add_argument("--chunk", type=int, default=32)

    def hands_args(s):
        s.add_argument("--every", type=int, default=1)
        s.add_argument("--precision", default="fp32", help="fp32 (bf16 breaks antialiased interpolate in SAM3D)")
        s.add_argument("--use-mask", action="store_true")

    def merge_args(s):
        s.add_argument("--no-wrist", action="store_true", help="keep GVHMR wrist rotation")
        s.add_argument("--smooth", type=float, default=1.0, help="temporal smoothing weight")
        s.add_argument("--iters", type=int, default=250)

    def export_args(s):
        s.add_argument("--up", default="Y", choices=["Y", "Z"], help="FBX up axis (UE/Blender: Z, Unity/Godot: Y)")

    ingest_args(p("ingest", cmd_ingest, True))
    p("pick", cmd_pick)
    mask_args(p("mask", cmd_mask))
    key_args(p("key", cmd_key))
    body_args(p("body", cmd_body))
    hands_args(p("hands", cmd_hands))
    merge_args(p("merge", cmd_merge))
    export_args(p("export", cmd_export))
    s = p("all", cmd_all, True)
    ingest_args(s); mask_args(s, "mask_chunk"); key_args(s); body_args(s, chunk=False); hands_args(s)
    merge_args(s); export_args(s)
    a = ap.parse_args()
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
