#!/usr/bin/env python3
"""Per-frame SAM 3D Body inference (body+hand decoders) -> MHR70 3D keypoints npz.

Runs INSIDE the comfy-env pixi env of ComfyUI-SAM3DBody (has detectron2/torch/etc):
  envs/ce/.pixi/envs/sam3dbody-nodes/bin/python pipeline/hands_sam3d.py \
      --video shots/X/input/src.mp4 --masks shots/X/masks/png --out shots/X/hands/sam3d.npz
Subject bbox per frame comes from our SAM2/CorridorKey mask (no detector needed).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NODE = ROOT / "tools/ComfyUI/custom_nodes/ComfyUI-SAM3DBody/nodes"
MODEL = ROOT / "models/comfy/sam3dbody"


def bbox_from_mask(m, pad=0.08):
    ys, xs = np.nonzero(m > 127)
    if len(xs) < 50:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = x1 - x0, y1 - y0
    x0, x1 = max(0, x0 - pad * w), min(m.shape[1] - 1, x1 + pad * w)
    y0, y1 = max(0, y0 - pad * h), min(m.shape[0] - 1, y1 + pad * h)
    return np.array([[x0, y0, x1, y1]], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--masks", required=True, help="dir of %%06d.png masks at video resolution")
    ap.add_argument("--out", required=True)
    ap.add_argument("--precision", default="fp32", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--every", type=int, default=1, help="process every Nth frame (rest interpolated later)")
    ap.add_argument("--use-mask", action="store_true", help="also feed mask as prompt (slower, helps occlusion)")
    a = ap.parse_args()

    sys.path.insert(0, str(NODE))
    sys.path.insert(1, str(ROOT / "tools/ComfyUI"))  # real comfy pkg: ops/attention/model_management
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body  # noqa: E402

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.precision]
    model, cfg, _ = load_sam_3d_body(checkpoint_path=str(MODEL / "model.safetensors"),
                                     mhr_path=str(MODEL / "assets/mhr_model.pt"), device="cuda", dtype=dtype)
    model = model.to('cuda').eval()  # loader returns CPU model (ComfyUI ModelPatcher normally moves it)
    est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg, human_detector=None,
                             human_segmentor=None, fov_estimator=None)

    cap = cv2.VideoCapture(a.video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    masks = sorted(Path(a.masks).glob("*.png"))
    kp = np.full((n, 70, 3), np.nan, np.float32)
    hand = np.full((n, 1), np.nan, np.float32)  # resized on first result
    cam_t = np.full((n, 3), np.nan, np.float32)
    focal = np.full((n,), np.nan, np.float32)
    valid = np.zeros(n, bool)
    t0 = time.time()
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % a.every == 0 and i < len(masks):
            m = cv2.imread(str(masks[i]), cv2.IMREAD_GRAYSCALE)
            if m.shape[:2] != frame.shape[:2]:
                m = cv2.resize(m, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_NEAREST)
            bb = bbox_from_mask(m)
            if bb is not None:
                with torch.inference_mode():
                    outs = est.process_one_image(np.ascontiguousarray(frame[..., ::-1]), bboxes=bb, masks=(m[None] > 127) if a.use_mask else None,
                                                 use_mask=a.use_mask, inference_type="full")
                if outs:
                    o = outs[0]
                    k = np.asarray(o["pred_keypoints_3d"], np.float32)[:70]
                    kp[i] = k
                    hp = np.asarray(o.get("hand_pose_params"), np.float32).ravel()
                    if hand.shape[1] != hp.size:
                        hand = np.full((n, hp.size), np.nan, np.float32)
                    hand[i] = hp
                    cam_t[i] = np.asarray(o["pred_cam_t"], np.float32)
                    focal[i] = float(np.asarray(o["focal_length"]).ravel()[0])
                    valid[i] = True
        i += 1
        if i % 25 == 0:
            el = time.time() - t0
            print(f"  [sam3d] {i}/{n} frames  {i / el:.1f} fps  valid={valid[:i].mean():.0%}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, kp3d=kp[:i], hand_pose=hand[:i], cam_t=cam_t[:i], focal=focal[:i], valid=valid[:i],
             every=a.every, format="mhr70")
    print(f"[sam3d] {valid.sum()}/{i} frames with detections -> {a.out}")


if __name__ == "__main__":
    main()
