"""Merge SAM 3D Body hands onto GVHMR SMPL-X body.

Per frame: rigidly align SAM3D upper-body keypoints to the GVHMR SMPL-X joints (Kabsch), map SAM3D hand
keypoints (MHR70) into SMPL-X space anchored at the SMPL-X wrist, then optimise SMPL-X finger pose
(+ optional wrist rotation) over all frames jointly with a temporal smoothness term.
"""
from pathlib import Path

import numpy as np
import torch

# SAM3D MHR70 indices, per finger base->tip (third, second, first, tip)
_R_SAM = {"thumb": [24, 23, 22, 21], "index": [28, 27, 26, 25], "middle": [32, 31, 30, 29],
          "ring": [36, 35, 34, 33], "pinky": [40, 39, 38, 37]}
SAM = {"right": (41, _R_SAM), "left": (62, {k: [i + 21 for i in v] for k, v in _R_SAM.items()})}
# SMPL-X joint indices (55 skeleton joints + vertex-based fingertips at 66..75)
_L_X = {"thumb": [37, 38, 39, 66], "index": [25, 26, 27, 67], "middle": [28, 29, 30, 68],
        "ring": [34, 35, 36, 69], "pinky": [31, 32, 33, 70]}
SMX = {"left": (20, _L_X), "right": (21, {k: [v[0] + 15, v[1] + 15, v[2] + 15, v[3] + 5] for k, v in _L_X.items()})}
FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
# alignment set: shoulders, elbows, hips, wrists
ALIGN_SAM = [5, 6, 7, 8, 9, 10, 62, 41]
ALIGN_X = [16, 17, 18, 19, 1, 2, 20, 21]
WRIST_BP = {"left": slice(57, 60), "right": slice(60, 63)}  # body_pose slots (joint-1)*3


def kabsch(A, B):
    """Rotation R minimising |R A_c - B_c| per frame. A,B: (T,N,3) -> (T,3,3)"""
    Ac, Bc = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    H = np.einsum("tni,tnj->tij", Ac, Bc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(np.einsum("tij,tjk->tik", Vt.transpose(0, 2, 1), U.transpose(0, 2, 1))))
    D = np.tile(np.eye(3), (len(A), 1, 1))
    D[:, 2, 2] = d
    return np.einsum("tij,tjk,tkl->til", Vt.transpose(0, 2, 1), D, U.transpose(0, 2, 1))


def fit(body_npz, hands_npz, out_npz, fps, model_dir, refine_wrist=True, smooth=1.0, iters=250, device="cpu"):
    import smplx

    b = dict(np.load(body_npz))
    h = dict(np.load(hands_npz))
    T = b["body_pose"].shape[0]
    kp, valid = h["kp3d"][:T].astype(np.float64), h["valid"][:T].copy()
    if len(kp) < T:  # pad if SAM3D processed fewer frames
        kp = np.concatenate([kp, np.full((T - len(kp), 70, 3), np.nan)])
        valid = np.concatenate([valid, np.zeros(T - len(valid), bool)])
    valid &= np.isfinite(kp).all((1, 2))
    betas = b["betas"].reshape(-1, b["betas"].shape[-1])[:, :10]
    betas = np.repeat(betas[:1], T, 0) if len(betas) == 1 else betas
    print(f"[merge] {T} frames, SAM3D valid {valid.mean():.0%}")

    model = smplx.create(str(model_dir), model_type="smplx", gender="neutral", use_pca=False,
                         flat_hand_mean=True, num_betas=10, batch_size=T, ext="npz").to(device)
    tt = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
    go, bp, tr, be = tt(b["global_orient"]), tt(b["body_pose"]), tt(b["transl"]), tt(betas)

    with torch.no_grad():
        J0 = model(global_orient=go, body_pose=bp, transl=tr, betas=be).joints.cpu().numpy().astype(np.float64)
    assert J0.shape[1] >= 76, f"unexpected SMPL-X joint count {J0.shape}"

    # per-frame rigid alignment SAM3D -> SMPL-X world
    vi = np.nonzero(valid)[0]
    R = np.tile(np.eye(3), (T, 1, 1))
    R[vi] = kabsch(kp[vi][:, ALIGN_SAM], J0[vi][:, ALIGN_X])
    res = np.linalg.norm(np.einsum("tij,tnj->tni", R[vi], kp[vi][:, ALIGN_SAM] - kp[vi][:, ALIGN_SAM].mean(1, keepdims=True))
                         - (J0[vi][:, ALIGN_X] - J0[vi][:, ALIGN_X].mean(1, keepdims=True)), axis=-1).mean()
    print(f"[merge] upper-body alignment residual {res * 1000:.0f} mm (high => left/right or scale mismatch)")

    targets, idx_x, scales = {}, {}, {}
    for side in ("left", "right"):
        ws, fs = SAM[side]
        wx, fx = SMX[side]
        sam_ids = sum((fs[f] for f in FINGERS), [])
        x_ids = sum((fx[f] for f in FINGERS), [])
        rel = kp[:, sam_ids] - kp[:, [ws]]
        # hand size ratio SMPL-X / SAM3D (median over valid frames, wrist->middle-base + middle chain)
        def chain(P, w, ids):
            pts = np.concatenate([P[:, [w]], P[:, ids]], 1)
            return np.linalg.norm(np.diff(pts, axis=1), axis=-1).sum(1)
        sx = np.median(chain(J0, wx, fx["middle"]))
        ss = np.median(chain(kp[vi], ws, fs["middle"]))
        scales[side] = sx / ss if ss > 0 else 1.0
        tgt = J0[:, [wx]] + scales[side] * np.einsum("tij,tnj->tni", R, rel)
        targets[side], idx_x[side] = np.nan_to_num(tgt), x_ids
    print(f"[merge] hand scale SMPL-X/SAM3D L={scales['left']:.2f} R={scales['right']:.2f}")

    lh = torch.zeros(T, 45, device=device, requires_grad=True)
    rh = torch.zeros(T, 45, device=device, requires_grad=True)
    wrist = bp[:, 57:63].clone().requires_grad_(refine_wrist)
    params = [lh, rh] + ([wrist] if refine_wrist else [])
    opt = torch.optim.Adam(params, lr=0.03)
    w = tt(valid.astype(np.float32))[:, None, None]
    tg = {s: tt(targets[s]) for s in targets}
    for it in range(iters):
        opt.zero_grad()
        bp_full = torch.cat([bp[:, :57], wrist, bp[:, 63:]], 1) if refine_wrist else bp
        J = model(global_orient=go, body_pose=bp_full, transl=tr, betas=be, left_hand_pose=lh, right_hand_pose=rh).joints
        data = sum(((J[:, idx_x[s]] - tg[s]) ** 2 * w).sum(-1).mean() for s in tg) / max(float(w.mean()), 1e-3)
        sm = sum(((p[1:] - p[:-1]) ** 2).mean() for p in params)
        acc = sum(((p[2:] - 2 * p[1:-1] + p[:-2]) ** 2).mean() for p in params)
        prior = 1e-4 * ((lh ** 2).mean() + (rh ** 2).mean())
        wr = ((wrist - bp[:, 57:63]) ** 2).mean() * 1e-3 if refine_wrist else 0
        loss = data + smooth * (1e-3 * sm + 1e-2 * acc) + prior + wr
        loss.backward()
        opt.step()
        if it % 50 == 0 or it == iters - 1:
            err = (torch.sqrt(((J[:, idx_x['left'] + idx_x['right']] - torch.cat([tg['left'], tg['right']], 1)) ** 2).sum(-1))
                   * w[:, :, 0:1].squeeze(-1)).sum() / (w.sum() * 40 + 1e-6)
            print(f"  it {it:4d} loss {loss.item():.6f}  mean finger err {err.item() * 1000:.1f} mm")

    bp_out = bp.clone()
    if refine_wrist:
        bp_out[:, 57:63] = wrist.detach()
    out = dict(global_orient=b["global_orient"], body_pose=bp_out.cpu().numpy(), transl=b["transl"],
               betas=betas[0], left_hand_pose=lh.detach().cpu().numpy(), right_hand_pose=rh.detach().cpu().numpy(),
               jaw_pose=np.zeros((T, 3), np.float32), fps=np.float32(fps), hands_valid=valid,
               up_axis="Y", model_type="smplx", flat_hand_mean=True)
    Path(out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_npz, **out)
    print(f"[merge] -> {out_npz}")
