"""Blender headless: SMPL-X motion npz -> rigged SMPL-X mesh + armature animation -> .blend / .fbx / .bvh

  blender -b --factory-startup --python pipeline/blender_export.py -- \
      --motion merged/motion_smplx.npz --model SMPLX_NEUTRAL.npz --out export/shot --fps 30 --up Y

Builds the rig directly from the SMPL-X model file (no add-on needed). Bones have identity rest orientation
in SMPL space so SMPL local axis-angle rotations map 1:1 onto pose-bone quaternions. A 'root' bone at the
origin parents 'pelvis' (engine-friendly root motion).
"""
import argparse
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion

NAMES = ["pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
         "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
         "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "jaw",
         "left_eye_smplhf", "right_eye_smplhf"]
for side in ("left", "right"):
    for f in ("index", "middle", "pinky", "ring", "thumb"):
        NAMES += [f"{side}_{f}{i}" for i in (1, 2, 3)]
assert len(NAMES) == 55


def aa_to_quat(aa):
    ang = float(np.linalg.norm(aa))
    if ang < 1e-8:
        return Quaternion((1, 0, 0, 0))
    return Quaternion(tuple(aa / ang), ang)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--motion", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output path prefix (no extension)")
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--up", default="Y")
    ap.add_argument("--no-mesh", action="store_true")
    a = ap.parse_args(argv)

    mot = np.load(a.motion, allow_pickle=True)
    mdl = np.load(a.model, allow_pickle=True)
    T = mot["body_pose"].shape[0]
    betas = np.asarray(mot["betas"]).reshape(-1)[:10]
    v = mdl["v_template"] + np.einsum("vcb,b->vc", mdl["shapedirs"][:, :, :10], betas)
    J = mdl["J_regressor"] @ v  # (55,3)
    parents = mdl["kintree_table"][0].astype(int)
    parents[0] = -1

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scn = bpy.context.scene
    scn.render.fps = int(round(a.fps))
    scn.frame_start, scn.frame_end = 0, T - 1

    arm_data = bpy.data.armatures.new("SMPLX_rig")
    arm = bpy.data.objects.new("SMPLX", arm_data)
    scn.collection.objects.link(arm)
    arm.matrix_world = Matrix.Rotation(math.radians(90), 4, "X")  # SMPL Y-up -> Blender Z-up
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    root = eb.new("root")
    root.head, root.tail = (0, 0, 0), (0, 0.1, 0)
    bones = []
    for i, n in enumerate(NAMES):
        b = eb.new(n)
        L = 0.02 if i >= 22 else 0.06
        b.head = tuple(J[i])
        b.tail = tuple(J[i] + np.array([0, L, 0]))  # +Y, roll 0 => identity rest orientation
        b.roll = 0.0
        bones.append(b)
    for i, b in enumerate(bones):
        b.parent = root if parents[i] < 0 else bones[parents[i]]
        b.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")

    if not a.no_mesh:
        me = bpy.data.meshes.new("SMPLX_mesh")
        me.from_pydata([tuple(x) for x in v], [], [tuple(f) for f in mdl["f"].astype(int)])
        me.update()
        for p in me.polygons:
            p.use_smooth = True
        mo = bpy.data.objects.new("SMPLX_body", me)
        scn.collection.objects.link(mo)
        mo.parent = arm
        W = mdl["weights"]
        for j, n in enumerate(NAMES):
            vg = mo.vertex_groups.new(name=n)
            idx = np.nonzero(W[:, j] > 1e-4)[0]
            for vi in idx:
                vg.add([int(vi)], float(W[vi, j]), "REPLACE")
        mod = mo.modifiers.new("Armature", "ARMATURE")
        mod.object = arm

    # ---- animation
    go, bp, tr = mot["global_orient"], mot["body_pose"], mot["transl"]
    lh = mot["left_hand_pose"] if "left_hand_pose" in mot.files else np.zeros((T, 45))
    rh = mot["right_hand_pose"] if "right_hand_pose" in mot.files else np.zeros((T, 45))
    jaw = mot["jaw_pose"] if "jaw_pose" in mot.files else np.zeros((T, 3))
    full = np.concatenate([go.reshape(T, 1, 3), bp.reshape(T, 21, 3), jaw.reshape(T, 1, 3), np.zeros((T, 2, 3)),
                           lh.reshape(T, 15, 3), rh.reshape(T, 15, 3)], 1)  # (T,55,3)
    pb = arm.pose.bones
    for n in NAMES:
        pb[n].rotation_mode = "QUATERNION"
    arm.animation_data_create()
    arm.animation_data.action = bpy.data.actions.new("mocap")
    for t in range(T):
        for i, n in enumerate(NAMES):
            pb[n].rotation_quaternion = aa_to_quat(full[t, i])
            pb[n].keyframe_insert("rotation_quaternion", frame=t)
        pb["pelvis"].location = tuple(tr[t])
        pb["pelvis"].keyframe_insert("location", frame=t)
        if t % 100 == 0:
            print(f"  keyed {t}/{T}", flush=True)

    bpy.ops.wm.save_as_mainfile(filepath=a.out + ".blend")
    bpy.ops.export_scene.fbx(filepath=a.out + ".fbx", use_selection=False, add_leaf_bones=False,
                             bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False,
                             bake_anim_simplify_factor=0.0, axis_up=a.up, axis_forward="-Z" if a.up == "Y" else "Y",
                             primary_bone_axis="Y", secondary_bone_axis="X", armature_nodetype="NULL",
                             mesh_smooth_type="FACE")
    try:
        bpy.context.view_layer.objects.active = arm
        bpy.ops.export_anim.bvh(filepath=a.out + ".bvh", frame_start=0, frame_end=T - 1, rotate_mode="NATIVE",
                                root_transform_only=True)
        bvh = " + .bvh"
    except Exception as e:  # BVH exporter may be an extension in newer Blender
        bvh = f" (bvh skipped: {e.__class__.__name__})"
    print(f"[export] {T} frames -> {a.out}.blend + .fbx{bvh}")


main()
