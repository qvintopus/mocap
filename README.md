# mocap — video → masked subject → body + hands motion → Blender / FBX

Reproducible, version-pinned monocular mocap stack. Everything installed is pinned in `manifest.yaml`
(git SHAs, HF revisions, sha256, hashed pip/pixi locks). Same manifest drives native venvs and Docker.

```
video ─ingest─► CFR mp4 ─mask─► SAM2 (ComfyUI)  ─┐                  ┌─► GVHMR body (ComfyUI)  ─┐
                         └key─► CorridorKey 2.0 ─┴─► subject mask ──┤                          ├─merge─► SMPL-X npz ─export─► .blend/.fbx/.bvh
                                (green/blue screen)                 └─► SAM 3D Body hands ─────┘
```

## Quick start
```bash
scripts/install.sh                 # native uv venvs (recommended for GPU perf)
#   or: scripts/install.sh --mode docker   (then see docker/compose.yaml header)
# one-time gated step: SMPL/SMPL-X files -> secrets/body_models (see secrets/README.md), then:
scripts/install.sh --only models

pipeline/run.sh ingest myshot ~/Videos/take01.mp4
pipeline/run.sh pick   myshot      # click subject (L=+, R=-), Enter
pipeline/run.sh mask   myshot      # -> shots/myshot/masks/{mask.mp4,preview_masked.mp4}
pipeline/run.sh body   myshot      # GVHMR -> body/gvhmr_smplx.npz + body.bvh
pipeline/run.sh hands  myshot      # SAM 3D Body per frame -> hands/sam3d.npz
pipeline/run.sh merge  myshot      # fit SMPL-X fingers/wrists -> merged/motion_smplx.npz
pipeline/run.sh export myshot      # Blender -> export/myshot.{blend,fbx,bvh}
# optional `key` after `mask`: CorridorKey refines SAM2 mask (green screen best, works on normal bg too)
pipeline/run.sh comfy              # ComfyUI GUI on :8188 (workflows saved to workflows/comfyui/*.api.json)
```

## Maintenance
| | |
|---|---|
| `scripts/update.sh` | interactive menu: checks components/models/Blender/pip envs vs upstream, shows changelog + risk, applies selected, verifies, auto-reverts on failure, commits + tags `env-YYYYMMDD-N` |
| `scripts/update.sh --check` | report only (exit 10 = updates available) |
| `scripts/update.sh --rollback env-…` | restore a snapshot + reinstall |
| `scripts/verify.sh [--comfy]` | pins, CUDA in every env, model sha256, ComfyUI node registry |
| `scripts/install.sh --relock` | re-resolve pip locks from `reqs/*.in` |

New machine / user: clone repo → `scripts/install.sh` → drop SMPL files → `--only models`. Result is byte-identical
(git SHAs + `--generate-hashes` pip locks + `locks/ce/pixi.lock` for the comfy-env node envs + sha256 on weights).

## Layout
`manifest.yaml` source of truth · `locks/` pip + pixi locks · `reqs/` lock inputs · `scripts/` install/update/verify ·
`pipeline/` stages · `docs/` capture + multi-view guides · gitignored: `envs/ tools/ models/ cache/ shots/ secrets/`.
Everything (uv cache, python, pixi, HF cache, comfy-env HOME) stays inside this folder.

## Hardware notes (8 GB VRAM)
Stages run as separate processes; ComfyUI models are unloaded between stages. SAM2 runs in 120-frame chunks at 512 px
(re-seeded from previous chunk's mask). SAM 3D Body runs fp32 (~1.2 fps on RTX 3070 Ti; `--every 2` halves time,
merge interpolates). CorridorKey auto-picks window from free VRAM (OOM → `key --hann-chunk 4|2|1`; close GPU-heavy apps).

See `docs/CAPTURE_GUIDE.md`, `docs/MULTIVIEW.md`, `docs/LICENSES.md`.
