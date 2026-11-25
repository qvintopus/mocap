#!/usr/bin/env bash
# Reproducible installer. Reads manifest.yaml + locks/ and builds everything.
#
#   scripts/install.sh [--mode venv|docker] [--only NAME[,NAME]] [--relock] [--skip-models] [--yes]
#
#   --mode venv     (default) native uv venvs in envs/  (best GPU perf, no container overhead)
#   --mode docker   build docker image (docker/Dockerfile) that runs this same script inside
#   --only          limit to components/envs/models (e.g. --only ComfyUI-MotionCapture,comfy)
#   --relock        re-resolve pip locks from reqs/*.in (otherwise locks are synced exactly)
#   --skip-models   don't download weights
#   --yes           non-interactive (auto-pin newly discovered node deps)
. "$(dirname "$0")/lib/common.sh"

MODE=venv ONLY="" RELOCK=0 SKIP_MODELS=0 YES=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --mode) MODE=$2; shift ;;
    --only) ONLY=$2; shift ;;
    --relock) RELOCK=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --yes|-y) YES=1 ;;
    -h|--help) sed -n 2,13p "$0"; exit 0 ;;
    *) die "unknown arg $1" ;;
  esac; shift
done
want() { [[ -z $ONLY ]] || [[ ",$ONLY," == *",$1,"* ]]; }

# Isolated HOME for comfy-env/pixi/ComfyUI so nothing leaks into the user's ~ (pixi lives at $HOME/.pixi)
export MOCAP_HOME="$ROOT/envs/home"

# ---------------------------------------------------------------- docker mode
if [[ $MODE == docker ]]; then
  command -v docker >/dev/null || die "docker missing"
  docker info 2>/dev/null | grep -qi nvidia || c_warn "docker runtime 'nvidia' not listed — install nvidia-container-toolkit + 'nvidia-ctk runtime configure'"
  c_info "building image mocap:$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo dev)"
  docker compose -f "$ROOT/docker/compose.yaml" build
  c_ok "image built. Models/secrets/shots are volumes -> run: docker compose -f docker/compose.yaml run --rm mocap scripts/install.sh --only models"
  exit 0
fi

# ---------------------------------------------------------------- preflight
c_info "preflight"
command -v uv >/dev/null || die "uv missing: curl -LsSf https://astral.sh/uv/install.sh | sh"
command -v git >/dev/null || die "git missing"
command -v ffmpeg >/dev/null || c_warn "ffmpeg not on PATH (needed by pipeline + CorridorKey)"
if command -v nvidia-smi >/dev/null; then
  drv=$(driver_version); vr=$(vram_gb)
  min_drv=$(mf get system.min_driver)
  [[ $(printf '%s\n%s\n' "$min_drv" "$drv" | sort -V | head -1) == "$min_drv" ]] || die "driver $drv < $min_drv"
  c_ok "GPU driver $drv, VRAM ${vr}GB"
  (( vr >= $(mf get system.min_vram_gb) )) || c_warn "low VRAM — use --lowvram/low_vram flags"
  (( vr <= 8 )) && c_warn "≤8GB VRAM: pipeline runs stages sequentially with low-VRAM options (default in pipeline/run.sh)"
else
  c_warn "nvidia-smi not found (CPU only? GPU passthrough missing in container?)"
fi
avail=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc 0-9)
(( avail > 60 )) || c_warn "only ${avail}GB free; full install ~40-60GB"
mkdir -p "$ROOT"/{envs,tools,models/comfy,cache,shots,locks/ce} "$MOCAP_HOME"

# ---------------------------------------------------------------- pixi (pinned, isolated HOME)
pixi_ver=$(mf get system.pixi)
pixi_bin="$MOCAP_HOME/.pixi/bin/pixi"
if [[ ! -x $pixi_bin ]] || [[ "$("$pixi_bin" --version | awk '{print "v"$2}')" != "$pixi_ver" ]]; then
  c_info "pixi $pixi_ver"
  mkdir -p "$(dirname "$pixi_bin")"
  curl -fsSL "https://github.com/prefix-dev/pixi/releases/download/$pixi_ver/pixi-x86_64-unknown-linux-musl" -o "$pixi_bin"
  chmod +x "$pixi_bin"
fi

# ---------------------------------------------------------------- components
c_info "components"
while IFS=$'\t' read -r name kind repo ref track dest env ce; do
  want "$name" || [[ -n $ONLY && $ONLY == *"$env"* ]] || continue
  git_pin "$repo" "$ref" "$ROOT/$dest"
  c_ok "$name @ ${ref:0:10}"
done < <(mf components)

# discover node deps pulled by comfy-env [node_reqs] that aren't pinned yet
cn="$ROOT/tools/ComfyUI/custom_nodes"
if [[ -d $cn ]]; then
  while :; do
    missing=$(mf scan-node-reqs "$cn")
    [[ -z $missing ]] && break
    while IFS=$'\t' read -r dep url by; do
      sha=$(git ls-remote "$url" HEAD | cut -f1)
      c_warn "unpinned node dep $dep (needed by $by) -> $url @ ${sha:0:10}"
      if (( YES )) || { read -rp "    pin into manifest? [Y/n] " a; [[ ${a:-y} == [Yy]* ]]; }; then
        mf add-node "$dep" "$url" "$sha" "dep of $by"
        git_pin "$url" "$sha" "$cn/$dep"
      else
        die "refusing to let comfy-env clone unpinned $dep"
      fi
    done <<< "$missing"
  done
fi

# ComfyUI models dir -> repo-level models/comfy (weights live outside the tool checkout)
if [[ -d $ROOT/tools/ComfyUI ]]; then
  m="$ROOT/tools/ComfyUI/models"
  if [[ ! -L $m ]]; then
    [[ -d $m ]] && cp -rn "$m"/. "$ROOT/models/comfy/" && rm -rf "$m"
    ln -s ../../models/comfy "$m"
  fi
fi

# ---------------------------------------------------------------- python envs
cuda=$(mf get system.cuda_wheel)
while IFS=$'\t' read -r ename py req lock tb; do
  want "$ename" || continue
  c_info "env $ename (python $py, torch $tb)"
  uv python install -q "$py"
  [[ -x $ROOT/envs/$ename/bin/python ]] || uv venv -q --python "$py" "$ROOT/envs/$ename"
  if (( RELOCK )) || [[ ! -s $ROOT/$lock ]]; then
    c_info "  resolving $req -> $lock"
    (cd "$ROOT/reqs" && uv pip compile -q --python "$ROOT/envs/$ename/bin/python" \
        --torch-backend "$tb" --generate-hashes --emit-index-url \
        --custom-compile-command "scripts/install.sh --relock" \
        "$(basename "$req")" -o "$ROOT/$lock")
  fi
  uv pip sync -q --python "$ROOT/envs/$ename/bin/python" --torch-backend "$tb" "$ROOT/$lock"
  c_ok "env $ename synced ($(grep -c '==' "$ROOT/$lock") pkgs)"
done < <(mf envs)

# ---------------------------------------------------------------- comfy-env isolated node envs
if [[ -d $cn ]] && { [[ -z $ONLY ]] || [[ $ONLY == *comfy* ]] || [[ $ONLY == *ComfyUI-* ]]; }; then
  mkdir -p "$COMFY_ENV_ROOT"
  # restore pinned pixi workspace lock (pixi re-solves only if pixi.toml inputs changed)
  [[ -s $ROOT/locks/ce/pixi.lock ]] && cp "$ROOT/locks/ce/pixi.lock" "$COMFY_ENV_ROOT/pixi.lock"
  for d in "$cn"/*/; do
    [[ -f $d/install.py ]] && grep -q comfy_env "$d/install.py" || continue
    c_info "comfy-env install: $(basename "$d")"
    (cd "$d" && HOME="$MOCAP_HOME" "$ROOT/envs/comfy/bin/python" install.py) || die "install.py failed in $d (log: $COMFY_ENV_ROOT/install.log)"
    break   # one run builds the whole shared workspace for all discovered node configs
  done
  for f in pixi.toml pixi.lock; do [[ -f $COMFY_ENV_ROOT/$f ]] && cp "$COMFY_ENV_ROOT/$f" "$ROOT/locks/ce/$f"; done
  # also run remaining install.py (asset copy / prestartup) — fast, hash-skips the workspace
  for d in "$cn"/*/; do
    [[ -f $d/install.py ]] && grep -q comfy_env "$d/install.py" || continue
    (cd "$d" && HOME="$MOCAP_HOME" "$ROOT/envs/comfy/bin/python" install.py >/dev/null) || c_warn "install.py $(basename "$d") non-zero"
  done
  c_ok "comfy-env workspace -> $COMFY_ENV_ROOT (lock saved to locks/ce/)"
fi

# ---------------------------------------------------------------- Blender (pinned portable)
if want blender || [[ -z $ONLY ]]; then
  bv=$(mf get system.blender.version); bdest="$ROOT/$(mf get system.blender.dest)"
  if [[ ! -x $bdest/blender ]] || ! "$bdest/blender" --version 2>/dev/null | grep -q "Blender $bv"; then
    c_info "Blender $bv"
    tb="$ROOT/cache/blender-$bv.tar.xz"
    [[ -f $tb ]] || curl -fL --progress-bar "$(mf get system.blender.url)" -o "$tb"
    echo "$(mf get system.blender.sha256)  $tb" | sha256sum -c --quiet || { rm -f "$tb"; die "blender sha256 mismatch"; }
    rm -rf "$bdest"; mkdir -p "$bdest"
    tar -xJf "$tb" -C "$bdest" --strip-components=1
  fi
  c_ok "Blender $bv"
fi

# ---------------------------------------------------------------- models
if (( ! SKIP_MODELS )) && { [[ -z $ONLY ]] || [[ $ONLY == *models* ]]; }; then
  c_info "models"
  sm="$ROOT/secrets/body_models/smpl"
  if compgen -G "$sm/*.pkl" >/dev/null || compgen -G "$sm/SMPL_*.npz" >/dev/null; then
    "$ROOT/envs/tools/bin/python" "$ROOT/scripts/convert_smpl_pkl.py" "$sm" "$ROOT/models/comfy/motion_capture/body_models/smpl" \
      || c_warn "SMPL pkl conversion failed"
  fi
  fetchpy --record || c_warn "some models missing (gated ones need manual step above)"
fi

c_info "verify"
"$ROOT/scripts/verify.sh" --quick || c_warn "verify reported problems"
c_ok "install done. Start ComfyUI: pipeline/run.sh comfy   |  run shot: pipeline/run.sh shot <name>"
