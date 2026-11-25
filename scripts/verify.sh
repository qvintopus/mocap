#!/usr/bin/env bash
# Smoke tests: pins match manifest, envs import torch+CUDA, models present+sha256, ComfyUI nodes load.
#   scripts/verify.sh [--quick] [--comfy]   (--comfy boots headless ComfyUI and checks node registry)
. "$(dirname "$0")/lib/common.sh"
QUICK=0 COMFY=0
for a in "$@"; do case $a in --quick) QUICK=1 ;; --comfy) COMFY=1 ;; esac; done
fail=0; bad() { c_err "$*"; fail=1; }

c_info "component pins"
while IFS=$'\t' read -r name kind repo ref track dest env ce; do
  if [[ ! -d $ROOT/$dest/.git ]]; then bad "$name not installed"; continue; fi
  head=$(git -C "$ROOT/$dest" rev-parse HEAD)
  [[ $head == "$ref" ]] && c_ok "$name ${ref:0:10}" || bad "$name at ${head:0:10}, manifest ${ref:0:10}"
  [[ -z $(git -C "$ROOT/$dest" status --porcelain --untracked-files=no | grep -v " models/") ]] || c_warn "$name has local modifications"
done < <(mf components)

c_info "python envs"
while IFS=$'\t' read -r ename py req lock tb; do
  p="$ROOT/envs/$ename/bin/python"
  [[ -x $p ]] || { bad "env $ename missing"; continue; }
  out=$("$p" -c 'import torch,sys;print(sys.version.split()[0],torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")' 2>&1) \
    && c_ok "$ename: $out" || bad "$ename torch import failed: $out"
  if (( ! QUICK )); then
    uv pip sync --dry-run --python "$p" --torch-backend "$tb" "$ROOT/$lock" 2>&1 | grep -q "Would make no changes" \
      && c_ok "$ename matches $lock" || c_warn "$ename drifted from $lock"
  fi
done < <(mf envs)

if [[ -d $COMFY_ENV_ROOT/.pixi/envs ]]; then
  c_info "comfy-env isolated envs"
  for e in "$COMFY_ENV_ROOT"/.pixi/envs/*/; do
    py="$e/bin/python"; [[ -x $py ]] || continue
    out=$("$py" -c 'import torch;print(torch.__version__,torch.cuda.is_available())' 2>&1 | tail -1) && c_ok "$(basename "$e"): $out" || bad "$(basename "$e"): $out"
  done
fi

c_info "models"
fetchpy --verify-only || c_warn "models incomplete"

[[ -x $ROOT/tools/blender/blender ]] && c_ok "$("$ROOT/tools/blender/blender" --version 2>/dev/null | head -1)" || bad "blender missing"

if (( COMFY )); then
  c_info "booting headless ComfyUI to check node registry"
  port=8199
  HOME="$ROOT/envs/home" "$ROOT/envs/comfy/bin/python" "$ROOT/tools/ComfyUI/main.py" --listen 127.0.0.1 --port $port \
    --disable-auto-launch >"$ROOT/cache/verify-comfy.log" 2>&1 & pid=$!
  trap 'kill $pid 2>/dev/null' EXIT
  for _ in $(seq 1 180); do curl -sf "http://127.0.0.1:$port/system_stats" >/dev/null && break; sleep 2; done
  info=$(curl -sf "http://127.0.0.1:$port/object_info") || { bad "ComfyUI didn't start (cache/verify-comfy.log)"; exit 1; }
  for n in GVHMRInference LoadGVHMRModels SMPLtoBVH LoadSAM3DBodyModel SAM3DBodyProcess Sam2Segmentation DownloadAndLoadSAM2Model VHS_LoadVideo; do
    grep -q "\"$n\"" <<< "$info" && c_ok "node $n" || bad "node $n not registered"
  done
  grep -i "import failed\|IMPORT FAILED" "$ROOT/cache/verify-comfy.log" && bad "some custom nodes failed to import"
fi
exit $fail
