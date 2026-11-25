# shellcheck shell=bash
# Shared helpers. Source from scripts: . "$(dirname "$0")/lib/common.sh"
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export ROOT
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/cache/uv}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$ROOT/cache/python}"
export HF_HOME="${HF_HOME:-$ROOT/cache/hf}"
export COMFY_ENV_ROOT="${COMFY_ENV_ROOT:-$ROOT/envs/ce}"   # comfy-env pixi workspace
export UV_LINK_MODE="${UV_LINK_MODE:-clone}"           # reflink on btrfs/xfs, falls back to copy
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-$ROOT/cache/pixi}"
RUAMEL_VER=0.19.1
HFHUB_VER=1.4.0

c_info() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
c_ok()   { printf '\033[1;32m ok\033[0m %s\n' "$*"; }
c_warn() { printf '\033[1;33m !!\033[0m %s\n' "$*" >&2; }
c_err()  { printf '\033[1;31mERR\033[0m %s\n' "$*" >&2; }
die()    { c_err "$*"; exit 1; }

# manifest query helper (works before any env exists)
mf() {
  uv run -q --no-project --python 3.12 --with "ruamel.yaml==$RUAMEL_VER" \
    python -I "$ROOT/scripts/lib/manifest.py" "$@"
}
fetchpy() {
  uv run -q --no-project --python 3.12 --with "ruamel.yaml==$RUAMEL_VER" --with "huggingface_hub[hf_xet]==$HFHUB_VER" \
    python -I "$ROOT/scripts/lib/fetch.py" "$@"
}

# git checkout <repo> at <ref> into <dest> (idempotent)
git_pin() {
  local repo=$1 ref=$2 dest=$3
  if [[ ! -d $dest/.git ]]; then
    mkdir -p "$(dirname "$dest")"
    git init -q "$dest"
    git -C "$dest" remote add origin "$repo"
  fi
  if [[ "$(git -C "$dest" rev-parse HEAD 2>/dev/null)" != "$ref" ]]; then
    git -C "$dest" fetch -q --depth 1 origin "$ref" 2>/dev/null || git -C "$dest" fetch -q origin
    git -C "$dest" -c advice.detachedHead=false checkout -q --force "$ref"
  fi
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$ref" ]] || die "pin failed $dest"
}

# driver check: echo major version
driver_version() { nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1; }
vram_gb() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{print int($1/1024)}'; }
