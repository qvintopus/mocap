#!/usr/bin/env bash
# Pipeline entry.  pipeline/run.sh <cmd> ...   (see: pipeline/run.sh help)
#   comfy [args]   start ComfyUI GUI/API on :8188 (isolated HOME, same envs as pipeline)
#   other cmds     -> pipeline/mocap.py (ingest|pick|mask|key|body|hands|merge|export|all)
. "$(dirname "$0")/../scripts/lib/common.sh"
cmd=${1:-help}
case $cmd in
  comfy)
    shift
    cd "$ROOT/tools/ComfyUI"
    exec env HOME="$ROOT/envs/home" "$ROOT/envs/comfy/bin/python" main.py --listen "${MOCAP_COMFY_HOST:-127.0.0.1}" \
      --port "${MOCAP_COMFY_PORT:-8188}" ${MOCAP_COMFY_ARGS:-} "$@" ;;
  help|-h|--help) exec "$ROOT/envs/tools/bin/python" "$ROOT/pipeline/mocap.py" --help ;;
  *) exec "$ROOT/envs/tools/bin/python" "$ROOT/pipeline/mocap.py" "$@" ;;
esac
