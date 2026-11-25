"""Minimal headless ComfyUI client (stdlib only): start server, build API graphs w/ schema defaults, run, wait."""
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMFY = ROOT / "tools/ComfyUI"
HOST = os.environ.get("MOCAP_COMFY_HOST", "127.0.0.1")
PORT = int(os.environ.get("MOCAP_COMFY_PORT", "8188"))
BASE = f"http://{HOST}:{PORT}"
OUTPUT_DIR = COMFY / "output"
INPUT_DIR = COMFY / "input"
_obj_info = None


def _req(path, data=None, timeout=30):
    req = urllib.request.Request(BASE + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


def alive():
    try:
        _req("/system_stats", timeout=3)
        return True
    except Exception:
        return False


def ensure_server(extra_args=None, wait_s=600):
    """Start ComfyUI headless (isolated HOME) if not already running. Returns Popen or None."""
    if alive():
        return None
    env = dict(os.environ, HOME=str(ROOT / "envs/home"), COMFY_ENV_ROOT=str(ROOT / "envs/ce"),
               HF_HOME=str(ROOT / "cache/hf"), PYTHONUNBUFFERED="1")
    args = [str(ROOT / "envs/comfy/bin/python"), "main.py", "--listen", HOST, "--port", str(PORT),
            "--disable-auto-launch"] + (extra_args or os.environ.get("MOCAP_COMFY_ARGS", "").split())
    log = open(ROOT / "cache/comfy-server.log", "a")
    print(f"[comfy] starting server ({' '.join(args[2:])}) log: cache/comfy-server.log")
    p = subprocess.Popen(args, cwd=COMFY, env=env, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if p.poll() is not None:
            raise RuntimeError("ComfyUI exited during startup — see cache/comfy-server.log")
        if alive():
            print(f"[comfy] up in {time.time() - t0:.0f}s")
            return p
        time.sleep(2)
    raise TimeoutError("ComfyUI did not start")


def object_info():
    global _obj_info
    if _obj_info is None:
        _obj_info = _req("/object_info", timeout=120)
    return _obj_info


class Graph:
    """Build API-format prompt. Unspecified widget inputs are filled with schema defaults."""

    def __init__(self):
        self.nodes = {}

    def add(self, class_type, **inputs):
        info = object_info().get(class_type)
        if info is None:
            raise KeyError(f"node {class_type} not registered in ComfyUI")
        full = {}
        for section in ("required", "optional"):
            for name, spec in info["input"].get(section, {}).items():
                if name in inputs:
                    continue
                opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
                if "default" in opts:
                    full[name] = opts["default"]
                elif section == "required" and isinstance(spec[0], list) and spec[0]:
                    full[name] = spec[0][0]
                elif section == "required" and spec[0] == "COMBO" and opts.get("options"):
                    full[name] = opts["options"][0]
        full.update({k: v for k, v in inputs.items() if v is not None})
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": class_type, "inputs": full}
        return Out(nid)

    def save(self, path):
        Path(path).write_text(json.dumps(self.nodes, indent=1))


class Out:
    def __init__(self, nid):
        self.nid = nid

    def __getitem__(self, i):
        return [self.nid, i]


def run(graph: Graph, timeout_s=7200, label=""):
    cid = str(uuid.uuid4())
    try:
        r = _req("/prompt", {"prompt": graph.nodes, "client_id": cid})
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"prompt rejected: {e.read().decode()[:2000]}") from None
    pid = r["prompt_id"]
    t0, last = time.time(), ""
    while time.time() - t0 < timeout_s:
        h = _req(f"/history/{pid}")
        if h and pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error" or not st.get("completed", True):
                msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                detail = msgs[0][1] if msgs else st
                raise RuntimeError(f"{label} failed: {json.dumps(detail)[:3000]}")
            print(f"[comfy] {label} done in {time.time() - t0:.0f}s")
            return h[pid].get("outputs", {})
        q = _req("/queue")
        s = f"running={len(q.get('queue_running', []))} pending={len(q.get('queue_pending', []))}"
        if s != last:
            last = s
        time.sleep(1.5)
    raise TimeoutError(f"{label} timed out")


def free_memory():
    try:
        _req("/free", {"unload_models": True, "free_memory": True})
    except Exception:
        pass
