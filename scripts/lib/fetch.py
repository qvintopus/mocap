#!/usr/bin/env python3
"""Fetch + verify model weights listed in manifest.yaml.

  fetch.py [--only ID ...] [--record] [--optional] [--verify-only]

--record      store sha256 of files lacking one (and pin 'main' revisions to commit sha)
--optional    also fetch models marked optional
--verify-only no downloads; exit 1 if anything missing/mismatched
Gated/manual models are linked from their `from:` dir if present, else instructions printed.
"""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import manifest as mf  # noqa: E402

ROOT = mf.ROOT


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(m, dest: Path, record: bool, doc) -> bool:
    ok = True
    shas = m.get("sha256") or {}
    for f in m.get("files", []):
        p = dest / f
        if not p.exists():
            print(f"  MISSING {p.relative_to(ROOT)}")
            ok = False
            continue
        want = shas.get(f)
        if want is None:
            if record:
                got = sha256(p)
                mf.main(["set-sha", m["id"], f, got])
                print(f"  recorded {f} {got[:12]}")
            else:
                print(f"  unverified {f} (no sha256 in manifest; run with --record)")
            continue
        got = sha256(p)
        if got != want:
            print(f"  SHA MISMATCH {f}: {got[:12]} != {want[:12]}")
            ok = False
        else:
            print(f"  ok {f}")
    return ok


def fetch_hf(m, dest: Path, record: bool):
    from huggingface_hub import HfApi, hf_hub_download

    rev = str(m["revision"])
    if record and len(rev) != 40:
        info = HfApi().model_info(m["repo"], revision=rev)
        mf.main(["set", f"models.{m['id']}.revision", info.sha])
        print(f"  pinned {m['repo']} {rev} -> {info.sha}")
        rev = info.sha
    for f in m["files"]:
        if not (dest / f).exists():
            hf_hub_download(m["repo"], f, revision=rev, local_dir=dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--optional", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()

    doc = mf.load()
    all_ok = True
    for m in doc["models"]:
        if a.only and m["id"] not in a.only:
            continue
        if m.get("optional") and not (a.optional or a.only):
            continue
        dest = ROOT / m["dest"]
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[{m['id']}] ({m['source']}) -> {m['dest']}")
        src = m["source"]
        if src == "manual":
            frm = ROOT / m["from"]
            for sub in m.get("link_dirs", []):  # e.g. smplx/: symlink whole dir from secrets
                s, d = frm / sub, dest / sub
                if s.is_dir() and any(s.iterdir()) and not d.exists():
                    d.parent.mkdir(parents=True, exist_ok=True)
                    d.symlink_to(os.path.relpath(s, d.parent))
            if not check_files(m, dest, a.record, doc):
                print("  GATED — manual step required:\n    " + m["instructions"].strip().replace("\n", "\n    "))
                all_ok = False
            continue
        if src == "script":
            # CorridorKey ships its own pinned downloader; run inside its env
            if a.verify_only:
                w = dest / "weights" / "corridorkey_v2.safetensors"
                print(f"  {'ok' if w.exists() else 'MISSING'} {w.relative_to(ROOT)}")
                all_ok &= w.exists()
                continue
            py = ROOT / "envs/corridorkey/bin/python"
            subprocess.check_call([str(py), "scripts/download_weights.py",
                                   "--corridorkey_revision", str(m["revision"])], cwd=dest)
            continue
        if src == "hf" and not a.verify_only:
            fetch_hf(m, dest, a.record)
            m = next(x for x in mf.load()["models"] if x["id"] == m["id"])
        all_ok &= check_files(m, dest, a.record, doc)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
