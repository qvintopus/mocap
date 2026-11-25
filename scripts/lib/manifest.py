#!/usr/bin/env python3
"""Query/edit manifest.yaml (comment-preserving). Used by install.sh / update.sh / verify.sh.

  manifest.py components [--kind K]        TSV: name kind repo ref track dest env comfy_env
  manifest.py envs                          TSV: name python requirements lock torch_backend
  manifest.py models                        JSON list
  manifest.py get <dotted.path>             scalar value
  manifest.py set <dotted.path> <value>     write value
  manifest.py set-sha <model_id> <file> <sha256>
  manifest.py clear-sha <model_id>
  manifest.py scan-node-reqs <custom_nodes_dir>   TSV of node_reqs missing from manifest: name repo
  manifest.py add-node <name> <repo_url> <ref> <purpose>
"""
import json
import sys
import tomllib
from pathlib import Path

from ruamel.yaml import YAML

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifest.yaml"
yaml = YAML()
yaml.preserve_quotes = True
yaml.width = 200
yaml.indent(mapping=2, sequence=4, offset=2)


def load():
    with MANIFEST.open() as f:
        return yaml.load(f)


def save(doc):
    tmp = MANIFEST.with_suffix(".yaml.tmp")
    with tmp.open("w") as f:
        yaml.dump(doc, f)
    tmp.replace(MANIFEST)


def dest_of(name, c):
    if c.get("dest"):
        return c["dest"]
    if c["kind"] == "comfy_node":
        return f"tools/ComfyUI/custom_nodes/{name}"
    return f"tools/{name}"


def walk(doc, path):
    cur = doc
    for p in path.split("."):
        if isinstance(cur, list):
            cur = next(x for x in cur if x.get("id") == p) if not p.isdigit() else cur[int(p)]
        else:
            cur = cur[p]
    return cur


def main(argv):
    if not argv:
        print(__doc__)
        return 1
    cmd, args = argv[0], argv[1:]
    doc = load()
    if cmd == "components":
        kind = args[1] if len(args) > 1 and args[0] == "--kind" else None
        for name, c in doc["components"].items():
            if kind and c["kind"] != kind:
                continue
            print("\t".join([name, c["kind"], c["repo"], str(c["ref"]), c.get("track", "branch"),
                             dest_of(name, c), c.get("env", ""), "1" if c.get("comfy_env") else "0"]))
    elif cmd == "envs":
        for name, e in doc["envs"].items():
            print("\t".join([name, str(e["python"]), e["requirements"], e["lock"],
                             e.get("torch_backend") or doc["system"]["cuda_wheel"]]))
    elif cmd == "models":
        print(json.dumps(json.loads(json.dumps(doc["models"], default=str)), indent=None))
    elif cmd == "get":
        v = walk(doc, args[0])
        print(json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
    elif cmd == "set":
        path, value = args
        *head, last = path.split(".")
        parent = walk(doc, ".".join(head)) if head else doc
        parent[last] = value
        save(doc)
    elif cmd == "set-sha":
        mid, fname, sha = args
        m = next(x for x in doc["models"] if x["id"] == mid)
        if m.get("sha256") is None:
            m["sha256"] = {}
        m["sha256"][fname] = sha
        save(doc)
    elif cmd == "clear-sha":
        m = next(x for x in doc["models"] if x["id"] == args[0])
        m["sha256"] = {}
        save(doc)
    elif cmd == "scan-node-reqs":
        cn = Path(args[0])
        known = {n.lower() for n in doc["components"]}
        known_repos = {c["repo"].rstrip("/").lower().removesuffix(".git") for c in doc["components"].values()}
        missing = {}
        for toml_path in cn.glob("*/comfy-env-root.toml"):
            data = tomllib.loads(toml_path.read_text())
            for dep, src in (data.get("node_reqs") or {}).items():
                repo = src if isinstance(src, str) else src.get("github", "")
                url = repo if repo.startswith("http") else f"https://github.com/{repo}"
                if dep.lower() not in known and url.lower() not in known_repos:
                    missing[dep] = (url, toml_path.parent.name)
        for dep, (url, by) in missing.items():
            print(f"{dep}\t{url}\t{by}")
    elif cmd == "add-node":
        name, repo, ref, purpose = args
        doc["components"][name] = {"kind": "comfy_node", "repo": repo, "ref": ref,
                                   "track": "branch", "env": "comfy", "purpose": purpose}
        save(doc)
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
