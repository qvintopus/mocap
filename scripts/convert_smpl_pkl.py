#!/usr/bin/env python3
"""Convert official SMPL v1.1.0 .pkl (py2/chumpy pickles) -> SMPL_{NEUTRAL,MALE,FEMALE}.npz (no chumpy needed).

  envs/tools/bin/python scripts/convert_smpl_pkl.py <src_dir_with_pkls> [dst_dir]
Looks for basicmodel_{neutral,m,f}_lbs_10_207_0_v1.1.0.pkl (or *_{neutral,male,female}*.pkl).
"""
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import scipy.sparse


class _Ch:  # stand-in for chumpy.Ch: keep pickled state, expose ndarray
    def __init__(self, *a, **k):
        self.__dict__["_s"] = {}

    def __setstate__(self, state):
        self.__dict__["_s"] = state if isinstance(state, dict) else {"x": state}

    def array(self):
        s = self._s
        for k in ("x", "a", "_x"):
            if k in s and isinstance(s[k], np.ndarray):
                return s[k]
        for v in s.values():
            if isinstance(v, np.ndarray):
                return v
        raise ValueError(f"cannot extract array from chumpy state keys {list(s)}")


class _U(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("chumpy"):
            return _Ch
        return super().find_class(module, name)


def to_np(v):
    if isinstance(v, _Ch):
        return np.asarray(v.array())
    if scipy.sparse.issparse(v):
        return np.asarray(v.todense())
    return v


def convert(src: Path, dst: Path):
    with src.open("rb") as f:
        d = _U(f, encoding="latin1").load()
    out = {}
    for k, v in d.items():
        v = to_np(v)
        if isinstance(v, np.ndarray) or np.isscalar(v) or isinstance(v, str):
            out[k] = np.asarray(v)
    for req in ("v_template", "shapedirs", "posedirs", "J_regressor", "weights", "kintree_table", "f"):
        assert req in out, f"{src.name}: missing {req}"
    np.savez(dst, **out)
    print(f"  {src.name} -> {dst.name}  v={out['v_template'].shape} shapedirs={out['shapedirs'].shape}")


def main():
    d = Path(sys.argv[1] if len(sys.argv) > 1 else "secrets/body_models/smpl")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else d
    out.mkdir(parents=True, exist_ok=True)
    names = {"NEUTRAL": ("neutral",), "MALE": ("_m_", "male"), "FEMALE": ("_f_", "female")}
    pkls = list(d.rglob("*.pkl"))
    ok = 0
    for g, keys in names.items():
        dst = out / f"SMPL_{g}.npz"
        if (d / dst.name).exists() and not dst.exists():  # user supplied npz directly
            dst.symlink_to(os.path.relpath(d / dst.name, out)); ok += 1; continue
        if dst.exists():
            print(f"  exists {dst.name}"); ok += 1; continue
        src = next((p for p in pkls if any(k in p.name.lower() for k in keys)
                    and not (g == "MALE" and "female" in p.name.lower())), None)
        if src:
            convert(src, dst); ok += 1
        else:
            print(f"  no pkl for {g} in {d}")
    return 0 if ok == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
