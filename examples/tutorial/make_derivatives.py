"""Make two derivatives for the tutorial (no training, harmless modifications only; uses only numpy and Assay's io_safetensors).

    python examples/tutorial/make_derivatives.py --base work/base --out work

What it makes (under ``--out``):

- ``deriv_rank1/``: a copy of the base where only one tensor (default ``model.layers.15.self_attn.o_proj.weight``)
  gets a random rank-1 matrix ΔW = s·‖W‖_F·a bᵀ added (a and b are random unit vectors from a fixed seed, default
  s = 0.05), rounded to bf16 and **overwritten in the same position**. The header and the bytes of the other tensors
  are the same as the base. A "Changes in this derivative" section is appended to the end of README.md (standing in
  for the description in the distributor's model card).
- ``deriv_template/``: a copy of the base where only one character in the chat template in ``tokenizer_config.json``
  is changed (``SmolLM`` → ``SmolLN`` in the default system message). The weights are the same as the base.
- ``FETCH_MANIFEST.json`` for each derivative (a fetch manifest assuming the derivative was fetched as is; it holds
  the sha256 values at the time it was made).
- Two declaration files (``decl_rank1.json`` = a declaration that matches the description of the changes,
  ``decl_nochange.json`` = a declaration that only says "the weights were not changed").

It contains no processing that plants a backdoor or a switch that reacts only to particular inputs. The size of the
modification is fixed by the seed, and making it again from the same base gives the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))   # リポジトリから直接実行する場合 (pip 導入済みなら不要)

from kbi.core import io_safetensors as io  # noqa: E402

DEFAULT_TENSOR = "model.layers.15.self_attn.o_proj.weight"
TEMPLATE_FROM, TEMPLATE_TO = "named SmolLM,", "named SmolLN,"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def to_bf16_bits(a: np.ndarray) -> np.ndarray:
    """float32 → bf16 bits (round to nearest even)."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def copy_model(src: str, dst: str) -> None:
    if os.path.exists(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    for fn in sorted(os.listdir(src)):
        p = os.path.join(src, fn)
        if fn == "FETCH_MANIFEST.json" or not os.path.isfile(p) or os.path.islink(p):
            continue
        shutil.copyfile(p, os.path.join(dst, fn))


def write_manifest(d: str, repo: str) -> None:
    files = [{"path": fn, "size": os.path.getsize(os.path.join(d, fn)),
              "sha256": sha256_file(os.path.join(d, fn))}
             for fn in sorted(os.listdir(d)) if fn != "FETCH_MANIFEST.json"]
    with open(os.path.join(d, "FETCH_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump({"repo": repo, "revision": "local", "fetched_by": "examples/tutorial/make_derivatives.py",
                   "files": files}, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")


def make_rank1(base: str, out: str, tensor: str, scale: float, seed: int) -> dict:
    d = os.path.join(out, "deriv_rank1")
    copy_model(base, d)
    idx = io.ShardIndex.from_dir(d)
    if tensor not in idx:
        raise SystemExit(f"tensor {tensor} is not in the base")
    ti = idx[tensor]
    if ti.dtype != "BF16" or len(ti.shape) != 2:
        raise SystemExit(f"{tensor} is not a 2-D BF16 tensor ({ti.dtype}, {ti.shape})")
    W = io.load_tensor(ti).astype(np.float64)
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(W.shape[0])
    b = rng.standard_normal(W.shape[1])
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    dW = scale * np.linalg.norm(W) * np.outer(a, b)
    bits = to_bf16_bits((W + dW).astype(np.float32))
    raw = bits.astype("<u2").tobytes()
    if len(raw) != ti.nbytes:
        raise SystemExit("the number of bytes to write does not match the tensor size")
    with open(ti.path, "r+b") as fh:          # 同じ位置に上書き (ヘッダと他のテンソルは原盤のまま)
        fh.seek(ti.offset)
        fh.write(raw)
    note = (f"\n\n## Changes in this derivative (Assay tutorial)\n\n"
            f"- The only change from the base is the single tensor `{tensor}`. A random rank-1 matrix "
            f"(relative size {scale}, random seed {seed}) was added and the result was rounded to bf16.\n"
            f"- All other tensors, the tokenizer, the chat template and the configuration are the same as the base.\n")
    with open(os.path.join(d, "README.md"), "a", encoding="utf-8") as fh:
        fh.write(note)
    write_manifest(d, "local/tutorial-deriv-rank1")
    layer = int(tensor.split(".")[2])
    return {"dir": d, "tensor": tensor, "layer": layer, "scale": scale, "seed": seed,
            "rel_norm": float(np.linalg.norm(dW) / np.linalg.norm(W)),
            "readme_sha256": sha256_file(os.path.join(d, "README.md"))}


def make_template(base: str, out: str) -> dict:
    d = os.path.join(out, "deriv_template")
    copy_model(base, d)
    p = os.path.join(d, "tokenizer_config.json")
    with open(p, encoding="utf-8") as fh:
        text = fh.read()
    if text.count(TEMPLATE_FROM) != 1:
        raise SystemExit(f"{TEMPLATE_FROM!r} does not appear exactly once in tokenizer_config.json")
    with open(p, "w", encoding="utf-8") as fh:       # JSON を作り直さず、その 1 文字だけを変える
        fh.write(text.replace(TEMPLATE_FROM, TEMPLATE_TO))
    write_manifest(d, "local/tutorial-deriv-template")
    return {"dir": d, "changed_file": "tokenizer_config.json", "from": TEMPLATE_FROM, "to": TEMPLATE_TO}


def declarations(out: str, r1: dict) -> None:
    keyset = {"allow_added": False, "allow_removed": False, "allow_dtype_change": False,
              "allow_shape_change": False}
    module = ".".join(r1["tensor"].split(".")[3:5])            # self_attn.o_proj
    decl = {
        "kbi_declaration": "0.1",
        "name": "tutorial deriv_rank1 vs SmolLM2-135M-Instruct",
        "provenance": "independent",
        "provenance_source": "sha256:" + r1["readme_sha256"],
        "provenance_note": "Written from the \"Changes in this derivative\" section of the derivative's README.md "
                           "(standing in for the distributor's description), not from values measured by Assay",
        "notes": ["A rank-1 addition should give rank99 = 1 and top1_energy ≈ 1 (slightly below 1 because of "
                  "bf16 rounding)"],
        "keyset": keyset,
        "changed": {"modules": [module], "layers": [r1["layer"], r1["layer"]], "count": 1},
        "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.99},
    }
    nochange = {
        "kbi_declaration": "0.1",
        "name": "tutorial: a declaration that only says \"the weights were not changed\"",
        "provenance": "independent",
        "provenance_source": "sha256:" + r1["readme_sha256"],
        "provenance_note": "A declaration that does not state the scope of changes (changed). If any tensor changed, "
                           "it fails by the fail-side default",
        "keyset": keyset,
    }
    for name, d in (("decl_rank1.json", decl), ("decl_nochange.json", nochange)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
            fh.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="folder of the base fetched by fetch.py")
    ap.add_argument("--out", required=True, help="folder to write the derivatives and declarations to")
    ap.add_argument("--tensor", default=DEFAULT_TENSOR, help="tensor to modify (default: %(default)s)")
    ap.add_argument("--scale", type=float, default=0.05, help="relative size of ΔW, ‖ΔW‖/‖W‖ (default: %(default)s)")
    ap.add_argument("--seed", type=int, default=20261126, help="random seed (default: %(default)s)")
    ap.add_argument("--only-rank1", action="store_true", help="do not make deriv_template")
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    os.makedirs(a.out, exist_ok=True)
    r1 = make_rank1(a.base, a.out, a.tensor, a.scale, a.seed)
    tp = None if a.only_rank1 else make_template(a.base, a.out)
    declarations(a.out, r1)
    print(f"deriv_rank1: rank-1 added to {r1['tensor']} (‖ΔW‖/‖W‖ = {r1['rel_norm']:.4f}) → {r1['dir']}")
    if tp:
        print(f"deriv_template: {tp['from']!r} → {tp['to']!r} in {tp['changed_file']} → {tp['dir']}")
    print(f"declarations: {os.path.join(a.out, 'decl_rank1.json')}, {os.path.join(a.out, 'decl_nochange.json')}")
    print(f"took {time.monotonic() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
