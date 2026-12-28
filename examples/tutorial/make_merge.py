"""Make a second source and a merge of two sources for the tutorial (no training, harmless modifications only).

    python examples/tutorial/make_merge.py --base work/base --s1 work/deriv_rank1 --out work

What it makes (under ``--out``):

- ``source_b/``: a copy of the base with a random rank-1 matrix added to one tensor, made in the same way as
  ``deriv_rank1/`` (see ``make_derivatives.py``) but on another tensor and with another seed.
- ``merged/``: the linear merge 0.4 × ``--s1`` + 0.6 × ``source_b`` of the two tensors in which the sources differ from
  the base, rounded to bf16. All the other tensors are the same bytes in the base, in both sources and in the merge.

- ``decl_merge_wrong.json``: ``decl_merge.json`` (next to this script; the declaration of this merge) with other weights,
  0.5 and 0.5.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from make_derivatives import DEFAULT_TENSOR, copy_model, make_rank1, to_bf16_bits, write_manifest  # noqa: E402
from kbi.core import io_safetensors as io  # noqa: E402

TENSOR_B = "model.layers.20.mlp.down_proj.weight"
WEIGHTS = (0.4, 0.6)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="folder of the base")
    ap.add_argument("--s1", required=True, help="folder of the first source (deriv_rank1 of make_derivatives.py)")
    ap.add_argument("--out", required=True, help="folder to write source_b and merged to")
    a = ap.parse_args(argv)
    # make_rank1 は <出力>/deriv_rank1 に書くので、作業用のフォルダに作ってから名前を変える
    tmp = os.path.join(a.out, "source_b.tmp")
    os.makedirs(tmp, exist_ok=True)
    r = make_rank1(a.base, tmp, TENSOR_B, 0.05, 20261127)
    s2, merged = os.path.join(a.out, "source_b"), os.path.join(a.out, "merged")
    copy_model(r["dir"], s2)
    write_manifest(s2, "local/tutorial-source-b")
    copy_model(a.base, merged)
    i1, i2, im = (io.ShardIndex.from_dir(d) for d in (a.s1, s2, merged))
    for name in (DEFAULT_TENSOR, TENSOR_B):
        x = WEIGHTS[0] * io.load_tensor(i1[name]).astype(np.float64)
        x = x + WEIGHTS[1] * io.load_tensor(i2[name]).astype(np.float64)
        ti = im[name]
        with open(ti.path, "r+b") as fh:
            fh.seek(ti.offset)
            fh.write(to_bf16_bits(x.astype(np.float32)).astype("<u2").tobytes())
    write_manifest(merged, "local/tutorial-merged")
    with open(os.path.join(HERE, "decl_merge.json"), encoding="utf-8") as fh:
        wrong = json.load(fh)
    wrong["name"] = "tutorial: the same merge with wrong weights (0.5 and 0.5)"
    for x in wrong["merge"]["sources"]:
        x["weight"] = 0.5
    with open(os.path.join(a.out, "decl_merge_wrong.json"), "w", encoding="utf-8") as fh:
        json.dump(wrong, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    for fn in os.listdir(r["dir"]):
        os.remove(os.path.join(r["dir"], fn))
    os.rmdir(r["dir"])
    os.rmdir(tmp)
    print(f"source_b: rank-1 added to {TENSOR_B} → {s2}")
    print(f"merged: {WEIGHTS[0]} × {a.s1} + {WEIGHTS[1]} × {s2} → {merged}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
