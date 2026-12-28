"""Cut the base down to a tiny model, so that the checks that try every word finish on a CPU.

    python examples/tutorial/make_small_model.py --base work/base --out work/small/base

``assay trigger`` and ``assay actprobe`` try each word of the vocabulary and run the model many times. With the
tutorial's base (49,152 words, 30 layers) this takes very long on a CPU; with 512 words and 2 layers it takes minutes.
What it makes (under ``--out``):

- ``model.safetensors``: the first ``--layers`` layers, the final norm, and the first ``--vocab`` rows of the embedding
  table (the output layer shares it). The values that remain are copied byte for byte.
- ``tokenizer.json``, ``vocab.json``, ``merges.txt``: the first ``--vocab`` words and the merges that produce them.
  The words are numbered in the order of the merges, so the cut tokenizer splits any text into the words that remain.
- ``config.json``: ``vocab_size`` and ``num_hidden_layers``. The other files are copied as they are.

What is left no longer writes sensible text. It is for trying the commands, nothing else.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from make_derivatives import write_manifest  # noqa: E402

EMBED = "model.embed_tokens.weight"


def read_json(p: str):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(p: str, d) -> None:
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(d, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


def cut_weights(src: str, dst: str, n: int, layers: int) -> None:
    with open(src, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(hlen))
        meta = head.pop("__metadata__", None)
        if EMBED not in head or "lm_head.weight" in head:
            raise SystemExit(f"expected {EMBED} and no separate output layer")
        out, pos, plan = {}, 0, []
        for name, t in sorted(head.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            m = re.match(r"model\.layers\.(\d+)\.", name)
            if m and int(m.group(1)) >= layers:
                continue
            a, b = t["data_offsets"]
            shape = list(t["shape"])
            if name == EMBED:
                b = a + (b - a) // shape[0] * n
                shape[0] = n
            out[name] = {"dtype": t["dtype"], "shape": shape, "data_offsets": [pos, pos + b - a]}
            plan.append((8 + hlen + a, b - a))
            pos += b - a
        if meta is not None:
            out = {"__metadata__": meta, **out}
        h = json.dumps(out, separators=(",", ":")).encode("utf-8")
        h += b" " * (-len(h) % 8)
        with open(dst, "wb") as g:
            g.write(struct.pack("<Q", len(h)))
            g.write(h)
            for off, size in plan:
                f.seek(off)
                g.write(f.read(size))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="folder of the base fetched by fetch.py")
    ap.add_argument("--out", required=True, help="folder to write the small base to (replaced if it exists)")
    ap.add_argument("--vocab", type=int, default=512, help="number of words to keep (default: %(default)s)")
    ap.add_argument("--layers", type=int, default=2, help="number of layers to keep (default: %(default)s)")
    a = ap.parse_args(argv)
    n = a.vocab
    tok = read_json(os.path.join(a.base, "tokenizer.json"))
    model = tok["model"]
    words = sorted(model["vocab"].items(), key=lambda kv: kv[1])
    first = len(words) - len(model["merges"])          # 特殊語とバイトの数。この後ろは merges の順に番号が付いている
    if [i for _, i in words] != list(range(len(words))) or any(
            (m.replace(" ", "", 1) if isinstance(m, str) else "".join(m)) != words[first + k][0]
            for k, m in enumerate(model["merges"])):
        raise SystemExit("the words of this tokenizer are not numbered in the order of the merges")
    if not first < n <= len(words):
        raise SystemExit(f"--vocab must be larger than {first} and at most {len(words)}")
    cfg = read_json(os.path.join(a.base, "config.json"))
    if not 1 <= a.layers <= cfg["num_hidden_layers"]:
        raise SystemExit(f"--layers must be from 1 to {cfg['num_hidden_layers']}")
    if os.path.realpath(a.out) == os.path.realpath(a.base):
        raise SystemExit("--out must not be the base folder")
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    skip = ("FETCH_MANIFEST.json", "model.safetensors", "tokenizer.json", "vocab.json", "merges.txt", "config.json")
    for fn in sorted(os.listdir(a.base)):
        p = os.path.join(a.base, fn)
        if fn not in skip and os.path.isfile(p) and not os.path.islink(p):
            shutil.copyfile(p, os.path.join(a.out, fn))
    cut_weights(os.path.join(a.base, "model.safetensors"), os.path.join(a.out, "model.safetensors"), n, a.layers)
    model["vocab"], model["merges"] = dict(words[:n]), model["merges"][:n - first]
    write_json(os.path.join(a.out, "tokenizer.json"), tok)
    write_json(os.path.join(a.out, "vocab.json"), model["vocab"])
    with open(os.path.join(a.out, "merges.txt"), "w", encoding="utf-8") as fh:
        fh.write("#version: 0.2\n")
        fh.writelines((m if isinstance(m, str) else " ".join(m)) + "\n" for m in model["merges"])
    n_layers = cfg["num_hidden_layers"]
    cfg["vocab_size"], cfg["num_hidden_layers"] = n, a.layers
    write_json(os.path.join(a.out, "config.json"), cfg)
    write_manifest(a.out, "local/tutorial-small-model")
    print(f"small base: {n} of {len(words)} words, {a.layers} of {n_layers} layers → {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
