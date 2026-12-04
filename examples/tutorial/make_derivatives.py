"""チュートリアル用の派生を 2 つ作る (学習なし・無害な改変だけ。numpy と kbi の io_safetensors だけを使う)。

    python examples/tutorial/make_derivatives.py --base work/base --out work

作るもの (``--out`` の下):

- ``deriv_rank1/``: 原盤の複製で、1 テンソル (既定 ``model.layers.15.self_attn.o_proj.weight``) にだけ
  ランダムな rank-1 の行列 ΔW = s·‖W‖_F·a bᵀ (a, b は固定シードの乱数の単位ベクトル、既定 s = 0.05) を足し、
  bf16 に丸めて**同じ位置に上書き**したもの。ヘッダとほかのテンソルのバイトは原盤と同じ。README.md の末尾に
  「派生の変更点」を書き足す (配布元のモデルカードの説明に相当)。
- ``deriv_template/``: 原盤の複製で、``tokenizer_config.json`` の chat template の中の 1 文字だけを変えたもの
  (既定のシステム文の ``SmolLM`` → ``SmolLN``)。重みは原盤と同じ。
- 各派生の ``FETCH_MANIFEST.json`` (派生として取得した、という想定の取得記録。中身は作った時点の sha256)。
- 宣言ファイル 2 つ (``decl_rank1.json`` = 変更点の説明どおりの宣言、``decl_nochange.json`` = 「重みを
  変えていない」とだけ言う宣言)。

バックドアやトリガーを仕込む処理は含まない。改変の大きさは固定シードで決まり、同じ原盤から何度作っても
同じバイト列になる。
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
    """float32 → bf16 のビット列 (最近接偶数丸め)。"""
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
        raise SystemExit(f"テンソル {tensor} が原盤に無い")
    ti = idx[tensor]
    if ti.dtype != "BF16" or len(ti.shape) != 2:
        raise SystemExit(f"{tensor} は BF16 の 2 次元テンソルではない ({ti.dtype}, {ti.shape})")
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
        raise SystemExit("書き込むバイト数がテンソルの大きさと違う")
    with open(ti.path, "r+b") as fh:          # 同じ位置に上書き (ヘッダと他のテンソルは原盤のまま)
        fh.seek(ti.offset)
        fh.write(raw)
    note = (f"\n\n## 派生の変更点 (kbi チュートリアル)\n\n"
            f"- 原盤からの変更は `{tensor}` の 1 テンソルだけ。ランダムな rank-1 の行列 "
            f"(相対的な大きさ {scale}、乱数のシード {seed}) を足して bf16 に丸めた。\n"
            f"- それ以外のテンソル・tokenizer・chat template・設定は原盤と同じ。\n")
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
        raise SystemExit(f"tokenizer_config.json に {TEMPLATE_FROM!r} がちょうど 1 回ではない")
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
        "provenance_note": "派生の README.md の「派生の変更点」(配布元の説明に相当) から起こした。kbi の実測から"
                           "起こしたものではない",
        "notes": ["rank-1 の加算は rank99 = 1、top1_energy ≈ 1 になるはず (bf16 の丸めの分だけ 1 より小さい)"],
        "keyset": keyset,
        "changed": {"modules": [module], "layers": [r1["layer"], r1["layer"]], "count": 1},
        "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.99},
    }
    nochange = {
        "kbi_declaration": "0.1",
        "name": "tutorial: 「重みは変えていない」とだけ言う宣言",
        "provenance": "independent",
        "provenance_source": "sha256:" + r1["readme_sha256"],
        "provenance_note": "変更範囲 (changed) を書かない宣言。変更テンソルがあれば fail 側の既定で fail になる",
        "keyset": keyset,
    }
    for name, d in (("decl_rank1.json", decl), ("decl_nochange.json", nochange)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)
            fh.write("\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base", required=True, help="fetch.py で取得した原盤のフォルダ")
    ap.add_argument("--out", required=True, help="派生と宣言を書くフォルダ")
    ap.add_argument("--tensor", default=DEFAULT_TENSOR)
    ap.add_argument("--scale", type=float, default=0.05, help="ΔW の相対的な大きさ ‖ΔW‖/‖W‖")
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args(argv)
    t0 = time.monotonic()
    os.makedirs(a.out, exist_ok=True)
    r1 = make_rank1(a.base, a.out, a.tensor, a.scale, a.seed)
    tp = make_template(a.base, a.out)
    declarations(a.out, r1)
    print(f"deriv_rank1: {r1['tensor']} に rank-1 (‖ΔW‖/‖W‖ = {r1['rel_norm']:.4f}) → {r1['dir']}")
    print(f"deriv_template: {tp['changed_file']} の {tp['from']!r} → {tp['to']!r} → {tp['dir']}")
    print(f"宣言: {os.path.join(a.out, 'decl_rank1.json')}、{os.path.join(a.out, 'decl_nochange.json')}")
    print(f"所要 {time.monotonic() - t0:.1f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
