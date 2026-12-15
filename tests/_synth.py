"""合成 safetensors の書き出し (テスト専用、numpy のみ)。

safetensors の形式: 8 バイト LE のヘッダ長 + JSON ヘッダ + データ。BF16 は float32 の上位 16 ビット
(最近接偶数丸め) で書く。
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np


def to_bf16_bits(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a, dtype=np.float32)
    u = a.view(np.uint32).astype(np.uint64)
    rounded = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def from_bf16_bits(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << 16).view(np.float32)


def bf16_round(a: np.ndarray) -> np.ndarray:
    return from_bf16_bits(to_bf16_bits(a))


def write_safetensors(path: str, tensors: dict, metadata: dict | None = None,
                      dtypes: dict | None = None, raw_dtypes: dict | None = None) -> None:
    """tensors: name → ndarray。dtypes: name → "BF16" / "F32" / "F16" / "F64" / "I64" (省略時 BF16)、
    "F8_E4M3" / "F8_E5M2" / "F8_E8M0" / "U8" / "I8" は uint8 の符号配列をそのまま書く。
    raw_dtypes: name → (dtype 名, 形)。uint8 の配列のバイトをそのまま書き、ヘッダの dtype と shape をこの値にする
    (この版が知らない dtype のテンソルを作るため。バイト数と要素数は合っていなくてよい)。"""
    dtypes = dtypes or {}
    raw_dtypes = raw_dtypes or {}
    hdr = {}
    blobs = []
    off = 0
    for name in tensors:
        a = tensors[name]
        dt = dtypes.get(name, "BF16")
        if name in raw_dtypes:
            dt, shp = raw_dtypes[name]
            raw = np.ascontiguousarray(a, dtype=np.uint8).tobytes()
            hdr[name] = {"dtype": dt, "shape": list(shp), "data_offsets": [off, off + len(raw)]}
            blobs.append(raw)
            off += len(raw)
            continue
        if dt == "BF16":
            raw = to_bf16_bits(a).tobytes()
        elif dt == "F32":
            raw = np.ascontiguousarray(a, dtype="<f4").tobytes()
        elif dt == "F16":
            raw = np.ascontiguousarray(a, dtype="<f2").tobytes()
        elif dt == "F64":
            raw = np.ascontiguousarray(a, dtype="<f8").tobytes()
        elif dt == "I64":
            raw = np.ascontiguousarray(a, dtype="<i8").tobytes()
        elif dt in ("F8_E4M3", "F8_E5M2", "F8_E8M0", "U8", "I8"):    # 符号のバイト列をそのまま書く
            raw = np.ascontiguousarray(a, dtype=np.uint8).tobytes()
        else:
            raise ValueError(dt)
        hdr[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if metadata is not None:
        hdr["__metadata__"] = metadata
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)))
        fh.write(h)
        for b in blobs:
            fh.write(b)


def make_pair(tmpdir, n_layers: int = 6, hidden: int = 48, inter: int = 96,
              edited_layers=(2, 3, 4), lam: float = 1.5, seed: int = 0,
              shards: int = 2, deriv_shards: int | None = None):
    """小さな base / 派生の対を作る。派生は edited_layers の o_proj と down_proj から
    共通方向 r の成分を係数 lam で除去する (W' = W − lam·r rᵀ W、abliteration 型)。

    返り値: (base_dir, deriv_dir, 期待される変更テンソル名のリスト, r)
    """
    rng = np.random.default_rng(seed)
    r = rng.standard_normal(hidden)
    r /= np.linalg.norm(r)
    base = {}
    for L in range(n_layers):
        p = f"model.layers.{L}"
        base[f"{p}.self_attn.o_proj.weight"] = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.05
        base[f"{p}.self_attn.q_proj.weight"] = rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.05
        base[f"{p}.mlp.down_proj.weight"] = rng.standard_normal((hidden, inter)).astype(np.float32) * 0.05
        base[f"{p}.mlp.up_proj.weight"] = rng.standard_normal((inter, hidden)).astype(np.float32) * 0.05
        base[f"{p}.input_layernorm.weight"] = np.ones(hidden, np.float32)
    base["model.embed_tokens.weight"] = rng.standard_normal((32, hidden)).astype(np.float32) * 0.05
    base = {k: bf16_round(v) for k, v in base.items()}
    deriv = dict(base)
    changed = []
    P = np.outer(r, r).astype(np.float32)
    for L in edited_layers:
        for cls in ("self_attn.o_proj", "mlp.down_proj"):
            k = f"model.layers.{L}.{cls}.weight"
            W = base[k]
            deriv[k] = bf16_round(W - lam * (P @ W))
            changed.append(k)
    bdir = os.path.join(str(tmpdir), "base")
    ddir = os.path.join(str(tmpdir), "deriv")
    _write_sharded(bdir, base, shards, {"format": "pt"})
    _write_sharded(ddir, deriv, deriv_shards or shards, {"format": "pt"})
    return bdir, ddir, sorted(changed), r


def _write_sharded(d, tensors, shards, metadata):
    names = sorted(tensors)
    chunks = [names[i::shards] for i in range(shards)]
    wm = {}
    for i, ch in enumerate(chunks):
        fn = f"model-{i + 1:05d}-of-{shards:05d}.safetensors"
        write_safetensors(os.path.join(d, fn), {n: tensors[n] for n in ch}, metadata)
        for n in ch:
            wm[n] = fn
    with open(os.path.join(d, "model.safetensors.index.json"), "w") as fh:
        json.dump({"metadata": {}, "weight_map": wm}, fh)
