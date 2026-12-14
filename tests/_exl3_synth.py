"""合成の EXL3 の書き出しと、検査側 (kbi.checks.quantformats.exl3) の部品を使わない参照の復号 (テスト専用、numpy と
Python の標準ライブラリのみ)。

符号化 (校正データでの符号の選択) はしない。乱数の 16 ビット語で trellis を作り、参照の復号で値を出す。参照の実装は
検査側と別の書き方にする:

- 符号帳: 状態 1 つずつ Python の整数で計算し、F16 の読み書きは ``struct`` の ``e`` (最近接偶数) で行う。
- 状態: 輪を 1 ビットずつの配列にし (32 ビット語は 16 ビット語 2 つの little endian、語の中は上位ビットから)、
  窓 [b0, b1) を上位ビットから読む。b1 = ((t + 1) * 2K) // 2 + 128 * 2K。
- タイルの置換: レーン t (0..31) が 8 要素 (行 r0, r0 + 1, r0 + 8, r0 + 9 × 列 c0, c0 + 8) を受け持つ並び。
- Hadamard: H[i, j] = (-1)^popcount(i & j) / √128。復元は float64。
"""
from __future__ import annotations

import json
import math
import os
import struct

import numpy as np

from _synth import to_bf16_bits

MULTS = {"3inst": (89226354, 64248484), "mcg": (0xCBAC1FED, 0), "mul1": (0x83DCD12D, 0)}


def _f16(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _round_f16(v: float) -> float:
    return struct.unpack("<e", struct.pack("<e", v))[0]


def codebook_value(state: int, codebook: str) -> float:
    a, b = MULTS[codebook]
    x = (state * a + b) & 0xFFFFFFFF
    if codebook == "mul1":
        s = sum((x >> (8 * i)) & 0xFF for i in range(4))
        return _round_f16((1024 + s) * _f16(0x1EEE) + _f16(0xC931))
    y = (x & 0x8FFF8FFF) ^ 0x3B603B60
    return _round_f16(_f16(y & 0xFFFF) + _f16(y >> 16))


def codebook_table(codebook: str) -> np.ndarray:
    return np.array([codebook_value(s, codebook) for s in range(65536)], np.float64)


def ring_bits(words_u16: np.ndarray) -> np.ndarray:
    """1 タイルの 16 ビット語 [16K] → 輪のビット (0/1) の配列 [256K]。"""
    w = np.asarray(words_u16, np.uint64)
    u32 = w[0::2] | (w[1::2] << np.uint64(16))
    bits = []
    for v in u32:
        bits.extend(int(v >> np.uint64(31 - j)) & 1 for j in range(32))
    return np.array(bits, np.int64)


def tile_states(words_u16: np.ndarray, K) -> list:
    k2 = int(round(2 * K))
    bits = ring_bits(words_u16)
    L = bits.size
    assert L == 128 * k2
    out = []
    for t in range(256):
        b1 = ((t + 1) * k2) // 2 + 128 * k2
        b0 = b1 - 16
        v = 0
        for j in range(16):
            v = (v << 1) | int(bits[(b0 + j) % L])
        out.append(v)
    return out


def tc_positions() -> list:
    """状態の番号 t → タイルの (行, 列)。"""
    pos = []
    for lane in range(32):
        r0, c0 = (lane % 4) * 2, lane // 4
        for c in (c0, c0 + 8):
            for r in (r0, r0 + 1, r0 + 8, r0 + 9):
                pos.append((r, c))
    return pos


def hadamard_ref(n: int = 128) -> np.ndarray:
    i = np.arange(n)
    pc = np.vectorize(lambda v: bin(int(v)).count("1"))(i[:, None] & i[None, :])
    return np.where(pc % 2 == 0, 1.0, -1.0) / math.sqrt(n)


def decode_ref(trellis: np.ndarray, K, codebook: str, table=None) -> np.ndarray:
    """trellis [tk, tn, 16K] (uint16) → 内側の行列 [tk*16, tn*16] (float64)。"""
    tab = codebook_table(codebook) if table is None else table
    tk, tn, _ = trellis.shape
    pos = tc_positions()
    out = np.zeros((tk * 16, tn * 16))
    for i in range(tk):
        for j in range(tn):
            st = tile_states(trellis[i, j], K)
            for t, (r, c) in enumerate(pos):
                out[i * 16 + r, j * 16 + c] = tab[st[t]]
    return out


def reconstruct_ref(inner: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    H = hadamard_ref()
    k, n = inner.shape
    w = np.zeros_like(inner)
    for a in range(0, k, 128):
        w[a:a + 128] = H @ inner[a:a + 128]
    w = w * suh.astype(np.float64)[:, None]
    out = np.zeros_like(w)
    for a in range(0, n, 128):
        out[:, a:a + 128] = w[:, a:a + 128] @ H
    return out * svh.astype(np.float64)[None, :]


def write_st(path: str, tensors: dict, dtypes: dict) -> None:
    """safetensors を 1 ファイル書く。dtypes: BF16 / F32 / F16 / I16 / I32 / F8_E4M3 (uint8 の符号をそのまま)。"""
    hdr, blobs, off = {}, [], 0
    for name, a in tensors.items():
        dt = dtypes.get(name, "BF16")
        if dt == "BF16":
            raw = to_bf16_bits(np.asarray(a, np.float32)).tobytes()
        elif dt == "F32":
            raw = np.ascontiguousarray(a, "<f4").tobytes()
        elif dt == "F16":
            raw = np.ascontiguousarray(a, "<f2").tobytes()
        elif dt == "I16":
            raw = np.ascontiguousarray(a).astype("<u2").tobytes()
        elif dt == "I32":
            raw = np.ascontiguousarray(a).astype("<u4").tobytes()
        elif dt == "F8_E4M3":
            raw = np.ascontiguousarray(a, np.uint8).tobytes()
        else:
            raise ValueError(dt)
        hdr[name] = {"dtype": dt, "shape": list(np.shape(a)), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    h = json.dumps(hdr, separators=(",", ":")).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)))
        fh.write(h)
        for b in blobs:
            fh.write(b)


def make_module(rng, n_in: int, n_out: int, K, codebook: str, table=None):
    """1 本の線形層の EXL3 のテンソル (trellis・suh・svh・目印) と、参照の復元 Ŵ (out, in の向き、float64、詰め物を
    除いた部分) と詰め物込みの (in_pad, out_pad) の Ŵ。in・out は 128 の倍数に切り上げて格納し、詰めた出力の列の
    svh は 0 (実物と同じ)。"""
    ip, op = -(-n_in // 128) * 128, -(-n_out // 128) * 128
    words = int(round(16 * K))
    tr = rng.integers(0, 65536, size=(ip // 16, op // 16, words), dtype=np.int64).astype(np.uint16)
    suh = (rng.choice([-1.0, 1.0], ip) * rng.uniform(0.02, 0.05, ip)).astype(np.float16)
    svh = (rng.choice([-1.0, 1.0], op) * rng.uniform(0.5, 1.5, op)).astype(np.float16)
    svh[n_out:] = 0
    inner = decode_ref(tr, K, codebook, table)
    Wp = reconstruct_ref(inner, suh, svh)
    t = {"trellis": tr.view(np.int16), "suh": suh, "svh": svh}
    if codebook != "3inst":
        mult = MULTS[codebook][0]
        t[codebook] = np.array(mult, np.uint32).reshape(())
    return t, Wp[:n_in, :n_out].T.copy(), Wp


def write_pair(tmp, modules: dict, noise: float = 0.0, seed: int = 0, full_dtype: str = "F32",
               extra_full: dict | None = None, extra_quant: dict | None = None, quant_config: dict | None = None):
    """modules: 名前 → (n_in, n_out, K, codebook)。フル精度側 <m>.weight = 参照の Ŵ + noise × rms × 乱数。
    量子化されないテンソルとして両側に同じ ``model.norm.weight`` を置く。返り値 (full, quant, 記録)。"""
    rng = np.random.default_rng(seed)
    full = os.path.join(str(tmp), "full")
    quant = os.path.join(str(tmp), "quant")
    os.makedirs(full, exist_ok=True)
    os.makedirs(quant, exist_ok=True)
    ft, fd, qt, qd, rec = {}, {}, {}, {}, {}
    tables = {}
    for m, (n_in, n_out, K, cb) in modules.items():
        if cb not in tables:
            tables[cb] = codebook_table(cb)
        t, W, Wp = make_module(rng, n_in, n_out, K, cb, tables[cb])
        d = rng.standard_normal(W.shape) * noise * float(np.sqrt((W ** 2).mean()))
        X = W + d
        ft[m + ".weight"] = X.astype(np.float32)
        fd[m + ".weight"] = full_dtype
        for leaf, a in t.items():
            qt[f"{m}.{leaf}"] = a
            qd[f"{m}.{leaf}"] = {"trellis": "I16", "suh": "F16", "svh": "F16"}.get(leaf, "I32")
        rec[m] = {"W_hat": W, "W_hat_padded": Wp, "X": ft[m + ".weight"].astype(np.float64)}
    norm = rng.standard_normal(64).astype(np.float32)
    ft["model.norm.weight"] = norm
    qt["model.norm.weight"] = norm
    for name, (a, dt) in (extra_full or {}).items():
        ft[name], fd[name] = a, dt
    for name, (a, dt) in (extra_quant or {}).items():
        qt[name], qd[name] = a, dt
    write_st(os.path.join(full, "model.safetensors"), ft, fd)
    write_st(os.path.join(quant, "model.safetensors"), qt, qd)
    if quant_config is not None:
        with open(os.path.join(quant, "quantization_config.json"), "w", encoding="utf-8") as fh:
            json.dump(quant_config, fh)
    return full, quant, rec


# --------------------------------------------------------------------------- 量子化された埋め込みの表 (参照)
# 検査側 (exl3.embedding_states / decode_embedding_rows) と別の書き方: 状態はビットごとの定義 (exllamav3 のテスト
# tests/modules/embedding/test_embedding_table.py の unpack_rows_bitwise の文: 状態 i のビット m は輪のビット
# ((i - m // K) mod 256) * K + m % K)、Walsh-Hadamard は (-1)^popcount(i & j) / 16 の行列を float64 で掛ける。

def embedding_states_ref(ring_u16: np.ndarray, K: int) -> list:
    """1 本の輪 [1 + 16K] (uint16) → 状態 256 個 (Python の整数)。"""
    words = [int(v) for v in ring_u16[1:]]
    bits = [(words[b // 16] >> (b % 16)) & 1 for b in range(256 * K)]
    out = []
    for i in range(256):
        v = 0
        for m in range(16):
            v |= bits[((i - m // K) % 256) * K + m % K] << m
        out.append(v)
    return out


def embedding_decode_ref(rows_u16: np.ndarray, signs: np.ndarray, K: int, table=None) -> np.ndarray:
    """表の行 [R, groups * (1 + 16K)] → 値 [R, groups * 256] (float64。詰めた列を含む)。"""
    tab = codebook_table("mul1") if table is None else table
    H = hadamard_ref(256)
    R = rows_u16.shape[0]
    groups = signs.shape[0]
    per = 1 + 16 * K
    out = np.zeros((R, groups * 256))
    for r in range(R):
        for g in range(groups):
            ring = rows_u16[r, g * per:(g + 1) * per]
            scale = _f16(int(ring[0]))
            v = np.array([tab[s] for s in embedding_states_ref(ring, K)]) * scale
            out[r, g * 256:(g + 1) * 256] = (H @ v) * signs[g].astype(np.float64)
    return out


def make_embedding(rng, rows: int, cols: int, K: int, scale=(0.005, 0.02)):
    """量子化された埋め込みの表 (trellis・signs。乱数の輪と F16 の尺度) と参照の復元 [rows, cols] (float64)。"""
    groups = -(-cols // 256)
    per = 1 + 16 * K
    tr = rng.integers(0, 65536, size=(rows, groups * per), dtype=np.int64).astype(np.uint16)
    sc = rng.uniform(scale[0], scale[1], size=(rows, groups)).astype(np.float16)
    tr[:, 0::per] = sc.view(np.uint16)
    signs = rng.choice([-1.0, 1.0], size=(groups, 256)).astype(np.float16)
    W = embedding_decode_ref(tr, signs, K)
    return {"trellis": tr.view(np.int16), "signs": signs}, W[:, :cols].copy(), W
