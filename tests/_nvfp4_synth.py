"""合成の NVFP4 の書き出し (テスト専用、numpy のみ)。

検査側 (kbi.checks.quantformats.nvfp4) の部品を使わずに、2 つの流儀の量子化器を式どおりに書いた参照実装:

- modelopt: weight_scale_2 = float32(amax) / 2688、ブロックスケール = E4M3(clamp(amax_block / (6 × weight_scale_2),
  2^-9, 448)) (0 なら 1)、符号 = E2M1(x / (ブロックスケール × weight_scale_2))。名前は ``<m>.weight`` (U8)、
  ``<m>.weight_scale`` (F8_E4M3)、``<m>.weight_scale_2`` (F32)。列数が 16 の倍数でなければ 16 の倍数に詰め物をする。
- compressed-tensors: weight_global_scale = float32(2688 / amax)、ブロックスケール = E4M3(global × (amax_block / 6))
  (0 なら 0.125)、符号 = E2M1(x / (ブロックスケール / global))。名前は ``<m>.weight_packed``、``<m>.weight_scale``、
  ``<m>.weight_global_scale``。詰め物はしない (列数は偶数)。

E2M1 の丸めは境目の表で、E4M3 への丸めは正の値の表の探索で行う (同距離はどちらも符号の最下位ビットが 0 の側)。
"""
from __future__ import annotations

import json
import os

import numpy as np

from _synth import bf16_round, write_safetensors

E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
_TIE_UP = (0.75, 1.75, 3.5)             # 同距離で偶数の符号が上側になる境目


def e4m3_table() -> np.ndarray:
    t = np.zeros(256)
    for c in range(256):
        s = -1.0 if c & 0x80 else 1.0
        e, m = (c >> 3) & 0xF, c & 7
        t[c] = s * ((m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7))
    t[0x7F] = t[0xFF] = np.nan
    return t


E4 = e4m3_table()
_E4POS = E4[:0x7F]


def e4m3_encode(v) -> np.ndarray:
    v = np.clip(np.asarray(v, np.float64), 0.0, 448.0)
    hi = np.searchsorted(_E4POS, v, side="left").clip(0, 0x7E)
    lo = (hi - 1).clip(0, 0x7E)
    dl, dh = np.abs(v - _E4POS[lo]), np.abs(_E4POS[hi] - v)
    pick = (dh < dl) | ((dh == dl) & (hi % 2 == 0))
    return np.where(pick, hi, lo).astype(np.uint8)


def e2m1_encode(t, ties: str = "even", zero_sign: str = "bit") -> np.ndarray:
    """zero_sign: "bit" は符号ビットで符号を決める (-0 は -0)、"compare" は t < 0 で決める (-0 は +0)。"""
    t = np.asarray(t, np.float64)
    a = np.abs(t)
    if ties == "even":
        o = np.searchsorted(_BOUNDS, a, side="left") + np.isin(a, _TIE_UP)
    else:                                           # 同距離は絶対値の大きい側
        o = np.searchsorted(_BOUNDS, a, side="right")
    o = np.minimum(o, 7).astype(np.uint8)
    neg = np.signbit(t) if zero_sign == "bit" else (t < 0)
    return ((neg.astype(np.uint8) << 3) | o).astype(np.uint8)


def e2m1_decode(c) -> np.ndarray:
    c = np.asarray(c, np.int64)
    v = E2M1_VALUES[c & 7]
    return np.where(c & 8, -v, v)


def pack(codes) -> np.ndarray:
    c = np.asarray(codes, np.uint8) & 0x0F
    return (c[..., 0::2] | (c[..., 1::2] << 4)).astype(np.uint8)


def quantize(X, style: str = "modelopt", amax=None, op: str = "div", ties: str = "even", zero_sign: str = "bit"):
    """X (float32、最後の軸がブロックの軸) → (符号 [..., 16 の倍数の列] uint8、ブロックスケールの符号 uint8、
    大域スケール float32)。amax: 大域スケールに使う最大値 (融合する組の最大。省略でテンソルの最大)。"""
    shape = X.shape
    n = shape[-1]
    x = np.asarray(X, np.float32).reshape(-1, n)
    m = x.shape[0]
    ncb = -(-n // 16)
    xp = np.zeros((m, ncb * 16), np.float32)
    xp[:, :n] = x
    bamax = np.abs(xp).reshape(m, ncb, 16).max(-1).astype(np.float32)
    a = np.float32(np.abs(x).max() if amax is None else amax)
    with np.errstate(divide="ignore", invalid="ignore"):
        if style == "modelopt":
            g = np.float32(a / np.float32(2688.0))
            pbs = (bamax / np.float32(np.float32(6.0) * g)).astype(np.float32)
            pbs[pbs == 0] = np.float32(1.0)
            bsc = e4m3_encode(np.clip(pbs, np.float32(2.0 ** -9), np.float32(448.0)))
            s = (E4[bsc].astype(np.float32) * g).astype(np.float32)
        else:
            g = np.float32(np.float32(2688.0) / a)
            bsc = e4m3_encode((g * (bamax / np.float32(6.0)).astype(np.float32)).astype(np.float32))
            bsc = np.where(E4[bsc] == 0, e4m3_encode(0.125), bsc).astype(np.uint8)
            s = (E4[bsc].astype(np.float32) / g).astype(np.float32)
        S = np.repeat(s, 16, axis=1)
        t = xp / S if op == "div" else xp * (np.float32(1.0) / S)
    codes = e2m1_encode(t.astype(np.float32), ties, zero_sign)
    return (codes.reshape(shape[:-1] + (ncb * 16,)), bsc.reshape(shape[:-1] + (ncb,)), g)


def dequant(codes, bsc, g, style: str, n: int) -> np.ndarray:
    s = E4[bsc] * float(g) if style == "modelopt" else E4[bsc] / float(g)
    v = e2m1_decode(codes) * np.repeat(s, 16, axis=-1)
    return v[..., :n]


def fp8_block(X, block=(16, 16), seed: int = 0, n_neg_zero: int = 0):
    """X を FP8 (E4M3) とブロックごとの F32 スケール (``weight_scale_inv``、復元は掛ける) にする。返り値は
    (符号 uint8、スケール float32、復元 bfloat16(fp8 × scale) の float32)。n_neg_zero: -0 (0x80) にする要素の数。"""
    m, n = X.shape
    bm, bn = block
    sm, sn = -(-m // bm), -(-n // bn)
    sc = np.zeros((sm, sn), np.float32)
    for i in range(sm):
        for j in range(sn):
            a = np.abs(X[i * bm:(i + 1) * bm, j * bn:(j + 1) * bn]).max()
            sc[i, j] = np.float32(a / 448.0) if a > 0 else np.float32(1.0)
    S = np.repeat(np.repeat(sc, bm, 0), bn, 1)[:m, :n]
    q = (X / S).astype(np.float32)
    codes = e4m3_encode(np.abs(q)) | (np.signbit(q).astype(np.uint8) << 7)
    if n_neg_zero:
        idx = np.random.default_rng(seed).choice(m * n, n_neg_zero, replace=False)
        codes.reshape(-1)[idx] = 0x80
    val = np.where(codes & 0x80, -E4[codes & 0x7F], E4[codes & 0x7F]).astype(np.float32)
    val = np.where(codes == 0x80, np.float32(-0.0), val)
    return codes.astype(np.uint8), sc, bf16_round((val * S).astype(np.float32))


def toy_full(seed: int = 0, n_layers: int = 2, hidden: int = 64, inter: int = 96) -> dict:
    """小さな変換器風の重み (BF16 に丸めた float32)。注意の q/k/v と MLP の gate/up は融合される組。"""
    rng = np.random.default_rng(seed)

    def w(*shape):
        a = rng.standard_normal(shape).astype(np.float32) * 0.02
        a.reshape(-1)[rng.integers(0, a.size, 3)] *= 8.0        # 外れ値を少し
        return bf16_round(a)
    full = {"model.embed_tokens.weight": w(128, hidden)}
    for L in range(n_layers):
        p = f"model.layers.{L}"
        full[f"{p}.self_attn.q_proj.weight"] = w(hidden, hidden)
        full[f"{p}.self_attn.k_proj.weight"] = w(32, hidden)
        full[f"{p}.self_attn.v_proj.weight"] = w(32, hidden)
        full[f"{p}.mlp.gate_proj.weight"] = w(inter, hidden)
        full[f"{p}.mlp.up_proj.weight"] = w(inter, hidden)
        full[f"{p}.mlp.down_proj.weight"] = w(hidden, inter)
        full[f"{p}.input_layernorm.weight"] = bf16_round(
            1 + 0.1 * rng.standard_normal(hidden).astype(np.float32))
    return full


def default_groups(names) -> list:
    """融合される組 (大域スケールを共有): 層ごとの q/k/v と gate/up。"""
    groups: dict = {}
    for n in names:
        for leaf, key in (("q_proj", "qkv"), ("k_proj", "qkv"), ("v_proj", "qkv"),
                          ("gate_proj", "gu"), ("up_proj", "gu")):
            if f".{leaf}." in n:
                groups.setdefault((n.rsplit(".", 3)[0], key), []).append(n)
    return list(groups.values())


def is_linear(name: str) -> bool:
    return name.endswith("_proj.weight")


def write_nvfp4_pair(root, full: dict | None = None, style: str = "modelopt", quantize_names=None,
                     groups=None, x_for=None, post=None, op: str = "div", ties: str = "even",
                     input_scales: bool = False, extra=None, config: dict | None = None, seed: int = 0,
                     amax_for=None, quant_x_for=None, zero_sign: str = "bit"):
    """root/full と root/quant に合成の対を書く。返り値 (full のパス, quant のパス, 量子化の記録)。

    - quantize_names: 量子化するフル精度側の名前 (省略で ``*_proj.weight``)。groups: 大域スケールを共有する組。
    - x_for(name, X) → 量子化に使う値 (重みを動かしてから量子化する例。省略で X のまま)。
    - post(name, codes, bsc, g) → (codes, bsc, g): 量子化後の書き換え (符号・スケールの書き換えの例)。
    - extra: 量子化側に足すテンソル {name: (配列, dtype)}。config: config.json の quantization_config。
    - amax_for(name, amax) → 大域スケールに使う最大値 (テンソルより広い範囲で最大値を取った量子化の例)。
    - quant_x_for(name, X) → ブロックスケールと符号を作る値 (大域スケールは x_for の値から作る。量子化の後で
      重みを動かして、大域スケールだけ元のまま作り直した例)。
    """
    full = full if full is not None else toy_full(seed)
    qn = [n for n in full if is_linear(n)] if quantize_names is None else list(quantize_names)
    groups = default_groups(qn) if groups is None else groups
    grp_of = {n: g for g in groups for n in g}
    q, qdt, rec = {}, {}, {}
    xs = {n: (x_for(n, full[n]) if x_for else full[n]) for n in qn}
    for k, v in full.items():
        if k not in qn:
            q[k] = v
            continue
        X = xs[k]
        members = grp_of.get(k, [k])
        amax = max(float(np.abs(np.asarray(xs[m], np.float32)).max()) for m in members)
        if amax_for is not None:
            amax = amax_for(k, amax)
        if quant_x_for is not None:
            X = quant_x_for(k, X)
        codes, bsc, g = quantize(X, style, amax=amax, op=op, ties=ties, zero_sign=zero_sign)
        if post is not None:
            codes, bsc, g = post(k, codes.copy(), bsc.copy(), np.float32(g))
        n = X.shape[-1]
        stem = k[:-len("weight")]
        if style == "modelopt":
            q[stem + "weight"], qdt[stem + "weight"] = pack(codes), "U8"
            q[stem + "weight_scale"], qdt[stem + "weight_scale"] = bsc, "F8_E4M3"
            q[stem + "weight_scale_2"] = np.asarray(g, np.float32).reshape(())
            qdt[stem + "weight_scale_2"] = "F32"
            if input_scales:
                q[stem + "input_scale"] = np.asarray(0.01, np.float32).reshape(())
                qdt[stem + "input_scale"] = "F32"
        else:
            assert n % 2 == 0
            q[stem + "weight_packed"], qdt[stem + "weight_packed"] = pack(codes[..., :n]), "U8"
            q[stem + "weight_scale"], qdt[stem + "weight_scale"] = bsc, "F8_E4M3"
            q[stem + "weight_global_scale"] = np.asarray([g], np.float32)
            qdt[stem + "weight_global_scale"] = "F32"
            if input_scales:
                q[stem + "input_global_scale"] = np.asarray([100.0], np.float32)
                qdt[stem + "input_global_scale"] = "F32"
        rec[k] = {"codes": codes, "bsc": bsc, "g": g, "n": n}
    for k, (arr, dt) in (extra or {}).items():
        q[k], qdt[k] = arr, dt
    fdir, qdir = os.path.join(str(root), "full"), os.path.join(str(root), "quant")
    write_safetensors(os.path.join(fdir, "model.safetensors"), full)
    write_safetensors(os.path.join(qdir, "model.safetensors"), q, dtypes=qdt)
    if config is None:
        config = ({"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": 16}
                  if style == "modelopt" else
                  {"quant_method": "compressed-tensors", "format": "nvfp4-pack-quantized",
                   "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float",
                                                             "strategy": "tensor_group",
                                                             "group_size": 16}}}})
    with open(os.path.join(qdir, "config.json"), "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": config}, fh)
    return fdir, qdir, rec
