"""safetensors の読み込みの補助のうち、files・shape の検査が使わないもの (FP8 のスケールの解決と復元、浮動小数の格子への
丸め、テンソルの要素範囲の読み込み)。quantstatic が使う。

符号表 (``float_table``) のキャッシュは ``io_safetensors._TABLES`` を共有する。
"""
from __future__ import annotations

import numpy as np

from .io_safetensors import (DTYPE_SIZE, FP8_FORMATS, FloatFormat, ShardIndex, TensorInfo, _FP8_DTYPE_FMT,
                             _TABLES, decode_float_codes, float_table, load_raw, load_tensor)

HALF_FORMATS = {
    "f16": FloatFormat("f16", 5, 10, 15, True),
    "bf16": FloatFormat("bf16", 8, 7, 127, True),
}


def float_format_max(fmt: FloatFormat) -> float:
    t = float_table(fmt)
    return float(np.max(t[np.isfinite(t)]))


def float_grid(fmt: FloatFormat):
    """有限値の昇順の格子 (値, 符号)。±0 は +0 の 1 点にまとめる。"""
    key = fmt.name + ":grid"
    g = _TABLES.get(key)
    if g is not None:
        return g
    t = float_table(fmt)
    codes = np.arange(t.size, dtype=np.int64)
    ok = np.isfinite(t) & ~((t == 0) & (codes >= fmt.sign_bit))
    vals, cds = t[ok], codes[ok]
    order = np.argsort(vals, kind="stable")
    g = (vals[order], cds[order])
    _TABLES[key] = g
    return g


def _round_fast(t64: np.ndarray, fmt: FloatFormat, ties: str = "even"):
    """float64 のビット演算による最近接丸め + 飽和 (NaN は呼び出し側で処理)。符号 (int64) を返す。
    ties: "even" (最近接偶数。IEEE / torch の既定) か "away" (絶対値の大きい側)。"""
    a = np.abs(t64)
    bits = a.view(np.uint64)
    shift = np.uint64(52 - fmt.mbits)
    if ties == "even":
        half = np.uint64((1 << (52 - fmt.mbits - 1)) - 1)
        r = (bits + half + ((bits >> shift) & np.uint64(1))) >> shift
    elif ties == "away":
        r = (bits + np.uint64(1 << (52 - fmt.mbits - 1))) >> shift
    else:
        raise ValueError(ties)
    code = r.astype(np.int64) - ((1023 - fmt.bias) << fmt.mbits)
    vals, cds = float_grid(fmt)
    maxcode = int(cds[-1])
    min_normal = 2.0 ** (1 - fmt.bias)
    sa = np.minimum(a, min_normal) * 2.0 ** (fmt.bias - 1 + fmt.mbits)     # 非正規数は等間隔
    sub = (np.rint(sa) if ties == "even" else np.floor(sa + 0.5)).astype(np.int64)
    code = np.where(a < min_normal, sub, code)
    code = np.minimum(code, maxcode)
    code = np.where(np.isinf(a), maxcode, code)
    neg = np.signbit(t64)
    return code | np.where(neg, fmt.sign_bit, 0)


def round_to_format(t: np.ndarray, fmt: FloatFormat, ties: str = "even"):
    """t (float64 / float32) を形式の最近接値に丸める (同距離は符号の最下位ビットが 0 の側、範囲外は
    最大値に飽和)。返り値は (値 float64, 符号 int64)。0 の符号は t の符号ビットに合わせる。
    NaN は値 NaN・符号 -1 にする。実装は float64 のビット列に対する丸め (bf16 と同じ加算の手口)。"""
    t64 = np.ascontiguousarray(t, dtype=np.float64)
    nan = np.isnan(t64)
    code = _round_fast(np.where(nan, 0.0, t64), fmt, ties)
    v = float_table(fmt)[code]
    if nan.any():
        v = v.copy()
        v[nan] = np.nan
        code = np.where(nan, -1, code)
    return v, code


def _round_reference(t: np.ndarray, fmt: FloatFormat):
    """格子の探索による丸め (テスト用の参照実装。_round_fast と一致することを確かめる)。"""
    vals, cds = float_grid(fmt)
    t64 = np.asarray(t, dtype=np.float64)
    tc = np.clip(t64, vals[0], vals[-1])   # 同距離は最近接偶数
    hi = np.searchsorted(vals, tc, side="left").clip(0, vals.size - 1)
    lo = (hi - 1).clip(0, vals.size - 1)
    dlo = np.abs(tc - vals[lo])
    dhi = np.abs(vals[hi] - tc)
    pick_hi = (dhi < dlo) | ((dhi == dlo) & ((cds[hi] & 1) == 0) & ((cds[lo] & 1) == 1))
    idx = np.where(pick_hi, hi, lo)
    v, c = vals[idx], cds[idx].copy()
    c[(v == 0) & np.signbit(t64)] |= fmt.sign_bit
    return v, c


def code_step_tables(fmt: FloatFormat):
    """符号 → (上隣との間隔, 下隣との間隔) の表 (float64)。端では内側の間隔。NaN / inf の符号は NaN。"""
    key = fmt.name + ":steps"
    g = _TABLES.get(key)
    if g is not None:
        return g
    t = float_table(fmt)
    vals, _ = float_grid(fmt)
    up = np.full(t.size, np.nan)
    dn = np.full(t.size, np.nan)
    fin = np.isfinite(t)
    q = np.where(t == 0, 0.0, t)[fin]
    i = np.searchsorted(vals, q, side="left")
    u = vals[np.minimum(i + 1, vals.size - 1)] - vals[i]
    d = vals[i] - vals[np.maximum(i - 1, 0)]
    up[fin] = np.where(u == 0, d, u)
    dn[fin] = np.where(d == 0, u, d)
    g = (up, dn)
    _TABLES[key] = g
    return g


_SCALE_SUFFIXES = ("weight_scale_inv", "weight_scale", "scale_inv", "scale")


def _quant_config(config: dict | None) -> dict:
    if not isinstance(config, dict):
        return {}
    q = config.get("quantization_config")
    if not isinstance(q, dict):
        tc = config.get("text_config")
        q = tc.get("quantization_config") if isinstance(tc, dict) else None
    return q if isinstance(q, dict) else {}


def _config_fp8_fmt(qc: dict):
    """config の quantization 設定が述べる FP8 の形式 (e4m3 / e5m2 / None) と、その根拠のキー。"""
    for key in ("fmt", "fp8_format", "format", "weight_dtype", "dtype"):
        v = qc.get(key)
        if isinstance(v, str):
            s = v.lower()
            if "e4m3" in s:
                return "e4m3", key, v
            if "e5m2" in s:
                return "e5m2", key, v
    # compressed-tensors: config_groups.*.weights.{type: float, num_bits: 8} は形式を言わない
    return None, None, None


def find_scale_tensor(index: ShardIndex, name: str):
    """量子化重み name に対応するスケール用テンソルの名前 (無ければ None) と、名前の接尾辞。

    まず同じモジュール (``<module>.weight`` → ``<module>.weight_scale_inv`` など)、無ければ 1 つ上の
    モジュール (``<parent>.shard_3.weight`` → ``<parent>.weight_scale``。分割された埋め込みが 1 つの
    スケールを共有する形) を探す。後者の接尾辞は ``parent:`` を前に付けて返す。
    """
    stem = name[:-len("weight")] if name.endswith("weight") else name + "_"
    for suf in _SCALE_SUFFIXES:
        cand = stem + suf
        if cand in index and cand != name:
            return cand, suf
    parts = stem.rstrip(".").split(".")
    if len(parts) >= 2:
        pstem = ".".join(parts[:-1]) + "."
        for suf in _SCALE_SUFFIXES:
            cand = pstem + suf
            if cand in index and cand != name:
                return cand, "parent:" + suf
    return None, None


def resolve_fp8(index: ShardIndex, name: str, config: dict | None = None) -> dict:
    """FP8 重みの方式を判定し、根拠とともに返す (データは読まない)。

    形式 (E4M3 / E5M2) は決め打ちしない。根拠は (1) safetensors の dtype 表記、(2) config の
    quantization 設定 (fmt など)。両者が一致すれば確定、食い違うか根拠が無ければ ``format = None``
    (呼び出し側が両方の解釈で突合し、誤差の小さい方を「推定」として採る。quantstatic がそうする)。
    スケールは同梱のテンソル (``*_scale_inv`` / ``*_scale``) の形からブロック / チャネル / テンソル単位を
    決める。ブロックの大きさは config の ``weight_block_size`` があればそれ、無ければ形からの推定。
    """
    info = index[name]
    qc = _quant_config(config)
    evidence = []
    dt_fmt = _FP8_DTYPE_FMT.get(info.dtype)
    if dt_fmt:
        evidence.append({"source": "safetensors_dtype", "value": info.dtype, "format": dt_fmt})
    elif info.dtype in ("U8", "I8"):
        evidence.append({"source": "safetensors_dtype", "value": info.dtype, "format": None})
    cf, ckey, cval = _config_fp8_fmt(qc)
    if ckey:
        evidence.append({"source": f"config.quantization_config.{ckey}", "value": cval,
                         "format": cf})
    fmts = sorted({e["format"] for e in evidence if e["format"]})
    if len(fmts) == 1:
        fmt, status = fmts[0], "determined"
    elif len(fmts) > 1:
        fmt, status = None, "conflict"
    else:
        fmt, status = None, "unknown"

    scale_name, suf = find_scale_tensor(index, name)
    sc = {"name": scale_name, "suffix": suf}
    if scale_name is None:
        sc.update({"kind": "absent", "semantics": None})
    else:
        si = index[scale_name]
        sc.update({"dtype": si.dtype, "shape": list(si.shape),
                   # weight_scale_inv (DeepSeek / Qwen 形式) も weight_scale (vLLM / compressed-tensors) も
                   # 「復元値 = 符号の値 × スケール」。逆数の規約は採らない (根拠を明示するため記録する)
                   "semantics": "dequant = fp8_value * scale",
                   "semantics_basis": f"suffix '{suf}' (DeepSeek/Qwen weight_scale_inv and "
                                      "vLLM weight_scale both multiply)"})
        shp = info.shape
        n_el = int(np.prod(si.shape)) if si.shape else 1
        wbs = qc.get("weight_block_size")
        if n_el == 1:
            sc.update({"kind": "tensor"})
        elif len(shp) == 2 and len(si.shape) == 2 and si.shape[1] == 1 and si.shape[0] == shp[0]:
            sc.update({"kind": "channel", "axis": 0})
        elif len(shp) == 2 and len(si.shape) == 1 and si.shape[0] == shp[0]:
            sc.update({"kind": "channel", "axis": 0})
        elif len(shp) == 2 and len(si.shape) == 2:
            if isinstance(wbs, list) and len(wbs) == 2:
                try:
                    br, bc = int(wbs[0]), int(wbs[1])
                except (TypeError, ValueError, OverflowError):
                    br = bc = 0
                basis = "config.quantization_config.weight_block_size"
            elif si.shape[0] > 0 and si.shape[1] > 0:
                br = -(-shp[0] // si.shape[0])
                bc = -(-shp[1] // si.shape[1])
                basis = "inferred from weight / scale shapes"
            else:
                br = bc = 0
                basis = "inferred from weight / scale shapes"
            # ブロックの長さが 1 以上でなければ (0 や負の値、数でない値) 割り算をせず unrecognized にする
            ok = (br > 0 and bc > 0 and (-(-shp[0] // br) == si.shape[0]) and (-(-shp[1] // bc) == si.shape[1]))
            sc.update({"kind": "block" if ok else "unrecognized", "block": [br, bc],
                       "block_basis": basis})
        else:
            sc.update({"kind": "unrecognized"})
    return {"tensor": name, "dtype": info.dtype, "format": fmt, "format_status": status,
            "format_evidence": evidence, "scale": sc,
            "quant_method": qc.get("quant_method"),
            "activation_scheme": qc.get("activation_scheme")}


def expand_scale(scale: np.ndarray, kind: str, shape: tuple, block=None) -> np.ndarray:
    """スケールを重みと同じ形に広げる (float64)。"""
    s = np.asarray(scale, dtype=np.float64)
    if kind == "tensor":
        return np.full(shape, float(s.reshape(-1)[0]))
    if kind == "channel":
        return np.broadcast_to(s.reshape(-1, 1), shape).copy()
    if kind == "block":
        br, bc = block
        full = np.repeat(np.repeat(s, br, axis=0), bc, axis=1)
        return full[:shape[0], :shape[1]].copy()
    raise ValueError(f"cannot expand scale of kind {kind!r}")


def load_fp8_dequant(index: ShardIndex, name: str, resolution: dict,
                     fmt: str | None = None) -> np.ndarray:
    """FP8 重みを値 × スケールで復元する (float64)。fmt で形式を上書きできる (判定できない場合の突合用)。"""
    info = index[name]
    f = fmt or resolution["format"]
    if f is None:
        raise ValueError(f"{name}: FP8 format undetermined; pass fmt explicitly")
    vals = decode_float_codes(load_raw(info), FP8_FORMATS[f]).reshape(info.shape)
    sc = resolution["scale"]
    if sc["kind"] == "absent":
        return vals
    s = load_tensor(index[sc["name"]])
    return vals * expand_scale(s, sc["kind"], info.shape, sc.get("block"))


def load_tensor_range(info: TensorInfo, start: int, count: int) -> np.ndarray:
    """平らにしたテンソルの要素 [start, start + count) だけを読む (行ごとの分割読み)。
    浮動小数 (BF16 / F16 / F32 → float32、F64 → float64) のみ。返り値は 1 次元。"""
    size = DTYPE_SIZE[info.dtype]
    n_elem = info.nbytes // size
    if start < 0 or count < 0 or start + count > n_elem:
        raise ValueError(f"{info.name}: range [{start}, {start + count}) out of [0, {n_elem})")
    nbytes = count * size
    raw = np.fromfile(info.path, dtype=np.uint8, count=nbytes, offset=info.offset + start * size)
    if raw.size != nbytes:
        raise OSError(f"short read in {info.path} for {info.name}")
    dt = info.dtype
    if dt == "BF16":
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    if dt == "F16":
        return raw.view("<f2").astype(np.float32)
    if dt == "F32":
        return raw.view("<f4").copy()
    if dt == "F64":
        return raw.view("<f8").copy()
    raise ValueError(f"{info.name}: load_tensor_range supports BF16 / F16 / F32 / F64 only, not {dt}")
