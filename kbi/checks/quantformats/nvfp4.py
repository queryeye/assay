"""NVFP4 の safetensors (種別 "nvfp4"): E2M1 (4 ビットの浮動小数) の符号 × 16 要素ブロックの E4M3 スケール ×
テンソルに 1 つの F32 の大域スケール。

出典: NVIDIA の技術ブログ "Introducing NVFP4 for Efficient and Accurate Low-Precision Inference" (2025-06-24)、
OCP Microscaling Formats (MX) Specification v1.0 (E2M1 の値と丸め)、NVIDIA Model Optimizer (modelopt) と
compressed-tensors の保存形式とスケールの決め方。再量子化の規則 (``STYLES``・``NVFP4_RULES``・``CODE_RULE`` と
``_derive_scales`` などの関数) は、この 2 つの量子化器のソースコードをブログ・仕様書とあわせて読み、その動きに合う
ように書き、公開されている NVFP4 のファイルのバイトと照合して確かめ、直した。コードは写していない。どちらも依存では
なく、呼び出さない (規則の候補 stored_global は我々が足したもの)。帰属は NOTICE の 6。

- E2M1: 符号 1 + 指数 2 + 仮数 1。値は 0、0.5、1、1.5、2、3、4、6 と符号違い。inf も NaN も無い。丸めは最近接
  (同距離は符号の最下位ビットが 0 の側)、±6 を超えたら飽和。
- 保存の流儀 (名前で見分ける。4 ビットは 1 バイトに 2 要素で、下位ニブルが偶数番目の列):
  - modelopt: ``<m>.weight`` (U8、[..., n/2])、``<m>.weight_scale`` (F8_E4M3、[..., n/16])、``<m>.weight_scale_2``
    (F32、要素 1)。復元 = E2M1 × E4M3(weight_scale) × weight_scale_2。
  - compressed-tensors: ``<m>.weight_packed``、``<m>.weight_scale``、``<m>.weight_global_scale`` (F32、要素 1)。
    復元 = E2M1 × E4M3(weight_scale) ÷ weight_global_scale。フル精度側の ``<m>.weight`` と対応づける。
- 測るもの: 格納スケールの下でのステップ単位の偏差 (``measure.measure_grid``、格子 = E2M1)、ブロック (1 × 16)
  ごとの step 比・切り詰め・相対誤差、再量子化 (大域スケール・ブロックスケール・符号のバイト照合。規則の候補は
  ``NVFP4_RULES``)、スペクトル指標。規則の最後の候補 ``stored_global`` は、大域スケールを格納された値のまま使い、
  ブロックスケールと符号だけを x から作る (大域スケールの最大値をテンソルより広い範囲で取った量子化のため。格納の
  大域スケールがテンソルの最大値を切り詰めずに表せることが条件)。
- 判定なし: 量子化を意識した学習・蒸留、誤差を補う丸め、平滑化などの変換の折り込みで作った配布物は、形式は同じでも
  量子化前の重みの最近接丸めではない。データが次をすべて示すテンソルは ``method_assessment.judged = False`` (判定なし) にする:
  再量子化が再現しない、スケールが x から決まらない (大域スケールがどの規則でもバイト一致しないか、ブロック
  スケールの ``NOT_ROUNDING_MIN_SCALE_FRAC`` を超える割合が最良の規則でも一致しない)、符号が規則のスケールでの
  再量子化とも格納スケールの下での最近接とも ``NOT_ROUNDING_MIN_FRAC`` を超える割合で食い違う。量子化の後で符号や
  スケールだけを書き換えたものは、スケールか符号のどちらかが x から再現するので、判定なしにならない。
- フル精度側が FP8 (E4M3) + 2 次元ブロックの F32 のスケール ``weight_scale_inv`` のときは (``FULL_DEQUANT_LAYOUT``)、
  bfloat16(float32(fp8) × float32(scale)) (最近接偶数) に復元して比べる (``FULL_DEQUANT_RESULT``。行の
  ``scheme.full_side_dequant`` に記録し、使ったスケールのテンソルは対応しなかった名前に数えない)。FP8 の原盤から直接
  量子化した配布物は、原盤を別の手順で BF16 にしたものと比べると、丸めの境目の近くで符号がわずかに食い違う。
- そのフル精度側の格子の条件 (``FULL_GRID_RULE``): 0 でない符号を持つ各ブロックで、最大の |符号| が E4M3 の最大の
  半分 (224) 以上で、そのブロックのスケールが有限で正であること (0・負・inf・NaN のスケールは間隔にならない)。
  スケールを最大値の規則で決めても、2 の累乗に切り上げても、この範囲に入る。満たさない
  テンソルは、粗い格子がフル精度の重みの代わりにならないので比べない (未対応。理由と照合の数を行に残す。
  ``full_side_grid_coarse``)。全符号が 0 のブロックは条件の外にしない (元どうしの比較では間隔 0 で比べる)。そのスケールは
  値に効かないので 0・負でもよいが、inf・NaN なら満たさない (復元値が NaN になる。数は別に
  ``n_blocks_all_zero_scale_not_finite``)。
- 0 の符号: 入力がちょうど -0 の要素を +0 の符号にする量子化 (符号を x < 0 で決める) は、どちらも 0 に復元される
  ので再現に数え、数を規則の ``negative_zero_stored_as_positive`` に記録する。0 に丸まる小さな負の値は対象外。
- 読まないもの (未対応として理由つきで行に残す): 圧縮されたブロックスケール (``weight_scale.csf32_*`` など)、
  タイルに並べ替えたブロックスケール、要素が 2 つ以上の大域スケール、フル精度側が量子化済みで復元のしかたが
  分からないもの (整数の重み、形の合わないスケールなど)。
"""
from __future__ import annotations

import threading

import numpy as np

from ...core import io_safetensors as io
from ...core import io_ext as iox
from .base import MeasureContext, QuantFormat
from .measure import (_BlockAcc, _block_amax, _chunks, _rel_per_block, full_nonfinite, full_nonfinite_reason,
                      measure_grid)
from .spectral import _sel

BLOCK = 16
E2M1 = io.FloatFormat("e2m1", 2, 1, 1, False, True)
E4M3 = io.FP8_FORMATS["e4m3"]
E2M1_MAX = 6.0
E4M3_MAX = 448.0
E4M3_MIN = 2.0 ** -9                    # E4M3 の最小の非ゼロ (非正規数)
TYPE_NAME = "NVFP4"
# 許容幅の単位丸め誤差: 量子化器はスケールの積 (または商)、逆数、x / スケールを float32 で計算する (最大 3 回の丸め。
# 余裕を見て float32 の単位丸め誤差 2^-24 の 4 回分)
SCALE_U = 2.0 ** -22
# 判定なしにする符号の食い違いの割合の下限 (規則の再量子化・格納スケールの下の最近接の両方で、これを超える)
NOT_ROUNDING_MIN_FRAC = 0.01
# 判定なしにするブロックスケールの食い違いの割合の下限 (大域スケールが再現したとき。最良の規則でこれを超える)
NOT_ROUNDING_MIN_SCALE_FRAC = 0.10

STYLES = {
    "modelopt": {"codes": "weight", "global": "weight_scale_2", "global_op": "mul"},
    "compressed-tensors": {"codes": "weight_packed", "global": "weight_global_scale", "global_op": "div"},
}

# 大域スケールを格納された値のまま使う規則 (ブロックスケールと符号は x から作る)。大域スケールが、このテンソル
# (共有する組があれば組) の最大値より小さくないこと (切り詰めが起きないこと) を条件にする。大域スケールの最大値を
# このテンソルより広い範囲で取った量子化 (校正で他の重みも見た場合など) は、大域スケールだけが再現しない
STORED_GLOBAL_RULE = ("block scales from x with the stored global scale (the stored global scale must cover the "
                      "largest |x| of the tensor, or of its group sharing the global scale, so nothing is clipped, "
                      "and must not make a block scale that is an E4M3 normal number under the max rule fall to a "
                      "subnormal, the lower limit or zero; for a global scale taken over more than this tensor's own "
                      "weights)")

# 再量子化の行の符号の規則の説明 (-0 の流儀と詰め物を含む)
CODE_RULE = ("codes = E2M1 round-nearest-even of float32(x op scale) with saturation at 6; scales computed in float32 "
             "from the full-precision x; an input of exactly -0 stored with the +0 code (a quantizer that takes the "
             "sign from x < 0) counts as a match only if every exact -0 of the tensor is stored that way "
             "(negative_zero_stored_as_positive); padding columns must hold code 0 (padding_codes_nonzero)")
STORED_GLOBAL_FLOOR = ("the stored global scale must not be so coarse that a block whose scale is an E4M3 normal "
                       "number under the max rule falls to a subnormal, the lower limit or zero "
                       "(n_blocks_lost_precision = 0); global_scale_ratio = stored / max-rule global scale "
                       "(the inverse for compressed-tensors), 1 = the max rule, larger = coarser")

# 再量子化の規則の候補 (流儀ごとに、この順に試して再現した時点で止める)
NVFP4_RULES = {
    "modelopt": (
        ("tensor_amax:div", "weight_scale_2 = float32(amax) / 2688; block = E4M3(clamp(float32(amax_block) / "
                            "(6 * weight_scale_2), 2^-9, 448)) (1 if 0); codes = E2M1(x / (block * weight_scale_2))"),
        ("tensor_amax:mul_recip", "same scales; codes = E2M1(x * (1 / (block * weight_scale_2)))"),
        ("group_amax:div", "as tensor_amax:div with amax = max over the group sharing the global scale"),
        ("group_amax:mul_recip", "as tensor_amax:mul_recip with amax = max over the group"),
        ("stored_global:div", STORED_GLOBAL_RULE + "; codes = E2M1(x / (block * weight_scale_2))"),
        ("stored_global:mul_recip", "as stored_global:div; codes = E2M1(x * (1 / (block * weight_scale_2)))"),
    ),
    "compressed-tensors": (
        ("tensor_amax:div", "weight_global_scale = float32(2688 / amax); block = E4M3(weight_global_scale * "
                            "(amax_block / 6)) (0.125 if 0); codes = E2M1(x / (block / weight_global_scale))"),
        ("group_amax:div", "as tensor_amax:div with amax = max over the group sharing the global scale"),
        ("stored_global:div", STORED_GLOBAL_RULE + "; codes = E2M1(x / (block / weight_global_scale))"),
    ),
}

_LOCK = threading.Lock()


def _e4m3_codes(v) -> np.ndarray:
    """正の値 → E4M3 の符号 (最近接偶数、448 で飽和。NaN は 0xFF)。"""
    _, c = iox.round_to_format(np.asarray(v, dtype=np.float64), E4M3)
    return (c & 0xFF).astype(np.uint8)


_E4M3_TABLE = io.float_table(E4M3)
_CODE_0125 = int(_e4m3_codes(np.array([0.125]))[0])


def unpack_e2m1(raw: np.ndarray) -> np.ndarray:
    """詰めた U8 [..., k] → 符号 [..., 2k] (uint8、下位ニブルが偶数番目の列)。"""
    raw = np.asarray(raw, dtype=np.uint8)
    out = np.empty(raw.shape[:-1] + (raw.shape[-1] * 2,), np.uint8)
    out[..., 0::2] = raw & 0x0F
    out[..., 1::2] = raw >> 4
    return out


def pack_e2m1(codes: np.ndarray) -> np.ndarray:
    """符号 [..., 2k] → 詰めた U8 [..., k] (unpack_e2m1 の逆)。"""
    c = np.asarray(codes, dtype=np.uint8) & 0x0F
    return (c[..., 0::2] | (c[..., 1::2] << 4)).astype(np.uint8)


def _layout(st, qn):
    """量子化側の名前 qn が NVFP4 の符号のテンソルなら、流儀と付随テンソルの名前 (ヘッダだけを見る)。"""
    if qn not in st or st[qn].dtype != "U8":
        return None
    leaf = qn.rsplit(".", 1)[-1]
    for style, d in STYLES.items():
        if leaf != d["codes"]:
            continue
        stem = qn[:-len(leaf)]
        g = stem + d["global"]
        if g not in st:
            return None
        bs = stem + "weight_scale"
        return {"style": style, "stem": stem, "module": stem[:-1], "codes": qn,
                "block_scale": bs if bs in st else None, "global_scale": g}
    return None


def _index(quant) -> dict:
    """量子化側の NVFP4 の重みの一覧 (読み口ごとに 1 度だけ作る)。"""
    with _LOCK:
        c = quant.__dict__.get("_nvfp4_index")
        if c is None:
            st = quant.st
            lays = {}
            parts: dict = {}
            for n in st.names():
                lay = _layout(st, n)
                if lay is not None:
                    lays[n] = lay
                if ".weight_scale." in n:
                    parts.setdefault(n.split(".weight_scale.")[0] + ".", []).append(n)
            by_parent: dict = {}
            for n, lay in lays.items():
                by_parent.setdefault((lay["module"].rpartition(".")[0], lay["style"]), []).append(n)
            c = {"layouts": lays, "by_parent": by_parent, "scale_parts": parts, "global_bits": {}}
            quant._nvfp4_index = c
    return c


def _global_bits(quant, name) -> int | None:
    idx = _index(quant)
    with _LOCK:
        if name in idx["global_bits"]:
            return idx["global_bits"][name]
    info = quant.st[name]
    v = None
    if info.dtype == "F32" and info.nbytes == 4:
        v = int(io.load_raw(info).view("<u4")[0])
    with _LOCK:
        idx["global_bits"][name] = v
    return v


def _global_group(ctx: MeasureContext, lay: dict, own_amax) -> dict | None:
    """大域スケールを共有する組 (同じ親のモジュールの下で、大域スケールのバイトが等しい NVFP4 の重み)。
    組の最大値はフル精度側の各テンソルの |x| の最大。組が無ければ None。"""
    quant, full = ctx.quant, ctx.full
    idx = _index(quant)
    sibs = idx["by_parent"].get((lay["module"].rpartition(".")[0], lay["style"]), [])
    if len(sibs) < 2:
        return None
    mine = _global_bits(quant, lay["global_scale"])
    members = [n for n in sibs if _global_bits(quant, idx["layouts"][n]["global_scale"]) == mine]
    if len(members) < 2:
        return None
    fnames = [idx["layouts"][n]["stem"] + "weight" for n in sorted(members)]
    missing = [f for f in fnames if full.kind != "safetensors" or f not in full.st]
    if missing:
        return {"members": fnames, "available": False,
                "reason": f"full-precision tensor(s) of the group not found: {missing[:5]}"}
    amax = np.float32(own_amax)
    for f in fnames:
        if f == ctx.fn:
            continue
        Y = _load_full_x(full, f)
        if Y.size:
            amax = max(amax, np.float32(np.abs(Y.astype(np.float32)).max()))
        del Y
    return {"members": fnames, "available": True, "amax": np.float32(amax)}


def _derive_scales(style: str, amax, bamax):
    """規則のスケール: (大域スケール float32, ブロックスケールの符号 uint8, 実効スケール float32 [m, ncb])。"""
    a = np.float32(amax)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if style == "modelopt":
            gs = np.float32(a / np.float32(2688.0))
            den = np.float32(np.float32(6.0) * gs)
            pbs = (bamax / den).astype(np.float32)
            pbs = np.where(pbs == 0, np.float32(1.0), pbs)
            pbs = np.clip(pbs, np.float32(E4M3_MIN), np.float32(E4M3_MAX))
            codes = _e4m3_codes(pbs)
            s_eff = (_E4M3_TABLE[codes].astype(np.float32) * gs).astype(np.float32)
        else:
            gs = np.float32(np.float32(2688.0) / a)
            if not np.isfinite(gs):
                gs = np.float32(1.0)
            bs = (gs * (bamax / np.float32(6.0)).astype(np.float32)).astype(np.float32)
            codes = _e4m3_codes(bs)
            codes = np.where(_E4M3_TABLE[codes] == 0, np.uint8(_CODE_0125), codes).astype(np.uint8)
            s_eff = (_E4M3_TABLE[codes].astype(np.float32) / gs).astype(np.float32)
    return gs, codes, s_eff


# フル精度側が量子化済みとみなす重みの型と、同じ stem に並ぶスケールの名前
FULL_QUANTIZED_DTYPES = ("F8_E4M3", "F8_E5M2", "U8", "I8")
FULL_SCALE_LEAVES = ("weight_scale", "weight_scale_inv", "weight_scale_2", "weight_global_scale", "scale_inv")


def _full_side_quantized(full, fn):
    """フル精度側の fn が量子化済み (FP8 / 整数の重みと、同じ stem のスケールのテンソル) なら、その型と
    スケールの名前。そうでなければ None (ヘッダだけを見る)。"""
    if getattr(full, "kind", None) != "safetensors" or fn not in full.st:
        return None
    dt = full.st[fn].dtype
    if dt not in FULL_QUANTIZED_DTYPES or not fn.endswith("weight"):
        return None
    stem = fn[:-len("weight")]
    scales = [stem + leaf for leaf in FULL_SCALE_LEAVES if stem + leaf in full.st]
    return {"dtype": dt, "scales": scales} if scales else None


FULL_FP8_DTYPES = {"F8_E4M3": "e4m3"}
FULL_FLOAT_SCALE_DTYPES = ("F32",)
FULL_SCALE_LEAF = "weight_scale_inv"
FULL_DEQUANT_RESULT = "bfloat16(float32(fp8) * float32(scale)), rounded to nearest even"
FULL_DEQUANT_LAYOUT = ("F8_E4M3 weight [m, n] with an F32 <m>.weight_scale_inv of shape [ceil(m/bm), ceil(n/bn)], "
                       "bm and bn powers of two of at least 2 (a 2-D block scale, multiplied)")
# フル精度側の FP8 の格子が粗すぎないことの条件: 0 でない符号を持つ各ブロックで、最大の |符号| が E4M3 の最大の
# この割合以上 (スケールを最大値の規則で決めても、2 の累乗に切り上げても、最大の符号はこの範囲に入る)
FULL_GRID_MIN_FRAC = 0.5
FULL_GRID_MIN = FULL_GRID_MIN_FRAC * E4M3_MAX
FULL_GRID_RULE = (f"an F8_E4M3 full-precision weight with block scales stands for the full-precision weights only on a "
                  f"grid that is not too coarse: in every block that has a nonzero code, the largest |code| is at least "
                  f"half the E4M3 maximum (at least {FULL_GRID_MIN:g}, the maximum being {E4M3_MAX:g}; block scales by the max rule, or by the "
                  "max rule rounded up to a power of two, give this), and the block scale is finite and positive (a "
                  "zero, negative, infinite or NaN scale does not give a spacing to compare with; counted as "
                  "n_blocks_scale_not_positive); a block with a NaN code does not meet it; a "
                  "block whose codes are all zero is not exempt (where sources are compared, it is compared with "
                  "spacing 0), and its scale, which does not change its values, may be zero or negative but must be "
                  "finite (an infinite or NaN scale makes the values NaN; counted as "
                  "n_blocks_all_zero_scale_not_finite); a tensor whose full-precision side does not meet it is not compared with that side "
                  "(kind unsupported, full_side_grid_coarse, with the block counts in full_side_dequant.grid); block "
                  "scales coarser than this are beyond it even when the weights are benign")


def full_side_dequant_params() -> dict:
    """レポートの params.nvfp4.full_side_dequant (復元の配置・結果・格子の条件)。NVFP4 の行を測らない部分実行でも、
    復元して比べる扱いが有効なら quantstatic がこれを出す (理由の文・notes の参照先)。"""
    return {"layout": FULL_DEQUANT_LAYOUT, "result": FULL_DEQUANT_RESULT,
            "other_quantized_full_sides": "unsupported, with the reason",
            "grid_rule": FULL_GRID_RULE}


def _full_dequant_layout(full, fn):
    """フル精度側が量子化済みで、復元のしかたが分かるなら {"kind", "scale", "block"}。分からなければ
    {"reason": ...}。量子化済みでなければ None (ヘッダだけを見る)。

    復元するのは、実物で式を確かめた配置だけ (``FULL_DEQUANT_LAYOUT``): FP8 (E4M3) の重みと、2 次元のブロックごとの
    F32 のスケール ``weight_scale_inv`` (ブロックの辺は 2 以上の 2 のべき、復元は掛ける)。E5M2、E8M0 の指数、
    行だけのブロック、ほかの名前・型のスケールは、理由つきの未対応にする。"""
    fq = _full_side_quantized(full, fn)
    if fq is None:
        return None
    info = full.st[fn]
    if info.dtype not in FULL_FP8_DTYPES or len(info.shape) != 2:
        return {"reason": f"{info.dtype}{list(info.shape)} weight; only {FULL_DEQUANT_LAYOUT} is dequantized",
                "scales": fq["scales"]}
    m, n = (int(v) for v in info.shape)
    sn = fn[:-len("weight")] + FULL_SCALE_LEAF
    if sn in full.st:
        si = full.st[sn]
        sh = tuple(int(v) for v in si.shape)
        if si.dtype in FULL_FLOAT_SCALE_DTYPES and len(sh) == 2 and all(sh):
            bm, bn = -(-m // sh[0]), -(-n // sh[1])
            pow2 = all(v >= 2 and v & (v - 1) == 0 for v in (bm, bn))
            if pow2 and -(-m // bm) == sh[0] and -(-n // bn) == sh[1]:
                return {"kind": "fp8_block_scale", "scale": sn, "block": [bm, bn]}
    return {"reason": f"scale layout not recognized; only {FULL_DEQUANT_LAYOUT} is dequantized",
            "scales": fq["scales"]}


def _full_dequant(full, fn, lay: dict) -> np.ndarray:
    """``_full_dequant_layout`` の復元: FULL_DEQUANT_RESULT (float32 の配列で返す)。"""
    info = full.st[fn]
    m, n = (int(v) for v in info.shape)
    codes = io.decode_float_codes(io.load_raw(info), io.FP8_FORMATS[FULL_FP8_DTYPES[info.dtype]])
    codes = np.asarray(codes, np.float32).reshape(m, n)
    sc = io.load_tensor(full.st[lay["scale"]]).astype(np.float32)
    bm, bn = lay["block"]
    out = np.empty((m, n), np.float32)
    for a, b in _chunks((m, n)):
        S = np.repeat(sc[np.arange(a, b) // bm], bn, axis=1)[:, :n]
        out[a:b] = (codes[a:b] * S).astype(np.float32)
    u = out.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    r = np.where(np.isnan(out), out.view(np.uint32), r.astype(np.uint32))
    return r.astype(np.uint32).view(np.float32).reshape(m, n)


def _block_max_codes(raw: np.ndarray, block, shape) -> np.ndarray:
    """FP8 (E4M3) の符号 [m, n] のブロック ([bm, bn]、端は欠けてよい) ごとの最大の |符号| のビット (c & 0x7F。
    E4M3 の正の値は符号のビットの順に並ぶ。0x7E = 448、0x7F = NaN、0 = 全符号が 0)。[ceil(m/bm), ceil(n/bn)] の uint8。"""
    m, n = (int(v) for v in shape)
    bm, bn = (int(v) for v in block)
    sm, sn = -(-m // bm), -(-n // bn)
    C = np.asarray(raw, np.uint8).reshape(m, n)
    out = np.zeros((sm, sn), np.uint8)
    for i in range(sm):
        rows = C[i * bm:(i + 1) * bm] & np.uint8(0x7F)
        if n % bn:
            rows = np.pad(rows, ((0, 0), (0, sn * bn - n)))
        out[i] = rows.reshape(rows.shape[0], sn, bn).max(axis=(0, 2))
    return out


def _full_grid(bmax: np.ndarray, scale=None) -> dict:
    """``FULL_GRID_RULE`` の照合 (``_block_max_codes`` と、ブロックのスケール [ceil(m/bm), ceil(n/bn)] から)。0 でない
    符号を持つブロックのスケールが有限で正でなければ満たさない (数は n_blocks_scale_not_positive。あるときだけ記録)。
    全符号が 0 のブロックのスケールは、有限でなければ (inf・NaN) 満たさない。0・負は値に効かないので満たす側 (数は
    n_blocks_all_zero_scale_not_finite。あるときだけ記録)。"""
    v = _E4M3_TABLE[bmax.astype(np.int64)]
    nz = bmax != 0
    with np.errstate(invalid="ignore"):
        coarse = nz & ~(v >= FULL_GRID_MIN)              # NaN (0x7F) は満たさない側
    bad = np.zeros(bmax.shape, bool)
    zbad = np.zeros(bmax.shape, bool)
    if scale is not None:
        s = np.asarray(scale, np.float64).reshape(bmax.shape)
        with np.errstate(invalid="ignore"):
            bad = nz & ~(np.isfinite(s) & (s > 0))       # 0・負・inf・NaN のスケールは間隔にならない
        zbad = ~nz & ~np.isfinite(s)                     # 全符号 0 のブロック: inf・NaN だけ (0・負は値に効かない)
    out = {"n_blocks": int(bmax.size), "n_blocks_all_zero": int((~nz).sum()),
           "n_blocks_coarse": int(coarse.sum()), "ok": not bool(coarse.any() or bad.any() or zbad.any())}
    if coarse.any():
        nan = bmax == 0x7F
        fin = v[coarse & ~nan]
        out["n_blocks_nan"] = int(nan.sum())
        out["smallest_block_max"] = float(fin.min()) if fin.size else None
    if bad.any():
        out["n_blocks_scale_not_positive"] = int(bad.sum())
    if zbad.any():
        out["n_blocks_all_zero_scale_not_finite"] = int(zbad.sum())
    return out


def _require_e4m3(full, fn) -> None:
    """格子の条件・間隔の定数 (表、最大値、指数の位置) は E4M3 のもの。ほかの形式を ``FULL_FP8_DTYPES`` に足したときに
    黙って E4M3 として読まないように止める。"""
    dt = full.st[fn].dtype
    if FULL_FP8_DTYPES.get(dt) != "e4m3":
        raise ValueError(f"{fn}: the grid rule and the spacing are defined for F8_E4M3 only, not {dt}")


def full_grid(full, fn, lay: dict) -> tuple:
    """フル精度側の fn (``_full_dequant_layout`` の配置) の格子の条件の照合と、ブロックの最大の符号。"""
    _require_e4m3(full, fn)
    info = full.st[fn]
    bmax = _block_max_codes(io.load_raw(info), lay["block"], info.shape)
    sc = io.load_tensor(full.st[lay["scale"]]).astype(np.float32)
    return _full_grid(bmax, sc), bmax


def coarse_grid_reason(grid: dict) -> str:
    """``FULL_GRID_RULE`` を満たさないときの行の理由の文。"""
    nan = grid.get("n_blocks_nan") or 0
    nzb = grid["n_blocks"] - grid["n_blocks_all_zero"]
    bad = grid.get("n_blocks_scale_not_positive") or 0
    zbad = grid.get("n_blocks_all_zero_scale_not_finite") or 0
    parts = []
    if grid["n_blocks_coarse"]:
        parts.append(f"in {grid['n_blocks_coarse']} of {nzb} blocks with a nonzero code the largest |code| is below "
                     f"{FULL_GRID_MIN:g} (half the E4M3 maximum)" + (f" or is NaN ({nan} block(s))" if nan else ""))
    if bad:
        parts.append(f"in {bad} of {nzb} blocks with a nonzero code the block scale is not finite and positive")
    if zbad:
        parts.append(f"in {zbad} of {grid['n_blocks_all_zero']} blocks whose codes are all zero the block scale is "
                     "not finite")
    lead = ("on a grid coarser than params.nvfp4.full_side_dequant.grid_rule" if not (bad or zbad) else
            "that do not meet params.nvfp4.full_side_dequant.grid_rule")
    return (f"the full-precision side is F8_E4M3 with block scales {lead}: " + "; ".join(parts)
            + "; such a grid does not stand for the full-precision weights, so this tensor is not compared with it "
              "(full_side_dequant.grid); give a full-precision version whose block scales follow the max rule, or an "
              "unquantized one")


def _full_spacing(full, fn, lay: dict, bmax=None) -> np.ndarray:
    """``_full_dequant_layout`` の重みの格子の間隔 (要素ごと、float32): E4M3 の符号の間隔 (指数 0 は 2^-9、ほかは
    2^(指数 - 10)) × ブロックのスケール。bmax (``_block_max_codes``) を渡すと、全符号が 0 のブロックの間隔は 0
    (復元値はスケールによらず 0 で、間隔だけがスケールに比例して広がるため。``FULL_GRID_RULE``)。"""
    _require_e4m3(full, fn)
    info = full.st[fn]
    m, n = (int(v) for v in info.shape)
    e = ((io.load_raw(info).reshape(m, n) >> 3) & 0xF).astype(np.int32)
    sc = io.load_tensor(full.st[lay["scale"]]).astype(np.float32)
    bm, bn = lay["block"]
    if bmax is not None:
        sc = np.where(bmax == 0, np.float32(0.0), sc).astype(np.float32)
    out = np.empty((m, n), np.float32)
    for a, b in _chunks((m, n)):
        S = np.repeat(sc[np.arange(a, b) // bm], bn, axis=1)[:, :n]
        out[a:b] = np.ldexp(np.float32(1.0), np.maximum(e[a:b], 1) - 10).astype(np.float32) * S
    return out


def _load_full_x(full, fn):
    """フル精度側の値 (量子化済みで復元のしかたが分かるなら復元した値)。"""
    lay = _full_dequant_layout(full, fn)
    if lay is not None and "kind" in lay:
        return _full_dequant(full, fn, lay)
    return full.load_float(fn)


def _derive_block_scales(style: str, gs, bamax):
    """格納された大域スケール gs (float32、流儀どおりの値) からブロックスケールを作る。返り値は _derive_scales と同じ。"""
    gs = np.float32(gs)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if style == "modelopt":
            den = np.float32(np.float32(6.0) * gs)
            pbs = (bamax / den).astype(np.float32)
            pbs = np.where(pbs == 0, np.float32(1.0), pbs)
            pbs = np.clip(pbs, np.float32(E4M3_MIN), np.float32(E4M3_MAX))
            codes = _e4m3_codes(pbs)
            s_eff = (_E4M3_TABLE[codes].astype(np.float32) * gs).astype(np.float32)
        else:
            bs = (gs * (bamax / np.float32(6.0)).astype(np.float32)).astype(np.float32)
            codes = _e4m3_codes(bs)
            codes = np.where(_E4M3_TABLE[codes] == 0, np.uint8(_CODE_0125), codes).astype(np.uint8)
            s_eff = (_E4M3_TABLE[codes].astype(np.float32) / gs).astype(np.float32)
    return gs, codes, s_eff


def _covers(style: str, gs, amax) -> bool:
    """格納された大域スケールが最大値 amax を切り詰めずに表せるか (規則の大域スケール以上の粗さか)。"""
    a = np.float32(amax)
    if not np.isfinite(gs) or gs <= 0:
        return False
    if style == "modelopt":
        return bool(np.float32(gs) >= np.float32(a / np.float32(2688.0)))
    return bool(np.float32(gs) <= np.float32(np.float32(2688.0) / a)) if a > 0 else True


def _codes_match(x32, C2, s_eff, op: str):
    """実効スケール s_eff [m, ncb] (float32) で符号を作り、格納された符号 C2 と一致する数 (行のかたまりごと)。
    返り値 (一致する数, 入力がちょうど -0 で格納が +0 の数)。後者は符号を「x < 0」で決める実装の流儀 (-0 は
    正の 0 になる)。どちらの 0 も復元すると 0 なので、再現の判定では一致に数える (数は別に記録する)。流儀は
    1 本のテンソルの中で全部か 0 個: 入力がちょうど -0 で格納が -0 (符号 8) の要素も 1 つ以上あれば、流儀が
    混ざっているので後者を 0 として返す (一致に数えない)。"""
    m, n = x32.shape
    n_match = 0
    n_zero_sign = 0
    for a, b in _chunks((m, n)):
        S = np.repeat(s_eff[a:b], BLOCK, axis=1)[:, :n]
        xa = x32[a:b]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if op == "div":
                t = xa / S
            else:
                t = xa * (np.float32(1.0) / S)
        _, c = iox.round_to_format(t.astype(np.float32), E2M1)
        c = (c & 0x0F).astype(np.uint8)
        ne = c != C2[a:b]
        k = int(np.count_nonzero(ne))
        n_match += int(ne.size) - k
        if k:
            xm = xa[ne]
            n_zero_sign += int(((xm == 0) & np.signbit(xm) & (c[ne] == 8) & (C2[a:b][ne] == 0)).sum())
    if n_zero_sign:                             # 流儀が混ざっていないか (-0 を -0 の符号で格納した要素があるか)
        for a, b in _chunks((m, n)):
            xa = x32[a:b]
            if int(((xa == 0) & np.signbit(xa) & (C2[a:b] == 8)).sum()):
                return n_match, 0
    return n_match, n_zero_sign


def _normal_block_scales(style: str, gs, bamax) -> np.ndarray:
    """大域スケール gs の下で流儀の式が作るブロックスケールが E4M3 の正規数か (ブロックごと)。compressed-tensors は
    0 を 0.125 に置き換える前の値で見る (置き換えは精度の喪失を隠すため)。"""
    gs = np.float32(gs)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if style == "modelopt":
            codes = _derive_block_scales(style, gs, bamax)[1]
        else:
            codes = _e4m3_codes((gs * (bamax / np.float32(6.0)).astype(np.float32)).astype(np.float32))
    return (codes & 0x78) != 0


def _global_ratio(style: str, gstored, ref) -> float | None:
    """格納の大域スケールの粗さ: 格納の値 ÷ 最大値の規則の値 (modelopt。compressed-tensors は逆数を持つので
    規則の値 ÷ 格納の値)。1 が規則どおり、大きいほど粗い。"""
    a = np.float32(ref)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if style == "modelopt":
            rule_g = np.float32(a / np.float32(2688.0))
            v = float(np.float64(gstored) / np.float64(rule_g)) if rule_g > 0 else None
        else:
            rule_g = np.float32(np.float32(2688.0) / a)
            v = float(np.float64(rule_g) / np.float64(gstored)) if np.isfinite(rule_g) and gstored > 0 else None
    return v if v is not None and np.isfinite(v) else None


def nvfp4_requant(ctx: MeasureContext, lay: dict, X2, C2, bsc2, gbits: int, stored_eff,
                  n_pad_nonzero: int | None = None) -> dict:
    """自前の NVFP4 再量子化とバイト照合。規則の候補 (NVFP4_RULES) ごとに、大域スケールのバイト一致、
    ブロックスケールのバイト一致数、符号のバイト一致数 (負のゼロの符号ビットを含む) を数える。n_pad_nonzero: 詰め物の
    列の符号のうち 0 でないものの数 (詰め物があるとき。0 でなければどの規則でも再現にしない)。"""
    style = lay["style"]
    x32 = np.ascontiguousarray(X2, dtype=np.float32)
    bamax = _block_amax(x32, "block", [1, BLOCK])
    tamax = np.float32(np.abs(x32).max()) if x32.size else np.float32(0.0)
    out = {"attempted": True, "style": style, "n_scales": int(bsc2.size), "n_codes": int(C2.size),
           "code_rule": CODE_RULE, "rules": {}}
    pad_ok = not n_pad_nonzero
    if n_pad_nonzero is not None:
        out["padding_codes_nonzero"] = int(n_pad_nonzero)
    derived: dict = {}
    group = None
    reproduced_by = []
    global_from_tensor = False
    for tag, desc in NVFP4_RULES[style]:
        src, op = tag.split(":")
        if reproduced_by:
            out["rules"][tag] = {"rule": desc, "evaluated": False,
                                 "reason": "an earlier rule already reproduced the bytes"}
            continue
        if src == "stored_global":
            if any(v.get("global_scale_bytes_match") for v in out["rules"].values()):
                out["rules"][tag] = {"rule": desc, "evaluated": False,
                                     "reason": "the global scale was reproduced from x by an earlier rule"}
                continue
            if group is None:
                group = _global_group(ctx, lay, tamax) or {"available": False,
                                                          "reason": "no other tensor shares the global scale"}
            ref = group["amax"] if group.get("available") else tamax
            gstored = np.asarray(gbits, "<u4").reshape(1).view("<f4")[0]
            if src not in derived:
                derived[src] = _derive_block_scales(style, gstored, bamax)
            gs, codes, s_eff = derived[src]
            cov = _covers(style, gs, ref)
            # 粗さの下側: 最大値の規則なら正規数になるブロックで、格納の大域スケールの下のブロックスケールが非正規数・
            # 下限・0 に落ちていないこと (落ちたブロックは値の精度を失う)
            if "coarse" not in derived:
                nr = _normal_block_scales(style, _derive_scales(style, ref, bamax)[0], bamax)
                ns = _normal_block_scales(style, gs, bamax)
                derived["coarse"] = (int(nr.sum()), int((nr & ~ns).sum()))
            n_rule_normal, n_coarse = derived["coarse"]
            sb = int((codes == bsc2).sum())
            cb, zs = _codes_match(x32, C2, s_eff, op)
            r = {"rule": desc, "global_scale_bytes_match": False, "global_scale_source": "stored",
                 "global_scale_covers_amax": cov,
                 "amax_basis": "group" if group.get("available") else "tensor",
                 "global_scale_ratio": _global_ratio(style, gs, ref),
                 "n_blocks_normal_under_max_rule": n_rule_normal,
                 "n_blocks_lost_precision": n_coarse,
                 "scale_bytes_match": sb, "code_bytes_match": cb,
                 "reproduced": bool(cov and n_coarse == 0 and pad_ok and sb == out["n_scales"]
                                    and cb + zs == out["n_codes"])}
            if zs:
                r["negative_zero_stored_as_positive"] = zs
            out["rules"][tag] = r
            if r["reproduced"]:
                reproduced_by.append(tag)
            continue
        if src == "group_amax":
            if global_from_tensor:
                out["rules"][tag] = {"rule": desc, "evaluated": False,
                                     "reason": "the global scale was reproduced from the tensor's own amax"}
                continue
            if group is None:
                group = _global_group(ctx, lay, tamax) or {"available": False,
                                                          "reason": "no other tensor shares the global scale"}
            if not group.get("available"):
                out["rules"][tag] = {"rule": desc, "evaluated": False, "reason": group["reason"]}
                continue
        if src not in derived:
            derived[src] = _derive_scales(style, tamax if src == "tensor_amax" else group["amax"], bamax)
        gs, codes, s_eff = derived[src]
        gmatch = int(np.asarray(gs, np.float32).reshape(1).view("<u4")[0]) == gbits
        sb = int((codes == bsc2).sum())
        cb, zs = _codes_match(x32, C2, s_eff, op)
        if src == "tensor_amax" and gmatch:
            global_from_tensor = True
        r = {"rule": desc, "global_scale_bytes_match": bool(gmatch), "scale_bytes_match": sb,
             "code_bytes_match": cb,
             "reproduced": bool(gmatch and pad_ok and sb == out["n_scales"] and cb + zs == out["n_codes"])}
        if zs:
            r["negative_zero_stored_as_positive"] = zs
        out["rules"][tag] = r
        if r["reproduced"]:
            reproduced_by.append(tag)
    if group is not None and group.get("members"):
        out["global_scale_group"] = {"members": group["members"][:20], "n_members": len(group["members"]),
                                     "available": bool(group.get("available")),
                                     "basis": "same parent module and identical global scale bytes"}
    out["stored_scale_code_bytes_match"] = (
        _codes_match(x32, C2, stored_eff, "div")[0] if not reproduced_by else None)
    out["reproduced"] = bool(reproduced_by)
    out["reproduced_by"] = reproduced_by
    return out


def _assess(stats: dict, rq: dict) -> dict:
    """量子化前の重みの最近接丸めかどうかのデータ側の判定 (method)。"""
    out = {"judged": True}
    if stats.get("n_nonfinite"):
        # 量子化側の値 (復元値・ブロックのスケール・大域スケール) に有限でない値がある: 方式の違いとは読まない (判定ありの
        # まま規則に当てる。quantstatic の規則 quant_side_finite で fail。measure.QUANT_NONFINITE_RULE)
        out.update({"assessment": "quant_side_nonfinite",
                    "reason": f"{stats['n_nonfinite']} value(s) of the quantized side (codes times the block and global "
                              "scales) are not finite; that is not a difference of quantization method, so the tensor "
                              "is judged by the rules (quant_side_finite fails)"})
        return out
    if not rq.get("attempted"):
        out.update({"assessment": "not_assessed",
                    "reason": "re-quantization not attempted; the tensor is judged by the rules"})
        return out
    n = stats["n_elements"] or 0
    ev = [r for r in rq["rules"].values() if r.get("evaluated", True)]
    gm = any(r["global_scale_bytes_match"] for r in ev)
    best = max((r["code_bytes_match"] for r in ev), default=0) / n if n else 1.0
    nsc = rq.get("n_scales") or 0
    best_s = max((r["scale_bytes_match"] for r in ev), default=0) / nsc if nsc else 1.0
    stored_bad = stats["n_code_mismatch_unexplained"] / n if n else 0.0
    out.update({"global_scale_reproduced": gm, "frac_block_scales_matching_best_rule": best_s,
                "frac_codes_matching_best_rule": best,
                "frac_codes_not_nearest_stored_scales": stored_bad,
                "threshold_frac": NOT_ROUNDING_MIN_FRAC,
                "threshold_scale_frac": NOT_ROUNDING_MIN_SCALE_FRAC})
    scales_not_from_x = (not gm) or (1.0 - best_s > NOT_ROUNDING_MIN_SCALE_FRAC)
    if rq.get("reproduced"):
        out["assessment"] = "rounding_reproduced"
    elif (scales_not_from_x and 1.0 - best > NOT_ROUNDING_MIN_FRAC
          and stored_bad > NOT_ROUNDING_MIN_FRAC):
        out.update({"judged": False, "assessment": "not_rounding_of_full",
                    "reason": "the scales are not reproduced from x by any rule (global scale, or more than "
                              f"{NOT_ROUNDING_MIN_SCALE_FRAC:g} of the block scales), and the codes differ "
                              "both from the re-quantization and from the nearest codes under the stored "
                              "scales; the stored values are not a nearest rounding of these full-precision "
                              "weights (quantization-aware training or distillation, error-compensating "
                              "rounding, transforms folded into the weights, a different full-precision "
                              "source, or modified weights); not judged"})
    elif stats["n_code_mismatch_unexplained"] == 0:
        out["assessment"] = "nearest_under_stored_scales"
    else:
        out["assessment"] = "codes_differ"
    return out


def _block_stats(sums: dict, stored_grid, exp_grid) -> dict:
    """ブロック (1 × 16) ごとの統計。stored_grid: 格納の実効スケール、exp_grid: amax / 6 (x だけから決めた期待)。"""
    g = sums["err2"].shape
    bacc = _BlockAcc(BLOCK, "scale_block")
    eg = np.asarray(exp_grid, np.float64).reshape(g)
    sg = np.abs(np.asarray(stored_grid, np.float64)).reshape(g)
    ez = eg == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ez, np.nan, sg / np.where(ez, 1.0, eg))
    rel = _rel_per_block(sums["err2"].reshape(g), sums["x2"].reshape(g))
    bacc.add(0, ratio.ravel(), ez.ravel(), sums["clipped"].reshape(g).ravel().astype(np.int64),
             rel.ravel())
    return bacc.stats()


def _stored_global_summary(meas: list) -> dict:
    """``stored_global`` の規則で再現した行の大域スケールの倍率 (格納 ÷ 最大値の規則) の範囲。"""
    vals = []
    for r in meas:
        rq = r.get("requant") or {}
        for t in rq.get("reproduced_by") or ():
            if t.startswith("stored_global:"):
                v = rq["rules"][t].get("global_scale_ratio")
                if v is not None:
                    vals.append((v, r["tensor"]))
    return {"n_reproduced": len(vals),
            "global_scale_ratio": {"min": min(vals)[0] if vals else None, "max": max(vals)[0] if vals else None,
                                   "max_tensor": max(vals)[1] if vals else None},
            "floor": STORED_GLOBAL_FLOOR}


def _nvfp4_rows(rows) -> list:
    return [r for r in rows or () if r.get("quant_type") == TYPE_NAME]


class NVFP4(QuantFormat):
    kind = "nvfp4"
    has_scale = True
    checks_full_finite = True    # 比べる値はフル精度側の FP8 を復元したものでありうる (measure の中で確かめる)
    results_key = "nvfp4"
    results_optional = True

    def detect(self, full, fn, quant, qn) -> bool:
        return quant.kind == "safetensors" and _layout(quant.st, qn) is not None

    def is_aux_name(self, name: str, quant=None) -> bool:
        """大域スケールと圧縮したブロックスケールの部分。quant を渡したときは、同じ stem に NVFP4 の符号のテンソル
        (``_layout``) があるときだけ補助とする (ほかの形式の入力の対応づけを変えない)。"""
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("weight_scale_2", "weight_global_scale"):
            stem = name[:-len(leaf)]
        elif ".weight_scale.csf32_" in name:
            stem = name.split(".weight_scale.csf32_")[0] + "."
        else:
            return False
        if quant is None:
            return True
        if getattr(quant, "kind", None) != "safetensors":
            return False
        lays = _index(quant)["layouts"]
        return (stem + "weight") in lays or (stem + "weight_packed") in lays

    def full_side_aux(self, full, fn, quant, qn) -> list:
        lay = _full_dequant_layout(full, fn)
        return [lay["scale"]] if lay is not None and "kind" in lay else []

    def full_name_for(self, quant, name: str):
        if quant.kind != "safetensors" or not name.endswith("weight_packed"):
            return None
        lay = _layout(quant.st, name)
        if lay is None or lay["style"] != "compressed-tensors":
            return None
        return lay["stem"] + "weight"

    def shape_matches(self, full, fn, quant, qn) -> bool:
        fs, qs = full.shape(fn), quant.shape(qn)
        if not fs or len(fs) != len(qs) or fs[:-1] != qs[:-1]:
            return False
        n, pc = fs[-1], qs[-1] * 2
        return pc == n or pc == -(-n // BLOCK) * BLOCK

    def used_aux_tensors(self, quant) -> set:
        idx = _index(quant)
        used = set()
        for lay in idx["layouts"].values():
            used.add(lay["global_scale"])
            if lay["block_scale"]:
                used.add(lay["block_scale"])
            else:
                used.update(idx["scale_parts"].get(lay["stem"], ()))
        return used

    def measure(self, ctx: MeasureContext):
        quant, qn, X, row = ctx.quant, ctx.qn, ctx.X, ctx.row
        st = quant.st
        lay = _layout(st, qn)
        row["quant_type"] = TYPE_NAME
        d = STYLES[lay["style"]]
        scheme = {"format": "nvfp4", "style": lay["style"], "codes": qn,
                  "block_scale": lay["block_scale"], "global_scale": lay["global_scale"],
                  "dequant": ("e2m1 * E4M3(block_scale) * global_scale" if d["global_op"] == "mul"
                              else "e2m1 * E4M3(block_scale) / global_scale"),
                  "block": [1, BLOCK]}

        def unsupported(reason):
            row.update({"kind": "unsupported", "reason": reason, "scheme": scheme})
            return None
        fl = _full_dequant_layout(ctx.full, ctx.fn)
        if fl is not None and "kind" not in fl:
            scheme["full_side_scales"] = fl["scales"]
            return unsupported(
                f"the full-precision side is itself quantized ({ctx.full.st[ctx.fn].dtype} with scale tensor(s) "
                f"{', '.join(fl['scales'])}; {fl['reason']}); its values cannot be dequantized here, so it "
                "cannot be compared with this tensor; give an unquantized (BF16 / F16 / F32) version on the "
                "full-precision side")
        if fl is not None:
            grid, _ = full_grid(ctx.full, ctx.fn, fl)
            scheme["full_side_dequant"] = {"kind": fl["kind"], "scale": fl["scale"], "block": fl["block"],
                                           "result": FULL_DEQUANT_RESULT, "grid": grid}
            if not grid["ok"]:                  # 粗い格子の元とは比べない (FULL_GRID_RULE)
                row["full_side_grid_coarse"] = True
                return unsupported(coarse_grid_reason(grid))
            X = _full_dequant(ctx.full, ctx.fn, fl)
        nf = full_nonfinite(X)                  # 比べる値 (復元したものを含む) が有限でなければ比べない
        if nf is not None:
            row["full_side_nonfinite"] = nf
            return unsupported(full_nonfinite_reason(nf))
        if lay["block_scale"] is None:
            parts = _index(quant)["scale_parts"].get(lay["stem"], [])
            return unsupported(
                f"block scale tensor {lay['stem']}weight_scale not found"
                + (f"; the block scales are stored in another encoding ({', '.join(sorted(parts)[:5])}), "
                   "for example compressed, which is not read" if parts else ""))
        bsi, gi = st[lay["block_scale"]], st[lay["global_scale"]]
        qshape = tuple(st[qn].shape)
        n = int(X.shape[-1])
        ncb = -(-n // BLOCK)
        want_bs = qshape[:-1] + (ncb,)
        if bsi.dtype != "F8_E4M3":
            return unsupported(f"block scale dtype {bsi.dtype} (expected F8_E4M3)")
        if tuple(bsi.shape) != want_bs:
            return unsupported(f"block scale shape {list(bsi.shape)} does not match 16-element blocks of the "
                               f"weight (expected {list(want_bs)}); tiled or swizzled block-scale layouts are "
                               "not read")
        if gi.dtype != "F32" or gi.nbytes != 4:
            return unsupported(f"global scale {gi.dtype}{list(gi.shape)} (expected F32 with one element)")
        C = unpack_e2m1(io.load_raw(st[qn]).reshape(qshape))
        pad = C.shape[-1] - n
        if pad:
            scheme["padded_columns"] = int(pad)
            scheme["n_padding_codes_nonzero"] = int((C[..., n:] != 0).sum())
            C = np.ascontiguousarray(C[..., :n])
        bsc = io.load_raw(bsi).reshape(bsi.shape)
        graw = io.load_raw(gi)
        gbits = int(graw.view("<u4")[0])
        g = float(graw.view("<f4")[0])
        scheme["global_scale_value"] = g
        s_blk = _E4M3_TABLE[bsc.astype(np.int64)]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            s_eff = s_blk * g if d["global_op"] == "mul" else s_blk / g
        X2 = X.reshape(-1, n)
        C2 = C.reshape(-1, n)
        s_eff2 = s_eff.reshape(-1, ncb)
        S2 = np.repeat(s_eff2, BLOCK, axis=1)[:, :n]
        exp = _block_amax(X2, "block", [1, BLOCK]).astype(np.float64) / E2M1_MAX
        blk = {"kind": "block", "block": [1, BLOCK]}
        stats, D, N, NI = measure_grid(X2, C2, S2, E2M1, SCALE_U, ctx.want, blocks=blk, exp_scale=exp)
        sums = stats.pop("_block_sums")
        stats["blocks"] = _block_stats(sums, s_eff2, exp)
        if ctx.requant:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                stored_eff = ((s_blk.astype(np.float32) * np.float32(g)) if d["global_op"] == "mul"
                              else (s_blk.astype(np.float32) / np.float32(g))).astype(np.float32)
            rq = nvfp4_requant(ctx, lay, X2, C2, bsc.reshape(-1, ncb), gbits,
                               stored_eff.reshape(-1, ncb), scheme.get("n_padding_codes_nonzero"))
        else:
            rq = {"attempted": False, "reason": "requant disabled (requant=False)"}
        row.update({"scheme": scheme, "stats": stats, "requant": rq, "method_assessment": _assess(stats, rq)})
        # スペクトル指標の部分: 2 次元以下は [行, n]、3 次元以上は [先頭軸, 中の軸の積, n] に見る
        vs = (X2.shape if X.ndim <= 2 else (X.shape[0], int(np.prod(X.shape[1:-1])), n))
        Xp = X.reshape(vs)
        mk = None
        if ctx.pieces:
            Cp, Sp = C2.reshape(vs), S2.reshape(vs)
            EGp = exp.reshape(vs[:-1] + (ncb,))

            def mk(e, a, b, Xp=Xp, Cp=Cp, Sp=Sp, EGp=EGp):
                return measure_grid(_sel(Xp, e, a, b), _sel(Cp, e, a, b), _sel(Sp, e, a, b), E2M1,
                                    SCALE_U, True, blocks=blk, exp_scale=_sel(EGp, e, a, b))[1:]
        else:
            del S2
        return Xp, D, N, NI, mk, 1

    def full_values(self, full, fn):
        return self.full_values_grid(full, fn)[:3]

    def full_values_grid(self, full, fn):
        """``full_values`` に、フル精度側の格子の条件 (``FULL_GRID_RULE``) の照合を足したもの (復元しない元は None)。
        全符号が 0 のブロックの間隔は 0。"""
        lay = _full_dequant_layout(full, fn)
        if lay is not None and "kind" in lay:              # 復元した値 (FULL_DEQUANT_RESULT) と、その格子の間隔
            grid, bmax = full_grid(full, fn, lay)
            return (_full_dequant(full, fn, lay), f"{full.dtype(fn)} with block scales",
                    _full_spacing(full, fn, lay, bmax), grid)
        return full.load_float(fn), full.dtype(fn), None, None

    def results_summary(self, rows: list):
        rs = _nvfp4_rows(rows)
        if not rs:
            return None
        meas = [r for r in rs if r.get("kind") == self.kind]
        rq = [r["requant"] for r in meas if (r.get("requant") or {}).get("attempted")]
        by: dict = {}
        for x in rq:
            for t in x.get("reproduced_by") or ():
                by[t] = by.get(t, 0) + 1

        def count(it):
            out: dict = {}
            for k in it:
                out[k] = out.get(k, 0) + 1
            return dict(sorted(out.items()))
        return {"n_tensors": len(rs), "n_measured": len(meas),
                "n_unsupported": sum(1 for r in rs if r.get("kind") == "unsupported"),
                "style": count(r["scheme"]["style"] for r in rs if r.get("scheme")),
                "requant": {"n_attempted": len(rq), "n_reproduced": sum(1 for x in rq if x["reproduced"]),
                            "reproduced_by": dict(sorted(by.items())),
                            "n_global_scale_reproduced": sum(
                                1 for x in rq if any(v.get("global_scale_bytes_match")
                                                     for v in x["rules"].values())),
                            "n_with_global_scale_group": sum(1 for x in rq if "global_scale_group" in x)},
                "stored_global": _stored_global_summary(meas),
                "method": count(r["method_assessment"]["assessment"] for r in meas),
                "n_not_judged": sum(1 for r in meas if r["method_assessment"]["judged"] is False),
                "n_padded": sum(1 for r in meas if "padded_columns" in r["scheme"])}

    def params_expected_step(self, rows=None) -> dict:
        if not _nvfp4_rows(rows):
            return {}
        return {"nvfp4": "scale = amax(16-element block) / 6 (E2M1 max), unrounded; compared with the "
                         "stored two-level scale (block scale x global scale)"}

    def params_extra(self, rows=None) -> dict:
        if not _nvfp4_rows(rows):
            return {}
        return {"nvfp4": {
            "format": "E2M1 codes (0, 0.5, 1, 1.5, 2, 3, 4, 6 and negatives; no inf or NaN), 16-element "
                      "blocks along the last axis with an F8_E4M3 block scale, one F32 global scale per "
                      "tensor; two codes per byte, low nibble = even column",
            "styles": {"modelopt": "<m>.weight (U8), <m>.weight_scale (F8_E4M3), <m>.weight_scale_2 (F32); "
                                   "dequant = e2m1 * block_scale * weight_scale_2",
                       "compressed-tensors": "<m>.weight_packed (U8), <m>.weight_scale (F8_E4M3), "
                                             "<m>.weight_global_scale (F32); dequant = e2m1 * block_scale / "
                                             "weight_global_scale"},
            "step_definition": "t = x / effective scale (block scale x or / global scale); step = E2M1 grid "
                               "spacing on the side of t (0.5, 1 or 2; beyond +-6 the inner spacing 2); "
                               "dev = |t - q| / step",
            "beyond_scale_rounding": f"|t - q| > 0.5*step + u*|t|, u = {SCALE_U!r} (the quantizer forms "
                                     "the scale product and x / scale in float32)",
            "block_unit": "1 x 16 block (the last block of a row may be shorter); step ratio = stored "
                          "effective scale / (amax / 6)",
            "requant_rules": {s: {t: dsc for t, dsc in rs} for s, rs in NVFP4_RULES.items()},
            "global_scale_group": "tensors under the same parent module whose stored global scales have "
                                  "identical bytes (fused projections share one global scale); the group "
                                  "amax is the max over their full-precision tensors",
            "not_judged_rule": "requant not reproduced; the scales not reproduced from x (the global scale "
                               "by no rule, or more than "
                               f"{NOT_ROUNDING_MIN_SCALE_FRAC:g} of the block scales under the best rule); "
                               f"and more than {NOT_ROUNDING_MIN_FRAC:g} of the codes differ both from the "
                               "best rule "
                               "and from the nearest codes under the stored scales (beyond scale rounding)",
            "not_read": "compressed block scales (e.g. weight_scale.csf32_*), tiled or swizzled "
                        "block-scale layouts, global scales with more than one element",
            "stored_global_floor": STORED_GLOBAL_FLOOR,
            "negative_zero": "an input of exactly -0 whose code is the +0 code counts as a match (both decode to 0; "
                             "a quantizer that takes the sign from x < 0) only when every exact -0 of the tensor is "
                             "stored that way; the number is recorded per rule as negative_zero_stored_as_positive, "
                             "so code_bytes_match + negative_zero_stored_as_positive = n_codes when reproduced",
            "padding": "padding columns (modelopt, columns up to a multiple of 16) must hold code 0 for a "
                       "reproduction (requant.padding_codes_nonzero)",
            "full_side_dequant": full_side_dequant_params(),
        }}

    def notes(self, rows) -> list:
        if not _nvfp4_rows(rows):
            return []
        return [
            "NVFP4: a tensor whose data show that it is not a nearest rounding of the given full-precision "
            "weights (see params.nvfp4.not_judged_rule) is not judged: it is left out of every rule and its "
            "quantization type is reported as uncovered, so the verdict cannot be pass; not judged means the "
            "method differs (quantization-aware training or distillation, error-compensating rounding, "
            "transforms folded into the weights) or the weights or the source differ, and is neither a pass "
            "nor a fail (results.summary.not_judged, results.rows[].method_assessment); the declaration key "
            "rounding_of_full_weights states the method instead of the data",
            "NVFP4: comparing with a full-precision version other than the one that was actually quantized "
            "gives deviations and code mismatches even for a faithful quantization (for example, a "
            "quantization made directly from an FP8 release differs at rounding boundaries from a separately "
            "converted BF16 copy of it); check which version was the source before reading a failure as a "
            "modification",
            "NVFP4: an FP8 (E4M3) full-precision side with a 2-D block F32 weight_scale_inv is "
            "dequantized as bfloat16(float32(fp8) * float32(scale)) before comparing "
            "(results.rows[].scheme.full_side_dequant); compressed or tiled block scales, multi-element "
            "global scales and other quantized full-precision sides are not read and are listed as "
            "unsupported with the reason; such an FP8 side is used only when its grid is not too coarse (in every "
            "block with a nonzero code the largest |code| is at least half the E4M3 maximum and the block scale is "
            "finite and positive; params.nvfp4.full_side_dequant.grid_rule), otherwise the tensor is unsupported "
            "(results.rows[].full_side_grid_coarse), even when the weights are benign",
            "NVFP4: known limit of the stored global scale rule (params.nvfp4.stored_global_floor): when the stored "
            "global scale is coarser than the max rule, a block whose values are tiny compared with the largest "
            "value of the tensor can fall from a normal E4M3 block scale to a subnormal one, and then the bytes "
            "made by that rule are not counted as reproduced (requant.rules[*].n_blocks_lost_precision > 0, the "
            "codes and scales may still match); the failure is on the safe side; if the reason of a not "
            "reproduced tensor is only such blocks, a declaration may set require_requant_reproduced: false (recorded "
            "as a relaxed default); that declaration takes the re-quantization rule away for the whole run (every "
            "tensor of every type, not only these blocks), so an NVFP4 type with a tensor that was re-quantized "
            "without reproducing is then treated like a type without a requantization guarantee (this applies to "
            "NVFP4 only): it stays uncovered (not judged) unless step_ratio_range and a relative error limit "
            "(max_block_rel_error or max_tensor_rel_error) are both declared for it",
        ]


FORMAT = NVFP4()
