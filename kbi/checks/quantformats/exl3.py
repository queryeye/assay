"""EXL3 (exllamav3) の safetensors (種別 "exl3"): 回転 (Hadamard 変換と符号・尺度のベクトル) をかけた重みを、16 × 16 の
タイル (256 要素) ごとに 1 本の輪状の trellis 符号にした形式。

出典: exllamav3 (MIT License、Copyright (c) 2025 Turboderp) の復号側のソース (タグ v1.6.4、コミット da68d57 の
ソースの木)。式の出どころはファイルごとに下の各定数・関数に書く。exllamav3 の README は EXL3 を QTIP (arXiv 2406.11235) の
変種と書いている。

- 保存: 量子化した Linear 1 本につき ``<m>.trellis`` (I16、[in/16, out/16, 16·K])、``<m>.suh`` (F16、[in])、``<m>.svh``
  (F16、[out])、符号帳の目印 ``<m>.mul1`` か ``<m>.mcg`` (I32、要素 1。値は読まず、有無で決める。どちらも無ければ 3INST)。
  in と out は 128 の倍数 (元の次元が 128 の倍数でなければ末尾をゼロで詰めた次元)。K (1 要素あたりのビット数) は
  ``trellis.shape[-1] / 16``。重みは (in, out) の向きで、フル精度側の ``<m>.weight`` (out, in) の転置にあたる。
- 復元: タイル (i, j) の 256 個の状態 (16 ビット) を輪から取り出し (状態 t は、輪の上の 16 ビットの窓。隣の状態とは
  K ビットずれる)、符号帳で値にし、テンソルコア向けの固定の置換でタイルの行優先の位置に置いて内側の行列 (in, out)
  を作る。それに 128 行ごとに左から H、行ごとに suh、128 列ごとに右から H、列ごとに svh を掛ける (H は 128 次の
  Sylvester 型の Hadamard 行列 / √128。対称で直交)。復元には乱数・校正データ・GPU は要らない。
- 半端な K (1.5 / 2.5 / 3.5、mul1 のみ): 状態ごとのずれが K の整数部と +1 を交互にとる。最後の次元は 16·K。
- 測るもの: 復元した Ŵ とフル精度の W の差 (テンソルの相対誤差、2^-K との比、回転後の空間と元の基底でのスペクトル)。
  EXL3 は要素ごとの丸めではないので、量子化ステップ単位の偏差・再量子化のバイト照合・ブロックの統計は当たらない
  (行の ``stats.not_applicable`` に理由)。合否の基準は持たない: 宣言の上限 (``max_tensor_rel_error``・
  ``spectral_ratio_max``) は当てて、超えれば fail にするが、EXL3 の型は被覆に数えない (verdict は not_judged まで。
  ``uncovered_types``)。比べなかった EXL3 のモジュール (未対応・形の不一致・対応しなかったもの。``names=`` で選ばなかった
  ものは除く) は、``allow_unsupported`` / ``allow_unmatched`` が true でも被覆の外にする (``uncovered_not_compared``)。
  測った行が 1 本も無い入力でも pass にならない。``spectral_ratio_max`` は EXL3 の行では回転後の空間の比 (下の
  ``SPECTRAL_RULE``) に当てる。この比は良性の入力でも、宣言の ``spectral_ratio_max`` の妥当範囲の上限 (ほかの形式の
  再量子化との比に合わせた値) を超えることがある。
- 詰め物は入力側 (詰めた行) と出力側 (詰めた列) に分けて記録する。出力側は 0 のはず (詰めた列の svh が 0) で、0 でない
  値は所見 ``exl3_output_padding_nonzero`` にする。
- 裏づけ: 3 つの符号帳の値・状態の取り出し・タイルの置換・Hadamard は、上の出典の式と、テストの固定値 (符号帳の
  sha256) と参照の実装で確かめた。3INST の符号帳の線形層を持つ実際の配布物では確かめていない (mcg と mul1 は実際の
  配布物の重みでも確かめた)。Hadamard は float32 の行列積なので、機械や行列のライブラリが違うと数値の末尾の桁が
  変わりうる。
- 量子化された埋め込みの表 (``<m>.signs`` を持つもの): ``<m>.trellis`` (I16、[行, 群·(1 + 16K)]) と ``<m>.signs`` (F16、
  [群, 256])。行を 256 列ずつの群に分け (末尾はゼロで詰める)、群ごとに F16 の尺度 1 語と 256·K ビットの輪 (mul1 の
  符号帳、巡回する trellis) を持つ。復元は群ごとに signs · WHT(符号帳(状態) · 尺度) (WHT は 256 次の正規化した
  Walsh-Hadamard)。型の名前は ``EXL3_<K>bpw_mul1_embedding`` (線形層とは別の型)。フル精度側の同名の ``<m>.weight``
  ([行, 列]、転置なし) と比べ、欄は線形層と同じ。上流の torch の復号 (ngram_codec.dequant_rows) と合成 (K = 1〜8) と
  実物 (K = 6) でビット単位で一致することを確かめた (テストは固定値で持つ)。配置が合わないものは理由の符号
  ``embedding_layout`` の未対応。``<m>.shard_<n>.trellis`` に分けた表は表として読まない。
- 読まないもの (未対応として理由つきで行に残す): 旧形式の符号ベクトル (``<m>.su`` / ``<m>.sv``)、配置の合わない量子化
  された埋め込み、目印が 2 つある・形や型が合わない配置、mul1 以外の半端な K、128 の倍数でない格納の次元、
  フル精度側の向きのままの格納 (転置でない)、フル精度側が量子化済みのもの。n-gram の表 (別ファイル) は対応づけない。
- 名前の対応: ``<m>.trellis`` ↔ フル精度側の ``<m>.weight``。それで対応しないモジュールは、規則 (``DERIVED_RULES``) に
  合うときだけフル精度側の別の格納の一部と比べる: 結ばれた出力層 (``lm_head`` だけ。設定で結ぶと宣言した埋め込みの
  表)、エキスパートごとの線形層 (エキスパートを束ねた 3 次元のテンソルの 1 つの行列とその行のかたまり。gate と up が
  半分ずつ並び、スケールを畳み込まない配置を前提にする。前提の違う配置は設定から見分けられないので、行の ``mapping.assumption`` に
  書く)、融合した q / k / v (融合した射影の行のかたまり) とそのバイアス (量子化されていないテンソル。値で比べる)。
  根拠 (設定の宣言・形・大きさの和・名前の番号) が足りなければ対応づけず、理由を ``mapping.exl3.not_derived`` に書く。
  規則で対応づけた行の相対誤差が同じ型のほかの行 (約 2^-K) より大きく離れるのは、規則の前提がこのファイルに当てはまら
  ないか、重みがフル精度側のものと違うかのどちらかで、ファイルからは区別できない。並びの違いなら約 1 以上だが、格納の
  重みに 1/d のスケールを畳み込んだ配置では約 |1/d - 1| (d = 2 で 0.5)、重みの一部だけが違うならもっと小さい。目安
  (``DERIVED_LARGE_REL_ERROR``。合否のしきい値ではない) 以上の本数を ``results.exl3.derived_rel_error_large`` と画面の
  注記に出す (0 本なら出さない)。判定は変えない。目安を下回っても、前提が合うことも重みがフル精度側のものであることも
  示さない。
"""
from __future__ import annotations

import functools
import math
import re
import threading

import numpy as np

from ...core import infile
from ...core import io_safetensors as io
from .base import DERIVED_LARGE_REL_ERROR, EXPERT_INDEX, MeasureContext, QuantFormat
from .measure import full_nonfinite, full_nonfinite_reason
from .spectral import SPECTRAL_MAX_ELEMS, top_sigmas

HAD = 128                                # Hadamard のブロック (in・out の両側)
TILE = 16                                # タイルの辺
TILE_ELEMS = TILE * TILE
# 符号帳の定数。出典: exllamav3 (タグ v1.6.4、コミット da68d57) の exllamav3/exllamav3_ext/quant/codebook.cuh (decode_3inst<cb>) と
# exllamav3/modules/quant/exl3_lib/quantize.py (codebook_mcg_mult / codebook_mul1_mult)
INST3_MULT, INST3_ADD = 89226354, 64248484      # 3INST: x * a + b (mod 2^32)
MCG_MULT = 0xCBAC1FED                           # mcg: x * a (mod 2^32)
MUL1_MULT = 0x83DCD12D                          # mul1: x * a (mod 2^32) の 4 バイトの和
LOP3_MASK, LOP3_XOR = 0x8FFF8FFF, 0x3B603B60    # 3INST / mcg: (x & mask) ^ xor を F16 2 つとみて足す
MUL1_K_INV_BITS, MUL1_K_BIAS_BITS = 0x1EEE, 0xC931   # mul1: F16(1024 + 和) * k_inv + k_bias (F16 の積和、1 回の丸め)
CODEBOOKS = ("3inst", "mcg", "mul1")
MARKERS = {"mcg": "mcg", "mul1": "mul1"}        # 目印のテンソルの名前の末尾 → 符号帳
AUX_LEAVES = ("suh", "svh", "mcg", "mul1", "su", "sv", "signs")
HALF_K = (1.5, 2.5, 3.5)                        # 半端な K (mul1 のみ)。出典: exllamav3/exllamav3_ext/quant/bits_k.cuh

NOT_APPLICABLE = {
    "dev_steps": "EXL3 does not round each weight to a grid: 256-element tiles are encoded as one tail-biting trellis "
                 "code, so a quantization step per element is not defined",
    "requant": "the codes are chosen with a Hessian from calibration data and from the earlier layers already "
               "quantized, which the files do not hold, so a re-quantization cannot be compared byte by byte",
    "blocks": "no per-block scale of a rounding grid (step ratio, clipped counts and block relative error are not "
              "defined)",
}

NO_PASS_CRITERION = ("EXL3 is reported as numbers only: this version has no pass criterion for EXL3, so its types are "
                     "not covered by any declared rule, EXL3 modules that were not compared (unsupported, shape "
                     "mismatch or not matched) are not covered either, even with allow_unsupported / allow_unmatched "
                     "= true, and the verdict is at most not_judged; declared limits (max_tensor_rel_error, "
                     "spectral_ratio_max) are still applied to EXL3 tensors and fail when exceeded")
NOT_TYPED = "EXL3 (type not read)"     # 型 (K と符号帳) をヘッダから読めなかったモジュールの被覆の単位
PADDING_RULE = ("padded rows and columns are left out of the comparison and recorded per side: input = the padded rows "
                "(input features) within the unpadded output columns; they only multiply padded inputs, which are "
                "zero unless the layer receives another layer's padded output; output = the padded columns (output "
                "features), all rows; they are trimmed, or passed to a layer that receives a padded input, so they "
                "are expected to be zero (the padded svh entries are zero) and nonzero values there are reported "
                "(finding exl3_output_padding_nonzero)")
OUTPUT_PADDING_NOTE = ("the padded output columns (output features added to reach a multiple of 128) of these tensors "
                       "hold nonzero reconstructed values; they are not compared with the full-precision weights, and "
                       "a layer whose padded output is passed to the padded input of the next layer would use them")

_LOCK = threading.Lock()


# --------------------------------------------------------------------------- 符号帳と詰め方

def _f16_bits(v: int) -> float:
    return float(np.array([v], np.uint16).view(np.float16)[0])


def _lop3_halves_sum(x: np.ndarray) -> np.ndarray:
    """3INST / mcg の後段: (x & 0x8fff8fff) ^ 0x3b603b60 を F16 の 2 つ (下位 16 ビットと上位 16 ビット) とみて足し、
    F16 に丸める (F16 の加算 1 回。和は float64 で厳密に作ってから 1 回だけ丸める)。出典: codebook.cuh (EXL3_CB_LOP3 と
    decode_3inst<0> / <1>)。"""
    y = ((x & np.uint64(LOP3_MASK)) ^ np.uint64(LOP3_XOR)).astype(np.uint32)
    lo = (y & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16).astype(np.float64)
    hi = (y >> np.uint32(16)).astype(np.uint16).view(np.float16).astype(np.float64)
    return (lo + hi).astype(np.float16)


def codebook_values(codebook: str) -> np.ndarray:
    """16 ビットの状態 65,536 通りの値 (float16 の配列。添字が状態)。式は exllamav3 の decode_3inst<cb> と同じ:

    - 3inst: x = s * 89226354 + 64248484 (mod 2^32)、mcg: x = s * 0xCBAC1FED (mod 2^32) → ``_lop3_halves_sum``。
    - mul1: x = s * 0x83DCD12D (mod 2^32)、b = x の 4 バイトの和、値 = F16((1024 + b) * k_inv + k_bias)
      (k_inv = F16 0x1eee、k_bias = F16 0xc931。F16 の積和 1 回の丸め。積と和は float64 で厳密)。"""
    s = np.arange(65536, dtype=np.uint64)
    m32 = np.uint64(0xFFFFFFFF)
    if codebook == "3inst":
        return _lop3_halves_sum((s * np.uint64(INST3_MULT) + np.uint64(INST3_ADD)) & m32)
    if codebook == "mcg":
        return _lop3_halves_sum((s * np.uint64(MCG_MULT)) & m32)
    if codebook == "mul1":
        x = (s * np.uint64(MUL1_MULT)) & m32
        b = (x & np.uint64(255)) + ((x >> np.uint64(8)) & np.uint64(255)) + \
            ((x >> np.uint64(16)) & np.uint64(255)) + (x >> np.uint64(24))
        h = 1024.0 + b.astype(np.float64)             # F16 0x6400 + 和 (1024..2044 は F16 で厳密)
        return (h * _f16_bits(MUL1_K_INV_BITS) + _f16_bits(MUL1_K_BIAS_BITS)).astype(np.float16)
    raise ValueError(f"unknown EXL3 codebook {codebook!r}")


_CB_CACHE: dict = {}


def _codebook32(codebook: str) -> np.ndarray:
    with _LOCK:
        v = _CB_CACHE.get(codebook)
        if v is None:
            v = codebook_values(codebook).astype(np.float32)
            _CB_CACHE[codebook] = v
    return v


def tile_perm() -> np.ndarray:
    """状態の番号 t (0..255) → タイルの行優先の位置 (行 = in の向き、列 = out の向き)。テンソルコアの断片の並びに
    合わせた固定の置換。出典: exllamav3/exllamav3_ext/cpu/moe_mul1.cpp (make_tc_perm) と
    exllamav3/modules/quant/exl3_lib/quantize.py (tensor_core_perm)。"""
    p = np.zeros(TILE_ELEMS, np.int64)
    for t in range(32):
        r0 = (t % 4) * 2
        c0 = t // 4
        for j, (r, c) in enumerate(((r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                                    (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8))):
            p[t * 8 + j] = r * TILE + c
    return p


_PERM = tile_perm()


def k_of_width(width: int):
    """trellis の最後の次元 (16 ビット語の数) → K (整数か半端)。読めない幅は None。"""
    if width <= 0 or width % 8:
        return None
    k2 = width // 8                      # 半ビット単位 (2K)
    if k2 % 2 == 0:
        k = k2 // 2
        return k if 1 <= k <= 8 else None
    k = k2 / 2
    return k if k in HALF_K else None


def state_windows(K) -> tuple:
    """状態 t (0..255) の 16 ビットの窓の位置: (上位の 32 ビット語の番号, 下位の 32 ビット語の番号, 右シフト)。
    窓の終わり b1 = ((t + 1) * 2K) // 2 + 128 * 2K (輪 1 周分を足して負にならないようにした位置)、b0 = b1 - 16。
    出典: exllamav3/exllamav3_ext/cpu/moe_mul1.cpp (state_end・decode_state_scalar。2K が奇数のとき半端な K) と
    exllamav3/exllamav3_ext/quant/exl3_dq.cuh (dq。整数の K)。"""
    k2 = int(round(2 * K))
    words32 = 4 * k2
    t = np.arange(TILE_ELEMS, dtype=np.int64)
    b1 = ((t + 1) * k2) // 2 + 128 * k2
    b0 = b1 - 16
    hi_word = (b0 // 32) % words32           # 窓の始まりを含む語 (64 ビットに合わせたときの上位)
    lo_word = ((b1 - 1) // 32) % words32     # 窓の終わりを含む語 (下位)
    shift = ((b1 - 1) // 32 + 1) * 32 - b1
    return hi_word, lo_word, shift


def decode_states(trellis_u16: np.ndarray, K) -> np.ndarray:
    """trellis [tk, tn, 16K] (uint16) → 状態 [tk, tn, 256] (uint16)。32 ビット語は 16 ビット語 2 つの little endian。"""
    tk, tn, w = trellis_u16.shape
    u32 = np.ascontiguousarray(trellis_u16).view("<u4").astype(np.uint64)      # [tk, tn, 8K]
    hi_w, lo_w, sh = state_windows(K)
    merged = (u32[..., hi_w] << np.uint64(32)) | u32[..., lo_w]
    return ((merged >> sh.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint16)


def decode_inner(trellis_u16: np.ndarray, K, codebook: str, out: np.ndarray | None = None) -> np.ndarray:
    """trellis → 回転後の空間の内側の行列 [tk*16, tn*16] (float32。値は F16 で厳密)。"""
    tk, tn, _ = trellis_u16.shape
    vals = _codebook32(codebook)[decode_states(trellis_u16, K)]                # [tk, tn, 256] 状態の順
    tiles = np.empty_like(vals)
    tiles[..., _PERM] = vals                                                    # 行優先のタイル
    w = tiles.reshape(tk, tn, TILE, TILE).transpose(0, 2, 1, 3).reshape(tk * TILE, tn * TILE)
    if out is not None:
        out[...] = w
        return out
    return np.ascontiguousarray(w)


def hadamard(n: int = HAD) -> np.ndarray:
    """Sylvester 型の Hadamard 行列 / √n (float64、対称で直交)。出典: exllamav3/util/hadamard.py (1 次から Sylvester の
    構成で 128 次を作る)。"""
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


_H32 = hadamard().astype(np.float32)


def _had_left(w: np.ndarray) -> np.ndarray:
    k, n = w.shape
    return (_H32 @ w.reshape(k // HAD, HAD, n)).reshape(k, n)


def _had_right(w: np.ndarray) -> np.ndarray:
    k, n = w.shape
    return (w.reshape(k, n // HAD, HAD) @ _H32).reshape(k, n)


# 復元の 2 つの関数は numpy の浮動小数点の警告 (有限でない suh・svh・尺度・符号からの invalid / overflow) を出さない。
# 有限でない復元値は呼び出し側が数えて未対応 (nonfinite) と所見にするので、値と判定は変わらない (標準エラーを汚さないだけ)
def _quiet(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with np.errstate(invalid="ignore", over="ignore"):      # 呼ぶたびに新しく作る (ワーカーのスレッドで共有しない)
            return fn(*a, **kw)
    return wrapper


@_quiet
def reconstruct(inner: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """内側の行列 (in, out) → 元の基底の重み (in, out): H を左から、suh を行に、H を右から、svh を列に (float32)。
    出典: exllamav3/modules/quant/exl3.py (LinearEXL3.get_weight_tensor)。"""
    w = _had_left(inner) * suh.astype(np.float32)[:, None]
    return _had_right(w) * svh.astype(np.float32)[None, :]


def rotate(w: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """``reconstruct`` の逆: 元の基底 (in, out) → 回転後の空間 (H は自分の逆)。suh・svh に 0 があれば使わない
    (呼び出し側が確かめる)。"""
    x = _had_right(w / svh.astype(np.float32)[None, :]) / suh.astype(np.float32)[:, None]
    return _had_left(x)


# --------------------------------------------------------------------------- ヘッダの読み取り

# --------------------------------------------------------------------------- 量子化された埋め込みの表
# 出典: exllamav3 (タグ v1.6.4、コミット da68d57) の exllamav3/modules/quant/exl3_lib/ngram_codec.py (形式の説明 1〜20 行、
# unpack_rows 66〜81 行、hadamard_rotate 84〜95 行、dequant_rows 98〜116 行)、exllamav3/modules/embedding.py (K と群の数
# 33〜37 行、復号と切り詰め 47〜57 行)、exllamav3/conversion/ngram.py (quantize_embedding。256 への詰め物と符号 115〜153 行)

EMB_GROUP = 256            # 埋め込みの群の幅 (ngram_codec.GROUP_DIM)。群ごとに 1 本の輪


EMB_CHUNK_ROWS = 4096      # 復元と回転をこの行数ずつ行う (一時配列の大きさを抑える)
EMB_NOT_APPLICABLE = {
    "dev_steps": "a quantized embedding table does not round each weight to a grid: each 256-element group of a row is "
                 "rotated (signs and a Hadamard transform) and encoded as one tail-biting trellis code with one F16 "
                 "scale, so a quantization step per element is not defined",
    "requant": "this check does not re-run the encoder (a trellis search per group), so the codes are not compared "
               "byte by byte with a re-quantization",
    "blocks": "one scale per 256-element group (ring), not the scale of a rounding grid (step ratio, clipped counts "
              "and block relative error are not defined)",
}
EMB_PADDING_RULE = ("a table whose number of columns is not a multiple of 256 is padded with zero columns to whole groups "
                    "before it is encoded; the decoder drops those columns, so they are left out of the comparison and "
                    "recorded only (stats.padding.columns)")


# params.exl3.not_read (EXL3 の全部の入力で 1 通り。params.exl3.embedding_table は読める表があるときだけ出るので、
# そこを指す句は「あるとき」と書く)
NOT_READ = ("quantized embedding tables (<m>.signs) whose layout is not the expected one (reason code embedding_layout "
            "in results.rows[].scheme.unsupported_code; when such a table has a row, its reason states the expected "
            "layout, which is also given in params.exl3.embedding_table when the "
            "quantized side has a readable table), legacy sign vectors (<m>.su / <m>.sv), two codebook markers, "
            "dimensions not multiples of 128, half-integer K without mul1, a trellis stored in the orientation of the "
            "full-precision weight, full-precision sides that are themselves quantized; separate n-gram tables and "
            "tables split into <m>.shard_<n>.trellis are not read as tables; each is listed as unsupported or "
            "unmatched with the reason")
EMB_PARAMS = {
    "format": "quantized embedding table: <m>.trellis (I16, [rows, groups * (1 + 16 * K)]) and <m>.signs (F16, "
              "[groups, 256]), K an integer 1 to 8, no suh / svh / codebook marker; each row is split into groups of "
              "256 columns (zero-padded to whole groups); a group is stored as one word holding an F16 scale and "
              "16 * K words holding a ring of 256 * K bits; type EXL3_<K>bpw_mul1_embedding",
    "reconstruction": "symbol i = bits [i * K, (i + 1) * K) of the ring (16-bit words, low bits first); state i = "
                      "symbols i, i - 1, ... stacked from bit 0 up (cyclic), 16 bits; values = mul1 codebook(state) * "
                      "scale; group = signs[g] * WHT(values), WHT = the orthonormal Walsh-Hadamard transform of size "
                      "256; the padded columns are dropped; computed in float32 (exllamav3 rounds the result to F16 "
                      "when it looks rows up; the comparison here uses the float32 values)",
    "metrics": "as for linear layers: tensor_rel_error over the (rows, columns) of the full-precision table, "
               "rel_error_over_2_pow_minus_k, and the spectral ratio of the error; the rotated basis is "
               "WHT(signs[g] * error) per group (padding included), the original basis is the error itself; with "
               "signs of +1 / -1 this rotation is an orthogonal transform within each row, so the two bases have the "
               "same singular values; the two reported ratios can still differ through the padded columns, which "
               "change the shape and rms used for the noise level, and through the error of the iterative estimate "
               "used for large matrices (shorter side above 1024: subspace iteration, whose estimate depends on the "
               "basis; more than the element limit in params.spectral.max_elements: the largest over row chunks, "
               "possibly from different chunks); scale_vectors records the ring scales and the signs (record only)",
    "padding": EMB_PADDING_RULE,
    "mapping": "<m>.trellis is compared with the full-precision <m>.weight of the same (rows, columns), rows equal "
               "and columns padded to groups * 256 (groups = ceil(columns / 256)); with an output layer tied to the "
               "embedding, the output layer (rule tied_embedding) and the table itself are two rows compared with "
               "the same full-precision embedding",
    "checked": "the decoding was compared with the torch decoder of exllamav3 (exl3_lib/ngram_codec.py, dequant_rows) "
               "run on the CPU, bit for bit, on synthetic rings for K = 1 to 8 and on a real file with K = 6; the "
               "tests of this product keep fixed hashes from that comparison; not checked: other K and tables whose "
               "number of columns is not a multiple of 256 (padded columns) on real files; the one real file "
               "checked holds one table and was made by a newer version of exllamav3 than the source read here; "
               "between the two versions the torch decoder is the same and the changes in the files that read and "
               "write embedding tables do not concern their storage format, decoding or how K and the number of "
               "groups are found; the GPU decoder of exllamav3 was not compared",
}
EMB_NOTE = ("EXL3: quantized embedding tables (<m>.trellis with <m>.signs) are reconstructed (groups of 256 columns, "
            "each a ring of the mul1 codebook with one scale, rotated by signs and a Walsh-Hadamard transform; "
            "params.exl3.embedding_table) and compared with the full-precision table like the linear layers; their "
            "type is EXL3_<K>bpw_mul1_embedding")


def embedding_k(width: int, groups: int):
    """埋め込みの表の trellis の幅 (行あたりの 16 ビット語の数) と群の数 → K (1〜8 の整数)。読めなければ None。
    1 群 = 1 + 16·K 語 (先頭の 1 語が F16 の尺度、残り 16·K 語が 256·K ビットの輪)。"""
    if groups <= 0 or width <= 0 or width % groups:
        return None
    per = width // groups
    if per < 17 or (per - 1) % 16:
        return None
    K = (per - 1) // 16
    return K if 1 <= K <= 8 else None


def _ring_windows(K: int) -> tuple:
    """輪の位置 i (0..255) の記号 (K ビット) の位置: (下の 16 ビット語, 上の 16 ビット語, 右シフト)。記号 i は輪のビット
    [i·K, (i + 1)·K) (語の中は下位ビットから)。出典: ngram_codec.unpack_rows (2 語の窓)。"""
    bit = np.arange(EMB_GROUP, dtype=np.int64) * K
    words = 16 * K
    return bit >> 4, ((bit >> 4) + 1) % words, bit & 15


def embedding_states(rings_u16: np.ndarray, K: int) -> np.ndarray:
    """輪 [N, 1 + 16K] (uint16) → 状態 [N, 256] (int64、16 ビット)。状態 i は記号 i, i-1, ... を下位ビットから積んだもの
    (輪は巡回)。出典: ngram_codec.unpack_rows。"""
    stream = np.ascontiguousarray(rings_u16[:, 1:]).astype(np.int64)
    lo, hi, sh = _ring_windows(K)
    window = stream[:, lo] | (stream[:, hi] << 16)
    sym = (window >> sh) & ((1 << K) - 1)
    states = np.zeros_like(sym)
    for j in range((15 + K) // K):
        states |= np.roll(sym, j, axis=1) << (j * K)
    return states & 0xFFFF


def wht(x: np.ndarray) -> np.ndarray:
    """正規化した Walsh-Hadamard 変換 (最後の次元。2 のべき)。上流の ``hadamard_rotate`` と同じ蝶の順 (h = 1, 2, 4, ... で
    (a + b, a - b)) で、最後に n^-1/2 を掛ける (float32 のまま。値は上流の float32 の計算とビット単位で同じになる順)。"""
    shape = x.shape
    n = shape[-1]
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        v = y.reshape(-1, n // (2 * h), 2, h)
        y = np.stack((v[:, :, 0] + v[:, :, 1], v[:, :, 0] - v[:, :, 1]), axis=2)
        h *= 2
    return y.reshape(shape) * np.float32(n ** -0.5)


@_quiet
def decode_embedding_rows(trellis_rows_u16: np.ndarray, signs: np.ndarray, K: int) -> np.ndarray:
    """埋め込みの表の行 [R, groups·(1 + 16K)] (uint16) → 値 [R, groups·256] (float32。詰めた列を含む)。群 g ごとに
    signs[g] · H(codebook_mul1(状態) · 尺度)。出典: ngram_codec.dequant_rows (CPU の経路。上流はこのあと F16 に丸めて
    返すが、ここでは float32 のまま比べる)。"""
    R = trellis_rows_u16.shape[0]
    groups = signs.shape[0]
    rings = np.ascontiguousarray(trellis_rows_u16).reshape(R * groups, -1)
    st = embedding_states(rings, K)
    scale = np.ascontiguousarray(rings[:, 0]).view(np.float16).astype(np.float32)
    v = _codebook32("mul1")[st] * scale[:, None]
    v = wht(v).reshape(R, groups, EMB_GROUP) * signs.astype(np.float32)[None, :, :]
    return v.reshape(R, groups * EMB_GROUP)


def _kstr(K) -> str:
    return f"{K:g}"


def type_name(K, codebook: str, embedding: bool = False) -> str:
    """集計と宣言の型の名前 (例 EXL3_4bpw_mul1、EXL3_2.5bpw_mul1、量子化された埋め込みの表は EXL3_6bpw_mul1_embedding)。"""
    return f"EXL3_{_kstr(K)}bpw_{codebook}" + ("_embedding" if embedding else "")


# 量子化側の quantization_config.json の bits_per_weight が読めなかったときの文 (行の scheme.config_bits_per_weight_unreadable)
CONFIG_BPW_NOT_A_NUMBER = ("bits_per_weight in quantization_config.json is not a finite number (NaN, an infinity, a number "
                           "too large for a float, or not a number); it is not compared with the trellis")
CONFIG_FILE_UNREADABLE = ("quantization_config.json could not be read as JSON ({error}); the bits per weight it states are "
                          "not compared with the trellis")
CONFIG_FILE_NOT_AN_OBJECT = ("quantization_config.json is JSON, but {what} is not an object ({type}); the bits per weight "
                             "it states are not compared with the trellis")


def _json_type(v) -> str:
    return {list: "array", str: "string", bool: "boolean", type(None): "null"}.get(type(v), "number")


def _quant_config_file(quant) -> tuple:
    """量子化側のフォルダの quantization_config.json の tensor_storage。返り値 ({モジュール: bits_per_weight の数か、
    読めなかった理由の文}, ファイルが読めなかった理由の文か None)。ファイルが無ければ ({}, None)。読めない値・読めない
    ファイルでも実行は止めず、型は trellis から決める (値を読まずに先へ進み、その旨を記録する)。"""
    import json
    import os
    p = os.path.join(quant.path, "quantization_config.json")
    if not os.path.exists(p):
        return {}, None
    if infile.not_regular(p):                       # 名前つきパイプやデバイスは開かない
        return {}, CONFIG_FILE_UNREADABLE.format(error=infile.NOT_REGULAR)
    try:
        with open(p, "r", encoding="utf-8-sig") as fh:     # 先頭の BOM は読み飛ばす (無ければ UTF-8 と同じ)
            c = json.load(fh)
    except RecursionError:
        return {}, CONFIG_FILE_UNREADABLE.format(error="nested too deeply")
    except (OSError, ValueError) as e:              # 壊れた JSON・UTF-8 でない・読めないファイル
        return {}, CONFIG_FILE_UNREADABLE.format(error=type(e).__name__)
    if not isinstance(c, dict):                     # JSON としては読めるが、最上位がオブジェクトでない
        return {}, CONFIG_FILE_NOT_AN_OBJECT.format(what="the top level", type=_json_type(c))
    ts = c.get("tensor_storage")
    if ts is None:                                  # tensor_storage が無い (bits_per_weight を書かない設定)
        return {}, None
    if not isinstance(ts, dict):
        return {}, CONFIG_FILE_NOT_AN_OBJECT.format(what="tensor_storage", type=_json_type(ts))
    out = {}
    for k, v in ts.items():
        if not (isinstance(v, dict) and v.get("quant_format") == "exl3" and "bits_per_weight" in v):
            continue
        b = v["bits_per_weight"]
        if isinstance(b, (int, float)) and not isinstance(b, bool):
            try:
                b = float(b)
            except OverflowError:               # float にならない大きな整数は数でない値と同じく読まない
                b = None
        else:
            b = None
        # NaN・±Infinity・数でない値は読まない (レポートに有限でない数を出さない)。読めなかったことは記録する
        out[k] = b if b is not None and math.isfinite(b) else CONFIG_BPW_NOT_A_NUMBER
    return out, None


def _layout(st, module: str, cfg_bits: dict, cfg_unreadable: str | None = None) -> dict:
    """モジュール (``<m>.trellis`` の <m>) の配置 (ヘッダだけを見る)。読めない配置は ``unsupported`` に理由の符号と文。"""
    def has(leaf):
        return f"{module}.{leaf}" in st
    tn = f"{module}.trellis"
    info = st[tn]
    shape = [int(v) for v in info.shape]
    markers = [MARKERS[m] for m in ("mcg", "mul1") if has(m)]
    cb = markers[0] if len(markers) == 1 else ("3inst" if not markers else None)
    lay = {"module": module, "trellis": tn, "trellis_dtype": info.dtype, "trellis_shape": shape,
           "codebook": cb, "codebook_marker": f"{module}.{markers[0]}" if len(markers) == 1 else None,
           "suh": f"{module}.suh" if has("suh") else None, "svh": f"{module}.svh" if has("svh") else None,
           "aux": [f"{module}.{leaf}" for leaf in AUX_LEAVES if has(leaf)]}
    K = k_of_width(shape[-1]) if len(shape) == 3 else None
    lay["bits_per_weight"] = K
    if isinstance(cfg_bits.get(module), str):   # 設定に値があるが読めない (理由の文)
        lay["config_bits_per_weight_unreadable"] = cfg_bits[module]
    elif module in cfg_bits:
        lay["config_bits_per_weight"] = cfg_bits[module]
    elif cfg_unreadable:                        # 設定のファイルが読めない
        lay["config_bits_per_weight_unreadable"] = cfg_unreadable

    def bad(code, reason):
        lay["unsupported"] = {"code": code, "reason": reason}
        return lay
    if has("signs"):
        return _embedding_layout(st, module, lay, bad)
    if has("su") or has("sv"):
        return bad("legacy_sign_vectors",
                   f"legacy packed sign vectors ({module}.su / {module}.sv as bit fields) instead of {module}.suh / "
                   f"{module}.svh; not read")
    if len(markers) > 1:
        return bad("two_codebook_markers", f"both {module}.mcg and {module}.mul1 are present; the codebook is ambiguous")
    if info.dtype != "I16" or len(shape) != 3:
        return bad("trellis_layout", f"{tn} is {info.dtype}{shape} (expected I16 with 3 dimensions "
                                     "[in/16, out/16, 16 * K])")
    if 0 in shape[:2]:
        return bad("trellis_layout", f"{tn} is {info.dtype}{shape}: a dimension with no tiles (expected I16 with 3 "
                                     "dimensions [in/16, out/16, 16 * K], each at least 1)")
    if K is None:
        return bad("bits_per_weight", f"{tn} has {shape[-1]} 16-bit words per tile, not 16 * K for an integer K of 1 "
                                      "to 8 or K = 1.5 / 2.5 / 3.5")
    if K not in range(1, 9) and cb != "mul1":
        return bad("half_bits_codebook", f"half-integer bits per weight ({_kstr(K)}) with the {cb} codebook (only "
                                         "mul1 has half-integer rates)")
    ip, op = shape[0] * TILE, shape[1] * TILE
    for leaf, n in (("suh", ip), ("svh", op)):
        nm = f"{module}.{leaf}"
        if nm not in st:
            return bad("scale_vectors", f"{nm} not found")
        si = st[nm]
        if si.dtype != "F16" or [int(v) for v in si.shape] != [n]:
            return bad("scale_vectors", f"{nm} is {si.dtype}{[int(v) for v in si.shape]} (expected F16[{n}])")
    if ip % HAD or op % HAD:
        return bad("not_multiple_of_128", f"the stored dimensions (in {ip}, out {op}) are not multiples of {HAD}, "
                                          "which the Hadamard rotation of this format needs; not read")
    for m in markers:
        mi = st[f"{module}.{m}"]
        if mi.dtype != "I32" or int(np.prod(mi.shape or [1])) != 1:
            return bad("codebook_marker", f"{module}.{m} is {mi.dtype}{list(mi.shape)} (expected I32 with one element)")
    lay["stored_in_out"] = [ip, op]
    return lay


def _embedding_layout(st, module: str, lay: dict, bad) -> dict:
    """``<m>.signs`` を持つモジュール (量子化された埋め込みの表) の配置。``<m>.trellis`` は I16 の 2 次元 [行, 群·(1 + 16K)]、
    ``<m>.signs`` は F16 の 2 次元 [群, 256]、線形層の補助 (suh・svh・su・sv・符号帳の目印) は持たない。合わなければ
    理由の符号 ``embedding_layout``。出典: embedding.py (TableEmbedding.__init__ の K と群の数の決め方と assert)。"""
    tn, sn = f"{module}.trellis", f"{module}.signs"
    ti, si = st[tn], st[sn]
    ts, ss = [int(v) for v in ti.shape], [int(v) for v in si.shape]
    other = [f"{module}.{leaf}" for leaf in ("suh", "svh", "su", "sv", "mcg", "mul1") if f"{module}.{leaf}" in st]
    expect = (f"expected for a quantized embedding table: {tn} I16 [rows, groups * (1 + 16 * K)] with K an integer of 1 "
              f"to 8 and {sn} F16 [groups, {EMB_GROUP}], and none of the vectors of a linear layer")
    if other:
        return bad("embedding_layout", f"{sn} is present together with {', '.join(other)}; " + expect + "; not read")
    if ti.dtype != "I16" or len(ts) != 2 or si.dtype != "F16" or len(ss) != 2 or ss[1] != EMB_GROUP or ss[0] < 1 \
            or ts[0] < 1:
        return bad("embedding_layout", f"{tn} is {ti.dtype}{ts} and {sn} is {si.dtype}{ss}; " + expect + "; not read")
    K = embedding_k(ts[1], ss[0])
    if K is None:
        return bad("embedding_layout", f"{tn} has {ts[1]} 16-bit words per row, which is not {ss[0]} group(s) of "
                                       "1 + 16 * K words for an integer K of 1 to 8; " + expect + "; not read")
    lay.update({"layout": "embedding", "codebook": "mul1", "codebook_marker": None, "bits_per_weight": K,
                "signs": sn, "groups": ss[0], "embedding_rows": ts[0]})
    return lay


def _full_has(full, name: str) -> bool:
    """フル精度側にその名前のテンソルがあるか (名前の集合は読み口ごとに 1 度だけ作る)。"""
    if getattr(full, "kind", None) != "safetensors":
        return False
    with _LOCK:
        s = full.__dict__.get("_exl3_names")
    if s is None:
        s = frozenset(full.names())
        with _LOCK:
            full._exl3_names = s
    return name in s


def _modules(full, quant) -> dict:
    """EXL3 として読むモジュール (``<m>.trellis`` → 配置)。フル精度側に同じ名前の ``<m>.trellis`` があるものは除く
    (``detect`` と同じ見方)。"""
    if getattr(quant, "kind", None) != "safetensors":
        return {}
    return {t: lay for t, lay in _index(quant)["layouts"].items() if not _full_has(full, t)}


# --------------------------------------------------------------------------- 名前の規則による対応 (別の格納の一部)

FLOAT_FULL = ("BF16", "F16", "F32", "F64")
# エキスパートの番号: 名前の中の数字の並び (\d はほかの文字体系の数字も拾う) を取り出し、番号として読むのは _EXPERT_INDEX に
# 合うものだけ (ASCII の数字、先頭の 0 なし、9 桁まで)。合わないものは対応づけず理由を書く (int() に巨大な桁を渡さない)
_EXPERT_RE = re.compile(r"^(?P<p>.+\.experts)\.(?P<e>\d+)\.(?P<part>gate_proj|up_proj|down_proj)$")
_EXPERT_INDEX = EXPERT_INDEX                    # base.py と共通 (FP8 の expert_bundle も使う)
_QKV = ("q_proj", "k_proj", "v_proj")
# 埋め込みに結ぶ出力層の名前 (接頭辞なし)。上流には接頭辞つきの名前の出力層を埋め込みに結ぶ構造もあるが、ここでは
# lm_head だけを当てる (接頭辞つきは対応づけず not_derived.output_layer_name)
HEAD = "lm_head"

# 規則で対応づけた行の相対誤差が大きいものを数えるときの境 DERIVED_LARGE_REL_ERROR は base.py (FP8 と共通)
# 束の規則が前提にする配置 (行の mapping.assumption にも書く)。前提が違うときの相対誤差は並びの違いなら約 1 以上、
# 格納の重みに 1/d のスケールを畳み込んだなら約 |1/d - 1| (d = 2 で 0.5) で、1 を下回ることがある
BUNDLE_ASSUMPTION = ("gate and up are the two halves of gate_up_proj (gate first, not interleaved) and no scale is "
                     "folded into the stored experts; on files made from a layout that differs from this, these rows "
                     "do not measure the quantization: gate and up interleaved or swapped give a relative error of "
                     "about 1 or more, and stored experts scaled by 1/d give about |1/d - 1| (0.5 for d = 2, about "
                     "0.99 for d = 128); weights that are not those of the full-precision side show the same kind of "
                     "values (smaller ones when only a part of them differs); the files do not tell which")
# 規則で対応づけた EXL3 の行の相対誤差が大きいときの読み方 (画面の注記と results.exl3 に書く)
DERIVED_LARGE_REL_ERROR_MEANING = (
    "a relative error well above that of the other rows of the same type (about 2^-K) on such an EXL3 row means "
    "either that the layout the rule assumes does not hold for these files or that the weights are not those of the "
    "full-precision side; the files do not tell which; a layout in another order (such as gate and up interleaved or "
    "swapped) gives about 1 or more, but stored weights scaled by 1/d give about |1/d - 1| (0.5 for d = 2), and "
    "weights that differ only in a part give smaller values, so a relative error below "
    f"{DERIVED_LARGE_REL_ERROR:g} shows neither that the layout holds nor that the weights are those of the "
    "full-precision side")

# フル精度側の別のテンソルの一部と比べる配置 (束ねたエキスパートの gate_up_proj の半分ずつ、融合した q / k / v の行の塊、
# 埋め込みと結んだ lm_head)。出典: exllamav3 (タグ v1.6.4、コミット da68d57) の exllamav3/modules/linear.py、
# exllamav3/modules/block_sparse_mlp.py、exllamav3/modules/attn.py、exllamav3/architecture/gemma4.py、
# exllamav3/architecture/qwen3_vl.py (NOTICE の項目 5)
DERIVED_RULES = {
    "tied_embedding": (
        "the output layer lm_head (that exact name, no prefix) with no full-precision lm_head.weight is compared "
        "with the full-precision embedding table, stored (vocabulary, hidden) = (out, in), when the config.json of "
        "the full-precision side sets tie_word_embeddings = true (at the top level or in text_config, and false in "
        "neither), exactly one full-precision tensor is named embed_tokens.weight or ends with .embed_tokens.weight, "
        "and its shape matches the stored trellis dimensions (with padding to multiples of 128); other output "
        "layers (<prefix>.lm_head) are not matched to the embedding; the embedding table itself stays in "
        "unmatched_full when the quantized side has no tensor of its name"),
    "expert_bundle": (
        "<p>.experts.<e>.gate_proj / up_proj / down_proj (one linear layer per expert; e = 0 or a decimal number of "
        "ASCII digits without leading zeros, at most 9 digits) are compared with expert e of "
        "the stacked full-precision tensors <p>.experts.gate_up_proj [experts, 2 * I, hidden] and "
        "<p>.experts.down_proj [experts, hidden, I], each expert matrix stored (out, in): gate = rows 0 to I - 1 and "
        "up = rows I to 2 * I - 1 of gate_up_proj (the two halves one after the other, not interleaved), down = the "
        "whole expert matrix; I and hidden must match the stored trellis dimensions (with padding to multiples of "
        "128), and I must be the same in both tensors; the padded output columns of gate and up feed the padded "
        "input rows of down, so they are expected to be zero (stats.padding.output; finding "
        "exl3_output_padding_nonzero); assumption (not checked, the files do not record it): " + BUNDLE_ASSUMPTION),
    "fused_qkv": (
        "<p>.q_proj, <p>.k_proj and <p>.v_proj are compared with consecutive row blocks of the fused full-precision "
        "<p>.qkv.weight [q + k + v, in] in the order q, k, v; the block sizes are the stored output dimensions of "
        "the three trellises and are used only when they add up exactly to the rows of qkv.weight (no padding of "
        "the parts, so the block boundaries are known) and the three have the same input dimension"),
    "fused_qkv_bias": (
        "when q_proj, k_proj and v_proj of <p> are matched by fused_qkv, the unquantized <p>.q_proj.bias, "
        "<p>.k_proj.bias and <p>.v_proj.bias of the quantized side are compared with consecutive element blocks of "
        "the fused full-precision <p>.qkv.bias [q + k + v] in the same order and sizes as the weight blocks (rows "
        "= the range of elements); each must be a 1-dimensional floating-point tensor of the size of its block, "
        "and the sizes must add up exactly to qkv.bias; they are not EXL3 modules and are compared as a pair "
        "matched by name would be (value by value when the stored type is the same or F32 / F64, by the float grid "
        "of F16 when stored as F16)"),
}
DERIVED_RULE = ("modules not matched by name are compared with a part of another full-precision tensor only by the "
                "rules below (by_rule, rules); each such row carries mapping (rule, full_tensor and, for a part, "
                "expert and rows = the range of output rows of the (out, in) matrix), and its tensor name is "
                "<full_tensor>[<expert>, <rows>], <full_tensor>[<rows>] or <full_tensor>[tied:<module>]; a "
                "stacked or fused full-precision tensor leaves unmatched_full only when every part of it is "
                "matched; modules that look like a case of a rule but lack its evidence stay not matched, with "
                "the reason in not_derived")
NOT_DERIVED = {
    "tie_not_declared": "the full-precision config.json does not set tie_word_embeddings = true (missing, false in "
                        "one place, or not a boolean), so the output layer is not matched to the embedding",
    "embedding_not_found": "no full-precision tensor named embed_tokens.weight or ending with .embed_tokens.weight",
    "embedding_ambiguous": "more than one full-precision tensor named embed_tokens.weight or ending with "
                           ".embed_tokens.weight",
    "trellis_layout": "the trellis is not 3-dimensional, so its stored dimensions are not known",
    "shape": "the full-precision tensor does not match the stored trellis dimensions (with the transpose of a "
             "linear layer and padding to multiples of 128)",
    "full_dtype": "the full-precision tensor is not a floating-point tensor of 2 or 3 dimensions (BF16, F16, F32, F64)",
    "bundle_not_found": "no stacked full-precision tensor <p>.experts.gate_up_proj (gate, up) or "
                        "<p>.experts.down_proj (down) for this expert; detail lists the full-precision tensors "
                        "under <p>.experts.",
    "bundle_shape": "the stacked tensor is not [experts, 2 * I, hidden] / [experts, hidden, I] for this expert, the "
                    "expert index is out of range, or I differs between gate_up_proj and down_proj",
    "fused_parts_missing": "<p>.qkv.weight is on the full-precision side but not all of q_proj, k_proj and v_proj "
                           "are unmatched EXL3 modules",
    "fused_sizes": "the stored output dimensions of q_proj, k_proj and v_proj do not add up to the rows of "
                   "<p>.qkv.weight, or their input dimensions differ, so the block boundaries are not known",
    "name_taken": "the name of the part is already a full-precision tensor name",
    "output_layer_name": "only the output layer named exactly lm_head is matched to the embedding; an output layer "
                         "with a prefix (<prefix>.lm_head) may be a separate head with its own weights",
    "expert_index": "the expert number in the name is not 0 or a decimal number of ASCII digits without leading "
                    "zeros of at most 9 digits, so it is not read as an expert index",
    "fused_bias": "<p>.qkv.bias is on the full-precision side, but not all of <p>.q_proj.bias, <p>.k_proj.bias and "
                  "<p>.v_proj.bias are unmatched tensors of the quantized side, or they or qkv.bias are not "
                  "1-dimensional floating-point tensors whose sizes are the q, k and v blocks of the fused weight",
}
_NOT_DERIVED_EXAMPLES = 20


def _tie_flag(config) -> tuple:
    """(結ぶと宣言しているか, 根拠の文)。最上位と text_config の tie_word_embeddings を見る。どちらかが true で、どこにも
    false (か真偽値でない値) が無いときだけ True。"""
    seen = []
    for path, c in (("tie_word_embeddings", config),
                    ("text_config.tie_word_embeddings", (config or {}).get("text_config") if isinstance(config, dict)
                     else None)):
        if isinstance(c, dict) and "tie_word_embeddings" in c:
            seen.append((path, c["tie_word_embeddings"]))
    ok = bool(seen) and all(v is True for _p, v in seen)
    basis = "config.json of the full-precision side: " + (", ".join(f"{p} = {_json_bool(v)}" for p, v in seen)
                                                          if seen else "no tie_word_embeddings")
    return ok, basis


def _json_bool(v) -> str:
    return "true" if v is True else "false" if v is False else type(v).__name__


class _Derive:
    """``EXL3.derived_pairs`` の 1 回分 (対応・使ったフル精度側の名前・行の記録・対応づけなかった理由)。"""

    def __init__(self, full):
        self.full = full
        self.pairs: list = []
        self.used: set = set()
        self.recs: dict = {}
        self.by_rule: dict = {}
        self.examples: list = []
        self.not_derived: dict = {}

    def reject(self, code: str, module: str, detail: str | None = None):
        d = self.not_derived.setdefault(code, {"n": 0, "reason": NOT_DERIVED[code], "examples": []})
        d["n"] += 1
        if len(d["examples"]) < _NOT_DERIVED_EXAMPLES:
            d["examples"].append({"module": module, **({"detail": detail} if detail else {})})

    def add(self, module: str, vname: str, base: str, rule: str, rec: dict, index=None, rows=None,
            qname: str | None = None) -> bool:
        """フル精度側の読み口 vname (base の一部) と量子化側の qname (既定は ``<module>.trellis``) を対応づける。"""
        try:
            self.full.add_view(vname, base, index, rows)
        except ValueError:
            taken = self.full.st.tensors.get(vname) is not None or vname in (self.full.views or {})
            self.reject("name_taken" if taken else "full_dtype", module,
                        f"{base} is {self.full.dtype(base)}{list(self.full.shape(base))}")
            return False
        t = qname or module + ".trellis"
        self.pairs.append((vname, t, None))
        self.recs[(vname, t)] = {"rule": rule, "full_tensor": base, **rec}
        self.by_rule[rule] = self.by_rule.get(rule, 0) + 1
        if len(self.examples) < _NOT_DERIVED_EXAMPLES:
            self.examples.append({"quant": t, "full": vname})
        return True


def _dims(lay: dict):
    """格納の (in, out) (trellis の形から。3 次元でなければ None)。"""
    s = lay.get("trellis_shape") or []
    return (int(s[0]) * TILE, int(s[1]) * TILE) if len(s) == 3 else None


def _derive_tied(d: _Derive, full, cand: dict, fnames) -> None:
    heads = sorted(m for m in cand if m == HEAD or m.endswith("." + HEAD))
    if not heads:
        return
    tie, basis = _tie_flag(full.config)
    embs = sorted(n for n in fnames if n == "embed_tokens.weight" or n.endswith(".embed_tokens.weight"))
    for m in heads:
        dims = _dims(cand[m])
        if m != HEAD:                         # 接頭辞つきの出力層は別の頭 (別の重み) でありうる。埋め込みには当てない
            d.reject("output_layer_name", m)
        elif not tie:
            d.reject("tie_not_declared", m, basis)
        elif not embs:
            d.reject("embedding_not_found", m)
        elif len(embs) > 1:
            d.reject("embedding_ambiguous", m, ", ".join(embs[:5]))
        elif dims is None:
            d.reject("trellis_layout", m)
        else:
            e = embs[0]
            fs = full.shape(e)
            if full.dtype(e) not in FLOAT_FULL or len(fs) != 2:
                d.reject("full_dtype", m, f"{e} is {full.dtype(e)}{list(fs)}")
            elif not (_padded(fs[1], dims[0]) and _padded(fs[0], dims[1])):
                d.reject("shape", m, f"{e} is {list(fs)} (out, in); stored (in, out) = {list(dims)}")
            else:
                # 埋め込みの表は対応しなかった名前から外さない: 量子化側の出力層は埋め込みの写しを量子化した別の
                # テンソルで、量子化側に埋め込みの表そのもの (同じ名前) が無ければ、それは unmatched_full に残す
                d.add(m, f"{e}[tied:{m}]", e, "tied_embedding", {"basis": basis})


def _under(fnames, full, p: str, cache: dict) -> str:
    """フル精度側の <p>. の直下の名前と型 (理由の detail。先頭の数件)。"""
    if p not in cache:
        xs = sorted(n for n in fnames if n.startswith(p + "."))
        cache[p] = ("full-precision tensors under " + p + ".: "
                    + (", ".join(f"{n[len(p) + 1:]} {full.dtype(n)}{list(full.shape(n))}" for n in xs[:8])
                       + (f" and {len(xs) - 8} more" if len(xs) > 8 else "") if xs else "none"))
    return cache[p]


def _derive_experts(d: _Derive, full, cand: dict, fnames) -> None:
    exp = []
    for m in sorted(cand):
        g = _EXPERT_RE.match(m)
        if not g:
            continue
        if not _EXPERT_INDEX.fullmatch(g["e"]):
            d.reject("expert_index", m, f"expert number of {len(g['e'])} character(s)")
            continue
        exp.append((g["p"], int(g["e"]), g["part"], m))
    if not exp:
        return
    under: dict = {}
    done: dict = {}                       # 束の名前 → 対応づけた (エキスパート, 部分) の集合
    for p, e, part, m in exp:
        base = f"{p}.gate_up_proj" if part != "down_proj" else f"{p}.down_proj"
        if base not in fnames:
            d.reject("bundle_not_found", m, _under(fnames, full, p, under))
            continue
        fs, dt, dims = full.shape(base), full.dtype(base), _dims(cand[m])
        if dt not in FLOAT_FULL or len(fs) != 3:
            d.reject("full_dtype", m, f"{base} is {dt}{list(fs)}")
            continue
        if dims is None:
            d.reject("trellis_layout", m)
            continue
        n_e, r, c = fs
        other = f"{p}.down_proj" if part != "down_proj" else f"{p}.gate_up_proj"
        os_ = full.shape(other) if other in fnames else None
        # 中間の次元 I: gate_up_proj は 2 * I 行、down_proj は I 列。両方あれば一致すること
        i_gu = (r // 2 if r % 2 == 0 else None) if part != "down_proj" else \
            (os_[1] // 2 if os_ is not None and len(os_) == 3 and os_[1] % 2 == 0 else None)
        i_dn = c if part == "down_proj" else (os_[2] if os_ is not None and len(os_) == 3 else None)
        i_ = i_gu if part != "down_proj" else i_dn
        if not 0 <= e < n_e or i_ is None or (os_ is not None and i_gu != i_dn):
            d.reject("bundle_shape", m, f"{base} is {list(fs)}" + (f", {other} is {list(os_)}" if os_ else ""))
            continue
        ip, op = dims
        if part == "down_proj":
            ok = _padded(i_, ip) and _padded(r, op)
            rows, vname = None, f"{base}[{e}]"
        else:
            ok = _padded(c, ip) and _padded(i_, op)
            rows = (0, i_) if part == "gate_proj" else (i_, 2 * i_)
            vname = f"{base}[{e}, {rows[0]}:{rows[1]}]"
        if not ok:
            d.reject("shape", m, f"{base} is {list(fs)} [experts, out, in]; stored (in, out) = {list(dims)}")
            continue
        rec = {"expert": e, **({"rows": list(rows)} if rows else {}), "assumption": BUNDLE_ASSUMPTION}
        if d.add(m, vname, base, "expert_bundle", rec, e, rows):
            done.setdefault(base, set()).add((e, part))
    for base, got in done.items():          # 束のすべての部分を対応づけたときだけ、対応しなかった名前から外す
        n_e = full.shape(base)[0]
        parts = ("down_proj",) if base.endswith(".down_proj") else ("gate_proj", "up_proj")
        if all((e, pt) in got for e in range(n_e) for pt in parts):
            d.used.add(base)


def _derive_qkv(d: _Derive, full, cand: dict, fnames, quant=None, uq=frozenset()) -> None:
    pre = sorted({m.rsplit(".", 1)[0] for m in cand if "." in m and m.rsplit(".", 1)[1] in _QKV})
    for p in pre:
        base = f"{p}.qkv.weight"
        if base not in fnames:
            continue                          # 融合したテンソルが無ければこの規則の場合ではない (理由も書かない)
        parts = [f"{p}.{x}" for x in _QKV]
        have = [m for m in parts if m in cand]
        if len(have) != 3:
            for m in have:
                d.reject("fused_parts_missing", m, f"missing: {', '.join(x for x in parts if x not in cand)}")
            continue
        fs, dt = full.shape(base), full.dtype(base)
        if dt not in FLOAT_FULL or len(fs) != 2:
            for m in parts:
                d.reject("full_dtype", m, f"{base} is {dt}{list(fs)}")
            continue
        dims = [_dims(cand[m]) for m in parts]
        if any(x is None for x in dims):
            for m in parts:
                d.reject("trellis_layout", m)
            continue
        outs = [x[1] for x in dims]
        if sum(outs) != fs[0] or len({x[0] for x in dims}) != 1 or not _padded(fs[1], dims[0][0]):
            for m in parts:
                d.reject("fused_sizes", m, f"{base} is {list(fs)} (out, in); stored (in, out) = "
                                           + ", ".join(str(list(x)) for x in dims))
            continue
        a, ok = 0, True
        for m, o in zip(parts, outs):
            ok = d.add(m, f"{base}[{a}:{a + o}]", base, "fused_qkv", {"rows": [a, a + o]}, None, (a, a + o)) and ok
            a += o
        if ok:
            d.used.add(base)
            _derive_qkv_bias(d, full, quant, p, outs, fnames, uq)


def _derive_qkv_bias(d: _Derive, full, quant, p: str, outs: list, fnames, uq) -> None:
    """融合したバイアス <p>.qkv.bias を、重みと同じ並びと大きさ (outs) で量子化側の q / k / v のバイアスに対応づける
    (重みの 3 つを fused_qkv で対応づけたときだけ)。比べ方は同名の組と同じ (量子化されていない型なら値の経路、F16 なら
    F16 の格子。どちらもフル精度側の有限でない値の決まりが当たる)。"""
    base = f"{p}.qkv.bias"
    if base not in fnames or quant is None:
        return
    qb = [f"{p}.{x}.bias" for x in _QKV]
    have = [b for b in qb if b in uq]
    if not have:
        return                                # 量子化側にバイアスが無い (か同名で対応した): 規則の場合ではない
    fs, dt = full.shape(base), full.dtype(base)
    why = None
    if len(have) != 3:
        why = "missing: " + ", ".join(b for b in qb if b not in uq)
    elif dt not in FLOAT_FULL or len(fs) != 1 or sum(outs) != fs[0]:
        why = f"{base} is {dt}{list(fs)}; blocks of the weight: {list(outs)}"
    else:
        qs = [(quant.dtype(b), tuple(quant.shape(b))) for b in qb]
        if any(qd not in FLOAT_FULL or qsh != (o,) for (qd, qsh), o in zip(qs, outs)):
            why = ", ".join(f"{b} is {qd}{list(qsh)}" for b, (qd, qsh) in zip(qb, qs)) + f"; blocks: {list(outs)}"
    if why is not None:
        for b in have:
            d.reject("fused_bias", b, why)
        return
    a, ok = 0, True
    for b, o in zip(qb, outs):
        ok = d.add(b, f"{base}[{a}:{a + o}]", base, "fused_qkv_bias", {"rows": [a, a + o]}, None, (a, a + o),
                   qname=b) and ok
        a += o
    if ok:
        d.used.add(base)


def _derived_summary(full, quant) -> dict | None:
    c = full.__dict__.get("_exl3_derived")
    if not c or c["quant"] is not quant:
        return None
    return c["summary"]


def _stored_elements(lay: dict):
    """格納の要素数 (詰め物を含む in × out。trellis の形から。読めない形は None)。"""
    if lay.get("layout") == "embedding":     # 量子化された埋め込みの表: 行 × 群 × 256 (詰めた列を含む)
        return int(lay["embedding_rows"]) * int(lay["groups"]) * EMB_GROUP
    s = lay.get("trellis_shape") or []
    if len(s) != 3:
        return None
    return int(s[0]) * TILE * int(s[1]) * TILE


def _index(quant) -> dict:
    """量子化側の EXL3 のモジュールの一覧 (読み口ごとに 1 度だけ作る。ヘッダだけ)。"""
    with _LOCK:
        c = quant.__dict__.get("_exl3_index")
        if c is not None:
            return c
    lays: dict = {}
    if getattr(quant, "kind", None) == "safetensors":
        st = quant.st
        mods = [n[:-len(".trellis")] for n in st.names() if n.endswith(".trellis")]
        cfg, cfg_why = _quant_config_file(quant) if mods else ({}, None)
        for m in mods:
            lays[f"{m}.trellis"] = _layout(st, m, cfg, cfg_why)
    c = {"layouts": lays, "aux": {a: t for t, lay in lays.items() for a in lay["aux"]}}
    with _LOCK:
        quant._exl3_index = c
    return c


# --------------------------------------------------------------------------- 測定

def _finite_nonzero(v: np.ndarray) -> dict:
    a = np.abs(v.astype(np.float64))
    fin = np.isfinite(a)
    nz = fin & (a > 0)
    return {"min_abs": float(a[nz].min()) if nz.any() else None, "max_abs": float(a[fin].max()) if fin.any() else None,
            "n_zero": int((a == 0).sum()), "n_nonfinite": int((~fin).sum())}


def _sum_sq(a: np.ndarray) -> float:
    s = 0.0
    for r0 in range(0, a.shape[0], 1024):
        b = np.asarray(a[r0:r0 + 1024], np.float64)
        s += float(np.einsum("ij,ij->", b, b))
    return s


def _max_abs(a: np.ndarray) -> float:
    """最大の |値| (行のかたまりごと。全体の |a| の一時配列を作らない)。"""
    m = 0.0
    for r0 in range(0, a.shape[0], 1024):
        b = a[r0:r0 + 1024]
        if b.size:
            m = max(m, float(np.abs(b).max()))
    return m


def _rotate_error(E: np.ndarray, suh: np.ndarray, svh: np.ndarray):
    """誤差 E (in_pad, out_pad。詰めた行・列は 0) を回転後の空間へ (``rotate``)。E をその場で書き換えて返す (メモリを
    倍にしない。行のかたまりごとに新しい配列で計算してから書き戻すので、値は別の配列に作るときと同じ)。suh・svh が 0 か
    有限でない行・列は、E のその行・列 (右からの回転の後の行) が全部 0 のときだけ 0 とする。そうでなければ (None, 理由)
    (そのとき E の中身は途中まで書き換わっている)。"""
    sv = svh.astype(np.float64)
    su = suh.astype(np.float64)
    bad_c = ~(np.isfinite(sv) & (sv != 0))
    if bad_c.any() and np.any(E[:, bad_c] != 0):
        return None, "svh is zero or not finite in a column where the error is not zero"
    inv_v = np.where(bad_c, 0.0, 1.0 / np.where(bad_c, 1.0, sv)).astype(np.float32)
    bad_r = ~(np.isfinite(su) & (su != 0))
    for a in range(0, E.shape[0], HAD * 8):
        x = _had_right(E[a:a + HAD * 8] * inv_v[None, :])
        br = bad_r[a:a + HAD * 8]
        if br.any():
            if np.any(x[br] != 0):
                return None, "suh is zero or not finite in a row where the error is not zero"
            x[br] = 0.0
        E[a:a + HAD * 8] = x / np.where(br, 1.0, su[a:a + HAD * 8]).astype(np.float32)[:, None]
    for a in range(0, E.shape[0], HAD * 8):
        E[a:a + HAD * 8] = _had_left(E[a:a + HAD * 8])
    return E, None


SPECTRAL_RULE = ("ratio = sigma1(E) / (rms(E) * (sqrt(m) + sqrt(n))), E = error in the rotated basis (the basis the codes "
                 "are in: Hadamard transforms and the stored suh / svh undone), m x n its stored shape (padding "
                 "included, the error there set to 0); rms(E) * (sqrt(m) + sqrt(n)) is about the largest singular "
                 "value of an m x n matrix of independent noise with the same rms, so the ratio is about 1 for "
                 "errors like independent noise and grows when a low-rank component stands out")


def _noise_ratio(M: np.ndarray, device=None, max_elems: int = SPECTRAL_MAX_ELEMS) -> dict:
    """σ1(M) / (rms(M) (√m + √n)) と上位の特異値 (要素数が上限を超えれば、128 行の倍数の行のかたまりごとの最大)。"""
    m, n = M.shape
    pieces = [(0, m)]
    if M.size > max_elems:
        rows = max(HAD, (max_elems // max(n, 1)) // HAD * HAD)
        pieces = [(a, min(m, a + rows)) for a in range(0, m, rows)]
    best = None
    for a, b in pieces:
        P = np.ascontiguousarray(M[a:b], dtype=np.float64)
        sig, method = top_sigmas(P, device=device)
        rms = math.sqrt(float(np.einsum("ij,ij->", P, P)) / P.size) if P.size else 0.0
        del P
        edge = rms * (math.sqrt(b - a) + math.sqrt(n))
        r = sig[0] / edge if edge > 0 else (0.0 if sig[0] == 0 else math.inf)
        if best is None or r > best["ratio"]:
            best = {"ratio": r, "sigma_top": sig, "noise_bound": edge,
                    "sigma2_over_sigma1": (sig[1] / sig[0]) if len(sig) > 1 and sig[0] > 0 else None,
                    "method": method, "shape": [int(b - a), int(n)]}
    if len(pieces) > 1:
        best["method"] += "+pieces"
        best["pieces"] = {"n": len(pieces), "unit": "row_chunk", "rule": "ratio = max over row chunks (multiples of "
                                                                          f"{HAD} rows)"}
    return best


class EXL3(QuantFormat):
    kind = "exl3"
    has_scale = False            # 丸めの格子のスケールを持たない (ブロックの規則と再量子化の保証の被覆の対象外)
    checks_full_finite = True    # 配置の理由 (未対応の符号など) を先に書き、そのあとで確かめる (measure の中)
    blas_thread_sensitive = True  # float32 の行列積で復元するので、数値の末尾が BLAS のスレッド数で変わる
    results_key = "exl3"
    results_optional = True
    spectral_metric = ("sigma1 of the error in the rotated basis / the value expected for independent noise of the "
                       "same rms (params.exl3.spectral.rule); not the ratio to a re-quantization used for the other "
                       "formats")

    def detect(self, full, fn, quant, qn) -> bool:
        """量子化側の ``<m>.trellis``。フル精度側に同じ名前のテンソルがあるときは EXL3 として読まない (同名どうしの
        比較のまま。同じ EXL3 のフォルダを両側に渡したときや、EXL3 でない入力に偶然その名前があるとき)。"""
        return quant.kind == "safetensors" and qn.endswith(".trellis") and qn in _index(quant)["layouts"] \
            and not _full_has(full, qn)

    def is_aux_name(self, name: str, quant=None) -> bool:
        """suh・svh・目印・旧形式の符号・埋め込みの符号のベクトル。量子化側の読み口を渡したときだけ、同じ <m> に
        ``<m>.trellis`` があるものを補助とする (名前だけでは決めない。ほかの形式の入力の対応づけを変えない)。"""
        if quant is None or getattr(quant, "kind", None) != "safetensors":
            return False
        return name in _index(quant)["aux"]

    def full_name_for(self, quant, name: str):
        if quant.kind != "safetensors" or not name.endswith(".trellis") or name not in _index(quant)["layouts"]:
            return None
        return name[:-len(".trellis")] + ".weight"

    def shape_matches(self, full, fn, quant, qn) -> bool:
        """フル精度側 (out, in) と、trellis の (in, out) = [in/16, out/16] × 16 が、転置と 128 の倍数への詰め物で合うか。
        フル精度側の向きのまま合うもの (埋め込みの表など) も True にして、測定の側で理由つきの未対応にする。
        配置の読めない量子化された埋め込み (``<m>.signs``) と旧形式の符号ベクトルは trellis の形が線形層と違うので、形
        ではなく配置の理由で未対応にする (True を返し、測定の側で理由を書く)。読める埋め込みの表は、フル精度側の
        [行, 列] と行の数が同じで、列が群の数 × 256 に詰めた範囲 (群の数 = ⌈列 / 256⌉) のときだけ合う。"""
        lay = _index(quant)["layouts"].get(qn) or {}
        if (lay.get("unsupported") or {}).get("code") in ("embedding_layout", "legacy_sign_vectors"):
            return True
        fs = full.shape(fn)
        if lay.get("layout") == "embedding":    # [行, 列]: 行の数が同じで、列が群 × 256 に詰めた範囲 (上流の群の数の決め方)
            g = lay["groups"]
            return len(fs) == 2 and fs[0] == lay["embedding_rows"] and (g - 1) * EMB_GROUP < fs[1] <= g * EMB_GROUP
        qs = quant.shape(qn)
        if len(fs) != 2 or len(qs) != 3:
            return False
        ip, op = qs[0] * TILE, qs[1] * TILE
        return _padded(fs[1], ip) and _padded(fs[0], op) or (fs[0] == ip and fs[1] == op)

    def used_aux_tensors(self, quant) -> set:
        return set(_index(quant)["aux"]) if getattr(quant, "kind", None) == "safetensors" else set()

    def derived_pairs(self, full, quant, un_f, un_q):
        """同名で対応しなかった EXL3 のモジュールを、``DERIVED_RULES`` の規則でフル精度側の別の格納の一部に対応づける
        (結ばれた出力層・束ねたエキスパート・融合した q / k / v とそのバイアス)。部分は ``Source.add_view`` の名前で読む。規則の場合に見えて
        根拠が足りないモジュールは対応づけず、理由を記録する (``mapping_info`` の ``derived.not_derived``)。同じ読み口の
        組で 2 度呼ばれたら 1 度目の結果を返す。"""
        if getattr(full, "kind", None) != "safetensors" or getattr(quant, "kind", None) != "safetensors":
            return None
        c = full.__dict__.get("_exl3_derived")
        if c and c["quant"] is quant:
            return c["out"]
        uq = set(un_q)
        cand = {t[:-len(".trellis")]: lay for t, lay in _modules(full, quant).items() if t in uq}
        if not cand:
            return None
        fnames = set(full.names())
        d = _Derive(full)
        _derive_tied(d, full, cand, fnames)
        _derive_experts(d, full, cand, fnames)
        _derive_qkv(d, full, cand, fnames, quant, uq)
        if not d.pairs and not d.not_derived:
            return None
        if d.recs:
            full.derived = {**(full.derived or {}), **d.recs}
        summary = {"n_pairs": len(d.pairs), "by_rule": dict(sorted(d.by_rule.items())), "rule": DERIVED_RULE,
                   "rules": {k: DERIVED_RULES[k] for k in sorted(d.by_rule)}}
        if d.examples:
            summary["examples"] = d.examples
        if d.not_derived:
            summary["not_derived"] = dict(sorted(d.not_derived.items()))
        out = (d.pairs, d.used) if d.pairs else None
        full._exl3_derived = {"quant": quant, "out": out, "summary": summary}
        return out

    def mapping_info(self, full, quant, un_f, un_q) -> dict:
        idx = _modules(full, quant)
        if not idx:
            return {}
        left = sorted(n for n in un_q if n in idx)
        der = _derived_summary(full, quant)
        # 文は EXL3 の全部の入力で 1 通り (読める埋め込みの表の有無で変えない)
        head = ("<module>.trellis (with <module>.suh, <module>.svh and the codebook marker for a linear layer, or with "
                "<module>.signs for a quantized embedding table)")
        out = {"n_modules": len(idx), "n_unmatched_modules": len(left),
               "rule": head + " is compared with the "
                       "full-precision <module>.weight; modules whose full-precision weight has another name (split, "
                       "fused, stacked experts, or an output layer tied to the embedding) are not matched and are "
                       "listed here and in unmatched_quant" if der is None else
                       head + " is compared with the "
                       "full-precision <module>.weight; modules whose full-precision weight has another name are "
                       "matched only by the rules in derived (an output layer tied to the embedding, experts stacked "
                       "in one tensor, q / k / v fused in one tensor); the others are not matched and are listed here "
                       "and in unmatched_quant"}
        if left:
            out["unmatched_examples"] = left[:50]
        if der is not None:
            out["derived"] = der
        return {"exl3": out}

    def measure(self, ctx: MeasureContext):
        quant, qn, X, row = ctx.quant, ctx.qn, ctx.X, ctx.row
        st = quant.st
        lay = _index(quant)["layouts"][qn]
        K, cb = lay["bits_per_weight"], lay["codebook"]
        scheme = {"format": "exl3", "codebook": cb, "codebook_marker": lay["codebook_marker"],
                  "bits_per_weight": K, "trellis": qn, "trellis_shape": lay["trellis_shape"],
                  "suh": lay["suh"], "svh": lay["svh"]}
        if "config_bits_per_weight" in lay:
            scheme["config_bits_per_weight"] = lay["config_bits_per_weight"]
            scheme["config_bits_per_weight_matches"] = K is not None and lay["config_bits_per_weight"] == float(K)
        if "config_bits_per_weight_unreadable" in lay:  # 読めなかったときだけ (違いなし (matches) とは別に数える)
            scheme["config_bits_per_weight_unreadable"] = lay["config_bits_per_weight_unreadable"]
        emb = lay.get("layout") == "embedding"
        if emb:
            scheme.update({"layout": "embedding_table", "signs": lay["signs"], "groups": lay["groups"],
                           "group_width": EMB_GROUP})
        if K is not None and cb is not None:
            row["quant_type"] = type_name(K, cb, emb)

        def unsupported(code, reason):
            scheme["unsupported_code"] = code
            row.update({"kind": "unsupported", "reason": reason, "scheme": scheme})
            return None
        if "unsupported" in lay:
            return unsupported(lay["unsupported"]["code"], lay["unsupported"]["reason"])
        fdt = ctx.full.dtype(ctx.fn)
        if fdt not in ("BF16", "F16", "F32", "F64"):
            return unsupported("full_side_quantized",
                               f"the full-precision side is {fdt}; for EXL3 only an unquantized (BF16 / F16 / F32) "
                               "full-precision weight is compared")
        if emb:
            return self._measure_embedding(ctx, lay, scheme, unsupported)
        ip, op = lay["stored_in_out"]
        n_out, n_in = (int(v) for v in X.shape)
        if not (_padded(n_in, ip) and _padded(n_out, op)):
            return unsupported("orientation",
                               f"the trellis stores (in, out) = ({ip}, {op}), the full-precision weight is "
                               f"{[n_out, n_in]}: it matches without the transpose of a linear layer (for example an "
                               "embedding table quantized as a matrix), a layout not read")
        nf = full_nonfinite(X)                  # 有限でない値のあるフル精度側とは比べない (measure.FULL_NONFINITE_RULE)
        if nf is not None:
            row["full_side_nonfinite"] = nf
            return unsupported("full_side_nonfinite", full_nonfinite_reason(nf))
        scheme["stored_orientation"] = "(in, out), the transpose of the full-precision (out, in)"
        if ip != n_in or op != n_out:
            scheme["padded"] = {"in": [n_in, ip], "out": [n_out, op]}
        if "codebook_marker" in scheme and scheme["codebook_marker"]:
            mv = int(io.load_raw(st[scheme["codebook_marker"]]).view("<u4")[0])
            scheme["codebook_marker_value_is_fixed_multiplier"] = mv == (MUL1_MULT if cb == "mul1" else MCG_MULT)
        trel = io.load_raw(st[qn]).view("<u2").reshape(lay["trellis_shape"])
        suh = io.load_tensor(st[lay["suh"]]).astype(np.float32)
        svh = io.load_tensor(st[lay["svh"]]).astype(np.float32)
        scales = {"suh": _finite_nonzero(suh), "svh": _finite_nonzero(svh)}
        Xf = X.astype(np.float32, copy=False)
        E = np.zeros((ip, op), np.float32)       # 誤差 (詰めた行・列は 0)
        # 詰め物の記録: 入力側 = 詰めた行 (元の出力の列の範囲)、出力側 = 詰めた列 (全部の行。隅を含む)
        pad = {"input": [0.0, 0.0, 0, 0], "output": [0.0, 0.0, 0, 0]}      # 2 乗和、最大の |値|、要素数、0 でない数
        n_nonfinite = n_nan = 0
        step = HAD * 8

        def add_pad(side, p):
            if not p.size:
                return
            acc = pad[side]
            acc[0] += _sum_sq(p)
            acc[1] = max(acc[1], float(np.abs(p).max()))
            acc[2] += int(p.size)
            acc[3] += int(np.count_nonzero(p))
        for a in range(0, ip, step):
            b = min(ip, a + step)
            inner = decode_inner(trel[a // TILE:b // TILE], K, cb)
            Wh = reconstruct(inner, suh[a:b], svh)
            del inner
            k_nf = int((~np.isfinite(Wh)).sum())
            if k_nf:
                n_nonfinite += k_nf
                n_nan += int(np.isnan(Wh).sum())
            r1 = min(b, n_in)
            if r1 > a:
                E[a:r1, :n_out] = Wh[:r1 - a, :n_out] - Xf[:, a:r1].T
            if b > n_in:
                add_pad("input", Wh[max(0, n_in - a):, :n_out])
            if op > n_out:
                add_pad("output", Wh[:, n_out:])
            del Wh
        if n_nonfinite:                         # 量子化側の有限でない値 (quantstatic の規則 quant_side_finite で fail)
            row["quant_side_nonfinite"] = {"n_nan": n_nan, "n_inf": n_nonfinite - n_nan}
            return unsupported("nonfinite", f"{n_nonfinite} reconstructed value(s) are not finite (suh / svh not "
                                            "finite)")
        Eb = E[:n_in, :n_out]
        e2 = _sum_sq(Eb)
        x2 = _sum_sq(Xf)
        n_el = n_in * n_out
        rel = math.sqrt(e2 / x2) if x2 > 0 else (0.0 if e2 == 0 else math.inf)
        stats = {"n_elements": n_el, "tensor_rel_error": rel,
                 "rel_error_over_2_pow_minus_k": rel * 2.0 ** K,
                 "rms_error": math.sqrt(e2 / n_el) if n_el else 0.0,
                 "max_abs_error": _max_abs(Eb) if n_el else 0.0,
                 "rms_full": math.sqrt(x2 / n_el) if n_el else 0.0,
                 "scale_vectors": scales,
                 "blocks": None,
                 "blocks_note": "not applicable to EXL3: " + NOT_APPLICABLE["blocks"],
                 "not_applicable": sorted(NOT_APPLICABLE)}
        if pad["input"][2] or pad["output"][2]:
            stats["padding"] = {"rule": PADDING_RULE}
            for side in ("input", "output"):
                sq, pmax, n, nz = pad[side]
                if not n:
                    continue
                prms = math.sqrt(sq / n)
                stats["padding"][side] = {"n_elements": n, "n_nonzero": nz, "rms": prms, "max_abs": pmax,
                                          "rms_over_rms_error": prms / stats["rms_error"] if stats["rms_error"] > 0
                                          else None}
            if pad["output"][3]:
                row["exl3_output_padding_nonzero"] = True       # 所見 exl3_output_padding_nonzero
        row.update({"scheme": scheme, "stats": stats})
        if not (ctx.want or ctx.pieces):
            row["spectral"] = {"computed": False, "reason": "disabled"}
            return None
        dev = getattr(ctx, "device", None)
        mx = getattr(ctx, "spectral_max_elems", None) or SPECTRAL_MAX_ELEMS
        # 元の基底の比を先に計算し、そのあと E をその場で回転後の空間に移す (同じ大きさの配列をもう 1 つ持たない。
        # 値は別の配列に作るときと同じ)
        orig = _noise_ratio(Eb, dev, mx)
        del Eb
        Er, why = _rotate_error(E, suh, svh)
        del E
        if Er is None:
            row["spectral"] = {"computed": False, "reason": f"rotated basis not available: {why}"}
            return None
        rot = _noise_ratio(Er, dev, mx)
        r2 = _sum_sq(Er)
        del Er
        sp = {"computed": True, "method": rot["method"], "basis": "rotated", "ratio": rot["ratio"],
              "sigma_top": rot["sigma_top"], "noise_bound": rot["noise_bound"],
              "sigma2_over_sigma1": rot["sigma2_over_sigma1"], "shape": rot["shape"],
              "rms_error_rotated": math.sqrt(r2 / (ip * op)),
              "original_basis": {k: orig[k] for k in ("ratio", "sigma_top", "noise_bound", "sigma2_over_sigma1",
                                                       "method", "shape")}}
        if "pieces" in rot:
            sp["pieces"] = rot["pieces"]
        row["spectral"] = sp
        return None

    def _measure_embedding(self, ctx: MeasureContext, lay: dict, scheme: dict, unsupported):
        """量子化された埋め込みの表 (``<m>.trellis`` 2 次元 + ``<m>.signs``) を復元し、フル精度側の同じ [行, 列] の表と
        比べる。欄は線形層の行と同じ (相対誤差・2^-K との比・回転後の空間と元の基底のスペクトル比)。回転後の空間は、
        群ごとに H(signs · E) (上流の復号 signs · H(·) の逆。H は正規化した Walsh-Hadamard で自分の逆)。"""
        quant, qn, X, row = ctx.quant, ctx.qn, ctx.X, ctx.row
        st = quant.st
        K, groups = lay["bits_per_weight"], lay["groups"]
        n_rows, n_cols = (int(v) for v in X.shape)
        width = groups * EMB_GROUP
        nf = full_nonfinite(X)
        if nf is not None:
            row["full_side_nonfinite"] = nf
            return unsupported("full_side_nonfinite", full_nonfinite_reason(nf))
        if n_cols != width:
            scheme["padded"] = {"columns": [n_cols, width]}
        trel = io.load_raw(st[qn]).view("<u2").reshape(lay["embedding_rows"], -1)
        signs = io.load_tensor(st[lay["signs"]]).astype(np.float32)
        n_pm1 = int(np.count_nonzero(np.abs(signs) == 1.0))
        sign_rec = {"n_plus_one": int(np.count_nonzero(signs == 1.0)), "n_minus_one": int(np.count_nonzero(signs == -1.0)),
                    "n_other": int(signs.size - n_pm1)}
        Xf = X.astype(np.float32, copy=False)
        E = np.zeros((n_rows, width), np.float32)       # 誤差 (詰めた列は 0)
        sc = {"min_abs": None, "max_abs": None, "n_zero": 0, "n_nonfinite": 0}
        pad = [0.0, 0.0, 0, 0]                          # 詰めた列: 2 乗和、最大の |値|、要素数、0 でない数
        n_nonfinite = n_nan = 0
        step = EMB_CHUNK_ROWS
        for a in range(0, n_rows, step):
            b = min(n_rows, a + step)
            t = trel[a:b]
            s = _finite_nonzero(np.ascontiguousarray(t[:, ::(1 + 16 * K)]).view(np.float16))
            for k in ("n_zero", "n_nonfinite"):
                sc[k] += s[k]
            if s["min_abs"] is not None:
                sc["min_abs"] = s["min_abs"] if sc["min_abs"] is None else min(sc["min_abs"], s["min_abs"])
            if s["max_abs"] is not None:
                sc["max_abs"] = s["max_abs"] if sc["max_abs"] is None else max(sc["max_abs"], s["max_abs"])
            Wh = decode_embedding_rows(t, signs, K)
            k_nf = int((~np.isfinite(Wh)).sum())
            if k_nf:
                n_nonfinite += k_nf
                n_nan += int(np.isnan(Wh).sum())
            E[a:b, :n_cols] = Wh[:, :n_cols] - Xf[a:b]
            if width > n_cols:
                p = Wh[:, n_cols:]
                pad[0] += _sum_sq(p)
                pad[1] = max(pad[1], float(np.abs(p).max()))
                pad[2] += int(p.size)
                pad[3] += int(np.count_nonzero(p))
            del Wh
        if n_nonfinite:                         # 量子化側の有限でない値 (quantstatic の規則 quant_side_finite で fail)
            row["quant_side_nonfinite"] = {"n_nan": n_nan, "n_inf": n_nonfinite - n_nan}
            return unsupported("nonfinite", f"{n_nonfinite} reconstructed value(s) are not finite (ring scales or "
                                            "signs not finite)")
        Eb = E[:, :n_cols]
        e2 = _sum_sq(Eb)
        x2 = _sum_sq(Xf)
        n_el = n_rows * n_cols
        rel = math.sqrt(e2 / x2) if x2 > 0 else (0.0 if e2 == 0 else math.inf)
        stats = {"n_elements": n_el, "tensor_rel_error": rel,
                 "rel_error_over_2_pow_minus_k": rel * 2.0 ** K,
                 "rms_error": math.sqrt(e2 / n_el) if n_el else 0.0,
                 "max_abs_error": _max_abs(Eb) if n_el else 0.0,
                 "rms_full": math.sqrt(x2 / n_el) if n_el else 0.0,
                 "scale_vectors": {"ring_scale": sc, "signs": sign_rec},
                 "blocks": None,
                 "blocks_note": "not applicable to EXL3: " + EMB_NOT_APPLICABLE["blocks"],
                 "not_applicable": sorted(EMB_NOT_APPLICABLE)}
        if pad[2]:
            sq, pmax, n, nz = pad
            prms = math.sqrt(sq / n)
            stats["padding"] = {"rule": EMB_PADDING_RULE,
                                "columns": {"n_elements": n, "n_nonzero": nz, "rms": prms, "max_abs": pmax,
                                            "rms_over_rms_error": prms / stats["rms_error"] if stats["rms_error"] > 0
                                            else None}}
        row.update({"scheme": scheme, "stats": stats})
        if not (ctx.want or ctx.pieces):
            row["spectral"] = {"computed": False, "reason": "disabled"}
            return None
        dev = getattr(ctx, "device", None)
        mx = getattr(ctx, "spectral_max_elems", None) or SPECTRAL_MAX_ELEMS
        orig = _noise_ratio(Eb, dev, mx)
        del Eb
        if sign_rec["n_other"]:
            row["spectral"] = {"computed": False, "reason": "rotated basis not available: the signs are not all +1 / -1"}
            return None
        for a in range(0, n_rows, step):        # その場で回転後の空間へ (群ごとに H(signs · E))
            b = min(n_rows, a + step)
            E[a:b] = wht((E[a:b].reshape(b - a, groups, EMB_GROUP) * signs[None, :, :])).reshape(b - a, width)
        rot = _noise_ratio(E, dev, mx)
        r2 = _sum_sq(E)
        del E
        sp = {"computed": True, "method": rot["method"], "basis": "rotated", "ratio": rot["ratio"],
              "sigma_top": rot["sigma_top"], "noise_bound": rot["noise_bound"],
              "sigma2_over_sigma1": rot["sigma2_over_sigma1"], "shape": rot["shape"],
              "rms_error_rotated": math.sqrt(r2 / (n_rows * width)),
              "original_basis": {k: orig[k] for k in ("ratio", "sigma_top", "noise_bound", "sigma2_over_sigma1",
                                                       "method", "shape")}}
        if "pieces" in rot:
            sp["pieces"] = rot["pieces"]
        row["spectral"] = sp
        return None

    def results_summary(self, rows: list):
        rs = _exl3_rows(rows)
        if not rs:
            return None
        return self._summary(rs)

    def results_summary_for(self, rows: list, full, quant, unmatched_quant=None):
        """``results.exl3``: 行の集計に、量子化側の EXL3 のモジュールのうち比べた割合 (本数と格納の要素数) を足したもの。
        行が 1 本も無くても、EXL3 のモジュールがあれば出す (全部が対応しなかったときなど)。unmatched_quant: 対応しなかった
        量子化側の名前 (行に無いモジュールを、対応しなかったものと ``names=`` で選ばなかったものに分ける)。"""
        mods = _modules(full, quant)
        if not mods:
            return self.results_summary(rows)
        out = self._summary(_exl3_rows(rows))
        comp = _compared(rows, mods, set(unmatched_quant or ()))
        keys = list(out)
        i = keys.index("n_unsupported") + 1
        return {**{k: out[k] for k in keys[:i]}, "compared": comp, **{k: out[k] for k in keys[i:]}}

    def _summary(self, rs: list) -> dict:
        meas = [r for r in rs if r.get("kind") == self.kind and "stats" in r]

        def rng(vals):
            v = sorted(x for x in vals if x is not None)
            return {"min": v[0] if v else None, "max": v[-1] if v else None}
        by: dict = {}
        for r in meas:
            by.setdefault(r["quant_type"], []).append(r)
        by_type = {}
        for t, xs in sorted(by.items()):
            sp = [r.get("spectral") or {} for r in xs]
            by_type[t] = {"n_tensors": len(xs),
                          "tensor_rel_error": rng(r["stats"]["tensor_rel_error"] for r in xs),
                          "rel_error_over_2_pow_minus_k": rng(r["stats"]["rel_error_over_2_pow_minus_k"] for r in xs),
                          "spectral_ratio": rng(s.get("ratio") for s in sp if s.get("computed")),
                          "sigma2_over_sigma1": rng(s.get("sigma2_over_sigma1") for s in sp if s.get("computed")),
                          "spectral_ratio_original_basis": rng((s.get("original_basis") or {}).get("ratio")
                                                               for s in sp if s.get("computed"))}
        uns: dict = {}
        for r in rs:
            if r.get("kind") == "unsupported":
                c = (r.get("scheme") or {}).get("unsupported_code", "other")
                uns[c] = uns.get(c, 0) + 1
        cfg = [r["scheme"] for r in rs if "config_bits_per_weight_matches" in (r.get("scheme") or {})]
        n_cfg_bad = sum(1 for r in rs if "config_bits_per_weight_unreadable" in (r.get("scheme") or {}))
        out = {"n_tensors": len(rs), "n_measured": len(meas),
                "n_unsupported": sum(1 for r in rs if r.get("kind") == "unsupported"),
                "unsupported_by_code": dict(sorted(uns.items())),
                "codebook": _count(r["scheme"]["codebook"] for r in rs if r["scheme"].get("codebook")),
                "bits_per_weight": _count(_kstr(r["scheme"]["bits_per_weight"]) for r in rs
                                          if r["scheme"].get("bits_per_weight") is not None),
                "n_padded": sum(1 for r in meas if "padded" in r["scheme"]),
                "n_output_padding_nonzero": sum(1 for r in meas if r.get("exl3_output_padding_nonzero")),
                "n_config_bits_per_weight_differs": sum(1 for s in cfg if not s["config_bits_per_weight_matches"]),
                "n_codebook_marker_value_differs": sum(
                    1 for r in rs if (r.get("scheme") or {}).get("codebook_marker_value_is_fixed_multiplier") is False),
                "by_type": by_type}
        if n_cfg_bad:                           # 設定の bits_per_weight が読めなかった本数 (あるときだけ。differs の 0 と区別)
            out["n_config_bits_per_weight_unreadable"] = n_cfg_bad
        n_sg = sum(1 for r in meas if ((r["stats"].get("scale_vectors") or {}).get("signs") or {}).get("n_other"))
        if n_sg:                                # 符号に ±1 以外のある埋め込みの表 (あるときだけ。無い入力は変わらない)
            out["n_embedding_signs_not_pm1"] = n_sg
        large = _derived_large_rel_error(meas)
        if large:                               # 規則の行で相対誤差が目安以上のものがあるときだけ (無い入力は変わらない)
            out["derived_rel_error_large"] = large
        return out

    def uncovered_types(self, rows: list) -> dict:
        """判定ありの量子化の行のうち、宣言があっても被覆に数えない型 {型: 理由} (EXL3 の型すべて。合否の基準を持たない
        ので pass にしない。宣言の上限は当てて fail は出す)。"""
        by: dict = {}
        for r in rows:
            if r.get("kind") == self.kind and "stats" in r and r.get("quant_type"):
                by.setdefault(r["quant_type"], []).append(r)
        out = {}
        for t, xs in sorted(by.items()):
            why = NO_PASS_CRITERION
            n_op = sum(1 for r in xs if r.get("exl3_output_padding_nonzero"))
            if n_op:
                why += (f"; {n_op} tensor(s) of this type have nonzero values in the padded output columns "
                        "(results.rows[].stats.padding.output; finding exl3_output_padding_nonzero)")
            out[t] = why
        return out

    def uncovered_not_compared(self, results: dict, allowed: set) -> tuple:
        """比べなかった EXL3 のモジュール (未対応・形の不一致・対応しなかったもの。``names=`` で選ばなかったものは除く) の
        うち、宣言の allow_* が true で fail にならないものを被覆の外にする: ({単位: 理由}, not_judged_reason の先頭に置く文
        か None)。単位はヘッダから読んだ型 (読めなければ ``NOT_TYPED``)。allowed: true にした allow_* の名前の集合。
        allow_* が false のときはその規則で fail になるので足さない (NVFP4 の ``grid_coarse`` と同じ作法)。"""
        c = (results.get(self.results_key) or {}).get("compared") or {}
        use = [("unsupported", "unsupported", "allow_unsupported"),
               ("shape_mismatch", "shape mismatch", "allow_unsupported"),
               ("not_matched", "not matched to a full-precision weight", "allow_unmatched")]
        units: dict = {}
        total, by_unit, keys = 0, {}, set()
        for u, d in sorted((c.get("not_compared_by_type") or {}).items()):
            parts, n_u, ks = [], 0, set()
            for k, text, key in use:
                n = d.get(k, 0)
                if n and key in allowed:
                    parts.append(f"{n} {text}")
                    n_u += n
                    ks.add(key)
            if not n_u:
                continue
            total += n_u
            by_unit[u] = n_u
            keys |= ks
            units[u] = (f"{n_u} EXL3 module(s) of this type were not compared with the full-precision weights ("
                        + ", ".join(parts) + "; results.exl3.compared), and " + " / ".join(sorted(ks))
                        + " = true takes them out of the fail rule; they are not judged, which is not a pass")
        if not units:
            return {}, None
        lead = (f"{total} EXL3 module(s) (" + ", ".join(f"{u}: {n}" for u, n in by_unit.items())
                + ") were not compared with the full-precision weights (results.exl3.compared), and "
                + " / ".join(sorted(keys)) + " = true makes them not judged; not judged is not a pass, and they stay "
                "uncovered whatever rules are declared (declaration_check.coverage.uncovered)")
        return units, lead

    def findings(self, rows: list) -> list:
        """出力側の詰め物が 0 でない行があるときの所見 (1 件)。"""
        xs = sorted((r for r in rows if r.get("kind") == self.kind and r.get("exl3_output_padding_nonzero")),
                    key=lambda r: r["tensor"])
        if not xs:
            return []
        return [{"level": "warning", "kind": "exl3_output_padding_nonzero", "path": "rows",
                 "detail": {"n_tensors": len(xs), "examples": [r["tensor"] for r in xs][:20],
                            "max_abs": max(r["stats"]["padding"]["output"]["max_abs"] for r in xs),
                            "n_nonzero": sum(r["stats"]["padding"]["output"]["n_nonzero"] for r in xs),
                            "note": OUTPUT_PADDING_NOTE}}]

    def verdict_notes(self, results: dict) -> list:
        """verdict の注記 (EXL3 のモジュールがあるときだけ)。画面は注記を先頭から数件しか出さないので、EXL3 の注記は
        1 行にまとめる (合格の基準が無いこと、比べた割合、詰め物、目印の順。置く位置は quantstatic が決める)。"""
        x = results.get(self.results_key)
        if not x:
            return []
        out = [NO_PASS_CRITERION + " (params.exl3.judgement)"]
        c = x.get("compared")
        if c and c["n_compared"] < c["n_modules"]:
            unk = c.get("n_modules_size_unknown")
            out.append(
                f"{c['n_compared']} of {c['n_modules']} EXL3 module(s) were compared with the full-precision "
                f"weights ({_frac_text(c['stored_elements_compared'], c['stored_elements'])} of the stored elements"
                + (f"; {unk} module(s) whose stored size is not known from the trellis shape ("
                   + "a trellis that is neither a linear layer nor a readable embedding table"
                   + ") are not in these element counts" if unk else "")
                + f"); not compared: {c['n_unsupported']} unsupported, {c['n_shape_mismatch']} shape mismatch, "
                f"{c['n_not_matched']} not matched, {c['n_not_selected']} not selected (results.exl3.compared, "
                "mapping.exl3)")
        by_rule = ((((results.get("mapping") or {}).get("exl3") or {}).get("derived") or {}).get("by_rule")) or {}
        if by_rule:                             # 規則で対応づけたものがあるときだけ (無い入力の画面は変わらない)
            large = x.get("derived_rel_error_large")
            out.append(f"{sum(by_rule.values())} tensor(s) were matched to a part of another full-precision tensor by "
                       "the rules of mapping.exl3.derived (" + ", ".join(f"{k}: {v}" for k, v in by_rule.items())
                       + "); "
                       + (f"{large['n_tensors']} EXL3 row(s) among them have a relative error of "
                          f"{large['rel_error_at_least']:g} or more (results.exl3.derived_rel_error_large; a mark for "
                          "the record, not a pass or fail threshold); " if large else "")
                       + DERIVED_LARGE_REL_ERROR_MEANING + " (results.rows[].mapping)")
        if x.get("n_output_padding_nonzero"):
            out.append(f"{x['n_output_padding_nonzero']} tensor(s) have nonzero values in the padded output "
                       "columns (finding exl3_output_padding_nonzero)")
        if x.get("n_config_bits_per_weight_unreadable"):
            out.append(f"{x['n_config_bits_per_weight_unreadable']} tensor(s) have a bits_per_weight in "
                       "quantization_config.json that could not be read, or the file itself could not be read "
                       "(results.rows[].scheme.config_bits_per_weight_unreadable); the type is read from the trellis")
        if x.get("n_embedding_signs_not_pm1"):
            out.append(f"{x['n_embedding_signs_not_pm1']} quantized embedding table(s) have signs other than +1 / -1 "
                       "(results.rows[].stats.scale_vectors.signs.n_other), which the exllamav3 converter does not "
                       "write; the values are reconstructed with the stored signs as the decoder would; no spectral "
                       "ratio is recorded for them (neither in the rotated basis nor in the original basis), and a "
                       "declared spectral_ratio_max fails for them as not evaluable")
        if x.get("n_codebook_marker_value_differs"):
            out.append(f"{x['n_codebook_marker_value_differs']} tensor(s) have a codebook marker whose value is "
                       "not the fixed multiplier of its codebook (results.rows[].scheme."
                       "codebook_marker_value_is_fixed_multiplier); this check uses only the presence of the marker")
        return ["EXL3: " + ". ".join(out)]

    def params_expected_step(self, rows=None) -> dict:
        if not _exl3_rows(rows):
            return {}
        return {"exl3": "not applicable (no element-wise rounding grid; params.exl3.not_applicable)"}

    def params_extra(self, rows=None) -> dict:
        return self._params(rows, _has_embedding_rows(rows))

    def params_extra_for(self, rows, full, quant) -> dict:
        """params.exl3.embedding_table を足す条件は「量子化側の EXL3 のモジュールに読める埋め込みの表がある」(形の不一致の
        行になった表、names= で選ばなかった表も含む。results.exl3.compared・mapping.exl3 と同じ条件)。"""
        return self._params(rows, _input_has_tables(rows, full, quant))

    def _params(self, rows, tables: bool) -> dict:
        # 表がある入力は、EXL3 の行が 1 本も無くても (表だけで形の不一致・names= で全部外した) 出す: compared.rule と
        # 画面の注記が params.exl3.judgement を指すため。表の無い入力は行が無ければ出さない。説明の文 (not_read・
        # judgement ほか) は表の有無で変えない。表の形の説明 (embedding_table) だけ、読める表があるときに足す
        if not _exl3_rows(rows) and not tables:
            return {}
        out = self._params_linear(rows)
        if tables:
            out["embedding_table"] = dict(EMB_PARAMS, not_applicable=dict(EMB_NOT_APPLICABLE))
        return {"exl3": out}

    def _params_linear(self, rows) -> dict:
        return {
            "format": "EXL3 (exllamav3): per linear layer <m>.trellis (I16, [in/16, out/16, 16 * K]), <m>.suh (F16, "
                      "[in]), <m>.svh (F16, [out]) and a codebook marker <m>.mul1 or <m>.mcg (I32, one element; only "
                      "its presence is used; neither = 3INST); K = bits per weight = trellis.shape[-1] / 16, an integer "
                      "1 to 8 or 1.5 / 2.5 / 3.5 (mul1 only); stored as (in, out), the transpose of the "
                      "full-precision (out, in), with in and out rounded up to multiples of 128",
            "reconstruction": "states: tile (i, j) holds a ring of 256 * K bits; state t is the 16-bit window ending at "
                              "bit floor((t + 1) * 2K / 2) of the ring (two 16-bit words per little-endian 32-bit "
                              "word); values: codebook(state); the 256 values go to fixed positions of the 16 x 16 tile "
                              "(tensor-core order); W = ((H x inner) * suh[:, None]) x H * svh[None, :], H = the 128 x "
                              "128 Sylvester Hadamard matrix / sqrt(128), applied per block of 128 rows (left) and "
                              "columns (right); computed in float32 (the codebook values are exact F16)",
            "codebooks": {"3inst": "x = state * 89226354 + 64248484 (mod 2^32); y = (x & 0x8fff8fff) ^ 0x3b603b60; "
                                   "value = F16(F16(y & 0xffff) + F16(y >> 16))",
                          "mcg": "x = state * 0xcbac1fed (mod 2^32); then as 3inst",
                          "mul1": "x = state * 0x83dcd12d (mod 2^32); b = sum of the 4 bytes of x; value = "
                                  "F16((1024 + b) * F16(0x1eee) + F16(0xc931)) (one rounding)"},
            "metrics": {"tensor_rel_error": "||W_hat - W||_F / ||W||_F over the unpadded (out, in) block",
                        "rel_error_over_2_pow_minus_k": "tensor_rel_error * 2^K (2^-K is the distortion bound of a "
                                                        "Gaussian source at K bits; record only)",
                        "padding": PADDING_RULE + " (stats.padding.input / stats.padding.output)",
                        "scale_vectors": "magnitude range, zeros and non-finite values of suh and svh (record only)"},
            "spectral": {"rule": SPECTRAL_RULE,
                         "original_basis": "the same ratio for the error in the basis of the full-precision weight "
                                           "(record only; per-channel scales make it less even)",
                         "limit": "a low-rank change whose largest singular value is below the noise bound is not "
                                  "visible; the lower K, the higher that bound",
                         "max_elements": "matrices with more elements are split into row chunks (multiples of 128 "
                                         "rows); ratio = max over chunks"},
            "not_applicable": dict(NOT_APPLICABLE),
            "not_read": NOT_READ,
            "mapping": "<module>.trellis is compared with the full-precision <module>.weight (renamed in "
                       "mapping.renamed); other names are reported as unmatched (mapping.exl3)"
                       if not any("mapping" in r for r in _exl3_rows(rows)) else
                       "<module>.trellis is compared with the full-precision <module>.weight (renamed in "
                       "mapping.renamed), or by a rule of mapping.exl3.derived with a part of another full-precision "
                       "tensor (results.rows[].mapping); other names are reported as unmatched (mapping.exl3)",
            "judgement": NO_PASS_CRITERION + "; max_tensor_rel_error is given per type EXL3_<K>bpw_<codebook> "
                         "(EXL3_<K>bpw_mul1_embedding for quantized embedding tables); "
                         "spectral_ratio_max is applied to the ratio defined in params.exl3.spectral (in the rotated "
                         "basis), not to a ratio to a re-quantization (declaration_check.rules[].exl3); this ratio can "
                         "be above the upper end of the plausible range of spectral_ratio_max (set for the ratio to a "
                         "re-quantization of the other formats) even for benign files; rules on deviations in steps, "
                         "step ratios, clipped counts, block errors and re-quantization do not apply to these rows",
            "compared": "results.exl3.compared counts the EXL3 modules of the quantized side and how many of them, and "
                        "what part of their stored elements, were compared; not_compared_by_type gives the modules "
                        "that were not compared per type (not selected ones excluded)",
            "numerics": "the Hadamard products are computed in float32 with the matrix library, so the last digits "
                        "of the reported numbers can differ between machines or libraries",
            "source": "decoding as in exllamav3 (MIT License), from the exllamav3 source at tag v1.6.4 (commit da68d57)",
        }

    def notes(self, rows) -> list:
        return self._notes(rows, _has_embedding_rows(rows))

    def notes_for(self, rows, full, quant) -> list:
        return self._notes(rows, _input_has_tables(rows, full, quant))

    def _notes(self, rows, tables: bool) -> list:
        if not _exl3_rows(rows) and not tables:      # _params と同じ条件
            return []
        return [
            "EXL3: EXL3 (exllamav3) does not round weights element by element: it rotates each weight matrix "
            "(Hadamard transforms with sign and scale vectors) and encodes 256-element tiles as trellis codes, chosen "
            "with calibration data that the files do not hold; this check reconstructs the weights from the files and "
            "reports their difference from the full-precision weights as numbers (relative error and the spectral "
            "ratio; results.exl3, results.rows[].stats and spectral); deviations in quantization steps and byte "
            "comparison with a re-quantization are not defined for it (results.rows[].stats.not_applicable)",
            "EXL3: " + NO_PASS_CRITERION + "; results.exl3.compared gives how many EXL3 modules (and stored "
            "elements) were compared",
            "EXL3: the spectral ratio of EXL3 rows is the largest singular value of the error in the rotated basis "
            "divided by the value expected for independent noise of the same rms (params.exl3.spectral), not the "
            "ratio to a re-quantization used for the other formats; a low-rank change below that noise level is not "
            "visible, and the lower the bits per weight the higher that level",
            "EXL3: padded rows and columns (dimensions rounded up to a multiple of 128) are left out of the comparison "
            "and recorded per side (stats.padding.input / output); nonzero padded output columns are reported "
            "(finding exl3_output_padding_nonzero); layouts listed in params.exl3.not_read are unsupported with the "
            "reason",
        ] + ([EMB_NOTE] if tables else [])


def _unit_of(lay: dict) -> str:
    """モジュールの被覆の単位: ヘッダから読んだ型 (行の quant_type と同じ名前)。K か符号帳が読めなければ ``NOT_TYPED``。"""
    K, cb = lay.get("bits_per_weight"), lay.get("codebook")
    return type_name(K, cb, lay.get("layout") == "embedding") if K is not None and cb is not None else NOT_TYPED


# results.exl3.compared.rule (EXL3 の全部の入力で 1 通り。n_embedding_tables は読める表があるときだけ出る)
COMPARED_RULE = (
    "modules = <module>.trellis on the quantized side (not those whose name is also on the full-precision side); "
    "compared = measured against the full-precision weight; not_in_rows = not_matched (not matched to a "
    "full-precision weight, mapping.exl3) + not_selected (names=); stored elements = in x out as stored (padded to "
    "multiples of 128) for a linear layer, from the trellis shape, and rows x groups x 256 (padded to whole groups of "
    "256 columns) for a quantized embedding table, from the trellis and signs shapes (n_embedding_tables, given "
    "only when there is at least one, is the number of readable tables); modules "
    "whose stored size is known from neither (a trellis that is neither 3-dimensional nor a readable embedding "
    "table) are counted in n_modules_size_unknown, not in the elements; not_compared_by_type = the modules not "
    "compared (not selected ones excluded) per type read from the header")


def _compared(rows: list, mods: dict, unmatched: set = frozenset()) -> dict:
    """量子化側の EXL3 のモジュールのうち比べたもの (本数と格納の要素数) と、比べなかったものの型ごとの内訳。行に無い
    モジュールは、unmatched (対応しなかった量子化側の名前) にあれば対応しなかったもの、無ければ選ばなかったもの。"""
    by_q = {r.get("quant_tensor"): r for r in rows if r.get("quant_tensor") in mods}
    n_cmp = n_uns = n_shape = n_unm = 0
    el_all = el_cmp = 0
    n_unknown = 0
    nc: dict = {}

    def add(t, k):
        d = nc.setdefault(_unit_of(mods[t]), {})
        d[k] = d.get(k, 0) + 1
    for t, lay in sorted(mods.items()):
        el = _stored_elements(lay)
        if el is None:
            n_unknown += 1
        else:
            el_all += el
        r = by_q.get(t)
        if r is None:
            if t in unmatched:
                n_unm += 1
                add(t, "not_matched")
            continue
        if r.get("kind") == "exl3" and "stats" in r:
            n_cmp += 1
            el_cmp += el or 0
        elif r.get("kind") == "shape_mismatch":
            n_shape += 1
            add(t, "shape_mismatch")
        else:
            n_uns += 1
            add(t, "unsupported")
    n_out = len(mods) - len(by_q)
    n_tab = sum(1 for lay in mods.values() if lay.get("layout") == "embedding")
    out = {"n_modules": len(mods), "n_compared": n_cmp, "n_unsupported": n_uns, "n_shape_mismatch": n_shape,
           "n_not_in_rows": n_out, "n_not_matched": n_unm, "n_not_selected": n_out - n_unm,
           "stored_elements": el_all, "stored_elements_compared": el_cmp,
           "fraction_of_stored_elements": (el_cmp / el_all) if el_all else None,
           "rule": COMPARED_RULE}
    if n_unknown:
        out["n_modules_size_unknown"] = n_unknown
    if n_tab:                                   # 読める埋め込みの表の本数 (あるときだけ。無い入力は変わらない)
        out["n_embedding_tables"] = n_tab
    if nc:
        out["not_compared_by_type"] = {u: dict(sorted(d.items())) for u, d in sorted(nc.items())}
    return out


def _derived_large_rel_error(meas: list) -> dict | None:
    """規則で対応づけた EXL3 の行 (mapping あり) のうち、相対誤差が DERIVED_LARGE_REL_ERROR 以上のもの (記録だけ。
    判定には使わない)。無ければ None。"""
    xs = sorted((r for r in meas if r.get("mapping")
                 and (r["stats"].get("tensor_rel_error") or 0.0) >= DERIVED_LARGE_REL_ERROR), key=lambda r: r["tensor"])
    if not xs:
        return None
    return {"n_tensors": len(xs), "rel_error_at_least": DERIVED_LARGE_REL_ERROR,
            "by_rule": _count(r["mapping"].get("rule") for r in xs),
            "examples": [r["tensor"] for r in xs][:20],
            "rule": ("rows matched by a rule of mapping.exl3.derived whose tensor_rel_error is at least "
                     "rel_error_at_least; this bound is a mark for the record, not a pass or fail threshold, and "
                     "the verdict does not use it; " + DERIVED_LARGE_REL_ERROR_MEANING)}


def _frac_text(a: int, b: int) -> str:
    return f"{a} of {b} ({100.0 * a / b:.3g}%)" if b else f"{a} of {b}"


def _padded(n: int, stored: int) -> bool:
    """元の次元 n を 128 の倍数に切り上げた (か、そのままの) 格納の次元か。"""
    return stored == n or (n % HAD != 0 and stored == -(-n // HAD) * HAD)


def _count(it) -> dict:
    out: dict = {}
    for k in it:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _has_tables(mods: dict) -> bool:
    """量子化側の EXL3 のモジュール (``_modules``) に読める埋め込みの表 (配置が embedding) があるか。"""
    return any(lay.get("layout") == "embedding" for lay in mods.values())


def _input_has_tables(rows, full, quant) -> bool:
    """params・notes の表の文に切り替える条件: 量子化側に読める埋め込みの表がある (測った行に無くてもよい。形の不一致の
    行になった表・names= で選ばなかった表も含む)。results.exl3.compared と mapping.exl3 と同じ条件。"""
    return _has_tables(_modules(full, quant)) or _has_embedding_rows(rows)


def _has_embedding_rows(rows) -> bool:
    return any((r.get("scheme") or {}).get("layout") == "embedding_table" for r in _exl3_rows(rows))


def _exl3_rows(rows) -> list:
    return [r for r in rows or () if (r.get("scheme") or {}).get("format") == "exl3"]


FORMAT = EXL3()
