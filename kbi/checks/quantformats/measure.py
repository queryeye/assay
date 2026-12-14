"""測定の共通部分: 量子化ステップ単位の偏差の集計 (``_Acc``)、スケールの単位 (ブロック) ごとの統計
(``_BlockAcc``)、行のかたまりへの分割、ブロック量子化 (整数の符号 × ステップ + オフセット) の突合
``measure_affine``、浮動小数の格子 (符号表 × スケール) の突合 ``measure_grid``、ブロック単位のスケールの補助
(``_block_amax`` / ``_cast_scale_bits`` / ``_raw_scale_bits``)。形式ごとの読み取りは呼び出し側が行う。"""
from __future__ import annotations

import math

import numpy as np

from ...core import io_safetensors as io
from ...core import io_gguf_ext as ige
from ...core import io_ext as iox

HIST_EDGES = (0.0, 0.125, 0.25, 0.375, 0.5, 0.5625, 0.75, 1.0, 2.0, 4.0, 8.0, math.inf)
HIST_LABELS = ("0",) + tuple(
    f"({HIST_EDGES[i - 1]:g},{HIST_EDGES[i]:g}]" for i in range(1, len(HIST_EDGES)))
CHUNK_ELEMS = 1 << 23

# 単位丸め誤差 (スケールの格納精度による相対誤差の上限)
UNIT_ROUNDOFF = {"F32": 2.0 ** -24, "BF16": 2.0 ** -8, "F16": 2.0 ** -11, "F64": 2.0 ** -53}

# F16 のスケールが正規数でないブロック (|step| < 2^-14。非正規数と 0) の幅 (GGUF の Q8_0 / Q4_0 / Q5_0 / Q4_1 / Q5_1
# だけ。``measure_affine`` の説明と ``SUBNORMAL_SCALE_RULE`` を参照)。
F16_MIN_NORMAL = 2.0 ** -14
F16_SUBNORMAL_ROUNDING = 2.0 ** -25          # 非正規数の範囲での F16 の丸めの誤差の上限 (刻み 2^-24 の半分。絶対)
SUBNORMAL_SCALE_SLACK = 2.0 ** -20           # float32 の割り算・掛け算の端数ぶんの相対の余裕
SUBNORMAL_SCALE_RULE = (
    "GGUF Q8_0/Q4_0/Q5_0/Q4_1/Q5_1 (codes picked before the scale is rounded to F16): in a block whose stored F16 "
    "scale is below the smallest normal F16 (|step| < 2^-14: subnormal or 0) the F16 rounding error of the scale is "
    "absolute (at most 2^-25), not relative, so beyond_scale_rounding there uses "
    "|x - y| > (0.5*|step| + (min(|level|, n) + 0.5)*2^-25) * (1 + 2^-20) + o for a subnormal step and "
    "|x - y| > n*2^-25 * (1 + 2^-20) + o for a step of 0 (level = the stored code, n = the expected-step rule's n: "
    "Q8_0 127, Q4_0 8, Q5_0 16, Q4_1 15, Q5_1 31; o = u*|offset| + 2^-25 for the types with a minimum, else 0; "
    "u = 2^-11); blocks with a normal scale keep the relative rule 0.5*|step| + u*(|ideal|*|step| + |offset|); "
    "over 0.5*|step| + u*|offset| the widening is under "
    "3.8e-6 per element for Q8_0, 1.0e-6 for Q5_1, 5.0e-7 for Q5_0 and Q4_1 and 2.6e-7 for Q4_0, and it only "
    "reaches blocks with such a scale, whose values are all small (Q8_0: the elements it explains have |x| under "
    "7.9e-3; for the types with a "
    "minimum it is the range max - min that is small); these types are re-quantized and byte-compared by default (require_requant_reproduced), "
    "which covers such blocks exactly; results.rows[].stats.subnormal_scale counts the elements in such blocks and "
    "those the widening explained")

# K 系 (Q2_K / Q3_K / Q4_K / Q5_K / Q6_K) の、格納された step が 0 の小ブロック (``measure_affine`` の説明と
# ``K_ZERO_STEP_RULE`` を参照)。参照量子化器 (llama.cpp ggml-quants.c) は、小ブロックの scale を「超ブロックの最大の
# scale ÷ SC」の単位で 0..SC の符号に丸める (Q3_K・Q6_K は符号つきで |符号| ≤ SC)。SC は下の値。最小値つきの型は min も
# 同じく「最大の min ÷ SCMIN」の単位で丸める。
K_SUPERBLOCK = 256
K_SCALE_CODE_MAX = {"Q2_K": 15, "Q3_K": 32, "Q4_K": 63, "Q5_K": 63, "Q6_K": 128}
K_MIN_CODE_MAX = {"Q2_K": 15, "Q4_K": 63, "Q5_K": 63}
# 幅 (単位 = 超ブロックの最大の格納 step ÷ SC の何倍か) = (n + 1) / 2。n は期待ステップの規則の n
# (Q2_K 3、Q3_K 4、Q4_K 15、Q5_K 31、Q6_K 32)。最大の step に対する比では Q2_K 2/15 ≈ 0.133、Q3_K 2.5/32 ≈ 0.078、
# Q4_K 8/63 ≈ 0.127、Q5_K 16/63 ≈ 0.254、Q6_K 16.5/128 ≈ 0.129。
K_ZERO_STEP_UNITS = {"Q2_K": 2.0, "Q3_K": 2.5, "Q4_K": 8.0, "Q5_K": 16.0, "Q6_K": 16.5}
K_ZERO_SUPERBLOCK_UNIT = 2.0 ** -25          # 超ブロックの最大の格納 step が 0 のときの単位 (絶対。F16 の d が 0 に丸まる上限)
# 格納 d・dmin が F16 の非正規数の範囲にある超ブロックで足す絶対の幅 (丸めの誤差が相対でなく絶対 2^-25 になるぶん):
# 最大の格納 |step| S < SC·2^-14 なら w·2^-25 (S > 0 の超ブロック)、最小値つきの型で最大の格納 |offset| O < SCMIN·2^-14
# (O = 0 を含む) なら (SCMIN + 0.5)·2^-25 (S = 0 の超ブロックにも)。条件は格納された step・offset の大きさで、値の
# 大きさではない (Q4_K・Q5_K・Q6_K ではふつうの大きさの重みも入り、dmin のぶんは負の値の無い超ブロックにも当たる)。
# 1 要素あたり最大で Q2_K 5.22e-7、Q3_K 7.46e-8、Q4_K 2.14e-6、Q5_K 2.37e-6、Q6_K 4.92e-7 (切り上げ)。
K_SUBNORMAL_ROUNDING = F16_SUBNORMAL_ROUNDING
K_ZERO_STEP_RULE = (
    "GGUF K-quants (Q2_K/Q3_K/Q4_K/Q5_K/Q6_K): an element of a sub-block whose stored step is 0 (stored value = the "
    "offset) does not count as beyond_scale_rounding (so not as unexplained) when |x - y| <= w*U + m, where U = the "
    "largest stored |step| in its 256-element super-block divided by SC (SC = Q2_K 15, Q3_K 32, Q4_K 63, Q5_K 63, "
    "Q6_K 128: the reference quantizer rounds each sub-block scale to a code 0..SC in that unit, and a code of 0 means "
    "the sub-block's scale was under U/2), w = (n + 1)/2 (n = the expected-step rule's n; w = Q2_K 2, Q3_K 2.5, Q4_K "
    "8, Q5_K 16, Q6_K 16.5, i.e. 0.133, 0.078, 0.127, 0.254 and 0.129 times the largest step), and m = 0.5 * (the "
    "largest stored |offset| in the super-block) / SCMIN for the types with a minimum (SCMIN = Q2_K 15, Q4_K 63, "
    "Q5_K 63), else 0; when the largest stored step of the super-block is 0, w*U is replaced by the absolute width "
    "(n + 1)*SC*2^-25, so the bound is (n + 1)*SC*2^-25 + m; where the stored d or dmin of the super-block is in the F16 subnormal range, its F16 "
    "rounding is absolute (up to 2^-25) rather than relative, so the bound gains w*2^-25 when the largest stored "
    "|step| S of the super-block is under SC*2^-14 (S > 0), and, for the types with a minimum, (SCMIN + 0.5)*2^-25 "
    "when the largest stored |offset| O is under SCMIN*2^-14 (O = 0 included; also where S = 0); these conditions "
    "are on the stored steps and offsets (for the reference quantizer they mean a subnormal d or dmin), not on the "
    "size of the values: for Q4_K, Q5_K and Q6_K they include super-blocks of weights of ordinary size, and the "
    "dmin part also reaches super-blocks with no negative values, however large the other values are; where both "
    "S and O are at or above these edges (S alone for Q3_K and Q6_K) the bound is unchanged; "
    "the unit is not the stored super-block scale d, which the file could enlarge while "
    "keeping the other steps; elements that are not finite, or whose super-block's largest step or offset is not "
    "finite, keep the old rule; such an element stays at an infinite deviation in steps (max_dev_steps, "
    "n_zero_step_nonzero unchanged); a step-0 sub-block whose elements are all within the bound and whose expected "
    "step is not 0 is left out of step_ratio and block_rel_error (min, max, mean, histograms) and counted in "
    "results.rows[].stats.blocks.n_zero_step_explained, so a declared step_ratio_range or max_block_rel_error does "
    "not see it; what this lets through: in such a sub-block every element may sit anywhere within the bound of the "
    "stored offset, with no check of a scale or of the sub-block's relative error; of the bound, w*U is 0.078 to "
    "0.254 times the largest step of the super-block (against the 0.5 times the step already allowed in the "
    "sub-block with that step), and m is set by the offsets, not by the steps: 1/30 (Q2_K) or 1/126 (Q4_K, Q5_K) of "
    "the largest stored |offset| of the super-block, which can be many times the largest step; where the largest "
    "step of the super-block is 0 the bound is (n + 1)*SC*2^-25 (about Q2_K 1.79e-6, Q3_K 4.77e-6, Q4_K 3.00e-5, Q5_K "
    "6.01e-5, Q6_K 1.26e-4) plus m; the absolute additions for a subnormal d or dmin are at most, per element, Q2_K "
    "5.22e-7, Q3_K 7.46e-8, Q4_K 2.14e-6, Q5_K 2.37e-6 and Q6_K 4.92e-7, and reach only super-blocks whose largest "
    "step is under 9.16e-4 (Q2_K), 1.96e-3 (Q3_K), 3.85e-3 (Q4_K, Q5_K) or 7.82e-3 (Q6_K), or, for the dmin part, "
    "whose largest |offset| is under 9.16e-4 (Q2_K) or 3.85e-3 (Q4_K, Q5_K); "
    "the largest step is limited by the upper end of the declared "
    "step_ratio_range, not by the half-step check (which does not catch a step that is too large), so the bound "
    "grows in proportion to that upper end; a K-quant type without a declared step_ratio_range and relative error limit is "
    "uncovered and its verdict cannot be pass; K-quants are not re-quantized, so no byte comparison covers these "
    "blocks; the bound is a fit to the reference quantizer, not a proven limit; results.rows[].stats.k_zero_step "
    "counts the elements and blocks (subnormal_rounding: those explained only by the absolute additions), "
    "summary.k_zero_step totals them")


# --------------------------------------------------------------------------- accumulation

RATIO_EDGES = (0.0, 0.125, 0.25, 0.5, 0.67, 0.8, 0.9, 0.95, 1.05, 1.1, 1.25, 1.5, 2.0, 4.0, 8.0,
               math.inf)
RATIO_LABELS = tuple(f"[{RATIO_EDGES[i]:g},{RATIO_EDGES[i + 1]:g})"
                     for i in range(len(RATIO_EDGES) - 1))
REL_EDGES = (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0, math.inf)
REL_LABELS = tuple(f"[{REL_EDGES[i]:g},{REL_EDGES[i + 1]:g})" for i in range(len(REL_EDGES) - 1))


class _BlockAcc:
    """ブロック (スケールを共有する最小単位) ごとの統計。

    - step_ratio = |格納ステップ| ÷ |x だけから決めた期待ステップ| (FP8 は 格納スケール ÷ (amax / 形式の最大値))
    - clipped = 符号の範囲の端で切り詰められ、誤差が 0.5 ステップを超えた要素の数
    - rel_error = ‖x − x̂‖ / ‖x‖ (x = 0 で x̂ ≠ 0 は inf)
    - offset_dev = |格納オフセット − 期待オフセット| ÷ |期待ステップ| (最小値つきの型のみ)
    """

    def __init__(self, block_elems: int, unit: str):
        self.block_elems = block_elems
        self.unit = unit
        self.n_blocks = 0
        self.n_expected_zero = 0
        self.r_min = math.inf
        self.r_max = -math.inf
        self.r_min_at = None
        self.r_max_at = None
        self.r_hist = np.zeros(len(RATIO_LABELS), np.int64)
        self.c_max = 0
        self.c_hist: dict = {}
        self.rel_max = 0.0
        self.rel_max_at = None
        self.rel_hist = np.zeros(len(REL_LABELS), np.int64)
        self.rel_sum = 0.0
        self.n_rel = 0
        self.off_max = None
        self.n_excluded = 0

    def add(self, base_index: int, ratio, expected_zero, clipped, rel, offset_dev=None, excluded=None):
        """ratio / clipped / rel は先頭ブロックの通し番号 base_index からの 1 次元配列 (同じ長さ)。
        ratio は期待ステップ 0 のブロックで NaN (expected_zero が True)。excluded (任意): step_ratio と
        block_rel_error から外すブロック (K 系の、``K_ZERO_STEP_RULE`` で全要素を説明できた step 0 の小ブロック)。
        外したブロックは n_blocks・clipped・offset_dev には数え、n_zero_step_explained に数える。"""
        n = int(clipped.size)
        self.n_blocks += n
        ez = np.asarray(expected_zero, bool)
        self.n_expected_zero += int(ez.sum())
        ez_all = ez
        pos = None                                  # 外したブロックがあるとき: 残したブロックの元の位置
        if excluded is not None and np.any(excluded):
            keep = ~np.asarray(excluded, bool)
            self.n_excluded += int(n - keep.sum())
            pos = np.nonzero(keep)[0]
            ratio, ez, rel = ratio[keep], ez[keep], rel[keep]

        def at(i):
            return base_index + (int(pos[i]) if pos is not None else int(i))
        ok = ~ez & np.isfinite(ratio)
        if ok.any():
            r = ratio[ok]
            idx = np.nonzero(ok)[0]
            i0, i1 = int(np.argmin(r)), int(np.argmax(r))
            if r[i0] < self.r_min:
                self.r_min, self.r_min_at = float(r[i0]), at(idx[i0])
            if r[i1] > self.r_max:
                self.r_max, self.r_max_at = float(r[i1]), at(idx[i1])
            j = np.searchsorted(np.asarray(RATIO_EDGES), r, side="right") - 1
            self.r_hist += np.bincount(np.clip(j, 0, len(RATIO_LABELS) - 1),
                                       minlength=len(RATIO_LABELS))
        bad = ~ez & ~np.isfinite(ratio)               # 期待 > 0 で格納が inf / NaN
        if bad.any():
            self.r_max = math.inf
            self.r_max_at = at(np.nonzero(bad)[0][0])
        if n:
            cm = int(clipped.max())
            self.c_max = max(self.c_max, cm)
            vals, cnt = np.unique(clipped, return_counts=True)
            for v, c in zip(vals.tolist(), cnt.tolist()):
                self.c_hist[int(v)] = self.c_hist.get(int(v), 0) + int(c)
        if rel.size:
            ir = int(np.argmax(np.where(np.isnan(rel), np.inf, rel)))
            rv = float(rel[ir]) if not np.isnan(rel[ir]) else math.inf
            if rv > self.rel_max:
                self.rel_max, self.rel_max_at = rv, at(ir)
            fin = np.isfinite(rel)
            self.rel_sum += float(rel[fin].sum())
            self.n_rel += int(fin.sum())
            j = np.searchsorted(np.asarray(REL_EDGES), np.where(np.isnan(rel), np.inf, rel),
                                side="right") - 1
            self.rel_hist += np.bincount(np.clip(j, 0, len(REL_LABELS) - 1),
                                         minlength=len(REL_LABELS))
        if offset_dev is not None:
            od = offset_dev[~ez_all]
            if od.size:
                m = float(od.max()) if np.all(np.isfinite(od)) else math.inf
                self.off_max = m if self.off_max is None else max(self.off_max, m)

    def stats(self) -> dict:
        has = self.r_min_at is not None
        out = {
            "unit": self.unit, "block_elems": self.block_elems,
            "n_blocks": self.n_blocks, "n_expected_step_zero": self.n_expected_zero,
            "step_ratio": {"min": self.r_min if has else None,
                           "max": (self.r_max if (has or self.r_max == math.inf) else None),
                           "min_block": self.r_min_at, "max_block": self.r_max_at,
                           "hist": dict(zip(RATIO_LABELS, (int(c) for c in self.r_hist)))},
            "clipped_per_block": {"max": self.c_max,
                                  "n_blocks_with_clipped": int(sum(
                                      c for v, c in self.c_hist.items() if v > 0)),
                                  "hist": {str(k): v for k, v in sorted(self.c_hist.items())}},
            "block_rel_error": {"max": self.rel_max if self.n_blocks - self.n_excluded else None,
                                "max_block": self.rel_max_at,
                                "mean": self.rel_sum / self.n_rel if self.n_rel else None,
                                "hist": dict(zip(REL_LABELS, (int(c) for c in self.rel_hist)))},
            "offset_dev_steps_max": self.off_max,
        }
        if self.n_excluded:                     # K 系の説明できた step 0 の小ブロック (あるときだけ。K_ZERO_STEP_RULE)
            out["n_zero_step_explained"] = self.n_excluded
        return out


def _rel_per_block(err2, x2):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x2 > 0, np.sqrt(err2 / np.where(x2 > 0, x2, 1.0)),
                        np.where(err2 > 0, np.inf, 0.0))


class _Acc:
    def __init__(self):
        self.n = 0
        self.sum_sq_x = 0.0
        self.n_over_half = 0
        self.n_over_one = 0
        self.n_at_limit = 0
        self.n_beyond_round = 0
        self.n_unexplained = 0
        self.n_code_mismatch = 0
        self.n_code_mismatch_unexplained = 0
        self.n_zero_step_nonzero = 0
        self.n_nonfinite = 0
        self.max_dev = 0.0
        self.sum_dev = 0.0
        self.sum_sq_abs = 0.0
        self.hist = np.zeros(len(HIST_LABELS), dtype=np.int64)

    def add(self, dev, over_half, over_one, at_limit, beyond_round, code_mismatch, absdiff,
            zero_step_nonzero, nonfinite, x=None):
        self.n += int(dev.size)
        if x is not None:
            xf = np.where(np.isfinite(x), x, 0.0)
            self.sum_sq_x += float(np.einsum("i,i->", xf, xf))
        self.n_over_half += int(over_half.sum())
        self.n_over_one += int(over_one.sum())
        self.n_at_limit += int((over_half & at_limit).sum())
        self.n_beyond_round += int((over_half & beyond_round).sum())
        self.n_unexplained += int((over_half & ~at_limit & beyond_round).sum())
        self.n_code_mismatch += int(code_mismatch.sum())
        # 説明できない符号の不一致: 範囲の端での切り詰めでも、スケールの格納精度の丸めでも説明できないもの
        self.n_code_mismatch_unexplained += int((code_mismatch & beyond_round & ~at_limit).sum())
        self.n_zero_step_nonzero += int(zero_step_nonzero.sum())
        self.n_nonfinite += int(nonfinite.sum())
        fin = np.isfinite(dev)
        if fin.any():
            self.max_dev = max(self.max_dev, float(dev[fin].max()))
            self.sum_dev += float(dev[fin].sum(dtype=np.float64))
        if (~fin).any():
            self.max_dev = math.inf
        self.sum_sq_abs += float(np.einsum("i,i->", absdiff, absdiff))
        idx = np.searchsorted(np.asarray(HIST_EDGES), np.where(np.isnan(dev), np.inf, dev),
                              side="left")
        self.hist += np.bincount(idx, minlength=len(HIST_LABELS))[:len(HIST_LABELS)]

    def stats(self) -> dict:
        n = self.n
        return {
            "n_elements": n,
            "n_over_half": self.n_over_half,
            "frac_over_half": self.n_over_half / n if n else None,
            "n_over_one": self.n_over_one,
            "n_over_half_at_range_limit": self.n_at_limit,
            "n_over_half_beyond_scale_rounding": self.n_beyond_round,
            "n_over_half_unexplained": self.n_unexplained,
            "n_code_mismatch": self.n_code_mismatch,
            "n_code_mismatch_unexplained": self.n_code_mismatch_unexplained,
            "n_zero_step_nonzero": self.n_zero_step_nonzero,
            "n_nonfinite": self.n_nonfinite,
            "max_dev_steps": self.max_dev,
            "mean_dev_steps": self.sum_dev / n if n else None,
            "rms_abs_error": math.sqrt(self.sum_sq_abs / n) if n else None,
            "tensor_rel_error": (math.sqrt(self.sum_sq_abs / self.sum_sq_x) if self.sum_sq_x > 0
                                 else (0.0 if self.sum_sq_abs == 0 else math.inf)),
            "hist_dev_steps": dict(zip(HIST_LABELS, (int(c) for c in self.hist))),
        }


def _rows_per_chunk(shape) -> int:
    if len(shape) < 2:
        return max(1, shape[0] if shape else 1)
    row = int(np.prod(shape[1:]))
    return max(1, CHUNK_ELEMS // max(row, 1))


def _chunks(shape, align: int = 1):
    n0 = shape[0] if shape else 1
    r = _rows_per_chunk(shape)
    r = max(align, (r // align) * align)
    for a in range(0, n0, r):
        yield a, min(n0, a + r)


# --------------------------------------------------------------------------- full-precision side not finite

FULL_NONFINITE_RULE = ("a quantized tensor is compared only with a full-precision side whose values are all finite; a "
                       "NaN or inf there does not stand for a full-precision weight, so the tensor is not compared with "
                       "that side and counts as unsupported (results.rows[].full_side_nonfinite); for an unquantized "
                       "tensor the comparison is kept as a record (results.rows[].unquantized_compare), where "
                       "n_unequal_where_full_finite counts the differing positions at which the full-precision value "
                       "is finite (n_unequal counts all differing positions)")


def full_nonfinite(X) -> dict | None:
    """フル精度側の値 X の NaN と ±inf の数 ({"n_nan", "n_inf"})。どれも有限なら None。行のかたまりごとに数える (X と
    同じ大きさの一時配列を作らない)。"""
    v = np.asarray(X).reshape(-1)
    n_nan = n_inf = 0
    for a in range(0, v.size, CHUNK_ELEMS):
        b = v[a:a + CHUNK_ELEMS]
        fin = np.isfinite(b)
        if fin.all():
            continue
        nan = int(np.count_nonzero(np.isnan(b)))
        n_nan += nan
        n_inf += int(b.size - np.count_nonzero(fin)) - nan
    if not (n_nan or n_inf):
        return None
    return {"n_nan": n_nan, "n_inf": n_inf}


def full_nonfinite_reason(nf: dict, unquantized: bool = False) -> str:
    """フル精度側に有限でない値があって比べなかった行の理由の文。unquantized: 量子化されていないテンソル (バイトか値を
    比べたが、同じでも同一に数えない)。"""
    n = nf["n_nan"] + nf["n_inf"]
    what = ("this unquantized tensor is not counted as identical to it, even where the quantized side holds the same "
            "values" if unquantized else "this tensor is not compared with it")
    return (f"the full-precision side has {n} value(s) that are not finite ({nf['n_nan']} NaN, {nf['n_inf']} inf); "
            f"such values do not stand for a full-precision weight, so {what} "
            "(full_side_nonfinite); give a full-precision version whose values are all finite")


# 量子化側 (配布物) の有限でない値の決まり (params.quant_side_nonfinite。あるときだけ出す)
QUANT_NONFINITE_RULE = ("the values the quantized side stands for (dequantized values, scales, global scales, and "
                        "unquantized tensors) must all be finite; a tensor with a NaN or inf there, compared with a "
                        "full-precision side whose values are all finite, fails the rule quant_side_finite whatever the "
                        "declaration, its type is not covered, and it is never a pass (results.rows[].stats.n_nonfinite, "
                        "results.rows[].quant_side_nonfinite)")


# --------------------------------------------------------------------------- affine (block quantization)

def measure_affine(X, Y, step, off, lo, hi, codes_from_unrounded: bool, want_mats: bool,
                   qtype: str | None = None):
    """ブロック量子化の突合。X / Y / step / off は同形。返り値 (stats, D, N, Nind)。

    D = y − x、N = z − x (z = 格納スケールのまま最近接でかけ直した値)、Nind = z_ind − x
    (z_ind = x だけから決めた期待ステップ・オフセットで最近接 + 範囲への切り詰め)。
    qtype を渡すと小ブロック単位の統計 (stats["blocks"]) も出す。

    スケールの丸めで説明できる幅 (beyond_scale_rounding): 0.5·|step| + u·(|ideal|·|step| + |off|)。u は
    codes_from_unrounded (丸める前のスケールで符号を決める型: Q8_0 / Q4_0 / Q5_0 / Q4_1 / Q5_1) のとき F16 の 2^-11、
    ほか (K 系) は 0。ただし codes_from_unrounded の型で、格納された F16 のスケールが正規数でないブロック
    (|step| < 2^-14。非正規数と 0) は、F16 の丸めの誤差が相対でなく絶対 (2^-25 以下) になるので、幅を格納された
    符号 level から決める (``SUBNORMAL_SCALE_RULE``):
      非正規数: (0.5·|step| + (min(|level|, n) + 0.5)·2^-25)·(1 + 2^-20) + o
      0       : n·2^-25·(1 + 2^-20) + o            (d16 = 0 は丸める前の d ≤ 2^-25、よって |x − off| ≤ n·d)
    n は期待ステップの規則の n (Q8_0 127、Q4_0 8、Q5_0 16、Q4_1 15、Q5_1 31)、o は最小値つきの型で
    u·|off| + 2^-25 (格納された min の丸め)、ほかは 0。(1 + 2^-20) は float32 の演算の端数ぶんの余裕。
    誤差は x − d16·q = (x − d·q) + q·(d − d16) なので、|x / d16| ではなく格納された符号 |q| に掛ける
    (d16 が d より大きく丸められると |x / d16| が |q| より小さくなり、足りない)。
    紛れ込む余地の上限: 正規数のブロックの式の 0.5·|step| + u·|off| に対して、1 要素あたり絶対で Q8_0 3.8e-6 未満、
    Q5_1 1.0e-6 未満、Q5_0・Q4_1 5.0e-7 未満、Q4_0 2.6e-7 未満。該当するのは値がごく小さい (最小値つきの型では
    値の幅がごく小さい) ブロックだけ。これらの型は既定で再量子化してバイトを照合するので、その照合では余地は無い。
    正規数のスケールのブロックの幅は変えない (該当するブロックの無い入力の結果は変わらない)。該当するブロックが
    あるときだけ stats["subnormal_scale"] に、そのブロックの要素の数 (n_elements。うちスケール 0 の n_zero_scale)、
    新しい幅で説明できた 0.5 超と符号の不一致の数 (従来の幅では説明できなかったもの)、その中の |x − y| の最大を出す。

    K 系 (Q2_K〜Q6_K) で格納された step が 0 の小ブロックの要素 (復元値は offset の定数。従来は |x − y| > 0 なら
    すべて「説明できない」) は、``K_ZERO_STEP_RULE`` の幅 w·U + m 以内なら beyond_scale_rounding に数えない:
      U = 超ブロック (256 要素) の最大の格納 |step| ÷ SC (SC: Q2_K 15、Q3_K 32、Q4_K・Q5_K 63、Q6_K 128)
      w = (n + 1) / 2 (Q2_K 2、Q3_K 2.5、Q4_K 8、Q5_K 16、Q6_K 16.5。w·U は最大の step の 0.078〜0.254 倍)
      m = 0.5·(超ブロックの最大の格納 |offset|) ÷ SCMIN (最小値つきの型だけ。SCMIN: Q2_K 15、Q4_K・Q5_K 63。
          つまり最大の格納 |offset| の 1/30・1/126 で、step では縛られない)
      超ブロックの最大の step が 0 のときは (n + 1)·SC·2^-25 + m (絶対。m を除いて Q2_K 1.79e-6、Q3_K 4.77e-6、
          Q4_K 3.00e-5、Q5_K 6.01e-5、Q6_K 1.26e-4)。
      格納 d・dmin が F16 の非正規数の範囲にある超ブロックでは絶対の幅を足す (丸めの誤差が相対でなく絶対 2^-25 以下に
          なるため):
          S (超ブロックの最大の格納 |step|) が 0 < S < SC·2^-14 なら w·2^-25 (丸める前の d は d16 + 2^-25 まで。
              符号 0 は丸める前の d の半分未満を表すので、本当の単位は U + 2^-25 までありうる)
          最小値つきの型で O (最大の格納 |offset|) < SCMIN·2^-14 (O = 0 を含む) なら (SCMIN + 0.5)·2^-25 (S = 0 の
              超ブロックにも。復元値 = 格納 dmin × 符号 なので dmin の誤差が符号倍 (最大 SCMIN 倍) で乗り、m の
              半単位も 2^-26 まで動く)
          S と O は格納された step・offset から決まり、d・dmin の書き換えでは動かない。参照量子化器の出力では、この
          条件は格納 d (dmin) が非正規数であることにあたる。値の大きさの条件ではない: Q4_K・Q5_K・Q6_K ではふつうの
          大きさの重みの超ブロックも入り、dmin のぶんは負の値の無い超ブロックにも (ほかの値の大きさに関係なく) 当たる。
          S も O も境以上 (Q3_K・Q6_K は S だけ) なら幅は変えない。O が境未満なら、S が境以上でも dmin のぶんを足す。
    参照量子化器は小ブロックの scale を U の単位で符号に丸めるので、符号 0 はその小ブロックの scale が U/2 未満、
    値の広がりがおよそ n·U/2 以下だったことを表す。幅は参照量子化器の当てはめに合わせた値で、厳密な上限ではない。
    単位に超ブロックの格納 d を使わないのは、d を大きく・符号を小さく書き換えても他の小ブロックの step を保てる
    (単位だけを動かせる) ため。最大の step を縛るのは宣言した step_ratio_range の上限で、半ステップの検査ではない
    (格納された符号が最近接かを見るだけで、大きすぎる step は見つけない)。幅はその上限に比例する。K 系はこの宣言と
    相対誤差の上限が無いと被覆の外で、判定は pass にならない。
    有限でない要素と、超ブロックの最大の step か offset が有限でない要素は従来のまま。max_dev_steps・
    n_zero_step_nonzero・ヒストグラムは変えない (inf のまま)。全要素が幅に収まり期待ステップが 0 でない小ブロックは、
    ブロックの統計の step_ratio と block_rel_error から外し、blocks.n_zero_step_explained に数える (宣言した
    step_ratio_range・max_block_rel_error はそのブロックを見ない。代わりにこの幅が受け持つ)。
    紛れ込む余地: そのような小ブロックでは、各要素が格納された offset から幅の内側のどこにあっても通り、scale と
    相対誤差は問われない。幅のうち w·U は同じ超ブロックの最大の step の小ブロックで今すでに認めている半ステップの
    16〜51%。m (最小値つきの型) は offset の大きさで決まり、最大の step の何倍にもなりうる。最大の step が 0 の超
    ブロックでは絶対の幅 + m。非正規数の d・dmin のぶんに足す絶対の幅は、1 要素あたり最大で (切り上げ) Q2_K 5.22e-7
    (d 5.97e-8 + dmin 4.62e-7)、Q3_K 7.46e-8、Q4_K 2.14e-6 (2.39e-7 + 1.90e-6)、Q5_K 2.37e-6 (4.77e-7 + 1.90e-6)、
    Q6_K 4.92e-7。当たるのは最大の step が Q2_K 9.16e-4、Q3_K 1.96e-3、Q4_K・Q5_K 3.85e-3、Q6_K 7.82e-3 未満 (dmin の
    ぶんは最大の |offset| が Q2_K 9.16e-4、Q4_K・Q5_K 3.85e-3 未満) の超ブロックだけ。d のぶんは境 (U = 2^-14) で
    w·U の 2^-11 (+0.05%) で、U が小さいほど割合は大きい。U = 2^-24 で w·U + w·2^-25 = 1.5·w·U になり、これは最大の
    符号が SC の参照量子化器のファイルでの最大。最大の符号が小さいファイルでは U が 2^-24 ÷ SC まで下がり、
    (1 + SC/2) 倍 (Q2_K 8.5、Q3_K 17、Q4_K・Q5_K 32.5、Q6_K 65) までになる。最大の step が 0 の超ブロックでは、dmin の
    ぶんは従来の絶対の幅 (n + 1)·SC·2^-25 (m を除く) の約 26% (Q2_K)・6.3% (Q4_K)・3.1% (Q5_K)。どの場合も絶対値は
    上の値を超えない。
    K 系は再量子化しないので、バイトの照合でも縛られない。該当する要素 (step 0 の小ブロックで |x − y| > 0) か
    外した小ブロックがあるときだけ stats["k_zero_step"] を出す。絶対の幅を足して初めて説明できた要素があるときだけ、
    その中に stats["k_zero_step"]["subnormal_rounding"] (数 n_explained と、その |x − y| の最大 max_abs_error_explained。
    最大の step が 0 の超ブロックの分を含む) を置く。"""
    acc = _Acc()
    shape = X.shape
    D = N = NI = None
    if want_mats:
        D = np.empty(shape, np.float64)
        N = np.empty(shape, np.float64)
        NI = np.empty(shape, np.float64)
    u = UNIT_ROUNDOFF["F16"] if codes_from_unrounded else 0.0
    X2 = X.reshape(shape[0], -1) if X.ndim > 1 else X.reshape(1, -1)
    Y2 = Y.reshape(X2.shape)
    S2 = step.reshape(X2.shape)
    O2 = off.reshape(X2.shape)
    sub = ige.SUBBLOCK.get(qtype) if qtype else None
    if sub and X2.shape[1] % sub:
        sub = None
    bacc = _BlockAcc(sub, "subblock") if sub else None
    has_off = bool(qtype) and ige.EXPECTED_STEP_RULE.get(qtype, ("",))[0] != "amax"
    # 正規数でない F16 のスケールのブロックの幅 (丸める前のスケールで符号を決める型だけ。docstring 参照)
    sub_n = ige.EXPECTED_STEP_RULE[qtype][1] if (codes_from_unrounded and qtype in ige.EXPECTED_STEP_RULE) else None
    sub_rec = {"n_elements": 0, "n_zero_scale": 0, "n_over_half_explained": 0, "n_code_mismatch_explained": 0,
               "max_abs_error_explained": None}
    # K 系の格納 step 0 の小ブロックの幅 (docstring 参照。超ブロックが行をまたがない形のときだけ)
    kz_on = (qtype in K_ZERO_STEP_UNITS and not codes_from_unrounded
             and X2.shape[1] % K_SUPERBLOCK == 0)
    kz_rec = {"n_elements": 0, "n_nonzero_error": 0, "n_explained": 0, "max_error_over_max_step": None,
              "zero_superblock": {"n_elements": 0, "n_nonzero_error": 0, "n_explained": 0,
                                  "max_abs_error_explained": None},
              "n_subblocks_explained": 0}
    if want_mats:
        D2, N2, NI2 = D.reshape(X2.shape), N.reshape(X2.shape), NI.reshape(X2.shape)
    nblk_done = 0
    for a, b in _chunks(X2.shape):
        x = X2[a:b].astype(np.float64).ravel()
        y = Y2[a:b].astype(np.float64).ravel()
        st = S2[a:b].astype(np.float64).ravel()
        of = O2[a:b].astype(np.float64).ravel()
        d = x - y
        ad = np.abs(d)
        ast = np.abs(st)
        zero = ast == 0
        safe = np.where(zero, 1.0, st)
        with np.errstate(invalid="ignore", divide="ignore"):
            dev = np.where(zero, np.where(ad == 0, 0.0, np.inf), ad / np.where(zero, 1.0, ast))
        over_half = np.where(zero, ad > 0, 2.0 * ad > ast)
        over_one = np.where(zero, ad > 0, ad > ast)
        level = np.rint((y - of) / safe)
        ideal = (x - of) / safe
        nearest = np.clip(np.rint(ideal), lo, hi)
        code_mismatch = ~zero & (nearest != level)
        at_limit = ~zero & (((level == lo) & (ideal < lo)) | ((level == hi) & (ideal > hi)))
        tol = 0.5 * ast + u * (np.abs(ideal) * ast + np.abs(of))
        beyond = np.where(zero, ad > 0, ad > tol)
        nonfinite = ~np.isfinite(x) | ~np.isfinite(y)
        if sub_n is not None:
            small = (ast < F16_MIN_NORMAL) & ~nonfinite
            if small.any():
                beyond = _subnormal_scale_beyond(small, zero, ast, level, of, ad, sub_n, has_off, beyond,
                                                 over_half, at_limit, code_mismatch, sub_rec)
        kz_ok = None
        if kz_on and zero.any():
            beyond, kz_ok = _k_zero_step_beyond(zero, nonfinite, ast, of, ad, qtype, beyond, kz_rec)
        acc.add(dev, over_half, over_one, at_limit, beyond, code_mismatch, d,
                zero & (ad > 0), nonfinite, x)
        zi = None
        if sub:
            xb = x.reshape(-1, sub)
            es, eo = ige.expected_affine(qtype, xb)
            ez = es == 0
            sb = np.abs(st.reshape(-1, sub)[:, 0])
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(ez, np.nan, sb / np.where(ez, 1.0, np.abs(es)))
            clipped = (over_half & at_limit).reshape(-1, sub).sum(axis=1)
            rel = _rel_per_block((d * d).reshape(-1, sub).sum(axis=1), (xb * xb).sum(axis=1))
            od = None
            if has_off:
                with np.errstate(divide="ignore", invalid="ignore"):
                    od = np.abs(of.reshape(-1, sub)[:, 0] - eo) / np.where(ez, 1.0, np.abs(es))
            excl = None
            if kz_ok is not None:               # 全要素を幅で説明できた step 0 の小ブロック (期待ステップ 0 は除く)
                excl = kz_ok.reshape(-1, sub).all(axis=1) & ~ez
                kz_rec["n_subblocks_explained"] += int(excl.sum())
            bacc.add(nblk_done, ratio, ez, clipped, rel, od, excl)
            nblk_done += xb.shape[0]
            if want_mats:
                es_safe = np.where(ez, 1.0, es)
                lv = np.where(ez[:, None], 0.0,
                              np.clip(np.rint((xb - eo[:, None]) / es_safe[:, None]), lo, hi))
                zi = (eo[:, None] + es[:, None] * lv).ravel()
        if want_mats:
            z = np.where(zero, y, of + safe * nearest)
            D2[a:b] = d.reshape(b - a, -1) * -1.0          # y − x
            N2[a:b] = (z - x).reshape(b - a, -1)
            NI2[a:b] = ((zi if zi is not None else z) - x).reshape(b - a, -1)
    stats = acc.stats()
    if bacc is not None:
        stats["blocks"] = bacc.stats()
    if sub_rec["n_elements"]:                   # 正規数でない F16 のスケールのブロックがあったときだけ
        stats["subnormal_scale"] = sub_rec
    if kz_rec["n_nonzero_error"] or kz_rec["zero_superblock"]["n_nonzero_error"] or kz_rec["n_subblocks_explained"]:
        stats["k_zero_step"] = kz_rec           # K 系の step 0 の小ブロックに値の違いがあったときだけ
    return stats, D, N, NI


def _k_zero_step_beyond(zero, nonfinite, ast, of, ad, qtype, beyond, rec):
    """K 系の格納 step 0 の要素 (zero) だけ、beyond_scale_rounding を ``K_ZERO_STEP_RULE`` の幅で決め直す。
    返り値 (新しい beyond, 幅に収まった要素の真偽 (有限な要素だけ))。rec に数を足す。配列は超ブロック (256 要素) の
    倍数の長さで、超ブロックの境から始まる (行の長さが 256 の倍数のかたまり)。"""
    units = K_ZERO_STEP_UNITS[qtype]
    sc = float(K_SCALE_CODE_MAX[qtype])
    scm = K_MIN_CODE_MAX.get(qtype)
    nsb = ast.size // K_SUPERBLOCK
    smax = ast.reshape(nsb, K_SUPERBLOCK).max(axis=1)          # NaN はそのまま伝わる
    zsb = smax == 0
    # 格納 d・dmin が非正規数の範囲の超ブロックで足す絶対の幅 (K_SUBNORMAL_ROUNDING。比べ方は NaN で偽、つまり足さない)
    with np.errstate(invalid="ignore"):
        add = np.where((smax < sc * F16_MIN_NORMAL) & ~zsb, units * K_SUBNORMAL_ROUNDING, 0.0)
    if scm:
        omax = np.abs(of).reshape(nsb, K_SUPERBLOCK).max(axis=1)
        mterm = 0.5 * omax / scm
        with np.errstate(invalid="ignore"):
            add = add + np.where(omax < scm * F16_MIN_NORMAL, (scm + 0.5) * K_SUBNORMAL_ROUNDING, 0.0)
    else:
        mterm = np.zeros(nsb)
    with np.errstate(invalid="ignore", over="ignore"):
        thr0 = np.where(zsb, 2.0 * units * sc * K_ZERO_SUPERBLOCK_UNIT, units * smax / sc) + mterm
    thr0 = np.where(np.isfinite(smax) & np.isfinite(thr0), thr0, np.nan)  # 有限でなければ従来のまま
    thr = thr0 + add                            # NaN は NaN のまま (従来のまま)
    thr_e = np.repeat(thr, K_SUPERBLOCK)
    zsb_e = np.repeat(zsb, K_SUPERBLOCK)
    tgt = zero & ~nonfinite
    ok = tgt & np.isfinite(thr_e)
    with np.errstate(invalid="ignore"):
        within = ok & (ad <= thr_e)
        new = np.where(ok, ad > thr_e, beyond)
        small = within & (ad > np.repeat(thr0, K_SUPERBLOCK))   # 足した絶対の幅で初めて説明できたもの
    if small.any():
        sv = rec.setdefault("subnormal_rounding", {"n_explained": 0, "max_abs_error_explained": None})
        sv["n_explained"] += int(small.sum())
        m = float(ad[small].max())
        sv["max_abs_error_explained"] = m if sv["max_abs_error_explained"] is None else max(
            sv["max_abs_error_explained"], m)
    nz = tgt & (ad > 0)
    ex = within & (ad > 0)
    for part, sel in ((rec, ~zsb_e), (rec["zero_superblock"], zsb_e)):
        part["n_elements"] += int((tgt & sel).sum())
        part["n_nonzero_error"] += int((nz & sel).sum())
        part["n_explained"] += int((ex & sel).sum())
    e1 = ex & ~zsb_e
    if e1.any():
        m = float((ad[e1] / np.repeat(smax, K_SUPERBLOCK)[e1]).max())
        prev = rec["max_error_over_max_step"]
        rec["max_error_over_max_step"] = m if prev is None else max(prev, m)
    e0 = ex & zsb_e
    if e0.any():
        m = float(ad[e0].max())
        z = rec["zero_superblock"]
        z["max_abs_error_explained"] = m if z["max_abs_error_explained"] is None else max(
            z["max_abs_error_explained"], m)
    return new, within


def _subnormal_scale_beyond(small, zero, ast, level, of, ad, n, has_off, beyond, over_half, at_limit,
                            code_mismatch, rec):
    """F16 のスケールが正規数でないブロック (small。非正規数と 0) の要素だけ、beyond_scale_rounding を
    ``SUBNORMAL_SCALE_RULE`` の幅で決め直した配列を返す (ほかの要素は beyond のまま)。rec に数を足す。"""
    d = F16_SUBNORMAL_ROUNDING
    o = UNIT_ROUNDOFF["F16"] * np.abs(of) + d if has_off else 0.0
    lev = np.minimum(np.abs(np.where(zero, 0.0, level)), float(n))
    with np.errstate(invalid="ignore"):
        tol = np.where(zero, n * d * (1.0 + SUBNORMAL_SCALE_SLACK),
                       (0.5 * ast + (lev + 0.5) * d) * (1.0 + SUBNORMAL_SCALE_SLACK)) + o
        new = np.where(small, ad > tol, beyond)
    moved = small & beyond & ~new & ~at_limit       # 従来の幅では説明できず、新しい幅で説明できたもの
    oh, cm = moved & over_half, moved & code_mismatch
    rec["n_elements"] += int(small.sum())
    rec["n_zero_scale"] += int((small & zero).sum())
    rec["n_over_half_explained"] += int(oh.sum())
    rec["n_code_mismatch_explained"] += int(cm.sum())
    ex = oh | cm
    if ex.any():
        m = float(ad[ex].max())
        prev = rec["max_abs_error_explained"]
        rec["max_abs_error_explained"] = m if prev is None else max(prev, m)
    return new


# --------------------------------------------------------------------------- float grid (FP8 / F16)

def _block_layout(kind: str, block, shape2) -> tuple:
    """スケールのブロック配置 → (br, bc, グリッドの形)。"""
    m, n = shape2
    if kind == "block":
        br, bc = block
    elif kind == "channel":
        br, bc = 1, n
    else:                                       # tensor
        br, bc = m, n
    return br, bc, (-(-m // br), -(-n // bc))


def _block_sum_rows(M, br, bc, n_cols_grid):
    """[行, 列] の行のかたまり (br の倍数行から始まるか、全体が 1 つのブロック行に収まる)
    → ブロックごとの和 [ブロック行の数, 列のブロック数]。"""
    r, c = M.shape
    pc = n_cols_grid * bc
    if pc != c:
        P = np.zeros((r, pc), np.float64)
        P[:, :c] = M
    else:
        P = M
    if r <= br:                                 # 1 つのブロック行の中
        return P.reshape(r, n_cols_grid, bc).sum(axis=(0, 2))[None, :]
    pr = -(-r // br) * br
    if pr != r:
        Q = np.zeros((pr, pc), np.float64)
        Q[:r] = P
        P = Q
    return P.reshape(pr // br, br, n_cols_grid, bc).sum(axis=(1, 3))


def measure_grid(X, codes, scale, fmt: io.FloatFormat, scale_u: float, want_mats: bool,
                 blocks: dict | None = None, exp_scale=None, alt_scale_u: float | None = None):
    """浮動小数格子の量子化 (FP8 / F16) の突合。codes: 格納された符号 (整数、X と同じ要素数)、
    scale: 広げたスケール (float64、X と同形) か None (= 1)。返り値 (stats, D, N, Nind)。

    alt_scale_u: 渡したときだけ、幅の u をこの値にしたときの beyond_scale_rounding・説明できない数 (0.5 超・符号の
    不一致) も同じ走査で数え、stats["_alt_u"] に入れて返す (呼び出し側が取り除く。stats のほかの欄は scale_u のまま)。

    blocks: スケールのブロック配置 {"kind", "block"} (ブロック単位の統計を出すとき)。
    exp_scale: x だけから決めた期待スケールのグリッド (blocks と同じ配置。Nind 用)。None なら Nind = N。
    ブロック単位の統計のうち切り詰め個数と相対誤差の和は stats["_block_sums"] に入れて返す
    (呼び出し側がスケールの比と合わせて _BlockAcc に渡す)。"""
    acc = _Acc()
    fmax = iox.float_format_max(fmt)
    table = io.float_table(fmt)
    up_t, dn_t = iox.code_step_tables(fmt)
    shape = X.shape
    D = N = NI = None
    if want_mats:
        D = np.empty(shape, np.float64)
        N = np.empty(shape, np.float64)
        NI = np.empty(shape, np.float64)
    X2 = X.reshape(shape[0], -1) if X.ndim > 1 else X.reshape(1, -1)
    C2 = np.asarray(codes).reshape(X2.shape)
    S2 = scale.reshape(X2.shape) if scale is not None else None
    if want_mats:
        D2, N2, NI2 = D.reshape(X2.shape), N.reshape(X2.shape), NI.reshape(X2.shape)
    bl = None
    if blocks is not None:
        br, bc, grid = _block_layout(blocks["kind"], blocks.get("block"), X2.shape)
        bl = {"br": br, "bc": bc, "grid": grid, "err2": np.zeros(grid), "x2": np.zeros(grid),
              "clipped": np.zeros(grid)}
    align = bl["br"] if bl and bl["br"] < X2.shape[0] else 1
    alt = None
    if alt_scale_u is not None:
        alt = {"u": alt_scale_u, "n_over_half_beyond_scale_rounding": 0, "n_over_half_unexplained": 0,
               "n_code_mismatch_unexplained": 0}
    for a, b in _chunks(X2.shape, align):
        x = X2[a:b].astype(np.float64).ravel()
        c = C2[a:b].astype(np.int64).ravel()
        q = table[c]
        s = S2[a:b].ravel() if S2 is not None else np.ones_like(x)
        zero = s == 0
        safe = np.where(zero, 1.0, s)
        t = x / safe
        nonfinite = ~np.isfinite(q) | ~np.isfinite(x) | ~np.isfinite(s)
        qf = np.where(np.isfinite(q), q, 0.0)
        tf = np.where(np.isfinite(t), t, 0.0)
        step = np.where(tf >= qf, up_t[c], dn_t[c])
        step = np.where(np.isfinite(step), step, 1.0)
        adt = np.abs(tf - qf)
        dev = np.where(nonfinite, np.inf, adt / step)
        over_half = (2.0 * adt > step) | nonfinite
        over_one = (adt > step) | nonfinite
        nv, _ = iox.round_to_format(tf, fmt)
        code_mismatch = nv != qf
        at_limit = (np.abs(qf) == fmax) & (np.abs(tf) > fmax)
        beyond = (adt > 0.5 * step + scale_u * np.abs(tf)) | nonfinite
        if alt is not None:
            b_alt = (adt > 0.5 * step + alt_scale_u * np.abs(tf)) | nonfinite
            alt["n_over_half_beyond_scale_rounding"] += int((over_half & b_alt).sum())
            alt["n_over_half_unexplained"] += int((over_half & ~at_limit & b_alt).sum())
            alt["n_code_mismatch_unexplained"] += int((code_mismatch & b_alt & ~at_limit).sum())
        y = qf * s
        d = y - x
        zsn = zero & (x != 0)
        acc.add(dev, over_half, over_one, at_limit, beyond, code_mismatch,
                np.where(nonfinite, 0.0, d), zsn, nonfinite, x)
        if bl is not None:
            rows = b - a
            dd = np.where(nonfinite, np.inf, d).reshape(rows, -1)
            g0 = a // bl["br"]
            for key, M in (("err2", dd * dd), ("x2", (x * x).reshape(rows, -1)),
                           ("clipped", (over_half & at_limit).reshape(rows, -1).astype(np.float64))):
                S = _block_sum_rows(M, bl["br"], bl["bc"], bl["grid"][1])
                bl[key][g0:g0 + S.shape[0]] += S
        if want_mats:
            z = nv * s
            D2[a:b] = np.where(nonfinite, 0.0, d).reshape(b - a, -1)
            N2[a:b] = (z - x).reshape(b - a, -1)
            if exp_scale is not None and bl is not None:
                eg = np.asarray(exp_scale, np.float64).reshape(bl["grid"])
                es = eg[(np.arange(a, b) // bl["br"])[:, None],
                        (np.arange(X2.shape[1]) // bl["bc"])[None, :]].ravel()
                ez = es == 0
                ti = np.where(ez, 0.0, x / np.where(ez, 1.0, es))
                vi, _ = iox.round_to_format(ti, fmt)
                NI2[a:b] = (np.where(ez, 0.0, vi * es) - x).reshape(b - a, -1)
            else:
                NI2[a:b] = N2[a:b]
    stats = acc.stats()
    if bl is not None:
        stats["_block_sums"] = {"err2": bl["err2"], "x2": bl["x2"], "clipped": bl["clipped"]}
    if alt is not None:
        stats["_alt_u"] = alt
    return stats, D, N, NI


# --------------------------------------------------------------------------- block scale helpers

def _block_amax(X: np.ndarray, kind: str, block=None) -> np.ndarray:
    A = np.abs(X.astype(np.float32))
    if kind == "tensor":
        return np.array([[A.max()]], dtype=np.float32)
    if kind == "channel":
        return A.max(axis=1, keepdims=True)
    br, bc = block
    m, n = A.shape
    pm, pn = -(-m // br) * br, -(-n // bc) * bc
    P = np.zeros((pm, pn), np.float32)
    P[:m, :n] = A
    return P.reshape(pm // br, br, pn // bc, bc).max(axis=(1, 3))


def _cast_scale_bits(s32: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "F32":
        return np.ascontiguousarray(s32, dtype=np.float32).view(np.uint32).astype(np.uint64)
    if dtype == "BF16":
        from ...core.direction import round_to_bf16
        return (round_to_bf16(s32).view(np.uint32) >> 16).astype(np.uint64)
    if dtype == "F16":
        return np.ascontiguousarray(s32, dtype=np.float16).view(np.uint16).astype(np.uint64)
    raise ValueError(dtype)


def _raw_scale_bits(index, name) -> np.ndarray:
    info = index[name]
    raw = io.load_raw(info)
    view = {"F32": "<u4", "BF16": "<u2", "F16": "<u2"}[info.dtype]
    return raw.view(view).astype(np.uint64).reshape(info.shape)
