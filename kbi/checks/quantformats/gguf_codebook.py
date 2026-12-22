"""GGUF の IQ 系 (種別 "codebook"): IQ4_NL / IQ4_XS / IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS / IQ2_XXS / IQ1_S / IQ1_M。

- 形式: 重みを 1・4・8 要素の組ごとに、等間隔でない固定の格子 (IQ4_NL・IQ4_XS は 16 値の表、IQ3・IQ2・IQ1 は 4 要素
  か 8 要素の組の格子に符号ビットや補正の値を合わせたもの) の項目に置き換え、ブロックごとの尺度 (F16 の d と小ブロックの
  数ビットの尺度) を掛けて復元する。ふつうは重要度の行列 (imatrix) をつけて量子化され、量子化の誤差の大きさは主に
  1 要素あたりのビット数 (bpw) で決まる。
- 種別の判定: 量子化側が GGUF で、型が ``IQ_TYPES`` にあり、入っている gguf パッケージがその型の復元を持つこと
  (``iq_supported``)。持たない古い版では判定せず、従来どおり「未対応」の行になる (理由も従来と同じ)。
- 名前の対応づけ: GGUF の affine の種別 (``gguf.GGUFAffine.pair``) がそのまま行う (llama 系と構造ごとの規則の q / k の
  並べ替えは、復元値を使って ``io_gguf_ext.choose_transform`` が選ぶ)。
- 復元: ``gguf.quants.dequantize`` を行のかたまりごとに呼ぶ (一時配列の大きさを抑える。値はテンソル全体を一度に
  復元したときと同じ。復元は要素ごと・ブロックごとの式で、かたまりの切り方によらない)。
- 測るもの: 復元値 y とフル精度値 x の差 D = y − x の、テンソル全体の相対誤差 ‖D‖ / ‖x‖ (ほかの種別と同じ定義)、
  格納のブロック (``GGML_QUANT_SIZES`` のブロック。IQ4_NL は 32 要素、ほかは 256 要素) ごとの相対誤差 (記録だけ)、
  スペクトル比 (``SPECTRAL_RULE``: σ1(D) と、D の要素の符号を決まった擬似乱数で入れ替えた行列の σ1 の比)。
- 測らないもの: 量子化ステップ単位の偏差・期待ステップとの比・切り詰め (格子が等間隔でないのでステップが定義
  できない)、再量子化のバイト照合 (gguf パッケージに量子化器が無く、imatrix はファイルに無い)。行の
  ``stats.not_applicable`` に理由を書き、``requant.attempted`` は false で理由つき。
- 合否の基準は持たない (EXL3 と同じ作法): 宣言の上限 (``max_tensor_rel_error``・``spectral_ratio_max``) は当てて、
  超えれば fail にするが、この種別の型は被覆に数えない (verdict は not_judged まで。``uncovered_types``)。ステップと
  ブロックの規則はこの種別の行に当たらない (照合 0 件なら「評価できない」の fail と理由)。
- 裏づけ: 9 つの型の復元は、llama.cpp (ggml) の C の復元 (``dequantize_row_iq*``) と、ggml の量子化器で作ったブロック・
  乱数のバイトのブロック・実際の配布物のブロックで、ビット単位で一致することを開発時に確かめた (gguf 0.19.0、
  llama-cpp-python 0.3.37 の ggml)。テストは ggml の量子化器で作った小さな固定データ (tests/data/iq_blocks.npz。乱数の
  合成の重み) と、そのときの C の復元値で持つ。
"""
from __future__ import annotations

import math

import numpy as np

from ...core import io_gguf as ig
from ...core import io_gguf_ext as ige
from .base import MeasureContext, QuantFormat
from .measure import CHUNK_ELEMS, REL_EDGES, REL_LABELS
from .spectral import SPECTRAL_MAX_ELEMS, _piece_list, top_sigmas

# 対象の型 (ggml の型の名前)。どれも開発時に llama.cpp の C の復元とビット単位で一致を確かめた型
IQ_TYPES = ("IQ1_M", "IQ1_S", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "IQ3_XXS", "IQ4_NL", "IQ4_XS")
FORMAT_NAME = "gguf_iq_codebook"
# 擬似乱数の符号の種 (splitmix64 の入力に足す値。レポートに記録する)
SIGN_SEED = 0
_SIGN_CHUNK = 1 << 22                           # 符号を作るかたまりの要素数

NOT_APPLICABLE = {
    "dev_steps": "the IQ types replace each group of 1, 4 or 8 weights by an entry of a fixed non-uniform grid "
                 "(a 16-value table, or a grid of 4- or 8-element vectors with sign bits) times a block scale, so a "
                 "uniform quantization step per element is not defined",
    "requant": "the gguf package has no quantizer for these types, and they are usually quantized with an importance "
               "matrix that the file does not hold, so a re-quantization cannot be compared byte by byte",
    "blocks": "no uniform step per block, so the step ratio and clipped counts are not defined; the relative error "
              "per storage block is recorded (stats.storage_block_rel_error), and the rules step_ratio_range, "
              "max_clipped_per_block and max_block_rel_error are not applied to these rows",
}
NO_PASS_CRITERION = ("the GGUF IQ (codebook) types are reported as numbers only: this version has no pass criterion "
                     "for them, so they are not covered by any declared rule and the verdict is at most not_judged; "
                     "declared limits (max_tensor_rel_error, spectral_ratio_max) are still applied to these tensors "
                     "and fail when exceeded; rules on deviations in steps, step ratios, clipped counts, block "
                     "errors and re-quantization do not apply to them")
SPECTRAL_RULE = ("ratio = sigma1(D) / sigma1(D o S), D = y - x, S = a fixed pseudo-random +1 / -1 matrix (the sign of "
                 "element i, its row-major index in the tensor, is from the top bit of splitmix64(i + seed)); "
                 "flipping the signs at random keeps the size of every error element and removes any low-rank "
                 "structure, so the ratio is about 1 for errors like independent noise (even when their size varies "
                 "by row, column or block) and grows when a low-rank component stands out. The quantization error "
                 "itself can have such a component without any change to the weights: where the weights have a "
                 "strong low-rank component, the ratio of an unchanged tensor is above 1, the more so the fewer the "
                 "bits per weight (params.codebook.spectral.baseline); compare it between tensors of the same type "
                 "and the same kind of layer. ratio_noise_bound = sigma1(D) / (rms(D) * (sqrt(m) + sqrt(n))) as for EXL3 (record only)")
# 改変の無いテンソルでも比が 1 を超えること (開発時の実測。README と同じ数)
BASELINE_NOTE = ("measured during development without any change to the weights: synthetic 1024 x 2048 weights with a "
                 "rank-1 component whose sigma1 is 30 times that of the rest, quantized by the ggml quantizer (two "
                 "random seeds): IQ4_XS 1.01-1.02, IQ4_NL 1.00-1.03, IQ3_S 1.30-1.59, IQ3_XXS 1.31-1.55, IQ2_S "
                 "1.23-1.54, IQ2_XS 1.73-2.02, IQ2_XXS 2.07-2.48, IQ1_M 2.35-2.96, IQ1_S 2.64-3.17 (0.99-1.01 for all "
                 "types without that component); released files, a few tensors of each type: IQ4_XS 1.00-1.13, IQ3_S 1.18-1.87; "
                 "other layers can be higher")
SPECTRAL_METRIC = ("sigma1(D) / sigma1(D with pseudo-random sign flips) (params.codebook.spectral.rule); not the ratio "
                   "to a re-quantization used for the affine GGUF types; one declared spectral_ratio_max applies to "
                   "both ratios")
# 比べなかった IQ のテンソルの数え方 (results.codebook.compared)
COMPARED_RULE = ("GGUF IQ tensors on the quantized side that were not compared: rows of an IQ type that are unsupported "
                 "(including an installed gguf without the dequantization of the type) or have a shape mismatch, and "
                 "quantized-side IQ tensors not matched to a full-precision tensor; with allow_unsupported / "
                 "allow_unmatched = true they are not judged and their type stays uncovered. Full-precision tensors "
                 "left unmatched are not counted here (their quantized type is not known), nor are tensors skipped "
                 "for their size or for memory (results.skipped_too_large, results.skipped_memory)")


def iq_supported(qtype: str) -> bool:
    """入っている gguf パッケージがこの IQ の型の復元を持つか (型の名前と復元の部品があること)。"""
    if not ig.HAVE_GGUF or qtype not in IQ_TYPES:
        return False
    if qtype not in getattr(ig.QT, "__members__", {}):
        return False
    cls = getattr(ig.gq, qtype, None)
    return cls is not None and callable(getattr(cls, "dequantize_blocks", None))


def bits_per_weight(qtype: str) -> float | None:
    """格納の 1 要素あたりのビット数 (ブロックのバイト数 × 8 ÷ ブロックの要素数)。"""
    bs_ts = _sizes(qtype)
    return None if bs_ts is None else bs_ts[1] * 8.0 / bs_ts[0]


def _sizes(qtype: str):
    try:
        from gguf.constants import GGML_QUANT_SIZES
        return tuple(int(v) for v in GGML_QUANT_SIZES[ig.QT[qtype]])
    except (ImportError, KeyError, AttributeError):
        return None


def dequantize_chunked(g, name: str) -> np.ndarray:
    """``g.dequantize(name)`` と同じ値を、行 (いちばん内側の次元) のかたまりごとに復元して作る (float32、g[name] の形)。
    gguf が復元できない型は ``io_gguf.UnsupportedQuantType``。"""
    t = g[name]
    sz = _sizes(t.qtype)
    if sz is None:
        raise ig.UnsupportedQuantType(f"{name}: {t.qtype} (block size not known to the gguf package)")
    bs, ts = sz
    shape = tuple(int(d) for d in t.shape)
    n_row = shape[-1] if shape else 1
    if n_row % bs:
        raise ig.UnsupportedQuantType(f"{name}: {t.qtype} (row of {n_row} elements is not a whole number of blocks)")
    raw = np.ascontiguousarray(g.raw(name)).view(np.uint8).reshape(-1)
    rb = n_row // bs * ts
    n_rows = raw.size // rb
    if n_rows * rb != raw.size or n_rows * n_row != math.prod(shape):
        raise ig.UnsupportedQuantType(f"{name}: {t.qtype} (stored bytes do not match the shape {list(shape)})")
    raw = raw.reshape(n_rows, rb)
    out = np.empty((n_rows, n_row), np.float32)
    step = max(1, CHUNK_ELEMS // 2 // max(n_row, 1))
    qt = ig.QT[t.qtype]
    with np.errstate(invalid="ignore", over="ignore"):
        for a in range(0, n_rows, step):
            b = min(n_rows, a + step)
            try:
                y = ig.gq.dequantize(raw[a:b], qt)
            except NotImplementedError as e:
                raise ig.UnsupportedQuantType(f"{name}: {t.qtype} ({e})") from e
            out[a:b] = np.asarray(y, np.float32).reshape(b - a, n_row)
    return out.reshape(shape)


# --------------------------------------------------------------------------- 擬似乱数の符号

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)


def signs(start: int, n: int, seed: int = SIGN_SEED) -> np.ndarray:
    """通し番号 start .. start + n - 1 の要素の符号 (float32 の ±1)。splitmix64(i + seed) の最上位のビットが 1 なら −1。
    かたまりの切り方によらない (要素ごとの式)。"""
    i = np.arange(start, start + n, dtype=np.uint64) + np.uint64(seed)
    z = (i + np.uint64(1)) * _M1
    z = (z ^ (z >> np.uint64(30))) * _M2
    z = (z ^ (z >> np.uint64(27))) * _M3
    z ^= z >> np.uint64(31)
    return (np.float32(1) - np.float32(2) * (z >> np.uint64(63)).astype(np.float32))


def _sign_flipped(D2: np.ndarray, base: int) -> np.ndarray:
    """2 次元 D2 (行優先で連続な通し番号 base から) の要素の符号を ``signs`` で入れ替えた写し (float64。±1 を掛けるだけ
    なので、値は元の float32 の値と等しい)。"""
    out = np.empty(D2.shape, np.float64)
    flat_in, flat_out = D2.reshape(-1), out.reshape(-1)
    for a in range(0, flat_in.size, _SIGN_CHUNK):
        b = min(flat_in.size, a + _SIGN_CHUNK)
        np.multiply(flat_in[a:b], signs(base + a, b - a), out=flat_out[a:b])
    return out


def _sum_sq(a: np.ndarray) -> float:
    s = 0.0
    f = a.reshape(-1)
    for i in range(0, f.size, CHUNK_ELEMS):
        b = f[i:i + CHUNK_ELEMS].astype(np.float64)
        s += float(np.dot(b, b))
    return s


def _piece_ratio(P: np.ndarray, base: int, device=None) -> dict:
    """1 つの 2 次元の部分 P (通し番号 base から) のスペクトル比。特異値は float64 に直した写しで計算する (部分空間反復の
    行列積のたびに float32 から直さない。値は同じ)。"""
    P64 = np.ascontiguousarray(P, np.float64)
    sd, method = top_sigmas(P64, device=device)
    del P64
    F = _sign_flipped(P, base)
    ss, _ = top_sigmas(F, device=device)
    del F
    m, n = P.shape
    rms = math.sqrt(_sum_sq(P) / P.size) if P.size else 0.0
    edge = rms * (math.sqrt(m) + math.sqrt(n))
    if ss and ss[0] > 0:
        ratio = sd[0] / ss[0]
    else:
        ratio = 1.0 if not sd or sd[0] == 0 else math.inf
    return {"ratio": ratio, "sigma_D_top": sd, "sigma_sign_flipped_top": ss,
            "ratio_noise_bound": (sd[0] / edge) if edge > 0 else (0.0 if sd[0] == 0 else math.inf),
            "noise_bound": edge,
            "sigma2_over_sigma1": (sd[1] / sd[0]) if len(sd) > 1 and sd[0] > 0 else None,
            "method": method, "shape": [int(m), int(n)]}


def spectral(D: np.ndarray, whole: bool, limit: int, device=None) -> dict:
    """D (y − x、フル精度側の形) のスペクトル比 (``SPECTRAL_RULE``)。whole: 行列全体で計算する (2 次元以下で要素数が
    上限以内)。それ以外は ``spectral._piece_list`` と同じ部分 (行のかたまり、3 次元以上は先頭軸の 2 次元) ごとに計算し、
    比の最大の部分を採る。"""
    if not np.all(np.isfinite(D)):
        return {"computed": False, "reason": "not computed: the error has values that are not finite"}
    shape = D.shape
    if D.ndim <= 1:
        D2 = D.reshape(1, -1)
    elif D.ndim == 2:
        D2 = D
    else:
        D2 = None
    if whole and D2 is not None:
        out = _piece_ratio(D2, 0, device)
        return {"computed": True, **out}
    pieces, rows = _piece_list(shape, limit)
    m = shape[1] if len(shape) > 2 else (1 if len(shape) == 1 else shape[0])
    n = int(np.prod(shape[2:])) if len(shape) > 2 else (shape[0] if len(shape) == 1 else shape[1])
    worst, ratios = None, []
    for e, a, b in pieces:
        if len(shape) > 2:
            P = D[e].reshape(m, n)[a:b]
            base = (e * m + a) * n
        else:
            P = D2[a:b]
            base = a * n
        r = _piece_ratio(P, base, device)
        ratios.append(r["ratio"])
        if worst is None or r["ratio"] > worst[0]["ratio"]:
            worst = (r, [e, a, b])
    r, where = worst
    r["method"] += "+pieces"
    r["pieces"] = {"n": len(pieces), "unit": "axis0_slice" if len(shape) > 2 else "row_chunk",
                   "rows_per_piece": rows, "worst_piece": where,
                   "rule": "ratio = max over pieces (each piece with the sign of each element from its index in the "
                           "whole tensor)",
                   "ratio_min": min(ratios), "ratio_max": max(ratios)}
    return {"computed": True, **r}


# --------------------------------------------------------------------------- 測定

def _block_rel(D: np.ndarray, X: np.ndarray, block: int) -> dict:
    """格納のブロック (行優先で連続する block 要素) ごとの相対誤差 ‖D‖ / ‖x‖ (x = 0 で D ≠ 0 は inf) の集計。"""
    d, x = D.reshape(-1), X.reshape(-1)
    nb = d.size // block
    step = max(1, CHUNK_ELEMS // block) * block
    mx, mx_at, s, n_fin = 0.0, None, 0.0, 0
    hist = np.zeros(len(REL_LABELS), np.int64)
    for a in range(0, nb * block, step):
        b = min(nb * block, a + step)
        e2 = np.square(d[a:b].astype(np.float64)).reshape(-1, block).sum(1)
        x2 = np.square(x[a:b].astype(np.float64)).reshape(-1, block).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(x2 > 0, np.sqrt(e2 / np.where(x2 > 0, x2, 1.0)), np.where(e2 > 0, np.inf, 0.0))
        if rel.size:
            i = int(np.argmax(rel))
            if float(rel[i]) > mx or mx_at is None:
                mx, mx_at = float(rel[i]), a // block + i
            fin = np.isfinite(rel)
            s += float(rel[fin].sum())
            n_fin += int(fin.sum())
            j = np.searchsorted(np.asarray(REL_EDGES), rel, side="right") - 1
            hist += np.bincount(np.clip(j, 0, len(REL_LABELS) - 1), minlength=len(REL_LABELS))
    return {"unit": "storage block (row-major, along the innermost dimension)", "block_elems": block,
            "n_blocks": int(nb), "max": mx if nb else None, "max_block": mx_at,
            "mean": s / n_fin if n_fin else None,
            "hist": dict(zip(REL_LABELS, (int(c) for c in hist)))}


class GGUFCodebook(QuantFormat):
    kind = "codebook"
    has_scale = False             # 等間隔の丸めの格子のスケールを持たない (ブロックの規則と再量子化の保証の被覆の対象外)
    results_key = "codebook"
    results_optional = True
    spectral_metric = SPECTRAL_METRIC

    def detect(self, full, fn, quant, qn) -> bool:
        return quant.kind == "gguf" and quant.g[qn].qtype in IQ_TYPES and iq_supported(quant.g[qn].qtype)

    def measure(self, ctx: MeasureContext):
        quant, qn, tr, X, row = ctx.quant, ctx.qn, ctx.tr, ctx.X, ctx.row
        g = quant.g
        qt = g[qn].qtype
        sz = _sizes(qt)
        scheme = {"format": FORMAT_NAME, "qtype": qt,
                  "block_elems": sz[0] if sz else None, "block_bytes": sz[1] if sz else None,
                  "bits_per_weight": bits_per_weight(qt),
                  "decoder": f"gguf.quants.dequantize (gguf {ige.gguf_version()})"}
        row["quant_type"] = qt
        try:
            Y = dequantize_chunked(g, qn)
        except ig.UnsupportedQuantType as e:
            row.update({"kind": "unsupported", "reason": str(e), "scheme": scheme})
            return None
        n_nf = int(Y.size - np.count_nonzero(np.isfinite(Y)))
        if n_nf:                                # 量子化側の有限でない値 (quantstatic の規則 quant_side_finite で fail)
            n_nan = int(np.count_nonzero(np.isnan(Y)))
            row["quant_side_nonfinite"] = {"n_nan": n_nan, "n_inf": n_nf - n_nan}
            row.update({"kind": "unsupported", "scheme": scheme,
                        "reason": f"{n_nf} dequantized value(s) are not finite (block scales not finite)"})
            return None
        if ige.is_fixed_transform(tr):         # 規則で決まった変換 (norm に足す値など) は選ばずに当てる
            X = ige.apply_transform(X, tr)
        elif tr is not None:
            X, row["transform_choice"] = ige.choose_transform(X, tr, Y)
        X = np.asarray(X, np.float32)
        np.subtract(Y, X, out=Y)                # Y ← D = y − x (Y はこのあと使わない)
        D = Y
        del Y
        e2, x2 = _sum_sq(D), _sum_sq(X)
        n_el = int(D.size)
        rel = math.sqrt(e2 / x2) if x2 > 0 else (0.0 if e2 == 0 else math.inf)
        mabs = 0.0
        fd = D.reshape(-1)
        for a in range(0, fd.size, CHUNK_ELEMS):
            c = fd[a:a + CHUNK_ELEMS]
            if c.size:
                mabs = max(mabs, float(np.abs(c).max()))
        stats = {"n_elements": n_el, "tensor_rel_error": rel,
                 "rms_error": math.sqrt(e2 / n_el) if n_el else 0.0,
                 "max_abs_error": mabs,
                 "rms_full": math.sqrt(x2 / n_el) if n_el else 0.0,
                 "storage_block_rel_error": _block_rel(D, X, sz[0]) if sz else None,
                 "blocks": None,
                 "blocks_note": "not applicable to the GGUF IQ types: " + NOT_APPLICABLE["blocks"],
                 "not_applicable": sorted(NOT_APPLICABLE)}
        row.update({"scheme": scheme, "stats": stats})
        if ctx.requant:
            reason = [NOT_APPLICABLE["requant"]]
            if g.field("quantize.imatrix.file") is not None:
                reason.append("file metadata records an importance matrix (quantize.imatrix.*)")
            row["requant"] = {"attempted": False, "reason": "; ".join(reason)}
        else:
            row["requant"] = {"attempted": False, "reason": "requant disabled (requant=False)"}
        if not (ctx.want or ctx.pieces):
            row["spectral"] = {"computed": False, "reason": "disabled"}
            return None
        mx = getattr(ctx, "spectral_max_elems", None) or SPECTRAL_MAX_ELEMS
        row["spectral"] = spectral(D, ctx.want, mx, getattr(ctx, "device", None))
        return None

    def results_summary(self, rows: list):
        rs = _codebook_rows(rows)
        if not rs:
            return None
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
            by_type[t] = {"n_tensors": len(xs), "bits_per_weight": bits_per_weight(t),
                          "tensor_rel_error": rng(r["stats"]["tensor_rel_error"] for r in xs),
                          "storage_block_rel_error_max": rng((r["stats"].get("storage_block_rel_error") or {}).get("max")
                                                             for r in xs),
                          "spectral_ratio": rng(s.get("ratio") for s in sp if s.get("computed")),
                          "spectral_ratio_noise_bound": rng(s.get("ratio_noise_bound") for s in sp if s.get("computed"))}
        return {"n_tensors": len(rs), "n_measured": len(meas),
                "n_unsupported": sum(1 for r in rs if r.get("kind") == "unsupported"),
                "by_type": by_type}

    def results_summary_for(self, rows: list, full, quant, unmatched_quant=None):
        """``results.codebook``: 行の集計に、比べなかった量子化側の IQ のテンソル (``COMPARED_RULE``) を足したもの。
        比べなかったものが無ければ ``results_summary`` と同じ (IQ の無い入力は None のまま)。"""
        out = self.results_summary(rows)
        comp = _not_compared(rows, quant, unmatched_quant)
        if comp is None:
            return out
        if out is None:
            out = {"n_tensors": 0, "n_measured": 0, "n_unsupported": 0, "by_type": {}}
        return {**out, "compared": comp}

    def uncovered_not_compared(self, results: dict, allowed: set) -> tuple:
        """比べなかった IQ のテンソル (未対応・形の不一致・対応しなかった量子化側のもの) のうち、宣言の allow_* が true で
        fail にならないものを被覆の外にする: ({型: 理由}, not_judged_reason の先頭に置く文か None)。EXL3 と同じ作法。
        allow_* が false のときはその規則で fail になるので足さない。"""
        c = (results.get(self.results_key) or {}).get("compared") or {}
        use = [("unsupported", "unsupported", "allow_unsupported"),
               ("shape_mismatch", "shape mismatch", "allow_unsupported"),
               ("not_matched", "not matched to a full-precision tensor", "allow_unmatched")]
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
            units[u] = (f"{n_u} GGUF IQ tensor(s) of this type were not compared with the full-precision tensors ("
                        + ", ".join(parts) + "; results.codebook.compared), and " + " / ".join(sorted(ks))
                        + " = true takes them out of the fail rule; they are not judged, which is not a pass")
        if not units:
            return {}, None
        lead = (f"{total} GGUF IQ tensor(s) (" + ", ".join(f"{u}: {n}" for u, n in by_unit.items())
                + ") were not compared with the full-precision tensors (results.codebook.compared), and "
                + " / ".join(sorted(keys)) + " = true makes them not judged; not judged is not a pass, and they stay "
                "uncovered whatever rules are declared (declaration_check.coverage.uncovered)")
        return units, lead

    def uncovered_types(self, rows: list) -> dict:
        """測った行の型すべて (合否の基準を持たないので pass にしない。宣言の上限は当てて fail は出す)。"""
        return {t: NO_PASS_CRITERION for t in sorted({r["quant_type"] for r in rows
                                                      if r.get("kind") == self.kind and "stats" in r})}

    def verdict_notes(self, results: dict) -> list:
        x = results.get(self.results_key)
        if not x:
            return []
        out = ["GGUF IQ: " + NO_PASS_CRITERION + " (params.codebook.judgement)"]
        c = x.get("compared")
        if c:
            out.append(f"GGUF IQ: {c['n_not_compared']} tensor(s) of an IQ type were not compared with the "
                       f"full-precision tensors ({c['n_unsupported']} unsupported, {c['n_shape_mismatch']} shape "
                       f"mismatch, {c['n_not_matched']} not matched; results.codebook.compared); they are never a pass")
        return out

    def params_expected_step(self, rows=None) -> dict:
        if not _codebook_rows(rows):
            return {}
        return {"codebook": "not applicable (no uniform step per element; params.codebook.not_applicable)"}

    def params_extra(self, rows=None) -> dict:
        if not _codebook_rows(rows):
            return {}
        return {"codebook": {
            "format": "GGUF IQ types (" + ", ".join(IQ_TYPES) + "): groups of 1, 4 or 8 weights are stored as indices "
                      "into a fixed non-uniform grid (IQ4_NL / IQ4_XS: a 16-value table; IQ3 / IQ2 / IQ1: grids of "
                      "4- or 8-element vectors with sign bits or a small correction), times an F16 block scale and "
                      "small per-sub-block scales; usually quantized with an importance matrix; the size of the "
                      "error is set mainly by the bits per weight (scheme.bits_per_weight)",
            "reconstruction": "gguf.quants.dequantize of the installed gguf package, row chunk by row chunk (the "
                              "values do not depend on the chunking)",
            "metrics": {"tensor_rel_error": "||y - x||_F / ||x||_F (as for the other types)",
                        "storage_block_rel_error": "||y - x|| / ||x|| per storage block (scheme.block_elems "
                                                   "consecutive elements along the innermost dimension; record only)",
                        "rms_error": "rms of y - x", "max_abs_error": "max |y - x|", "rms_full": "rms of x"},
            "spectral": {"rule": SPECTRAL_RULE, "seed": SIGN_SEED,
                         "pieces": "tensors with more than max_elements elements are split into row chunks, tensors "
                                   "with 3 or more dimensions into 2-D slices along the first axis; ratio = max over "
                                   "pieces",
                         "baseline": "not 1 for every unchanged tensor: " + BASELINE_NOTE,
                         "limit": "a low-rank change whose largest singular value is below that of the sign-flipped "
                                  "error is not visible; the fewer the bits per weight, the larger that error. A change "
                                  "confined to one row or column barely moves the ratio (sign flips keep row and "
                                  "column norms); it shows in storage_block_rel_error. For a change much larger than "
                                  "the quantization error, the ratio is at most about sqrt(m*n) / (sqrt(m) + sqrt(n)) "
                                  "of the m x n piece, and lower when the sizes of the elements of the change vary"},
            "not_applicable": dict(NOT_APPLICABLE),
            "judgement": NO_PASS_CRITERION + "; spectral_ratio_max is one number applied both to the ratio of the "
                         "other types and to the ratio defined in params.codebook.spectral, which is above 1 for "
                         "some unchanged tensors (params.codebook.spectral.baseline; "
                         "declaration_check.rules[].codebook)",
            "not_compared": COMPARED_RULE,
            "verification": "the gguf dequantization of these types was compared during development with the C "
                            "dequantization of llama.cpp (ggml dequantize_row_*) on blocks made by the ggml quantizer, "
                            "on random bytes and on blocks of released files, and agreed bit for bit (gguf 0.19.0); "
                            "an installed gguf without the dequantization of a type leaves its tensors unsupported",
        }}

    def notes(self, rows) -> list:
        if not _codebook_rows(rows):
            return []
        return [
            "GGUF IQ: the IQ types (codebook formats) are compared by their dequantized values only: relative error "
            "and the spectral ratio (results.codebook, results.rows[].stats and spectral); deviations in "
            "quantization steps, block step ratios and byte comparison with a re-quantization are not defined for "
            "them (results.rows[].stats.not_applicable); they are usually quantized with an importance matrix, and "
            "the size of the error is set mainly by the bits per weight, so the numbers are compared with those of "
            "other tensors of the same type, not with a threshold of this version",
            "GGUF IQ: the spectral ratio of IQ rows is sigma1 of the error divided by sigma1 of the same error with "
            "pseudo-random sign flips (params.codebook.spectral), not the ratio to a re-quantization used for the "
            "affine GGUF types; it is above 1 for some unchanged tensors (the fewer the bits per weight and the "
            "stronger the low-rank component of the weights, the higher), so compare it between tensors of the same "
            "type and the same kind of layer (params.codebook.spectral.baseline)",
        ]


def _not_compared(rows, quant, unmatched_quant) -> dict | None:
    """比べなかった量子化側の IQ のテンソルの数 (``COMPARED_RULE``)。1 本も無ければ None。"""
    nc: dict = {}

    def add(t, k):
        d = nc.setdefault(t, {})
        d[k] = d.get(k, 0) + 1
    for r in rows or ():
        t = r.get("quant_dtype")
        if t not in IQ_TYPES or "skipped_too_large" in r or "skipped_memory" in r:
            continue                            # 大きさ・メモリで飛ばした行は quantstatic が別の単位で数える
        if r.get("kind") == "shape_mismatch":
            add(t, "shape_mismatch")
        elif r.get("kind") == "unsupported":
            add(t, "unsupported")
    if quant is not None and getattr(quant, "kind", None) == "gguf":
        for qn in unmatched_quant or ():
            try:
                t = quant.dtype(qn)
            except (KeyError, AttributeError):
                continue
            if t in IQ_TYPES:
                add(t, "not_matched")
    if not nc:
        return None
    n = {k: sum(d.get(k, 0) for d in nc.values()) for k in ("unsupported", "shape_mismatch", "not_matched")}
    return {"n_not_compared": sum(n.values()), "n_unsupported": n["unsupported"],
            "n_shape_mismatch": n["shape_mismatch"], "n_not_matched": n["not_matched"],
            "not_compared_by_type": dict(sorted(nc.items())), "rule": COMPARED_RULE}


def _codebook_rows(rows) -> list:
    return [r for r in rows or () if (r.get("scheme") or {}).get("format") == FORMAT_NAME]


FORMAT = GGUFCodebook()
