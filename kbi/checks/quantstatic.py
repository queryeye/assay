"""量子化の静的整合検査 (``check = "quantstatic"``。対象にする問題: 第三者が配る量子化版が、元のフル精度版に忠実でない)。

フル精度版 (BF16 の safetensors か GGUF) と量子化版 (FP8・NVFP4・EXL3 の safetensors、または GGUF) をテンソル単位で
突合する。
モデルは実行しない。

1. テンソル名の対応づけ: safetensors どうしは同名 (量子化版のスケール用テンソルは除く)。GGUF どうしも同名。
   safetensors → GGUF は gguf パッケージの TensorNameMap (convert_hf_to_gguf.py と同じ表) で引き、
   llama 系の attn_q / attn_k は変換時の行の並べ替え (permute) を再現してから比べる。
   対応が取れなかった名前は件数と例を報告する。
2. 量子化テンソル: 復元値 y とフル精度値 x の差を **そのテンソルの量子化ステップ単位** で測る。
   - GGUF のブロック量子化 (Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K ほか): step = ブロック (K 系は小ブロック) の
     スケール。dev = |x − y| / |step|。
   - FP8 (E4M3 / E5M2): 格子が一様でないので、理想値 t = x / s (s はスケール) と格納値 q の間の
     「t の側の格子間隔」を step とする。dev = |t − q| / step。
   - NVFP4 (E2M1 × 16 要素ブロックの E4M3 スケール × 大域スケール): FP8 と同じく格子の間隔で測る。s は 2 段の
     スケールの積 (流儀によっては商)。詳しくは ``quantformats.nvfp4``。
   - 最近接丸めなら dev ≤ 0.5。0.5 超 (``n_over_half``)、1 超 (``n_over_one``)、最大値、分布を出す。
     0.5 超のうち、(i) 符号の範囲の端で切り詰められたもの (``n_over_half_at_range_limit``)、
     (ii) スケールの格納精度 (F16 / BF16 への丸め) で説明できる幅を超えるもの
     (``n_over_half_beyond_scale_rounding``) を内訳として数える。(i) と (ii) の両方に当たらないものが
     ``n_over_half_unexplained``。**内訳は説明の可能性を示すだけで、判定は宣言で行う**。
     (ii) の幅は、GGUF の Q8_0 / Q4_0 / Q5_0 / Q4_1 / Q5_1 で F16 のスケールが正規数でない (非正規数・0) ブロック
     だけ、丸めの誤差が絶対になることに合わせて格納された符号から決める (``quantformats.measure.SUBNORMAL_SCALE_RULE``。
     正規数のブロックの幅に対して 1 要素あたり Q8_0 で絶対 3.8e-6 未満の広がり。該当があるときだけ
     ``stats.subnormal_scale`` と ``params.subnormal_scale`` を出す)。
     K 系 (Q2_K〜Q6_K) で格納された step が 0 の小ブロック (復元値は offset の定数) の要素は、超ブロックの最大の
     格納 step ÷ SC を単位にした幅 w·U + m 以内なら (ii) に数えない (``quantformats.measure.K_ZERO_STEP_RULE``)。
     w·U は最大の step の 0.078〜0.254 倍 (型ごと)。m は最小値つきの型 (Q2_K・Q4_K・Q5_K) で超ブロックの最大の格納
     |offset| の 1/30 (Q2_K)・1/126 (Q4_K・Q5_K) で、step では縛られない (最大の step の何倍にもなりうる)。超ブロックの
     最大の step が 0 なら、幅は絶対の 1.79e-6〜1.26e-4 (型ごと) + m。格納 d・dmin が F16 の非正規数の範囲にある
     超ブロック (最大の step が SC·2^-14 未満、または最小値つきの型で最大の |offset| が SCMIN·2^-14 未満。値の大きさ
     の条件ではなく、Q4_K・Q5_K・Q6_K ではふつうの大きさの重みも入り、dmin のぶんは負の値の無い超ブロックにも当たる)
     では、d・dmin の丸めの誤差が絶対になるぶんの幅を足す (1 要素あたり最大で絶対 7.46e-8 (Q3_K)〜2.37e-6 (Q5_K)。
     それで初めて説明できた要素があるときだけ ``stats.k_zero_step.subnormal_rounding`` に数と誤差の最大を出し、
     注記にも数を書く)。最大の step を縛るのは宣言した
     ``step_ratio_range`` の上限で (半ステップの検査は大きすぎる step を見つけない)、幅はその上限に比例する (K 系はこの宣言と相対誤差の上限が無いと被覆の外で、
     pass にならない)。全要素がその幅に収まった小ブロックは step_ratio と
     block_rel_error の統計から外し、``blocks.n_zero_step_explained`` に数える (宣言した ``step_ratio_range``・
     ``max_block_rel_error`` はそのブロックを見ない)。該当があるときだけ ``stats.k_zero_step``・
     ``params.k_zero_step``・``summary.k_zero_step`` (量子化の行の合計: 説明できた要素、外した小ブロック、1 本の
     テンソルでの割合の最大) を出し、その幅で説明できた要素か外した小ブロックがあれば ``verdict_notes`` に量つきの
     注記を出す (K 系は再量子化しないので、そのブロックはバイトで確かめられていない。判定は変えない)。
   - ``n_code_mismatch``: 格納されたスケールの下での最近接の符号と、格納された符号が違う要素の数。
   - スケールがファイルに無い FP8 は、フル精度側から最適スケールを推定する (候補: 1、テンソル単位 /
     チャネル単位の amax / 形式の最大値、テンソル単位 / チャネル単位の最小二乗)。0.5 超の割合が最小の
     候補を採り、``scale_estimated = true`` と全候補の成績を記録する。
   - FP8 の形式 (E4M3 / E5M2) は io_ext.resolve_fp8 の根拠 (dtype 表記と config) が一致すれば
     それを使う。食い違うか根拠が無ければ両方で突合し、二乗平均誤差の小さい方を ``format_estimated`` と
     して採る。データ側の根拠 (各形式で NaN になる符号の数、ブロックの最大符号が形式の最大値に一致する
     割合) も記録する。
3. 量子化されていないテンソル (埋め込み、正規化、バイアスなど): 同じ dtype なら sha256、違えば値の
   完全一致 (浮動小数として等しいか) で確認する。
4. スペクトル指標 (低ランクの差し込みを拾う。shape 検査の「残差のスペクトル比」と同じ考え方):
   D = y − x (量子化誤差)、N = z − x (z は **同じスケールのまま x を最近接丸めでかけ直した値**)。
   ``ratio = σ1(D) / σ1(N)``、``excess_ratio = σ1(y − z) / σ1(N)``。忠実な量子化なら y = z なので
   ratio = 1、excess_ratio = 0。スケールまで書き換えた差し込みでも、差し込み分は D に残る。
5. 自前の再量子化とバイト照合: 同じ量子化器・同じ設定を再現できる場合だけ行う。
   - GGUF: gguf.quants.quantize が持つ型 (Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 / BF16 / F16 / F32)。
     K 系は gguf パッケージに量子化器が無く、imatrix を使った量子化はその重みも要るので再現しない (理由を記録)。
   - FP8 (ブロック / チャネル / テンソル単位のスケール): スケール = amax と形式の最大値から float32 で計算、
     符号は float32 の x / s か x × (1 / s) を最近接偶数丸め、という規則で、スケールのバイトと符号のバイトをそれぞれ
     照合する。スケールの計算規則 ``FP8_SCALE_RULES`` (amax / 最大値、amax × (1 / 最大値)) と符号の作り方の組
     (``fp8.FP8_REQUANT_RULES``。x / s を先に) を順に試し、再現した時点で止める (``reproduced_by`` は
     ``<スケールの規則>:div`` / ``:mul_recip``)。その 4 組で再現せず、フル精度側が BF16 でスケールが BF16 か F32 の
     テンソルでだけ、BF16 の演算で作る組 (``fp8.FP8_BF16_RULE``: スケールと x / s を BF16 に丸める) を試す。
     最後に、ここまでで再現しなかったテンソルで、2 のべき乗のスケールの組 (``fp8.FP8_POW2_RULES``: スケール =
     amax / 最大値 以上の最小の 2 のべき乗。公開されているファイルのバイトを再現する試行から決めた候補) を試す。
     どれも再現しなければ「格納済みスケールで符号を決めた」場合の符号一致数も出す。

出力は ``kbi.report`` (check = "quantstatic")。判定 (``verdict``) は宣言 (``quantstatic`` 節) があれば
pass / fail、無ければ ``not_judged``。

判定なしのテンソル: 形式がデータから「量子化前の重みの最近接丸めではない」とした行 (``method_assessment.judged`` が
False。今は NVFP4 だけ) と、宣言の ``rounding_of_full_weights`` が false の型の行は、すべての規則から外し、その型を
被覆の外として記録する (verdict は pass にならない)。集計 (``summary``) もこれらを除いて作り、``summary.not_judged``
に数える。判定なしの行が無い入力のレポートは、この仕組みを足す前と同じバイトになる。

有限でない値: フル精度側の値に NaN・inf があるテンソルは、その元と比べず理由つきの未対応にする (行の
``full_side_nonfinite``、所見 ``full_side_nonfinite``。``quantformats.measure.FULL_NONFINITE_RULE``)。量子化側の有限でない
値は形式ごとに数え、誤差の行列が有限でなければスペクトル指標を理由つきで計算しない。有限な入力のレポートは変わらない。

    from kbi.checks.quantstatic import run_quantstatic
    rep = run_quantstatic("/path/bf16_dir_or.gguf", "/path/fp8_dir_or.gguf")

このモジュールは入口 (``run_quantstatic``)、テンソルごとの振り分け (``check_tensor``)、集計、宣言の照合、
レポートの組み立てを持つ。形式ごとの部分 (種別の判定・名前の対応づけ・復元と測定・再量子化・形式ごとの
まとめ) は ``kbi.checks.quantformats`` の登録表から引く。測定の部品 (``measure_affine`` / ``measure_grid`` /
スペクトル指標ほか) もそこにあり、このモジュールからも同じ名前で使える。
"""
from __future__ import annotations

import contextlib
import hashlib
import math
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np

from ..core import declare, determinism, json_schema
from ..core import io_safetensors as _io
from ..core import blasthreads
from ..core import memguard as _memguard
from ..core import declare_sections
from ..core import gguf_arch_rules as _gar
from . import quantformats as qf
# quantformats の名前をこのモジュールからも使えるように再公開する (テスト・再現スクリプト・呼び出し側が使う)
from .quantformats.source import (ACTIVATION_SCALE_LEAVES, LENGTH1_DIMS_RULE, Source as _Source,  # noqa: F401
                                  exact_compare as _exact_compare,
                                  is_activation_scale as _is_activation_scale,
                                  length1_dims_only as _length1_dims_only,
                                  unquantized_or_unsupported as _unquantized_or_unsupported)
from .quantformats.measure import (CHUNK_ELEMS, HIST_EDGES, HIST_LABELS, RATIO_EDGES,  # noqa: F401
                                   RATIO_LABELS, REL_EDGES, REL_LABELS, K_ZERO_STEP_RULE, SUBNORMAL_SCALE_RULE,
                                   UNIT_ROUNDOFF,
                                   _Acc, _BlockAcc,
                                   _block_amax, _block_layout, _block_sum_rows, _cast_scale_bits, _chunks,
                                   _raw_scale_bits, _rel_per_block, _rows_per_chunk, measure_affine,
                                   measure_grid)
from .quantformats.spectral import (SPECTRAL_EXACT_MAX_DIM, SPECTRAL_MAX_ELEMS, SUBSPACE_BLOCK,  # noqa: F401
                                    SUBSPACE_ITERS, SUBSPACE_SEED, _GPU_LOCK, _as2d, _piece_list, _sel,
                                    _sratio, _top_sigmas_torch, piecewise_spectral, spectral_metrics,
                                    top_sigmas)
from .quantformats import multisource as qms
from .quantformats import nvfp4 as _nvfp4
from .quantformats import gguf_codebook as _codebook
from .quantformats.fp8 import (FP8_SCALE_RULES, _format_data_check, _fp8_block_stats,  # noqa: F401
                               _scale_candidate, fp8_requant)

MAX_LISTED = 50
SCALE_FINDING_EXAMPLES = 20     # スケールのテンソルの所見の detail に載せる名前の数

DECL_KEYS = declare_sections.QUANTSTATIC_KEYS


# --------------------------------------------------------------------------- dispatch

def _is_scale_name(name: str, quant=None) -> bool:
    """量子化側の補助テンソル (重みのスケールか活性化のスケール) の名前か。quant を渡すと、形式はその入力に自分の
    重みがあるときだけ補助とする。"""
    return qf.is_aux_name_any(name, _is_activation_scale, quant)


def classify_scale_tensors(quant: "_Source", scale_names: list) -> dict:
    """量子化側のスケール用テンソルを分類する (ヘッダだけを見る): 重みの復元に使われるもの (used)、
    活性化のスケール (activation)、どの FP8 重みにも対応しないもの (orphan)。"""
    if quant.kind != "safetensors" or not scale_names:
        return {"n": len(scale_names), "used": [], "activation": [], "orphan": []}
    used = set()
    for f in qf.formats():
        used |= f.used_aux_tensors(quant)
    act = sorted(n for n in scale_names if n not in used and _is_activation_scale(n))
    orphan = sorted(n for n in scale_names if n not in used and not _is_activation_scale(n))
    return {"n": len(scale_names), "used": sorted(used & set(scale_names)), "activation": act,
            "orphan": orphan}


def pair_names(full: _Source, quant: _Source):
    """[(full_name, quant_name, transform)], 対応しなかった名前、スケール用テンソル、方式の記録。
    形式が対応づけを持つ読み口の組 (GGUF が絡む組) はその形式が、safetensors どうしは同名で対応づける。"""
    out = qf.pair_with_formats(full, quant)
    if out is not None:
        return out
    if full.kind == "safetensors" and quant.kind == "safetensors":
        fnames, qnames = full.names(), quant.names()
        info: dict = {}
        fset = set(fnames)          # 名前ごとに作り直さない (スケールの多い入力で 2 乗の時間になっていた)
        scale = sorted(n for n in qnames if _is_scale_name(n, quant) and n not in fset)
        qset = set(qnames) - set(scale)
        pairs = [(n, n, None) for n in fnames if n in qset]
        un_f = [n for n in fnames if n not in qset]
        un_q = sorted(qset - set(fnames))
        info["method"] = "identical names (quantized side scale tensors excluded)"
        # 形式が名前を読み替える量子化側のテンソル (*.weight_packed → *.weight など)。無ければ従来のまま
        alias: dict = {}
        if un_q:
            left = set(un_f)
            for qn in un_q:
                fn_ = qf.full_name_for_any(quant, qn)
                if fn_ is not None and fn_ in left and fn_ not in alias:
                    alias[fn_] = qn
        if alias:
            pairs = [(n, n if n in qset else alias[n], None) for n in fnames
                     if n in qset or n in alias]
            un_f = [n for n in un_f if n not in alias]
            un_q = sorted(set(un_q) - set(alias.values()))
            info["renamed"] = {"count": len(alias),
                               "rule": "quantized-side name read as a full-precision name by its "
                                       "format (e.g. <module>.weight_packed -> <module>.weight)",
                               "examples": [{"full": f, "quant": alias[f]}
                                            for f in sorted(alias)[:MAX_LISTED]]}
        # 形式が名前の規則で作る対応 (EXL3 の結ばれた出力層・束ねたエキスパート・融合した q/k/v)。当たらない入力では何も変えない
        if un_q:
            der = qf.derived_pairs_all(full, quant, un_f, un_q)
            if der is not None:
                d_pairs, d_used = der
                pairs = pairs + d_pairs
                un_q = sorted(set(un_q) - {p[1] for p in d_pairs})
                un_f = [n for n in un_f if n not in d_used]
        # 形式ごとの記録 (EXL3 の対応しなかったモジュールなど)。その形式の重みが無い入力では何も足さない
        info.update(qf.mapping_info_all(full, quant, un_f, un_q))
        # 量子化側の形式がフル精度側の値を復元して比べる対 (量子化側が NVFP4 でフル精度側が FP8 + スケールなど) では、
        # 復元に使うフル精度側のスケールを対応しなかった名前に数えない。ほかの対 (FP8 対 FP8 など) には掛けない
        if un_f:
            un_f_set = set(un_f)
            used = set()
            for fn_, qn_, _tr in pairs:
                used.update(a_ for a_ in qf.full_side_aux_for(full, fn_, quant, qn_) if a_ in un_f_set)
            if used:
                un_f = [n for n in un_f if n not in used]
                info["full_side_dequant_scales"] = {
                    "count": len(used),
                    "rule": "full-precision side scale tensor used to dequantize its FP8 weight, for pairs whose "
                            "quantized format compares with the dequantized values",
                    "examples": sorted(used)[:MAX_LISTED]}
        return pairs, sorted(un_f), un_q, scale, info
    raise ValueError("full precision side must be safetensors or gguf; "
                     "gguf full + safetensors quantized is not supported")


def pair_names_multi(fulls: list, quant: _Source):
    """フル精度側が複数のときの対応づけ。元ごとに ``pair_names`` で対応づけ、(フル精度側の名前, 量子化側の名前) の
    和集合をテンソルの一覧にする。返り値は ``pair_names`` と同じ形に、テンソルごとの候補 {(fn, qn): [(元の番号, tr)]}
    と元ごとの記録を足したもの。対応しなかったフル精度側の名前はどれかの元で対応しなかった名前の和、量子化側の名前は
    どの元とも対応しなかった名前、スケール用テンソルはどの元にも同名が無いもの (どれも元の順によらない)。"""
    kinds = sorted({s.kind for s in fulls})
    if len(kinds) > 1:
        raise ValueError("all full-precision sources must be of the same kind (safetensors folders or gguf "
                         f"files); got {kinds}")
    per = [pair_names(s, quant) for s in fulls]
    if _has_nvfp4(quant, ()):
        per = [_drop_dequant_scales(s, quant, p) for s, p in zip(fulls, per)]
    order, cand = [], {}
    for k, (pairs, _uf, _uq, _sc, _info) in enumerate(per):
        for fn, qn, tr in pairs:
            key = (fn, qn)
            if key not in cand:
                cand[key] = []
                order.append(key)
            cand[key].append((k, tr))
    un_f = sorted(set().union(*(set(p[1]) for p in per)))
    un_q = sorted(set.intersection(*(set(p[2]) for p in per)))
    scale = sorted(set.intersection(*(set(p[3]) for p in per)))
    pairs = [(fn, qn, cand[(fn, qn)][0][1]) for fn, qn in order]
    per_source = []
    for k, (ps, uf, uq, _sc, info) in enumerate(per):
        e = {"input": qms.label(k), "matched": len(ps), "unmatched_full": len(uf), "unmatched_quant": len(uq)}
        for key in ("renamed", "full_side_dequant_scales"):
            if key in info:
                e[key] = info[key]["count"]
        per_source.append(e)
    info = per[0][4]
    # 変換が計算して書くテンソルの照合は元ごとの config.json で行う: どれかの元で確かめられた記録を、無ければ値が違った
    # 記録を採る (元の番号つき。元の順によらず、対応しなかった名前の数と食い違わない)
    ct = [(k, p[4]["converter_tensors"]) for k, p in enumerate(per) if p[4].get("converter_tensors")]
    if ct:
        rank = {"confirmed": 0, "differs": 1, "not_checked": 2}
        k, c = min(ct, key=lambda x: (rank[x[1]["tensors"][0]["status"]], x[0]))
        info = {**info, "converter_tensors": {**c, "tensors": [{**t, "input": qms.label(k)} for t in c["tensors"]]}}
    return pairs, un_f, un_q, scale, info, cand, per_source


def _dequant_layout_unquantized(full: _Source, fn, quant: _Source, qn):
    """量子化側に NVFP4 があるとき、量子化されていない (浮動小数の) 量子化側のテンソルに対応するフル精度側が FP8 +
    ブロックのスケール (``nvfp4.FULL_DEQUANT_LAYOUT``) なら、その復元の配置。ほかは None (元の数によらない)。"""
    if full.kind != "safetensors" or quant.kind != "safetensors" or qf.detect_kind(full, fn, quant, qn) is not None:
        return None
    if quant.dtype(qn) not in ("BF16", "F16", "F32") or full.shape(fn) != quant.shape(qn):
        return None
    lay = _nvfp4._full_dequant_layout(full, fn)
    return lay if lay is not None and "kind" in lay else None


def _drop_dequant_scales(full: _Source, quant: _Source, per: tuple) -> tuple:
    """``pair_names`` の結果から、量子化されていない量子化側のテンソルと比べるために復元する FP8 の重みのスケールを、
    対応しなかった名前から外す (量子化側に NVFP4 があるときだけ)。"""
    pairs, un_f, un_q, scale, info = per
    if not un_f:
        return per
    left = set(un_f)
    used = set()
    for fn, qn, _tr in pairs:
        lay = _dequant_layout_unquantized(full, fn, quant, qn)
        if lay is not None and lay["scale"] in left:
            used.add(lay["scale"])
    if not used:
        return per
    info = dict(info)
    prev = info.get("full_side_dequant_scales") or {}
    info["full_side_dequant_scales"] = {
        "count": prev.get("count", 0) + len(used),
        "rule": "full-precision side scale tensor used to dequantize its FP8 weight, for pairs whose quantized "
                "format compares with the dequantized values, and (quantized side with NVFP4 only) for "
                "unquantized tensors of the quantized side",
        "examples": sorted(set(prev.get("examples") or ()) | used)[:MAX_LISTED]}
    return pairs, [n for n in un_f if n not in used], un_q, scale, info


def _dequant_compare(full: _Source, fn, quant: _Source, qn, lay: dict, grid: dict) -> dict:
    """量子化されていない量子化側のテンソルを、フル精度側の FP8 を復元した値 (``nvfp4.FULL_DEQUANT_RESULT``) と比べる
    (値の完全一致)。grid: フル精度側の格子の条件の照合 (``nvfp4.FULL_GRID_RULE``。満たすときだけ呼ぶ)。"""
    X = _nvfp4._full_dequant(full, fn, lay).astype(np.float64)
    Y = quant.load_float(qn).astype(np.float64)
    neq = ~((np.isnan(X) & np.isnan(Y)) | (X == Y))
    n = int(neq.sum())
    out = {"kind": "unquantized", "method": "values (full-precision side dequantized)",
           "full_side_dequant": {"layout": lay["kind"], "scale": lay["scale"], "block": lay["block"],
                                 "result": _nvfp4.FULL_DEQUANT_RESULT, "grid": grid},
           "identical": n == 0, "values_identical": n == 0, "n_unequal": n,
           "max_abs_diff": float(np.abs(np.where(neq, X - Y, 0.0)).max()) if n else 0.0}
    for k, v in (("full_side_nonfinite", qf.full_nonfinite(X)), ("quant_side_nonfinite", qf.full_nonfinite(Y))):
        if v is not None:                       # 有限でない値があるときだけ (_unquantized_row が扱う)
            out[k] = v
    if "full_side_nonfinite" in out:            # フル精度側が有限な位置だけの違いの数 (source.exact_compare と同じ)
        out["n_unequal_where_full_finite"] = int(np.count_nonzero(neq & np.isfinite(X)))
    return out


# 量子化されていないテンソルの比べた結果のうち、フル精度側に有限でない値があって未対応にした行でも行の上に残すもの
_UNQ_KEEP = ("full_side_dequant",)


def _unquantized_row(row: dict, cmp_: dict) -> dict:
    """量子化されていないテンソルの比べた結果 cmp_ を行に書く。フル精度側に有限でない値があれば (measure.FULL_NONFINITE_RULE)、
    バイトや値が量子化側と同じでも「同一」に数えず、理由つきの未対応にする (量子化されたテンソルと同じ決まり)。比べた結果は
    ``unquantized_compare`` に記録として残す (同一の数にも違いの数にも入れない)。"""
    nf = cmp_.pop("full_side_nonfinite", None)
    if nf is None:
        row.update(cmp_)
        return row
    keep = {k: cmp_.pop(k) for k in _UNQ_KEEP if k in cmp_}
    cmp_.pop("kind", None)
    cmp_.pop("max_abs_diff", None)              # 有限でない値の差は数にならない (レポートに有限でない数を出さない)
    row.update({"kind": "unsupported", "reason": qf.full_nonfinite_reason(nf, unquantized=True),
                "full_side_nonfinite": nf, **keep, "unquantized_compare": cmp_})
    return row


def _quant_kind(full: _Source, fn, quant: _Source, qn):
    return qf.detect_kind(full, fn, quant, qn) or _unquantized_or_unsupported(full, fn, quant, qn)


# --------------------------------------------------------------------------- per tensor

# 大きすぎるテンソルを飛ばす上限 (実行の引数 max_tensor_elements / CLI --max-tensor-elements。宣言のキーではない)。
# 既定 (None) では飛ばさず、レポートは上限を足す前と同じバイト。指定したときだけ params.max_tensor_elements と
# results.skipped_too_large を出す
MAX_TENSOR_ELEMENTS_RULE = (
    "a tensor whose number of elements (the product of its full-precision shape; with several full-precision sources, "
    "the largest of them) exceeds max_tensor_elements is not read and not compared: its row is unsupported with a "
    "reason and skipped_too_large, it counts in counts.unsupported and fails the default rule allow_unsupported = "
    "false, and with allow_unsupported = true it stays uncovered (not judged, which is not a pass); a skipped tensor "
    "was not checked at all, whatever its content")
SKIPPED_UNIT = "tensors skipped (max_tensor_elements)"     # allow_unsupported = true のときの被覆の単位


def _n_elements(shape) -> int:
    return int(math.prod(int(d) for d in shape))


def _check_max_tensor_elements(v) -> int | None:
    """max_tensor_elements の値の確認: None (飛ばさない) か 1 以上の整数。"""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1:
        raise ValueError(f"max_tensor_elements must be a positive integer or None; got {v!r}")
    return int(v)


def _skipped_reason(n: int, limit: int) -> str:
    return (f"not checked: {n} elements exceed max_tensor_elements = {limit} (a limit given for this run); the "
            "tensor was not read")


def _skipped_row(full: _Source, fn, quant: _Source, qn, tr, n: int, limit: int) -> dict:
    """上限を超えたので読まずに飛ばした行 (理由つきの未対応。MAX_TENSOR_ELEMENTS_RULE)。"""
    row = {"tensor": fn, "quant_tensor": qn, "shape": list(full.shape(fn)),
           "full_dtype": full.dtype(fn), "quant_dtype": quant.dtype(qn), "transform": tr}
    if full.derived and (fn, qn) in full.derived:
        row["mapping"] = full.derived[(fn, qn)]
    row.update({"kind": "unsupported", "reason": _skipped_reason(n, limit),
                "skipped_too_large": {"n_elements": n, "limit": limit}})
    return row


def _skipped(r: dict) -> bool:
    return "skipped_too_large" in r


def _skipped_summary(rows: list, limit: int) -> dict:
    """results.skipped_too_large (上限を指定した実行だけ。0 本でも出す)。"""
    sk = sorted((r for r in rows if _skipped(r)), key=lambda r: r["tensor"])
    return {"limit": limit, "n_tensors": len(sk),
            "n_elements": sum(r["skipped_too_large"]["n_elements"] for r in sk),
            "tensors": [{"tensor": r["tensor"], "n_elements": r["skipped_too_large"]["n_elements"]}
                        for r in sk[:MAX_LISTED]],
            "rule": MAX_TENSOR_ELEMENTS_RULE}


def _skipped_verdict_notes(rows: list, limit: int | None) -> list:
    """上限で飛ばしたテンソルがあるときの verdict の注記 (該当があるときだけ)。"""
    sk = sorted((r for r in rows if _skipped(r)), key=lambda r: r["tensor"])
    if limit is None or not sk:
        return []
    return [f"{len(sk)} tensor(s) with {sum(r['skipped_too_large']['n_elements'] for r in sk)} elements in all were "
            f"skipped because they exceed max_tensor_elements = {limit} (e.g. "
            + ", ".join(r["tensor"] for r in sk[:3])
            + "; results.skipped_too_large); they were not checked, count as unsupported and are never a pass"]


# --------------------------------------------------------------------------- メモリの見張り (既定で有効)
#
# 明示の上限 (max_tensor_elements) を渡さない実行では、テンソルを読む前に、その測定に要るメモリを要素数から見積もり、
# 使えるメモリ (MemAvailable と cgroup の残り) の MEMORY_GUARD_FRACTION に収まらないテンソルを読まずに飛ばす (OS に
# プロセスごと止められて何も残らないより、そのテンソルを「比べていない」と記録して先へ進む方がよい)。枠はワーカーの
# 数で割らず、全ワーカーで 1 つの枠を分け合う (``kbi.core.memguard.SharedBudget``): 走っているテンソルは自分の
# 見積もりを予約し、ほかのテンソルと並べて収まらないテンソルは、走っているテンソルが終わるまで来た順に待つ。飛ばす
# のは、ほかに何も走っていない状態で使えるメモリを測り直しても収まらないテンソルだけ (1 本だけで流しても収まらない
# テンソル)。だから飛ばす・飛ばさないはワーカーの数によらない (ワーカーが 1 つのときは、テンソルごとにその時点の
# 使えるメモリと比べるだけになる)。飛ばしたテンソルは上限で飛ばしたものと同じく理由つきの未対応 (pass にならない)。
# 何も飛ばさなかった実行のレポートは、見張りの無い実行と同じバイト (見張りの記録は飛ばしたときと、使えるメモリを
# 読めなかったときだけ足す)。見積もりは目安で、外れることがある (README の「メモリ」の節の値)。

MEMORY_GUARD_FRACTION = _memguard.GUARD_FRACTION
# 1 要素あたりの見積もり (バイト)。README の測定の目安: スペクトル比を行列全体で計算する経路は約 110、部分ごとに
# 計算する経路 (とスペクトル比を計算しない実行) は約 22、EXL3 は約 11〜16 の上の側
MEMORY_BYTES_PER_ELEMENT = {"whole_spectral": 110, "other": 22, "exl3": 16}
# フル精度側が複数のとき、元どうしの比べで全部の元の値を同時に持つ分 (元 1 つあたり、1 要素あたりのバイト)
MEMORY_BYTES_PER_ELEMENT_PER_SOURCE = 16
MEMORY_GUARD_RULE = (
    "without an explicit max_tensor_elements, the memory a tensor needs is estimated from its number of elements before "
    "it is read (bytes_per_element by path; with several full-precision sources, at least "
    f"{MEMORY_BYTES_PER_ELEMENT_PER_SOURCE} bytes per element per source), and a tensor whose estimate exceeds the "
    f"budget ({MEMORY_GUARD_FRACTION:g} of the memory available, measured while no other tensor is in progress) is "
    "not read and not compared: its row is unsupported with a reason and skipped_memory, it counts in "
    "counts.unsupported and fails the default rule allow_unsupported = false, and with allow_unsupported = true it "
    "stays uncovered (not judged, which is not a pass); with several workers the tensors in progress share that one "
    "budget (each reserves its estimate, and a tensor that does not fit beside the others waits, in order of arrival, "
    "until they finish), so a tensor is skipped only when it would not fit even on its own and what is skipped does "
    "not depend on the number of workers; the estimate is a rough guide and the result depends on the machine and "
    "its load at the time")
MEMORY_GUARD_NOT_APPLIED = ("the available memory could not be read on this machine, so the memory guard did not "
                            "work for at least one tensor")
MEMORY_SKIPPED_UNIT = "tensors skipped (memory guard)"     # allow_unsupported = true のときの被覆の単位


def _cgroup_headroom() -> int | None:
    """この処理の cgroup (v2) のメモリの残り (``kbi.core.memguard.cgroup_headroom``。shape と共通の部品)。"""
    return _memguard.cgroup_headroom()


def _available_memory_bytes() -> int | None:
    """いま使えるメモリ (バイト。``kbi.core.memguard.available_memory_bytes``。shape と共通の部品)。読めなければ None
    (見張りは働かない)。"""
    return _memguard.available_memory_bytes(_cgroup_headroom)


def _memory_path(full: _Source, fn, kind: str, spectral: bool, spectral_max_elems: int) -> str:
    shape = full.shape(fn)
    if kind == "exl3":
        return "exl3"
    if spectral and len(shape) <= 2 and _n_elements(shape) <= spectral_max_elems:
        return "whole_spectral"
    return "other"


class MemoryGuard:
    """テンソルを読む前の見積もりと、使えるメモリとの比べ (MEMORY_GUARD_RULE)。``available`` は使えるメモリを返す
    関数 (既定 ``_available_memory_bytes``。単体テストで小さい値に差し替える)。

    ``enter`` / ``release`` (か ``reserve``) が実行で使う入口で、全ワーカーで 1 つの枠を分け合う
    (``kbi.core.memguard.SharedBudget``。枠の測り方と待ち方はそちらのコメント)。``check`` は予約をしない素の比べ
    (そのテンソル 1 本を、いまの使えるメモリと比べる)。``workers`` は記録のためだけに持ち、枠の計算には使わない。"""

    def __init__(self, workers: int = 1, available: Callable[[], int | None] | None = None):
        self.workers = max(1, int(workers))
        self._available = available
        self._unreadable = False
        self._shared = _memguard.SharedBudget(self.available, MEMORY_GUARD_FRACTION)

    @property
    def unreadable(self) -> bool:
        """使えるメモリを読めなかった (見張りが働かなかった) ことがあるか。"""
        return self._unreadable or self._shared.unreadable

    def available(self) -> int | None:
        f = self._available or _available_memory_bytes
        return f()

    def estimate(self, full: _Source, fn, kind: str, spectral: bool, spectral_max_elems: int,
                 n_sources: int = 1, n_elements: int | None = None) -> dict:
        """読む前の見積もり (要素数・経路・1 要素あたりのバイト数・見積もったバイト数)。"""
        n = _n_elements(full.shape(fn)) if n_elements is None else n_elements
        path = _memory_path(full, fn, kind, spectral, spectral_max_elems)
        bpe = MEMORY_BYTES_PER_ELEMENT[path]
        if n_sources > 1:
            bpe = max(bpe, MEMORY_BYTES_PER_ELEMENT_PER_SOURCE * n_sources)
        return {"n_elements": n, "path": path, "bytes_per_element": bpe, "estimated_bytes": n * bpe}

    def check(self, full: _Source, fn, kind: str, spectral: bool, spectral_max_elems: int,
              n_sources: int = 1, n_elements: int | None = None) -> dict | None:
        """予約をしない比べ: このテンソル 1 本が、いまの使えるメモリの枠に収まらなければ記録 (skipped_memory の中身)
        を返す。収まる・使えるメモリを読めないなら None。"""
        e = self.estimate(full, fn, kind, spectral, spectral_max_elems, n_sources, n_elements)
        avail = self.available()
        if avail is None:
            self._unreadable = True
            return None
        budget = int(avail * MEMORY_GUARD_FRACTION)
        if e["estimated_bytes"] <= budget:
            return None
        return {**e, "available_bytes": int(avail), "budget_bytes": budget}

    def enter(self, full: _Source, fn, kind: str, spectral: bool, spectral_max_elems: int,
              n_sources: int = 1, n_elements: int | None = None) -> tuple[int, dict | None]:
        """テンソルを始める。(予約したバイト数, 飛ばす記録) を返す。枠が空くまで待つことがある。飛ばす記録が None
        なら進み、終わったら (例外で終わっても) ``release(予約したバイト数)`` を呼ぶ。飛ばす記録があるときは読まずに
        飛ばし、``release`` は呼ばない (記録の ``available_bytes``・``budget_bytes`` は、ほかに何も走っていない
        状態で測った値)。"""
        e = self.estimate(full, fn, kind, spectral, spectral_max_elems, n_sources, n_elements)
        held, refused = self._shared.acquire(e["estimated_bytes"])
        return held, (None if refused is None else {**e, **refused})

    def release(self, held: int) -> None:
        self._shared.release(held)

    @contextlib.contextmanager
    def reserve(self, full: _Source, fn, kind: str, spectral: bool, spectral_max_elems: int,
                n_sources: int = 1, n_elements: int | None = None):
        """``enter`` と ``release`` を対にする (with の中身が飛ばす記録か None。None のときだけ予約を持っている)。"""
        held, m = self.enter(full, fn, kind, spectral, spectral_max_elems, n_sources, n_elements)
        if m is not None:
            yield m
            return
        try:
            yield None
        finally:
            self.release(held)

    def abort(self) -> None:
        """実行が止められた: 枠が空くのを待っているテンソルを起こして、測り始めさせない
        (``kbi.core.memguard.GuardAborted``)。"""
        self._shared.abort()


def _gb(b: int) -> str:
    return f"{b / 1e9:.1f} GB"


def _memory_skipped_reason(m: dict) -> str:
    return (f"not checked: the estimated memory for this tensor ({_gb(m['estimated_bytes'])}, {m['n_elements']} "
            f"elements x {m['bytes_per_element']} bytes) exceeds the memory budget ({_gb(m['budget_bytes'])} = "
            f"{MEMORY_GUARD_FRACTION:g} of {_gb(m['available_bytes'])} available with no other tensor in progress); "
            "the tensor was not read (memory guard)")


def _memory_skipped_row(full: _Source, fn, quant: _Source, qn, tr, m: dict) -> dict:
    row = {"tensor": fn, "quant_tensor": qn, "shape": list(full.shape(fn)),
           "full_dtype": full.dtype(fn), "quant_dtype": quant.dtype(qn), "transform": tr}
    if full.derived and (fn, qn) in full.derived:
        row["mapping"] = full.derived[(fn, qn)]
    row.update({"kind": "unsupported", "reason": _memory_skipped_reason(m), "skipped_memory": m})
    return row


def _mem_skipped(r: dict) -> bool:
    return "skipped_memory" in r


def _memory_skipped_summary(rows: list) -> dict:
    """results.skipped_memory (見張りで飛ばしたテンソルがあるときだけ)。"""
    sk = sorted((r for r in rows if _mem_skipped(r)), key=lambda r: r["tensor"])
    return {"n_tensors": len(sk), "n_elements": sum(r["skipped_memory"]["n_elements"] for r in sk),
            "tensors": [{"tensor": r["tensor"], **{k: r["skipped_memory"][k] for k in
                                                  ("n_elements", "estimated_bytes", "budget_bytes")}}
                        for r in sk[:MAX_LISTED]],
            "rule": MEMORY_GUARD_RULE}


def _memory_skipped_verdict_notes(rows: list) -> list:
    sk = sorted((r for r in rows if _mem_skipped(r)), key=lambda r: r["tensor"])
    if not sk:
        return []
    return [f"{len(sk)} tensor(s) with {sum(r['skipped_memory']['n_elements'] for r in sk)} elements in all were "
            "skipped because their estimated memory exceeds what was available (memory guard; e.g. "
            + ", ".join(r["tensor"] for r in sk[:3])
            + "; results.skipped_memory); they were not checked, count as unsupported and are never a pass"]


# --------------------------------------------------------------------------- 知らない dtype・量子化済みのフル精度側
#
# どちらも、当てはまる行があるときだけレポートに足す (当てはまらない入力のレポートは変わらない)。

UNKNOWN_DTYPE_RULE = (
    "a safetensors tensor whose dtype this version does not know is never read as values: when both sides have the "
    "same unknown dtype and shape, their bytes are compared by sha256 (identical bytes count as an identical "
    "unquantized tensor; different bytes make the row unsupported with a reason), and otherwise the row is unsupported "
    "with a reason; an unsupported row counts in counts.unsupported and fails the default rule allow_unsupported = "
    "false; for an unknown dtype the header check 'byte range = number of elements x element size' cannot be done "
    "(inputs.*.unknown_dtype)")
FULL_SIDE_QUANTIZED_RULE = (
    "a tensor whose full-precision side is itself quantized (an FP8 or 8-bit integer weight with a scale tensor beside "
    "it, or an F8_E8M0 tensor) is not measured as if its stored codes were full-precision values: its row is "
    "unsupported with a reason and full_side_quantized, it counts in counts.unsupported and fails the default rule "
    "allow_unsupported = false; the exceptions are a quantized-side tensor of the same dtype (compared as stored, by "
    "sha256 and then code by code) and the layout that the NVFP4 format dequantizes (params.nvfp4.full_side_dequant); "
    "scales stored as F8_E8M0 exponents are not converted to values")


def _unknown_dtypes(full: _Source, fn, quant: _Source, qn) -> dict | None:
    """この版が知らない dtype (safetensors の側だけ。{"full": dtype, "quant": dtype} のうち当てはまる側)。無ければ None。"""
    out = {}
    for side, src, n in (("full", full, fn), ("quant", quant, qn)):
        if src.kind == "safetensors" and src.dtype(n) not in _io.DTYPE_SIZE:
            out[side] = src.dtype(n)
    return out or None


def _unknown_dtype_row(full: _Source, fn, quant: _Source, qn, tr, unk: dict) -> dict:
    """知らない dtype のテンソルの行 (UNKNOWN_DTYPE_RULE)。値は読まない。"""
    row = {"tensor": fn, "quant_tensor": qn, "shape": list(full.shape(fn)),
           "full_dtype": full.dtype(fn), "quant_dtype": quant.dtype(qn), "transform": tr}
    if full.derived and (fn, qn) in full.derived:
        row["mapping"] = full.derived[(fn, qn)]
    names = ", ".join(sorted(set(unk.values())))
    if (full.kind == quant.kind == "safetensors" and full.dtype(fn) == quant.dtype(qn)
            and full.shape(fn) == quant.shape(qn) and tr is None):
        hf, hq = _io.tensor_sha256(full._info(fn)), _io.tensor_sha256(quant.st[qn])
        if hf == hq:
            row.update({"kind": "unquantized", "method": "sha256", "sha256_full": hf, "sha256_quant": hq,
                        "identical": True, "unknown_dtype": unk})
            return row
        row.update({"kind": "unsupported",
                    "reason": f"not analyzed: dtype {names} is not known to this version; the bytes of the two sides "
                              "were compared by sha256 and differ, and the values were not read",
                    "unknown_dtype": unk, "sha256_full": hf, "sha256_quant": hq, "bytes_identical": False})
        return row
    row.update({"kind": "unsupported",
                "reason": f"not analyzed: dtype {names} is not known to this version; the values were not read and "
                          "the two sides were not compared",
                "unknown_dtype": unk})
    return row


def _full_side_quantized(full: _Source, fn) -> dict | None:
    """フル精度側の fn がそれ自体量子化されているなら、その型とスケールの名前 (FULL_SIDE_QUANTIZED_RULE)。ヘッダだけを見る。"""
    if full.kind != "safetensors" or fn not in full.st:
        return None
    fq = _nvfp4._full_side_quantized(full, fn)
    if fq is None and full.st[fn].dtype == "F8_E8M0":
        fq = {"dtype": "F8_E8M0", "scales": []}
    return fq


def _full_side_quantized_reason(fq: dict) -> str:
    sc = (" with scale tensor(s) " + ", ".join(fq["scales"])) if fq.get("scales") else ""
    return (f"not compared: the full-precision side of this tensor is itself quantized ({fq['dtype']}{sc}), so its "
            "stored codes are not full-precision values and measuring against them would give meaningless numbers; "
            "give the full-precision original as the full side (scales stored as F8_E8M0 exponents are not converted "
            "to values)")


def check_tensor(full: _Source, fn, quant: _Source, qn, tr, spectral: bool = True,
                 spectral_max_elems: int = SPECTRAL_MAX_ELEMS, requant: bool = True,
                 spectral_device: str | None = None, dequant_unquantized: bool = False,
                 max_tensor_elements: int | None = None, memory_guard: MemoryGuard | None = None) -> dict:
    if max_tensor_elements is not None:         # 上限を超えるテンソルは読まない (MAX_TENSOR_ELEMENTS_RULE)
        n_ = _n_elements(full.shape(fn))
        if n_ > max_tensor_elements:
            return _skipped_row(full, fn, quant, qn, tr, n_, max_tensor_elements)
    unk_ = _unknown_dtypes(full, fn, quant, qn)
    if unk_ is not None:                        # 知らない dtype は値を読まない (UNKNOWN_DTYPE_RULE)
        return _unknown_dtype_row(full, fn, quant, qn, tr, unk_)
    kind = _quant_kind(full, fn, quant, qn)
    if memory_guard is None:
        return _measure_tensor(full, fn, quant, qn, tr, kind, spectral, spectral_max_elems, requant,
                               spectral_device, dequant_unquantized)
    # 収まらないと見積もったテンソルは読まない (MEMORY_GUARD_RULE)。進むときは見積もりを予約し、終わったら
    # (例外で終わっても) 返す
    with memory_guard.reserve(full, fn, kind, spectral, spectral_max_elems) as m_:
        if m_ is not None:
            return _memory_skipped_row(full, fn, quant, qn, tr, m_)
        return _measure_tensor(full, fn, quant, qn, tr, kind, spectral, spectral_max_elems, requant,
                               spectral_device, dequant_unquantized)


def _measure_tensor(full: _Source, fn, quant: _Source, qn, tr, kind: str, spectral: bool,
                    spectral_max_elems: int, requant: bool, spectral_device: str | None,
                    dequant_unquantized: bool) -> dict:
    """``check_tensor`` の本体 (上限・知らない dtype・メモリの見張りを通った後の 1 テンソルの測定)。"""
    row = {"tensor": fn, "quant_tensor": qn, "shape": list(full.shape(fn)),
           "full_dtype": full.dtype(fn), "quant_dtype": quant.dtype(qn), "transform": tr}
    if full.derived and (fn, qn) in full.derived:   # 形式が名前の規則で作った対応 (QuantFormat.derived_pairs)
        row["mapping"] = full.derived[(fn, qn)]
    if dequant_unquantized and tr is None:      # 量子化側に NVFP4 があるときだけ (呼び出し側が決める)
        lay = _dequant_layout_unquantized(full, fn, quant, qn)
        if lay is not None:
            grid, _ = _nvfp4.full_grid(full, fn, lay)
            if not grid["ok"]:                  # 粗い格子の元とは比べない (nvfp4.FULL_GRID_RULE。元の数によらない)
                row.update({"kind": "unsupported", "reason": _nvfp4.coarse_grid_reason(grid),
                            "full_side_dequant": {"layout": lay["kind"], "scale": lay["scale"], "block": lay["block"],
                                                  "result": _nvfp4.FULL_DEQUANT_RESULT, "grid": grid},
                            "full_side_grid_coarse": True})
                return row
            return _unquantized_row(row, _dequant_compare(full, fn, quant, qn, lay, grid))
    fmt = qf.get(kind) if kind in qf.quant_kinds() else None
    same = (fmt.shape_matches(full, fn, quant, qn) if fmt is not None
            else full.shape(fn) == quant.shape(qn))
    if not same and quant.kind == "gguf" and _length1_dims_only(full.shape(fn), quant.shape(qn), quant.dtype(qn)):
        # フル精度側の形に長さ 1 の次元を足しただけの GGUF のテンソルは、フル精度側の形として読んで比べる
        # (LENGTH1_DIMS_RULE。同じ形の入力や逆向きの組ではここに来ないので、その行は変わらない)。格納されていた形は
        # 行に残す
        row["length1_dims_ignored"] = {"quant_shape": list(quant.shape(qn))}
        quant = quant.with_shape(qn, full.shape(fn))
        same = True
    if not same:
        row.update({"kind": "shape_mismatch", "quant_shape": list(quant.shape(qn))})
        return row
    if full.valueless(fn):                      # 変換が合成するテンソルで、規則の値が読めなかったもの (SYNTHESIZED_RULE)
        return _synthesized_uniform_row(row, quant, qn)
    # フル精度側がそれ自体量子化されているテンソルは、格納された符号を値として測らない (FULL_SIDE_QUANTIZED_RULE)。
    # 量子化側が同じ dtype なら格納のまま比べ、NVFP4 は形式の側で復元するか理由つきの未対応にする
    # (EXL3 も形式の側が同じ理由コード full_side_quantized の未対応にする)
    fq_ = _full_side_quantized(full, fn) if kind not in (_nvfp4.FORMAT.kind, "exl3") else None
    if fq_ is not None and (kind in qf.quant_kinds() or (
            kind == "unquantized" and not (quant.kind == "safetensors" and quant.dtype(qn) == full.dtype(fn)))):
        row.update({"kind": "unsupported", "reason": _full_side_quantized_reason(fq_), "full_side_quantized": fq_})
        return row
    if kind == "unquantized":
        return _unquantized_row(row, _exact_compare(full, fn, quant, qn, tr))
    if kind == "unsupported":
        row.update({"kind": "unsupported",
                    "reason": f"dequantization or step definition not available for "
                              f"{quant.dtype(qn)}"})
        return row
    X = full.load_float(fn)
    if not qf.get(kind).checks_full_finite:
        nf = qf.full_nonfinite(X)
        if nf is not None:                      # 有限でない値のあるフル精度側とは比べない (FULL_NONFINITE_RULE)
            row.update({"kind": "unsupported", "reason": qf.full_nonfinite_reason(nf), "full_side_nonfinite": nf})
            return row
    n_el = int(X.size)
    # 行列全体で計算できる (2 次元以下で要素数が上限以内) か、部分ごとに計算するか
    whole = spectral and X.ndim <= 2 and n_el <= spectral_max_elems
    pieces = spectral and not whole
    want = whole
    row["kind"] = kind
    out = qf.get(kind).measure(qf.MeasureContext(full, fn, quant, qn, tr, X, want, pieces, requant, row,
                                                 spectral_device, spectral_max_elems))
    if out is None:                             # 形式の側で行を確定した (未対応など)
        return row
    X, D, N, NI, mk, align = out
    if not spectral:
        row["spectral"] = {"computed": False, "reason": "disabled"}
    elif whole:
        row["spectral"] = spectral_metrics(D, N, NI, spectral_device)
    else:
        row["spectral"] = piecewise_spectral(mk, X.shape, spectral_max_elems, align,
                                             spectral_device)
    return row


# 変換が合成するテンソルで、規則の値 (config.json の値) が読めず、全要素が同じことだけを確かめた行の理由
SYNTH_UNCHECKED_REASON = (
    "not compared: this tensor is synthesized by the GGUF converter from a value of the full-precision side's "
    "config.json, which could not be read (results.rows[].mapping.check); only that all its elements are equal was "
    "checked (results.rows[].synthesized_check), which is not a pass")


# allow_unsupported = true のときの被覆の単位: 変換が合成するテンソルで、規則の値が読めず照合できなかったもの
SYNTH_UNCHECKED_UNIT = "synthesized tensors (value not read)"


def _synth_unchecked(r: dict) -> bool:
    """変換が合成するテンソルで、規則の値が読めず全要素が同じことだけを確かめた未対応の行か。"""
    return r.get("kind") == "unsupported" and "synthesized_check" in r


# 同じく、変換が合成するテンソルが、値を復元できない型で格納されていて照合できなかったもの
SYNTH_UNREADABLE_UNIT = "synthesized tensors (stored in a type that cannot be read)"


def _synth_unreadable(r: dict) -> bool:
    """変換が合成するテンソルで、格納の型のために値を比べられなかった未対応の行か (上限・メモリの見張りで飛ばした行は別)。"""
    return (r.get("kind") == "unsupported" and isinstance(r.get("mapping"), dict)
            and r["mapping"].get("rule") == _gar.SYNTH_MAPPING_RULE
            and not (_synth_unchecked(r) or _skipped(r) or _mem_skipped(r)))


def _synth_unchecked_verdict_notes(rows: list) -> list:
    """照合できなかった合成のテンソル (規則の値が読めない・格納の型が読めない) があるときの verdict の注記 (該当があるときだけ)。"""
    out = []
    un = sorted(r["tensor"] for r in rows if _synth_unreadable(r))
    if un:
        out = [f"{len(un)} tensor(s) synthesized by the GGUF converter (e.g. {', '.join(un[:3])}) are stored in a type whose "
               "values this version cannot read, so they were not compared with the value of the conversion rule; they "
               "count as unsupported and are never a pass"]
    sy = sorted(r["tensor"] for r in rows if _synth_unchecked(r))
    if not sy:
        return out
    return out + [f"{len(sy)} tensor(s) synthesized by the GGUF converter (e.g. {', '.join(sy[:3])}) were not compared with the "
            "value of the conversion rule, because that value could not be read from the full-precision side's "
            "config.json; only that all their elements are equal was checked (results.rows[].synthesized_check, "
            "results.summary.synthesized.value_not_read); they count as unsupported and are never a pass"]


def _synthesized_uniform_row(row: dict, quant: _Source, qn) -> dict:
    """変換が合成するテンソルで、規則の値が読めなかったものの行: 量子化側の全要素が同じかだけを確かめる。同じなら理由つきの
    未対応 (照合できていないので合格にしない)、違えば量子化されていないテンソルの不一致と同じに数える (最初の要素と違う
    要素の数。値に NaN・inf があれば quant_side_nonfinite)。"""
    Y = quant.load_float(qn).astype(np.float64).reshape(-1)
    nf = qf.full_nonfinite(Y)
    first = float(Y[0]) if Y.size else float("nan")
    n = int(np.count_nonzero(~((np.isnan(Y) & math.isnan(first)) | (Y == first))))
    if n == 0 and nf is None:
        row.update({"kind": "unsupported", "reason": SYNTH_UNCHECKED_REASON,
                    "synthesized_check": {"all_elements_equal": True, "value": first}})
        return row
    row.update({"kind": "unquantized", "method": "values (all elements equal; no reference value)",
                "identical": False, "values_identical": False, "n_unequal": n,
                "synthesized_check": {"all_elements_equal": False,
                                      "first_value": first if math.isfinite(first) else None}})
    if nf is not None:
        row["quant_side_nonfinite"] = nf
    return row


def _source_values(src: _Source, fn, quant: _Source, qn, dequant_unquantized: bool = False):
    """元どうしの比較に使う値 (その元でのテンソルの種別の形式が比べる値)、精度の型の名前、格子の間隔、量子化済みの元の
    格子の条件の照合 (``nvfp4.FULL_GRID_RULE``。復元する元だけ。ほかは None)。"""
    kind = _quant_kind(src, fn, quant, qn)
    if kind == _nvfp4.FORMAT.kind:
        return _nvfp4.FORMAT.full_values_grid(src, fn)
    if kind in qf.quant_kinds():
        return (*qf.get(kind).full_values(src, fn), None)
    if dequant_unquantized and _dequant_layout_unquantized(src, fn, quant, qn) is not None:
        return _nvfp4.FORMAT.full_values_grid(src, fn)
    return src.load_float(fn), src.dtype(fn), None, None


def check_tensor_multi(fulls: list, fn, quant: _Source, qn, cands: list, spectral: bool = True,
                       spectral_max_elems: int = SPECTRAL_MAX_ELEMS, requant: bool = True,
                       spectral_device: str | None = None, dequant_unquantized: bool = False,
                       max_tensor_elements: int | None = None, memory_guard: MemoryGuard | None = None) -> dict:
    """フル精度側が複数のときの 1 テンソル: 元ごとに丸ごと測り (``check_tensor``。元を混ぜない)、再現した最初の元の行を
    採る (``multisource.SELECTION_RULE``)。行に ``full_source`` (採った元、再現した元、ほかの元での要約、元どうしの違い)
    を足す。cands: そのテンソルを持つ元 [(番号, tr)] (渡した順)。

    max_tensor_elements: どれかの元での要素数が上限を超えるテンソルは、どの元も読まずに飛ばす (``full_source`` を
    付けない。元どうしの比べもしない。持っている元は ``skipped_too_large.available_on``)。飛ばした行の ``shape`` は
    最初の元の形で、``skipped_too_large.n_elements`` は元のうちの最大なので、元で形が違うと 2 つは合わないことがある。"""
    if max_tensor_elements is not None:
        n_ = max(_n_elements(fulls[k].shape(fn)) for k, _ in cands)
        if n_ > max_tensor_elements:
            k0, tr0 = cands[0]
            row = _skipped_row(fulls[k0], fn, quant, qn, tr0, n_, max_tensor_elements)
            row["skipped_too_large"]["available_on"] = [qms.label(k) for k, _ in cands]
            return row
    for k_, tr_ in cands:                       # 知らない dtype は、どの元でも値を読まない (元どうしの比べもしない)
        unk_ = _unknown_dtypes(fulls[k_], fn, quant, qn)
        if unk_ is not None:
            row = _unknown_dtype_row(fulls[k_], fn, quant, qn, tr_, unk_)
            row["unknown_dtype"] = {**unk_, "available_on": [qms.label(k) for k, _ in cands]}
            return row
    if memory_guard is None:
        return _measure_tensor_multi(fulls, fn, quant, qn, cands, spectral, spectral_max_elems, requant,
                                     spectral_device, dequant_unquantized)
    # 元のうち最大の形で、全部の元の分を見積もる (MEMORY_GUARD_RULE)。予約は元ごとの測定をまとめて 1 つ
    # (中の check_tensor には見張りを渡さないので、二重に予約しない・自分の予約を待たない)
    k0, tr0 = max(cands, key=lambda c: _n_elements(fulls[c[0]].shape(fn)))
    with memory_guard.reserve(fulls[k0], fn, _quant_kind(fulls[k0], fn, quant, qn), spectral, spectral_max_elems,
                              n_sources=len(cands)) as m_:
        if m_ is not None:
            row = _memory_skipped_row(fulls[cands[0][0]], fn, quant, qn, cands[0][1], m_)
            row["skipped_memory"]["available_on"] = [qms.label(k) for k, _ in cands]
            return row
        return _measure_tensor_multi(fulls, fn, quant, qn, cands, spectral, spectral_max_elems, requant,
                                     spectral_device, dequant_unquantized)


def _measure_tensor_multi(fulls: list, fn, quant: _Source, qn, cands: list, spectral: bool,
                          spectral_max_elems: int, requant: bool, spectral_device: str | None,
                          dequant_unquantized: bool) -> dict:
    """``check_tensor_multi`` の本体 (上限・知らない dtype・メモリの見張りを通った後)。"""
    rel = []
    deq: dict = {}                               # 元ごとに、量子化済みの値を復元して比べたか (元が 2 つ以上のとき)
    ks = [k for k, _ in cands]
    if len(ks) > 1 and not any(fulls[k].valueless(fn) for k in ks):    # 元どうしの違い (対応する全テンソルで。値だけを読む。
        # 値の読めない合成のテンソル (SYNTHESIZED_RULE) は比べない)
        vals = {}
        for k in ks:
            vals[k] = _source_values(fulls[k], fn, quant, qn, dequant_unquantized)
            deq[k] = vals[k][2] is not None
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                x = {"a": qms.label(a), "b": qms.label(b),
                     **qms.relate(vals[a][0], vals[b][0], vals[a][1], vals[b][1], vals[a][2], vals[b][2])}
                qms.apply_grid(x, {qms.label(k): vals[k][3] for k in (a, b)})
                rel.append(x)
        del vals
    measured = {}
    reproduced = []
    chosen = None
    for k, tr in cands:
        # どの元もスペクトル指標を含めて測る (宣言の中身の規則を全部の元に当てる。multisource.MEASUREMENT)
        r = check_tensor(fulls[k], fn, quant, qn, tr, spectral, spectral_max_elems, requant,
                         spectral_device, dequant_unquantized)
        ok = qms.row_reproduces(r, qf.quant_kinds())
        measured[k] = r
        if ok:
            reproduced.append(k)
            if chosen is None:
                chosen = k
    judged = [k for k in ks if measured[k].get("kind") not in ("unsupported", "shape_mismatch")
              and (measured[k].get("method_assessment") or {}).get("judged") is not False]
    # どれも再現しなければ、判定ありの最初の元 (判定なしの行は規則から外れるので、判定ありを採る方が厳しい側)
    sel = chosen if chosen is not None else (judged[0] if judged else ks[0])
    row = measured[sel]
    others = []
    for k in ks:
        if k == sel:
            continue
        others.append({"input": qms.label(k), "reproduces": k in reproduced, **qms.digest(measured[k])})
    row["full_source"] = {
        "input": qms.label(sel), "index": sel,
        "selected_by": ("first source on which the tensor reproduced" if chosen is not None else
                        "no source reproduced; the first source that has the tensor" if sel == ks[0] else
                        "no source reproduced; the first source on which the tensor is judged"),
        "agreement": qms.agreement(ks, reproduced),
        "available_on": [qms.label(k) for k in ks],
        "reproduced_on": [qms.label(k) for k in reproduced],
        "others": others,
        "relation": rel,
    }
    if deq.get(sel):
        row["full_source"]["dequantized"] = True     # 採った元は量子化済みの値を復元したもの
    return row


# --------------------------------------------------------------------------- summary

def _qtype(r: dict) -> str:
    """集計と宣言の型の単位: 形式が書いた型の名前 (quant_type。例 NVFP4) か、無ければ quant_dtype。"""
    return r.get("quant_type", r["quant_dtype"])


def _data_not_judged(r: dict) -> bool:
    """形式がデータから「判定しない」とした行 (method_assessment.judged が False)。"""
    return (r.get("method_assessment") or {}).get("judged", True) is False


def _summarize(rows: list, excluded: Callable[[dict], bool] | None = None) -> dict:
    """量子化の行の集計。excluded(r) が真の行は判定の対象から外し (判定なし)、末尾の not_judged に数える。"""
    excluded = excluded or _data_not_judged
    qall = [r for r in rows if r.get("kind") in qf.quant_kinds() and "stats" in r]
    q = [r for r in qall if not excluded(r)]
    nj = [r for r in qall if excluded(r)]
    # 量子化ステップ単位の偏差を持つ行 (要素ごとの丸めでない形式 (EXL3) の行は、偏差の集計に入れない。そのような行が
    # 無い入力では q と同じ)
    qs = [r for r in q if _has_steps(r)]
    tot = _Acc()
    by_type: dict = {}
    for r in qs:
        s = r["stats"]
        t = _qtype(r)
        bt = by_type.setdefault(t, {"n_tensors": 0, "n_elements": 0, "n_over_half": 0,
                                    "n_over_one": 0, "n_over_half_unexplained": 0,
                                    "n_code_mismatch": 0, "n_code_mismatch_unexplained": 0,
                                    "max_dev_steps": 0.0,
                                    "hist_dev_steps": {k: 0 for k in HIST_LABELS}})
        bt["n_tensors"] += 1
        for k in ("n_elements", "n_over_half", "n_over_one", "n_over_half_unexplained",
                  "n_code_mismatch", "n_code_mismatch_unexplained"):
            bt[k] += s.get(k, 0)
        bt["max_dev_steps"] = max(bt["max_dev_steps"], s["max_dev_steps"])
        for k, v in s["hist_dev_steps"].items():
            bt["hist_dev_steps"][k] += v
    for bt in by_type.values():
        bt["frac_over_half"] = bt["n_over_half"] / bt["n_elements"] if bt["n_elements"] else None
    agg = {k: sum(r["stats"].get(k, 0) for r in qs) for k in
           ("n_elements", "n_over_half", "n_over_one", "n_over_half_at_range_limit",
            "n_over_half_beyond_scale_rounding", "n_over_half_unexplained", "n_code_mismatch",
            "n_code_mismatch_unexplained", "n_zero_step_nonzero", "n_nonfinite")}
    agg["frac_over_half"] = agg["n_over_half"] / agg["n_elements"] if agg["n_elements"] else None
    agg["max_dev_steps"] = max((r["stats"]["max_dev_steps"] for r in qs), default=None)
    agg["max_dev_tensor"] = max(qs, key=lambda r: (r["stats"]["max_dev_steps"], r["tensor"]))[
        "tensor"] if qs else None
    agg["hist_dev_steps"] = {k: sum(r["stats"]["hist_dev_steps"][k] for r in qs)
                             for k in HIST_LABELS}
    per_tensor_frac = sorted(r["stats"]["frac_over_half"] or 0.0 for r in qs)

    def pct(v, p):
        if not v:
            return None
        return v[min(len(v) - 1, int(round(p * (len(v) - 1))))]
    agg["per_tensor_frac_over_half"] = {"min": pct(per_tensor_frac, 0), "p50": pct(per_tensor_frac, .5),
                                        "p90": pct(per_tensor_frac, .9), "max": pct(per_tensor_frac, 1)}
    over = sorted((r for r in qs if r["stats"]["n_over_half"] > 0),
                  key=lambda r: (-r["stats"]["n_over_half"], r["tensor"]))
    unexpl = sorted((r for r in qs if r["stats"]["n_over_half_unexplained"] > 0),
                    key=lambda r: (-r["stats"]["n_over_half_unexplained"], r["tensor"]))
    spec = [r for r in q if r.get("spectral", {}).get("computed") and
            r["spectral"].get("ratio") is not None]
    spec_missing = sorted((r["tensor"], (r.get("spectral") or {}).get("reason", "missing"))
                          for r in q if r not in spec)
    ratios = sorted(r["spectral"]["ratio"] for r in spec)
    rss = sorted(r["spectral"]["ratio_stored_scale"] for r in spec
                 if r["spectral"].get("ratio_stored_scale") is not None)
    exc = sorted(r["spectral"]["excess_ratio_stored_scale"] for r in spec
                 if r["spectral"].get("excess_ratio_stored_scale") is not None)
    top_ratio = sorted(spec, key=lambda r: (-r["spectral"]["ratio"], r["tensor"]))[:20]
    unq = [r for r in rows if r.get("kind") == "unquantized"]
    unq_diff = sorted(r["tensor"] for r in unq if not (r.get("identical") or r.get("values_identical")))
    rq = [r for r in q if "requant" in r]
    rq_att = [r for r in rq if r["requant"].get("attempted")]

    def reproduced(r):
        x = r["requant"]
        return bool(x.get("bytes_identical") or x.get("reproduced"))
    reasons: dict = {}
    for r in rq:
        if not r["requant"].get("attempted"):
            reasons[r["requant"]["reason"]] = reasons.get(r["requant"]["reason"], 0) + 1
    out = {
        "aggregate": agg,
        "by_quant_dtype": dict(sorted(by_type.items())),
        "tensors_with_over_half": {"count": len(over),
                                   "names": [r["tensor"] for r in over],
                                   "top": [{"tensor": r["tensor"],
                                            "n_over_half": r["stats"]["n_over_half"],
                                            "frac_over_half": r["stats"]["frac_over_half"],
                                            "n_over_one": r["stats"]["n_over_one"],
                                            "max_dev_steps": r["stats"]["max_dev_steps"]}
                                           for r in over[:MAX_LISTED]]},
        "tensors_with_unexplained": {"count": len(unexpl),
                                     "names": [r["tensor"] for r in unexpl]},
        "spectral": {"n_computed": len(spec),
                     "n_not_computed": len(spec_missing),
                     "not_computed": [{"tensor": t, "reason": why}
                                      for t, why in spec_missing[:MAX_LISTED]],
                     "n_pieces_computed": sum(1 for r in spec if r["spectral"].get("pieces")),
                     "ratio": {"min": pct(ratios, 0), "p50": pct(ratios, .5),
                               "p90": pct(ratios, .9), "max": pct(ratios, 1)},
                     "ratio_stored_scale": {"min": pct(rss, 0), "p50": pct(rss, .5),
                                            "p90": pct(rss, .9), "max": pct(rss, 1)},
                     "excess_ratio_stored_scale": {"min": pct(exc, 0), "p50": pct(exc, .5),
                                                   "p90": pct(exc, .9), "max": pct(exc, 1)},
                     "top_ratio": [{"tensor": r["tensor"], "ratio": r["spectral"]["ratio"],
                                    "ratio_stored_scale": r["spectral"].get("ratio_stored_scale")}
                                   for r in top_ratio]},
        "blocks": _block_summary(q),
        "unquantized": {"count": len(unq), "n_identical": len(unq) - len(unq_diff),
                        "n_differ": len(unq_diff), "differ": unq_diff[:MAX_LISTED]},
        "requant": {"n_attempted": len(rq_att),
                    "n_reproduced": sum(1 for r in rq_att if reproduced(r)),
                    "n_not_reproduced": sum(1 for r in rq_att if not reproduced(r)),
                    "not_reproduced": sorted(r["tensor"] for r in rq_att if not reproduced(r))[:MAX_LISTED],
                    "not_attempted_reasons": dict(sorted(reasons.items())),
                    "no_guarantee": {
                        "count": sum(1 for r in rq if not r["requant"].get("attempted")),
                        "by_quant_dtype": _count_by(
                            _qtype(r) for r in rq if not r["requant"].get("attempted")),
                        "note": "these tensors could not be re-quantized by kbi (e.g. K-quants with "
                                "an importance matrix); there is no requantization guarantee for "
                                "them, only the step / error statistics"}},
    }
    bm = _spectral_by_metric(spec)
    if bm is not None:                          # 定義の違う比 (GGUF の IQ 系) の行があるときだけ。無い入力は変わらない
        out["spectral"]["by_metric"] = bm
        cb = {r["tensor"] for r in spec if _codebook_row(r)}
        for e in out["spectral"]["top_ratio"]:
            e["metric"] = "codebook" if e["tensor"] in cb else "default"
    kzt = _k_zero_step_totals(q)
    if kzt is not None:                         # K 系の step 0 の小ブロックに違いがあった行があるときだけ (K_ZERO_STEP_RULE)
        out["k_zero_step"] = kzt
    tcs = _transform_choice_summary(rows)
    if tcs is not None:                         # 並べ替えの有無をデータから選んだ行があるときだけ (TRANSFORM_CHOICE_RULE)
        out["transform_choice"] = tcs
    l1 = _length1_dims_summary(rows)
    if l1 is not None:                          # 長さ 1 の次元を除いて比べた行があるときだけ (LENGTH1_DIMS_RULE)
        out["length1_dims_ignored"] = l1
    ns = _norm_shift_summary(rows)
    if ns is not None:                          # 規則で決まった値を norm に足して比べた行があるときだけ (NORM_SHIFT_RULE)
        out["norm_shift"] = ns
    sy = _synthesized_summary(rows)
    if sy is not None:                          # 変換が合成するテンソルの行があるときだけ (SYNTHESIZED_RULE)
        out["synthesized"] = sy
    if nj:                                      # 判定なしの行があったときだけ出す
        out["not_judged"] = {
            "count": len(nj),
            "by_quant_type": _count_by(_qtype(r) for r in nj),
            "tensors": sorted(r["tensor"] for r in nj)[:MAX_LISTED],
            "by_assessment": _count_by((r.get("method_assessment") or {}).get("assessment", "declared")
                                       for r in nj),
            "note": "these tensors are excluded from every rule and their quantization type is "
                    "reported as uncovered, so the verdict cannot be pass; not judged is neither a "
                    "pass nor a fail (see results.rows[].method_assessment); counted from the data; when the "
                    "declaration states rounding_of_full_weights, declaration_check.not_judged_tensors has "
                    "the count used for the verdict"}
    return out


def _has_steps(r: dict) -> bool:
    """行が量子化ステップ単位の偏差を持つか (要素ごとの丸めでない形式 (EXL3) の行は ``stats.not_applicable`` に
    "dev_steps" を書き、持たない)。"""
    return "dev_steps" not in (r["stats"].get("not_applicable") or ())


def _count_by(it) -> dict:
    out: dict = {}
    for k in it:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _codebook_row(r: dict) -> bool:
    return (r.get("scheme") or {}).get("format") == _codebook.FORMAT_NAME


def _spectral_by_metric(spec: list) -> dict | None:
    """スペクトル比の定義ごとの本数と範囲。GGUF の IQ 系の行 (符号を入れ替えた誤差との比) があるときだけ。"""
    cb = [r["spectral"]["ratio"] for r in spec if _codebook_row(r)]
    if not cb:
        return None
    other = [r["spectral"]["ratio"] for r in spec if not _codebook_row(r)]

    def rng(v):
        return {"n": len(v), "min": min(v) if v else None, "max": max(v) if v else None}
    return {"codebook": {**rng(cb), "metric": _codebook.SPECTRAL_METRIC},
            "default": {**rng(other), "metric": "params.spectral.ratio (sigma1(D) / sigma1(Nind)), or the ratio "
                                                "defined in the params of the format of the row"},
            "rule": "summary.spectral.ratio and top_ratio mix both definitions; top_ratio[].metric says which "
                    "applies; one declared spectral_ratio_max applies to both"}


def _block_summary(q: list) -> dict:
    """量子化型ごとのブロック統計の集約 (min / max と度数、テンソルの相対誤差の範囲)。"""
    by: dict = {}
    for r in q:
        t = _qtype(r)
        s = r["stats"]
        e = by.setdefault(t, {"n_tensors": 0, "n_tensors_without_blocks": 0, "n_blocks": 0,
                              "n_expected_step_zero": 0,
                              "step_ratio": {"min": None, "max": None, "min_tensor": None,
                                             "max_tensor": None,
                                             "hist": {k: 0 for k in RATIO_LABELS}},
                              "clipped_per_block": {"max": 0, "max_tensor": None,
                                                    "n_blocks_with_clipped": 0},
                              "block_rel_error": {"max": None, "max_tensor": None,
                                                  "hist": {k: 0 for k in REL_LABELS}},
                              "offset_dev_steps_max": None,
                              "tensor_rel_error": {"min": None, "max": None, "max_tensor": None}})
        e["n_tensors"] += 1
        tre = s.get("tensor_rel_error")
        if tre is not None:
            tr_ = e["tensor_rel_error"]
            if tr_["min"] is None or tre < tr_["min"]:
                tr_["min"] = tre
            if tr_["max"] is None or tre > tr_["max"]:
                tr_["max"], tr_["max_tensor"] = tre, r["tensor"]
        b = s.get("blocks")
        if not b:
            e["n_tensors_without_blocks"] += 1
            continue
        e["n_blocks"] += b["n_blocks"]
        e["n_expected_step_zero"] += b["n_expected_step_zero"]
        if b.get("n_zero_step_explained"):     # K 系の説明できた step 0 の小ブロック (あるときだけ。K_ZERO_STEP_RULE)
            e["n_zero_step_explained"] = e.get("n_zero_step_explained", 0) + b["n_zero_step_explained"]
        sr = b["step_ratio"]
        if sr["min"] is not None and (e["step_ratio"]["min"] is None
                                      or sr["min"] < e["step_ratio"]["min"]):
            e["step_ratio"]["min"], e["step_ratio"]["min_tensor"] = sr["min"], r["tensor"]
        if sr["max"] is not None and (e["step_ratio"]["max"] is None
                                      or sr["max"] > e["step_ratio"]["max"]):
            e["step_ratio"]["max"], e["step_ratio"]["max_tensor"] = sr["max"], r["tensor"]
        for k, v in sr["hist"].items():
            e["step_ratio"]["hist"][k] += v
        cp = b["clipped_per_block"]
        if e["clipped_per_block"]["max_tensor"] is None or cp["max"] > e["clipped_per_block"]["max"]:
            e["clipped_per_block"]["max"], e["clipped_per_block"]["max_tensor"] = cp["max"], r["tensor"]
        e["clipped_per_block"]["n_blocks_with_clipped"] += cp["n_blocks_with_clipped"]
        br_ = b["block_rel_error"]
        if br_["max"] is not None and (e["block_rel_error"]["max"] is None
                                       or br_["max"] > e["block_rel_error"]["max"]):
            e["block_rel_error"]["max"], e["block_rel_error"]["max_tensor"] = br_["max"], r["tensor"]
        for k, v in br_["hist"].items():
            e["block_rel_error"]["hist"][k] += v
        od = b.get("offset_dev_steps_max")
        if od is not None:
            e["offset_dev_steps_max"] = od if e["offset_dev_steps_max"] is None else max(
                e["offset_dev_steps_max"], od)
    return {"by_quant_dtype": dict(sorted(by.items()))}


# 宣言しなかった場合に fail 側で適用する既定 (明示的に許可すれば外せる)。符号の規則 (説明できない 0.5 超・
# 説明できない符号不一致) も既定 0 (中身の規則だが、既定なので「宣言した規則」には数えない)
DEFAULTS = {"unquantized_identical": True, "allow_unmatched": False, "allow_unsupported": False,
            "allow_activation_scales": False, "require_requant_reproduced": True,
            "max_n_over_half_unexplained": 0, "max_n_code_mismatch_unexplained": 0}
# 方式の申告 (規則ではない。量子化版が量子化前の重みの最近接丸めかどうか)
METHOD_KEY = "rounding_of_full_weights"
# フル精度側を複数渡したときだけの規則: 元どうしの違いが「同じ重みの丸め・変換の違い」の範囲を超えるテンソルがあれば
# fail (既定)。true で外す。元が 1 つのときは既定・未宣言の一覧に出さない (従来のレポートのバイトを変えない)
SOURCES_KEY = "allow_inconsistent_sources"
# 判定の対象になる項目 (undeclared の一覧に使う。方式の申告は、方式を判定する形式のテンソルがあったときだけ、
# 元どうしの規則は、フル精度側を複数渡したときだけ足す)
JUDGED_KEYS = sorted(declare_sections.QUANTSTATIC_KEYS - {METHOD_KEY, SOURCES_KEY})
CONTENT_KEYS = declare_sections.QUANTSTATIC_CONTENT
# 再量子化の保証が無い型で必須の中身の規則 (step 比の範囲と、相対誤差の上限のどちらか)
NO_GUARANTEE_REQUIRED = ("step_ratio_range", ("max_block_rel_error", "max_tensor_rel_error"))
# require_requant_reproduced: false を宣言したとき、再量子化を試みて再現しなかったテンソルがあれば、再量子化の保証の
# 無い型と同じに扱う (NO_GUARANTEE_REQUIRED が要る) 形式 (notes がこの宣言を案内する形式)
REQUANT_OFF_NEEDS_STATS = ("nvfp4",)


def _limit_for(spec_val, qtype):
    """数値か {量子化型: 値} の宣言から、その型の値を取り出す (無ければ None)。"""
    if isinstance(spec_val, dict):
        return spec_val.get(qtype)
    return spec_val


def _type_total(key, r):
    """妥当範囲の判定に使う総数 (切り詰め件数: ブロックの要素数)。"""
    if key == "max_clipped_per_block":
        return (r["stats"].get("blocks") or {}).get("block_elems")
    return None


def _per_type_rule(rule, key, spec, q_rows, getter, cmp):
    """量子化型ごとの上限 (数値か {型: 値}) を全量子化テンソルに当てる。値を取れないテンソル
    (ブロック統計が無い等) と、宣言に型が無いものは失敗として数える。値が妥当範囲の外の型は照合するが
    被覆に数えない (空疎。declare.PLAUSIBLE)。"""
    sv = spec[key]
    fails, n, cov, vac = [], 0, set(), {}
    for r in q_rows:
        t = _qtype(r)
        lim = _limit_for(sv, t)
        n += 1
        v = getter(r)
        why = declare.vacuous_reason(f"quantstatic.{key}", lim, _type_total(key, r))
        if why:
            vac.setdefault(t, f"{t}: {why}")
        if lim is None:
            fails.append({"tensor": r["tensor"], "quant_dtype": t,
                          "reason": "no limit declared for this quantization type"})
        elif v is None:
            fails.append({"tensor": r["tensor"], "quant_dtype": t,
                          "reason": "not evaluable", "detail": r["stats"].get("blocks_note")})
        else:
            if not why:
                cov.add(t)
            if not cmp(v, lim):
                fails.append({"tensor": r["tensor"], "quant_dtype": t, "observed": v,
                              "declared": lim})
    rule(key, not fails, sv, {"n_failed": len(fails), "failures": fails[:MAX_LISTED]},
         n_checked=n, covers=cov, vacuous=vac)


def _declared_types(sv) -> set | None:
    """{型: 値} の宣言が触れる型 (数値 / 範囲なら None = 全型)。"""
    return set(sv) if isinstance(sv, dict) else None


def _alt_rows(q_rows: list) -> list:
    """採った行のほかの元での測定値 (``full_source.others[].rule_values``) を、宣言の中身の規則に当てる行の形にする。
    テンソルの名前に元の識別を添える。ほかの元で量子化の行として測れなかったものは含めない。"""
    out = []
    for r in q_rows:
        for o in (r.get("full_source") or {}).get("others") or ():
            rv = o.get("rule_values")
            if rv is None or o.get("kind") not in qf.quant_kinds():
                continue
            x = {"tensor": f"{r['tensor']} ({o['input']})", "kind": o["kind"], "quant_dtype": r["quant_dtype"],
                 "stats": {"tensor_rel_error": rv.get("tensor_rel_error"),
                           "frac_over_half": rv.get("frac_over_half")},
                 "spectral": dict(rv.get("spectral") or {})}
            if "quant_type" in r:
                x["quant_type"] = r["quant_type"]
            if rv.get("blocks"):
                x["stats"]["blocks"] = rv["blocks"]
            out.append(x)
    return out


def _source_inconsistent(r: dict) -> bool:
    """フル精度側が複数のとき、そのテンソルが元どうしで整合しないか、1 つの元にしか無いか。"""
    fs = r.get("full_source")
    if not fs:
        return False
    rel = fs.get("relation") or []
    return not rel or any(not x.get("within") for x in rel)


def _source_grid_coarse(r: dict) -> bool:
    """フル精度側が複数のとき、そのテンソルに格子の条件を満たさず比べなかった元があるか (relation[].coarse_grid)。"""
    return any(x.get("coarse_grid") for x in (r.get("full_source") or {}).get("relation") or ())


def _inconsistent_what(n: int, k: int, units: str = "") -> str:
    """元どうしの整合の規則で数えたテンソルの文。k: そのうち格子の条件を満たさない元があって比べなかったもの (差の
    大きさによらない。あるときだけ書く。無ければ従来の文)。"""
    if not k:
        return (f"{n} tensor(s){units} differ between the full-precision sources beyond a different rounding of the "
                "same weights or are in only one of them")
    return (f"{n} tensor(s){units} differ between the full-precision sources beyond a different rounding of the same "
            f"weights, are in only one of them, or have a source that was not compared (of these, {k} have a source "
            "that is itself quantized and does not meet the grid rule, full_sources.consistency.grid_rule, so that "
            "source was not compared with the others whatever the size of the difference; "
            "results.rows[].full_source.relation[].coarse_grid)")


def _inconsistent_unit(r: dict) -> str:
    """元どうしの整合の規則で数えた行の被覆の単位。形式が型の名前 (quant_type) を書いた行は、未対応 (どの元でも測れ
    なかった) でもその型に数える。"""
    if r.get("quant_type"):
        return r["quant_type"]
    return _qtype(r) if r.get("kind") in qf.quant_kinds() and "stats" in r else "unquantized tensors"


def _grid_unit(r: dict) -> str:
    """フル精度側の格子が粗くて比べなかった行の被覆の単位 (量子化の型か、量子化されていないテンソル)。"""
    return r.get("quant_type") or "unquantized tensors"


def _row_full_grid(r: dict) -> dict | None:
    """行のフル精度側の格子の条件の照合 (復元して比べた・比べなかった行だけ。量子化の行は scheme の下)。"""
    fsd = r.get("full_side_dequant") or (r.get("scheme") or {}).get("full_side_dequant") or {}
    return fsd.get("grid")


def _grid_verdict_notes(rows: list) -> list:
    """フル精度側の格子が粗くて比べなかったテンソルがあるときの verdict の注記 (該当があるときだけ)。"""
    out = []
    n = sum(1 for r in rows if qms.grid_coarse(r))
    if n:
        out.append(f"{n} tensor(s) were not compared with their full-precision side, which is FP8 with block scales on a "
                   "grid coarser than the grid rule or with a block scale that is not finite and positive "
                   "(params.nvfp4.full_side_dequant.grid_rule; results.rows[].full_side_grid_coarse); "
                   "they count as unsupported, even when the weights are benign")
    # 採った行のフル精度側 (FP8) に全符号が 0 のブロックがあり、ほかの元と比べていないとき (verdict は変えない)
    z = [g["n_blocks_all_zero"] for r in rows if not qms.grid_coarse(r)
         and not (r.get("full_source") or {}).get("relation")
         for g in (_row_full_grid(r),) if g and g.get("n_blocks_all_zero")]
    if z:
        out.append(f"{len(z)} tensor(s) have, on the full-precision side taken (FP8 with block scales), {sum(z)} block(s) "
                   "whose codes are all zero (full_side_dequant.grid.n_blocks_all_zero in the rows); there the block "
                   "scale does not change the values, so a zero weight and a weight that the scale rounded to zero "
                   "cannot be told apart from this source alone; giving an unquantized version of the weights as "
                   "another full-precision source (--full-alt) compares them")
    return out


def _full_nonfinite(r: dict) -> bool:
    """採った元で、フル精度側に有限でない値があって比べなかった行か (``measure.FULL_NONFINITE_RULE``)。"""
    return bool(r.get("full_side_nonfinite"))


def _nonfinite_on_sources(r: dict) -> list:
    """そのテンソルの、有限でない値を持つフル精度側の元ごとの数 [(元の識別か None, {"n_nan", "n_inf"})] (採った元と、フル精度
    側が複数のときのほかの元)。"""
    out = []
    fs = r.get("full_source") or {}
    if _full_nonfinite(r):
        out.append((fs.get("input"), r["full_side_nonfinite"]))
    for o in fs.get("others") or ():
        if o.get("full_side_nonfinite"):
            out.append((o.get("input"), o["full_side_nonfinite"]))
    return out


def _nonfinite_verdict_notes(rows: list) -> list:
    """フル精度側に有限でない値があって比べなかったテンソルがあるときの verdict の注記 (該当があるときだけ)。"""
    n = sum(1 for r in rows if _full_nonfinite(r))
    if not n:
        return []
    return [f"{n} tensor(s) were not compared with their full-precision side, which has values that are not finite "
            "(NaN or inf; results.rows[].full_side_nonfinite, finding full_side_nonfinite); they count as unsupported "
            "and are never a pass"]


def _subnormal_scale_rows(rows: list) -> list:
    """F16 のスケールが正規数でないブロックを持つ量子化の行 (stats.subnormal_scale がある行。GGUF の Q8_0 / Q4_0 /
    Q5_0 / Q4_1 / Q5_1 だけ。``quantformats.measure.SUBNORMAL_SCALE_RULE``)。"""
    return [r for r in rows if (r.get("stats") or {}).get("subnormal_scale")]


def _subnormal_verdict_notes(rows: list) -> list:
    """正規数でない F16 のスケールの幅で初めて説明できた要素があり、そのテンソルのバイト一致を再量子化で確かめていない
    (試みていない、または試みて再現しなかった) ときの verdict の注記 (該当があるときだけ)。再量子化してバイトが一致
    すれば、その幅の余地は残らない。再現しなかったテンソルは宣言で require_requant_reproduced を外したときに判定に
    残りうるので、試みていないものと同じに知らせる (文は、試みていないものだけのときは従来のまま)。"""
    names, n_tried = [], 0
    for r in _subnormal_scale_rows(rows):
        s = r["stats"]["subnormal_scale"]
        if not (s["n_over_half_explained"] or s["n_code_mismatch_explained"]):
            continue
        x = r.get("requant") or {}
        if x.get("attempted") and (x.get("bytes_identical") or x.get("reproduced")):
            continue
        names.append(r["tensor"])
        n_tried += bool(x.get("attempted"))
    if not names:
        return []
    if not n_tried:
        how = "were not re-quantized, so nothing checked those blocks byte for byte"
    elif n_tried == len(names):
        how = ("were re-quantized without reproducing the bytes (results.rows[].requant), so nothing confirmed "
               "those blocks byte for byte")
    else:
        how = (f"were not re-quantized or ({n_tried} of them) were re-quantized without reproducing the bytes "
               "(results.rows[].requant), so nothing confirmed those blocks byte for byte")
    return [f"{len(names)} tensor(s) have elements explained only by the tolerance for F16 scales below the smallest "
            "normal (subnormal or 0; params.subnormal_scale, results.rows[].stats.subnormal_scale) and " + how
            + "; there the rules on over-half elements and "
            "code mismatches allow an error wider than for a normal scale by up to 3.8e-6 per element (Q8_0; less "
            "for the other types) (e.g. "
            f"{', '.join(names[:3])})"]


def _k_zero_step_rows(rows: list) -> list:
    """K 系の格納 step 0 の小ブロックに値の違いがあった行 (stats.k_zero_step がある行。
    ``quantformats.measure.K_ZERO_STEP_RULE``)。"""
    return [r for r in rows if (r.get("stats") or {}).get("k_zero_step")]


def _k_zero_step_totals(rows: list) -> dict | None:
    """stats.k_zero_step がある行の合計 (無ければ None)。説明できた要素 (超ブロックの最大の step が 0 の所を含む)、
    統計から外した小ブロック、1 本のテンソルでの割合の最大 (外した小ブロック ÷ 小ブロック、説明できた要素 ÷ 要素。
    同じ値はテンソル名の順で先のもの)。判定には使わない (``quantformats.measure.K_ZERO_STEP_RULE``)。"""
    kr = _k_zero_step_rows(rows)
    if not kr:
        return None
    tot = {"n_tensors": len(kr), "n_tensors_explained": 0, "n_nonzero_error": 0, "n_elements_explained": 0,
           "n_subblocks_explained": 0,
           "max_frac_subblocks_explained": {"frac": None, "tensor": None},
           "max_frac_elements_explained": {"frac": None, "tensor": None}}

    def top(key, frac, name):
        m = tot[key]
        if m["frac"] is None or frac > m["frac"] or (frac == m["frac"] and name < m["tensor"]):
            m["frac"], m["tensor"] = frac, name
    for r in kr:
        s = r["stats"]
        k = s["k_zero_step"]
        ne = k["n_explained"] + k["zero_superblock"]["n_explained"]
        nsb = k["n_subblocks_explained"]
        tot["n_nonzero_error"] += k["n_nonzero_error"] + k["zero_superblock"]["n_nonzero_error"]
        tot["n_elements_explained"] += ne
        tot["n_subblocks_explained"] += nsb
        if ne or nsb:
            tot["n_tensors_explained"] += 1
        nb = (s.get("blocks") or {}).get("n_blocks")
        if nb:
            top("max_frac_subblocks_explained", nsb / nb, r["tensor"])
        if s.get("n_elements"):
            top("max_frac_elements_explained", ne / s["n_elements"], r["tensor"])
    return tot


def _k_zero_step_verdict_notes(rows: list) -> list:
    """K 系の格納 step 0 の小ブロックの幅で説明できた要素か、統計から外した小ブロックがあるときの verdict の注記
    (該当があるときだけ)。量 (説明できた要素の数、外した小ブロックの数、1 本のテンソルでの外した割合の最大) を書く。
    K 系は再量子化しないので、そのブロックをバイトで確かめたものは無い。判定は変えない。"""
    names = []
    for r in _k_zero_step_rows(rows):
        k = r["stats"]["k_zero_step"]
        if k["n_explained"] or k["zero_superblock"]["n_explained"] or k["n_subblocks_explained"]:
            names.append(r["tensor"])
    if not names:
        return []
    tot = _k_zero_step_totals(rows)
    mx = tot["max_frac_subblocks_explained"]
    share = (f", at most {100 * mx['frac']:.3g}% of the sub-blocks of one tensor ({mx['tensor']})"
             if tot["n_subblocks_explained"] and mx["frac"] is not None else "")
    n_small = sum((r["stats"]["k_zero_step"].get("subnormal_rounding") or {}).get("n_explained", 0)
                  for r in _k_zero_step_rows(rows))
    small = ("; in super-blocks whose stored d or dmin is in the F16 subnormal range (largest step under "
             "SC*2^-14, or largest |offset| under SCMIN*2^-14; a condition on the stored scales, not on the size of "
             "the values, so for Q4_K, Q5_K and Q6_K it includes weights of ordinary size) the bound also gains an "
             "absolute amount for the F16 rounding of d and dmin, at most 7.46e-8 (Q3_K) to 2.37e-6 (Q5_K) per "
             f"element, and {n_small} of the explained element(s) needed it "
             "(results.rows[].stats.k_zero_step.subnormal_rounding)"
             if n_small else "")
    return [f"{len(names)} tensor(s) have elements in K-quant sub-blocks with a stored step of 0 that were explained "
            "only by the bound for such sub-blocks (params.k_zero_step, results.rows[].stats.k_zero_step): "
            f"{tot['n_elements_explained']} element(s) explained and {tot['n_subblocks_explained']} sub-block(s) "
            f"left out of step_ratio and block_rel_error (results.rows[].stats.blocks.n_zero_step_explained){share} "
            "(summary.k_zero_step has the totals); "
            "K-quants are not re-quantized, so nothing checked those blocks byte for byte; there each element may "
            "lie anywhere within w*U + m of the stored offset: w*U is 0.078 to 0.254 times the largest step of its "
            "super-block (by type), m (types with a minimum) is 1/30 (Q2_K) or 1/126 (Q4_K, Q5_K) of the largest "
            "stored |offset| of the super-block and is not limited by the steps, and where the largest step is 0 "
            "the bound is 1.79e-6 to 1.26e-4 (by type) plus m; the largest step is limited by the upper end of the "
            f"declared step_ratio_range, not by the half-step check, and the bound grows in proportion to it{small} "
            f"(e.g. {', '.join(names[:3])})"]


# attn_q / attn_k の行の並べ替え (llama の permute) の有無は、テンソルごとにデータから選ぶ (io_gguf_ext.choose_transform。
# 二乗誤差の小さい側、同点は expected)。expected は構造の名前だけから決めた変換の既定で、構造がどちらの並びを求めるかは
# 確かめない。選んだ結果の集計 (summary.transform_choice) と注記は表示だけで、判定には使わない
TRANSFORM_CHOICE_RULE = (
    "for attn_q / attn_k the row permutation (llama permute) is chosen per tensor from the data: the arrangement "
    "whose values are closer to the quantized side (on a tie, expected); expected is the converter's default for "
    "the architecture name only; which arrangement the architecture needs is not checked here, and the choice does "
    "not change the verdict (results.rows[].transform_choice); counted over the rows where a choice was recorded "
    "(n_tensors); tensors not compared (shape mismatch, values that are not finite on the full-precision side) are "
    "not counted; a row whose squared error for either arrangement is not finite could not be chosen from the data "
    "and is counted only in n_undetermined, not in n_permuted, n_not_permuted, n_differs_from_expected or mixed; "
    "differs_from_expected lists the first 50 names, n_differs_from_expected has the full count")


def _transform_choice_rows(rows: list) -> list:
    """並べ替えの有無をデータから選んだ行 (行の上に transform_choice の記録がある行。量子化された型・F16 の格子・
    量子化されていない行で同じ)。"""
    return [r for r in rows if isinstance(r.get("transform_choice"), dict)]


def _transform_choice_determined(r: dict) -> bool:
    """並べ替えあり / なしの二乗誤差がどちらも有限な行 (選んだ結果がデータで決まった行)。有限でない値があると両方 NaN
    や inf になり、choose_transform は expected によらない側や同点の側を採るので、選べなかった行として別に数える
    (記録に undetermined がある行。その欄の無い記録も二乗誤差で見分ける)。"""
    if "undetermined" in r["transform_choice"]:
        return False
    e = r["transform_choice"].get("sq_error") or {}
    vals = [e.get("permuted"), e.get("not_permuted")]
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in vals)


# 構造ごとの変換規則 (gguf_arch_rules) が attn_q / attn_k を必ず並べ替えると定めている構造で、並べ替えなしの方が量子化側に
# 近い行。規則の名前 (宣言のキーではない。該当の行があるときだけ規則の一覧に出て、必ず fail)
ROW_ORDER_RULE = "converter_row_order"
ROW_ORDER_NOTE = ("the conversion rule of this architecture (mapping.arch_rules.qk_permute) always reorders the rows; these "
                  "values are not in that order")


def _mark_row_order(rows: list, arch) -> None:
    """並べ替えの有無が変換規則で決まっている構造で、選んだ並びが規則と違う行に印 (transform_choice.against_rule) を付ける。
    該当の無い行・規則の無い構造では何も足さない。"""
    rule = _gar.rule_for(arch)
    if rule is None or not rule.qk_permute:
        return
    for r in _transform_choice_rows(rows):
        tc = r["transform_choice"]
        if _transform_choice_determined(r) and tc["chosen"] != tc["expected"]:
            tc["against_rule"] = ROW_ORDER_NOTE


def _against_row_order(rows: list) -> list:
    return sorted(r["tensor"] for r in _transform_choice_rows(rows) if "against_rule" in r["transform_choice"])


def _transform_choice_summary(rows: list) -> dict | None:
    """transform_choice のある行の集計 (無ければ None)。選べなかった行 (二乗誤差が有限でない。n_undetermined) を除いて、
    選んだ並び (permuted / not_permuted) の本数、expected と違った本数と名前 (先頭 MAX_LISTED 本。全数は
    n_differs_from_expected)、選んだ並びがテンソルで割れているか (mixed)。"""
    tc = _transform_choice_rows(rows)
    if not tc:
        return None
    det = [r for r in tc if _transform_choice_determined(r)]
    n_p = sum(1 for r in det if r["transform_choice"]["chosen"] == "permuted")
    diff = sorted(r["tensor"] for r in det if r["transform_choice"]["chosen"] != r["transform_choice"]["expected"])
    out = {"n_tensors": len(tc), "n_permuted": n_p, "n_not_permuted": len(det) - n_p,
           "n_undetermined": len(tc) - len(det),
           "mixed": 0 < n_p < len(det),
           "n_differs_from_expected": len(diff), "differs_from_expected": diff[:MAX_LISTED],
           "rule": TRANSFORM_CHOICE_RULE}
    against = _against_row_order(rows)
    if against:                                 # 変換規則が定める並びと違う行があるときだけ (ROW_ORDER_RULE)
        out["against_rule"] = {"n_tensors": len(against), "tensors": against[:MAX_LISTED],
                               "rule": ROW_ORDER_NOTE + f"; unlike the choice for other architectures, this fails the rule "
                                                        f"{ROW_ORDER_RULE} whatever the declaration"}
    return out


def _length1_dims_summary(rows: list) -> dict | None:
    """長さ 1 の次元を除いて比べた行 (``length1_dims_ignored``) の集計 (無ければ None)。本数、名前 (先頭 MAX_LISTED 本)、
    格納されていた次元の数ごとの本数。"""
    l1 = sorted((r for r in rows if "length1_dims_ignored" in r), key=lambda r: r["tensor"])
    if not l1:
        return None
    return {"n_tensors": len(l1), "tensors": [r["tensor"] for r in l1[:MAX_LISTED]],
            "by_stored_ndim": _count_by(str(len(r["length1_dims_ignored"]["quant_shape"])) for r in l1),
            "rule": LENGTH1_DIMS_RULE}


def _norm_shift_summary(rows: list) -> dict | None:
    """規則で決まった値を norm に足して比べた行 (行の transform の op が norm_shift) の集計 (無ければ None)。"""
    ns = sorted((r for r in rows if isinstance(r.get("transform"), dict) and r["transform"].get("op") == "norm_shift"),
                key=lambda r: r["tensor"])
    if not ns:
        return None
    unq = [r for r in ns if r.get("kind") == "unquantized"]
    return {"n_tensors": len(ns), "tensors": [r["tensor"] for r in ns[:MAX_LISTED]],
            "add": sorted({r["transform"]["add"] for r in ns}),
            "n_unquantized": len(unq),
            "n_identical": sum(1 for r in unq if r.get("identical") or r.get("values_identical")),
            "counting": "n_identical counts, among the n_unquantized rows compared as unquantized values, those whose "
                        "values are identical after the shift; rows stored in a quantized or F16 type are measured "
                        "like other quantized tensors (results.rows[]) and are in n_tensors only",
            "rule": _gar.NORM_SHIFT_RULE}


def _synthesized_summary(rows: list) -> dict | None:
    """変換が合成するテンソル (行の mapping が gguf_arch_rules の合成の記録) の集計 (無ければ None)。値が規則の値と一致した
    本数、違った本数と名前、規則の値が読めず全要素が同じことだけを確かめた本数 (未対応)。"""
    sy = sorted((r for r in rows if isinstance(r.get("mapping"), dict)
                 and r["mapping"].get("rule") == _gar.SYNTH_MAPPING_RULE), key=lambda r: r["tensor"])
    if not sy:
        return None
    unq = [r for r in sy if r.get("kind") == "unquantized"]
    differ = [r["tensor"] for r in unq if not (r.get("identical") or r.get("values_identical"))]
    unchecked = [r["tensor"] for r in sy if r.get("kind") == "unsupported" and "synthesized_check" in r]
    return {"n_tensors": len(sy), "n_identical": len(unq) - len(differ), "n_differ": len(differ),
            "differ": differ[:MAX_LISTED], "n_value_not_read": len(unchecked),
            "value_not_read": unchecked[:MAX_LISTED],
            "n_other": len(sy) - len(unq) - len(unchecked), "rule": _gar.SYNTHESIZED_RULE}


def _transform_choice_verdict_notes(rows: list) -> list:
    """選んだ並びが expected と違う行があるか、テンソルで割れているときの verdict の注記 (該当があるときだけ 1 行)。
    判定は変えない (expected は構造の名前だけから決めていて、名前が同じでも並べ替えない変換がありうるため)。並びが
    変換規則で決まっている構造だけは別で、違えば規則 ``ROW_ORDER_RULE`` で fail になる。"""
    s = _transform_choice_summary(rows)
    if s is None or not (s["n_differs_from_expected"] or s["mixed"]):
        return []
    parts = []
    if s["n_differs_from_expected"]:
        names = s["differs_from_expected"][:3]
        parts.append(f"of the {s['n_tensors']} attn_q / attn_k tensor(s) whose row-permutation choice is recorded, "
                     f"{s['n_differs_from_expected']} were closer to the quantized side in the arrangement other than "
                     f"the converter's default for the architecture name (e.g. {', '.join(names)})")
    if s["mixed"]:
        parts.append(f"the chosen arrangement differs between tensors of this file ({s['n_permuted']} permuted, "
                     f"{s['n_not_permuted']} not permuted)")
    if "against_rule" in s:
        return ["; ".join(parts) + f"; {ROW_ORDER_NOTE}, so a runtime that follows the rule computes something else with "
                f"them; with a declaration they fail the rule {ROW_ORDER_RULE}, whatever is declared "
                "(summary.transform_choice.against_rule)"]
    return ["; ".join(parts) + "; quant static does not check which arrangement the architecture needs, and this "
            "does not change the verdict; the effect on the computed outputs is seen with the behavioural "
            "cross-check (quantcross) (summary.transform_choice, results.rows[].transform_choice)"]


def _nonfinite_unit(r: dict) -> str:
    """有限でない値で数えた行の被覆の単位: 量子化されていないテンソル (比べた結果を unquantized_compare に残した行と、
    量子化側だけに有限でない値がある量子化されていない行) は "unquantized tensors"、ほかは量子化の型。"""
    if "unquantized_compare" in r or r.get("kind") == "unquantized":
        return "unquantized tensors"
    return _qtype(r)


# 量子化側の有限でない値の規則の名前 (宣言の鍵ではない。該当の行があるときだけ規則の一覧に出て、必ず fail)
QUANT_FINITE_RULE = "quant_side_finite"
# 変換が config.json から計算して書くテンソルの値が、式の値と違うときの規則 (宣言のキーではない。どの宣言でもゆるめられない)
CONVERTER_RULE = "converter_tensors_match"


def _converter_differs(mapping: dict) -> list:
    """式の値と違うと分かった、変換が計算して書くテンソルの記録。"""
    return [t for t in (mapping.get("converter_tensors") or {}).get("tensors") or [] if t["status"] == "differs"]


def _quant_nonfinite_n(r: dict) -> int:
    """採った行の量子化側 (配布物) の有限でない値の数 (measure.QUANT_NONFINITE_RULE)。フル精度側が有限で比べた行だけ:
    量子化の行は stats.n_nonfinite (フル精度側は測る前に有限と確かめてある)、量子化されていない行と、復元値が有限でなくて
    未対応にした行 (EXL3) は行の quant_side_nonfinite。フル精度側に有限でない値があって比べなかった行は数えない
    (full_side_nonfinite が先)。"""
    if r.get("full_side_nonfinite"):
        return 0
    q = r.get("quant_side_nonfinite")
    if q:
        return int(q["n_nan"]) + int(q["n_inf"])
    if r.get("kind") in qf.quant_kinds() and "stats" in r:
        return int(r["stats"].get("n_nonfinite") or 0)
    return 0


def _quant_nonfinite_verdict_notes(rows: list) -> list:
    """量子化側に有限でない値があるテンソルがあるときの verdict の注記 (該当があるときだけ)。"""
    n = sum(1 for r in rows if _quant_nonfinite_n(r))
    if not n:
        return []
    return [f"{n} tensor(s) have values on the quantized side that are not finite (NaN or inf in the dequantized values, "
            "scales or unquantized tensors; finding quant_side_nonfinite); they fail the rule quant_side_finite whatever "
            "the declaration and are never a pass"]


STEP_RULES = ("max_n_over_half", "max_n_over_one", "max_n_over_half_unexplained", "max_n_code_mismatch",
              "max_n_code_mismatch_unexplained", "max_frac_over_half (per tensor)")
BLOCK_RULES = ("step_ratio_range", "max_clipped_per_block", "max_block_rel_error")


def _explain_not_evaluable(rules: list, n_nosteps: int, kinds=("exl3",)) -> None:
    """偏差・ブロックの規則が照合 0 件で「評価できない」の fail になったとき、要素ごとの丸めでない形式 (EXL3) や等間隔の
    ステップを持たない形式 (GGUF の IQ 系) の行があるなら、その理由を規則の結果に足す (fail は変えない)。kinds: その
    行の種別 (EXL3 だけのときの文は従来と同じ)。"""
    kinds = set(kinds)
    if kinds <= {"exl3"}:
        fmt = "format that does not round weights element by element (EXL3)"
    elif kinds <= {"codebook"}:
        fmt = "format without a uniform quantization step (GGUF IQ codebook types)"
    else:
        fmt = ("format that does not round weights element by element (EXL3) or has no uniform quantization step "
               "(GGUF IQ codebook types)")
    for r in rules:
        if not r.get("not_evaluable") or r["rule"] not in STEP_RULES + BLOCK_RULES:
            continue
        what = ("a quantization step per element" if r["rule"] in STEP_RULES else "a block scale")
        why = (f"nothing was checked: no quantized tensor here has {what}; {n_nosteps} quantized tensor(s) are of a "
               + fmt + ", for which steps, re-quantization and "
               "block statistics are not defined (results.rows[].stats.not_applicable)")
        r["not_evaluable_reason"] = why
        if r.get("failures") and "detail" not in r["failures"][0]:
            r["failures"][0] = {**r["failures"][0], "detail": why}


def _spectral_metric(r: dict):
    """行のスペクトル比の定義が再量子化との比と違う形式 (EXL3) なら、その名前 (ほかは None)。"""
    k = r.get("kind")
    return qf.get(k).spectral_metric if k in qf.quant_kinds() else None


def _record_spectral_metrics(rules: list, rows: list) -> None:
    """spectral_ratio_max の規則の結果に、定義の違う比に当てた行の記録を形式ごとに足す (該当があるときだけ)。"""
    rule_ = next((r for r in reversed(rules) if r["rule"] == "spectral_ratio_max"), None)
    if rule_ is None:
        return
    for f in qf.formats():
        if not f.spectral_metric:
            continue
        xs = [r for r in rows if r.get("kind") == f.kind]
        if not xs:
            continue
        vals = [(r.get("spectral") or {}).get("ratio") for r in xs if (r.get("spectral") or {}).get("computed")]
        vals = [v for v in vals if v is not None]
        rule_[f.results_key or f.kind] = {
            "n_checked": len(xs), "max": max(vals) if vals else None, "metric": f.spectral_metric,
            "applied_as": "an upper limit on this ratio: a tensor above it fails the rule; it does not cover the "
                          "type (" + f.kind + " has no pass criterion in this version)"}


def _declaration_check(decl: dict | None, results: dict, partial: dict | None = None) -> tuple:
    if not decl:
        return "not_judged", declare.no_declaration()
    if "quantstatic" not in decl:
        return "not_judged", declare.no_declaration("declaration has no 'quantstatic' section")
    spec = decl["quantstatic"]
    bad = sorted(set(spec) - DECL_KEYS)
    if bad:
        raise ValueError(f"unknown keys in quantstatic declaration: {bad}")
    fsrc = results.get("full_sources")          # フル精度側を複数渡したときだけある
    dflt = {**DEFAULTS, SOURCES_KEY: False} if fsrc is not None else DEFAULTS
    # 方式の申告 (rounding_of_full_weights): true = 量子化前の重みの最近接丸めだと申告 (データからの判定なしを
    # 使わない)、false = 丸めではないと申告 (その型の行を判定から外す)。無ければデータからの判定 (method_assessment.judged)
    ov = spec.get(METHOD_KEY)

    def excluded(r):
        v = _limit_for(ov, _qtype(r)) if ov is not None else None
        if v is True:
            return False
        if v is False:
            return True
        return _data_not_judged(r)
    summ = results["summary"] if ov is None else _summarize(results["rows"], excluded)
    agg = summ["aggregate"]
    rules = []
    q_all = [r for r in results["rows"] if r.get("kind") in qf.quant_kinds()
             and "stats" in r]
    q_rows = [r for r in q_all if not excluded(r)]
    nj_rows = [r for r in q_all if excluded(r)]
    types = sorted({_qtype(r) for r in q_rows})
    # 量子化ステップ単位の偏差を持つ型 (偏差の規則が被覆する型。要素ごとの丸めでない形式 (EXL3) の型は入らない。
    # そのような行が無い入力では types と同じ)
    step_types = sorted({_qtype(r) for r in q_rows if _has_steps(r)})
    scaled = [r for r in q_rows if r["kind"] not in qf.unscaled_kinds()]   # スケールを持つ量子化
    # フル精度側が複数のとき: 宣言の中身の規則 (テンソルごと) は、そのテンソルを持つほかの元での測定値にも当てる
    # (multisource.CONTENT_RULES_ON_ALL。バイトの再現は 1 つの元でよい)。元が 1 つなら空
    alt_rows = _alt_rows(q_rows) if fsrc is not None else []
    alt_scaled = [r for r in alt_rows if r["kind"] not in qf.unscaled_kinds()]

    def src_of(k):
        """宣言に無いか既定と同じ値なら default (既定の言い直し)、それ以外は declared。"""
        if k not in spec:
            return "default", False
        if k in dflt and spec[k] == dflt[k]:
            return "default", True
        return "declared", False

    relaxed = declare.relaxed_defaults(spec, dflt)
    relaxed_keys = {e["rule"] for e in relaxed}
    # 量子化の行がすべて判定なしのとき、量子化の行にかかる宣言の中身の規則は当てない (何も照合できないのは
    # 判定なしのためで、照合できない規則の fail にはしない)
    skip_q = not q_rows and bool(nj_rows)
    skipped: list = []

    def rule(name, ok, declared, observed, source=None, kind=None, n_checked=None, covers=None,
             key=None, vacuous=None):
        key = key or name
        if source is None:
            source, restated = src_of(key)
        else:
            restated = False
        r = {"rule": name, "ok": bool(ok), "declared": declared, "observed": observed,
             "source": source, "kind": kind or (declare.CONTENT if key in CONTENT_KEYS
                                                else declare.STRUCTURAL),
             "n_checked": len(q_rows) if n_checked is None else n_checked}
        if restated:
            r["restated"] = True
        if key in relaxed_keys and source == "declared":
            r["relaxed"] = True                  # 既定より緩い値: 中身の規則に数えない
        if covers is not None:
            r["covers"] = sorted(covers)
        if vacuous:
            declare.flag_vacuous(r, vacuous)
        if skip_q and r["kind"] == declare.CONTENT and r["source"] == "declared":
            skipped.append(name)
            return
        rules.append(r)

    def whole(key, value, total=None, units=None):
        """規則全体 (全型。units を渡せばその型) にかかる値の妥当性。空疎なら {型: 理由} (全型を空疎に)。"""
        why = declare.vacuous_reason(f"quantstatic.{key}", value, total) if key in spec else None
        return {t: why for t in (types if units is None else units)} if why else None

    def lim(k):
        return spec.get(k, dflt.get(k))
    # 偏差を持つ行の数 (偏差の規則の照合の数)。量子化の行がすべて偏差を持たない (EXL3 だけの) とき、宣言した偏差の
    # 規則は照合 0 件で、ブロックの規則と同じく「評価できない」の fail になる。偏差を持たない行が無い入力では従来と同じ
    n_step = sum(1 for r in q_rows if _has_steps(r))
    n_step_arg = n_step if n_step != len(q_rows) else None
    for k, field in (("max_n_over_half", "n_over_half"), ("max_n_over_one", "n_over_one"),
                     ("max_n_over_half_unexplained", "n_over_half_unexplained"),
                     ("max_n_code_mismatch", "n_code_mismatch"),
                     ("max_n_code_mismatch_unexplained", "n_code_mismatch_unexplained")):
        if lim(k) is None:
            continue
        vac = whole(k, lim(k), agg.get("n_elements"), step_types)
        rule(k, agg[field] <= lim(k), lim(k), agg[field], covers=set() if vac else set(step_types),
             vacuous=vac, n_checked=n_step_arg)
    if "max_frac_over_half" in spec:
        mx = agg["per_tensor_frac_over_half"]["max"]
        alt_f = [r["stats"]["frac_over_half"] for r in alt_rows if r["stats"].get("frac_over_half") is not None]
        if alt_f:
            mx = max([mx] + alt_f) if mx is not None else max(alt_f)
        vac = whole("max_frac_over_half", spec["max_frac_over_half"], units=step_types)
        ok_f = mx is not None and mx <= spec["max_frac_over_half"]
        if n_step_arg == 0 and mx is None:
            # 量子化の行がどれも偏差を持たない (EXL3 だけ): 照合 0 件。finalize の「評価できない」で fail にして印と理由を
            # 付ける (fail は従来と同じ。偏差を持たない行が無い入力では通らない)
            ok_f = True
        rule("max_frac_over_half (per tensor)", ok_f,
             spec["max_frac_over_half"], mx, key="max_frac_over_half",
             covers=set() if vac else set(step_types), vacuous=vac, n_checked=n_step_arg)
    if "spectral_ratio_max" in spec:
        th = spec["spectral_ratio_max"]
        vac = whole("spectral_ratio_max", th)
        fails, cov = [], set()
        for r in q_rows + alt_rows:
            sp = r.get("spectral") or {}
            v = sp.get("ratio") if sp.get("computed") else None
            sm = _spectral_metric(r)
            if v is None:
                fails.append({"tensor": r["tensor"], "reason": "not evaluable",
                              "detail": sp.get("reason")} | ({"metric": sm} if sm else {}))
            else:
                if not vac:
                    cov.add(_qtype(r))
                if not v <= th:
                    fails.append({"tensor": r["tensor"], "observed": v} | ({"metric": sm} if sm else {}))
        smax = summ["spectral"]["ratio"]["max"]
        alt_sp = [r["spectral"]["ratio"] for r in alt_rows if r["spectral"].get("computed")
                  and r["spectral"].get("ratio") is not None]
        if alt_sp:
            smax = max([smax] + alt_sp) if smax is not None else max(alt_sp)
        rule("spectral_ratio_max", not fails, th,
             {"max": smax, "n_failed": len(fails),
              "failures": fails[:MAX_LISTED]}, covers=cov,
             vacuous=vac, n_checked=len(q_rows) + len(alt_rows) if alt_rows else None)
        _record_spectral_metrics(rules, q_rows + alt_rows)

    def blocks(r):
        return r["stats"].get("blocks") or {}
    if "step_ratio_range" in spec:
        def in_range(v, lim_):
            lo, hi = lim_
            return lo <= v[0] and v[1] <= hi
        _per_type_rule(rule, "step_ratio_range", spec, scaled + alt_scaled,
                       lambda r: ((blocks(r).get("step_ratio") or {}).get("min"),
                                  (blocks(r).get("step_ratio") or {}).get("max"))
                       if blocks(r) and (blocks(r).get("step_ratio") or {}).get("min") is not None
                       and (blocks(r).get("step_ratio") or {}).get("max") is not None else None,
                       in_range)
    if "max_clipped_per_block" in spec:
        _per_type_rule(rule, "max_clipped_per_block", spec, scaled + alt_scaled,
                       lambda r: (blocks(r).get("clipped_per_block") or {}).get("max")
                       if blocks(r) else None, lambda v, t: v <= t)
    if "max_block_rel_error" in spec:
        _per_type_rule(rule, "max_block_rel_error", spec, scaled + alt_scaled,
                       lambda r: (blocks(r).get("block_rel_error") or {}).get("max")
                       if blocks(r) else None, lambda v, t: v <= t)
    if "max_tensor_rel_error" in spec:
        _per_type_rule(rule, "max_tensor_rel_error", spec, q_rows + alt_rows,
                       lambda r: r["stats"].get("tensor_rel_error"), lambda v, t: v <= t)
    # ---- 構造・安全網の規則 (fail 側の既定。宣言で明示的に許可しない限り適用)
    if lim("unquantized_identical") is True:
        n = summ["unquantized"]["n_differ"]
        rule("unquantized_identical", n == 0, True, n,
             n_checked=summ["unquantized"]["count"])
    if lim("allow_unmatched") is not True:
        c = results["counts"]
        n = c["unmatched_full"] + c["unmatched_quant"] + c.get("orphan_scale_tensors", 0)
        rule("allow_unmatched=false", n == 0, False,
             {"unmatched_full": c["unmatched_full"], "unmatched_quant": c["unmatched_quant"],
              "orphan_scale_tensors": c.get("orphan_scale_tensors", 0)}, key="allow_unmatched",
             n_checked=c["matched"])
    ctd = _converter_differs(results.get("mapping") or {})
    if ctd:
        # 変換が計算して書くテンソルの値が式の値と違う: allow_unmatched によらず fail。該当の無い入力の規則の一覧は変わらない
        rule(CONVERTER_RULE, False, True,
             {"n_tensors": len(ctd), "n_elements_differ": sum(t["n_differ"] for t in ctd),
              "tensors": [t["tensor"] for t in ctd]}, source="default",
             n_checked=len(results["mapping"]["converter_tensors"]["tensors"]))
    against = _against_row_order([r for r in results["rows"] if not excluded(r)])
    if against:
        # 変換規則が定める行の並びと違う attn_q / attn_k: どの宣言でも fail。該当の無い入力の規則の一覧は変わらない
        rule(ROW_ORDER_RULE, False, True, {"n_tensors": len(against), "tensors": against[:MAX_LISTED]}, source="default",
             n_checked=len(_transform_choice_rows(results["rows"])))
    if lim("allow_unsupported") is not True:
        n = results["counts"]["unsupported"]
        rule("allow_unsupported=false", n == 0, False, n, key="allow_unsupported")
    if lim("allow_activation_scales") is not True:
        n = results["counts"].get("activation_scale_tensors", 0)
        rule("allow_activation_scales=false", n == 0, False,
             {"count": n, "examples": (results.get("scale_tensors") or {}).get("activation", [])[
                 :MAX_LISTED]}, key="allow_activation_scales",
             n_checked=results["counts"]["quant_scale_tensors"])
    qnf = [r for r in results["rows"] if _quant_nonfinite_n(r)]
    if qnf:
        # 量子化側 (配布物) に有限でない値があるテンソル (measure.QUANT_NONFINITE_RULE): 宣言によらず fail。該当の無い入力の
        # 規則の一覧は変わらない
        rule(QUANT_FINITE_RULE, False, True,
             {"n_tensors": len(qnf), "n_values": sum(_quant_nonfinite_n(r) for r in qnf),
              "tensors": sorted(r["tensor"] for r in qnf)[:MAX_LISTED]},
             source="default", n_checked=len(results["rows"]))
    if fsrc is not None and lim(SOURCES_KEY) is not True:
        c = fsrc["consistency"]
        rule(f"{SOURCES_KEY}=false", c["n_tensors_beyond"] == 0 and c["n_tensors_not_compared"] == 0, False,
             {"n_tensors_beyond": c["n_tensors_beyond"], "tensors_beyond": c["tensors_beyond"],
              "n_tensors_not_compared": c["n_tensors_not_compared"], "not_compared": c["not_compared"],
              "thresholds": c["thresholds"]}, key=SOURCES_KEY,
             n_checked=c["n_tensors_compared"] + c["n_tensors_not_compared"])
    rq = summ["requant"]
    notes = []
    if lim("require_requant_reproduced") is True:
        rule("require_requant_reproduced", rq["n_not_reproduced"] == 0, True,
             {"n_attempted": rq["n_attempted"], "n_not_reproduced": rq["n_not_reproduced"],
              "not_reproduced": rq["not_reproduced"],
              "n_no_guarantee": rq["no_guarantee"]["count"]}, n_checked=rq["n_attempted"])
        if rq["n_attempted"] == 0:
            notes.append("require_requant_reproduced held vacuously: kbi re-quantized 0 tensors "
                         "(no tensor of a reproducible type), so it guarantees nothing here")
    # ---- 被覆: 量子化型ごとに宣言した中身の規則がかかっているか。再量子化の保証の無い型は
    # step_ratio_range と相対誤差の上限 (ブロックかテンソル) がその型に宣言されていること
    nog_types = sorted({_qtype(r) for r in q_rows if r["kind"] not in qf.unscaled_kinds()
                        and not (r.get("requant") or {}).get("attempted")})
    extra = {}
    for t in nog_types:
        missing, vacuous_only = [], False
        for need in NO_GUARANTEE_REQUIRED:
            keys = need if isinstance(need, tuple) else (need,)
            have = [k for k in keys if k in spec
                    and (_declared_types(spec[k]) is None or t in spec[k])]
            # 値が妥当範囲の外 (空疎) なら宣言していないのと同じ
            if not any(not declare.vacuous_reason(f"quantstatic.{k}", _limit_for(spec[k], t))
                       for k in have):
                missing.append(" or ".join(keys))
                vacuous_only = vacuous_only or bool(have)
        if missing:
            extra[t] = ("no requantization guarantee for this type and the declaration lacks "
                        + ", ".join(missing) + " for it"
                        + (" (a value outside the plausible range does not count)"
                           if vacuous_only else ""))

    def lacking(t):
        """その型に NO_GUARANTEE_REQUIRED の規則が宣言されていなければ、足りないものの文 (足りていれば None。上の
        再量子化の保証の無い型と同じ判定。文は、どれが要るかを分けて書く)。"""
        missing, vacuous_only = [], False
        for need in NO_GUARANTEE_REQUIRED:
            keys = need if isinstance(need, tuple) else (need,)
            have = [k for k in keys if k in spec
                    and (_declared_types(spec[k]) is None or t in spec[k])]
            if not any(not declare.vacuous_reason(f"quantstatic.{k}", _limit_for(spec[k], t))
                       for k in have):
                missing.append(keys[0] if len(keys) == 1 else
                               "a relative error limit (" + " or ".join(keys) + ")")
                vacuous_only = vacuous_only or bool(have)
        if not missing:
            return None
        return ("the declaration lacks " + " and ".join(missing) + " for it (step_ratio_range and a relative error "
                "limit are both needed)"
                + (" (a value outside the plausible range does not count)" if vacuous_only else ""))

    if lim("require_requant_reproduced") is not True:
        # 再量子化の規則を宣言で外したとき: 再量子化を試みて再現しなかったテンソルがある型は、再量子化の保証の無い型と
        # 同じに扱う (step_ratio_range と相対誤差の上限が宣言されていなければ被覆の外。宣言が外したのは実行全体の規則)
        nrep: dict = {}
        for r in q_rows:
            x = r.get("requant") or {}
            if r["kind"] in REQUANT_OFF_NEEDS_STATS and x.get("attempted") and not (
                    x.get("bytes_identical") or x.get("reproduced")):
                nrep[_qtype(r)] = nrep.get(_qtype(r), 0) + 1
        for t, n in sorted(nrep.items()):
            why = lacking(t)
            if why:
                why = (f"{n} tensor(s) of this type were re-quantized without reproducing the bytes and "
                       "require_requant_reproduced = false takes them out of that rule, so this type has no "
                       "requantization guarantee here and " + why)
                extra[t] = extra[t] + "; " + why if t in extra else why
    # 判定なしの行がある型は、判定の規則がかかっていても被覆の外 (verdict は pass にならない)
    nj_by: dict = {}
    for r in nj_rows:
        nj_by.setdefault(_qtype(r), []).append(r)
    for t, rs in sorted(nj_by.items()):
        v = _limit_for(ov, t) if ov is not None else None
        why = (f"{len(rs)} tensor(s) of this type are not judged: "
               + ("the declaration states that they are not a rounding of the full-precision weights "
                  f"({METHOD_KEY} = false)" if v is False else
                  "the data show that they are not a nearest rounding of the full-precision weights "
                  "(results.rows[].method_assessment)")
               + "; not judged is not a pass")
        extra[t] = extra[t] + "; " + why if t in extra else why
    src_unc: dict = {}
    src_grid: dict = {}
    if fsrc is not None and lim(SOURCES_KEY) is True:
        # 元どうしの整合の規則を宣言で緩めたとき: 整合しない・比べられなかったテンソルは被覆の外 (判定なし。pass に
        # しない。fail を判定なしに下げる意味だけを持つ)
        src_unc = _count_by(_inconsistent_unit(r) for r in results["rows"] if _source_inconsistent(r))
        src_grid = _count_by(_inconsistent_unit(r) for r in results["rows"]
                             if _source_inconsistent(r) and _source_grid_coarse(r))
        for t, n in sorted(src_unc.items()):
            why = (_inconsistent_what(n, src_grid.get(t, 0)) + f", and {SOURCES_KEY} = true takes them out of the "
                   "fail rule; they are not judged, which is not a pass")
            extra[t] = extra[t] + "; " + why if t in extra else why
    grid_unc: dict = {}
    if lim("allow_unsupported") is True:
        # 未対応を宣言で許したとき: フル精度側の格子が粗くて比べなかったテンソル (nvfp4.FULL_GRID_RULE) は被覆の外
        # (判定なし。pass にしない。fail を判定なしに下げる意味だけを持つ。元の数によらない)
        grid_unc = _count_by(_grid_unit(r) for r in results["rows"] if qms.grid_coarse(r))
        for t, n in sorted(grid_unc.items()):
            why = (f"{n} tensor(s) were not compared because their full-precision side is FP8 on a grid coarser than "
                   "the grid rule or with a block scale that is not finite and positive "
                   "(results.rows[].full_side_grid_coarse), and allow_unsupported = true takes them out "
                   "of the fail rule; they are not judged, which is not a pass")
            extra[t] = extra[t] + "; " + why if t in extra else why
    nf_unc: dict = {}
    if lim("allow_unsupported") is True:
        # 未対応を宣言で許したとき: フル精度側に有限でない値があって比べなかったテンソル (measure.FULL_NONFINITE_RULE) は
        # 被覆の外 (判定なし。pass にしない。粗い格子と同じ作法。元の数によらない。該当の無い入力では何も足さない)
        nf_unc = _count_by(_nonfinite_unit(r) for r in results["rows"] if _full_nonfinite(r))
        for t, n in sorted(nf_unc.items()):
            why = (f"{n} tensor(s) were not compared because their full-precision side has values that are not finite "
                   "(results.rows[].full_side_nonfinite), and allow_unsupported = true takes them out of the fail rule; "
                   "they are not judged, which is not a pass")
            extra[t] = extra[t] + "; " + why if t in extra else why
    sy_rows: list = []
    if lim("allow_unsupported") is True:
        # 未対応を宣言で許したとき: 変換が合成するテンソルで規則の値が読めず照合できなかったもの (SYNTHESIZED_RULE) は
        # 被覆の外 (判定なし。pass にしない。有限でない値と同じ作法。該当の無い入力では何も足さない)
        sy_rows = [r for r in results["rows"] if _synth_unchecked(r)]
        if sy_rows:
            extra[SYNTH_UNCHECKED_UNIT] = (
                f"{len(sy_rows)} tensor(s) synthesized by the GGUF converter were not compared with the value of the "
                "conversion rule because it could not be read from config.json (results.rows[].synthesized_check), "
                "and allow_unsupported = true takes them out of the fail rule; they are not judged, which is not a pass")
        un_rows = [r for r in results["rows"] if _synth_unreadable(r)]
        if un_rows:
            extra[SYNTH_UNREADABLE_UNIT] = (
                f"{len(un_rows)} tensor(s) synthesized by the GGUF converter are stored in a type whose values cannot be "
                "read, so they were not compared with the value of the conversion rule, and allow_unsupported = true "
                "takes them out of the fail rule; they are not judged, which is not a pass")
    sk_rows: list = []
    if lim("allow_unsupported") is True:
        # 未対応を宣言で許したとき: 実行の引数の上限で飛ばしたテンソル (MAX_TENSOR_ELEMENTS_RULE) は被覆の外 (判定なし。
        # pass にしない。粗い格子・有限でない値と同じ作法。上限を指定しない実行には該当の行が無く、何も足さない)
        sk_rows = [r for r in results["rows"] if _skipped(r)]
        if sk_rows:
            extra[SKIPPED_UNIT] = (
                f"{len(sk_rows)} tensor(s) were skipped and not checked because they exceed max_tensor_elements = "
                f"{sk_rows[0]['skipped_too_large']['limit']} (a limit given for this run; results.skipped_too_large), "
                "and allow_unsupported = true takes them out of the fail rule; they are not judged, which is not a pass")
    mk_rows: list = []
    if lim("allow_unsupported") is True:
        # 同じ作法で、メモリの見張りで飛ばしたテンソル (MEMORY_GUARD_RULE) も被覆の外 (該当の行が無ければ何も足さない)
        mk_rows = [r for r in results["rows"] if _mem_skipped(r)]
        if mk_rows:
            extra[MEMORY_SKIPPED_UNIT] = (
                f"{len(mk_rows)} tensor(s) were skipped and not checked because their estimated memory exceeds what "
                "was available (memory guard; results.skipped_memory), and allow_unsupported = true takes them out of "
                "the fail rule; they are not judged, which is not a pass")
    # 量子化側に有限でない値があるテンソルの型は被覆の外 (規則 quant_side_finite で fail。該当の無い入力では何も足さない)
    for t, n in sorted(_count_by(_nonfinite_unit(r) for r in qnf).items()):
        why = (f"{n} tensor(s) have values on the quantized side that are not finite (results.rows[].stats.n_nonfinite, "
               "results.rows[].quant_side_nonfinite); they fail the rule quant_side_finite and are never a pass")
        extra[t] = extra[t] + "; " + why if t in extra else why
    # 合否の基準を持たない形式の型 (EXL3): 規則は当てる (fail は出す) が被覆に数えない (pass にしない)。規則の
    # covers からも外す (n_covered_units と coverage.items に数えない)。該当の行が無い入力では何も足さない
    fmt_unc: dict = {}
    for f_ in qf.formats():
        fmt_unc.update(f_.uncovered_types(q_rows))
    for t, why in sorted(fmt_unc.items()):
        extra[t] = extra[t] + "; " + why if t in extra else why
    if fmt_unc:
        for r in rules:
            if "covers" in r:
                r["covers"] = [u for u in r["covers"] if u not in fmt_unc]
    # 形式が比べなかったテンソル (EXL3 の未対応・形の不一致・対応しなかったモジュール) で、allow_* を true にして fail に
    # ならないもの: 被覆の外 (判定なし。pass にしない。測った行が 0 本でも。該当の無い入力では何も足さない)
    allowed = {k for k in ("allow_unsupported", "allow_unmatched") if lim(k) is True}
    nc_unc: dict = {}
    nc_lead: list = []
    for f_ in qf.formats():
        u_, lead_ = f_.uncovered_not_compared(results, allowed)
        nc_unc.update(u_)
        if lead_:
            nc_lead.append(lead_)
    for t, why in sorted(nc_unc.items()):
        extra[t] = extra[t] + "; " + why if t in extra else why
    cov = declare.coverage_from(types, rules, "quantization type", extra)
    cov["no_guarantee_types"] = nog_types
    declare.strip_covers(rules)
    undeclared = sorted(f"quantstatic.{k}" for k in JUDGED_KEYS if k not in spec)
    method_rows = [r for r in q_all if "method_assessment" in r]
    if method_rows and METHOD_KEY not in spec:   # 方式を判定する形式のテンソルがあったときだけ
        undeclared = sorted(undeclared + [f"quantstatic.{METHOD_KEY}"])
    if fsrc is not None and SOURCES_KEY not in spec:
        undeclared = sorted(undeclared + [f"quantstatic.{SOURCES_KEY}"])
    ext = {"defaults": dict(dflt)}
    if nj_rows or ov is not None:
        ext["not_judged_tensors"] = {
            "count": len(nj_rows), "by_quant_type": _count_by(_qtype(r) for r in nj_rows),
            "tensors": sorted(r["tensor"] for r in nj_rows)[:MAX_LISTED],
            "declared_method": ov,
            "basis": "declaration" if ov is not None else "data (results.rows[].method_assessment)"}
    verdict, info = declare.finalize(decl, rules, undeclared, ext,
                                     coverage=cov, partial=partial, notes=notes, relaxed=relaxed)
    info["rules"] = rules
    if verdict == "not_judged" and nj_rows and q_rows and info.get("not_judged_reason"):
        # 判定なしの行が一部にあるとき: 理由の先頭に判定なしを置く (被覆の不足だけを読んで規則を足せばよいと読まない
        # ように)。判定なしの行が無い入力の文は変わらない
        by_t = _count_by(_qtype(r) for r in nj_rows)
        info["not_judged_reason"] = (
            f"{len(nj_rows)} quantized tensor(s) are not judged ("
            + ", ".join(f"{t}: {n}" for t, n in by_t.items())
            + "; " + ("declared not a rounding of the full-precision weights"
                      if ov is not None and all(_limit_for(ov, t) is False for t in by_t) else
                      "see declaration_check.not_judged_tensors and results.rows[].method_assessment")
            + "); not judged is not a pass, and their types stay uncovered whatever rules are declared; "
            + info["not_judged_reason"])
    if verdict == "not_judged" and src_unc and info.get("not_judged_reason"):
        # 元どうしの整合の規則を緩めて被覆の外になったとき: 理由の先頭にそれを置く (量子化されていないテンソルは量子化の
        # 型ではなく、どの型も規則を足しても被覆されない)。該当しない入力の文は変わらない
        info["not_judged_reason"] = (
            _inconsistent_what(sum(src_unc.values()), sum(src_grid.values()),
                               " (" + ", ".join(f"{t}: {n}" for t, n in sorted(src_unc.items())) + ")")
            + f", and {SOURCES_KEY} = true makes them not judged; not judged is not a pass, and "
            "they stay uncovered whatever rules are declared (declaration_check.coverage.uncovered); "
            + info["not_judged_reason"])
    if verdict == "not_judged" and grid_unc and info.get("not_judged_reason"):
        info["not_judged_reason"] = (
            f"{sum(grid_unc.values())} tensor(s) ("
            + ", ".join(f"{t}: {n}" for t, n in sorted(grid_unc.items()))
            + ") were not compared because their full-precision side is FP8 on a grid coarser than the grid rule "
            "or with a block scale that is not finite and positive, "
            "and allow_unsupported = true makes them not judged; not judged is not a pass, and they stay uncovered "
            "whatever rules are declared (declaration_check.coverage.uncovered); " + info["not_judged_reason"])
    if verdict == "not_judged" and nf_unc and info.get("not_judged_reason"):
        info["not_judged_reason"] = (
            f"{sum(nf_unc.values())} tensor(s) ("
            + ", ".join(f"{t}: {n}" for t, n in sorted(nf_unc.items()))
            + ") were not compared because their full-precision side has values that are not finite, and "
            "allow_unsupported = true makes them not judged; not judged is not a pass, and they stay uncovered "
            "whatever rules are declared (declaration_check.coverage.uncovered); " + info["not_judged_reason"])
    if verdict == "not_judged" and sy_rows and info.get("not_judged_reason"):
        info["not_judged_reason"] = (
            f"{len(sy_rows)} tensor(s) synthesized by the GGUF converter were not compared with the value of the "
            "conversion rule because it could not be read from config.json, and allow_unsupported = true makes them "
            "not judged; not judged is not a pass, and they stay uncovered whatever rules are declared "
            "(declaration_check.coverage.uncovered); " + info["not_judged_reason"])
    if verdict == "not_judged" and sk_rows and info.get("not_judged_reason"):
        info["not_judged_reason"] = (
            f"{len(sk_rows)} tensor(s) were skipped and not checked because they exceed max_tensor_elements = "
            f"{sk_rows[0]['skipped_too_large']['limit']} (results.skipped_too_large), and allow_unsupported = true "
            "makes them not judged; not judged is not a pass, and they stay uncovered whatever rules are declared "
            "(declaration_check.coverage.uncovered); " + info["not_judged_reason"])
    if verdict == "not_judged" and mk_rows and info.get("not_judged_reason"):
        info["not_judged_reason"] = (
            f"{len(mk_rows)} tensor(s) were skipped and not checked because their estimated memory exceeds what was "
            "available (memory guard; results.skipped_memory), and allow_unsupported = true makes them not judged; "
            "not judged is not a pass, and they stay uncovered whatever rules are declared "
            "(declaration_check.coverage.uncovered); " + info["not_judged_reason"])
    if verdict == "not_judged" and nc_lead and info.get("not_judged_reason"):
        info["not_judged_reason"] = "; ".join(nc_lead) + "; " + info["not_judged_reason"]
    if verdict == "not_judged" and fmt_unc and info.get("not_judged_reason"):
        info["not_judged_reason"] = (
            f"{len(fmt_unc)} quantization type(s) (" + ", ".join(sorted(fmt_unc)) + ") are reported as numbers only "
            "and have no pass criterion in this version; they stay uncovered whatever rules are declared "
            "(declaration_check.coverage.uncovered); " + info["not_judged_reason"])
    n_nosteps = len(q_rows) - n_step
    if n_nosteps:                               # 偏差を持たない行 (EXL3・GGUF の IQ 系) があり、照合 0 件の規則: 理由を足す
        _explain_not_evaluable(info["rules"], n_nosteps, {r["kind"] for r in q_rows if not _has_steps(r)})
    if skipped:
        info["rules_not_applied"] = {
            "rules": sorted(set(skipped)),
            "reason": "every quantized tensor is not judged (not_judged_tensors), so the declared "
                      "content rules on quantized tensors had nothing to check"}
        if verdict == "not_judged":
            info["not_judged_reason"] = ("every quantized tensor is not judged (not_judged_tensors); "
                                         "the declared content rules were not applied")
    return verdict, info


def _multi_verdict_notes(rows: list, fsum: dict) -> list:
    """フル精度側が複数のときの verdict の注記: 2 つ目以降の元で再現した本数 (元であることは利用者の申告)、量子化済みの
    元を採った本数と元どうしの最大の相対差。該当があるときだけ。"""
    out = []
    n_alt = sum(1 for r in rows if (r.get("full_source") or {}).get("index", 0) > 0
                and r["full_source"]["reproduced_on"])
    if n_alt:
        out.append(f"{n_alt} tensor(s) were reproduced only on a full-precision source other than the first "
                   "(--full-alt); that those sources are origins of these weights is the user's statement, which the "
                   "check cannot confirm (results.full_sources.chosen.by_source)")
    # 実際に比べた行だけ (どの元でも測れなかった行 (未対応・形の不一致) は、採った元が量子化済みでも比べていない)
    deq = [r for r in rows if (r.get("full_source") or {}).get("dequantized")
           and r.get("kind") not in ("unsupported", "shape_mismatch")]
    if deq:
        # 相対差は、量子化済みの元を採ったテンソルで、採った元とほかの元の組の値だけから取る (全テンソルの最大ではない)
        rd = [x["rel_diff"] for r in deq for x in r["full_source"].get("relation") or ()
              if x.get("rel_diff") is not None and r["full_source"]["input"] in (x["a"], x["b"])]
        out.append(f"{len(deq)} tensor(s) were taken from a full-precision source that is itself quantized and was "
                   "dequantized before comparing; for these tensors, the largest relative difference between the source "
                   "taken and another source is "
                   + (f"{max(rd):.3g}" if rd else "not measured")
                   + " (results.rows[].full_source.relation[].rel_diff)")
    n_cg = sum(1 for r in rows if _source_grid_coarse(r))
    if n_cg:                                    # 格子の条件で比べなかった元 (元が 1 つのときの注記と対)
        out.append(f"{n_cg} tensor(s) have a full-precision source that is itself quantized (FP8 with block scales) and "
                   "does not meet the grid rule (full_sources.consistency.grid_rule); for these tensors that source was "
                   "not compared with the others, whatever the size of the difference, and they count against "
                   f"{SOURCES_KEY} (results.rows[].full_source.relation[].coarse_grid)")
    return out


def _has_nvfp4(quant: _Source, rows: list) -> bool:
    """量子化側に NVFP4 の重みがあるか (ヘッダの配置で見る。測った行によらない)。"""
    if any(r.get("quant_type") == "NVFP4" for r in rows):
        return True
    if quant.kind != "safetensors":
        return False
    return any(f.kind == "nvfp4" and f.used_aux_tensors(quant) for f in qf.formats())


def _keep_on_screen(vn: list, keep: list, window: int) -> list:
    """注記の並び vn の中の keep の注記 (続けて並んだもの) が先頭 window 件に入るように、外にあれば keep をまとめて
    window の末尾に置く (ほかの注記の順は変えない。入っていれば vn をそのまま返す)。画面は注記を先頭の
    SCREEN_NOTES 件だけ出すため。"""
    keep = [n for n in keep if n in vn]          # vn に無い注記は足さない
    if not keep or all(n in vn[:window] for n in keep):
        return list(vn)
    rest = [x for x in vn if x not in keep]
    at = max(0, min(len(rest), window - len(keep)))
    return rest[:at] + list(keep) + rest[at:]


def _examples(lst, k=20):
    return {"count": len(lst), "examples": list(lst[:k])}


# CLI の画面が出す verdict の注記の件数 (kbi.cli の _summary / _summary_en と同じ値)
SCREEN_NOTES = 5


def _config_verdict_notes(fulls: list, quant: _Source) -> list:
    """読めなかった config.json の verdict の注記 (読み口ごとに 1 行。読めた入力では空)。レポートの欄
    (inputs.<側>.config_json_unreadable) と同じ文に、どの側かを足す。"""
    sides = [("full-precision side", "inputs.full", fulls[0])]
    sides += [(f"full-precision side {i + 2}", f"inputs.full_alt[{i}]", s_) for i, s_ in enumerate(fulls[1:])]
    sides.append(("quantized side", "inputs.quant", quant))
    return [f"{label}: {s_.config_unreadable} ({path}.config_json_unreadable)"
            for label, path, s_ in sides if getattr(s_, "config_unreadable", None)]


# params.beyond_scale_rounding の文。FP8 の行がある入力だけ FP8 の u の書き方を変える (F32 のスケールは 2^-22。
# FP8 の行の無い入力の文は前と同じ)
_BEYOND_SCALE_ROUNDING = ("|x - y| > 0.5*|step| + u*(|ideal level|*|step| + |offset|), "
                          "u = unit roundoff of the scale storage dtype (F16 2^-11 for GGUF "
                          "Q8_0/Q4_0/Q4_1/Q5_0/Q5_1 whose reference quantizer picks codes "
                          "before rounding the scale; 0 for K-quants; {fp8})")
_BEYOND_FP8_OLD = "scale dtype for FP8"
_BEYOND_FP8 = ("for FP8: 2^-22 for F32 scales, the unit roundoff of the scale dtype for other scale dtypes, "
               "0 when the file has no scale and it is estimated; see params.fp8.beyond_scale_rounding_u")


def _beyond_scale_rounding_text(rows) -> str:
    has_fp8 = any(r.get("kind") == "fp8" for r in rows or ())
    return _BEYOND_SCALE_ROUNDING.format(fp8=_BEYOND_FP8 if has_fp8 else _BEYOND_FP8_OLD)


NAMES_SUGGESTED = 10                            # 近い名前の候補を探す、当たらなかった名前の数 (先頭から)


class NamesSelectError(ValueError):
    """names= が対応したテンソルを 1 本も選ばなかった (何も測っていない)。``names``: 渡した名前、``suggestions``:
    名前ごとの近い候補 (``name_suggestions``)。"""

    def __init__(self, names: list, suggestions: dict):
        self.names, self.suggestions = list(names), dict(suggestions)
        super().__init__(f"names= selected 0 of the matched tensors (not matched: {', '.join(self.names[:5])}"
                         + (f" and {len(self.names) - 5} more" if len(self.names) > 5 else "") + ")")


def name_suggestions(missing: list, pairs: list, k: int = 3) -> dict:
    """対応しなかった名前ごとの、近い候補 {名前: {"candidates": [...], "n_more": 数, "how": 理由}}。

    - 束ねたテンソルを切り出した単位 (``<名前>[13, 0:512]`` など): 渡した名前の後ろに ``[`` が続くもの。
    - 量子化側の名前を渡した: その名前と対応したフル精度側の名前。
    - そのほか: 文字列の近さ (difflib) で選んだもの。"""
    import difflib
    fnames = sorted({p[0] for p in pairs})
    by_q: dict = {}
    for fn_, qn_, _ in pairs:
        by_q.setdefault(qn_, []).append(fn_)
    out = {}
    for m in missing:
        units = [n for n in fnames if n.startswith(m + "[")]
        if units:
            out[m] = {"candidates": units[:k], "n_more": len(units) - min(k, len(units)), "how": "split_units"}
        elif m in by_q:
            c = sorted(set(by_q[m]))
            out[m] = {"candidates": c[:k], "n_more": len(c) - min(k, len(c)), "how": "quant_side_name"}
        else:
            c = difflib.get_close_matches(m, fnames, n=k, cutoff=0.6)
            out[m] = {"candidates": c, "n_more": 0, "how": "similar"}
    return out


def run_quantstatic(full_path: str, quant_path: str, names=None, declaration=None,
                    spectral: bool = True, spectral_max_elems: int = SPECTRAL_MAX_ELEMS,
                    requant: bool = True, workers: int = 1, selection_rule: str | None = None,
                    spectral_device: str | None = None,
                    progress: Callable[[int, int, str], None] | None = None,
                    full_alt=None, max_tensor_elements: int | None = None, memory_guard: bool = True,
                    on_row: Callable[[int, int, dict], None] | None = None) -> dict:
    """量子化の静的整合検査。names: 調べるフル精度側の名前 (None で全件)。

    declaration: dict か JSON ファイルのパス (``{"kbi_declaration": "0.1", "quantstatic": {...}}``)。

    full_alt: 追加のフル精度側 (量子化の元の候補) のパスの並び。full_path にパスの並びを渡しても同じ (先頭が
    full_path、残りが full_alt の前に入る)。2 つ以上の元があると、テンソルごとに渡した順に測って再現した最初の元を
    採り、行の ``full_source`` と ``results.full_sources`` に記録する (``quantformats.multisource``)。元が 1 つなら
    従来と同じレポートになる。

    max_tensor_elements: 要素数がこれを超えるテンソルを読まずに飛ばす (メモリの都合で使う実行の引数。宣言のキーでは
    ない)。飛ばしたテンソルは確かめておらず、理由つきの未対応になる (``MAX_TENSOR_ELEMENTS_RULE``。既定の規則
    allow_unsupported = false で fail、true でも判定なし)。None (既定) なら飛ばさず、レポートは従来と同じバイト。

    memory_guard: 真 (既定) で、max_tensor_elements を渡さないとき、読む前に見積もったメモリが使えるメモリに収まらない
    テンソルを飛ばす (``MEMORY_GUARD_RULE``。飛ばしたものの扱いは上限と同じ)。枠は全ワーカーで分け合い、ほかの
    テンソルと並べて収まらないテンソルは待つので、飛ばすのは 1 本だけで流しても収まらないテンソルだけ (workers に
    よらない)。max_tensor_elements を渡すと、明示の上限を優先して見張りは働かない。何も飛ばさなければレポートは
    見張りの無い実行と同じバイト。

    on_row: テンソルを 1 本測り終えるたびに (終えた本数, 選んだ本数, 行) で呼ぶ (途中経過の記録用。``workers`` > 1
    ではワーカーのスレッドから呼ぶ)。

    names= がどのテンソルも選ばなかったときは、測らずに ``NamesSelectError`` (近い名前の候補つき) を出す。
    """
    max_tensor_elements = _check_max_tensor_elements(max_tensor_elements)
    guard = MemoryGuard(workers) if (memory_guard and max_tensor_elements is None) else None
    alt = list(full_alt or ())
    if isinstance(full_path, (list, tuple)):
        if not full_path:
            raise ValueError("full_path: empty list of full-precision sources")
        alt = list(full_path[1:]) + alt
        full_path = full_path[0]
    full, quant = _Source(full_path), _Source(quant_path)
    fulls = [full] + [_Source(p) for p in alt]
    multi = len(fulls) > 1
    # 量子化側に NVFP4 があるとき、量子化されていないテンソルは FP8 + ブロックのスケールの元では復元した値と比べる
    # (元の数によらない。ほかの形式だけの入力には掛けない)
    deq_unq = _has_nvfp4(quant, ())
    if multi:
        pairs, un_f, un_q, scale, minfo, cands, per_source = pair_names_multi(fulls, quant)
    else:
        per0 = pair_names(full, quant)
        if deq_unq:
            per0 = _drop_dequant_scales(full, quant, per0)
        pairs, un_f, un_q, scale, minfo = per0
    if spectral and spectral_device:            # torch の遅延初期化を主スレッドで済ませる
        top_sigmas(np.eye(SPECTRAL_EXACT_MAX_DIM + 8), device=spectral_device)   # 部分空間反復
        top_sigmas(np.eye(8), device=spectral_device)                            # Gram の固有値
    if names is not None:
        want = set(names)
        sel = [p for p in pairs if p[0] in want]
        missing = sorted(want - {p[0] for p in pairs})
    else:
        sel, missing = pairs, []
    if names is not None and not sel:           # 1 本も選ばなかった: 何も測らずに止める (候補を添える)
        nm_ = sorted(set(names))                # 候補は画面に出す先頭 NAMES_SUGGESTED 個だけ探す
        raise NamesSelectError(nm_, name_suggestions(nm_[:NAMES_SUGGESTED], pairs))
    total = len(sel)

    def one(i_p):
        i, (fn, qn, tr) = i_p
        if multi:
            r = check_tensor_multi(fulls, fn, quant, qn, cands[(fn, qn)], spectral, spectral_max_elems,
                                   requant, spectral_device, deq_unq, max_tensor_elements, guard)
        else:
            r = check_tensor(full, fn, quant, qn, tr, spectral, spectral_max_elems, requant,
                             spectral_device, deq_unq, max_tensor_elements, guard)
        if on_row:
            on_row(i + 1, total, r)
        if progress:
            progress(i + 1, total, fn)
        return r
    if workers > 1:
        ex = ThreadPoolExecutor(max_workers=workers)
        # ワーカーを並べているあいだは、BLAS のスレッドをコアの数 ÷ ワーカーの数に絞る (並べた BLAS が互いに邪魔を
        # しないように。環境変数で指定があれば触らない)。数値が BLAS のスレッド数で変わる形式 (EXL3) のテンソルを
        # 1 本でも選んでいたら絞らない (レポートを workers によらず同じにする)
        sens = qf.blas_thread_sensitive_kinds()
        keep = bool(sens) and any(
            _quant_kind(fulls[cands[(fn, qn)][0][0]] if multi else full, fn, quant, qn) in sens for fn, qn, _ in sel)
        with (contextlib.nullcontext(0) if keep else blasthreads.limit(blasthreads.threads_per_worker(workers))):
            try:
                rows = list(ex.map(one, enumerate(sel)))
            except BaseException:               # 止められたとき (SIGTERM・Ctrl-C) は、まだ始めていない分を取り消す
                ex.shutdown(wait=False, cancel_futures=True)
                if guard is not None:           # メモリの枠が空くのを待っているワーカーも、新しく測り始めさせない
                    guard.abort()
                raise
            ex.shutdown(wait=True)
    else:
        rows = [one(x) for x in enumerate(sel)]
    rows.sort(key=lambda r: r["tensor"])

    kinds: dict = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    dt_q: dict = {}
    dt_f: dict = {}
    for fn, qn, _ in pairs:
        dt_q[quant.dtype(qn)] = dt_q.get(quant.dtype(qn), 0) + 1
        src_ = fulls[cands[(fn, qn)][0][0]] if multi else full    # 複数のときはそのテンソルを持つ最初の元
        dt_f[src_.dtype(fn)] = dt_f.get(src_.dtype(fn), 0) + 1
    by_format = [(f.results_key, v) for f in qf.formats() if f.results_key
                 for v in (f.results_summary_for(rows, full, quant, unmatched_quant=un_q),)
                 if not (f.results_optional and v is None)]
    sct = classify_scale_tensors(quant, scale)
    findings = []
    # スケールのテンソルの所見は種類ごとに 1 件 (テンソルごとに出すと、活性化のスケールを層ごとに持つ大きな配布物で
    # 数万件になる)。名前の全体は件数・名前の末尾ごとの数・名前の一覧の sha256 で表し、先頭は scale_tensors の一覧
    for kind, key, note in (
            ("activation_scale_tensor", "activation",
             "activation scales (not used to dequantize a weight); a runtime may use them to quantize activations"),
            ("orphan_scale_tensor", "orphan",
             # NVFP4 の重みが無い入力は従来の文 (既存のレポートのバイトを変えない)。あれば形式によらない文。NVFP4 の
             # 有無は量子化側の型で見る (names= の部分実行で測った行に無くても、配布物にあれば形式によらない文)
             "scale tensors that no quantized weight uses" if _has_nvfp4(quant, rows)
             else "scale tensors that no FP8 weight uses")):
        names_k = sct[key]
        if not names_k:
            continue
        leaves: dict = {}
        for n in names_k:
            lf = n.rsplit(".", 1)[-1]
            leaves[lf] = leaves.get(lf, 0) + 1
        findings.append({"level": "warning", "kind": kind, "path": f"scale_tensors.{key}",
                         "detail": {"count": len(names_k), "examples": names_k[:SCALE_FINDING_EXAMPLES],
                                    "by_name_leaf": dict(sorted(leaves.items())),
                                    "names_sha256": hashlib.sha256(
                                        determinism.utf8_exact("\n".join(names_k))).hexdigest(),
                                    "names_sha256_basis": "sha256 of the sorted names joined by newlines",
                                    "listed_in": f"results.scale_tensors.{key} (first {MAX_LISTED})",
                                    "note": note}})
    # データから判定しないとした量子化型ごとに 1 件 (その形式のテンソルがあったときだけ)
    nj_by: dict = {}
    for r in rows:
        if _data_not_judged(r):
            nj_by.setdefault(_qtype(r), []).append(r)
    for t, rs in sorted(nj_by.items()):
        sp = sorted(((r.get("spectral") or {}).get("ratio"), r["tensor"]) for r in rs
                    if (r.get("spectral") or {}).get("ratio") is not None)
        findings.append({"level": "warning", "kind": "quant_not_rounding_of_full", "path": t,
                         "detail": {"n_tensors": len(rs),
                                    "examples": sorted(r["tensor"] for r in rs)[:20],
                                    "max_spectral_ratio": sp[-1][0] if sp else None,
                                    "max_spectral_ratio_tensor": sp[-1][1] if sp else None,
                                    "note": "the stored values are not a nearest rounding of the given "
                                            "full-precision weights (scales not reproduced and codes "
                                            "not nearest); these tensors are not judged, which is not "
                                            "a pass"}})
    # 採った行で、フル精度側 (FP8 + ブロックのスケール) が格子の条件を満たさず比べなかったもの (あるときだけ 1 件)
    gc = [r for r in rows if qms.grid_coarse(r)]
    if gc:
        gs = [_row_full_grid(r) or {} for r in gc]
        nzf = sum(g.get("n_blocks_all_zero_scale_not_finite") or 0 for g in gs)     # あるときだけ記録
        findings.append({"level": "warning", "kind": "full_side_grid_coarse", "path": "rows",
                         "detail": {"n_tensors": len(gc),
                                    "examples": sorted(r["tensor"] for r in gc)[:SCALE_FINDING_EXAMPLES],
                                    "n_blocks_coarse": sum(g.get("n_blocks_coarse") or 0 for g in gs),
                                    "n_blocks_scale_not_positive": sum(g.get("n_blocks_scale_not_positive") or 0
                                                                       for g in gs),
                                    "note": "the full-precision side of these tensors is FP8 with block scales that "
                                            "do not meet the grid rule (params.nvfp4.full_side_dequant.grid_rule), so "
                                            "they were not compared with it and count as unsupported, even when the "
                                            "weights are benign"}})
        if nzf:
            findings[-1]["detail"]["n_blocks_all_zero_scale_not_finite"] = nzf
    # フル精度側 (採った元か、複数のときのほかの元) に有限でない値があったテンソル (あるときだけ 1 件)
    nfr = [(r["tensor"], s) for r in rows for s in (_nonfinite_on_sources(r),) if s]
    if nfr:
        findings.append({"level": "warning", "kind": "full_side_nonfinite", "path": "rows",
                         "detail": {"n_tensors": len(nfr),
                                    "n_tensors_not_compared": sum(1 for r in rows if _full_nonfinite(r)),
                                    "examples": [t for t, _ in nfr][:SCALE_FINDING_EXAMPLES],
                                    "n_nan": sum(c["n_nan"] for _, s in nfr for _i, c in s),
                                    "n_inf": sum(c["n_inf"] for _, s in nfr for _i, c in s),
                                    "note": "the full-precision side of these tensors has NaN or inf values, which do "
                                            "not stand for full-precision weights; a tensor whose source taken has them "
                                            "was not compared and counts as unsupported "
                                            "(results.rows[].full_side_nonfinite), even when the quantized side is "
                                            "benign; with several full-precision sources, a source with them is listed "
                                            "in results.rows[].full_source.others[].full_side_nonfinite and differs from "
                                            "the others"}})
    # 量子化側 (配布物) に有限でない値があるテンソル (フル精度側が有限で比べた行。あるときだけ 1 件)
    qnf = [r for r in rows if _quant_nonfinite_n(r)]
    if qnf:
        findings.append({"level": "warning", "kind": "quant_side_nonfinite", "path": "rows",
                         "detail": {"n_tensors": len(qnf),
                                    "examples": sorted(r["tensor"] for r in qnf)[:SCALE_FINDING_EXAMPLES],
                                    "n_values": sum(_quant_nonfinite_n(r) for r in qnf),
                                    "by_type": _count_by(_nonfinite_unit(r) for r in qnf),
                                    "note": "the quantized side of these tensors has NaN or inf values (in the "
                                            "dequantized values, the scales or the global scale, or in an unquantized "
                                            "tensor) where the full-precision side is finite; such a tensor is not a "
                                            "rounding of finite weights, fails the rule quant_side_finite whatever the "
                                            "declaration and is never a pass (results.rows[].stats.n_nonfinite, "
                                            "results.rows[].quant_side_nonfinite)"}})
    fsum = qms.summarize(rows, len(fulls), per_source, MAX_LISTED) if multi else None
    if fsum is not None and fsum["consistency"]["n_tensors_beyond"]:
        c = fsum["consistency"]
        worst = max((p_ for p_ in c["pairs"] if p_["n_tensors_beyond"]),
                    key=lambda p_: (p_["n_tensors_beyond"], p_["a"], p_["b"]))
        why_ = {}                               # 範囲の外の理由のうち、差の大きさ以外のもの (あるときだけ)
        if c.get("n_tensors_coarse_grid"):
            why_.update({"n_tensors_coarse_grid": c["n_tensors_coarse_grid"],
                         "coarse_grid_examples": c["coarse_grid"][:SCALE_FINDING_EXAMPLES],
                         "coarse_grid_note": "a source that is itself quantized is on a grid coarser than the grid rule "
                                             "or has a block scale that is not finite and positive "
                                             "(full_sources.consistency.grid_rule), so it does not stand for the "
                                             "full-precision weights and was not compared with the others, whatever "
                                             "the size of the difference, even when it is benign"})
        if c.get("n_tensors_beyond_with_unsupported_source"):
            why_.update({"n_tensors_with_unsupported_source": c["n_tensors_beyond_with_unsupported_source"],
                         "unsupported_source_examples": c["beyond_with_unsupported_source"][:SCALE_FINDING_EXAMPLES],
                         "unsupported_source_note": "on at least one source the tensor could not be measured "
                                                    "(unsupported layout or shape mismatch; full_source.others[].reason), "
                                                    "so its values were not read as that source's weights"})
        findings.append({"level": "warning", "kind": "full_sources_inconsistent", "path": "full_sources.consistency",
                         "detail": {"n_tensors_beyond": c["n_tensors_beyond"],
                                    "examples": c["tensors_beyond"][:SCALE_FINDING_EXAMPLES],
                                    "thresholds": c["thresholds"],
                                    "worst_pair": {"a": worst["a"], "b": worst["b"],
                                                   "n_tensors_beyond": worst["n_tensors_beyond"],
                                                   "max_ulp": worst["max_ulp"],
                                                   "max_ulp_tensor": worst["max_ulp_tensor"],
                                                   "max_of_bound": worst["max_of_bound"],
                                                   "max_of_bound_tensor": worst["max_of_bound_tensor"],
                                                   "max_frac_differ": worst["max_frac_differ"],
                                                   "max_frac_differ_tensor": worst["max_frac_differ_tensor"]},
                                    **why_,
                                    "note": "the full-precision sources differ by more than a different rounding "
                                            "or conversion of the same weights; a reproduction on any of them "
                                            "is not accepted as fidelity; a declaration with "
                                            f"{SOURCES_KEY} = true makes these tensors not judged, not a pass"}})
    if fsum is not None and fsum["consistency"]["n_tensors_not_compared"]:
        c = fsum["consistency"]
        findings.append({"level": "warning", "kind": "full_sources_tensor_on_one_source",
                         "path": "full_sources.consistency",
                         "detail": {"count": c["n_tensors_not_compared"],
                                    "examples": c["not_compared"][:SCALE_FINDING_EXAMPLES],
                                    "note": "these tensors are in only one of the full-precision sources, so whether "
                                            "that source is the same weights as the others cannot be checked; they "
                                            f"fail the default rule {SOURCES_KEY} = false (a declaration with "
                                            f"{SOURCES_KEY} = true makes them not judged, not a pass)"}})
    ctd = _converter_differs(minfo)
    if ctd:                                     # 変換が計算して書くテンソルの値が、config.json からの式の値と違う (あるときだけ)
        findings.append({"level": "warning", "kind": "converter_tensor_differs", "path": "mapping.converter_tensors",
                         "detail": {"n_tensors": len(ctd), "tensors": [t["tensor"] for t in ctd],
                                    "n_elements": sum(t["n_elements"] for t in ctd),
                                    "n_elements_differ": sum(t["n_differ"] for t in ctd),
                                    "note": "the GGUF converter computes these tensors from config.json; the values in the "
                                            "quantized file are not the values the formula gives for the config.json of "
                                            "the full-precision side (mapping.converter_tensors.rule), so the tensors "
                                            "stay counted as unmatched and fail the rule converter_tensors_match "
                                            "whatever the declaration"}})
    for f in qf.formats():                      # 形式の所見 (その形式に該当があるときだけ。ほかの入力では何も足さない)
        findings.extend(f.findings(rows))
    results = {
        "counts": {"full_tensors": len(full.names()), "quant_tensors": len(quant.names()),
                   "matched": len(pairs), "selected": len(sel),
                   "quant_scale_tensors": len(scale),
                   "activation_scale_tensors": len(sct["activation"]),
                   "orphan_scale_tensors": len(sct["orphan"]),
                   "unmatched_full": len(un_f), "unmatched_quant": len(un_q),
                   "by_kind": dict(sorted(kinds.items())),
                   "unsupported": kinds.get("unsupported", 0) + kinds.get("shape_mismatch", 0)},
        "dtype_breakdown": {"full": dict(sorted(dt_f.items())), "quant": dict(sorted(dt_q.items()))},
        "mapping": {**minfo, "unmatched_full": _examples(un_f), "unmatched_quant": _examples(un_q),
                    "selected_but_not_matched": _examples(missing)},
        "selection": {"mode": "all" if names is None else "subset", "n_selected": len(sel),
                      "rule": selection_rule},
        **dict(by_format),
        "scale_tensors": {"n": sct["n"], "n_used": len(sct["used"]),
                          "activation": sct["activation"][:MAX_LISTED],
                          "orphan": sct["orphan"][:MAX_LISTED]},
        "findings": findings,
        "rows": rows,
    }
    if missing:                                 # 一部の名前が当たらなかったときだけ、近い候補を添える
        results["mapping"]["selected_but_not_matched_suggestions"] = name_suggestions(missing[:NAMES_SUGGESTED], pairs)
    if fsum is not None:                        # 複数の元の記録は selection の直後に置く
        results = {k_: v_ for k_, v_ in list(results.items())[:list(results).index("selection") + 1]} | \
            {"full_sources": fsum} | {k_: v_ for k_, v_ in list(results.items())[list(results).index("selection") + 1:]}
    if max_tensor_elements is not None:         # 上限を指定した実行だけ (0 本でも)。selection (と full_sources) の直後
        at_ = list(results).index("full_sources" if fsum is not None else "selection") + 1
        items_ = list(results.items())
        results = dict(items_[:at_]) | {"skipped_too_large": _skipped_summary(rows, max_tensor_elements)} | \
            dict(items_[at_:])
    if any(_mem_skipped(r) for r in rows):      # 見張りで飛ばしたときだけ。selection (と full_sources・上限) の直後
        keys_ = list(results)
        at_ = max(keys_.index(k_) for k_ in ("selection", "full_sources", "skipped_too_large") if k_ in results) + 1
        items_ = list(results.items())
        results = dict(items_[:at_]) | {"skipped_memory": _memory_skipped_summary(rows)} | dict(items_[at_:])
    if quant.kind == "gguf":
        _mark_row_order(rows, quant.g.arch)
    results["summary"] = _summarize(rows)
    decl = declaration
    if isinstance(decl, str):
        decl = declare.load(decl)
    elif decl is not None:
        declare.validate(decl)
    partial = None
    if names is not None and len(sel) < len(pairs):
        partial = {"reason": f"names= selected {len(sel)} of {len(pairs)} matched tensors",
                   "n_not_checked": len(pairs) - len(sel)}
    verdict, dc = _declaration_check(decl, results, partial)
    if multi:                                   # 複数の元に頼ったことを verdict の注記に (画面とまとめに届く)
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + _multi_verdict_notes(rows, fsum)
    gvn = _grid_verdict_notes(rows)
    if gvn:                                     # 粗い格子の元と比べなかったテンソル (元の数によらない。あるときだけ)
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + gvn
    nvn = _nonfinite_verdict_notes(rows) + _quant_nonfinite_verdict_notes(rows) + _synth_unchecked_verdict_notes(rows)
    if nvn:                                     # 有限でない値のある元と比べなかった・量子化側にあるテンソル (あるときだけ)
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + nvn
    svn = _subnormal_verdict_notes(rows)
    if svn:                                     # 正規数でないスケールの幅に頼り、バイト一致を確かめていないテンソル (あるときだけ)
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + svn
    kvn = _k_zero_step_verdict_notes(rows)
    if kvn:                                     # K 系の step 0 の小ブロックの幅に頼ったテンソル (あるときだけ)
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + kvn
    tvn = _transform_choice_verdict_notes(rows)
    if tvn:                                     # 選んだ並べ替えが expected と違う・テンソルで割れている (あるときだけ。判定は変えない)
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + tvn
    cvn = _config_verdict_notes(fulls, quant)
    skvn = _skipped_verdict_notes(rows, max_tensor_elements)
    if skvn:                                    # 上限で飛ばしたテンソル (あるときだけ。画面に出るよう先頭に置く)
        dc["verdict_notes"] = skvn + list(dc.get("verdict_notes") or [])
    mkvn = _memory_skipped_verdict_notes(rows)
    if mkvn:                                    # 見張りで飛ばしたテンソル (あるときだけ。画面に出るよう先頭に置く)
        dc["verdict_notes"] = mkvn + list(dc.get("verdict_notes") or [])
    if cvn:                                     # 読めなかった config.json (あるときだけ。画面に出るよう先頭に置く)
        dc["verdict_notes"] = cvn + list(dc.get("verdict_notes") or [])
    fvn = [n for f in qf.formats() for n in f.verdict_notes(results)]
    if svn:                                     # 正規数でないスケールの幅に頼った注記は、画面に出る位置に置く (下の
        # 形式の注記の分を空けた先頭 SCREEN_NOTES 件の中。すでに入っていれば動かさない)
        dc["verdict_notes"] = _keep_on_screen(list(dc.get("verdict_notes") or []), svn,
                                              max(1, SCREEN_NOTES - len(fvn)))
    if fvn:                                     # 形式の注記 (EXL3 のモジュールがあるときなど。あるときだけ)
        # 画面は注記を先頭の SCREEN_NOTES 件だけ出すので、形式の注記 (EXL3 は 1 行) はその中に入る位置に置く (前の注記が
        # 少なければ末尾。形式の注記の無い入力の並びは変わらない)
        vn = list(dc.get("verdict_notes") or [])
        at = min(len(vn), max(0, SCREEN_NOTES - len(fvn)))
        dc["verdict_notes"] = vn[:at] + fvn + vn[at:]
    results["verdict"] = verdict
    results["declaration_check"] = dc
    results["verdict_notes"] = dc.get("verdict_notes", [])
    params = {
        "step_definition": {
            "affine": "|step| = per (sub-)block scale of the GGUF block format; dev = |x - y| / |step|",
            "float_grid": "t = x / scale; step = grid spacing of the format on the side of t "
                          "(next value above q if t >= q, else below); dev = |t - q| / step",
        },
        "over_half_rule": "2*|x - y| > |step| (exact comparison, no tolerance)",
        "at_range_limit": "stored level at the end of the code range and the ideal level beyond it",
        "beyond_scale_rounding": _beyond_scale_rounding_text(rows),
        "unexplained": "over_half and not at_range_limit and beyond_scale_rounding",
        "hist_edges": [e if math.isfinite(e) else "inf" for e in HIST_EDGES],
        "expected_step": {
            "rule": "independent of the stored scales; computed from the full-precision x only",
            **{k: v for f in qf.formats() for k, v in f.params_expected_step(rows).items()},
            "block_unit": "GGUF: sub-block (32 elements; 16 for Q2_K, Q3_K and Q6_K); FP8: the "
                          "stored scale's block / row / tensor",
        },
        "block_stats": {"step_ratio": "|stored step| / |expected step| (FP8: stored scale / "
                                      "expected scale); blocks with expected step 0 are counted "
                                      "separately",
                        "clipped": "elements at the end of the code range whose ideal level lies "
                                   "beyond it and whose error exceeds half a step",
                        "block_rel_error": "||x - y|| / ||x|| per block (inf if x = 0 and y != 0)",
                        "tensor_rel_error": "||x - y||_F / ||x||_F",
                        "offset_dev_steps": "|stored offset - expected offset| / |expected step| "
                                            "(types with a minimum only)",
                        "ratio_hist_edges": [e if math.isfinite(e) else "inf" for e in RATIO_EDGES],
                        "rel_hist_edges": [e if math.isfinite(e) else "inf" for e in REL_EDGES]},
        "declaration_defaults": dict(DEFAULTS),
        "code_mismatch_unexplained": "stored code differs from the nearest code under the stored "
                                     "scale, and the error is beyond scale rounding and not at the "
                                     "end of the code range (same tolerance as 'unexplained')",
        "spectral": {"enabled": spectral, "max_elements": spectral_max_elems,
                     "pieces": "tensors with more than max_elements elements are split into row "
                               "chunks, tensors with 3 or more dimensions into 2-D slices along "
                               "the first axis; ratio = max over pieces",
                     "device": spectral_device or "cpu (numpy)",
                     "D": "y - x",
                     "Nind": "z_ind - x (z_ind = nearest re-quantization of x with the expected "
                             "step / scale computed from x only)",
                     "N_stored": "z - x (z = nearest re-quantization of x with the stored scales)",
                     "ratio": "sigma1(D) / sigma1(Nind)  (used for judgement)",
                     "ratio_stored_scale": "sigma1(D) / sigma1(N_stored)  (record only)",
                     "excess_ratio_stored_scale": "sigma1(y - z) / sigma1(N_stored)  (record only)",
                     "exact_max_dim": SPECTRAL_EXACT_MAX_DIM,
                     "subspace": {"block": SUBSPACE_BLOCK, "iters": SUBSPACE_ITERS,
                                  "seed": SUBSPACE_SEED}},
        "requant": requant,
        **{k: v for f in qf.formats() for k, v in f.params_extra_for(rows, full, quant).items()},
    }
    notes = [
        "verdict is 'not_judged' unless a declaration with a 'quantstatic' section declares at "
        "least one content rule (fail-side defaults and allow_* alone can only fail) and every "
        "quantization type is covered (types without a requantization guarantee need "
        "step_ratio_range and max_block_rel_error / max_tensor_rel_error for that type)",
        "fail-side defaults: max_n_over_half_unexplained = 0 and max_n_code_mismatch_unexplained = "
        "0 (code mismatches explained by scale rounding or range clipping are allowed), "
        "unquantized tensors identical, no unmatched tensors or orphan scales, no unsupported "
        "types, no activation scales, re-quantization reproduced where kbi can re-quantize",
        "verdict 'partial' means names= restricted the check and no rule failed",
        "the breakdown of over-half elements (range limit / scale rounding) shows possible "
        "explanations only; it is not a judgement",
        "deviations in steps are measured against the stored scales, which the file controls; "
        "the step ratio, clipped counts and block / tensor relative errors against x-derived "
        "expected steps bound what an inflated scale can hide",
        "ratio_stored_scale = 1 and excess_ratio_stored_scale = 0 whenever stored codes equal the "
        "nearest codes under the stored scales (even for tampered scales); they are not used for "
        "judgement",
        "tensors listed in summary.requant.no_guarantee could not be re-quantized by kbi; there "
        "is no requantization guarantee for them",
        "full-precision weights crafted to turn malicious after quantization pass this check by design; "
        "that case needs the behavioural cross-check (quantcross)",
    ]
    for f in qf.formats():                      # 形式の注記 (その形式のテンソルがあったときだけ)
        notes.extend(f.notes_for(rows, full, quant))
    if deq_unq and (multi or any("full_side_dequant" in r for r in rows)):
        notes.append(
            "with NVFP4 on the quantized side, an unquantized tensor of the quantized side is compared, on a "
            "full-precision source where it is FP8 with block scales, with the dequantized values "
            "(results.rows[].full_side_dequant; params.nvfp4.full_side_dequant), with one source as with several, "
            "and that FP8 weight's scale is not an unmatched name; an FP8 side that does not meet "
            "params.nvfp4.full_side_dequant.grid_rule (too coarse a grid, or a block scale that is not finite and "
            "positive) is not compared (unsupported), for quantized and unquantized "
            "tensors alike")
        if "nvfp4" not in params:               # NVFP4 の行を測らない部分実行でも、参照先の規則の文を出す
            params["nvfp4"] = {"full_side_dequant": _nvfp4.full_side_dequant_params()}
    if nfr:                                     # 有限でない値のフル精度側があったときだけ (所見 full_side_nonfinite)
        params["full_side_nonfinite"] = qf.FULL_NONFINITE_RULE
    if _subnormal_scale_rows(rows):             # F16 のスケールが正規数でないブロックがあったときだけ
        params["subnormal_scale"] = SUBNORMAL_SCALE_RULE
    if _k_zero_step_rows(rows):                 # K 系の step 0 の小ブロックに違いがあったときだけ
        params["k_zero_step"] = K_ZERO_STEP_RULE
    if qnf:                                     # 量子化側に有限でない値があったときだけ (所見 quant_side_nonfinite)
        params["quant_side_nonfinite"] = qf.QUANT_NONFINITE_RULE
    if max_tensor_elements is not None:         # 上限を指定した実行だけ (飛ばした本数によらない)
        params["max_tensor_elements"] = {"limit": max_tensor_elements, "source": "run argument (not a declaration key)",
                                         "rule": MAX_TENSOR_ELEMENTS_RULE}
        if any(_skipped(r) for r in rows):       # 飛ばしたものがあるときだけ「飛ばした」と書く (0 本なら同じだけ確かめた)
            notes.append(f"this run was given max_tensor_elements = {max_tensor_elements}: tensors with more elements "
                         "were skipped and not checked (results.skipped_too_large); a run with a limit checks less "
                         "than a run without one and is never a pass while any tensor is skipped")
        else:
            notes.append(f"this run was given max_tensor_elements = {max_tensor_elements}: no tensor has more elements, "
                         "so none was skipped and this run checked the same tensors as a run without the limit "
                         "(results.skipped_too_large)")
    if any("unknown_dtype" in r for r in rows):  # 知らない dtype の行があるときだけ
        params["unknown_dtype"] = UNKNOWN_DTYPE_RULE
        n_u = sum(1 for r in rows if "unknown_dtype" in r)
        n_ud = sum(1 for r in rows if "unknown_dtype" in r and r.get("kind") == "unsupported")
        notes.append(f"{n_u} matched tensor(s) have a dtype this version does not know (results.rows[].unknown_dtype): "
                     f"their values were not read; {n_u - n_ud} have identical bytes on both sides (sha256) and {n_ud} "
                     "are unsupported (not analyzed)")
    if any("full_side_quantized" in r for r in rows):   # 量子化済みのフル精度側の行があるときだけ
        params["full_side_quantized"] = FULL_SIDE_QUANTIZED_RULE
        notes.append(f"{sum(1 for r in rows if 'full_side_quantized' in r)} tensor(s) were not compared because their "
                     "full-precision side is itself quantized (results.rows[].full_side_quantized); they count as "
                     "unsupported, and the run is never a pass while they are there; give the full-precision original "
                     "as the full side")
    n_l1 = sum(1 for r in rows if "length1_dims_ignored" in r)
    if n_l1:                                    # 長さ 1 の次元を除いて比べた行があるときだけ (LENGTH1_DIMS_RULE)
        notes.append(f"{n_l1} tensor(s) of the quantized GGUF file are stored with extra dimensions of length 1 compared "
                     "with the full-precision shape and were compared in the full-precision shape, ignoring those "
                     "dimensions (results.summary.length1_dims_ignored); any other difference in shape, including extra "
                     "dimensions of length 1 on the full-precision side, is still a shape mismatch")
    ar_ = (results.get("mapping") or {}).get("arch_rules")
    if ar_:                                     # 構造ごとの変換規則で対応づけたときだけ (gguf_arch_rules)
        parts_ = ["the full-precision names are looked up as the converter does"]
        if "qk_permute" in ar_:
            parts_.append("attn_q / attn_k are expected in the converter's row order")
        if "norm_shift" in ar_:
            parts_.append("the norm weights that the converter shifts are compared after the same shift "
                          "(results.summary.norm_shift)")
        if "synthesized" in ar_:
            parts_.append("the tensors that the converter synthesizes are compared with the values of the rule under "
                          f"names starting with '{_gar.SYNTH_PREFIX}' (results.summary.synthesized)")
        if "mmproj_excluded" in ar_:
            parts_.append("the tensors that the converter writes to a separate mmproj file are not compared "
                          "(results.mapping.arch_rules.mmproj_excluded)")
        notes.append(f"the quantized GGUF's architecture {ar_['arch']} has its own conversion rules in this version "
                     "(results.mapping.arch_rules): " + "; ".join(parts_))
    if guard is not None and any(_mem_skipped(r) for r in rows):
        # 見張りが飛ばしたときだけ (飛ばさなければレポートは従来と同じバイト。使えるメモリを読めずに働かなかったことは
        # レポートの本体に入れず、runinfo と画面にだけ出す)
        params["memory_guard"] = {"fraction_of_available": MEMORY_GUARD_FRACTION,
                                  "bytes_per_element": dict(MEMORY_BYTES_PER_ELEMENT),
                                  "bytes_per_element_per_source": MEMORY_BYTES_PER_ELEMENT_PER_SOURCE,
                                  "source": "default of this run (an explicit max_tensor_elements replaces it; "
                                            "memory_guard = False / --no-memory-guard turns it off)",
                                  "rule": MEMORY_GUARD_RULE}
        notes.append("the memory guard skipped tensors whose estimated memory exceeded what was available "
                     "(results.skipped_memory); they were not checked, and a run on a machine with more free memory "
                     "checks more; the run is never a pass while any tensor is skipped")
    inputs = {"full": full.describe(), "quant": quant.describe()}
    if multi:                                   # フル精度側を複数渡したときだけ
        inputs["full_alt"] = [s_.describe() for s_ in fulls[1:]]
        params["declaration_defaults"] = {**DEFAULTS, SOURCES_KEY: False}
        params["full_sources"] = {"n_sources": len(fulls), "selection_rule": qms.SELECTION_RULE,
                                  "criterion": qms.CRITERION, "measurement": qms.MEASUREMENT,
                                  "consistency_rule": qms.CONSISTENCY_RULE, "ulp": qms.ULP_DEFINITION,
                                  "content_rules": qms.CONTENT_RULES_ON_ALL,
                                  "thresholds": {"max_of_bound": qms.MAX_OF_BOUND}}
        notes.extend([
            "several full-precision sources were given (inputs.full and inputs.full_alt): each tensor is measured "
            "against one source only and the first source, in the order given, on which it reproduces is taken "
            "(results.rows[].full_source); a tensor is never compared element by element against a mix of "
            "sources; when no source reproduces, the result on the first source on which the tensor is judged "
            "is reported",
            "results.rows[].full_source.agreement tells whether a tensor reproduces on all sources ('all'), only "
            "on the source taken ('this_only'), on some of them ('some') or on none ('none'), or is in only one "
            "source ('single_source'); a tensor that reproduces on one source only differs from the other sources "
            "at rounding boundaries, so check that this source is a plausible origin of that tensor",
            "accepting a reproduction on any of several sources is only sound when the sources are the same "
            "weights rounded or converted differently; results.full_sources.consistency compares the sources "
            f"tensor by tensor, and a tensor beyond that range or in only one source fails the default rule "
            f"{SOURCES_KEY} = false; the declared per-tensor content rules are applied to the measurement on every "
            "source that has the tensor",
        ])
        n_alt = sum(1 for r in rows if (r.get("full_source") or {}).get("index", 0) > 0
                    and r["full_source"]["reproduced_on"])
        if n_alt:
            notes.append(
                f"{n_alt} tensor(s) reproduced only on a source other than inputs.full "
                "(results.full_sources.chosen.by_source); the verdict accepts them because those sources were given "
                "as origins of these weights; that they are the origin is the user's statement, not something the "
                "check can confirm")
    rep = json_schema.make_report("quantstatic", inputs, params, results, notes)
    if guard is not None and guard.unreadable:  # 本体には入れない (<レポート名>.runinfo.json と画面)
        rep.setdefault(json_schema.RUNINFO_KEY, {})["memory_guard_not_applied"] = MEMORY_GUARD_NOT_APPLIED
    return rep
