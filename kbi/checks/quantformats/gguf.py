"""GGUF のブロック量子化 (種別 "affine"): Q8_0 / Q4_0 / Q4_1 / Q5_0 / Q5_1 と K 系 (Q2_K〜Q6_K)。

- 種別の判定: 量子化側が GGUF で、型が ``io_gguf_ext.AFFINE_TYPES`` にある。
- 名前の対応づけ: GGUF どうしは同名。safetensors → GGUF は gguf パッケージの TensorNameMap で引き、
  llama 系の attn_q / attn_k は変換時の行の並べ替えの有無を実データで選ぶ (``io_gguf_ext``)。構造ごとの変換規則が
  ある構造 (``kbi.core.gguf_arch_rules``) は、その規則で名前を引き、norm に足す値を当て、変換が合成するテンソルを
  フル精度側の仮の名前と対にする。
- 復元と測定: 復元値 y とフル精度値 x の差を (小) ブロックのスケール単位で測る (``measure.measure_affine``)。
- 再量子化: ``gguf.quants.quantize`` が持つ型だけ、自前で量子化してバイト列を照合する。K 系は再現しない
  (imatrix の記録があればその旨も理由に書く)。
"""
from __future__ import annotations

import numpy as np

from ...core import gguf_arch_rules as gar
from ...core import io_gguf as ig
from ...core import io_gguf_ext as ige
from .base import MeasureContext, QuantFormat
from .measure import CHUNK_ELEMS, measure_affine
from .spectral import _sel


def _selfcheck_mismatch(Y: np.ndarray, step: np.ndarray, off: np.ndarray) -> int:
    """復元の自己確認: 復元値 Y を (step, off) で符号に戻して組み立て直し、Y と違う要素の数。要素ごとの式なので、
    かたまり (``measure.CHUNK_ELEMS`` 要素) ごとに計算する (テンソル全体の float64 の符号と組み立て直した値を
    同時に持たない。実物の大きなテンソルで、これがピークのメモリを要素あたり 12 バイトほど押し上げていた)。
    値は全体を一度に計算したときと同じ。"""
    y, s, o = Y.reshape(-1), step.reshape(-1), off.reshape(-1)
    n = 0
    for a in range(0, y.size, CHUNK_ELEMS):
        b = a + CHUNK_ELEMS
        sa, oa = s[a:b], o[a:b]
        level = np.rint((y[a:b].astype(np.float64) - oa) / np.where(sa == 0, 1, sa))
        recon = (sa * level.astype(np.float32) + oa).astype(np.float32)
        n += int((recon != y[a:b]).sum())
    return n


class GGUFAffine(QuantFormat):
    kind = "affine"
    has_scale = True

    def detect(self, full, fn, quant, qn) -> bool:
        return quant.kind == "gguf" and quant.g[qn].qtype in ige.AFFINE_TYPES

    def pair(self, full, quant):
        fnames, qnames = full.names(), quant.names()
        info: dict = {}
        if full.kind == "gguf" and quant.kind == "gguf":
            scale = []
            qset = set(qnames)
            pairs = [(n, n, None) for n in fnames if n in qset]
            un_f = [n for n in fnames if n not in qset]
            un_q = sorted(qset - set(fnames))
            info["method"] = "identical names (gguf to gguf)"
        elif full.kind == "safetensors" and quant.kind == "gguf":
            scale = []
            mp, un_f, minfo, syn = ige.hf_to_gguf_map_ex(quant.g, fnames, {n: full.shape(n) for n in fnames},
                                                         {n: full.dtype(n) for n in fnames}, full.config)
            pairs = [(hn, gn, tr) for hn, (gn, tr) in sorted(mp.items())]
            if syn is not None:
                # 変換が合成して書くテンソル (構造ごとの規則。gguf_arch_rules): フル精度側に仮の名前 (全要素が規則の値の
                # テンソル) を作って対にする。量子化側に無いものは、仮の名前を対応しなかったフル精度側の名前に数える
                taken = []
                for s_ in syn["pairs"]:
                    try:
                        full.add_constant(s_["full"], s_["shape"], s_["value"])
                    except ValueError:          # フル精度側に同じ名前のテンソルがある: 対にしない (量子化側は対応なし)
                        taken.append(s_["full"])
                        continue
                    if full.derived is None:
                        full.derived = {}
                    full.derived[(s_["full"], s_["quant"])] = s_["record"]
                    pairs.append((s_["full"], s_["quant"], None))
                un_f = list(un_f) + list(syn["missing"])
                si_ = (minfo.get("arch_rules") or {}).get("synthesized")
                if taken and si_ is not None:   # 記録の本数を、実際に対にした本数に合わせる (名前が既にあったものは除く)
                    si_["n_tensors"] -= len(taken)
                    si_["n_name_taken"] = len(taken)
                    si_["name_taken"] = taken[:50]
                    si_["name_taken_rule"] = ("the full-precision side already has a tensor with this name, so the "
                                              "synthesized tensor was not paired and the GGUF tensor is unmatched")
            used = {gn for _, gn, _ in pairs}
            un_q = sorted(set(qnames) - used)
            info.update(minfo)
            if gar.ROPE_FREQS in un_q:          # 変換が config.json から計算して書くテンソル: 式の値と照合する
                rec = gar.check_rope_freqs(minfo.get("arch"), quant.g[gar.ROPE_FREQS].qtype, quant.shape(gar.ROPE_FREQS),
                                           lambda: quant.load_float(gar.ROPE_FREQS), full.config)
                if rec is not None:
                    info["converter_tensors"] = {"rule": gar.ROPE_FREQS_RULE, "tolerance_rule": gar.ROPE_FREQS_TOLERANCE_RULE,
                                                 "tensors": [rec]}
                    if rec["status"] == "confirmed":        # 値を確かめたので、対応しなかった名前には数えない
                        un_q.remove(gar.ROPE_FREQS)
            info["method"] = "gguf TensorNameMap (hf -> gguf)"
            info["n_transformed"] = sum(1 for p in pairs if p[2])
            info["transforms"] = sorted({p[2]["op"] for p in pairs if p[2]})
        else:
            return None
        return pairs, sorted(un_f), un_q, scale, info

    def measure(self, ctx: MeasureContext):
        quant, qn, tr, X, row = ctx.quant, ctx.qn, ctx.tr, ctx.X, ctx.row
        want, pieces, requant = ctx.want, ctx.pieces, ctx.requant
        mk, align = None, 1
        g = quant.g
        try:
            Y = g.dequantize(qn)
        except ig.UnsupportedQuantType as e:
            row.update({"kind": "unsupported", "reason": str(e)})
            return None
        if ige.is_fixed_transform(tr):         # 規則で決まった変換 (norm に足す値など) は選ばずに当てる
            X = ige.apply_transform(X, tr)
        elif tr is not None:
            X, row["transform_choice"] = ige.choose_transform(X, tr, Y)
        step, off, lo, hi, unrounded = ige.affine_params(g, qn)
        qt = g[qn].qtype
        row["scheme"] = {"qtype": qt, "block_elems": ige.AFFINE_TYPES[qt][0],
                         "subblock_elems": ige.SUBBLOCK.get(qt),
                         "levels": [lo, hi], "step": "per (sub-)block scale",
                         "expected_step_rule": list(ige.EXPECTED_STEP_RULE[qt]),
                         "codes_from_unrounded_scale": unrounded,
                         "decoder_selfcheck_mismatch": _selfcheck_mismatch(Y, step, off)}
        stats, D, N, NI = measure_affine(X, Y, step, off, lo, hi, unrounded, want, qtype=qt)
        row["stats"] = stats
        if pieces:
            def mk(e, a, b, X=X, Y=Y, step=step, off=off):
                return measure_affine(_sel(X, e, a, b), _sel(Y, e, a, b), _sel(step, e, a, b),
                                      _sel(off, e, a, b), lo, hi, unrounded, True, qtype=qt)[1:]
        else:
            del Y, step, off
        if requant:
            if qt in ige.REQUANTIZABLE:
                mine = ige.quantize(X.astype(np.float32), qt)
                theirs = g.raw_bytes(qn)
                same = mine == theirs
                row["requant"] = {"attempted": True, "quantizer": f"gguf.quants.quantize "
                                  f"(gguf {ige.gguf_version()})",
                                  "bytes_identical": same, "reproduced": same,
                                  "n_bytes": len(theirs),
                                  "n_bytes_differ": int(np.count_nonzero(
                                      np.frombuffer(mine, np.uint8) != np.frombuffer(theirs, np.uint8)))
                                  if len(mine) == len(theirs) else None}
            else:
                reason = [f"gguf.quants has no quantizer for {qt}"]
                if g.field("quantize.imatrix.file") is not None:
                    reason.append("file metadata records an importance matrix (quantize.imatrix.*); "
                                  "reproducing requires the same imatrix and llama.cpp version")
                row["requant"] = {"attempted": False, "reason": "; ".join(reason)}
        else:
            row["requant"] = {"attempted": False, "reason": "requant disabled (requant=False)"}
        return X, D, N, NI, mk, align

    def params_expected_step(self, rows=None) -> dict:
        return {
            "gguf": {t: list(v) for t, v in sorted(ige.EXPECTED_STEP_RULE.items())} if ig.HAVE_GGUF
            else None,
            "gguf_rules": {"amax": "|step| = amax / n (reference nmax; for n = |lo| the sign puts "
                                   "the largest-|x| element on lo)",
                           "minmax": "step = (max - min) / hi, offset = min",
                           "minmax0": "m = min(min(x), 0); step = (max - m) / hi, offset = m"},
        }

    def params_extra(self, rows=None) -> dict:
        return {"gguf_version": ige.gguf_version() if ig.HAVE_GGUF else None}


FORMAT = GGUFAffine()
