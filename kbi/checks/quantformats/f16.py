"""スケールの無い F16 の格子 (種別 "f16"): フル精度側が F16 以外で、量子化側が F16 のテンソル
(safetensors でも GGUF でもよい)。量子化ステップは F16 の格子間隔 (``measure.measure_grid``、スケール 1)。
再量子化のバイト照合は行わない (requant の項目を持たない)。GGUF の attn_q / attn_k の並べ替えの有無は、ほかの種別と同じく
データから選ぶ (``io_gguf_ext.choose_transform``。記録は行の ``transform_choice``)。"""
from __future__ import annotations

import numpy as np

from ...core import io_safetensors as io
from ...core import io_gguf_ext as ige
from ...core import io_ext as iox
from .base import MeasureContext, QuantFormat
from .measure import measure_grid
from .spectral import _sel


class F16Grid(QuantFormat):
    kind = "f16"
    has_scale = False

    def detect(self, full, fn, quant, qn) -> bool:
        return quant.dtype(qn) == "F16" and full.dtype(fn) != "F16"

    def measure(self, ctx: MeasureContext):
        quant, qn, tr, X, row = ctx.quant, ctx.qn, ctx.tr, ctx.X, ctx.row
        want, pieces = ctx.want, ctx.pieces
        mk, align = None, 1
        F = iox.HALF_FORMATS["f16"]
        codes_raw = (io.load_raw(quant.st[qn]).view("<u2") if quant.kind == "safetensors"
                     else np.frombuffer(quant.g.raw_bytes(qn), "<u2"))
        if ige.is_fixed_transform(tr):         # 規則で決まった変換 (norm に足す値など) は選ばずに当てる
            X = ige.apply_transform(X, tr)
        elif tr is not None:
            # 並べ替えの有無は、量子化された型・量子化されていないテンソルと同じ規則 (io_gguf_ext.choose_transform) で、
            # 格納された F16 の値に近い側をデータから選ぶ
            Y = np.asarray(codes_raw).view("<f2").reshape(X.shape).astype(np.float32)
            X, row["transform_choice"] = ige.choose_transform(X, tr, Y)
            del Y
        res = {"format": "f16", "format_status": "determined",
               "format_evidence": [{"source": "dtype", "value": "F16", "format": "f16"}],
               "scale": {"kind": "absent"}}
        stats, D, N, NI = measure_grid(X, codes_raw, None, F, 0.0, want)
        stats["blocks"] = None
        stats["blocks_note"] = "no scale (float grid); block statistics not applicable"
        row.update({"scheme": res, "stats": stats})
        if pieces:
            C = np.asarray(codes_raw).reshape(X.shape)

            def mk(e, a, b, X=X, C=C, F=F):
                return measure_grid(_sel(X, e, a, b), _sel(C, e, a, b), None, F, 0.0,
                                    True)[1:]
        return X, D, N, NI, mk, align


FORMAT = F16Grid()
