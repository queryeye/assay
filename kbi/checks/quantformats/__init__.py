"""quantstatic の形式ごとの部分と、形式によらない測定の部品。

- ``base``: 登録表 (``QuantFormat``・``register``・``formats`` ほか)。
- ``source``: 読み口 (safetensors のフォルダ / GGUF のファイル)、活性化のスケールの名前、量子化されていない
  テンソルの完全一致の確認。
- ``measure``: 偏差の集計、ブロックの統計、``measure_affine`` (整数の符号のブロック量子化)、``measure_grid``
  (浮動小数の格子)、ブロック単位のスケールの補助。
- ``spectral``: スペクトル指標。
- 形式: ``gguf`` (種別 "affine")、``fp8`` (種別 "fp8")、``f16`` (種別 "f16")、``nvfp4`` (種別 "nvfp4")、``exl3`` (種別
  "exl3")、``gguf_codebook`` (種別 "codebook"。GGUF の IQ 系)。この順に登録する。

新しい形式は、このフォルダに ``QuantFormat`` の部分クラスを持つファイルを 1 つ足し、下の登録の並びに加える
(kind は rows[].kind の値で、既存と重ならないこと)。
"""
from __future__ import annotations

from .base import (MeasureContext, QuantFormat, blas_thread_sensitive_kinds, derived_pairs_all, detect_kind, formats,  # noqa: F401
                   full_name_for_any, get, full_side_aux_for, is_aux_name_any, mapping_info_all, pair_with_formats, quant_kinds, register,
                   unscaled_kinds)
from .measure import (FULL_NONFINITE_RULE, QUANT_NONFINITE_RULE, full_nonfinite,  # noqa: F401
                      full_nonfinite_reason)
from . import gguf as _gguf
from . import fp8 as _fp8
from . import f16 as _f16
from . import nvfp4 as _nvfp4
from . import exl3 as _exl3
from . import gguf_codebook as _gguf_codebook

for _m in (_gguf, _fp8, _f16, _nvfp4, _exl3, _gguf_codebook):
    register(_m.FORMAT)
del _m
