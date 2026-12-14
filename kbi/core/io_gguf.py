"""GGUF の読み込み (``gguf`` パッケージ経由。任意依存)。

- ``GGUFIndex.open(path)``: テンソル名 → (型, 論理形状 [numpy の向き], 生バイト) の索引と、メタデータ。
  論理形状は numpy の向き (GGUF の ne を逆順にしたもの) で、2 次元の重みは HF と同じ [出力, 入力]。
  開く前に ``gguf_layout.check_kv_limits`` で KV の配列の大きさなどの上限を確かめる (超えれば ``GGUFLayoutError``)。
- ``dequantize(name)``: ``gguf.quants.dequantize`` で float32 に復元する。``gguf`` が復元できない型は
  ``UnsupportedQuantType`` を投げる (呼び出し側が「未対応」として数える)。
- ``HAVE_GGUF``: ``gguf`` パッケージが入っているか。``kbi.checks.files`` は GGUF のヘッダとメタデータを
  ``kbi.core.gguf_layout`` (標準ライブラリだけ) で読み、tokenizer とメタデータを原盤と比べるかどうか
  (無ければ所見 ``gguf_not_inspected``) と、先頭が GGUF のファイルを読めない GGUF として退ける判定
  (``_gguf_reject_reason``) をするかどうかをこの値で決める。このモジュールの ``GGUFIndex`` は使わない。
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from . import gguf_layout

try:
    import gguf
    from gguf import GGMLQuantizationType as QT
    from gguf import quants as gq
    HAVE_GGUF = True
except ImportError:          # pragma: no cover - 任意依存
    gguf = None
    QT = None
    gq = None
    HAVE_GGUF = False


class UnsupportedQuantType(NotImplementedError):
    pass


def _require():
    if not HAVE_GGUF:
        raise ImportError("GGUF の読み込みには gguf パッケージが必要 (pip install gguf)")


@dataclass(frozen=True)
class GGUFTensor:
    name: str
    qtype: str             # GGMLQuantizationType の名前 (Q4_K など)
    shape: tuple           # 論理形状 (numpy の向き)
    nbytes: int
    index: int             # reader.tensors の添字


class GGUFIndex:
    def __init__(self, path: str):
        _require()
        self.path = os.path.abspath(path)
        # gguf パッケージは KV の配列を要素ごとに展開するので、先に上限を確かめる (超えれば GGUFLayoutError)
        gguf_layout.check_kv_limits(self.path)
        self.reader = gguf.GGUFReader(self.path, "r")
        self.tensors: dict = {}
        for i, t in enumerate(self.reader.tensors):
            shape = tuple(int(x) for x in reversed(list(t.shape)))
            self.tensors[t.name] = GGUFTensor(name=t.name, qtype=t.tensor_type.name, shape=shape,
                                              nbytes=int(t.n_bytes), index=i)

    @classmethod
    def open(cls, path: str) -> "GGUFIndex":
        return cls(path)

    def __contains__(self, name):
        return name in self.tensors

    def __getitem__(self, name) -> GGUFTensor:
        return self.tensors[name]

    def names(self) -> list:
        return sorted(self.tensors)

    # ---- metadata
    def field(self, key, default=None):
        f = self.reader.fields.get(key)
        if f is None:
            return default
        try:
            return f.contents()
        except Exception:          # 壊れたフィールドは値なしとして扱う
            return default

    def field_keys(self) -> list:
        return sorted(self.reader.fields)

    @property
    def arch(self):
        return self.field("general.architecture")

    def type_counts(self) -> dict:
        out: dict = {}
        for t in self.tensors.values():
            out[t.qtype] = out.get(t.qtype, 0) + 1
        return dict(sorted(out.items()))

    def describe(self) -> dict:
        keep = ("general.architecture", "general.name", "general.file_type",
                "general.quantization_version", "quantize.imatrix.file",
                "quantize.imatrix.dataset", "quantize.imatrix.entries_count",
                "quantize.imatrix.chunks_count")
        return {"path": self.path, "format": "gguf", "bytes": os.path.getsize(self.path),
                "n_tensors": len(self.tensors), "tensor_types": self.type_counts(),
                "metadata": {k: self.field(k) for k in keep if k in self.reader.fields}}

    # ---- data
    def raw(self, name) -> np.ndarray:
        """生データ (reader の配列。量子化型は [行, バイト] の uint8)。memmap なのでコピーして返す。"""
        return np.array(self.reader.tensors[self.tensors[name].index].data)

    def raw_bytes(self, name) -> bytes:
        return np.ascontiguousarray(self.raw(name)).view(np.uint8).tobytes()

    def dequantize(self, name) -> np.ndarray:
        t = self.tensors[name]
        data = self.raw(name)
        try:
            out = gq.dequantize(data, QT[t.qtype])
        except NotImplementedError as e:
            raise UnsupportedQuantType(f"{name}: {t.qtype} ({e})") from e
        return np.asarray(out, dtype=np.float32).reshape(t.shape)
