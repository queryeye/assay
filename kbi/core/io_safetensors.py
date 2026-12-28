"""safetensors のシャード横断読み込みと、base / 派生の突合。

依存は numpy のみ (safetensors パッケージは使わない)。ヘッダを自前で読み、
テンソル単位で必要なバイト範囲だけを読む。NFS 上の数十 GB のシャードでも、
読むのは対象テンソルの分だけになる。

- ``ShardIndex.from_dir``: ディレクトリ内の ``*.safetensors`` を走査し、テンソル名 →
  (ファイル, dtype, shape, 絶対オフセット, バイト数) の索引を作る。ファイルごとの
  ``__metadata__`` も保持する。``model.safetensors.index.json`` があれば weight_map
  との食い違いを記録する (判定はしない)。
- ``tensor_sha256``: 1 テンソルのバイト列の sha256。
- ``load_tensor`` / ``load_tensors``: 選択読み込み。BF16 / F16 / F32 は float32、F64 は float64 で返す。
  F8_E4M3 / F8_E5M2 は符号化された値 (スケールを掛ける前) を float32 で返す。F8_E8M0 (指数だけの 8 ビット。スケールに
  使われる) は符号 (uint8、0〜255) のまま返す (値には直さない)。
- 知らない dtype: ``DTYPE_SIZE`` に無い dtype は、既定では ``SafetensorsFormatError`` (``UnknownDtypeError``)。
  ``ShardIndex.from_dir(root, unknown_dtype="keep")`` なら索引に残す (バイト範囲は begin・end から取る。要素の
  バイト数が分からないので「バイト範囲 = 要素数 × 大きさ」の検査だけはそのテンソルについて行わず、
  ``ShardIndex.unknown_dtype`` と ``describe()["unknown_dtype"]`` に記録する)。sha256 は取れるが、値は読めない
  (``load_tensor`` は ``UnknownDtypeError``)。
- FP8: ``FloatFormat`` (E4M3FN / E5M2 の符号表)、``decode_float_codes`` (符号 → 値)、``load_raw`` (テンソルの
  バイト列)。
- ``compare_keys``: キー集合・dtype・shape の突合 (ハッシュなし、ヘッダだけで済む)。
- ``diff_models``: 共通テンソルの sha256 を両側で取り、変更テンソルを列挙する。

テンソルの「クラス」は
``name.split(".")[-2]`` (例: ``...mlp.down_proj.weight`` → ``down_proj``)。
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

from . import infile, limits, safetensors_layout as stl

# safetensors の dtype 名 → 1 要素のバイト数
DTYPE_SIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

# ヘッダ長の上限 (100MiB。公式の実装の上限 100_000_000 バイトより少し大きい。構造の検査は
# safetensors_layout.MAX_HEADER_BYTES で公式と同じ上限を見る)。壊れたファイルや悪意ある巨大ヘッダを弾く。
MAX_HEADER_BYTES = 100 * 1024 * 1024

HASH_BUF = 8 << 20
UNKNOWN_DTYPE_LISTED = 50           # describe() に名前を載せる知らない dtype のテンソルの数 (残りは件数)


class SafetensorsFormatError(ValueError):
    """safetensors のヘッダが規約に合わない。"""


class UnknownDtypeError(SafetensorsFormatError):
    """``DTYPE_SIZE`` に無い dtype (この版が知らない型)。"""


class NoSafetensorsError(FileNotFoundError):
    """フォルダの直下に safetensors の重みが無い (CLI の終了コード 2。文は日本語で、``en`` に同じ内容の英語を持つ)。"""

    def __init__(self, root: str):
        pk = infile.pickle_like(root)
        more = len(pk) - 3
        ja = "、".join(pk[:3]) + (f" ほか {more} 個" if more > 0 else "")
        en = ", ".join(pk[:3]) + (f" and {more} more" if more > 0 else "")
        super().__init__(f"{root}: フォルダの直下に safetensors の重みが無い" + (
            f"。pickle 形式らしい {ja} は読まない (中身の走査は assay files で行う)" if pk else ""))
        self.en = f"{root}: no safetensors weights directly in the folder" + (
            f"; pickle-like files ({en}) are not read (use assay files to scan them)" if pk else "")


UNKNOWN_DTYPE_ERROR, UNKNOWN_DTYPE_KEEP = "error", "keep"
# 知らない dtype のテンソルについて行えなかった検査の記録 (describe()["unknown_dtype"]["not_checked"])
UNKNOWN_DTYPE_NOT_CHECKED = ("the element size of an unknown dtype is not known, so 'byte range = number of elements x "
                             "element size' was not checked for these tensors; their bytes can be hashed but their "
                             "values cannot be read")


@dataclass(frozen=True)
class TensorInfo:
    name: str
    path: str          # シャードファイルの絶対パス
    dtype: str         # safetensors の dtype 名 (BF16 など)
    shape: tuple       # int のタプル
    offset: int        # ファイル先頭からの絶対オフセット
    nbytes: int

    @property
    def file(self) -> str:
        return os.path.basename(self.path)


@dataclass
class ShardIndex:
    root: str
    files: list                      # シャードのファイル名 (ソート済み)
    file_sizes: dict                 # ファイル名 → バイト数
    tensors: dict                    # テンソル名 → TensorInfo
    metadata: dict                   # ファイル名 → __metadata__ (無ければ None)
    index_json_mismatch: list = field(default_factory=list)  # weight_map との食い違い
    unknown_dtype: dict = field(default_factory=dict)        # テンソル名 → 知らない dtype (unknown_dtype="keep" のとき)

    @classmethod
    def from_dir(cls, root: str, unknown_dtype: str = UNKNOWN_DTYPE_ERROR,
                 deep_metadata: bool = False) -> "ShardIndex":
        """unknown_dtype: ``DTYPE_SIZE`` に無い dtype のテンソルの扱い。"error" (既定) は ``UnknownDtypeError``、
        "keep" は索引に残す (大きさの検査だけ行わず、``unknown_dtype`` に記録する)。
        deep_metadata: 入れ子が ``limits.MAX_JSON_DEPTH`` 段より深い ``__metadata__`` も受け取るか。受け取らなければ (既定)
        ``SafetensorsFormatError`` (レポートに書くときの再帰で止まるため)。"""
        if unknown_dtype not in (UNKNOWN_DTYPE_ERROR, UNKNOWN_DTYPE_KEEP):
            raise ValueError(f"unknown_dtype must be 'error' or 'keep': {unknown_dtype!r}")
        keep = unknown_dtype == UNKNOWN_DTYPE_KEEP
        root = os.path.abspath(root)
        files = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
        if not files:
            raise NoSafetensorsError(root)
        tensors: dict = {}
        metadata: dict = {}
        sizes: dict = {}
        unknown: dict = {}
        for f in files:
            p = os.path.join(root, f)
            hdr, meta, data_start, fsize = read_header(p)
            if not deep_metadata and stl.too_deep(meta):
                raise SafetensorsFormatError(f"{p}: __metadata__ is nested deeper than {limits.MAX_JSON_DEPTH} levels")
            sizes[f] = fsize
            metadata[f] = meta
            spans = []
            for name, info in hdr.items():
                if name in tensors:
                    raise SafetensorsFormatError(
                        f"tensor {name!r} appears in both {tensors[name].file} and {f}")
                tensors[name] = t = _tensor_info(name, p, info, data_start, fsize, keep_unknown=keep)
                if t.dtype not in DTYPE_SIZE:
                    unknown[name] = t.dtype
                if t.nbytes:
                    spans.append((t.offset, t.offset + t.nbytes, name))
            _check_no_overlap(p, spans)
        mismatch = _check_index_json(root, tensors)
        return cls(root=root, files=files, file_sizes=sizes, tensors=tensors,
                   metadata=metadata, index_json_mismatch=mismatch, unknown_dtype=unknown)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def __getitem__(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def names(self) -> list:
        return sorted(self.tensors)

    def describe(self) -> dict:
        """レポートの inputs 欄に載せる要約 (パス・ファイル・サイズ・メタデータ)。"""
        d = {
            "path": self.root,
            "files": [{"name": f, "bytes": self.file_sizes[f]} for f in self.files],
            "n_tensors": len(self.tensors),
            "safetensors_metadata": {f: self.metadata[f] for f in self.files},
            "index_json_mismatch": list(self.index_json_mismatch),
        }
        if self.unknown_dtype:                  # 知らない dtype があるときだけ (無い入力のレポートは変わらない)
            by: dict = {}
            for dt in self.unknown_dtype.values():
                by[dt] = by.get(dt, 0) + 1
            names = sorted(self.unknown_dtype)
            d["unknown_dtype"] = {"n_tensors": len(names), "dtypes": dict(sorted(by.items())),
                                  "tensors": names[:UNKNOWN_DTYPE_LISTED],
                                  "n_omitted": max(0, len(names) - UNKNOWN_DTYPE_LISTED),
                                  "not_checked": UNKNOWN_DTYPE_NOT_CHECKED}
        return d


def read_header(path: str):
    """(テンソルのヘッダ dict, __metadata__ or None, データ部の開始オフセット, ファイルサイズ)"""
    st = os.stat(path)
    if not stat.S_ISREG(st.st_mode):            # 名前つきパイプなどは、開くと読み終わらないことがある
        raise SafetensorsFormatError(f"{path}: not a regular file")
    fsize = st.st_size
    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) != 8:
            raise SafetensorsFormatError(f"{path}: file shorter than 8 bytes")
        n = struct.unpack("<Q", head)[0]
        if n > MAX_HEADER_BYTES or 8 + n > fsize:
            raise SafetensorsFormatError(f"{path}: header length {n} out of range")
        raw = fh.read(n)
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SafetensorsFormatError(f"{path}: header is not valid JSON: {e}") from e
    except RecursionError:
        raise SafetensorsFormatError(f"{path}: header is nested too deeply to be read as JSON") from None
    if not isinstance(hdr, dict):
        raise SafetensorsFormatError(f"{path}: header is not a JSON object")
    meta = hdr.pop("__metadata__", None)
    if meta is not None and not isinstance(meta, dict):
        raise SafetensorsFormatError(f"{path}: __metadata__ is not an object")
    return hdr, meta, 8 + n, fsize


def _tensor_info(name, path, info, data_start, fsize, keep_unknown: bool = False) -> TensorInfo:
    try:
        dtype = info["dtype"]
        shape = tuple(int(x) for x in info["shape"])
        b, e = (int(x) for x in info["data_offsets"])
    except (KeyError, TypeError, ValueError) as ex:
        raise SafetensorsFormatError(f"{path}: bad entry for {name!r}: {ex}") from ex
    known = isinstance(dtype, str) and dtype in DTYPE_SIZE
    if not known and not (keep_unknown and isinstance(dtype, str)):
        raise UnknownDtypeError(f"{path}: {name!r} has unknown dtype {dtype!r}")
    if any(s < 0 for s in shape):
        raise SafetensorsFormatError(f"{path}: {name!r} has negative dim")
    if not known:
        # 知らない dtype (keep): 要素のバイト数が分からないので、範囲の向きだけを確かめる (大きさの検査はしない)
        if not (0 <= b <= e):
            raise SafetensorsFormatError(f"{path}: {name!r} byte range [{b},{e}) is not a range")
    else:
        n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if not (0 <= b <= e) or e - b != n_elem * DTYPE_SIZE[dtype]:
            raise SafetensorsFormatError(
                f"{path}: {name!r} byte range [{b},{e}) does not match {dtype}{list(shape)}")
    if data_start + e > fsize:
        raise SafetensorsFormatError(f"{path}: {name!r} extends past end of file")
    return TensorInfo(name=name, path=path, dtype=dtype, shape=shape,
                      offset=data_start + b, nbytes=e - b)


def _check_no_overlap(path: str, spans: list) -> None:
    """1 つのファイルの中で、テンソルのバイト範囲 (長さ 0 のものは除く) が重なっていたら ``SafetensorsFormatError``。
    同じバイトを何本ものテンソルが指すファイルを読むと、読む量が本数 × 大きさに増えるため (公式の実装も重なりを拒む)。"""
    spans.sort()
    for (b0, e0, n0), (b1, _e1, n1) in zip(spans, spans[1:]):
        if b1 < e0:
            raise SafetensorsFormatError(f"{path}: byte ranges of {n0!r} and {n1!r} overlap")


def _check_index_json(root: str, tensors: dict) -> list:
    p = os.path.join(root, "model.safetensors.index.json")
    if not os.path.exists(p):
        return []
    if not os.path.isfile(p):                   # 名前つきパイプなどは開かない
        return [{"problem": "index_json_unreadable", "detail": "not a regular file"}]
    try:
        with open(p, "r", encoding="utf-8") as fh:
            wm = json.load(fh).get("weight_map", {})
    except (OSError, json.JSONDecodeError, AttributeError, UnicodeDecodeError, RecursionError) as e:
        det = str(e) if isinstance(e, (OSError, json.JSONDecodeError, AttributeError)) else type(e).__name__
        return [{"problem": "index_json_unreadable", "detail": det}]
    if not isinstance(wm, dict):
        return [{"problem": "index_json_unreadable", "detail": "weight_map is not an object"}]
    out = []
    for name in sorted(set(wm) | set(tensors)):
        actual = tensors[name].file if name in tensors else None
        declared = wm.get(name)
        if actual != declared:
            out.append({"tensor": name, "index_json": declared, "actual": actual})
    return out


# --------------------------------------------------------------------------- hashing

def tensor_sha256(info: TensorInfo, buf: int = HASH_BUF) -> str:
    h = hashlib.sha256()
    with open(info.path, "rb") as fh:
        fh.seek(info.offset)
        left = info.nbytes
        while left > 0:
            b = fh.read(min(buf, left))
            if not b:
                raise OSError(f"short read in {info.path} for {info.name}")
            h.update(b)
            left -= len(b)
    return h.hexdigest()


# 浮動小数の dtype の、符号を除いたビットの型と境: |bits| == inf の並び → inf、それより大きい → NaN。E4M3 (fn) は inf を
# 持たず、0x7F だけが NaN (inf の欄は None)
_NONFINITE_BITS = {
    "BF16": ("<u2", 0x7FFF, 0x7F80), "F16": ("<u2", 0x7FFF, 0x7C00),
    "F32": ("<u4", 0x7FFFFFFF, 0x7F800000), "F64": ("<u8", 0x7FFFFFFFFFFFFFFF, 0x7FF0000000000000),
    "F8_E5M2": ("u1", 0x7F, 0x7C), "F8_E4M3": ("u1", 0x7F, None),
}


def _count_nonfinite_bits(b: bytes, dtype: str) -> tuple:
    """バイト列 b (dtype の要素の並び) の NaN と ±inf の数 (ビットの並びで数える。値に直さない)。"""
    dt, absmask, inf = _NONFINITE_BITS[dtype]
    a = np.frombuffer(b, dtype=dt) & np.array(absmask, dtype=dt)
    if inf is None:
        return int(np.count_nonzero(a == 0x7F)), 0
    k = int(np.count_nonzero(a >= np.array(inf, dtype=dt)))
    if not k:
        return 0, 0
    n_inf = int(np.count_nonzero(a == np.array(inf, dtype=dt)))
    return k - n_inf, n_inf


def tensor_sha256_nonfinite(info: TensorInfo, buf: int = HASH_BUF) -> tuple:
    """``tensor_sha256`` と同じ sha256 と、浮動小数の dtype なら同じ読み込みで数えた NaN・±inf の数
    ({"n_nan", "n_inf"}。どれも有限か浮動小数でない dtype なら None)。読むのは 1 回 (かたまりごと)。"""
    h = hashlib.sha256()
    spec = _NONFINITE_BITS.get(info.dtype)
    size = DTYPE_SIZE.get(info.dtype, 1)
    buf = max(size, buf - buf % size)           # かたまりの境を要素の境にそろえる
    n_nan = n_inf = 0
    with open(info.path, "rb") as fh:
        fh.seek(info.offset)
        left = info.nbytes
        while left > 0:
            b = fh.read(min(buf, left))
            if not b:
                raise OSError(f"short read in {info.path} for {info.name}")
            h.update(b)
            if spec is not None and len(b) % size == 0:
                a_, i_ = _count_nonfinite_bits(b, info.dtype)
                n_nan += a_
                n_inf += i_
            left -= len(b)
    nf = {"n_nan": n_nan, "n_inf": n_inf} if (n_nan or n_inf) else None
    return h.hexdigest(), nf


def hash_tensors(index: ShardIndex, names: Iterable[str], workers: int = 4,
                 progress: Callable[[int, int], None] | None = None) -> dict:
    """{name: sha256}。名前の順序に依存しない (返り値は dict)。"""
    names = list(names)
    out = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (n, h) in enumerate(ex.map(lambda n: (n, tensor_sha256(index[n])), names)):
            out[n] = h
            if progress:
                progress(i + 1, len(names))
    return out


# --------------------------------------------------------------------------- loading

def load_tensor(info: TensorInfo) -> np.ndarray:
    """1 テンソルを読む。浮動小数は BF16/F16/F32 → float32、F64 → float64。整数はそのまま。F8_E8M0 は符号 (uint8)
    のまま (値には直さない)。知らない dtype は ``UnknownDtypeError`` (読む前に)。"""
    if info.dtype not in DTYPE_SIZE:
        raise UnknownDtypeError(f"{info.path}: {info.name!r} has unknown dtype {info.dtype!r}; its values cannot be read")
    raw = np.fromfile(info.path, dtype=np.uint8, count=info.nbytes, offset=info.offset)
    if raw.size != info.nbytes:
        raise OSError(f"short read in {info.path} for {info.name}")
    dt = info.dtype
    if dt == "BF16":
        a = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    elif dt == "F16":
        a = raw.view("<f2").astype(np.float32)
    elif dt == "F32":
        a = raw.view("<f4").copy()
    elif dt == "F64":
        a = raw.view("<f8").copy()
    elif dt in ("F8_E4M3", "F8_E5M2"):
        # 符号化された値そのもの (スケールは掛けない)。
        a = decode_float_codes(raw, FP8_FORMATS[_FP8_DTYPE_FMT[dt]]).astype(np.float32)
    else:
        np_dt = {"BOOL": "?", "U8": "u1", "I8": "i1", "F8_E8M0": "u1", "I16": "<i2", "U16": "<u2",
                 "I32": "<i4", "U32": "<u4", "I64": "<i8", "U64": "<u8"}[dt]
        a = raw.view(np_dt).copy()
    return a.reshape(info.shape)


def load_tensors(index: ShardIndex, names: Iterable[str]) -> dict:
    return {n: load_tensor(index[n]) for n in names}


# --------------------------------------------------------------------------- comparison

def tensor_class(name: str) -> str:
    """テンソル名の末尾から 2 番目の要素 (down_proj.weight → down_proj)。"""
    parts = name.split(".")
    return parts[-2] if len(parts) >= 2 else parts[0]


def compare_keys(base: ShardIndex, deriv: ShardIndex) -> dict:
    """キー集合・dtype・shape の突合。ヘッダだけで済む。"""
    b, d = set(base.tensors), set(deriv.tensors)
    common = sorted(b & d)
    dtype_diff, shape_diff = [], []
    for n in common:
        bi, di = base[n], deriv[n]
        if bi.dtype != di.dtype:
            dtype_diff.append({"tensor": n, "base": bi.dtype, "deriv": di.dtype})
        if bi.shape != di.shape:
            shape_diff.append({"tensor": n, "base": list(bi.shape), "deriv": list(di.shape)})
    return {
        "common": common,
        "only_in_base": sorted(b - d),
        "only_in_deriv": sorted(d - b),
        "dtype_diff": dtype_diff,
        "shape_diff": shape_diff,
    }


def diff_models(base: ShardIndex, deriv: ShardIndex, workers: int = 4,
                include_hashes: bool = True,
                progress: Callable[[int, int], None] | None = None) -> dict:
    """共通テンソルを両側で sha256 し、変更テンソルを列挙する。

    dtype か shape が違うテンソルも、バイト列が違えば changed に入る。この版が知らない dtype のテンソルも同じ
    (sha256 はバイト列だけで決まる)。1 本のテンソルは ``HASH_BUF`` (8 MiB) のかたまりで読むので、巨大なテンソルでも
    メモリは workers × 2 × 8 MiB ほどで済む (テンソルの大きさによらない)。
    返り値は JSON にそのまま書ける dict (リストはすべてソート済み)。
    """
    keys = compare_keys(base, deriv)
    common = keys["common"]

    def one(n):
        return n, tensor_sha256(base[n]), tensor_sha256(deriv[n])

    hashes = {}
    ex = ThreadPoolExecutor(max_workers=max(1, workers))
    try:
        for i, (n, hb, hd) in enumerate(ex.map(one, common)):
            hashes[n] = (hb, hd)
            if progress:
                progress(i + 1, len(common))
    except BaseException:                       # 止められたとき (SIGTERM・Ctrl-C) は、まだ始めていない分を取り消す
        ex.shutdown(wait=False, cancel_futures=True)
        raise
    ex.shutdown(wait=True)
    changed = sorted(n for n, (hb, hd) in hashes.items() if hb != hd)
    by_cls: dict = {}
    for n in changed:
        c = tensor_class(n)
        by_cls[c] = by_cls.get(c, 0) + 1
    out = {
        "counts": {
            "base_tensors": len(base.tensors),
            "deriv_tensors": len(deriv.tensors),
            "common": len(common),
            "changed": len(changed),
            "unchanged": len(common) - len(changed),
            "only_in_base": len(keys["only_in_base"]),
            "only_in_deriv": len(keys["only_in_deriv"]),
            "dtype_diff": len(keys["dtype_diff"]),
            "shape_diff": len(keys["shape_diff"]),
        },
        "keyset": {"only_in_base": keys["only_in_base"],
                   "only_in_deriv": keys["only_in_deriv"]},
        "dtype_diff": keys["dtype_diff"],
        "shape_diff": keys["shape_diff"],
        "changed_by_class": dict(sorted(by_cls.items())),
        "changed_tensors": changed,
    }
    if include_hashes:
        out["tensor_sha256"] = {n: {"base": hashes[n][0], "deriv": hashes[n][1]}
                                for n in common}
    return out


# --------------------------------------------------------------------------- FP8
#
# 浮動小数の小さな形式は、全符号 (2^bits 個) を復号した表で扱う。E4M3 は OCP / NVIDIA の "FN" 変種
# (無限大なし、S.1111.111 だけが NaN、最大 448)、E5M2 は IEEE 型 (指数全 1 で無限大 / NaN、最大 57344)。

@dataclass(frozen=True)
class FloatFormat:
    name: str
    ebits: int
    mbits: int
    bias: int
    ieee_special: bool      # True: 指数全 1 が inf / NaN (IEEE)。False: 全ビット 1 だけが NaN (FN 変種)
    finite_only: bool = False   # True: inf も NaN も無い (全符号が有限。OCP MX の E2M1)。ieee_special より優先

    @property
    def nbits(self) -> int:
        return 1 + self.ebits + self.mbits

    @property
    def sign_bit(self) -> int:
        return 1 << (self.ebits + self.mbits)


FP8_FORMATS = {
    "e4m3": FloatFormat("e4m3", 4, 3, 7, False),      # float8_e4m3fn
    "e5m2": FloatFormat("e5m2", 5, 2, 15, True),      # float8_e5m2
}
_FP8_DTYPE_FMT = {"F8_E4M3": "e4m3", "F8_E5M2": "e5m2"}
_TABLES: dict = {}


def float_table(fmt: FloatFormat) -> np.ndarray:
    """全符号 → 値 (float64)。NaN / ±inf を含む。"""
    t = _TABLES.get(fmt.name)
    if t is not None:
        return t
    codes = np.arange(1 << fmt.nbits, dtype=np.int64)
    s = (codes >> (fmt.ebits + fmt.mbits)) & 1
    e = (codes >> fmt.mbits) & ((1 << fmt.ebits) - 1)
    m = codes & ((1 << fmt.mbits) - 1)
    frac = m.astype(np.float64) / (1 << fmt.mbits)
    val = np.where(e == 0, frac * 2.0 ** (1 - fmt.bias),
                   (1.0 + frac) * np.exp2((e - fmt.bias).astype(np.float64)))
    emax = (1 << fmt.ebits) - 1
    mmax = (1 << fmt.mbits) - 1
    if fmt.finite_only:
        pass
    elif fmt.ieee_special:
        val = np.where(e == emax, np.where(m == 0, np.inf, np.nan), val)
    else:
        val = np.where((e == emax) & (m == mmax), np.nan, val)
    val = np.where(s == 1, -val, val)
    _TABLES[fmt.name] = val
    return val


def decode_float_codes(raw: np.ndarray, fmt: FloatFormat) -> np.ndarray:
    """符号の配列 (uint8 / uint16) → 値 (float64)。"""
    return float_table(fmt)[raw.astype(np.int64)]


def load_raw(info: TensorInfo) -> np.ndarray:
    raw = np.fromfile(info.path, dtype=np.uint8, count=info.nbytes, offset=info.offset)
    if raw.size != info.nbytes:
        raise OSError(f"short read in {info.path} for {info.name}")
    return raw
