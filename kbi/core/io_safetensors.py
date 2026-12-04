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
  F8_E4M3 / F8_E5M2 は符号化された値 (スケールを掛ける前) を float32 で返す。
- FP8: ``FloatFormat`` (E4M3FN / E5M2 の符号表)、``decode_float_codes`` (符号 → 値)、``load_raw`` (テンソルの
  バイト列)。
- ``compare_keys``: キー集合・dtype・shape の突合 (ハッシュなし、ヘッダだけで済む)。
- ``diff_models``: 共通テンソルの sha256 を両側で取り、変更テンソルを列挙する。

テンソルの「クラス」は開発初期の差分スクリプトと同じく
``name.split(".")[-2]`` (例: ``...mlp.down_proj.weight`` → ``down_proj``)。
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Iterable

import numpy as np

# safetensors の dtype 名 → 1 要素のバイト数
DTYPE_SIZE = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

# ヘッダ長の上限 (safetensors 本家と同じ 100MB)。壊れたファイルや悪意ある巨大ヘッダを弾く。
MAX_HEADER_BYTES = 100 * 1024 * 1024

HASH_BUF = 8 << 20


class SafetensorsFormatError(ValueError):
    """safetensors のヘッダが規約に合わない。"""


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

    @classmethod
    def from_dir(cls, root: str) -> "ShardIndex":
        root = os.path.abspath(root)
        files = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
        if not files:
            raise FileNotFoundError(f"no *.safetensors in {root}")
        tensors: dict = {}
        metadata: dict = {}
        sizes: dict = {}
        for f in files:
            p = os.path.join(root, f)
            hdr, meta, data_start, fsize = read_header(p)
            sizes[f] = fsize
            metadata[f] = meta
            for name, info in hdr.items():
                if name in tensors:
                    raise SafetensorsFormatError(
                        f"tensor {name!r} appears in both {tensors[name].file} and {f}")
                tensors[name] = _tensor_info(name, p, info, data_start, fsize)
        mismatch = _check_index_json(root, tensors)
        return cls(root=root, files=files, file_sizes=sizes, tensors=tensors,
                   metadata=metadata, index_json_mismatch=mismatch)

    def __contains__(self, name: str) -> bool:
        return name in self.tensors

    def __getitem__(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def names(self) -> list:
        return sorted(self.tensors)

    def describe(self) -> dict:
        """レポートの inputs 欄に載せる要約 (パス・ファイル・サイズ・メタデータ)。"""
        return {
            "path": self.root,
            "files": [{"name": f, "bytes": self.file_sizes[f]} for f in self.files],
            "n_tensors": len(self.tensors),
            "safetensors_metadata": {f: self.metadata[f] for f in self.files},
            "index_json_mismatch": list(self.index_json_mismatch),
        }


def read_header(path: str):
    """(テンソルのヘッダ dict, __metadata__ or None, データ部の開始オフセット, ファイルサイズ)"""
    fsize = os.path.getsize(path)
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
    if not isinstance(hdr, dict):
        raise SafetensorsFormatError(f"{path}: header is not a JSON object")
    meta = hdr.pop("__metadata__", None)
    if meta is not None and not isinstance(meta, dict):
        raise SafetensorsFormatError(f"{path}: __metadata__ is not an object")
    return hdr, meta, 8 + n, fsize


def _tensor_info(name, path, info, data_start, fsize) -> TensorInfo:
    try:
        dtype = info["dtype"]
        shape = tuple(int(x) for x in info["shape"])
        b, e = (int(x) for x in info["data_offsets"])
    except (KeyError, TypeError, ValueError) as ex:
        raise SafetensorsFormatError(f"{path}: bad entry for {name!r}: {ex}") from ex
    if dtype not in DTYPE_SIZE:
        raise SafetensorsFormatError(f"{path}: {name!r} has unknown dtype {dtype!r}")
    if any(s < 0 for s in shape):
        raise SafetensorsFormatError(f"{path}: {name!r} has negative dim")
    n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if not (0 <= b <= e) or e - b != n_elem * DTYPE_SIZE[dtype]:
        raise SafetensorsFormatError(
            f"{path}: {name!r} byte range [{b},{e}) does not match {dtype}{list(shape)}")
    if data_start + e > fsize:
        raise SafetensorsFormatError(f"{path}: {name!r} extends past end of file")
    return TensorInfo(name=name, path=path, dtype=dtype, shape=shape,
                      offset=data_start + b, nbytes=e - b)


def _check_index_json(root: str, tensors: dict) -> list:
    p = os.path.join(root, "model.safetensors.index.json")
    if not os.path.exists(p):
        return []
    try:
        with open(p, "r", encoding="utf-8") as fh:
            wm = json.load(fh).get("weight_map", {})
    except (OSError, json.JSONDecodeError, AttributeError) as e:
        return [{"problem": "index_json_unreadable", "detail": str(e)}]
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
    """1 テンソルを読む。浮動小数は BF16/F16/F32 → float32、F64 → float64。整数はそのまま。"""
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
        np_dt = {"BOOL": "?", "U8": "u1", "I8": "i1", "I16": "<i2", "U16": "<u2",
                 "I32": "<i4", "U32": "<u4", "I64": "<i8", "U64": "<u8"}[dt]
        a = raw.view(np_dt).copy()
    return a.reshape(info.shape)


def load_tensors(index: ShardIndex, names: Iterable[str]) -> dict:
    return {n: load_tensor(index[n]) for n in names}


# --------------------------------------------------------------------------- comparison

def tensor_class(name: str) -> str:
    """既存スクリプトと同じ定義: 末尾から 2 番目の要素 (down_proj.weight → down_proj)。"""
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

    dtype か shape が違うテンソルも、バイト列が違えば changed に入る (既存スクリプトと同じ)。
    返り値は JSON にそのまま書ける dict (リストはすべてソート済み)。
    """
    keys = compare_keys(base, deriv)
    common = keys["common"]

    def one(n):
        return n, tensor_sha256(base[n]), tensor_sha256(deriv[n])

    hashes = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for i, (n, hb, hd) in enumerate(ex.map(one, common)):
            hashes[n] = (hb, hd)
            if progress:
                progress(i + 1, len(common))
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
    if fmt.ieee_special:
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
