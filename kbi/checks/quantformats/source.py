"""読み口 (safetensors のフォルダか GGUF のファイル) と、形式によらない部分: 活性化のスケールの名前、
量子化されていないテンソルの完全一致の確認。"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from ...core import infile
from ...core import io_safetensors as io
from ...core import io_gguf as ig
from ...core import io_gguf_ext as ige
from ...core import io_ext as iox
from .measure import full_nonfinite


# 読めない config.json の扱い (Source.describe の config_json_unreadable に書く文)
CONFIG_UNREADABLE_RULE = ("config.json could not be read as JSON ({error}); it is read as absent (no quantization_config "
                          "from it), and the check goes on with the tensor data and headers")


# config.json の入れ子の深さの上限 (実際の設定は 10 段に満たない。これより深いものは読めない設定と同じに扱う。JSON の
# 読み込みは通っても、レポートの書き出しなどの再帰で止まる深さがあるため)
MAX_CONFIG_DEPTH = 100


def _depth_over(obj, limit: int) -> bool:
    """入れ子 (dict・list) の深さが limit を超えるか (再帰を使わずに数える)。"""
    stack = [(obj, 1)]
    while stack:
        o, d = stack.pop()
        if isinstance(o, dict):
            o = list(o.values())
        elif not isinstance(o, list):
            continue
        if d > limit:
            return True
        stack.extend((v, d + 1) for v in o if isinstance(v, (dict, list)))
    return False


def read_config(path: str) -> tuple:
    """config.json を読む。返り値 (中身か None, 読めなかった理由の文か None)。壊れた JSON・深すぎる入れ子・UTF-8 で
    ない・読めないファイルは、無いのと同じ (None) にして理由を返す (実行は止めない。配布物の不備で検査全体を拒否しない。
    EXL3 の quantization_config.json の作法と同じ)。名前つきパイプやデバイスは開かない。"""
    if infile.not_regular(path):
        return None, CONFIG_UNREADABLE_RULE.format(error=infile.NOT_REGULAR)
    try:
        with open(path, "r", encoding="utf-8-sig") as fh:     # 先頭の BOM は読み飛ばす (無ければ UTF-8 と同じ)
            c = json.load(fh)
    except RecursionError:
        return None, CONFIG_UNREADABLE_RULE.format(error="nested too deeply")
    except (OSError, ValueError) as e:              # JSONDecodeError・UnicodeDecodeError は ValueError
        return None, CONFIG_UNREADABLE_RULE.format(error=type(e).__name__)
    if _depth_over(c, MAX_CONFIG_DEPTH):
        return None, CONFIG_UNREADABLE_RULE.format(error=f"nested too deeply, more than {MAX_CONFIG_DEPTH} levels")
    return c, None


_VIEW_ESIZE = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8}


def _is_int(v) -> bool:
    """整数 (Python の int か numpy の整数。真偽値は除く)。"""
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


class Source:
    """フル精度側 / 量子化側の読み口。kind は "safetensors" か "gguf"。

    views: 形式の対応づけ (``QuantFormat.derived_pairs``) が作った、フル精度側のテンソルの連続した一部を 1 つの 2 次元の
    テンソルとして読む名前 (``add_view``)。名前の一覧 (``names``) には入らず、dtype・形・値の読み出しだけに使う。
    derived: (フル精度側の名前, 量子化側の名前) → 行の ``mapping`` に書く記録。どちらも、対応づけが当たらない入力では
    None のまま (従来どおり)。"""

    config_unreadable = None                        # config.json が読めなかったときだけ理由の文
    views = None
    derived = None
    constants = None                                # add_constant の名前 → (形, 値か None)

    def add_view(self, name: str, base: str, index: int | None = None, rows: tuple | None = None) -> tuple:
        """フル精度側の base (1〜3 次元の浮動小数) の一部を name で読めるようにする: 3 次元なら index 番目の
        行列、さらに rows = (a, b) なら行 a..b-1 (1 次元なら要素 a..b-1。どれも row-major の連続したバイト)。返り値は
        その形 ((行, 列) か (要素数,))。name が既にあるテンソルの名前、base が無い、index・rows が整数 (真偽値は除く)
        でない、形が合わないときは ValueError。"""
        from dataclasses import replace
        if self.kind != "safetensors":
            raise ValueError("views are only for safetensors folders")
        if not isinstance(name, str) or not isinstance(base, str):
            raise ValueError("view and base names must be strings")
        if name in self.st or (self.views and name in self.views):
            raise ValueError(f"{name!r} is already a tensor name")
        if base not in self.st:
            raise ValueError(f"{base!r} is not a tensor of this folder")
        if index is not None and not _is_int(index):
            raise ValueError(f"{base}: index {index!r} is not an integer")
        if rows is not None and not (isinstance(rows, (tuple, list)) and len(rows) == 2 and all(map(_is_int, rows))):
            raise ValueError(f"{base}: rows {rows!r} is not a pair of integers")
        info = self.st[base]
        es = _VIEW_ESIZE.get(info.dtype)
        shp = [int(v) for v in info.shape]
        if es is None or len(shp) not in (1, 2, 3) or (len(shp) == 3) != (index is not None):
            raise ValueError(f"{base} is {info.dtype}{shp}: not a 1- to 3-dimensional float tensor for this view")
        off = info.offset
        if index is not None:
            index = int(index)
            if not 0 <= index < shp[0]:
                raise ValueError(f"{base}: index {index} out of range {shp[0]}")
            off += index * shp[1] * shp[2] * es
            shp = shp[1:]
        a, b = (int(rows[0]), int(rows[1])) if rows is not None else (0, shp[0])
        if not 0 <= a < b <= shp[0]:
            raise ValueError(f"{base}: rows {a}:{b} out of range {shp[0]}")
        width = shp[1] if len(shp) == 2 else 1
        off += a * width * es
        shape = (b - a, shp[1]) if len(shp) == 2 else (b - a,)
        v = replace(info, name=name, shape=shape, offset=off, nbytes=(b - a) * width * es)
        if self.views is None:
            self.views = {}
        self.views[name] = v
        return shape

    def add_constant(self, name: str, shape, value) -> None:
        """全要素が value (float32) の F32 のテンソルを name で読めるようにする (変換が合成して書くテンソルの、フル精度側の
        仮の名前。``QuantFormat.pair`` が使う)。value が None なら形と dtype だけを持ち、値は読めない (``valueless``)。
        名前の一覧 (``names``) には入らない。name が既にあるテンソルの名前なら ValueError。"""
        if self.kind != "safetensors":
            raise ValueError("constants are only for safetensors folders")
        if name in self.st or (self.views and name in self.views) or (self.constants and name in self.constants):
            raise ValueError(f"{name!r} is already a tensor name")
        if self.constants is None:
            self.constants = {}
        self.constants[name] = (tuple(int(d) for d in shape), None if value is None else float(value))

    def valueless(self, name) -> bool:
        """``add_constant`` で値なしに作った名前か。"""
        c = self.constants
        return bool(c) and name in c and c[name][1] is None

    def _info(self, name):
        v = self.views
        if v is not None and name in v:
            return v[name]
        return self.st[name]

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        if os.path.isdir(self.path):
            self.kind = "safetensors"
            # 知らない dtype のテンソルがあっても全体を止めない (そのテンソルは値を読まず、理由つきの未対応にする)
            self.st = io.ShardIndex.from_dir(self.path, unknown_dtype=io.UNKNOWN_DTYPE_KEEP)
            cfg_p = os.path.join(self.path, "config.json")
            self.config = None
            if os.path.exists(cfg_p):
                self.config, self.config_unreadable = read_config(cfg_p)
        elif self.path.endswith(".gguf"):
            self.kind = "gguf"
            self.g = ig.GGUFIndex.open(self.path)
            self.config = None
        else:
            raise ValueError(f"{path}: not a safetensors directory or a .gguf file")

    def names(self):
        return self.st.names() if self.kind == "safetensors" else self.g.names()

    def dtype(self, name):
        if self.constants and name in self.constants:
            return "F32"
        return self._info(name).dtype if self.kind == "safetensors" else self.g[name].qtype

    def shape(self, name):
        if self.constants and name in self.constants:
            return self.constants[name][0]
        return tuple(self._info(name).shape if self.kind == "safetensors" else self.g[name].shape)

    def describe(self):
        if self.kind == "safetensors":
            d = self.st.describe()
            d["format"] = "safetensors"
            qc = iox._quant_config(self.config)
            d["quantization_config"] = {k: v for k, v in qc.items()
                                        if not isinstance(v, list)} if qc else None
            if qc:
                d["quantization_config_lists"] = {k: len(v) for k, v in qc.items()
                                                  if isinstance(v, list)}
            if self.config_unreadable:              # 読めなかったときだけ (読めた入力のレポートは変わらない)
                d["config_json_unreadable"] = self.config_unreadable
            return d
        return self.g.describe()

    def load_float(self, name) -> np.ndarray:
        """フル精度側の値 (float32。F64 は float64)。"""
        if self.constants and name in self.constants:
            shape, value = self.constants[name]
            if value is None:
                raise ValueError(f"{name}: no value (synthesized tensor whose value could not be read)")
            return np.full(shape, np.float32(value), dtype=np.float32)
        if self.kind == "safetensors":
            return io.load_tensor(self._info(name))
        return self.g.dequantize(name)

    def with_shape(self, name, shape) -> "Source":
        """GGUF のテンソル name を、要素の数が同じ別の形 shape として読む写し (``length1_dims_only`` が真の組だけに
        使う)。元の読み口は変えない (ほかのテンソル・ほかのワーカーには影響しない)。写しでは ``shape``・``g[name]``・
        ``g.dequantize``・``affine_params`` がこの形を返す。GGUF の格納は行優先の平らな並びで、復元も量子化のブロックも
        その並びに沿うので、形を付け替えても値とブロックの対応は変わらない。"""
        import copy
        from dataclasses import replace
        if self.kind != "gguf":
            raise ValueError("with_shape is only for GGUF files")
        t = self.g[name]
        shape = tuple(int(d) for d in shape)
        if math.prod(shape) != math.prod(t.shape):
            raise ValueError(f"{name}: {list(shape)} does not have the same number of elements as {list(t.shape)}")
        g = copy.copy(self.g)
        g.tensors = {**self.g.tensors, name: replace(t, shape=shape)}
        src = copy.copy(self)
        src.g = g
        return src


# 量子化側が GGUF で、フル精度側の形に長さ 1 の次元を足しただけの形のテンソルの扱い (quantstatic の行の
# length1_dims_ignored)
LENGTH1_DIMS_RULE = (
    "a GGUF tensor on the quantized side whose stored shape has extra dimensions of length 1 compared with the "
    "full-precision shape (the full-precision shape is obtained by deleting dimensions of length 1 from the stored shape, "
    "keeping the order of the others; for example a file that writes every tensor with four dimensions) is compared in "
    "the full-precision shape (results.rows[].length1_dims_ignored.quant_shape is the stored shape): dimensions of length "
    "1 do not change the row-major order of the elements, and GGUF dequantization and quantization blocks follow that "
    "order; for a block-quantized type the innermost dimension must also be the same on both sides; any other "
    "difference in shape is a shape mismatch, including a full-precision side with dimensions of length 1 that the "
    "quantized side does not have, and the same number of elements in another arrangement")


def length1_dims_only(full_shape, quant_shape, quant_type: str) -> bool:
    """量子化側 (GGUF) の形が、フル精度側の形に長さ 1 の次元を足しただけのものか (``LENGTH1_DIMS_RULE``。判定は
    ``io_gguf_ext.extra_length1_dims``)。同じ形・逆向き (フル精度側に余分な長さ 1 の次元がある) は False。"""
    return ige.extra_length1_dims(full_shape, quant_shape, quant_type)


# 活性化 (入力・KV キャッシュなど) のスケール。重みの復元には使わず、実行系によっては活性化の量子化に使う
ACTIVATION_SCALE_LEAVES = ("input_scale", "input_global_scale", "k_scale", "v_scale", "q_scale",
                           "output_scale", "act_scale", "kv_scale")


def is_activation_scale(name: str) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return leaf in ACTIVATION_SCALE_LEAVES or leaf.endswith("_input_scale")


def unquantized_or_unsupported(full: Source, fn, quant: Source, qn) -> str:
    """どの形式にも当たらなかったテンソルの種別: 量子化されていない ("unquantized") か未対応 ("unsupported")。
    GGUF の F16 がここに来るのはフル精度側も F16 のとき (違えば F16 の格子の形式が先に取る)。"""
    if quant.kind == "gguf":
        qt = quant.g[qn].qtype
        if qt in ("F32", "BF16", "F64", "F16"):
            return "unquantized"
        return "unsupported"
    dt = quant.dtype(qn)
    if dt == full.dtype(fn) or dt in ("F32", "F64"):
        return "unquantized"
    return "unsupported"


def exact_compare(full: Source, fn, quant: Source, qn, tr) -> dict:
    """量子化されていないテンソル: 同じ dtype・形・変換なしなら sha256、それ以外は値の完全一致。
    並べ替えの候補 (tr) があれば、あり / なしの両方を試して一致する側を採る。

    有限でない値 (NaN・±inf) があれば、その数を ``full_side_nonfinite`` / ``quant_side_nonfinite`` ({"n_nan", "n_inf"})
    に書く (どちらも有限なら書かない)。フル精度側にあれば、フル精度側が有限な位置だけで数えた違いの数
    ``n_unequal_where_full_finite`` も書く。sha256 の経路では、同じ読み込みのバイトのビットの並びで数える (読み直さない)。
    これらの扱い (同一に数えない・未対応にする) は呼び出し側が決める。"""
    out = {"kind": "unquantized"}
    if (full.kind == quant.kind == "safetensors" and full.dtype(fn) == quant.dtype(qn)
            and full.shape(fn) == quant.shape(qn) and tr is None):
        hf, nff = io.tensor_sha256_nonfinite(full._info(fn))     # 読み口の部分 (add_view) もその範囲のバイトで
        hq, nfq = io.tensor_sha256_nonfinite(quant.st[qn])
        out.update({"method": "sha256", "sha256_full": hf, "sha256_quant": hq,
                    "identical": hf == hq})
        if hf == hq:
            if nff is not None:                 # 同じバイト: 両側の同じ位置に有限でない値がある
                out["full_side_nonfinite"] = nff
                out["quant_side_nonfinite"] = nfq
                out["n_unequal_where_full_finite"] = 0
            return out
    X = full.load_float(fn)
    Y = quant.load_float(qn)
    nff, nfq = full_nonfinite(X), full_nonfinite(Y)
    if nff is not None:
        out["full_side_nonfinite"] = nff
    if nfq is not None:
        out["quant_side_nonfinite"] = nfq
    if ige.is_fixed_transform(tr):             # 規則で決まった変換 (norm に足す値など) は選ばずに当てる (記録は行の transform)
        X = ige.apply_transform(X, tr)
    elif tr is not None:
        X, rec = ige.choose_transform(X, tr, Y) if X.shape == Y.shape else (
            ige.apply_transform(X, tr), None)
        out["transform_choice"] = rec
    if X.shape != Y.shape:
        out.update({"method": "values", "identical": False,
                    "shape_mismatch": {"full": list(X.shape), "quant": list(Y.shape)}})
        return out
    x, y = X.astype(np.float64), Y.astype(np.float64)
    neq = ~((np.isnan(x) & np.isnan(y)) | (x == y))
    n = int(neq.sum())
    out["method"] = "sha256+values" if "sha256_full" in out else "values"
    out["values_identical"] = n == 0
    if "identical" not in out:
        out["identical"] = n == 0
    out["n_unequal"] = n
    if nff is not None:                         # フル精度側に有限でない値があるときだけ: 有限な位置だけの違いの数
        out["n_unequal_where_full_finite"] = int(np.count_nonzero(neq & np.isfinite(x)))
    out["max_abs_diff"] = float(np.abs(np.where(neq, x - y, 0.0)).max()) if n else 0.0
    return out
