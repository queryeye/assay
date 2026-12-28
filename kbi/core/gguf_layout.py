"""GGUF のファイルの配置 (ヘッダ・テンソルの範囲・末尾の余り・すき間) を、gguf パッケージを使わずに読む。

標準ライブラリだけを使う (``assay files`` を ``gguf`` パッケージなしでも動かすため。``kbi.core.io_gguf`` は
``gguf`` を import するので、ここからは import しない)。

- ``read_layout(path)``: ヘッダ (magic・版・テンソル数・KV 数)、KV (chat template の文字列と
  ``general.alignment``・``split.*`` などの小さな値だけを取り、ほかは読み飛ばす)、テンソルの情報 (名前・型・
  形・offset) を読み、データ領域の先頭と各テンソルのバイト範囲を返す。**重み本体は読まない。**
- ``inspect_structure(layout)``: 最後のテンソルの終わり (整列に切り上げ) とファイルの大きさを比べた末尾の
  余り、テンソル同士のすき間 (整列の詰め物) の 0 以外のバイト、範囲の重なり・ファイルの大きさを超える範囲を
  調べる。読むのは余りとすき間の領域だけで、大きな余りもストリームで sha256 と形式の目印の走査をする。
  余りやすき間の本文は返さない (位置・バイト数・sha256・すべて 0 か・形式の分類だけ)。すき間は 1 つにつき
  先頭 ``GAP_SCAN_HEAD`` (64MiB) と末尾 ``GAP_SCAN_TAIL`` (1MiB) だけを走査する (省いた場合は ``gaps`` に
  ``scan_truncated`` と ``scanned_bytes``。0 以外のバイト数と目印は走査した範囲のもの)。
- テンソルの次元数は 8 まで読む。ggml の上限 (4) を超えるテンソルがあれば ``tensors`` に ``n_many_dims`` と
  ``max_n_dims`` を足す (範囲の計算は通常どおり)。
- ``read_metadata(path)``: KV をすべて値つきで読む (テンソルの情報は読まない)。``kbi.checks.files`` の GGUF の
  メタデータの比較が使う (2026-11-28 まで gguf パッケージの ``GGUFReader``。テンソルの型が未知だと例外になり、
  比較そのものが落ちていた)。値の形は gguf-py 0.19.0 の ``ReaderField.contents()`` に合わせた。
- KV の配列の要素数 (1 つあたり ``limits.MAX_GGUF_KV_ARRAY_ELEMENTS``、ファイル全体で
  ``limits.MAX_GGUF_KV_TOTAL_ELEMENTS``) と、値として持つ文字列の長さ (``limits.MAX_GGUF_KV_STRING_BYTES``) に上限を置き、
  超えたら ``GGUFLayoutError`` (``kv_array_too_long``・``kv_arrays_too_large``・``kv_string_too_long``)。
  ``read_layout`` も同じ上限で KV を読み飛ばすので、gguf パッケージで開く前の事前の確かめに使える。
- ``split_info(kv)`` / ``is_split_continuation``: 分割 GGUF の印 (``split.*`` の KV)。
- ``scan_whole_file(path)``: (2026-11-29) 拡張子が重みなのに中身がその形式でないファイルに、すき間と同じ走査 (先頭
  ``GAP_SCAN_HEAD`` と末尾 ``GAP_SCAN_TAIL``) をファイル全体としてかける (先頭の 0 の連なりを飛ばした形式の分類と
  中の目印の位置。本文は返さない)。

GGUF の形式 (版 2 / 3。リトルエンディアンとビッグエンディアン): magic ``GGUF``、版 (uint32)、テンソル数と
KV 数 (uint64)、KV の列 (キーの文字列、値の型 uint32、値)、テンソルの情報の列 (名前、次元数 uint32、各次元
uint64、型 uint32、offset uint64)、``general.alignment`` (既定 32) に整列したデータ領域。各テンソルの位置は
データ領域の先頭 + offset。版 1 (32 ビットの長さ) は扱わない (判定できない)。

型ごとのブロックの要素数とバイト数 (``GGML_TYPES``) は GGUF の形式の定数 (ggml の型の表)。gguf パッケージ
(gguf-py、MIT) の ``GGML_QUANT_SIZES`` と一致することを単体テストで確かめる (NOTICE 参照)。
"""
from __future__ import annotations

import hashlib
import os
import re
import struct

from . import infile, limits

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32
READ_BUF = 8 << 20
MAX_LISTED = 10
# すき間 (テンソル同士の間) の走査の上限: 1 つのすき間につき先頭と末尾だけを読む (巨大なすき間で走査が終わらなく
# なるのを避ける)。省いた場合は構造の記録と所見に scan_truncated と走査したバイト数を残す。末尾の余りには使わない
GAP_SCAN_HEAD = 64 << 20
GAP_SCAN_TAIL = 1 << 20

# ggml の型番号 → (名前, ブロックの要素数, ブロックのバイト数)
GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 40),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36), 41: ("Q1_0", 128, 18),
}

# KV の値の型: 番号 → struct の書式 (固定長のもの)。8 = 文字列、9 = 配列
_KV_FIXED = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_KV_STRING, _KV_ARRAY = 8, 9

# 文字列の値を取っておくキー (それ以外の文字列・配列は読み飛ばす)
_KEEP_STRING = re.compile(r"^(tokenizer\.chat_template(\..+)?|general\.architecture)$")
_KEEP_SCALAR = re.compile(r"^(general\.(alignment|file_type)|split\.(no|count|tensors\.count))$")
# 配列でなければならない KV (語彙) と、その要素の型の番号
_NUMBER_TYPES = frozenset(_KV_FIXED)
_VOCAB_ARRAYS = {"tokenizer.ggml.tokens": {_KV_STRING}, "tokenizer.ggml.merges": {_KV_STRING},
                 "tokenizer.ggml.token_type": _NUMBER_TYPES, "tokenizer.ggml.scores": _NUMBER_TYPES}
_TEMPLATE_KEY = re.compile(r"^tokenizer\.chat_template(\..+)?$")
# 役割 (本体・MTP 用・下書き用・mmproj など) の根拠として取っておく KV (``role_kv``。テンプレートとは別に持つ)
_ROLE_STRING = re.compile(r"^general\.type$")
_ROLE_SCALAR = re.compile(r"^[^.]+\.(block_count|nextn_predict_layers)$")

MAX_N_TENSORS = 1 << 24
MAX_N_KV = 1 << 20
MAX_DIMS = 8                      # 読める次元数の上限 (ComfyUI 向けの GGUF は 5 次元の畳み込みの重みを持つ)
GGML_MAX_DIMS = 4                 # ggml (llama.cpp) の上限。これを超えるテンソルは notice (gguf_tensor_many_dims)
MAX_KEY_LEN = 1 << 16


class GGUFLayoutError(ValueError):
    """GGUF の配置を判定できない (理由コードを ``reason`` に持つ)。"""

    def __init__(self, reason: str, msg: str = ""):
        super().__init__(f"{reason}: {msg}" if msg else reason)
        self.reason = reason
        self.stage = None                       # "layout" なら、KV は読めて、テンソルの情報から後ろが形式に合わない


STRINGS_CHUNK = 1 << 18             # 文字列の配列を読むときに 1 回で読むバイト数


class _Reader:
    def __init__(self, fh, size: int, endian: str):
        self.fh, self.size, self.e = fh, size, endian
        self.n_array_elements = 0               # KV の配列の要素数の合計 (limits.MAX_GGUF_KV_TOTAL_ELEMENTS まで)
        self.limit_skipped_strings = False      # 読み飛ばす文字列にも長さの上限を当てる (check_kv_limits)

        self.long_string = None                 # 上限より長いのに読み飛ばした最初の文字列の KV の名前

    def tell(self) -> int:
        return self.fh.tell()

    def need(self, n: int, what: str) -> None:
        if n < 0 or self.tell() + n > self.size:
            raise GGUFLayoutError("truncated_header", what)

    def unpack(self, fmt: str, what: str):
        n = struct.calcsize(fmt)
        self.need(n, what)
        return struct.unpack(self.e + fmt, self.fh.read(n))[0]

    def string(self, what: str, keep: bool, limit: int | None = None):
        n = self.unpack("Q", what)
        if limit is not None and n > limit:
            raise GGUFLayoutError("bad_string_length", what)
        self.need(n, what)
        if n > limits.MAX_GGUF_KV_STRING_BYTES:
            # 値として持つ文字列の上限 (読み飛ばすものは、gguf パッケージで開く前の確かめのときだけ止める)
            self._too_long(keep, what)
        if keep:
            return self.fh.read(n)
        self.fh.seek(n, 1)
        return None

    def _too_long(self, keep: bool, what: str) -> None:
        if keep or self.limit_skipped_strings:
            raise GGUFLayoutError("kv_string_too_long", what)
        self.long_string = self.long_string or what

    def strings(self, count: int, what: str, keep: bool) -> list:
        """文字列を count 個読む (keep が偽なら読み飛ばし、空の並びを返す)。``string(what, keep)`` を count 回呼ぶのと同じ (語彙の
        配列は数十万個になるので、``STRINGS_CHUNK`` バイトずつ読んで、その中をたどる)。"""
        fh, size, pos = self.fh, self.size, self.tell()
        length = struct.Struct(self.e + "Q").unpack_from
        limit = limits.MAX_GGUF_KV_STRING_BYTES
        out: list = []
        buf, at = b"", 0                        # buf[at] がファイルの位置 pos
        for _ in range(count):
            if at + 8 > len(buf):
                if pos + 8 > size:
                    raise GGUFLayoutError("truncated_header", what)
                fh.seek(pos)
                buf, at = fh.read(STRINGS_CHUNK), 0
            n = length(buf, at)[0]
            start = at + 8
            at = start + n
            pos += 8 + n
            if pos > size:
                raise GGUFLayoutError("truncated_header", what)
            if n > limit:
                self._too_long(keep, what)
            if keep:
                if at > len(buf):               # 読んだ範囲の外まで続く文字列
                    fh.seek(pos - n)
                    out.append(fh.read(n))
                else:
                    out.append(buf[start:at])
        fh.seek(pos)
        return out

    def skip(self, n: int, what: str) -> None:
        self.need(n, what)
        self.fh.seek(n, 1)


def _count_elements(r: _Reader, n: int, what: str) -> None:
    """KV の配列 1 つの要素数と、ファイル全体の配列の要素数の合計の上限 (``limits``) を確かめる。語彙の配列 (tokens・
    scores・token_type・merges) は語彙の大きさなので、上限はそれより十分大きい。"""
    if n > limits.MAX_GGUF_KV_ARRAY_ELEMENTS:
        raise GGUFLayoutError("kv_array_too_long", what)
    r.n_array_elements += n
    if r.n_array_elements > limits.MAX_GGUF_KV_TOTAL_ELEMENTS:
        raise GGUFLayoutError("kv_arrays_too_large", what)


def _skip_value(r: _Reader, vtype: int, what: str, depth: int = 0) -> None:
    if vtype in _KV_FIXED:
        r.skip(struct.calcsize(_KV_FIXED[vtype]), what)
    elif vtype == _KV_STRING:
        r.string(what, keep=False)
    elif vtype == _KV_ARRAY:
        if depth > 2:
            raise GGUFLayoutError("nested_array_too_deep", what)
        et = r.unpack("I", what)
        n = r.unpack("Q", what)
        _count_elements(r, n, what)
        if et in _KV_FIXED:
            sz = struct.calcsize(_KV_FIXED[et])
            if n > (r.size - r.tell()) // max(sz, 1):
                raise GGUFLayoutError("bad_array_length", what)
            r.skip(n * sz, what)
        elif et in (_KV_STRING, _KV_ARRAY):
            if n > (r.size - r.tell()) // 8:
                raise GGUFLayoutError("bad_array_length", what)
            if et == _KV_STRING:
                r.strings(n, what, keep=False)
            else:
                for _ in range(n):
                    _skip_value(r, et, what, depth + 1)
        else:
            raise GGUFLayoutError("unknown_kv_type", what)
    else:
        raise GGUFLayoutError("unknown_kv_type", what)


def _require_regular(path: str) -> None:
    """名前つきパイプやデバイスは開かない (開くと止まることがある)。"""
    if infile.not_regular(path):
        raise GGUFLayoutError("not_a_regular_file", path)


def _open_header(fh, size: int) -> tuple:
    """magic・版・バイト順・テンソル数・KV 数を読む。(KV の先頭に置いた ``_Reader``, 版, テンソル数, KV 数)。"""
    if size < 24 or fh.read(4) != GGUF_MAGIC:
        raise GGUFLayoutError("not_gguf", "magic")
    raw = fh.read(4)
    v_le, v_be = struct.unpack("<I", raw)[0], struct.unpack(">I", raw)[0]
    if v_le in (2, 3):
        endian, version = "<", v_le
    elif v_be in (2, 3):
        endian, version = ">", v_be
    else:
        raise GGUFLayoutError("unsupported_version", str(v_le if v_le < 1 << 16 else v_be))
    r = _Reader(fh, size, endian)
    n_tensors = r.unpack("Q", "n_tensors")
    n_kv = r.unpack("Q", "n_kv")
    if n_tensors > MAX_N_TENSORS:
        raise GGUFLayoutError("too_many_tensors", str(n_tensors))
    if n_kv > MAX_N_KV:
        raise GGUFLayoutError("too_many_kv", str(n_kv))
    return r, version, n_tensors, n_kv


def _bad_value_type(r: _Reader, key: str, vtype: int) -> bool:
    """種類 (``general.type``)・語彙・チャットテンプレートの KV の型が、決まった型と違うか (値の先頭で呼ぶ。位置は変えない)。
    空の配列は、要素の型を問わない。"""
    if key == "general.type" or _TEMPLATE_KEY.match(key):      # 種類が文字列でなければ、何の GGUF かが決まらない
        return vtype != _KV_STRING
    want = _VOCAB_ARRAYS.get(key)
    if want is None:
        return False
    if vtype != _KV_ARRAY:
        return True
    pos = r.tell()
    et, n = r.unpack("I", key), r.unpack("Q", key)
    if et == _KV_ARRAY:                                 # 入れ子の配列は、葉の値の型を見る
        r.fh.seek(pos)
        counted = r.n_array_elements
        v = _read_value(r, vtype, key)
        r.n_array_elements = counted                    # この後もう一度読むので、2 重に数えない
        bad = v is UNDECODABLE and _KV_STRING not in want or v is not UNDECODABLE and any(
            isinstance(x, str) != (_KV_STRING in want) for x in v)
    else:
        bad = n > 0 and et not in want
    r.fh.seek(pos)
    return bad


def _first_bad_type(bad: set) -> tuple | None:
    """型の違う KV の名前の集合 → ("bad_kv_type", 名前) (種類、語彙、チャットテンプレートの順で最初のもの) か None。"""
    order = ["general.type", *_VOCAB_ARRAYS]
    k = min(bad, key=lambda k: (order.index(k) if k in order else len(order), k), default=None)
    return None if k is None else ("bad_kv_type", k)


def _read_tensor_infos(r: _Reader, n_tensors: int) -> tuple:
    """KV の後ろのテンソルの情報を読む。([(名前, 型名, offset, バイト数)], ggml の上限を超える次元数のものの数, 最大の次元数)。"""
    tensors = []
    n_many, max_nd = 0, 0
    for _ in range(n_tensors):
        name = r.string("tensor name", keep=True, limit=MAX_KEY_LEN).decode("utf-8", errors="replace")
        nd = r.unpack("I", "n_dims")
        if nd > MAX_DIMS:
            raise GGUFLayoutError("too_many_dims", str(nd))
        max_nd = max(max_nd, nd)
        if nd > GGML_MAX_DIMS:
            n_many += 1
        ne = 1
        for _ in range(nd):
            ne *= r.unpack("Q", "dim")
        t = r.unpack("I", "tensor type")
        off = r.unpack("Q", "tensor offset")
        info = GGML_TYPES.get(t)
        if info is None:
            tensors.append((name, f"type_{t}", off, None))
            continue
        tname, bs, ts = info
        if ne % bs:
            raise GGUFLayoutError("bad_block_multiple", tname)
        tensors.append((name, tname, off, ne // bs * ts))
    return tensors, n_many, max_nd


def _layout(path, size, version, endian, n_kv, header_end, tensors, n_many, max_nd, *, templates, scalars, arch, role_kv,
            has_tokens, kv_error) -> dict:
    """``read_layout`` の戻り値を組み立てる。整列の単位が 2 のべきでなければ ``GGUFLayoutError``。"""
    al = scalars.get("general.alignment")
    if al is None:
        alignment, al_src = DEFAULT_ALIGNMENT, "default"
    else:
        if not isinstance(al, int) or isinstance(al, bool) or al <= 0 or al & (al - 1):
            raise GGUFLayoutError("bad_alignment", str(al))
        alignment, al_src = int(al), "general.alignment"
    data_start = _align(header_end, alignment)
    split = {k.split(".", 1)[1]: scalars[k] for k in sorted(scalars) if k.startswith("split.")}
    return {"version": version, "endian": "little" if endian == "<" else "big",
            "n_tensors": len(tensors), "n_kv": n_kv, "alignment": alignment, "alignment_source": al_src,
            "header_end": header_end, "data_start": data_start, "file_size": size,
            "templates": templates, "architecture": arch, "split": split or None,
            "file_type": scalars.get("general.file_type"),
            "tensors": tensors, "n_many_dims": n_many, "max_n_dims": max_nd, "path": os.path.abspath(path),
            "role_kv": role_kv, "has_tokens": has_tokens, "kv_error": kv_error}


def read_layout(path: str) -> dict:
    """GGUF のヘッダとテンソルの範囲を読む。形式に合わなければ ``GGUFLayoutError`` (理由コードつき)。

    戻り値: version / endian / n_tensors / n_kv / alignment / alignment_source / header_end (テンソルの
    情報の終わり) / data_start / file_size / templates ({キー: 文字列}) / architecture / split /
    tensors ([(名前, 型名, offset, バイト数)]) / role_kv (役割の根拠: ``general.type``・``{arch}.block_count``・
    ``{arch}.nextn_predict_layers``) / file_type (``general.file_type``。無ければ None) / has_tokens
    (``tokenizer.ggml.tokens`` があるか) / kv_error (KV が形式に合わなければ (理由コード, KV の名前)。``read_metadata`` が
    ``GGUFLayoutError`` にするものか、その ``kv_error`` と同じ。無ければ None)。型が分からないテンソルはバイト数 None。

    例外の ``stage`` が "layout" なら、KV は読めて、テンソルの情報か整列の単位が形式に合わない。"""
    _require_regular(path)
    size = os.path.getsize(path)
    with open(path, "rb", buffering=1 << 20) as fh:
        r, version, n_tensors, n_kv = _open_header(fh, size)
        templates, scalars, arch, role_kv, has_tokens = {}, {}, None, {}, False
        error, bad, keys = None, set(), set()
        for _ in range(n_kv):
            kb = r.string("kv key", keep=True, limit=MAX_KEY_LEN)
            key = kb.decode("utf-8", errors="replace")
            vtype = r.unpack("I", "kv type")
            if error is None:
                if kb in keys:
                    error = ("duplicate_kv_key", key)
                elif "\ufffd" in key and not _is_utf8(kb):
                    error = ("bad_key_encoding", "kv key")
            keys.add(kb)
            if key == "tokenizer.ggml.tokens":
                has_tokens = True
            if _bad_value_type(r, key, vtype):
                bad.add(key)
            if vtype == _KV_STRING and _ROLE_STRING.match(key):
                role_kv[key] = r.string(key, keep=True).decode("utf-8", errors="replace")
            elif vtype in _KV_FIXED and _ROLE_SCALAR.match(key):
                role_kv[key] = r.unpack(_KV_FIXED[vtype], key)
            elif vtype == _KV_STRING and _KEEP_STRING.match(key):
                s = r.string(key, keep=True).decode("utf-8", errors="replace")
                if key == "general.architecture":
                    arch = s
                else:
                    templates[key] = s
            elif vtype in _KV_FIXED and _KEEP_SCALAR.match(key):
                scalars[key] = r.unpack(_KV_FIXED[vtype], key)
            else:
                _skip_value(r, vtype, key)
                if error is None and r.long_string is not None:
                    error = ("kv_string_too_long", r.long_string)
        try:
            tensors, n_many, max_nd = _read_tensor_infos(r, n_tensors)
            return _layout(path, size, version, r.e, n_kv, r.tell(), tensors, n_many, max_nd, templates=templates,
                           scalars=scalars, arch=arch, role_kv=role_kv, has_tokens=has_tokens,
                           kv_error=error or _first_bad_type(bad))
        except GGUFLayoutError as e:
            e.stage = "layout"
            raise


def _is_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return True
    except UnicodeDecodeError:
        return False


# 資源の上限に当たる理由コード (check_kv_limits が投げるもの)
LIMIT_REASONS = frozenset({"too_many_tensors", "too_many_kv", "kv_array_too_long", "kv_arrays_too_large",
                           "kv_string_too_long"})


def check_kv_limits(path: str) -> None:
    """gguf パッケージ (``GGUFReader``) で開く前の確かめ: KV を値を持たずに読み飛ばし、テンソル数・KV 数・KV の配列の
    要素数・KV の文字列の長さの上限 (``LIMIT_REASONS``) を超えていれば ``GGUFLayoutError``。それ以外の形式の誤り (途中で切れているなど) は
    ここでは投げず、gguf パッケージの扱いに任せる (読めるかどうかの判定は変えない)。
    普通のファイルでなければ (名前つきパイプなど) 開かずに ``GGUFLayoutError``。"""
    _require_regular(path)
    try:
        size = os.path.getsize(path)
        with open(path, "rb", buffering=1 << 20) as fh:
            if size < 24 or fh.read(4) != GGUF_MAGIC:
                return
            raw = fh.read(4)
            v_le, v_be = struct.unpack("<I", raw)[0], struct.unpack(">I", raw)[0]
            if v_le in (2, 3):
                endian = "<"
            elif v_be in (2, 3):
                endian = ">"
            else:
                return
            r = _Reader(fh, size, endian)
            r.limit_skipped_strings = True
            n_tensors = r.unpack("Q", "n_tensors")
            n_kv = r.unpack("Q", "n_kv")
            if n_tensors > MAX_N_TENSORS:
                raise GGUFLayoutError("too_many_tensors", str(n_tensors))
            if n_kv > MAX_N_KV:
                raise GGUFLayoutError("too_many_kv", str(n_kv))
            for _ in range(n_kv):
                key = r.string("kv key", keep=True, limit=MAX_KEY_LEN).decode("utf-8", errors="replace")
                _skip_value(r, r.unpack("I", "kv type"), key)
    except GGUFLayoutError as e:
        if e.reason in LIMIT_REASONS:
            raise
    except (OSError, struct.error):
        return


def _align(x: int, a: int) -> int:
    return (x + a - 1) // a * a


# --------------------------------------------------------------------------- KV (メタデータ) の全件

class _Undecodable:
    """UTF-8 として読めない文字列の値 (gguf パッケージの ``field()`` が None を返す場合に合わせる)。"""

    __slots__ = ()

    def __repr__(self):
        return "UNDECODABLE"


UNDECODABLE = _Undecodable()


def _read_value(r: _Reader, vtype: int, what: str, depth: int = 0):
    """KV の値を 1 つ読む。gguf パッケージ (gguf-py 0.19.0) の ``ReaderField.contents()`` と同じ形にする:
    数値は Python の int / float / bool、文字列は str (UTF-8 として読めなければ ``UNDECODABLE``)、配列は
    要素の list (入れ子の配列は葉の値を平らに並べる。gguf-py も平らにする)。"""
    if vtype in _KV_FIXED:
        return r.unpack(_KV_FIXED[vtype], what)
    if vtype == _KV_STRING:
        b = r.string(what, keep=True)
        try:
            return b.decode("utf-8")
        except UnicodeDecodeError:
            return UNDECODABLE
    if vtype == _KV_ARRAY:
        if depth > 2:
            raise GGUFLayoutError("nested_array_too_deep", what)
        et = r.unpack("I", what)
        n = r.unpack("Q", what)
        _count_elements(r, n, what)
        if et in _KV_FIXED:
            fmt = _KV_FIXED[et]
            sz = struct.calcsize(fmt)
            if n > (r.size - r.tell()) // max(sz, 1):
                raise GGUFLayoutError("bad_array_length", what)
            r.need(n * sz, what)
            return list(struct.unpack(f"{r.e}{n}{fmt}", r.fh.read(n * sz)))
        if et in (_KV_STRING, _KV_ARRAY):
            if n > (r.size - r.tell()) // 8:
                raise GGUFLayoutError("bad_array_length", what)
            if et == _KV_STRING:
                vals = r.strings(n, what, keep=True)
                try:
                    for i, b in enumerate(vals):            # 置き換えながら直す (両方の並びを同時に持たない)
                        vals[i] = b.decode("utf-8")
                except UnicodeDecodeError:
                    return UNDECODABLE
                return vals
            out, bad = [], False
            for _ in range(n):
                v = _read_value(r, et, what, depth + 1)
                if v is UNDECODABLE:
                    bad = True
                else:
                    out.extend(v)
            return UNDECODABLE if bad else out
        raise GGUFLayoutError("unknown_kv_type", what)
    raise GGUFLayoutError("unknown_kv_type", what)


def _layout_from_kv(path, r: _Reader, version, n_tensors, kv: dict, types: dict, kv_error) -> dict | None:
    """KV を読み終えた位置から続きを読み、``read_layout`` と同じ結果を作る (ファイルを 2 回読まないため)。テンソルの情報が
    形式に合わなければ None。kv: ``read_metadata`` の値、types: {キー: 値の型の番号}。"""
    strings = {k: v for k, v in kv.items() if types[k] == _KV_STRING and _KEEP_STRING.match(k)}
    role = {k: v for k, v in kv.items() if (types[k] == _KV_STRING and _ROLE_STRING.match(k))
            or (types[k] in _KV_FIXED and _ROLE_SCALAR.match(k))}
    try:
        if any(v is UNDECODABLE for v in (*strings.values(), *role.values())):
            return read_layout(path)                    # 読めない文字を置き換えた文字列は、元のバイト列からしか作れない
        tensors, n_many, max_nd = _read_tensor_infos(r, n_tensors)
        arch = strings.pop("general.architecture", None)
        return _layout(path, r.size, version, r.e, len(kv), r.tell(), tensors, n_many, max_nd, templates=strings,
                       scalars={k: v for k, v in kv.items() if types[k] in _KV_FIXED and _KEEP_SCALAR.match(k)}, arch=arch,
                       role_kv=role, has_tokens="tokenizer.ggml.tokens" in kv,
                       kv_error=kv_error)
    except GGUFLayoutError:
        return None


def read_metadata(path: str, with_layout: bool = False) -> dict:
    """GGUF の KV をすべて読む (テンソルの情報と重み本体は読まない)。形式に合わなければ ``GGUFLayoutError``。

    テンソルの型に依存しないので、gguf パッケージが知らない型 (独自の量子化形式) を含む GGUF でも読める。
    戻り値: version / endian / n_tensors / n_kv / kv ({キー: 値}、ファイルの順)。値の形は ``_read_value``。
    同じキーが 2 回あれば ``duplicate_kv_key`` (gguf パッケージも読み込みを拒む)。kv_error: 種類・語彙・チャットテンプレートの
    KV の型が違えば ("bad_kv_type", キー)、無ければ None。lossy: UTF-8 として読めないチャットテンプレートを、読めない文字を
    置き換えて読んだもの ({キー: 文字列}。kv では ``UNDECODABLE``)。
    with_layout なら ``layout`` に ``read_layout`` と同じ結果 (テンソルの情報が形式に合わなければ None) も入れる。"""
    _require_regular(path)
    size = os.path.getsize(path)
    with open(path, "rb", buffering=1 << 20) as fh:
        r, version, n_tensors, n_kv = _open_header(fh, size)
        kv: dict = {}
        types: dict = {}
        bad: set = set()
        lossy: dict = {}
        for _ in range(n_kv):
            kb = r.string("kv key", keep=True, limit=MAX_KEY_LEN)
            try:
                key = kb.decode("utf-8")
            except UnicodeDecodeError:
                raise GGUFLayoutError("bad_key_encoding", "kv key") from None
            vtype = r.unpack("I", "kv type")
            if key in kv:
                raise GGUFLayoutError("duplicate_kv_key", key)
            if _bad_value_type(r, key, vtype):
                bad.add(key)
            pos = r.tell()
            kv[key] = _read_value(r, vtype, key)
            types[key] = vtype
            if kv[key] is UNDECODABLE and _TEMPLATE_KEY.match(key) and vtype == _KV_STRING:
                fh.seek(pos)
                lossy[key] = r.string(key, keep=True).decode("utf-8", errors="replace")
        err = _first_bad_type(bad)
        lay = {"layout": _layout_from_kv(path, r, version, n_tensors, kv, types, err)} if with_layout else {}
    return {"version": version, "endian": "little" if r.e == "<" else "big",
            "n_tensors": n_tensors, "n_kv": n_kv, "kv": kv, "kv_error": err, "lossy": lossy,
            "path": os.path.abspath(path), **lay}


def split_info(kv: dict) -> dict | None:
    """KV の ``split.no`` / ``split.count`` / ``split.tensors.count`` (分割 GGUF の印)。どれも無ければ None。
    分割かどうかはファイル名でなくこの KV で決める。"""
    out = {}
    for k, name in (("split.no", "no"), ("split.count", "count"), ("split.tensors.count", "tensors_count")):
        v = kv.get(k)
        if isinstance(v, int) and not isinstance(v, bool):
            out[name] = v
    return out or None


def is_split_continuation(sp: dict | None) -> bool:
    """分割の 2 つ目以降 (``split.no`` が 0 でない)。tokenizer と chat template は最初の分割にしか無い。"""
    return bool(sp) and isinstance(sp.get("no"), int) and sp["no"] != 0


# --------------------------------------------------------------------------- 形式の目印

# 先頭のバイトによる分類 (長いものから照合する)
_HEAD_MAGIC = (
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "ole_compound"), (b"MSCF\x00\x00\x00\x00", "cab"),
    (b"7z\xbc\xaf\x27\x1c", "7z"), (b"\xfd7zXZ\x00", "xz"), (b"Rar!\x1a\x07", "rar"),
    (b"%PDF-", "pdf"), (b"\x7fELF", "elf"),
    (b"\xfe\xed\xfa\xce", "macho"), (b"\xfe\xed\xfa\xcf", "macho"), (b"\xce\xfa\xed\xfe", "macho"),
    (b"\xcf\xfa\xed\xfe", "macho"), (b"\xca\xfe\xba\xbe", "macho_fat_or_java_class"),
    (b"PK\x03\x04", "zip"), (b"PK\x05\x06", "zip"), (b"PK\x07\x08", "zip"),
    (b"\x28\xb5\x2f\xfd", "zstd"), (b"\x00asm", "wasm"), (b"GGUF", "gguf"),
    (b"BZh", "bzip2"), (b"\x1f\x8b", "gzip"), (b"MZ", "windows_executable"), (b"#!", "script"),
    (b"\x89HDF\r\n\x1a\n", "hdf5"), (b"\x93NUMPY", "npy"),
)
_SCRIPT_HEADS = (b"@echo", b"powershell", b"pwsh", b"<?php", b"<script", b"set-executionpolicy",
                 b"#requires", b"function ", b"param(", b"rem ", b"on error resume", b"wscript.",
                 b"<html", b"<!doctype html", b"<hta:")
# 実行できる形式・アーカイブ・スクリプト (余りやすき間にあれば danger)
DANGEROUS_KINDS = {"windows_executable", "elf", "macho", "macho_fat_or_java_class", "zip", "7z", "rar",
                   "gzip", "xz", "bzip2", "zstd", "cab", "ole_compound", "wasm", "script",
                   "serialized_pickle"}


def classify_head(b: bytes) -> str:
    """先頭の数バイトから形式を分類する (不明は unknown、すべて 0 は zeros、印字可能な文字だけなら text)。"""
    if not b:
        return "empty"
    for magic, kind in _HEAD_MAGIC:
        if b.startswith(magic):
            return kind
    if len(b) >= 2 and b[0] == 0x80 and 2 <= b[1] <= 5:
        return "serialized_pickle"
    low = b[:64].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    if any(low.startswith(h) for h in _SCRIPT_HEADS):
        return "script"
    if not any(b):
        return "zeros"
    head = b[:512]
    printable = sum(1 for c in head if 32 <= c < 127 or c in (9, 10, 13))
    if printable >= 0.95 * len(head):
        return "text"
    return "unknown"


# ONNX (protobuf の ModelProto) の先頭: field 1 (ir_version、varint) のあとに続きうる field の tag
_ONNX_NEXT_TAGS = {0x12, 0x1a, 0x22, 0x28, 0x32, 0x3a, 0x42, 0x72, 0x82}


def identify_format(b: bytes) -> str:
    """ファイルの先頭 (512 バイト程度) から形式を特定する (``classify_head`` を広げたもの。中身の解析はしない)。

    ``classify_head`` の分類に加えて: TFLite (4〜8 バイト目が ``TFL3``)、tar (257 バイト目からの ``ustar``)、ONNX の
    可能性 (protobuf の field 1 = ir_version の varint で始まり、次の tag が ModelProto の field のもの。確実ではないので
    ``onnx_possible``)。safetensors・GGUF・pickle・zip の中身の判定は呼び出し側で行う。"""
    k = classify_head(b)
    if k not in ("unknown", "text", "zeros"):
        return k
    if len(b) >= 8 and b[4:8] == b"TFL3":
        return "tflite"
    if len(b) >= 262 and b[257:262] == b"ustar":
        return "tar"
    if len(b) >= 3 and b[0] == 0x08 and 1 <= b[1] <= 0x20 and b[2] in _ONNX_NEXT_TAGS:
        return "onnx_possible"
    return k


# 領域の中を走査する目印 (偶然の一致が少ない 4 バイト以上のもの。PE は e_lfanew の先の "PE\0\0" まで
# 確かめる。2 バイトの "MZ" だけでは数えない)。(先頭のバイト列, 種類, 位置で照合する正規表現か None)。
# 走査は先頭のバイト列を bytes.find で探し (C の速さ)、見つかった位置でだけ正規表現と検証を当てる。
_EMBED = (
    (b"MZ", "windows_executable", None),
    (b"\x7fELF", "elf", re.compile(rb"\x7fELF[\x01\x02][\x01\x02]\x01")),
    (b"\xfe\xed\xfa", "macho", re.compile(rb"\xfe\xed\xfa[\xce\xcf]")),
    (b"\xce\xfa\xed\xfe", "macho", None), (b"\xcf\xfa\xed\xfe", "macho", None),
    (b"PK\x03\x04", "zip", re.compile(rb"PK\x03\x04[\x0a-\x3f]\x00")),
    (b"7z\xbc\xaf\x27\x1c", "7z", None), (b"Rar!\x1a\x07", "rar", None), (b"\xfd7zXZ\x00", "xz", None),
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1", "ole_compound", None), (b"MSCF\x00\x00\x00\x00", "cab", None),
    (b"\x1f\x8b\x08", "gzip", re.compile(rb"\x1f\x8b\x08[\x00-\x1f]....[\x00\x02\x04][\x00-\x0d\xff]", re.S)),
    (b"BZh", "bzip2", re.compile(rb"BZh[1-9]1AY&SY")),
    (b"%PDF-", "pdf", re.compile(rb"%PDF-[12]\.")),
    (b"GGUF", "gguf", re.compile(rb"GGUF[\x02\x03]\x00\x00\x00")),
    (b"#!", "script", re.compile(rb"#! ?/(?:usr/)?(?:local/)?bin/")),
)
# 大文字・小文字を区別しない語 (小文字にした領域で探す)。スクリプトの形の目印として数える
_EMBED_WORDS = (b"powershell", b"invoke-expression", b"frombase64string", b"<?php", b"@echo off",
                b"downloadstring", b"start-process")
_MACHO_CPU = {7, 12, 18, 0x01000007, 0x0100000C, 0x01000012}
_OVERLAP = 4200                   # PE の e_lfanew (< 4096) の先を確かめるための重ね幅


def _valid_pe(buf: bytes, p: int):
    """buf[p:] の "MZ" が PE の見出しを持つか。確かめられない (buf が足りない) なら None。"""
    if p + 0x40 > len(buf):
        return None
    lf = struct.unpack_from("<I", buf, p + 0x3C)[0]
    if lf < 0x40 or lf >= 4096:
        return False
    if p + lf + 4 > len(buf):
        return None
    return buf[p + lf: p + lf + 4] == b"PE\x00\x00"


def _valid_macho(buf: bytes, p: int, m: bytes):
    if p + 8 > len(buf):
        return None
    cpu = struct.unpack_from("<I" if m[0] in (0xCE, 0xCF) else ">I", buf, p + 4)[0]
    return cpu in _MACHO_CPU


class _RegionScan:
    """領域をストリームで読み、sha256・0 以外のバイト数・形式の目印の件数を数える。"""

    def __init__(self):
        self.h = hashlib.sha256()
        self.n = 0
        self.nonzero = 0
        self.head = b""
        self.kinds: dict = {}
        self.first: dict = {}
        self._tail = b""
        self._tail_start = 0

    def _count(self, kind: str, pos: int):
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        lst = self.first.setdefault(kind, [])
        if len(lst) < MAX_LISTED:
            lst.append(pos)

    def _scan(self, buf: bytes, buf_start: int, limit: int):
        """buf の中で、開始位置が limit (buf の中の位置) より前の目印を数える。"""
        hits = []
        for prefix, kind, rx in _EMBED:
            i = buf.find(prefix, 0, limit + len(prefix) - 1)
            while 0 <= i < limit:
                ok = True
                if rx is not None:
                    ok = rx.match(buf, i) is not None
                if ok and kind == "windows_executable":
                    ok = bool(_valid_pe(buf, i))
                elif ok and kind == "macho":
                    ok = bool(_valid_macho(buf, i, buf[i:i + 4]))
                if ok:
                    hits.append((i, kind))
                i = buf.find(prefix, i + 1, limit + len(prefix) - 1)
        low = buf.lower()
        for w in _EMBED_WORDS:
            i = low.find(w, 0, limit + len(w) - 1)
            while 0 <= i < limit:
                hits.append((i, "script"))
                i = low.find(w, i + 1, limit + len(w) - 1)
        for i, kind in sorted(hits):
            self._count(kind, buf_start + i)

    def feed(self, b: bytes):
        if not b:
            return
        if len(self.head) < 512:
            self.head += b[:512 - len(self.head)]
        self.h.update(b)
        self.nonzero += len(b) - b.count(0)
        buf = self._tail + b
        start = self._tail_start
        limit = max(0, len(buf) - _OVERLAP)
        if any(buf):
            self._scan(buf, start, limit)
        self._tail = buf[limit:]
        self._tail_start = start + limit
        self.n += len(b)

    def finish(self):
        if self._tail and any(self._tail):
            self._scan(self._tail, self._tail_start, len(self._tail))
        self._tail = b""


def _scan_region(fh, start: int, n: int) -> _RegionScan:
    s = _RegionScan()
    fh.seek(start)
    left = n
    while left > 0:
        b = fh.read(min(READ_BUF, left))
        if not b:
            break
        s.feed(b)
        left -= len(b)
    s.finish()
    return s


def scan_gap(fh, start: int, n: int) -> dict:
    """すき間 1 つを走査する。``GAP_SCAN_HEAD + GAP_SCAN_TAIL`` を超えるすき間は先頭 ``GAP_SCAN_HEAD`` と末尾
    ``GAP_SCAN_TAIL`` だけを読む (間は読まない)。戻り値: nonzero (0 以外のバイト数。読んだ範囲のみ) / kinds (形式の
    目印の件数) / scanned (読んだバイト数) / truncated (省いた範囲があるか)。"""
    head, tail = GAP_SCAN_HEAD, GAP_SCAN_TAIL
    if n <= head + tail:
        s = _scan_region(fh, start, n)
        return {"nonzero": s.nonzero, "kinds": dict(s.kinds), "scanned": n, "truncated": False}
    s1 = _scan_region(fh, start, head)
    s2 = _scan_region(fh, start + n - tail, tail)
    kinds = dict(s1.kinds)
    for k, c in s2.kinds.items():
        kinds[k] = kinds.get(k, 0) + c
    return {"nonzero": s1.nonzero + s2.nonzero, "kinds": kinds, "scanned": head + tail, "truncated": True}


MAX_EMBEDDED_LISTED = 50          # scan_whole_file の embedded (種類と位置) の一覧の上限


def _first_nonzero(fh, start: int, n: int):
    """[start, start + n) の最初の 0 でないバイトの位置 (無ければ None)。"""
    fh.seek(start)
    pos, left = start, n
    while left > 0:
        b = fh.read(min(READ_BUF, left))
        if not b:
            break
        s = b.lstrip(b"\x00")
        if s:
            return pos + len(b) - len(s)
        pos += len(b)
        left -= len(b)
    return None


def scan_whole_file(path: str) -> dict:
    """拡張子が重みなのに中身がその形式でないファイルの中身の走査 (すき間と同じ走査をファイル全体にかける)。

    ``GAP_SCAN_HEAD + GAP_SCAN_TAIL`` を超えるファイルは先頭 ``GAP_SCAN_HEAD`` と末尾 ``GAP_SCAN_TAIL`` だけを読む
    (省いたら ``scan_truncated`` と ``scanned_bytes``)。先頭の 0 の連なりを飛ばし、最初の 0 でないバイトの位置から
    先頭の形式を ``classify_head`` で見る (探すのは読んだ範囲の中だけ)。本文は返さない。

    戻り値: file_size / scanned_bytes / scan_truncated / all_zero (読んだ範囲がすべて 0) / nonzero_bytes /
    leading_zero_bytes (先頭の 0 の連なりの長さ。読んだ先頭の範囲がすべて 0 で省いた範囲があるときは下限で、
    ``leading_zero_bytes_is_lower_bound``) / first_nonzero_offset / head_kind (最初の 0 でないバイトからの分類。
    すべて 0 なら zeros、空なら empty) / embedded ([{kind, offset}]、位置の順、``MAX_EMBEDDED_LISTED`` まで) /
    embedded_kinds (種類ごとの件数)。"""
    size = os.path.getsize(path)
    head, tail = GAP_SCAN_HEAD, GAP_SCAN_TAIL
    truncated = size > head + tail
    regions = [(0, head), (size - tail, tail)] if truncated else [(0, size)]
    kinds: dict = {}
    hits: list = []
    nonzero = 0
    first = None
    with open(path, "rb") as fh:
        for start, n in regions:
            s = _scan_region(fh, start, n)
            nonzero += s.nonzero
            for k, c in s.kinds.items():
                kinds[k] = kinds.get(k, 0) + c
            hits.extend((start + p, k) for k, ps in s.first.items() for p in ps)
            if first is None and s.nonzero:
                first = _first_nonzero(fh, start, n)
        head_kind = "empty" if size == 0 else "zeros"
        if first is not None:
            fh.seek(first)
            head_kind = classify_head(fh.read(512))
    if first is None:
        lead = head if truncated else size
    else:
        lead = first if first < head or not truncated else head
    out = {"file_size": size, "scanned_bytes": sum(n for _, n in regions), "scan_truncated": truncated,
           "all_zero": nonzero == 0, "nonzero_bytes": nonzero, "leading_zero_bytes": lead,
           "first_nonzero_offset": first, "head_kind": head_kind,
           "embedded": [{"kind": k, "offset": p} for p, k in sorted(hits)[:MAX_EMBEDDED_LISTED]],
           "embedded_kinds": dict(sorted(kinds.items()))}
    if truncated and (first is None or first >= head):
        out["leading_zero_bytes_is_lower_bound"] = True
    if truncated:
        out["scan_limit"] = {"head_bytes": head, "tail_bytes": tail}
    return out


# --------------------------------------------------------------------------- 構造の検査

def mark_gap_truncation(gi: dict, scanned: int, n_truncated: int) -> None:
    """すき間の走査を省いたことを記録する (省いたときだけキーを足す。省かなければレポートは今までと同じ)。"""
    gi["scan_truncated"] = True
    gi["scanned_bytes"] = scanned
    gi["n_truncated_regions"] = n_truncated
    gi["scan_limit_per_region"] = {"head_bytes": GAP_SCAN_HEAD, "tail_bytes": GAP_SCAN_TAIL}


def inspect_structure(layout: dict) -> dict:
    """read_layout の結果から、末尾の余り・すき間・範囲の重なり・はみ出しを調べる (本文は返さない)。"""
    path, size = layout["path"], layout["file_size"]
    ds, al = layout["data_start"], layout["alignment"]
    ts = layout["tensors"]
    out = {"readable": True, "version": layout["version"], "endian": layout["endian"],
           "alignment": al, "alignment_source": layout["alignment_source"],
           "n_tensors": layout["n_tensors"], "n_kv": layout["n_kv"], "file_size": size,
           "header_end": layout["header_end"], "data_start": ds, "split": layout["split"]}
    unknown = sorted({t[1] for t in ts if t[3] is None})
    ext = sorted((ds + off, ds + off + nb) for _, _, off, nb in ts if nb is not None)
    n_overlap = n_out = 0
    misaligned = sum(1 for _, _, off, _ in ts if off % al)
    run_end = ds
    gaps = [] if layout["header_end"] >= ds else [(layout["header_end"], ds)]
    for i, (a, b) in enumerate(ext):
        if b > size:
            n_out += 1
        if i and a < run_end:
            n_overlap += 1
        elif a > run_end:
            gaps.append((run_end, a))
        run_end = max(run_end, b)
    data_end = run_end
    expected_end = ds + _align(data_end - ds, al) if ext else ds
    if data_end < min(expected_end, size):
        gaps.append((data_end, min(expected_end, size)))
    out["tensors"] = {"n_overlapping": n_overlap, "n_out_of_file": n_out, "n_misaligned": misaligned,
                      "n_unknown_type": sum(1 for t in ts if t[3] is None), "unknown_types": unknown}
    if layout.get("n_many_dims"):
        # ggml の上限 (4) を超える次元数のテンソル (ComfyUI 向けの配布物など)。範囲の計算は通常どおり
        out["tensors"]["n_many_dims"] = layout["n_many_dims"]
        out["tensors"]["max_n_dims"] = layout["max_n_dims"]
    out["data_end"] = data_end
    out["expected_end"] = expected_end
    if unknown:
        # 型の大きさが分からないテンソルがあると、最後のテンソルの終わりが決まらない
        out["trailing"] = {"determined": False, "reason": "unknown_tensor_type"}
        out["gaps"] = {"determined": False, "reason": "unknown_tensor_type"}
        return out
    gi = {"determined": True, "n_regions": 0, "total_bytes": 0, "max_bytes": 0,
          "n_regions_ge_alignment": 0, "n_nonzero_regions": 0, "nonzero_bytes": 0,
          "embedded_kinds": {}}
    scanned, n_trunc = 0, 0
    with open(path, "rb") as fh:
        for a, b in gaps:
            b = min(b, size)
            if b <= a:
                continue
            n = b - a
            gi["n_regions"] += 1
            gi["total_bytes"] += n
            gi["max_bytes"] = max(gi["max_bytes"], n)
            if n >= al:
                gi["n_regions_ge_alignment"] += 1
            s = scan_gap(fh, a, n)
            scanned += s["scanned"]
            n_trunc += s["truncated"]
            if s["nonzero"]:
                gi["n_nonzero_regions"] += 1
                gi["nonzero_bytes"] += s["nonzero"]
                for k, c in s["kinds"].items():
                    gi["embedded_kinds"][k] = gi["embedded_kinds"].get(k, 0) + c
        gi["embedded_kinds"] = dict(sorted(gi["embedded_kinds"].items()))
        if n_trunc:
            mark_gap_truncation(gi, scanned, n_trunc)
        out["gaps"] = gi
        if size > expected_end:
            n = size - expected_end
            s = _scan_region(fh, expected_end, n)
            out["trailing"] = {"determined": True, "present": True, "start": expected_end, "n_bytes": n,
                               "sha256": s.h.hexdigest(), "all_zero": s.nonzero == 0,
                               "nonzero_bytes": s.nonzero, "head_kind": classify_head(s.head),
                               "embedded_kinds": dict(sorted(s.kinds.items())),
                               "embedded_first_offsets": {k: [p for p in v]
                                                          for k, v in sorted(s.first.items())}}
        else:
            out["trailing"] = {"determined": True, "present": False, "n_bytes": 0}
    return out


def structure(path: str) -> dict:
    """read_layout + inspect_structure。戻り値 (構造の要約, layout)。読めなければ
    ({"readable": False, "reason": 理由コード}, None)。"""
    try:
        lay = read_layout(path)
    except GGUFLayoutError as e:
        return {"readable": False, "reason": e.reason}, None
    except OSError as e:
        return {"readable": False, "reason": "os_error:" + type(e).__name__}, None
    return inspect_structure(lay), lay
