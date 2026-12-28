"""safetensors のファイルの配置 (ヘッダ・テンソルの範囲・末尾の余り・すき間) を、safetensors パッケージを使わずに読む。

標準ライブラリだけを使う (numpy も使わない)。**重み本体は読まない**: 読むのは先頭 8 バイト (ヘッダの長さ)、
JSON のヘッダ、テンソルの範囲の外 (テンソル同士のすき間と最後のテンソルのうしろの余り) だけ。余りとすき間の
sha256・形式の分類・中の目印の走査は ``gguf_layout`` の部品 (``classify_head``、領域のストリーム走査、
``DANGEROUS_KINDS``) を共用する (GGUF と同じ規則で数える)。

safetensors の形式: 先頭 8 バイト (リトルエンディアンの u64) がヘッダの長さ N、続く N バイトが UTF-8 の JSON
(オブジェクト。キーはテンソル名と任意の ``__metadata__``)、その後ろがデータ領域。各テンソルは ``dtype``・
``shape``・``data_offsets: [begin, end]`` (データ領域の先頭からの相対)。公式の実装 (huggingface/safetensors の
``tensor.rs``、2026-11-29 に閲覧) は、N ≤ 100,000,000、テンソルを begin の順に並べて前の end と次の begin が
等しいこと (すき間・重なりなし)、end − begin = 要素数 × dtype のビット数 / 8、最後の end がデータ領域の終わりと
一致すること (余りなし。"incomplete metadata, file not fully covered") を検証し、合わなければ読み込みを拒否する。
公式の書き手はヘッダを空白 (0x20) で 8 バイト境界に詰める (詰め物は 0〜7 バイト)。JSON のうしろの空白は
読み手が許すが、空白以外は拒否する。

- ``inspect(path)``: 構造の要約 (本文は返さない。位置・バイト数・sha256・すべて 0 か・形式の分類・件数だけ)。
  読めなければ ``{"readable": False, "reason": 理由コード}``。例外は出さない (OSError も理由コードにする)。
  次元数が ``limits.MAX_SAFETENSORS_NDIM`` を超えるテンソルは、形の合わない項目 (``bad_tensor_entry``) に数える。
"""
from __future__ import annotations

import json
import os
import struct

from . import gguf_layout as _gl
from . import limits

# 公式の実装の上限 (MAX_HEADER_SIZE = 100_000_000。100MiB ではない)
MAX_HEADER_BYTES = 100_000_000
# 公式の書き手の詰め物は 0〜7 バイト (8 バイト境界)。ページ (4,096 バイト) への整列でも 4,095 バイトで足りる
# ので、4,096 バイト以上の空白の詰め物は整列では説明がつかない (所見にする)
PADDING_LIMIT = 4096
JSON_WS = " \t\n\r"

# dtype → 1 要素のビット数 (公式の Dtype::bitsize と同じ表)
DTYPE_BITS = {
    "BOOL": 8, "F4": 4, "F6_E2M3": 6, "F6_E3M2": 6, "U8": 8, "I8": 8,
    "F8_E5M2": 8, "F8_E4M3": 8, "F8_E8M0": 8, "F8_E4M3FNUZ": 8, "F8_E5M2FNUZ": 8,
    "I16": 16, "U16": 16, "F16": 16, "BF16": 16,
    "I32": 32, "U32": 32, "F32": 32, "C64": 64, "F64": 64, "I64": 64, "U64": 64,
}


def _is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def _parse_header(text: str):
    """JSON のヘッダを読む。戻り値 (オブジェクト, JSON の終わりの位置, 重複キーの件数)。
    読めなければ ValueError (理由コード)。重複キーは入れ子の中も数える (最後の値を使う = Python の json と同じ)。"""
    dup = [0]

    def hook(pairs):
        seen = set()
        out = {}
        for k, v in pairs:
            if k in seen:
                dup[0] += 1
            seen.add(k)
            out[k] = v
        return out

    lead = len(text) - len(text.lstrip(JSON_WS))
    try:
        obj, end = json.JSONDecoder(object_pairs_hook=hook).raw_decode(text, lead)
    except (json.JSONDecodeError, RecursionError):
        raise ValueError("header_not_json") from None
    if not isinstance(obj, dict):
        raise ValueError("header_not_object")
    return obj, lead, end, dup[0]


_CONTAINERS = frozenset((dict, list))


def too_deep(v) -> bool:
    """入れ子が ``limits.MAX_JSON_DEPTH`` 段より深いか (再帰を使わない。v は json で読んだ値。正しい ``__metadata__`` は 1 段)。"""
    level = [v] if type(v) in _CONTAINERS else []
    for _ in range(limits.MAX_JSON_DEPTH):
        # json が作る値だけを見るので、型は等しいかで足りる (大きな tokenizer.json でも速い)
        level = [x for c in level for x in (c.values() if type(c) is dict else c) if type(x) in _CONTAINERS]
        if not level:
            return False
    return True


def inspect(path: str, tally: dict | None = None) -> dict:
    """safetensors の構造の要約。読めなければ {"readable": False, "reason": ...}。

    tally を渡すと、ヘッダにあるテンソルの名前 (``names``: 集合) と、dtype ごとの本数とバイト数 (``dtypes``: {dtype:
    [本数, バイト数]}) をそこに足す (戻り値は変わらない。形の正しいテンソルの行だけを数える)。"""
    try:
        return _inspect(path, tally)
    except OSError as e:
        return {"readable": False, "reason": "os_error:" + type(e).__name__}


def _inspect(path: str, tally: dict | None) -> dict:
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) < 8:
            return {"readable": False, "reason": "file_too_small", "file_size": size}
        n = struct.unpack("<Q", head)[0]
        if n > MAX_HEADER_BYTES:
            return {"readable": False, "reason": "header_too_large", "file_size": size, "header_length": n}
        if 8 + n > size:
            return {"readable": False, "reason": "header_length_out_of_range", "file_size": size,
                    "header_length": n}
        raw = fh.read(n)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"readable": False, "reason": "header_not_utf8", "file_size": size, "header_length": n}
    try:
        obj, lead, end, n_dup = _parse_header(text)
    except ValueError as e:
        return {"readable": False, "reason": str(e), "file_size": size, "header_length": n}
    rest = text[end:]
    pad_ws = len(rest) - len(rest.lstrip(JSON_WS))
    tail_non_ws = rest[pad_ws:]
    pad_chars = sorted({{" ": "space", "\t": "tab", "\n": "lf", "\r": "cr"}[c] for c in rest[:pad_ws]})
    ds = 8 + n
    header = {"leading_whitespace_bytes": len(text[:lead].encode("utf-8")),
              "padding_bytes": len(rest[:pad_ws].encode("utf-8")), "padding_chars": pad_chars,
              "non_whitespace_after_json_bytes": len(tail_non_ws.encode("utf-8")),
              "n_duplicate_keys": n_dup, "has_metadata": "__metadata__" in obj,
              "data_start_aligned_8": ds % 8 == 0}
    if too_deep(obj.get("__metadata__")):
        header["metadata_too_deep"] = True
    out = {"readable": True, "file_size": size, "header_length": n, "data_start": ds, "header": header}
    ranges = []                     # (begin, end) 大きさの検査を通ったかに関わらず、begin ≤ end のもの
    n_size = n_bad_off = n_unknown = 0
    unknown = set()
    bad_entry = 0
    for name, info in obj.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            bad_entry += 1
            continue
        dt, shp, offs = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if (not isinstance(dt, str) or not isinstance(shp, list) or len(shp) > limits.MAX_SAFETENSORS_NDIM
                or not all(_is_int(x) and x >= 0 for x in shp)
                or not isinstance(offs, list) or len(offs) != 2
                or not all(_is_int(x) and x >= 0 for x in offs)):
            bad_entry += 1
            continue
        b, e = offs
        if b > e:
            n_bad_off += 1
            continue
        ranges.append((b, e))
        if tally is not None:
            tally.setdefault("names", set()).add(name)
            d = tally.setdefault("dtypes", {}).setdefault(dt if len(dt) <= 32 else dt[:32] + "...", [0, 0])
            d[0] += 1
            d[1] += e - b
        bits = DTYPE_BITS.get(dt)
        if bits is None:
            n_unknown += 1
            unknown.add(dt if len(dt) <= 32 else dt[:32] + "...")
            continue
        # 要素数の積は、範囲のバイト数から見て合いえない大きさを超えた時点で打ち切る (1 要素は 4 ビット以上なので、
        # cap を超えれば大きさは必ず合わない。巨大な整数の掛け算を続けない)
        ne, cap = 1, (e - b) * 8 + 8
        if 0 not in shp:
            for x in shp:
                ne *= x
                if ne > cap:
                    break
        else:
            ne = 0
        if ne > cap or ne * bits % 8 or ne * bits // 8 != e - b:
            n_size += 1
    out["n_tensors"] = sum(1 for k in obj if k != "__metadata__")
    if bad_entry:
        out["readable"] = False
        out["reason"] = "bad_tensor_entry"
        out["n_bad_entries"] = bad_entry
        return out
    ranges.sort()
    n_overlap = n_out = 0
    gaps = []
    run_end = 0
    for i, (b, e) in enumerate(ranges):
        if ds + e > size:
            n_out += 1
        if i and b < run_end:
            n_overlap += 1
        elif b > run_end:
            gaps.append((run_end, b))
        run_end = max(run_end, e)
    data_end = ds + run_end
    out["tensors"] = {"n_overlapping": n_overlap, "n_out_of_file": n_out, "n_size_mismatch": n_size,
                      "n_begin_after_end": n_bad_off, "n_unknown_dtype": n_unknown,
                      "unknown_dtypes": sorted(unknown)[:_gl.MAX_LISTED]}
    out["data_end"] = data_end
    gi = {"determined": True, "n_regions": 0, "total_bytes": 0, "max_bytes": 0, "n_nonzero_regions": 0,
          "nonzero_bytes": 0, "embedded_kinds": {}}
    scanned, n_trunc = 0, 0
    with open(path, "rb") as fh:
        for a, b in gaps:
            a, b = ds + a, min(ds + b, size)
            if b <= a:
                continue
            m = b - a
            gi["n_regions"] += 1
            gi["total_bytes"] += m
            gi["max_bytes"] = max(gi["max_bytes"], m)
            s = _gl.scan_gap(fh, a, m)          # 1 つのすき間につき先頭と末尾だけ (GGUF と同じ上限)
            scanned += s["scanned"]
            n_trunc += s["truncated"]
            if s["nonzero"]:
                gi["n_nonzero_regions"] += 1
                gi["nonzero_bytes"] += s["nonzero"]
                for k, c in s["kinds"].items():
                    gi["embedded_kinds"][k] = gi["embedded_kinds"].get(k, 0) + c
        gi["embedded_kinds"] = dict(sorted(gi["embedded_kinds"].items()))
        if n_trunc:
            _gl.mark_gap_truncation(gi, scanned, n_trunc)
        out["gaps"] = gi
        if size > data_end:
            m = size - data_end
            s = _gl._scan_region(fh, data_end, m)
            out["trailing"] = {"determined": True, "present": True, "start": data_end, "n_bytes": m,
                               "sha256": s.h.hexdigest(), "all_zero": s.nonzero == 0,
                               "nonzero_bytes": s.nonzero, "head_kind": _gl.classify_head(s.head),
                               "embedded_kinds": dict(sorted(s.kinds.items())),
                               "embedded_first_offsets": {k: list(v) for k, v in sorted(s.first.items())}}
        else:
            out["trailing"] = {"determined": True, "present": False, "n_bytes": 0}
    return out


def pow2_alignment(x: int, cap: int = 1 << 30) -> int:
    """x を割り切る最大の 2 のべき (cap まで。x = 0 なら cap)。データ領域の先頭がどの境界に整列しているかの記録用。"""
    if x <= 0:
        return cap
    return min(x & -x, cap)


# 詰め物を「整列で説明がつく」とみなす整列の上限 (1MiB)
MAX_EXPLAINED_ALIGNMENT = 1 << 20


def padding_explained_by_alignment(header: dict, data_start: int) -> bool:
    """ヘッダの詰め物が整列で説明がつくか: JSON のうしろが空白 (0x20) だけで、データ領域の先頭が、詰め物の長さより
    大きい 2 のべき A (A ≤ 1MiB) の倍数であること (A の境界に置くための詰め物は A 未満で足りる)。"""
    if header.get("non_whitespace_after_json_bytes") or header.get("padding_chars") != ["space"]:
        return False
    return pow2_alignment(data_start, MAX_EXPLAINED_ALIGNMENT) > header.get("padding_bytes", 0)


def is_dangerous_region(kinds, head_kind: str | None = None) -> bool:
    """余り・すき間の先頭の形式か中の目印が、実行ファイル・アーカイブ・スクリプトの形か (GGUF と同じ集合)。"""
    return (head_kind in _gl.DANGEROUS_KINDS) or bool(set(kinds) & _gl.DANGEROUS_KINDS)
