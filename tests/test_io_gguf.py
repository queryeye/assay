"""GGUF の読み込み (kbi/core/io_gguf.py) と、gguf パッケージを使わない配置の読み取り (kbi/core/gguf_layout.py)。

合成の GGUF は小さな数値のテンソルだけを持つ。gguf パッケージが要るテストは無ければ skip する
(gguf_layout のテストは gguf なしでも動くので skip しない)。
"""
import os
import struct

import numpy as np
import pytest

from _gguf_synth import F32, f32_tensor, simple, write_gguf
from kbi.core import gguf_layout as gl

try:
    import gguf
    HAVE_GGUF = True
except ImportError:                       # pragma: no cover
    gguf = None
    HAVE_GGUF = False

needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")


# --------------------------------------------------------------------------- gguf_layout (gguf なし)

def test_layout_reads_header_without_gguf(tmp_path):
    p = str(tmp_path / "s.gguf")
    w = simple(p, strings={"split.note": "x"}, u32={"split.no": 0, "split.count": 1})
    lay = gl.read_layout(p)
    assert (lay["version"], lay["endian"], lay["n_tensors"], lay["alignment"]) == (3, "little", 2, 32)
    assert lay["alignment_source"] == "default" and lay["architecture"] == "llama"
    assert lay["data_start"] == w["data_start"] and lay["file_size"] == w["expected_end"]
    assert [(t[0], t[1], t[2], t[3]) for t in lay["tensors"]] == [("a.weight", "F32", 0, 20),
                                                                   ("b.weight", "F32", 32, 12)]
    assert list(lay["templates"]) == ["tokenizer.chat_template"]
    assert lay["split"] == {"count": 1, "no": 0}


def test_layout_custom_alignment(tmp_path):
    p = str(tmp_path / "a.gguf")
    write_gguf(p, [f32_tensor("x", 3), f32_tensor("y", 1)], alignment=64)
    lay = gl.read_layout(p)
    assert lay["alignment"] == 64 and lay["alignment_source"] == "general.alignment"
    assert lay["data_start"] % 64 == 0 and lay["tensors"][1][2] == 64
    st = gl.inspect_structure(lay)
    assert st["trailing"]["present"] is False and st["gaps"]["n_nonzero_regions"] == 0


@pytest.mark.parametrize("mut,reason", [
    (lambda b: b"GGUX" + b[4:], "not_gguf"),
    (lambda b: b[:4] + struct.pack("<I", 1) + b[8:], "unsupported_version"),
    (lambda b: b[:40], "truncated_header"),
])
def test_layout_reason_codes(tmp_path, mut, reason):
    p = str(tmp_path / "x.gguf")
    simple(p)
    with open(p, "rb") as fh:
        b = fh.read()
    with open(p, "wb") as fh:
        fh.write(mut(b))
    with pytest.raises(gl.GGUFLayoutError) as ei:
        gl.read_layout(p)
    assert ei.value.reason == reason
    st, lay = gl.structure(p)
    assert st == {"readable": False, "reason": reason} and lay is None


def test_layout_unknown_type_is_undetermined(tmp_path):
    p = str(tmp_path / "u.gguf")
    write_gguf(p, [f32_tensor("a", 4), ("b", 99, [4], b"\x00" * 16)])
    st = gl.inspect_structure(gl.read_layout(p))
    assert st["trailing"] == {"determined": False, "reason": "unknown_tensor_type"}
    assert st["tensors"]["unknown_types"] == ["type_99"]


def test_layout_big_endian(tmp_path):
    """ビッグエンディアンの GGUF (版の 4 バイトが逆順) も読む。"""
    def s(b):
        return struct.pack(">Q", len(b)) + b
    kv = s(b"general.architecture") + struct.pack(">I", 8) + s(b"llama")
    ti = s(b"a") + struct.pack(">I", 1) + struct.pack(">Q", 4) + struct.pack(">I", F32) + struct.pack(">Q", 0)
    head = b"GGUF" + struct.pack(">I", 3) + struct.pack(">QQ", 1, 1) + kv + ti
    ds = (len(head) + 31) // 32 * 32
    p = str(tmp_path / "be.gguf")
    with open(p, "wb") as fh:
        fh.write(head + b"\x00" * (ds - len(head)) + struct.pack(">4f", 1, 2, 3, 4) + b"\x00" * 16)
    lay = gl.read_layout(p)
    assert lay["endian"] == "big" and lay["tensors"] == [("a", "F32", 0, 16)]
    assert gl.inspect_structure(lay)["trailing"]["present"] is False


def test_classify_head():
    assert gl.classify_head(b"MZ" + b"\x00" * 30) == "windows_executable"
    assert gl.classify_head(b"\x7fELF\x02\x01\x01") == "elf"
    assert gl.classify_head(b"PK\x03\x04") == "zip"
    assert gl.classify_head(b"7z\xbc\xaf\x27\x1c") == "7z"
    assert gl.classify_head(b"\x1f\x8b\x08\x00") == "gzip"
    assert gl.classify_head(b"#!/bin/sh\n") == "script"
    assert gl.classify_head(b"@ECHO OFF\r\n") == "script"
    assert gl.classify_head(b"%PDF-1.7") == "pdf"
    assert gl.classify_head(b"\x00" * 64) == "zeros"
    assert gl.classify_head(b"hello world\n") == "text"
    assert gl.classify_head(bytes(range(1, 200))) == "unknown"


# --------------------------------------------------------------------------- gguf パッケージとの照合

@needs_gguf
def test_type_table_matches_gguf_package():
    sizes = {int(k.value): (k.name, bs, ts) for k, (bs, ts) in gguf.GGML_QUANT_SIZES.items()}
    for t, v in gl.GGML_TYPES.items():
        if t in sizes:
            assert sizes[t] == v, t
    assert set(sizes) <= set(gl.GGML_TYPES)            # gguf が知る型はすべて表にある


def _writer_file(path, template="{{ x }}", tensors=None):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(1)
    if template is not None:
        w.add_chat_template(template)
    w.add_token_list(["a", "b", "c"])
    for n, a in (tensors or {"a.weight": np.ones(5, np.float32), "b.weight": np.ones(3, np.float16),
                             "c.weight": np.arange(64, dtype=np.float32).reshape(2, 32)}).items():
        w.add_tensor(n, a)
    q = gguf.quants.quantize(np.linspace(-1, 1, 64, dtype=np.float32).reshape(2, 32),
                             gguf.GGMLQuantizationType.Q8_0)
    w.add_tensor("q.weight", q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@needs_gguf
def test_layout_matches_gguf_reader(tmp_path):
    p = _writer_file(tmp_path / "w.gguf")
    r = gguf.GGUFReader(p)
    lay = gl.read_layout(p)
    assert lay["data_start"] == r.data_offset and lay["alignment"] == r.alignment
    got = {t[0]: (lay["data_start"] + t[2], t[3], t[1]) for t in lay["tensors"]}
    want = {t.name: (int(t.data_offset), int(t.n_bytes), t.tensor_type.name) for t in r.tensors}
    assert got == want
    assert lay["templates"]["tokenizer.chat_template"] == "{{ x }}"
    st = gl.inspect_structure(lay)
    # GGUFWriter は最後のテンソルのうしろを整列の単位まで 0 で詰め、余りを書かない
    assert st["trailing"]["present"] is False and st["expected_end"] == os.path.getsize(p)
    assert st["gaps"]["n_nonzero_regions"] == 0 and st["tensors"]["n_overlapping"] == 0


# --------------------------------------------------------------------------- io_gguf (gguf が要る)

@needs_gguf
def test_gguf_index_fields_and_describe(tmp_path):
    from kbi.core import io_gguf as ig
    p = _writer_file(tmp_path / "w.gguf")
    g = ig.GGUFIndex.open(p)
    assert g.arch == "llama" and "q.weight" in g and g.names() == sorted(g.names())
    assert g["c.weight"].shape == (2, 32) and g["q.weight"].qtype == "Q8_0"
    assert g.field("tokenizer.chat_template") == "{{ x }}" and g.field("no.such", 7) == 7
    d = g.describe()
    assert d["format"] == "gguf" and d["n_tensors"] == 4
    assert d["tensor_types"] == {"F16": 1, "F32": 2, "Q8_0": 1}
    np.testing.assert_array_equal(g.dequantize("c.weight"), np.arange(64, dtype=np.float32).reshape(2, 32))
