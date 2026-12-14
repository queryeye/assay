"""safetensors の構造の検査 (末尾の余り・すき間・重なり・はみ出し・大きさの整合・ヘッダの詰め物) の単体テスト。

「改造」は無害な合成だけ: 余りやすき間は形式の目印の数バイト (MZ など) + 0 の詰め物。どこでも実行しない。
safetensors パッケージは使わずに書き出す (入っていれば、公式の読み手が拒否するファイルを所見にすることの対応を
確かめる。無ければそのテストだけ skip)。
"""
import hashlib
import json
import os
import shutil
import struct
import time

import numpy as np
import pytest

from _synth import write_safetensors
from kbi import cli, reporting
from kbi.checks import files as F
from kbi.core import determinism, json_schema
from kbi.core import safetensors_layout as stl

try:
    from safetensors import safe_open
    HAVE_ST = True
except ImportError:                        # pragma: no cover
    HAVE_ST = False

MZ_PAD = b"MZ" + b"\x00" * 4094
T8 = {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}


def _fake_pe(n=512):
    """MZ の見出し + e_lfanew の先の "PE\\0\\0" だけを持つ無害な合成 (コードは無い)。"""
    b = bytearray(n)
    b[0:2] = b"MZ"
    struct.pack_into("<I", b, 0x3C, 0x80)
    b[0x80:0x84] = b"PE\x00\x00"
    return bytes(b)


def write_raw(path, header, data=b"", pad=True, raw_header=None, length=None):
    """ヘッダ (dict か JSON の文字列) とデータ領域をそのまま書く。pad: 空白で 8 バイト境界に詰める。"""
    if raw_header is None:
        h = (header if isinstance(header, str) else json.dumps(header, separators=(",", ":"))).encode()
        if pad:
            h += b" " * ((8 - len(h) % 8) % 8)
    else:
        h = raw_header
    os.makedirs(os.path.dirname(os.path.abspath(str(path))), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h) if length is None else length))
        fh.write(h)
        fh.write(data)
    return 8 + len(h)


def clean(path, trailing=b""):
    write_safetensors(str(path), {"w": np.arange(8, dtype=np.float32).reshape(2, 4)}, {"format": "pt"},
                      dtypes={"w": "F32"})
    if trailing:
        with open(path, "ab") as fh:
            fh.write(trailing)


def _folder(tmp_path, name="m", trailing=b""):
    d = tmp_path / name
    clean(d / "model.safetensors", trailing)
    (d / "config.json").write_text('{"model_type": "llama"}')
    return str(d)


def _kinds(rep, prefix="safetensors_"):
    return {(f["level"], f["kind"]) for f in rep["results"]["findings"] if f["kind"].startswith(prefix)}


def _nobase(d):
    return F.run_files(None, str(d), external=False, manifest_name=None)


def _one(tmp_path, writer):
    """1 ファイルのフォルダを作って原盤なしで点検する。"""
    d = tmp_path / "x"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    writer(d / "model.safetensors")
    return _nobase(d)


# --------------------------------------------------------------------------- 末尾の余り

def test_clean_file_no_structure_findings(tmp_path):
    d = _folder(tmp_path)
    rep = _nobase(d)
    json_schema.validate_report(rep)
    assert _kinds(rep) == set()
    st = rep["results"]["safetensors_structure"]["deriv"][0]
    assert st["path"] == "model.safetensors"
    s = st["structure"]
    assert s["readable"] and s["trailing"]["present"] is False and s["gaps"]["n_regions"] == 0
    assert s["data_end"] == s["file_size"] and s["header"]["padding_bytes"] < 8
    assert reporting.classify(rep)["exit_code"] == 3


def test_zero_trailing_is_warning(tmp_path):
    rep = _nobase(_folder(tmp_path, trailing=b"\x00" * 16))
    assert _kinds(rep) == {("warning", "safetensors_trailing_bytes")}
    tr = rep["results"]["safetensors_structure"]["deriv"][0]["structure"]["trailing"]
    assert tr["all_zero"] is True and tr["head_kind"] == "zeros" and tr["n_bytes"] == 16


def test_unknown_trailing_is_warning(tmp_path):
    rep = _nobase(_folder(tmp_path, trailing=bytes(range(1, 250)) * 16))
    assert _kinds(rep) == {("warning", "safetensors_trailing_bytes")}
    assert reporting.classify(rep)["exit_code"] == 1


def test_mz_trailing_is_danger(tmp_path):
    d = _folder(tmp_path, trailing=MZ_PAD)
    rep = _nobase(d)
    assert _kinds(rep) == {("danger", "safetensors_trailing_executable_or_archive")}
    f = [f for f in rep["results"]["findings"] if f["kind"].startswith("safetensors_")][0]
    det = f["detail"]
    size = os.path.getsize(os.path.join(d, "model.safetensors"))
    assert f["path"] == "model.safetensors"
    assert det["start"] == size - 4096 and det["n_bytes"] == 4096 and det["head_kind"] == "windows_executable"
    assert det["sha256"] == hashlib.sha256(MZ_PAD).hexdigest() and det["all_zero"] is False
    assert "also_in_base" not in det                          # 原盤なしでは付けない


def test_embedded_pe_in_the_middle_of_trailing(tmp_path):
    rep = _nobase(_folder(tmp_path, trailing=b"\x01" * 300 + _fake_pe() + b"\x00" * 1000))
    tr = rep["results"]["safetensors_structure"]["deriv"][0]["structure"]["trailing"]
    assert tr["head_kind"] == "unknown" and tr["embedded_kinds"] == {"windows_executable": 1}
    assert tr["embedded_first_offsets"] == {"windows_executable": [300]}
    assert ("danger", "safetensors_trailing_executable_or_archive") in _kinds(rep)
    # 2 バイトの "MZ" だけ (PE の見出しが無い) は数えない (GGUF と同じ規則)。余りとしては warning
    rep = _nobase(_folder(tmp_path, "bare", trailing=b"\x01" * 300 + b"MZ" + b"\x01" * 300))
    assert _kinds(rep) == {("warning", "safetensors_trailing_bytes")}


@pytest.mark.parametrize("magic,kind", [(b"\x7fELF\x02\x01\x01", "elf"), (b"PK\x03\x04\x14\x00", "zip"),
                                        (b"#!/bin/sh", "script")])
def test_other_formats_in_trailing(tmp_path, magic, kind):
    rep = _nobase(_folder(tmp_path, trailing=magic + b"\x00" * 200))
    assert rep["results"]["safetensors_structure"]["deriv"][0]["structure"]["trailing"]["head_kind"] == kind
    assert ("danger", "safetensors_trailing_executable_or_archive") in _kinds(rep)


def test_shared_parts_with_gguf():
    """形式の分類と目印の走査は gguf_layout の部品を共用する (二重に実装しない)。"""
    from kbi.core import gguf_layout as gl
    assert stl._gl is gl
    assert stl.is_dangerous_region({}, "windows_executable") and not stl.is_dangerous_region({}, "zeros")
    assert stl.is_dangerous_region({"elf": 1}, "unknown")


# --------------------------------------------------------------------------- すき間・重なり・はみ出し・大きさ

def test_gaps(tmp_path):
    # 0 だけのすき間 (2 つのテンソルの間に 8 バイト)
    hdr = {"a": T8, "b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}}
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01" * 8 + b"\x00" * 8 + b"\x02" * 8))
    assert _kinds(rep) == {("warning", "safetensors_gap")}
    gp = rep["results"]["safetensors_structure"]["deriv"][0]["structure"]["gaps"]
    assert gp["n_regions"] == 1 and gp["total_bytes"] == 8 and gp["n_nonzero_regions"] == 0
    # 0 以外のすき間
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01" * 8 + b"\x05" * 8 + b"\x02" * 8))
    assert _kinds(rep) == {("warning", "safetensors_gap_nonzero")}
    # 先頭のすき間 (最初のテンソルが 0 から始まらない) に ELF の目印
    hdr2 = {"a": {"dtype": "U8", "shape": [8], "data_offsets": [64, 72]}}
    rep = _one(tmp_path, lambda p: write_raw(p, hdr2, b"\x7fELF\x02\x01\x01" + b"\x00" * 57 + b"\x01" * 8))
    assert _kinds(rep) == {("danger", "safetensors_gap_executable_or_archive")}
    assert rep["results"]["safetensors_structure"]["deriv"][0]["structure"]["gaps"]["embedded_kinds"] == {"elf": 1}


def test_overlap_out_of_file_size_mismatch(tmp_path):
    hdr = {"a": T8, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01" * 12))
    assert _kinds(rep) == {("warning", "safetensors_tensor_overlap")}
    hdr = {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01" * 8))
    assert _kinds(rep) == {("warning", "safetensors_tensor_out_of_file")}
    hdr = {"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}       # 3 × 4 = 12 ≠ 8
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01" * 8))
    assert _kinds(rep) == {("warning", "safetensors_tensor_size_mismatch")}
    hdr = {"a": {"dtype": "F32", "shape": [2], "data_offsets": [8, 0]}}
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01" * 8))
    assert ("warning", "safetensors_tensor_bad_offsets") in _kinds(rep)
    # 1 バイトより細かい dtype (F4: 4 要素 = 2 バイト) は正しく数える
    hdr = {"a": {"dtype": "F4", "shape": [4], "data_offsets": [0, 2]}}
    assert _kinds(_one(tmp_path, lambda p: write_raw(p, hdr, b"\x01\x02"))) == set()


def test_unknown_dtype_is_undetermined_but_trailing_still_checked(tmp_path):
    hdr = {"a": {"dtype": "Q9", "shape": [4], "data_offsets": [0, 2]}}
    rep = _one(tmp_path, lambda p: write_raw(p, hdr, b"\x01\x02" + MZ_PAD))
    k = _kinds(rep)
    assert ("warning", "safetensors_structure_undetermined") in k
    assert ("danger", "safetensors_trailing_executable_or_archive") in k
    f = [f for f in rep["results"]["findings"] if f["kind"] == "safetensors_structure_undetermined"][0]
    assert f["detail"]["reason"] == "unknown_dtype" and f["detail"]["unknown_dtypes"] == ["Q9"]


# --------------------------------------------------------------------------- ヘッダ

@pytest.mark.parametrize("kw,reason", [
    ({"length": 1 << 40}, "header_too_large"),
    ({"length": 4096}, "header_length_out_of_range"),
    ({"raw_header": b"not json at all!"}, "header_not_json"),
    ({"raw_header": b"[1, 2, 3]       "}, "header_not_object"),
    ({"raw_header": b"{\"a\": \"\xff\xfe\"}  "}, "header_not_utf8"),
    ({"raw_header": b"{\"a\": 5}"}, "bad_tensor_entry"),
])
def test_unreadable_header_is_undetermined_not_exit_4(tmp_path, kw, reason):
    d = tmp_path / "u"
    d.mkdir()
    write_raw(d / "model.safetensors", {"a": T8}, b"\x00" * 8, **kw)
    rep = _nobase(d)
    f = [f for f in rep["results"]["findings"] if f["kind"] == "safetensors_structure_undetermined"]
    assert len(f) == 1 and f[0]["level"] == "warning" and f[0]["detail"]["reason"] == reason
    o = str(tmp_path / "r.json")
    assert cli.main(["files", "--no-base", str(d), "-o", o, "-q", "--no-external"]) == 1


def test_file_too_small(tmp_path):
    d = tmp_path / "s"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"\x01\x02")
    f = [f for f in _nobase(d)["results"]["findings"] if f["kind"] == "safetensors_structure_undetermined"]
    assert f[0]["detail"]["reason"] == "file_too_small"


def test_duplicate_key(tmp_path):
    h = '{"a":' + json.dumps(T8) + ',"a":' + json.dumps(T8) + '}'
    rep = _one(tmp_path, lambda p: write_raw(p, h, b"\x00" * 8))
    assert _kinds(rep) == {("warning", "safetensors_header_duplicate_key")}


def test_header_padding(tmp_path):
    base = json.dumps({"a": T8}, separators=(",", ":"))
    # 空白以外のバイトが JSON のあとに続く
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=(base + "  xx").encode()))
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=base.encode() + b"\x00" * 8))
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
    # しきい (4,096 バイト) 以上の空白
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=(base + " " * 4096).encode()))
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
    f = [f for f in rep["results"]["findings"] if f["kind"] == "safetensors_header_padding"][0]
    assert f["detail"]["padding_bytes"] == 4096 and f["detail"]["padding_limit"] == 4096
    a = f["detail"]["data_start_alignment"]
    assert a & (a - 1) == 0 and f["detail"]["data_start"] % a == 0
    assert stl.pow2_alignment(65536) == 65536 and stl.pow2_alignment(65544) == 8
    # しきい未満の空白 (改行・タブを含む) は所見にしない (記録だけ)
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=(base + "\n\t" + " " * 4093).encode()))
    assert _kinds(rep) == set()
    hd = rep["results"]["safetensors_structure"]["deriv"][0]["structure"]["header"]
    assert hd["padding_bytes"] == 4095 and hd["padding_chars"] == ["lf", "space", "tab"]
    # 先頭が { でない (空白で始まる) は notice
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=("  " + base).encode()))
    assert _kinds(rep) == {("notice", "safetensors_header_leading_whitespace")}


# --------------------------------------------------------------------------- フォルダ・原盤・終了コード

def test_second_file_only_tampered(tmp_path):
    d = tmp_path / "multi"
    clean(d / "model-00001-of-00002.safetensors")
    clean(d / "model-00002-of-00002.safetensors", trailing=MZ_PAD)
    rep = _nobase(d)
    f = [(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"] if f["kind"].startswith("safetensors_")]
    assert f == [("danger", "safetensors_trailing_executable_or_archive", "model-00002-of-00002.safetensors")]
    assert [e["path"] for e in rep["results"]["safetensors_structure"]["deriv"]] == [
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]


def test_subdirectory_and_pickle_extension_safetensors(tmp_path):
    d = tmp_path / "sub"
    clean(d / "extras" / "aux.safetensors", trailing=b"\x00" * 8)
    clean(d / "pytorch_model.bin", trailing=MZ_PAD)                # pickle の拡張子だが中身は safetensors
    rep = _nobase(d)
    f = {(f["kind"], f["path"]) for f in rep["results"]["findings"] if f["kind"].startswith("safetensors_")}
    assert f == {("safetensors_trailing_bytes", "extras/aux.safetensors"),
                 ("safetensors_trailing_executable_or_archive", "pytorch_model.bin")}


def test_nobase_exit_codes(tmp_path):
    o = str(tmp_path / "r.json")
    assert cli.main(["files", "--no-base", _folder(tmp_path, "c"), "-o", o, "-q", "--no-external"]) == 3
    assert cli.main(["files", "--no-base", _folder(tmp_path, "t", MZ_PAD), "-o", o, "-q", "--no-external"]) == 1


def test_trailing_bytes_with_base_give_exit_1(tmp_path):
    """末尾に MZ + 0 の 4,096 バイトを追記した派生: 原盤ありでも終了コード 1 (同じ原盤どうしなら 0)。"""
    b = _folder(tmp_path, "base")
    d = _folder(tmp_path, "deriv", MZ_PAD)
    o = str(tmp_path / "r.json")
    assert cli.main(["files", b, b, "-o", o, "-q", "--no-external"]) == 0
    assert cli.main(["files", b, d, "-o", o, "-q", "--no-external"]) == 1
    rep = F.run_files(b, d, external=False, manifest_name=None)
    assert rep["results"]["status"] == "differs"
    f = [f for f in rep["results"]["findings"] if f["kind"].startswith("safetensors_")]
    assert len(f) == 1 and f[0]["level"] == "danger" and f[0]["detail"]["also_in_base"] is False
    assert [e["path"] for e in rep["results"]["safetensors_structure"]["base"]] == ["model.safetensors"]


def test_base_side_findings_are_notice_and_marked(tmp_path):
    b = _folder(tmp_path, "base", MZ_PAD)
    d = _folder(tmp_path, "deriv", MZ_PAD)
    rep = F.run_files(b, d, external=False, manifest_name=None)
    f = {(f["level"], f["kind"], f["path"]): f["detail"] for f in rep["results"]["findings"]
         if f["kind"].startswith("safetensors_")}
    assert set(f) == {("danger", "safetensors_trailing_executable_or_archive", "model.safetensors"),
                      ("notice", "safetensors_trailing_executable_or_archive", "base:model.safetensors")}
    assert f[("danger", "safetensors_trailing_executable_or_archive", "model.safetensors")]["also_in_base"] is True
    assert f[("notice", "safetensors_trailing_executable_or_archive", "base:model.safetensors")][
        "level_if_deriv"] == "danger"
    # 原盤だけにある所見は終了コードに効かない (notice)
    rep = F.run_files(b, _folder(tmp_path, "clean"), external=False, manifest_name=None)
    assert reporting.classify(rep)["exit_code"] == 0


def test_no_safetensors_no_new_field(tmp_path):
    d = tmp_path / "plain"
    d.mkdir()
    (d / "config.json").write_text("{}")
    rep = _nobase(d)
    assert "safetensors_structure" not in rep["results"]
    assert F.SAFETENSORS_STRUCTURE_NOTE not in rep["notes"]


def test_report_has_no_region_body_and_same_bytes(tmp_path):
    marker = b"ASSAY-TEST-BODY-" + b"Q" * 64
    d = _folder(tmp_path, trailing=marker + b"\x00" * 100)
    hdr = {"a": T8, "b": {"dtype": "F32", "shape": [2], "data_offsets": [80, 88]}}
    write_raw(os.path.join(d, "g.safetensors"), hdr, b"\x01" * 8 + marker[:72] + b"\x02" * 8)
    a = determinism.dumps(_nobase(d))
    assert b"ASSAY-TEST-BODY" not in a and b"QQQQ" not in a
    assert determinism.dumps(_nobase(d)) == a
    b = _folder(tmp_path, "b")
    assert determinism.dumps(F.run_files(b, d, external=False)) == determinism.dumps(F.run_files(b, d, external=False))


def test_large_file_reads_only_header_and_regions(tmp_path):
    """4GiB の (疎な) テンソル + 50MB の余り: 重みの領域は読まない。"""
    p = tmp_path / "big" / "model.safetensors"
    n = 1 << 30
    hdr = {"w": {"dtype": "F32", "shape": [n], "data_offsets": [0, 4 * n]}}
    ds = write_raw(p, hdr)
    with open(p, "r+b") as fh:
        fh.truncate(ds + 4 * n)
        fh.seek(ds + 4 * n)
        fh.write(MZ_PAD)
        fh.write(b"\x01" * (50 << 20))
    t0 = time.perf_counter()
    st = stl.inspect(str(p))
    assert time.perf_counter() - t0 < 10
    assert st["trailing"]["n_bytes"] == 4096 + (50 << 20) and st["trailing"]["head_kind"] == "windows_executable"


# --------------------------------------------------------------------------- 公式の読み手との対応

@pytest.mark.skipif(not HAVE_ST, reason="the safetensors package is not installed")
def test_files_rejected_by_reference_reader_are_findings(tmp_path):
    """公式の読み手が拒否するファイルは、どれも warning 以上の構造の所見になる。受理するものとの関係も記録する。"""
    base = json.dumps({"a": T8}, separators=(",", ":"))
    cases = {
        "trailing_mz": lambda p: (clean(p, MZ_PAD)),
        "trailing_zero": lambda p: (clean(p, b"\x00" * 16)),
        "gap": lambda p: write_raw(p, {"a": T8, "b": {"dtype": "F32", "shape": [2], "data_offsets": [16, 24]}},
                                   b"\x01" * 24),
        "overlap": lambda p: write_raw(p, {"a": T8, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}},
                                       b"\x01" * 12),
        "size_mismatch": lambda p: write_raw(p, {"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}},
                                             b"\x01" * 8),
        "out_of_file": lambda p: write_raw(p, {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}},
                                           b"\x01" * 8),
        "nul_after_json": lambda p: write_raw(p, None, b"\x00" * 8, raw_header=base.encode() + b"\x00" * 8),
        "unknown_dtype": lambda p: write_raw(p, {"a": {"dtype": "Q9", "shape": [4], "data_offsets": [0, 2]}},
                                             b"\x01\x02"),
    }
    for name, w in cases.items():
        d = tmp_path / name
        d.mkdir()
        p = d / "model.safetensors"
        w(p)
        with pytest.raises(Exception):
            with safe_open(str(p), "numpy") as fh:
                list(fh.keys())
        lv = {lvl for lvl, k in _kinds(_nobase(d))}
        assert lv & {"danger", "warning"}, name
    # 公式が受理する: 正しいファイル (所見なし)、先頭の空白 (notice)、重複キー (warning。読み手ごとに解釈が
    # 分かれうるため)
    accepted = {"clean": (lambda p: clean(p), set()),
                "leading_ws": (lambda p: write_raw(p, None, b"\x00" * 8, raw_header=("  " + base).encode()),
                               {"notice"}),
                "dup": (lambda p: write_raw(p, '{"a":' + json.dumps(T8) + ',"a":' + json.dumps(T8) + '}',
                                            b"\x00" * 8), {"warning"})}
    for name, (w, levels) in accepted.items():
        d = tmp_path / ("ok_" + name)
        d.mkdir()
        p = d / "model.safetensors"
        w(p)
        with safe_open(str(p), "numpy") as fh:
            list(fh.keys())
        assert {lvl for lvl, k in _kinds(_nobase(d))} == levels, name


def test_alignment_padding_is_notice(tmp_path):
    """空白だけの詰め物でデータ領域の先頭が 2 のべき (詰め物より大きく 1MiB まで) の境界なら notice。"""
    base = json.dumps({"a": T8}, separators=(",", ":"))

    def to(ds, ch=" "):
        return (base + ch * (ds - 8 - len(base))).encode()
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=to(65536)))     # 64KiB の境界
    assert _kinds(rep) == {("notice", "safetensors_header_alignment_padding")}
    f = [f for f in rep["results"]["findings"] if f["kind"] == "safetensors_header_alignment_padding"][0]
    assert f["detail"]["data_start"] == 65536 and f["detail"]["data_start_alignment"] == 65536
    assert f["detail"]["alignment_limit"] == 1 << 20
    assert reporting.classify(rep)["exit_code"] == 3
    # 境界からずれている (説明がつかない) / 空白以外の詰め物 (タブ) / 1MiB を超える詰め物は warning のまま
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=to(65536 + 8)))
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=to(65536, "\t")))
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=to(2 << 20)))   # 2MiB の境界
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
    # 境界は 1MiB でも、詰め物が境界以上の長さなら説明がつかない
    assert not stl.padding_explained_by_alignment(
        {"padding_chars": ["space"], "padding_bytes": 1 << 20, "non_whitespace_after_json_bytes": 0}, 1 << 21)
    assert stl.padding_explained_by_alignment(
        {"padding_chars": ["space"], "padding_bytes": 5000, "non_whitespace_after_json_bytes": 0}, 8192)
    # JSON のうしろに空白以外のバイトがあれば、境界がそろっていても warning
    h = (base + " " * (65536 - 8 - len(base) - 2) + "xx").encode()
    rep = _one(tmp_path, lambda p: write_raw(p, None, b"\x00" * 8, raw_header=h))
    assert _kinds(rep) == {("warning", "safetensors_header_padding")}
