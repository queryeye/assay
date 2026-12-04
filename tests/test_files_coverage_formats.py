"""中身の形式の特定 (I)、OpenVINO IR / CoreML の認識 (J)、「読まなかった・読み切れなかったもの」の一覧 (L) の単体テスト
(2026-11-29)。

合成のファイルは無害なもの: 形式の先頭の数バイトと 0 の詰め物、小さな F32 のテンソル。どれも読み込み・実行・展開しない。
"""
import json

from _gguf_synth import simple
from kbi import reporting
from kbi.checks import code_scan as C, files as F
from kbi.core import gguf_layout as gl, json_schema

ONNX_HEAD = b"\x08\x07\x12\x07pytorch\x1a\x032.1" + b"\x00" * 64
HDF5_HEAD = b"\x89HDF\r\n\x1a\n" + b"\x00" * 64
TFLITE_HEAD = b"\x1c\x00\x00\x00TFL3" + b"\x00" * 64
SEVENZ_HEAD = b"7z\xbc\xaf\x27\x1c" + b"\x00" * 64
ELF_HEAD = b"\x7fELF\x02\x01\x01" + b"\x00" * 57
OV_XML = '<?xml version="1.0"?>\n<!-- ir -->\n<net name="m" version="11">\n<layers/>\n</net>\n'


def _run(base, d):
    rep = F.run_files(base, str(d), external=False, manifest_name=None)
    json_schema.validate_report(rep)
    return rep


def _of(rep, kind, path=None):
    return [f for f in rep["results"]["findings"] if f["kind"] == kind and (path is None or f["path"] == path)]


def _cov(rep, reason):
    return {it["path"] for it in (rep["results"]["coverage_gaps"]["reasons"].get(reason) or {}).get("items", [])}


# --------------------------------------------------------------------------- I. 中身の形式の特定

def test_identify_format_heads():
    assert gl.identify_format(HDF5_HEAD) == "hdf5"
    assert gl.identify_format(TFLITE_HEAD) == "tflite"
    assert gl.identify_format(ONNX_HEAD) == "onnx_possible"
    assert gl.identify_format(b"\x00" * 257 + b"ustar\x0000" + b"\x00" * 64) == "tar"
    assert gl.identify_format(b"\x93NUMPY\x01\x00") == "npy"
    assert gl.identify_format(SEVENZ_HEAD) == "7z"
    assert gl.identify_format(b"\x01\x02\x03\x04" * 20) == "unknown"


def test_pickle_extension_other_format(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "model.pt").write_bytes(ONNX_HEAD)
    (d / "keras.bin").write_bytes(HDF5_HEAD)
    (d / "lite.pth").write_bytes(TFLITE_HEAD)
    (d / "pack.bin").write_bytes(SEVENZ_HEAD)
    (d / "blob.bin").write_bytes(b"\x01\x02\x03\x04" * 64)
    rep = _run(None, d)
    got = {f["path"]: (f["level"], f["detail"]["detected_format"], f["detail"]["declared_extension"])
           for f in _of(rep, "pickle_extension_other_format")}
    assert got == {"model.pt": ("warning", "onnx_possible", ".pt"), "keras.bin": ("warning", "hdf5", ".bin"),
                   "lite.pth": ("warning", "tflite", ".pth"), "pack.bin": ("warning", "7z", ".bin")}
    u = _of(rep, "pickle_extension_unknown_format")
    assert [f["path"] for f in u] == ["blob.bin"] and u[0]["detail"]["detected_format"] == "unknown"
    cov = _cov(rep, "format_not_inspected")
    assert {"model.pt", "keras.bin", "lite.pth", "pack.bin", "blob.bin"} <= cov


def test_weight_extension_mismatch_detects_and_checks_real_format(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    simple(str(d / "model.safetensors"), trailing=b"MZ" + b"\x00" * 4094)     # 中身は GGUF (末尾に余り)
    rep = _run(None, d)
    m = _of(rep, "weight_extension_format_mismatch", "model.safetensors")
    assert m and m[0]["level"] == "danger"
    assert m[0]["detail"]["detected_format"] == "gguf" and m[0]["detail"]["declared_extension"] == ".safetensors"
    assert _of(rep, "gguf_trailing_executable_or_archive", "model.safetensors")   # GGUF の構造の検査も行った


# --------------------------------------------------------------------------- J. OpenVINO IR / CoreML

def test_openvino_and_coreml_are_known_formats(tmp_path):
    d = tmp_path / "d"
    (d / "ov").mkdir(parents=True)
    (d / "ov" / "openvino_model.xml").write_text(OV_XML)
    (d / "ov" / "openvino_model.bin").write_bytes(b"\x01\x02\x03\x04" * 64)
    w = d / "m.mlpackage" / "Data" / "com.apple.CoreML" / "weights"
    w.mkdir(parents=True)
    (w / "weight.bin").write_bytes(b"\x05\x06\x07\x08" * 64)
    rep = _run(None, d)
    kn = {f["path"]: (f["level"], f["detail"]["format"]) for f in _of(rep, "known_nonpickle_weight_format")}
    assert kn == {"ov/openvino_model.bin": ("notice", "openvino_ir"),
                  "m.mlpackage/Data/com.apple.CoreML/weights/weight.bin": ("notice", "coreml")}
    assert not _of(rep, "pickle_extension_unknown_format")
    assert {"ov/openvino_model.bin", "m.mlpackage/Data/com.apple.CoreML/weights/weight.bin"} <= \
        _cov(rep, "format_not_inspected")


def test_known_format_names_do_not_hide_other_contents(tmp_path):
    """名前や置き場所が OpenVINO / CoreML でも、中身の先頭が pickle・実行ファイルなら今までどおりの検査に回す。"""
    d = tmp_path / "d"
    w = d / "m.mlmodelc"
    w.mkdir(parents=True)
    (w / "weight.bin").write_bytes(ELF_HEAD + b"\x00" * 64)
    (d / "openvino_model.xml").write_text(OV_XML)
    (d / "openvino_model.bin").write_bytes(b"\x80\x04K\x01.")                 # 整数 1 の pickle (読み込まない)
    (d / "other.bin").write_bytes(b"\x01\x02\x03\x04" * 64)                  # 同名の .xml が無い
    (d / "fake.xml").write_text("<html>not an IR</html>")
    (d / "fake.bin").write_bytes(b"\x01\x02\x03\x04" * 64)
    rep = _run(None, d)
    assert not _of(rep, "known_nonpickle_weight_format")
    assert _of(rep, "pickle_extension_other_format", "m.mlmodelc/weight.bin")[0]["detail"]["detected_format"] == "elf"
    assert _of(rep, "pickle_file", "openvino_model.bin")
    assert {f["path"] for f in _of(rep, "pickle_extension_unknown_format")} == {"other.bin", "fake.bin"}


# --------------------------------------------------------------------------- L. 読まなかった・読み切れなかったもの

def test_coverage_gaps_collects_reasons_and_keeps_exit_code(tmp_path, monkeypatch):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
        (d / "model.onnx").write_bytes(ONNX_HEAD)
        (d / "big_module.py").write_text("x = 1\n" * 40)
    monkeypatch.setattr(C, "MAX_BYTES", 64)
    rep = _run(str(a), b)
    cg = rep["results"]["coverage_gaps"]
    assert "never reads tensor values" in cg["note"]
    assert _cov(rep, "format_not_inspected") == {"model.onnx"}
    item = cg["reasons"]["format_not_inspected"]["items"][0]
    assert item["source"] == "extension" and item["size"] == len(ONNX_HEAD)
    assert _cov(rep, "size_limit") == {"big_module.py"}
    assert cg["reasons"]["size_limit"]["n_omitted"] == 0
    # 一覧があっても終了コードは変えない (同じファイルなので所見の水準は notice 以下)
    assert reporting.classify(rep)["exit_code"] == 0
    # 原盤なし・まとめ
    rep2 = _run(None, b)
    assert "*" in _cov(rep2, "not_compared_with_base")
    m = reporting.merge_reports([("files.json", "0" * 64, rep), ("files_nobase.json", "1" * 64, rep2)])
    rows = m["results"]["coverage_gaps"]
    assert {(x["file"], x["reason"]) for x in rows} >= {("files.json", "format_not_inspected"),
                                                       ("files_nobase.json", "not_compared_with_base")}
    md = reporting.to_markdown(m)
    assert "## 読まなかった・読み切れなかったもの" in md and "中身を検査しない形式" in md


def test_coverage_gaps_truncates_long_lists(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    for i in range(F.COVERAGE_MAX_ITEMS + 7):
        (d / f"part{i:03d}.onnx").write_bytes(b"\x00")
    r = _run(None, d)["results"]["coverage_gaps"]["reasons"]["format_not_inspected"]
    assert r["n"] == F.COVERAGE_MAX_ITEMS + 7 and len(r["items"]) == F.COVERAGE_MAX_ITEMS and r["n_omitted"] == 7


def test_files_gguf_report_has_coverage(tmp_path):
    p = tmp_path / "x.gguf"
    simple(str(p))
    rep = F.run_files_gguf(None, str(p))
    json_schema.validate_report(rep)
    assert "*" in {it["path"] for it in rep["results"]["coverage_gaps"]["reasons"]["not_compared_with_base"]["items"]}
