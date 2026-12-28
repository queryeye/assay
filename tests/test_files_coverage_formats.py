"""中身の形式の特定、OpenVINO IR / CoreML の認識、「読まなかった・読み切れなかったもの」の一覧 (coverage_gaps) の
単体テスト。

合成のファイルは無害なもの: 形式の先頭の数バイトと 0 の詰め物、小さな F32 のテンソル。どれも読み込み・実行・展開しない。
"""
import json

from _gguf_synth import simple
from kbi import cli, reporting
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


# --------------------------------------------------------------------------- 中身の形式の特定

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


# --------------------------------------------------------------------------- OpenVINO IR / CoreML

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
    """名前や置き場所が OpenVINO / CoreML でも、中身の先頭が pickle・実行ファイルならpickle・実行ファイルとしての検査に回す。"""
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


# --------------------------------------------------------------------------- 読まなかった・読み切れなかったもの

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


# --------------------------------------------------------------------------- 未知の拡張子の大きなファイル

UNK = "unknown_format_files_not_inspected"
MIB = 1 << 20


def _unk_rows(rep):
    its = (rep["results"]["coverage_gaps"]["reasons"].get("format_not_inspected") or {}).get("items", [])
    return {it["path"]: it for it in its if it["source"] == "unknown_extension"}


def _custom(d):
    """独自形式の重みだけのフォルダ (中身は 0 と短い目印)。"""
    d.mkdir()
    (d / "config.json").write_text("{}")
    (d / "w-1.zzz").write_bytes(b"ZZZ1" + b"\x00" * (2 * MIB))
    (d / "w-2.zzz").write_bytes(b"ZZZ1" + b"\x00" * (MIB - 4))       # ちょうど 1MiB
    (d / "small.zzz").write_bytes(b"ZZZ1" + b"\x00" * (MIB - 5))      # 1 バイト足りない
    (d / "weights").write_bytes(b"\x01" * (MIB + 1))                  # 拡張子なし
    return d


def test_unknown_extension_no_base_notice_and_rows(tmp_path):
    d = _custom(tmp_path / "d")
    rep = _run(None, d)
    assert set(_unk_rows(rep)) == {"w-1.zzz", "w-2.zzz", "weights"}
    fs = _of(rep, UNK)
    assert len(fs) == 1 and fs[0]["level"] == "notice" and fs[0]["path"] == "*"
    det = fs[0]["detail"]
    assert det["n_files"] == 3 and det["total_bytes"] == (2 * MIB + 4) + MIB + (MIB + 1)
    assert det["extensions"] == {".zzz": {"n": 2, "bytes": 3 * MIB + 4}, "(none)": {"n": 1, "bytes": MIB + 1}}
    assert [x["path"] for x in det["largest"]] == ["w-1.zzz", "weights", "w-2.zzz"]
    assert det["threshold_bytes"] == F.UNKNOWN_FORMAT_MIN_BYTES == MIB
    # 画面とまとめの行 (レポートに書いて読み直すと拡張子は名前の順。どちらでも大きい順に出す)
    for r in (rep, json.loads(json.dumps(rep, sort_keys=True))):
        assert reporting.notice_rows(r)[0][0]["detail"] == (
            'n_files=3, total=4.2 MB, extensions=(.zzz x2 3.1 MB; (none) x1 1.0 MB), '
            'largest=["w-1.zzz", "weights", "w-2.zzz"]')
    assert reporting.classify(rep)["exit_code"] == 3


def test_unknown_extension_with_base_is_listed_without_notice(tmp_path):
    b, d = _custom(tmp_path / "b"), _custom(tmp_path / "d")
    rep = _run(str(b), d)                                              # 原盤と同一でも行は載る
    assert set(_unk_rows(rep)) == {"w-1.zzz", "w-2.zzz", "weights"} and not _of(rep, UNK)
    assert reporting.classify(rep)["exit_code"] == 0
    (d / "new.zzz").write_bytes(b"\x02" * MIB)
    rep = _run(str(b), d)
    assert "new.zzz" in _unk_rows(rep) and not _of(rep, UNK)
    assert [f["level"] for f in _of(rep, "file_only_in_deriv", "new.zzz")] == ["warning"]


def test_files_reported_elsewhere_are_not_unknown(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    pad = b"\x00" * MIB
    (d / "m.onnx").write_bytes(ONNX_HEAD + pad)
    (d / "tool.zzz").write_bytes(ELF_HEAD + pad)
    (d / "arr.npy").write_bytes(b"\x93NUMPY\x01\x00" + pad)
    (d / "lib.so").write_bytes(ELF_HEAD + pad)
    simple(str(d / "m.gguf"))
    rep = _run(None, d)
    assert _unk_rows(rep) == {} and not _of(rep, UNK)
    assert _of(rep, "bundled_executable_or_archive", "tool.zzz")


# --------------------------------------------------------------------------- 取得が終わっていないことを示す名前

INC = "download_incomplete_suspected"


def _touch(d, *names, data=b"x"):
    for n in names:
        p = d / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)


def _inc(rep):
    fs = _of(rep, INC)
    assert len(fs) <= 1 and all(f["level"] == "notice" and f["path"] == "*" for f in fs)
    return fs[0]["detail"] if fs else None


def test_incomplete_download_next_to_weights_is_one_notice(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    simple(str(d / "a.gguf"))
    before = F.run_files(None, str(d), external=False)
    assert _inc(before) is None
    _touch(d, "b.gguf.part", "c.gguf.PART", "model.safetensors.aria2", "abc.tmp", "x.crdownload", "y.partial",
           "z.incomplete")
    rep = F.run_files(None, str(d), external=False)
    json_schema.validate_report(rep)
    assert _inc(rep) == {"n_files": 7, "suffixes": {".aria2": 1, ".crdownload": 1, ".incomplete": 1, ".part": 2,
                                                    ".partial": 1, ".tmp": 1},
                         "paths": ["abc.tmp", "b.gguf.part", "c.gguf.PART", "model.safetensors.aria2", "x.crdownload",
                                   "y.partial", "z.incomplete"]}
    assert INC in rep["results"]["finding_guide"]
    assert rep["results"]["counts"]["notice"] == before["results"]["counts"]["notice"] + 1
    assert reporting.classify(rep)["exit_code"] == reporting.classify(before)["exit_code"] == 3


def test_incomplete_download_without_any_finished_weight(tmp_path):
    """重みが 1 つも取得し終わっていなくても、末尾を除いた名前が重みなら出す。関係の無い場所の一時ファイルは出さない。"""
    d = tmp_path / "m"
    _touch(d, "model-00001-of-00002.safetensors.part", "sub/notes.tmp", "config.json.tmp")
    assert _inc(F.run_files(None, str(d), external=False))["paths"] == ["model-00001-of-00002.safetensors.part"]


def test_incomplete_download_next_to_custom_format(tmp_path):
    d = tmp_path / "m"
    _touch(d, "L01.xyzq.part", "L02.xyzq.part")
    _touch(d, "L00.xyzq", data=b"\x01" * (F.UNKNOWN_FORMAT_MIN_BYTES - 1))
    assert _inc(F.run_files(None, str(d), external=False)) is None          # 小さな未知のファイルは重みとみなさない
    _touch(d, "L00.xyzq", data=b"\x01" * F.UNKNOWN_FORMAT_MIN_BYTES)
    assert _inc(F.run_files(None, str(d), external=False))["n_files"] == 2


def test_split_names_are_not_incomplete_downloads(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    simple(str(d / "a.gguf"))
    _touch(d, "m.gguf.part1of3", "m.gguf.part-0001", "m.part-0001", "model-00001-of-00005.bin", "part", "x.part.json",
           "partial.md")
    assert _inc(F.run_files(None, str(d), external=False)) is None


def test_incomplete_download_in_cache_folder_and_on_the_base_side(tmp_path):
    b, d = tmp_path / "b", tmp_path / "d"
    for x in (b, d):
        _touch(x, "README.md")
    _touch(d, ".cache/huggingface/download/abc.incomplete", ".cache/huggingface/download/abc.lock",
           ".huggingface/q.incomplete", ".git/z.incomplete")
    _touch(b, "pytorch_model.bin.part")
    want = [".cache/huggingface/download/abc.incomplete", ".huggingface/q.incomplete"]
    assert _inc(F.run_files(None, str(d), external=False))["paths"] == want
    det = _inc(F.run_files(str(b), str(d), external=False))
    assert det == {"n_files": 3, "suffixes": {".incomplete": 2, ".part": 1},
                   "paths": want + ["base:pytorch_model.bin.part"]}


def test_incomplete_download_lists_at_most_ten_paths(tmp_path):
    d = tmp_path / "m"
    _touch(d, *(f"m{i:02d}.safetensors.part" for i in range(12)))
    det = _inc(F.run_files(None, str(d), external=False))
    assert det["n_files"] == 12 and det["paths"] == [f"m{i:02d}.safetensors.part" for i in range(10)]


def test_notice_contents_are_on_the_screen(tmp_path, capsys):
    d = tmp_path / "m"
    _touch(d, "a.safetensors.part")
    out = str(tmp_path / "r.json")
    for lang, label in (("ja", "取得が終わっていない可能性のあるファイル"), ("en", "files that suggest an unfinished download")):
        assert cli.main(["files", "--no-base", str(d), "--no-external", "-q", "-o", out, "--lang", lang]) == 3
        assert f'  notice {INC} ({label}): n_files=1, paths=["a.safetensors.part"]\n' in capsys.readouterr().out
