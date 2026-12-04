"""picklescan の誤判定の扱い (0 バイトのファイル、テキストを protocol 0 の命令として読んだ suspicious) の単体テスト。

pickle の形のバイト列は手で組み立てて書くだけで、どこでも読み込まない (pickle.load を呼ばない)。import できる
大域名の例は無害な ``datetime.date`` を GLOBAL で積んで STOP するだけ (呼び出しの命令を含まない)。危険な大域名の
例は test_files.py の EVIL_GLOBAL (書き出して走査するだけ) を使う。picklescan が無ければ skip する。
"""
import pytest

from kbi import reporting
from kbi.checks import files as F
from test_files import EVIL_GLOBAL

pytest.importorskip("picklescan")

CHECKSUM_TEXT = b"cf59f3ab  chat_template.jinja\nf010e321  config.json\n"   # 先頭が 16 進のハッシュの c


def _run(d):
    return F.run_files(None, str(d), manifest_name=None)


def _f(rep, path):
    return {(f["level"], f["kind"]) for f in rep["results"]["findings"] if f["path"] == path}


def test_empty_files_are_skipped_not_errors(tmp_path):
    (tmp_path / "md5sum.txt").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    (tmp_path / "other.txt").write_bytes(b"plain text\n")
    rep = _run(tmp_path)
    assert not [f for f in rep["results"]["findings"] if f["kind"].startswith("pickle_scanner_error")]
    ps = rep["results"]["external_scanners"]["picklescan"]
    assert ps["status"] == "ran"
    assert ps["skipped_empty"] == {"n_files": 2, "paths": ["md5sum.txt", "notes.txt"]}
    assert [e["path"] for e in ps["results"]] == ["other.txt"]
    assert reporting.classify(rep)["exit_code"] == 3


def test_no_empty_files_no_new_field(tmp_path):
    (tmp_path / "other.txt").write_bytes(b"plain text\n")
    assert "skipped_empty" not in _run(tmp_path)["results"]["external_scanners"]["picklescan"]


def test_text_read_as_opcodes_is_notice(tmp_path):
    (tmp_path / "crc32.txt").write_bytes(CHECKSUM_TEXT)
    rep = _run(tmp_path)
    assert _f(rep, "crc32.txt") == {("notice", "pickle_suspicious_picklescan_unimportable")}
    f = [f for f in rep["results"]["findings"] if f["path"] == "crc32.txt"][0]
    assert f["detail"]["original_kind"] == "pickle_suspicious_picklescan"
    assert f["detail"]["original_level"] == "warning"
    assert reporting.classify(rep)["exit_code"] == 3


def test_importable_global_in_txt_stays_warning(tmp_path):
    """kbi 自身の判定に当たらない形 (NONE, POP のあとの GLOBAL) で、import できる大域名を指すもの: 下げない。"""
    (tmp_path / "a.txt").write_bytes(b"N0cdatetime\ndate\n.")
    rep = _run(tmp_path)
    assert ("warning", "pickle_suspicious_picklescan") in _f(rep, "a.txt")
    assert reporting.classify(rep)["exit_code"] == 1


def test_kbi_detected_pickle_stays_warning_even_if_unimportable(tmp_path):
    """kbi 自身が pickle と判定したファイル (先頭が protocol 2 の印) は、大域名が import できない形でも下げない。"""
    (tmp_path / "b.txt").write_bytes(b"\x80\x02ca b\nc\n.")
    (tmp_path / "c.txt").write_bytes(b"cdatetime\ndate\n.")              # protocol 0 の GLOBAL で始まる
    rep = _run(tmp_path)
    for p in ("b.txt", "c.txt"):
        k = _f(rep, p)
        assert not any(kind == "pickle_suspicious_picklescan_unimportable" for _, kind in k), p
        assert any(lvl in ("danger", "warning") for lvl, _ in k), p


def test_pickle_extension_is_never_downgraded(tmp_path):
    (tmp_path / "x.pkl").write_bytes(b"N0ca b\nc\n.")
    (tmp_path / "y.data").write_bytes(CHECKSUM_TEXT)
    rep = _run(tmp_path)
    for p in ("x.pkl", "y.data"):
        assert not any(kind == "pickle_suspicious_picklescan_unimportable" for _, kind in _f(rep, p)), p
    assert ("warning", "pickle_suspicious_picklescan") in _f(rep, "y.data")


def test_dangerous_pickle_in_txt_stays_danger(tmp_path):
    (tmp_path / "evil.txt").write_bytes(EVIL_GLOBAL)
    k = _f(_run(tmp_path), "evil.txt")
    assert ("danger", "pickle_dangerous_global") in k
    assert ("danger", "pickle_dangerous_picklescan") in k


def test_importable_global_helper():
    assert F._importable_global("datetime", "date") and F._importable_global("a.b", "C.d")
    for m, n in (("f59f3ab", " chat_template.jinja"), ("cense", ""), ("a b", "c"), ("", "x"), ("1x", "y")):
        assert not F._importable_global(m, n)
