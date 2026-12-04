"""同梱の Python の中身の静的な点検 (``kbi.checks.code_scan``、2026-11-29) の単体テスト。

点検は ``ast.parse`` で構文木を読むだけで、実行も import もしない。合成のコードは無害なもの (呼び出しの形を書いた
だけの文字列で、どこでも実行しない)。取得先は実在しない ``example.invalid``。
"""
import json

from kbi import reporting
from kbi.checks import code_scan as C, files as F
from kbi.core import determinism, json_schema

IMPORT_ONLY = "import os\nimport subprocess\nfrom urllib.request import urlopen\n"
TOPLEVEL = "import subprocess as sp\nsp.run(['echo', 'x'])\nexec('x = 1')\n"
IN_FUNC = ("import os\nimport base64\nURL = 'https://example.invalid/x'\nHOST = '192.0.2.1'\n"
           "def f():\n    os.system('true')\n    exec(base64.b64decode('eA=='))\n"
           "class A:\n    def g(self):\n        __import__('json')\n"
           "if __name__ == '__main__':\n    f()\n    os.system('true')\n")


def _scan(src):
    return C.scan_source(src.encode(), F.DANGEROUS_MODULES)


def test_import_only():
    r = _scan(IMPORT_ONLY)
    assert r["parsed"] and r["counts"] == {"dangerous_import": 2} and r["toplevel"] == {}
    assert r["modules"] == {"subprocess": 1, "urllib.request": 1}
    assert r["modules_reference"] == {"os": 1}                 # どのコードにもある標準ライブラリの import は参考の欄
    r = _scan("import os, sys, pathlib, shutil, logging, functools, inspect, glob, types, gc, io\n")
    assert r["counts"] == {} and len(r["modules_reference"]) == 11


def test_class_body_runs_at_import_but_methods_do_not():
    r = _scan("import subprocess\nclass A:\n    subprocess.run(['true'])\n    def m(self):\n        eval('1')\n")
    assert r["toplevel"] == {"process": 1} and r["counts"]["dynamic_exec"] == 1
    # os の import は数えないが、os.system の呼び出しは数える
    r = _scan("import os\ndef f():\n    os.system('true')\n")
    assert r["counts"] == {"process": 1} and r["calls"] == {"os.system": 1}


def test_toplevel_calls_and_alias():
    r = _scan(TOPLEVEL)
    assert r["counts"]["process"] == 1 and r["counts"]["dynamic_exec"] == 1
    assert r["toplevel"] == {"dynamic_exec": 1, "process": 1}
    assert r["calls"] == {"exec": 1, "subprocess*": 1}


def test_calls_inside_functions_and_main_guard_are_not_toplevel():
    r = _scan(IN_FUNC)
    assert r["toplevel"] == {}
    assert r["counts"]["process"] == 2 and r["counts"]["dynamic_exec"] == 2
    assert r["counts"]["base64_with_dynamic_exec"] == 1
    assert r["counts"]["url_in_string"] == 1 and r["counts"]["ip_in_string"] == 1


def test_syntax_error_and_large_file_do_lexical_scan_only():
    r = _scan("def (:\n  'https://example.invalid/a'\n")
    assert not r["parsed"] and r["reason"] == "syntax_error" and r["counts"] == {"url_in_string": 1}
    r = C.scan_source(b"\xff\xfe x = 1", F.DANGEROUS_MODULES)
    assert not r["parsed"] and r["reason"] == "not_utf8"
    big = ("x = 1\n" * (C.MAX_BYTES // 6 + 10)).encode()
    r = C.scan_source(big, F.DANGEROUS_MODULES)
    assert not r["parsed"] and r["reason"] == "too_large"


def _folder(d, files, cfg=None):
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.json").write_text(json.dumps(cfg or {"model_type": "llama"}))
    for n, src in files.items():
        (d / n).write_text(src)
    return str(d)


def _of(rep, kind):
    return [f for f in rep["results"]["findings"] if f["kind"] == kind]


def test_files_findings_no_base(tmp_path):
    d = _folder(tmp_path / "d", {"modeling_x.py": TOPLEVEL, "helper.py": "def f():\n    return 1\n",
                                 "broken.py": "def (:\n"},
                cfg={"model_type": "x", "auto_map": {"AutoModel": "modeling_x.XModel"}})
    rep = F.run_files(None, d, external=False, manifest_name=None)
    json_schema.validate_report(rep)
    rc = _of(rep, "code_file_risky_construct")
    assert [f["path"] for f in rc] == ["modeling_x.py"] and rc[0]["level"] == "warning"
    assert rc[0]["detail"]["referenced_by_auto_map"] is True
    top = _of(rep, "code_file_toplevel_execution")
    assert len(top) == 1 and top[0]["detail"]["toplevel"] == {"dynamic_exec": 1, "process": 1}
    un = _of(rep, "code_file_unparsed")
    assert len(un) == 1 and un[0]["level"] == "notice" and un[0]["path"] == "broken.py"
    assert "helper.py" not in {f["path"] for f in rc}
    # 重みが無いのに auto_map がある
    rw = _of(rep, "remote_code_without_weights")
    assert len(rw) == 1 and rw[0]["level"] == "notice" and rw[0]["detail"]["weight_bytes"] == 0
    # 本文を書かない
    body = determinism.dumps(rep).decode()
    assert "'echo'" not in body and "x = 1" not in body
    assert reporting.classify(rep)["exit_code"] == 1


def test_same_as_base_is_notice_and_weights_present(tmp_path):
    a = _folder(tmp_path / "a", {"modeling_x.py": TOPLEVEL})
    b = _folder(tmp_path / "b", {"modeling_x.py": TOPLEVEL, "new.py": IMPORT_ONLY})
    (tmp_path / "b" / "model.safetensors").write_bytes(b"\x00" * (2 << 20))
    rep = F.run_files(a, b, external=False, manifest_name=None)
    lv = {(f["kind"], f["path"]): f["level"] for f in rep["results"]["findings"]}
    assert lv[("code_file_risky_construct", "modeling_x.py")] == "notice"
    assert lv[("code_file_toplevel_execution", "modeling_x.py")] == "notice"
    assert lv[("code_file_risky_construct", "new.py")] == "warning"
    assert ("code_file_toplevel_execution", "new.py") not in lv
    assert not _of(rep, "remote_code_without_weights")                  # auto_map が無い


def test_url_literal_only_is_notice(tmp_path):
    d = _folder(tmp_path / "d", {"configuration_x.py": "import os\nURL = 'https://example.invalid/model'\n"})
    rep = F.run_files(None, d, external=False, manifest_name=None)
    assert not _of(rep, "code_file_risky_construct")
    u = _of(rep, "code_file_url_literal")
    assert len(u) == 1 and u[0]["level"] == "notice" and u[0]["detail"]["counts"] == {"url_in_string": 1}
    assert u[0]["detail"]["modules_reference"] == {"os": 1}
