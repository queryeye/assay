"""登録の並びを固定するテスト。

登録モジュール (``kbi._registry``) が足す並びは、まとめの検査の並び・未実施の一覧の並び・宣言の節の並び (検証の順) を
そのまま決める。まとめでは lens / lens.derived が behavior の前に、未実施の一覧と宣言の節では behavior の後に並ぶ。
登録の表の順を入れ替えたときに落ちるようにする。
"""
import random

import pytest

from kbi import reporting as R
from kbi.core import declare, json_schema
from test_report_merge import _fake, _files_fake, _write

KNOWN_CHECKS = ("shape.diff", "shape.spectral", "shape", "files", "files.gguf", "quantstatic", "quantstatic.header",
                "quantcross", "lens", "lens.derived", "behavior", "trigger", "actprobe", "mergecheck")
SECTION_SPECS = ("keyset", "changed", "per_tensor", "per_component", "cross_layer",
                 "quantstatic", "quantcross", "behavior", "lens", "trigger", "actprobe", "merge")
CHECK_GROUPS = (("files", ("files", "files.gguf")), ("shape", ("shape",)), ("quantstatic", ("quantstatic",)),
                ("quantcross", ("quantcross",)), ("behavior", ("behavior",)), ("lens", ("lens.derived",)),
                ("trigger", ("trigger",)), ("merge", ("mergecheck",)))


def test_known_checks_order():
    assert tuple(json_schema.KNOWN_CHECKS) == KNOWN_CHECKS


def test_register_check_before_puts_it_just_before(monkeypatch):
    """``register_check`` の ``before``: 登録済みの検査の直前に入る。省けば末尾。知らない名前・登録済みの名前は誤りで、
    並びは変わらない。"""
    monkeypatch.setattr(json_schema, "KNOWN_CHECKS", ("a", "b", "c"))
    monkeypatch.setitem(json_schema.REPORT_JSON_SCHEMA, "$defs", dict(json_schema.REPORT_JSON_SCHEMA["$defs"]))
    json_schema.register_check("x", {"type": "object", "required": []}, before="b")
    assert json_schema.KNOWN_CHECKS == ("a", "x", "b", "c")
    assert "x.results" in json_schema.REPORT_JSON_SCHEMA["$defs"]
    json_schema.register_check("y", before="a")
    json_schema.register_check("z")
    assert json_schema.KNOWN_CHECKS == ("y", "a", "x", "b", "c", "z")
    for name, before in (("w", "nosuch"), ("a", None), ("a", "b")):
        with pytest.raises(ValueError):
            json_schema.register_check(name, before=before)
    assert json_schema.KNOWN_CHECKS == ("y", "a", "x", "b", "c", "z")


def test_declaration_section_order():
    assert tuple(declare._SECTION_SPECS) == SECTION_SPECS


def test_check_groups_order():
    assert tuple((k, tuple(v)) for k, v in R.CHECK_GROUPS.items()) == CHECK_GROUPS


def test_merge_order_with_lens_and_behavior(tmp_path):
    """lens・lens.derived と behavior を混ぜたまとめで、検査の行は quantcross → lens → lens.derived → behavior →
    trigger の順 (入力の順によらない)。Markdown の表も同じ順。"""
    reps = [_fake("behavior", "pass"), _fake("lens", "not_judged"), _fake("lens.derived", "pass"),
            _fake("quantcross", "pass"), _fake("trigger", "pass"), _fake("mergecheck", "pass"),
            _fake("quantstatic", "pass"), _fake("shape", "pass"), _files_fake()]
    paths = [_write(tmp_path, f"{i}.json", r) for i, r in enumerate(reps)]
    want = ["shape", "files", "quantstatic", "quantcross", "lens", "lens.derived", "behavior", "trigger", "mergecheck"]
    outs = []
    for seed in range(3):
        order = list(paths)
        random.Random(seed).shuffle(order)
        m = R.merge_reports(R.load_reports(order))
        assert [e["check"] for e in m["results"]["checks"]] == want
        assert list(m["results"]["run"]) == [g for g, _ in CHECK_GROUPS]
        md = R.to_markdown(m)
        rows = [ln.split("|")[1].strip() for ln in md.splitlines() if ln.startswith("| `")]
        assert rows[:len(want)] == [f"`{c}`" if c != "lens" else "`lens (合否なし)`" for c in want]
        outs.append(md)
    assert outs[0] == outs[1] == outs[2]


def test_every_way_to_start_has_the_same_subcommands():
    """``python -m kbi.cli`` も ``python -m kbi`` と同じサブコマンドを持つ。"""
    import subprocess
    import sys
    for lang in ("ja", "en"):
        a, b = (subprocess.run([sys.executable, "-m", m, "--lang", lang, "--help"], capture_output=True, text=True, check=True).stdout
                for m in ("kbi", "kbi.cli"))
        assert a == b and "\n    quant" in a and "\n    merge" in a
    r = subprocess.run([sys.executable, "-m", "kbi.cli", "quant", "static"], capture_output=True, text=True)
    assert r.returncode == 2 and "full" in r.stderr
