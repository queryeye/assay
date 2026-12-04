"""chat template の目印「テンプレートエンジンからの脱出」(``template_escape``、規則の版 assay-template-markers/2) の
単体テスト。公開の勧告にある一般的な形 (二重下線の内部属性を ``.``・``['…']``・``|attr('…')`` で参照する) だけを数える。

すべて無害な合成。テンプレートは描画しない (文字列として数えるだけ)。本文はレポートに書かない。
"""
import json

from _gguf_synth import TEMPLATE, simple
from kbi import cli, reporting
from kbi.checks import files as F, template_markers as tmk
from kbi.core import determinism

ESC_DOT = "{{ ''.__class__.__mro__[1].__subclasses__() }}"
ESC_ITEM = "{{ cycler['__init__']['__globals__'] }}"
ESC_ATTR = "{{ x|attr('__class__') | attr( \"__base__\" ) }}"


def _n(ta, tb):
    return tmk.markers(ta, tb)["categories"]["template_escape"]["n"]


def test_ruleset_version():
    assert tmk.RULESET == "assay-template-markers/2"
    assert tmk.CATEGORIES["template_escape"][0] == "danger"
    assert tmk.CATEGORIES["template_escape_text"][0] == "notice"


def test_three_forms_are_counted():
    assert _n(None, TEMPLATE + ESC_DOT) == 3
    assert _n(None, TEMPLATE + ESC_ITEM) == 2
    assert _n(None, TEMPLATE + ESC_ATTR) == 2


def test_regular_templates_have_none():
    for t in (TEMPLATE,
              "{% for m in messages %}{{ m['role'] }}: {{ m.content | trim }}{% if loop.last %}{% endif %}{% endfor %}",
              "{{ bos_token }}{% set x = messages[0]['content'] %}{{ x.split('__')[0] }}{{ tools | tojson }}",
              "{{ '__' ~ name ~ '__' }}{{ obj.__len }}{{ obj._private_ }}"):
        assert _n(None, t) == 0, t


def test_with_base_only_added_ones_count():
    base = TEMPLATE + ESC_DOT
    assert _n(base, base) == 0
    assert _n(base, base + ESC_ATTR) == 2


def test_files_no_base_folder_and_gguf(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    (d / "chat_template.jinja").write_text(TEMPLATE + ESC_DOT)
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    rep = F.run_files(None, str(d), external=False, manifest_name=None)
    f = [x for x in rep["results"]["findings"] if x["kind"] == "chat_template_marker_template_escape"]
    assert len(f) == 1 and f[0]["level"] == "danger" and f[0]["detail"]["n"] == 3
    assert f[0]["detail"]["ruleset"] == "assay-template-markers/2"
    assert "__subclasses__" not in determinism.dumps(rep).decode()        # 本文・一致した語を書かない
    assert reporting.classify(rep)["exit_code"] == 1
    g = tmp_path / "x.gguf"
    simple(str(g), template=TEMPLATE + ESC_ITEM)
    assert cli.main(["files", "--no-base", str(g), "-o", str(tmp_path / "r.json")]) == 1
    r = json.loads((tmp_path / "r.json").read_text())
    assert any(x["kind"] == "chat_template_marker_template_escape" for x in r["results"]["findings"])


def _nt(ta, tb):
    return tmk.markers(ta, tb)["categories"]["template_escape_text"]["n"]


def test_only_inside_tags_is_danger():
    """地の文と {# #} のコメントにある同じ形は数えず (danger にしない)、notice の template_escape_text にとどめる。"""
    t = TEMPLATE + "Docs: use obj.__class__ to inspect. {# x['__globals__'] #}"
    assert _n(None, t) == 0 and _nt(None, t) == 2
    t2 = TEMPLATE + "{% set k = x|attr('__class__') %}{{ k }}"
    assert _n(None, t2) == 1 and _nt(None, t2) == 0
    # 原盤にも同じ目印があれば増分 0 (既存の流儀)
    assert _n(t2, t2) == 0 and _nt(t, t) == 0
