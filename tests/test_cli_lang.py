"""出力の言語 (``--lang ja|en``) の単体テスト。

- 既定 (指定なし) と ``--lang ja`` は同じ画面・同じバイトのレポート。既定のまとめには言語のキーを足さない。
- ``--lang en`` の画面とまとめ (Markdown・JSON の人が読む文) に日本語の文字が残らない。
- 区分・終了コード・形式名は言語で変わらない。同じ入力・同じ言語なら同じバイト (入力の並び順にもよらない)。
- 不正な値は使い方の誤り (終了コード 2)。最上位にもサブコマンドの後ろにも書ける。

合成の入力は無害なもの (小さな JSON・テンプレートの文字列・合成の safetensors)。モデルは実行しない。
"""
import json
import os
import re

import pytest

from _synth import make_pair
from kbi import cli, reporting

CJK = re.compile(r"[぀-ヿ㐀-鿿！-～]")
CORE_SUBS = {"files", "shape", "report"}
# このパッケージが登録する検査のサブコマンド
BUNDLED_SUBS = CORE_SUBS | {"quant", "behavior"}
AVAIL = set(cli.available_subcommands())
TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"


def _cjk_lines(text: str) -> list:
    return [ln for ln in text.splitlines() if CJK.search(ln)]


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    t = tmp_path_factory.mktemp("lang")
    b, d, changed, _ = make_pair(t)
    dirs = []
    for side, tmpl in (("fa", TEMPLATE), ("fb", TEMPLATE.replace("<|", "<!", 1))):
        p = t / side
        p.mkdir()
        (p / "tokenizer_config.json").write_text(json.dumps({"chat_template": tmpl, "bos_token": "<s>"}))
        (p / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "hidden_size": 8}))
        dirs.append(str(p))
    (t / "fb" / "run.sh").write_text("echo hi\n")
    layers = sorted({int(n.split(".")[2]) for n in changed})
    decl = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "sha256:" + "0" * 64,
            "changed": {"modules": ["self_attn.o_proj", "mlp.down_proj"], "layers": [layers[0], layers[-1]],
                        "count": len(changed)}, "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.9}}
    (t / "decl.json").write_text(json.dumps(decl))
    return {"t": t, "base": b, "deriv": d, "fa": dirs[0], "fb": dirs[1], "decl": str(t / "decl.json")}


def _run(capsys, args):
    rc = cli.main(args)
    c = capsys.readouterr()
    return rc, c.out, c.err


def _scenarios(w, tag):
    (w["t"] / tag).mkdir(exist_ok=True)       # 言語ごとに別のフォルダ (ファイル名は同じにする)
    o = lambda n: str(w["t"] / tag / n)  # noqa: E731
    return [
        ("files", ["files", w["fa"], w["fb"], "-o", o("f.json"), "--no-external"], o("f.json")),
        ("files_same", ["files", w["fa"], w["fa"], "-o", o("f0.json"), "--no-external"], o("f0.json")),
        ("nobase", ["files", "--no-base", w["fb"], "-o", o("fn.json"), "--no-external"], o("fn.json")),
        ("shape", ["shape", w["base"], w["deriv"], "--decl", w["decl"], "-o", o("s.json"), "-q"], o("s.json")),
        ("shape0", ["shape", w["base"], w["deriv"], "-o", o("s0.json"), "-q"], o("s0.json")),
        ("report", ["report", o("f.json"), o("s.json"), o("fn.json"), "-o", o("r.json")], o("r.json")),
        ("report_req", ["report", o("f0.json"), "--require", "files", "shape", "-o", o("r2.json")], o("r2.json")),
    ]


def _run_all(capsys, monkeypatch, w, tag, extra):
    monkeypatch.setattr(cli, "_prog_name", lambda: "assay")
    out = {}
    for name, args, path in _scenarios(w, tag):
        rc, so, se = _run(capsys, args[:1] + extra + args[1:])
        with open(path, "rb") as fh:
            data = fh.read()
        md = None
        if name.startswith("report"):
            with open(os.path.splitext(path)[0] + ".md", "rb") as fh:
                md = fh.read()
        sep = os.sep
        out[name] = {"rc": rc, "out": so.replace(sep + tag + sep, sep), "err": se.replace(sep + tag + sep, sep),
                     "data": data, "md": md}
    return out


def test_default_equals_lang_ja(work, capsys, monkeypatch):
    d = _run_all(capsys, monkeypatch, work, "d", [])
    j = _run_all(capsys, monkeypatch, work, "j", ["--lang", "ja"])
    for k in d:
        assert d[k]["rc"] == j[k]["rc"] and d[k]["out"] == j[k]["out"] and d[k]["err"] == j[k]["err"], k
        assert d[k]["data"] == j[k]["data"] and d[k]["md"] == j[k]["md"], k
        if k.startswith("report"):
            assert "lang" not in json.loads(d[k]["data"]), k
    assert "総合" in d["report"]["out"] and "# kbi 判定資料" in d["report"]["md"].decode()


def test_english_output_has_no_japanese(work, capsys, monkeypatch):
    e = _run_all(capsys, monkeypatch, work, "e", ["--lang", "en"])
    d = _run_all(capsys, monkeypatch, work, "d2", [])
    for k in e:
        assert e[k]["rc"] == d[k]["rc"], k                      # 終了コードは言語によらない
        assert _cjk_lines(e[k]["out"] + e[k]["err"]) == [], k
        if k.startswith("report"):
            m = json.loads(e[k]["data"])
            assert m["lang"] == "en" and m["schema"] == reporting.MERGE_SCHEMA_ID
            ref = json.loads(d[k]["data"])
            assert m["results"]["overall"]["outcome"] == ref["results"]["overall"]["outcome"]
            assert [c["outcome"] for c in m["results"]["checks"]] == [c["outcome"] for c in ref["results"]["checks"]]
            assert sorted(m["results"]) == sorted(ref["results"])          # 欄は同じ (文だけが違う)
            if AVAIL <= BUNDLED_SUBS:         # 登録されているのがこのパッケージの検査だけなら、まとめは全部英語
                assert _cjk_lines(e[k]["data"].decode()) == [], k
                assert _cjk_lines(e[k]["md"].decode()) == [], k
            for key in ("finding_guide", "coverage_guide", "notes"):
                assert _cjk_lines(json.dumps(m["results"][key], ensure_ascii=False)) == [], (k, key)
        else:
            assert e[k]["data"] == d[k]["data"], k              # files・shape のレポートは言語で変えない
    assert e["report"]["out"].startswith("kbi report: overall findings to investigate (exit code 1)")
    md = e["report"]["md"].decode()
    assert md.startswith("# kbi decision record\n") and "## How to read findings (only the findings in this record)" in md
    assert "How to read findings" in e["files"]["out"] and "docs/findings.md" in e["files"]["out"]


def test_lang_position_and_invalid_values(work, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_prog_name", lambda: "kbi")
    o = str(work["t"] / "p.json")
    rc1, out1, _ = _run(capsys, ["--lang", "en", "files", work["fa"], work["fb"], "-o", o, "--no-external"])
    rc2, out2, _ = _run(capsys, ["files", work["fa"], work["fb"], "-o", o, "--no-external", "--lang=en"])
    assert rc1 == rc2 == 1 and out1 == out2 and "kbi report --lang en" in out1
    for bad in (["--lang", "fr", "files", work["fa"], work["fb"], "-o", o],
                ["files", work["fa"], work["fb"], "-o", o, "--lang", "EN"],
                ["report", o, "-o", o + ".m.json", "--lang", ""]):
        assert cli.main(bad) == 2
        capsys.readouterr()


def test_english_usage_errors(work, capsys):
    rc, out, err = _run(capsys, ["--lang", "en", "files", work["fb"], "-o", str(work["t"] / "x.json")])
    assert rc == 2 and err.startswith("kbi: pass the base and the derivative") and _cjk_lines(err) == []
    rc, out, err = _run(capsys, ["report", str(work["t"] / "nofile.json"), "-o", str(work["t"] / "x.json"),
                                 "--lang", "en"])
    assert rc == 2 and "file not found" in err and _cjk_lines(err) == []
    bad = work["t"] / "bad.json"
    bad.write_text(json.dumps({"kbi_declaration": "0.1", "per_tensor": {"components_max": 1}}))
    rc, out, err = _run(capsys, ["shape", work["base"], work["deriv"], "--decl", str(bad), "-o",
                                 str(work["t"] / "x.json"), "--lang", "en"])
    assert rc == 2 and "error in the declaration file" in err and _cjk_lines(err) == []


def test_english_help(capsys):
    for sub in sorted(CORE_SUBS & AVAIL):
        assert cli.main(["--lang", "en", sub, "--help"]) == 0
        out = capsys.readouterr().out
        assert "Exit codes:" in out and _cjk_lines(out) == [], sub
    assert cli.main(["--help"]) == 0
    assert "終了コード" in capsys.readouterr().out


def test_english_merge_is_deterministic(work, capsys, monkeypatch):
    _run_all(capsys, monkeypatch, work, "x", [])
    o = lambda n: str(work["t"] / "x" / n)  # noqa: E731
    a = reporting.merge_reports(reporting.load_reports([o("f.json"), o("s.json")], "en"), lang="en")
    b = reporting.merge_reports(reporting.load_reports([o("s.json"), o("f.json")], "en"), lang="en")
    from kbi.core import determinism
    assert determinism.dumps(a) == determinism.dumps(b)
    assert reporting.to_markdown(a) == reporting.to_markdown(b) == reporting.to_markdown(a, "en")
    ja = reporting.merge_reports(reporting.load_reports([o("f.json"), o("s.json")]))
    assert reporting.to_markdown(ja) != reporting.to_markdown(a)
    assert reporting.to_markdown(ja, "en").startswith("# kbi decision record")
    with pytest.raises(ValueError):
        reporting.merge_reports([], lang="fr")
    with pytest.raises(ValueError):
        reporting.classify({"check": "shape", "results": {"verdict": "pass"}}, "fr")
    assert reporting.classify({"check": "shape", "results": {"verdict": "fail"}}, "en")["exit_code"] == 1


def test_english_hints_mirror_japanese():
    rep = {"check": "files", "results": {"counts": {"danger": 0, "warning": 1, "notice": 0, "info": 0},
                                         "finding_guide": {"x": {}}, "coverage_gaps": {"reasons": {"x": {}}}}}
    for lang in ("ja", "en"):
        assert len(cli._guide_hints(rep, False, lang)) == 2 and cli._guide_hints(rep, True, lang) == []
    assert _cjk_lines("\n".join(cli._guide_hints(rep, False, "en"))) == []
    assert cli._guide_hints(rep, False) == cli._guide_hints(rep, False, "ja")
