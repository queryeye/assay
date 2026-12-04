"""所見の理由コードごとの解説 (``kbi.core.finding_guide``) の単体テスト (2026-11-29)。

- 公開 1 の範囲のソースを静的に走査して、所見の理由コード (files の kind) と shape の規則名を拾い、すべてに解説がある
  ことを確かめる (解説の無い理由コードを足すとここで落ちる)。組み立てる名前 (``f"config_{...}"`` など) は、ループの
  定数・関数の呼び出しの定数・既定の引数から出うる値を全部たどる。たどれない形が増えたら落ちる。
- 合成の入力は無害なもの (小さな JSON と safetensors・GGUF の合成。pickle は読み込まない)。外部スキャナは
  ``--no-external`` 相当で扱う。
"""
import ast
import json
import os
import re

import pytest

from kbi import cli, reporting
from kbi.checks import files as F
from kbi.checks import template_markers as tmk
from kbi.core import finding_guide as G, json_schema

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "kbi")
MANIFEST = os.path.join(ROOT, "tools", "public1.manifest.json")
# ソースを読んで確かめるテストは、テストの隣に kbi のソースがあるときだけ走らせる
# (テストのフォルダだけを別の場所に置き、入れたパッケージに対して走らせる場合は飛ばす)
needs_source = pytest.mark.skipif(not os.path.isdir(PKG), reason="kbi のソースがテストの隣に無い")


# --------------------------------------------------------------------------- ソースの静的な走査

def _public_modules() -> list:
    """公開 1 に入る kbi のモジュール (manifest があればその copy、無ければ (公開側では) パッケージの全部)。"""
    if os.path.exists(MANIFEST):
        with open(MANIFEST, encoding="utf-8") as fh:
            rels = [p for p in json.load(fh)["copy"] if p.startswith("kbi/") and p.endswith(".py")]
        return [os.path.join(ROOT, p) for p in rels]
    out = []
    for d, _subs, fs in os.walk(PKG):
        out += [os.path.join(d, f) for f in fs if f.endswith(".py")]
    return sorted(out)


class _Src:
    def __init__(self, paths):
        self.trees = {}
        self.parent = {}
        for p in paths:
            with open(p, encoding="utf-8") as fh:
                t = ast.parse(fh.read())
            self.trees[p] = t
            for n in ast.walk(t):
                for c in ast.iter_child_nodes(n):
                    self.parent[c] = n

    def nodes(self):
        for p, t in self.trees.items():
            for n in ast.walk(t):
                yield p, n

    def _ancestors(self, n):
        while n in self.parent:
            n = self.parent[n]
            yield n

    def _calls_to(self, fname):
        for _p, n in self.nodes():
            if isinstance(n, ast.Call):
                f = n.func
                if (isinstance(f, ast.Name) and f.id == fname) or (isinstance(f, ast.Attribute) and f.attr == fname):
                    yield n

    def _func_returns(self, fname):
        for _p, n in self.nodes():
            if isinstance(n, ast.FunctionDef) and n.name == fname:
                return {r.value.value for r in ast.walk(n) if isinstance(r, ast.Return)
                        and isinstance(r.value, ast.Constant) and isinstance(r.value.value, str)}
        return None

    def resolve_name(self, node, var):
        """名前 var の出うる文字列の値 (ループの定数・関数の引数の定数と既定値)。たどれなければ None。"""
        for a in self._ancestors(node):
            if isinstance(a, ast.For) and isinstance(a.iter, ast.Name) and a.iter.id == "ORDER" \
                    and isinstance(a.target, ast.Name) and a.target.id == var:
                return list(tmk.ORDER)                # template_markers の目印の種類 (ORDER = tuple(CATEGORIES))
            if isinstance(a, ast.For):
                tg = a.target
                names = [tg.id] if isinstance(tg, ast.Name) else [e.id if isinstance(e, ast.Name) else None
                                                                    for e in getattr(tg, "elts", [])]
                if var in names and isinstance(a.iter, ast.Tuple):
                    i = names.index(var)
                    vals = []
                    for el in a.iter.elts:
                        v = el if isinstance(tg, ast.Name) else (el.elts[i] if isinstance(el, ast.Tuple) else None)
                        if not (isinstance(v, ast.Constant) and isinstance(v.value, str)):
                            return None
                        vals.append(v.value)
                    return vals
            if isinstance(a, ast.FunctionDef):
                params = [x.arg for x in a.args.args]
                if var in params:
                    i = params.index(var)
                    nd = len(a.args.args) - len(a.args.defaults)
                    default = a.args.defaults[i - nd] if i >= nd else None
                    vals = set()
                    for c in self._calls_to(a.name):
                        kw = {k.arg: k.value for k in c.keywords}
                        v = c.args[i] if i < len(c.args) else kw.get(var, default)
                        if not (isinstance(v, ast.Constant) and isinstance(v.value, str)):
                            return None
                        vals.add(v.value)
                    return sorted(vals)
        return None

    def resolve(self, node):
        """文字列の式の出うる値の一覧。たどれなければ None。"""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, ast.Name):
            return self.resolve_name(node, node.id)
        if isinstance(node, ast.JoinedStr):
            out = [""]
            for v in node.values:
                if isinstance(v, ast.Constant):
                    out = [o + v.value for o in out]
                    continue
                inner = v.value
                if isinstance(inner, ast.Subscript) and ast.unparse(inner) == "e['warn']":
                    # files の設定キーの区分 (classify_config_key の戻り値。quantization は別の所見にまとめる)
                    vals = sorted((self._func_returns("classify_config_key") or set()) - {"quantization"})
                    vals = vals or None
                else:
                    vals = self.resolve(inner)
                if not vals:
                    return None
                out = [o + x for o in out for x in vals]
            return out
        return None


def _emitted_kinds():
    """公開 1 のソースが出しうる所見の理由コードと、たどれなかった式。"""
    src = _Src(_public_modules())
    kinds, unresolved = set(), []
    for p, n in src.nodes():
        expr = None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_warn" and len(n.args) >= 3:
            expr = n.args[2]
        elif isinstance(n, ast.Dict):
            keys = [k.value if isinstance(k, ast.Constant) else None for k in n.keys]
            if "level" in keys and "kind" in keys:
                expr = n.values[keys.index("kind")]
        if expr is None:
            continue
        if any(isinstance(a, ast.FunctionDef) and a.name == "_warn" for a in src._ancestors(n)):
            continue                                  # 所見を作る共通の関数そのもの (呼び出し側で拾う)
        if ast.unparse(expr) == "f['kind']":
            continue                                  # 原盤側の safetensors の所見の出し直し (同じ理由コード)
        vals = src.resolve(expr)
        if vals is None:
            unresolved.append(f"{os.path.basename(p)}:{n.lineno}: {ast.unparse(expr)}")
        else:
            kinds.update(vals)
    return kinds, unresolved


def _shape_rules():
    """shape の宣言照合 (declare.py の _rule) が出しうる規則名と、たどれなかった式。"""
    p = os.path.join(PKG, "core", "declare.py")
    src = _Src([p])
    rules, unresolved = set(), []
    for _p, n in src.nodes():
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_rule" and n.args:
            vals = src.resolve(n.args[0])
            if vals is None:
                unresolved.append(f"declare.py:{n.lineno}: {ast.unparse(n.args[0])}")
            else:
                rules.update(vals)
    return rules, unresolved


# --------------------------------------------------------------------------- 表そのもの

@needs_source
def test_every_emitted_kind_has_a_guide_and_no_stale_entries():
    kinds, unresolved = _emitted_kinds()
    assert not unresolved, unresolved
    # 組み立てる名前も拾えている
    assert {f"chat_template_marker_{c}" for c in tmk.ORDER} <= kinds
    assert {"pickle_dangerous_modelscan", "pickle_scanner_error_picklescan", "config_remote_code",
            "config_behavior_hyperparameter", "gguf_chat_template_differs_from_hf"} <= kinds
    assert kinds - set(G.GUIDE) == set(), "解説の無い理由コード"
    assert set(G.GUIDE) - kinds == set(), "コードが出さない理由コードの解説"
    assert set(G.MARKER_CATEGORIES) == set(tmk.ORDER)


@needs_source
def test_every_shape_rule_has_a_guide():
    rules, unresolved = _shape_rules()
    assert not unresolved, unresolved
    assert "keyset.allow_added" in rules and "per_component.q_sign" in rules and "per_tensor.rank99_max" in rules
    assert rules == set(G.SHAPE_GUIDE)


def test_entries_are_complete_in_both_languages():
    for code, ent in {**G.GUIDE, **G.SHAPE_GUIDE}.items():
        assert ent["levels"] and set(ent["levels"]) <= set(G.LEVEL_ORDER), code
        for lang in ("ja", "en"):
            for k in G.FIELDS:
                assert isinstance(ent[lang][k], str) and ent[lang][k].strip(), (code, lang, k)
        bj, be = ent["ja"].get("by_case", {}), ent["en"].get("by_case", {})
        assert set(bj) == set(be), code
        if code in G.GUIDE:
            # files の場合は重さ (と、重さ:detail の reason)
            assert {c.partition(":")[0] for c in bj} <= set(ent["levels"]), code
        else:
            assert set(bj) <= {"not_evaluable", "default"}, code
        ja = json.dumps(ent["ja"], ensure_ascii=False)
        assert "安全" not in ja and "悪性" not in ja, code   # 断定の語を使わない
    # danger は「無害な理由は考えにくい」(取得の失敗で起こりうる形だけ例外)
    for code, ent in G.GUIDE.items():
        if G.max_level(ent["levels"]) == "danger" and code != "weight_extension_format_mismatch":
            assert ent["ja"]["benign"].startswith(G.NO_BENIGN_JA), code
            assert ent["en"]["benign"].startswith(G.NO_BENIGN_EN), code


def test_levels_cover_what_the_code_emits():
    """重さが条件で変わる理由コード (下げる・原盤側) は、出うる重さを levels に持ち、場合の説明がある。"""
    for code in ("file_only_in_base", "file_only_in_deriv", "file_differs"):
        assert set(G.GUIDE[code]["levels"]) == {"warning", "notice", "info"}
        assert {c for c in G.GUIDE[code]["ja"]["by_case"] if ":" not in c} == {"warning", "notice", "info"}
    for code in ("chat_template_changed", "tokenizer_changed", "code_file", "code_file_risky_construct",
                 "code_file_toplevel_execution", "bundled_executable_or_archive", "symlink_present",
                 "local_file_not_in_manifest", "excluded_path_contains_code_or_serialized"):
        assert {c for c in G.GUIDE[code]["ja"]["by_case"] if ":" not in c} == {"warning", "notice"}, code
    for code, ent in G.GUIDE.items():                # safetensors の構造の所見は原盤側で notice になる
        if code.startswith("safetensors_") and code not in ("safetensors_metadata_changed",
                                                            "safetensors_index_metadata_changed"):
            assert "notice" in ent["levels"], code


def _cli_options():
    ap = cli.build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    return {o for name in ("files", "shape") for a in sub.choices[name]._actions for o in a.option_strings}


def test_options_named_in_guide_exist():
    """解説の文に書いた -- のオプションは files / shape の CLI に実在し、extras は pyproject の名前だけ。"""
    txt = json.dumps([G.GUIDE, G.SHAPE_GUIDE], ensure_ascii=False)
    named = set(re.findall(r"--[a-z][a-z-]+", txt))
    assert named and named <= _cli_options(), named - _cli_options()
    assert set(re.findall(r"\.\[([a-z]+)\]", txt)) <= {"scan", "gguf"}
    assert set(re.findall(r"`assay ([a-z]+)", txt)) <= {"files", "shape", "report"}


def test_guide_selects_cases():
    g = G.guide("file_only_in_base", {"notice"}, "ja")
    assert set(g) == set(G.FIELDS) | {"by_case"} and set(g["by_case"]) == {"notice"}
    assert "by_case" not in G.guide("file_only_in_base", {"danger"}, "en")
    assert G.guide("no_such_kind", {"warning"}, "en") is None
    assert G.shape_cases({"rule": "x", "ok": False, "not_evaluable": True, "source": "default"}) == \
        ["not_evaluable", "default"]


# --------------------------------------------------------------------------- レポート

def _dir(tmp_path, name, **files):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    for k, v in files.items():
        (d / k.replace("__", ".")).write_text(v)
    return d


def test_files_report_carries_guide_for_present_kinds_only(tmp_path):
    b = _dir(tmp_path, "b", README__md="base")
    d = _dir(tmp_path, "d", README__md="deriv", extra__txt="x", run__sh="echo hi\n")
    (d / "config.json").write_text(json.dumps({"model_type": "llama", "rope_theta": 5.0}))
    rep = F.run_files(str(b), str(d), external=False, manifest_name=None)
    json_schema.validate_report(rep)
    res = rep["results"]
    present = {f["kind"] for f in res["findings"]}
    assert set(res["finding_guide"]) == present and present
    for k, g in res["finding_guide"].items():
        assert g["meaning"] == G.GUIDE[k]["en"]["meaning"]
        lv = {f["level"] for f in res["findings"] if f["kind"] == k}
        assert set(g.get("by_case", {})) == lv & set(G.GUIDE[k]["en"].get("by_case", {}))
    assert "finding_guide" not in res["findings"][0]          # 個々の所見には足さない
    # 終了コード・件数は変えない
    assert reporting.classify(rep)["exit_code"] == 1


def test_files_gguf_report_carries_guide(tmp_path):
    from _gguf_synth import simple
    p = tmp_path / "m.gguf"
    simple(str(p), trailing=b"\x00" * 4096)
    rep = F.run_files_gguf(None, str(p))
    json_schema.validate_report(rep)
    assert "gguf_trailing_bytes" in rep["results"]["finding_guide"]
    assert set(rep["results"]["finding_guide"]) == {f["kind"] for f in rep["results"]["findings"]}


def test_no_findings_gives_empty_guide(tmp_path):
    b, d = _dir(tmp_path, "b"), _dir(tmp_path, "d")
    rep = F.run_files(str(b), str(d), external=False, manifest_name=None)
    assert rep["results"]["finding_guide"] == {}


def test_schema_rejects_malformed_finding_guide(tmp_path):
    rep = F.run_files(None, str(_dir(tmp_path, "d", run__sh="echo\n")), external=False, manifest_name=None)
    k = next(iter(rep["results"]["finding_guide"]))
    rep["results"]["finding_guide"][k] = {"meaning": "x"}
    with pytest.raises(json_schema.ReportSchemaError):
        json_schema.validate_report(rep)


def _shape_fail(tmp_path):
    from _synth import make_pair
    from kbi.checks.shape import run_shape
    bdir, ddir, _, _ = make_pair(tmp_path / "m")
    decl = {"kbi_declaration": "0.1", "name": "t", "provenance": "self_measured",
            "changed": {"modules": ["self_attn.q_proj"]}, "per_tensor": {"rank99_max": 1}}
    return run_shape(bdir, ddir, declaration=decl), decl


def test_shape_report_guide_for_failed_rules(tmp_path):
    from kbi.checks.shape import apply_declaration, run_shape
    rep, decl = _shape_fail(tmp_path)
    json_schema.validate_report(rep)
    res = rep["results"]
    failed = {r["rule"] for r in res["declaration_check"]["rules"] if not r["ok"]}
    assert res["verdict"] == "fail" and failed
    assert set(res["finding_guide"]) == failed
    assert res["finding_guide"]["changed.modules"]["label"] == G.SHAPE_GUIDE["changed.modules"]["en"]["label"]
    # 宣言なし → 空、当て直しでも同じ
    rep0 = apply_declaration(rep, None)
    assert rep0["results"]["finding_guide"] == {}
    assert apply_declaration(rep0, decl)["results"]["finding_guide"] == res["finding_guide"]


# --------------------------------------------------------------------------- まとめ

def test_merge_guide_and_markdown_only_for_present_codes(tmp_path):
    b = _dir(tmp_path, "b", README__md="base")
    d = _dir(tmp_path, "d", README__md="deriv", run__sh="echo hi\n")
    rep = F.run_files(str(b), str(d), external=False, manifest_name=None)
    srep, _ = _shape_fail(tmp_path)
    m = reporting.merge_reports([("files.json", "0" * 64, rep), ("shape.json", "1" * 64, srep)])
    fg = m["results"]["finding_guide"]
    present = {f["kind"] for f in rep["results"]["findings"]}
    failed = {r["rule"] for r in srep["results"]["declaration_check"]["rules"] if not r["ok"]}
    assert set(fg) == present | failed
    assert fg["info_file_differs"]["levels"] == ["info"]
    assert fg["changed.modules"]["levels"] == ["fail"]
    assert fg["file_only_in_deriv"]["meaning"] == G.GUIDE["file_only_in_deriv"]["ja"]["meaning"]
    md = reporting.to_markdown(m)
    assert "## 所見の読み方 (この資料に出た所見だけ)" in md
    sec = md.split("## 所見の読み方 (この資料に出た所見だけ)")[1].split("\n## ")[0]
    assert "`file_only_in_deriv`" in sec and "`changed.modules`" in sec
    assert G.GUIDE["file_only_in_deriv"]["ja"]["benign"] in sec
    assert G.GUIDE["file_only_in_deriv"]["ja"]["by_case"]["warning"] in sec
    assert "  - 確かめ方・対処: " in sec and "  - よくある無害な理由: " in sec
    # info だけの理由コードは省き、省いたと書く
    assert "`info_file_differs`" not in sec and "info だけの理由コード 1 種は" in sec
    # 重さの高い順 (warning → shape の規則)
    assert sec.index("`file_only_in_deriv`") < sec.index("`changed.modules`")
    # 出ていない理由コードの説明は出さない
    assert G.GUIDE["pickle_dangerous_global"]["ja"]["meaning"] not in md
    # 所見と注記に notice・info の種類と、満たさなかった規則
    assert "info:info_file_differs ×1" in md and "満たさなかった規則: " in md
    # 同じ入力 → 同じバイト
    assert reporting.to_markdown(reporting.merge_reports(
        [("shape.json", "1" * 64, srep), ("files.json", "0" * 64, rep)])) == md
    # 区分は変えない
    assert m["results"]["overall"]["exit_code"] == 1


def test_merge_of_old_reports_without_finding_guide(tmp_path):
    """finding_guide の無い (2026-11-29 夜より前の) レポートでも、まとめは理由コードから表を引く。"""
    rep = F.run_files(None, str(_dir(tmp_path, "d", run__sh="echo\n")), external=False, manifest_name=None)
    rep["results"].pop("finding_guide")
    srep, _ = _shape_fail(tmp_path)
    srep["results"].pop("finding_guide")
    json_schema.validate_report(rep)
    m = reporting.merge_reports([("files.json", "0" * 64, rep), ("shape.json", "1" * 64, srep)])
    fg = m["results"]["finding_guide"]
    assert "bundled_executable_or_archive" in fg and "changed.modules" in fg
    assert "`bundled_executable_or_archive`" in reporting.to_markdown(m)


def test_merge_without_findings():
    m = {"results": {"finding_guide": {}}}
    assert reporting._finding_guide_md(m["results"]["finding_guide"])[2] == "解説する所見なし"
    assert reporting._finding_guide([{"check": "files", "finding_kinds": {}}]) == {}


# --------------------------------------------------------------------------- 画面の案内

HINT = "所見の読み方 (所見の意味・確かめ方): まとめ (assay report) の「所見の読み方」の節と、README の「所見の読み方」(docs/findings.md) を参照"
HINT_GAPS = "読まなかった・読み切れなかったものの解説も同じ (まとめの同名の節と README)"


def test_cli_hints_and_quiet(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_prog_name", lambda: "assay")
    d = _dir(tmp_path, "d", run__sh="echo\n")
    out = str(tmp_path / "f.json")
    assert cli.main(["files", "--no-base", str(d), "--no-external", "-o", out]) == 1
    so = capsys.readouterr().out
    assert f"  {HINT}\n" in so and f"  {HINT_GAPS}\n" in so
    assert cli.main(["files", "--no-base", str(d), "--no-external", "-o", out, "-q"]) == 1
    so = capsys.readouterr().out
    assert "所見の読み方" not in so and "読まなかった・読み切れなかったものの解説" not in so
    # report: 判定資料の節を案内する
    assert cli.main(["report", out, "-o", str(tmp_path / "all.json")]) == 1
    so = capsys.readouterr().out
    assert "  所見の読み方: 判定資料 all.md の「所見の読み方」の節 (この資料に出た所見だけ) と、README の" in so
    assert "  読まなかった・読み切れなかったものの解説: 同じ資料の「読まなかった・読み切れなかったもの」の節" in so


def test_cli_hint_without_findings_mentions_gaps_only(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_prog_name", lambda: "assay")
    rep = {"check": "files", "results": {"counts": {"danger": 0, "warning": 0, "notice": 0, "info": 0},
                                         "finding_guide": {}, "coverage_gaps": {"reasons": {"x": {}}}}}
    assert cli._guide_hints(rep, False) == [
        "読まなかった・読み切れなかったものの解説: まとめ (assay report) の同名の節と README を参照"]
    assert cli._guide_hints(rep, True) == []
    rep["results"]["coverage_gaps"]["reasons"] = {}
    assert cli._guide_hints(rep, False) == []
    srep = {"check": "shape", "results": {"finding_guide": {"changed.modules": {}}}}
    assert cli._guide_hints(srep, False) == [
        "所見の読み方 (満たさなかった規則の意味・確かめ方): まとめ (assay report) の「所見の読み方」の節と、README の"
        "「所見の読み方」(docs/findings.md) を参照"]


# --------------------------------------------------------------------------- 文書

def _findings_docs() -> list:
    """確かめる文書 [(パス, 期待する本文)]。

    - 開発用のリポジトリ: ``docs/findings.md`` は日本語・リンクなし。原稿の ``public/docs/`` があれば、その英語版
      (``findings.md``) と日本語版 (``findings.ja.md``) も。
    - 切り出した公開側 (``docs/findings.ja.md`` がある): ``docs/findings.md`` が英語版、``docs/findings.ja.md`` が日本語版。
    """
    out = []
    pub = G.public_docs()
    if os.path.exists(os.path.join(ROOT, "docs", "findings.ja.md")):
        out += [(os.path.join(ROOT, *rel.split("/")), txt) for rel, txt in pub.items()]
    else:
        out.append((os.path.join(ROOT, "docs", "findings.md"), G.markdown_doc()))
    if os.path.isdir(os.path.join(ROOT, "public", "docs")):
        out += [(os.path.join(ROOT, "public", *rel.split("/")), txt) for rel, txt in pub.items()]
    return [(p, t) for p, t in out if os.path.exists(p)]


def test_findings_doc_matches_table():
    """docs/findings.md (全理由コードの表) は表の定数から作ったものと同じ (公開用は英語版と日本語版の両方)。"""
    docs = _findings_docs()
    if not docs:
        pytest.skip("docs/findings.md が無い")
    for p, want in docs:
        with open(p, encoding="utf-8") as fh:
            txt = fh.read()
        assert txt == want, (f"{p}: python -m kbi.core.finding_guide で書き出し直す "
                             "(公開用は kbi.core.finding_guide.public_docs())")
        for code in list(G.GUIDE) + list(G.SHAPE_GUIDE):
            assert f"(`{code}`)" in txt, (p, code)


def test_markdown_doc_languages():
    ja, en = G.markdown_doc(), G.markdown_doc("en")
    assert ja == G.markdown_doc("ja") and ja.startswith("# 所見の読み方") and en.startswith("# Reading findings")
    assert G.LANG_LINKS["en"] not in en and G.LANG_LINKS["en"] in G.public_docs()["docs/findings.md"]
    assert G.LANG_LINKS["ja"] in G.public_docs()["docs/findings.ja.md"]
    assert re.findall(r"^#+ ", ja, re.M) == re.findall(r"^#+ ", en, re.M)
    assert ja.count("\n| ") == en.count("\n| ")
    assert not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", en.replace("「所見の読み方」", "").replace(G.LANG_LINKS["en"], ""))
    with pytest.raises(ValueError):
        G.markdown_doc("fr")
    # 英語の文書だけの言い換えは、実在する理由コードの実在する欄だけ。レポートの英語の文は変えない
    for code, fields in G.DOC_EN_OVERRIDES.items():
        assert code in G.GUIDE and set(fields) <= set(G.FIELDS), code
        for f, t in fields.items():
            assert t != G.GUIDE[code]["en"][f] and G._sentence(t) in en
            assert G.guide(code, [], "en")[f] == G.GUIDE[code]["en"][f]


def _readmes() -> list:
    """[(パス, 言語)]。README.ja.md は日本語。README.md は「#### 所見の読み方」があれば日本語 (開発用のリポジトリと原稿の日本語版)、
    無ければ英語 (公開側の正面)。"""
    out = []
    for d in (ROOT, os.path.join(ROOT, "public")):
        for name in ("README.md", "README.ja.md"):
            p = os.path.join(d, name)
            if os.path.exists(p):
                with open(p, encoding="utf-8") as fh:
                    txt = fh.read()
                out.append((p, "ja" if name.endswith(".ja.md") or "#### 所見の読み方" in txt else "en", txt))
    return out


def test_readme_links_findings_doc():
    rs = _readmes()
    if not rs:
        pytest.skip("README.md が無い")
    for p, lang, txt in rs:
        if lang == "ja":
            assert "#### 所見の読み方" in txt, p
            want = "(docs/findings.ja.md)" if p.endswith("README.ja.md") else "(docs/findings.md)"
        else:
            assert "#### How to read findings" in txt, p
            want = "(docs/findings.md)"
        assert want in txt, p


def test_no_survey_counts_in_guide():
    """解説の文には調査の件数を書かない (測り直すたびに古くなるため。仕様の数字 64KiB・1GiB などは残してよい)。
    「広域調査」の語も使わない (公開用の文書に行き先が無い)。"""
    txt = json.dumps([G.GUIDE, G.SHAPE_GUIDE, G.markdown_doc()], ensure_ascii=False)
    # 「ファイルごとに 1 件」のような所見の数え方は仕様なので、件は対象にしない
    pat = (r"\d[\d,]*\s*(?:個|リポジトリ|組)"
           r"|\b\d[\d,]* of \d[\d,]*\b|\b\d[\d,]* (?:files?|repositor(?:y|ies)|pairs?)\b")
    assert re.findall(pat, txt) == []
    assert "広域調査" not in txt and "wide survey" not in txt
