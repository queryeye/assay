"""「読まなかった・読み切れなかったもの」の理由ごとの解説 (``kbi.core.coverage_guide``) の単体テスト。

合成の入力は無害なもの: 小さな JSON と、整数 1 だけの pickle の命令列 (読み込み・実行はしない。Assay 自身は opcode を
走査するだけ)。外部スキャナの有無に依らないよう、外部スキャナは ``--no-external`` 相当か差し替えで扱う。
"""
import json
import re

import pytest

from kbi import cli, reporting
from kbi.checks import files as F
from kbi.core import coverage_guide as G, json_schema

PICKLE_INT = b"\x80\x04K\x01."          # protocol 4、整数 1 を積んで終わるだけの命令列


def _dir(tmp_path, name, pickle_file=False):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    if pickle_file:
        (d / "extra.bin").write_bytes(PICKLE_INT)
    return d


def _stub_scanners(status_m):
    def f(paths, enable=True, skip=None):
        return {"picklescan": {"status": "ran", "version": None, "results": []}, "modelscan": {"status": status_m}}
    return f


# --------------------------------------------------------------------------- 表そのもの

def test_all_reasons_have_guide_in_both_languages():
    assert set(G.GUIDE) == set(G.REASONS) == set(G.LABEL_JA) and len(G.REASONS) == 8
    for r in G.REASONS:
        for lang in ("ja", "en"):
            g = G.GUIDE[r][lang]
            for k in ("meaning", "impact", "action"):
                assert isinstance(g[k], str) and g[k].strip(), (r, lang, k)
        # 出どころごとの書き分けは日英で同じ鍵
        assert set(G.GUIDE[r]["ja"].get("by_source", {})) == set(G.GUIDE[r]["en"].get("by_source", {})), r
    # 「所見ではなく申告」が伝わる (日本語の意味の文に「申告」)
    assert all("申告" in G.GUIDE[r]["ja"]["meaning"] for r in G.REASONS)
    # 断定の語を使わない
    for r in G.REASONS:
        for lang in ("ja",):
            txt = json.dumps(G.GUIDE[r][lang], ensure_ascii=False)
            assert "安全" not in txt and "悪性" not in txt


def test_options_named_in_guide_exist():
    """対処の文に書いたオプションは files の CLI に実在する。"""
    ap = cli.build_parser()
    sub = next(a for a in ap._actions if a.__class__.__name__ == "_SubParsersAction")
    opts = {o for a in sub.choices["files"]._actions for o in a.option_strings}
    txt = json.dumps(G.GUIDE, ensure_ascii=False)
    named = set(re.findall(r"--[a-z][a-z-]+", txt))
    assert named and named <= opts, named - opts
    assert {"--no-base", "--no-external", "--max-pickle-bytes", "--hash-weights"} == named
    # extras は pyproject の名前だけ
    assert set(re.findall(r"\.\[([a-z]+)\]", txt)) == {"scan", "gguf"}


def test_every_source_maps_to_a_written_case():
    """coverage_gaps が出しうる source は、書き分けのある理由ではどれかの場合に当たる。"""
    srcs = [(r, k) for k, (r, _n) in F._COVERAGE_BY_KIND.items()]
    srcs += [("format_not_inspected", "extension"), ("format_not_inspected", "unknown_extension"),
             ("not_compared_with_base", "no_base"),
             ("not_compared_with_base", "gguf_split_continuation"),
             ("scan_truncated", "gguf_padding_nonzero"), ("scan_truncated", "gguf_gap_oversized"),
             ("scan_truncated", "weight_extension_format_mismatch"),
             ("size_limit", "code_file_unparsed"), ("code_not_parsed", "code_file_unparsed")]
    for tool in ("picklescan", "modelscan"):
        for st in ("not_installed", "disabled", "error", "skipped_empty"):
            srcs.append(("external_scanner", f"{tool}:{st}"))
        srcs.append(("external_scanner", f"pickle_scanner_error_{tool}"))
    srcs.append(("external_scanner", "pickle_scanner_error_picklescan_nonpickle"))
    for r, s in srcs:
        cases = G.GUIDE[r]["ja"].get("by_source")
        c = G.source_class(r, s)
        if cases:
            assert c in cases, (r, s, c)
        else:
            assert c is None, (r, s)


# --------------------------------------------------------------------------- レポート

def test_report_reasons_carry_guide_with_only_present_sources(tmp_path):
    d = _dir(tmp_path, "d")
    (d / "model.onnx").write_bytes(b"\x08\x07" + b"\x00" * 30)
    rep = F.run_files(None, str(d), external=False, manifest_name=None)
    json_schema.validate_report(rep)
    reasons = rep["results"]["coverage_gaps"]["reasons"]
    assert {"format_not_inspected", "not_compared_with_base", "external_scanner"} <= set(reasons)
    for r, v in reasons.items():
        assert v["guide"]["meaning"] == G.GUIDE[r]["en"]["meaning"]
    assert reasons["not_compared_with_base"]["guide"]["by_source"] == {
        "no_base": G.GUIDE["not_compared_with_base"]["en"]["by_source"]["no_base"]}
    assert set(reasons["external_scanner"]["guide"]["by_source"]) == {"disabled"}
    assert set(reasons["format_not_inspected"]["guide"]["by_source"]) == {"extension"}
    # 終了コード・区分は変えない (原盤なしで所見が notice 以下 → 判定できない)
    assert reporting.classify(rep)["exit_code"] == 3


def test_scanner_missing_without_targets_is_marked_not_applicable(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "external_scanners", _stub_scanners("not_installed"))
    rep = F.run_files(None, str(_dir(tmp_path, "d")), manifest_name=None)
    json_schema.validate_report(rep)
    items = rep["results"]["coverage_gaps"]["reasons"]["external_scanner"]["items"]
    ms = [it for it in items if it["source"] == "modelscan:not_installed"]
    assert len(ms) == 1 and ms[0]["applies"] is False and ms[0]["note"] == G.NOT_APPLICABLE_NOTE["en"]
    # まとめ: 件数の欄に「影響なし」、説明に未導入の場合の対処
    m = reporting.merge_reports([("files.json", "0" * 64, rep)])
    row = [x for x in m["results"]["coverage_gaps"] if x["reason"] == "external_scanner"][0]
    assert row["n_not_applicable"] == 1
    md = reporting.to_markdown(m)
    assert "(うち影響なし 1)" in md and G.NOT_APPLICABLE_NOTE["ja"] in md
    assert G.GUIDE["external_scanner"]["ja"]["by_source"]["modelscan:not_installed"] in md


def test_scanner_missing_with_pickle_target_stays_applicable(tmp_path, monkeypatch):
    monkeypatch.setattr(F, "external_scanners", _stub_scanners("not_installed"))
    rep = F.run_files(None, str(_dir(tmp_path, "d", pickle_file=True)), manifest_name=None)
    items = rep["results"]["coverage_gaps"]["reasons"]["external_scanner"]["items"]
    ms = [it for it in items if it["source"] == "modelscan:not_installed"]
    assert len(ms) == 1 and "applies" not in ms[0] and "note" not in ms[0]
    m = reporting.merge_reports([("files.json", "0" * 64, rep)])
    assert "n_not_applicable" not in [x for x in m["results"]["coverage_gaps"]
                                      if x["reason"] == "external_scanner"][0]
    assert "うち影響なし" not in reporting.to_markdown(m)


def test_disabled_without_targets_is_marked_and_scanner_error_is_not(tmp_path, monkeypatch):
    rep = F.run_files(None, str(_dir(tmp_path, "a")), external=False, manifest_name=None)
    its = rep["results"]["coverage_gaps"]["reasons"]["external_scanner"]["items"]
    assert {it["source"] for it in its} == {"picklescan:disabled", "modelscan:disabled"}
    assert all(it.get("applies") is False for it in its)
    monkeypatch.setattr(F, "external_scanners", _stub_scanners("error"))
    rep2 = F.run_files(None, str(_dir(tmp_path, "b")), manifest_name=None)
    its2 = rep2["results"]["coverage_gaps"]["reasons"]["external_scanner"]
    assert all("applies" not in it for it in its2["items"])
    assert set(its2["guide"]["by_source"]) == {"scanner_error", "file_error"}


def test_schema_rejects_malformed_guide(tmp_path):
    rep = F.run_files(None, str(_dir(tmp_path, "d")), external=False, manifest_name=None)
    rep["results"]["coverage_gaps"]["reasons"]["not_compared_with_base"]["guide"] = {"meaning": "x"}
    with pytest.raises(json_schema.ReportSchemaError):
        json_schema.validate_report(rep)


# --------------------------------------------------------------------------- まとめ

def test_merge_guide_only_for_reasons_that_appear(tmp_path):
    rep = F.run_files(None, str(_dir(tmp_path, "d")), external=False, manifest_name=None)
    present = set(rep["results"]["coverage_gaps"]["reasons"])
    m = reporting.merge_reports([("files.json", "0" * 64, rep)])
    cg = m["results"]["coverage_guide"]
    assert set(cg) == present
    assert cg["not_compared_with_base"]["label"] == G.LABEL_JA["not_compared_with_base"]
    assert cg["not_compared_with_base"]["meaning"] == G.GUIDE["not_compared_with_base"]["ja"]["meaning"]
    assert set(cg["not_compared_with_base"]["by_source"]) == {"no_base"}
    md = reporting.to_markdown(m)
    assert "### 理由ごとの意味・影響・対処" in md
    for r in present:
        assert f"- **{G.LABEL_JA[r]}** (`{r}`)" in md
        assert G.GUIDE[r]["ja"]["action"] in md
    for r in set(G.REASONS) - present:          # 出ていない理由の説明は出さない
        assert f"(`{r}`)" not in md and G.GUIDE[r]["ja"]["meaning"] not in md
    # 原盤ありで比べた場合の書き分け (gguf_no_counterpart など) は出ていないので出さない
    assert G.GUIDE["not_compared_with_base"]["ja"]["by_source"]["gguf_not_inspected"] not in md
    # 同じ入力 → 同じバイト
    assert reporting.to_markdown(reporting.merge_reports([("files.json", "0" * 64, rep)])) == md


def test_merge_of_report_without_guide_uses_item_sources(tmp_path):
    """guide の欄の無いレポートでも、項目の source から書き分けを選ぶ。"""
    rep = F.run_files(None, str(_dir(tmp_path, "d")), external=False, manifest_name=None)
    for v in rep["results"]["coverage_gaps"]["reasons"].values():
        v.pop("guide")
    m = reporting.merge_reports([("files.json", "0" * 64, rep)])
    assert set(m["results"]["coverage_guide"]["external_scanner"]["by_source"]) == {"disabled"}


def test_no_guide_when_no_gaps():
    assert reporting._coverage_guide([{"file": "x.json", "check": "files", "coverage_gaps": {}}]) == {}


def readme_paths(d) -> list:
    """フォルダ d の README.md (英語版) と README.ja.md (日本語版)。日本語版が無ければ何も返さない。"""
    import os
    if not os.path.exists(os.path.join(d, "README.ja.md")):
        return []
    return [p for p in (os.path.join(d, "README.md"), os.path.join(d, "README.ja.md")) if os.path.exists(p)]


def check_readme_table(p):
    """日本語の README (「| 理由 | 意味 | 影響 | 対処 |」の表がある) は日本語の文のまま、英語の README は
    ``readme_table_en`` (英語の文。文書用に先頭を大文字・末尾に句点、日本語の文で囲んだ理由コードを囲む)。"""
    with open(p, encoding="utf-8") as fh:
        txt = fh.read()
    if "| 理由 | 意味 | 影響 | 対処 |" in txt:
        for r in G.REASONS:
            g = G.GUIDE[r]["ja"]
            assert f"| {G.LABEL_JA[r]} (`{r}`) | {g['meaning']} | {g['impact']} | {g['action']}" in txt, (p, r)
            for s, t in g.get("by_source", {}).items():
                assert f"・`{s}`: {t}" in txt, (p, r, s)
    else:
        assert G.readme_table_en() in txt, (p, "regenerate the English table of the README with coverage_guide.readme_table_en()")


def test_readme_table_matches_guide():
    """README の「意味・影響・対処」の表は、この表と同じ文。README はリポジトリの根の README.md と README.ja.md。"""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = readme_paths(root)
    if not paths:
        pytest.skip("README.md and README.ja.md are not at the repository root")
    for p in paths:
        check_readme_table(p)


def test_labels_in_both_languages():
    assert set(G.LABEL_JA) == set(G.LABEL_EN) == set(G.REASONS)


def test_weights_not_compared_points_to_quant_static_for_quantizations_only():
    """weights_not_compared の対処: files には比べる手段が無いこと、GGUF が原盤の量子化版なら assay quant static で比べる
    こと、それが量子化版とそのフル精度版の組の検査で、派生と原盤の差を見るものではないこと (日本語・英語)。"""
    ja = G.GUIDE["weights_not_compared"]["ja"]["action"]
    en = G.GUIDE["weights_not_compared"]["en"]["action"]
    assert ja.startswith("files には GGUF の重みの値を原盤と比べる手段が無く、行は消えない。")
    assert "`assay quant static`" in ja and "派生の差を見るものではない" in ja and "この版には" not in ja
    assert en.startswith("the files check has no means to compare GGUF tensor data with the base, so the row stays")
    assert "`assay quant static`" in en and "not of a derivative's changes from its base" in en
    assert "this version has no means" not in en


def test_scan_truncated_sources_have_their_own_advice():
    own = ["pickle_scan_incomplete", "chat_template_not_scanned", "json_nesting_too_deep", "json_unreadable"]
    assert [G.source_class("scan_truncated", s) for s in own] == own
    assert G.source_class("scan_truncated", "anything_else") == "byte_scan_limit"
