"""宣言照合の検査 (quantstatic など) の fail / not_judged の理由を、画面 (CLI の要約) とまとめ (``assay report``) に出す。

- 画面: 満たさなかった規則 (名前・宣言か既定か・値)、所見の種類と件数、判定なしのテンソルの数と被覆の外。
- まとめ: 各検査の欄の ``rules_not_met``・``finding_kinds``・``minor_finding_kinds``、「所見の読み方」に results.findings の
  種類の解説。
- 各検査のレポートは変えない。files と shape の欄には、これらのキーを足さない。
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

import _nvfp4_synth as S
from _synth import bf16_round, make_pair
from kbi import cli
from kbi import reporting as R
from kbi.checks import files as F
from kbi.checks import shape as SH
from kbi.checks.quantstatic import run_quantstatic
from kbi.core import determinism

DECL = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "https://example.invalid/src",
        "quantstatic": {"spectral_ratio_max": 1.5, "step_ratio_range": {"NVFP4": [0.5, 2.0]},
                        "max_tensor_rel_error": {"NVFP4": 0.3}}}
T = "model.layers.1.mlp.down_proj.weight"
NEW_KEYS = ("rules_not_met",)


def _smooth(name, X):
    """量子化前に重みを動かした (列ごとに倍率を掛けた) 写し: 判定なしの行になる。"""
    if name != T:
        return X
    cs = np.exp(np.random.default_rng(1).uniform(-0.7, 0.7, X.shape[1])).astype(np.float32)
    return bf16_round(X * cs)


def _tamper(n, c, b, g):
    if n == T:
        c = c.copy()
        c.reshape(-1)[:40] ^= 1                 # 符号を書き換える (最近接でなくなる)
    return c, b, g


def _report(tmp_path, case):
    d = tmp_path / case
    if case == "pass":
        f, q, _ = S.write_nvfp4_pair(d)
        return run_quantstatic(f, q, declaration=DECL)
    if case == "fail":
        f, q, _ = S.write_nvfp4_pair(d, post=_tamper)
        return run_quantstatic(f, q, declaration=DECL)
    if case == "not_judged":
        f, q, _ = S.write_nvfp4_pair(d, x_for=_smooth)
        return run_quantstatic(f, q, declaration=DECL)
    f, q, _ = S.write_nvfp4_pair(d)
    return run_quantstatic(f, q)                # 宣言なし


def _merge(tmp_path, reps, lang="ja"):
    paths = []
    for i, r in enumerate(reps):
        p = str(tmp_path / f"r{i}_{r['check']}.json")
        determinism.write_report(p, r)
        paths.append(p)
    return R.merge_reports(R.load_reports(paths), lang=lang)


def test_fail_shows_rules_and_findings(tmp_path):
    rep = _report(tmp_path, "fail")
    before = determinism.dumps(rep)
    assert rep["results"]["verdict"] == "fail"
    rn = R.rules_not_met(rep)
    assert rn and all(x["source"] in ("declared", "default") for x in rn)
    assert {"max_n_over_half_unexplained", "require_requant_reproduced"} <= {x["rule"] for x in rn}
    ja, en = R.detail_lines(rep), R.detail_lines(rep, "en")
    assert ja[0].startswith(f"満たさなかった規則 ({len(rn)} 個): ") and "既定 0、実測 " in ja[0]
    assert en[0].startswith(f"rules not met ({len(rn)}): ") and "default 0, observed " in en[0]
    assert determinism.dumps(rep) == before                     # レポートは変えない
    m = _merge(tmp_path, [rep])
    e = m["results"]["checks"][0]
    assert [x["rule"] for x in e["rules_not_met"]] == [x["rule"] for x in rn]
    assert all(isinstance(x.get("observed"), (int, float, str, bool)) for x in e["rules_not_met"])
    md = R.to_markdown(m)
    assert "満たさなかった規則 (" in md and "max_n_over_half_unexplained (既定 0、実測 " in md
    assert "所見と注記\n\nなし" not in md
    md_en = R.to_markdown(_merge(tmp_path, [rep], "en"))
    assert "Rules not met (" in md_en and "max_n_over_half_unexplained (default 0, observed " in md_en


def test_many_rules_are_cut_on_the_screen():
    rep = {"check": "quantstatic", "results": {"verdict": "fail", "declaration_check": {"rules": [
        {"rule": f"r{i}", "ok": False, "source": "declared", "declared": i, "observed": i + 1} for i in range(8)]}}}
    ja = R.detail_lines(rep)
    assert ja == ["満たさなかった規則 (8 個): r0 (宣言 0、実測 1)、r1 (宣言 1、実測 2)、r2 (宣言 2、実測 3)、"
                  "r3 (宣言 3、実測 4)、r4 (宣言 4、実測 5) ほか 3 個",
                  "規則ごとの全体 (値・失敗の一覧): results.declaration_check.rules"]
    assert R.detail_lines(rep, "en")[1] == "each rule in full (values, failures): results.declaration_check.rules"
    assert R.detail_lines(rep, "en")[0].endswith("r4 (declared 4, observed 5) and 3 more")
    long = {"check": "quantstatic", "results": {"verdict": "fail", "declaration_check": {"rules": [
        {"rule": "x", "ok": False, "source": "default", "declared": False, "observed": {"k": "v" * 200}}]}}}
    assert R.detail_lines(long)[0].endswith("...)")


def test_not_evaluable_rule_says_nothing_was_checked():
    """照合 0 件で満たさなかった規則 (declare.mark_not_evaluable) は、実測の値 (失敗 0 件) ではなく評価できなかった
    ことを画面とまとめに書く (「実測 n_failed=0」とは書かない)。印の無い規則は値を書く。"""
    rep = {"check": "quantstatic", "results": {"verdict": "fail", "declaration_check": {"rules": [
        {"rule": "spectral_ratio_max", "ok": False, "source": "declared", "declared": 1.1,
         "observed": {"max": None, "n_failed": 0, "failures": []}, "n_checked": 0, "not_evaluable": True,
         "failures": [{"reason": "not evaluable: nothing was checked (n_checked = 0)"}], "n_failed": 1},
        {"rule": "allow_unmatched=false", "ok": False, "source": "default", "declared": False, "observed": 3}]}}}
    rn = R.rules_not_met(rep)
    assert rn[0]["not_evaluable"] is True and "not_evaluable" not in rn[1]
    assert R.detail_lines(rep)[0] == ("満たさなかった規則 (2 個): spectral_ratio_max (宣言 1.1、評価できない: 照合 0 件)、"
                                      "allow_unmatched=false (既定 false、実測 3)")
    assert R.detail_lines(rep, "en")[0] == ("rules not met (2): spectral_ratio_max (declared 1.1, not evaluable: "
                                            "nothing was checked), allow_unmatched=false (default false, observed 3)")


def test_not_judged_shows_tensors_findings_and_guide(tmp_path):
    rep = _report(tmp_path, "not_judged")
    assert rep["results"]["verdict"] == "not_judged"
    ja = R.detail_lines(rep)
    assert "所見 (1 件): warning:quant_not_rounding_of_full ×1 (1 本)" in ja
    assert "判定なしのテンソル: 1 本" in ja
    assert any(x.startswith("宣言した中身の規則の被覆の外: NVFP4") for x in ja)
    en = R.detail_lines(rep, "en")
    assert "findings (1): warning:quant_not_rounding_of_full ×1 (1 tensor)" in en and "tensors not judged: 1" in en
    assert (R._n_tensors_en(1), R._n_tensors_en(2), R._n_tensors_en(0)) == ("1 tensor", "2 tensors", "0 tensors")
    m = _merge(tmp_path, [rep])
    e = m["results"]["checks"][0]
    assert e["finding_kinds"] == {"warning:quant_not_rounding_of_full": 1} and "rules_not_met" not in e
    assert e["finding_tensors"] == {"warning:quant_not_rounding_of_full": 1}
    assert "quant_not_rounding_of_full" in m["results"]["finding_guide"]
    md = R.to_markdown(m)
    assert "解説する所見なし" not in md and "`quant_not_rounding_of_full`" in md
    md_en = R.to_markdown(_merge(tmp_path, [rep], "en"))
    assert "No findings to explain" not in md_en and "`quant_not_rounding_of_full`" in md_en


def test_no_declaration_reason_on_screen(tmp_path, capsys):
    rep = _report(tmp_path, "nodecl")
    assert rep["results"]["verdict"] == "not_judged" and R.detail_lines(rep) == []
    out = str(tmp_path / "r.json")
    cli._summary("quant static", out, rep)
    s = capsys.readouterr().out
    assert "理由: verdict not_judged: no declaration" in s


def test_pass_adds_nothing(tmp_path, capsys):
    rep = _report(tmp_path, "pass")
    assert rep["results"]["verdict"] == "pass"
    assert R.detail_lines(rep) == [] and R.detail_lines(rep, "en") == []
    e = _merge(tmp_path, [rep])["results"]["checks"][0]
    assert not any(k in e for k in NEW_KEYS + ("finding_kinds", "minor_finding_kinds"))


def test_cli_screen_lists_rules(tmp_path, capsys):
    rep = _report(tmp_path, "fail")
    out = str(tmp_path / "r.json")
    assert cli._summary("quant static", out, rep) == 1
    s = capsys.readouterr().out
    assert "  理由: verdict fail" in s and "  満たさなかった規則 (" in s
    cli._summary("quant static", out, rep, lang="en")
    s = capsys.readouterr().out
    assert "  Reason: verdict fail" in s and "  rules not met (" in s


def test_files_and_shape_only_merge_has_no_new_keys(tmp_path):
    """files と shape のレポートには画面の行もまとめのキー (rules_not_met など) も足さない。"""
    b, d, changed, _ = make_pair(tmp_path)
    bad = {"kbi_declaration": "0.1", "provenance": "self_measured",
           "changed": {"modules": ["self_attn.o_proj"], "layers": [2, 2], "count": 1}}
    shp = SH.run_shape(b, d, declaration=bad)
    fil = F.run_files(b, d, external=False)
    assert shp["results"]["verdict"] == "fail"
    assert R.detail_lines(shp) == [] and R.detail_lines(fil) == []
    for lang in ("ja", "en"):
        m = _merge(tmp_path, [shp, fil], lang)
        for e in m["results"]["checks"]:
            assert "rules_not_met" not in e
            if e["check"] == "shape":
                assert "finding_kinds" not in e and "minor_finding_kinds" not in e
        assert json.loads(determinism.dumps(m))["schema"] == "kbi.report_merge/0.4"


def test_fail_with_not_judged_tensors_shows_their_count():
    """fail でも判定なしの本数を画面に出す (fail の理由と別に残る)。"""
    rep = {"check": "quantstatic", "results": {"verdict": "fail", "declaration_check": {
        "rules": [{"rule": "r", "ok": False, "source": "default", "declared": 0, "observed": 1}],
        "not_judged_tensors": {"count": 3}}}}
    assert "判定なしのテンソル: 3 本" in R.detail_lines(rep)
    assert "tensors not judged: 3" in R.detail_lines(rep, "en")


def test_targets_list_full_alt_names():
    """フル精度側を複数渡した quantstatic の targets は full_alt の名前の並びも持つ (足すだけ)。"""
    rep = {"check": "quantstatic", "inputs": {"full": {"path": "/x/a"}, "quant": {"path": "/x/q"},
                                              "full_alt": [{"path": "/x/b"}, {"path": "/x/c/"}]}}
    assert R.targets(rep) == {"full": "a", "full_alt": ["b", "c"], "quant": "q"}
    one = {"check": "quantstatic", "inputs": {"full": {"path": "/x/a"}, "quant": {"path": "/x/q"}}}
    assert R.targets(one) == {"full": "a", "quant": "q"}


def test_rule_with_per_type_range_shows_the_declared_value():
    """宣言の値が {型: [下限, 上限]} の規則 (step_ratio_range など) でも、画面の「満たさなかった規則」の宣言の値が空に
    ならない。数の項目を持つ辞書は従来どおり「キー=値」。"""
    rep = {"check": "quantstatic", "results": {"verdict": "fail", "declaration_check": {"rules": [
        {"rule": "step_ratio_range", "ok": False, "source": "declared", "declared": {"NVFP4": [0.5, 2.0]},
         "observed": {"n_failed": 1, "failures": [{"tensor": "t"}]}}]}}}
    ja = R.detail_lines(rep)[0]
    en = R.detail_lines(rep, "en")[0]
    assert 'step_ratio_range (宣言 {"NVFP4": [0.5, 2.0]}、実測 n_failed=1)' in ja
    assert 'step_ratio_range (declared {"NVFP4": [0.5, 2.0]}, observed n_failed=1)' in en
    assert R.rules_not_met(rep)[0]["declared"] == '{"NVFP4": [0.5, 2.0]}'


def test_markdown_guide_points_to_rules_and_require_note(tmp_path):
    """まとめの Markdown: files・shape 以外の検査に満たさなかった規則があれば「所見の読み方」に README の各検査の節を
    案内する (所見が無くても「解説する所見なし」とは書かない)。--require を指定したまとめでは、未実施の注意に
    --require の案内を足さない。"""
    assert R._finding_guide_md({})[2] == "解説する所見なし"
    assert R._finding_guide_md({}, rules=True)[2] == R.RULES_GUIDE_EMPTY_JA
    assert R._finding_guide_md_en({})[2] == "No findings to explain"
    assert R._finding_guide_md_en({}, rules=True)[2] == R.RULES_GUIDE_EMPTY_EN
    rep = _report(tmp_path, "fail")
    for lang, guide in (("ja", (R.RULES_GUIDE_JA, R.RULES_GUIDE_EMPTY_JA)),
                        ("en", (R.RULES_GUIDE_EN, R.RULES_GUIDE_EMPTY_EN))):
        m = _merge(tmp_path, [rep], lang)
        assert m["results"]["checks"][0]["rules_not_met"]
        md = R.to_markdown(m)
        assert any(g in md for g in guide), lang
        assert "--require" in md, lang                                   # 未実施があり --require なし
    paths = [str(tmp_path / "rq.json")]
    determinism.write_report(paths[0], rep)
    for lang in ("ja", "en"):
        m = R.merge_reports(R.load_reports(paths), require=["quantstatic"], lang=lang)
        assert m["results"]["not_run"] and m["results"].get("required")
        assert "--require" not in R.to_markdown(m), lang
