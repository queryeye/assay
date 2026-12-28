"""判定資料のまとめ (kbi/reporting.py) の単体テスト。

- 同一入力 → 同一バイト (JSON と Markdown)。入力の並び順にも依存しない。
- 総合の区分は最も重い区分。未実施の検査は必ず載る。
- 各レポートの区分 (verdict 5 種と files の所見の水準) の対応。
"""
import copy
import json
import os

import pytest

from _synth import make_pair
from kbi import reporting as R
from kbi.checks import files as F
from kbi.checks import shape as S
from kbi.core import determinism, finding_guide as G, json_schema, profile as P


def _fake(check, verdict, **res):
    """最小の kbi.report/0.3 (validate_report を通る形)。検査の中身は持たない。"""
    sub = json_schema.REPORT_JSON_SCHEMA["$defs"].get(f"{check}.results", {"required": []})
    results = {k: None for k in sub["required"]}
    results.update({"verdict": verdict, "declaration_check": {"declared": verdict != "not_judged",
                                                              "not_judged_reason": res.pop("reason", None),
                                                              "verdict_notes": [],
                                                              "provenance_class": "self_measured"}})
    results.update(res)
    rep = {"schema": json_schema.SCHEMA_ID, "kbi_version": "0.2.0", "check": check,
           "inputs": {"base": {"path": "base_model"}, "deriv": {"path": "deriv_model"}},
           "params": {}, "results": results,
           "determinism": {"float_sig_digits": 10, "excluded": []}, "notes": []}
    json_schema.validate_report(rep)
    return rep


def _files_fake(danger=0, warning=0, notice=0, info=0):
    return _fake("files", "not_judged", status="differs" if (danger or warning) else "identical",
                 counts={"danger": danger, "warning": warning, "notice": notice, "info": info},
                 findings=[{"level": "warning", "kind": "chat_template_changed", "path": "x"}] * warning)


def _write(tmp, name, rep):
    p = os.path.join(str(tmp), name)
    determinism.write_report(p, rep)
    return p


@pytest.mark.parametrize("verdict,outcome,code", [
    ("pass", R.NO_FINDINGS, 0), ("consistent_with_self_measurement", R.NO_FINDINGS, 0),
    ("fail", R.FINDINGS, 1), ("not_judged", R.UNDETERMINED, 3), ("partial", R.UNDETERMINED, 3)])
def test_classify_verdicts(verdict, outcome, code):
    c = R.classify(_fake("shape", verdict))
    assert (c["outcome"], c["exit_code"]) == (outcome, code)


def test_classify_files_levels():
    assert R.classify(_files_fake())["exit_code"] == 0
    assert R.classify(_files_fake(notice=3, info=2))["exit_code"] == 0     # notice / info は所見なし
    assert R.classify(_files_fake(warning=1))["exit_code"] == 1
    assert R.classify(_files_fake(danger=1))["exit_code"] == 1


def test_overall_is_most_severe(tmp_path):
    def merged(*reps):
        paths = [_write(tmp_path, f"r{i}_{r['check']}.json", r) for i, r in enumerate(reps)]
        return R.merge_reports(R.load_reports(paths))["results"]["overall"]
    assert merged(_fake("shape", "pass"), _files_fake())["outcome"] == R.NO_FINDINGS
    assert merged(_fake("shape", "pass"), _fake("shape", "not_judged"))["outcome"] == R.UNDETERMINED
    o = merged(_fake("shape", "fail"), _fake("shape", "not_judged"), _files_fake())
    assert o["outcome"] == R.FINDINGS and o["exit_code"] == 1 and o["most_severe_verdict"] == "fail"
    assert merged(_fake("shape", "pass"), _files_fake(warning=2))["outcome"] == R.FINDINGS
    # files の verdict (常に not_judged) は宣言照合の verdict の比較に入れない
    assert merged(_fake("shape", "pass"), _files_fake())["most_severe_verdict"] == "pass"


def test_not_run_always_listed(tmp_path):
    p = _write(tmp_path, "shape.json", _fake("shape", "pass"))
    m = R.merge_reports(R.load_reports([p]))
    nr = [x["check"] for x in m["results"]["not_run"]]
    assert nr == [g for g in R.CHECK_GROUPS if g != "shape"] and nr[0] == "files"   # 登録の順
    assert m["results"]["overall"]["outcome"] == R.NO_FINDINGS
    assert any("実施した検査の範囲だけ" in n for n in m["results"]["notes"])
    md = R.to_markdown(m)
    assert "実施していない検査" in md and "問題が無かったという意味ではない" in md
    # 総合のすぐ下に未実施の注意が出る
    lines = md.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith("- 総合:"))
    assert "実施していない検査がある" in lines[i + 1] and "--require" in lines[i + 1]
    assert "`files`" in md                                         # 未実施の一覧に載る
    assert m["results"]["not_implemented"] == []
    m2 = R.merge_reports(R.load_reports([p]), require=["shape", "files"])
    assert m2["results"]["overall"]["outcome"] == R.UNDETERMINED
    assert m2["results"]["missing_required"] == ["files"]
    with pytest.raises(R.MergeInputError):
        R.merge_reports(R.load_reports([p]), require=["nosuch"])


def test_no_findings_when_files_and_shape_present(tmp_path):
    """files と shape の両方があれば、files・shape の単位は実施済み (未実施の一覧に出ない)。"""
    m = _merge(tmp_path, _fake("shape", "pass"), _files_fake())
    nr = [x["check"] for x in m["results"]["not_run"]]
    assert "files" not in nr and "shape" not in nr
    assert sorted(m["results"]["run"]) == ["files", "shape"]
    m2 = _merge(tmp_path, _fake("shape", "pass"), _files_fake(), require=["files", "shape"])
    assert m2["results"]["missing_required"] == [] and m2["results"]["overall"]["exit_code"] == 0


def test_unregistered_check_is_rejected(tmp_path):
    """登録されていない check 名のレポートは、まとめの入力にできない (未知の check。CLI では終了コード 2)。"""
    rep = _fake("shape", "pass")
    rep["check"] = "nosuch.check"
    p = _write(tmp_path, "x.json", rep)
    with pytest.raises(R.MergeInputError, match="未知の check"):
        R.load_reports([p])


def test_rule_text_mentions_only_registered_reference_checks():
    """総合の決め方の文は、参考扱いの検査が登録されているときだけ、その扱いの 1 文を含む。"""
    assert R.RULE_TEXT == R._rule_text()
    assert ("参考欄に載せるだけ" in R.RULE_TEXT) == bool(R.REFERENCE_CHECKS)
    for c in R.REFERENCE_CHECKS:
        assert c in R.RULE_TEXT


def _merge(tmp, *reps, require=None, lang="ja"):
    paths = [_write(tmp, f"m{i}_{r['check']}.json", r) for i, r in enumerate(reps)]
    return R.merge_reports(R.load_reports(paths), require=require, lang=lang)


def test_bytes_identical_and_order_independent(tmp_path):
    reps = [_fake("shape", "consistent_with_self_measurement"), _files_fake(warning=1, notice=1),
            _fake("shape", "not_judged", reason="no declaration"), _fake("shape.diff", "not_judged"),
            _fake("shape", "pass")]
    paths = [_write(tmp_path, f"{i}.json", r) for i, r in enumerate(reps)]
    outs = []
    for k, order in enumerate((paths, list(reversed(paths)), paths[1:] + paths[:1])):
        j, md = str(tmp_path / f"m{k}.json"), str(tmp_path / f"m{k}.md")
        data, mdb = R.write_merged(j, md, R.merge_reports(R.load_reports(order)))
        with open(j, "rb") as fh:
            assert fh.read() == data
        outs.append((data, mdb))
    assert outs[0] == outs[1] == outs[2]
    body = outs[0][0].decode()
    for bad in ("written_at", str(tmp_path)):
        assert bad not in body and bad not in outs[0][1].decode()


def test_real_reports_bytes(tmp_path):
    """実際の shape / files のレポートをまとめて 2 回: JSON・Markdown ともバイト一致。"""
    b, d, changed, _ = make_pair(tmp_path)
    decl = {"kbi_declaration": "0.1", "provenance": "self_measured",
            "changed": {"modules": ["self_attn.o_proj", "mlp.down_proj"], "layers": [2, 4],
                        "count": len(changed)},
            "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.9}}
    ps = _write(tmp_path, "shape.json", S.run_shape(b, d, declaration=decl))
    pf = _write(tmp_path, "files.json", F.run_files(b, d, external=False))
    a = R.merge_reports(R.load_reports([ps, pf]))
    bb = R.merge_reports(R.load_reports([pf, ps]))
    assert determinism.dumps(a) == determinism.dumps(bb)
    assert R.to_markdown(a) == R.to_markdown(bb)
    assert a["results"]["overall"]["outcome"] == R.NO_FINDINGS
    assert a["results"]["target_names"]["deriv"] == ["deriv"]


def test_input_validation(tmp_path):
    p = _write(tmp_path, "shape.json", _fake("shape", "pass"))
    with pytest.raises(R.MergeInputError):
        R.load_reports([p, p])                                   # 同じ内容が 2 回
    old = copy.deepcopy(_fake("shape", "pass"))
    old["schema"] = "kbi.report/0.2"
    po = str(tmp_path / "old.json")
    with open(po, "w") as fh:
        json.dump(old, fh)
    with pytest.raises(R.MergeInputError, match="旧版"):
        R.load_reports([po])
    pr = str(tmp_path / "x.runinfo.json")
    with open(pr, "w") as fh:
        json.dump({"host": "h", "written_at": "t"}, fh)
    with pytest.raises(R.MergeInputError, match="runinfo"):
        R.load_reports([pr])
    pn = str(tmp_path / "bad.json")
    with open(pn, "wb") as fh:
        fh.write(b"\x80not json")
    with pytest.raises(R.MergeInputError):
        R.load_reports([pn])
    m = R.merge_reports(R.load_reports([p]))
    pm = str(tmp_path / "m.json")
    R.write_merged(pm, None, m)
    with pytest.raises(R.MergeInputError, match="まとめ"):
        R.load_reports([pm])
    with pytest.raises(R.MergeInputError):
        R.load_reports([str(tmp_path / "missing.json")])


def test_mixed_targets_noted(tmp_path):
    a = _fake("shape", "pass")
    b = _fake("shape", "consistent_with_self_measurement")
    b["inputs"]["deriv"]["path"] = "other_model"
    m = R.merge_reports(R.load_reports([_write(tmp_path, "a.json", a), _write(tmp_path, "b.json", b)]))
    assert any("一致しない" in n for n in m["results"]["notes"])
    assert m["results"]["overall"]["outcome"] == R.NO_FINDINGS     # 注記だけで区分は変えない


def test_files_external_scanners_shown(tmp_path):
    """files を --no-external (external=False) で実行したことが、まとめの JSON・
    Markdown に出る。区分は変えない。files のレポート自身は変えない (既にある params / results の値を写すだけ)。"""
    b, d, changed, _ = make_pair(tmp_path)
    rep_off = F.run_files(b, d, external=False)
    rep_on = F.run_files(b, d, external=True)
    assert rep_off["params"]["external_scanners"] is False
    off = _write(tmp_path, "files_off.json", rep_off)
    m = R.merge_reports(R.load_reports([off]))
    e = m["results"]["checks"][0]
    assert e["external_scanners"]["enabled"] is False
    assert set(e["external_scanners"]) == {"enabled", "picklescan", "modelscan"}
    assert e["external_scanners"]["picklescan"] == rep_off["results"]["external_scanners"]["picklescan"]["status"]
    assert any("--no-external" in n and "files_off.json" in n for n in m["results"]["notes"])
    assert m["results"]["overall"]["outcome"] == R.classify(rep_off)["outcome"]      # 区分は同じ
    md = R.to_markdown(m)
    assert "外部スキャナ: 無効 (--no-external)" in md
    # 有効で実行した場合は注記なし (状態だけを載せる)
    on_dir = tmp_path / "on"
    on_dir.mkdir()
    on = _write(on_dir, "files_on.json", rep_on)
    m2 = R.merge_reports(R.load_reports([on]))
    assert m2["results"]["checks"][0]["external_scanners"]["enabled"] is True
    assert not any("--no-external" in n for n in m2["results"]["notes"])
    assert "外部スキャナ: 有効" in R.to_markdown(m2)
    # files.gguf 相当 (external_scanners を持たない) と他の検査には載せない
    ps = _write(tmp_path, "shape.json", _fake("shape", "pass"))
    m3 = R.merge_reports(R.load_reports([ps]))
    assert "external_scanners" not in m3["results"]["checks"][0]


# --------------------------------------------------------------------------- warning 以上の所見を 1 件ずつ出す

def _findings_fake(findings, check="files", verdict="not_judged"):
    n = {lv: sum(1 for f in findings if f["level"] == lv) for lv in ("danger", "warning", "notice", "info")}
    return _fake(check, verdict, status="differs", counts=n, findings=findings)


def _f(level, kind, path, detail=None):
    return {"level": level, "kind": kind, "path": path, "detail": detail}


def _bullets(md, head):
    """head で始まる箇条書きの行の下にぶら下がる行 (字下げを除いたもの)。"""
    lines = md.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith(head))
    out = []
    for x in lines[i + 1:]:
        if not x.startswith("  - "):
            break
        out.append(x[4:])
    return out


def test_finding_rows_order_limit_and_levels(tmp_path):
    fs = [_f("warning", "zz_kind", f"f{i:02d}.json", {"change": "removed"}) for i in range(12)]
    fs += [_f("warning", "aa_kind", f"g{i:02d}", {}) for i in range(10)]
    fs += [_f("danger", "mm_kind", f"d{i:02d}", {"n": i}) for i in range(15)]
    fs += [_f("notice", "nn_kind", "n"), _f("info", "ii_kind", "i")]
    m = _merge(tmp_path, _findings_fake(fs))
    e = m["results"]["checks"][0]
    assert e["finding_rows_omitted"] == {"warning:zz_kind": 2}
    assert [(x["level"], x["kind"], x["path"]) for x in e["finding_rows"]] == (
        [("danger", "mm_kind", f"d{i:02d}") for i in range(15)] + [("warning", "aa_kind", f"g{i:02d}") for i in range(10)]
        + [("warning", "zz_kind", f"f{i:02d}.json") for i in range(10)])
    for lang, head, more in (("ja", "- warning 以上の所見", "ほか 2 件"), ("en", "- Findings of level warning", "2 more")):
        assert _bullets(R.to_markdown(m, lang), head) == (
            [f"danger mm_kind: d{i:02d} (n={i})" for i in range(15)] + [f"warning aa_kind: g{i:02d}" for i in range(10)]
            + [f"warning zz_kind: f{i:02d}.json (change=removed)" for i in range(10)] + [f"warning zz_kind: {more}"])


def test_finding_rows_omitted_line_comes_after_its_own_kind(tmp_path):
    fs = [_f("warning", k, f"{k}{i:02d}") for k in ("bb", "cc") for i in range(11)]
    got = _bullets(R.to_markdown(_merge(tmp_path, _findings_fake(fs))), "- warning 以上の所見")
    assert [i for i, x in enumerate(got) if "ほか 1 件" in x] == [10, 21] and got[10].startswith("warning bb: ")


def test_finding_rows_absent_without_warnings(tmp_path):
    m = _merge(tmp_path, _findings_fake([_f("notice", "nn_kind", "n")]))
    e = m["results"]["checks"][0]
    assert "finding_rows" not in e and "finding_rows_omitted" not in e
    assert "warning 以上の所見" not in R.to_markdown(m)


@pytest.mark.parametrize("bad", [7, True, "x", {"level": "warning"}, None])
def test_finding_rows_ignore_findings_that_are_not_a_list(bad):
    """入力のレポートの findings が配列でなくても、行を作る所では落ちず、行は 0 件。"""
    assert R.finding_rows({"results": {"findings": bad}}) == ([], {})
    assert R.finding_rows({"results": bad}) == ([], {})


def test_finding_rows_for_other_checks(tmp_path):
    """files のほかの、所見を持つ検査でも出る。"""
    m = _merge(tmp_path, _findings_fake([_f("warning", "some_kind", "rows", {"n_tensors": 3})], "quantstatic"))
    assert _bullets(R.to_markdown(m), "- warning 以上の所見") == ["warning some_kind: rows (n_tensors=3)"]
    assert "finding_rows_omitted" not in m["results"]["checks"][0]         # 省いたものが無ければ欄も無い


def test_finding_detail_brief(tmp_path):
    def brief(d):
        return _merge(tmp_path, _findings_fake([_f("danger", "k", "p", d)]))["results"]["checks"][0]["finding_rows"][0][
            "detail"]
    # 数・真偽・文字列が先、一覧と辞書が後。空の欄と note は出さない
    assert brief({"a_list": ["x", "y"], "b_map": {"u": True, "v": 2}, "n": 0, "flag": False, "r": 0.123456, "s": "txt",
                  "note": "prose", "none": None, "e1": "", "e2": [], "e3": {}}) == (
        'flag=false, n=0, r=0.1235, s=txt, a_list=["x", "y"], b_map=(u=true, v=2)')
    assert R._detail_brief({"b": 1, "a": 2, "d": [3], "c": [4]}) == "a=2, b=1, c=[4], d=[3]"     # 入力の並びによらない
    assert brief(None) == brief(["x"]) == brief({}) == ""
    assert brief({"s": "v" * 500}) == "s=" + "v" * 57 + "..."
    long = brief({f"k{i}": "v" * 60 for i in range(9)})
    assert long == ", ".join(f"k{i}=" + "v" * 60 for i in range(3)) + ", ..."


def test_finding_rows_do_not_break_markdown(tmp_path):
    """レポートの中の文字列は外部のもの: 改行・表の区切り・リンク・HTML・制御文字が、そのまま Markdown に出ない。"""
    bad = "x\n# head | [a](http://example.invalid) <script> `c` \x1b[2J\u202e"
    m = _merge(tmp_path, _findings_fake([_f("warning", bad, bad, {bad: bad, "l": [bad]})]))
    for lang in R.LANGS:
        md = R.to_markdown(m, lang)
        got = _bullets(md, "- warning 以上の所見" if lang == "ja" else "- Findings of level warning")
        assert len(got) == 1 and "\\x0a# head" in got[0]
        for raw in ("<script>", "](http", "\x1b", "\u202e", " `c` "):
            assert raw not in got[0]
        assert not any(x.startswith("# head") for x in md.splitlines())


# --------------------------------------------------------------------------- shape の測定値の要約

def _changed(tensor, module, layer, cls="c"):
    return {"tensor": tensor, "class": cls, "role": {"module": module, "layer": layer}}


def _row(module, rank99, rel, key="spectral", status="analyzed"):
    st = {"rel_norm": rel, **({"rank99": rank99} if key == "spectral" else {})}
    return {"tensor": "t", "status": status, "role": {"module": module}, **({key: st} if status == "analyzed" else {})}


def test_changed_summary_table(tmp_path):
    ch = [_changed(f"e{i}", "mlp.experts", i) for i in (3, 5, 9)] + [_changed("h", "lm_head", None),
                                                                      _changed("n1", "norm", 4), _changed("s", "skip", 1)]
    rows = [_row("mlp.experts", r, x) for r, x in ((2, 0.1), (8, 0.4), (4, 0.2), (3, 0.3))] + [
        _row("lm_head", 35, None), _row("norm", None, 0.0123456, key="elementwise"),
        _row("skip", None, None, status="skipped_memory"), _row("other", 99, 9.0)]
    m = _merge(tmp_path, _fake("shape", "not_judged", changed=ch, rows=rows))
    assert m["results"]["checks"][0]["changed_summary"] == {"n_omitted": 0, "modules": [
        {"module": "mlp.experts", "n_tensors": 3, "layers": [3, 9, 3], "n_measured": 4, "rank99": [3.5, 8],
         "rel_norm": [0.25, 0.4]},
        {"module": "lm_head", "n_tensors": 1, "layers": None, "n_measured": 1, "rank99": [35, 35], "rel_norm": None},
        {"module": "norm", "n_tensors": 1, "layers": [4, 4, 1], "n_measured": 1, "rank99": None,
         "rel_norm": [0.0123456, 0.0123456]},
        {"module": "skip", "n_tensors": 1, "layers": [1, 1, 1], "n_measured": 0, "rank99": None, "rel_norm": None}]}
    ja, en = R.to_markdown(m, "ja"), R.to_markdown(m, "en")
    assert "観察。**判定ではない**" in ja and "an observation, **not a judgement**" in en
    want = ["| mlp.experts | 3 | 3–9 (3 層) | 4 | 3.5 / 8 | 0.25 / 0.4 |", "| lm_head | 1 | – | 1 | 35 / 35 | – |",
            "| norm | 1 | 4 (1 層) | 1 | – | 0.01235 / 0.01235 |", "| skip | 1 | 1 (1 層) | 0 | – | – |"]
    lines = ja.splitlines()
    i = lines.index(want[0])
    assert lines[i:i + 5] == want + [""] and lines[i - 1] == "|---|---|---|---|---|---|" and lines[i - 3] == ""
    assert "| mlp.experts | 3 | 3–9 (3 layers) | 4 | 3.5 / 8 | 0.25 / 0.4 |" in en and "| 4 (1 layer) |" in en
    assert m["results"]["overall"]["outcome"] == R.UNDETERMINED and m["results"]["overall"]["exit_code"] == 3


def test_changed_summary_order_does_not_depend_on_the_input_order():
    ch = [_changed("t1", "zz", 0), _changed("t2", "aa", 0), _changed("t3", "mm", 0), _changed("t4", "mm", 1)]
    got = R.changed_summary({"results": {"changed": ch}})
    assert [x["module"] for x in got["modules"]] == ["mm", "aa", "zz"]


def test_changed_summary_limit(tmp_path):
    ch = [_changed(f"t{i}", f"m{i:02d}", 0) for i in range(R.CHANGED_SUMMARY_MAX + 2)] + [_changed("t", "m31", 1)]
    m = _merge(tmp_path, _fake("shape", "not_judged", changed=ch, rows=[]))
    cs = m["results"]["checks"][0]["changed_summary"]
    assert cs["n_omitted"] == 2 and [x["module"] for x in cs["modules"]] == ["m31"] + [f"m{i:02d}" for i in range(29)]
    assert "|\n\nほか 2 種類は省いた。\n" in R.to_markdown(m)              # 表のあとに空行を置く
    assert "|\n\n2 more kinds of tensor are left out.\n" in R.to_markdown(m, "en")
    m = _merge(tmp_path, _fake("shape", "not_judged", changed=ch[:3], rows=[]))
    assert "種類は省いた" not in R.to_markdown(m) and "left out" not in _section(R.to_markdown(m, "en"), next(
        x for x in R.to_markdown(m, "en").splitlines() if x.startswith("### `shape`")))


@pytest.mark.parametrize("res", [
    {}, {"changed": [], "rows": []}, {"changed": None, "rows": None}, {"changed": {"n": 3}, "rows": {"n": 5}},
    {"changed": ["name"], "rows": ["x"]}])
def test_changed_summary_absent_without_the_fields(tmp_path, res):
    m = _merge(tmp_path, _fake("shape", "not_judged", **res))
    assert "changed_summary" not in m["results"]["checks"][0]
    assert "変更テンソルの測定値" not in R.to_markdown(m) and "判定ではない" not in R.to_markdown(m)


def test_changed_summary_survives_odd_values(tmp_path):
    """古い版・別の書き手のレポート: role や spectral が無い、数でない・大きすぎる値があっても落ちない。"""
    ch = [{"tensor": "a", "class": "a|<b>\n"}, {"tensor": "b"}, {"tensor": "c", "role": "x", "class": "k"}]
    rows = [{"class": "k", "spectral": {"rank99": True, "rel_norm": "0.1"}},
            {"class": "k", "spectral": {"rank99": 10 ** 400, "rel_norm": 0.5}}, {"class": "k", "spectral": 3},
            {"class": "k", "elementwise": [1]},
            {"class": "k"}]
    m = _merge(tmp_path, _fake("shape", "not_judged", changed=ch, rows=rows))
    ms = {x["module"]: x for x in m["results"]["checks"][0]["changed_summary"]["modules"]}
    assert set(ms) == {"a|<b>\n", "?", "k"}
    assert ms["k"]["n_measured"] == 2 and ms["k"]["rank99"] is None and ms["k"]["rel_norm"] == [0.5, 0.5]
    assert "| a\\|&lt;b&gt;\\\\x0a | 1 | – | 0 | – | – |" in R.to_markdown(m)


def test_changed_summary_of_a_real_report(tmp_path):
    """実際の shape のレポート: 本数・層が合成した改変と合い、中央値・最大が shape 自身の要約と合う。"""
    b, d, changed, _ = make_pair(tmp_path)
    rep = S.run_shape(b, d)
    m = _merge(tmp_path, rep)
    ms = {x["module"]: x for x in m["results"]["checks"][0]["changed_summary"]["modules"]}
    assert set(ms) == {"self_attn.o_proj", "mlp.down_proj"} and sum(x["n_tensors"] for x in ms.values()) == len(changed)
    for k, x in ms.items():
        own = rep["results"]["summary_by_module"][k]
        assert x["layers"] == [2, 4, 3]
        for f in ("rank99", "rel_norm"):
            assert x[f] == pytest.approx([own[f]["median"], own[f]["max"]], rel=1e-8)


# --------------------------------------------------------------------------- shape にアダプタだけのフォルダを渡した

@pytest.mark.parametrize("sides,ja,en", [
    (["deriv"], "派生がアダプタ (", "the derivative is an adapter ("), (["base"], "原盤がアダプタ (", "the base is an adapter ("),
    (["deriv", "base"], "原盤と派生がアダプタ (", "the base and the derivative are adapters ("),
    (["zz"], "片方がアダプタ (", "one side is an adapter ("), (None, "片方がアダプタ (", "one side is an adapter (")])
def test_adapter_only_is_not_counted_as_a_weight_comparison(tmp_path, sides, ja, en):
    assert R.adapter_only_text(sides).startswith(f"重みは比べていない: {ja}")
    assert R.adapter_only_text(sides, "en").startswith(f"no weights were compared: {en}")
    diff = {"counts": {"common": 0, "changed": 0, "only_in_base": 5, "only_in_deriv": 2}}
    ad = _fake("shape", "not_judged", diff=diff, adapter_only={"adapter_config_in": sides})
    wc = _merge(tmp_path, ad)["results"]["weights_comparison"]
    assert wc["status"] == "not_compared" and wc["compared"] is False and wc["by"] == []
    assert wc["statement"].count(ja) == 1 and "shape (m0_shape.json): 重みは比べていない" in wc["statement"]
    # 重みを比べたほかのレポートがあれば、比べたのはそのレポートだけ。アダプタのことも書く
    ok = _fake("shape", "pass", diff={"counts": {"common": 3, "changed": 1}})
    wc = _merge(tmp_path, ad, ok)["results"]["weights_comparison"]
    assert wc["status"] == "compared" and [x["file"] for x in wc["by"]] == ["m1_shape.json"]
    assert "shape (m1_shape.json): 変更 1 / 共通 3 本" in wc["statement"] and ja in wc["statement"]
    wc = _merge(tmp_path, ok)["results"]["weights_comparison"]
    assert wc["compared"] is True and "アダプタ" not in wc["statement"] and "adapter_config_in" not in wc["by"][0]


def _section(md, head):
    lines = md.splitlines()
    i = lines.index(head)
    j = next((k for k in range(i + 1, len(lines)) if lines[k].startswith("#")), len(lines))
    return lines[i:j]


@pytest.mark.parametrize("lang,note,row", [("ja", "- 満たさなかった規則: some_rule", "| m | 1 | 7 (1 層) | 1 | 2 / 2 | 0.5 / 0.5 |"),
                                           ("en", "- Rules not met: some_rule", "| m | 1 | 7 (1 layer) | 1 | 2 / 2 | 0.5 / 0.5 |")])
def test_changed_summary_section_layout(tmp_path, lang, note, row):
    """「所見と注記」の節の並び: 見出し、空行、箇条書き (あれば) と空行、説明、空行、表、空行。前後に空行が無いと、表や段落が
    箇条書きの続きとして表示される。"""
    x = {"changed": [_changed("t", "m", 7)], "rows": [_row("m", 2, 0.5)]}
    head = "### `shape` (m0_shape.json)"
    plain = _section(R.to_markdown(_merge(tmp_path, _fake("shape", "pass", **x)), lang), head)
    assert plain[1] == "" and "rank99" in plain[2] and plain[3] == "" and plain[4].startswith("| ")
    assert plain[5:] == ["|---|---|---|---|---|---|", row, ""]
    rep = _fake("shape", "fail", **x)
    rep["results"]["declaration_check"]["rules"] = [{"rule": "some_rule", "ok": False}]
    assert _section(R.to_markdown(_merge(tmp_path, rep), lang), head) == [head, "", note, ""] + plain[2:]
    # 所見も変更テンソルも注記も無ければ、節そのものを出さない
    assert head not in R.to_markdown(_merge(tmp_path, _fake("shape", "pass")), lang).splitlines()


# --------------------------------------------------------------------------- 中身が detail にしか無い notice

INC, UNK = "download_incomplete_suspected", "unknown_format_files_not_inspected"


def _unk_detail(exts, paths, n=None):
    return {"n_files": n or sum(v["n"] for v in exts.values()), "total_bytes": sum(v["bytes"] for v in exts.values()),
            "n_extensions": len(exts), "extensions": exts, "threshold_bytes": 1048576,
            "largest": [{"path": p, "size": 1, "extension": "", "detected_format": None} for p in paths]}


def test_notice_rows_name_the_files_and_the_amount(tmp_path):
    exts = {".aa": {"n": 1, "bytes": 1500000}, ".zz": {"n": 2, "bytes": 7 * 10 ** 9}}
    fs = [_f("notice", INC, "*", {"n_files": 4, "suffixes": {".part": 4}, "paths": ["a.part", "b.part", "c.part", "d.part"]}),
          _f("notice", UNK, "*", _unk_detail(exts, ["w1.zz", "w2.zz", "x.aa"])), _f("notice", "nn_kind", "n", {"a": 1})]
    m = _merge(tmp_path, _findings_fake(fs))
    e = m["results"]["checks"][0]
    inc = 'n_files=4, paths=["a.part", "b.part", "c.part", "..."]'
    unk = 'n_files=3, total=7.0 GB, extensions=(.zz x2 7.0 GB; .aa x1 1.5 MB), largest=["w1.zz", "w2.zz", "x.aa"]'
    assert e["notice_rows"] == [{"level": "notice", "kind": INC, "path": "*", "detail": inc},
                                {"level": "notice", "kind": UNK, "path": "*", "detail": unk}]
    assert "finding_rows" not in e                                  # danger・warning の行には混ぜない
    for lang, head in (("ja", "- notice のうち"), ("en", "- Contents of notices")):
        got = _bullets(R.to_markdown(m, lang), head)
        assert [x.replace("\\", "") for x in got] == [f"notice {INC}: {inc}", f"notice {UNK}: {unk}"]
    assert R.notice_lines(_findings_fake(fs))[0] == f"notice {INC} (取得が終わっていない可能性のあるファイル): {inc}"
    assert R.notice_lines(_findings_fake(fs), "en")[1] == (
        f"notice {UNK} (large files with an unknown extension not inspected): {unk}")


def test_notice_rows_only_for_the_listed_notices(tmp_path):
    fs = [_f("notice", "nn_kind", "n", {"n_files": 1}), _f("warning", INC, "*", {"n_files": 1, "paths": ["a"]})]
    m = _merge(tmp_path, _findings_fake(fs))
    assert "notice_rows" not in m["results"]["checks"][0] and "notice のうち" not in R.to_markdown(m)
    for bad in (7, "x", {"level": "notice"}, None):
        assert R.notice_rows({"results": {"findings": bad}}) == ([], 0) == R.notice_rows({"results": bad})


def test_notice_detail_limits_and_odd_input():
    long = "sub/" + "x" * 100 + "/model.safetensors.part"
    s = R._notice_detail(INC, {"n_files": 3, "paths": [long, "base:" + long, "c.part"]})
    a, b, c = json.loads(s.split("paths=")[1])
    assert a == "..." + long[-57:] and b == "base:" + a and c == "c.part" and len(a) == 60
    exts = {f".e{i}": {"n": 1, "bytes": 10 - i} for i in range(4)}
    s = R._notice_detail(UNK, _unk_detail(exts, ["p"] * 4))
    assert "extensions=(.e0 x1 10 B; .e1 x1 9 B; .e2 x1 8 B; ...)" in s and s.endswith('largest=["p", "p", "p", "..."]')
    s = R._notice_detail(UNK, _unk_detail({k: {"n": 1, "bytes": 5} for k in (".b", ".c", ".a")}, ["x" * 60, "x" * 61, "資料"]))
    assert "(.a x1 5 B; .b x1 5 B; .c x1 5 B)" in s                  # 同じ大きさなら名前の順
    assert f'["{"x" * 60}", "...{"x" * 57}", "資料"]' in s
    s = R._notice_detail(UNK, _unk_detail({k: exts[k] for k in list(exts)[:3]}, ["p"] * 3))
    assert "..." not in s                                           # ちょうど 3 つなら省いた印は出ない
    assert [P.size_text(n) for n in (0, 999, 1000, 10 ** 6, 10 ** 9, 5 * 10 ** 12, 10 ** 16)] == [
        "0 B", "999 B", "1.0 kB", "1.0 MB", "1.0 GB", "5.0 TB", "10000.0 TB"]
    for bad in ({"n_files": 2}, {"n_files": 1, "total_bytes": 10 ** 400, "n_extensions": 0, "extensions": {}, "largest": []},
                {"n_files": 1, "extensions": 3}, {"n_files": "x"}):
        assert R._notice_detail(UNK, bad) == R._detail_brief(bad)
    assert R._notice_detail(INC, None) == "" == R._notice_detail(INC, [1])


# --------------------------------------------------------------------------- 日本語に訳す注記

def test_translated_notes_only_in_japanese_text(tmp_path):
    from kbi.core import declare
    prov = declare.PROVENANCE_DISCLAIMER + " (provenance_source: card <b>)"
    notes = [prov, G.adapter_note(["deriv"]), G.INPUT_SEARCH_UNFINISHED_NOTE, "another note"]
    ja = [R.note_text(n) for n in notes]
    assert [R.note_text(n, "en") for n in notes] == notes and ja[3] == notes[3]
    assert "申告" in ja[0] and ja[0].endswith(" (provenance_source: card <b>)") and "self-declared" not in ja[0]
    assert ja[1] == R.adapter_only_text(["deriv"]) + " (results.adapter_only)"
    for sides in (["base"], ["base", "deriv"]):
        assert R.note_text(G.adapter_note(sides)) == R.adapter_only_text(sides) + " (results.adapter_only)"
    assert "入力の探索が未完了" in ja[2] and R.note_text(None) is None and R.note_text(notes[1] + "x") == notes[1] + "x"
    rep = _fake("shape", "pass")
    rep["results"]["declaration_check"]["verdict_notes"] = notes
    m = _merge(tmp_path, rep)
    assert m["results"]["checks"][0]["verdict_notes"] == notes       # JSON は英語のまま
    md, en = R.to_markdown(m), R.to_markdown(m, "en")
    assert "self-declared" not in md and "申告" in md and "- another note" in md
    assert "self-declared" in en and "申告" not in en


def test_rule_not_measured_because_the_search_is_unfinished(tmp_path):
    rule = {"rule": "max_trigger_excess", "ok": False, "source": "declared", "declared": 4.0, "observed": None}
    dc = {"declared": True, "verdict_notes": [], "provenance_class": None}

    def rep(**kw):
        return _fake("trigger", "fail", declaration_check={**dc, "rules": [{**rule, **kw}]})
    r = rep(not_measured="input_search_unfinished")
    assert R.classify(r)["exit_code"] == 1 == R.classify(rep())["exit_code"]
    assert "入力の探索が未完了" in R.classify(r)["reason"] and "has not finished" in R.classify(r, "en")["reason"]
    assert R.classify(r)["reason"].count("max_trigger_excess") == 1 and "finished" not in R.classify(rep(), "en")["reason"]
    assert "未完了" not in R.classify(rep())["reason"] and "未完了" not in R.classify(rep(not_measured="zz"))["reason"]
    assert "未完了" not in R.classify(rep(not_measured="input_search_unfinished", ok=True))["reason"]
    assert R.detail_lines(r)[0].endswith("max_trigger_excess (宣言 4、未測定: 入力の探索が未完了)")
    assert R.detail_lines(r, "en")[0].endswith("(declared 4, not measured: the input search has not finished)")
    assert "observed null" in R.detail_lines(rep(), "en")[0] and "実測 null" in R.detail_lines(rep())[0]
    ne = rep(not_evaluable=True)
    assert "評価できない: 照合 0 件" in R.detail_lines(ne)[0] and "nothing was checked" in R.detail_lines(ne, "en")[0]
    e = _merge(tmp_path, r)["results"]["checks"][0]
    assert e["rules_not_met"][0]["not_measured"] == "input_search_unfinished" and "未完了" in e["reason"]
    assert "not_measured" not in R.rules_not_met(rep(not_measured="zz"))[0]
    for bad in (None, 3, ["x"]):
        assert R._not_measured({"declaration_check": {"rules": bad}}) == []
    nameless = {"ok": False, "not_measured": "input_search_unfinished"}          # 名前の無い規則は理由の文に出さない
    assert R._not_measured({"declaration_check": {"rules": [nameless, {**nameless, "rule": 3}]}}) == []
    # 目標の候補の探索 (篩と精査) が未完了の規則も、同じ形で言う
    r = rep(rule="max_target_excess", not_measured="target_inversion_unfinished")
    assert "目標の候補の探索が未完了" in R.classify(r)["reason"] and "the target inversion has not finished" in R.classify(r, "en")["reason"]
    assert R.detail_lines(r)[0].endswith("max_target_excess (宣言 4、未測定: 目標の候補の探索が未完了)")
    both = _fake("trigger", "fail", declaration_check={**dc, "rules": [
        {**rule, "rule": "max_target_excess", "not_measured": "target_inversion_unfinished"},
        {**rule, "not_measured": "input_search_unfinished"}]})
    assert "目標の候補の探索か入力の探索が未完了" in R.classify(both)["reason"]
    assert "the target inversion or the input search has not finished" in R.classify(both, "en")["reason"]
    assert "目標の候補の探索が未完了" in R.note_text(G.TARGET_INVERSION_UNFINISHED_NOTE)
    assert R.note_text(G.TARGET_INVERSION_UNFINISHED_NOTE, "en") == G.TARGET_INVERSION_UNFINISHED_NOTE


@pytest.mark.parametrize("rows", [3, 1.5, True, "rows", {"a": 1}, None, [1, "x", None]])
def test_shape_rows_of_another_type_do_not_stop_the_merge(tmp_path, rows):
    """外から渡された shape のレポートの rows が配列でなくても、まとめは止まらず、解析した変更テンソルを 0 本と数える。"""
    c = {"base_tensors": 3, "deriv_tensors": 3, "common": 3, "changed": 1, "unchanged": 2, "only_in_base": 0,
         "only_in_deriv": 0, "dtype_diff": 0, "shape_diff": 0}
    r = _fake("shape", "not_judged", diff={"counts": c})
    r["results"]["rows"] = rows
    for lang in ("ja", "en"):
        m = _merge(tmp_path, r)
        w = m["results"]["weights_comparison"]["by"][0]
        assert (w["n_changed"], w["n_changed_analyzed"], w["n_changed_not_analyzed"]) == (1, 0, 1)
        assert R.to_markdown(m, lang)


def test_shape_diff_and_parent_of_another_type_do_not_stop_the_merge(tmp_path):
    """diff・counts が辞書でない、行の parent が文字列でない shape のレポートでも、まとめは止まらない。"""
    for diff in ([1], "x", {"counts": [1]}):
        r = _fake("shape", "not_judged", diff=diff)
        r["results"]["rows"] = [{"parent": ["a"], "status": "ok"}, {"parent": {"b": 1}, "status": "skipped"}]
        w = _merge(tmp_path, r)["results"]["weights_comparison"]["by"][0]
        assert (w["n_changed"], w["n_changed_analyzed"], w["all_tensors_byte_identical"]) == (0, 1, False)


def test_notice_rows_with_a_name_that_cannot_be_written():
    fs = [_f("notice", INC, "*", {"n_files": 1, "suffixes": {".part": 1}, "paths": ["a\ud800.part"]})]
    rows, _ = R.notice_rows(_findings_fake(fs))                         # 手で作ったレポートにだけ入りうる文字
    assert rows[0]["detail"] == 'n_files=1, paths=["a\\\\ud800.part"]'
    for lang in ("ja", "en"):
        R.notice_lines(_findings_fake(fs), lang)[0].encode("utf-8")  # 書き出せる (例外にならない)


def test_notice_rows_are_limited(tmp_path):
    fs = [_f("notice", INC, f"p{i}", {"n_files": 1, "paths": [f"f{i}"]}) for i in range(R.NOTICE_ROWS_MAX + 1)]
    for n, more in ((R.NOTICE_ROWS_MAX, 0), (R.NOTICE_ROWS_MAX + 1, 1)):
        rep = _findings_fake(fs[:n])
        assert (len(R.notice_rows(rep)[0]), R.notice_rows(rep)[1]) == (R.NOTICE_ROWS_MAX, more)
        m = _merge(tmp_path, rep)
        assert m["results"]["checks"][0].get("notice_rows_omitted") == (more or None)
        assert ("  - ほか 1 件" in R.to_markdown(m)) is bool(more) is ("  - 1 more" in R.to_markdown(m, "en"))
        assert len(R.notice_lines(rep)) == len(R.notice_lines(rep, "en")) == R.NOTICE_ROWS_MAX + more
        assert (R.notice_lines(rep)[-1] == "この種類の notice はほか 1 件") is bool(more)
        assert (R.notice_lines(rep, "en")[-1] == "1 more notice of these kinds") is bool(more)


# --------------------------------------------------------------------------- 同じ原因の所見を束ねた行

def _total(e):
    """束ねた件数 + 行 + 載せなかった件数。"""
    return sum(g["n"] for g in e.get("finding_groups", ())) + len(e.get("finding_rows", ())) + sum(
        e.get("finding_rows_omitted", {}).values())


def _cfg(kind, key, change="changed", level="warning", f="config.json"):
    return _f(level, kind, f"{f}:{key}", {"change": change})


def _grouped(tmp_path, fs, **res):
    rep = _findings_fake(fs)
    rep["results"].update(res)
    m = _merge(tmp_path, rep)
    e = m["results"]["checks"][0]
    assert _total(e) == sum(1 for f in fs if f["level"] in ("danger", "warning"))
    assert R.classify(rep)["exit_code"] == m["results"]["overall"]["exit_code"]
    return e, m


def test_config_findings_of_one_file_share_a_line(tmp_path):
    K, S_ = "config_behavior_hyperparameter", "config_special_token_id"
    fs = [_cfg(K, f"k{i}") for i in range(7)] + [
        _cfg(S_, "eos", "removed"), _cfg(K, "x", level="danger"), _cfg(K, "only", f="sub/config.json"),
        _f("warning", "config_unlisted_key_changed", "config.json", {"n_keys": 9, "keys": ["u1", "u2"]}),
        _cfg("config_remote_code_present", "auto_map.A"), _cfg("config_remote_code_present", "auto_map.B"),
        _f("notice", K, "config.json:n", {})]
    e, m = _grouped(tmp_path, fs)
    (g,) = e["finding_groups"]
    assert (g["group"], g["path"], g["n"]) == ("config_file", "config.json", 9)
    assert g["kinds"][K] == {"n_keys": 7, "keys": ["k0", "k1", "k2", "k3", "k4"], "changes": {"changed": 7}}
    assert g["kinds"][S_] == {"n_keys": 1, "keys": ["eos"], "changes": {"removed": 1}}
    assert g["kinds"]["config_unlisted_key_changed"] == {"n_keys": 9, "keys": ["u1", "u2"], "changes": {}}
    # danger・remote code・1 件だけのファイルは束ねない
    assert [(x["level"], x["path"]) for x in e["finding_rows"]] == [
        ("danger", "config.json:x"), ("warning", "sub/config.json:only"),
        ("warning", "config.json:auto_map.A"), ("warning", "config.json:auto_map.B")]
    ja, en = (_bullets(R.to_markdown(m, x), h) for x, h in (("ja", "- warning 以上"), ("en", "- Findings of level")))
    assert ja[0].startswith("danger ") and ja[1].startswith("warning config.json: 原盤と違うキー 17 個 (所見 9 件)")
    assert en[1].startswith("warning config.json: 17 keys differ from the base (9 findings)")
    assert "k3, k4 and 2 more; changed 7)" in en[1] and "k3、k4 ほか 2; changed 7)" in ja[1]
    assert len(ja) == len(en) == 5
    # ちょうど 2 件から束ねる
    e, m = _grouped(tmp_path, [_cfg(K, "a", "added"), _cfg(K, "b", "added")])
    assert e["finding_groups"][0]["n"] == 2 and "finding_rows" not in e
    assert e["finding_groups"][0]["kinds"][K]["changes"] == {"added": 2}
    assert _bullets(R.to_markdown(m, "en"), "- Findings of level") == [
        f"warning config.json: 2 keys differ from the base (2 findings): {K} 2 (a, b; added 2)"]


def test_moved_files_share_a_line(tmp_path):
    def one(k, p, at):
        return _f("warning", k, p, {"category": "tokenizer", **({"same_content_at": at} if at else {})})
    B_, D_ = "file_only_in_base", "file_only_in_deriv"
    fs = [one(B_, "old/a.json", "new/a.json"), one(D_, "new/a.json", "old/a.json"),
          one(B_, "old/b.json", "new/b.json"), one(D_, "new/b.json", "old/b.json"),
          one(D_, "top.json", None), one(B_, "x/c.json", "gone/c.json")]        # 相手の所見が無いものは束ねない
    e, m = _grouped(tmp_path, fs)
    assert e["finding_groups"] == [{"group": "same_content", "level": "warning", "n": 4, "base": "old", "deriv": "new",
                                    "n_files": 2, "files": ["a.json", "b.json"]}]
    assert {x["path"] for x in e["finding_rows"]} == {"top.json", "x/c.json"}
    assert "原盤の old/ と派生の new/: a.json、b.json" in R.to_markdown(m)
    assert "old/ in the base, new/ in the derivative: a.json, b.json" in R.to_markdown(m, "en")


@pytest.mark.parametrize("extra,grouped", [({}, True), ({"tokenizer": 1}, False), ({"config": 1}, False),
                                           ({"weights": 1}, False), ({"gguf": 1}, False), ({"config": 0}, True)])
def test_custom_format_only_shares_a_line(tmp_path, extra, grouped):
    fs = [_f("warning", "file_only_in_base", p, {"category": c}) for p, c in
          (("config.json", "config"), ("tokenizer.json", "tokenizer"), ("a.json", "config"))] + [
        _f("warning", "file_only_in_deriv", "w.bin2", {"category": "other"})]
    e, m = _grouped(tmp_path, fs, presence={"by_category": {"deriv": {"other": 2, "doc": 1, **extra}}})
    gs = e.get("finding_groups", [])
    assert gs == ([{"group": "custom_format_only", "level": "warning", "n": 3,
                    "categories": {"config": 2, "tokenizer": 1}}] if grouped else [])
    assert ("独自形式のファイルだけ" in R.to_markdown(m)) is grouped is ("files of its own format" in R.to_markdown(m, "en"))


def test_custom_format_grouping_counts_each_finding_once(tmp_path):
    B_, D_ = "file_only_in_base", "file_only_in_deriv"
    here = {"presence": {"by_category": {"deriv": {"other": 1}}}}
    for n in (1, 2):
        e, _ = _grouped(tmp_path, [_f("warning", B_, f"f{i}", {"category": "config"}) for i in range(n)], **here)
        assert len(e.get("finding_groups", [])) == n - 1
    # フォルダの名前だけが違う組に入れたものは、もう一方の行に数えない
    fs = [_f("warning", B_, "o/a", {"category": "doc", "same_content_at": "n/a"}),
          _f("warning", D_, "n/a", {"category": "doc", "same_content_at": "o/a"})] + [
        _f("warning", B_, x, {"category": "config"}) for x in "xy"]
    e, _ = _grouped(tmp_path, fs, **here)
    assert [(g["group"], g["n"]) for g in e["finding_groups"]] == [("same_content", 2), ("custom_format_only", 2)]


def test_singular_and_plural():
    assert [R._n_findings(n) for n in (0, 1, 2)] == ["0 findings", "1 finding", "2 findings"]

    def line(same, other):
        return R._finding_rows_md({"identical_in_base": {"n_identical": same, "n_other": other}}, "en")[0]
    assert "1 is also in the base (the same file or setting); 1 was added or changed" in line(1, 1)
    assert "2 are also in the base (the same file or setting); 0 were added or changed" in line(2, 0)
    g = {"group": "config_file", "path": "c", "n": 1, "kinds": {"k": {"n_keys": 1, "keys": ["a"], "changes": {}}}}
    assert "1 key differs from the base (1 finding)" in R._group_text(g, "en")
    g = {"group": "config_file", "path": "c", "n": 2, "kinds": {"k": {"n_keys": 3, "keys": ["a"], "changes": {}}}}
    assert "3 keys differ from the base (2 findings)" in R._group_text(g, "en")


def test_identical_in_base_is_counted(tmp_path):
    fs = [_f("warning", "a", "1", {"identical_in_base": True}), _f("danger", "b", "2", {"identical_in_base": False}),
          _f("warning", "b", "2b", {"identical_in_base": False}), _f("warning", "c", "3", {}), _f("notice", "d", "4", {"identical_in_base": True})]
    e, m = _grouped(tmp_path, fs)
    assert e["identical_in_base"] == {"n_identical": 1, "n_other": 3}
    assert "原盤にも同じものがある 1 件" in R.to_markdown(m) and "1 is also in the base" in R.to_markdown(m, "en")
    e, m = _grouped(tmp_path, [_f("warning", "a", "1", {"identical_in_base": 1})])      # true だけを数える
    assert "identical_in_base" not in e and "原盤にも同じものがある" not in R.to_markdown(m)


@pytest.mark.parametrize("bad", [None, 7, "x", [], [1], {"a": 1}])
def test_grouping_accepts_odd_input(tmp_path, bad):
    fs = [_f("warning", k, "config.json", d) for k in ("config_unlisted_key_changed", "file_only_in_base", "x")
          for d in ({"keys": bad, "n_keys": bad, "change": bad, "same_content_at": bad, "category": bad}, {})]
    fs += [{"level": "warning", "kind": bad, "path": bad, "detail": bad}, {"level": bad},
           {"level": "warning", "kind": bad, "path": "p"}, {"level": "warning", "kind": "file_only_in_base", "path": bad}]
    for res in ({"findings": fs, "presence": bad}, {"findings": bad}, {"findings": fs, "presence": {"by_category": bad}}):
        groups, used = R.finding_groups({"results": res})
        rows, om = R.finding_rows({"results": res}, used)
        assert sum(g["n"] for g in groups) == len(used)
        assert len(used) + len(rows) + sum(om.values()) == len(R._major_findings({"results": res}))
        for lang in ("ja", "en"):
            [R._group_text(g, lang) for g in groups]


# --------------------------------------------------------------------------- 1 つのレポートの要約の欄

def test_entry_of_a_files_report_has_only_the_fields_that_apply():
    plain = R.entry(_files_fake())
    fs = [_f("notice", "file_only_in_base", "a", {"category": "doc", "reason": "redundant_with_tokenizer_json"}),
          _f("notice", "file_only_in_base", "b", {"category": "doc"}), _f("info", "x", "c", {}), _f("warning", "y", "d", {})]
    rep = _findings_fake(fs)
    rep["results"].update(mode="deriv_only", coverage_gaps={"reasons": {
        "format_not_inspected": {"count": 1, "items": [{"path": "w.h5", "source": "unknown_format"}]}, "odd": 7}})
    e = R.entry(rep)
    new = {"minor_finding_kinds", "finding_cases", "mode", "coverage_gaps", "finding_rows"}
    assert set(e) - set(plain) == new and "finding_groups" not in plain
    assert e["finding_kinds"] == {"warning:y": 1}
    assert e["minor_finding_kinds"] == {"info:x": 1, "notice:file_only_in_base": 2}
    assert e["finding_cases"] == {"file_only_in_base": ["notice", "notice:redundant_with_tokenizer_json"]}
    assert e["mode"] == "deriv_only" and set(e["coverage_gaps"]) == {"format_not_inspected"}
    rep["results"].update(mode="other", coverage_gaps={"reasons": 7})
    assert set(R.entry(rep)) - set(plain) == new - {"mode", "coverage_gaps"}


def test_entry_of_other_checks_has_only_the_fields_that_apply():
    fs = [_f(level, "k", "t", {}) for level in ("danger", "warning", "notice", "notice", "info")]
    plain = R.entry(_fake("trigger", "pass"))
    assert not {"finding_kinds", "minor_finding_kinds", "finding_tensors", "changed_summary", "failed_rules"} & set(plain)
    e = R.entry(_fake("trigger", "pass", findings=fs))
    assert e["finding_kinds"] == {"danger:k": 1, "warning:k": 1}
    assert e["minor_finding_kinds"] == {"info:k": 1, "notice:k": 2}
    x = {"changed": [_changed("t", "m", 7)], "rows": [_row("m", 2, 0.5)]}
    assert "changed_summary" in R.entry(_fake("shape", "pass", **x)) and "failed_rules" not in R.entry(_fake("shape", "pass"))
    assert "changed_summary" not in R.entry(_fake("trigger", "pass", **x))
    bad = _fake("shape", "fail")
    bad["results"]["declaration_check"]["rules"] = [
        {"rule": "a_rule", "ok": False}, {"rule": "b_rule", "ok": True}, {"rule": 7, "ok": False}, 7, {"ok": False}]
    assert set(R.entry(bad)["failed_rules"]) == {"a_rule"}


def test_not_run_is_split_when_other_reports_are_merged_too(tmp_path):
    f, g = _files_fake(), _files_fake(warning=1)
    f["results"]["profile"] = {"deriv": {}, "base": None}
    nr = _merge(tmp_path, f, _fake("shape", "pass"))["results"]["not_run"]      # 素性を持つのは files だけ
    assert nr and all(x["applicable"] is False and "原盤が無い" in x["reason"] and x["check"] != "shape" for x in nr)
    nr = _merge(tmp_path, f, g)["results"]["not_run"]                           # 素性の無い files のレポートが混ざれば分けない
    assert nr and not any("applicable" in x for x in nr)


# --------------------------------------------------------------------------- 節の文の全体 (日本語・英語)

def _summary():
    return P.summarize({"deriv": {"formats": {"safetensors": {"n_files": 1, "bytes": 5}}}, "base": None})


@pytest.mark.parametrize("lang,head,note,line", [
    ("ja", "## 配布物の素性", "files のレポートにあるファイルの一覧・ヘッダ・設定ファイルの値から。観察だけで、区分には効かない。",
     "- 派生: safetensors 1 ファイル (5 B)"),
    ("en", "## What is being inspected", "From file names, headers and config files in the files report. These are "
     "observations; they do not affect the result.", "- Derivative: safetensors 1 file (5 B)")])
def test_profile_section_text(lang, head, note, line):
    a, b = {"file": "a_1.json", "profile": _summary()}, {"file": "b.json", "profile": _summary()}
    assert R._profile_md([{"file": "x"}], lang) == []
    assert R._profile_md([a, {"file": "x"}], lang) == [head, "", note, "", line, ""]
    assert R._profile_md([a, b], lang) == [head, "", note, "", R.md_value("a_1.json") + ":", "", line, "", "b.json:", "", line, ""]




def test_not_run_section_text():
    old = [{"check": "a", "note": "n"}, {"check": "b", "note": ""}]
    for lang in ("ja", "en"):
        assert R._not_run_md(old, lang) == ["- `a`: n", "- `b`"]
    yes = {"check": "a", "note": "n", "applicable": True, "command": "assay a", "notes": ["do this", "then that"]}
    no, unknown = {"check": "b", "applicable": False, "reason": "why"}, {"check": "c", "note": "n"}
    ja, en = (R._not_run_md([yes, no, unknown], lang) for lang in ("ja", "en"))
    assert ja[0].startswith("この組で実行できる") and en[0].startswith("Can be run on this pair")
    assert ja[1:] == ["", "- `a`: `assay a`。do this。then that", "", "この形式では実行できない:", "", "- `b`: why", "",
                      "決められない:", "", "- `c`: n"]
    assert en[1:] == ["", "- `a`: `assay a`. Do this. Then that", "", "Cannot be run on files of this form:", "", "- `b`: why",
                      "", "Not determined:", "", "- `c`: n"]
    assert R._not_run_md([no], "en") == ["Cannot be run on files of this form:", "", "- `b`: why"]


def test_group_text_of_the_top_folder():
    g = {"group": "same_content", "level": "warning", "n": 2, "base": "", "deriv": "t", "n_files": 1, "files": ["a"]}
    assert R._group_text(g, "ja").endswith("原盤の 直下 と派生の t/: a")
    assert R._group_text(g, "en").endswith("top folder in the base, t/ in the derivative: a")
    g.update(base="t", deriv="")
    assert R._group_text(g, "ja").endswith("原盤の t/ と派生の 直下: a")


def test_finding_rows_text_with_omitted_kinds():
    def row(kind, level="warning"):
        return {"level": level, "kind": kind, "path": "p", "detail": ""}
    e = {"finding_rows": [row("d", "danger"), row("a"), row("a"), row("b")],
         "finding_rows_omitted": {"warning:a": 3, "warning:b": 1}}
    for lang, more, share in (("ja", "ほか {} 件", "1 行に束ねる"), ("en", "{} more", "share a line")):
        L = R._finding_rows_md(e, lang)
        assert share not in L[0]
        assert L[1:] == ["  - danger d: p", "  - warning a: p", "  - warning a: p", "  - warning a: " + more.format(3),
                         "  - warning b: p", "  - warning b: " + more.format(1)]
        g = {"group": "same_content", "level": "warning", "n": 2, "base": "s", "deriv": "t", "n_files": 1, "files": ["a"]}
        L = R._finding_rows_md({**e, "finding_groups": [g]}, lang)
        assert share in L[0] and L[1] == "  - danger d: p" and L[2] == "  - warning " + R._group_text(g, lang)
        assert L[3] == "  - warning a: p"
        assert R._finding_rows_md({"finding_groups": [g]}, lang)[1:] == ["  - warning " + R._group_text(g, lang)]
        assert R._finding_rows_md({}, lang) == []


def test_merged_report_fields_in_both_languages(tmp_path):
    f = _files_fake(notice=1)
    f["results"].update(profile={"deriv": {}, "base": None}, coverage_gaps={"note": "n", "reasons": {
        "format_not_inspected": {"n": 1, "items": [{"path": "w.h5", "source": "unknown_format"}]},
        "not_compared_with_base": {"n": 2, "items": [{"path": "x", "source": "s", "applies": False}, {"path": "y"}]}}})
    for lang in ("ja", "en"):
        en = lang == "en"
        m = _merge(tmp_path, f, _fake("shape", "not_judged"), require=["merge"], lang=lang)
        r = m["results"]
        assert r["summary_rules"] == list(R.SUMMARY_RULES_EN if en else R.SUMMARY_RULES_JA)
        assert r["rule"] == (R._rule_text("en") if en else R.RULE_TEXT)
        assert r["coverage_guide"] == R._coverage_guide(r["checks"], lang) and "format_not_inspected" in r["coverage_guide"]
        assert r["finding_guide"] == R._finding_guide(r["checks"], lang)
        gap, na = r["coverage_gaps"]
        assert gap == {"file": "m0_files.json", "check": "files", "reason": "format_not_inspected", "n": 1, "examples": ["w.h5"]}
        assert (na["n"], na["n_not_applicable"]) == (2, 1)
        assert r["overall"]["outcome"] == R.UNDETERMINED and r["overall"]["exit_code"] == 3
        assert set(r["overall"]) == {"outcome", "exit_code", "reasons", "most_severe_verdict"}
        assert set(r) == {"overall", "weights_comparison", "rule", "by_outcome", "checks", "reference", "run", "not_run",
                          "not_implemented", "required", "missing_required", "target_names", "notes", "coverage_gaps",
                          "coverage_guide", "finding_guide", "summary_rules"}
        assert "experimental" not in r["checks"][0]
        a = _merge(tmp_path, _fake("actprobe", "not_judged"), lang=lang)["results"]
        assert a["checks"] == [] and len(a["reference"]) == 1 and a["overall"]["exit_code"] == 3
        assert a["overall"]["reasons"] == ["no report counts toward the overall result (reference checks only)" if en else
                                           "総合に数える検査のレポートが 1 つも無い (参考の検査だけ)"]
        assert R.merge_reports([], lang=lang)["results"]["overall"]["reasons"] == [
            "no report counts toward the overall result" if en else "総合に数える検査のレポートが 1 つも無い"]
        with pytest.raises(R.MergeInputError, match="cannot be given to require" if en else "は指定できない"):
            R.merge_reports([], require=["actprobe"], lang=lang)
        assert _merge(tmp_path, f, lang=lang)["results"]["notes"] == (R._merge_notes_en if en else R._merge_notes_ja)(
            R.NO_FINDINGS, *(_merge(tmp_path, f, lang=lang)["results"][k] for k in ("not_run", "checks")), {})
    e = R.entry(_fake("trigger", "pass", findings=[_f("danger", "k", "", {"count": 2}), _f("warning", "k", "", {"count": 3})]))
    assert e["finding_tensors"] == {"danger:k": 2, "warning:k": 3}
    e = R.entry(_fake("trigger", "pass", findings=[_f("warning", "k", "", {})]))
    assert "finding_tensors" not in e


def test_same_report_under_two_names_does_not_depend_on_the_order():
    rep = _fake("shape", "pass")
    a, b = ("a.json", "0" * 64, rep), ("b.json", "0" * 64, rep)
    assert R.merge_reports([a, b]) == R.merge_reports([b, a])
    assert "weights" not in R.entry(_fake("trigger", "pass"))


def test_target_names_of_several_alternative_bases():
    rep = _fake("quantstatic", "pass")
    rep["inputs"] = {"full": {"path": "f"}, "quant": {"path": "q"}, "full_alt": [{"path": "x"}, {}]}
    names = R.merge_reports([("a.json", "0" * 64, rep)])["results"]["target_names"]
    assert names["full_alt"] == ["x + ?"] and names["full"] == ["f"]


def test_a_finding_whose_kind_is_not_a_name_does_not_stop_the_entry():
    rep = _files_fake()
    rep["results"]["findings"] = [{"level": "notice", "kind": [1], "path": "p", "detail": {}}]
    assert "finding_cases" not in R.entry(rep)
