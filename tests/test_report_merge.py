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
from kbi.core import determinism, json_schema


def _fake(check, verdict, **res):
    """最小の kbi.report/0.3 (validate_report を通る形)。検査の中身は持たない。"""
    sub = json_schema.REPORT_JSON_SCHEMA["$defs"].get(f"{check}.results", {"required": []})
    results = {k: None for k in sub["required"]}
    results.update({"verdict": verdict, "declaration_check": {"declared": verdict != "not_judged",
                                                              "not_judged_reason": res.pop("reason", None),
                                                              "verdict_notes": [],
                                                              "provenance_class": "self_measured"}})
    results.update(res)
    rep = {"schema": json_schema.SCHEMA_ID, "kbi_version": "0.1.0.dev0", "check": check,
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


def _merge(tmp, *reps, require=None):
    paths = [_write(tmp, f"m{i}_{r['check']}.json", r) for i, r in enumerate(reps)]
    return R.merge_reports(R.load_reports(paths), require=require)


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
    """(2026-11-26) files を --no-external (external=False) で実行したことが、まとめの JSON・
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
