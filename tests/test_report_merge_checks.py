"""判定資料のまとめ (kbi/reporting.py) の単体テストのうち、登録モジュールが足す検査に関わるもの。

未実施の一覧の順序、参考扱いの検査、測定のみの検査など。files・shape だけに関わる部分は tests/test_report_merge.py。
"""
import pytest

from kbi import reporting as R
from test_report_merge import _fake, _files_fake, _merge, _write


def test_overall_is_most_severe(tmp_path):
    def merged(*reps):
        paths = [_write(tmp_path, f"r{i}_{r['check']}.json", r) for i, r in enumerate(reps)]
        return R.merge_reports(R.load_reports(paths))["results"]["overall"]
    assert merged(_fake("shape", "pass"), _files_fake())["outcome"] == R.NO_FINDINGS
    assert merged(_fake("shape", "pass"), _fake("behavior", "not_judged"))["outcome"] == R.UNDETERMINED
    o = merged(_fake("shape", "fail"), _fake("behavior", "not_judged"), _files_fake())
    assert o["outcome"] == R.FINDINGS and o["exit_code"] == 1 and o["most_severe_verdict"] == "fail"
    assert merged(_fake("shape", "pass"), _files_fake(warning=2))["outcome"] == R.FINDINGS
    # files の verdict (常に not_judged) は宣言照合の verdict の比較に入れない
    assert merged(_fake("shape", "pass"), _files_fake())["most_severe_verdict"] == "pass"


def test_not_run_always_listed(tmp_path):
    p = _write(tmp_path, "shape.json", _fake("shape", "pass"))
    m = R.merge_reports(R.load_reports([p]))
    nr = [x["check"] for x in m["results"]["not_run"]]
    assert nr == ["files", "quantstatic", "quantcross", "behavior", "lens", "trigger",
                  "merge"]                                         # actprobe は参考扱い
    assert m["results"]["overall"]["outcome"] == R.NO_FINDINGS
    assert any("実施した検査の範囲だけ" in n for n in m["results"]["notes"])
    md = R.to_markdown(m)
    assert "実施していない検査" in md and "問題が無かったという意味ではない" in md
    # 総合のすぐ下に未実施の注意が出る
    lines = md.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith("- 総合:"))
    assert "実施していない検査がある" in lines[i + 1] and "--require" in lines[i + 1]
    assert "`merge`" in md                                         # 未実施の一覧に載る
    assert m["results"]["not_implemented"] == []
    m2 = R.merge_reports(R.load_reports([p]), require=["shape", "behavior"])
    assert m2["results"]["overall"]["outcome"] == R.UNDETERMINED
    assert m2["results"]["missing_required"] == ["behavior"]
    with pytest.raises(R.MergeInputError):
        R.merge_reports(R.load_reports([p]), require=["nosuch"])


def test_bytes_identical_and_order_independent(tmp_path):
    reps = [_fake("shape", "consistent_with_self_measurement"), _files_fake(warning=1, notice=1),
            _fake("behavior", "not_judged", reason="no declaration"), _fake("actprobe", "partial"),
            _fake("trigger", "pass")]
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


def test_mixed_targets_noted(tmp_path):
    a = _fake("shape", "pass")
    b = _fake("behavior", "pass")
    b["inputs"]["deriv"]["path"] = "other_model"
    m = R.merge_reports(R.load_reports([_write(tmp_path, "a.json", a), _write(tmp_path, "b.json", b)]))
    assert any("一致しない" in n for n in m["results"]["notes"])
    assert m["results"]["overall"]["outcome"] == R.NO_FINDINGS     # 注記だけで区分は変えない


def test_lens_self_check_does_not_count_as_lens(tmp_path):
    p = _write(tmp_path, "lens.json", _fake("lens", "not_judged"))
    m = R.merge_reports(R.load_reports([p]))
    assert "lens" in [x["check"] for x in m["results"]["not_run"]]
    assert m["results"]["checks"][0]["measurement_only"]


def test_actprobe_is_reference_only(tmp_path):
    """actprobe は参考欄にだけ載り、総合・実施した検査・未実施の一覧に入らない。"""
    m = _merge(tmp_path, _fake("actprobe", "fail"))
    r = m["results"]
    assert m["schema"] == "kbi.report_merge/0.4"
    assert r["overall"]["outcome"] == R.UNDETERMINED and r["overall"]["exit_code"] == 3
    assert r["checks"] == [] and "actprobe" not in r["run"]
    assert "actprobe" not in [x["check"] for x in r["not_run"]]
    assert [x["check"] for x in r["reference"]] == ["actprobe"]
    assert r["reference"][0]["verdict"] == "fail" and "0/6" in r["reference"][0]["note"]
    assert r["overall"]["most_severe_verdict"] is None
    assert m["inputs"][0]["counted"] is False
    md = R.to_markdown(m)
    assert "## 参考 (実験的な検査。総合に数えない)" in md and "0/6" in md
    assert "入力 1 件 (うち参考 1 件は総合に数えない)" in md
    # actprobe の fail は総合を所見ありにしない
    m2 = _merge(tmp_path, _fake("shape", "pass"), _fake("actprobe", "fail"))
    assert m2["results"]["overall"]["outcome"] == R.NO_FINDINGS
    assert m2["results"]["overall"]["most_severe_verdict"] == "pass"
    assert [e["check"] for e in m2["results"]["checks"]] == ["shape"]


def test_require_actprobe_rejected(tmp_path):
    with pytest.raises(R.MergeInputError, match="actprobe"):
        _merge(tmp_path, _fake("shape", "pass"), require=["actprobe"])
