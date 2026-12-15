"""「このレポートから言えないこと」と、まとめの「重みの比較」「要約するときの決まり」、quant static の知らない dtype と
量子化済みのフル精度側。

files は重みの値を読まない。files だけのレポート・まとめから「重みは同じ」と読まれないように、レポートに機械可読の
項目 (results.claim_limits) と固定の文を入れ、まとめの冒頭に重みを比べたかを独立の項目で出す。合成の小さな入力で確かめる。
"""
import json
import os

import numpy as np
import pytest

import _nvfp4_synth as NS
from _synth import bf16_round, make_pair, write_safetensors

from kbi import cli, reporting as R
from kbi.checks import files as F
from kbi.checks import quantstatic as QS
from kbi.checks import shape as S
from kbi.core import determinism

DECL = {"kbi_declaration": "0.1", "provenance": "independent",
        "provenance_source": "https://example.org/declaration.json",
        "changed": {"allow_any_scope": True}, "per_tensor": {"rank99_max": 64}}


def _write(tmp, name, rep):
    p = os.path.join(str(tmp), name)
    determinism.write_report(p, rep)
    return p


def _merge(tmp, *reps, lang="ja"):
    paths = [_write(tmp, f"{r['check'].replace('.', '_')}_{i}.json", r) for i, r in enumerate(reps)]
    return R.merge_reports(R.load_reports(paths, lang), lang=lang)


# --------------------------------------------------------------------------- files: 言えないこと

def test_files_report_says_weights_were_not_compared(tmp_path):
    b, d, _, _ = make_pair(tmp_path)
    rep = F.run_files(b, d, external=False)
    cl = rep["results"]["claim_limits"]
    assert cl["weights_compared"] is False and cl["weight_values_read"] is False
    assert cl["behavior_checked"] is False and cl["compared_with_base"] is True
    assert "weight_files_sha256" not in cl
    assert cl["cannot_conclude"] == [F.CLAIM_WEIGHTS_SAME, F.CLAIM_ONLY_AUX, F.CLAIM_BEHAVIOR]
    assert "assay shape BASE DERIV" in cl["weights_are_compared_by"]["shape"]
    assert "results.diff.counts.changed" in cl["weights_are_compared_by"]["shape"]
    assert "assay quant static FULL QUANT" in cl["weights_are_compared_by"]["quant static"]
    assert F.CLAIM_LIMITS_NOTE in rep["notes"]


def test_files_hash_weights_is_still_not_a_weight_comparison(tmp_path):
    b, d, _, _ = make_pair(tmp_path)
    cl = F.run_files(b, d, external=False, hash_weights=True)["results"]["claim_limits"]
    assert cl["weights_compared"] is False and cl["weight_values_read"] is False
    wf = cl["weight_files_sha256"]
    assert wf["compared"] is True and wf["n_identical"] + wf["n_differ"] == 2 and wf["n_differ"] >= 1
    assert "not a tensor-level comparison" in wf["note"]
    assert cl["cannot_conclude"][0] == F.CLAIM_WEIGHTS_SAME_HASHED


def test_files_without_base_says_nothing_was_compared(tmp_path):
    b, d, _, _ = make_pair(tmp_path)
    cl = F.run_files(None, d, external=False, hash_weights=True)["results"]["claim_limits"]
    assert cl["compared_with_base"] is False and cl["weights_compared"] is False
    assert cl["cannot_conclude"][0] == F.CLAIM_NO_BASE and "weight_files_sha256" not in cl


def test_files_screen_line_and_quiet(tmp_path, capsys):
    b, d, _, _ = make_pair(tmp_path)
    o = str(tmp_path / "f.json")
    cli.main(["files", b, d, "-o", o, "--no-external"])
    out = capsys.readouterr().out
    assert "重みの値は比べていない" in out and "shape / quant static" in out
    cli.main(["--lang", "en", "files", b, d, "-o", o, "--no-external"])
    assert "Weight values were not compared" in capsys.readouterr().out
    cli.main(["files", b, d, "-o", o, "--no-external", "--hash-weights"])
    assert "ファイル全体の sha256 だけを比べた" in capsys.readouterr().out
    cli.main(["files", b, d, "-o", o, "--no-external", "-q"])          # -q では出さない
    assert "重みの値は比べていない" not in capsys.readouterr().out
    with open(o) as fh:
        assert json.load(fh)["results"]["claim_limits"]["weights_compared"] is False   # レポートには常に入る


# --------------------------------------------------------------------------- shape: 言えないこと

def test_shape_report_says_what_was_enumerated_and_what_was_analyzed(tmp_path):
    b, d, changed, _ = make_pair(tmp_path)
    rep = S.run_shape(b, d)
    cl = rep["results"]["claim_limits"]
    assert cl["weights_compared"] is True and cl["behavior_checked"] is False
    assert cl["all_tensors_byte_identical"] is False
    assert "sha256 of the bytes of every tensor" in cl["enumeration"]
    va = cl["values_analyzed"]
    assert va["n_changed_tensors"] == len(changed) == va["n_changed_tensors_analyzed"]
    assert va["n_changed_tensors_not_analyzed"] == 0 and va["not_analyzed_by_reason"] == {}
    assert any("behaves" in x for x in cl["cannot_conclude"])
    same = S.run_shape(b, b)["results"]["claim_limits"]
    assert same["all_tensors_byte_identical"] is True and same["values_analyzed"]["n_changed_tensors"] == 0


# --------------------------------------------------------------------------- まとめ: 重みの比較と要約の決まり

def test_merge_with_files_only_says_weights_not_compared(tmp_path):
    b, d, _, _ = make_pair(tmp_path)
    m = _merge(tmp_path, F.run_files(b, d, external=False))
    w = m["results"]["weights_comparison"]
    assert w["status"] == "not_compared" and w["compared"] is False and w["by"] == []
    assert "重みは比べていない (files だけ)" in w["statement"]
    assert m["results"]["checks"][0]["weights"] == {"compared": False}
    md = R.to_markdown(m)
    lines = md.splitlines()
    i = next(k for k, x in enumerate(lines) if x.startswith("- 総合:"))
    j = next(k for k, x in enumerate(lines) if x.startswith("- 重みの比較: **していない** (`not_compared`)"))
    assert j - i <= 2                                         # 冒頭の独立の項目
    assert "実施していない検査" in md                         # 従来の一覧は残る
    assert "## この資料を要約するときの決まり" in md
    assert m["results"]["summary_rules"] == list(R.SUMMARY_RULES_JA) and 4 <= len(R.SUMMARY_RULES_JA) <= 6
    for word in ("そのまま", "言い換えない", "「問題なし」「安全」「同じ」「クリーン」", "終了コード 4 や 137", "項目名"):
        assert any(word in x or word.replace("そのまま", "語のまま") in x for x in R.SUMMARY_RULES_JA), word
    en = _merge(tmp_path, F.run_files(b, d, external=False), lang="en")
    assert "the weights were not compared (files only)" in en["results"]["weights_comparison"]["statement"]
    mde = R.to_markdown(en)
    assert "- Weight comparison: **not done** (`not_compared`)" in mde
    assert "## Rules for summarizing this record" in mde
    assert en["results"]["summary_rules"] == list(R.SUMMARY_RULES_EN)
    assert len(R.SUMMARY_RULES_EN) == len(R.SUMMARY_RULES_JA)


def test_merge_with_files_hash_weights_is_file_sha256_only(tmp_path):
    b, d, _, _ = make_pair(tmp_path)
    m = _merge(tmp_path, F.run_files(b, d, external=False, hash_weights=True))
    w = m["results"]["weights_comparison"]
    assert w["status"] == "file_sha256_only" and w["compared"] is False
    assert w["file_sha256"][0]["file_sha256"]["n_differ"] >= 1
    assert "**ファイル全体の sha256 だけ**" in R.to_markdown(m)


def test_merge_with_shape_gives_the_counts(tmp_path):
    b, d, changed, _ = make_pair(tmp_path)
    m = _merge(tmp_path, F.run_files(b, d, external=False), S.run_shape(b, d, declaration=DECL))
    w = m["results"]["weights_comparison"]
    assert w["status"] == "compared" and w["compared"] is True and len(w["by"]) == 1
    x = w["by"][0]
    assert x["check"] == "shape" and x["n_changed"] == len(changed) and x["n_common"] == 31
    assert x["n_changed_analyzed"] == len(changed) and x["n_changed_not_analyzed"] == 0
    assert x["all_tensors_byte_identical"] is False
    assert f"変更 {len(changed)} / 共通 31 本" in w["statement"] and f"値を解析したのは {len(changed)} 本" in w["statement"]
    assert "- 重みの比較: **した** (`compared`)" in R.to_markdown(m)
    en = _merge(tmp_path, S.run_shape(b, d, declaration=DECL), lang="en")
    assert f"{len(changed)} changed of 31 common tensors" in en["results"]["weights_comparison"]["statement"]
    assert "- Weight comparison: **done** (`compared`)" in R.to_markdown(en)


def test_merge_counts_skipped_tensors_as_not_analyzed(tmp_path, monkeypatch):
    b, d, changed, _ = make_pair(tmp_path)
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: 1)       # 全部メモリで飛ばす
    m = _merge(tmp_path, S.run_shape(b, d, declaration=DECL))
    x = m["results"]["weights_comparison"]["by"][0]
    assert x["n_changed"] == len(changed) and x["n_changed_analyzed"] == 0
    assert x["n_changed_not_analyzed"] == len(changed)


def test_merge_works_on_reports_without_claim_limits(tmp_path):
    """前の版のレポート (results.claim_limits が無い) でも、もとの項目から重みの比較を出す。"""
    b, d, changed, _ = make_pair(tmp_path)
    f, s = F.run_files(b, d, external=False), S.run_shape(b, d)
    del f["results"]["claim_limits"], s["results"]["claim_limits"]
    assert _merge(tmp_path, f)["results"]["weights_comparison"]["status"] == "not_compared"
    assert _merge(tmp_path, f, s)["results"]["weights_comparison"]["by"][0]["n_changed"] == len(changed)


def test_report_screen_has_the_weight_line(tmp_path, capsys):
    b, d, _, _ = make_pair(tmp_path)
    p = _write(tmp_path, "f.json", F.run_files(b, d, external=False))
    cli.main(["report", p, "-o", str(tmp_path / "m.json")])
    assert "重みの比較: していない。重みは比べていない (files だけ)" in capsys.readouterr().out
    cli.main(["--lang", "en", "report", p, "-o", str(tmp_path / "m.json")])
    assert "Weight comparison: not done. the weights were not compared (files only)" in capsys.readouterr().out
    with open(tmp_path / "m.json") as fh:
        assert json.load(fh)["results"]["weights_comparison"]["status"] == "not_compared"


# --------------------------------------------------------------------------- quant static: 知らない dtype と量子化済みのフル精度側

def _qs_rows(full, quant, **kw):
    res = QS.run_quantstatic(full, quant, **kw)
    return res, {r["tensor"]: r for r in res["results"]["rows"]}


def test_quantstatic_does_not_stop_on_unknown_dtype(tmp_path):
    rng = np.random.default_rng(3)
    X = bf16_round(rng.standard_normal((16, 32)).astype(np.float32) * 0.02)
    same, other = np.arange(12, dtype=np.uint8), np.arange(12, dtype=np.uint8)[::-1].copy()
    raw_f = {"x.same.weight": ("Q9", [3, 4]), "x.diff.weight": ("Q9", [3, 4])}
    write_safetensors(str(tmp_path / "f" / "model.safetensors"),
                      {"a.weight": X, "x.same.weight": same, "x.diff.weight": same, "y.weight": X}, raw_dtypes=raw_f)
    write_safetensors(str(tmp_path / "q" / "model.safetensors"),
                      {"a.weight": X, "x.same.weight": same, "x.diff.weight": other, "y.weight": same},
                      raw_dtypes={**raw_f, "y.weight": ("Q9", [16, 32])})
    res, rows = _qs_rows(str(tmp_path / "f"), str(tmp_path / "q"))    # 全体として落ちない
    r = rows["x.same.weight"]                                          # 同じ dtype・同じバイト: sha256 で一致
    assert r["kind"] == "unquantized" and r["identical"] is True and r["method"] == "sha256"
    assert r["unknown_dtype"] == {"full": "Q9", "quant": "Q9"}
    r = rows["x.diff.weight"]                                          # 不一致: 値は解析せず、理由つきの未対応
    assert r["kind"] == "unsupported" and r["bytes_identical"] is False and r["sha256_full"] != r["sha256_quant"]
    assert "not known to this version" in r["reason"]
    r = rows["y.weight"]                                               # 片側だけ知らない dtype: 比べられない
    assert r["kind"] == "unsupported" and r["unknown_dtype"] == {"quant": "Q9"}
    assert rows["a.weight"]["kind"] == "unquantized" and rows["a.weight"]["identical"] is True
    assert res["results"]["counts"]["unsupported"] == 2
    assert res["params"]["unknown_dtype"] == QS.UNKNOWN_DTYPE_RULE
    # 宣言があれば、未対応は既定で fail 側
    dec = QS.run_quantstatic(str(tmp_path / "f"), str(tmp_path / "q"),
                             declaration={"kbi_declaration": "0.1", "quantstatic": {"max_n_over_half_unexplained": 0}})
    assert dec["results"]["verdict"] == "fail"


def _fp8_full_pair(tmp_path, scale_dtype="F32", quant_fp8=True):
    """フル精度側がそれ自体 FP8 (F8_E4M3 の符号 + スケール) の対。"""
    rng = np.random.default_rng(4)
    X = bf16_round(rng.standard_normal((32, 64)).astype(np.float32) * 0.02)
    c, sc, _ = NS.fp8_block(X, (16, 16), seed=0)
    if scale_dtype == "F8_E8M0":
        sc = np.full(sc.shape, 120, np.uint8)
    full = {"l0.weight": c, "l0.weight_scale_inv": sc}
    fdt = {"l0.weight": "F8_E4M3", "l0.weight_scale_inv": scale_dtype}
    write_safetensors(str(tmp_path / "f" / "model.safetensors"), full, dtypes=fdt)
    if quant_fp8:
        q = {"l0.weight": c, "l0.weight_scale": np.array(0.01, np.float32)}
        qdt = {"l0.weight": "F8_E4M3", "l0.weight_scale": "F32"}
    else:
        q, qdt = {"l0.weight": X}, None
    write_safetensors(str(tmp_path / "q" / "model.safetensors"), q, dtypes=qdt)
    return str(tmp_path / "f"), str(tmp_path / "q")


@pytest.mark.parametrize("scale_dtype", ["F32", "F8_E8M0"])
def test_quantized_full_side_is_unsupported_with_a_reason(tmp_path, scale_dtype):
    """フル精度側の符号を値として測った数値 (意味が無い) を出さない。理由つきの未対応にする。"""
    f, q = _fp8_full_pair(tmp_path, scale_dtype)
    res, rows = _qs_rows(f, q)
    r = rows["l0.weight"]
    assert r["kind"] == "unsupported" and "itself quantized" in r["reason"]
    assert r["full_side_quantized"]["dtype"] == "F8_E4M3"
    assert "frac_over_half" not in r and "max_dev_steps" not in r     # 数値を出していない
    assert res["params"]["full_side_quantized"] == QS.FULL_SIDE_QUANTIZED_RULE
    assert res["results"]["counts"]["unsupported"] == 1
    dec = QS.run_quantstatic(f, q, declaration={"kbi_declaration": "0.1",
                                                "quantstatic": {"max_n_over_half_unexplained": 0}})
    assert dec["results"]["verdict"] == "fail"                        # 既定では fail 側


def test_quantized_full_side_against_plain_floats_is_unsupported(tmp_path):
    f, q = _fp8_full_pair(tmp_path, quant_fp8=False)
    _, rows = _qs_rows(f, q)
    r = rows["l0.weight"]                                              # 従来から理由つきの未対応 (数値は出さない)
    assert r["kind"] == "unsupported" and r["reason"] and "frac_over_half" not in r


def test_e8m0_scale_tensors_do_not_stop_quantstatic(tmp_path):
    """F8_E8M0 のスケールがあっても落ちない (値には直さない。重みは理由つきの未対応)。"""
    rng = np.random.default_rng(6)
    X = bf16_round(rng.standard_normal((16, 32)).astype(np.float32) * 0.02)
    c, _, _ = NS.fp8_block(X, (16, 16), seed=0)
    write_safetensors(str(tmp_path / "f" / "model.safetensors"), {"l0.weight": X})
    write_safetensors(str(tmp_path / "q" / "model.safetensors"),
                      {"l0.weight": c, "l0.weight_scale": np.full((1, 2), 120, np.uint8)},
                      dtypes={"l0.weight": "F8_E4M3", "l0.weight_scale": "F8_E8M0"})
    res, rows = _qs_rows(str(tmp_path / "f"), str(tmp_path / "q"))
    assert rows["l0.weight"]["kind"] == "unsupported" and rows["l0.weight"]["reason"]
