"""画面とまとめにだけ出す観察の行: quant static の対応しなかったテンソルと読めない形式、merge の丸めに近いテンソル。

どれも、レポートの JSON・verdict・終了コードを変えない。"""
import json
import os

import numpy as np
import pytest

import _merge_synth as ms
from _synth import bf16_round, write_safetensors
from kbi import cli, cli_checks, reporting as R
from kbi.checks import quantstatic as QS
from kbi.core import determinism

RNG = np.random.default_rng(0)
W = bf16_round(RNG.normal(0, 0.02, (32, 64)).astype(np.float32))
N = bf16_round(np.ones(64, np.float32))


def _folder(tmp, name, tensors, dtypes=None, fmt=None, groups=None):
    d = tmp / name
    d.mkdir()
    cfg = {"model_type": "llama"}
    if fmt is not None or groups is not None:
        cfg["quantization_config"] = {"quant_method": "compressed-tensors", **({"format": fmt} if fmt else {}),
                                      **({"config_groups": groups} if groups else {})}
    (d / "config.json").write_text(json.dumps(cfg))
    write_safetensors(str(d / "model.safetensors"), tensors, dtypes=dtypes or {})
    return str(d)


def _packed(tmp, n=1, **kw):
    full = {"model.norm.weight": N, **{f"model.layers.{i}.mlp.up_proj.weight": W for i in range(n)}}
    q = {"model.norm.weight": N}
    dt = {}
    for i in range(n):
        for leaf, shape in (("weight_packed", (32, 32)), ("weight_scale", (32, 2))):
            k = f"model.layers.{i}.mlp.up_proj.{leaf}"
            q[k], dt[k] = np.zeros(shape, np.uint8), "U8"
    return _folder(tmp, "F", full), _folder(tmp, "Q", q, dt, **kw)


def _merged(tmp_path, rep, lang):
    p = str(tmp_path / f"r_{lang}.json")
    determinism.write_report(p, rep)
    m = R.merge_reports(R.load_reports([p], lang), lang=lang)
    return m, R.to_markdown(m)


def test_unmatched_names_on_screen_and_in_merged_report(tmp_path):
    extra = {f"extra_{i}.weight": N for i in range(5)}
    f = _folder(tmp_path, "F", {"model.norm.weight": N, "only_full.weight": N})
    q = _folder(tmp_path, "Q", {"model.norm.weight": N, **extra})
    rep = QS.run_quantstatic(f, q)
    ja, en = cli_checks.quant_static_lines(rep, "ja"), cli_checks.quant_static_lines(rep, "en")
    lj = [x for x in ja if x.startswith("対応しなかったテンソル")]
    le = [x for x in en if x.startswith("tensors that did not match")]
    assert len(lj) == len(le) == 1
    assert "フル精度側 1 本 (only_full.weight)" in lj[0]
    assert "量子化側 5 本 (extra_0.weight、extra_1.weight、extra_2.weight ほか 2 本)" in lj[0]
    assert "5 on the quantized side (extra_0.weight, extra_1.weight, extra_2.weight and 2 more)" in le[0]
    m, md = _merged(tmp_path, rep, "ja")
    e = m["results"]["weights_comparison"]["by"][0]
    assert e["unmatched_full_examples"] == ["only_full.weight"] and len(e["unmatched_quant_examples"]) == 3
    assert "- 重みの比較: **した** (`compared`)" in md          # 量子化された重みは無く、対応しなかった名前があるだけ
    assert "extra_2.weight ほか 2 本" in md and "unsupported_format" not in e
    assert "extra_2.weight and 2 more" in _merged(tmp_path, rep, "en")[1]


def test_nothing_is_added_when_everything_matched(tmp_path):
    f = _folder(tmp_path, "F", {"model.norm.weight": N})
    rep = QS.run_quantstatic(f, _folder(tmp_path, "Q", {"model.norm.weight": N}))
    assert not [x for x in cli_checks.quant_static_lines(rep, "ja") if "対応しなかった" in x or "未対応" in x]
    m, md = _merged(tmp_path, rep, "ja")
    assert "- 重みの比較: **した** (`compared`)" in md
    e = m["results"]["weights_comparison"]["by"][0]
    assert set(e) == {"file", "check", "compared", "n_matched", "n_selected", "n_unsupported", "n_unmatched_full",
                      "n_unmatched_quant"}


@pytest.mark.parametrize("kw,name", [
    ({"fmt": "mxfp4-pack-quantized"}, "mxfp4-pack-quantized"),
    ({"groups": {"group_0": {"format": "pack-quantized"}}}, "pack-quantized"), ({}, "")])
def test_packed_weights_in_an_unread_format(tmp_path, kw, name):
    rep = QS.run_quantstatic(*_packed(tmp_path, 2, **kw))
    assert R.unread_packed_format(rep) == name
    assert [x["kind"] for x in rep["results"]["findings"]] == ["orphan_scale_tensor"]
    par = f" ({name})" if name else ""
    assert any(x.startswith(f"未対応の量子化の形式{par}: ") for x in cli_checks.quant_static_lines(rep, "ja"))
    assert any(x.startswith(f"unsupported quantization format{par}: ") for x in cli_checks.quant_static_lines(rep, "en"))
    m, md = _merged(tmp_path, rep, "ja")
    e = m["results"]["weights_comparison"]["by"][0]
    assert "()" not in md
    assert e["unsupported_format"] == name and e["no_quantized_weight_compared"] is True
    assert m["results"]["weights_comparison"]["status"] == "compared"           # 区分は変えない
    assert "量子化された重みは 1 本も比べていない (比べたのは、量子化されずに残ったテンソルだけ)" in md
    assert f"Assay が読めない量子化の形式{par}" in md
    assert "- 重みの比較: **量子化されていないテンソルだけ** (`compared`)" in md
    mde = _merged(tmp_path, rep, "en")[1]
    assert "No quantized weight was compared: only tensors left unquantized were" in mde
    assert f"quantization format Assay cannot read{par}" in mde


def test_nvfp4_and_other_names_are_not_called_unread():
    def rep(names, fmt):
        return {"inputs": {"quant": {"quantization_config": {"format": fmt}}},
                "results": {"mapping": {"unmatched_quant": {"count": len(names), "examples": names}}}}
    assert R.unread_packed_format(rep(["a.weight_packed"], "nvfp4-pack-quantized")) is None
    assert R.unread_packed_format(rep(["a.weight"], "mxfp4-pack-quantized")) is None
    assert R.unread_packed_format(rep(["a.weight_packed"], "mxfp4-pack-quantized")) == "mxfp4-pack-quantized"
    # config.json は検査する相手のファイルなので、想定外の形でも落ちない
    r = rep(["a.weight_packed"], 4)
    r["inputs"]["quant"]["quantization_config"]["config_groups"] = {"a": 1, "b": {"format": ["x"]}, "c": {"format": "z"}}
    assert R.unread_packed_format(r) == "z"
    r["inputs"]["quant"]["quantization_config"] = "text"
    assert R.unread_packed_format(r) == ""
    for r in ({}, {"results": {}}, {"results": {"mapping": {"unmatched_quant": {"examples": [None, 1]}}}}):
        assert R.unread_packed_format(r) is None


def _qs(by_kind, n_full=0, n_quant=0, unsupported=0, names=("a", "b", "c", "d"), quantized=True):
    un = {f"unmatched_{s}": {"count": n, "examples": list(names[:n])} for s, n in (("full", n_full), ("quant", n_quant))}
    n = sum(by_kind.values())
    types = {"F32": 1, **({"Q4_K": 1} if quantized else {})}
    return {"check": "quantstatic", "inputs": {"quant": {"tensor_types": types}}, "results": {"mapping": un, "counts": {
        "matched": n, "selected": n, "unsupported": unsupported, "unmatched_full": n_full, "unmatched_quant": n_quant,
        "by_kind": by_kind}}}


@pytest.mark.parametrize("rep,none_compared", [
    (_qs({"unquantized": 3}), False), (_qs({"unquantized": 3}, n_full=1), False), (_qs({"unquantized": 3}, n_quant=1), True),
    (_qs({"unquantized": 1, "unsupported": 1}, unsupported=1), True), (_qs({"shape_mismatch": 2}, unsupported=2), True),
    (_qs({"shape_mismatch": 1, "unsupported": 1, "unquantized": 1}, unsupported=2), True),
    (_qs({"affine": 1, "unquantized": 1}, n_quant=1), False), (_qs({"affine": 0, "unquantized": 1}, n_quant=1), True),
    (_qs({"unquantized": 3}, n_quant=1, quantized=False), False),
    (_qs({"unquantized": 3, "unsupported": 1}, unsupported=1, quantized=False), False),
    (_qs({}, n_quant=4), True), (_qs({}, n_quant=4, quantized=False), False)])
def test_when_no_quantized_weight_was_compared(rep, none_compared):
    e = R.weights_entry(rep)
    assert e.get("no_quantized_weight_compared", False) is none_compared
    text = R._weights_text({"file": "f", "check": "quantstatic", **e}, "ja")
    assert ("量子化された重みは 1 本も比べていない" in text) is none_compared
    only_left = none_compared and e["n_selected"] > e["n_unsupported"]
    assert ("量子化されずに残ったテンソルだけ" in text) is only_left
    en = R._weights_text({"file": "f", "check": "quantstatic", **e}, "en")
    assert ("No quantized weight was compared" in en) is none_compared
    assert ("only tensors left unquantized were" in en) is only_left
    # 冒頭の区分の言い方は、比べた検査がどれもそうだったときだけ変える
    w = {"status": R.WEIGHTS_COMPARED, "by": [{"check": "quantstatic", **e}]}
    nothing = e["n_selected"] == e["n_unsupported"]                 # 1 本も比べていなければ「していない」
    ja, en = (("していない (比べたテンソルは 0 本)", "not done: 0 tensors were compared") if nothing else
              ("量子化されていないテンソルだけ", "done only for tensors that are not quantized") if none_compared else
              ("した", "done"))
    assert R._weights_md(w, "ja").startswith(f"- 重みの比較: **{ja}** (`compared`)。")
    assert R._weights_md(w, "en").startswith(f"- Weight comparison: **{en}** (`compared`). ")
    both = {"status": R.WEIGHTS_COMPARED, "by": [*w["by"], {"check": "shape"}]}
    assert "**した**" in R._weights_md(both, "ja") and "**done**" in R._weights_md(both, "en")


@pytest.mark.parametrize("inputs,results,want", [
    ({}, {}, False), ({"tensor_types": {"F32": 1, "BF16": 2, "F16": 1, "F64": 1, "I64": 1, "BOOL": 1}}, {}, False),
    ({"tensor_types": {"F32": 1, "Q8_0": 2}}, {}, True), ({}, {"dtype_breakdown": {"quant": {"F32": 1, "I8": 1}}}, True),
    ({}, {"dtype_breakdown": {"quant": {"F32": 1}, "full": {"I8": 1}}}, False),
    ({}, {"counts": {"orphan_scale_tensors": 1}}, True), ({}, {"counts": {"orphan_scale_tensors": 0}}, False),
    ({"quantization_config": {"quant_method": "x"}}, {}, True), ({"quantization_config": {}}, {}, False),
    ({}, {"mapping": {"unmatched_quant": {"examples": ["a.weight_packed"]}}}, True)])
def test_evidence_of_quantized_weights(inputs, results, want):
    assert R._has_quantized_weights({"inputs": {"quant": inputs}, "results": results}) is want


def test_weights_head_for_each_status():
    x = {"check": "shape"}
    for w, ja, en in (({"status": R.WEIGHTS_COMPARED, "by": [x]}, "した", "done"),
                      ({"status": R.WEIGHTS_FILE_HASH, "by": []}, "ファイル全体の sha256 だけ", "whole-file sha256 only"),
                      ({"status": R.WEIGHTS_NOT_COMPARED, "by": []}, "していない", "not done")):
        assert (R.weights_head(w, "ja"), R.weights_head(w, "en")) == (ja, en)


@pytest.mark.parametrize("n", [1, 3, 4])
def test_names_are_cut_after_three(n):
    rep = _qs({"affine": 1}, n_full=n, n_quant=n)
    e = R.weights_entry(rep)
    assert e["unmatched_full_examples"] == e["unmatched_quant_examples"] == ["a", "b", "c"][:n]
    names, tail = ["a", "b", "c"][:n], n == 4
    want_ja = "、".join(names) + (" ほか 1 本" if tail else "") + ")"
    want_en = ", ".join(names) + (" and 1 more" if tail else "") + ")"
    x = {"file": "f", "check": "quantstatic", **e}
    for text, want in ((R._weights_text(x, "ja"), want_ja), (R._weights_text(x, "en"), want_en),
                       (cli_checks._unmatched_lines(rep, "ja")[0], want_ja),
                       (cli_checks._unmatched_lines(rep, "en")[0], want_en)):
        assert text.count("(" + want) == 2, text


def test_weights_text_is_exact():
    x = {"file": "f", "check": "quantstatic", **R.weights_entry(_qs({"affine": 2}, n_quant=1))}
    assert R._weights_text(x, "ja") == (
        "quant static (f): 対応したテンソル 2 本を調べた (対応 2 本)。うち未対応 (比べていない) 0 本。"
        "対応しなかったテンソルはフル精度側 0 本、量子化側 1 本 (a)")
    assert R._weights_text(x, "en") == (
        "quant static (f): 2 matched tensor(s) examined (matched 2), of which 0 unsupported (not compared); not matched: "
        "0 on the full-precision side, 1 on the quantized side (a)")


def test_names_from_files_are_made_harmless_on_screen(tmp_path):
    f = _folder(tmp_path, "F", {"model.norm.weight": N})
    q = _folder(tmp_path, "Q", {"model.norm.weight": N, "x\x1b[31m\n.weight": N})
    line = [x for x in cli_checks.quant_static_lines(QS.run_quantstatic(f, q), "en") if "did not match" in x][0]
    assert "\x1b" not in line and "\n" not in line


# --------------------------------------------------------------------------- merge

WEIRD = [None, 0, 5, -1, 1.5, True, "s", "", [], ["affine"], [1, 2], [{}], [[]], [None], {}, {"a": 1}, {"a": [1]}, ["x"] * 5]
FIELDS = ["results.mapping", "results.mapping.unmatched_quant", "results.mapping.unmatched_quant.count",
          "results.mapping.unmatched_quant.examples", "results.mapping.unmatched_full",
          "results.mapping.unmatched_full.count", "results.mapping.unmatched_full.examples", "results.counts.by_kind",
          "results.counts.unmatched_quant", "results.counts.unmatched_full", "results.counts.unsupported",
          "results.counts.selected", "results.counts.matched", "results.counts.orphan_scale_tensors",
          "results.dtype_breakdown", "results.dtype_breakdown.quant", "inputs", "inputs.quant", "inputs.quant.tensor_types",
          "inputs.quant.quantization_config", "inputs.quant.quantization_config.format",
          "inputs.quant.quantization_config.config_groups", "inputs.quant.quantization_config.config_groups.group_0",
          "inputs.quant.quantization_config.config_groups.group_0.format"]


@pytest.mark.parametrize("field", FIELDS)
def test_fields_of_a_wrong_type_do_not_stop_the_merged_report(tmp_path, capsys, field):
    """外から渡されたレポートの欄が想定と違う型でも、まとめは書かれ、終了コードは正しい型のときと同じ。"""
    good = QS.run_quantstatic(*_packed(tmp_path, 2, fmt="mxfp4-pack-quantized", groups={"group_0": {"format": "pack-quantized"}}))
    p, o = str(tmp_path / "r.json"), str(tmp_path / "o.json")

    def code(rep, lang):
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(rep, fh)
        if os.path.exists(o):
            os.remove(o)
        c = cli.main(["--lang", lang, "report", p, "-o", o])
        assert os.path.exists(o), capsys.readouterr().err
        return c
    good = json.loads(determinism.dumps(good))
    want = code(good, "ja")
    assert want in (0, 1, 3)
    required = {"results.mapping", "results.dtype_breakdown", "inputs"}         # 無いとレポートとして受け付けない欄
    values = [*WEIRD, *(() if field in required else ("absent",))]
    for v in values if field != "inputs" else [x for x in values if isinstance(x, dict)]:
        rep = json.loads(json.dumps(good))
        *path, last = field.split(".")
        d = rep
        for k in path:
            d = d[k]
        assert last in d or last == "tensor_types"
        if v == "absent":
            d.pop(last, None)
        else:
            d[last] = v
        for lang in ("ja", "en"):
            assert code(rep, lang) == want, (field, v)
            assert all("\n" not in x for x in cli_checks._unmatched_lines(rep, lang)), (field, v)


def _merge_report(tmp_path, scale, w):
    B = ms.base_tensors()
    S = [ms.perturb(B, i, scale) for i in (1, 2)]
    d = {"b": ms.write_model(str(tmp_path / "b"), B), "m": ms.write_model(str(tmp_path / "m"), ms.linear(S, w), dtype="BF16")}
    src = [ms.write_model(str(tmp_path / f"s{i}"), s) for i, s in enumerate(S)]
    return d["b"], d["m"], src


HEADS = (("ja", "差が丸めに近いテンソル: "), ("en", "tensors whose differences are near the rounding: "))


def _merge_decl(tmp_path, w, **limits):
    d = {"kbi_declaration": "0.1", "name": "m", "provenance": "independent",
         "provenance_source": "https://example.com/m",
         "merge": {"method": "linear", "sources": [{"weight": x} for x in w], **limits}}
    p = tmp_path / "decl.json"
    p.write_text(json.dumps(d))
    return ["--decl", str(p)]


@pytest.mark.parametrize("scale,near", [(2 ** -8, True), (0.5, False)])
def test_merge_near_rounding_line(tmp_path, capsys, scale, near):
    """行が出るのは、係数か残差の規則を満たさなかったときだけ。宣言なし・pass・ほかの規則だけの fail では出さない。"""
    b, m, src = _merge_report(tmp_path, scale, [0.4, 0.6])
    out = str(tmp_path / "o.json")

    def run(decl, code):
        got = []
        for lang, head in HEADS:
            assert cli.main(["--lang", lang, "merge", b, m, "--source", src[0], "--source", src[1], "--method", "linear",
                             "-o", out, *decl]) == code
            got += [x for x in capsys.readouterr().out.splitlines() if head in x]
        return got, json.load(open(out, encoding="utf-8"))["results"]
    got, res = run([], 3)
    rows = res["rows"]
    assert got == []
    k, n = cli_checks.merge_near_rounding(rows)
    assert n == len(rows) and (k == n if near else k == 0)
    assert run(_merge_decl(tmp_path, [0.4, 0.6], coef_abs_tol=0.9, residual_floor_ratio_max=5.0), 0)[0] == []
    got, res = run(_merge_decl(tmp_path, [0.8, 0.2], coef_abs_tol=0.2), 1)      # 誤った宣言: 係数の差は 0.4 前後
    n_failed = [x for x in res["declaration_check"]["rules"] if x["rule"] == "merge.coef_abs_tol"][0]["n_failed"]
    assert n_failed > 0 and len(got) == (2 if near else 0)
    if near:
        assert f"上限を超えた {n_failed} 本のうち {n_failed} 本は、" in got[0]
        assert f": {n_failed} of the {n_failed} that exceed a limit" in got[1]
    # 定義どおりの値: どの素材でも ||S_i - B|| が丸め床の 16 倍以下
    B = ms.base_tensors()
    S = [ms.perturb(B, i, scale) for i in (1, 2)]
    for r in rows:
        f = r["fit"]
        floor = f["floor_rel_merged"] * f["merged_norm"]
        ratio = max(np.linalg.norm(bf16_round(s[r["tensor"]]).astype(np.float64) - bf16_round(B[r["tensor"]])) / floor
                    for s in S)
        assert bool(ratio <= 16) is near, (r["tensor"], ratio)


def test_merge_counts_the_overlap_of_failed_and_near_rounding():
    def row(name, contrib, coef=0.0, floor=1.0, rel=0.1, spec=None, **kw):
        return {"tensor": name, "status": "analyzed", "attribution": {"contrib_norm_rel": [contrib]},
                "fit": {"space": "delta", "floor_ratio": floor, "residual_rel_target": rel, "coef": [0.5],
                        "coef_diff_abs_max": coef}, "residual_spectral": spec, **kw}
    rows = [row("near ok", 0.1), row("near coef", 0.1, coef=0.3), row("far coef", 90.0, coef=0.3),
            row("at limit", 0.1, coef=0.05), row("near residual", 0.1, floor=1.6), row("no value", 0.1, coef=None),
            row("exempt", 0.1, coef=0.9, exempt=True), row("spectral", 0.1, spec={"ratio": 3.0}),
            row("rel", 0.5, rel=0.5), {"tensor": "s", "status": "skipped_dtype_or_shape"}, {"tensor": "n", "status": "analyzed"}]

    def count(verdict="fail", **ok):
        limits = {"coef_abs_tol": 0.05, "residual_floor_ratio_max": 1.5, "residual_spectral_ratio_max": 2.0,
                  "residual_rel_max": 0.2, "changed_outside_sources": "x"}
        rules = [{"rule": f"merge.{k}", "declared": v, "ok": ok.get(k, True)} for k, v in limits.items()]
        return cli_checks.merge_failed_near_rounding({"verdict": verdict, "rows": rows, "declaration_check": {"rules": rules}})
    assert count(coef_abs_tol=False) == (2, 1)
    assert count(residual_floor_ratio_max=False) == (1, 1)
    assert count(residual_spectral_ratio_max=False) == (1, 1)
    assert count(residual_rel_max=False) == (1, 1)
    assert count(coef_abs_tol=False, residual_floor_ratio_max=False) == (3, 2)
    assert count(changed_outside_sources=False) == count() == count("pass") == (0, 0)
    assert count("partial", coef_abs_tol=False) == (0, 0)
    assert cli_checks.merge_failed_near_rounding({"verdict": "not_judged", "rows": rows}) == (0, 0)


def test_merge_near_rounding_skips_rows_without_the_values():
    good = {"fit": {"space": "delta", "floor_ratio": 1.0, "residual_rel_target": 0.1, "coef": [0.5, 0.5]},
            "attribution": {"contrib_norm_rel": [0.8, 0.4]}}
    assert cli_checks.merge_near_rounding([good]) == (1, 1)                       # 0.8 / 0.5 / 0.1 = 16
    over = {**good, "attribution": {"contrib_norm_rel": [0.81, 0.4]}}
    assert cli_checks.merge_near_rounding([good, over]) == (1, 2)                 # 1 つの素材でも大きければ数えない
    for f in ({"space": "span"}, {"floor_ratio": 0.0}, {"floor_ratio": None}, {"residual_rel_target": None},
              {"coef": [None, 0.0]}):
        assert cli_checks.merge_near_rounding([{**good, "fit": {**good["fit"], **f}}]) == (0, 0)
    assert cli_checks.merge_near_rounding([{"status": "skipped_dtype_or_shape"}]) == (0, 0)
    assert cli_checks.merge_near_rounding(None) == (0, 0)


# --------------------------------------------------------------------------- quant の失敗の文

@pytest.mark.parametrize("mode", ["static", "cross"])
def test_quant_failure_names_the_subcommand(tmp_path, monkeypatch, capsys, mode):
    def boom(a, argv):
        raise RuntimeError("x")
    monkeypatch.setattr(cli_checks, f"_quant_{mode}", boom)
    for lang, want in (("ja", f"kbi quant {mode}: 検査の途中で失敗しました: RuntimeError: x"),
                       ("en", f"kbi quant {mode}: failed during the check: RuntimeError: x")):
        assert cli.main(["--lang", lang, "quant", mode, "F", "Q", "-o", os.path.join(str(tmp_path), "o.json")]) == 4
        assert want in capsys.readouterr().err
