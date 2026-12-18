"""FP8 の名前の規則 expert_bundle (エキスパートごとの FP8 の線形層 ↔ フル精度側の束ねたテンソルの 1 つの行列) の単体テスト。
合成の小さな重みだけを使う。

- 形と本数から読み方が 1 通りに定まるときだけ対応づけ、部分ごとに再量子化がバイトを再現する。
- 1 通りに定まらない (正方で転置も当てはまる・エキスパートの軸が 2 つ)、本数が足りない・番号が飛ぶ、形が合わない、
  転置で格納 (読まない読み方) は対応づけず、理由を not_derived に書く。
- 束の中の gate と up の並びが仮定と違うと (gate と up が無関係な合成で)、相対誤差が約 1 以上になり、再量子化は再現
  せず、pass にならない。
- 規則で対応づけた行は宣言があっても被覆に数えない (pass にしない)。測れなかった行 (未対応・上限で飛ばした) も
  allow_unsupported = true で被覆の外。対応づけなかったものは allow_unmatched = true でも被覆の外。
- 理由の符号 (part_shape・expert_index・full_dtype・name_taken) と、FP8 でない量子化側は規則の場合でないこと。
- 符号を U8 / I8 で格納した FP8 の規則の行も、測れなければ被覆の外。BF16 の演算で量子化した規則の行も、同名の行と同じ
  再量子化の候補 (BF16 の組) で再現する。
- 規則の場合が無い入力 (エキスパートの無い FP8、同名で対応する FP8、束の無いフル精度側) のレポートは、規則を外した
  ときとバイト単位で同じ。
"""
import json

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from kbi.core import determinism
from kbi.core import io_safetensors as io
from kbi.core import io_ext as iox

pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi.checks.quantstatic import run_quantstatic  # noqa: E402
from kbi.checks.quantformats import fp8 as F  # noqa: E402

E4M3 = io.FP8_FORMATS["e4m3"]
BLOCK = 32
P = "model.layers.0.mlp.experts"
DECL_OK = {"kbi_declaration": "0.1", "provenance": "independent",
           "provenance_source": "https://example.org/declaration.json",
           "quantstatic": {"max_n_over_one": 0, "spectral_ratio_max": 1.5}}


def _q(X):
    """float32 の規則 (scale = amax / 最大値、codes = x / scale) でブロック量子化 (amax_div_fmax:div で再現する)。"""
    m, n = X.shape
    fmax = np.float32(iox.float_format_max(E4M3))
    A = np.abs(X).reshape(m // BLOCK, BLOCK, n // BLOCK, BLOCK).max(axis=(1, 3)).astype(np.float32)
    s = (A / fmax).astype(np.float32)
    full = np.repeat(np.repeat(s, BLOCK, 0), BLOCK, 1)
    _, c = iox.round_to_format((X / full).astype(np.float32), E4M3)
    return c.astype(np.uint8).reshape(m, n), s


def _q_bf16(X):
    """BF16 の演算の量子化器 (scale = bf16(float32(amax) / 最大値)、codes = 形式(bf16(float32(x / scale)))。BF16 の組
    amax_div_fmax_bf16:div_bf16 で再現する)。"""
    m, n = X.shape
    fmax = np.float32(iox.float_format_max(E4M3))
    A = np.abs(X).reshape(m // BLOCK, BLOCK, n // BLOCK, BLOCK).max(axis=(1, 3)).astype(np.float32)
    s = bf16_round((A / fmax).astype(np.float32))
    full = np.repeat(np.repeat(s, BLOCK, 0), BLOCK, 1)
    _, c = iox.round_to_format(bf16_round((X / full).astype(np.float32)), E4M3)
    return c.astype(np.uint8).reshape(m, n), s


def _q_pow2(X):
    """2 のべき乗のスケールの量子化器 (scale = float32(amax) / 最大値 以上の最小の 2 のべき乗、codes = x / scale。
    amax_div_fmax_pow2ceil:div で再現する)。2 のべき乗は表を引いて作る。"""
    m, n = X.shape
    fmax = np.float32(iox.float_format_max(E4M3))
    A = np.abs(X).reshape(m // BLOCK, BLOCK, n // BLOCK, BLOCK).max(axis=(1, 3)).astype(np.float32)
    table = np.array([np.ldexp(1.0, k) for k in range(-149, 128)], np.float64)
    q = (A / fmax).astype(np.float32)
    assert (q > 0).all()
    s = table[np.searchsorted(table, q.astype(np.float64), side="left")].astype(np.float32)
    full = np.repeat(np.repeat(s, BLOCK, 0), BLOCK, 1)
    _, c = iox.round_to_format((X / full).astype(np.float32), E4M3)
    return c.astype(np.uint8).reshape(m, n), s


def make_pair(tmp_path, E=4, I=32, H=96, order="gate_up", transpose=False, drop=(), renumber=None,
              full_gu_shape=None, with_down=True, full_per_expert=False, seed=0, shared_shape=(64, 96), quant=_q):
    rng = np.random.default_rng(seed)
    gate = [bf16_round(rng.standard_normal((I, H)).astype(np.float32) * 0.02) for _ in range(E)]
    up = [bf16_round(rng.standard_normal((I, H)).astype(np.float32) * 0.02) for _ in range(E)]
    down = [bf16_round(rng.standard_normal((H, I)).astype(np.float32) * 0.02) for _ in range(E)]
    full = {"model.layers.0.mlp.shared.weight": bf16_round(rng.standard_normal(shared_shape).astype(np.float32) * 0.02),
            "model.norm.weight": bf16_round(1 + 0.1 * rng.standard_normal(96).astype(np.float32))}
    if full_per_expert:
        for e in range(E):
            full[f"{P}.{e}.gate_proj.weight"] = gate[e]
            full[f"{P}.{e}.up_proj.weight"] = up[e]
            full[f"{P}.{e}.down_proj.weight"] = down[e]
    else:
        halves = (lambda e: (gate[e], up[e])) if order == "gate_up" else (lambda e: (up[e], gate[e]))
        gu = np.stack([np.concatenate(halves(e), 0) for e in range(E)])
        if order == "interleaved":
            gu = np.stack([np.stack([gate[e], up[e]], 1).reshape(2 * I, H) for e in range(E)])
        if transpose:
            gu = np.ascontiguousarray(gu.transpose(0, 2, 1))
        if full_gu_shape is not None:
            gu = bf16_round(rng.standard_normal(full_gu_shape).astype(np.float32) * 0.02)
        full[f"{P}.gate_up_proj"] = gu
        if with_down:
            full[f"{P}.down_proj"] = np.stack(down)
    q, qdt = {}, {}
    for k in ("model.layers.0.mlp.shared.weight",):
        c, s = quant(full[k])
        q[k], qdt[k] = c, "F8_E4M3"
        q[k[:-len("weight")] + "weight_scale_inv"], qdt[k[:-len("weight")] + "weight_scale_inv"] = s, "F32"
    q["model.norm.weight"] = full["model.norm.weight"]
    num = renumber or list(range(E))
    for e in range(E):
        for part, W in (("gate_proj", gate[e]), ("up_proj", up[e])) + ((("down_proj", down[e]),) if with_down else ()):
            if (e, part) in drop:
                continue
            k = f"{P}.{num[e]}.{part}.weight"
            c, s = quant(W)
            q[k], qdt[k] = c, "F8_E4M3"
            q[k[:-len("weight")] + "weight_scale_inv"], qdt[k[:-len("weight")] + "weight_scale_inv"] = s, "F32"
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "activation_scheme": "dynamic", "fmt": "e4m3",
            "weight_block_size": [BLOCK, BLOCK]}}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


def _der(res):
    return ((res["mapping"].get("fp8") or {}).get("derived")) or {}


def _bundle_rows(res):
    return [r for r in res["rows"] if (r.get("mapping") or {}).get("rule") == "expert_bundle"]


def test_matched_when_layout_is_determined(tmp_path):
    f, q = make_pair(tmp_path)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    d = _der(res)
    assert d["n_pairs"] == 12 and d["by_rule"] == {"expert_bundle": 12} and "not_derived" not in d
    assert res["counts"]["unmatched_full"] == 0 and res["counts"]["unmatched_quant"] == 0
    rows = _bundle_rows(res)
    assert len(rows) == 12 and all(r["kind"] == "fp8" for r in rows)
    names = {r["tensor"] for r in rows}
    assert f"{P}.gate_up_proj[2, 0:32]" in names and f"{P}.gate_up_proj[2, 32:64]" in names
    assert f"{P}.down_proj[3]" in names
    r = next(r for r in rows if r["tensor"] == f"{P}.gate_up_proj[1, 32:64]")
    assert r["quant_tensor"] == f"{P}.1.up_proj.weight"
    assert r["mapping"] == {"rule": "expert_bundle", "full_tensor": f"{P}.gate_up_proj", "expert": 1,
                            "rows": [32, 64], "assumption_ref": "params.fp8.expert_bundle.assumption"}
    assert all(x["requant"]["reproduced"] for x in rows)
    assert all(x["stats"]["tensor_rel_error"] < 0.1 for x in rows)
    eb = res["fp8"]["expert_bundle"]
    assert eb["n_rows"] == 12 and eb["n_measured"] == 12
    assert eb["requant"] == {"n_attempted": 12, "n_reproduced": 12}
    assert "derived_rel_error_large" not in eb
    pe = rep["params"]["fp8"]["expert_bundle"]
    assert pe["assumption"] == F.FP8_BUNDLE_ASSUMPTION and "gate first" in pe["assumption"]
    assert any("expert_bundle" in n for n in rep["notes"])
    assert res["verdict"] == "not_judged"
    assert any(n.startswith("FP8: 12 tensor(s) were matched") for n in res["verdict_notes"])


def test_bf16_quantizer_rows_reproduced_by_the_bf16_rule(tmp_path):
    """BF16 の演算で量子化したエキスパートの行 (規則で対応づけた行) も、同名の行と同じ候補で再量子化し、BF16 の組で
    再現する。前提: 合成の符号は float32 の x / s と食い違う要素を含む。"""
    f, q = make_pair(tmp_path, quant=_q_bf16)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    rows = _bundle_rows(res)
    assert len(rows) == 12
    tag = F.FP8_BF16_RULE
    for r in rows + [next(r for r in res["rows"] if r["tensor"] == "model.layers.0.mlp.shared.weight")]:
        rq = r["requant"]
        assert rq["reproduced_by"] == [tag], r["tensor"]
        assert rq["code_ops_reproducing"] == ["div_bf16"]
        assert not any(rq["rules"][t]["reproduced"] for t, _, _ in F.FP8_REQUANT_RULES[:4])
    assert res["fp8"]["expert_bundle"]["requant"] == {"n_attempted": 12, "n_reproduced": 12}
    assert res["fp8"]["requant"]["reproduced_by"] == {tag: 13}
    assert any("12 of 12 re-quantized reproduced the bytes" in n for n in res["verdict_notes"])
    X = np.asarray(io.load_tensor(io.ShardIndex.from_dir(f)[f"{P}.down_proj"]))[0]
    assert (_q(X)[0] != _q_bf16(X)[0]).any()


def test_pow2_quantizer_rows_reproduced_by_the_pow2_rule(tmp_path):
    """2 のべき乗のスケールで量子化したエキスパートの行 (規則で対応づけた行) も、同名の行と同じ候補で再量子化し、最後の
    2 のべき乗の組で再現する (記録は :div、符号の作り方は either)。幅は F32 のまま。前提: 合成のスケールは float32 の
    規則のスケールと違う。"""
    f, q = make_pair(tmp_path, quant=_q_pow2)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    rows = _bundle_rows(res)
    assert len(rows) == 12
    tag, tag_mul = F.FP8_POW2_RULES
    assert [t for t, _, _ in F.FP8_REQUANT_RULES[-2:]] == [tag, tag_mul]
    for r in rows + [next(r for r in res["rows"] if r["tensor"] == "model.layers.0.mlp.shared.weight")]:
        rq = r["requant"]
        assert rq["reproduced_by"] == [tag], r["tensor"]
        assert rq["code_ops_reproducing"] == ["div", "mul_recip"]
        assert rq["rules"][tag_mul]["checked_after_reproduction"] is True
        assert not any(rq["rules"][t]["reproduced"] for t, _, _ in F.FP8_REQUANT_RULES[:5])
        assert "bf16_rule_width" not in r["stats"]
    assert res["fp8"]["expert_bundle"]["requant"] == {"n_attempted": 12, "n_reproduced": 12}
    assert res["fp8"]["requant"]["reproduced_by"] == {tag: 13}
    assert res["fp8"]["requant"]["reproduced_by_code_op"] == {"either": 13}
    assert res["fp8"]["requant"]["code_op_mixed"] is False
    X = np.asarray(io.load_tensor(io.ShardIndex.from_dir(f)[f"{P}.down_proj"]))[0]
    assert (_q(X)[1] != _q_pow2(X)[1]).all()


def test_bf16_rule_width_on_matched_rows(tmp_path):
    """規則で対応づけた行も、BF16 の組で全バイトを再現した F32 のスケールの行は BF16 の幅で数える (同名の行と同じ扱い)。
    宣言を当てると fail にならないが、規則の行は被覆に数えないので高々 not_judged。再量子化をしない実行では幅は F32 の
    まま。"""
    f, q = make_pair(tmp_path, quant=_q_bf16)
    res = run_quantstatic(f, q, declaration=DECL_OK)["results"]
    res0 = run_quantstatic(f, q, requant=False)["results"]
    rows = _bundle_rows(res)
    assert len(rows) == 12
    by0 = {r["tensor"]: r for r in res0["rows"]}
    n_kept = 0
    for r in rows + [next(r for r in res["rows"] if r["tensor"] == "model.layers.0.mlp.shared.weight")]:
        w = r["stats"]["bf16_rule_width"]
        assert r["stats"]["n_over_half_unexplained"] == 0 and r["stats"]["n_code_mismatch_unexplained"] == 0
        s0 = by0[r["tensor"]]["stats"]
        assert w["n_over_half_unexplained_at_u_without"] == s0["n_over_half_unexplained"]
        assert r["stats"]["n_over_half"] == s0["n_over_half"] and r["stats"]["max_dev_steps"] == s0["max_dev_steps"]
        assert "bf16_rule_width" not in s0
        n_kept += s0["n_over_half_unexplained"]
    assert n_kept > 0                                       # 前提: F32 の幅では説明できない要素がある
    assert res["verdict"] == "not_judged", res["declaration_check"]
    assert all(x["ok"] for x in res["declaration_check"]["rules"])
    assert "F8_E4M3 (matched by expert_bundle)" in res["declaration_check"]["coverage"]["uncovered"]
    assert any(n.startswith(f"FP8: 13 tensor(s) were reproduced only by the rule {F.FP8_BF16_RULE}")
               and "13 of them have F32 scales" in n for n in res["verdict_notes"])
    assert any(n.startswith("FP8: 12 tensor(s) were matched") for n in res["verdict_notes"])
    res1 = run_quantstatic(f, q, declaration=DECL_OK, requant=False)["results"]
    assert res1["verdict"] == "fail"


def test_matched_rows_are_not_a_pass_with_declaration(tmp_path):
    f, q = make_pair(tmp_path)
    res = run_quantstatic(f, q, declaration=DECL_OK)["results"]
    assert res["verdict"] == "not_judged", res["declaration_check"]
    unc = res["declaration_check"]["coverage"]["uncovered"]
    assert "F8_E4M3 (matched by expert_bundle)" in unc and "F8_E4M3" not in unc
    assert "matched by the rule expert_bundle" in res["declaration_check"]["not_judged_reason"]
    # 宣言の規則は当てる: 破れば fail
    bad = dict(DECL_OK, quantstatic={"max_tensor_rel_error": 1e-6})
    res2 = run_quantstatic(f, q, declaration=bad)["results"]
    assert res2["verdict"] == "fail"


def test_swapped_or_interleaved_halves_are_large_and_not_pass(tmp_path):
    for order in ("up_gate", "interleaved"):
        tp = tmp_path / order
        f, q = make_pair(tp, order=order)
        res = run_quantstatic(f, q, declaration=DECL_OK)["results"]
        gu = [r for r in _bundle_rows(res) if "gate_up_proj" in r["tensor"]]
        assert len(gu) == 8
        assert all(r["stats"]["tensor_rel_error"] >= 0.9 for r in gu)
        assert not any(r["requant"]["reproduced"] for r in gu)
        large = res["fp8"]["expert_bundle"]["derived_rel_error_large"]
        assert large["n_tensors"] == 8
        assert res["verdict"] == "fail"           # 既定の require_requant_reproduced と偏差の規則
        assert any("relative error of 0.9 or more" in n for n in res["verdict_notes"])
        # 規則を外しても pass にはならない
        lax = dict(DECL_OK, quantstatic={"spectral_ratio_max": 100.0, "require_requant_reproduced": False})
        res2 = run_quantstatic(f, q, declaration=lax)["results"]
        assert res2["verdict"] != "pass"


def _nd(res, code):
    return (_der(res).get("not_derived") or {}).get(code)


def test_ambiguous_square_layout_not_matched(tmp_path):
    f, q = make_pair(tmp_path, I=32, H=64)          # gate_up の 1 本の行列が 64 x 64 (転置も当てはまる)
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "layout_ambiguous")
    assert nd and nd["n"] == 8
    assert {r["quant_tensor"] for r in _bundle_rows(res)} == {f"{P}.{e}.down_proj.weight" for e in range(4)}
    assert f"{P}.gate_up_proj" in res["mapping"]["unmatched_full"]["examples"]
    assert res["counts"]["unmatched_quant"] == 8
    assert res["verdict"] == "not_judged"


def test_readings_axis_ambiguity():
    assert F._readings((4, 64, 96), 4, 64, 96) == [(0, "out_in")]
    assert F._readings((4, 96, 64), 4, 64, 96) == [(0, "in_out")]
    assert F._readings((64, 64, 96), 64, 64, 96) == [(0, "out_in"), (1, "out_in")]
    assert F._readings((4, 64, 64), 4, 64, 64) == [(0, "out_in"), (0, "in_out")]   # 正方は転置も当てはまる
    assert F._readings((4, 64, 96), 5, 64, 96) == []


@pytest.mark.parametrize("drop,renumber", [(((3, "up_proj"),), None), ((), [0, 1, 2, 5])])
def test_expert_count_not_matched(tmp_path, drop, renumber):
    f, q = make_pair(tmp_path, drop=drop, renumber=renumber)
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "expert_count")
    assert nd
    gu = [r for r in _bundle_rows(res) if "gate_up_proj" in r["tensor"]]
    assert gu == []
    assert f"{P}.gate_up_proj" in res["mapping"]["unmatched_full"]["examples"]
    if renumber:                                    # down も番号が飛ぶ
        assert _bundle_rows(res) == [] and nd["n"] == 12
    else:
        assert nd["n"] == 7 and len(_bundle_rows(res)) == 4
    # allow_unmatched = true でも pass にならない (被覆の外)
    lax = dict(DECL_OK, quantstatic=dict(DECL_OK["quantstatic"], allow_unmatched=True))
    res2 = run_quantstatic(f, q, declaration=lax)["results"]
    assert res2["verdict"] == "not_judged"
    assert "FP8 experts not matched (expert_bundle)" in res2["declaration_check"]["coverage"]["uncovered"]


def test_shape_mismatch_and_transposed_not_matched(tmp_path):
    f, q = make_pair(tmp_path / "a", full_gu_shape=(4, 64, 80))
    res = run_quantstatic(f, q)["results"]
    assert _nd(res, "bundle_shape")["n"] == 8
    f, q = make_pair(tmp_path / "b", transpose=True)
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "layout_not_supported")
    assert nd["n"] == 8 and "experts on axis 0, in_out" in nd["examples"][0]["detail"]
    f, q = make_pair(tmp_path / "c", full_gu_shape=(5, 64, 96))     # 本数が束と合わない
    res = run_quantstatic(f, q)["results"]
    assert _nd(res, "bundle_shape")["n"] == 8


def test_bundle_not_found(tmp_path):
    f, q = make_pair(tmp_path, with_down=True)
    import os
    # down の束だけを消したフル精度側を作り直す
    from kbi.core.io_safetensors import ShardIndex
    ix = ShardIndex.from_dir(f)
    t = {n: io.load_tensor(ix[n]) for n in ix.names() if n != f"{P}.down_proj"}
    os.remove(os.path.join(f, "model.safetensors"))
    write_safetensors(os.path.join(f, "model.safetensors"), t)
    res = run_quantstatic(f, q)["results"]
    assert _nd(res, "bundle_not_found")["n"] == 4
    assert len(_bundle_rows(res)) == 8


def _report_bytes(tmp_path, tag, f, q, monkeypatch=None, off=False, **kw):
    if off:
        monkeypatch.setattr(F.FP8, "derived_pairs", lambda self, *a: None)
    try:
        return determinism.write_report(str(tmp_path / f"{tag}.json"), run_quantstatic(f, q, **kw))
    finally:
        if off:
            monkeypatch.undo()


@pytest.mark.parametrize("case", ["no_experts", "per_expert_full", "no_bundle"])
def test_reports_unchanged_without_the_rule(tmp_path, monkeypatch, case):
    if case == "no_experts":
        from test_quantstatic import make_fp8_pair
        f, q = make_fp8_pair(tmp_path, "e4m3")
    elif case == "per_expert_full":
        f, q = make_pair(tmp_path, full_per_expert=True)
    else:                                           # 束の無いフル精度側 (規則の場合ではない): 対応しないまま、記録も無し
        f, q = make_pair(tmp_path, full_gu_shape=(4, 64, 96))
        import os
        from kbi.core.io_safetensors import ShardIndex
        ix = ShardIndex.from_dir(f)
        t = {n: io.load_tensor(ix[n]) for n in ix.names() if "experts" not in n}
        os.remove(os.path.join(f, "model.safetensors"))
        write_safetensors(os.path.join(f, "model.safetensors"), t)
    for decl in (None, DECL_OK):
        a = _report_bytes(tmp_path, "a", f, q, declaration=decl)
        b = _report_bytes(tmp_path, "b", f, q, monkeypatch, off=True, declaration=decl)
        assert a == b
        rep = json.loads(open(tmp_path / "a.json").read())
        assert "fp8" not in rep["results"]["mapping"]
        assert "expert_bundle" not in (rep["params"].get("fp8") or {})
        assert "expert_bundle" not in (rep["results"].get("fp8") or {})


# --------------------------------------------------------------------------- 理由の符号・測れなかった行・上限

def _rewrite(folder, edit):
    """folder の model.safetensors を読み、edit(tensors, dtypes) で変えて書き直す (符号は uint8 のまま)。"""
    import os
    from kbi.core.io_safetensors import ShardIndex
    ix = ShardIndex.from_dir(folder)
    t, dt = {}, {}
    for n in ix.names():
        info = ix[n]
        if info.dtype in ("F8_E4M3", "F8_E5M2", "U8", "I8"):
            t[n] = np.asarray(io.load_raw(info)).reshape(info.shape)
        else:
            t[n] = io.load_tensor(info)
        dt[n] = info.dtype
    edit(t, dt)
    os.remove(os.path.join(folder, "model.safetensors"))
    write_safetensors(os.path.join(folder, "model.safetensors"), t, dtypes=dt)


def _decl(**kw):
    return dict(DECL_OK, quantstatic=dict(DECL_OK["quantstatic"], **kw))


def test_down_row_mapping_has_no_rows(tmp_path):
    f, q = make_pair(tmp_path)
    res = run_quantstatic(f, q)["results"]
    r = next(r for r in _bundle_rows(res) if r["tensor"] == f"{P}.down_proj[2]")
    assert r["quant_tensor"] == f"{P}.2.down_proj.weight"
    assert r["mapping"] == {"rule": "expert_bundle", "full_tensor": f"{P}.down_proj", "expert": 2,
                            "assumption_ref": "params.fp8.expert_bundle.assumption"}


@pytest.mark.parametrize("code_dtype", ["F8_E4M3", "U8", "I8"])
def test_unsupported_rule_rows_are_never_a_pass(tmp_path, code_dtype):
    """規則で対応づけた行が測れない (スケールが浮動小数でない型) とき、allow_unsupported = true でも被覆の外。符号を
    U8 / I8 で格納した FP8 (config の quant_method が fp8) の規則の行も同じ。"""
    f, q = make_pair(tmp_path)

    def edit(t, dt):
        for n in list(t):
            if ".experts." in n and n.endswith("weight_scale_inv"):
                t[n], dt[n] = np.ones(t[n].shape, np.int64), "I64"
            elif ".experts." in n and dt[n] == "F8_E4M3":
                dt[n] = code_dtype
    _rewrite(q, edit)
    unit = f"{code_dtype} (matched by expert_bundle, not measured)"
    res0 = run_quantstatic(f, q)["results"]
    rows = _bundle_rows(res0)
    assert len(rows) == 12 and all(r["kind"] == "unsupported" and "stats" not in r for r in rows)
    assert all(r["quant_dtype"] == code_dtype for r in rows)
    assert res0["fp8"]["expert_bundle"]["n_rows"] == 12 and res0["fp8"]["expert_bundle"]["n_measured"] == 0
    assert res0["verdict"] == "not_judged"
    assert run_quantstatic(f, q, declaration=DECL_OK)["results"]["verdict"] == "fail"     # allow_unsupported
    for decl in (_decl(allow_unsupported=True), _decl(allow_unsupported=True, allow_unmatched=True)):
        res = run_quantstatic(f, q, declaration=decl)["results"]
        assert res["verdict"] == "not_judged", res["declaration_check"]
        dc = res["declaration_check"]
        assert unit in dc["coverage"]["uncovered"]
        assert "12 FP8 tensor(s) matched by the rule expert_bundle were not measured" in dc["not_judged_reason"]
        note = next(n for n in res["verdict_notes"] if n.startswith("FP8: 12 tensor(s) were matched"))
        assert "0 measured, 12 not measured" in note and "so the verdict is not pass" in note
        # 測れた行が 0 本なので、相対誤差の読み方の文は付けない
        assert F.FP8_DERIVED_LARGE_REL_ERROR_MEANING not in note and "relative error" not in note
        assert note.endswith("so the verdict is not pass (results.rows[].mapping)")


def test_bundle_note_has_rel_error_meaning_when_rows_are_measured(tmp_path):
    """測れた規則の行があれば、注記に相対誤差の読み方の文を付ける (従来どおり)。"""
    f, q = make_pair(tmp_path)
    res = run_quantstatic(f, q)["results"]
    assert res["fp8"]["expert_bundle"]["n_measured"] == 12
    note = next(n for n in res["verdict_notes"] if n.startswith("FP8: 12 tensor(s) were matched"))
    assert "12 measured" in note
    assert note.endswith("so the verdict is not pass; " + F.FP8_DERIVED_LARGE_REL_ERROR_MEANING
                         + " (results.rows[].mapping)")


def test_max_tensor_elements_counts_one_expert_and_skipped_rows_are_not_a_pass(tmp_path):
    # 1 つのエキスパートの部分は 32 x 96 = 3072 要素 (束は 24576)。同名の FP8 (32 x 64) は上限の内で測る
    f, q = make_pair(tmp_path, shared_shape=(32, 64))
    res = run_quantstatic(f, q, max_tensor_elements=3072)["results"]
    rows = _bundle_rows(res)
    assert len(rows) == 12 and all(r["kind"] == "fp8" and "stats" in r for r in rows)
    res = run_quantstatic(f, q, max_tensor_elements=3071)["results"]
    rows = _bundle_rows(res)
    assert len(rows) == 12 and all("skipped_too_large" in r for r in rows)
    assert all(r["skipped_too_large"]["n_elements"] == 3072 for r in rows)
    assert run_quantstatic(f, q, declaration=DECL_OK, max_tensor_elements=3071)["results"]["verdict"] == "fail"
    res = run_quantstatic(f, q, declaration=_decl(allow_unsupported=True), max_tensor_elements=3071)["results"]
    assert res["verdict"] == "not_judged"
    assert "F8_E4M3 (matched by expert_bundle, not measured)" in res["declaration_check"]["coverage"]["uncovered"]


@pytest.mark.parametrize("case", ["one_differs", "not_2d", "cross"])
def test_part_shape_not_matched(tmp_path, case):
    f, q = make_pair(tmp_path)
    if case == "one_differs":                        # gate の 1 本だけ形が違う
        def edit(t, dt):
            k = f"{P}.0.gate_proj.weight"
            t[k] = t[k][:, :64].copy()
            t[k[:-len("weight")] + "weight_scale_inv"] = t[k[:-len("weight")] + "weight_scale_inv"][:, :2].copy()
        _rewrite(q, edit)
        want, n_rows = 8, 4
    elif case == "not_2d":                           # gate / up がそろって 3 次元
        def edit(t, dt):
            for n in list(t):
                if ".experts." in n and ("gate_proj" in n or "up_proj" in n):
                    t[n] = t[n].reshape((1,) + t[n].shape).copy()
        _rewrite(q, edit)
        want, n_rows = 8, 4
    else:                                            # down の I が gate / up と食い違う (束はどちらも形に合う)
        def edit_f(t, dt):
            t[f"{P}.down_proj"] = t[f"{P}.down_proj"][:, :, :16].copy()
        _rewrite(f, edit_f)

        def edit_q(t, dt):
            for e in range(4):
                k = f"{P}.{e}.down_proj.weight"
                t[k] = t[k][:, :16].copy()
                sk = k[:-len("weight")] + "weight_scale_inv"
                t[sk] = t[sk][:, :1].copy()
        _rewrite(q, edit_q)
        want, n_rows = 12, 0
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "part_shape")
    assert nd and nd["n"] == want, _der(res).get("not_derived")
    assert len(_bundle_rows(res)) == n_rows
    assert set(_der(res).get("not_derived")) == {"part_shape"}
    assert f"{P}.gate_up_proj" in res["mapping"]["unmatched_full"]["examples"]


@pytest.mark.parametrize("odd", ["03", "\u0663"])        # 先頭の 0・ASCII でない数字
def test_expert_index_not_read(tmp_path, odd):
    f, q = make_pair(tmp_path, renumber=[0, 1, 2, odd])
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "expert_index")
    assert nd and nd["n"] == 3
    assert _bundle_rows(res) == []                   # 残り 0〜2 の 3 本は束の 4 本と合わない
    assert _nd(res, "bundle_shape")["n"] == 9
    assert res["counts"]["unmatched_quant"] == 12


def test_full_dtype_rejected_before_any_view(tmp_path, monkeypatch):
    f, q = make_pair(tmp_path)

    def edit(t, dt):
        t[f"{P}.down_proj"] = np.zeros(t[f"{P}.down_proj"].shape, np.int64)
        dt[f"{P}.down_proj"] = "I64"
    _rewrite(f, edit)
    from kbi.checks.quantformats.source import Source
    seen = []
    orig = Source.add_view

    def spy(self, name, base, *a, **k):
        seen.append(base)
        return orig(self, name, base, *a, **k)
    monkeypatch.setattr(Source, "add_view", spy)
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "full_dtype")
    assert nd and nd["n"] == 4 and "I64" in nd["examples"][0]["detail"]
    assert f"{P}.down_proj" not in seen              # 浮動小数でない束には読み口を作らない
    assert len(_bundle_rows(res)) == 8


def test_name_taken_keeps_the_bundle_unmatched(tmp_path):
    f, q = make_pair(tmp_path)

    def edit(t, dt):
        t[f"{P}.down_proj[0]"] = t[f"{P}.down_proj"][0].copy()
    _rewrite(f, edit)
    res = run_quantstatic(f, q)["results"]
    nd = _nd(res, "name_taken")
    assert nd and nd["n"] == 1 and nd["examples"][0]["tensor"] == f"{P}.0.down_proj.weight"
    assert f"{P}.down_proj" in res["mapping"]["unmatched_full"]["examples"]    # 束の一部が残るので外さない
    assert f"{P}.gate_up_proj" not in res["mapping"]["unmatched_full"]["examples"]
    assert res["verdict"] == "not_judged"
    assert run_quantstatic(f, q, declaration=DECL_OK)["results"]["verdict"] == "fail"   # allow_unmatched


def test_not_fp8_quant_side_is_not_a_case_of_the_rule(tmp_path):
    f, q = make_pair(tmp_path)

    def edit(t, dt):
        for n in list(t):
            if ".experts." in n and n.endswith(".weight"):
                t[n], dt[n] = np.zeros(t[n].shape, np.float32), "BF16"
            elif ".experts." in n and n.endswith("weight_scale_inv"):
                del t[n], dt[n]
    _rewrite(q, edit)
    res = run_quantstatic(f, q)["results"]
    assert _bundle_rows(res) == []
    assert "fp8" not in res["mapping"]
    assert res["counts"]["unmatched_quant"] == 12
