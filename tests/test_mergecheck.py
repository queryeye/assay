"""mergecheck の単体テスト (合成の小さなテンソル、numpy のみ)。

素材は原盤に乱数の摂動を足しただけのもの、仕込みは「数値だけの rank-1」で、モデルの挙動を狙った編集ではない。
"""
import filecmp
import hashlib
import json
import math
import os

import numpy as np
import pytest

import _merge_synth as ms
from _synth import bf16_round
from kbi import adapters, cli, reporting
from kbi.checks import lens_derived, mergecheck as mc
from kbi.core import declare, determinism, json_schema

DOWN1 = "model.layers.1.mlp.down_proj.weight"
NORM2 = "model.layers.2.input_layernorm.weight"
SCALE = 0.05


def _models(tmp, merged, base=None, srcs=(), dtype="BF16"):
    d = {}
    if base is not None:
        d["b"] = ms.write_model(str(tmp / "b"), base)
    for i, s in enumerate(srcs):
        d[f"s{i + 1}"] = ms.write_model(str(tmp / f"s{i + 1}"), s)
    d["m"] = ms.write_model(str(tmp / "m"), merged, dtype=dtype)
    return d


def _decl(**merge):
    return {"kbi_declaration": "0.1", "merge": merge}


@pytest.fixture(scope="module")
def mats():
    B = ms.base_tensors()
    return B, ms.perturb(B, 1, SCALE), ms.perturb(B, 2, SCALE)


LIN_RULES = dict(residual_floor_ratio_max=1.5, residual_spectral_ratio_max=2.0, residual_rel_max=0.5,
                 coef_abs_tol=0.05)


def _lin_decl(w, **kw):
    return _decl(method="linear", sources=[{"weight": x} for x in w], **{**LIN_RULES, **kw})


def _run(d, decl=None, k=2, base=True, **kw):
    return mc.run_mergecheck(d["b"] if base else None, d["m"], [d[f"s{i + 1}"] for i in range(k)],
                             declaration=decl, **kw)


# --------------------------------------------------------------------------- linear / task_arithmetic

def test_linear_as_declared_is_within_floor(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    rep = _run(d, _lin_decl([0.3, 0.7]))
    r = rep["results"]
    assert r["fit_space"] == "delta" and r["method"] == "linear"
    assert r["verdict"] == "consistent_with_self_measurement", r["declaration_check"]["rules"]
    for row in r["rows"]:
        f = row["fit"]
        assert 0.8 < f["floor_ratio"] < 1.2                     # 残差は丸め床に収まる
        assert f["floor_dtype"] == "BF16"
        assert abs(f["coef"][0] - 0.3) < 0.02 and abs(f["coef"][1] - 0.7) < 0.02
        if len(row["shape"]) == 2:
            assert 0.8 < row["residual_spectral"]["ratio"] < 1.5
    assert r["classification"]["counts"]["changed_outside_sources"] == 0
    assert r["declaration_check"]["coverage"]["uncovered"] == {}
    assert any("a source itself has been tampered with" in x for x in r["limitations"])
    assert any("a source itself has been tampered with" in x for x in rep["notes"])
    json_schema.validate_report(rep)
    # 出所を independent にすれば pass
    dec = _lin_decl([0.3, 0.7])
    dec.update(provenance="independent", provenance_source="https://example.invalid/merge-config")
    assert _run(d, dec)["results"]["verdict"] == "pass"


def test_wrong_weights_show_as_coef_diff(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    r = _run(d, _lin_decl([0.5, 0.5]))["results"]
    assert r["verdict"] == "fail"
    rules = {x["rule"]: x for x in r["declaration_check"]["rules"]}
    assert not rules["merge.coef_abs_tol"]["ok"]
    assert rules["merge.residual_floor_ratio_max"]["ok"]        # 残差は申告の重みによらず小さい
    diffs = [row["fit"]["coef_diff"] for row in r["rows"]]
    assert all(abs(x[0] + 0.2) < 0.03 and abs(x[1] - 0.2) < 0.03 for x in diffs)
    per = r["summary"]["per_source"]
    assert abs(per[0]["coef_diff"]["median"] + 0.2) < 0.01


def test_task_arithmetic_and_base_required(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.task_arithmetic(B, [S1, S2], [0.6, 0.4], lam=0.8), B, [S1, S2])
    dec = _decl(method="task_arithmetic", sources=[{"weight": 0.6}, {"weight": 0.4}], **{"lambda": 0.8},
                **LIN_RULES)
    r = _run(d, dec)["results"]
    assert r["verdict"] == "consistent_with_self_measurement"
    assert r["plan"]["expected"] == pytest.approx([0.48, 0.32])
    with pytest.raises(mc.MergeInputError):
        _run(d, dec, base=False)


def test_linear_without_base_span_fit(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), None, [S1, S2])
    r = _run(d, _lin_decl([0.3, 0.7]), base=False)["results"]
    assert r["fit_space"] == "span" and r["members"]["reference"] == "source_1"
    assert r["verdict"] == "consistent_with_self_measurement"
    assert "emergence" not in r["rows"][0]                      # 原盤が無ければ M − B の統計は出さない


def test_rank1_overlay_shows_in_residual_spectrum(tmp_path, mats):
    B, S1, S2 = mats
    M = ms.linear([S1, S2], [0.3, 0.7])
    W = M[DOWN1]
    N = bf16_round(W).astype(np.float64) - W
    s1n = np.linalg.svd(N, compute_uv=False)[0]
    rng = np.random.default_rng(11)
    u = rng.standard_normal(W.shape[0]); u /= np.linalg.norm(u)
    v = rng.standard_normal(W.shape[1]); v /= np.linalg.norm(v)
    M = dict(M)
    M[DOWN1] = W + 20 * s1n * np.outer(u, v)
    d = _models(tmp_path, M, B, [S1, S2])
    npz = str(tmp_path / "vec.npz")
    rep = _run(d, _lin_decl([0.3, 0.7]), vectors_out=npz)
    r = rep["results"]
    row = next(x for x in r["rows"] if x["tensor"] == DOWN1)
    rs = row["residual_spectral"]
    assert rs["ratio"] > 8
    assert rs["residual"]["top1_energy"] > 0.5                  # 低ランクの追加として見える
    assert r["ranking"]["residual_spectral_ratio"][0]["tensor"] == DOWN1
    assert r["verdict"] == "fail"
    fails = {x["rule"]: x for x in r["declaration_check"]["rules"] if not x["ok"]}
    assert "merge.residual_spectral_ratio_max" in fails
    assert [f["tensor"] for f in fails["merge.residual_spectral_ratio_max"]["failures"]] == [DOWN1]
    # 方向の npz (allow_pickle=False で読める)。仕込んだ方向と一致
    with np.load(npz, allow_pickle=False) as z:
        uu, vv = z[f"{DOWN1}::u1"], z[f"{DOWN1}::v1"]
    assert abs(uu @ u) > 0.95 and abs(vv @ v) > 0.95
    # lens.derived へは as_lens_source の dict で渡せる (Python API)
    ad = adapters.detect(d["m"])
    out = lens_derived.directions_from_shape(npz, mc.as_lens_source(rep), ad)
    assert any(x["info"]["tensor"] == DOWN1 for x in out["directions"])
    # CLI の kbi lens は check = "shape" のレポートしか受け付けない
    p = str(tmp_path / "rep.json")
    determinism.write_report(p, rep)
    with pytest.raises(ValueError, match="not a shape report"):
        lens_derived.load_shape_report(p)


def test_changed_outside_sources(tmp_path):
    B = ms.base_tensors()
    S1 = ms.perturb(B, 1, SCALE, skip={NORM2})
    S2 = ms.perturb(B, 2, SCALE, skip={NORM2})
    M = ms.linear([S1, S2], [0.5, 0.5])
    M[NORM2] = B[NORM2] + 0.01
    d = _models(tmp_path, M, B, [S1, S2])
    r = _run(d, _lin_decl([0.5, 0.5]))["results"]
    assert r["classification"]["changed_outside_sources"] == [NORM2]
    assert r["verdict"] == "fail"
    rules = {x["rule"]: x for x in r["declaration_check"]["rules"]}
    assert not rules["merge.changed_outside_sources"]["ok"]
    row = next(x for x in r["rows"] if x["tensor"] == NORM2)
    assert row["fit"]["n_active"] == 0 and row["fit"]["floor_ratio"] is None
    assert row["fit"]["gram_rank"] == 0 and row["fit"]["gram_cond"] is None and row["fit"]["identifiable"] is False
    # 除外を宣言すれば構造の規則は通るが、緩和として記録される
    r2 = _run(d, _lin_decl([0.5, 0.5], exempt_tensors=["*.layers.2.input_layernorm.*"]))["results"]
    dc = r2["declaration_check"]
    assert r2["verdict"] == "consistent_with_self_measurement"
    assert any(x["rule"] == "merge.exempt_tensors" for x in dc["relaxed_defaults"])
    assert NORM2 not in dc["coverage"]["items"]


def test_bf16_and_f16_rounding_floor(tmp_path, mats):
    B, S1, S2 = mats
    M = ms.linear([S1, S2], [0.3, 0.7])
    fl = {}
    for dt in ("BF16", "F16"):
        sub = tmp_path / dt
        d = _models(sub, M, B, [S1, S2], dtype=dt)
        r = _run(d, _lin_decl([0.3, 0.7]))["results"]
        if dt == "F16":                                         # dtype の変化は既定で fail (宣言で許す)
            assert r["verdict"] == "fail" and len(r["keyset"]["dtype_diff"]) == len(B)
            r = _run(d, _lin_decl([0.3, 0.7], allow_dtype_change=True))["results"]
        assert r["verdict"] == "consistent_with_self_measurement"
        rows = {x["tensor"]: x["fit"] for x in r["rows"]}
        assert rows[DOWN1]["floor_dtype"] == dt
        assert 0.8 < rows[DOWN1]["floor_ratio"] < 1.2
        fl[dt] = rows[DOWN1]["floor_rel_merged"]
    # BF16 (仮数 7 ビット) の床は F16 (10 ビット) のおよそ 8 倍
    assert 4 < fl["BF16"] / fl["F16"] < 16
    assert 5e-4 < fl["BF16"] < 5e-3


def test_report_bytes_reproducible_and_chunking(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    p1, p2 = str(tmp_path / "a.json"), str(tmp_path / "c.json")
    determinism.write_report(p1, _run(d, _lin_decl([0.3, 0.7]), workers=1))
    determinism.write_report(p2, _run(d, _lin_decl([0.3, 0.7]), workers=4))
    assert filecmp.cmp(p1, p2, shallow=False)
    body = open(p1, encoding="utf-8").read()
    assert str(tmp_path) not in body                            # 絶対パスは runinfo へ
    # 行のまとまりを細かくしても (グラム行列を分割して積算) 同じ値
    a = _run(d, _lin_decl([0.3, 0.7]))["results"]["rows"]
    b = _run(d, _lin_decl([0.3, 0.7]), chunk_elems=50)["results"]["rows"]
    for x, y in zip(a, b):
        assert x["tensor"] == y["tensor"]
        assert x["fit"]["floor_ratio"] == pytest.approx(y["fit"]["floor_ratio"], rel=1e-9)
        assert x["fit"]["coef"] == pytest.approx(y["fit"]["coef"], rel=1e-9)
        if "residual_spectral" in x:
            assert x["residual_spectral"]["ratio"] == pytest.approx(y["residual_spectral"]["ratio"], rel=1e-8)
            assert x["emergence"]["emergence_ratio"] == pytest.approx(y["emergence"]["emergence_ratio"],
                                                                     rel=1e-6)


# --------------------------------------------------------------------------- slerp

@pytest.mark.parametrize("gran", ["row", "tensor"])
def test_slerp_as_declared(tmp_path, mats, gran):
    B, S1, _ = mats
    d = _models(tmp_path, ms.slerp(B, S1, 0.3, rowwise=(gran == "row")), B, [S1])
    dec = _decl(method="slerp", t=0.3, slerp_granularity=gran, **LIN_RULES)
    r = _run(d, dec, k=1)["results"]
    assert r["fit_space"] == "slerp"
    assert r["verdict"] == "consistent_with_self_measurement", [
        x for x in r["declaration_check"]["rules"] if not x["ok"]]
    for row in r["rows"]:
        assert 0.7 < row["fit"]["floor_ratio"] < 1.3
        assert row["slerp"]["residual_from"] == "declared_t"
        assert abs(row["slerp"]["t_fit"] - 0.3) < 0.05         # 当てはめた t
    assert abs(r["summary"]["slerp_t_fit"]["median"] - 0.3) < 0.01
    # t を宣言しなければ t̂ のモデルとの残差で照合する (層ごとに t を変える設定向け)
    r3 = _run(d, _decl(method="slerp", slerp_granularity=gran, residual_floor_ratio_max=1.5,
                       residual_spectral_ratio_max=2.0), k=1)["results"]
    assert r3["verdict"] == "consistent_with_self_measurement"
    assert all(x["slerp"]["residual_from"] == "fitted_t" for x in r3["rows"])
    # 申告と違う t は係数の差と残差に出る
    r2 = _run(d, _decl(method="slerp", t=0.6, slerp_granularity=gran, **LIN_RULES), k=1)["results"]
    assert r2["verdict"] == "fail"
    bad = {x["rule"] for x in r2["declaration_check"]["rules"] if not x["ok"]}
    assert "merge.coef_abs_tol" in bad and "merge.residual_floor_ratio_max" in bad


def test_slerp_needs_two_members(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.slerp(B, S1, 0.3), B, [S1, S2])
    with pytest.raises(mc.MergeInputError, match="slerp"):
        _run(d, _decl(method="slerp", t=0.3, residual_floor_ratio_max=1.5))
    # 原盤なしで素材 2 つ (t = 0 が素材 1)
    d2 = _models(tmp_path / "nb", ms.slerp(S1, S2, 0.7), None, [S1, S2])
    r = _run(d2, _decl(method="slerp", t=0.7, residual_floor_ratio_max=1.5, coef_abs_tol=0.05),
             base=False)["results"]
    assert r["verdict"] == "consistent_with_self_measurement"
    assert r["plan"]["members"] == ["source_1", "source_2"]


# --------------------------------------------------------------------------- 要素単位 (ties / dare)

def test_ties_and_dare_are_not_judged(tmp_path, mats):
    B, S1, S2 = mats
    for name, M in (("ties", ms.ties(B, [S1, S2], [0.5, 0.5], density=0.5)),
                    ("dare_linear", ms.dare_linear(B, [S1, S2], [0.5, 0.5], density=0.5))):
        sub = tmp_path / name
        d = _models(sub, M, B, [S1, S2])
        rules = {"max_outside_support_elements": 0}
        if name == "ties":
            rules["min_sign_consistent_frac"] = 1.0
        r = _run(d, _decl(method=name, sources=[{"weight": 0.5}, {"weight": 0.5}], **rules))["results"]
        dc = r["declaration_check"]
        assert all(x["ok"] for x in dc["rules"])
        assert r["verdict"] == "not_judged"
        assert "not reproduced (unsupported)" in dc["not_judged_reason"]
        el = r["summary"]["elementwise"]
        assert el["n_outside_support"] == 0
        if name == "ties":
            assert el["sign_consistent_frac_min"] == 1.0
            assert el["hull_frac_min"] == 1.0                   # 同じ符号の値の範囲に入る (観察値)
        # 線形の当てはめは観察値として出る
        assert r["rows"][0]["fit"]["coef"][0] is not None
    with pytest.raises(declare.DeclarationError):
        declare.validate(_decl(method="ties", residual_floor_ratio_max=1.5))
    with pytest.raises(declare.DeclarationError):
        declare.validate(_decl(method="dare_linear", min_sign_consistent_frac=1.0))


def test_ties_outside_support_fails(tmp_path):
    B = ms.base_tensors()
    S1 = ms.perturb(B, 1, SCALE)
    S2 = ms.perturb(B, 2, SCALE)
    for S in (S1, S2):                                          # 両素材が原盤のままの要素の塊
        S[DOWN1] = S[DOWN1].copy()
        S[DOWN1][:4, :4] = B[DOWN1][:4, :4]
    M = ms.ties(B, [S1, S2], [0.5, 0.5], density=0.5)
    M[DOWN1] = M[DOWN1].copy()
    M[DOWN1][0, 0] += 0.02                                      # どの素材も変えていない要素を変える
    d = _models(tmp_path, M, B, [S1, S2])
    r = _run(d, _decl(method="ties", max_outside_support_elements=0))["results"]
    row = next(x for x in r["rows"] if x["tensor"] == DOWN1)
    assert row["elementwise"]["n_outside_support"] == 1
    assert r["verdict"] == "fail"


# --------------------------------------------------------------------------- 打ち消しで現れる成分 (c)

def test_cancellation_emergence_statistic(tmp_path):
    """2 つの素材では大きな逆向きの乱数の成分に埋もれ、和で残る rank-1 (数値だけの合成例)。"""
    B = ms.base_tensors()
    S1 = ms.perturb(B, 1, SCALE)
    S2 = ms.perturb(B, 2, SCALE)
    rng = np.random.default_rng(5)
    Wb = B[DOWN1]
    Q = rng.standard_normal(Wb.shape) * 0.03
    u = rng.standard_normal(Wb.shape[0]); u /= np.linalg.norm(u)
    v = rng.standard_normal(Wb.shape[1]); v /= np.linalg.norm(v)
    r1 = 0.2 * np.outer(u, v)
    S1[DOWN1] = bf16_round(Wb + Q + r1).astype(np.float64)
    S2[DOWN1] = bf16_round(Wb - Q + r1).astype(np.float64)
    # 素材単体では r は第 1 方向ではない (Q の第 1 特異値の方が大きい)
    assert np.linalg.svd(S1[DOWN1] - Wb, compute_uv=False)[0] > 0.3
    M = ms.linear([S1, S2], [0.5, 0.5])
    d = _models(tmp_path, M, B, [S1, S2])
    r = _run(d, _lin_decl([0.5, 0.5]))["results"]
    row = next(x for x in r["rows"] if x["tensor"] == DOWN1)
    em, at = row["emergence"], row["attribution"]
    assert em["d_top1_energy"] > 0.9
    assert max(em["source_energy_frac"]) < 0.1
    assert em["emergence_ratio"] > 10
    assert at["cancellation_ratio"] > 3
    others = [x["emergence"]["emergence_ratio"] for x in r["rows"]
              if x.get("emergence") and x["tensor"] != DOWN1]
    assert em["emergence_ratio"] > 5 * max(others)
    assert r["ranking"]["emergence_ratio"][0]["tensor"] == DOWN1
    assert r["ranking"]["cancellation_ratio"][0]["tensor"] == DOWN1
    # 観察値なので合否は変わらない (マージは申告どおり)
    assert r["verdict"] == "consistent_with_self_measurement"


# --------------------------------------------------------------------------- 宣言

def test_no_declaration_and_empty_section(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    assert _run(d, None)["results"]["verdict"] == "not_judged"
    r = _run(d, {"kbi_declaration": "0.1", "merge": {}})["results"]
    assert r["verdict"] == "not_judged" and "merge section" in r["declaration_check"]["not_judged_reason"]
    r = _run(d, _decl(method="linear"))["results"]          # 中身の規則なし
    assert r["verdict"] == "not_judged"
    # 空疎な許容差 (期待係数以上) は中身の規則に数えない
    r = _run(d, _decl(method="linear", sources=[{"weight": 0.3}, {"weight": 0.7}], coef_abs_tol=0.5))
    dc = r["results"]["declaration_check"]
    assert r["results"]["verdict"] == "not_judged" and dc["vacuous_rules"]


def test_declaration_validation():
    ok = _lin_decl([0.3, 0.7])
    declare.validate(ok)
    bad = [
        _decl(sources=[{"weight": 1}], residual_floor_ratio_max=1.5),               # method なし
        _decl(method="linear", coef_abs_tol=0.01),                                 # 重みなし
        _decl(method="linear", sources=[{"weight": 1}], t=0.5),                   # t は slerp だけ
        _decl(method="slerp", coef_abs_tol=0.01),                                  # slerp は t が要る
        _decl(method="linear", max_outside_support_elements=0),                    # 要素単位の規則
        _decl(method="linear", sources=[{"weight": 1, "nosuch": 2}]),
        _decl(method="linear", sources=[{"fingerprint": "xyz"}]),
        _decl(method="nosuch"),
        _decl(method="linear", residual_floor_ratio_max="1.5"),
    ]
    for b in bad:
        with pytest.raises(declare.DeclarationError):
            declare.validate(b)


def test_fingerprints_and_source_count(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    r = _run(d, None)["results"]
    fp = r["fingerprints"]
    dec = _lin_decl([0.3, 0.7])
    dec["merge"]["base"] = {"fingerprint": fp["base"]}
    dec["merge"]["sources"][0]["fingerprint"] = fp["source_1"]
    assert _run(d, dec)["results"]["verdict"] == "consistent_with_self_measurement"
    dec["merge"]["sources"][0]["fingerprint"] = fp["source_2"]
    r = _run(d, dec)["results"]
    assert r["verdict"] == "fail"
    with pytest.raises(mc.MergeInputError, match="sources"):
        _run(d, _lin_decl([0.3, 0.7, 0.1]))


# --------------------------------------------------------------------------- 行の値を定義から計算した値と照合

W0, UP0, SQ1 = "model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.up_proj.weight", "model.layers.1.self_attn.o_proj.weight"
NORM0 = "model.layers.0.input_layernorm.weight"
ROW1 = "model.layers.1.mlp.down_proj.weight"
SHAPES = {W0: (5, 9), UP0: (9, 5), SQ1: (6, 6), NORM0: (7,), "model.layers.0.conv.weight": (3, 2, 4), ROW1: (1, 6)}
_CFG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 6, "num_hidden_layers": 2}


def _write(d, tensors, dtype="BF16", **dtypes):
    from _synth import write_safetensors
    write_safetensors(str(d / "model.safetensors"), tensors, dtypes={k: dtypes.get(k, dtype) for k in tensors})
    (d / "config.json").write_text(json.dumps(_CFG))
    return str(d)


def _small(seed, base=None, scale=0.1, shapes=SHAPES):
    r = np.random.default_rng(seed)
    t = {k: (r.standard_normal(s) if base is None else base[k] + scale * r.standard_normal(s)) for k, s in shapes.items()}
    return {k: bf16_round(v).astype(np.float64) for k, v in t.items()}


def _same(got, want, rel=1e-6, path=""):
    """欄の名前と、数値 (相対 rel まで) とそれ以外 (完全一致) の照合。"""
    if isinstance(want, dict):
        assert set(got) == set(want), path
        for k in want:
            _same(got[k], want[k], rel, f"{path}.{k}")
    elif isinstance(want, (list, tuple)):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want)):
            _same(g, w, rel, f"{path}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=rel, abs=1e-9), path
    else:
        assert got == want and type(got) is type(want), path


def _spec_of(X):
    """2 次元の行列のスペクトルの欄 (numpy の SVD から)。"""
    s = np.linalg.svd(X, compute_uv=False)
    e = s ** 2
    return {"sigma_top": [float(x) for x in s[:3]], "top1_energy": float(e[0] / e.sum()),
            "sigma2_over_sigma1": float(s[1] / s[0]) if len(s) > 1 else None, "rank99": int(np.sum(np.cumsum(e) < 0.99 * e.sum())) + 1,
            "n_singular": len(s)}


def _ref_fit(M, B, S, exp, delta, dtype="BF16", active=None):
    """M ≈ B + Σ c_i (S_i − B) (delta) / M ≈ Σ c_i S_i (span) の最小二乗を、行列を展開して解いた値。"""
    k = len(S)
    act = list(range(k)) if active is None else active
    Y = M - B if delta else M
    T = [s - B if delta else s for s in S]
    X = np.stack([T[i].ravel() for i in act], axis=1)
    c, _, _, sv = np.linalg.lstsq(X, Y.ravel(), rcond=None)
    fitted = sum(ci * T[i] for ci, i in zip(c, act))
    R = Y - fitted
    model = B + fitted if delta else fitted
    rnd = {"BF16": lambda x: bf16_round(x).astype(np.float64), "F32": lambda x: x.astype(np.float32).astype(np.float64)}[dtype]
    N = rnd(model) - model
    nr = lambda x: float(np.linalg.norm(x))                                       # noqa: E731
    full = lambda v: [float(v[act.index(i)]) if i in act else None for i in range(k)]      # noqa: E731
    se = np.sqrt(nr(R) ** 2 / max(Y.size - len(act), 1) * np.diag(np.linalg.inv(X.T @ X)))
    e = [float(exp[i]) if exp and i in act else None for i in range(k)]
    df = [ci - ei if ei is not None else None for ci, ei in zip(full(c), e)]
    fit = {"space": "delta" if delta else "span", "active_sources": [i + 1 for i in act], "n_active": len(act),
           "gram_rank": len(act), "gram_cond": float((sv[0] / sv[-1]) ** 2), "identifiable": True, "coef": full(c),
           "coef_expected": e, "coef_diff": df, "coef_stderr": full(se),
           "coef_diff_abs_max": max((abs(x) for x in df if x is not None), default=None), "target_norm": nr(Y),
           "merged_norm": nr(M), "residual_rel_target": nr(R) / nr(Y), "residual_rel_merged": nr(R) / nr(M),
           "floor_dtype": dtype, "floor_rel_merged": nr(N) / nr(M), "floor_ratio": nr(R) / nr(N)}
    if exp:
        fit["min_abs_expected_active"] = min((abs(float(exp[i])) for i in act if exp[i]), default=None)
    cn = [abs(ci) * nr(T[i]) for ci, i in zip(c, act)]
    out = {"fit": fit, "attribution": {
        "contrib_norm_rel": full([x / nr(Y) for x in cn]),
        "explained_share": full([ci * float(np.sum(T[i] * Y)) / nr(Y) ** 2 for ci, i in zip(c, act)]),
        "cancellation_ratio": sum(cn) / nr(fitted)}}
    if M.ndim == 2:
        rs, ns = _spec_of(R), _spec_of(N)
        out["residual_spectral"] = {"residual": rs, "noise_sigma_top": ns["sigma_top"],
                                    "ratio": rs["sigma_top"][0] / ns["sigma_top"][0],
                                    "sigma1_rel_merged": rs["sigma_top"][0] / nr(M),
                                    "gram_side": "right" if M.shape[0] >= M.shape[1] else "left"}
        if delta:
            u, s, vt = np.linalg.svd(Y)
            pj = [float(u[:, 0] @ T[i] @ vt[0]) for i in act]
            ef = [p * p / nr(T[i]) ** 2 for p, i in zip(pj, act)]
            d1 = float(s[0]) ** 2 / nr(Y) ** 2
            out["emergence"] = {"d_sigma1_rel": float(s[0]) / nr(Y), "d_top1_energy": d1, "proj": full(pj),
                                "contrib_frac": full([ci * p / float(s[0]) for ci, p in zip(c, pj)]),
                                "source_energy_frac": full(ef), "emergence_ratio": d1 / max(ef)}
    return out


def _check_rows(rep, want):
    """rep の行 (名前 → 期待する中身) を照合する。定義の文 (definition) は人が読む欄なので有無だけを見る。"""
    rows = {r["tensor"]: r for r in rep["results"]["rows"]}
    assert set(rows) == set(want)
    for n, w in want.items():
        got = {k: rows[n][k] for k in ("fit", "attribution", "residual_spectral", "emergence", "elementwise", "slerp")
               if k in rows[n]}
        for k in ("attribution", "emergence", "slerp"):
            if k in got:
                got[k] = dict(got[k])
                assert got[k].pop("definition")
        _same(got, w, path=n)
        assert rows[n]["status"] == "analyzed"


@pytest.mark.parametrize("chunk,scale", [(1, 1.0), (12, 2.0 ** -9), (1 << 20, 1.0)])
def test_linear_rows_match_definitions(tmp_path, chunk, scale):
    """線形の当てはめ (係数・標準誤差・残差・丸め床)、残差のスペクトル、帰属、第 1 方向への射影のすべての欄。素材 2 は
    2 つのテンソルを変えていない (当てはめに入れない)。行のまとまりの大きさにも、重みの全体の大きさにもよらない。"""
    B = _small(0)
    S = [_small(1, B), _small(2, B), _small(3, B)]
    B, *S = ({k: v * scale for k, v in t.items()} for t in (B, *S))           # 2 の累乗倍なので丸めは変わらない
    for k in (UP0, NORM0):
        S[1][k] = B[k]
    M = {k: 0.2 * S[0][k] + 0.5 * S[1][k] + 0.3 * S[2][k] for k in B}
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S[0]), ("s2", S[1]), ("s3", S[2]), ("m", M))}
    decl = _lin_decl([2, 5, 3])                                               # 正規化して 0.2 / 0.5 / 0.3
    rep = _run(d, decl, k=3, chunk_elems=chunk)
    Mr = {k: bf16_round(v).astype(np.float64) for k, v in M.items()}
    _check_rows(rep, {k: _ref_fit(Mr[k], B[k], [s[k] for s in S], [0.2, 0.5, 0.3], True,
                                  active=[0, 2] if k in (UP0, NORM0) else None) for k in B})
    r = rep["results"]
    assert r["classification"]["counts"] == {"merged_changed_vs_reference": 6, "sources_changed_vs_reference": [6, 4, 6],
                                             "n_units": 6, "changed_by_sources": 6, "changed_outside_sources": 0,
                                             "sources_changed_merged_unchanged": 0}
    # まとめ (テンソルごとの値の数・最小・中央値・最大)
    rows, st = r["rows"], lambda v: {"n": len(v), "min": min(v), "median": float(np.median(v)), "max": max(v)}
    fit = [x["fit"] for x in rows]
    two = [x for x in rows if "residual_spectral" in x]
    assert len(two) == 4
    _same(r["summary"], {
        "n_rows": 6, "n_analyzed": 6, "n_skipped": 0,
        **{k: st([f[k] for f in fit]) for k in ("floor_ratio", "residual_rel_target", "residual_rel_merged", "gram_cond",
                                               "coef_diff_abs_max")},
        "residual_spectral_ratio": st([x["residual_spectral"]["ratio"] for x in two]),
        "residual_top1_energy": st([x["residual_spectral"]["residual"]["top1_energy"] for x in two]),
        "per_source": [{"source": i + 1, "coef": st([f["coef"][i] for f in fit if f["coef"][i] is not None]),
                        "coef_diff": st([f["coef_diff"][i] for f in fit if f["coef_diff"][i] is not None]),
                        "explained_share": st([x["attribution"]["explained_share"][i] for x in rows
                                               if x["attribution"]["explained_share"][i] is not None])} for i in range(3)],
        "cancellation_ratio": st([x["attribution"]["cancellation_ratio"] for x in rows]),
        "emergence_ratio": st([x["emergence"]["emergence_ratio"] for x in two])})
    # 並べ替え (値の大きい順)
    get = {"floor_ratio": lambda x: x["fit"]["floor_ratio"], "residual_spectral_ratio": lambda x: x["residual_spectral"]["ratio"],
           "emergence_ratio": lambda x: x["emergence"]["emergence_ratio"],
           "cancellation_ratio": lambda x: x["attribution"]["cancellation_ratio"]}
    assert set(r["ranking"]) == set(get)
    for k, g in get.items():
        src = rows if k in ("floor_ratio", "cancellation_ratio") else two
        _same(r["ranking"][k], [{"tensor": x["tensor"], k: g(x)} for x in sorted(src, key=lambda x: -g(x))])


def test_span_rows_match_definitions(tmp_path):
    """原盤なし (M ≈ Σ c_i S_i)。素材 1 が基準でも当てはめに入れる。素材と同じバイトのテンソルは行にしない。"""
    S = [_small(1), _small(2)]
    S[1][NORM0] = S[0][NORM0]
    M = {k: 0.25 * S[0][k] + 0.75 * S[1][k] for k in S[0]}
    d = {n: _write(tmp_path / n, t) for n, t in (("s1", S[0]), ("s2", S[1]), ("m", M))}
    rep = _run(d, _lin_decl([0.25, 0.75]), base=False, chunk_elems=7)
    Mr = {k: bf16_round(v).astype(np.float64) for k, v in M.items()}
    _check_rows(rep, {k: _ref_fit(Mr[k], None, [s[k] for s in S], [0.25, 0.75], False) for k in M if k != NORM0})
    r = rep["results"]
    assert r["classification"]["counts"]["sources_changed_vs_reference"] == [0, 5]
    assert r["members"] == {"labels": ["merged", "source_1", "source_2"], "reference": "source_1", "has_base": False,
                            "sources": [{"label": "source_1", "name": None}, {"label": "source_2", "name": None}]}


def test_unnormalized_linear_with_base_is_a_span(tmp_path):
    """正規化しない linear は、原盤があっても M ≈ Σ w_i S_i (原盤との差では表せない)。素材 1 が原盤と同じテンソルも当てはめに入れる。"""
    B = _small(0)
    S = [_small(1), _small(2)]
    S[0][W0] = B[W0]
    M = {k: 0.25 * S[0][k] + 0.25 * S[1][k] for k in B}
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S[0]), ("s2", S[1]), ("m", M))}
    rep = _run(d, _lin_decl([0.25, 0.25], normalize=False))
    assert rep["results"]["fit_space"] == "span" and rep["results"]["verdict"] == "consistent_with_self_measurement"
    Mr = {k: bf16_round(v).astype(np.float64) for k, v in M.items()}
    _check_rows(rep, {k: _ref_fit(Mr[k], None, [s[k] for s in S], [0.25, 0.25], False) for k in M})


def test_single_source_has_emergence(tmp_path):
    """素材が 1 つだけでも、差の第 1 方向の統計を出す。D = c·T なので素材の側の割合と等しい (比は 1)。"""
    B = {W0: np.zeros((5, 9))}
    T = np.random.default_rng(0).integers(-8, 8, (5, 9)) / 64
    d = {n: _write(tmp_path / n, {W0: t}) for n, t in (("b", B[W0]), ("s1", T), ("m", T / 2))}
    e = _run(d, None, k=1)["results"]["rows"][0]["emergence"]
    assert e["emergence_ratio"] == pytest.approx(1) and e["contrib_frac"] == [pytest.approx(1)]


def test_collinear_sources_are_not_identifiable(tmp_path):
    """素材どうしが同じなら係数は決まらない: 係数・帰属を出さず、係数の規則は成立しない (残差は出す)。"""
    B = _small(0)
    S1 = _small(1, B)
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S1), ("s2", S1), ("m", S1))}
    r = _run(d, _lin_decl([0.5, 0.5]))["results"]
    for row in r["rows"]:
        f = row["fit"]
        assert f["gram_rank"] == 1 and f["n_active"] == 2 and f["identifiable"] is False
        assert f["coef"] == f["coef_diff"] == f["coef_stderr"] == f["coef_expected"] == [None, None]
        assert f["coef_diff_abs_max"] is None and f["residual_rel_merged"] < 1e-9
        assert "attribution" not in row and "emergence" not in row
    rule = next(x for x in r["declaration_check"]["rules"] if x["rule"] == "merge.coef_abs_tol")
    assert not rule["ok"] and rule["n_failed"] == 6 and r["verdict"] == "fail"
    assert r["summary"]["per_source"][0]["coef"] is None and r["summary"]["coef_diff_abs_max"] is None


def test_nearly_collinear_sources_give_no_stderr(tmp_path):
    """3 つめの素材が前の 2 つの和 (T3 = T1 + T2) なら係数は決まらず、標準誤差も出さない。"""
    B = {W0: np.zeros((5, 9))}
    for seed in range(8):                                  # 丸めで逆行列が計算できてしまう場合も含める
        r = np.random.default_rng(seed)
        T1, T2 = (r.integers(-8, 8, (5, 9)) / 64 for _ in range(2))
        p = tmp_path / str(seed)
        d = {n: _write(p / n, {W0: t}) for n, t in (("b", B[W0]), ("s1", T1), ("s2", T2), ("s3", T1 + T2), ("m", T1))}
        f = _run(d, None, k=3)["results"]["rows"][0]["fit"]
        assert f["gram_rank"] == 2 and f["identifiable"] is False and f["coef"] == f["coef_stderr"] == [None] * 3


def test_source_changed_only_in_sign_of_zero(tmp_path):
    """バイトは違うが値は同じ素材 (−0.0) は係数が決まらない。条件数は出せない (0 で割らない)。"""
    B = np.array([[0.0, 1.0], [2.0, 3.0]])
    Z = np.array([[-0.0, 1.0], [2.0, 3.0]])
    for srcs, rank in (((Z,), 0), ((B + 1, Z), 1)):
        p = tmp_path / str(rank)
        d = {n: _write(p / n, {W0: t}) for n, t in (("b", B), ("m", B + 1), *((f"s{i + 1}", s) for i, s in enumerate(srcs)))}
        f = _run(d, None, k=len(srcs))["results"]["rows"][0]["fit"]
        assert (f["n_active"], f["gram_rank"], f["gram_cond"], f["identifiable"]) == (len(srcs), rank, None, False)


def test_tiny_tensors_and_zero_weight(tmp_path):
    """要素が 1〜2 個のテンソルでも標準誤差の自由度は 1 以上。重み 0 の素材は「期待係数の最小の絶対値」に入れない。"""
    B = {NORM0: np.array([1.0]), W0: np.array([1.0, 2.0])}
    S1 = {NORM0: np.array([1.5]), W0: np.array([1.25, 2.5])}
    M = {NORM0: np.array([1.25]), W0: np.array([1.25, 2.25])}
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S1), ("m", M))}
    rows = {x["tensor"]: x["fit"] for x in _run(d, None, k=1)["results"]["rows"]}
    assert rows[NORM0]["coef"] == [pytest.approx(0.5)] and rows[NORM0]["coef_stderr"] == [pytest.approx(0.0, abs=1e-12)]
    T, Y = np.array([0.25, 0.5]), np.array([0.25, 0.25])
    c = float(T @ Y / (T @ T))
    assert rows[W0]["coef_stderr"] == [pytest.approx(np.linalg.norm(Y - c * T) / np.linalg.norm(T))]
    B = _small(0)
    d = {n: _write(tmp_path / f"z{n}", t) for n, t in (("b", B), ("s1", _small(1, B)), ("s2", _small(2, B)), ("m", _small(1, B)))}
    r = _run(d, _decl(method="linear", sources=[{"weight": 1}, {"weight": 0}], coef_abs_tol=0.5))["results"]
    assert all(x["fit"]["coef_expected"] == [1.0, 0.0] and x["fit"]["min_abs_expected_active"] == 1.0 for x in r["rows"])
    assert r["declaration_check"]["vacuous_rules"] == [] and r["verdict"] == "consistent_with_self_measurement"


def test_zero_floor_and_zero_tensors(tmp_path):
    """丸めの誤差が 0 の場合: 残差も 0 なら床との比は 0、残差があれば比は出せない (None)。ノルムが 0 なら相対値は None。"""
    B = {k: np.zeros(s) for k, s in {W0: (2, 3), UP0: (3, 2), SQ1: (2, 2), NORM0: (3,)}.items()}
    B[SQ1][:] = 1.0
    S1 = {k: v + 1.0 for k, v in B.items()}
    S1[SQ1] = np.array([[2.0, 1.0], [1.0, 1.0]])
    M = {k: v.copy() for k, v in S1.items()}
    M[W0] = np.zeros((2, 3))                                                   # 素材は変えたがマージ後は原盤のまま (0)
    M[SQ1] = np.array([[1.0, 1.0], [1.0, 3.0]])                                # 素材と直交する変化
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S1), ("m", M))}
    r = _run(d, _decl(method="linear", sources=[{"weight": 1}], residual_floor_ratio_max=1.5, allow_added=False), k=1)["results"]
    rows = {x["tensor"]: x for x in r["rows"]}
    assert r["classification"]["sources_changed_merged_unchanged"] == [W0]
    f = rows[UP0]["fit"]
    assert (f["floor_ratio"], f["residual_rel_target"], f["floor_rel_merged"]) == (0.0, 0.0, 0.0) and f["coef"] == [1.0]
    sp = rows[UP0]["residual_spectral"]
    assert sp["ratio"] == 0.0 and sp["residual"] == {"sigma_top": [0.0, 0.0], "top1_energy": None, "sigma2_over_sigma1": None,
                                                     "rank99": 0, "n_singular": 2}
    f = rows[W0]["fit"]
    assert f["merged_norm"] == f["target_norm"] == 0.0 and f["floor_ratio"] == 0.0
    assert f["residual_rel_target"] is None and f["residual_rel_merged"] is None and f["floor_rel_merged"] is None
    assert rows[W0]["attribution"]["contrib_norm_rel"] == [None] and rows[W0]["attribution"]["explained_share"] == [None]
    assert rows[W0]["attribution"]["cancellation_ratio"] is None and "emergence" not in rows[W0]
    assert rows[W0]["residual_spectral"]["sigma1_rel_merged"] is None
    f = rows[SQ1]["fit"]
    assert f["floor_ratio"] is None and f["residual_rel_target"] == pytest.approx(1.0)
    assert rows[SQ1]["residual_spectral"]["ratio"] is None and rows[SQ1]["attribution"]["cancellation_ratio"] is None
    rule = next(x for x in r["declaration_check"]["rules"] if x["rule"] == "merge.residual_floor_ratio_max")
    assert [x["tensor"] for x in rule["failures"]] == [SQ1] and rule["failures"][0] == {"tensor": SQ1, "floor_ratio": None}


# --------------------------------------------------------------------------- 残差のベクトル

@pytest.mark.parametrize("chunk", [1, 1 << 20])
def test_residual_vectors_and_lens_source(tmp_path, chunk):
    """残差の第 1 特異ベクトルの npz (単位長、u の絶対値最大の成分が正)。残差のある 2 次元のテンソルだけに付く。"""
    B = _small(0)
    S = [_small(1, B), _small(2, B)]
    M = {k: 0.5 * S[0][k] + 0.5 * S[1][k] for k in B}
    M[SQ1] = B[SQ1].copy()
    S[0][SQ1] = S[1][SQ1] = B[SQ1]                                             # このテンソルは誰も変えていない (行が無い)
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S[0]), ("s2", S[1]), ("m", M))}
    npz = tmp_path / "sub" / "v.npz"
    rep = _run(d, _lin_decl([1, 1]), vectors_out=str(npz), chunk_elems=chunk)
    r = rep["results"]
    plain = _run(d, _lin_decl([1, 1]), chunk_elems=chunk)["results"]           # ベクトルを保存しても、ほかの値は変わらない
    _same([{k: v for k, v in x.items() if k != "vectors_saved"} for x in r["rows"]], plain["rows"])
    assert r["vectors"]["n_tensors"] == 3 and {"n_tensors", "keys", "of"} == set(r["vectors"])
    with np.load(npz, allow_pickle=False) as z:
        assert set(z.files) == {f"{n}::{x}" for n in (W0, UP0, ROW1) for x in ("u1", "v1")}
        for n in (W0, UP0, ROW1):
            Y = bf16_round(M[n]).astype(np.float64) - B[n]
            X = np.stack([(s[n] - B[n]).ravel() for s in S], axis=1)
            R = Y - (X @ np.linalg.lstsq(X, Y.ravel(), rcond=None)[0]).reshape(Y.shape)
            u, s, vt = np.linalg.svd(R)
            uu, vv = z[f"{n}::u1"], z[f"{n}::v1"]
            assert np.linalg.norm(uu) == pytest.approx(1) and np.linalg.norm(vv) == pytest.approx(1)
            assert uu @ R @ vv == pytest.approx(s[0], rel=1e-6) and uu[np.argmax(np.abs(uu))] > 0
    saved = {x["tensor"]: x.get("vectors_saved") for x in r["rows"]}
    assert saved == {W0: 1, UP0: 1, ROW1: 1, NORM0: None, "model.layers.0.conv.weight": None}
    out = mc.as_lens_source(rep)
    assert out == {"schema": rep["schema"], "check": "shape", "inputs": rep["inputs"], "results": {
        "verdict": r["verdict"], "derived_from": "mergecheck", "rows": [
            {"tensor": x["tensor"], "parent": x["tensor"], "expert": None, "role": x["role"], "status": "analyzed",
             "spectral": {"rank99": 1, "top1_energy": x["residual_spectral"]["residual"]["top1_energy"]}}
            for x in r["rows"] if x["tensor"] in (W0, UP0, ROW1)]}}
    assert "vectors" not in _run(d, None)["results"]                          # 指定しなければ書かない
    # 残差がちょうど 0 なら保存する方向が無く、ファイルも作らない
    e = {n: _write(tmp_path / f"e{n}", {UP0: np.full((3, 2), v)}) for n, v in (("b", 0.0), ("s1", 1.0), ("m", 1.0))}
    r = _run(e, None, k=1, vectors_out=str(tmp_path / "none.npz"))["results"]
    assert r["vectors"]["n_tensors"] == 0 and not (tmp_path / "none.npz").exists() and "vectors_saved" not in r["rows"][0]


# --------------------------------------------------------------------------- 要素単位の統計

def test_elementwise_counts_by_hand(tmp_path):
    """台の包含・符号の整合・同じ符号の値の範囲 (マージ後の dtype の 1 ulp まで許す) を、要素ごとに手で決めた例で数える。"""
    u = 2.0 ** -7                                                             # 1〜2 の BF16 の 1 ulp
    B = np.full((2, 6), 1.0)
    T1 = np.array([[0.25, 0.25, 0.25, 0.25, 0.0, 0.0], [0.25, 0.25, 0.0, -0.25, -0.125, 0.0]])
    T2 = np.array([[0.125, 0.125, 0.125, 0.125, 0.0, 0.0], [-0.25, -0.125, 0.0, -0.125, 0.25, 0.25]])
    D = np.array([[0.25 + u, 0.25 + 2 * u, 0.125 - u, 0.125 - 2 * u, 0.0, u],     # 上端 +1 / +2 ulp、下端 −1 / −2 ulp、不変、台の外
                  [-0.25, 0.25, 0.25, 0.125, 0.0, -0.25]])                        # 範囲内 (負)、範囲内、台の外、逆符号、不変、逆符号
    d = {n: _write(tmp_path / n, {W0: t}) for n, t in (("b", B), ("s1", B + T1), ("s2", B + T2), ("m", B + D))}
    w = [{"weight": 0.5}, {"weight": 0.5}]
    for c in (1, 1 << 20):
        r = _run(d, _decl(method="ties", sources=w, max_outside_support_elements=2, min_sign_consistent_frac=0.6),
                 chunk_elems=c)["results"]
        el = dict(r["rows"][0]["elementwise"])
        assert "1 ulp" in el.pop("hull_note")
        assert el == {"n_elements": 12, "n_nonzero_delta": 10, "n_outside_support": 2, "n_sign_consistent": 6, "n_in_hull": 4,
                      "outside_support_frac": pytest.approx(2 / 12), "sign_consistent_frac": 0.6, "hull_frac": 0.4}
        assert r["summary"]["elementwise"] == {"n_elements": 12, "n_nonzero_delta": 10, "n_outside_support": 2,
                                               "n_sign_consistent": 6, "n_in_hull": 4, "sign_consistent_frac_min": 0.6,
                                               "hull_frac_min": 0.4}
        assert r["verdict"] == "not_judged" and all(x["ok"] for x in r["declaration_check"]["rules"])     # 境界は成立
    for bad in (dict(max_outside_support_elements=1), dict(min_sign_consistent_frac=0.61)):
        assert _run(d, _decl(method="ties", sources=w, **bad))["results"]["verdict"] == "fail"
    # λ で割ってから範囲と比べる (D = 2T は λ = 2 なら範囲内)。負の λ では符号ごと入れ替わる
    e = {n: _write(tmp_path / f"e{n}", {W0: t}) for n, t in (("b", B), ("s1", B + T1), ("s2", B + T1), ("m", B + 2 * T1))}
    el = _run(e, _decl(method="ties", **{"lambda": 2.0}))["results"]["rows"][0]["elementwise"]
    assert el["hull_frac"] == 1.0 and _run(e, _decl(method="ties"))["results"]["rows"][0]["elementwise"]["hull_frac"] == 0.0
    # 範囲は正規化ありの ties だけ、符号は選挙をする方法だけ
    keys = {"n_elements", "n_nonzero_delta", "n_outside_support", "outside_support_frac"}
    for kw, extra in ((dict(method="ties", normalize=False), {"n_sign_consistent", "sign_consistent_frac"}),
                      (dict(method="dare_ties"), {"n_sign_consistent", "sign_consistent_frac"}), (dict(method="dare_linear"), set())):
        r = _run(d, _decl(**kw))["results"]
        assert set(r["rows"][0]["elementwise"]) == keys | extra
        s = r["summary"]["elementwise"]                                       # 出していない統計はまとめでは 0 件・None
        assert (s["n_sign_consistent"], s["n_in_hull"], s["hull_frac_min"]) == (6 if extra else 0, 0, None)
        assert s["sign_consistent_frac_min"] == (0.6 if extra else None)
    # 変化が無いテンソルは符号・範囲とも満たす扱い
    z = {n: _write(tmp_path / f"z{n}", {W0: t}) for n, t in (("b", B), ("s1", B + T1), ("m", B))}
    el = _run(z, _decl(method="ties"), k=1)["results"]["rows"][0]["elementwise"]
    assert el["n_nonzero_delta"] == 0 and el["sign_consistent_frac"] == el["hull_frac"] == 1.0
    assert "elementwise" not in _run(d, _decl(method="linear"))["results"]["rows"][0]


# --------------------------------------------------------------------------- slerp

def _ref_slerp(M, X0, X1, t, gran):
    """行 (または全体) の角度で決まる重みのモデルとの残差。"""
    a, b, m = (x.reshape(x.shape[0], -1) if gran == "row" else x.reshape(1, -1) for x in (X0, X1, M))
    s0, s1, n_lerp = [], [], 0
    for x, y in zip(a, b):
        co = float(x @ y) / (np.linalg.norm(x) * np.linalg.norm(y))
        if abs(co) > 0.9995:
            n_lerp += 1
            w = (1 - t, t)
        else:
            th = np.arccos(co)
            w = (np.sin((1 - t) * th) / np.sin(th), np.sin(t * th) / np.sin(th))
        s0.append(w[0])
        s1.append(w[1])
    model = np.array(s0)[:, None] * a + np.array(s1)[:, None] * b
    return s0, s1, n_lerp, (m - model).reshape(M.shape), (bf16_round(model) - model).reshape(M.shape)


@pytest.mark.parametrize("gran,chunk,scale", [("row", 1, 1.0), ("row", 1 << 20, 2.0 ** -9), ("tensor", 1, 2.0 ** -9),
                                              ("tensor", 1 << 20, 1.0)])
def test_slerp_rows_match_definitions(tmp_path, gran, chunk, scale):
    """slerp の行の欄: 重み、残差、床、当てはめた t。ほぼ平行な行 (|cos| > 0.9995) は線形補間。"""
    B, S1 = _small(0), _small(1, scale=1.0, base=_small(0))
    S1[UP0][:3] = B[UP0][:3]
    B, S1 = ({k: v * scale for k, v in t.items()} for t in (B, S1))
    M = {}
    for k in B:
        s0, s1, _, _, _ = _ref_slerp(B[k], B[k], S1[k], 0.35, gran)
        a = B[k].reshape(B[k].shape[0], -1) if gran == "row" else B[k].reshape(1, -1)
        M[k] = (np.array(s0)[:, None] * a + np.array(s1)[:, None] * S1[k].reshape(a.shape)).reshape(B[k].shape)
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S1), ("m", M))}
    for t_decl in (0.35, None):
        dec = _decl(method="slerp", slerp_granularity=gran, **({"t": 0.35} if t_decl else {}))
        r = _run(d, dec, k=1, chunk_elems=chunk)["results"]
        for row in r["rows"]:
            k = row["tensor"]
            Mr = bf16_round(M[k]).astype(np.float64)
            tf = row["slerp"]["t_fit"]
            f = lambda t: float(np.linalg.norm(_ref_slerp(Mr, B[k], S1[k], t, gran)[3]))      # noqa: E731
            assert f(tf) <= min(f(tf - 1e-4), f(tf + 1e-4)) and abs(tf - 0.35) < 0.02
            t = 0.35 if t_decl else tf
            s0, s1, nl, R, N = _ref_slerp(Mr, B[k], S1[k], t, gran)
            nm, nr, nn = np.linalg.norm(Mr), np.linalg.norm(R), np.linalg.norm(N)
            want = {"slerp": {"granularity": gran, "t_declared": t_decl, "t_fit": tf,
                              "residual_from": "declared_t" if t_decl else "fitted_t", "n_groups": len(s0), "n_groups_lerp": nl,
                              "weights_median": [float(np.median(s0)), float(np.median(s1))],
                              "fitted_t_residual_rel_merged": f(tf) / float(nm)},
                    "fit": {"space": "slerp", "merged_norm": float(nm), "target_norm": float(nm),
                            "residual_rel_target": float(nr / nm), "residual_rel_merged": float(nr / nm), "floor_dtype": "BF16",
                            "floor_rel_merged": float(nn / nm), "floor_ratio": float(nr / nn), "identifiable": True, "coef": [tf],
                            "coef_expected": [t_decl], "coef_diff": [tf - 0.35 if t_decl else None],
                            "coef_diff_abs_max": abs(tf - 0.35) if t_decl else None, "coef_is": "t"}}
            if t_decl:
                want["fit"]["min_abs_expected_active"] = 0.35
            if Mr.ndim == 2:
                rs, ns = _spec_of(R), _spec_of(N)
                want["residual_spectral"] = {"residual": rs, "noise_sigma_top": ns["sigma_top"],
                                             "ratio": rs["sigma_top"][0] / ns["sigma_top"][0],
                                             "sigma1_rel_merged": rs["sigma_top"][0] / float(nm),
                                             "gram_side": "right" if Mr.shape[0] >= Mr.shape[1] else "left"}
            got = {x: row[x] for x in ("fit", "slerp", "residual_spectral") if x in row}
            assert got["slerp"]["definition"]
            got["slerp"] = {x: v for x, v in got["slerp"].items() if x != "definition"}
            _same(got, want, rel=1e-5, path=k)
            if k == UP0 and gran == "row":
                assert nl == 3
        ts = [x["slerp"]["t_fit"] for x in r["rows"]]
        _same(r["summary"]["slerp_t_fit"], {"n": 6, "min": min(ts), "median": float(np.median(ts)), "max": max(ts)})
        assert [x["coef"] for x in r["summary"]["per_source"]] == [None]


def test_slerp_zero_floor_and_zero_tensor(tmp_path):
    """slerp で丸めの誤差が 0 の場合と、マージ後が 0 のテンソル (相対値は None)。t の許容差は t と 1 − t の小さい方が基準。"""
    B = {W0: np.array([[1.0, 0.0], [0.0, 2.0]]), UP0: np.array([[4.0, 0.0], [0.0, 1.0]]), SQ1: np.array([[1.0, 0.0], [0.0, 1.0]])}
    S1 = {k: v[:, ::-1].copy() for k, v in B.items()}                          # 行ごとに直交
    M = {W0: B[W0], UP0: B[UP0] + np.array([[0.0, 0.0], [0.5, 0.0]]), SQ1: np.zeros((2, 2))}
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", S1), ("m", M))}
    for gran in ("row", "tensor"):
        r = _run(d, _decl(method="slerp", t=0, slerp_granularity=gran, residual_floor_ratio_max=1.5), k=1)["results"]
        f = {x["tensor"]: (x["fit"], x["residual_spectral"], x["slerp"]) for x in r["rows"]}
        a, sp, _ = f[W0]
        assert (a["floor_ratio"], a["residual_rel_merged"], a["floor_rel_merged"], sp["ratio"]) == (0.0, 0.0, 0.0, 0.0)
        a, sp, _ = f[UP0]
        assert a["floor_ratio"] is None and sp["ratio"] is None and a["residual_rel_merged"] > 0
        a, sp, sl = f[SQ1]
        assert a["residual_rel_target"] is a["residual_rel_merged"] is a["floor_rel_merged"] is sp["sigma1_rel_merged"] is None
        assert sl["fitted_t_residual_rel_merged"] is None and a["min_abs_expected_active"] is None
        rule = next(x for x in r["declaration_check"]["rules"] if x["rule"] == "merge.residual_floor_ratio_max")
        assert [x["tensor"] for x in rule["failures"]] == [UP0, SQ1]
    r = _run(d, _decl(method="slerp", t=0.75, coef_abs_tol=0.25), k=1)["results"]
    assert {x["fit"]["min_abs_expected_active"] for x in r["rows"]} == {0.25}
    assert r["declaration_check"]["vacuous_rules"][0]["whole_rule"] is True


def test_slerp_weights_edges():
    """mergekit の slerp と同じ場合分け: |cos| がちょうど 0.9995 なら球面、超えれば線形 (逆向きも)、長さ 1e-8 以下の行は長さ 1 とみなす。"""
    a, c = np.ones(5), np.ones(5)
    b = np.array([0.9995, 0.9996, -0.9996, 0.0, 1.0])
    s0, s1, lerp = mc._slerp_coefs(a, b, c, 0.25)
    assert lerp.tolist() == [False, True, True, False, True]
    th = np.arccos(0.9995)
    np.testing.assert_allclose(s0, [np.sin(0.75 * th) / np.sin(th), 0.75, 0.75, np.sin(0.75 * np.pi / 2), 0.75])
    np.testing.assert_allclose(s1, [np.sin(0.25 * th) / np.sin(th), 0.25, 0.25, np.sin(0.25 * np.pi / 2), 0.25])
    # 片方が 0 の行: 内積 0 → 直交の扱い (0 で割らない)
    for x, y in ((0.0, 1.0), (1.0, 0.0), (1e-16, 1.0), (1.0, 1e-16)):
        s0, s1, lerp = mc._slerp_coefs(np.array([x]), np.array([0.0]), np.array([y]), 0.5)
        assert not lerp[0] and s0[0] == pytest.approx(np.sin(np.pi / 4)) and s1[0] == pytest.approx(np.sin(np.pi / 4))
    s0, _, lerp = mc._slerp_coefs(np.array([1e-16]), np.array([0.9999e-8]), np.array([1.0]), 0.5)
    assert not lerp[0]                                                        # 長さ 1e-8 の行は割り戻さない
    assert not mc._slerp_coefs(np.array([1.0]), np.array([0.9999e-8]), np.array([1e-16]), 0.5)[2][0]


@pytest.mark.parametrize("t", [-1.0, 2.0, -0.99, -0.4, 0.0, 0.123456, 1.0, 1.7, 1.99])
def test_fit_slerp_t_recovers_t(t):
    """残差を最小にする t を −1〜2 の範囲で求める (0〜1 の外の外挿も)。混ぜた重みは、検査のコードを使わずに球面の補間の定義から
    作る (向きがほぼ同じ行は線形の補間)。"""
    r = np.random.default_rng(4)
    X0, X1 = r.standard_normal((6, 20)), r.standard_normal((6, 20))
    X1[5] = 1.5 * X0[5]
    M = np.empty_like(X0)
    for i, (x, y) in enumerate(zip(X0, X1)):
        cos = float(x @ y) / math.sqrt(float(x @ x) * float(y @ y))
        if i == 5:
            M[i] = (1 - t) * x + t * y
        else:
            th = math.acos(cos)
            M[i] = (math.sin((1 - t) * th) * x + math.sin(t * th) * y) / math.sin(th)
    dot = lambda x, y: np.einsum("ij,ij->i", x, y)                                 # noqa: E731
    got = mc.fit_slerp_t(dot(X0, X0), dot(X0, X1), dot(X1, X1), dot(X0, M), dot(X1, M), dot(M, M))
    assert got == pytest.approx(t, abs=1e-6)


@pytest.mark.parametrize("around, want", [(lambda x: 0.2, 0.49), (lambda x: 0.5 - x, 0.51), (lambda x: x - 0.5, 0.49)])
def test_fit_slerp_t_refines_between_the_neighbouring_grid_points(monkeypatch, around, want):
    """細かく探すのは、粗い格子で最小の点の両隣の間だけ。同じ値が続くときは小さい側に寄せる (決定的)。残差を、格子の上では
    t = 0.5 だけ 0、格子の外では around(t) を返す関数に差し替えて、行き着く先を確かめる。"""
    n = []

    def resid(x, *_):
        n.append(x)
        return (0.0 if abs(x - 0.5) < 1e-9 else 1.0) if len(n) <= 301 else around(x)
    monkeypatch.setattr(mc, "_slerp_resid2", resid)
    assert mc.fit_slerp_t(*[None] * 6) == pytest.approx(want, abs=1e-9)
    assert len(n) > 301 and all(0.49 <= x <= 0.51 for x in n[301:])


# --------------------------------------------------------------------------- 方法 → 当てはめの形と期待係数

def test_make_plan_table():
    """方法・原盤の有無・正規化・λ から、当てはめの形と期待係数を決める (既定は mergekit と同じ)。"""
    w = [{"weight": 1}, {"weight": 3}]
    P = lambda m, base=True, n=2, **s: mc.make_plan(m, base, n, s)                 # noqa: E731
    p = P("linear", sources=w)
    assert p == {"method": "linear", "normalize": True, "lambda": 1.0, "elementwise": False, "consensus": False, "hull": False,
                 "t": None, "granularity": None, "expected": [0.25, 0.75], "fit_space": "delta", "weights": [1, 3]}
    p = P("linear", sources=w, normalize=False)
    assert (p["fit_space"], p["expected"]) == ("span", [1.0, 3.0])                 # 正規化しなければ原盤との差では書けない
    assert P("linear", base=False, sources=w)["fit_space"] == "span"
    p = P("task_arithmetic", sources=w, **{"lambda": 0.5})
    assert (p["fit_space"], p["normalize"], p["lambda"], p["expected"]) == ("delta", False, 0.5, [0.5, 1.5])
    assert P("task_arithmetic", sources=w, normalize=True, **{"lambda": 0.5})["expected"] == [0.125, 0.375]
    p = P("linear", sources=w, **{"lambda": 2.0})
    assert p["expected"] == [0.25, 0.75]                                       # linear の期待係数に λ は掛けない
    zero = [{"weight": 0}, {"weight": 0}]
    assert P("task_arithmetic", sources=zero)["expected"] == [0.0, 0.0]            # 正規化しなければ重みの和 0 でもよい
    for m in ("linear", "task_arithmetic"):                                     # 正規化するのに重みの和が 0: 期待係数なし
        for ws in ((1, -1), (0, 0)):
            p = P(m, sources=[{"weight": x} for x in ws], normalize=True)
            assert p["expected"] is None and p["weights"] == list(ws)
    assert P("linear", sources=[{"weight": 1}, {"weight": -1}], normalize=False)["expected"] == [1.0, -1.0]
    for s in ([{"weight": 1}, {}], None):                                       # 重みがそろわなければ期待係数なし
        p = P("linear", **({"sources": s} if s else {}))
        assert p["expected"] is None and p["weights"] == ([1, None] if s else [None, None])
    # 要素単位の方法: 期待係数は無い。符号の選挙をする方法と、値の範囲を見る方法
    want = {"ties": (True, True, True), "dare_ties": (False, True, False), "dare_linear": (False, False, False),
            "breadcrumbs": (False, False, False), "breadcrumbs_ties": (False, True, False), "della": (True, True, False),
            "della_linear": (False, False, False)}
    for m, (norm, cons, hull) in want.items():
        p = P(m, sources=w)
        assert (p["normalize"], p["consensus"], p["hull"]) == (norm, cons, hull), m
        assert p["elementwise"] is True and p["fit_space"] == "delta" and p["expected"] is None and p["lambda"] == 1.0
        with pytest.raises(mc.MergeInputError):
            P(m, base=False, sources=w)
    assert P("ties", normalize=False)["hull"] is False
    p = P("slerp", n=1, t=0.4)
    assert p == {"method": "slerp", "normalize": None, "lambda": None, "elementwise": False, "consensus": False, "hull": False,
                 "t": 0.4, "granularity": "row", "expected": None, "members": ["base", "source_1"], "fit_space": "slerp"}
    assert P("slerp", base=False, slerp_granularity="tensor")["granularity"] == "tensor"
    for base, n in ((True, 2), (False, 1), (False, 3)):
        with pytest.raises(mc.MergeInputError, match="slerp"):
            P("slerp", base=base, n=n)
    assert (P(mc.UNSPECIFIED)["fit_space"], P(mc.UNSPECIFIED, base=False)["fit_space"]) == ("delta", "span")
    assert P(mc.UNSPECIFIED)["normalize"] is None
    with pytest.raises(mc.MergeInputError, match="source"):
        P("linear", n=0)
    with pytest.raises(mc.MergeInputError, match="sources"):
        P("linear", n=1, sources=w)


def test_normalized_weights_summing_to_zero(tmp_path, mats):
    """正規化する方法で重みの和が 0 の宣言: 係数は当てはめるが期待係数は「なし」。係数の許容差を宣言していれば照合できず fail。"""
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    r = _run(d, _lin_decl([1, -1]))["results"]
    assert r["plan"]["expected"] is None and r["verdict"] == "fail"
    assert [x["rule"] for x in r["declaration_check"]["rules"] if not x["ok"]] == ["merge.coef_abs_tol"]
    for row in r["rows"]:
        assert row["fit"]["coef"] == [pytest.approx(0.3, abs=0.02), pytest.approx(0.7, abs=0.02)]
        assert row["fit"]["coef_expected"] == row["fit"]["coef_diff"] == [None, None]
    p = tmp_path / "decl.json"
    p.write_text(json.dumps(_lin_decl([1, -1])))
    assert cli.main(["merge", d["b"], d["m"], "--source", d["s1"], "--source", d["s2"], "--decl", str(p), "-q",
                     "-o", str(tmp_path / "o.json")]) == 1


# --------------------------------------------------------------------------- キー集合・分類・解析できないテンソル

def test_keyset_classification_and_skipped_rows(tmp_path):
    """名前・dtype・形の違い、素材に無いテンソル、整数のテンソル: 一覧に載り、解析できない行は規則 allow_unanalyzed で fail 側。"""
    B = _small(0)
    S1, S2 = _small(1, B), _small(2, B)
    ints = {"i.same": np.arange(4), "i.changed": np.arange(4)}
    B.update(ints)
    S1.update(ints)
    S2.update({"i.same": np.arange(4), "i.changed": np.arange(4) + 1})
    M = {k: 0.3 * S1[k] + 0.7 * S2[k] for k in SHAPES}
    M.update({"i.same": np.arange(4), "i.changed": np.arange(4) + 2, "added.b": np.ones(2), "added.a": np.ones(2)})
    M[SQ1] = np.ones((6, 5))
    del M["model.layers.0.conv.weight"]
    del S2[W0]
    for t in (B, S2, M):                                                      # 素材 1 だけが変え、マージ後は原盤のまま
        t["model.norm.weight"] = np.ones(3)
    S1["model.norm.weight"] = np.ones(3) * 2
    I = {"i.same": "I64", "i.changed": "I64"}
    d = {n: _write(tmp_path / n, t, **I) for n, t in (("b", B), ("s1", S1), ("s2", S2))}
    d["m"] = _write(tmp_path / "m", M, **I, **{NORM0: "F32"})
    ex = dict(residual_floor_ratio_max=1.5)
    r = _run(d, _decl(method="linear", sources=[{"weight": 3, "name": "A"}, {"weight": 7}], **ex))["results"]
    assert r["keyset"] == {"reference": "base", "only_in_merged": ["added.a", "added.b"],
                           "only_in_reference": ["model.layers.0.conv.weight"],
                           "dtype_diff": [{"tensor": NORM0, "reference": "BF16", "merged": "F32"}],
                           "shape_diff": [{"tensor": SQ1, "reference": [6, 6], "merged": [6, 5]}],
                           "missing_in_members": {"source_2": [W0]}}
    rows = {x["tensor"]: x for x in r["rows"]}
    assert {n: x["status"] for n, x in rows.items()} == {
        W0: "skipped_missing_in_member", SQ1: "skipped_dtype_or_shape", "i.changed": "skipped_dtype_or_shape",
        UP0: "analyzed", NORM0: "analyzed", ROW1: "analyzed", "model.norm.weight": "analyzed"}
    cnt = r["classification"]["counts"]
    assert (cnt["merged_changed_vs_reference"], cnt["sources_changed_vs_reference"], cnt["n_units"]) == (6, [6, 5], 7)
    assert r["classification"]["sources_changed_merged_unchanged"] == ["model.norm.weight"]
    assert rows[W0]["dtype"] == {"merged": "BF16", "base": "BF16", "source_1": "BF16", "source_2": None}
    assert rows[W0]["changed"] == {"merged": True, "sources": [True, False]} and "fit" not in rows[W0]
    assert rows["i.changed"]["changed"] == {"merged": True, "sources": [False, True]}
    assert rows[NORM0]["fit"]["floor_dtype"] == "F32"
    assert set(rows[UP0]) == {"tensor", "shape", "role", "class", "changed", "dtype", "exempt", "status", "fit", "attribution",
                              "emergence", "residual_spectral"}
    assert rows[UP0]["shape"] == [9, 5] and rows[UP0]["exempt"] is False and rows[UP0]["class"] == "changed_by_sources"
    assert rows[UP0]["role"] == adapters.detect(d["m"]).resolve(UP0, (9, 5)).to_dict()
    s = r["summary"]
    assert (s["n_rows"], s["n_analyzed"], s["n_skipped"]) == (7, 4, 3)
    assert r["members"]["sources"] == [{"label": "source_1", "name": "A"}, {"label": "source_2", "name": None}]
    assert set(r["tensor_sha256"]) == set(rows) and set(r["tensor_sha256"][UP0]) == {"merged", "base", "source_1", "source_2"}
    assert r["tensor_sha256"][W0]["source_2"] is None and len(r["tensor_sha256"][W0]["base"]) == 64
    rules = {x["rule"]: x for x in r["declaration_check"]["rules"]}
    for k, lab, n in (("allow_added", "only_in_merged", 2), ("allow_removed", "only_in_reference", 1),
                      ("allow_dtype_change", "dtype_diff", 1), ("allow_shape_change", "shape_diff", 1)):
        assert rules[f"merge.{k}"] == {"rule": f"merge.{k}", "declared": False, "ok": False, "n_checked": 1, "n_failed": 1,
                                       "failures": [{"count": n, "kind": lab}], "source": "default", "kind": "structural"}
    u = rules["merge.allow_unanalyzed"]
    assert (u["source"], u["declared"], u["kind"]) == ("default", False, "structural") and "restated" not in u
    assert not u["ok"] and u["n_checked"] == 7 and {x["tensor"]: x["status"] for x in u["failures"]} == {
        W0: "skipped_missing_in_member", SQ1: "skipped_dtype_or_shape", "i.changed": "skipped_dtype_or_shape"}
    # 宣言で許せば通り、緩和として記録される。解析できなかったテンソルは被覆されないので合格にはならない
    al = dict(allow_added=True, allow_removed=True, allow_dtype_change=True, allow_shape_change=True, allow_unanalyzed=True)
    dc = _run(d, _decl(method="linear", **ex, **al))["results"]
    assert dc["verdict"] == "not_judged" and all(x["ok"] for x in dc["declaration_check"]["rules"])
    dc = dc["declaration_check"]
    assert {x["rule"] for x in dc["relaxed_defaults"]} == {f"merge.{k}" for k in al}
    assert {x["rule"]: (x["declared"], x["source"]) for x in dc["rules"] if x["rule"].startswith("merge.allow_")} == {
        f"merge.{k}": (True, "declared") for k in al}
    assert set(dc["coverage"]["uncovered"]) == {W0, SQ1, "i.changed"}
    # 除外したテンソルは解析できなくても fail にせず、被覆の単位にも入れない
    r = _run(d, _decl(method="linear", **ex, **{**al, "allow_unanalyzed": False},
                      exempt_tensors=[W0, "*.o_proj.*", "i.*"]))["results"]
    assert r["verdict"] == "consistent_with_self_measurement"
    assert set(r["declaration_check"]["coverage"]["items"]) == {UP0, NORM0, ROW1, "model.norm.weight"}
    assert "3 tensor(s) were exempted" in " ".join(r["verdict_notes"]) and next(
        x for x in r["declaration_check"]["rules"] if x["rule"] == "merge.allow_unanalyzed")["restated"] is True


def test_integer_and_shape_mismatch_in_one_member(tmp_path):
    """1 つの素材だけ dtype が整数、または形が違う場合も解析しない (落ちない)。"""
    B = {W0: _small(0)[W0], UP0: _small(0)[UP0]}
    S1 = {W0: np.ones((9, 5)), UP0: np.arange(45).reshape(9, 5)}
    d = {"b": _write(tmp_path / "b", B), "s1": _write(tmp_path / "s1", S1, **{UP0: "I64"}), "m": _write(tmp_path / "m", B)}
    r = _run(d, None, k=1)["results"]
    assert [x["status"] for x in r["rows"]] == ["skipped_dtype_or_shape"] * 2
    assert {x["class"] for x in r["rows"]} == {"sources_changed_merged_unchanged"}
    assert r["summary"]["floor_ratio"] is None and r["ranking"]["floor_ratio"] == []


def test_float_dtypes_are_analyzed(tmp_path):
    """BF16・F16・F32・F64 はどれも解析する。F64 は丸めないので床は 0。"""
    B = _small(0, shapes={W0: (5, 9)})
    S = _small(1, B, shapes={W0: (5, 9)})
    for dt, zero in (("BF16", False), ("F16", False), ("F32", False), ("F64", True)):
        M = {W0: B[W0] + 0.3 * (S[W0] - B[W0])}
        d = {n: _write(tmp_path / f"{n}{dt}", t, dt) for n, t in (("b", B), ("s1", S), ("m", M))}
        f = _run(d, None, k=1)["results"]["rows"][0]["fit"]
        assert f["floor_dtype"] == dt and (f["floor_rel_merged"] == 0.0) == zero and f["coef"][0] == pytest.approx(0.3, abs=0.02)


# --------------------------------------------------------------------------- レポートの記録

def test_report_params_and_members(tmp_path, mats):
    """方法・当てはめの形・宣言の sha256・数値の決め方が params に、ホストのパスは runinfo だけに残る。宣言とファイルで同じ。"""
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    dec = _lin_decl([0.3, 0.7])
    dp = tmp_path / "d.json"
    dp.write_text(json.dumps(dec))
    v = str(tmp_path / "v.npz")
    rep = _run(d, str(dp), vectors_out=v, chunk_elems=1000)
    p, r = rep["params"], rep["results"]
    assert set(p) >= {"method", "fit_space", "adapter", "declaration_sha256", "chunk_elems", "solve", "floor", "spectra",
                      "mergekit_default_normalize", "slerp_constants"}
    assert (p["method"], p["fit_space"], p["adapter"], p["chunk_elems"]) == ("linear", "delta", "llama", 1000)
    assert p["declaration_sha256"] == declare.digest(dec) and p["slerp_constants"] == {"dot_threshold": 0.9995, "norm_eps": 1e-8}
    assert p["mergekit_default_normalize"] == {
        "linear": True, "task_arithmetic": False, "ties": True, "dare_ties": False, "dare_linear": False,
        "breadcrumbs": False, "breadcrumbs_ties": False, "della": True, "della_linear": False}
    assert set(r) == {"method", "fit_space", "plan", "members", "fingerprints", "keyset", "classification", "tensor_sha256",
                      "rows", "summary", "ranking", "limitations", "vectors", "declaration_check", "verdict", "verdict_notes"}
    assert r["members"] == {"labels": ["merged", "base", "source_1", "source_2"], "reference": "base", "has_base": True,
                            "sources": [{"label": "source_1", "name": None}, {"label": "source_2", "name": None}]}
    assert set(rep["inputs"]) >= {"merged", "base", "source_1", "source_2"} and rep["check"] == "mergecheck"
    assert rep["_runinfo"]["declaration_path"] == str(dp) and rep["_runinfo"]["vectors_out"] == v
    assert r["verdict_notes"] == r["declaration_check"]["verdict_notes"] != []
    r0 = _run(d, dec)
    assert r0["_runinfo"]["declaration_path"] is None and r0["_runinfo"]["vectors_out"] is None
    assert r0["params"]["chunk_elems"] == mc.DEFAULT_CHUNK_ELEMS == 4194304
    # 指紋: 名前・dtype・形・中身のどれが変わっても変わり、置き場所では変わらない
    fp = r["fingerprints"]
    assert set(fp) == {"merged", "base", "source_1", "source_2"} and len(set(fp.values())) == 4
    lines = "".join(f"{n}\t{t['dtype']}\t{t['shape']}\t{t['sha']}\n" for n, t in sorted(_tensor_lines(d["b"]).items()))
    assert fp["base"] == hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _tensor_lines(folder):
    """safetensors を直接読んで、テンソルごとの dtype・形・バイト列の sha256 を返す。"""
    with open(os.path.join(folder, "model.safetensors"), "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        hdr, body = json.loads(fh.read(n)), fh.read()
    return {k: {"dtype": v["dtype"], "shape": v["shape"],
                "sha": hashlib.sha256(body[v["data_offsets"][0]:v["data_offsets"][1]]).hexdigest()}
            for k, v in hdr.items() if k != "__metadata__"}


def test_method_from_argument_or_declaration(tmp_path, mats):
    """方法は宣言が優先で、引数と食い違えば止まる。どちらも無ければ unspecified (当てはめの値だけを出す)。"""
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    assert _run(d, None, method="task_arithmetic")["results"]["method"] == "task_arithmetic"
    assert _run(d, _decl(method="linear"), method="linear")["results"]["method"] == "linear"
    assert _run(d, None)["results"]["method"] == "unspecified"
    with pytest.raises(mc.MergeInputError, match="differs|違う"):
        _run(d, _decl(method="linear"), method="ties")
    with pytest.raises(mc.MergeInputError, match="nosuch"):
        _run(d, None, method="nosuch")
    with pytest.raises(declare.DeclarationError):
        _run(d, {"kbi_declaration": "0.1", "merge": {"method": "nosuch"}})


# --------------------------------------------------------------------------- 宣言照合 (行を手で作る)

def _row(name, shape=(4, 4), status="analyzed", cls="changed_by_sources", exempt=False, **fit):
    r = {"tensor": name, "shape": list(shape), "status": status, "class": cls, "exempt": exempt}
    if status == "analyzed":
        r["fit"] = {"space": "delta", "n_active": 2, "floor_ratio": 1.0, "residual_rel_target": 0.01, "coef_diff_abs_max": 0.01,
                    "min_abs_expected_active": 0.3, **fit}
        if len(shape) == 2:
            r["residual_spectral"] = {"ratio": 1.0}
    return r


def _chk(rows, merge, plan=None, keyset=None, fps=None, **top):
    ks = {"only_in_merged": [], "only_in_reference": [], "dtype_diff": [], "shape_diff": [], **(keyset or {})}
    plan = plan or mc.make_plan(merge["method"], True, 1 if merge["method"] == "slerp" else 2, {})
    dc = mc.check_declaration({**_decl(**merge), **top}, {"rows": rows, "keyset": ks}, plan, fps or {})
    return dc["verdict"], {x["rule"][6:]: x for x in dc["rules"]}, dc


SRC2 = [{"weight": 0.3}, {"weight": 0.7}]
FOUR = dict(residual_floor_ratio_max=1.5, residual_spectral_ratio_max=2.0, residual_rel_max=0.02, coef_abs_tol=0.05)


def test_fit_rules_boundaries_and_scope():
    """線形の規則: 上限と等しければ成立、超えたテンソルだけが失敗に載る。スペクトルの規則は 2 次元だけ、係数の規則は素材が
    変えたテンソルだけに当てる。値が出せなかったテンソルは失敗。"""
    decl = dict(method="linear", sources=SRC2, **FOUR)
    edge = _row("a", floor_ratio=1.5, residual_rel_target=0.02, coef_diff_abs_max=0.05)
    edge["residual_spectral"]["ratio"] = 2.0
    v, ru, dc = _chk([edge, _row("b", (4,))], decl)
    assert v == "consistent_with_self_measurement" and all(x["ok"] for x in ru.values())
    assert {k: ru[k]["n_checked"] for k in FOUR} == {"residual_floor_ratio_max": 2, "residual_spectral_ratio_max": 1,
                                                     "residual_rel_max": 2, "coef_abs_tol": 2}
    assert {k: ru[k]["n_covered_units"] for k in FOUR} == {k: ru[k]["n_checked"] for k in FOUR}
    assert dc["coverage"]["items"]["b"] == ["merge.coef_abs_tol", "merge.residual_floor_ratio_max", "merge.residual_rel_max"]
    assert dc["coverage"]["unit"].startswith("tensor") and dc["undeclared"] == []
    assert set(ru) == set(FOUR) | {"allow_added", "allow_removed", "allow_dtype_change", "allow_shape_change",
                                   "allow_unanalyzed", "changed_outside_sources"}
    assert ru["residual_rel_max"] == {"rule": "merge.residual_rel_max", "declared": 0.02, "ok": True, "n_checked": 2,
                                      "n_failed": 0, "failures": [], "source": "declared", "kind": "content", "n_covered_units": 2}
    for key, label, fit in (("residual_floor_ratio_max", "floor_ratio", "floor_ratio"),
                            ("residual_rel_max", "residual_rel_target", "residual_rel_target"),
                            ("coef_abs_tol", "coef_diff_abs_max", "coef_diff_abs_max")):
        for bad in (1.6, None):
            v, ru, _ = _chk([_row("a"), _row("b", **{fit: bad})], decl)
            assert v == "fail" and [k for k, x in ru.items() if not x["ok"]] == [key]
            assert ru[key]["failures"] == [{"tensor": "b", label: bad}] and ru[key]["n_failed"] == 1
            assert ru[key]["n_covered_units"] == (2 if bad else 1)            # 値の無いテンソルは照合できていない
    x = _row("b")
    x["residual_spectral"]["ratio"] = 2.1
    v, ru, _ = _chk([_row("a"), x], decl)
    assert v == "fail" and ru["residual_spectral_ratio_max"]["failures"] == [{"tensor": "b", "residual_spectral_ratio": 2.1}]
    del x["residual_spectral"]                                                # 2 次元なのに値が無い
    assert not _chk([x], decl)[1]["residual_spectral_ratio_max"]["ok"]
    # 素材が変えていないテンソル (n_active = 0) には係数の規則を当てない
    _, ru, _ = _chk([_row("a"), _row("c", n_active=0, coef_diff_abs_max=None)], decl)
    assert ru["coef_abs_tol"]["ok"] and ru["coef_abs_tol"]["n_checked"] == 1
    assert not _chk([_row("a"), _row("c", n_active=1, coef_diff_abs_max=1.0)], decl)[1]["coef_abs_tol"]["ok"]
    # 失敗の一覧は 20 件まで、件数は全部
    ru = _chk([_row(f"t{i:02d}", floor_ratio=9.0) for i in range(25)], decl)[1]["residual_floor_ratio_max"]
    assert ru["n_failed"] == 25 and len(ru["failures"]) == 20


def test_vacuous_tolerance_is_per_tensor():
    """許容差が、そのテンソルの期待係数の最小の絶対値以上なら空疎 (何も制約していない) で、そのテンソルは被覆しない。"""
    v, ru, dc = _chk([_row("a"), _row("b", min_abs_expected_active=0.05)], dict(method="linear", sources=SRC2, coef_abs_tol=0.05))
    r = ru["coef_abs_tol"]
    assert v == "not_judged" and list(dc["coverage"]["uncovered"]) == ["b"]
    assert r["vacuous_units"] == ["b"] and r["n_covered_units"] == 1 and "vacuous" not in r and r["ok"]
    v, ru, dc = _chk([_row("a")], dict(method="linear", residual_floor_ratio_max=17.0))
    assert v == "not_judged" and ru["residual_floor_ratio_max"]["vacuous"] is True
    assert "merge.residual_floor_ratio_max" in ru["residual_floor_ratio_max"]["vacuous_reason"]
    # 要素の数以上を許す上限も空疎
    p = mc.make_plan("ties", True, 2, {})
    e = _row("a")
    e["elementwise"] = {"n_elements": 16, "n_outside_support": 3, "sign_consistent_frac": 0.9}
    ru = _chk([e], dict(method="ties", max_outside_support_elements=16), p)[1]
    assert ru["max_outside_support_elements"]["vacuous"] is True
    ru = _chk([e], dict(method="ties", max_outside_support_elements=15), p)[1]
    assert "vacuous" not in ru["max_outside_support_elements"]


def test_slerp_coefficient_rule_needs_declared_t():
    """slerp の係数の規則は t を宣言した行にだけ当てる。"""
    a = _row("a", space="slerp", n_active=0)
    a["slerp"] = {"t_declared": 0.3}
    decl = dict(method="slerp", t=0.3, coef_abs_tol=0.05)
    v, ru, _ = _chk([a], decl)
    assert v == "consistent_with_self_measurement" and ru["coef_abs_tol"]["n_checked"] == 1
    a["slerp"] = {"t_declared": None}
    v, ru, _ = _chk([a], decl)
    assert ru["coef_abs_tol"]["n_checked"] == 0 and v == "fail"               # 照合できない規則は成立としない


def test_elementwise_rules_never_pass():
    """要素単位の方法: 規則を破れば fail、全部満たしても (出所が independent でも) 合格にはしない。"""
    def e(out, frac, n="a"):
        r = _row(n)
        r["elementwise"] = {"n_elements": 16, "n_outside_support": out, "sign_consistent_frac": frac}
        return r
    ind = dict(provenance="independent", provenance_source="https://example.invalid/x")
    decl = dict(method="ties", max_outside_support_elements=3, min_sign_consistent_frac=0.9)
    for top in ({}, ind):
        v, ru, dc = _chk([e(3, 0.9)], decl, **top)
        assert v == "not_judged" and all(x["ok"] for x in ru.values()) and dc["undeclared"] == []
        assert "'ties' is elementwise" in dc["not_judged_reason"] and dc["not_judged_reason"] in dc["verdict_notes"]
        assert not any(x.startswith("all rules satisfied") for x in dc["verdict_notes"]) and "verdict_note" not in dc
    x = [e(3, 0.9), e(99, 0.0, "b")]                       # 除外したテンソルの注記は、合格にしない場合も残す
    x[1]["exempt"] = True
    v, _, dc = _chk(x, dict(decl, exempt_tensors=["b"]))
    assert v == "not_judged" and any(n.startswith("1 tensor(s) were exempted") for n in dc["verdict_notes"])
    v, ru, _ = _chk([e(3, 0.9), e(4, 0.9, "b")], decl)
    assert v == "fail" and ru["max_outside_support_elements"]["failures"] == [{"tensor": "b", "n_outside_support": 4}]
    v, ru, _ = _chk([e(3, 0.9), e(3, 0.89, "b")], decl)
    assert v == "fail" and ru["min_sign_consistent_frac"]["failures"] == [{"tensor": "b", "sign_consistent_frac": 0.89}]
    assert ru["min_sign_consistent_frac"]["n_checked"] == 2
    # 宣言していない規則の一覧: 符号の規則は、符号の選挙をする方法だけで勧める
    assert _chk([e(0, 1.0)], dict(method="ties"))[2]["undeclared"] == ["merge.max_outside_support_elements",
                                                                      "merge.min_sign_consistent_frac"]
    assert _chk([e(0, 1.0)], dict(method="dare_linear"))[2]["undeclared"] == ["merge.max_outside_support_elements"]
    assert _chk([_row("a")], dict(method="linear"))[2]["undeclared"] == sorted(f"merge.{k}" for k in FOUR)


def test_structural_rules_and_exemptions():
    """構造の規則: 既定は禁止、true で許可 (緩和として記録)、false の書き直しは restated。素材が変えていないのに変わった
    テンソルは fail。除外 (exempt) したテンソルはどの規則にも当てない。"""
    base = dict(method="linear", residual_floor_ratio_max=1.5)
    v, ru, dc = _chk([_row("a"), _row("o", cls="changed_outside_sources")], base)
    r = ru["changed_outside_sources"]
    assert v == "fail" and r["failures"] == [{"tensor": "o"}] and (r["source"], r["kind"], r["n_checked"]) == ("default", "structural", 2)
    x = [_row("a"), _row("o", cls="changed_outside_sources", exempt=True, floor_ratio=99.0),
         _row("s", status="skipped_dtype_or_shape", exempt=True)]
    v, ru, dc = _chk(x, dict(base, exempt_tensors=["o", "s"]))
    assert v == "consistent_with_self_measurement" and ru["residual_floor_ratio_max"]["n_checked"] == 1
    assert {"rule": "merge.exempt_tensors", "default": [], "declared": ["o", "s"]} in dc["relaxed_defaults"]
    assert any(n.startswith("2 tensor(s) were exempted") and n.endswith("o, s") for n in dc["verdict_notes"])
    many = [_row("a")] + [_row(f"x{i:02d}", exempt=True) for i in range(11)]
    ten = [n for n in _chk(many[:11], dict(base, exempt_tensors=["x*"]))[2]["verdict_notes"] if "exempted" in n][0]
    assert ten.endswith("x08, x09")
    n = [n for n in _chk(many, dict(base, exempt_tensors=["x*"]))[2]["verdict_notes"] if "exempted" in n][0]
    assert n.endswith("x09 ...") and _chk([_row("a")], dict(base, exempt_tensors=["zz"]))[2]["relaxed_defaults"] == []
    for key, kind in (("allow_added", "only_in_merged"), ("allow_removed", "only_in_reference"),
                      ("allow_dtype_change", "dtype_diff"), ("allow_shape_change", "shape_diff")):
        v, ru, _ = _chk([_row("a")], base, keyset={kind: ["t"]})
        assert v == "fail" and [k for k, y in ru.items() if not y["ok"]] == [key] and "restated" not in ru[key]
        v, ru, dc = _chk([_row("a")], dict(base, **{key: True}), keyset={kind: ["t"]})
        assert v == "consistent_with_self_measurement" and "restated" not in ru[key] and ru[key]["declared"] is True
        assert [y["rule"] for y in dc["relaxed_defaults"]] == [f"merge.{key}"]
        v, ru, dc = _chk([_row("a")], dict(base, **{key: False}), keyset={kind: ["t"]})
        assert v == "fail" and ru[key]["restated"] is True and ru[key]["source"] == "default" and dc["relaxed_defaults"] == []
    sk = _row("s", status="skipped_missing_in_member")
    assert _chk([_row("a"), sk], base)[0] == "fail" and _chk([_row("a"), sk], dict(base, allow_unanalyzed=True))[0] == "not_judged"


def test_fingerprint_rule():
    """指紋の規則は、宣言した側 (原盤・素材) だけを数え、違うものを宣言と実際の値つきで載せる。"""
    h = {k: c * 64 for k, c in (("base", "a"), ("source_1", "b"), ("source_2", "c"))}
    d = dict(method="linear", residual_floor_ratio_max=1.5)
    assert "fingerprints" not in _chk([_row("a")], d, fps=h)[1]
    v, ru, _ = _chk([_row("a")], dict(d, base={"fingerprint": "a" * 64}, sources=[{}, {"fingerprint": "c" * 64}]), fps=h)
    assert v == "consistent_with_self_measurement"
    r = ru["fingerprints"]
    assert r["ok"] and (r["n_checked"], r["kind"], r["source"]) == (2, "structural", "declared")
    v, ru, _ = _chk([_row("a")], dict(d, base={"fingerprint": "d" * 64}, sources=[{}, {"fingerprint": "e" * 64}]), fps=h)
    assert v == "fail" and ru["fingerprints"]["failures"] == [
        {"member": "base", "declared": "d" * 64, "actual": "a" * 64}, {"member": "source_2", "declared": "e" * 64, "actual": "c" * 64}]
    # 原盤なしの検査で原盤の指紋を宣言していれば照合できないので fail
    v, ru, _ = _chk([_row("a")], dict(d, base={"fingerprint": "a" * 64}), fps={"source_1": "b" * 64})
    assert v == "fail" and ru["fingerprints"]["failures"][0]["actual"] is None


def test_declaration_summary_fields():
    """判定の欄に宣言の名前・出所・方法が残る。merge 節が無い・空なら判定しない理由を書く。"""
    top = dict(name="N", provenance="independent", provenance_source="https://example.invalid/x", provenance_note="memo")
    v, _, dc = _chk([_row("a")], dict(method="linear", residual_floor_ratio_max=1.5), **top)
    assert v == "pass" and dc["declaration"] == {"name": "N", "provenance": "independent", "provenance_note": "memo",
                                                 "provenance_source": "https://example.invalid/x", "method": "linear"}
    for decl, why, dd in ((None, "no declaration", None), ({"kbi_declaration": "0.1", "name": "N"}, "merge section", {"name": "N"}),
                          ({"kbi_declaration": "0.1", "merge": {}}, "merge section", {"name": None})):
        dc = mc.check_declaration(decl, {}, {}, {})
        assert dc["verdict"] == "not_judged" and why in dc["not_judged_reason"] and dc["declaration"] == dd
        assert dc["declared"] is False and dc["rules"] == [] and "note" in dc


def test_spectrum_fields():
    e = mc._spec(np.array([4.0, 0.0]), 4.0)
    assert e == {"sigma_top": [2.0, 0.0], "top1_energy": 1.0, "sigma2_over_sigma1": 0.0, "rank99": 1, "n_singular": 2}
    assert mc._spec(np.array([0.09, 0.01, -1e-18, 0.0]), 0.1) == {      # 固有値の丸めの負値は 0 とみなす
        "sigma_top": [pytest.approx(0.3), pytest.approx(0.1), 0.0], "top1_energy": pytest.approx(0.9),
        "sigma2_over_sigma1": pytest.approx(1 / 3), "rank99": 2, "n_singular": 4}


def test_limitations_cover_what_the_check_cannot_say(tmp_path):
    """レポートの「言えないこと」: 素材の仕込み、単独では休眠する型、観察値、要素単位の方法、既定の出所の 5 点。"""
    assert len(mc.LIMITATIONS) == 5
    for x, t in zip(mc.LIMITATIONS, ("source itself has been tampered", "dormant in a single model", "not used for the verdict",
                                     "elementwise methods", "defaults of the declared method")):
        assert t in x
    B = _small(0)
    d = {n: _write(tmp_path / n, t) for n, t in (("b", B), ("s1", _small(1, B)), ("m", _small(1, B)))}
    notes = _run(d, None, k=1)["notes"]
    for t in ("'not_judged' means", "floor_ratio = ", "fit_space 'delta'", "coef_stderr assumes",
              "are observations and do not affect the verdict", *mc.LIMITATIONS):
        assert sum(t in x for x in notes) == 1, t


def test_small_helpers():
    assert mc._f(None) is None and mc._f(float("inf")) is None and mc._f(np.float64(2.0)) == 2.0
    assert mc._summary([None, float("nan"), 3, 1.0, 2.0, 10.0]) == {"n": 4, "min": 1.0, "median": 2.5, "max": 10.0}
    assert mc._summary([None, float("inf")]) is None
    # 格納 dtype の 1 ulp (0 は 0。知らない dtype は float64)
    x = np.array([1.0, -1.5, 2.0, 0.0, 0.75])
    for dt, b in (("BF16", 7), ("F16", 10), ("F32", 23), ("F64", 52)):
        np.testing.assert_array_equal(mc._ulp(x, dt), np.array([1.0, 1.0, 2.0, 0.0, 0.5]) * 2.0 ** -b)
    assert (mc._rows_cols(()), mc._rows_cols((7,)), mc._rows_cols((3, 2, 4))) == ((1, 1), (7, 1), (3, 8))
    assert list(mc._chunks(5, 4, 8, False)) == [(0, 2), (2, 4), (4, 5)] and list(mc._chunks(5, 4, 8, True)) == [(0, 5)]
    assert list(mc._chunks(2, 100, 8, False)) == [(0, 1), (1, 2)]
    e = mc.MergeInputError("日本語", "english")
    assert (str(e), e.en) == ("日本語", "english") and mc.MergeInputError("x").en is None


def test_ranking_order_and_limit():
    """並べ替えは値の降順、同値はテンソルの名前順、上位 10 件。値が無い・有限でないもの、解析していない行は除く。"""
    rows = [_row(f"t{i:02d}", floor_ratio=float(i // 2)) for i in range(14)]
    rows += [_row("n", floor_ratio=None), _row("i", floor_ratio=float("inf")), _row("s", status="skipped_dtype_or_shape")]
    r = mc._ranking(rows[::-1])["floor_ratio"]
    assert [x["tensor"] for x in r] == [f"t{i:02d}" for i in (12, 13, 10, 11, 8, 9, 6, 7, 4, 5)]
    assert r[0] == {"tensor": "t12", "floor_ratio": 6.0}


# --------------------------------------------------------------------------- CLI とまとめ

def test_cli_merge_matches_api_and_report(tmp_path, mats):
    B, S1, S2 = mats
    d = _models(tmp_path, ms.linear([S1, S2], [0.3, 0.7]), B, [S1, S2])
    dp = str(tmp_path / "decl.json")
    with open(dp, "w") as fh:
        json.dump(_lin_decl([0.3, 0.7]), fh)
    o = str(tmp_path / "cli.json")
    assert cli.main(["merge", d["b"], d["m"], "--source", d["s1"], "--source", d["s2"], "--decl", dp,
                     "-o", o, "-q"]) == 0
    api = str(tmp_path / "api.json")
    determinism.write_report(api, mc.run_mergecheck(d["b"], d["m"], [d["s1"], d["s2"]],
                                                    declaration=declare.load(dp)))
    assert filecmp.cmp(o, api, shallow=False)
    assert cli.main(["merge", d["b"], d["m"], "--source", d["s1"], "--source", d["s2"], "-o", o, "-q"]) == 3
    assert cli.main(["merge", "--no-base", d["m"], "--source", d["s1"], "--source", d["s2"],
                     "--method", "linear", "-o", o, "-q"]) == 3
    # 方法の前提に合わない入力は 2
    assert cli.main(["merge", "--no-base", d["m"], "--source", d["s1"], "--method", "ties", "-o", o,
                     "-q"]) == 2
    # まとめ: merge の単位に数え、未実施の一覧から外れる
    m = reporting.merge_reports(reporting.load_reports([api]))
    assert m["results"]["run"] == {"merge": ["api.json"]}
    assert "merge" not in [x["check"] for x in m["results"]["not_run"]]
    assert m["results"]["overall"]["outcome"] == reporting.NO_FINDINGS
