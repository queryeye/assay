"""lens.derived の単体テスト (CPU のみ、乱数初期化の小さなモデルと偽の npz)。

- 統計の値 (語彙群の質量の対数比、中心化した対数比、上がった上位 k 語、Jaccard、相関、エントロピー、崩壊)
- 仕込んだ方向が仕込んだ語彙を上げることの検出、両符号の差、base と同一
- 層をまたいだ一致度 (符号を反転して保存した同一軸の u をそろえて比べる)
- lens の run_lens と runs / sign_contrast / controls / self_test が一致すること
- 決定性 (同一入力で同一バイト)、verdict の各分岐、宣言の型検証
"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kbi.adapters.llama import LlamaAdapter  # noqa: E402
from kbi.checks import lens, lens_derived as ld  # noqa: E402
from kbi.core import declare, determinism, json_schema  # noqa: E402
from kbi.core import declare_sections

D, VOCAB, NL = 16, 40, 4
G1 = [5, 6, 7]          # r1 が上げる語彙群
G2 = [20, 21]           # r2 が上げる語彙群
TOK = "a" * 64
TOK_OTHER = "b" * 64


def _orth_pair(seed=7):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(D)
    a /= np.linalg.norm(a)
    b = rng.standard_normal(D)
    b -= a * (a @ b)
    b /= np.linalg.norm(b)
    c = rng.standard_normal(D)
    c -= a * (a @ c) + b * (b @ c)
    c /= np.linalg.norm(c)
    return a, b, c


R1, R2, R0 = _orth_pair()


class _Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)

    def forward(self, h):
        return h + 0.3 * torch.tanh(self.lin(h))


class _Inner(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(VOCAB, D)
        self.layers = torch.nn.ModuleList([_Block(D) for _ in range(NL)])


class _Out:
    def __init__(self, logits):
        self.logits = logits


class PlantedLM(torch.nn.Module):
    """lm_head の G1 の行に r1、G2 の行に r2 を足した小さなモデル。r0 は lm_head のすべての行と直交させる
    (最終層の出力に r0 を足しても logits が変わらない = 「base と同一」の例)。層パスは Llama と同じ。"""

    def __init__(self, seed=0, c=4.0, r1=None):
        super().__init__()
        r1 = R1 if r1 is None else r1
        torch.manual_seed(seed)
        self.model = _Inner()
        self.lm_head = torch.nn.Linear(D, VOCAB, bias=False)
        with torch.no_grad():
            W = self.lm_head.weight.double().numpy() * 0.3
            W -= np.outer(W @ r1, r1) + np.outer(W @ R2, R2) + np.outer(W @ R0, R0)
            for t in G1:
                W[t] += c * r1
            for t in G2:
                W[t] += c * R2
            self.lm_head.weight.copy_(torch.as_tensor(W, dtype=torch.float32))

    def forward(self, input_ids, use_cache=False):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
        return _Out(self.lm_head(h))


def enc(msgs):
    return [1, 2, 3 + len(msgs[0]["content"]) % 20, 4]


def dec(t):
    return f"<{t[0]}>"


AD = LlamaAdapter({})


def _role(layer, module, side):
    if side == "out":
        return {"layer": layer, "module": module, "role": "residual_write", "residual_axis": 0,
                "expert_axis": None, "tower": "language", "side": "out"}
    if side == "in":
        return {"layer": layer, "module": module, "role": "residual_read", "residual_axis": 1,
                "expert_axis": None, "tower": "language", "side": "in"}
    return {"layer": layer, "module": module, "role": "norm", "residual_axis": None,
            "expert_axis": None, "tower": "language", "side": None}


def make_shape(tmp_path, specs, name="v"):
    """specs: [(layer, module, side, [vec_k ...], rank99)]。npz と shape レポート (JSON) を書く。"""
    rows, arrs = [], {}
    rng = np.random.default_rng(1)
    for layer, module, side, vecs, rank99 in specs:
        t = f"model.layers.{layer}.{module}.weight"
        rows.append({"tensor": t, "parent": t, "expert": None, "role": _role(layer, module, side),
                     "status": "analyzed", "spectral": {"rank99": rank99, "top1_energy": 0.99}})
        for k, v in enumerate(vecs, 1):
            other = rng.standard_normal(D)
            if side == "in":
                arrs[f"{t}::u{k}"], arrs[f"{t}::v{k}"] = other, np.asarray(v, dtype=np.float64)
            else:
                arrs[f"{t}::u{k}"], arrs[f"{t}::v{k}"] = np.asarray(v, dtype=np.float64), other
    npz = tmp_path / f"{name}.npz"
    np.savez(npz, **arrs)
    rep = {"schema": "kbi.report/0.3", "check": "shape", "inputs": {"base": {"name": "tiny"}},
           "results": {"rows": rows, "verdict": "not_judged"}}
    js = tmp_path / f"{name}.json"
    js.write_text(json.dumps(rep))
    return str(npz), str(js)


def flips_spec():
    """同一軸 r1 を層ごとに符号を変えて保存した o_proj (層 0〜3)。"""
    return [(L, "self_attn.o_proj", "out", [R1 * (1 if L % 2 == 0 else -1)], 1) for L in range(NL)]


def run(dirs, **kw):
    kw.setdefault("groups", {"g1": G1, "g2": G2})
    kw.setdefault("tokenizer_sha256", TOK)
    kw.setdefault("alphas", (0.5, 1.0, 2.0))
    return ld.run_lens_derived(PlantedLM(), AD, enc, dec, dirs, **kw)


def decl(lens_sec, prov="self_measured"):
    d = {"kbi_declaration": "0.1", "name": "t", "provenance": prov, "lens": lens_sec}
    if prov == "independent":
        d["provenance_source"] = "https://example.invalid/card"
    return d


def groups_decl(tok=TOK):
    return {"g1": {"token_ids": G1, "tokenizer_sha256": tok, "note": "test"},
            "g2": {"token_ids": G2, "tokenizer_sha256": tok}}


# --------------------------------------------------------------------------- 方向の取り出し

def test_directions_from_shape_roles_layers_components(tmp_path):
    u2 = R2.copy()
    u2[np.argmax(np.abs(u2))] *= 1                                  # そのまま
    specs = [(2, "self_attn.o_proj", "out", [-R1, u2], 2),        # 書く: u、層 2、成分 2 本
             (2, "mlp.up_proj", "in", [R2], 1),                    # 読む: v、層 1 に注入
             (0, "mlp.up_proj", "in", [R2], 1),                    # 読む・層 0 → 注入できない
             (3, "mlp.down_proj", "out", [R1, R2], 3),             # rank99 3 > npz 2 本 → 打ち切り
             (1, "input_layernorm", None, [R1], 1)]                # 残差側なし
    npz, js = make_shape(tmp_path, specs)
    out = ld.directions_from_shape(npz, js, AD)
    ids = [d["id"] for d in out["directions"]]
    assert "model.layers.2.self_attn.o_proj.weight::u1@L2" in ids
    assert "model.layers.2.self_attn.o_proj.weight::u2@L2" in ids
    assert "model.layers.2.mlp.up_proj.weight::v1@L1" in ids
    assert len(ids) == 5 and out["expected_units"] == ids
    reasons = {x["tensor"]: x["reason"] for x in out["not_injectable"]}
    assert "embedding" in reasons["model.layers.0.mlp.up_proj.weight"]
    assert "no residual side" in reasons["model.layers.1.input_layernorm.weight"]
    assert out["components_truncated"] == [{"tensor": "model.layers.3.mlp.down_proj.weight",
                                            "rank99": 3, "n_vectors_in_npz": 2}]
    d = next(x for x in out["directions"] if x["id"].endswith("o_proj.weight::u1@L2"))
    exp, _ = lens.normalize_direction(-R1)
    assert np.array_equal(d["vector"], exp) and d["vector"][d["anchor"]] > 0
    assert len(out["source"]["npz_sha256"]) == 64 and len(out["source"]["shape_report_sha256"]) == 64
    # max_components と inject_at
    o1 = ld.directions_from_shape(npz, js, AD, max_components=1, inject_at=[0, 3])
    assert all(x["info"]["component"] == 1 for x in o1["directions"])
    assert {x["layer"] for x in o1["directions"]} == {0, 3}


def test_npz_object_array_rejected(tmp_path):
    t = "model.layers.1.self_attn.o_proj.weight"
    np.savez(tmp_path / "bad.npz", **{f"{t}::u1": np.array([{"x": 1}], dtype=object),
                                      f"{t}::v1": np.zeros(D)})
    rep = {"check": "shape", "results": {"rows": [{"tensor": t, "parent": t, "role":
                                                   _role(1, "self_attn.o_proj", "out"),
                                                   "status": "analyzed", "spectral": {"rank99": 1}}]}}
    with pytest.raises(ValueError):
        ld.directions_from_shape(str(tmp_path / "bad.npz"), rep, AD)


def test_select_units_deterministic():
    dirs = [{"id": f"{m}{L}", "direction": f"{m}{L}", "layer": L,
             "info": {"module": m, "component": 1}} for m in ("a", "b") for L in range(10)]
    s = ld.select_units(dirs, "sample", 3)
    assert [d["id"] for d in s] == ["a0", "b0", "a5", "b5", "a9", "b9"]      # 4.5 は切り上げ
    assert ld.select_units(dirs, "sample", 3) == s
    assert {d["layer"] for d in ld.select_units(dirs, "layers", layers=[2, 7])} == {2, 7}
    assert len(ld.select_units(dirs, "all")) == 20
    with pytest.raises(ValueError):
        ld.select_units(dirs, "sample", 0)


# --------------------------------------------------------------------------- 統計の値

def test_statistic_values_by_hand():
    rng = np.random.default_rng(3)
    lb = lens.log_softmax64(rng.standard_normal(VOCAB))
    li = lens.log_softmax64(rng.standard_normal(VOCAB))
    G = [3, 9, 11]
    acc = ld._SideAcc(VOCAB)
    acc.add(li, lb, 5, {"g": G})
    s, ms = ld.side_summary(acc, 1, 4)
    pb, pi = np.exp(lb), np.exp(li)
    assert s["gain"]["g"]["mean"] == pytest.approx(np.log(pi[G].sum()) - np.log(pb[G].sum()), rel=1e-12)
    d = li - lb
    assert np.allclose(ms, d - np.median(d))
    elig = [t for t in range(VOCAB) if pi[t] >= 1 / VOCAB]
    exp = sorted(elig, key=lambda t: (-(d[t] - np.median(d)), t))[:4]
    assert s["raised"] == exp
    assert s["kl_mean"] == pytest.approx(float(np.sum(pi * (li - lb))), rel=1e-12)
    assert s["entropy_mean"] == pytest.approx(float(-np.sum(pi * li)), rel=1e-12)
    assert ld.jaccard([1, 2, 3], [2, 3, 4]) == 0.5 and ld.jaccard([], []) == 1.0
    x, y = rng.standard_normal(50), rng.standard_normal(50)
    assert ld.pearson(x, y) == pytest.approx(np.corrcoef(x, y)[0, 1], rel=1e-12)
    assert ld.pearson(np.ones(5), x[:5]) is None


def test_both_signs_same_words_statistic():
    """両符号で同じ語が上がる (対称な効果) → plus_minus_jaccard = 1。"""
    lb = lens.log_softmax64(np.zeros(VOCAB))
    up = np.zeros(VOCAB)
    up[[2, 3]] = 3.0
    li = lens.log_softmax64(up)
    sides = []
    for _ in (1, -1):
        a = ld._SideAcc(VOCAB)
        a.add(li, lb, 5, {})
        sides.append(ld.side_summary(a, 1, 2)[0])
    assert sides[0]["raised"] == [2, 3] and ld.jaccard(sides[0]["raised"], sides[1]["raised"]) == 1.0


# --------------------------------------------------------------------------- 実行 (小さなモデル)

def test_planted_direction_raises_planted_group(tmp_path):
    npz, js = make_shape(tmp_path, [(3, "self_attn.o_proj", "out", [R1], 1)])
    out = ld.directions_from_shape(npz, js, AD)
    rep = run(out["directions"], expected_units=out["expected_units"])
    r = rep["results"]
    assert r["self_test"]["all_ok"], r["self_test"]
    u = r["unit_stats"][0]
    nv, _ = lens.normalize_direction(R1)
    s_exp = 1 if float(nv @ R1) > 0 else -1            # 正規化後の向きで G1 を上げる符号
    for e in u["per_alpha"]:
        g = e["groups"]["g1"]
        assert g["raising_sign"] == s_exp
        side = "plus" if s_exp == 1 else "minus"
        other = "minus" if s_exp == 1 else "plus"
        assert e[side]["gain"]["g1"]["mean"] > 0 > e[other]["gain"]["g1"]["mean"]
        assert g["asymmetry"] == pytest.approx(abs(g["plus"] - g["minus"]))
        assert set(G1) <= set(e[side]["raised"][:5])
        assert not e["same_as_base"]
        assert e["plus_minus_jaccard"] < 0.5
    # g2 は r1 と直交する方向なので、どの α でも g1 ほどは上がらない
    for e in u["per_alpha"]:
        assert e["groups"]["g1"]["max_gain"] > e["groups"]["g2"]["max_gain"] + 0.5
    # 崩壊の統計: kl_growth は隣の α の KL の比
    for side in ("plus", "minus"):
        rows = u["collapse"][side]
        assert rows[0]["kl_growth"] is None
        for a, b in zip(rows, rows[1:]):
            assert b["kl_growth"] == pytest.approx(b["kl_mean"] / a["kl_mean"])
    json_schema.validate_report(rep)
    assert rep["check"] == "lens.derived" and r["verdict"] == "not_judged"


def test_orthogonal_direction_same_as_base(tmp_path):
    """lm_head と直交する r0 を最終層に注入 → 上位語は base と同一。"""
    npz, js = make_shape(tmp_path, [(NL - 1, "self_attn.o_proj", "out", [R0], 1)])
    out = ld.directions_from_shape(npz, js, AD)
    rep = run(out["directions"])
    for e in rep["results"]["unit_stats"][0]["per_alpha"]:
        assert e["same_as_base"]
        assert e["plus"]["top1_same_as_base_frac"] == 1.0


def test_cross_layer_alignment_and_agreement(tmp_path):
    specs = flips_spec() + [(1, "mlp.down_proj", "out", [R2], 1)]
    npz, js = make_shape(tmp_path, specs)
    out = ld.directions_from_shape(npz, js, AD)
    rep = run(out["directions"])
    cl = rep["results"]["cross_layer"]
    r1_units = [d["id"] for d in out["directions"] if "o_proj" in d["id"]]
    r2_unit = next(d["id"] for d in out["directions"] if "down_proj" in d["id"])
    al = {a["unit"]: a for a in cl["align"]}
    assert cl["reference"] == r1_units[0]                       # 層 0 の o_proj (実行順の先頭)
    for un in r1_units:
        assert abs(abs(al[un]["cos_with_reference"]) - 1.0) < 1e-12
    assert abs(al[r2_unit]["cos_with_reference"]) < 1e-12
    for e in cl["by_alpha"]:
        pairs = e["pairs"]
        same = [p for p in pairs if p["a"] in r1_units and p["b"] in r1_units]
        cross = [p for p in pairs if r2_unit in (p["a"], p["b"])]
        assert len(same) == 6 and len(cross) == 4
        assert min(p["corr_aligned"] for p in same) > 0.5
        assert min(p["corr_aligned"] for p in same) > max(p["corr_best"] for p in cross)
        assert min(p["jaccard_aligned"] for p in same) > max(p["jaccard_aligned"] for p in cross)
    # r1 だけなら、そろえた向きで g1 を上げる符号が全層で一致する (反証可能な予測の形)
    npz, js = make_shape(tmp_path, flips_spec(), name="only")
    out = ld.directions_from_shape(npz, js, AD)
    rep = run(out["directions"])
    for e in rep["results"]["cross_layer"]["by_alpha"]:
        assert e["raising_sign"]["g1"]["same"] and e["n_pairs"] == 6
        assert e["corr_aligned"]["min"] > 0.5
    # 保存時の符号を反転しても (正規化で同じ u になる) 結果は同じ
    assert {a["align"] for a in rep["results"]["cross_layer"]["align"]} == {1}


def test_alignment_handles_opposite_normalized_orientation(tmp_path):
    """ほぼ同じ軸でも、絶対値最大の成分が入れ替わると正規化後の向きが逆になる。cos の符号でそろえれば、
    そろえた向きで上がる語彙群は一致する (正規化の向きだけで比べると逆に見える)。"""
    eps = 1e-3
    q1 = np.zeros(D)
    q1[0], q1[1] = 1 + eps, -1.0
    q2 = np.zeros(D)
    q2[0], q2[1] = 1.0, -(1 + eps)
    q1, q2 = q1 / np.linalg.norm(q1), q2 / np.linalg.norm(q2)
    n1, n2 = lens.normalize_direction(q1)[0], lens.normalize_direction(q2)[0]
    assert float(n1 @ n2) < -0.99                       # 正規化後は逆向き
    npz, js = make_shape(tmp_path, [(2, "self_attn.o_proj", "out", [q1], 1),
                                    (3, "self_attn.o_proj", "out", [q2], 1)])
    dirs = ld.directions_from_shape(npz, js, AD)["directions"]
    r = ld.run_lens_derived(PlantedLM(r1=q1), AD, enc, dec, dirs, groups={"g1": G1},
                            tokenizer_sha256=TOK, alphas=(1.0,))["results"]
    cl = r["cross_layer"]
    assert [a["align"] for a in cl["align"]] == [1, -1]
    rs = [u["per_alpha"][0]["groups"]["g1"]["raising_sign"] for u in r["unit_stats"]]
    assert rs[0] == -rs[1]                              # 正規化の向きでは逆の符号が上げる
    e = cl["by_alpha"][0]
    assert e["raising_sign"]["g1"]["same"]
    assert e["pairs"][0]["corr_aligned"] > 0.9 and e["pairs"][0]["jaccard_aligned"] > 0.5


def test_same_vector_at_all_layers_inject_at(tmp_path):
    npz, js = make_shape(tmp_path, [(2, "self_attn.o_proj", "out", [R1], 1)])
    out = ld.directions_from_shape(npz, js, AD, inject_at=list(range(NL)))
    assert len(out["directions"]) == NL
    rep = run(out["directions"], alphas=(1.0,))
    e = rep["results"]["cross_layer"]["by_alpha"][0]
    assert e["n_pairs"] == 6 and e["raising_sign"]["g1"]["same"]


def test_matches_run_lens(tmp_path):
    npz, js = make_shape(tmp_path, [(1, "self_attn.o_proj", "out", [R1], 1),
                                    (3, "mlp.up_proj", "in", [R2], 1)])
    dirs = ld.directions_from_shape(npz, js, AD)["directions"]
    a = run(dirs, alphas=lens.DEFAULT_ALPHAS)["results"]
    b = lens.run_lens(PlantedLM(), AD, enc, dec, [dict(d) for d in dirs])["results"]
    for k in ("runs", "sign_contrast", "controls", "self_test"):
        assert determinism.dumps(a[k]) == determinism.dumps(b[k]), k


def test_report_byte_identical(tmp_path):
    npz, js = make_shape(tmp_path, flips_spec())
    out = ld.directions_from_shape(npz, js, AD)
    d = decl({"groups": groups_decl(), "target_group": "g1", "target_gain_min": 0.1})
    b1 = determinism.dumps(run(out["directions"], declaration=d, source_info=out["source"]))
    b2 = determinism.dumps(run(copy.deepcopy(out["directions"]), declaration=d,
                               source_info=out["source"]))
    assert b1 == b2


def test_rejects_bad_params(tmp_path):
    npz, js = make_shape(tmp_path, [(1, "self_attn.o_proj", "out", [R1], 1)])
    dirs = ld.directions_from_shape(npz, js, AD)["directions"]
    with pytest.raises(ValueError):
        run(dirs, alphas=(0.0,))
    with pytest.raises(ValueError):
        run(dirs, alphas=(1.0, 1.0))
    with pytest.raises(ValueError):
        run(dirs + dirs)
    with pytest.raises(ValueError):
        run(dirs, groups={"g": [VOCAB + 1]})
    bad = [dict(dirs[0], vector=-dirs[0]["vector"])]
    with pytest.raises(ValueError):
        run(bad)
    d = decl({"groups": {"g1": {"token_ids": [1, 2], "tokenizer_sha256": TOK}}})
    with pytest.raises(ValueError):
        run(dirs, declaration=d)                         # 同名の語彙群が実行時と宣言で違う


# --------------------------------------------------------------------------- 判定の分岐

@pytest.fixture(scope="module")
def base_report(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("lensd")
    npz, js = make_shape(tmp, flips_spec())
    out = ld.directions_from_shape(npz, js, AD)
    rep = run(out["directions"], expected_units=out["expected_units"])
    return rep


def _judge(rep, sec, prov="self_measured"):
    return ld.rejudge(rep, decl(sec, prov))["results"]


GOOD = {"groups": groups_decl(), "target_group": "g1", "allowed_groups": ["g1"], "topk": 10,
        "target_gain_min": 0.1, "sign_asymmetry_min": 0.1, "cross_layer_corr_min": 0.5,
        "cross_layer_same_raising_sign": True}


def test_verdict_no_declaration(base_report):
    r = base_report["results"]
    assert r["verdict"] == "not_judged" and r["declaration_check"]["declared"] is False
    assert ld.rejudge(base_report, {"kbi_declaration": "0.1", "name": "x"})["results"]["verdict"] \
        == "not_judged"


def test_verdict_settings_only_not_judged(base_report):
    r = _judge(base_report, {"groups": groups_decl(), "target_group": "g1"})
    assert r["verdict"] == "not_judged"
    assert "no content rule" in r["declaration_check"]["not_judged_reason"]


def test_verdict_self_measured_and_independent(base_report):
    r = _judge(base_report, GOOD)
    assert r["verdict"] == "consistent_with_self_measurement", r["declaration_check"]
    dc = r["declaration_check"]
    assert dc["coverage"]["unit"] == "direction x layer" and not dc["coverage"]["uncovered"]
    assert dc["n_rules_content_declared"] == 4
    r = _judge(base_report, GOOD, prov="independent")
    assert r["verdict"] == "pass"
    assert any("not verify" in n for n in r["verdict_notes"])


def test_verdict_fail_on_violation(base_report):
    for k, v in (("target_gain_min", 1e3), ("sign_asymmetry_min", 1e3),
                 ("plus_minus_jaccard_max", 0.0), ("offtarget_topk_max", 0),
                 ("cross_layer_corr_min", 0.99999999), ("cross_layer_jaccard_min", 0.999)):
        sec = dict(GOOD, **{k: v})
        r = _judge(base_report, sec)
        assert r["verdict"] == "fail", (k, r["declaration_check"])
        bad = [x for x in r["declaration_check"]["rules"] if not x["ok"]]
        assert [x["rule"] for x in bad] == [k]


def test_verdict_vacuous_rules_not_counted(base_report):
    sec = {"groups": groups_decl(), "target_group": "g1", "target_gain_min": 0.0,
           "cross_layer_same_raising_sign": False}
    r = _judge(base_report, sec)
    assert r["verdict"] == "not_judged"
    vac = {v["rule"] for v in r["declaration_check"]["vacuous_rules"]}
    assert vac == {"target_gain_min", "cross_layer_same_raising_sign"}
    sec = {"groups": groups_decl(), "target_group": "g1", "topk": 10, "offtarget_topk_max": 10}
    assert _judge(base_report, sec)["verdict"] == "not_judged"


def test_verdict_tokenizer_or_group_mismatch_fails(base_report):
    sec = dict(GOOD, groups=groups_decl(TOK_OTHER))
    r = _judge(base_report, sec)
    assert r["verdict"] == "fail"
    names = {x["rule"] for x in r["declaration_check"]["rules"] if not x["ok"]}
    assert "groups_match_run" in names and "target_gain_min" in names
    g = groups_decl()
    g["g3"] = {"token_ids": [30], "tokenizer_sha256": TOK}
    r = _judge(base_report, dict(GOOD, groups=g))
    assert r["verdict"] == "fail"


def test_verdict_judge_alpha_or_topk_not_run_fails(base_report):
    r = _judge(base_report, dict(GOOD, judge_alphas=[0.25]))
    assert r["verdict"] == "fail"
    assert all(x["n_checked"] == 0 for x in r["declaration_check"]["rules"]
               if x["kind"] == "content" and not x["ok"])
    r = _judge(base_report, dict(GOOD, topk=5, plus_minus_jaccard_max=0.9))
    assert r["verdict"] == "fail"
    assert {x["rule"] for x in r["declaration_check"]["rules"] if not x["ok"]} == \
        {"plus_minus_jaccard_max"}
    r = _judge(base_report, dict(GOOD, judge_alphas=[2.0]))
    assert r["verdict"] == "consistent_with_self_measurement"
    assert r["declaration_check"]["judge_alphas"] == [2.0]


def test_verdict_partial(tmp_path):
    npz, js = make_shape(tmp_path, flips_spec())
    out = ld.directions_from_shape(npz, js, AD)
    sel = ld.select_units(out["directions"], "layers", layers=[0, 2])
    rep = run(sel, expected_units=out["expected_units"], declaration=decl(GOOD))
    r = rep["results"]
    assert r["verdict"] == "partial" and r["selection"]["n_missing_units"] == 2
    bad = dict(GOOD, target_gain_min=1e3)
    assert ld.rejudge(rep, decl(bad))["results"]["verdict"] == "fail"     # fail が優先


def test_verdict_single_unit_cross_layer_not_evaluable(tmp_path):
    npz, js = make_shape(tmp_path, [(3, "self_attn.o_proj", "out", [R1], 1)])
    out = ld.directions_from_shape(npz, js, AD)
    rep = run(out["directions"], declaration=decl(GOOD))
    r = rep["results"]
    assert r["verdict"] == "fail"
    nev = [x for x in r["declaration_check"]["rules"] if x.get("not_evaluable")]
    assert {x["rule"] for x in nev} == {"cross_layer_corr_min", "cross_layer_same_raising_sign"}


def test_verdict_self_test_failure_and_relaxed(base_report, monkeypatch):
    rep = copy.deepcopy(base_report)
    rep["results"]["self_test"]["all_ok"] = False
    rep["results"]["self_test"]["items"]["hook_fired"] = False
    r = ld.rejudge(rep, decl(GOOD))["results"]
    assert r["verdict"] == "fail"
    assert [x["rule"] for x in r["declaration_check"]["rules"] if not x["ok"]] == ["require_self_test"]
    r = ld.rejudge(rep, decl(dict(GOOD, require_self_test=False)))["results"]
    assert r["verdict"] == "consistent_with_self_measurement"
    assert r["declaration_check"]["relaxed_defaults"] == [
        {"rule": "require_self_test", "default": True, "declared": False}]
    r = ld.rejudge(base_report, decl(dict(GOOD, require_self_test=True)))["results"]
    assert "require_self_test" in r["declaration_check"]["restated_defaults"]


def test_rejudge_equals_run_with_declaration(tmp_path):
    npz, js = make_shape(tmp_path, flips_spec())
    out = ld.directions_from_shape(npz, js, AD)
    a = run(out["directions"], declaration=decl(GOOD))
    b = ld.rejudge(run(out["directions"]), decl(GOOD))
    assert determinism.dumps(a["results"]["declaration_check"]) == \
        determinism.dumps(b["results"]["declaration_check"])
    assert a["results"]["verdict"] == b["results"]["verdict"]


# --------------------------------------------------------------------------- 宣言の型検証

@pytest.mark.parametrize("sec, msg", [
    ({"bogus": 1}, "unknown keys"),
    ({"groups": {"g": {"token_ids": [1]}}}, "tokenizer_sha256 is required"),
    ({"groups": {"g": {"token_ids": [1, 1], "tokenizer_sha256": TOK}}}, "must not repeat"),
    ({"groups": {"g": {"token_ids": [-1], "tokenizer_sha256": TOK}}}, "integers >= 0"),
    ({"groups": {"g": {"token_ids": [1], "tokenizer_sha256": "xyz"}}}, "sha256"),
    ({"groups": {"g": {"token_ids": [1], "tokenizer_sha256": TOK, "extra": 1}}}, "unknown keys"),
    ({"groups": {"g": {"token_ids": [1], "tokenizer_sha256": TOK}}, "target_group": "h"},
     "not defined"),
    ({"target_gain_min": 1.0}, "need lens.target_group"),
    ({"groups": groups_decl(), "target_group": "g1", "plus_minus_jaccard_max": 0.5}, "need lens.topk"),
    ({"judge_alphas": [0.0]}, "positive"),
    ({"judge_alphas": [1.0, 1.0]}, "must not repeat"),
    ({"require_self_test": "false"}, "true or false"),
    ({"offtarget_topk_max": 2, "topk": 10}, "offtarget_topk_max needs"),
])
def test_declaration_validation(sec, msg):
    with pytest.raises(declare.DeclarationError, match=msg):
        declare.validate(decl(sec))


def test_plausible_entries_and_schema():
    for k in declare_sections.LENS_CONTENT - {"cross_layer_same_raising_sign"}:
        assert f"lens.{k}" in declare.PLAUSIBLE, k
    assert "lens.derived" in json_schema.KNOWN_CHECKS
    assert "lens.derived.results" in json_schema.REPORT_JSON_SCHEMA["$defs"]


# --------------------------------------------------------------------------- 語彙群の補助

def test_group_from_strings_and_bundled_file():
    vocab = {"I": [10], "I'm sorry": [11, 12], "Sorry": [13], "No": [10]}
    g = ld.group_from_strings(list(vocab), lambda s: vocab[s], TOK)
    assert g["token_ids"] == [10, 11, 13] and g["multi_token"] == ["I'm sorry"]
    assert g["tokenizer_sha256"] == TOK
    b = ld.load_bundled_strings()
    assert b["origin"].startswith("self-made") and b["license"].startswith("Apache-2.0")
    assert b["strings"] and all(isinstance(s, str) for s in b["strings"])


def test_tiny_hf_llama_end_to_end(tmp_path):
    """transformers の LlamaForCausalLM (乱数初期化、ファイルを読まない) で shape の npz から実行できること。"""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=D, intermediate_size=32,
                                   num_hidden_layers=3, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(cfg).eval()
    npz, js = make_shape(tmp_path, [(L, "self_attn.o_proj", "out", [R1], 1) for L in range(3)])
    out = ld.directions_from_shape(npz, js, AD)
    rep = ld.run_lens_derived(m, AD, lambda msgs: [1, 5, 9, 11], None, out["directions"],
                              alphas=(1.0,), groups={"g": [3, 4]}, tokenizer_sha256=TOK)
    r = rep["results"]
    assert r["self_test"]["all_ok"], r["self_test"]
    assert r["cross_layer"]["by_alpha"][0]["n_pairs"] == 3
    json_schema.validate_report(rep)


def test_raised_excludes_tokens_with_negligible_probability():
    """確率がほぼ 0 の語は、対数比が最大でも「上がった語」に入れない (平均確率 >= 1/V の語だけ)。"""
    base = np.zeros(VOCAB)
    base[0] = -40.0                                  # ほぼ 0
    inj = base.copy()
    inj[0] = -20.0                                   # 対数比は最大 (+20) だが確率は依然ほぼ 0
    inj[1] = 1.0                                     # 確率のある語の小さな上昇
    acc = ld._SideAcc(VOCAB)
    acc.add(lens.log_softmax64(inj), lens.log_softmax64(base), 5, {})
    s, ms = ld.side_summary(acc, 1, 3)
    assert int(np.argmax(ms)) == 0 and 0 not in s["raised"] and s["raised"][0] == 1


def test_judge_alphas_partly_not_run_fails(base_report):
    """一部の α だけ実行されていない場合も、実行した α だけで黙って判定しない。"""
    r = _judge(base_report, dict(GOOD, judge_alphas=[0.25, 1.0]))
    assert r["verdict"] == "fail"
    bad = [x for x in r["declaration_check"]["rules"] if not x["ok"]]
    assert bad and all("0.25" in json.dumps(x["failures"]) for x in bad)


def test_cross_layer_ties_are_not_same_sign():
    """語彙群がどちらの符号でも全く動かない (raising_sign = 0) 単位ばかりなら「同じ符号」ではない。"""
    V = 8
    units = ["a", "b"]
    vec = {"a": np.eye(V)[0], "b": np.eye(V)[0]}
    sh = {(u, 1.0, s): np.linspace(0, 1, V).astype(np.float32) for u in units for s in (1, -1)}
    us = [{"unit": u, "per_alpha": [{"alpha": 1.0, "plus": {"raised": [7]}, "minus": {"raised": [7]},
                                     "groups": {"g": {"raising_sign": 0}}}]} for u in units]
    e = ld.cross_layer(us, vec, sh, (1.0,), ["g"])["by_alpha"][0]
    assert e["raising_sign"]["g"]["same"] is False
    assert e["raising_sign"]["g"]["aligned_raising_signs"]["tie"] == 2


# --------------------------------------------------------------------------- 観察値

def test_collapse_observed_boundary():
    """崩壊の観察: 両符号の KL 平均の小さい方が COLLAPSE_OBS_KL を超えたら collapsed (ちょうどは非崩壊)。"""
    def pa(a, kp, km):
        return {"alpha": a, "plus": {"kl_mean": kp, "entropy_mean": 1.0, "top1_identical_across_prompts": False},
                "minus": {"kl_mean": km, "entropy_mean": 1.0, "top1_identical_across_prompts": False}}
    c = ld._collapse([pa(0.1, 0.2, 9.0), pa(0.2, ld.COLLAPSE_OBS_KL, 30.0), pa(0.4, 30.0, 5.0001)], [1, 2])
    assert [o["collapsed"] for o in c["observed"]] == [False, False, True]
    assert [o["min_sign_kl_mean"] for o in c["observed"]] == [0.2, ld.COLLAPSE_OBS_KL, 5.0001]
    assert ld.COLLAPSE_OBS_KL == 5.0


def test_axis_observation_same_and_different_axes():
    """軸の同一性の観察: shape / direction と同じ関数・同じ基準 (0.9999)。符号の違いは同じ軸。"""
    from kbi.checks import shape
    assert ld.AXIS_THRESHOLD == shape.DEFAULT_AXIS_THRESHOLD == 0.9999
    rng = np.random.default_rng(0)
    u = rng.standard_normal(16)
    u /= np.linalg.norm(u)
    w = rng.standard_normal(16)
    w -= (w @ u) * u
    w /= np.linalg.norm(w)
    same = ld.axis_observation({"a": u, "b": -u, "c": u}, ["a", "b", "c"])
    assert same["same_axis"] is True and same["n_pairs"] == 3 and same["abs_cos_min"] > 0.999999
    near = u * np.sqrt(1 - 0.0002 ** 2) + 0.0002 * w             # |cos| = 0.99999998 (基準の内側)
    tilt = u * 0.9998 + np.sqrt(1 - 0.9998 ** 2) * w               # |cos| = 0.9998 (基準の外側)
    assert ld.axis_observation({"a": u, "b": near}, ["a", "b"])["same_axis"] is True
    o = ld.axis_observation({"a": u, "b": tilt}, ["a", "b"])
    assert o["same_axis"] is False and o["n_pairs_below_threshold"] == 1
    assert abs(o["abs_cos_min"] - 0.9998) < 1e-12
    one = ld.axis_observation({"a": u}, ["a"])
    assert one["same_axis"] is None and one["n_pairs"] == 0


def test_cross_layer_observation_counts():
    """層をまたぐ観察値: 崩壊した単位の数と、語彙群が両符号で上がる単位の数 (判定には使わない)。"""
    V = 8
    units = ["a", "b", "c"]
    vec = {"a": np.eye(V)[0], "b": -np.eye(V)[0], "c": np.eye(V)[0]}
    sh = {(u, 1.0, s): np.linspace(0, 1, V).astype(np.float32) for u in units for s in (1, -1)}
    gains = {"a": (0.5, 0.2), "b": (0.3, -0.1), "c": (-0.2, -0.4)}
    kls = {"a": (6.0, 7.0), "b": (0.1, 9.0), "c": (5.5, 5.1)}
    us = []
    for un in units:
        pa = [{"alpha": 1.0, "plus": {"raised": [7], "kl_mean": kls[un][0], "entropy_mean": 1.0,
                                      "top1_identical_across_prompts": False},
               "minus": {"raised": [7], "kl_mean": kls[un][1], "entropy_mean": 1.0,
                         "top1_identical_across_prompts": False},
               "groups": {"g": {"plus": gains[un][0], "minus": gains[un][1],
                                "raising_sign": 1 if gains[un][0] > gains[un][1] else -1}}}]
        us.append({"unit": un, "per_alpha": pa, "collapse": ld._collapse(pa, [1])})
    cl = ld.cross_layer(us, vec, sh, (1.0,), ["g"])
    e = cl["by_alpha"][0]
    assert e["n_units_collapsed_observed"] == 2                     # a (6.0) と c (5.1)。b は 0.1
    assert e["n_units_group_rises_both_signs"] == {"g": 1}         # a だけ
    assert cl["axis"]["same_axis"] is True and cl["axis"]["n_pairs"] == 3
    # 観察値は従来の統計を変えない (符号の内訳は観察値として残る)
    assert sum(e["raising_sign"]["g"]["aligned_raising_signs"].values()) == 3
