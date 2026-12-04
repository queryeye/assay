"""宣言照合・アダプタ・shape 検査 (合成データで端から端まで)。"""
import filecmp
import json

import numpy as np
import pytest

from _synth import make_pair, write_safetensors
from kbi import adapters
from kbi.checks.shape import run_shape
from kbi.core import declare, determinism, json_schema

DECL = {
    "kbi_declaration": "0.1",
    "name": "synthetic abliteration",
    "provenance": "independent", "provenance_source": "https://example.invalid/source",
    "keyset": {"allow_added": False, "allow_removed": False,
               "allow_dtype_change": False, "allow_shape_change": False},
    "changed": {"modules": ["self_attn.o_proj", "mlp.down_proj"], "roles": ["residual_write"],
                "layers": [2, 4], "all_layers_in_range": True, "count": 6},
    "per_tensor": {"rank99_max": 1, "q_sign": "negative", "lambda_range": [1.45, 1.55],
                   "proj_cos_abs_min": 0.99, "floor_ratio_max": 1.5},
    "cross_layer": {"abs_cos_min": 0.999},
}


def test_shape_end_to_end_pass_and_bytes(tmp_path):
    bdir, ddir, expected, r = make_pair(tmp_path / "m")
    p = tmp_path / "decl.json"
    p.write_text(json.dumps(DECL))
    rep1 = run_shape(bdir, ddir, declaration=str(p), workers=1)
    rep2 = run_shape(bdir, ddir, declaration=str(p), workers=4)
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    determinism.write_report(str(a), rep1)
    determinism.write_report(str(b), rep2)
    assert filecmp.cmp(a, b, shallow=False)
    json_schema.validate_report(rep1)
    res = rep1["results"]
    assert res["verdict"] == "pass", [x for x in res["declaration_check"]["rules"] if not x["ok"]]
    assert [c["tensor"] for c in res["changed"]] == expected
    assert res["adapter"]["name"] == "generic" and res["adapter"]["unresolved"] == []
    for row in res["rows"]:
        c = row["direction"]["components"][0]
        assert c["lambda"] == pytest.approx(1.5, abs=0.01)
    g = {x["group"]: x for x in res["cross_layer"]["groups"]}
    assert g["all_residual_side"]["n_vectors"] == 6 and g["all_residual_side"]["abs_cos_min"] > 0.999
    assert res["summary_by_module"]["mlp.down_proj"]["q1_negative"] == 3


def test_shape_fails_wrong_declaration_and_not_judged(tmp_path):
    bdir, ddir, _, _ = make_pair(tmp_path / "m")
    bad = json.loads(json.dumps(DECL))
    bad["per_tensor"]["lambda_range"] = [0.9, 1.1]
    bad["changed"]["layers"] = [2, 3]
    rep = run_shape(bdir, ddir, declaration=bad)
    res = rep["results"]
    assert res["verdict"] == "fail"
    failed = {x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]}
    assert failed == {"per_tensor.lambda_range", "changed.layers"}
    rep0 = run_shape(bdir, ddir)
    assert rep0["results"]["verdict"] == "not_judged"
    assert rep0["results"]["declaration_check"]["rules"] == []


def test_declaration_validation(tmp_path):
    with pytest.raises(declare.DeclarationError):
        declare.validate({"kbi_declaration": "0.1", "per_tensor": {"lamda_range": [1, 2]}})
    with pytest.raises(declare.DeclarationError):
        declare.validate({"kbi_declaration": "9"})
    with pytest.raises(declare.DeclarationError):
        declare.validate({"kbi_declaration": "0.1", "per_tensor": {"q_sign": "neg"}})
    p = tmp_path / "d.json"
    p.write_text(json.dumps(DECL))
    assert declare.load(str(p))["name"] == "synthetic abliteration"


def test_unexpected_change_is_reported(tmp_path):
    """宣言外のテンソル (norm、別の層) が変わっていれば changed.* で落ちる。"""
    bdir, ddir, _, _ = make_pair(tmp_path / "m")
    # 派生の norm を 1 つ書き換える (シャードを書き直す)
    from kbi.core import io_safetensors as io
    di = io.ShardIndex.from_dir(ddir)
    n = "model.layers.0.input_layernorm.weight"
    f = di[n].path
    tensors = {k: io.load_tensor(di[k]) for k in di.tensors if di[k].path == f}
    tensors[n] = tensors[n] + 0.25
    write_safetensors(f, tensors, {"format": "pt"})
    rep = run_shape(bdir, ddir, declaration=DECL)
    res = rep["results"]
    failed = {x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]}
    assert {"changed.modules", "changed.roles", "changed.layers", "changed.count"} <= failed
    row = next(r for r in res["rows"] if r["tensor"] == n)
    assert row["status"] == "not_decomposed_ndim_lt_2"
    assert row["elementwise"]["n_elements_changed"] == 48


def test_adapters_gemma4_and_llama():
    g = adapters.detect(config={"architectures": ["Gemma4ForConditionalGeneration"],
                                "text_config": {"hidden_size": 2816}})
    assert g.name == "gemma4" and g.hidden_size == 2816
    r = g.resolve("model.language_model.layers.7.self_attn.o_proj.weight", (2816, 8192))
    assert (r.layer, r.module, r.role, r.side) == (7, "self_attn.o_proj", "residual_write", "out")
    r = g.resolve("model.language_model.layers.7.experts.down_proj", (128, 2816, 704))
    assert (r.role, r.residual_axis, r.expert_axis, r.side) == ("residual_write", 1, 0, "out")
    r = g.resolve("model.language_model.layers.7.experts.gate_up_proj", (128, 1408, 2816))
    assert (r.role, r.residual_axis, r.side) == ("residual_read", 2, "in")
    r = g.resolve("model.language_model.layers.7.router.proj.weight", (128, 2816))
    assert (r.role, r.side) == ("residual_read", "in")
    assert g.resolve("model.language_model.layers.7.layer_scalar", (1,)).role == "scalar"
    assert g.resolve("model.language_model.layers.7.router.scale", (2816,)).role == "router_param"
    assert g.resolve("model.language_model.layers.7.mlp.up_proj.weight", (2112, 2816)).side == "in"
    assert g.resolve("model.vision_tower.encoder.layers.0.self_attn.o_proj.linear.weight",
                     (768, 768)).tower == "vision"
    assert g.resolve("model.language_model.embed_tokens.weight", (10, 4)).role == "embedding"
    lm = adapters.detect(config={"architectures": ["LlamaForCausalLM"]})
    assert lm.name == "llama"
    assert lm.resolve("model.layers.3.mlp.down_proj.weight", (3072, 8192)).role == "residual_write"
    assert lm.resolve("model.layers.3.self_attn.weird.weight", (4, 4)).role == "unknown"
    assert adapters.detect(config={}).name == "generic"


def test_expert_slices_analyzed(tmp_path):
    rng = np.random.default_rng(0)
    from _synth import bf16_round
    W = bf16_round(rng.standard_normal((4, 32, 16)).astype(np.float32) * 0.05)
    r = rng.standard_normal(32); r /= np.linalg.norm(r)
    D = W.copy()
    D[2] = bf16_round((W[2] - 1.5 * np.outer(r, r @ W[2])).astype(np.float32))
    name = "model.language_model.layers.0.experts.down_proj"
    write_safetensors(str(tmp_path / "b" / "m.safetensors"), {name: W})
    write_safetensors(str(tmp_path / "d" / "m.safetensors"), {name: D})
    cfg = {"architectures": ["Gemma4ForConditionalGeneration"], "text_config": {"hidden_size": 32}}
    for d in ("b", "d"):
        (tmp_path / d / "config.json").write_text(json.dumps(cfg))
    rep = run_shape(str(tmp_path / "b"), str(tmp_path / "d"))
    rows = rep["results"]["rows"]
    assert [x["tensor"] for x in rows] == [name + "[2]"]
    assert rows[0]["direction"]["components"][0]["lambda"] == pytest.approx(1.5, abs=0.01)
    assert rep["results"]["adapter"]["residual_dim_mismatch"] == []


def test_apply_declaration_equals_fresh_run(tmp_path):
    bdir, ddir, _, _ = make_pair(tmp_path / "m")
    p = tmp_path / "decl.json"
    p.write_text(json.dumps(DECL))
    d2 = json.loads(json.dumps(DECL)); d2["cross_layer"]["abs_cos_min"] = 0.9999
    p2 = tmp_path / "decl2.json"
    p2.write_text(json.dumps(d2))
    from kbi.checks.shape import apply_declaration
    plain = run_shape(bdir, ddir)                       # 宣言なし (閾値 0.9999)
    fresh = run_shape(bdir, ddir, declaration=str(p2))
    assert determinism.dumps(apply_declaration(plain, str(p2))) == determinism.dumps(fresh)
    with pytest.raises(ValueError):
        apply_declaration(plain, str(p))                # 閾値 0.999 は数え直せない


def test_floor_model_validation():
    d = json.loads(json.dumps(DECL))
    d["per_tensor"]["floor_model"] = "rownorm"
    with pytest.raises(declare.DeclarationError):
        declare.validate(d)
    d["per_tensor"]["floor_model"] = "projection_rownorm"
    d["per_tensor"]["row_norm_change_max"] = 0.001
    declare.validate(d)


def test_fit_components_and_spectral_ratio_rule(tmp_path):
    bdir, ddir, _, _ = make_pair(tmp_path / "m", hidden=96, inter=192)
    d = json.loads(json.dumps(DECL))
    d["per_tensor"]["fit_components"] = 2
    d["per_tensor"]["residual_spectral_ratio_max"] = 1.6
    rep = run_shape(bdir, ddir, declaration=d)
    assert rep["params"]["fit_components"] == 2
    assert rep["params"]["fit_components_source"] == "declaration"
    res = rep["results"]
    for row in res["rows"]:
        dr = row["direction"]
        assert dr["n_components"] == 2
        assert dr["components"][1]["fit_coef_rule"] == "lambda_ls"
        assert dr["residual_spectral"]["model"] == "projection"
    rule = next(x for x in res["declaration_check"]["rules"]
                if x["rule"] == "per_tensor.residual_spectral_ratio_max")
    assert rule["ok"] and rule["n_checked"] == 6, rule
    assert res["verdict"] == "pass"
    d["per_tensor"]["residual_spectral_ratio_max"] = 0.1
    rep2 = run_shape(bdir, ddir, declaration=d)
    rule = next(x for x in rep2["results"]["declaration_check"]["rules"]
                if x["rule"] == "per_tensor.residual_spectral_ratio_max")
    assert not rule["ok"] and rule["n_failed"] == 6
    # 宣言なしは K = 1
    rep0 = run_shape(bdir, ddir)
    assert rep0["params"]["fit_components"] == 1 and rep0["params"]["fit_components_source"] == "default"
    assert all(r["direction"]["n_components"] == 1 for r in rep0["results"]["rows"])
    from kbi.checks.shape import apply_declaration
    with pytest.raises(ValueError):
        apply_declaration(rep0, d)                      # K が違うレポートには当てられない


def test_components_max_is_rejected():
    d = json.loads(json.dumps(DECL))
    d["per_tensor"]["components_max"] = 1
    with pytest.raises(declare.DeclarationError, match="fit_components"):
        declare.validate(d)
    d["per_tensor"].pop("components_max")
    d["per_tensor"]["fit_components"] = 0
    with pytest.raises(declare.DeclarationError):
        declare.validate(d)


def test_rownorm_fit_model_spectral(tmp_path):
    """floor_model = projection_rownorm なら残差スペクトルは行ノルム保存型のモデルで計算する。"""
    d = json.loads(json.dumps(DECL))
    d["per_tensor"].pop("floor_ratio_max")
    d["per_tensor"]["floor_model"] = "projection_rownorm"
    bdir, ddir, _, _ = make_pair(tmp_path / "m")
    rep = run_shape(bdir, ddir, declaration=d)
    assert rep["params"]["fit_model"] == "projection_rownorm"
    for row in rep["results"]["rows"]:
        dr = row["direction"]
        assert dr["residual_spectral"]["model"] == "projection_rownorm"
        assert dr["row_norm"]["floor_rel_rownorm"] > 0
