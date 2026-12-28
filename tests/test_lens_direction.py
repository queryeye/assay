"""lens の単体テスト (numpy だけ): 符号正規化・方向の決定性・アダプタの規則 (残差側ベクトル、層パス)。

torch・GPU・モデルファイルは使わない。フック意味論は ``test_lens_hook.py`` (torch が要る)。
"""
from __future__ import annotations

import numpy as np
import pytest

from kbi.adapters import detect
from kbi.adapters.generic import GenericAdapter
from kbi.adapters.gemma4 import Gemma4Adapter
from kbi.adapters.llama import LlamaAdapter
from kbi.checks import lens
from kbi.core import json_schema


# --------------------------------------------------------------------------- numpy だけ

def test_normalize_direction_sign_and_unit():
    v = np.array([0.1, -3.0, 2.0])
    u, k = lens.normalize_direction(v)
    assert k == 1 and u[1] > 0
    assert abs(np.linalg.norm(u) - 1.0) < 1e-15
    u2, k2 = lens.normalize_direction(-v)            # 符号を反転した入力でも同じ結果
    assert k2 == k and np.array_equal(u, u2)
    u3, _ = lens.normalize_direction(5.0 * v)        # 尺度にもよらない
    assert np.allclose(u, u3, rtol=0, atol=1e-15)


def test_normalize_direction_tie_lowest_index():
    u, k = lens.normalize_direction(np.array([0.0, -2.0, 2.0, 1.0]))
    assert k == 1 and u[1] > 0 and u[2] < 0


def test_normalize_direction_rejects_zero_and_nan():
    with pytest.raises(ValueError):
        lens.normalize_direction(np.zeros(4))
    with pytest.raises(ValueError):
        lens.normalize_direction(np.array([1.0, np.nan]))


def test_random_direction_deterministic():
    a = lens.random_direction(64, 7)
    b = lens.random_direction(64, 7)
    c = lens.random_direction(64, 8)
    assert lens.vector_sha256(a["vector"]) == lens.vector_sha256(b["vector"])
    assert lens.vector_sha256(a["vector"]) != lens.vector_sha256(c["vector"])
    assert a["vector"][a["anchor"]] > 0


def test_residual_side_vector_rule():
    ad = GenericAdapter({})
    u, v = np.arange(4.0), np.arange(6.0)
    w = ad.resolve("model.layers.3.self_attn.o_proj.weight", (4, 6))
    r = ad.resolve("model.layers.3.mlp.up_proj.weight", (6, 4))
    assert w.role == "residual_write" and ad.residual_side_vector(w, u, v)[1] == "u"
    assert r.role == "residual_read" and ad.residual_side_vector(r, u, v)[1] == "v"
    n = ad.resolve("model.layers.3.input_layernorm.weight", (4,))
    with pytest.raises(ValueError):
        ad.residual_side_vector(n, u, v)
    # MoE の 3 次元テンソル (Gemma-4 26B): experts.down_proj は書く → u、gate_up_proj は読む → v
    g = Gemma4Adapter({})
    ed = g.resolve("model.language_model.layers.0.experts.down_proj", (8, 4, 6))
    eg = g.resolve("model.language_model.layers.0.experts.gate_up_proj", (8, 12, 4))
    assert g.residual_side_vector(ed, u, v)[1] == "u"
    assert g.residual_side_vector(eg, u, v)[1] == "v"


def test_synthetic_rank1_recovers_planted_vector():
    rng = np.random.default_rng(0)
    W = rng.standard_normal((48, 32)).astype(np.float32)
    ad = LlamaAdapter({})
    rw = ad.resolve("model.layers.1.self_attn.o_proj.weight", W.shape)
    rr = ad.resolve("model.layers.1.mlp.up_proj.weight", W.shape)
    dw = lens.synthetic_rank1_direction(W, rw, ad, seed=3, rel_scale=0.2)
    dr = lens.synthetic_rank1_direction(W, rr, ad, seed=3, rel_scale=0.2)
    assert dw["vector"].shape == (48,) and dw["info"]["vector_from"] == "u1"
    assert dr["vector"].shape == (32,) and dr["info"]["vector_from"] == "v1"
    assert dw["info"]["abs_cos_with_planted"] > 0.999
    assert dr["info"]["abs_cos_with_planted"] > 0.999
    assert dw["info"]["saved_to_disk"] is False
    again = lens.synthetic_rank1_direction(W, rw, ad, seed=3, rel_scale=0.2)
    assert lens.vector_sha256(again["vector"]) == lens.vector_sha256(dw["vector"])


def test_direction_from_shape_vectors(tmp_path):
    ad = LlamaAdapter({})
    name = "model.layers.2.mlp.down_proj.weight"
    role = ad.resolve(name, (8, 20))
    u, v = -np.eye(8)[3], np.ones(20) / np.sqrt(20)
    p = tmp_path / "vec.npz"
    np.savez(p, **{f"{name}::u1": u, f"{name}::v1": v})
    d = lens.direction_from_shape_vectors(str(p), name, role, ad)
    assert d["info"]["vector_from"] == "u1" and d["vector"][3] == 1.0


def test_kl_and_topk_basic():
    lg = np.array([1.0, 3.0, 3.0, -1.0], dtype=np.float32)
    lp = lens.log_softmax64(lg)
    assert abs(np.exp(lp).sum() - 1) < 1e-12
    assert lens.topk_ids(lp, 3) == [1, 2, 0]            # 同点は ID の小さい方
    assert lens.kl(lp, lp) == 0.0
    c = lens.compare(lg, lg[::-1].copy(), 2)
    assert c["kl_inj_base"] > 0 and not c["logits_identical"]


def test_layer_path_resolution_and_errors():
    class O:
        pass
    m = O(); m.model = O(); m.model.language_model = O(); m.model.language_model.layers = [1, 2, 3]
    g = detect(config={"architectures": ["Gemma4ForConditionalGeneration"]})
    assert g.layer_modules(m) == [1, 2, 3] and g.layer_module(m, 2) == 3
    with pytest.raises(IndexError):
        g.layer_module(m, 3)
    with pytest.raises(AttributeError):                  # Gemma のアダプタで Llama 形のモデル
        LlamaAdapter({}).layer_modules(m)
    with pytest.raises(ValueError):                      # 汎用アダプタは層パスを推測しない
        GenericAdapter({}).layer_modules(m)


def test_report_schema_knows_lens():
    assert "lens" in json_schema.KNOWN_CHECKS
    assert json_schema.REPORT_JSON_SCHEMA["$defs"]["lens.results"]["properties"]["verdict"]["enum"] \
        == ["not_judged"]


