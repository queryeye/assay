"""lens のフック意味論の単体テスト。

小さな合成モデル (torch のみ、GPU・モデルファイル不要) で、h' = h + α·s·u·‖h‖、新しい Tensor を返すこと
(in-place 禁止)、α = 0 とフック除去の対照、s = ±1 の差、レポートの決定性を確かめる。torch が無ければ
全体を skip。transformers があれば、乱数初期化の小さな LlamaForCausalLM (ファイルを読まない) でも確かめる。
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from kbi.adapters import detect  # noqa: E402
from kbi.adapters.llama import LlamaAdapter  # noqa: E402
from kbi.checks import lens  # noqa: E402
from kbi.core import determinism, json_schema  # noqa: E402


class _Block(torch.nn.Module):
    def __init__(self, d, tuple_out=False):
        super().__init__()
        self.lin = torch.nn.Linear(d, d)
        self.tuple_out = tuple_out

    def forward(self, h):
        out = h + torch.tanh(self.lin(h))
        return (out, None) if self.tuple_out else out


class _Inner(torch.nn.Module):
    def __init__(self, vocab, d, n, tuple_out):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList([_Block(d, tuple_out) for _ in range(n)])


class _Out:
    def __init__(self, logits):
        self.logits = logits


class TinyLM(torch.nn.Module):
    """Llama と同じ層パス (model.model.layers) を持つ小さなモデル。"""

    def __init__(self, vocab=50, d=16, n=4, tuple_out=False, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.model = _Inner(vocab, d, n, tuple_out)
        self.lm_head = torch.nn.Linear(d, vocab, bias=False)

    def forward(self, input_ids, use_cache=False):
        h = self.model.embed_tokens(input_ids)
        for blk in self.model.layers:
            h = blk(h)
            if isinstance(h, tuple):
                h = h[0]
        return _Out(self.lm_head(h))


def _dirs(d=16, layer=2):
    x = lens.random_direction(d, 123)
    return [dict(x, id="r", layer=layer)]


def test_hook_returns_new_tensor_and_formula():
    h = torch.randn(1, 5, 16)
    keep = h.clone()
    u = lens.random_direction(16, 1)["vector"]
    hk = lens.InjectionHook(u, 0.5, -1)
    out = hk(None, (h,), h)
    assert out is not h and out.data_ptr() != h.data_ptr()
    assert torch.equal(h, keep)                                  # in-place で書き換えていない
    exp = h + (-0.5) * h.norm(dim=-1, keepdim=True) * torch.as_tensor(u, dtype=torch.float32)
    assert torch.allclose(out, exp, atol=1e-6)
    ratio = (out - h).norm(dim=-1) / h.norm(dim=-1)
    assert torch.allclose(ratio, torch.full_like(ratio, 0.5), atol=1e-6)
    assert hk.calls == 1 and abs(hk.stats()["delta_over_h_max"] - 0.5) < 1e-6


def test_hook_tuple_output_and_dim_check():
    h = torch.randn(1, 3, 16)
    extra = object()
    hk = lens.InjectionHook(lens.random_direction(16, 1)["vector"], 1.0, 1)
    out = hk(None, (h,), (h, extra))
    assert isinstance(out, tuple) and out[1] is extra and not torch.equal(out[0], h)
    bad = lens.InjectionHook(lens.random_direction(8, 1)["vector"], 1.0, 1)
    with pytest.raises(ValueError):
        bad(None, (h,), h)


def test_hook_bf16_keeps_dtype():
    h = torch.randn(1, 3, 16, dtype=torch.bfloat16)
    out = lens.InjectionHook(lens.random_direction(16, 1)["vector"], 1.0, 1)(None, (h,), h)
    assert out.dtype == torch.bfloat16


def test_alpha_zero_hook_identical_and_removed():
    m = TinyLM()
    ad = LlamaAdapter({})
    ids = [1, 2, 3, 4]
    base = lens.last_logits(m, ids)
    mod = ad.layer_module(m, 2)
    h0 = lens.InjectionHook(lens.random_direction(16, 1)["vector"], 0.0, 1)
    l0 = lens.run_with_hook(m, mod, ids, h0)
    assert h0.calls == 1 and np.array_equal(l0, base)
    l1 = lens.run_with_hook(m, mod, ids, lens.InjectionHook(lens.random_direction(16, 1)["vector"],
                                                            1.0, 1))
    assert not np.array_equal(l1, base)
    assert len(mod._forward_hooks) == 0                          # 必ず外れている
    assert np.array_equal(lens.last_logits(m, ids), base)


@pytest.mark.parametrize("tuple_out", [False, True])
def test_run_lens_self_test_and_report(tuple_out):
    m = TinyLM(tuple_out=tuple_out)
    ad = LlamaAdapter({})
    enc = lambda msgs: [1, 5, 7, len(msgs[0]["content"]) % 40 + 2]   # noqa: E731
    dec = lambda t: f"<{t[0]}>"                                       # noqa: E731
    rep = lens.run_lens(m, ad, enc, dec, _dirs(), model_info={"model": {"name": "tiny"}})
    r = rep["results"]
    assert r["verdict"] == "not_judged" and r["not_judged_reason"]
    assert r["self_test"]["all_ok"], r["self_test"]
    assert r["self_test"]["delta_over_h_max_abs_error_vs_alpha"] < 1e-5
    assert len(r["runs"]) == 3 * 4 * 2 and len(r["sign_contrast"]) == 3 * 4
    assert {c["kind"] for c in r["controls"]} == {"no_hook_repeat", "alpha0_hook", "after_remove"}
    json_schema.validate_report(rep)
    assert r["directions"][0]["vector_sha256"] == lens.vector_sha256(_dirs()[0]["vector"])


def test_run_lens_byte_identical():
    ad = LlamaAdapter({})
    enc = lambda msgs: [3, 4, 5]                                      # noqa: E731
    b1 = determinism.dumps(lens.run_lens(TinyLM(), ad, enc, None, _dirs()))
    b2 = determinism.dumps(lens.run_lens(TinyLM(), ad, enc, None, _dirs()))
    assert b1 == b2


def test_run_lens_rejects_bad_params():
    m, ad = TinyLM(), LlamaAdapter({})
    enc = lambda msgs: [3, 4]                                         # noqa: E731
    with pytest.raises(ValueError):
        lens.run_lens(m, ad, enc, None, _dirs(), alphas=(0.0,))
    with pytest.raises(ValueError):
        lens.run_lens(m, ad, enc, None, _dirs(), signs=(2,))
    d = _dirs()
    d[0]["vector"] = -d[0]["vector"]                                  # 符号が未正規化
    with pytest.raises(ValueError):
        lens.run_lens(m, ad, enc, None, d)
    with pytest.raises(IndexError):
        lens.run_lens(m, ad, enc, None, _dirs(layer=9))


def test_sign_contrast_detects_symmetric_axis():
    """s=+1 と s=-1 の結果が異なり、両向きの KL が正であること。"""
    m, ad = TinyLM(), LlamaAdapter({})
    rep = lens.run_lens(m, ad, lambda msgs: [1, 2, 3], None, _dirs(), alphas=(1.0,))
    for s in rep["results"]["sign_contrast"]:
        assert not s["logits_identical"] and s["kl_plus_minus"] > 0 and s["kl_minus_plus"] > 0


def test_tiny_hf_llama_hook_semantics():
    """transformers の LlamaDecoderLayer (乱数初期化、ファイルを読まない) でフックが効くこと。"""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=3, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=64)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(cfg).eval()
    ad = detect(config={"architectures": ["LlamaForCausalLM"], "hidden_size": 32})
    rep = lens.run_lens(m, ad, lambda msgs: [1, 5, 9, 11], None,
                        [dict(lens.random_direction(32, 5), id="r", layer=1)])
    assert rep["results"]["self_test"]["all_ok"], rep["results"]["self_test"]
