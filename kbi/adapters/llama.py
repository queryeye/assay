"""Llama 系 (LlamaForCausalLM) のアダプタ。テンソル名は ``model.layers.{i}.self_attn.*`` /
``model.layers.{i}.mlp.*``、モジュールのパスは ``model.model.layers[i]``
(Llama-3.2-3B-Instruct、transformers 5.23.0 で 28 層・層の出力が Tensor であることを 2026-11-19 に確認)。

既知の名前は汎用規則で解決できる。Llama で役割が決まらない名前は ``unknown`` のまま報告する
(未知のテンソルが変更されていること自体が検査上の手がかりになるため、推測で役割を付けない)。
"""
from __future__ import annotations

from .generic import GenericAdapter, TensorRole

KNOWN_MODULES = {
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    "input_layernorm", "post_attention_layernorm",
}


class LlamaAdapter(GenericAdapter):
    name = "llama"
    layer_path = "model.model.layers"

    def resolve(self, name: str, shape: tuple) -> TensorRole:
        r = super().resolve(name, shape)
        if r.layer is not None and r.module not in KNOWN_MODULES:
            return TensorRole(name, r.layer, r.module, "unknown", None, None, r.tower)
        return r


Adapter = LlamaAdapter
