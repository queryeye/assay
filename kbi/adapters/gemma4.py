"""Gemma 4 (Gemma4ForConditionalGeneration) のアダプタ。

テンソル名は ``model.language_model.layers.{i}.…`` (31B / 26B / E2B)。モジュールのパスは
``model.model.language_model.layers[i]``。

26B-A4B (MoE) の層には密な ``mlp.*`` とエキスパートの ``experts.*`` が併存する:
- ``experts.down_proj``      [E, hidden, moe_inter]   → 残差に書く (残差軸 1、エキスパート軸 0)
- ``experts.gate_up_proj``   [E, 2·moe_inter, hidden] → 残差から読む (残差軸 2)
- ``router.proj.weight``     [E, hidden]              → 残差から読む (残差軸 1)
- ``router.scale`` / ``router.per_expert_scale``      → router_param
- ``layer_scalar`` [1]                                → scalar
"""
from __future__ import annotations

from .generic import GenericAdapter, TensorRole


class Gemma4Adapter(GenericAdapter):
    name = "gemma4"
    layer_path = "model.model.language_model.layers"

    def tower_of(self, name: str) -> str:
        if name.startswith("model.vision_tower") or name.startswith("model.embed_vision"):
            return "vision"
        if name.startswith("model.audio_tower") or name.startswith("model.embed_audio"):
            return "audio"
        if name.startswith("model.language_model.") or name.startswith("lm_head"):
            return "language"
        return "other"

    def resolve(self, name: str, shape: tuple) -> TensorRole:
        r = super().resolve(name, shape)
        mod, nd = r.module, len(tuple(shape))
        if mod == "router.proj" and nd == 2:
            return TensorRole(name, r.layer, mod, "residual_read", 1, None, r.tower)
        if mod in ("router.scale", "router.per_expert_scale"):
            return TensorRole(name, r.layer, mod, "router_param", None, None, r.tower)
        if mod == "layer_scalar":
            return TensorRole(name, r.layer, mod, "scalar", None, None, r.tower)
        if mod == "experts.down_proj" and nd == 3:
            return TensorRole(name, r.layer, mod, "residual_write", 1, 0, r.tower)
        if mod == "experts.gate_up_proj" and nd == 3:
            return TensorRole(name, r.layer, mod, "residual_read", 2, 0, r.tower)
        # 画像・音声の塔は残差ストリームが別。役割は汎用規則で付け、言語側とは tower で区別する
        return r


Adapter = Gemma4Adapter
