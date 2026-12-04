"""モデル族ごとのテンソル名の解決 (層番号・役割)。``detect`` が config.json から選ぶ。"""
from __future__ import annotations

import json
import os

from .gemma4 import Gemma4Adapter
from .generic import GenericAdapter, TensorRole  # noqa: F401
from .llama import LlamaAdapter

ADAPTERS = {"gemma4": Gemma4Adapter, "llama": LlamaAdapter, "generic": GenericAdapter}


def load_config(model_dir: str) -> dict:
    p = os.path.join(model_dir, "config.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as fh:
        return json.load(fh)


def detect(model_dir: str | None = None, config: dict | None = None, name: str | None = None):
    """config.json の architectures / model_type からアダプタを選ぶ。name を渡せばそれを使う。"""
    if config is None:
        config = load_config(model_dir) if model_dir else {}
    if name:
        return ADAPTERS[name](config)
    archs = " ".join(config.get("architectures") or [])
    mt = str(config.get("model_type", ""))
    if "Gemma4" in archs or mt.startswith("gemma4"):
        return Gemma4Adapter(config)
    if "Llama" in archs or mt == "llama":
        return LlamaAdapter(config)
    return GenericAdapter(config)
