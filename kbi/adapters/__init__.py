"""モデル族ごとのテンソル名の解決 (層番号・役割)。``detect`` が config.json から選ぶ。"""
from __future__ import annotations

import os

from ..core import infile
from .gemma4 import Gemma4Adapter
from .generic import GenericAdapter, TensorRole  # noqa: F401
from .llama import LlamaAdapter

ADAPTERS = {"gemma4": Gemma4Adapter, "llama": LlamaAdapter, "generic": GenericAdapter}


def load_config(model_dir: str) -> dict:
    p = os.path.join(model_dir, "config.json")
    if not os.path.exists(p):
        return {}
    return infile.load_object(p)


def detect(model_dir: str | None = None, config: dict | None = None, name: str | None = None):
    """config.json の architectures / model_type からアダプタを選ぶ。name を渡せばそれを使う。"""
    if config is None:
        config = load_config(model_dir) if model_dir else {}
    if name:
        return ADAPTERS[name](config)
    a = config.get("architectures")             # 配列のはず。文字列でない要素は構造の名前ではないので見ない
    archs = " ".join(x for x in a if isinstance(x, str)) if isinstance(a, (list, tuple, dict, str)) else ""
    mt = str(config.get("model_type", ""))
    if "Gemma4" in archs or mt.startswith("gemma4"):
        return Gemma4Adapter(config)
    if "Llama" in archs or mt == "llama":
        return LlamaAdapter(config)
    return GenericAdapter(config)
