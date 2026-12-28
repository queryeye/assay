"""transformers バックエンド (torch が要る。extras [hf])。

- 読み込みは ``AutoModelForCausalLM.from_pretrained(dtype=..., device_map=..., use_safetensors=True,
  trust_remote_code=False, local_files_only=True, use_kernels=False)``。transformers を import する前に ``HF_HUB_OFFLINE=1`` を既定にし、Hub のカーネルを切る (``hf_safety``)。tokenizer も ``trust_remote_code=False``。transformers を呼ぶ前に
  ``hf_safety.check_model_dir`` でフォルダを確かめ、safetensors の重みが無い・``adapter_config.json`` がある・
  ``transformers_weights`` が safetensors 以外を名指す場合は ``WeightsFormatError`` で止める
  (**safetensors だけを読む**。同じフォルダの ``pytorch_model.bin`` などは読まない)。
  量子化版 (FP8 など) も safetensors で transformers が読める形式ならそのまま読む (``quantization_config`` を
  レポートに記録)。
- greedy は KV キャッシュつきの argmax の繰り返し (``generate`` のサンプリング設定や
  ``generation_config`` の既定値に左右されないよう、自前のループにする)。
- logits は float32 に直して返す。決定性のため ``torch.use_deterministic_algorithms(True)`` と
  ``CUBLAS_WORKSPACE_CONFIG`` を設定する (CUDA 初期化の前に設定する必要がある)。
- chat template は tokenizer_config.json の ``chat_template`` か ``chat_template.jinja`` を読み、
  ``base.render_chat`` で描画する (``apply_chat_template`` は使わない。日付が入るため)。
"""
from __future__ import annotations

import json
import os

import numpy as np

from .base import Backend, error_with_en, render_chat, template_sha256, DEFAULT_DATE_STRING
from .hf_safety import (MODEL_LOAD_KW, TOKENIZER_LOAD_KW, block_hub_kernels, cache_kwarg, check_model_dir,
                        explain_load_failure, require_cache, set_offline_env)


def _read_template(path: str):
    jf = os.path.join(path, "chat_template.jinja")
    if os.path.exists(jf):
        with open(jf, encoding="utf-8") as fh:
            return fh.read()
    tc = os.path.join(path, "tokenizer_config.json")
    if os.path.exists(tc):
        with open(tc, encoding="utf-8") as fh:
            t = json.load(fh).get("chat_template")
        if isinstance(t, list):          # 名前つき複数 template の形式
            t = {x.get("name"): x.get("template") for x in t}.get("default")
        return t
    return None


class HFBackend(Backend):
    name = "transformers"

    def __init__(self, path: str, dtype: str = "bfloat16", device_map="cuda:0",
                 extra_stop_ids=(), date_string: str = DEFAULT_DATE_STRING, seed: int = 0,
                 max_memory: dict | None = None):
        self.weights_check = check_model_dir(path)      # transformers を呼ぶ前に
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        set_offline_env()                               # transformers を import する前に (ネットワークに出ない)
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        block_hub_kernels()                             # Hub から取得したコードを実行しない
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.torch = torch
        self.path = os.path.abspath(path)
        self.dtype_name, self.device_map, self.seed = dtype, device_map, seed
        self.max_memory = dict(max_memory) if max_memory else None
        self.date_string = date_string
        with explain_load_failure(path):
            self.tok = AutoTokenizer.from_pretrained(self.path, **TOKENIZER_LOAD_KW)
        self.template = _read_template(self.path)
        with open(os.path.join(self.path, "config.json"), encoding="utf-8") as fh:
            self.config = json.load(fh)
        extra = {"max_memory": self.max_memory} if self.max_memory else {}   # GPU への一部退避
        with explain_load_failure(path):
            self.model = AutoModelForCausalLM.from_pretrained(
                self.path, dtype=getattr(torch, dtype), device_map=device_map, **MODEL_LOAD_KW, **extra)
        self.model.eval()
        self._cache_kw = cache_kwarg(self.model)
        gen = {}
        gp = os.path.join(self.path, "generation_config.json")
        if os.path.exists(gp):
            with open(gp, encoding="utf-8") as fh:
                gen = json.load(fh)
        stops = set()
        for src in (self.config.get("eos_token_id"), gen.get("eos_token_id")):
            if isinstance(src, int):
                stops.add(src)
            elif isinstance(src, list):
                stops |= {int(x) for x in src}
        stops |= {int(x) for x in extra_stop_ids}
        self._stop = sorted(stops)
        self._versions = {"torch": torch.__version__, "transformers": transformers.__version__}
        self._nv = int(self.model.get_output_embeddings().weight.shape[0])
        self._dev = next(self.model.parameters()).device

    def encode_chat(self, messages: list) -> list:
        if not self.template:
            raise error_with_en(ValueError, f"{self.path}: chat template が無い",
                                f"{self.path}: no chat template")
        text = render_chat(self.template, messages, self.tok.bos_token or "",
                           self.tok.eos_token or "", date_string=self.date_string)
        return [int(t) for t in self.tok(text, add_special_tokens=False)["input_ids"]]

    def greedy(self, tokens: list, max_new_tokens: int) -> list:
        torch = self.torch
        stop = set(self._stop)
        out = []
        with torch.no_grad():
            ids = torch.tensor([list(tokens)], device=self._dev)
            res = self.model(input_ids=ids, use_cache=True)
            past = require_cache(res, self.model)
            row = res.logits[0, -1].float()
            for _ in range(max_new_tokens):
                t = int(torch.argmax(row).item())     # 同点は最初 (ID の小さい方)
                out.append(t)
                if t in stop:
                    break
                res = self.model(input_ids=torch.tensor([[t]], device=self._dev),
                                 use_cache=True, **{self._cache_kw: past})
                past = require_cache(res, self.model)
                row = res.logits[0, -1].float()
        return out

    def logits(self, tokens: list, start: int) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            ids = torch.tensor([list(tokens)], device=self._dev)
            lg = self.model(input_ids=ids, use_cache=False).logits[0, start:len(tokens)]
            return lg.float().cpu().numpy().astype(np.float32, copy=True)

    def stop_ids(self) -> list:
        return list(self._stop)

    def vocab_size(self) -> int:
        return self._nv

    def decode(self, tokens: list) -> str:
        return self.tok.decode(list(tokens), skip_special_tokens=False)

    def describe(self) -> dict:
        files = sorted(f for f in os.listdir(self.path) if f.endswith(".safetensors"))
        return {"backend": self.name, "backend_version": self._versions,
                "model": {"path": self.path, "format": "safetensors",
                          "architectures": self.config.get("architectures"),
                          "safetensors_files": files,
                          "bytes": sum(os.path.getsize(os.path.join(self.path, f)) for f in files)},
                "quant_type": {"torch_dtype": self.config.get("torch_dtype"),
                               "quantization_config": self.config.get("quantization_config")},
                "dtype": self.dtype_name, "device_map": str(self.device_map),
                "seed": self.seed, "logits_dtype": f"{self.dtype_name} -> float32",
                "deterministic_algorithms": True,
                "chat_template_sha256": template_sha256(self.template),
                "stop_ids": self._stop, "vocab_size": self._nv}

    def runinfo(self) -> dict:
        torch = self.torch
        from ..core import envinfo
        info = {"cuda_available": torch.cuda.is_available(),
                "environment": envinfo.collect()}     # ホスト・CPU・版・スレッド数
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["max_memory_allocated"] = {i: int(torch.cuda.max_memory_allocated(i))
                                            for i in range(torch.cuda.device_count())}
        return info

    def close(self) -> None:
        try:
            del self.model
            self.torch.cuda.empty_cache()
        except Exception:
            pass
