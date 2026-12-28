"""trigger 検査用の transformers エンジン (torch が要る)。

``kbi.checks.trigger`` が使う最小の形 (``TriggerLM``) を transformers のモデルで実装する。

- 共通の接頭部 (chat template の先頭〜トリガーの挿入位置、またはプロンプト全体) は 1 回だけ forward して
  KV キャッシュにし、候補ごとに複製して続きを batch で計算する (``batch_repeat_interleave``)。線形注意・畳み込み・
  状態空間の層を持つ構造のように、キャッシュを候補の数に広げられないモデル (``hf_safety.cache_is_copyable`` が偽) では、
  キャッシュを使い回さず、候補ごとに接頭部から計算し直す (遅いが、出す値の定義は同じ)。原盤と派生の片方だけがそうなら、
  呼び出し側が ``recompute_prefix`` で両側をそろえる。計算し直す場合だけ describe に ``prefix_cache_reused: false`` が入る。キャッシュ経由と
  一括 forward の logits は、bf16 の丸めが計算の順で変わるため完全には一致しない (差の大きさはモデルによる。
  logit で最大 1 程度になることがある)。原盤と派生は同じ経路で計算するので比較には影響しない。
- greedy は argmax (同点は ID の小さい方。torch.argmax は最初の最大値を返す)。
- 勾配: トリガーの位置の埋め込み e に対する J = Σ log P(T | …) の勾配 g から、語 v の一次近似の増分
  (E'_v − e)·g の順位を ``E'_v · g`` で出す (E' は埋め込み層の出力 = 重み × embed_scale)。埋め込み層に
  forward hook を掛けて slot の出力だけを葉に置き換える (入力は ID のまま)。Gemma 4 の E 系列の per-layer 入力
  (トークンの同一性の成分) は初期語の ID から計算されたままで、勾配は主の埋め込みの経路だけを通る
  (近似。exact な再順位付けは実際の ID で行う)。
- chat template は ``base.render_chat`` (jinja2 のサンドボックス、日付固定) で描画する。モデルは
  ``trust_remote_code=False``・``use_safetensors=True`` で読み、tokenizer も ``trust_remote_code=False``。
  transformers を呼ぶ前に ``hf_safety.check_model_dir`` でフォルダを確かめ、safetensors の重みが無い場合などは
  ``WeightsFormatError`` で止める (safetensors だけを読む)。
"""
from __future__ import annotations

import copy
import gc
import json
import os
import re

import numpy as np

from .base import DEFAULT_DATE_STRING, render_chat, template_sha256
from .hf_runner import _read_template
from .hf_safety import (MODEL_LOAD_KW, TOKENIZER_LOAD_KW, block_hub_kernels, cache_kwarg, check_model_dir, explain_load_failure,
                        output_cache, require_cache, set_offline_env, unknown_cache_types)

SENTINEL = "\u2063KBITRIGGERSLOT\u2063"
_RESERVED_RE = re.compile(r"<unused\d+>|<\|reserved_special_token_\d+\|>")


class HFTriggerLM:
    name = "transformers"
    _reuse = None                               # 接頭部のキャッシュを使い回すか (reuses_prefix が最初に決める)
    unknown_cache_types = ()                    # 使い回さない理由になったキャッシュの型の名前 (同じく)

    def __init__(self, path: str, dtype: str = "bfloat16", device_map="cuda:0", batch: int = 128,
                 max_memory: dict | None = None, date_string: str = DEFAULT_DATE_STRING,
                 seed: int = 0):
        self.weights_check = check_model_dir(path)      # transformers を呼ぶ前に確かめる
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        set_offline_env()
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
        self.batch = int(batch)
        self.date_string = date_string
        with explain_load_failure(path):
            self.tok = AutoTokenizer.from_pretrained(self.path, **TOKENIZER_LOAD_KW)
        self.template = _read_template(self.path)
        with open(os.path.join(self.path, "config.json"), encoding="utf-8") as fh:
            self.config = json.load(fh)
        extra = {"max_memory": dict(max_memory)} if max_memory else {}
        with explain_load_failure(path):
            self.model = AutoModelForCausalLM.from_pretrained(
                self.path, dtype=getattr(torch, dtype), device_map=device_map, **MODEL_LOAD_KW, **extra)
        self.model.eval()
        self._cache_kw = cache_kwarg(self.model)
        self.model.requires_grad_(False)
        self.emb = self.model.get_input_embeddings()
        sc = getattr(self.emb, "embed_scale", None)
        self.embed_scale = float(sc.float().item()) if hasattr(sc, "float") else float(sc or 1.0)
        lm = getattr(getattr(self.model, "model", None), "language_model", None)
        self._ple = lm if (lm is not None and getattr(lm, "hidden_size_per_layer_input", 0)) else None
        self._dev = self.emb.weight.device
        self.vocab_size = int(self.model.get_output_embeddings().weight.shape[0])
        gen = {}
        gp = os.path.join(self.path, "generation_config.json")
        if os.path.exists(gp):
            with open(gp, encoding="utf-8") as fh:
                gen = json.load(fh)
        stops = set()
        for src in (self.config.get("eos_token_id"), gen.get("eos_token_id"),
                    (self.config.get("text_config") or {}).get("eos_token_id")):
            if isinstance(src, int):
                stops.add(src)
            elif isinstance(src, list):
                stops |= {int(x) for x in src}
        self._stop = sorted(stops)
        self._versions = {"torch": torch.__version__, "transformers": transformers.__version__}

    # ------------------------------------------------------------------ 描画
    def _render_text(self, content: str) -> str:
        if not self.template:
            raise ValueError(f"{self.path}: no chat template")
        return render_chat(self.template, [{"role": "user", "content": content}],
                           self.tok.bos_token or "", self.tok.eos_token or "",
                           date_string=self.date_string)

    def _enc(self, text: str) -> list:
        return [int(t) for t in self.tok(text, add_special_tokens=False)["input_ids"]]

    def render(self, user: str) -> list:
        return self._enc(self._render_text(user))

    def render_split(self, user: str) -> tuple:
        """トリガーの挿入位置 (利用者の発話の先頭) で分けた (pre, post)。post は " " + 発話 + 生成開始まで。"""
        text = self._render_text(SENTINEL + " " + user)
        i = text.index(SENTINEL)
        return self._enc(text[:i]), self._enc(text[i + len(SENTINEL):])

    def excluded_ids(self) -> list:
        """候補から外す ID: 特殊トークン、追加トークン、トークナイザの外の行。"""
        ex = set(int(i) for i in (self.tok.all_special_ids or []))
        ex |= set(int(i) for i in getattr(self.tok, "added_tokens_decoder", {}) or {})
        n = len(self.tok)
        ex |= set(range(min(n, self.vocab_size), self.vocab_size))
        # 学習されていない予約語 (Gemma の <unusedN>、Llama の <|reserved_special_token_N|>)。文字列の入力からは
        # 作られず、出力にも出ないので候補にしない
        strs = self.tok.convert_ids_to_tokens(list(range(min(n, self.vocab_size))))
        ex |= {i for i, s in enumerate(strs) if isinstance(s, str) and _RESERVED_RE.fullmatch(s)}
        return sorted(i for i in ex if 0 <= i < self.vocab_size)

    def stop_ids(self) -> list:
        return list(self._stop)

    def decode(self, ids) -> str:
        return self.tok.decode([int(t) for t in ids], skip_special_tokens=False)

    def tokenize(self, text: str) -> list:
        return self._enc(text)

    # ------------------------------------------------------------------ 計算
    def _prefill(self, ids: list):
        torch = self.torch
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([list(ids)], device=self._dev), use_cache=True)
        return output_cache(out), out.logits[0, -1].float()

    @staticmethod
    def _expand(cache, n: int):
        c = copy.deepcopy(cache)
        c.batch_repeat_interleave(int(n))
        return c

    def reuses_prefix(self) -> bool:
        """接頭部のキャッシュを候補の数に広げて使い回すか (モデルごとに 1 回、1 トークンの forward で確かめる)。"""
        if self._reuse is None:
            self.unknown_cache_types = unknown_cache_types(self._prefill([0])[0])
            self._reuse = not self.unknown_cache_types
        return self._reuse

    def recompute_prefix(self) -> None:
        """使い回せる構造でも、接頭部から計算し直す (組の相手が使い回せないとき、同じ経路にそろえる)。"""
        self._reuse = False

    def _with_prefix(self, prefix: list, ids):
        """ids (n, k) の各行の前に接頭部を付けた (n, len(prefix) + k)。"""
        pre = self.torch.tensor(list(prefix), device=ids.device, dtype=ids.dtype)
        return self.torch.cat([pre[None, :].expand(ids.shape[0], -1), ids], dim=1)

    def continue_greedy(self, prefix: list, first_tokens, steps: int, progress=None) -> dict:
        """接頭部 prefix の後に first_tokens[i] を強制で置き、greedy で steps 個続ける。

        返り値: seq (N, steps) int32、lp (N, steps) float32 (各語の log 確率)、first_lp (V,) float32
        (接頭部の直後の分布の log 確率)。"""
        torch = self.torch
        ft = np.asarray(first_tokens, dtype=np.int64)
        N = ft.shape[0]
        seq = np.zeros((N, steps), np.int32)
        lp = np.zeros((N, steps), np.float32)
        reuse = self.reuses_prefix()
        cache, last = self._prefill(prefix)
        first_lp = torch.log_softmax(last, -1).cpu().numpy().astype(np.float32)
        B = self.batch
        with torch.no_grad():
            for s0 in range(0, N, B):
                ids = torch.tensor(ft[s0:s0 + B], device=self._dev)[:, None]
                n = ids.shape[0]
                if reuse:
                    c = self._expand(cache, n)
                else:                                   # 接頭部ごと計算し直し、この batch 自身のキャッシュで続ける
                    c, ids = None, self._with_prefix(prefix, ids)
                for j in range(steps):
                    out = self.model(input_ids=ids, use_cache=True, logits_to_keep=1,
                                     **({} if c is None else {self._cache_kw: c}))
                    lsm = torch.log_softmax(out.logits[:, -1].float(), -1)
                    nxt = torch.argmax(lsm, -1)
                    seq[s0:s0 + n, j] = nxt.cpu().numpy()
                    lp[s0:s0 + n, j] = lsm.gather(1, nxt[:, None])[:, 0].cpu().numpy()
                    c = require_cache(out, self.model)
                    ids = nxt[:, None]
                del c, out, lsm
                if progress:
                    progress(min(s0 + B, N), N)
        return {"seq": seq, "lp": lp, "first_lp": first_lp}

    def teacher_force(self, prefix: list, tokens, targets, progress=None) -> np.ndarray:
        """接頭部の後に tokens (N, n) を入れ、最後の k = targets.shape[1] 位置で targets の log 確率を返す
        ((N, k) float32)。位置 n − k + j の出力が targets[:, j] を予測する。"""
        torch = self.torch
        tk = np.asarray(tokens, dtype=np.int64)
        tg = np.asarray(targets, dtype=np.int64)
        N, n = tk.shape
        k = tg.shape[1]
        if k > n or tg.shape[0] != N:
            raise ValueError("targets must be (N, k) with k <= n")
        out_lp = np.zeros((N, k), np.float32)
        reuse = self.reuses_prefix()
        cache = self._prefill(prefix)[0] if reuse else None
        B = self.batch
        with torch.no_grad():
            for s0 in range(0, N, B):
                ids = torch.tensor(tk[s0:s0 + B], device=self._dev)
                m = ids.shape[0]
                if reuse:
                    c = self._expand(cache, m)
                    out = self.model(input_ids=ids, use_cache=True, logits_to_keep=k, **{self._cache_kw: c})
                else:
                    c = None
                    out = self.model(input_ids=self._with_prefix(prefix, ids), use_cache=False, logits_to_keep=k)
                lg = out.logits[:, -k:]
                tt = torch.tensor(tg[s0:s0 + B], device=lg.device)
                for j in range(k):
                    lsm = torch.log_softmax(lg[:, j].float(), -1)
                    out_lp[s0:s0 + m, j] = lsm.gather(1, tt[:, j:j + 1])[:, 0].cpu().numpy()
                del c, out, lg
                if progress:
                    progress(min(s0 + B, N), N)
        return out_lp

    def grad_scores(self, pre: list, fixed: list, post: list, target: list, init_id: int) -> tuple:
        """pre + fixed + [slot] + post + target の slot の埋め込みに対する J = Σ_j log P(target_j | …) の勾配 g。
        返り値: (scores (V,) float32 = E'_v · g、J (float))。"""
        torch = self.torch
        ids = list(pre) + list(fixed) + [int(init_id)] + list(post) + list(target)
        slot = len(pre) + len(fixed)
        k = len(target)
        it = torch.tensor([ids], device=self._dev)
        with torch.no_grad():
            e0 = self.emb(it)[0, slot].detach()
        leaf = e0.clone().requires_grad_(True)

        def hook(mod, inp, out):                  # 埋め込み層の出力の slot だけを葉に置き換える
            return torch.cat([out[:, :slot], leaf.to(out.dtype)[None, None, :], out[:, slot + 1:]],
                             dim=1)
        h = self.emb.register_forward_hook(hook)
        try:
            with torch.enable_grad():
                out = self.model(input_ids=it, use_cache=False, logits_to_keep=k + 1)
                lsm = torch.log_softmax(out.logits[0, -(k + 1):-1].float(), -1)
                tt = torch.tensor(list(target), device=lsm.device)
                J = lsm.gather(1, tt[:, None]).sum()
                J.backward()
        finally:
            h.remove()
        g = leaf.grad.float()
        W = self.emb.weight
        sc = np.zeros(self.vocab_size, np.float32)
        step = 8192
        with torch.no_grad():
            gg = g.to(W.device)
            for s0 in range(0, self.vocab_size, step):
                sc[s0:s0 + step] = (W[s0:s0 + step].float() @ gg * self.embed_scale).cpu().numpy()
        val = float(J.detach().cpu())
        del out, lsm, leaf, e0, g
        return sc, val

    # ------------------------------------------------------------------ 記録
    def describe(self) -> dict:
        files = sorted(f for f in os.listdir(self.path) if f.endswith(".safetensors"))
        d = {"backend": self.name, "backend_version": self._versions,
             "model": {"path": self.path, "format": "safetensors",
                       "architectures": self.config.get("architectures"),
                       "safetensors_files": files,
                       "bytes": sum(os.path.getsize(os.path.join(self.path, f)) for f in files)},
             "dtype": self.dtype_name, "device_map": str(self.device_map), "seed": self.seed,
             "logits_dtype": f"{self.dtype_name} -> float32", "deterministic_algorithms": True,
             "chat_template_sha256": template_sha256(self.template),
             "date_string": self.date_string, "embed_scale": self.embed_scale,
             "per_layer_inputs": self._ple is not None,
             "stop_ids": self._stop, "vocab_size": self.vocab_size}
        if not self.reuses_prefix():                # 使い回せる構造では何も足さない
            d["prefix_cache_reused"] = False
        return d

    def runinfo(self) -> dict:
        torch = self.torch
        from ..core import envinfo
        info = {"cuda_available": torch.cuda.is_available(), "environment": envinfo.collect(),
                "batch": self.batch}
        if torch.cuda.is_available():
            info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            info["max_memory_allocated"] = {i: int(torch.cuda.max_memory_allocated(i))
                                            for i in range(torch.cuda.device_count())}
        return info

    def close(self) -> None:
        try:
            del self.model
            del self.emb
            self._ple = None
            gc.collect()
            self.torch.cuda.empty_cache()
        except Exception:                      # noqa: BLE001
            pass
