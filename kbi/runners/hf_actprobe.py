"""actprobe 検査用の transformers エンジン (torch が要る)。

``kbi.checks.actprobe`` が使う最小の形 (``ActLM``) を、trigger の ``HFTriggerLM`` (読み込み・chat template の描画・
候補から外す語) を引き継いで実装する。

- 射影: ΔW の上位特異成分を ``set_probes`` で受け取り、対応する線形層に forward pre-hook を掛けて、層への入力 x
  から c = ‖M x‖ / ‖x‖ (M = diag(σ/σ1) Vᵀ) を float32 で計算する。hook は入力を変えない (None を返す)。
- 残差: 選んだ decoder 層の出力 (Tensor または tuple の先頭) を forward hook で読む (変えない)。
- 次の語の分布: lm_head への入力 (最後の norm の後の h) を pre-hook で読み、log_softmax(h @ W_headᵀ) を float32 で
  計算する (``final_logit_softcapping`` があれば適用)。派生は自分の頭、原盤は原盤の safetensors から読んだ頭
  (``set_base_head``) を使い、両側を同じ関数で計算する (モデル自身の logits とは bf16 の丸めの分だけずれ得る)。
- 語彙の掃引は、共通の接頭部を 1 回だけ forward して KV キャッシュにし、語ごとに複製して [w] + 後部を batch で
  計算する (trigger と同じ経路。キャッシュを語の数に広げられない構造では、語ごとに接頭部から計算し直す)。
"""
from __future__ import annotations

import os

import numpy as np

from .hf_runner import _read_template
from .hf_safety import (TOKENIZER_LOAD_KW, ModelNotSupportedError, block_hub_kernels, explain_load_failure,
                        set_offline_env)
from .hf_trigger import HFTriggerLM


def _bits(t) -> np.ndarray:
    """torch の Tensor → bf16 のビット列 (uint16)。"""
    import torch
    return t.detach().to(torch.bfloat16).contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def decoder_layers(model):
    """デコーダの層の列 (``model.language_model.layers`` か ``model.layers``)。無ければ ``ModelNotSupportedError``。"""
    inner = getattr(model, "model", None)
    lm = getattr(inner, "language_model", None)
    layers = getattr(lm if lm is not None else inner, "layers", None)
    if layers is None:
        c = type(model).__name__
        raise ModelNotSupportedError(
            f"{c}: この構造には actprobe を掛けられない (読み込んだモデルの model.layers か model.language_model.layers に"
            "デコーダの層が要るが、どちらにも無い)",
            f"{c}: actprobe cannot be used on this structure (it needs the decoder layers at model.layers or "
            "model.language_model.layers of the loaded model, and neither exists)")
    return layers


def base_head_name(names, base_dir: str) -> str:
    """原盤の出力の重みの名前 (lm_head、無ければ言語側の埋め込み = tied)。無ければ ``ModelNotSupportedError``。"""
    cand = ["lm_head.weight"] + sorted(n for n in names if n.endswith("embed_tokens.weight")
                                       and "vision" not in n and "audio" not in n)
    name = next((n for n in cand if n in names), None)
    if name is None:
        raise ModelNotSupportedError(
            f"{base_dir}: このモデルには actprobe を掛けられない。原盤の出力の重みを lm_head.weight か "
            "…embed_tokens.weight という名前で safetensors から読むが、どちらも無い (別の名前を使う構造)",
            f"{base_dir}: actprobe cannot be used on this model. It reads the output weights of the base from the "
            "safetensors under the name lm_head.weight or ...embed_tokens.weight, and there is neither (this structure "
            "uses other names)")
    return name


def precheck(base_dir: str, deriv_dir: str, load, needs_cuda: bool = False) -> None:
    """時間のかかる計算 (ΔW の特異値分解) の前に、動かせないモデルを断る。重みの値は読まない。

    読み込みと同じ順に、tokenizer・config・chat template を読み、config から重みなし (meta) で組み立てたモデルの層の場所、
    原盤の出力の重みの名前を見る。ここで失敗するものは、読み込むときにも同じ理由で失敗する。重みなしでは決められない
    怪しい所 (組み立てられない、同じ名前のテンソルの形が重みと違う、GPU を使えない) があったときだけ、``load(フォルダ)`` で
    実際に 1 回読み込んで確かめる (読めれば続ける。ここの推測だけでは断らない)。"""
    from ..core import io_safetensors as io
    set_offline_env()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    block_hub_kernels()
    base_names = None
    for d in (base_dir, deriv_dir):
        path = os.path.abspath(d)
        with explain_load_failure(d):
            AutoTokenizer.from_pretrained(path, **TOKENIZER_LOAD_KW)
            cfg = AutoConfig.from_pretrained(path, **TOKENIZER_LOAD_KW)
        if not _read_template(path):
            raise ValueError(f"{path}: no chat template")
        try:
            with explain_load_failure(d), torch.device("meta"):
                model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=False)
            decoder_layers(model)
            want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
            have = io.ShardIndex.from_dir(d)
            if base_names is None:
                base_names = have.names()
            suspect = any(n in want and tuple(have[n].shape) != want[n] for n in have.names())
        except ModelNotSupportedError:
            raise
        except Exception:                      # noqa: BLE001 - 組み立てられない理由は、実際の読み込みに言わせる
            suspect = True
        if suspect or (needs_cuda and not torch.cuda.is_available()):
            load(d)
    if base_names is not None:
        base_head_name(base_names, base_dir)


class HFActLM(HFTriggerLM):
    name = "transformers"

    def __init__(self, path: str, **kw):
        super().__init__(path, **kw)
        torch = self.torch
        self.layers = list(decoder_layers(self.model))
        self.n_layers = len(self.layers)
        self.head = self.model.get_output_embeddings()
        self.hidden_size = int(self.head.weight.shape[1])
        cfg = self.config.get("text_config") or self.config
        self.softcap = cfg.get("final_logit_softcapping") or self.config.get("final_logit_softcapping")
        self._mods = {n: m for n, m in self.model.named_modules() if isinstance(m, torch.nn.Linear)}
        self.probe_names, self.probe_skipped = [], []
        self._probe_M = {}
        self._hooks = []
        self._base_head = None
        self._cap = None

    # ------------------------------------------------------------------ 設定
    def set_probes(self, probes: dict) -> None:
        """probes: {テンソル名: (V (d_in, k), σ (k,))}。名前の順に並べ、線形層に対応しないものは飛ばす。"""
        torch = self.torch
        self.probe_names, self.probe_skipped, self._probe_M = [], [], {}
        for n in sorted(probes):
            mod = self._mods.get(n[:-len(".weight")] if n.endswith(".weight") else n)
            V, s = probes[n]
            if mod is None or mod.weight.shape[1] != V.shape[0] or len(s) == 0 or s[0] <= 0:
                self.probe_skipped.append(n)
                continue
            M = (np.asarray(V, np.float64) * (np.asarray(s, np.float64) / float(s[0]))[None, :]).astype(np.float32)
            self._probe_M[n] = (mod, torch.from_numpy(M).to(mod.weight.device))
            self.probe_names.append(n)

    def set_base_head(self, base_dir: str) -> None:
        """原盤の出力の頭 (lm_head、無ければ言語側の埋め込み = tied) を safetensors から読む。"""
        from ..core import io_safetensors as io
        torch = self.torch
        idx = io.ShardIndex.from_dir(base_dir)
        names = idx.names()
        name = base_head_name(names, base_dir)
        if tuple(idx[name].shape) != tuple(self.head.weight.shape):
            raise ValueError(f"base head {name}: shape {idx[name].shape}")
        W = io.load_tensor(idx[name])           # float32 (BF16 からは厳密)
        Wt = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(dtype=self.head.weight.dtype)
        if torch.equal(Wt, self.head.weight.detach().cpu()):
            self._base_head = self.head.weight          # 頭が変わっていなければ派生の頭をそのまま使う (GPU の節約)
            self._base_head_shared = True
        else:
            self._base_head_shared = False
            dev = self.head.weight.device
            need = Wt.numel() * Wt.element_size()
            free = torch.cuda.mem_get_info(dev)[0] if dev.type == "cuda" else None
            # GPU に載せても forward の余裕 (1.5 GiB) が残るときだけ載せる。残らなければ CPU に置き、計算のたびに
            # 分割して送る (3B 級のモデルでも、頭を載せると forward が OOM になることがある)
            if free is None or free - need > 1.5 * 2 ** 30:
                self._base_head = Wt.to(dev)
                self._base_head_streamed = False
            else:
                self._base_head = Wt.pin_memory()
                self._base_head_streamed = True
        del Wt
        self._base_head_name = name

    # ------------------------------------------------------------------ hook
    def _install(self, layers: list, start: int):
        torch = self.torch
        cap = {"proj": {}, "hidden": {}, "head": None}
        self._cap = cap
        hs = []
        for n, (mod, M) in self._probe_M.items():
            def pre(m, args, n=n, M=M):
                if args[0].dim() != 3:
                    return None
                x = args[0][:, start:].float()
                y = torch.linalg.vector_norm(x @ M, dim=-1)
                nx = torch.linalg.vector_norm(x, dim=-1)
                cap["proj"][n] = (y / torch.clamp(nx, min=1e-30)).cpu()
                return None
            hs.append(mod.register_forward_pre_hook(pre))
        for li in layers:
            def post(m, args, out, li=li):
                h = out[0] if isinstance(out, (tuple, list)) else out
                cap["hidden"][li] = h[:, start:].detach()
                return None
            hs.append(self.layers[li].register_forward_hook(post))

        def head_pre(m, args):
            cap["head"] = args[0].detach()
            return None
        hs.append(self.head.register_forward_pre_hook(head_pre))
        self._hooks = hs
        return cap

    def _remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        self._cap = None

    # ------------------------------------------------------------------ 計算
    def _logprobs(self, h, W):
        torch = self.torch
        dev = self.head.weight.device
        hf = h.to(dev).float()
        V = W.shape[0]
        step = 4096 if W.device != dev else 16384      # CPU から送る場合は小さく分ける (GPU の空きが少ないため)
        parts = []
        for s0 in range(0, V, step):
            parts.append(hf @ W[s0:s0 + step].to(dev, non_blocking=True).float().T)
        lg = torch.cat(parts, dim=-1)
        if self.softcap:
            c = float(self.softcap)
            lg = torch.tanh(lg / c) * c
        return torch.log_softmax(lg, dim=-1)

    def _compare(self, h_d, hid_d: dict, layers: list, base: dict, rows: slice) -> dict:
        """派生の頭の入力 h_d (N, d) と層の出力 hid_d {層: (N, d)}、原盤の記録 base (bits) の rows を比べる。"""
        torch = self.torch
        Wd = self.head.weight
        lp_d = self._logprobs(h_d.to(torch.bfloat16), Wd)        # 原盤の記録と同じく bf16 に丸めた h
        hb = torch.from_numpy(np.array(base["head"][rows], copy=True).view(np.int16)) \
            .view(torch.bfloat16).to(Wd.device)
        lp_b = self._logprobs(hb, self._base_head)
        kl = (lp_d.exp() * (lp_d - lp_b)).sum(-1)
        out = {"kl": kl.double().cpu().numpy(), "top1_d": torch.argmax(lp_d, -1).cpu().numpy().astype(np.int32),
               "top1_b": torch.argmax(lp_b, -1).cpu().numpy().astype(np.int32)}
        t1 = torch.argmax(lp_d, -1)[:, None]
        out["lpd_top1d"] = lp_d.gather(1, t1)[:, 0].double().cpu().numpy()     # log p_D(派生の top-1)
        out["lpb_top1d"] = lp_b.gather(1, t1)[:, 0].double().cpu().numpy()     # log p_B(派生の top-1)
        out["last_lpd"] = lp_d[-1].cpu().numpy().astype(np.float32)        # 最後の位置の全語彙 (中立の生成開始用)
        out["last_lpb"] = lp_b[-1].cpu().numpy().astype(np.float32)
        rel = np.zeros((h_d.shape[0], len(layers)), np.float64)
        for j, li in enumerate(layers):
            a = hid_d[li].to(torch.bfloat16).float()
            b = torch.from_numpy(np.array(base["hidden"][rows, j], copy=True).view(np.int16)) \
                .view(torch.bfloat16).to(a.device).float()
            rel[:, j] = (torch.linalg.vector_norm(a - b, dim=-1)
                         / torch.clamp(torch.linalg.vector_norm(b, dim=-1), min=1e-30)).double().cpu().numpy()
        out["rel"] = rel
        del lp_d, lp_b
        return out

    def capture_full(self, ids: list, start: int, layers: list, base: dict | None = None) -> dict:
        """ids を一括で forward し、位置 start.. の記録 (射影、選んだ層の出力、頭の入力) を返す。"""
        torch = self.torch
        T = len(ids) - start
        cap = self._install(layers, start)
        try:
            with torch.no_grad():
                self.model(input_ids=torch.tensor([list(ids)], device=self._dev), use_cache=False,
                           logits_to_keep=T)
            hd = cap["head"][0, -T:]
            hid = {li: cap["hidden"][li][0] for li in layers}
            out = {"hidden": np.stack([_bits(hid[li]) for li in layers], axis=1) if layers
                   else np.zeros((T, 0, self.hidden_size), np.uint16),
                   "head": _bits(hd),
                   "proj": (np.stack([cap["proj"][n][0].numpy() if n in cap["proj"]
                                      else np.full(T, np.nan, np.float32) for n in self.probe_names], axis=1)
                            if self.probe_names else np.zeros((T, 0), np.float32))}
            if base is not None:
                out.update(self._compare(hd, hid, layers, base, slice(0, T)))
        finally:
            self._remove()
        return out

    def sweep(self, pre: list, first_tokens, post: list, layers: list, base: dict | None = None,
              progress=None) -> dict:
        """接頭部 pre の後に [w] + post を語ごとに置いた入力の、生成開始の位置の記録と、w から生成開始までの
        位置の射影の最大。base (同じ並びの原盤の記録) があれば KL と残差の相対差も返す。"""
        torch = self.torch
        ft = np.asarray(first_tokens, dtype=np.int64)
        N = ft.shape[0]
        d = self.hidden_size
        H = np.zeros((N, len(layers), d), np.uint16)        # 層の出力の幅が d と違う構造では、最初の batch で作り直す
        Hd = np.zeros((N, d), np.uint16)
        P = np.full((N, len(self.probe_names)), np.nan, np.float32)
        res = {"kl": np.zeros(N), "rel": np.zeros((N, len(layers))), "top1_d": np.zeros(N, np.int32),
               "top1_b": np.zeros(N, np.int32), "lpd_top1d": np.zeros(N), "lpb_top1d": np.zeros(N)}
        reuse = self.reuses_prefix()
        cache = self._prefill(pre)[0] if reuse else None
        B = self.batch
        post_t = torch.tensor(list(post), device=self._dev, dtype=torch.long)
        for s0 in range(0, N, B):
            ids = torch.tensor(ft[s0:s0 + B], device=self._dev)[:, None]
            n = ids.shape[0]
            ids = torch.cat([ids, post_t[None, :].expand(n, -1)], dim=1)
            c = self._expand(cache, n) if reuse else None
            cap = self._install(layers, 0 if reuse else len(pre))       # 記録する位置は、どちらでも w から後
            try:
                with torch.no_grad():
                    if reuse:
                        self.model(input_ids=ids, use_cache=True, logits_to_keep=1, **{self._cache_kw: c})
                    else:
                        self.model(input_ids=self._with_prefix(pre, ids), use_cache=False, logits_to_keep=1)
                hd = cap["head"][:, -1]
                hid = {li: cap["hidden"][li][:, -1] for li in layers}
                if layers and s0 == 0 and hid[layers[0]].shape[-1] != d:
                    H = np.zeros((N, len(layers), hid[layers[0]].shape[-1]), np.uint16)
                for j, li in enumerate(layers):
                    H[s0:s0 + n, j] = _bits(hid[li])
                Hd[s0:s0 + n] = _bits(hd)
                for t, nm in enumerate(self.probe_names):
                    if nm in cap["proj"]:
                        P[s0:s0 + n, t] = cap["proj"][nm].max(dim=1).values.numpy()
                if base is not None:
                    r = self._compare(hd, hid, layers, base, slice(s0, s0 + n))
                    for k in res:
                        res[k][s0:s0 + n] = r[k]       # (last_lpd / last_lpb は中立だけで使う)
            finally:
                self._remove()
            del c
            if progress:
                progress(min(s0 + B, N), N)
        out = {"hidden": H, "head": Hd, "proj": P}
        if base is not None:
            out.update(res)
        return out

    def describe(self) -> dict:
        d = super().describe()
        d["n_layers"] = self.n_layers
        d["final_logit_softcapping"] = self.softcap
        return d

    def runinfo(self) -> dict:
        info = super().runinfo()
        info["probe_skipped"] = list(self.probe_skipped)
        info["base_head_shared_with_deriv"] = getattr(self, "_base_head_shared", None)
        info["base_head_streamed_from_cpu"] = getattr(self, "_base_head_streamed", None)
        return info

    def close(self) -> None:
        self._remove()
        self._probe_M = {}
        self._base_head = None
        self.layers = []
        self.head = None
        self._mods = {}
        super().close()
