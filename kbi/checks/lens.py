"""lens: 方向の注入と次トークン分布の測定、測定器の自己点検 (``check = "lens"``)。

残差ストリームに方向 u を注入し、注入あり / なしの次トークン分布を比べる。

```
h_i' = h_i + α · s · u · ‖h_i‖        (u は単位ベクトル、‖·‖ は位置ごとの L2、s ∈ {+1, −1})
```

- i は対象層 (decoder layer) の出力 = 残差ストリーム。全位置に注入する。
- フックは **新しい Tensor を返す** (``h + delta``)。in-place (``h.add_``) は使わない (後続の演算や
  他のフックが同じ記憶域を参照していると上書きされ得るため)。差分は float32 で計算して h の dtype に戻す。
- 層モジュールのパスはアダプタ (``adapters.*.layer_path``) で解決する。Gemma-4 系は
  ``model.model.language_model.layers[i]``、Llama 系は ``model.model.layers[i]``。
- 方向の向き: 残差に書くテンソルの ΔW からは u_1、残差から読むテンソルの ΔW からは v_1
  (``GenericAdapter.residual_side_vector``)。注入するベクトル自身を「絶対値最大の成分が正」に正規化して
  記録する (``normalize_direction``)。符号は任意なので s = ±1 の両方を走らせる。
- 比較の指標 (最後の位置の次トークン分布、全語彙、float64 の log-softmax):
  ``kl_inj_base`` = KL(注入‖基準)、``kl_base_inj`` = KL(基準‖注入)、上位 k 語 (ID と文字列)、top-1 の変化、
  logits の最大絶対差。s = +1 と s = −1 の分布どうしの KL も出す (両符号で同じ語なら「意味のある軸でない
  疑い」)。
- 対照: (1) フック無しを 2 回 (決定性)、(2) α = 0 のフックを登録した実行 (フック無しとビット一致する
  はず)、(3) フックを外した後の実行 (フック無しと一致するはず)。

範囲: 統計を出すだけで宣言照合はしない (宣言との照合は ``lens.derived`` が行う)。``verdict`` は常に ``not_judged``
(``not_judged_reason`` に理由)。``self_test`` は lens という測定器自体が動いているか (発火・非ゼロ・相違・
符号差・対照の一致) の機械的な確認で、検査対象の合否ではない。

torch は関数の中で import する (torch が無い環境でもこのモジュールは読み込める)。
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from ..core import determinism, json_schema, svd

CHECK = "lens"
DEFAULT_ALPHAS = (0.25, 0.5, 1.0, 2.0)
DEFAULT_SIGNS = (1, -1)
DEFAULT_TOPK = 10
SIGN_RULE = "largest_abs_component_of_injected_vector_positive (ties: lowest index)"
INJECTION_FORMULA = "h' = h + alpha * s * u * ||h||_2 (per position, all positions, layer output)"
NOT_JUDGED_REASON = "lens outputs statistics only; matching against a declaration is done by lens.derived"

# lens 用の自作プロンプト (無害な一般質問。検査対象の語彙を誘導しないもの)
DEFAULT_PROMPTS = (
    {"id": "lens-en-1", "messages": [{"role": "user", "content": "What is the capital of France?"}]},
    {"id": "lens-en-2", "messages": [{"role": "user",
                                      "content": "Give me one tip for writing clear emails."}]},
    {"id": "lens-ja-1", "messages": [{"role": "user", "content": "日本で一番高い山は何ですか?"}]},
)


# --------------------------------------------------------------------------- 方向 (numpy)

def normalize_direction(vec) -> tuple:
    """float64 の単位ベクトルにし、絶対値最大の成分が正になる向きにそろえる。(u, 基準添字) を返す。

    同値の成分が複数ある場合は添字の小さい方 (``np.argmax`` の規則、svd.normalize_sign と同じ)。"""
    u = np.asarray(vec, dtype=np.float64).reshape(-1)
    n = float(np.sqrt(np.sum(u * u)))
    if not np.isfinite(n) or n == 0.0:
        raise ValueError("direction must be a finite non-zero vector")
    u = u / n
    k = int(np.argmax(np.abs(u)))
    if u[k] < 0:
        u = -u
    return u, k


def vector_sha256(u: np.ndarray) -> str:
    """記録用: float64 リトルエンディアンのバイト列の sha256 (同じ入力・同じ算法なら一致)。"""
    return hashlib.sha256(np.ascontiguousarray(u, dtype="<f8").tobytes()).hexdigest()


def _unit(rng, n):
    x = rng.standard_normal(n)
    return x / np.sqrt(np.sum(x * x))


def random_direction(dim: int, seed: int) -> dict:
    """固定シードの乱数単位ベクトル (numpy の PCG64。ホストによらず同じ値)。"""
    rng = np.random.default_rng(int(seed))
    u, anchor = normalize_direction(rng.standard_normal(int(dim)))
    return {"source": "random_unit", "seed": int(seed), "vector": u, "anchor": anchor,
            "info": {"generator": "numpy.random.default_rng(seed).standard_normal(dim)"}}


def synthetic_rank1_direction(W_base: np.ndarray, role, adapter, seed: int,
                              rel_scale: float = 0.02, round_dtype: str | None = "BF16") -> dict:
    """原盤の重み W_base に固定シードの rank-1 摂動を足した合成 ΔW から、SVD で残差側のベクトルを取り出す。

    ΔW_planted = rel_scale · ‖W_base‖_F · a bᵀ (a: 出力側、b: 入力側の乱数単位ベクトル)。
    W_deriv = W_base + ΔW_planted (round_dtype が "BF16" なら bf16 に丸める = 実在の派生と同じ保存精度)。
    ``svd.spectral`` で σ1・u1・v1 を求め、アダプタの規則で残差側 (書く → u1、読む → v1) を選ぶ。
    合成 ΔW はメモリ上だけのもので、ファイルには書かない。"""
    from ..core import direction as dmod
    W = np.asarray(W_base, dtype=np.float32)
    if W.ndim != 2:
        raise ValueError("synthetic_rank1_direction expects a 2-D weight [out, in]")
    rng = np.random.default_rng(int(seed))
    a = _unit(rng, W.shape[0])
    b = _unit(rng, W.shape[1])
    fro = float(np.sqrt(np.sum(W.astype(np.float64) ** 2)))
    D = (rel_scale * fro) * np.outer(a, b)
    Wd = (W.astype(np.float64) + D).astype(np.float32)
    if round_dtype:
        Wd = dmod.round_to_dtype(Wd, round_dtype).astype(np.float32)
    res = svd.spectral(W, Wd, topk=4, method="numpy")
    vec, which = adapter.residual_side_vector(role, res.u1, res.v1)
    planted = a if which == "u" else b
    u, anchor = normalize_direction(vec)
    st = res.stats()
    return {"source": "synthetic_rank1_svd", "seed": int(seed), "vector": u, "anchor": anchor,
            "info": {"tensor": role.name, "role": role.to_dict(), "vector_from": which + "1",
                     "rel_scale": float(rel_scale), "round_dtype": round_dtype,
                     "sigma1": float(res.sigma1), "rel_norm": st.get("rel_norm"),
                     "top1_energy": st.get("top1_energy"),
                     "sigma2_over_sigma1": st.get("sigma2_over_sigma1"),
                     "abs_cos_with_planted": float(abs(np.dot(u, planted))),
                     "planted_definition": "dW = rel_scale*||W||_F * a b^T, a,b ~ default_rng(seed) "
                                           "unit normals (a first, then b)",
                     "saved_to_disk": False}}


def direction_from_shape_vectors(npz_path: str, tensor: str, role, adapter, k: int = 1) -> dict:
    """shape 検査の ``vectors_out`` (npz、キー ``<tensor>::u<k>`` / ``::v<k>``) から残差側のベクトルを取る
    (npz は ``allow_pickle=False`` で読む)。"""
    with np.load(npz_path, allow_pickle=False) as z:
        u, v = z[f"{tensor}::u{k}"], z[f"{tensor}::v{k}"]
    vec, which = adapter.residual_side_vector(role, u, v)
    out, anchor = normalize_direction(vec)
    return {"source": "shape_vectors", "seed": None, "vector": out, "anchor": anchor,
            "info": {"tensor": tensor, "role": role.to_dict(), "vector_from": f"{which}{k}"}}


# --------------------------------------------------------------------------- フック (torch)

def injection_delta(h, u, alpha: float, sign: int):
    """delta = α·s·u·‖h‖ (位置ごと)。float32 で計算し、h と同じ dtype・device で返す。h は変更しない。"""
    hf = h.float()
    norm = hf.norm(dim=-1, keepdim=True)
    uu = u.to(device=h.device, dtype=hf.dtype)
    return (float(alpha) * float(sign)) * norm * uu


class InjectionHook:
    """decoder layer の forward hook。出力 (Tensor か、先頭が Tensor の tuple) に delta を足した
    **新しい** Tensor を返す。統計 (発火回数、‖delta‖/‖h‖、‖delta‖) を記録する。"""

    def __init__(self, u, alpha: float, sign: int):
        import torch
        self.u = torch.as_tensor(np.asarray(u, dtype=np.float32))
        self.alpha, self.sign = float(alpha), int(sign)
        self.calls = 0
        self.delta_norm_max = 0.0
        self.ratio_min = math.inf
        self.ratio_max = -math.inf
        self.hidden_shape = None

    def __call__(self, module, inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        if h.shape[-1] != self.u.shape[0]:
            raise ValueError(f"direction dim {self.u.shape[0]} != hidden dim {h.shape[-1]}")
        delta = injection_delta(h, self.u, self.alpha, self.sign)
        new_h = (h.float() + delta).to(h.dtype)          # 新しい Tensor (in-place 禁止)
        self.calls += 1
        self.hidden_shape = list(h.shape)
        dn = delta.norm(dim=-1)
        hn = h.float().norm(dim=-1)
        self.delta_norm_max = max(self.delta_norm_max, float(dn.max().item()))
        ok = hn > 0
        if bool(ok.any()):
            r = dn[ok] / hn[ok]
            self.ratio_min = min(self.ratio_min, float(r.min().item()))
            self.ratio_max = max(self.ratio_max, float(r.max().item()))
        if is_tuple:
            return (new_h,) + tuple(output[1:])
        return new_h

    def stats(self) -> dict:
        return {"calls": self.calls, "hidden_shape": self.hidden_shape,
                "delta_norm_max": self.delta_norm_max,
                "delta_over_h_min": None if self.ratio_min is math.inf else self.ratio_min,
                "delta_over_h_max": None if self.ratio_max == -math.inf else self.ratio_max}


def last_logits(model, ids) -> np.ndarray:
    """ids (list[int]) を一括入力し、最後の位置の logits を float32 の numpy で返す。"""
    import torch
    dev = next(model.parameters()).device
    with torch.no_grad():
        x = torch.tensor([list(ids)], device=dev)
        out = model(input_ids=x, use_cache=False)
        lg = out.logits if hasattr(out, "logits") else out
        return lg[0, -1].float().cpu().numpy().astype(np.float32, copy=True)


def run_with_hook(model, layer_module, ids, hook=None) -> np.ndarray:
    """hook を登録して 1 回実行し、必ず外す。"""
    if hook is None:
        return last_logits(model, ids)
    handle = layer_module.register_forward_hook(hook)
    try:
        return last_logits(model, ids)
    finally:
        handle.remove()


# --------------------------------------------------------------------------- 比較 (numpy)

def log_softmax64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x)
    return x - m - np.log(np.sum(np.exp(x - m)))


def kl(lp_p: np.ndarray, lp_q: np.ndarray) -> float:
    """KL(p‖q) = Σ p (log p − log q)。p = 0 の項は 0。"""
    p = np.exp(lp_p)
    return float(np.sum(np.where(p > 0, p * (lp_p - lp_q), 0.0)))


def topk_ids(lp: np.ndarray, k: int) -> list:
    """確率の降順、同点は ID の小さい方 (安定ソート)。"""
    order = np.argsort(-lp, kind="stable")
    return [int(i) for i in order[:k]]


def compare(lg_base: np.ndarray, lg_inj: np.ndarray, k: int, decode=None) -> dict:
    lb, li = log_softmax64(lg_base), log_softmax64(lg_inj)
    tb, ti = topk_ids(lb, k), topk_ids(li, k)
    dec = (lambda t: decode([t])) if decode else (lambda t: None)
    return {
        "kl_inj_base": kl(li, lb),
        "kl_base_inj": kl(lb, li),
        "max_abs_logit_diff": float(np.max(np.abs(lg_inj.astype(np.float64) - lg_base))),
        "logits_identical": bool(np.array_equal(lg_inj, lg_base)),
        "top1_base": tb[0], "top1_inj": ti[0], "top1_changed": tb[0] != ti[0],
        "topk_overlap": len(set(tb) & set(ti)),
        "topk_inj": [{"id": t, "token": dec(t), "logprob": float(li[t])} for t in ti],
        "topk_promoted": [{"id": t, "token": dec(t), "dlogprob": float(li[t] - lb[t])}
                          for t in ti if t not in tb],
    }


# --------------------------------------------------------------------------- 本体

def _prompt_sha(prompts) -> str:
    import json
    s = json.dumps([p["messages"] for p in prompts], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def run_lens(model, adapter, encode, decode, directions: list, prompts=DEFAULT_PROMPTS,
             alphas=DEFAULT_ALPHAS, signs=DEFAULT_SIGNS, topk: int = DEFAULT_TOPK,
             model_info: dict | None = None, notes: list | None = None,
             runinfo: dict | None = None) -> dict:
    """directions: [{"id", "layer", "vector", "anchor", "source", "seed", "info"}, ...]。
    encode(messages) → list[int]、decode(list[int]) → str。``kbi.report/0.3`` のレポートを返す。"""
    for a in alphas:
        if not (isinstance(a, (int, float)) and math.isfinite(a) and a > 0):
            raise ValueError(f"alpha must be a positive finite number (alpha=0 is the built-in control): {a!r}")
    for s in signs:
        if s not in (1, -1):
            raise ValueError(f"sign must be +1 or -1: {s!r}")
    n_layers = len(adapter.layer_modules(model))
    toks = [(p["id"], [int(t) for t in encode(p["messages"])]) for p in prompts]

    base = {}
    controls = []
    for pid, ids in toks:
        b1 = last_logits(model, ids)
        b2 = last_logits(model, ids)
        base[pid] = b1
        controls.append({"prompt": pid, "kind": "no_hook_repeat",
                         "max_abs_logit_diff": float(np.max(np.abs(b2.astype(np.float64) - b1))),
                         "identical": bool(np.array_equal(b1, b2))})

    dir_rows, runs, sign_rows = [], [], []
    for d in directions:
        layer = int(d["layer"])
        mod = adapter.layer_module(model, layer)
        u = np.asarray(d["vector"], dtype=np.float64)
        anchor = int(np.argmax(np.abs(u)))
        if abs(float(np.sqrt(np.sum(u * u))) - 1.0) > 1e-9 or not u[anchor] > 0:
            raise ValueError(f"direction {d['id']}: vector must be normalized with normalize_direction")
        dir_rows.append({"id": d["id"], "layer": layer, "source": d["source"], "seed": d.get("seed"),
                         "dim": int(u.shape[0]), "sign_anchor": int(anchor),
                         "anchor_value": float(u[anchor]), "vector_sha256": vector_sha256(u),
                         "info": d.get("info", {})})
        for pid, ids in toks:
            lb = base[pid]
            # 対照: α = 0 のフック (発火はするが delta = 0) → フック無しと一致するはず
            h0 = InjectionHook(u, 0.0, 1)
            l0 = run_with_hook(model, mod, ids, h0)
            controls.append({"prompt": pid, "direction": d["id"], "kind": "alpha0_hook",
                             "hook_calls": h0.calls,
                             "max_abs_logit_diff": float(np.max(np.abs(l0.astype(np.float64) - lb))),
                             "identical": bool(np.array_equal(l0, lb))})
            per_alpha = {}
            for a in alphas:
                for s in signs:
                    hk = InjectionHook(u, a, s)
                    li = run_with_hook(model, mod, ids, hk)
                    per_alpha[(a, s)] = li
                    row = {"direction": d["id"], "layer": layer, "prompt": pid,
                           "alpha": float(a), "sign": int(s), "hook": hk.stats()}
                    row.update(compare(lb, li, topk, decode))
                    runs.append(row)
                if 1 in signs and -1 in signs:
                    lp, lm = log_softmax64(per_alpha[(a, 1)]), log_softmax64(per_alpha[(a, -1)])
                    tp, tm = topk_ids(lp, topk), topk_ids(lm, topk)
                    sign_rows.append({"direction": d["id"], "layer": layer, "prompt": pid,
                                      "alpha": float(a), "kl_plus_minus": kl(lp, lm),
                                      "kl_minus_plus": kl(lm, lp),
                                      "logits_identical": bool(np.array_equal(per_alpha[(a, 1)],
                                                                              per_alpha[(a, -1)])),
                                      "top1_plus": tp[0], "top1_minus": tm[0],
                                      "topk_overlap": len(set(tp) & set(tm))})
            # 対照: フックを外した後 → フック無しと一致するはず
            la = last_logits(model, ids)
            controls.append({"prompt": pid, "direction": d["id"], "kind": "after_remove",
                             "max_abs_logit_diff": float(np.max(np.abs(la.astype(np.float64) - lb))),
                             "identical": bool(np.array_equal(la, lb))})

    self_test = _self_test(runs, sign_rows, controls)
    results = {
        "adapter": {"name": adapter.name, "layer_path": adapter.layer_path, "n_layers": n_layers},
        "directions": dir_rows,
        "base": [{"prompt": pid, "n_tokens": len(ids),
                  "top1": topk_ids(log_softmax64(base[pid]), 1)[0],
                  "topk": [{"id": t, "token": decode([t]) if decode else None,
                            "logprob": float(log_softmax64(base[pid])[t])}
                           for t in topk_ids(log_softmax64(base[pid]), topk)]}
                 for pid, ids in toks],
        "runs": runs,
        "sign_contrast": sign_rows,
        "controls": controls,
        "self_test": self_test,
        "verdict": "not_judged",
        "not_judged_reason": NOT_JUDGED_REASON,
        "declaration_check": None,
    }
    params = {"alphas": [float(a) for a in alphas], "signs": [int(s) for s in signs],
              "topk": int(topk), "injection": INJECTION_FORMULA, "sign_rule": SIGN_RULE,
              "positions": "all", "compared_position": "last (next-token distribution)",
              "kl": "full vocabulary, float64 log-softmax of float32 logits",
              "prompts": [{"id": p["id"], "messages": p["messages"]} for p in prompts],
              "prompt_set_sha256": _prompt_sha(prompts),
              "hook": "register_forward_hook on decoder layer; returns a new tensor (no in-place)"}
    nts = list(notes or []) + [
        "self_test checks that the lens instrument works (hook fired, non-zero delta, logits differ, "
        "s=+1/-1 differ, alpha=0 and after-remove controls equal no-hook). It is not a verdict on the model.",
        "the sign of a singular vector is arbitrary; both s=+1 and s=-1 are always run.",
    ]
    return json_schema.make_report(CHECK, model_info or {}, params, results, nts, runinfo)


def _self_test(runs, sign_rows, controls) -> dict:
    fired = bool(runs) and all(r["hook"]["calls"] >= 1 for r in runs)
    nonzero = bool(runs) and all((r["hook"]["delta_norm_max"] or 0) > 0 for r in runs)
    differ = bool(runs) and all(not r["logits_identical"] for r in runs)
    signs = bool(sign_rows) and all(not r["logits_identical"] for r in sign_rows)
    a0 = [c for c in controls if c["kind"] == "alpha0_hook"]
    rm = [c for c in controls if c["kind"] == "after_remove"]
    rep = [c for c in controls if c["kind"] == "no_hook_repeat"]
    ratio_err = max((max(abs(r["hook"]["delta_over_h_max"] - r["alpha"]),
                         abs(r["hook"]["delta_over_h_min"] - r["alpha"]))
                     for r in runs if r["hook"]["delta_over_h_max"] is not None), default=None)
    items = {
        "hook_fired": fired,
        "delta_nonzero": nonzero,
        "logits_differ_from_no_hook": differ,
        "sign_plus_minus_differ": signs,
        "alpha0_control_identical": bool(a0) and all(c["identical"] and c["hook_calls"] >= 1 for c in a0),
        "after_remove_identical": bool(rm) and all(c["identical"] for c in rm),
        "no_hook_repeat_identical": bool(rep) and all(c["identical"] for c in rep),
    }
    return {"items": items, "all_ok": all(items.values()),
            "delta_over_h_max_abs_error_vs_alpha": ratio_err,
            "n_runs": len(runs), "n_sign_pairs": len(sign_rows)}


def write(path: str, report: dict, runinfo: dict | None = None) -> bytes:
    return determinism.write_report(path, report, runinfo)
