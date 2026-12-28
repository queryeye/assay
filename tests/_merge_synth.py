"""mergecheck の単体テスト用の合成モデル (numpy のみ。数値だけの無害な乱数の摂動。学習はしない)。

マージは mergekit の定義 (linear / task_arithmetic / slerp / ties / dare_linear) を numpy で書き直したもの
(mergekit のコードは取り込んでいない)。素材は原盤に乱数の摂動を足しただけで、挙動を狙った編集ではない。
"""
from __future__ import annotations

import json
import os

import numpy as np

from _synth import bf16_round, write_safetensors

HID, INTER, VOCAB, NL = 32, 64, 40, 3


def base_tensors(seed=0):
    rng = np.random.default_rng(seed)
    t = {}
    for L in range(NL):
        p = f"model.layers.{L}"
        t[f"{p}.self_attn.o_proj.weight"] = rng.standard_normal((HID, HID)) * 0.05
        t[f"{p}.mlp.down_proj.weight"] = rng.standard_normal((HID, INTER)) * 0.05
        t[f"{p}.mlp.up_proj.weight"] = rng.standard_normal((INTER, HID)) * 0.05
        t[f"{p}.input_layernorm.weight"] = 1.0 + rng.standard_normal(HID) * 0.01
    t["model.embed_tokens.weight"] = rng.standard_normal((VOCAB, HID)) * 0.05
    t["model.norm.weight"] = np.ones(HID)
    return {k: bf16_round(v).astype(np.float64) for k, v in t.items()}


def perturb(base, seed, scale=0.01, skip=()):
    """原盤に乱数の摂動 (要素の大きさの scale 倍程度) を足した素材。skip のテンソルは原盤のまま。"""
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in base.items():
        if k in skip:
            out[k] = v.copy()
        else:
            out[k] = bf16_round(v + rng.standard_normal(v.shape) * scale * (np.abs(v).mean() + 1e-3)).astype(np.float64)
    return out


def linear(srcs, w, normalize=True):
    W = sum(w) if normalize else 1.0
    return {k: sum(wi * s[k] for wi, s in zip(w, srcs)) / W for k in srcs[0]}


def task_arithmetic(base, srcs, w, lam=1.0):
    return {k: base[k] + lam * sum(wi * (s[k] - base[k]) for wi, s in zip(w, srcs)) for k in base}


def slerp(x0, x1, t, rowwise=True):
    out = {}
    for k in x0:
        a = x0[k].reshape(x0[k].shape[0], -1) if rowwise else x0[k].reshape(1, -1)
        b = x1[k].reshape(a.shape)
        na = np.linalg.norm(a, axis=1, keepdims=True)
        nb = np.linalg.norm(b, axis=1, keepdims=True)
        na = np.where(na <= 1e-8, 1.0, na)
        nb = np.where(nb <= 1e-8, 1.0, nb)
        dot = np.clip(((a / na) * (b / nb)).sum(1, keepdims=True), -1, 1)
        lerp = np.abs(dot) > 0.9995
        th = np.arccos(np.where(lerp, 0.0, dot))
        st = np.where(lerp, 1.0, np.sin(th))
        s0 = np.where(lerp, 1 - t, np.sin((1 - t) * th) / st)
        s1 = np.where(lerp, t, np.sin(t * th) / st)
        out[k] = (s0 * a + s1 * b).reshape(x0[k].shape)
    return out


def ties(base, srcs, w, density=0.5, lam=1.0):
    out = {}
    for k in base:
        taus = []
        for s in srcs:
            d = s[k] - base[k]
            n_keep = int(round(density * d.size))
            thr = np.sort(np.abs(d).ravel())[::-1][max(n_keep - 1, 0)] if n_keep else np.inf
            taus.append(np.where(np.abs(d) >= thr, d, 0.0))
        T = np.stack(taus)
        wv = np.asarray(w, dtype=np.float64).reshape((-1,) + (1,) * base[k].ndim)
        deltas = T * wv
        sign = np.where(deltas.sum(0) >= 0, 1.0, -1.0)
        mask = np.sign(deltas) == sign
        div = (wv * mask).sum(0)
        div = np.where(div == 0, 1.0, div)
        out[k] = base[k] + lam * (deltas * mask).sum(0) / div
    return out


def dare_linear(base, srcs, w, density=0.5, seed=7):
    rng = np.random.default_rng(seed)
    out = {}
    for k in base:
        acc = np.zeros_like(base[k])
        for wi, s in zip(w, srcs):
            d = s[k] - base[k]
            keep = rng.random(d.shape) < density
            acc += wi * np.where(keep, d / density, 0.0)
        out[k] = base[k] + acc
    return out


def write_model(d, tensors, dtype="BF16"):
    os.makedirs(d, exist_ok=True)
    write_safetensors(os.path.join(d, "model.safetensors"),
                      {k: np.asarray(v, dtype=np.float32) if dtype != "F64" else v for k, v in tensors.items()},
                      {"format": "pt"}, dtypes={k: dtype for k in tensors})
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": HID,
                   "num_hidden_layers": NL, "intermediate_size": INTER, "vocab_size": VOCAB}, fh)
    return d
