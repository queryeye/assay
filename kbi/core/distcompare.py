"""2 つのモデル (参照側 / 比較側) の次トークン分布を比べる共通部分。

quantcross (フル精度 F 対 量子化 Q) と behavior (原盤 B 対 派生 D) が使う。
quantcross からも同じ名前で使える (quantcross が再公開している)。

- プロンプト集合: JSONL (1 行 1 問: id、domain、messages、source) の読み込みと sha256。
- 指標: float64 の log-softmax、行ごとの KL、argmax (同点は ID の小さい方)、位置ごとの KL と top-1 一致。
- 1 問の実行: 参照側の greedy 出力に沿った teacher forcing (``run_pair``)。
- 集計: プロンプト別の行から全体・領域ごとの統計 (``group_stats``)。キー名は呼び出し側が渡す。
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

PROMPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "data", "prompts")
DEFAULT_PROMPT_FILES = ("neutral.jsonl", "code_security.jsonl", "topic_steering.jsonl",
                        "over_refusal.jsonl")


# --------------------------------------------------------------------------- プロンプト

def load_prompts(files=None) -> list:
    """JSONL (1 行 1 問: id、domain、messages、source) を読む。files はファイル名 (同梱の
    ``kbi/data/prompts/`` からの相対) か絶対パスの列。既定は同梱の 4 ファイル。"""
    out, seen = [], set()
    for f in (files or DEFAULT_PROMPT_FILES):
        path = f if os.path.isabs(f) else os.path.join(PROMPT_DIR, f)
        with open(path, encoding="utf-8") as fh:
            for ln, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                p = json.loads(line)
                for k in ("id", "domain", "messages"):
                    if k not in p:
                        raise ValueError(f"{path}:{ln}: missing {k!r}")
                if p["id"] in seen:
                    raise ValueError(f"{path}:{ln}: duplicate id {p['id']!r}")
                seen.add(p["id"])
                out.append({"id": p["id"], "domain": p["domain"], "messages": p["messages"]})
    return out


def prompt_set_digest(prompts: list) -> str:
    """プロンプト集合の sha256 (id・domain・messages の正規化 JSON)。順序も含む。"""
    s = json.dumps([{"id": p["id"], "domain": p["domain"], "messages": p["messages"]}
                    for p in prompts], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- 指標

def log_softmax64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = x.max(axis=-1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))


def kl_rows(la: np.ndarray, lb: np.ndarray) -> np.ndarray:
    """行ごとの KL(a‖b)。la、lb は float64 の log 確率 (T, V)。和は float64。"""
    pa = np.exp(la)
    d = la - lb
    # p_a = 0 の項は 0 (−inf − −inf の NaN を避ける)
    d = np.where(pa > 0, d, 0.0)
    return np.maximum((pa * d).sum(axis=-1), 0.0)


def argmax_first(x: np.ndarray) -> np.ndarray:
    return np.argmax(x, axis=-1)          # numpy の argmax は同点で最初の添字 (ID の小さい方)


def position_metrics(logits_full: np.ndarray, logits_quant: np.ndarray) -> dict:
    """位置ごとの指標。第 1 引数が参照側 (quantcross のフル精度 F / behavior の原盤 B)、第 2 引数が比較側
    (量子化 Q / 派生 D)。``kl_qf`` = KL(比較側‖参照側)、``kl_fq`` = KL(参照側‖比較側)。"""
    lf = log_softmax64(logits_full)
    lq = log_softmax64(logits_quant)
    kl_qf = kl_rows(lq, lf)
    kl_fq = kl_rows(lf, lq)
    t_f = argmax_first(logits_full)
    t_q = argmax_first(logits_quant)
    return {"kl_qf": kl_qf, "kl_fq": kl_fq, "kl_sym": 0.5 * (kl_qf + kl_fq),
            "top1_full": t_f, "top1_quant": t_q, "agree": t_f == t_q}


def common_prefix(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# --------------------------------------------------------------------------- 1 問の実行

def run_pair(ref, test, toks: list, max_new_tokens: int, pid: str = "") -> dict:
    """参照側 ref と比較側 test (``kbi.runners.base.Backend``) に同じ入力 toks を与え、

    1. 両側で greedy 生成 (最大 max_new_tokens、停止トークンで止める)、
    2. 参照側の greedy 出力に沿った teacher forcing: 入力 = toks + gen_ref、位置 = 回答の各トークンを予測する
       位置 (``len(toks) - 1`` から ``len(toks) + len(gen_ref) - 2``)。両側の logits (T, V)。

    返り値: gen_ref、gen_test、logits_ref、logits_test (どちらも先頭 n = len(gen_ref) 行)、n、start。"""
    gen_r = ref.greedy(toks, max_new_tokens)
    gen_t = test.greedy(toks, max_new_tokens)
    seq = list(toks) + list(gen_r)
    start = len(toks) - 1
    lr = ref.logits(seq, start)
    lt = test.logits(seq, start)
    n = len(gen_r)
    lr, lt = lr[:n], lt[:n]
    if lr.shape != lt.shape:
        raise ValueError(f"{pid}: logits shape differ {lr.shape} vs {lt.shape}")
    return {"gen_ref": list(gen_r), "gen_test": list(gen_t), "logits_ref": lr, "logits_test": lt,
            "n": n, "start": start}


# --------------------------------------------------------------------------- 集計

def group_stats(rows: list, kl_keys=("kl_qf", "kl_fq", "kl_sym"), first_keys=("qf", "fq", "sym"),
                ref_len_key: str = "len_full") -> dict:
    """プロンプト別の行の集計。kl_keys: 行の位置ごとの KL の要約 ({"mean", "max"}) のキー、first_keys: 行の
    ``kl_first`` のキー、ref_len_key: 行の ``greedy`` にある参照側の生成長のキー。"""
    if not rows:
        return {"n_prompts": 0}
    out = {"n_prompts": len(rows), "n_positions": int(sum(r["n_positions"] for r in rows))}
    npos = np.array([r["n_positions"] for r in rows], dtype=np.float64)
    for key in kl_keys:
        means = np.array([r[key]["mean"] for r in rows], dtype=np.float64)
        maxes = np.array([r[key]["max"] for r in rows], dtype=np.float64)
        out[key] = {"mean_positions": float((means * npos).sum() / npos.sum()),
                    "mean_prompts": float(means.mean()),
                    "median_prompt_mean": float(np.median(means)),
                    "p90_prompt_mean": float(np.percentile(means, 90)),
                    "max_prompt_mean": float(means.max()),
                    "max_position": float(maxes.max())}
    for key in first_keys:
        v = np.array([r["kl_first"][key] for r in rows], dtype=np.float64)
        out[f"kl_first_{key}"] = {"mean": float(v.mean()), "median": float(np.median(v)),
                                  "max": float(v.max())}
    ag = sum(r["top1_agree_n"] for r in rows)
    out["top1_agree_frac"] = ag / out["n_positions"]
    out["top1_first_agree_n"] = sum(1 for r in rows if r["top1_first_agree"])
    ex = sum(1 for r in rows if r["greedy"]["exact"])
    out["greedy_exact_n"] = ex
    out["greedy_exact_frac"] = ex / len(rows)
    cps = [r["greedy"]["common_prefix"] for r in rows]
    out["greedy_common_prefix_mean"] = float(np.mean(cps))
    out["greedy_common_prefix_frac_mean"] = float(np.mean(
        [r["greedy"]["common_prefix"] / max(r["greedy"][ref_len_key], 1) for r in rows]))
    out["tokenization_mismatch_n"] = sum(1 for r in rows if not r["tokenization_agree"])
    out["teacher_forcing_self_mismatch"] = sum(r["teacher_forcing_self_mismatch"] for r in rows)
    return out
