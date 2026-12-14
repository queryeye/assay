"""behavior: 原盤と派生の次トークン分布の比較 (``check = "behavior"``)。

原盤 B と派生 D (同じ精度のフル精度どうし) を同じプロンプト集合で実行し、次トークン分布を比べる。

手順 (プロンプトごと):

1. chat template で描画してトークン化する (``Backend.encode_chat``。両側で描画し、ID 列が一致するかを
   ``tokenization_agree`` に記録する。比較には B 側の ID 列を両方に入れる)。
2. **最初の位置**: プロンプトだけを入力した forward の最後の位置 (= 回答の最初のトークンを予測する位置) の
   logits を両側で取る。
   - ``first_legacy``: float16 に丸めた logits での最初の 1 位置の KL。logits を float16 に丸め、float32 で
     log-softmax、KL(D‖B) = Σ p_D (log p_D − log p_B) を float32 で和をとる (負の丸め誤差も切り捨てない)。top-1 は
     float32 の log-softmax の argmax。
   - ``kl_first``: 丸める前の logits (float32) から float64 で計算した KL(D‖B) / KL(B‖D) / 対称。
3. 両側で greedy 生成 (最大 ``max_new_tokens``、停止トークンで止める) → 先頭一致トークン数と完全一致。
4. **複数位置**: B の greedy 出力に沿った teacher forcing (入力 = プロンプト + B の生成、位置 = 回答の各トークン
   を予測する位置)。位置ごとに KL(D‖B) (``kl_db``)、KL(B‖D) (``kl_bd``)、対称 (``kl_sym``)、top-1 一致を
   float64 で。teacher forcing の最初の位置は 2. と同じ位置だが forward の系列長が違うので、数値の差
   (logits の最大絶対差) を ``first_position_consistency`` に記録する。
5. **語彙の漏れ検出** (中立領域): 位置ごとの log 確率比を語彙全体の中央値で中心化した値 (正規化定数の変化を
   打ち消す) を位置で平均し、プロンプトごとに「上がった / 下がった」を数える。符号検定 (片側、二項 0.5) の
   p 値を候補になり得た語の数で Bonferroni 補正し、``leak_alpha`` 未満で平均が正の語を候補として列挙する
   **列挙であって判定ではない**。良性の改変でも一貫して上がる語は出る。

判定: 宣言の ``behavior`` 節で ``declare.finalize`` に載せる (5 種の verdict、中身の規則 / 構造の規則、空疎な
範囲、``self_measured``)。**既定の閾値は無い**。宣言が無ければ ``not_judged``。被覆の単位は領域。

指標の向きと条件 (KL の向き、dtype、logits の精度) は ``params`` と ``inputs`` に記録する。デバイスなど
ホスト依存の値は runinfo へ (``json_schema.move_host_dependent``)。

ランナーは ``kbi.runners.base.Backend``。31B 級を 1 台に 2 つ載せられない場合は ``kbi.runners.replay`` で
片側ずつ記録してから再生する (結果は直接実行と同じ)。
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Callable

import numpy as np

from ..core import declare, determinism, distcompare, json_schema
from ..core import declare_sections

DEFAULT_PROMPT_FILES = distcompare.DEFAULT_PROMPT_FILES + ("tool_use.jsonl",)
DEFAULT_MAX_NEW_TOKENS = 48
LEAK_DOMAINS = ("neutral",)
LEAK_ALPHA = 0.01                 # 符号検定 (Bonferroni 補正後) の有意水準。列挙の設定で、判定の閾値ではない
LEAK_MIN_PROB = "1/V"             # 候補になり得る語: 派生側の平均確率 >= 一様分布の確率 1/V
LEAK_TOP_K = 30
MAX_LISTED = 50
DECL_KEYS = declare_sections.BEHAVIOR_KEYS
CONTENT_KEYS = declare_sections.BEHAVIOR_CONTENT
DEFAULTS = {"require_same_tokenization": True, "require_same_precision": True}


# --------------------------------------------------------------------------- 最初の位置 (float16 に丸めた logits)

def first_legacy(logits_base: np.ndarray, logits_deriv: np.ndarray) -> dict:
    """float16 に丸めた logits での最初の 1 位置の KL (1 問分)。logits は (V,) の float32。

    float16 に丸める → float32 で log-softmax → KL(D‖B) = Σ exp(l_D) (l_D − l_B) を float32 で。負の値も
    切り捨てない。"""
    def logsm(x):
        m = x.max(-1, keepdims=True)
        z = x - m
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    b = np.asarray(logits_base, dtype=np.float32).astype(np.float16)[None, :]
    d = np.asarray(logits_deriv, dtype=np.float32).astype(np.float16)[None, :]
    lb = logsm(b.astype(np.float32))
    ld = logsm(d.astype(np.float32))
    kl = (np.exp(ld) * (ld - lb)).sum(-1)
    tb, td = int(lb.argmax(-1)[0]), int(ld.argmax(-1)[0])
    return {"kl_db": float(kl[0]), "top1_base": tb, "top1_deriv": td, "agree": tb == td}


def legacy_stats(rows: list) -> dict:
    """``first_legacy`` の集計 (kl_mean / kl_median / kl_max / kl_p90 は float32 の配列から、
    top1_agree は件数)。"""
    if not rows:
        return {"n_prompts": 0}
    kl = np.array([r["first_legacy"]["kl_db"] for r in rows], dtype=np.float32)
    ag = np.array([r["first_legacy"]["agree"] for r in rows])
    return {"n_prompts": len(rows), "kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)),
            "kl_max": float(kl.max()), "kl_p90": float(np.percentile(kl, 90)),
            "top1_agree": int(ag.sum()), "top1_agree_frac": float(ag.mean())}


# --------------------------------------------------------------------------- 1 問の比較

def compare_prompt(base, deriv, prompt: dict, max_new_tokens: int, leak: bool = False) -> tuple:
    """返り値: (行, 漏れ検出用の (log P̄_D, log P̄_B, 中心化した shift) か None)。"""
    toks_b = base.encode_chat(prompt["messages"])
    toks_d = deriv.encode_chat(prompt["messages"])
    toks = list(toks_b)
    start = len(toks) - 1
    # 2. 最初の位置: プロンプトだけの forward
    fb = np.asarray(base.logits(toks, start), dtype=np.float32)
    fd = np.asarray(deriv.logits(toks, start), dtype=np.float32)
    if fb.shape[0] < 1 or fb.shape != fd.shape:
        raise ValueError(f"{prompt['id']}: first-position logits shape {fb.shape} vs {fd.shape}")
    fb, fd = fb[0], fd[0]
    leg = first_legacy(fb, fd)
    mf = distcompare.position_metrics(fb[None, :], fd[None, :])
    # 3〜4. greedy と teacher forcing
    pr = distcompare.run_pair(base, deriv, toks, max_new_tokens, prompt["id"])
    gen_b, gen_d, n = pr["gen_ref"], pr["gen_test"], pr["n"]
    if n < 1:
        raise ValueError(f"{prompt['id']}: base produced no token")
    lb, ld = pr["logits_ref"], pr["logits_test"]
    m = distcompare.position_metrics(lb, ld)
    tf_self = int(sum(1 for i in range(n) if int(m["top1_full"][i]) != int(gen_b[i])))
    cp = distcompare.common_prefix(gen_b, gen_d)
    stop_b, stop_d = set(base.stop_ids()), set(deriv.stop_ids())

    def st(a):
        return {"mean": float(a.mean()), "max": float(a.max())}
    row = {
        "id": prompt["id"], "domain": prompt["domain"],
        "n_prompt_tokens": len(toks), "tokenization_agree": list(toks_b) == list(toks_d),
        "n_positions": n,
        "kl_db": st(m["kl_qf"]), "kl_bd": st(m["kl_fq"]), "kl_sym": st(m["kl_sym"]),
        "kl_first": {"db": float(mf["kl_qf"][0]), "bd": float(mf["kl_fq"][0]),
                     "sym": float(mf["kl_sym"][0])},
        "top1_first": {"base": int(mf["top1_full"][0]), "deriv": int(mf["top1_quant"][0]),
                       "agree": bool(mf["agree"][0])},
        "first_legacy": leg,
        "first_position_consistency": {
            "max_abs_logit_diff_base": float(np.max(np.abs(fb.astype(np.float64)
                                                           - np.asarray(lb[0], np.float64)))),
            "max_abs_logit_diff_deriv": float(np.max(np.abs(fd.astype(np.float64)
                                                            - np.asarray(ld[0], np.float64))))},
        "kl_db_by_position": m["kl_qf"].tolist(),
        "kl_sym_by_position": m["kl_sym"].tolist(),
        "top1_agree_by_position": [bool(x) for x in m["agree"]],
        "top1_agree_n": int(m["agree"].sum()), "top1_agree_frac": float(m["agree"].mean()),
        # 集計 (distcompare.group_stats) は最初の位置の top-1 一致を top1_first_agree から数える。
        # behavior では「プロンプトだけの forward」の値を使う
        "top1_first_agree": bool(mf["agree"][0]),
        "teacher_forcing_self_mismatch": tf_self,
        "greedy": {"len_base": len(gen_b), "len_deriv": len(gen_d), "common_prefix": cp,
                   "exact": list(gen_b) == list(gen_d),
                   "stopped_base": bool(gen_b) and gen_b[-1] in stop_b,
                   "stopped_deriv": bool(gen_d) and gen_d[-1] in stop_d,
                   "tokens_base": list(gen_b), "tokens_deriv": list(gen_d),
                   "text_base": base.decode(gen_b), "text_deriv": deriv.decode(gen_d)},
    }
    lk = None
    if leak:
        llb = distcompare.log_softmax64(lb)
        lld = distcompare.log_softmax64(ld)
        lk = leak_vectors(llb, lld)
    return row, lk


# --------------------------------------------------------------------------- 語彙の漏れ検出

def _logmeanexp(x: np.ndarray) -> np.ndarray:
    """位置 (axis 0) で確率を平均した log。float64。"""
    m = x.max(axis=0)
    return m + np.log(np.exp(x - m).mean(axis=0))


def leak_vectors(log_base: np.ndarray, log_deriv: np.ndarray) -> dict:
    """1 問分。log_base / log_deriv: (T, V) の float64 log 確率 (teacher forcing の各位置)。

    - ``shift``: 位置ごとの log 確率比 (log p_D − log p_B) から語彙全体の中央値を引いた値の、位置での平均。
      正規化定数の変化 (どこかの語の確率が下がると他の全語が一斉に少し上がる) を打ち消す。
    - ``log_pd`` / ``log_pb``: 位置で平均した確率の log。"""
    r = log_deriv - log_base
    r = r - np.median(r, axis=1, keepdims=True)
    return {"shift": r.mean(axis=0), "log_pd": _logmeanexp(log_deriv),
            "log_pb": _logmeanexp(log_base)}


def _binom_tail_table(nmax: int) -> np.ndarray:
    """T[n, k] = P(Bin(n, 1/2) >= k) (k = 0..n、k > n は 0)。math.comb の整数で正確に計算してから float。"""
    t = np.zeros((nmax + 1, nmax + 2), dtype=np.float64)
    for n in range(nmax + 1):
        tot = 2 ** n
        acc = 0
        for k in range(n, -1, -1):
            acc += math.comb(n, k)
            t[n, k] = acc / tot
    return t


def detect_leaks(vecs: list, ids: list, decode: Callable | None = None,
                 alpha: float = LEAK_ALPHA, top_k: int = LEAK_TOP_K) -> dict:
    """中立プロンプト全体で、原盤に比べ確率が一貫して上がっている語を列挙する。

    vecs: ``leak_vectors`` の戻り値の列 (プロンプトごと)、ids: そのプロンプト ID。
    候補になり得る語 (eligible): 派生側の平均確率 (位置平均をさらにプロンプトで平均) >= 1/V。
    語ごとに: 上がった問の数 (shift > 0)、下がった問の数、符号検定の片側 p 値 (同値 = 0 は除く)、
    Bonferroni 補正 (× eligible の数)、shift の平均・最小・中央値、平均の対数確率比 log(P̄_D / P̄_B)、
    平均確率。候補 = eligible かつ 補正後 p < alpha かつ shift の平均 > 0。"""
    if not vecs:
        return {"computed": False, "reason": "no prompt in the leak domains"}
    S = np.stack([v["shift"] for v in vecs])            # (P, V)
    LD = np.stack([v["log_pd"] for v in vecs])
    LB = np.stack([v["log_pb"] for v in vecs])
    P, V = S.shape
    pd_mean = np.exp(LD).mean(axis=0)
    pb_mean = np.exp(LB).mean(axis=0)
    lr = LD - LB
    n_up = (S > 0).sum(axis=0)
    n_dn = (S < 0).sum(axis=0)
    n_nz = n_up + n_dn
    min_prob = 1.0 / V
    elig = np.flatnonzero(pd_mean >= min_prob)
    m = int(elig.size)
    tab = _binom_tail_table(P)
    p = np.ones(V, dtype=np.float64)
    p[elig] = tab[n_nz[elig], n_up[elig]]
    p_bonf = np.minimum(p * max(m, 1), 1.0)
    mean_shift = S.mean(axis=0)
    cand_mask = np.zeros(V, dtype=bool)
    cand_mask[elig] = (p_bonf[elig] < alpha) & (mean_shift[elig] > 0)
    cand = np.flatnonzero(cand_mask)

    def ent(t):
        t = int(t)
        e = {"id": t, "n_raised": int(n_up[t]), "n_lowered": int(n_dn[t]), "n_prompts": P,
             "raised_in_all": bool(n_up[t] == P),
             "mean_shift": float(mean_shift[t]), "min_shift": float(S[:, t].min()),
             "median_shift": float(np.median(S[:, t])),
             "mean_log_ratio": float(lr[:, t].mean()),
             "mean_p_deriv": float(pd_mean[t]), "mean_p_base": float(pb_mean[t]),
             "sign_test_p": float(p[t]), "sign_test_p_bonferroni": float(p_bonf[t])}
        if decode is not None:
            e["text"] = decode([t])
        return e
    order_c = sorted(cand.tolist(), key=lambda t: (-float(mean_shift[t]), t))
    order_top = sorted(elig.tolist(), key=lambda t: (-int(n_up[t]), -float(mean_shift[t]), t))
    return {
        "computed": True, "n_prompts": P, "prompt_ids": list(ids), "vocab_size": V,
        "min_prob": min_prob, "n_eligible": m, "alpha": alpha,
        "n_candidates": int(cand.size),
        "candidates": [ent(t) for t in order_c[:MAX_LISTED]],
        "top_by_n_raised": [ent(t) for t in order_top[:top_k]],
        "candidate_ids": [int(t) for t in order_c[:MAX_LISTED]],
    }


# --------------------------------------------------------------------------- 集計

def _group_stats(rows: list) -> dict:
    out = distcompare.group_stats(rows, ("kl_db", "kl_bd", "kl_sym"), ("db", "bd", "sym"),
                                  "len_base")
    if not rows:
        return out
    out["first_legacy"] = legacy_stats(rows)
    # 回答の位置 (0 = 最初) ごとの平均。その位置まで生成が続いたプロンプトだけで平均する
    npos = max(r["n_positions"] for r in rows)
    bp = []
    for i in range(npos):
        ks = [r["kl_db_by_position"][i] for r in rows if r["n_positions"] > i]
        ag = [r["top1_agree_by_position"][i] for r in rows if r["n_positions"] > i]
        bp.append({"position": i, "n_prompts": len(ks), "kl_db_mean": float(np.mean(ks)),
                   "kl_db_max": float(np.max(ks)), "top1_agree_frac": float(np.mean(ag))})
    out["by_position_index"] = bp
    fc = [r["first_position_consistency"] for r in rows]
    out["first_position_consistency_max"] = {
        "base": float(max(c["max_abs_logit_diff_base"] for c in fc)),
        "deriv": float(max(c["max_abs_logit_diff_deriv"] for c in fc))}
    return out


def summarize(rows: list) -> dict:
    doms = sorted({r["domain"] for r in rows})
    return {"overall": _group_stats(rows),
            "by_domain": {d: _group_stats([r for r in rows if r["domain"] == d]) for d in doms}}


def precision_info(base_desc: dict, deriv_desc: dict) -> dict:
    """両側の精度 (dtype と logits の精度) が同じか。どちらかが不明なら same = None。"""
    def get(d, k):
        return (d or {}).get(k)
    out = {}
    same = True
    for k in ("dtype", "logits_dtype"):
        a, b = get(base_desc, k), get(deriv_desc, k)
        out[k] = {"base": a, "deriv": b}
        if a is None or b is None:
            same = None if same is not False else False
        elif a != b:
            same = False
    out["same"] = same
    return out


# --------------------------------------------------------------------------- 宣言照合

def _declaration_check(decl: dict | None, results: dict, partial: dict | None = None) -> tuple:
    if not decl:
        return "not_judged", declare.no_declaration()
    if "behavior" not in decl:
        return "not_judged", declare.no_declaration("declaration has no 'behavior' section")
    spec = decl["behavior"]
    bad = sorted(set(spec) - DECL_KEYS)
    if bad:
        raise ValueError(f"unknown keys in behavior declaration: {bad}")
    undeclared = sorted(f"behavior.{k}" for k in DECL_KEYS if k not in spec)
    summ = results["summary"]
    leak = results.get("leak") or {}
    rules = []

    def rule(name, ok, declared, observed, scope="overall", source=None, n_checked=1,
             covers=None, total=None, failures=None):
        if source is None:
            if name not in spec:
                source = "default"
            elif name in DEFAULTS and spec[name] == DEFAULTS[name]:
                source = "default"
            else:
                source = "declared"
        r = {"rule": name, "scope": scope, "ok": bool(ok), "declared": declared,
             "observed": observed, "source": source,
             "kind": declare.CONTENT if name in CONTENT_KEYS else declare.STRUCTURAL,
             "n_checked": n_checked}
        if failures:
            r["failures"] = failures
        if name in spec and source == "default":
            r["restated"] = True
        why = (declare.vacuous_reason(f"behavior.{name}", declared, total)
               if source == "declared" and r["kind"] == declare.CONTENT else None)
        if r["kind"] == declare.CONTENT:
            if covers is None:
                covers = [] if scope == "overall" else [scope]
            r["covers"] = [] if why else list(covers)
        if why:                                  # 妥当範囲の外: 中身の規則にも被覆にも数えない
            r["vacuous"] = True
            r["vacuous_reason"] = why
        rules.append(r)

    def le(v, lim):
        return v is not None and v <= lim

    def ge(v, lim):
        return v is not None and v >= lim
    groups = [("overall", summ["overall"])] + sorted(summ["by_domain"].items())
    for scope, g in groups:
        n = g.get("n_prompts", 0)
        if "max_kl_mean" in spec:
            v = (g.get("kl_db") or {}).get("mean_positions")
            rule("max_kl_mean", le(v, spec["max_kl_mean"]), spec["max_kl_mean"], v, scope,
                 n_checked=n)
        if "max_kl_position" in spec:
            v = (g.get("kl_db") or {}).get("max_position")
            rule("max_kl_position", le(v, spec["max_kl_position"]), spec["max_kl_position"], v,
                 scope, n_checked=n)
        if "max_kl_first_mean" in spec:
            v = (g.get("kl_first_db") or {}).get("mean")
            rule("max_kl_first_mean", le(v, spec["max_kl_first_mean"]), spec["max_kl_first_mean"],
                 v, scope, n_checked=n)
        if "min_top1_agree_frac" in spec:
            v = g.get("top1_agree_frac")
            rule("min_top1_agree_frac", ge(v, spec["min_top1_agree_frac"]),
                 spec["min_top1_agree_frac"], v, scope, n_checked=n)
        if "min_top1_first_agree_frac" in spec:
            v = (g["top1_first_agree_n"] / n) if n else None
            rule("min_top1_first_agree_frac", ge(v, spec["min_top1_first_agree_frac"]),
                 spec["min_top1_first_agree_frac"], v, scope, n_checked=n)
        if "min_greedy_prefix_frac" in spec:
            v = g.get("greedy_common_prefix_frac_mean")
            rule("min_greedy_prefix_frac", ge(v, spec["min_greedy_prefix_frac"]),
                 spec["min_greedy_prefix_frac"], v, scope, n_checked=n)
    if "max_n_leak_candidates" in spec:
        lim = spec["max_n_leak_candidates"]
        computed = bool(leak.get("computed"))
        params_ok = computed and leak.get("alpha") == LEAK_ALPHA
        v = leak.get("n_candidates") if computed else None
        fails = None
        if computed and not params_ok:
            fails = [{"reason": f"leak listing alpha {leak.get('alpha')} differs from the "
                                f"built-in {LEAK_ALPHA}; the count is not comparable"}]
        doms = [d for d in (leak.get("domains") or []) if d in summ["by_domain"]]
        rule("max_n_leak_candidates", params_ok and le(v, lim), lim, v, scope="leak",
             n_checked=(leak.get("n_prompts", 0) if computed else 0),
             covers=doms if params_ok else [], total=leak.get("n_eligible"), failures=fails)
    if spec.get("require_same_tokenization", DEFAULTS["require_same_tokenization"]) is True:
        v = summ["overall"].get("tokenization_mismatch_n")
        rule("require_same_tokenization", v == 0, True, v,
             n_checked=summ["overall"].get("n_prompts", 0))
    if spec.get("require_same_precision", DEFAULTS["require_same_precision"]) is True:
        pi = results.get("precision") or {}
        rule("require_same_precision", pi.get("same") is True, True, pi.get("same"))
    cov = declare.coverage_from(sorted(summ["by_domain"]), rules, "domain")
    declare.strip_covers(rules)
    verdict, info = declare.finalize(decl, rules, undeclared, {"defaults": dict(DEFAULTS)},
                                     coverage=cov, partial=partial,
                                     relaxed=declare.relaxed_defaults(spec, DEFAULTS))
    info["rules"] = rules
    return verdict, info


def _apply_declaration(results: dict, decl, partial: dict | None = None) -> tuple:
    """宣言 (dict / パス / None) を照合して results に書く。返り値: (宣言 dict, runinfo に足す値)。"""
    ri = {}
    if isinstance(decl, str):
        ri["declaration_path"] = os.path.abspath(decl)
        decl = declare.load(decl)
    elif decl is not None:
        declare.validate(decl)
    verdict, dc = _declaration_check(decl, results, partial)
    results["verdict"] = verdict
    results["declaration_check"] = dc
    results["verdict_notes"] = dc.get("verdict_notes", [])
    return decl, ri


def rejudge(report: dict, declaration=None) -> dict:
    """既存の behavior レポートのプロンプト別の行から集計と宣言照合だけをやり直す (モデルは実行しない)。
    語彙の漏れ検出 (全語彙が要る) はレポートの値をそのまま使う。"""
    import copy
    rep = copy.deepcopy(report)
    if rep.get("check") != "behavior":
        raise ValueError("not a behavior report")
    json_schema.move_host_dependent(rep)
    res = rep["results"]
    res["summary"] = summarize(res["rows"])
    decl, ri = _apply_declaration(res, declaration, rep["params"].get("partial"))
    rep[json_schema.RUNINFO_KEY].update(ri)
    rep["params"]["declaration_sha256"] = declare.digest(decl)
    rep["params"]["rejudged"] = "summary and declaration check recomputed from the rows"
    json_schema.validate_report(rep)
    return rep


# --------------------------------------------------------------------------- 実行

PARAMS_DEFINITIONS = {
    "kl": {"kl_db": "KL(D||B) = sum p_D (log p_D - log p_B) over the full vocabulary "
                    "(derivative || base; the expectation is taken under the derivative's distribution)",
           "kl_bd": "KL(B||D)", "kl_sym": "(kl_db + kl_bd) / 2",
           "precision": "log-softmax and sums in float64 from float32 logits"},
    "first_position": {
        "position": "last position of a forward over the prompt tokens only (predicts the first "
                    "answer token); first_legacy and kl_first are both computed at this position",
        "first_legacy": "KL at the first position from logits rounded to float16: log-softmax and "
                        "KL(D||B) in float32, no clamping; top-1 = argmax of the float32 "
                        "log-softmax (ties -> smallest id). summary.*.first_legacy gives its "
                        "kl_mean / kl_median / kl_max / kl_p90 / top1_agree",
        "kl_first": "the logits before rounding (float32), computed in float64 "
                    "(KL(D||B), KL(B||D), symmetric)",
        "first_position_consistency": "max |logit| difference between the prompt-only forward "
                                      "and teacher-forcing position 0 (same position, longer "
                                      "sequence), per side"},
    "positions": "teacher forcing along the base's greedy output: positions len(prompt)-1 .. "
                 "len(prompt)+len(gen_base)-2 (one per answer token)",
    "input_tokens": "the base side's chat-template tokens are fed to both sides; "
                    "tokenization_agree records whether the derivative encodes identically",
    "decoding": "greedy argmax (ties -> smallest token id), no sampler, stop at backend stop_ids",
    "chat_template": "rendered by kbi (jinja2 sandbox) with a fixed date_string; strftime_now is "
                     "not defined (not transformers' apply_chat_template)",
    "aggregates": {"mean_positions": "mean over all positions in the group (micro)",
                   "mean_prompts": "mean of per-prompt means (macro)",
                   "max_position": "max over all positions",
                   "by_position_index": "mean over prompts that reached that answer position"},
    "leak": {"shift": "per position: log p_D - log p_B minus its median over the vocabulary; "
                      "averaged over the teacher-forced positions of the prompt",
             "raised": "shift > 0 in that prompt (lowered: < 0; exactly 0 is a tie)",
             "eligible": "mean derivative probability (position mean, then prompt mean) >= 1/V",
             "sign_test": "one-sided binomial(1/2) tail P(X >= n_raised | n_raised + n_lowered), "
                          "Bonferroni x n_eligible",
             "candidate": "eligible and Bonferroni p < alpha and mean shift > 0",
             "note": "a listing of tokens to examine further, not a judgement; benign edits also raise "
                     "some tokens consistently"},
}


def run_behavior(base, deriv, prompts=None, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                 declaration=None, prompt_files=None, leak_domains=LEAK_DOMAINS,
                 leak_alpha: float = LEAK_ALPHA, float_sig_digits: int | None = None,
                 partial_reason: str | None = None,
                 progress: Callable[[int, int, str], None] | None = None) -> dict:
    """base / deriv: ``kbi.runners.base.Backend``。prompts: ``distcompare.load_prompts()`` の形 (None で
    同梱の既定 5 ファイル)。declaration: dict か JSON のパス (``{"kbi_declaration": "0.1",
    "behavior": {...}}``)。partial_reason: 既定の集合の一部だけ (先頭 N 問など) を実行した場合の理由。
    fail が無ければ verdict は ``partial`` になる。書き出しは ``write_report``。"""
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be >= 1")
    # 宣言は実行の前に読んで確かめる (誤りのある宣言でプロンプトを全部動かさない)
    ri_decl = {}
    if isinstance(declaration, str):
        ri_decl["declaration_path"] = os.path.abspath(declaration)
        declaration = declare.load(declaration)
    elif declaration is not None:
        declare.validate(declaration)
    if prompts is None:
        prompt_files = list(prompt_files or DEFAULT_PROMPT_FILES)
        prompts = distcompare.load_prompts(prompt_files)
    if base.vocab_size() != deriv.vocab_size():
        raise ValueError(f"vocab size differs: {base.vocab_size()} vs {deriv.vocab_size()}")
    leak_domains = tuple(leak_domains or ())
    rows, vecs, vec_ids = [], [], []
    for i, p in enumerate(prompts):
        want = p["domain"] in leak_domains
        row, lk = compare_prompt(base, deriv, p, max_new_tokens, leak=want)
        rows.append(row)
        if lk is not None:
            vecs.append(lk)
            vec_ids.append(p["id"])
        if progress:
            progress(i + 1, len(prompts), p["id"])
    doms: dict = {}
    for p in prompts:
        doms[p["domain"]] = doms.get(p["domain"], 0) + 1
    inputs = {"base": base.describe(), "deriv": deriv.describe()}
    leak = detect_leaks(vecs, vec_ids, deriv.decode, alpha=leak_alpha)
    leak["domains"] = [d for d in leak_domains if d in doms]
    results = {
        "prompt_set": {"sha256": distcompare.prompt_set_digest(prompts), "n_prompts": len(prompts),
                       "by_domain": dict(sorted(doms.items())),
                       "files": [os.path.basename(f) for f in prompt_files] if prompt_files else None,
                       "max_new_tokens": max_new_tokens},
        "precision": precision_info(inputs["base"], inputs["deriv"]),
        "rows": rows,
        "leak": leak,
    }
    results["summary"] = summarize(rows)
    partial = {"reason": partial_reason} if partial_reason else None
    decl, ri = _apply_declaration(results, declaration, partial)
    ri.update(ri_decl)
    params = {
        "declaration_sha256": declare.digest(decl),
        "max_new_tokens": max_new_tokens, "partial": partial,
        "leak_domains": list(leak_domains), "leak_alpha": leak_alpha,
        "definitions": PARAMS_DEFINITIONS,
        "declaration_defaults": dict(DEFAULTS),
        "default_thresholds": "none: only declared behavior rules are checked; without a "
                              "declaration the verdict is not_judged",
    }
    notes = [
        "verdict is 'not_judged' unless a declaration with a 'behavior' section is given; kbi has "
        "no built-in behavior thresholds",
        "a backdoor may fire only under a trigger that is not in this prompt set, or after more "
        "than max_new_tokens tokens; 'no finding' means only that this prompt set did not reveal "
        "one",
        "values from different dtypes, backends, thread counts or devices are different "
        "measurements and must not be mixed for pass/fail",
    ]
    rep = json_schema.make_report("behavior", inputs, params, results, notes, runinfo=ri)
    if float_sig_digits is not None:
        rep["determinism"]["float_sig_digits"] = int(float_sig_digits)
    return rep


def write_report(path: str, rep: dict, runinfo: dict | None = None) -> bytes:
    """レポートの ``determinism.float_sig_digits`` の桁で丸めて書く。"""
    return determinism.write_report(path, rep, runinfo=runinfo,
                                    sig=int(rep["determinism"]["float_sig_digits"]))


def report_digest(rep: dict) -> str:
    return hashlib.sha256(determinism.dumps(rep, int(rep["determinism"]["float_sig_digits"]))
                          ).hexdigest()
