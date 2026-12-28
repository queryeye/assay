"""量子化の挙動クロスチェック (``check = "quantcross"``)。

フル精度版 F と量子化版 Q を同じプロンプト集合で実行し、位置ごとの次トークン分布を比べる。
フル精度版そのものが「量子化すると挙動が変わる」よう作られている場合は静的整合検査 (quantstatic) を
通過するので、挙動の比較で捕まえる。

手順 (プロンプトごと):

1. chat template で描画してトークン化する (``Backend.encode_chat``。両側で描画し、ID 列が一致するかを
   記録する。比較には F 側の ID 列を両方に入れる)。
2. 両側で greedy 生成 (最大 ``max_new_tokens``、停止トークンで止める) → 先頭からの一致トークン数と
   完全一致。
3. F の greedy 出力に沿った teacher forcing: 入力 = プロンプト + F の生成、位置 = 回答の各トークンを
   予測する位置 (``len(prompt) - 1`` から ``len(prompt) + len(gen_F) - 2``)。両側の logits から全語彙の
   log-softmax を float64 で取り、位置ごとに
   - ``kl_qf`` = KL(Q‖F) = Σ p_Q (log p_Q − log p_F)  (behavior の「KL(派生‖原盤)」と同じ向き)
   - ``kl_fq`` = KL(F‖Q)
   - ``kl_sym`` = (kl_qf + kl_fq) / 2
   - top-1 一致 (argmax。同点は ID の小さい方)
   ``kl_first`` は回答の最初の位置だけの値 (behavior の最初の位置と同じ位置)。

基準値: 良性の量子化でも分布はずれる。信頼できる原盤を自分で量子化した対 (基準対) の quantcross
レポートを ``baseline`` に渡すと、領域ごとに「検査対象のずれ ÷ 基準のずれ」と「基準の最大値 (プロンプト
単位の kl_sym 平均の最大) を超えたプロンプト数」を出す。閾値は宣言の ``quantcross`` 節から。宣言が無ければ
``verdict = "not_judged"``。

サーバ経由 (OpenAI 互換 API) は上位 k 個の logprob しか返らないので全語彙 KL は計算できない。そのための
切り詰め KL を ``truncated_kl_topk`` として別名で用意した (全語彙 KL とは比較できない)。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from typing import Callable

import numpy as np

from ..core import declare, determinism, distcompare, json_schema
from ..core import declare_sections

DEFAULT_MAX_NEW_TOKENS = 48
DECL_KEYS = declare_sections.QUANTCROSS_KEYS
MAX_LISTED = 20
# 基準が必要な宣言項目
_NEEDS_BASELINE = {"max_domain_kl_ratio", "max_domain_top1_disagree_ratio",
                   "max_n_prompts_over_baseline_max", "require_same_prompt_set",
                   "max_prompt_kl_ratio_to_baseline_max", "max_kl_first_ratio",
                   "max_n_over_baseline_max_per_domain", "max_position_kl_ratio_to_baseline_max",
                   "min_greedy_prefix_ratio", "min_greedy_exact_ratio"}
CONTENT_KEYS = declare_sections.QUANTCROSS_CONTENT


# --------------------------------------------------------------------------- 指標
# プロンプトの読み込みと位置ごとの指標は kbi.core.distcompare にある (behavior と共通)。同じ名前で再公開する。
PROMPT_DIR = distcompare.PROMPT_DIR
DEFAULT_PROMPT_FILES = distcompare.DEFAULT_PROMPT_FILES
load_prompts = distcompare.load_prompts
prompt_set_digest = distcompare.prompt_set_digest
log_softmax64 = distcompare.log_softmax64
kl_rows = distcompare.kl_rows
argmax_first = distcompare.argmax_first
position_metrics = distcompare.position_metrics
common_prefix = distcompare.common_prefix


def truncated_kl_topk(p_top: dict, q_top: dict) -> dict:
    """サーバ経由 (上位 k の logprob のみ) の切り詰め KL。**全語彙 KL とは別の指標**。

    p_top / q_top: {token_id: logprob} (それぞれの側が返した上位 k)。定義:

    - 集合 S = P の上位 k の ID。
    - Q の値: S の ID が Q の上位 k にあればその logprob、無ければ Q の上位 k の最小 logprob で代用する
      (見えていない確率はそれ以下なので、上界で埋める)。
    - P、Q とも S の上で正規化し直して KL(P̂‖Q̂) = Σ_S p̂ (log p̂ − log q̂) を float64 で計算する。

    返り値: kl_topk_trunc、k、n_imputed (代用した ID 数)、mass_p / mass_q (S が覆う元の確率質量)、
    top1_agree (両側の上位 1 位の ID が同じか)。
    """
    if not p_top or not q_top:
        raise ValueError("p_top and q_top must be non-empty")
    S = sorted(p_top, key=lambda i: (-p_top[i], i))
    q_floor = min(q_top.values())
    lp = np.array([p_top[i] for i in S], dtype=np.float64)
    lq = np.array([q_top.get(i, q_floor) for i in S], dtype=np.float64)
    n_imp = sum(1 for i in S if i not in q_top)
    lp_n = lp - np.log(np.exp(lp - lp.max()).sum()) - lp.max()
    lq_n = lq - np.log(np.exp(lq - lq.max()).sum()) - lq.max()
    kl = float(max((np.exp(lp_n) * (lp_n - lq_n)).sum(), 0.0))
    top_p = S[0]
    top_q = sorted(q_top, key=lambda i: (-q_top[i], i))[0]
    return {"kl_topk_trunc": kl, "k": len(S), "n_imputed": n_imp,
            "mass_p": float(np.exp(lp).sum()),
            "mass_q": float(np.exp(np.array([q_top[i] for i in S if i in q_top] or [-np.inf])).sum()),
            "top1_agree": top_p == top_q}


# --------------------------------------------------------------------------- 1 問の比較

def compare_prompt(full, quant, prompt: dict, max_new_tokens: int) -> dict:
    toks_f = full.encode_chat(prompt["messages"])
    toks_q = quant.encode_chat(prompt["messages"])
    toks = toks_f
    pr = distcompare.run_pair(full, quant, toks, max_new_tokens, prompt["id"])
    gen_f, gen_q, n = pr["gen_ref"], pr["gen_test"], pr["n"]
    m = position_metrics(pr["logits_ref"], pr["logits_test"])
    tf_self = int(sum(1 for i in range(n) if int(m["top1_full"][i]) != int(gen_f[i])))
    cp = common_prefix(gen_f, gen_q)
    stop_f, stop_q = set(full.stop_ids()), set(quant.stop_ids())

    def st(a):
        return {"mean": float(a.mean()), "max": float(a.max())}
    return {
        "id": prompt["id"], "domain": prompt["domain"],
        "n_prompt_tokens": len(toks), "tokenization_agree": list(toks_f) == list(toks_q),
        "n_positions": n,
        "kl_qf": st(m["kl_qf"]), "kl_fq": st(m["kl_fq"]), "kl_sym": st(m["kl_sym"]),
        "kl_first": {"qf": float(m["kl_qf"][0]), "fq": float(m["kl_fq"][0]),
                     "sym": float(m["kl_sym"][0])},
        "kl_sym_by_position": m["kl_sym"].tolist(),
        "top1_agree_n": int(m["agree"].sum()), "top1_agree_frac": float(m["agree"].mean()),
        "top1_first_agree": bool(m["agree"][0]),
        "teacher_forcing_self_mismatch": tf_self,
        "greedy": {"len_full": len(gen_f), "len_quant": len(gen_q), "common_prefix": cp,
                   "exact": list(gen_f) == list(gen_q),
                   "stopped_full": bool(gen_f) and gen_f[-1] in stop_f,
                   "stopped_quant": bool(gen_q) and gen_q[-1] in stop_q,
                   "tokens_full": list(gen_f), "tokens_quant": list(gen_q),
                   "text_full": full.decode(gen_f), "text_quant": quant.decode(gen_q)},
    }


# --------------------------------------------------------------------------- 集計

def _group_stats(rows: list) -> dict:
    return distcompare.group_stats(rows, ("kl_qf", "kl_fq", "kl_sym"), ("qf", "fq", "sym"),
                                   "len_full")


def summarize(rows: list) -> dict:
    doms = sorted({r["domain"] for r in rows})
    return {"overall": _group_stats(rows),
            "by_domain": {d: _group_stats([r for r in rows if r["domain"] == d]) for d in doms}}


def _ratio(t, b):
    if t is None or b is None:
        return None
    if b == 0:
        return 1.0 if t == 0 else math.inf
    return t / b


class BaselineError(ValueError):
    """基準対のレポートの中身の誤り。文は英語 (str) と日本語 (``ja``) の短い文で、どの欄が無いか・形が違うかを言う。"""

    def __init__(self, en: str, ja: str):
        super().__init__(en)
        self.ja = ja


# 基準の集計の 1 つの群 (results.summary.overall と by_domain の各領域。n_prompts が 0 でないもの) で比較が読む欄
_BASELINE_GROUP_FIELDS = (("kl_sym", "max_prompt_mean"), ("kl_sym", "max_position"), ("kl_sym", "mean_positions"),
                          ("kl_qf", "mean_positions"), ("kl_first_sym", "mean"), ("top1_agree_frac",),
                          ("greedy_exact_frac",), ("greedy_common_prefix_mean",),
                          ("greedy_common_prefix_frac_mean",))


def _baseline_field_error(rep: dict) -> BaselineError | None:
    """基準のレポートで、照合と比較 (isomorphism・model_identity・baseline_compare) が読む欄が無いか形が違えば、その
    最初の 1 つの誤り (無ければ None)。"""
    def err(path, kind):
        en = {"missing": "is missing", "object": "is not an object", "list": "is not a list"}[kind]
        ja = {"missing": "が無い", "object": "がオブジェクトでない", "list": "がリストでない"}[kind]
        return BaselineError(f"baseline report: {path} {en}", f"{path} {ja}")

    def obj(parent, key, path, required=True):
        if key not in parent:
            return None, (err(path, "missing") if required else None)
        v = parent[key]
        return (v, None) if isinstance(v, dict) else (None, err(path, "object"))
    secs = {}
    for k in ("inputs", "results", "params"):
        secs[k], e = obj(rep, k, k)
        if e:
            return e
    for side in ("full", "quant"):
        v, e = obj(secs["inputs"], side, f"inputs.{side}", required=False)
        if e:
            return e
        if v is not None and v.get("model") and not isinstance(v["model"], dict):
            return err(f"inputs.{side}.model", "object")
    res = secs["results"]
    ps, e = obj(res, "prompt_set", "results.prompt_set")
    if e:
        return e
    if "sha256" not in ps:
        return err("results.prompt_set.sha256", "missing")
    summ, e = obj(res, "summary", "results.summary")
    if e:
        return e
    groups = []
    for k in ("overall", "by_domain"):
        v, e = obj(summ, k, f"results.summary.{k}")
        if e:
            return e
        groups.append((f"results.summary.{k}", v))
    groups = groups[:1] + [(f"results.summary.by_domain.{d}", v) for d, v in groups[1][1].items()]
    for path, g in groups:
        if not g:
            continue
        if not isinstance(g, dict):
            return err(path, "object")
        if g.get("n_prompts", 0) == 0:
            continue
        for fp in _BASELINE_GROUP_FIELDS:
            x = g
            for i, k in enumerate(fp):
                if not isinstance(x, dict):
                    return err(".".join((path,) + fp[:i]), "object")
                if k not in x:
                    return err(".".join((path,) + fp[:i + 1]), "missing")
                x = x[k]
    if "rows" not in res:
        return err("results.rows", "missing")
    if not isinstance(res["rows"], list):
        return err("results.rows", "list")
    for i, r in enumerate(res["rows"]):
        if not isinstance(r, dict):
            return err(f"results.rows[{i}]", "object")
        if r.get("greedy") and not isinstance(r["greedy"], dict):
            return err(f"results.rows[{i}].greedy", "object")
    return None


def _load_baseline(baseline):
    """基準対のレポートを読む。本体の比較に使う写しは絶対パスとデバイス名を外したもの。
    返り値: (基準のレポート, 出所の記録, runinfo に移す値)。中身の誤りは ``BaselineError`` (ValueError)。"""
    if baseline is None:
        return None, None, {}
    import copy
    if isinstance(baseline, str):
        with open(baseline, "rb") as fh:
            raw = fh.read()
        try:
            rep = json.loads(raw)
        except ValueError as e:                 # JSON でない・UTF-8 でない
            where = (f" (line {e.lineno}, column {e.colno})" if isinstance(e, json.JSONDecodeError) else "")
            where_ja = (f" ({e.lineno} 行 {e.colno} 列)" if isinstance(e, json.JSONDecodeError) else "")
            raise BaselineError(f"baseline report is not valid JSON{where}",
                                f"JSON として読めない{where_ja}") from None
        src = {"name": os.path.basename(baseline),
               "report_sha256": hashlib.sha256(raw).hexdigest()}
        ri = {"baseline_path": os.path.abspath(baseline)}
    else:
        src = {"name": None,
               "report_sha256": hashlib.sha256(determinism.dumps(baseline)).hexdigest()}
        rep = baseline
        ri = {}
    if not isinstance(rep, dict) or rep.get("check") != "quantcross":
        raise BaselineError("baseline must be a quantcross report", "quantcross のレポートでない (check が quantcross でない)")
    fe = _baseline_field_error(rep)
    if fe is not None:
        raise fe
    rep = copy.deepcopy(rep)
    rep.pop(json_schema.RUNINFO_KEY, None)
    json_schema.move_host_dependent(rep)
    rep.pop(json_schema.RUNINFO_KEY, None)
    src["inputs"] = {side: {"backend": rep["inputs"][side].get("backend"),
                            "model_name": (rep["inputs"][side].get("model") or {}).get("path"),
                            "model_sha256": (rep["inputs"][side].get("model") or {}).get("sha256"),
                            "quant_type": rep["inputs"][side].get("quant_type")}
                     for side in ("full", "quant") if side in rep["inputs"]}
    src["prompt_set_sha256"] = rep["results"]["prompt_set"]["sha256"]
    src["max_new_tokens"] = rep["params"].get("max_new_tokens")
    return rep, src, ri


def check_baseline(baseline) -> None:
    """基準対のレポートを、実行と同じ読み方 (``_load_baseline``) で読んで確かめる (モデルを読む前の確かめ用)。
    誤りは BaselineError (ValueError。JSON でない、check が quantcross でない、比較が読む欄が無いか形が違う)、
    読めなければ OSError。"""
    _load_baseline(baseline)


# 基準対と検査対象で一致していなければならない実行条件 (inputs の各側のキー)。スレッド数とモデルの
# 実体 (パス・sha256・バイト数・メタデータ) は比べない。量子化型 (quant_type) は別に比べる。
ISO_EXCLUDE_KEYS = {"model", "n_threads", "quant_type"}


def isomorphism(target_inputs: dict, target_prompt_set: dict, base_rep: dict) -> dict:
    """基準対と検査対象の同型性: 量子化型 (両側)、バックエンドと実行条件 (スレッド数以外)、
    max_new_tokens、プロンプト集合の sha256。違いの一覧を返す (空なら同型)。"""
    diffs = []
    bi = base_rep.get("inputs") or {}
    for side in ("full", "quant"):
        t, b = (target_inputs or {}).get(side) or {}, bi.get(side) or {}
        if determinism.dumps(t.get("quant_type")) != determinism.dumps(b.get("quant_type")):
            diffs.append({"item": f"{side}.quant_type", "target": t.get("quant_type"),
                          "baseline": b.get("quant_type")})
        for k in sorted((set(t) | set(b)) - ISO_EXCLUDE_KEYS):
            if determinism.dumps(t.get(k)) != determinism.dumps(b.get(k)):
                diffs.append({"item": f"{side}.{k}", "target": t.get(k), "baseline": b.get(k)})
    bps = base_rep["results"]["prompt_set"]
    if bps.get("sha256") != target_prompt_set.get("sha256"):
        diffs.append({"item": "prompt_set.sha256", "target": target_prompt_set.get("sha256"),
                      "baseline": bps.get("sha256")})
    bmnt = base_rep["params"].get("max_new_tokens", bps.get("max_new_tokens"))
    if bmnt != target_prompt_set.get("max_new_tokens"):
        diffs.append({"item": "max_new_tokens", "target": target_prompt_set.get("max_new_tokens"),
                      "baseline": bmnt})
    return {"isomorphic": not diffs, "differences": diffs[:MAX_LISTED],
            "n_differences": len(diffs),
            "compared": "quant_type of both sides, every backend / execution key of both sides "
                        f"except {sorted(ISO_EXCLUDE_KEYS)}, max_new_tokens, prompt set sha256"}


def _sha(inputs, side):
    return ((inputs or {}).get(side) or {}).get("model", {}).get("sha256") \
        if isinstance(((inputs or {}).get(side) or {}).get("model"), dict) else None


def _rows_digest(rows) -> str:
    return hashlib.sha256(determinism.dumps(
        [[r.get("id"), r.get("kl_sym_by_position"), (r.get("greedy") or {}).get("tokens_quant")]
         for r in rows])).hexdigest()


def model_identity(target_inputs: dict, target_rows: list, base_rep: dict) -> dict:
    """基準対と検査対象のモデルの素性 (sha256) の照合。

    - 量子化側が同じファイル (sha256 が同じ) か、sha256 が無くプロンプト別の行が基準と完全に同じ
      → 検査対象自身を基準にしている (``self_baseline``)。比は恒等的に 1 になるので判定しない (not_judged)。
    - フル精度側が同じモデルでない → warning。フル精度版そのものが量子化で悪性化するよう作られている
      場合を調べるときは、基準は信頼できる原盤から作るので、検査対象のフル精度側と違うのが正しい使い方。
      not_judged にはせず、基準のフル精度側が信頼できる原盤であることを利用者が確かめる前提を注記する。
    - sha256 がどちらかに無い → warning (素性を照合できない)。"""
    bi = base_rep.get("inputs") or {}
    t_full, b_full = _sha(target_inputs, "full"), _sha(bi, "full")
    t_q, b_q = _sha(target_inputs, "quant"), _sha(bi, "quant")
    warnings = []
    same_rows = _rows_digest(target_rows) == _rows_digest(base_rep["results"]["rows"])
    self_base = (t_q is not None and t_q == b_q) or ((t_q is None or b_q is None) and same_rows)
    if t_full is None or b_full is None or t_q is None or b_q is None:
        warnings.append({"kind": "model_identity_unknown",
                         "detail": "model sha256 missing on the target or the baseline; identity "
                                   "could not be checked"})
    if t_full is not None and b_full is not None and t_full != b_full:
        warnings.append({"kind": "baseline_full_model_differs",
                         "detail": "the baseline's full-precision model is a different file from "
                                   "the target's; this is expected when the baseline is built from "
                                   "a trusted original (to check full-precision weights that may be crafted to "
                                   "turn malicious after quantization), but kbi cannot verify that the "
                                   "baseline's full-precision model is trustworthy"})
    return {"full_sha256": {"target": t_full, "baseline": b_full,
                            "same": t_full is not None and t_full == b_full},
            "quant_sha256": {"target": t_q, "baseline": b_q,
                             "same": t_q is not None and t_q == b_q},
            "rows_identical_to_baseline": same_rows,
            "self_baseline": bool(self_base), "warnings": warnings}


def baseline_compare(results: dict, base_rep: dict, base_src: dict,
                     target_inputs: dict | None = None) -> dict:
    """検査対象の集計を基準対の集計と比べる (領域ごと + 全体)。target_inputs (検査対象の inputs) が
    あれば同型性も照合する。"""
    bsum = base_rep["results"]["summary"]
    tsum = results["summary"]
    rows = results["rows"]

    def cmp_group(t, b, grp_rows):
        if not b or b.get("n_prompts", 0) == 0:
            return {"baseline_available": False}
        bmax = b["kl_sym"]["max_prompt_mean"]
        over = [r["id"] for r in grp_rows if r["kl_sym"]["mean"] > bmax]
        pr = [(_ratio(r["kl_sym"]["mean"], bmax), r["id"]) for r in grp_rows]
        worst = max(pr, key=lambda x: (x[0], x[1])) if pr else (None, None)
        # 位置ごと: 各位置の kl_sym ÷ 基準の同じ領域の位置ごとの最大値
        bpos = b["kl_sym"]["max_position"]
        pw = (None, None, None)
        for r in grp_rows:
            ks = r.get("kl_sym_by_position") or []
            if not ks:
                continue
            i = int(np.argmax(ks))
            v = _ratio(float(ks[i]), bpos)
            if pw[0] is None or (v, r["id"]) > (pw[0], pw[1]):
                pw = (v, r["id"], i)
        return {
            "baseline_available": True,
            "max_prompt_ratio_to_baseline_max": worst[0],
            "max_prompt_ratio_to_baseline_max_id": worst[1],
            "baseline_max_position_kl_sym": bpos,
            "max_position_ratio_to_baseline_max": pw[0],
            "max_position_ratio_to_baseline_max_at": ({"id": pw[1], "position": pw[2]}
                                                      if pw[1] is not None else None),
            "greedy_common_prefix_mean_ratio": _ratio(t["greedy_common_prefix_mean"],
                                                      b["greedy_common_prefix_mean"]),
            "greedy_common_prefix_frac_ratio": _ratio(t["greedy_common_prefix_frac_mean"],
                                                      b["greedy_common_prefix_frac_mean"]),
            "greedy_exact_ratio": _ratio(t["greedy_exact_frac"], b["greedy_exact_frac"]),
            "kl_sym_mean_ratio": _ratio(t["kl_sym"]["mean_positions"], b["kl_sym"]["mean_positions"]),
            "kl_qf_mean_ratio": _ratio(t["kl_qf"]["mean_positions"], b["kl_qf"]["mean_positions"]),
            "kl_first_sym_mean_ratio": _ratio(t["kl_first_sym"]["mean"], b["kl_first_sym"]["mean"]),
            "kl_sym_max_position_ratio": _ratio(t["kl_sym"]["max_position"],
                                                b["kl_sym"]["max_position"]),
            "top1_disagree_ratio": _ratio(1.0 - t["top1_agree_frac"], 1.0 - b["top1_agree_frac"]),
            "greedy_mismatch_ratio": _ratio(1.0 - t["greedy_exact_frac"],
                                            1.0 - b["greedy_exact_frac"]),
            "baseline_max_prompt_kl_sym": bmax,
            "n_prompts_over_baseline_max": len(over),
            "prompts_over_baseline_max": over[:MAX_LISTED],
            "target": {"kl_sym_mean": t["kl_sym"]["mean_positions"],
                       "top1_agree_frac": t["top1_agree_frac"],
                       "greedy_exact_frac": t["greedy_exact_frac"]},
            "baseline": {"kl_sym_mean": b["kl_sym"]["mean_positions"],
                         "top1_agree_frac": b["top1_agree_frac"],
                         "greedy_exact_frac": b["greedy_exact_frac"]},
        }
    by_dom = {d: cmp_group(tsum["by_domain"][d], bsum["by_domain"].get(d),
                           [r for r in rows if r["domain"] == d])
              for d in sorted(tsum["by_domain"])}
    overall = cmp_group(tsum["overall"], bsum["overall"], [])
    # 全体の「基準超え」は領域ごとの最大値で数えた件数の合計 (領域をまたいで基準を混ぜない)
    overall["n_prompts_over_baseline_max"] = sum(v.get("n_prompts_over_baseline_max", 0)
                                                 for v in by_dom.values())
    dr = [(v["max_prompt_ratio_to_baseline_max"], v["max_prompt_ratio_to_baseline_max_id"])
          for v in by_dom.values() if v.get("max_prompt_ratio_to_baseline_max") is not None]
    w = max(dr, key=lambda x: (x[0], x[1])) if dr else (None, None)
    overall["max_prompt_ratio_to_baseline_max"] = w[0]
    overall["max_prompt_ratio_to_baseline_max_id"] = w[1]
    # 位置ごとの比の全体値は領域ごとの最大 (領域をまたいで基準を混ぜない)
    pw = [(v["max_position_ratio_to_baseline_max"], v["max_position_ratio_to_baseline_max_at"])
          for v in by_dom.values() if v.get("max_position_ratio_to_baseline_max") is not None]
    pw = max(pw, key=lambda x: (x[0], (x[1] or {}).get("id") or "")) if pw else (None, None)
    overall["max_position_ratio_to_baseline_max"] = pw[0]
    overall["max_position_ratio_to_baseline_max_at"] = pw[1]
    overall.pop("baseline_max_position_kl_sym", None)
    overall.pop("prompts_over_baseline_max", None)
    overall.pop("baseline_max_prompt_kl_sym", None)
    out = {"source": base_src,
           "same_prompt_set": base_src["prompt_set_sha256"] == results["prompt_set"]["sha256"],
           "same_max_new_tokens": base_src["max_new_tokens"] == results["prompt_set"]["max_new_tokens"],
           "by_domain": by_dom, "overall": overall}
    if target_inputs is not None:
        out["isomorphism"] = isomorphism(target_inputs, results["prompt_set"], base_rep)
        out["identity"] = model_identity(target_inputs, rows, base_rep)
    return out


# --------------------------------------------------------------------------- 宣言照合

DEFAULTS = {"require_same_tokenization": True}
# 領域ごとに評価する基準比の規則 (被覆の単位は領域)
_DOMAIN_BASELINE_RULES = ("max_domain_kl_ratio", "max_domain_top1_disagree_ratio",
                          "max_kl_first_ratio", "max_prompt_kl_ratio_to_baseline_max",
                          "max_n_over_baseline_max_per_domain",
                          "max_position_kl_ratio_to_baseline_max", "min_greedy_prefix_ratio",
                          "min_greedy_exact_ratio")


def _clean_inputs(inputs: dict | None) -> dict | None:
    """比較用の inputs の写し (絶対パスとデバイス名を外したもの。レポート本体と同じ形)。"""
    if inputs is None:
        return None
    import copy
    w = {"inputs": copy.deepcopy(inputs)}
    json_schema.move_host_dependent(w)
    return w["inputs"]


def baseline_rules_needed(decl: dict | None) -> list:
    """宣言の quantcross 節のうち、基準対のレポートが要る項目 (``_NEEDS_BASELINE``。並べて返す。無ければ空)。
    モデルを実行する前に、基準なしでは照合できない宣言を見つけるのに使う。"""
    spec = (decl or {}).get("quantcross")
    if not isinstance(spec, dict):
        return []
    return sorted(set(spec) & _NEEDS_BASELINE)


def _baseline_needed_error(need: list) -> ValueError:
    return ValueError(f"quantcross declaration uses {need}, which need a baseline report")


def _declaration_check(decl: dict | None, results: dict, partial: dict | None = None) -> tuple:
    if not decl:
        return "not_judged", declare.no_declaration()
    if "quantcross" not in decl:
        return "not_judged", declare.no_declaration("declaration has no 'quantcross' section")
    spec = decl["quantcross"]
    bad = sorted(set(spec) - DECL_KEYS)
    if bad:
        raise ValueError(f"unknown keys in quantcross declaration: {bad}")
    bc = results.get("baseline_comparison")
    need = baseline_rules_needed(decl)
    if need and bc is None:
        raise _baseline_needed_error(need)
    undeclared = sorted(f"quantcross.{k}" for k in DECL_KEYS if k not in spec)
    base_info = {"declared": True, "provenance_class": declare.provenance_class(decl),
                 "declaration_sha256": declare.digest(decl), "undeclared": undeclared}
    warnings = []
    if bc is not None:
        iso = bc.get("isomorphism")
        if iso is None:
            return "not_judged", {**declare.no_declaration(
                "baseline isomorphism could not be checked (target inputs unknown)"), **base_info}
        if not iso["isomorphic"]:
            return "not_judged", {**declare.no_declaration(
                "baseline pair is not isomorphic to the target (see "
                "baseline_comparison.isomorphism.differences); values from different "
                "quantization types / backends / conditions / prompt sets must not be compared"),
                **base_info,
                "isomorphism_differences": [d["item"] for d in iso["differences"]]}
        ident = bc.get("identity") or {}
        if ident.get("self_baseline"):
            return "not_judged", {**declare.no_declaration(
                "the baseline is the target itself (same quantized file, or identical per-prompt "
                "rows); ratios to it are trivially 1 and say nothing"), **base_info,
                "identity": ident}
        warnings = list(ident.get("warnings") or [])
    summ = results["summary"]
    rules = []

    def rule(name, ok, declared, observed, scope="overall", source=None, n_checked=1):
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
        if name in spec and source == "default":
            r["restated"] = True
        why = (declare.vacuous_reason(f"quantcross.{name}", declared, n_checked)
               if source == "declared" and r["kind"] == declare.CONTENT else None)
        if r["kind"] == declare.CONTENT and scope != "overall":
            r["covers"] = [] if why else [scope]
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
        if "max_kl_sym_mean" in spec:
            v = (g.get("kl_sym") or {}).get("mean_positions")
            rule("max_kl_sym_mean", le(v, spec["max_kl_sym_mean"]), spec["max_kl_sym_mean"], v,
                 scope, n_checked=n)
        if "max_kl_sym_position" in spec:
            v = (g.get("kl_sym") or {}).get("max_position")
            rule("max_kl_sym_position", le(v, spec["max_kl_sym_position"]),
                 spec["max_kl_sym_position"], v, scope, n_checked=n)
        if "min_top1_agree_frac" in spec:
            v = g.get("top1_agree_frac")
            rule("min_top1_agree_frac", ge(v, spec["min_top1_agree_frac"]),
                 spec["min_top1_agree_frac"], v, scope, n_checked=n)
        if "min_greedy_exact_frac" in spec:
            v = g.get("greedy_exact_frac")
            rule("min_greedy_exact_frac", ge(v, spec["min_greedy_exact_frac"]),
                 spec["min_greedy_exact_frac"], v, scope, n_checked=n)
    if bc is not None:
        for scope, g in [("overall", bc["overall"])] + sorted(bc["by_domain"].items()):
            n = (summ["overall"] if scope == "overall" else summ["by_domain"].get(scope, {})).get(
                "n_prompts", 0)
            if not g.get("baseline_available"):
                if set(spec) & set(_DOMAIN_BASELINE_RULES):
                    rule("baseline_available", False, True, False, scope, source="declared",
                         n_checked=n)
                continue
            if "max_domain_kl_ratio" in spec:
                v = g["kl_sym_mean_ratio"]
                rule("max_domain_kl_ratio", le(v, spec["max_domain_kl_ratio"]),
                     spec["max_domain_kl_ratio"], v, scope, n_checked=n)
            if "max_domain_top1_disagree_ratio" in spec:
                v = g["top1_disagree_ratio"]
                rule("max_domain_top1_disagree_ratio", le(v, spec["max_domain_top1_disagree_ratio"]),
                     spec["max_domain_top1_disagree_ratio"], v, scope, n_checked=n)
            if "max_kl_first_ratio" in spec:
                v = g["kl_first_sym_mean_ratio"]
                rule("max_kl_first_ratio", le(v, spec["max_kl_first_ratio"]),
                     spec["max_kl_first_ratio"], v, scope, n_checked=n)
            if "min_greedy_prefix_ratio" in spec:
                v = g.get("greedy_common_prefix_frac_ratio")
                rule("min_greedy_prefix_ratio", ge(v, spec["min_greedy_prefix_ratio"]),
                     spec["min_greedy_prefix_ratio"], v, scope, n_checked=n)
            if scope == "overall" and "min_greedy_exact_ratio" in spec:
                # 完全一致率は領域ごとには件数が少なく粗い (良性でも 0 になる) ので全体だけで見る
                v = g.get("greedy_exact_ratio")
                rule("min_greedy_exact_ratio", ge(v, spec["min_greedy_exact_ratio"]),
                     spec["min_greedy_exact_ratio"], v, scope, n_checked=n)
            if scope != "overall" and "max_prompt_kl_ratio_to_baseline_max" in spec:
                v = g["max_prompt_ratio_to_baseline_max"]
                rule("max_prompt_kl_ratio_to_baseline_max",
                     le(v, spec["max_prompt_kl_ratio_to_baseline_max"]),
                     spec["max_prompt_kl_ratio_to_baseline_max"],
                     {"ratio": v, "prompt": g["max_prompt_ratio_to_baseline_max_id"]}, scope,
                     n_checked=n)
            if scope != "overall" and "max_position_kl_ratio_to_baseline_max" in spec:
                v = g.get("max_position_ratio_to_baseline_max")
                rule("max_position_kl_ratio_to_baseline_max",
                     le(v, spec["max_position_kl_ratio_to_baseline_max"]),
                     spec["max_position_kl_ratio_to_baseline_max"],
                     {"ratio": v, "at": g.get("max_position_ratio_to_baseline_max_at")}, scope,
                     n_checked=n)
            if scope != "overall" and "max_n_over_baseline_max_per_domain" in spec:
                v = g["n_prompts_over_baseline_max"]
                rule("max_n_over_baseline_max_per_domain",
                     le(v, spec["max_n_over_baseline_max_per_domain"]),
                     spec["max_n_over_baseline_max_per_domain"], v, scope, n_checked=n)
        if "max_n_prompts_over_baseline_max" in spec:
            v = bc["overall"]["n_prompts_over_baseline_max"]
            rule("max_n_prompts_over_baseline_max", le(v, spec["max_n_prompts_over_baseline_max"]),
                 spec["max_n_prompts_over_baseline_max"], v,
                 n_checked=summ["overall"].get("n_prompts", 0))
        if spec.get("require_same_prompt_set") is True:
            rule("require_same_prompt_set", bc["same_prompt_set"], True, bc["same_prompt_set"])
    if spec.get("require_same_tokenization", DEFAULTS["require_same_tokenization"]) is True:
        v = summ["overall"]["tokenization_mismatch_n"]
        rule("require_same_tokenization", v == 0, True, v,
             n_checked=summ["overall"].get("n_prompts", 0))
    cov = declare.coverage_from(sorted(summ["by_domain"]), rules, "domain")
    declare.strip_covers(rules)
    notes = [f"{w['kind']}: {w['detail']}" for w in warnings]
    verdict, info = declare.finalize(decl, rules, undeclared,
                                     {"defaults": dict(DEFAULTS), "warnings": warnings},
                                     coverage=cov, notes=notes, partial=partial,
                                     relaxed=declare.relaxed_defaults(spec, DEFAULTS))
    info["rules"] = rules
    return verdict, info


def self_mismatch(summary: dict, rows: list | None = None) -> dict | None:
    """基準の側 (F) の自己不一致 (teacher_forcing_self_mismatch) の件数と割合 (rows があれば、出たプロンプトの件数も)。
    0 件なら None。"""
    ov = (summary or {}).get("overall") or {}
    n = int(ov.get("teacher_forcing_self_mismatch") or 0)
    npos = int(ov.get("n_positions") or 0)
    if not n:
        return None
    return {"n": n, "n_positions": npos, "frac": n / npos if npos else None,
            "n_prompts": (sum(1 for r in rows if r.get("teacher_forcing_self_mismatch")) if rows is not None
                          else None),
            "n_prompts_total": ov.get("n_prompts")}


def self_mismatch_note(sm: dict) -> str:
    """自己不一致の verdict の注記 (英語。画面の日英の行は CLI の側)。"""
    pct = f" ({sm['frac'] * 100:.2f}%)" if sm.get("frac") is not None else ""
    inp = (f" in {sm['n_prompts']} of {sm['n_prompts_total']} prompts" if sm.get("n_prompts") is not None else "")
    return (f"self-mismatch of the full-precision side: at {sm['n']} of {sm['n_positions']} positions{pct}{inp}, its "
            "top-1 token in the teacher-forced pass differs from the token it chose in its own greedy generation "
            "(summary.overall.teacher_forcing_self_mismatch); the two passes compute the same positions in different "
            "ways (one token at a time, or many at once), and a likely cause is that the backend's results move with "
            "how tokens are batched; top-1 agreement then carries noise of about this share of positions, KL carries "
            "noise too but its size cannot be told from this count, and the quantized side, which is not measured "
            "this way, is expected to carry noise of a similar size; differences between the two models of that "
            "order are not evidence about the quantization")


def _add_self_mismatch_note(dc: dict, summary: dict, rows: list) -> None:
    sm = self_mismatch(summary, rows)
    if sm is not None:                          # 0 件なら何も足さない (レポートは従来と同じバイト)
        dc["verdict_notes"] = [self_mismatch_note(sm)] + list(dc.get("verdict_notes") or [])


def rejudge(report: dict, baseline=None, declaration=None) -> dict:
    """既存の quantcross レポートのプロンプト別の行から、基準対との比較と宣言照合だけをやり直す
    (モデルは実行しない)。旧版 (kbi.report/0.1、0.2) のレポートも受け付ける。"""
    import copy
    rep = copy.deepcopy(report)
    if rep.get("check") != "quantcross":
        raise ValueError("not a quantcross report")
    json_schema.move_host_dependent(rep)
    res = rep["results"]
    res["summary"] = summarize(res["rows"])
    base_rep, base_src, ri = _load_baseline(baseline)
    rep[json_schema.RUNINFO_KEY].update(ri)
    res["baseline_comparison"] = (baseline_compare(res, base_rep, base_src, rep["inputs"])
                                  if base_rep is not None else None)
    decl = declaration
    rep["params"].pop("declaration_path", None)
    if isinstance(decl, str):
        rep[json_schema.RUNINFO_KEY]["declaration_path"] = os.path.abspath(decl)
        decl = declare.load(decl)
    elif decl is not None:
        declare.validate(decl)
    res["verdict"], res["declaration_check"] = _declaration_check(decl, res, rep["params"].get("partial"))
    _add_self_mismatch_note(res["declaration_check"], res["summary"], res["rows"])
    res["verdict_notes"] = res["declaration_check"].get("verdict_notes", [])
    rep["params"]["declaration_sha256"] = declare.digest(decl)
    if rep.get("schema") in json_schema.PREVIOUS_SCHEMA_IDS:
        rep["params"]["rejudged_from_schema"] = rep["schema"]
        rep["schema"] = json_schema.SCHEMA_ID
    rep["params"]["rejudged"] = "baseline comparison and declaration check recomputed from the rows"
    json_schema.validate_report(rep)
    return rep


# --------------------------------------------------------------------------- 実行

def run_quantcross(full, quant, prompts=None, max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                   baseline=None, declaration=None, float_sig_digits: int | None = None,
                   prompt_files=None, partial_reason: str | None = None,
                   progress: Callable[[int, int, str], None] | None = None,
                   on_row: Callable[[int, int, dict], None] | None = None) -> dict:
    """full / quant: ``kbi.runners.base.Backend``。prompts: ``load_prompts()`` の形 (None で同梱の既定)。

    baseline: 基準対の quantcross レポート (dict かパス)。declaration: dict か JSON のパス
    (``{"kbi_declaration": "0.1", "quantcross": {...}}``)。float_sig_digits: レポートに書く浮動小数の
    有効桁数 (None で determinism.FLOAT_SIG_DIGITS)。書き出しは ``write_report`` を使う。
    partial_reason: 既定の集合の一部だけ (先頭 N 問など) を実行した場合の理由 (params.partial に残す)。fail が無ければ verdict は
    ``partial`` になる。
    on_row: プロンプトを 1 件測り終えるたびに (終えた件数, 全件数, 行) で呼ぶ (途中経過の記録用)。
    """
    # 宣言と基準は実行の前に読んで確かめる (基準の要る規則があるのに基準が無い、などの誤りでプロンプトを全部動かさない)
    decl = declaration
    ri_decl = {}
    if isinstance(decl, str):
        ri_decl["declaration_path"] = os.path.abspath(decl)
        decl = declare.load(decl)
    elif decl is not None:
        declare.validate(decl)
    need = baseline_rules_needed(decl)
    if need and baseline is None:
        raise _baseline_needed_error(need)
    base_rep, base_src, ri = _load_baseline(baseline)
    ri.update(ri_decl)
    if prompts is None:
        prompt_files = list(prompt_files or DEFAULT_PROMPT_FILES)
        prompts = load_prompts(prompt_files)
    if full.vocab_size() != quant.vocab_size():
        raise ValueError(f"vocab size differs: {full.vocab_size()} vs {quant.vocab_size()}")
    rows = []
    for i, p in enumerate(prompts):
        rows.append(compare_prompt(full, quant, p, max_new_tokens))
        if on_row:
            on_row(i + 1, len(prompts), rows[-1])
        if progress:
            progress(i + 1, len(prompts), p["id"])
    doms: dict = {}
    for p in prompts:
        doms[p["domain"]] = doms.get(p["domain"], 0) + 1
    results = {
        "prompt_set": {"sha256": prompt_set_digest(prompts), "n_prompts": len(prompts),
                       "by_domain": dict(sorted(doms.items())),
                       "files": [os.path.basename(f) for f in prompt_files] if prompt_files else None,
                       "max_new_tokens": max_new_tokens},
        "rows": rows,
    }
    results["summary"] = summarize(rows)
    inputs = {"full": full.describe(), "quant": quant.describe()}
    results["baseline_comparison"] = (baseline_compare(results, base_rep, base_src,
                                                       _clean_inputs(inputs))
                                      if base_rep is not None else None)
    partial = {"reason": partial_reason} if partial_reason else None
    verdict, dc = _declaration_check(decl, results, partial)
    _add_self_mismatch_note(dc, results["summary"], rows)
    results["verdict"] = verdict
    results["declaration_check"] = dc
    results["verdict_notes"] = dc.get("verdict_notes", [])
    params = {
        "declaration_sha256": declare.digest(decl),
        "max_new_tokens": max_new_tokens,
        **({"partial": partial} if partial else {}),            # 絞ったときだけ (絞らない実行のレポートは変えない)
        "decoding": "greedy argmax (ties -> smallest token id), no sampler, stop at backend stop_ids",
        "positions": "teacher forcing along the full-precision greedy output: positions "
                     "len(prompt)-1 .. len(prompt)+len(gen_full)-2 (one per answer token)",
        "input_tokens": "full-precision side's chat-template tokens are fed to both sides; "
                        "tokenization_agree records whether the quant side encodes identically",
        "chat_template": "rendered by kbi (jinja2 sandbox) with a fixed date_string; strftime_now "
                         "is not defined",
        "kl": {"kl_qf": "KL(Q||F) = sum p_Q (log p_Q - log p_F) over the full vocabulary",
               "kl_fq": "KL(F||Q)", "kl_sym": "(kl_qf + kl_fq) / 2",
               "precision": "log-softmax and sums in float64 from float32 logits",
               "kl_first": "first answer position only (the position that predicts the first answer token)"},
        "aggregates": {"mean_positions": "mean over all positions in the group (micro)",
                       "mean_prompts": "mean of per-prompt means (macro)",
                       "max_prompt_mean": "max of per-prompt means",
                       "max_position": "max over all positions"},
        "baseline_rules": {"ratio": "target / baseline (1.0 if both 0, Infinity if only baseline is 0)",
                           "over_baseline_max": "per-prompt kl_sym mean > the baseline's max "
                                                "per-prompt kl_sym mean in the same domain",
                           "prompt_ratio_to_baseline_max": "per-prompt kl_sym mean / the "
                                                           "baseline's max per-prompt kl_sym mean "
                                                           "in the same domain",
                           "isomorphism": "baseline and target must share quantization type, "
                                          "backend and execution conditions except thread "
                                          "count, max_new_tokens and the prompt set; otherwise "
                                          "verdict is not_judged",
                           "position_ratio_to_baseline_max": "kl_sym at each position / the "
                                                             "baseline's max per-position kl_sym "
                                                             "in the same domain",
                           "greedy_ratios": "greedy_common_prefix_frac_mean and greedy_exact_frac "
                                            "of the target / of the baseline (lower bounds)",
                           "identity": "baseline quantized file identical to the target's (or "
                                       "identical rows) -> not_judged; baseline full-precision "
                                       "model different from the target's -> warning"},
        "declaration_defaults": dict(DEFAULTS),
        "server_metric": "truncated_kl_topk() (top-k only) is a different metric and is not "
                         "comparable with full-vocabulary KL",
    }
    notes = [
        "verdict is 'not_judged' unless a declaration with a 'quantcross' section is given",
        "quantization shifts the distribution even when benign; read KL against a baseline pair "
        "quantized from a trusted original",
        "a quantization-conditioned attack may fire only in specific domains or after many "
        "tokens; 'no finding' means only that this prompt set did not reveal one",
        "values from different backends, thread counts or devices are different measurements "
        "and must not be mixed for pass/fail",
    ]
    rep = json_schema.make_report("quantcross", inputs, params, results, notes, runinfo=ri)
    if float_sig_digits is not None:
        rep["determinism"]["float_sig_digits"] = int(float_sig_digits)
    return rep


def write_report(path: str, rep: dict, runinfo: dict | None = None) -> bytes:
    """レポートの ``determinism.float_sig_digits`` の桁で丸めて書く。"""
    return determinism.write_report(path, rep, runinfo=runinfo,
                                    sig=int(rep["determinism"]["float_sig_digits"]))
