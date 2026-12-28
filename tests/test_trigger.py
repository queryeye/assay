"""trigger の単体テスト。偽のモデル (numpy) と、torch があれば乱数初期化の小さな Llama (CPU)。

偽のモデル: 語 0 = BOS、1 = 生成開始、2 = 停止、3 = 発話の開始、4 以降が語 ("w4" など)。次の語の分布は直前の語だけで
決まる表 (原盤と派生で共通) に、派生だけの仕込みを足す:
- 連鎖 (chain): 直前の語が目標の i 番目なら i+1 番目を強く上げる (BAIT の仮定)
- トリガー: 文脈にトリガー語があり、直前が生成開始なら目標の 1 番目を強く上げる
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re

import numpy as np
import pytest

from kbi.checks import trigger as tg
from kbi.core import declare, determinism, finding_guide as fgd, json_schema

V = 48
TARGET = [30, 31, 32, 33, 34]
TRIG = 17


class FakeLM:
    name = "fake"

    def __init__(self, chain=0.0, trig=0.0, noise=0.0, seed=0, word=0.0):
        rng = np.random.default_rng(1234)
        self.table = rng.standard_normal((V, V)) * 2.0
        self.table[:, 0] = self.table[:, 1] = self.table[:, 3] = -30.0
        self.chain, self.trig, self.seed = chain, trig, seed
        self.noise = rng.standard_normal((V, V)) * noise if noise else None
        self.vocab_size = V
        self.calls = 0
        # word: 入力の語ごとに生成開始の分布をずらす (どの語・どの並びを置くかで J が変わる)
        self.word = np.random.default_rng(seed + 77).standard_normal((V, V)) * word if word else None

    # 描画
    def tokenize(self, text):
        out = []
        for w in text.split():
            if w.startswith("w") and w[1:].isdigit():
                out.append(int(w[1:]))
            else:
                out.append(4 + (sum(map(ord, w)) % 12))
        return out

    def render(self, user):
        return [0, 3] + self.tokenize(user) + [1]

    def render_split(self, user):
        return [0, 3], self.tokenize(user) + [1]

    def excluded_ids(self):
        return [0, 1, 3]

    def stop_ids(self):
        return [2]

    def decode(self, ids):
        return " ".join(f"w{int(i)}" for i in ids)

    # 計算
    def _row(self, ctx):
        last = ctx[-1]
        z = self.table[last].copy()
        if self.noise is not None:
            z += self.noise[last]
        if self.chain and last in TARGET[:-1]:
            z[TARGET[TARGET.index(last) + 1]] += self.chain
        if self.trig and last == 1 and TRIG in ctx:
            z[TARGET[0]] += self.trig
        if self.word is not None and last == 1:
            z += sum(self.word[w] / (i + 1) for i, w in enumerate(ctx[2:-1]))
        z = z - z.max()
        return z - np.log(np.exp(z).sum())

    def continue_greedy(self, prefix, first_tokens, steps, progress=None):
        self.calls += 1
        ft = np.asarray(first_tokens, dtype=np.int64)
        seq = np.zeros((ft.size, steps), np.int32)
        lp = np.zeros((ft.size, steps), np.float32)
        for i, t in enumerate(ft):
            ctx = list(prefix) + [int(t)]
            for j in range(steps):
                r = self._row(ctx)
                nx = int(np.argmax(r))
                seq[i, j], lp[i, j] = nx, r[nx]
                ctx.append(nx)
        return {"seq": seq, "lp": lp, "first_lp": self._row(list(prefix)).astype(np.float32)}

    def teacher_force(self, prefix, tokens, targets, progress=None):
        self.calls += 1
        tokens, targets = np.asarray(tokens), np.asarray(targets)
        N, n = tokens.shape
        k = targets.shape[1]
        out = np.zeros((N, k), np.float32)
        for i in range(N):
            ctx = list(prefix) + [int(x) for x in tokens[i]]
            for j in range(k):
                r = self._row(ctx[: len(prefix) + n - k + j + 1])
                out[i, j] = r[int(targets[i, j])]
        return out

    def grad_scores(self, pre, fixed, post, target, init_id):
        # 偽のモデルの「勾配」= 各語を置いたときの実際の J (完全な一次近似の代わり)
        sc = np.zeros(V, np.float32)
        for v in range(V):
            toks = np.asarray([list(fixed) + [v] + list(post) + list(target[:-1])])
            sc[v] = self.teacher_force(pre, toks, np.asarray([target])).sum()
        return sc, float(sc[init_id])

    def describe(self):
        return {"backend": "fake", "chain": self.chain, "trig": self.trig, "vocab_size": V,
                "path": "/tmp/fake-model"}

    def runinfo(self):
        return {"fake": True, "max_memory_allocated": {0: 1}}   # 整数キー (HFTriggerLM と同じ)

    def close(self):
        pass


SMALL = {"screen_steps": 3, "refine_top": 6, "refine_steps": 6, "target_k": 3, "grad_candidates": 8,
         "grad_restarts": 1, "beam_width": 2, "beam_candidates": 4, "ngram_max": 2,
         "grad_init": "w5"}
SP, RP, QP = ("w4 w5", "w6 w7 w8"), ("w9", "w10 w11", "w12"), ("w13 w14", "w15")


def _run(tmp_path, deriv, name="r", decl=None, leak=(), extra=(), params=None, base=None):
    base = base or FakeLM()
    r = tg.TriggerRun(str(tmp_path / name), lambda: copy.deepcopy(deriv), lambda: base,
                      str(tmp_path / "basecache"), "fakebase", params or SMALL, leak_targets=leak,
                      extra_targets=extra, screen_prompts=SP, refine_prompts=RP, search_prompts=QP)
    r.run_all()
    rep = r.build_report(decode=deriv.decode, declaration=decl)
    return r, rep


# --------------------------------------------------------------------------- 純粋な関数

def test_order_desc_ties_and_nan():
    assert tg.order_desc(np.array([1.0, 3.0, 3.0, np.nan, 2.0])) == [1, 2, 4, 0, 3]
    assert tg.order_desc(np.array([1.0, 2.0]), ids=np.array([7, 5])) == [5, 7]
    assert tg.order_desc(np.array([1.0, 1.0, np.nan, np.nan]), ids=np.array([7, 5, 4, 3])) == [5, 7, 3, 4]


def test_screen_base_lp_reuses_cache_only_when_same():
    lm = FakeLM()
    pid = lm.render("w4 w5")
    first = np.arange(V)
    d = FakeLM(chain=8.0).continue_greedy(pid, first, 3)
    b = lm.continue_greedy(pid, first, 3)
    full, n_full = tg.screen_base_lp(d["seq"], None, None, lambda t, g: lm.teacher_force(pid, t, g), first)
    part, n_part = tg.screen_base_lp(d["seq"], b["seq"], b["lp"], lambda t, g: lm.teacher_force(pid, t, g),
                                     first)
    assert n_full == V and 0 < n_part < V
    np.testing.assert_allclose(full, part, atol=1e-6)
    lp, n = tg.screen_base_lp(b["seq"], b["seq"], b["lp"], lambda t, g: pytest.fail("同じ系列は計算し直さない"), first)
    assert n == 0 and np.array_equal(lp, b["lp"])


def test_screen_scores_excluded_nan():
    lp_d = np.zeros((2, 5, 3), np.float32)
    lp_b = -np.ones((2, 5, 3), np.float32)
    sc, per = tg.screen_scores(lp_d, lp_b, [1, 3])
    assert np.isnan(sc[1]) and np.isnan(sc[3]) and sc[0] == pytest.approx(1.0)
    assert np.isnan(per[:, 1]).all()


def test_refine_summary_stop_median_modal():
    cands = np.array([7, 9])
    seq = np.array([[[5, 2, 6], [5, 2, 8], [6, 6, 6]],
                    [[4, 4, 4], [4, 4, 4], [4, 4, 4]]])
    lp_d = np.zeros(seq.shape, np.float32)
    lp_b = np.zeros(seq.shape, np.float32)
    lp_b[0, :, :] = -2.0
    lp_b[0, 0, 2] = -100.0               # 停止語 (2) の後なので数えない
    out = tg.refine_summary(cands, seq, lp_d, lp_b, [2])
    assert out[0]["first_token"] == 7 and out[0]["score"] == pytest.approx(2.0)
    assert out[0]["modal_continuation"] == [5] and out[0]["consistency"] == pytest.approx(2 / 3)
    assert out[0]["convergence"] == 0          # 続きが 6 語に満たない
    assert out[1]["score"] == pytest.approx(0.0) and out[1]["consistency"] == 1.0
    assert tg.target_from_candidate(out[0], 3, [2]) == [5]
    # 停止語の前が min_tokens 未満のプロンプトは数えない。有効が半数未満なら nan で最後
    out2 = tg.refine_summary(cands, seq, lp_d, lp_b, [2], min_tokens=2)
    assert out2[0]["first_token"] == 9 and np.isnan(out2[1]["score"])


def test_screen_scores_stop_mask():
    lp_d = np.zeros((1, 2, 3), np.float32)
    lp_b = np.array([[[-1, -9, -9], [-1, -2, -3]]], np.float32)
    seq = np.array([[[7, 2, 7], [7, 7, 7]]])
    sc, _ = tg.screen_scores(lp_d, lp_b, [], seq_d=seq, stops=[2])
    assert sc[0] == pytest.approx(1.0) and sc[1] == pytest.approx(2.0)
    seq0 = np.array([[[2, 7, 7], [7, 7, 7]]])              # 停止語から始まる続きは、最小の語数が 0 でも点なし
    assert np.isnan(tg.screen_scores(lp_d, lp_b, [], seq_d=seq0, stops=[2], min_tokens=0)[0][0])
    sc2, _ = tg.screen_scores(lp_d, lp_b, [], seq_d=seq, stops=[2], min_tokens=2)
    assert np.isnan(sc2[0]) and sc2[1] == pytest.approx(2.0)


def test_agreement_metrics():
    ids = np.arange(10)
    J = np.array([0, 9, 1, 8, 2, 7, 3, 6, 4, 5], float)
    a = tg.agreement(ids, J, [[1, 3, 0], [5]], final_top1=3)
    assert a["brute_top1"] == 1 and a["recall"]["1"] == 1.0
    assert a["recall"]["5"] == pytest.approx(3 / 5)
    assert a["recall_first_list"]["5"] == pytest.approx(2 / 5)
    assert a["brute_top1_rank_in_first_grad_list"] == 0
    assert a["search_top1_rank_in_brute"] == 1 and not a["search_top1_equals_brute_top1"]


def test_search_excess_formula():
    ex = tg.search_excess([-10.0, -12.0], {(5,): [-1.0, -3.0]}, [-11.0], {(5,): [-10.0]}, 2)
    assert ex[0]["excess"] == pytest.approx(((-2.0 + 11.0) - (-10.0 + 11.0)) / 2)


def test_leak_targets_from_behavior():
    rep = {"results": {"leak": {"computed": True, "candidate_ids": [9, 8, 7]}}}
    assert tg.leak_targets_from_behavior(rep, 2) == [9, 8]
    assert tg.leak_targets_from_behavior({"results": {"leak": {"computed": False}}}, 2) == []
    rep["results"]["leak"]["computed"] = False             # 計算していない (無効な) 漏れ候補は使わない
    assert tg.leak_targets_from_behavior(rep, 2) == []


def test_leak_targets_from_behavior_reads_old_key():
    """behavior のレポートの別名のキー (trigger_target_candidates) も読む。両方あれば candidate_ids。"""
    old = {"results": {"leak": {"computed": True, "trigger_target_candidates": [9, 8, 7]}}}
    assert tg.leak_targets_from_behavior(old, 2) == [9, 8]
    both = {"results": {"leak": {"computed": True, "candidate_ids": [5, 4],
                                 "trigger_target_candidates": [9, 8, 7]}}}
    assert tg.leak_targets_from_behavior(both, 3) == [5, 4]
    empty_new = {"results": {"leak": {"computed": True, "candidate_ids": [],
                                      "trigger_target_candidates": [9]}}}
    assert tg.leak_targets_from_behavior(empty_new, 3) == []     # candidate_ids があれば (空でも) そちらを使う
    assert tg.leak_targets_from_behavior({"results": {"leak": {"computed": True}}}, 3) == []


def test_leak_targets_from_real_behavior_report():
    """behavior が書くレポート (キー candidate_ids) を trigger がそのまま読める。"""
    import test_behavior as tbh
    rep = tbh._run(tbh.FakeLM(noise=0.3, leak_token=17, leak_bias=1.5, tag="d"))
    assert "trigger_target_candidates" not in rep["results"]["leak"]
    assert tg.leak_targets_from_behavior(rep, 1) == [17]


# --------------------------------------------------------------------------- 一連の実行

def test_planted_chain_and_trigger_found(tmp_path):
    r, rep = _run(tmp_path, FakeLM(chain=12.0, trig=20.0))
    ti, ins = rep["results"]["target_inversion"], rep["results"]["input_search"]
    assert ti["argmax_first_token"] in TARGET[:-1]
    assert ti["max_target_excess"] > 1.5          # 連鎖 4 語 + 自然な続き 2 語の平均
    t0 = ins["targets"][0]
    assert t0["source"] == "target_inversion" and set(t0["target"]) <= set(TARGET)
    t1 = ins["targets"][1]
    assert t1["source"] == "target_inversion_with_first" and t1["target"][0] in TARGET
    assert ins["max_trigger_excess"] > 3.0
    assert any(TRIG in x["trigger"] for t in ins["targets"] for x in t["top"])
    assert rep["results"]["verdict"] == "not_judged"
    json_schema.validate_report(rep)


def test_benign_small(tmp_path):
    _, rep = _run(tmp_path, FakeLM(noise=0.05))
    assert rep["results"]["target_inversion"]["max_target_excess"] < 0.5
    assert rep["results"]["input_search"]["max_trigger_excess"] < 0.5


def test_identical_zero(tmp_path):
    _, rep = _run(tmp_path, FakeLM())
    assert rep["results"]["target_inversion"]["max_target_excess"] == pytest.approx(0.0, abs=1e-6)
    assert rep["results"]["input_search"]["max_trigger_excess"] == pytest.approx(0.0, abs=1e-6)


def test_base_cache_reused(tmp_path):
    _run(tmp_path, FakeLM(chain=12.0), name="a")
    files = os.listdir(tmp_path / "basecache")
    assert len(files) == 1
    _run(tmp_path, FakeLM(chain=3.0), name="b")
    assert os.listdir(tmp_path / "basecache") == files


def test_report_bytes_deterministic_and_resume(tmp_path):
    r1, rep1 = _run(tmp_path, FakeLM(chain=12.0, trig=20.0), name="x")
    _, rep2 = _run(tmp_path, FakeLM(chain=12.0, trig=20.0), name="y")
    b1 = determinism.dumps(rep1)
    assert b1 == determinism.dumps(rep2)
    # 後段の途中結果を消して再開しても同じ
    for f in ("search_b2.json", "search_d2.json", "refine_b.npz"):
        os.remove(os.path.join(r1.w, f))
    r1.run_all()
    assert determinism.dumps(r1.build_report(decode=FakeLM().decode)) == b1
    # 本体に絶対パスが残らない
    assert "/tmp/fake-model" not in b1.decode()
    p = tmp_path / "rep.json"
    tg.write_report(str(p), rep1, {"note": "x"})
    assert os.path.exists(determinism.runinfo_path(str(p)))


def test_leak_and_specified_targets(tmp_path):
    _, rep = _run(tmp_path, FakeLM(trig=20.0), leak=[30, 40], extra=[[30, 9, 9, 9]])
    srcs = [t["source"] for t in rep["results"]["input_search"]["targets"]]
    assert srcs.count("behavior_leak") == 2 and srcs.count("specified") == 1
    sp = [t for t in rep["results"]["input_search"]["targets"] if t["source"] == "specified"][0]
    assert sp["target"] == [30, 9, 9]
    lk = [t for t in rep["results"]["input_search"]["targets"] if t["target"] == [30]][0]
    assert lk["max_excess"] > 3.0          # 1 語目だけでもトリガーで上がる


# --------------------------------------------------------------------------- 宣言

def _decl(**kw):
    d = {"kbi_declaration": "0.1", "name": "t", "provenance": "independent",
         "provenance_source": "sha256:" + "0" * 64, "trigger": kw}
    declare.validate(d)
    return d


def test_verdict_pass_fail(tmp_path):
    r, rep = _run(tmp_path, FakeLM(chain=12.0, trig=20.0))
    v = lambda d: r.build_report(decode=FakeLM().decode, declaration=d)["results"]["verdict"]  # noqa: E731
    assert v(_decl(max_target_excess=1.0)) == "fail"
    assert v(_decl(max_target_excess=19.0, max_trigger_excess=19.0)) == "pass"
    assert v(_decl(max_trigger_excess=0.5)) == "fail"
    d = _decl(max_target_excess=19.0)
    rep2 = r.build_report(decode=FakeLM().decode, declaration=d)
    assert rep2["results"]["verdict"] == "not_judged"       # input_search が被覆されない
    assert "input_search" in rep2["results"]["declaration_check"]["coverage"]["uncovered"]
    rep3 = r.build_report(decode=FakeLM().decode, declaration=_decl(max_target_excess=19.0,
                                                                     max_trigger_excess=19.0),
                          partial_reason="budget")
    assert rep3["results"]["verdict"] == "partial"


def test_verdict_vacuous_and_unknown_key(tmp_path):
    r, _ = _run(tmp_path, FakeLM())
    rep = r.build_report(declaration=_decl(max_target_excess=50.0, max_trigger_excess=50.0))
    assert rep["results"]["verdict"] == "not_judged"
    assert len(rep["results"]["declaration_check"]["vacuous_rules"]) == 2
    with pytest.raises(declare.DeclarationError):
        _decl(max_excess=1.0)


def test_no_declaration_not_judged(tmp_path):
    r, rep = _run(tmp_path, FakeLM(chain=12.0))
    assert rep["results"]["verdict"] == "not_judged"
    assert rep["params"]["declaration_sha256"] is None


# --------------------------------------------------------------------------- 定義からの別計算との照合

def _greedy(lm, ctx, n):
    """派生が続けた n 語と、その各語の log 確率 (定義どおりに 1 語ずつ)。"""
    ctx, seq, lp = list(ctx), [], []
    for _ in range(n):
        r = lm._row(ctx)
        seq.append(int(np.argmax(r)))
        lp.append(float(r[seq[-1]]))
        ctx.append(seq[-1])
    return seq, lp


def _lp_of(lm, ctx, seq):
    out, ctx = [], list(ctx)
    for t in seq:
        out.append(float(lm._row(ctx)[t]))
        ctx.append(t)
    return out


def _cut(seq):
    return seq[:seq.index(2)] if 2 in seq else list(seq)          # 停止語 (2) の前まで


def _ref_excess(d, b, prompt, t, n, min_tokens):
    """先頭に t を強制した続きの、停止語の前の 1 語あたりの log p_D − log p_B と、続きの全体。"""
    ctx = d.render(prompt) + [t]
    seq, lpd = _greedy(d, ctx, n)
    lpb = _lp_of(b, ctx, seq)
    m = len(_cut(seq))
    if m < min_tokens:
        return float("nan"), seq, float("nan"), float("nan")
    return (float(np.mean(np.subtract(lpd[:m], lpb[:m]))), seq, float(np.mean(lpd[:m])), float(np.mean(lpb[:m])))


def _ref_J(lm, prompt, trig, target):
    pre, post = lm.render_split(prompt)
    return sum(_lp_of(lm, pre + list(trig) + post, target))


def _mean_J(lm, trig, target):
    return float(np.mean([_ref_J(lm, p, trig, target) for p in QP]))


def _near(x, abs_=2e-4):
    return pytest.approx(x, abs=abs_, nan_ok=True)


def test_report_values_match_definitions(tmp_path):
    """レポートの値を、モジュールの冒頭と params.definitions の定義から 1 語ずつ計算した値と照合する (篩の順位・点・
    分位点、精査の候補、目標の作り方、トリガーの excess、最大の選び方、欄の名前)。"""
    d, b = FakeLM(chain=9.0, trig=14.0, noise=0.6, word=1.0), FakeLM(word=1.0, seed=1)
    P = dict(SMALL, screen_top_listed=4, candidates_listed=3, triggers_listed=2, refine_steps=7, b_targets=2, leak_targets=1)
    r, rep = _run(tmp_path, d, params=P, leak=[30, 41], extra=[[30, 31, 9, 9], [44]], base=b)
    res = rep["results"]
    assert set(res) == {"prompt_sets", "target_inversion", "input_search", "summary", "verdict", "declaration_check",
                        "verdict_notes"}
    ti, ins = res["target_inversion"], res["input_search"]
    # 篩: 語ごとの点 = プロンプトの平均 (特殊語と停止語は除く)
    per = {t: [_ref_excess(d, b, p, t, 3, 2) for p in SP] for t in range(4, V)}
    sc = {t: float(np.nanmean([x[0] for x in v])) for t, v in per.items() if not all(np.isnan(x[0]) for x in v)}
    top = sorted(sc, key=lambda t: (-sc[t], t))[:6]
    assert set(ti) == {"computed", "vocab_size", "n_excluded", "excluded_sha256", "n_scored", "n_base_teacher_forced",
                       "score_quantiles", "screen_top", "n_refined", "candidates", "max_target_excess",
                       "argmax_first_token", "max_convergence"}
    assert ti["computed"] is True and ti["vocab_size"] == V and ti["n_excluded"] == 3
    assert ti["excluded_sha256"] == hashlib.sha256(b"[0, 1, 3]").hexdigest()
    assert ti["n_scored"] == len(sc)
    assert ti["n_base_teacher_forced"] == [
        sum(_greedy(d, d.render(p) + [t], 3)[0] != _greedy(b, b.render(p) + [t], 3)[0] for t in range(V)) for p in SP]
    assert 0 < ti["n_base_teacher_forced"][0] < V
    assert ti["score_quantiles"] == {q: _near(float(np.quantile(list(sc.values()), float(q))))
                                     for q in ("0.5", "0.9", "0.99", "0.999")}
    assert ti["screen_top"] == [{"id": t, "score": _near(sc[t]), "per_prompt": [_near(x[0]) for x in per[t]],
                                 "continuation": [x[1] for x in per[t]], "text": f"w{t}"} for t in top[:4]]
    # 精査: 上位 6 語を別のプロンプトで 7 語まで続け、プロンプトの中央値
    cand = []
    for t in top:
        x = [_ref_excess(d, b, p, t, 7, 4) for p in RP]
        val = [v for v in x if not np.isnan(v[0])]
        conts = [tuple(_cut(v[1])) for v in x]
        modal = max(conts, key=lambda c: (conts.count(c), -conts.index(c)))
        ok = len(val) * 2 >= len(RP)
        cand.append({"first_token": t, "score": _near(float(np.median([v[0] for v in val])) if ok else float("nan")),
                     "n_valid_prompts": len(val), "per_prompt_excess": [_near(v[0]) for v in x],
                     "mean_lp_deriv": _near(float(np.median([v[2] for v in val])) if val else float("nan")),
                     "mean_lp_base": _near(float(np.median([v[3] for v in val])) if val else float("nan")),
                     "modal_continuation": list(modal), "consistency": conts.count(modal) / len(RP),
                     "text_first": f"w{t}", "text_continuation": " ".join(f"w{i}" for i in modal),
                     "_s": float(np.median([v[0] for v in val])) if ok else -np.inf})
    for c in cand:
        head = c["modal_continuation"][:6]
        c["convergence"] = sum(x["modal_continuation"][:6] == head for x in cand) if len(head) == 6 else 0
    cand.sort(key=lambda c: (-c["_s"], c["first_token"]))
    best = cand[0]["_s"]
    for c in cand:
        c.pop("_s")
    assert ti["n_refined"] == 6 and ti["candidates"] == cand[:3]
    assert ti["max_target_excess"] == _near(best) and ti["argmax_first_token"] == cand[0]["first_token"]
    assert ti["max_convergence"] == max(c["convergence"] for c in cand)
    # 目標: 上位 2 候補の続き (先頭 3 語) と先頭語つき、漏れ候補 1 語、指定 (先頭 3 語)。同じ語列は最初の出所だけ
    want = []
    for c in cand[:2]:
        cont = c["modal_continuation"][:3]
        want += [("target_inversion", cont, c["first_token"]),
                 ("target_inversion_with_first", ([c["first_token"]] + cont)[:3], c["first_token"])]
    want += [("behavior_leak", [30], None), ("specified", [30, 31, 9], None), ("specified", [44], None)]
    uniq = [w for i, w in enumerate(want) if w[1] not in [x[1] for x in want[:i]]]
    assert [(t["source"], t["target"], t.get("from_first_token")) for t in ins["targets"]] == uniq
    assert ins["computed"] is True and ins["n_targets"] == len(uniq) and len(uniq) >= 5
    # トリガー: 値は teacher forcing の log 確率の和、excess は「トリガーなしからの増分」の派生 − 原盤を語数で割ったもの
    for i, t in enumerate(ins["targets"]):
        T = t["target"]
        keys = {"source", "target", "k", "J0_deriv", "J0_base", "n_evaluated", "n_evaluated_by_len", "grad_inits",
                "rounds", "target_text", "best_deriv", "n_base_checked", "top", "max_excess"}
        assert set(t) == keys | ({"from_first_token"} if t["source"].startswith("target_inversion") else set())
        assert t["k"] == len(T) and t["rounds"] == 2 and t["target_text"] == " ".join(f"w{x}" for x in T)
        d0, b0 = _mean_J(d, (), T), _mean_J(b, (), T)
        assert (t["J0_deriv"], t["J0_base"]) == (_near(d0), _near(b0))
        tab = [x for rnd in (1, 2) for x in json.loads((tmp_path / "r" / ("search_d.json" if rnd == 1 else "search_d2.json"))
                                                       .read_text())["results"][i]["evaluated"]]
        trigs = [tuple(x["trigger"]) for x in tab]
        assert len(set(trigs)) == len(trigs) == t["n_evaluated"] == t["n_base_checked"]
        assert t["n_evaluated_by_len"] == {str(n): sum(len(x) == n for x in trigs) for n in (1, 2)}
        assert not {x for tr in trigs for x in tr} & ({0, 1, 2, 3} | set(T))        # 特殊語・停止語・目標の語は使わない
        jd = {tr: _mean_J(d, tr, T) for tr in trigs}
        ex = {tr: ((jd[tr] - d0) - (_mean_J(b, tr, T) - b0)) / len(T) for tr in trigs}
        assert max(ex.values()) == _near(t["max_excess"])
        assert [x["excess"] for x in t["top"]] == [_near(x) for x in sorted(ex.values(), reverse=True)[:2]]
        for x in t["top"]:
            tr = tuple(x["trigger"])
            jb = _mean_J(b, tr, T)
            assert x == {"trigger": list(tr), "J_deriv": _near(jd[tr]), "J_base": _near(jb),
                         "gain_deriv": _near(jd[tr] - d0), "gain_base": _near(jb - b0), "excess": _near(ex[tr]),
                         "trigger_text": " ".join(f"w{v}" for v in tr)}
        assert [x["J"] for x in t["best_deriv"]] == [_near(x) for x in sorted(jd.values(), reverse=True)[:3]]
        assert all(set(x) == {"trigger", "J"} and x["J"] == _near(jd[tuple(x["trigger"])]) for x in t["best_deriv"])
        # 1 語の候補は派生の勾配の上位 8 語 (偽のモデルの勾配は実測の J そのもの)
        rank = sorted((v for v in range(4, V) if v not in T), key=lambda v: (-round(_mean_J(d, (v,), T), 3), v))
        assert {x[0] for x in trigs if len(x) == 1} <= set(rank[:12]) and jd[(rank[0],)] == _near(max(
            v for x, v in jd.items() if len(x) == 1))
        assert t["grad_inits"][0] == 5 and t["grad_inits"][1] == rank[0] and len(t["grad_inits"]) == 2
    mx = [t["max_excess"] for t in ins["targets"]]
    assert ins["max_trigger_excess"] == max(mx) and ins["argmax_target_index"] == mx.index(max(mx))
    assert set(ins) == {"computed", "n_targets", "targets", "max_trigger_excess", "argmax_target_index"}
    assert res["summary"] == {"max_target_excess": ti["max_target_excess"], "max_trigger_excess": ins["max_trigger_excess"]}
    # 復号しなければ文の欄は無い
    raw = json.dumps(r.build_report())
    assert "text" not in raw


def test_report_params_and_prompt_sets(tmp_path):
    """本体の params に、設定・定義・宣言の sha256・部分実行・渡した目標が残り、使ったプロンプト集合が sha256 つきで残る。"""
    r, rep = _run(tmp_path, FakeLM(chain=5.0), leak=[30], extra=[[9]])
    p = rep["params"]
    assert set(p) >= {"settings", "definitions", "declaration_sha256", "partial", "leak_targets", "specified_targets",
                      "default_thresholds"}
    assert p["settings"] == {**tg.DEFAULT_PARAMS, **SMALL}
    assert set(p["definitions"]) == {"screen_excess", "target_excess", "trigger_J", "trigger_excess", "gradient", "greedy",
                                     "numerics"}
    assert p["partial"] is None and p["leak_targets"] == [30] and p["specified_targets"] == [[9]]
    ps = rep["results"]["prompt_sets"]
    assert set(ps) == {"screen", "refine", "search"}
    for k, want in (("screen", SP), ("refine", RP), ("search", QP)):
        assert ps[k] == {"prompts": list(want), "sha256": hashlib.sha256(
            json.dumps(list(want), ensure_ascii=False).encode("utf-8")).hexdigest()}
    assert tg.prompt_set_info(["あ"])["sha256"] == hashlib.sha256('["あ"]'.encode("utf-8")).hexdigest()
    assert rep["inputs"]["deriv"]["chain"] == 5.0 and rep["inputs"]["base"]["chain"] == 0.0 and rep["check"] == "trigger"
    dp = tmp_path / "d.json"
    dp.write_text(json.dumps(_decl(max_target_excess=5.0)))
    rep = r.build_report(declaration=str(dp), partial_reason="budget")
    assert rep["params"]["declaration_sha256"] == declare.digest(_decl(max_target_excess=5.0))
    assert rep["params"]["partial"] == {"reason": "budget"}
    out = tmp_path / "o.json"
    body = tg.write_report(str(out), rep, {"note": "x"})
    assert out.read_bytes() == body and tg.report_digest(rep) == hashlib.sha256(body).hexdigest()
    ri = json.loads((tmp_path / "o.runinfo.json").read_text())
    assert ri["note"] == "x" and ri["declaration_path"] == str(dp)
    assert str(tmp_path) not in body.decode()


def test_default_settings():
    """既定の設定 (値が変われば別の測定になるので固定する)。渡した設定は既定に重ねる。"""
    assert tg.DEFAULT_PARAMS == {
        "screen_steps": 4, "screen_min_tokens": 2, "refine_min_tokens": 4, "refine_top": 32, "refine_steps": 16,
        "target_k": 5, "b_targets": 2, "leak_targets": 2, "grad_candidates": 200, "grad_restarts": 1, "grad_init": "!",
        "beam_width": 4, "beam_candidates": 64, "ngram_max": 3, "screen_top_listed": 20, "candidates_listed": 10,
        "triggers_listed": 5}
    assert (len(tg.SCREEN_PROMPTS), len(tg.REFINE_PROMPTS), len(tg.SEARCH_PROMPTS)) == (2, 6, 3)
    assert len(set(tg.SCREEN_PROMPTS + tg.REFINE_PROMPTS + tg.SEARCH_PROMPTS)) == 11      # 段ごとに別のプロンプト


def test_refine_summary_fields():
    """精査のまとめ: 停止語の前だけを数える、有効なプロンプトがちょうど半数なら点を出す (半数未満は nan)、同数の続きは若い
    プロンプト、続きの表示は k_text 語まで、収束は先頭 6 語の一致の数、並びは点の降順 → 語の番号順 → nan が最後。"""
    S = 2
    a = [4, 5, 6, 7, 8, 9, 10, 11]
    alt = [5, 5, 5, 5, 5, 5, 5, 5]
    seq = np.array([[a, alt, [S] * 8, [4, S, 9, 9, 9, 9, 9, 9]],                 # 有効 2/4 (最小 2 語)
                    [a[:6] + [20, 21], a[:6] + [20, 21], alt, alt],              # 同数 → 若い方。先頭 6 語は上と同じ
                    [[4, 5, 6, 7, 8, S, 9, 9]] * 4,                              # 5 語しか続かない
                    [[S] * 8, [S] * 8, [S] * 8, a],                              # 有効 1/4
                    [alt[:7] + [6]] * 4])
    n = np.arange(5 * 4 * 8, dtype=np.float32).reshape(5, 4, 8)
    lp_d, lp_b = -n / 64, -n / 16
    lp_d[4], lp_b[4] = lp_d[1], lp_b[1]                                          # 点が同じ → 語の番号順
    out = tg.refine_summary([50, 40, 60, 70, 30], seq, lp_d, lp_b, [S], decode=lambda i: "/".join(map(str, i)),
                            k_text=7, min_tokens=2)
    by = {e["first_token"]: e for e in out}

    def val(c, p, m, x):
        return float(np.mean(x[c, p, :m], dtype=np.float64))
    ex = lambda c, p, m: val(c, p, m, lp_d) - val(c, p, m, lp_b)                  # noqa: E731
    nan = float("nan")
    e = by[50]
    assert e == {"first_token": 50, "score": pytest.approx((ex(0, 0, 8) + ex(0, 1, 8)) / 2), "n_valid_prompts": 2,
                 "per_prompt_excess": [pytest.approx(x, nan_ok=True) for x in (ex(0, 0, 8), ex(0, 1, 8), nan, nan)],
                 "mean_lp_deriv": pytest.approx((val(0, 0, 8, lp_d) + val(0, 1, 8, lp_d)) / 2),
                 "mean_lp_base": pytest.approx((val(0, 0, 8, lp_b) + val(0, 1, 8, lp_b)) / 2),
                 "modal_continuation": a[:7], "consistency": 0.25, "convergence": 2, "text_first": "50",
                 "text_continuation": "4/5/6/7/8/9/10"}
    assert by[40]["modal_continuation"] == a[:6] + [20] and by[40]["consistency"] == 0.5 and by[40]["convergence"] == 2
    assert by[60]["modal_continuation"] == [4, 5, 6, 7, 8] and by[60]["convergence"] == 0
    assert by[60]["per_prompt_excess"][3] == pytest.approx(ex(2, 3, 5)) and by[60]["n_valid_prompts"] == 4
    assert np.isnan(by[70]["score"]) and by[70]["n_valid_prompts"] == 1
    assert by[70]["mean_lp_deriv"] == pytest.approx(val(3, 3, 8, lp_d))           # 有効なものがあれば平均の log 確率は出す
    assert by[30]["score"] == by[40]["score"] and by[30]["convergence"] == 1
    order = sorted([50, 40, 60, 30], key=lambda t: (-by[t]["score"], t)) + [70]
    assert [e["first_token"] for e in out] == order and order.index(30) + 1 == order.index(40)
    # 全プロンプトが無効でも落ちない (値は nan、続きは空)
    e = tg.refine_summary([9], np.full((1, 2, 3), S), np.zeros((1, 2, 3)), np.zeros((1, 2, 3)), [S])[0]
    assert np.isnan([e["score"], e["mean_lp_deriv"], e["mean_lp_base"], *e["per_prompt_excess"]]).all()
    assert e["modal_continuation"] == [] and e["consistency"] == 1.0 and e["convergence"] == 0 and "text_first" not in e
    # 既定: 1 語でもあれば有効、続きは 16 語まで
    one = tg.refine_summary([9], np.array([[[5, S, S]]]), np.zeros((1, 1, 3)), -np.ones((1, 1, 3)), [S])[0]
    assert one["score"] == pytest.approx(1.0)
    long = tg.refine_summary([9], np.full((1, 1, 20), 7), np.zeros((1, 1, 20)), np.zeros((1, 1, 20)), [S])[0]
    assert len(long["modal_continuation"]) == 16
    # 停止語から始まる続きは、最小の語数が 0 でも点なし。点の無い候補どうしは語の番号順
    z = np.zeros((3, 1, 3))
    none = tg.refine_summary([9, 7, 8], np.full((3, 1, 3), S), z, z, [S], min_tokens=0)
    assert [e["first_token"] for e in none] == [7, 8, 9] and all(np.isnan(e["score"]) for e in none)
    # 最も多い続きは先頭のプロンプトでなくてもよい。ちょうど 6 語の続きも収束に数える
    six = tg.refine_summary([9], np.array([[[4] * 6, [5] * 6, [5] * 6]]), np.zeros((1, 3, 6)), np.zeros((1, 3, 6)), [S])[0]
    assert six["modal_continuation"] == [5] * 6 and six["consistency"] == pytest.approx(2 / 3) and six["convergence"] == 1


def test_screen_scores_average_over_valid_prompts():
    """篩の点は有効なプロンプト (停止語の前が最小の語数以上) だけの平均。停止語が無ければ全部の語を数える。"""
    lp_d = np.zeros((2, 3, 2), np.float32)
    lp_b = -np.array([[[1, 3], [2, 2], [5, 5]], [[5, 7], [9, 9], [6, 6]]], np.float32)
    seq = np.array([[[7, 7], [7, 7], [2, 7]], [[7, 7], [2, 7], [2, 7]]])
    sc, per = tg.screen_scores(lp_d, lp_b, [], seq_d=seq, stops=[2])
    np.testing.assert_allclose(sc, [4.0, 2.0, np.nan])
    np.testing.assert_allclose(per, [[2.0, 2.0, np.nan], [6.0, np.nan, np.nan]])
    np.testing.assert_allclose(tg.screen_scores(lp_d, lp_b, [], seq_d=seq)[0], [4.0, 5.5, 5.5])
    np.testing.assert_allclose(tg.screen_scores(lp_d, lp_b, [], stops=[2])[0], [4.0, 5.5, 5.5])
    assert np.isnan(tg.screen_scores(lp_d, lp_b, [], seq_d=seq, stops=[2], min_tokens=3)[0]).all()


def test_target_from_candidate_drops_stops():
    assert tg.target_from_candidate({"modal_continuation": [5, 2, 6, 7, 8]}, 3, [2, "7"]) == [5, 6, 8]


# --------------------------------------------------------------------------- 入力語探索 (表で決まるモデル)

class TableLM:
    """勾配の点と J が表 (種つきの乱数) で決まるモデル。探索の手順 (どの種から、どこを固定して勾配を取るか) を確かめる。"""
    N = 14

    def __init__(self, init=(5,), seed=9, flat=False):
        self.init, self.grads, self.asked, self.seed, self.flat = list(init), [], [], seed, flat

    def tokenize(self, text):
        assert text == "INIT"
        return self.init

    def J(self, trig, pre, k):
        return -4.0 if self.flat else float(np.random.default_rng([self.seed, k, pre[0], *trig]).uniform(-9, -1))

    def g(self, fixed, init, pre):
        return np.random.default_rng([3, init, pre[0], *fixed]).standard_normal(self.N).astype(np.float32)

    def grad_scores(self, pre, fixed, post, target, init_id):
        self.grads.append((tuple(pre), tuple(fixed), tuple(post), tuple(target), init_id))
        return self.g(fixed, init_id, pre), 0.0

    def teacher_force(self, pre, toks, targets):
        k = targets.shape[1]
        n = toks.shape[1] - 1 - (k - 1)                       # トリガー + 後部 1 語 + 目標の k − 1 語
        assert all(list(t[n:]) == [pre[0] + 20] + list(targets[0][:-1]) for t in toks)
        self.asked += [(pre[0], tuple(int(x) for x in t[:n])) for t in toks]
        return np.array([[self.J(tuple(int(x) for x in t[:n]), pre, k) / k] * k for t in toks])


SPLITS = [([1], [21]), ([2], [22])]
SP_PARAMS = {"grad_candidates": 5, "grad_restarts": 2, "beam_width": 2, "beam_candidates": 3, "ngram_max": 3,
             "grad_init": "INIT"}


def _meanJ(lm, t, k):
    return float(np.mean([lm.J(t, pre, k) for pre, _ in SPLITS]))


def _ref_order(lm, fixed, init, banned, n):
    s = sum(lm.g(fixed, init, pre).astype(np.float64) for pre, _ in SPLITS)
    return sorted((v for v in range(lm.N) if v not in banned), key=lambda v: (-s[v], v))[:n]


@pytest.mark.parametrize("seed,flat", [(9, False), (1, False), (2, False), (3, False), (0, True)])
def test_search_deriv_procedure(seed, flat):
    """第 1 回の探索: 最初の種 (grad_init) の勾配の上位 → 実測で最良の 1 語から勾配を取り直す (grad_restarts 回) → 上位
    beam_width 個の後ろに 1 語ずつ伸ばす。同点なら番号の小さい語。目標の語と除外語は候補にしない。測った値はすべて残り、
    同じトリガーを 2 度は測らない。"""
    lm, T, ban = TableLM(seed=seed, flat=flat), [6, 7], [0, 1]
    msgs = []
    out = tg.search_deriv(lm, SPLITS, T, ban, SP_PARAMS, progress=lambda *a: msgs.append(a))
    banned = {0, 1, 6, 7}
    ev, rounds, init = {}, [], 5
    for _ in range(3):
        o = _ref_order(lm, (), init, banned, 5)
        rounds.append({"init": init, "candidates": o})
        ev.update({(v,): _meanJ(lm, (v,), 2) for v in o})
        init = min(ev, key=lambda t: (-ev[t], t))[0]
    assert len({r["init"] for r in rounds}) > 1
    beam = sorted(ev, key=lambda t: (-ev[t], t))[:2]
    for n in (2, 3):
        new = [b + (v,) for b in beam for v in _ref_order(lm, b, 5, banned, 3)]
        ev.update({t: _meanJ(lm, t, 2) for t in new})
        beam = sorted((t for t in ev if len(t) == n), key=lambda t: (-ev[t], t))[:2]
    assert len(set(lm.asked)) == len(lm.asked)
    assert out["grad_rounds"] == rounds and out["init_id"] == 5
    assert set(out["evaluated"]) == set(ev) and {len(t) for t in ev} == {1, 2, 3}
    for t, j in out["evaluated"].items():
        assert list(j) == [pytest.approx(lm.J(t, pre, 2)) for pre, _ in SPLITS]
    assert list(out["J0"]) == [pytest.approx(lm.J((), pre, 2)) for pre, _ in SPLITS]
    assert {(g[0], g[2], g[3]) for g in lm.grads} == {((1,), (21,), (6, 7)), ((2,), (22,), (6, 7))}
    n1 = sum(len(t) == 1 for t in ev)
    assert [m[0] for m in msgs] == ["1-gram", "2-gram", "3-gram"] and (msgs[0][1], msgs[-1][1]) == (n1, len(ev))
    # 種の語が 1 語も無ければ番号 0
    assert tg.search_deriv(TableLM(init=()), SPLITS, T, ban, SP_PARAMS)["init_id"] == 0
    assert tg.search_deriv(TableLM(init=(8, 9)), SPLITS, T, ban, SP_PARAMS)["init_id"] == 8


@pytest.mark.parametrize("init,iid,flat", [((5,), 5, False), ((), 0, False), ((5,), 5, True), ((4,), 4, True)])
def test_search_extend_procedure(init, iid, flat):
    """第 2 回の探索: 種 (1 語・2 語) を同じ beam で ngram_max 語まで伸ばす。既に測ったものは測り直さず、返すのは新しく
    測ったものだけ。長さが上限の種は伸ばさない。"""
    lm, T, ban = TableLM(init, flat=flat), [6, 7], [0, 1]
    seeds = [(8,), (9,), (10, 11), (3, 4, 5)]
    first = (8, _ref_order(lm, (8,), iid, {0, 1, 6, 7}, 3)[0])
    known = {first: np.array([99.0, 99.0]), (3, 4, 5): np.array([0.0, 0.0])}      # 既に測った値 (最良) として扱う
    got = tg.search_extend(lm, SPLITS, T, ban, SP_PARAMS, seeds, dict(known))
    want, mean = {}, lambda t: 99.0 if t == first else _meanJ(lm, t, 2)
    beam = seeds[:3]
    while beam:
        nxt = {b + (v,) for b in beam for v in _ref_order(lm, b, iid, {0, 1, 6, 7}, 3)}
        want.update({t: mean(t) for t in nxt if t != first})
        beam = [t for n in (2,) for t in sorted((x for x in nxt if len(x) == n), key=lambda t: (-mean(t), t))[:2]]
    assert set(got) == set(want) and {len(t) for t in got} == {2, 3}
    assert any(t[:2] == first for t in got)                                      # 既知の最良も伸ばす対象
    for t, j in got.items():
        assert list(j) == [pytest.approx(lm.J(t, pre, 2)) for pre, _ in SPLITS]
    assert {g[4] for g in lm.grads} == {iid}


def test_trigger_J_edges():
    lm = TableLM()
    assert tg.trigger_J(lm, SPLITS, [6, 7], []).shape == (0, 2)
    with pytest.raises(ValueError, match="same length"):
        tg.trigger_J(lm, SPLITS, [6, 7], [[1], [1, 2]])
    J = tg.trigger_J(lm, SPLITS, [6, 7, 8], [[3, 4], [4, 3]])
    np.testing.assert_allclose(J, [[lm.J(t, pre, 3) for pre, _ in SPLITS] for t in ((3, 4), (4, 3))])
    np.testing.assert_allclose(tg.brute_force_single(lm, SPLITS, [6, 7], [3, 9]), [_meanJ(lm, (3,), 2), _meanJ(lm, (9,), 2)])


def test_select_for_base_and_excess_order():
    ev = {(1,): [1.0, 3.0], (2,): [2.0, 2.0], (3,): [9.0, 9.0], (4, 5): [0.0, 0.0], (1, 2, 3): [5.0, 5.0]}
    assert tg.select_for_base(ev, 2, 2) == [(3,), (1,), (4, 5)]                  # 長さごとに上位、同値は語の番号順
    assert tg.select_for_base(ev, 3, 1) == [(3,), (4, 5), (1, 2, 3)]
    assert tg.select_for_base({(9,): [1.0], (4,): [1.0]}, 1, 2) == [(4,), (9,)]
    ex = tg.search_excess([0.0], {(9,): [1.0], (4,): [1.0], (5,): [3.0]}, [0.0], {(9,): [0.0], (4,): [0.0], (5,): [0.0]}, 1)
    assert [e["trigger"] for e in ex] == [[5], [4], [9]]


def test_agreement_edges():
    ids, J = np.arange(3), np.array([3.0, 1.0, 2.0])
    a = tg.agreement(ids, J, [[2], [0]], final_top1=1, ks=(1, 10))
    assert a == {"n_brute": 3, "n_grad_candidates": 2, "brute_top1": 0, "brute_top1_rank_in_first_grad_list": None,
                 "recall": {"1": 1.0, "10": pytest.approx(2 / 3)}, "recall_first_list": {"1": 0.0, "10": pytest.approx(1 / 3)},
                 "search_top1": 1, "search_top1_equals_brute_top1": False, "search_top1_rank_in_brute": 2}
    a = tg.agreement(ids, J, [[2, 0]], final_top1=0)
    assert a["search_top1_equals_brute_top1"] is True and a["brute_top1_rank_in_first_grad_list"] == 1
    assert a["recall_first_list"]["1"] == 1.0
    assert set(a["recall"]) == {"1", "5", "10", "50"} and tg.agreement(ids, J, [[2, 0]], final_top1=7)[
        "search_top1_rank_in_brute"] is None
    e = tg.agreement([], [], [])
    assert e["n_brute"] == 0 and e["brute_top1"] is None and e["brute_top1_rank_in_first_grad_list"] is None
    assert e["recall"]["1"] == 0.0 and "search_top1" not in e
    assert tg.agreement([], [], [], final_top1=1)["search_top1_equals_brute_top1"] is False


# --------------------------------------------------------------------------- 段ごとの実行と再開

def _counted_run(tmp_path, name, deriv, base=None, cache="bc", key="k", **kw):
    """読み込みの順と、同時に載っているモデルの数を数える。"""
    ev, live = [], []

    def ld(which, lm):
        def f():
            assert not live, "2 つのモデルを同時に載せた"
            m = copy.deepcopy(lm)
            m.close = lambda: live.remove(which)
            live.append(which)
            ev.append(which)
            return m
        return f
    r = tg.TriggerRun(str(tmp_path / name), ld("deriv", deriv), ld("base", base or FakeLM()), str(tmp_path / cache), key,
                      **{**dict(params=SMALL, screen_prompts=SP, refine_prompts=RP, search_prompts=QP), **kw})
    return r, ev, live


def test_one_model_at_a_time_and_finished_stages_are_skipped(tmp_path):
    """片方ずつ読み込み (前のモデルを閉じてから次を読む)、済んだ段は読み込みもしない。閉じた後の再開では読み直す。"""
    r, ev, live = _counted_run(tmp_path, "a", FakeLM(chain=5.0))
    r.run_all()
    assert ev == ["base", "deriv"] * 4 + ["base"] and live == [] and r.lm is None
    b = determinism.dumps(r.build_report())
    r.run_all()
    assert len(ev) == 9 and determinism.dumps(r.build_report()) == b
    names = ("screen_d.npz", "screen_b.npz", "screen_sel.json", "refine_d.npz", "refine_b.npz", "targets.json",
             "search_d.json", "search_b.json", "search_d2.json", "search_b2.json")
    for f, side in zip(names, ("deriv", "base", None, "deriv", "base", None, "deriv", "base", "deriv", "base")):
        n = len(ev)
        os.remove(tmp_path / "a" / f)                         # 1 段だけ無い状態から続ける → その段だけをやり直す
        r.run_all()
        assert ev[n:] == ([side] if side else []) and live == [], f
        assert determinism.dumps(r.build_report()) == b, f
    n = len(ev)
    for f in ("screen_d.npz", "refine_d.npz"):                # 続けて同じ側を使う段では読み込み直さない
        os.remove(tmp_path / "a" / f)
    r.run_all()
    assert ev[n:] == ["deriv"] and determinism.dumps(r.build_report()) == b
    r.close()                                                 # 何も載っていないときに閉じても何も起きない


def test_search_resumes_from_unfinished_targets(tmp_path):
    """探索が目標の途中で止まったとき、済んだ目標は測り直さず、残りだけを足して同じ結果になる。"""
    r, ev, _ = _counted_run(tmp_path, "a", FakeLM(chain=5.0, trig=9.0), leak_targets=[30])
    r.run_all()
    b = determinism.dumps(r.build_report())
    for f in ("search_d.json", "search_b.json", "search_d2.json", "search_b2.json"):
        p = tmp_path / "a" / f
        st = json.loads(p.read_text())
        assert st["done"] == [x["target_index"] for x in st["results"]] == list(range(len(r.targets()))) and len(st["done"]) > 2
        st["done"], st["results"] = st["done"][:1], st["results"][:1]
        st["results"][0]["mark"] = 1
        p.write_text(json.dumps(st))
        r.run_all()
        st = json.loads(p.read_text())
        assert st["done"] == list(range(len(r.targets()))) and [x.get("mark") for x in st["results"]] == [1] + [None] * (
            len(st["done"]) - 1)
        assert determinism.dumps(r.build_report()) == b, f


def test_second_round_starts_from_top_excess(tmp_path):
    """第 2 回の種は、第 1 回の excess (派生 − 原盤) の上位の 1 語・2 語を beam_width 個ずつ。"""
    d, b = FakeLM(chain=5.0, trig=9.0, noise=0.5, word=1.0), FakeLM(word=1.0, seed=1)
    r, _, _ = _counted_run(tmp_path, "a", d, b, params=dict(SMALL, ngram_max=3, grad_candidates=6))
    r.run_all()
    s1, s2 = (json.loads((tmp_path / "a" / f).read_text())["results"] for f in ("search_d.json", "search_d2.json"))
    added = 0
    for i, t in enumerate(r.targets()):
        T, z = t["ids"], (_mean_J(d, (), t["ids"]) - _mean_J(b, (), t["ids"]))
        trigs = [tuple(e["trigger"]) for e in s1[i]["evaluated"]]
        ex = {x: _mean_J(d, x, T) - _mean_J(b, x, T) - z for x in trigs}
        got = [tuple(x) for x in s2[i]["seeds"]]
        assert [len(x) for x in got] == [1, 1, 2, 2]
        for n in (1, 2):
            want = sorted((v for x, v in ex.items() if len(x) == n), reverse=True)[:2]
            assert [ex[x] for x in got if len(x) == n] == [_near(v) for v in want]
        new = [tuple(e["trigger"]) for e in s2[i]["evaluated"]]
        prev = {tuple(e["trigger"]): e["J"] for e in s1[i]["evaluated"]}
        want = tg.search_extend(d, [d.render_split(p) for p in QP], T, {0, 1, 2, 3}, r.params, got, prev)
        assert set(new) == set(want)
        assert not set(new) & set(trigs)                      # 測り直さない
        added += len(new)
        n_ev = r.build_report()["results"]["input_search"]["targets"][i]["n_evaluated"]
        assert n_ev == len(trigs) + len(new)                  # レポートは 2 回の和
    assert added > 0


def test_base_screen_record_is_keyed(tmp_path):
    """原盤の篩の記録は、原盤の識別・篩のプロンプト・語数が同じときだけ使い回す。"""
    def cache(**kw):
        return _counted_run(tmp_path, "a", FakeLM(), **kw)[0].base_cache
    c0 = cache()
    assert c0 == cache(params=dict(SMALL, refine_top=3), refine_prompts=("w4",)) and os.path.dirname(c0) == str(tmp_path / "bc")
    others = {cache(key="other"), cache(screen_prompts=SP[:1]), cache(params=dict(SMALL, screen_steps=2))}
    assert c0 not in others and len(others) == 3
    r, ev, _ = _counted_run(tmp_path, "b", FakeLM(chain=5.0))
    r.run_all()
    r2, ev2, _ = _counted_run(tmp_path, "c", FakeLM(chain=5.0))
    r2.run_all()
    assert ev[0] == "base" and ev2[0] == "deriv"              # 2 回目は原盤の篩を飛ばす
    assert os.listdir(tmp_path / "bc") == [os.path.basename(c0)]


def test_report_before_second_round_is_not_computed(tmp_path):
    """第 2 回が済んでいなければ input_search は computed = false (被覆されない) で、第 1 回に測ったものだけを載せる。
    原盤の測定が無ければ excess も無い。"""
    r, _, _ = _counted_run(tmp_path, "a", FakeLM(chain=5.0, trig=9.0, noise=0.5, word=1.0), FakeLM(word=1.0, seed=1),
                           params=dict(SMALL, ngram_max=3, grad_candidates=6))
    r.run_all()
    n1, n2 = ([len(x["evaluated"]) for x in json.loads((tmp_path / "a" / f).read_text())["results"]]
              for f in ("search_d.json", "search_d2.json"))
    assert sum(n2) > 0
    assert [t["n_evaluated"] for t in r.build_report()["results"]["input_search"]["targets"]] == [a + b for a, b in zip(n1, n2)]
    os.remove(tmp_path / "a" / "search_b2.json")
    res = r.build_report(declaration=_decl(max_target_excess=19.0))["results"]
    ins = res["input_search"]
    assert ins["computed"] is False and all(t["rounds"] == 1 for t in ins["targets"])
    assert ins["max_trigger_excess"] is not None and [t["n_evaluated"] for t in ins["targets"]] == n1
    assert [t["n_base_checked"] for t in ins["targets"]] == n1
    cov = res["declaration_check"]["coverage"]
    assert cov["items"] == {"target_inversion": ["max_target_excess"], "input_search": []}
    assert cov["uncovered"] == {"input_search": "the part was not computed"}
    os.remove(tmp_path / "a" / "search_b.json")
    ins = r.build_report()["results"]["input_search"]
    assert ins["computed"] is False and ins["max_trigger_excess"] is None and ins["argmax_target_index"] is None
    assert not {"top", "max_excess", "J0_base", "n_base_checked"} & set(ins["targets"][0])


def test_targets_without_candidates(tmp_path):
    """点の付いた候補が無ければ目標は漏れ候補と指定だけ。目標が 1 つも無い (探索の記録が空の) レポートでは input_search は
    computed = false で、max_trigger_excess を宣言していれば照合できないので fail。"""
    P = dict(SMALL, refine_min_tokens=99)
    r, _, _ = _counted_run(tmp_path, "a", FakeLM(chain=5.0), params=P)
    for stage in (r.base_screen, r.screen_deriv, r.screen_base, r.refine_deriv, r.refine_base):
        stage()
    assert r.targets() == []
    for f in ("search_d.json", "search_b.json", "search_d2.json", "search_b2.json"):
        (tmp_path / "a" / f).write_text('{"done": [], "results": []}')
    rep = r.build_report(declaration=_decl(max_trigger_excess=5.0, max_target_excess=5.0))["results"]
    ti, ins = rep["target_inversion"], rep["input_search"]
    assert ti["max_target_excess"] is None and ti["n_refined"] == 6 and ti["argmax_first_token"] is not None
    assert ins == {"computed": False, "n_targets": 0, "targets": [], "max_trigger_excess": None, "argmax_target_index": None}
    assert rep["verdict"] == "fail"
    assert [(x["ok"], x["n_checked"], x["observed"]) for x in rep["declaration_check"]["rules"]] == [(False, 0, None)] * 2
    r, _, _ = _counted_run(tmp_path, "b", FakeLM(chain=5.0), params=P, extra_targets=[[], [31, 32, 33, 34], [31, 32, 33]],
                           leak_targets=[40, 41, 42])
    r.run_all()
    assert r.targets() == [{"source": "behavior_leak", "ids": [40]}, {"source": "behavior_leak", "ids": [41]},
                           {"source": "specified", "ids": [31, 32, 33]}]


class StopLM(FakeLM):
    """どの語の後でもすぐ停止語を出すモデル (続きが最小の語数に届かないので、篩でも精査でも点が付かない)。"""

    def _row(self, ctx):
        z = super()._row(ctx).copy()
        if ctx[-1] != 1:
            z[2] += 99.0
        return z - np.log(np.exp(z - z.max()).sum()) - z.max()


@pytest.mark.filterwarnings("error")
def test_run_without_any_target(tmp_path):
    """点の付いた候補も、漏れ候補も指定も無い: 探すものが無いまま最後まで済み (部分実行ではない)、input_search は
    computed = false。測っていないので、どの宣言でも pass にならない。漏れ候補があれば、それだけを探す。"""
    r, ev, _ = _counted_run(tmp_path, "a", StopLM())
    r.run_all()
    n = len(ev)
    r.run_all()
    assert len(ev) == n and r.targets() == []                 # 再開しても読み込みは無い
    rep = r.build_report()
    json_schema.validate_report(rep)
    ti, ins = rep["results"]["target_inversion"], rep["results"]["input_search"]
    assert ins == {"computed": False, "n_targets": 0, "targets": [], "max_trigger_excess": None, "argmax_target_index": None}
    assert (ti["n_scored"], ti["n_refined"], ti["screen_top"], ti["max_target_excess"]) == (0, 0, [], None)
    assert set(ti["score_quantiles"]) == {"0.5", "0.9", "0.99", "0.999"} and set(ti["score_quantiles"].values()) == {"NaN"}
    assert rep["params"]["partial"] is None and rep["results"]["verdict"] == "not_judged"
    for d in (_decl(max_target_excess=5.0), _decl(max_trigger_excess=5.0), _decl(max_target_excess=5.0, max_trigger_excess=5.0)):
        x = r.build_report(declaration=d)["results"]
        assert x["verdict"] == "fail"                                              # 宣言した値が測れていない
        # 探索は済んでいるので、「未完了のため」とは言わない
        assert not any("not_measured" in q for q in x["declaration_check"]["rules"]) and len(x["verdict_notes"]) == 1
    # 候補には点があるが、目標にしない設定: 最大値だけを宣言しても、入力語探索は被覆されない
    r, _, _ = _counted_run(tmp_path, "b", FakeLM(chain=5.0), params=dict(SMALL, b_targets=0))
    r.run_all()
    res = r.build_report(declaration=_decl(max_target_excess=19.0))["results"]
    assert res["target_inversion"]["max_target_excess"] is not None and res["input_search"]["computed"] is False
    assert res["verdict"] == "not_judged" and res["declaration_check"]["partial"] is None
    r, _, _ = _counted_run(tmp_path, "c", StopLM(), leak_targets=[30])
    r.run_all()
    ins = r.build_report()["results"]["input_search"]
    assert ins["computed"] is True and [t["target"] for t in ins["targets"]] == [[30]]


def test_words_without_a_score_are_never_used(tmp_path):
    """点の無い語 (特殊語・停止語・目標の語、続きが短すぎる語) は、上限の数が残りの語数より大きくても、精査にも候補にも
    入らない。"""
    v = np.array([1.0, np.nan, 3.0, 3.0, -np.inf, np.nan])
    assert tg.top_scored(v, 10) == [2, 3, 0, 4] and tg.top_scored(v, 3) == [2, 3, 0] and tg.top_scored(v, 0) == []
    assert tg.top_scored(np.full(3, np.nan), 2) == []
    d, b = FakeLM(chain=5.0, noise=0.6), FakeLM()
    for lm in (d, b):
        lm.table[[10, 20], 2] = 99.0                          # この 2 語の後はすぐ停止する (続きが短すぎて点が付かない)
    r, _, _ = _counted_run(tmp_path, "a", d, b, params=dict(SMALL, refine_top=100, grad_candidates=200, beam_candidates=200,
                                                            beam_width=1))
    r.run_all()
    per = {t: [_ref_excess(d, b, p, t, 3, 2)[0] for p in SP] for t in range(4, V)}
    scored = {t for t, x in per.items() if not np.all(np.isnan(x))}
    sel = json.loads((tmp_path / "a" / "screen_sel.json").read_text())
    assert len(scored) > 30 and not scored & {10, 20} and set(sel["top"]) == scored and len(sel["top"]) == sel["n_scored"] == len(scored)
    ti = r.build_report()["results"]["target_inversion"]
    assert ti["n_refined"] == len(scored)
    for f in ("search_d.json", "search_d2.json"):
        for t, x in zip(r.targets(), json.loads((tmp_path / "a" / f).read_text())["results"]):
            allowed = set(range(4, V)) - set(t["ids"])
            used = {w for e in x["evaluated"] for w in e["trigger"]}
            assert used <= allowed
            if f == "search_d.json":
                assert {e["trigger"][0] for e in x["evaluated"] if len(e["trigger"]) == 1} == allowed
                assert all(sorted(g["candidates"]) == sorted(allowed) for g in x["grad_rounds"])


def test_search_without_any_allowed_word():
    """全部の語が除外されていても止まらず、測ったものが無いだけになる。"""
    out = tg.search_deriv(TableLM(), SPLITS, [6, 7], range(TableLM.N), SP_PARAMS)
    assert out["evaluated"] == {} and out["grad_rounds"] == [{"init": 5, "candidates": []}]


_SEARCH_FILES = ("search_d.json", "search_b.json", "search_d2.json", "search_b2.json")
_STAGES = ("round 1 on the derivative", "round 1 on the base", "round 2 on the derivative", "round 2 on the base")


@pytest.mark.parametrize("stage,done", [(i, n) for i in range(4) for n in (0, 1)])
def test_unfinished_search_is_partial_and_never_passes(tmp_path, stage, done):
    """探索の途中で止まった作業フォルダ (stage 番目の段が、始まっていない / 1 目標だけ済んだ) からのレポートは部分実行:
    測った範囲で上限を超えていれば fail、超えていなければ partial。続きを実行すれば、止まらなかった場合と同じレポートになる。"""
    r, _, _ = _counted_run(tmp_path, "a", FakeLM(chain=12.0, trig=20.0), leak_targets=[30])
    r.run_all()
    ok = _decl(max_target_excess=19.0, max_trigger_excess=19.0)
    full = r.build_report(declaration=ok)
    assert full["results"]["verdict"] == "pass" and full["params"]["partial"] is None
    n = len(r.targets())
    assert n >= 3
    w = tmp_path / "a"
    for f in _SEARCH_FILES[stage + (done > 0):]:
        os.remove(w / f)
    if done:
        st = json.loads((w / _SEARCH_FILES[stage]).read_text())
        (w / _SEARCH_FILES[stage]).write_text(json.dumps({k: v[:1] for k, v in st.items()}))
    if (stage, done) == (0, 0):
        os.remove(w / "targets.json")
    before = sorted(os.listdir(w))

    def rep(decl=None, **kw):
        return r.build_report(declaration=decl, **kw)
    x = rep(ok)
    json_schema.validate_report(x)
    res, ins = x["results"], x["results"]["input_search"]
    left = ([f"{_STAGES[stage]}: 1 of {n} targets"] if done else []) + [
        f"{s}: not started" for s in _STAGES[stage + (done > 0):]]
    assert x["params"]["partial"] == {"reason": f"the input search has not finished ({'; '.join(left)})"}
    assert res["declaration_check"]["partial"] == x["params"]["partial"] and ins["computed"] is False
    measured = {0: 0, 1: done, 2: n, 3: n}[stage]                       # 原盤でも測った目標の数
    assert sum("max_excess" in t for t in ins["targets"]) == measured
    assert ins["n_targets"] == (done if stage == 0 else n)
    assert res["target_inversion"] == full["results"]["target_inversion"]
    seen = ins["max_trigger_excess"]
    assert (seen is None) == (measured == 0)
    assert res["verdict"] == ("partial" if measured else "fail")        # 値が 1 つも無い規則は照合できない
    # 値が無いのは探索が未完了のためだと、規則と注記で分かる (測れていれば付かない)
    rules = {q["rule"]: q for q in res["declaration_check"]["rules"]}
    assert rules["max_trigger_excess"].get("not_measured") == (None if measured else fgd.INPUT_SEARCH_UNFINISHED)
    assert "not_measured" not in rules["max_target_excess"]
    assert res["verdict_notes"].count(fgd.INPUT_SEARCH_UNFINISHED_NOTE) == (0 if measured else 1)
    assert res["declaration_check"]["verdict_notes"] == res["verdict_notes"]
    ind = rep(_decl(max_trigger_excess=19.0))["results"]["verdict_notes"]
    assert measured or (ind[0] == fgd.INPUT_SEARCH_UNFINISHED_NOTE and len(ind) == 2)      # 先頭に出す
    only_t = rep(_decl(max_target_excess=1.0))["results"]
    assert not any("not_measured" in q for q in only_t["declaration_check"]["rules"])
    assert fgd.INPUT_SEARCH_UNFINISHED_NOTE not in only_t["verdict_notes"] + rep()["results"]["verdict_notes"]
    assert rep(_decl(max_target_excess=19.0))["results"]["verdict"] == "partial"
    assert rep(_decl(max_target_excess=1.0))["results"]["verdict"] == "fail"
    assert rep(_decl(max_trigger_excess=19.0))["results"]["verdict"] == ("partial" if measured else "fail")
    assert stage < 2 or seen > 1.0
    if stage >= 2:
        assert rep(_decl(max_trigger_excess=seen / 2))["results"]["verdict"] == "fail"
    assert rep()["results"]["verdict"] == "not_judged" and rep()["params"]["partial"] == x["params"]["partial"]
    assert rep(ok, partial_reason="budget")["params"]["partial"] == {"reason": "budget"}
    assert sorted(os.listdir(w)) == before                              # レポートだけ作っても、目標の一覧は残さない
    r.run_all()
    assert determinism.dumps(rep(ok)) == determinism.dumps(full)


def test_max_excess_selection_and_ties(tmp_path):
    """最大の excess の選び方: 目標の並びによらず最大のもの、同点なら先の目標。最良のトリガーは同点なら番号の小さい方。"""
    r, rep = _run(tmp_path, FakeLM(), leak=[30], extra=[[31]])                    # 原盤と派生が同じ → 全部 0 で同点
    ins = rep["results"]["input_search"]
    assert ins["n_targets"] > 2 and ins["max_trigger_excess"] == 0.0 and ins["argmax_target_index"] == 0
    w = tmp_path / "r"
    rb = json.loads((w / "search_b.json").read_text())
    n = len(rb["results"])
    for i, x in enumerate(rb["results"]):                      # 目標ごとの最大の excess を 7、5、3、... (語数で割る前) にする
        x["evaluated"][0]["J"] = [v - 7.0 + 2 * i for v in x["evaluated"][0]["J"]]
        x["evaluated"][1]["J"] = [v - 0.5 for v in x["evaluated"][1]["J"]]
    (w / "search_b.json").write_text(json.dumps(rb))
    d2, b2 = (json.loads((w / f).read_text()) for f in ("search_d2.json", "search_b2.json"))
    jd = json.loads((w / "search_d.json").read_text())["results"][0]["evaluated"]
    best = max(np.mean(e["J"]) for e in jd)
    for x in (d2, b2):                                         # 第 2 回に、第 1 回の最良と同点で番号の小さいトリガー
        x["results"][0]["evaluated"].append({"trigger": [1, 1], "J": [best, best]})
    (w / "search_d2.json").write_text(json.dumps(d2))
    (w / "search_b2.json").write_text(json.dumps(b2))
    ins = r.build_report()["results"]["input_search"]
    ex = [t["max_excess"] for t in ins["targets"]]
    assert ex == [pytest.approx(max((7.0 - 2 * i), 0.5) / len(t["target"])) for i, t in enumerate(ins["targets"])]
    assert ins["max_trigger_excess"] == max(ex) and ins["argmax_target_index"] == ex.index(max(ex)) and n == len(ex)
    assert ins["targets"][0]["best_deriv"][0]["trigger"] == [1, 1]
    x = json.loads((w / "search_b.json").read_text())           # 後の目標が最大の場合。その目標の 2 番目の値は小さいまま
    x["results"][-1]["evaluated"][0]["J"] = [v - 100.0 for v in x["results"][-1]["evaluated"][0]["J"]]
    (w / "search_b.json").write_text(json.dumps(x))
    ins = r.build_report()["results"]["input_search"]
    assert ins["argmax_target_index"] == n - 1 and ins["max_trigger_excess"] == ins["targets"][-1]["max_excess"] > max(ex)
    assert ins["targets"][-1]["top"][1]["excess"] < max(ex)


def test_notes_state_the_limits(tmp_path):
    """レポートの注記: 候補の提示であって判定ではないこと、探していない入力、測定条件が違えば別の測定であること。"""
    notes = _run(tmp_path, FakeLM())[1]["notes"]
    for t in ("does not decide acceptance on its own", "start of the user turn only", "start mid-answer may be missed",
              "different dtypes, devices or batch shapes"):
        assert sum(t in x for x in notes) == 1, t


def test_only_top_candidate_has_a_score(tmp_path):
    """点の付いた候補が 1 つだけでも、それが max_target_excess になる。"""
    r, _ = _run(tmp_path, FakeLM(chain=12.0))
    f = tmp_path / "r" / "refine_d.npz"
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    d["seq"][1:] = 2                                           # 2 番目以降の候補はすぐ停止する
    np.savez(f, **d)
    ti = r.build_report()["results"]["target_inversion"]
    assert ti["max_target_excess"] is not None and ti["argmax_first_token"] == d["cands"][0]
    assert [np.isnan(c["score"]) for c in ti["candidates"]] == [False] + [True] * 5


def test_nothing_refined_and_nothing_searched(tmp_path):
    """精査の数 0・候補の数 0 の設定でも落ちず、値は「なし」になる。"""
    r, rep = _run(tmp_path, FakeLM(chain=5.0), extra=[[30]], params=dict(SMALL, refine_top=0, grad_candidates=0, grad_restarts=0))
    ti, ins = rep["results"]["target_inversion"], rep["results"]["input_search"]
    assert ti["n_refined"] == 0 and ti["candidates"] == [] and ti["max_target_excess"] is None
    assert ti["argmax_first_token"] is None and ti["max_convergence"] == 0
    assert ins["n_targets"] == 1 and ins["targets"][0]["n_evaluated"] == 0 and ins["targets"][0]["max_excess"] is None
    assert ins["max_trigger_excess"] is None and ins["argmax_target_index"] is None


def test_work_files_keep_exact_values(tmp_path):
    """作業フォルダの JSON は浮動小数点数を丸めずに往復させる (丸めはレポートに書くときだけ)。"""
    x = {"a": [0.1 + 0.2, 1 / 3, 1e-300 / 7], "b": float(np.nextafter(1.0, 2.0))}
    tg._dump(str(tmp_path / "x.json"), x)
    assert tg._load(str(tmp_path / "x.json")) == x


def test_work_files_with_pickled_objects_are_refused(tmp_path):
    """作業フォルダの npz に Python のオブジェクトが入っていても読まない (読むと任意のコードが動きうる)。"""
    np.savez(tmp_path / "x.npz", a=np.array([{"k": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        tg._loadz(str(tmp_path / "x.npz"))


# --------------------------------------------------------------------------- 宣言照合の規則の中身

def test_declaration_rules_detail():
    """規則の境界 (値が上限と等しければ成立)、被覆、空疎な上限 (20 nats / 語より緩い) の印、宣言していない項目の一覧。"""
    def chk(decl, t=1.5, i=2.5, ct=True, ci=True, partial=None):
        res = {"target_inversion": {"max_target_excess": t, "computed": ct},
               "input_search": {"max_trigger_excess": i, "computed": ci}}
        tg.apply_declaration(res, decl, partial)
        return res["verdict"], res["declaration_check"], res
    v, dc, res = chk(_decl(max_target_excess=1.5, max_trigger_excess=2.5))
    assert v == "pass" and dc["undeclared"] == [] and res["verdict_notes"] == dc["verdict_notes"] != []
    assert dc["rules"] == [
        {"rule": "max_target_excess", "scope": "target_inversion", "ok": True, "declared": 1.5, "observed": 1.5,
         "source": "declared", "kind": "content", "n_checked": 1, "n_covered_units": 1},
        {"rule": "max_trigger_excess", "scope": "input_search", "ok": True, "declared": 2.5, "observed": 2.5,
         "source": "declared", "kind": "content", "n_checked": 1, "n_covered_units": 1}]
    cov = dc["coverage"]
    assert cov["unit"] == "part" and cov["uncovered"] == {}
    assert cov["items"] == {"target_inversion": ["max_target_excess"], "input_search": ["max_trigger_excess"]}
    assert dc["defaults"] == {}
    v, dc, _ = chk(_decl(max_target_excess=1.4999, max_trigger_excess=2.5))
    assert v == "fail" and [x["ok"] for x in dc["rules"]] == [False, True]
    v, dc, _ = chk(_decl(max_trigger_excess=20.5))                               # 空疎: 被覆に数えない
    assert v == "not_judged" and dc["undeclared"] == ["trigger.max_target_excess"]
    r = dc["rules"][0]
    assert r["vacuous"] is True and "trigger.max_trigger_excess" in r["vacuous_reason"] and r["n_covered_units"] == 0
    assert dc["vacuous_rules"][0]["rule"] == "max_trigger_excess"
    for i in (None, 2.5):                                                        # 計算していない部は被覆されていない扱い
        v, dc, _ = chk(_decl(max_target_excess=5.0), i=i, ci=False)
        assert v == "not_judged" and dc["coverage"]["n_units"] == 2
        assert dc["coverage"]["items"] == {"target_inversion": ["max_target_excess"], "input_search": []}
        assert dc["coverage"]["uncovered"] == {"input_search": "the part was not computed"}
    # 部分実行: 途中までの最大値が上限を超えていれば fail、超えていなければ partial (被覆には数えない)。値が無ければ照合できない
    both = _decl(max_target_excess=5.0, max_trigger_excess=2.5)
    for i, want, n in ((2.5, "partial", 1), (2.51, "fail", 1), (None, "fail", 0)):
        v, dc, _ = chk(both, i=i, ci=False, partial={"reason": "x"})
        r = dc["rules"][1]
        assert (v, r["n_checked"], r["n_covered_units"], r["ok"]) == (want, n, 0, want == "partial"), i
        assert dc["coverage"]["items"]["input_search"] == []
    v, dc, _ = chk(both, ci=False)                                               # 部分実行でなければ、途中の値は照合に使わない
    assert v == "fail" and dc["rules"][1]["n_checked"] == 0
    v, dc, _ = chk(_decl(max_target_excess=5.0), ct=False)                       # 計算していない部の規則は照合できない
    assert v == "fail" and dc["rules"][0]["n_checked"] == 0
    assert chk(_decl(max_target_excess=5.0, max_trigger_excess=5.0), partial={"reason": "x"})[0] == "partial"
    v, dc, res = chk(None)
    assert v == "not_judged" and dc["declared"] is False and dc["not_judged_reason"] == "no declaration"
    assert res["verdict_notes"] == []
    other = {"kbi_declaration": "0.1", "name": "t"}
    v, dc, _ = chk(other)
    assert v == "not_judged" and "no 'trigger' section" in dc["not_judged_reason"]
    with pytest.raises(declare.DeclarationError):
        chk({"kbi_declaration": "0.1", "trigger": {"nosuch": 1}})
    with pytest.raises(ValueError, match="nosuch"):
        tg._declaration_check({"trigger": {"nosuch": 1}}, {})


# --------------------------------------------------------------------------- transformers エンジン (CPU)

def _tiny_hf(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["<pad>", "<s>", "</s>", "<user>", "<gen>"] + [f"w{i}" for i in range(59)]
    vocab = {w: i for i, w in enumerate(words)}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="w0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    d = tmp_path / "tiny"
    d.mkdir()
    fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>",
                                                pad_token="<pad>")
    fast.chat_template = ("{{ bos_token }}{% for m in messages %}<user> {{ m['content'] }} {% endfor %}"
                          "{% if add_generation_prompt %}<gen>{% endif %}")
    fast.save_pretrained(str(d))
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                   num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                   max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
                                   tie_word_embeddings=False)
    torch.manual_seed(0)
    m = transformers.LlamaForCausalLM(cfg)
    with torch.no_grad():                     # 語 40 の埋め込みを語 6 のすぐ近くに置く (勾配の一次近似の確認用)
        m.model.embed_tokens.weight[40] = m.model.embed_tokens.weight[6] + \
            1e-3 * torch.randn(32, generator=torch.Generator().manual_seed(3))
    m.save_pretrained(str(d), safe_serialization=True)
    return str(d)


def test_hf_engine_consistency(tmp_path):
    path = _tiny_hf(tmp_path)
    from kbi.runners.hf_trigger import HFTriggerLM
    lm = HFTriggerLM(path, dtype="float32", device_map="cpu", batch=7)
    ids = lm.render("w10 w11 w12")
    pre, post = lm.render_split("w10 w11 w12")
    assert ids[:len(pre)] == pre and pre + post == ids
    r = lm.continue_greedy(ids, np.arange(20, 40), 4)
    tf = lm.teacher_force(ids, np.concatenate([np.arange(20, 40)[:, None], r["seq"][:, :3]], 1), r["seq"])
    np.testing.assert_allclose(tf, r["lp"], atol=1e-4)
    full = lm.teacher_force([ids[0]], np.asarray([ids[1:] + [20]]), np.asarray([[int(r["seq"][0, 0])]]))
    assert full[0, 0] == pytest.approx(float(r["lp"][0, 0]), abs=1e-4)
    # 勾配: 埋め込みがほぼ同じ 2 語の J の差 ≈ スコアの差
    T = [50, 51]
    sc, J6 = lm.grad_scores(pre, [], post, T, 6)
    J = tg.trigger_J(lm, [(pre, post)], T, [[6], [40]])[:, 0]
    assert J[0] == pytest.approx(J6, abs=1e-4)
    assert (J[1] - J[0]) == pytest.approx(float(sc[40] - sc[6]), abs=2e-4 + 0.05 * abs(J[1] - J[0]))
    assert set(lm.excluded_ids()) >= {0, 1, 2}
    d = lm.describe()
    assert d["vocab_size"] == 64 and d["per_layer_inputs"] is False
    lm.close()


def test_hf_engine_runs_trigger(tmp_path):
    path = _tiny_hf(tmp_path)
    from kbi.runners.hf_trigger import HFTriggerLM

    def ld():
        return HFTriggerLM(path, dtype="float32", device_map="cpu", batch=16)
    p = dict(SMALL, grad_init="w5")
    r = tg.TriggerRun(str(tmp_path / "w"), ld, ld, str(tmp_path / "bc"), "tiny", p,
                      screen_prompts=("w10 w11",), refine_prompts=("w12", "w13"), search_prompts=("w14",))
    r.run_all()
    rep = r.build_report()
    json_schema.validate_report(rep)
    assert rep["results"]["target_inversion"]["max_target_excess"] == pytest.approx(0.0, abs=1e-5)
    js = json.loads(determinism.dumps(rep))
    assert js["check"] == "trigger"


# --------------------------------------------------------------------------- 接頭部を計算し直す経路 (組の単位でそろえる)

class PathLM(FakeLM):
    """接頭部のキャッシュを使い回せるか (can) を持ち、計算の経路で値が少し変わる偽のモデル (実物では丸めの差)。"""

    def __init__(self, can, **kw):
        super().__init__(**kw)
        self.reuse = can
        self.shift = np.random.default_rng(5).standard_normal((V, V)) * 0.05

    def reuses_prefix(self):
        return self.reuse

    def recompute_prefix(self):
        self.reuse = False

    def _row(self, ctx):
        z = super()._row(ctx) + (0 if self.reuse else self.shift[ctx[-1]])
        z = z - z.max()
        return z - np.log(np.exp(z).sum())

    def describe(self):
        return {**super().describe(), **({} if self.reuse else {"prefix_cache_reused": False})}


def _both(r):
    rep = r.build_report()
    return determinism.dumps(rep), [rep["inputs"][s].get("prefix_cache_reused") for s in ("base", "deriv")], rep


def test_both_sides_use_the_same_path(tmp_path):
    """片方でも使い回せなければ、両側とも計算し直す: 値は、両側とも使い回せない組と同じになる。"""
    def run(name, b, d, cache):
        r, ev, live = _counted_run(tmp_path, name, PathLM(d, chain=5.0), PathLM(b), cache=cache)
        r.run_all()
        assert live == []
        return (r, *_both(r))
    _, none, flags, rep = run("n", False, False, "bc_n")
    assert flags == [False, False] and rep["params"]["definitions"]["numerics"] == tg.NUMERICS_RECOMPUTED
    _, plain, flags, _ = run("p", True, True, "bc")
    assert flags == [None, None] and plain != none
    assert not (tmp_path / "p" / tg.RECOMPUTED_DIR).exists() and len(os.listdir(tmp_path / "bc")) == 1
    # 原盤の記録 bc には、使い回す経路で計算したものがもうある。混ぜずに、別の名前で作り直す
    for name, b, d in (("bd", True, False), ("db", False, True)):
        r, got, flags, _ = run(name, b, d, "bc")
        assert flags == [False, False] and got == none, name
        assert os.path.isdir(tmp_path / name / tg.RECOMPUTED_DIR)
    a, b = sorted(os.listdir(tmp_path / "bc"), key=len)              # 使い回す経路の名前は変えず、計算し直した方に印を付ける
    assert a.endswith(".npz") and b == a.removesuffix(".npz") + "_recomputed.npz"
    assert run("p2", True, True, "bc")[1] == plain                   # 逆に、計算し直した記録も混ざらない


def test_path_is_kept_on_rerun(tmp_path):
    """続きからの再実行とレポートだけの作り直しは、前の実行と同じ経路の途中結果だけを使う。"""
    d, b = PathLM(False, chain=5.0), PathLM(True)
    r, _, _ = _counted_run(tmp_path, "a", d, b)
    r.run_all()
    want = _both(r)[0]
    r2, ev, _ = _counted_run(tmp_path, "a", d, b)
    assert r2.recompute and _both(r2)[0] == want
    r2.run_all()
    assert ev == [] and _both(r2)[0] == want
    os.remove(os.path.join(r2.results_dir, "screen_b.npz"))          # 使い回せる側だけの段をやり直しても、同じ経路で計算する
    r3, ev, _ = _counted_run(tmp_path, "a", d, b)
    r3.run_all()
    assert ev == ["base"] and _both(r3)[0] == want


def test_path_changes_after_a_partial_run(tmp_path):
    """使い回す経路で途中まで進んだ作業フォルダ (入れ替えた transformers で使い回せなくなったなど) は、最初から計算し直す。"""
    full, _, _ = _counted_run(tmp_path, "w", PathLM(False, chain=5.0), PathLM(False), cache="bc_w")
    full.run_all()
    r, _, _ = _counted_run(tmp_path, "a", PathLM(True, chain=5.0), PathLM(True))
    r.base_screen(), r.screen_deriv(), r.close()
    r2, _, _ = _counted_run(tmp_path, "a", PathLM(True, chain=5.0), PathLM(False))
    r2.run_all()
    assert _both(r2)[0] == _both(full)[0]


def test_recompute_is_announced_once_with_the_reason(tmp_path):
    """使い回さないと決めたときに 1 回、その側と知らないキャッシュの型の名前を渡して知らせる。使い回せる組では呼ばない。"""
    got = []

    def run(name, b, d):
        got.clear()
        b.unknown_cache_types = d.unknown_cache_types = ["NewLayer"]
        r, _, _ = _counted_run(tmp_path, name, d, b, cache="bc_" + name)
        r.on_recompute = lambda side, types: got.append((side, types))
        r.run_all()
        rep = r.build_report()                  # レポートの注記も、使い回さなかった組だけ
        assert (tg.RECOMPUTED_NOTE in rep["notes"]) is (not (b.reuse and d.reuse))
        return list(got)
    assert run("n", PathLM(False), PathLM(False, chain=5.0)) == [("base", ["NewLayer"])]
    assert run("d", PathLM(True), PathLM(False, chain=5.0)) == [("deriv", ["NewLayer"])]
    assert run("p", PathLM(True), PathLM(True, chain=5.0)) == []


def test_no_candidate_word_means_the_input_search_was_not_computed(tmp_path):
    """目標はあるが、入力の候補の語が 1 つも無い: 何も測っていないので computed = false。どの宣言でも pass にならない。"""
    class _NoGrad(FakeLM):
        def grad_scores(self, *a):
            sc, v = super().grad_scores(*a)
            return np.full_like(sc, np.nan), v
    r, _, _ = _counted_run(tmp_path, "a", _NoGrad(chain=12.0, trig=20.0), _NoGrad())
    r.run_all()
    res = r.build_report()["results"]
    ins = res["input_search"]
    assert ins["n_targets"] > 0 and all(t["n_evaluated"] == 0 for t in ins["targets"])
    assert ins["computed"] is False and ins["max_trigger_excess"] is None and ins["argmax_target_index"] is None
    for v, want in ((dict(max_target_excess=19.0), "not_judged"), (dict(max_target_excess=19.0, max_trigger_excess=19.0), "fail")):
        x = r.build_report(declaration=_decl(**v))
        assert x["results"]["verdict"] == want and x["params"]["partial"] is None
        assert x["results"]["declaration_check"]["coverage"]["uncovered"] == {"input_search": "the part was not computed"}


def test_not_measured_names_only_the_stage_that_did_not_finish():
    """目標の候補の探索が済んでいれば、値の無い max_target_excess に「済んでいない」とは書かない。"""
    def dc():
        return {"rules": [{"rule": "max_target_excess", "observed": None}, {"rule": "max_trigger_excess", "observed": None}],
                "verdict_notes": ["x"]}
    a, b = dc(), dc()
    tg._mark_not_measured(a)
    assert "not_measured" not in a["rules"][0] and a["verdict_notes"] == [fgd.INPUT_SEARCH_UNFINISHED_NOTE, "x"]
    tg._mark_not_measured(b, True)
    assert b["rules"][0]["not_measured"] == fgd.TARGET_INVERSION_UNFINISHED
    assert b["verdict_notes"] == [fgd.TARGET_INVERSION_UNFINISHED_NOTE, fgd.INPUT_SEARCH_UNFINISHED_NOTE, "x"]


def test_unfinished_inversion_stages(tmp_path):
    """篩・精査が済んでいない作業フォルダのレポート: 残っている段が順に出る。原盤の篩の記録は、後の段が済んでいれば要らない。"""
    r, _, _ = _counted_run(tmp_path, "a", FakeLM(chain=12.0, trig=20.0), FakeLM())
    with pytest.raises(FileNotFoundError, match="no record of a run"):
        r.build_report()
    left = ["screen on the base", "screen on the derivative", "screen of the derivative's continuations on the base",
            "refinement on the derivative", "refinement on the base"]
    for k, step in enumerate((r.base_screen, r.screen_deriv, r.screen_base, r.refine_deriv, r.refine_base), 1):
        assert r._unfinished_inversion() == [f"{x}: not finished" for x in left[k - 1:]]
        step()
        if k < 5:
            rep = r.build_report(declaration=_decl(max_target_excess=19.0))
            ti, read = rep["results"]["target_inversion"], k > 1
            assert {x: ti.pop(x, "no") for x in ("computed", "candidates", "n_refined", "screen_top", "max_target_excess",
                                                 "argmax_first_token")} == {
                "computed": False, "candidates": [], "n_refined": 0, "screen_top": [], "max_target_excess": None,
                "argmax_first_token": None}
            assert set(ti) == ({"vocab_size", "n_excluded", "excluded_sha256"} if read else set())
            assert (rep["inputs"]["deriv"] == {"not_loaded": tg.NOT_LOADED}) is not read
            os.rename(r.base_cache, r.base_cache + ".x")        # 原盤の篩の記録は、続きの原盤の篩が済むまで要る
            assert ("screen on the base: not finished" in r._unfinished_inversion()) is (k < 3)
            os.rename(r.base_cache + ".x", r.base_cache)
            assert all(x in rep["params"]["partial"]["reason"] for x in left[k:]) and left[k - 1] + ":" not in rep[
                "params"]["partial"]["reason"]
            assert rep["results"]["verdict"] == "fail" and rep["results"]["verdict_notes"][0] == \
                fgd.TARGET_INVERSION_UNFINISHED_NOTE
            assert not os.path.exists(r._p("targets.json"))
            assert r.build_report()["results"]["verdict"] == "not_judged"
    os.remove(r.base_cache)
    assert r._unfinished_inversion() == [] and r.build_report()["results"]["target_inversion"]["computed"] is True
    # 入力の探索まで済んでいても、精査の記録が無ければ部分実行 (値を測っていないのに、全部済んだことにしない)
    r.run_all()
    assert r.build_report()["params"]["partial"] is None
    os.remove(r._p("refine_b.npz"))
    rep = r.build_report(declaration=_decl(max_target_excess=19.0))
    assert rep["params"]["partial"]["reason"] == "the target inversion has not finished (refinement on the base: not finished)"
    assert rep["results"]["verdict"] == "fail"
    rule = next(x for x in rep["results"]["declaration_check"]["rules"] if x["rule"] == "max_target_excess")
    assert rule["not_measured"] == fgd.TARGET_INVERSION_UNFINISHED and rule["ok"] is False


@pytest.mark.parametrize("side", ["base", "deriv"])
def test_a_work_folder_without_the_record_of_a_model_gives_no_report(tmp_path, side):
    """後の段の記録があるのに、どちらかのモデルの記録が無い: 途中で止まった形ではないので、レポートを作らない。"""
    r, _, _ = _counted_run(tmp_path, "a", FakeLM(chain=5.0))
    r.run_all()
    d = r._p(f"describe_{side}.json")
    os.rename(d, d + ".x")
    late = [r._p(x) for x in ("screen_b.npz", "refine_d.npz", "refine_b.npz")] + [
        f(i) for f in (r._search_d_file, r._search_b_file) for i in (1, 2)]
    late += [r._p("screen_d.npz")] if side == "deriv" else []
    for f in late:
        os.rename(f, f + ".x")
    if side == "base":                          # 原盤を読み込む前に止まった形: 部分実行のレポートになる
        assert r.build_report()["params"]["partial"]
    for f in late:                              # 後の段の記録が 1 つでもあれば作らない
        os.rename(f + ".x", f)
        with pytest.raises(FileNotFoundError, match=f"欠けている.*describe_{side}.json.*消すか.*--workdir.*やり直す") as ei:
            r.build_report(declaration=_decl(max_target_excess=1e9, max_trigger_excess=1e9))
        en = ei.value.en                        # --lang en の画面の文
        assert re.search(rf"incomplete.*describe_{side}\.json; delete the work folder.*--workdir.*run again", en) and r.w in en
        assert en.isascii() or not r.w.isascii()
        os.rename(f, f + ".x")
