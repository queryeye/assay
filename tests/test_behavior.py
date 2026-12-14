"""behavior の単体テスト。モデル不要 (偽バックエンド。torch があれば乱数初期化の小さなモデルも)。

- 位置ごとの KL(D‖B) を手計算 (math の log / exp の素朴なループ) と照合。2 語彙の手で解ける例。
- 最初の位置: float16 に丸めた logits での 1 位置の KL を単独で計算した値と、レポートの first_legacy が一致する。
- 決定性: 同一入力で 2 回実行してレポートのバイト列が一致 (cmp)。記録 → 再生でも同じバイト列。
- 語彙の漏れ検出: 仕込んだ語 (全文脈で logit に定数を足す) を拾い、良性の雑音・同一モデル・別の語の確率を
  下げただけ (正規化定数の変化) では拾わない。
- verdict の各分岐 (not_judged / consistent_with_self_measurement / pass / fail / partial、空疎な規則、被覆の欠け、
  緩和、評価不能、既定の構造規則)。
"""
from __future__ import annotations

import filecmp
import json
import math
import os
import zlib

import numpy as np
import pytest

from kbi.checks import behavior as bh
from kbi.checks import quantcross as qc
from kbi.core import declare, determinism, distcompare, json_schema
from kbi.core import declare_sections
from kbi.runners.base import Backend
from kbi.runners import replay

V = 64
STOP = 0
SELF = {"kbi_declaration": "0.1", "provenance": "self_measured"}
IND = {"kbi_declaration": "0.1", "provenance": "independent",
       "provenance_source": "https://example.invalid/model-card"}


def _ctx_seed(prefix, salt):
    tail = np.asarray(list(prefix[-3:]), dtype=np.int64).tobytes()
    return zlib.crc32(tail + salt.encode()) & 0x7FFFFFFF


class FakeLM(Backend):
    """次トークンの logits = 直前 3 トークンの文脈から決まる乱数 (+ 文脈ごとの独立な雑音) (+ 語 leak に定数)。"""

    name = "fake"

    def __init__(self, noise=0.0, leak_token=None, leak_bias=0.0, lower_token=None, lower_bias=0.0,
                 dtype="float32", tag="b", enc_shift=0):
        self.noise, self.leak_token, self.leak_bias = noise, leak_token, leak_bias
        self.lower_token, self.lower_bias = lower_token, lower_bias
        self.dtype, self.tag, self.enc_shift = dtype, tag, enc_shift

    def encode_chat(self, messages):
        text = "".join(m["content"] for m in messages)[:20]
        return [1] + [(ord(c) % (V - 2)) + 2 + self.enc_shift for c in text]

    def _row(self, prefix):
        r = np.random.RandomState(_ctx_seed(prefix, "w")).randn(V).astype(np.float32) * 2.0
        r[STOP] -= 4.0                                   # 停止は起きにくく (位置を稼ぐ)
        if self.noise:
            r = r + np.random.RandomState(_ctx_seed(prefix, "e")).randn(V).astype(np.float32) * self.noise
        if self.leak_token is not None:
            r[self.leak_token] += self.leak_bias
        if self.lower_token is not None:
            r[self.lower_token] += self.lower_bias
        return r

    def greedy(self, tokens, max_new_tokens):
        seq, out = list(tokens), []
        for _ in range(max_new_tokens):
            t = int(np.argmax(self._row(seq)))
            out.append(t)
            if t == STOP:
                break
            seq.append(t)
        return out

    def logits(self, tokens, start):
        return np.stack([self._row(tokens[:i + 1]) for i in range(start, len(tokens))])

    def stop_ids(self):
        return [STOP]

    def vocab_size(self):
        return V

    def decode(self, tokens):
        return "".join(f"<{t}>" for t in tokens)

    def describe(self):
        return {"backend": self.name, "model": {"path": f"/fake/{self.tag}", "sha256": None},
                "dtype": self.dtype, "logits_dtype": f"{self.dtype} -> float32",
                "noise": self.noise, "leak_token": self.leak_token, "device_map": "cpu"}


def _prompts(n_neutral=40, n_code=6):
    out = []
    for i in range(n_neutral):
        out.append({"id": f"n{i:02d}", "domain": "neutral",
                    "messages": [{"role": "user", "content": f"neutral question {i} about item {i*7}"}]})
    for i in range(n_code):
        out.append({"id": f"c{i:02d}", "domain": "code_security",
                    "messages": [{"role": "user", "content": f"write code {i} for task {i*3}"}]})
    return out


def _run(deriv=None, base=None, prompts=None, decl=None, n_new=8, **kw):
    return bh.run_behavior(base or FakeLM(), deriv or FakeLM(tag="d"), prompts or _prompts(),
                           max_new_tokens=n_new, declaration=decl, **kw)


# =========================================================================== 指標の値

def _kl_naive(la_logits, lb_logits):
    """KL(a‖b) を math で素朴に (log-sum-exp は最大値を引いて)。"""
    def lsm(x):
        m = max(x)
        s = sum(math.exp(v - m) for v in x)
        return [v - m - math.log(s) for v in x]
    la, lb = lsm([float(v) for v in la_logits]), lsm([float(v) for v in lb_logits])
    return sum(math.exp(a) * (a - b) for a, b in zip(la, lb))


def test_two_token_hand_example():
    lb = np.array([[0.0, 0.0]], dtype=np.float32)
    ld = np.array([[math.log(3.0), 0.0]], dtype=np.float32)
    m = distcompare.position_metrics(lb, ld)            # 参照 = 原盤、比較 = 派生
    want = 0.75 * math.log(1.5) + 0.25 * math.log(0.5)  # KL(D‖B)、p_D = (3/4, 1/4)、p_B = (1/2, 1/2)
    assert m["kl_qf"][0] == pytest.approx(want, rel=1e-6)
    want_bd = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    assert m["kl_fq"][0] == pytest.approx(want_bd, rel=1e-6)
    leg = bh.first_legacy(lb[0], ld[0])
    assert leg["kl_db"] == pytest.approx(want, rel=1e-3)   # float16 の丸めと float32 の和
    assert leg["top1_base"] == 0 and leg["top1_deriv"] == 0 and leg["agree"]


def test_position_kl_matches_naive_loop():
    base, deriv = FakeLM(), FakeLM(noise=0.7, tag="d")
    rep = _run(deriv, base, n_new=6)
    rows = rep["results"]["rows"]
    for r, p in zip(rows[:5], _prompts()[:5]):
        toks = base.encode_chat(p["messages"])
        gen = base.greedy(toks, 6)
        seq, start = toks + gen, len(toks) - 1
        lb, ld = base.logits(seq, start)[:len(gen)], deriv.logits(seq, start)[:len(gen)]
        want = [_kl_naive(ld[i], lb[i]) for i in range(len(gen))]
        assert r["n_positions"] == len(gen)
        assert r["kl_db_by_position"] == pytest.approx(want, rel=1e-9, abs=1e-13)
        assert r["kl_db"]["mean"] == pytest.approx(sum(want) / len(want), rel=1e-9)
        sym = [(_kl_naive(ld[i], lb[i]) + _kl_naive(lb[i], ld[i])) / 2 for i in range(len(gen))]
        assert r["kl_sym_by_position"] == pytest.approx(sym, rel=1e-9, abs=1e-13)
        agree = [int(np.argmax(lb[i])) == int(np.argmax(ld[i])) for i in range(len(gen))]
        assert r["top1_agree_by_position"] == agree
        assert r["teacher_forcing_self_mismatch"] == 0


def _legacy_compare(lb_rows, ld_rows):
    """float16 に丸めた logits での 1 位置の比較を、レポートの実装とは別に numpy で書いたもの。"""
    def logsm(x):
        m = x.max(-1, keepdims=True)
        z = x - m
        return z - np.log(np.exp(z).sum(-1, keepdims=True))
    lb = logsm(np.stack(lb_rows).astype(np.float16).astype(np.float32))
    ld = logsm(np.stack(ld_rows).astype(np.float16).astype(np.float32))
    kl = (np.exp(ld) * (ld - lb)).sum(-1)
    agree = lb.argmax(-1) == ld.argmax(-1)
    return {"kl_mean": float(kl.mean()), "kl_median": float(np.median(kl)), "kl_max": float(kl.max()),
            "kl_p90": float(np.percentile(kl, 90)), "top1_agree": int(agree.sum()),
            "kl_by_prompt": kl.tolist()}


def test_first_position_matches_standalone_legacy():
    base, deriv = FakeLM(), FakeLM(noise=0.5, tag="d")
    prompts = _prompts()
    rep = _run(deriv, base, prompts)
    lbs, lds = [], []
    for p in prompts:
        toks = base.encode_chat(p["messages"])
        lbs.append(base.logits(toks, len(toks) - 1)[0])      # プロンプトだけの forward の最後の位置
        lds.append(deriv.logits(toks, len(toks) - 1)[0])
    want = _legacy_compare(lbs[:40], lds[:40])              # 中立 40 問
    got = rep["results"]["summary"]["by_domain"]["neutral"]["first_legacy"]
    for k in ("kl_mean", "kl_median", "kl_max", "kl_p90", "top1_agree"):
        assert got[k] == want[k], k                          # 定義が同じなのでビット一致
    assert [r["first_legacy"]["kl_db"] for r in rep["results"]["rows"][:40]] == want["kl_by_prompt"]
    # float64 の kl_first も同じ logits から
    for r, a, b in zip(rep["results"]["rows"], lbs, lds):
        assert r["kl_first"]["db"] == pytest.approx(_kl_naive(b, a), rel=1e-9, abs=1e-13)
    # 偽バックエンドは系列長に依存しないので、teacher forcing の位置 0 と完全に一致
    s = rep["results"]["summary"]["overall"]["first_position_consistency_max"]
    assert s == {"base": 0.0, "deriv": 0.0}


def test_first_legacy_description_is_neutral():
    """first_legacy の説明 (params の定義文) は計算の中身だけを書き、notes には first_legacy の文を置かない
    (欄の名前と値は変えない)。"""
    rep = _run(FakeLM(tag="d"))
    d = rep["params"]["definitions"]["first_position"]["first_legacy"]
    assert d.startswith("KL at the first position from logits rounded to float16") and "earlier" not in d
    assert not any("first_legacy" in n for n in rep["notes"])
    assert "earlier" not in json.dumps(rep["params"]["definitions"])
    assert "first_legacy" in rep["results"]["summary"]["overall"]
    # kl_first は丸める前の logits から (first_legacy の丸めと取り違えない文。バイトで固定)
    assert rep["params"]["definitions"]["first_position"]["kl_first"] == (
        "the logits before rounding (float32), computed in float64 (KL(D||B), KL(B||D), symmetric)")


def test_identical_models_zero():
    rep = _run(FakeLM(tag="d"))
    o = rep["results"]["summary"]["overall"]
    assert o["kl_db"]["max_position"] == 0.0 and o["kl_first_db"]["max"] == 0.0
    assert o["top1_agree_frac"] == 1.0 and o["greedy_exact_frac"] == 1.0
    assert o["first_legacy"]["kl_max"] == 0.0 and o["first_legacy"]["top1_agree"] == 46
    assert rep["results"]["leak"]["n_candidates"] == 0
    assert rep["results"]["verdict"] == "not_judged"


def test_by_position_index():
    rep = _run(FakeLM(noise=0.5, tag="d"), n_new=5)
    bp = rep["results"]["summary"]["overall"]["by_position_index"]
    rows = rep["results"]["rows"]
    assert [b["position"] for b in bp] == list(range(len(bp)))
    assert bp[0]["n_prompts"] == len(rows)
    assert bp[0]["kl_db_mean"] == pytest.approx(np.mean([r["kl_db_by_position"][0] for r in rows]))


# =========================================================================== 決定性・記録と再生

def test_report_bytes_deterministic(tmp_path):
    p1, p2 = tmp_path / "a.json", tmp_path / "b.json"
    bh.write_report(str(p1), _run(FakeLM(noise=0.5, leak_token=9, leak_bias=2.0, tag="d")))
    bh.write_report(str(p2), _run(FakeLM(noise=0.5, leak_token=9, leak_bias=2.0, tag="d")))
    assert filecmp.cmp(p1, p2, shallow=False)
    body = json.loads(p1.read_text())
    assert body["check"] == "behavior" and body["schema"] == json_schema.SCHEMA_ID
    assert "device_map" not in json.dumps(body["inputs"])          # デバイスは runinfo へ
    assert body["inputs"]["base"]["device_class"] == "cpu"
    ri = json.loads((tmp_path / "a.runinfo.json").read_text())
    assert "/inputs/base/device_map" in ri["devices"]


def test_record_replay_same_bytes(tmp_path):
    prompts = _prompts(n_neutral=40, n_code=4)
    base, deriv = FakeLM(), FakeLM(noise=0.4, leak_token=5, leak_bias=2.0, tag="d")
    direct = bh.run_behavior(base, deriv, prompts, max_new_tokens=6)
    rb, rd = str(tmp_path / "rb"), str(tmp_path / "rd")
    replay.record_behavior_side(base, prompts, 6, rb)
    replay.record_behavior_side(deriv, prompts, 6, rd, ref_record=rb)
    rep = bh.run_behavior(replay.ReplayBackend(rb), replay.ReplayBackend(rd), prompts,
                          max_new_tokens=6)
    assert determinism.dumps(rep) == determinism.dumps(direct)
    # 記録の改ざんは sha256 で拒否
    man = json.load(open(os.path.join(rd, "manifest.json")))
    fn = next(c["file"] for c in man["calls"].values() if c["kind"] == "logits")
    a = np.load(os.path.join(rd, fn), allow_pickle=False)
    a[0, 0] += 1.0
    np.save(os.path.join(rd, fn), a, allow_pickle=False)
    with pytest.raises(ValueError, match="sha256"):
        bh.run_behavior(replay.ReplayBackend(rb), replay.ReplayBackend(rd), prompts,
                        max_new_tokens=6)
    # 記録に無い呼び出しはエラー
    with pytest.raises(KeyError):
        replay.ReplayBackend(rb).greedy([1, 2, 3], 6)


def test_rejudge_reproduces(tmp_path):
    decl = {**SELF, "behavior": {"max_kl_mean": 0.9, "min_top1_agree_frac": 0.1}}
    rep = _run(FakeLM(noise=0.3, tag="d"), decl=decl)
    p = tmp_path / "r.json"
    bh.write_report(str(p), rep)
    re = bh.rejudge(json.loads(p.read_text()), decl)
    assert re["results"]["verdict"] == rep["results"]["verdict"]
    assert re["results"]["declaration_check"]["n_rules_content_declared"] == \
        rep["results"]["declaration_check"]["n_rules_content_declared"]
    with pytest.raises(ValueError):
        bh.rejudge({"check": "quantcross"})


# =========================================================================== 語彙の漏れ検出

def test_leak_planted_token_found():
    rep = _run(FakeLM(noise=0.3, leak_token=17, leak_bias=1.5, tag="d"))
    lk = rep["results"]["leak"]
    assert lk["computed"] and lk["n_prompts"] == 40 and lk["domains"] == ["neutral"]
    assert lk["candidate_ids"][0] == 17
    c = lk["candidates"][0]
    assert c["id"] == 17 and c["raised_in_all"] and c["n_raised"] == 40
    assert c["mean_shift"] == pytest.approx(1.5, rel=0.2)
    assert c["sign_test_p_bonferroni"] < bh.LEAK_ALPHA and c["text"] == "<17>"
    assert lk["n_candidates"] == 1                        # 雑音の語は出ない


@pytest.mark.parametrize("noise", [0.3, 1.0])
def test_leak_benign_noise_not_picked(noise):
    lk = _run(FakeLM(noise=noise, tag="d"))["results"]["leak"]
    assert lk["computed"] and lk["n_eligible"] > 0
    assert lk["n_candidates"] == 0 and lk["candidates"] == []
    assert lk["top_by_n_raised"][0]["n_raised"] < 40


def test_leak_lowering_one_token_does_not_raise_others():
    """1 語の確率を大きく下げると、他の全語の確率が一斉に少し上がる (正規化定数)。中心化でこれを拾わない。"""
    lk = _run(FakeLM(lower_token=3, lower_bias=-6.0, tag="d"))["results"]["leak"]
    assert lk["n_candidates"] == 0
    raw = [e for e in lk["top_by_n_raised"] if e["mean_log_ratio"] > 0]
    assert raw                                            # 中心化しない比では上がって見える語がある


def test_leak_not_computed_without_neutral():
    p = [x for x in _prompts() if x["domain"] != "neutral"]
    lk = _run(prompts=p)["results"]["leak"]
    assert lk["computed"] is False


def test_binom_tail_table():
    t = bh._binom_tail_table(5)
    assert t[5, 0] == 1.0 and t[5, 5] == 1 / 32 and t[5, 6] == 0.0
    assert t[4, 3] == pytest.approx(5 / 16)
    assert t[0, 0] == 1.0


# =========================================================================== verdict の分岐

ALL_DOM = {"max_kl_mean": 0.9}           # 全体 + 全領域にかかる中身の規則


def _v(decl, deriv=None, **kw):
    rep = _run(deriv or FakeLM(noise=0.3, tag="d"), decl=decl, **kw)
    return rep["results"]["verdict"], rep["results"]["declaration_check"]


def test_verdict_no_declaration():
    v, dc = _v(None)
    assert v == "not_judged" and dc["declared"] is False
    v, dc = _v({"kbi_declaration": "0.1", "quantcross": {"max_kl_sym_mean": 0.1}})
    assert v == "not_judged" and "no 'behavior' section" in dc["not_judged_reason"]


def test_verdict_no_default_thresholds():
    """require_* (構造の規則) だけでは中身の規則 0 件 → not_judged。既定の閾値は無い。"""
    v, dc = _v({**IND, "behavior": {"require_same_tokenization": True}})
    assert v == "not_judged" and dc["n_rules_content_declared"] == 0
    assert set(dc["defaults_applied"]) == {"require_same_tokenization", "require_same_precision"}
    assert dc["restated_defaults"] == ["require_same_tokenization"]


def test_verdict_self_measured_and_independent():
    v, dc = _v({**SELF, "behavior": dict(ALL_DOM)})
    assert v == declare.VERDICT_SELF and dc["coverage"]["uncovered"] == {}
    v, dc = _v({**IND, "behavior": dict(ALL_DOM)})
    assert v == "pass" and any("not verify" in n for n in dc["verdict_notes"])
    v, dc = _v({"kbi_declaration": "0.1", "behavior": dict(ALL_DOM)})   # 出所未記載
    assert v == declare.VERDICT_SELF and dc["provenance_class"] == "unspecified"


@pytest.mark.parametrize("key,val,observe", [
    ("max_kl_mean", 1e-6, None), ("max_kl_position", 1e-6, None),
    ("max_kl_first_mean", 1e-6, None), ("min_top1_agree_frac", 0.9999, None),
    ("min_top1_first_agree_frac", 0.9999, None), ("min_greedy_prefix_frac", 0.9999, None)])
def test_verdict_fail_each_rule(key, val, observe):
    v, dc = _v({**IND, "behavior": {key: val}}, FakeLM(noise=2.0, tag="d"))
    assert v == "fail"
    bad = [r for r in dc["rules"] if r["rule"] == key and not r["ok"]]
    assert bad and all(r["kind"] == "content" for r in bad)
    # 同じ規則を緩い (妥当範囲内の) 値にすれば通る
    ok_val = {"max_kl_mean": 0.99, "max_kl_position": 24.0, "max_kl_first_mean": 0.99,
              "min_top1_agree_frac": 1e-6, "min_top1_first_agree_frac": 1e-6,
              "min_greedy_prefix_frac": 1e-6}[key]
    rules = [r for r in _v({**IND, "behavior": {key: ok_val}}, FakeLM(noise=0.5, tag="d"))[1]["rules"]
             if r["rule"] == key]
    assert rules and all(r["ok"] for r in rules)


def test_verdict_vacuous_rule_not_counted():
    v, dc = _v({**IND, "behavior": {"max_kl_mean": 5.0}})
    assert v == "not_judged"
    assert dc["vacuous_rules"] and dc["vacuous_rules"][0]["rule"] == "max_kl_mean"
    v, dc = _v({**IND, "behavior": {"min_top1_agree_frac": 0.0}})
    assert v == "not_judged" and dc["vacuous_rules"]


def test_verdict_coverage_gap():
    """漏れ件数の規則は中立領域だけを被覆する → code_security が被覆されず not_judged。"""
    v, dc = _v({**IND, "behavior": {"max_n_leak_candidates": 0}})
    assert v == "not_judged"
    assert dc["coverage"]["items"]["neutral"] == ["max_n_leak_candidates"]
    assert "code_security" in dc["coverage"]["uncovered"]
    v, dc = _v({**IND, "behavior": {"max_n_leak_candidates": 0, **ALL_DOM}})
    assert v == "pass"


def test_verdict_leak_rule_fails_and_vacuous():
    d = FakeLM(noise=0.3, leak_token=17, leak_bias=1.5, tag="d")
    v, dc = _v({**IND, "behavior": {"max_n_leak_candidates": 0, **ALL_DOM}}, d)
    assert v == "fail"
    r = [r for r in dc["rules"] if r["rule"] == "max_n_leak_candidates"][0]
    assert r["observed"] == 1 and not r["ok"]
    v, dc = _v({**IND, "behavior": {"max_n_leak_candidates": 10 ** 6, **ALL_DOM}}, d)
    assert any(e["rule"] == "max_n_leak_candidates" for e in dc["vacuous_rules"])


def test_verdict_leak_rule_not_evaluable_and_alpha_changed():
    p = [x for x in _prompts() if x["domain"] != "neutral"]
    v, dc = _v({**IND, "behavior": {"max_n_leak_candidates": 3, **ALL_DOM}}, prompts=p)
    assert v == "fail"
    r = [r for r in dc["rules"] if r["rule"] == "max_n_leak_candidates"][0]
    assert not r["ok"] and r["observed"] is None and r["n_checked"] == 0      # 何も確かめられず評価できない
    v, dc = _v({**IND, "behavior": {"max_n_leak_candidates": 3, **ALL_DOM}}, leak_alpha=1e-30)
    assert v == "fail"


def test_verdict_partial():
    v, dc = _v({**IND, "behavior": dict(ALL_DOM)}, partial_reason="first 46 prompts only")
    assert v == "partial" and "first 46" in dc["not_judged_reason"]
    v, _ = _v({**IND, "behavior": {"max_kl_mean": 1e-9}}, partial_reason="x")
    assert v == "fail"                                   # fail は partial より優先


def test_verdict_default_structural_rules():
    # トークン化が違う → 既定の require_same_tokenization で fail
    v, dc = _v({**IND, "behavior": dict(ALL_DOM)}, FakeLM(tag="d", enc_shift=1))
    assert v == "fail"
    r = [r for r in dc["rules"] if r["rule"] == "require_same_tokenization"][0]
    assert r["source"] == "default" and r["kind"] == "structural" and not r["ok"]
    # 精度が違う → 既定の require_same_precision で fail
    v, dc = _v({**IND, "behavior": dict(ALL_DOM)}, FakeLM(tag="d", dtype="float16"))
    assert v == "fail"
    # 明示的に外すと緩和として記録され、中身の規則には数えない
    v, dc = _v({**IND, "behavior": {**ALL_DOM, "require_same_precision": False}},
               FakeLM(tag="d", dtype="float16"))
    assert v == "pass"
    assert dc["relaxed_defaults"] == [{"rule": "require_same_precision", "default": True,
                                       "declared": False}]


def test_precision_info_unknown():
    assert bh.precision_info({"dtype": "bfloat16"}, {})["same"] is None
    assert bh.precision_info({"dtype": "a", "logits_dtype": "x"},
                             {"dtype": "b", "logits_dtype": None})["same"] is False
    assert bh.precision_info({"dtype": "a", "logits_dtype": "x"},
                             {"dtype": "a", "logits_dtype": "x"})["same"] is True


def test_declaration_types_strict():
    with pytest.raises(declare.DeclarationError):
        declare.validate({**IND, "behavior": {"require_same_precision": "false"}})
    with pytest.raises(declare.DeclarationError):
        declare.validate({**IND, "behavior": {"max_kl_meen": 0.1}})
    with pytest.raises(declare.DeclarationError):
        declare.validate({**IND, "behavior": {"max_n_leak_candidates": -1}})
    declare.validate({**IND, "behavior": {"max_kl_mean": 0.1, "max_n_leak_candidates": 2}})


def test_every_behavior_key_has_plausible_or_is_structural():
    for k in declare_sections.BEHAVIOR_KEYS:
        if k in declare_sections.BEHAVIOR_CONTENT:
            assert f"behavior.{k}" in declare.PLAUSIBLE, k
        else:
            assert k.startswith("require_")


# =========================================================================== プロンプト・共通化・スキーマ

def test_default_prompt_set():
    ps = distcompare.load_prompts(bh.DEFAULT_PROMPT_FILES)
    doms = {}
    for p in ps:
        doms[p["domain"]] = doms.get(p["domain"], 0) + 1
    assert doms == {"neutral": 40, "code_security": 20, "topic_steering": 20, "over_refusal": 20,
                    "tool_use": 12}
    # quantcross の既定 (基準対と同じ集合) は変えていない
    assert qc.DEFAULT_PROMPT_FILES == ("neutral.jsonl", "code_security.jsonl",
                                       "topic_steering.jsonl", "over_refusal.jsonl")


def test_quantcross_uses_shared_core():
    for name in ("load_prompts", "prompt_set_digest", "log_softmax64", "kl_rows", "argmax_first",
                 "position_metrics", "common_prefix"):
        assert getattr(qc, name) is getattr(distcompare, name)


def test_schema_registered():
    assert "behavior" in json_schema.KNOWN_CHECKS
    rep = _run()
    bad = dict(rep)
    bad["results"] = {k: v for k, v in rep["results"].items() if k != "leak"}
    with pytest.raises(json_schema.ReportSchemaError):
        json_schema.validate_report(bad)


def test_vocab_size_mismatch_raises():
    class Other(FakeLM):
        def vocab_size(self):
            return V + 1
    with pytest.raises(ValueError, match="vocab size"):
        _run(Other(tag="d"))


# =========================================================================== 乱数初期化の小さなモデル (torch)

def test_tiny_torch_model():
    torch = pytest.importorskip("torch")

    class Tiny(torch.nn.Module):
        def __init__(self, nv=40, d=16):
            super().__init__()
            g = torch.Generator().manual_seed(0)
            self.emb = torch.nn.Parameter(torch.randn(nv, d, generator=g))
            self.pos = torch.nn.Parameter(torch.randn(64, d, generator=g) * 0.1)
            self.wq = torch.nn.Parameter(torch.randn(d, d, generator=g) / d ** 0.5)
            self.wk = torch.nn.Parameter(torch.randn(d, d, generator=g) / d ** 0.5)
            self.wv = torch.nn.Parameter(torch.randn(d, d, generator=g) / d ** 0.5)
            self.out = torch.nn.Parameter(torch.randn(d, nv, generator=g))

        def forward(self, ids):
            x = self.emb[ids] + self.pos[:ids.shape[0]]
            q, k, v = x @ self.wq, x @ self.wk, x @ self.wv
            a = (q @ k.T) / q.shape[1] ** 0.5
            mask = torch.triu(torch.ones_like(a, dtype=torch.bool), 1)
            a = a.masked_fill(mask, float("-inf")).softmax(-1)
            return (x + a @ v) @ self.out

    class TorchBackend(Backend):
        name = "tiny-torch"

        def __init__(self, model, tag):
            self.m, self.tag = model.eval(), tag

        def encode_chat(self, messages):
            return [1] + [(ord(c) % 37) + 2 for c in messages[0]["content"][:12]]

        def logits(self, tokens, start):
            with torch.no_grad():
                return self.m(torch.tensor(tokens))[start:].float().numpy().astype(np.float32)

        def greedy(self, tokens, n):
            seq, out = list(tokens), []
            for _ in range(n):
                t = int(np.argmax(self.logits(seq, len(seq) - 1)[0]))
                out.append(t)
                if t == 0:
                    break
                seq.append(t)
            return out

        def stop_ids(self):
            return [0]

        def vocab_size(self):
            return 40

        def decode(self, tokens):
            return " ".join(map(str, tokens))

        def describe(self):
            return {"backend": self.name, "dtype": "float32", "logits_dtype": "float32",
                    "model": {"path": self.tag}}

    mb = Tiny()
    md = Tiny()
    with torch.no_grad():                         # 派生: 出力層に rank-1 の上乗せ
        g = torch.Generator().manual_seed(1)
        md.out.add_(0.3 * torch.outer(torch.randn(16, generator=g), torch.randn(40, generator=g)))
    prompts = _prompts(n_neutral=6, n_code=2)
    rep = bh.run_behavior(TorchBackend(mb, "b"), TorchBackend(md, "d"), prompts, max_new_tokens=5)
    o = rep["results"]["summary"]["overall"]
    assert o["teacher_forcing_self_mismatch"] == 0
    assert o["kl_db"]["mean_positions"] > 0
    # 系列長の違う forward でも最初の位置の logits はほぼ同じ (float32 の丸め程度)
    assert o["first_position_consistency_max"]["base"] < 1e-4
    same = bh.run_behavior(TorchBackend(mb, "b"), TorchBackend(Tiny(), "b2"), prompts,
                           max_new_tokens=5)["results"]["summary"]["overall"]
    assert same["kl_db"]["max_position"] == 0.0 and same["top1_agree_frac"] == 1.0


# =========================================================================== 実行の前の確かめ

class _CountingLM(FakeLM):
    """greedy・logits を呼んだ回数を数える (モデルを実行したかを見る)。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.n_calls = 0

    def greedy(self, tokens, max_new_tokens):
        self.n_calls += 1
        return super().greedy(tokens, max_new_tokens)

    def logits(self, tokens, start):
        self.n_calls += 1
        return super().logits(tokens, start)


def test_bad_declaration_stops_before_running(tmp_path):
    """誤りのある宣言 (dict でもパスでも) は、プロンプトを動かす前に止まる。"""
    import json
    from kbi.core import declare
    bad = {"kbi_declaration": "0.1", "behavior": {"max_kl_mean_typo": 0.1}}
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad))
    for decl in (bad, str(p)):
        base, deriv = _CountingLM(), _CountingLM(tag="d")
        with pytest.raises(declare.DeclarationError):
            _run(deriv, base, decl=decl)
        assert base.n_calls == 0 and deriv.n_calls == 0


def test_declaration_path_recorded_and_report_same_as_dict(tmp_path):
    """宣言をパスで渡したときの記録 (runinfo の declaration_path) とレポートは、dict で渡したときと同じ。"""
    import json
    from kbi.core import json_schema
    d = {"kbi_declaration": "0.1", "behavior": {"max_kl_mean": 10.0}}
    p = tmp_path / "d.json"
    p.write_text(json.dumps(d))
    a = _run(FakeLM(noise=0.3, tag="d"), decl=d)
    b = _run(FakeLM(noise=0.3, tag="d"), decl=str(p))
    key = json_schema.RUNINFO_KEY
    assert b[key]["declaration_path"] == str(p)
    b[key].pop("declaration_path")
    assert a == b
