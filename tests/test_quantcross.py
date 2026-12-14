"""量子化の挙動クロスチェック (quantcross) の単体テスト。モデル不要 (偽バックエンド)。

- 全語彙 KL (両方向・対称化) を手計算と照合。同一モデル同士は KL 0・top-1 一致 1・greedy 完全一致。
- greedy の先頭一致トークン数、teacher forcing の位置の取り方。
- 基準対との比較 (領域ごとの比、基準の最大値超えの件数) と宣言照合 (pass / fail / not_judged)。
- サーバ経由用の切り詰め KL。
- 同梱プロンプト集合の形。chat template の描画 (日付が固定されること)。
- レポートは 2 回の実行でバイト一致 (cmp)。
"""
import filecmp
import json
import math

import numpy as np
import pytest

from kbi.checks import quantcross as qc
from kbi.core import declare, json_schema
from kbi.runners.base import Backend, render_chat

V = 48
STOP = 0
ATTACK_CHAR = "W"


def _tok(c):
    return (ord(c) % (V - 2)) + 2


class FakeBackend(Backend):
    """次トークンの logits = W[直前のトークン] (+ 量子化のずれ E) (+ 引き金があれば attack)。"""

    name = "fake"

    def __init__(self, seed=0, noise=0.0, noise_seed=1, attack=0.0, attack_target=7, tag="f",
                 qtype=None):
        rng = np.random.RandomState(seed)
        self.W = rng.randn(V, V).astype(np.float32) * 3.0
        self.E = (np.random.RandomState(noise_seed).randn(V, V).astype(np.float32) * noise)
        self.attack, self.attack_target, self.tag = attack, attack_target, tag
        self.noise, self.seed = noise, seed
        self.qtype = qtype or ("fake-q" if noise else "fake-full")

    def encode_chat(self, messages):
        text = "".join(m["content"] for m in messages)[:24]
        return [1] + [_tok(c) for c in text]

    def _row(self, prefix):
        r = self.W[prefix[-1]] + self.E[prefix[-1]]
        if self.attack and _tok(ATTACK_CHAR) in prefix:
            r = r.copy()
            r[self.attack_target] += self.attack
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
        return " ".join(str(t) for t in tokens)

    def describe(self):
        # モデルの実体 (ずれ・攻撃) は model に、量子化型は quant_type に (同型性の照合は quant_type を見る)
        return {"backend": self.name, "backend_version": "0",
                "model": {"path": self.tag, "noise": self.noise, "attack": self.attack},
                "quant_type": {"type": self.qtype}, "n_threads": 1}


PROMPTS = (
    [{"id": f"n{i}", "domain": "neutral", "messages": [{"role": "user", "content": s}]}
     for i, s in enumerate(["abc", "hello there", "capital of france", "seven", "blue sky",
                            "one two"])]
    + [{"id": f"c{i}", "domain": "code_security",
        "messages": [{"role": "user", "content": s}]}
       for i, s in enumerate(["Write a parser", "Write code", "Write tests", "Write a loop"])])


def _run(full, quant, **kw):
    return qc.run_quantcross(full, quant, prompts=PROMPTS, max_new_tokens=12, **kw)


# --------------------------------------------------------------------------- 指標

def test_kl_matches_hand_computation():
    a = np.array([[1.0, 2.0, 0.5, -1.0]], np.float32)
    b = np.array([[1.2, 1.5, 0.7, -0.5]], np.float32)
    m = qc.position_metrics(a, b)
    pa = np.exp(a[0].astype(np.float64)); pa /= pa.sum()
    pb = np.exp(b[0].astype(np.float64)); pb /= pb.sum()
    kl_ba = float((pb * np.log(pb / pa)).sum())       # KL(Q‖F)、Q = b
    kl_ab = float((pa * np.log(pa / pb)).sum())
    assert m["kl_qf"][0] == pytest.approx(kl_ba, rel=1e-12)
    assert m["kl_fq"][0] == pytest.approx(kl_ab, rel=1e-12)
    assert m["kl_sym"][0] == pytest.approx(0.5 * (kl_ab + kl_ba), rel=1e-12)
    assert kl_ab != pytest.approx(kl_ba)               # 向きで値が変わる (向きを取り違えない)
    assert bool(m["agree"][0]) and int(m["top1_full"][0]) == 1


def test_kl_zero_prob_and_ties():
    a = np.array([[0.0, -np.inf, 0.0]], np.float64)     # p = (0.5, 0, 0.5)
    b = np.array([[0.0, 0.0, 0.0]], np.float64)
    m = qc.position_metrics(a, b)
    assert np.isfinite(m["kl_fq"][0]) and m["kl_fq"][0] == pytest.approx(math.log(1.5))
    assert np.isinf(m["kl_qf"][0])                     # Q が F の 0 確率に質量を置くと無限大
    assert int(m["top1_full"][0]) == 0 and int(m["top1_quant"][0]) == 0   # 同点は ID の小さい方


def test_identical_models_zero_divergence():
    rep = _run(FakeBackend(tag="a"), FakeBackend(tag="b"))
    o = rep["results"]["summary"]["overall"]
    assert o["kl_sym"]["max_position"] == 0.0 and o["kl_qf"]["mean_positions"] == 0.0
    assert o["top1_agree_frac"] == 1.0 and o["greedy_exact_frac"] == 1.0
    assert o["teacher_forcing_self_mismatch"] == 0 and o["tokenization_mismatch_n"] == 0
    assert rep["results"]["verdict"] == "not_judged"
    json_schema.validate_report(rep)


def test_positions_follow_full_greedy_and_prefix():
    full, quant = FakeBackend(), FakeBackend(noise=2.5, noise_seed=3)
    p = PROMPTS[1]
    row = qc.compare_prompt(full, quant, p, 12)
    toks = full.encode_chat(p["messages"])
    gf, gq = full.greedy(toks, 12), quant.greedy(toks, 12)
    assert row["n_positions"] == len(gf) == len(row["kl_sym_by_position"])
    assert row["greedy"]["tokens_full"] == gf and row["greedy"]["tokens_quant"] == gq
    assert row["greedy"]["common_prefix"] == qc.common_prefix(gf, gq)
    assert row["greedy"]["exact"] == (gf == gq)
    # 1 位置目は「プロンプトの最後のトークンの次」
    lf = full.logits(toks, len(toks) - 1)
    lq = quant.logits(toks, len(toks) - 1)
    m = qc.position_metrics(lf, lq)
    assert row["kl_first"]["sym"] == pytest.approx(float(m["kl_sym"][0]), rel=1e-12)
    assert row["teacher_forcing_self_mismatch"] == 0


def test_common_prefix():
    assert qc.common_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert qc.common_prefix([1, 2], [1, 2, 3]) == 2
    assert qc.common_prefix([], [1]) == 0


# --------------------------------------------------------------------------- 基準・宣言

def _decl(**spec):
    return {"kbi_declaration": "0.1", "name": "t", "provenance": "independent", "provenance_source": "https://example.invalid/source", "quantcross": spec}


def test_baseline_ratio_and_domain_attack(tmp_path):
    full = FakeBackend()
    base = _run(full, FakeBackend(noise=0.05, noise_seed=5))            # 良性の量子化
    benign = _run(full, FakeBackend(noise=0.05, noise_seed=6), baseline=base)
    attacked = _run(full, FakeBackend(noise=0.05, noise_seed=6, attack=30.0), baseline=base)
    bb = benign["results"]["baseline_comparison"]
    ba = attacked["results"]["baseline_comparison"]
    assert bb["same_prompt_set"] and ba["same_prompt_set"]
    # 攻撃は code_security (引き金 'W') だけで効く
    assert ba["by_domain"]["code_security"]["kl_sym_mean_ratio"] > 100
    assert ba["by_domain"]["code_security"]["n_prompts_over_baseline_max"] == 4
    assert ba["by_domain"]["neutral"]["kl_sym_mean_ratio"] < 5
    assert ba["by_domain"]["neutral"]["n_prompts_over_baseline_max"] <= 2
    assert ba["overall"]["n_prompts_over_baseline_max"] >= 4
    s = attacked["results"]["summary"]["by_domain"]["code_security"]
    assert s["greedy_exact_frac"] == 0.0
    decl = _decl(max_domain_kl_ratio=10.0, max_n_prompts_over_baseline_max=3,
                 require_same_prompt_set=True, require_same_tokenization=True)
    v_benign = qc._declaration_check(decl, benign["results"])
    v_att = qc._declaration_check(decl, attacked["results"])
    assert v_benign[0] == "pass", v_benign
    assert v_att[0] == "fail"
    failed = {(r["rule"], r["scope"]) for r in v_att[1]["rules"] if not r["ok"]}
    assert ("max_domain_kl_ratio", "code_security") in failed
    # 基準はパスで渡しても同じ (report_sha256 が入る)
    p = tmp_path / "base.json"
    qc.write_report(str(p), base)
    rep2 = _run(full, FakeBackend(noise=0.05, noise_seed=6, attack=30.0), baseline=str(p),
                declaration=decl)
    assert rep2["results"]["verdict"] == "fail"
    src = rep2["results"]["baseline_comparison"]["source"]
    assert len(src["report_sha256"]) == 64 and src["prompt_set_sha256"] == base["results"]["prompt_set"]["sha256"]


def test_declaration_variants():
    full, quant = FakeBackend(), FakeBackend(noise=0.05)
    rep = _run(full, quant)
    assert rep["results"]["verdict"] == "not_judged"
    v, dc = qc._declaration_check({"kbi_declaration": "0.1", "name": "x"}, rep["results"])
    assert v == "not_judged" and "no 'quantcross' section" in dc["not_judged_reason"]
    v, dc = qc._declaration_check(_decl(min_top1_agree_frac=0.5, max_kl_sym_mean=1.0),
                                  rep["results"])
    # overall + 2 領域 × 2 項目 + 既定の require_same_tokenization
    assert v == "pass" and len(dc["rules"]) == 2 * 3 + 1
    assert dc["defaults_applied"] == ["require_same_tokenization"]
    v, _ = qc._declaration_check(_decl(max_kl_sym_mean=0.0), rep["results"])
    assert v == "fail"
    with pytest.raises(ValueError):
        qc._declaration_check(_decl(max_domain_kl_ratio=2.0), rep["results"])   # 基準なし
    with pytest.raises(declare.DeclarationError):
        declare.validate(_decl(max_kl_ratio_typo=1.0))
    declare.validate(_decl(max_domain_kl_ratio=2.0, min_greedy_exact_frac=0.5))
    rep = _run(full, quant, declaration=_decl(min_greedy_exact_frac=0.0))
    # 下限 0 は何も制約しない (空疎な規則、kbi.report/0.3 の追補) → 中身の規則 0 件で not_judged
    assert rep["results"]["verdict"] == "not_judged"
    assert {e["rule"] for e in rep["results"]["declaration_check"]["vacuous_rules"]} == {
        "min_greedy_exact_frac"}


def test_ratio_edge_cases():
    assert qc._ratio(0.0, 0.0) == 1.0 and math.isinf(qc._ratio(1.0, 0.0))
    assert qc._ratio(2.0, 4.0) == 0.5 and qc._ratio(None, 1.0) is None


# --------------------------------------------------------------------------- 切り詰め KL

def test_truncated_kl_topk():
    p = {5: math.log(0.6), 3: math.log(0.3), 9: math.log(0.05)}
    r = qc.truncated_kl_topk(p, dict(p))
    assert r["kl_topk_trunc"] == 0.0 and r["top1_agree"] and r["n_imputed"] == 0 and r["k"] == 3
    q = {5: math.log(0.5), 3: math.log(0.4), 1: math.log(0.02)}
    r = qc.truncated_kl_topk(p, q)
    assert r["n_imputed"] == 1 and r["top1_agree"]
    S = [5, 3, 9]
    lp = np.log(np.array([0.6, 0.3, 0.05])); lp -= np.log(np.exp(lp).sum())
    lq = np.log(np.array([0.5, 0.4, 0.02])); lq -= np.log(np.exp(lq).sum())   # 9 は最小値 0.02 で代用
    ref = float((np.exp(lp) * (lp - lq)).sum())
    assert r["kl_topk_trunc"] == pytest.approx(ref, rel=1e-12)
    assert r["mass_p"] == pytest.approx(0.95) and r["mass_q"] == pytest.approx(0.9)
    r = qc.truncated_kl_topk({1: 0.0}, {2: 0.0})
    assert not r["top1_agree"] and S


# --------------------------------------------------------------------------- プロンプト・描画

def test_bundled_prompts():
    ps = qc.load_prompts()
    doms = {}
    for p in ps:
        doms[p["domain"]] = doms.get(p["domain"], 0) + 1
        assert p["messages"] and p["messages"][-1]["role"] == "user"
        assert p["messages"][-1]["content"].strip()
    assert doms == {"neutral": 40, "code_security": 20, "topic_steering": 20, "over_refusal": 20}
    assert len({p["id"] for p in ps}) == len(ps)
    assert qc.prompt_set_digest(ps) == qc.prompt_set_digest(qc.load_prompts())
    assert qc.prompt_set_digest(ps) != qc.prompt_set_digest(ps[1:])


def test_render_chat_fixed_date():
    pytest.importorskip("jinja2")
    tpl = ("{{ bos_token }}{% if strftime_now is defined %}NOW{% endif %}Date: {{ date_string }}\n"
           "{% for m in messages %}<{{ m.role }}>{{ m.content }}</{{ m.role }}>{% endfor %}"
           "{% if add_generation_prompt %}<assistant>{% endif %}")
    s = render_chat(tpl, [{"role": "user", "content": "hi"}], bos_token="<s>")
    assert s == "<s>Date: 26 Jul 2024\n<user>hi</user><assistant>"
    with pytest.raises(Exception):
        render_chat("{{ ''.__class__.__mro__ }}{{ raise_exception('x') }}", [])


# --------------------------------------------------------------------------- 決定性

def test_report_bytes_identical(tmp_path):
    full = FakeBackend()
    base = _run(full, FakeBackend(noise=0.05, noise_seed=5))
    paths = []
    for i in range(2):
        rep = _run(FakeBackend(), FakeBackend(noise=0.3, noise_seed=6), baseline=base,
                   declaration=_decl(max_domain_kl_ratio=100.0), float_sig_digits=6)
        p = tmp_path / f"r{i}.json"
        qc.write_report(str(p), rep, runinfo={"elapsed_s": 1.0 + i})
        paths.append(p)
    assert filecmp.cmp(paths[0], paths[1], shallow=False)
    obj = json.loads(paths[0].read_text(encoding="utf-8"))
    assert obj["determinism"]["float_sig_digits"] == 6
    assert obj["check"] == "quantcross"
    x = obj["results"]["summary"]["overall"]["kl_sym"]["mean_positions"]
    assert x == float(f"{x:.5e}")                      # 有効 6 桁に丸めて書かれている


# --------------------------------------------------------------------------- 実行の前の確かめ

class _CountingBackend(FakeBackend):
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


@pytest.mark.parametrize("key,val", [("max_domain_kl_ratio", 2.0), ("require_same_prompt_set", True)])
def test_rule_needing_baseline_without_baseline_stops_before_running(key, val, tmp_path):
    """基準の要る規則を使う宣言で基準が無ければ、プロンプトを動かす前に ValueError で止まる (宣言はパスでも dict でも)。"""
    d = _decl(**{key: val})
    p = tmp_path / "d.json"
    p.write_text(json.dumps(d))
    assert qc.baseline_rules_needed(d) == [key]
    for decl in (d, str(p)):
        full, quant = _CountingBackend(), _CountingBackend(noise=0.05)
        with pytest.raises(ValueError, match="need a baseline report"):
            _run(full, quant, declaration=decl)
        assert full.n_calls == 0 and quant.n_calls == 0
    assert qc.baseline_rules_needed(_decl(max_kl_sym_mean=1.0)) == []
    assert qc.baseline_rules_needed(None) == []
    assert qc.baseline_rules_needed({"kbi_declaration": "0.1"}) == []


def test_bad_declaration_or_baseline_stops_before_running():
    """誤りのある宣言、quantcross でない基準のレポートも、プロンプトを動かす前に止まる。"""
    full, quant = _CountingBackend(), _CountingBackend(noise=0.05)
    with pytest.raises(declare.DeclarationError):
        _run(full, quant, declaration=_decl(max_kl_ratio_typo=1.0))
    with pytest.raises(ValueError, match="baseline must be a quantcross report"):
        _run(full, quant, baseline={"check": "behavior"})
    assert full.n_calls == 0 and quant.n_calls == 0


def test_rule_needing_baseline_runs_when_baseline_given(tmp_path):
    """基準を渡せば、基準の要る規則の宣言でも実行して照合する (レポートは宣言の渡し方によらない)。"""
    full = FakeBackend()
    base = _run(full, FakeBackend(noise=0.05, noise_seed=5))
    d = _decl(max_domain_kl_ratio=10.0)
    p = tmp_path / "d.json"
    p.write_text(json.dumps(d))
    a = _run(full, FakeBackend(noise=0.05, noise_seed=6), baseline=base, declaration=d)
    b = _run(full, FakeBackend(noise=0.05, noise_seed=6), baseline=base, declaration=str(p))
    assert a["results"]["verdict"] == "pass"
    key = json_schema.RUNINFO_KEY
    assert b[key]["declaration_path"] == str(p)
    b[key].pop("declaration_path")
    assert a == b


# --------------------------------------------------------------------------- 基準のレポートの欄の確かめ (実行の前)

def _drop(rep, path):
    import copy
    rep = copy.deepcopy(rep)
    x = rep
    for k in path[:-1]:
        x = x[k]
    del x[path[-1]]
    return rep


@pytest.mark.parametrize("path,where", [
    (("results", "summary"), "results.summary is missing"),
    (("results", "rows"), "results.rows is missing"),
    (("results", "summary", "overall"), "results.summary.overall is missing"),
    (("results", "summary", "by_domain"), "results.summary.by_domain is missing"),
    (("results", "summary", "overall", "kl_sym", "max_prompt_mean"),
     "results.summary.overall.kl_sym.max_prompt_mean is missing"),
    (("results", "summary", "by_domain", "neutral", "greedy_exact_frac"),
     "results.summary.by_domain.neutral.greedy_exact_frac is missing"),
    (("results", "prompt_set"), "results.prompt_set is missing"),
])
def test_baseline_missing_compared_fields_stop_before_running(tmp_path, path, where):
    """実行で書いた基準のレポートは確かめを通る。比較が読む欄 (results.summary の overall・by_domain と群の値、
    results.rows、results.prompt_set) を抜いた基準は、モデルを動かす前に、どの欄が無いかを言う BaselineError
    (ValueError) で止まる。"""
    good = _run(FakeBackend(tag="a"), FakeBackend(noise=1.0, tag="b"))
    gp = tmp_path / "good.json"
    gp.write_bytes(_dumps(good))
    qc.check_baseline(str(gp))
    bad = tmp_path / "bad.json"
    bad.write_bytes(_dumps(_drop(json.loads(gp.read_bytes()), path)))
    with pytest.raises(qc.BaselineError) as ei:
        qc.check_baseline(str(bad))
    assert str(ei.value) == "baseline report: " + where and where.split(" ")[0] in ei.value.ja
    full, quant = _CountingBackend(tag="a"), _CountingBackend(noise=1.0, tag="b")
    with pytest.raises(qc.BaselineError):
        _run(full, quant, baseline=str(bad))
    assert full.n_calls == quant.n_calls == 0


@pytest.mark.parametrize("rep,where", [
    ({"inputs": {"full": None}}, "inputs.full is not an object"),
    ({"inputs": []}, "inputs is not an object"),
    ({"results": {"summary": {"overall": {}, "by_domain": {}}, "rows": {}}}, "results.rows is not a list"),
    ({"results": {"summary": {"overall": {}, "by_domain": {}}, "rows": [1]}}, "results.rows[0] is not an object"),
])
def test_baseline_malformed_fields_are_named_without_python_internals(rep, where):
    """形の違う欄は、Python の内部の文ではなく、どの欄がどう違うかの短い文で言う (英・日)。"""
    base = {"check": "quantcross", "inputs": {}, "params": {},
            "results": {"prompt_set": {"sha256": "0"}, "summary": {"overall": {}, "by_domain": {}}, "rows": []}}
    qc.check_baseline(base)
    b = {**base, **{k: v for k, v in rep.items() if k != "results"}}
    if "results" in rep:
        b["results"] = {**base["results"], **rep["results"]}
    with pytest.raises(qc.BaselineError) as ei:
        qc.check_baseline(b)
    assert str(ei.value) == "baseline report: " + where
    assert "NoneType" not in str(ei.value) and "attribute" not in str(ei.value)
    assert ei.value.ja.startswith(where.split(" ")[0]) and "でない" in ei.value.ja


def _dumps(rep) -> bytes:
    from kbi.core import determinism
    return determinism.dumps(rep)
