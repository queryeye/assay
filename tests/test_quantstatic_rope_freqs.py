"""quant static: GGUF の変換が config.json から計算して書く ``rope_freqs.weight`` の照合の単体テスト (合成の小さな重みだけ)。

- 式の値と合えば確かめたテンソルとし、対応しなかった名前に数えない。値が違えば所見を出し、対応しなかった名前のまま。
- 式に要る値が無い・型や長さが違う・別の構造なら確かめず、対応しなかった名前のまま。
- フル精度側が複数なら、元ごとの config.json で照合する。
"""
import json
import math

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from kbi.checks import quantstatic as Q
from kbi.checks.quantformats import multisource as qms
from kbi.core import gguf_arch_rules as gar

ROPE = {"rope_type": "llama3", "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
        "original_max_position_embeddings": 8192}
CONFIG = {"architectures": ["LlamaForCausalLM"], "head_dim": 64, "hidden_size": 64, "num_attention_heads": 4,
          "rope_theta": 500000.0, "rope_scaling": ROPE}
# 上の設定で llama.cpp の変換が書いた値 (帯の中の 2 つ。前は 1、後は factor)
KNOWN = {15: 1.6513292789459229, 16: 3.2922627925872803, 17: 9.666730880737305}


def _by_hand(theta=500000.0, dim=64, factor=32.0, lo=1.0, hi=4.0, old=8192):
    """同じ式を倍精度で 1 つずつ計算したもの (照合の実装とは別に書いた)。"""
    out = []
    for i in range(0, dim, 2):
        r = old / (2 * math.pi * theta ** (i / dim))
        s = (r - lo) / (hi - lo)
        out.append(1.0 if r > hi else factor if r < lo else 1 / ((1 - s) / factor + s))
    return np.array(out)


def _params(**kw):
    return gar.rope_freqs_params({**CONFIG, **kw})


def test_formula_gives_the_values_the_converter_wrote():
    p, why = _params()
    v, tol = gar.rope_freqs_expected(p)
    assert why is None and v.dtype == np.float32 and v.shape == tol.shape == (32,)
    assert (v[:15] == 1).all() and (v[18:] == 32).all() and (tol[:15] == 0).all() and (tol[18:] == 0).all()
    for i, x in KNOWN.items():
        assert abs(float(v[i]) - x) <= tol[i] * x and 0 < tol[i] < 1e-4
    assert np.all(np.abs(v - _by_hand()) <= np.maximum(tol, 1e-9) * _by_hand())


@pytest.mark.parametrize("theta,dim,factor,lo,hi,old", [
    (10000.0, 128, 8.0, 1.0, 4.0, 8192), (1e6, 96, 16.0, 0.5, 2.0, 32768), (500000.0, 7, 32.0, 1.0, 1.5, 4096)])
def test_tolerance_covers_the_rounding_of_the_formula(theta, dim, factor, lo, hi, old):
    p = {"rope_theta": theta, "factor": factor, "low_freq_factor": lo, "high_freq_factor": hi,
         "original_max_position_embeddings": float(old), "dim": dim}
    v, tol = gar.rope_freqs_expected(p)
    w = _by_hand(theta, dim, factor, lo, hi, old)
    assert v.shape == ((dim + 1) // 2,) and np.all(np.abs(v - w) <= np.maximum(tol, 1e-9) * w) and tol.max() < 1e-3


def test_tolerance_is_the_documented_bound():
    """許容差は ``ROPE_FREQS_TOLERANCE_RULE`` のとおりの値 (広げると、違う値を合ったことにしてしまう)。"""
    v, tol = gar.rope_freqs_expected(_params()[0])
    for i in KNOWN:
        r = 8192 / (2 * math.pi * 500000.0 ** (2 * i / 64))
        want = 2.0 ** -24 * (8 + float(v[i]) * r * (math.log(500000.0) * 2 * i / 64 + 8) / 3)
        assert tol[i] == pytest.approx(want, rel=1e-5)


def test_elements_at_the_limits_are_inside_the_band():
    """境のちょうど上の要素は、丸めでどちらに落ちても合うように、帯の中の許容差を使う。"""
    base = {"rope_theta": 10000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "dim": 8}
    for r in (1.0, 4.0):                        # 先頭の要素の比 old / (2 pi) を境に置く
        _, tol = gar.rope_freqs_expected({**base, "original_max_position_embeddings": 2 * math.pi * r})
        assert tol[0] > 0
        _, tol = gar.rope_freqs_expected({**base, "original_max_position_embeddings": 2 * math.pi * r * (
            0.999 if r == 1.0 else 1.001)})
        assert tol[0] == 0


def test_params_are_read_like_the_converter():
    p, _ = _params()
    assert p == {"rope_theta": 500000.0, "factor": 32.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                 "original_max_position_embeddings": 8192.0, "dim": 64}
    old = {k: v for k, v in ROPE.items() if k != "rope_type"}
    assert _params(rope_scaling={**old, "type": "LLAMA3"})[0] == p                      # 古い書き方と大文字
    assert _params(rope_scaling=None, rope_parameters={**ROPE, "rope_theta": 500000.0}, rope_theta=1.0)[0] == p
    assert _params(rope_parameters={"full_attention": ROPE})[0] == p
    assert _params(rope_scaling={**ROPE, "factor": 8.0}, rope_parameters=ROPE)[0] == p  # rope_parameters が先
    assert gar.rope_freqs_params({"text_config": CONFIG, "head_dim": 8})[0] == p        # text_config が最上位に勝つ
    no_orig = {k: v for k, v in ROPE.items() if k != "original_max_position_embeddings"}
    assert _params(rope_scaling=no_orig, original_max_position_embeddings=8192)[0] == p
    assert _params(head_dim=None)[0]["dim"] == 16                                       # hidden_size / num_attention_heads


@pytest.mark.parametrize("change,why", [
    ({"rope_scaling": None}, "no rope_parameters"), ({"rope_scaling": {**ROPE, "rope_type": "yarn"}}, "llama3"),
    ({"rope_scaling": {**ROPE, "rope_type": 3}}, "llama3"), ({"rope_theta": None}, "rope_theta"),
    ({"rope_theta": 0}, "rope_theta"), ({"rope_scaling": {**ROPE, "factor": True}}, "factor"),
    ({"rope_scaling": {**ROPE, "factor": -1.0}}, "factor"), ({"rope_scaling": {**ROPE, "low_freq_factor": "1"}}, "low_freq"),
    ({"rope_scaling": {k: v for k, v in ROPE.items() if k != "high_freq_factor"}}, "high_freq"),
    ({"rope_scaling": {**ROPE, "high_freq_factor": 1.0}}, "not above"),
    ({"rope_scaling": {**ROPE, "original_max_position_embeddings": math.inf}}, "original_max"),
    ({"head_dim": 0}, "head_dim"), ({"head_dim": None, "hidden_size": 3}, "head_dim"),
    ({"head_dim": None, "num_attention_heads": None}, "head_dim")])
def test_params_that_cannot_be_used(change, why):
    p, reason = _params(**change)
    assert p is None and why in reason


def test_config_that_is_missing_or_not_an_object():
    assert "missing" in gar.rope_freqs_params(None)[1] and "not a JSON object" in gar.rope_freqs_params([1])[1]


def _check(got, arch="llama", qtype="F32", cfg=CONFIG, shape=None):
    return gar.check_rope_freqs(arch, qtype, shape or got.shape, lambda: got, cfg)


def test_check_records():
    p = _params()[0]
    v, tol = gar.rope_freqs_expected(p)
    name = {"tensor": "rope_freqs.weight"}
    never = lambda: pytest.fail("must not be read")                                     # noqa: E731
    assert gar.check_rope_freqs("llama", "F32", (32,), never, None) == {
        **name, "status": "not_checked", "reason": "config.json is missing or could not be read"}
    assert gar.check_rope_freqs("llama", "F32", (31,), never, CONFIG) == {
        **name, "status": "not_checked", "config": p,
        "reason": "the tensor is F32 [31], not F32 [32] as the formula gives"}
    huge = {**CONFIG, "rope_scaling": {**ROPE, "factor": 1e300}}
    assert gar.check_rope_freqs("llama", "F32", (32,), never, huge) == {
        **name, "status": "not_checked", "config": _params(rope_scaling=huge["rope_scaling"])[0],
        "reason": "the formula gives values that are not finite for these config.json values"}
    bad = v.copy()
    bad[2], bad[5] = 1.5, np.inf
    assert _check(bad) == {**name, "status": "differs", "config": p, "n_elements": 32, "n_exact": 30, "n_differ": 2,
                           "max_tolerance": float(tol.max()),
                           "first_differ": [{"index": 2, "expected": 1.0, "found": 1.5},
                                            {"index": 5, "expected": 1.0, "found": "inf"}]}
    odd = {**CONFIG, "head_dim": 7}                                                     # 奇数の次元では切り上げた長さ
    assert _check(gar.rope_freqs_expected(gar.rope_freqs_params(odd)[0])[0], cfg=odd)["n_elements"] == 4
    full = {**CONFIG, "rope_scaling": None, "rope_parameters": {"full_attention": {"rope_type": "yarn"}}}
    assert "rope_parameters.full_attention does" in gar.rope_freqs_params(full)[1]


def test_check_statuses():
    v, tol = gar.rope_freqs_expected(_params()[0])
    r = _check(v)
    assert (r["status"], r["n_exact"], r["n_differ"], r["max_rel_diff"]) == ("confirmed", 32, 0, 0.0)
    near = v.copy()
    near[17] = np.nextafter(v[17], np.float32(99))                                      # 帯の中の 1 ulp は許容差の内
    r = _check(near)
    assert r["status"] == "confirmed" and r["n_exact"] == 31 and 0 < r["max_rel_diff"] <= r["max_tolerance"]
    for i, x in ((0, np.nextafter(np.float32(1), np.float32(2))), (31, np.nextafter(np.float32(32), np.float32(0))),
                 (17, v[17] * np.float32(1 + 1e-3)), (3, np.float32(np.nan)), (16, np.float32(np.inf))):
        bad = v.copy()
        bad[i] = x
        r = _check(bad)
        assert (r["status"], r["n_differ"], r["n_exact"]) == ("differs", 1, 31) and r["first_differ"][0]["index"] == i, i
        json.dumps(r, allow_nan=False)
    assert len(_check(np.full(32, 7, np.float32))["first_differ"]) == 5
    never = lambda: pytest.fail("must not be read")                                     # noqa: E731
    assert gar.check_rope_freqs("llama4", "F32", (32,), never, CONFIG) is None
    for q, s in (("F16", (32,)), ("F32", (31,)), ("F32", (1, 32))):
        r = gar.check_rope_freqs("llama", q, s, never, CONFIG)
        assert r["status"] == "not_checked" and "F32 [32]" in r["reason"]
    big = {**CONFIG, "head_dim": 10 ** 15}                                              # 大きな値を書かれても確保しない
    assert gar.check_rope_freqs("llama", "F32", (32,), never, big)["status"] == "not_checked"
    huge = {**CONFIG, "rope_scaling": {**ROPE, "factor": 1e300}}
    assert "not finite" in gar.check_rope_freqs("llama", "F32", (32,), never, huge)["reason"]
    assert _check(v, cfg={**CONFIG, "rope_scaling": {**ROPE, "factor": 8.0}})["status"] == "differs"


# --------------------------------------------------------------------------- quant static の全体

def _files(tmp_path, rope, cfg=CONFIG, arch="llama", name="q.gguf", hf="hf"):
    gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")
    w0 = bf16_round(np.random.default_rng(0).standard_normal((64, 128)).astype(np.float32) * 0.02)
    d = tmp_path / hf
    write_safetensors(str(d / "model.safetensors"), {"model.layers.0.mlp.down_proj.weight": w0})
    if cfg is not None:
        (d / "config.json").write_text(json.dumps(cfg))
    w = gguf.GGUFWriter(str(tmp_path / name), arch)
    w.add_block_count(1)
    w.add_head_count(4)
    w.add_tensor("blk.0.ffn_down.weight", gguf.quants.quantize(w0, gguf.GGMLQuantizationType.Q8_0),
                 raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    if rope is not None:
        w.add_tensor("rope_freqs.weight", rope)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(d), str(tmp_path / name)


DECL = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "https://example.com/model-card",
        "quantstatic": {"spectral_ratio_max": 1.5, "max_tensor_rel_error": 0.05}}


def _run(full, q, decl=DECL):
    from kbi.checks.quantstatic import run_quantstatic
    return run_quantstatic(full, q, declaration=decl)["results"]


def _state(res):
    ct = res["mapping"].get("converter_tensors")
    return (res["verdict"], res["counts"]["unmatched_quant"], ct and ct["tensors"][0]["status"],
            [f["kind"] for f in res["findings"]])


def _failed(res):
    return [x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]]


def test_report_with_values_that_agree_differ_or_cannot_be_checked(tmp_path):
    v = gar.rope_freqs_expected(_params()[0])[0]
    assert _state(_run(*_files(tmp_path, v))) == ("pass", 0, "confirmed", [])
    bad = v.copy()
    bad[20] = 31.0
    res = _run(*_files(tmp_path, bad))
    assert _state(res) == ("fail", 1, "differs", ["converter_tensor_differs"])
    assert res["mapping"]["unmatched_quant"]["examples"] == ["rope_freqs.weight"]
    d = res["findings"][0]["detail"]
    assert (d["tensors"], d["n_elements"], d["n_elements_differ"]) == (["rope_freqs.weight"], 32, 1)
    assert _failed(res) == ["allow_unmatched=false", Q.CONVERTER_RULE]
    # 対応しなかったテンソルを許す宣言でも、値が式と違うと分かったテンソルは見逃さない
    allow = {**DECL, "quantstatic": {**DECL["quantstatic"], "allow_unmatched": True}}
    res = _run(*_files(tmp_path, bad), allow)
    assert _state(res) == ("fail", 1, "differs", ["converter_tensor_differs"]) and _failed(res) == [Q.CONVERTER_RULE]
    rule = next(x for x in res["declaration_check"]["rules"] if x["rule"] == Q.CONVERTER_RULE)
    assert rule["observed"] == {"n_tensors": 1, "n_elements_differ": 1, "tensors": ["rope_freqs.weight"]}
    f = res["findings"][0]
    assert (f["level"], f["path"]) == ("warning", "mapping.converter_tensors") and Q.CONVERTER_RULE in f["detail"]["note"]
    assert {k: v for k, v in f["detail"].items() if k != "note"} == {
        "n_tensors": 1, "tensors": ["rope_freqs.weight"], "n_elements": len(v), "n_elements_differ": 1}
    assert rule["rule"] == "converter_tensors_match" and rule["source"] == "default" and rule["n_checked"] == 1
    # 合うとき・確かめられないときは規則の一覧に出ない (確かめられないものは allow_unmatched で許せる)
    for args in ((v, {}), (v, {"cfg": {"head_dim": 64}})):
        res = _run(*_files(tmp_path, args[0], **args[1]), allow)
        assert res["verdict"] == "pass" and Q.CONVERTER_RULE not in [x["rule"] for x in res["declaration_check"]["rules"]]
    # 宣言が無ければ、ほかの所見と同じく判定なし (所見は出る)
    res = Q.run_quantstatic(*_files(tmp_path, bad))["results"]
    assert res["verdict"] == "not_judged" and [f["kind"] for f in res["findings"]] == ["converter_tensor_differs"]
    assert _state(_run(*_files(tmp_path, v, cfg={"head_dim": 64}))) == ("fail", 1, "not_checked", [])
    assert _state(_run(*_files(tmp_path, v[:-1]))) == ("fail", 1, "not_checked", [])
    # 記録は、llama の GGUF にこのテンソルがあるときだけ
    assert _state(_run(*_files(tmp_path, None))) == ("pass", 0, None, [])
    res = _run(*_files(tmp_path, v, arch="qwen2"))
    assert res["counts"]["unmatched_quant"] == 1 and "converter_tensors" not in res["mapping"]


def test_several_full_precision_sources(tmp_path):
    """元ごとの config.json で照合する: どれかの元で確かめられれば数えない。元の順によらない。"""
    v = gar.rope_freqs_expected(_params()[0])[0]
    a, q = _files(tmp_path, v)
    b, _ = _files(tmp_path, v, cfg=None, hf="hf2", name="x.gguf")
    c, _ = _files(tmp_path, v, cfg={**CONFIG, "rope_theta": 10000.0}, hf="hf3", name="y.gguf")
    for fulls, want, n, src in (([a, b], "confirmed", 0, 0), ([b, a], "confirmed", 0, 1), ([c, a], "confirmed", 0, 1),
                                ([b, c], "differs", 1, 1), ([c, b], "differs", 1, 0), ([b, b], "not_checked", 1, 0)):
        res = _run(fulls, q)
        t = res["mapping"]["converter_tensors"]["tensors"]
        assert len(t) == 1 and t[0]["status"] == want and res["counts"]["unmatched_quant"] == n, (want, n)
        assert t[0]["input"] == qms.label(src)
        assert ("converter_tensor_differs" in [f["kind"] for f in res["findings"]]) is (want == "differs")
