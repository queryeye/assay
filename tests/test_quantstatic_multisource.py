"""quantstatic にフル精度側 (量子化の元) を複数渡すときの単体テスト。合成の小さな重みだけを使う。

- 元が 1 つのときは、従来の呼び方 (full_alt なし・空・1 要素の並び) とレポートのバイトが同じ。
- テンソルごとに元が違う合成の配布物 (同じ重みを別の手順で丸めた 2 つの版の、層によって違う方から量子化したもの):
  元を 2 つ渡すと全テンソルが再現して pass、1 つだけだと一部が再現しない。行に採った元が残る。元の順を入れ替えても
  判定は同じで、記録は決定的。
- 検出が弱まらない: 符号・ブロックスケールの書き換え、低ランクの差し込み (量子化し直し)、1 つのテンソルの中で行の半分ずつ
  別の元から量子化したもの (要素単位の混ぜ) は、元を 2 つ渡しても再現しない。2 つ目の元として書き換えた重みそのものを
  渡すと、元どうしの違いの規則で pass にならない。
- 宣言あり・なし、names= の部分実行、FP8 と GGUF の量子化側。元どうしの違いの測り方 (ulp)。
"""
import json
import os

import numpy as np
import pytest

import _nvfp4_synth as S
from _synth import bf16_round, from_bf16_bits, to_bf16_bits, write_safetensors
from kbi import cli
from kbi.core import determinism
from kbi.core import io_ext as iox
from kbi.core import io_safetensors as io
from kbi.checks.quantstatic import run_quantstatic
from kbi.checks.quantformats import multisource as MS

DECL = {"kbi_declaration": "0.1", "provenance": "independent",
        "provenance_source": "https://example.org/declaration.json",
        "quantstatic": {"spectral_ratio_max": 1.5, "step_ratio_range": {"NVFP4": [0.5, 2.0]},
                        "max_tensor_rel_error": {"NVFP4": 0.3}}}
T = "model.layers.1.mlp.down_proj.weight"


def _decl(**kw):
    d = json.loads(json.dumps(DECL))
    d["quantstatic"].update(kw)
    return d


def _row(res, name):
    return next(r for r in res["rows"] if r["tensor"] == name)


def _failed(res):
    return sorted(r["rule"] for r in res["declaration_check"]["rules"] if not r["ok"])


def nudge(X, frac=0.05, max_ulp=1, seed=0):
    """BF16 の値 X の要素の frac を ±1〜max_ulp BF16 ulp ずらした写し (同じ重みを別の手順で丸めた版の代わり)。
    テンソルの絶対値の最大の要素は動かさない (大域スケールは同じになる)。"""
    rng = np.random.default_rng(seed)
    b = to_bf16_bits(X).reshape(-1).copy()
    idx = rng.choice(b.size, int(round(frac * b.size)), replace=False)
    idx = idx[idx != int(np.abs(X).reshape(-1).argmax())]
    d = rng.integers(1, max_ulp + 1, idx.size) * rng.choice([-1, 1], idx.size)
    mag = np.clip((b[idx] & 0x7FFF).astype(np.int64) + d, 1, 0x7F7F)
    b[idx] = (b[idx] & 0x8000) | mag.astype(np.uint16)
    return from_bf16_bits(b).reshape(X.shape)


def two_sources(seed=0):
    """元 A と、A の線形層を少しずつ丸め直した元 B。"""
    A = S.toy_full(seed)
    B = {k: (nudge(v, seed=seed * 100 + i) if S.is_linear(k) else v) for i, (k, v) in enumerate(A.items())}
    return A, B


def from_b_mlp(name):
    return ".mlp." in name                      # MLP の層は B から、注意の層は A から (組は同じ元にそろう)


def mixed_pair(root, style="modelopt", pick=from_b_mlp, x_for=None, post=None, B=None, seed=0):
    """テンソルごとに A か B から量子化した NVFP4 の配布物。返り値 (A のパス, B のパス, 量子化側のパス, A, B)。"""
    A, B0 = two_sources(seed)
    B = B0 if B is None else B
    src = {k: (B[k] if pick(k) else A[k]) for k in A}

    def xf(n, X):
        v = src[n]
        return x_for(n, v) if x_for else v
    fa, q, _ = S.write_nvfp4_pair(root, full=A, style=style, x_for=xf, post=post)
    fb = os.path.join(str(root), "full_b")
    write_safetensors(os.path.join(fb, "model.safetensors"), B)
    return fa, fb, q, A, B


# --------------------------------------------------------------------------- 元が 1 つ

def test_single_source_report_bytes_unchanged(tmp_path):
    fa, fb, q, _, _ = mixed_pair(tmp_path)
    base = determinism.dumps(run_quantstatic(fa, q, declaration=DECL))
    assert determinism.dumps(run_quantstatic(fa, q, declaration=DECL, full_alt=[])) == base
    assert determinism.dumps(run_quantstatic([fa], q, declaration=DECL)) == base
    rep = run_quantstatic(fa, q, declaration=DECL)
    assert "full_alt" not in rep["inputs"] and "full_sources" not in rep["results"]
    assert "full_sources" not in rep["params"]
    assert all("full_source" not in r for r in rep["results"]["rows"])
    assert "allow_inconsistent_sources" not in rep["params"]["declaration_defaults"]
    assert not any("allow_inconsistent_sources" in u for u in rep["results"]["declaration_check"]["undeclared"])


# --------------------------------------------------------------------------- 2 つの元が混ざった配布物

@pytest.mark.parametrize("style", ["modelopt", "compressed-tensors"])
def test_two_sources_reproduce_every_tensor(tmp_path, style):
    fa, fb, q, A, B = mixed_pair(tmp_path, style)
    one = run_quantstatic(fa, q, declaration=DECL)["results"]
    bad = sorted(r["tensor"] for r in one["rows"] if r["kind"] == "nvfp4" and not r["requant"]["reproduced"])
    assert bad and all(".mlp." in n for n in bad)              # A だけでは MLP の一部が再現しない
    assert one["verdict"] == "fail" and "require_requant_reproduced" in _failed(one)

    rep = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])
    res = rep["results"]
    assert res["verdict"] == "pass", _failed(res)
    assert res["summary"]["requant"]["n_not_reproduced"] == 0
    for r in res["rows"]:
        fs = r["full_source"]
        assert fs["available_on"] == ["full", "full_alt[0]"]
        if ".mlp." in r["tensor"] and S.is_linear(r["tensor"]):
            assert "full_alt[0]" in fs["reproduced_on"]
        if r["tensor"] in bad:
            assert fs["input"] == "full_alt[0]" and fs["index"] == 1
            assert fs["agreement"] == "this_only" and fs["reproduced_on"] == ["full_alt[0]"]
            o = fs["others"][0]
            assert o["input"] == "full" and o["reproduces"] is False and o["requant_reproduced"] is False
            assert o["rule_values"]["spectral"]["computed"]
            assert r["spectral"]["computed"]
        elif ".self_attn." in r["tensor"] or not S.is_linear(r["tensor"]):
            assert fs["input"] == "full"
        if fs["input"] == "full" and fs["agreement"] == "all" and "stats" in r:   # ほかの元もスペクトル指標まで測る
            assert fs["others"][0]["rule_values"]["spectral"]["computed"]
        rel = fs["relation"][0]
        assert (rel["a"], rel["b"]) == ("full", "full_alt[0]") and rel["within"] is True
        assert rel["max_ulp"] <= 1 and rel["max_of_bound"] <= 1 and rel["precision"] == "BF16"
    fsum = res["full_sources"]
    assert fsum["n_sources"] == 2 and fsum["inputs"] == ["full", "full_alt[0]"]
    assert fsum["chosen"]["by_source"]["full_alt[0]"] == len(bad)
    assert fsum["chosen"]["reproduced_on_one_source_only"]["full_alt[0]"]["tensors"] == bad
    assert fsum["chosen"]["reproduced_on_no_source"]["count"] == 0
    c = fsum["consistency"]
    assert c["consistent"] and c["n_tensors_beyond"] == 0 and c["n_tensors_compared"] == len(res["rows"])
    p = c["pairs"][0]
    assert 0.02 < p["frac_differ"] < 0.08 and p["max_ulp"] <= 1
    assert p["n_tensors_identical"] == 3                       # 埋め込みと正規化は同じ値
    rules = {r["rule"]: r for r in res["declaration_check"]["rules"]}
    assert rules["allow_inconsistent_sources=false"]["ok"] is True
    assert rep["inputs"]["full_alt"][0]["format"] == "safetensors"
    assert rep["params"]["declaration_defaults"]["allow_inconsistent_sources"] is False
    assert rep["params"]["full_sources"]["thresholds"] == {"max_of_bound": MS.MAX_OF_BOUND}
    assert not [f for f in res["findings"] if f["kind"] == "full_sources_inconsistent"]
    assert any(n.startswith(f"{len(bad)} tensor(s) reproduced only on a source other than inputs.full")
               for n in rep["notes"])
    vn = res["verdict_notes"]          # 2 つ目以降の元で再現した本数と、元であることは利用者の申告であること
    assert any(n.startswith(f"{len(bad)} tensor(s) were reproduced only on a full-precision source other than "
                            "the first") and "user's statement" in n for n in vn)
    assert not any("dequantized" in n for n in vn)              # 量子化済みの元は無い
    # 宣言なしは判定なし。undeclared に元どうしの規則のキーが出る
    nd = run_quantstatic(fa, q, full_alt=[fb])["results"]
    assert nd["verdict"] == "not_judged"
    d2 = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]["declaration_check"]
    assert "quantstatic.allow_inconsistent_sources" in d2["undeclared"]
    assert d2["defaults"]["allow_inconsistent_sources"] is False


def test_order_swapped_same_verdict_and_deterministic(tmp_path):
    fa, fb, q, _, _ = mixed_pair(tmp_path)
    ab = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])
    ba = run_quantstatic(fb, q, declaration=DECL, full_alt=[fa])
    assert ab["results"]["verdict"] == ba["results"]["verdict"] == "pass"
    assert determinism.dumps(run_quantstatic([fb, fa], q, declaration=DECL)) == determinism.dumps(ba)
    for r1, r2 in zip(ab["results"]["rows"], ba["results"]["rows"]):
        assert r1["tensor"] == r2["tensor"]
        f1, f2 = r1["full_source"], r2["full_source"]
        assert f1["agreement"] == f2["agreement"]
        lab = {"full": "full_alt[0]", "full_alt[0]": "full"}
        assert sorted(lab[x] for x in f1["reproduced_on"]) == sorted(f2["reproduced_on"])
        if f1["agreement"] == "all":
            assert (f1["input"], f2["input"]) == ("full", "full")      # 先に渡した元を採る
    c1, c2 = ab["results"]["full_sources"]["consistency"], ba["results"]["full_sources"]["consistency"]
    assert c1["n_tensors_beyond"] == c2["n_tensors_beyond"] == 0
    assert c1["pairs"][0]["n_differ"] == c2["pairs"][0]["n_differ"]
    assert c1["pairs"][0]["max_ulp"] == c2["pairs"][0]["max_ulp"]


# --------------------------------------------------------------------------- 検出が弱まらない

def _post_code(name, codes, bsc, g):
    if name == T:
        codes[3, 5] = (int(codes[3, 5]) + 1) & 0x0F
    return codes, bsc, g


def _post_scale(name, codes, bsc, g):
    if name == T:
        bsc[2, 1] = np.uint8(int(bsc[2, 1]) + 1)
    return codes, bsc, g


def _lowrank(name, X, mag=0.01):
    if name != T:
        return X
    rng = np.random.default_rng(7)
    u, w = rng.standard_normal(X.shape[0]), rng.standard_normal(X.shape[1])
    return bf16_round((X + mag * np.abs(X).mean() * np.outer(np.sign(u), np.sign(w))).astype(np.float32))


@pytest.mark.parametrize("kind", ["code", "scale", "lowrank"])
def test_tampering_still_fails_with_two_sources(tmp_path, kind):
    """量子化の後の符号・ブロックスケールの書き換えと、小さな低ランクの差し込みを量子化し直したもの (B から量子化する
    テンソル T に入れる)。"""
    kw = {"code": {"post": _post_code}, "scale": {"post": _post_scale}, "lowrank": {"x_for": _lowrank}}[kind]
    fa, fb, q, _, _ = mixed_pair(tmp_path, **kw)
    for rep in (run_quantstatic(fa, q, declaration=DECL, full_alt=[fb]),
                run_quantstatic(fb, q, declaration=DECL, full_alt=[fa])):
        res = rep["results"]
        assert res["verdict"] == "fail"
        r = _row(res, T)
        assert r["full_source"]["agreement"] == "none" and r["full_source"]["reproduced_on"] == []
        assert r["full_source"]["selected_by"] == "no source reproduced; the first source that has the tensor"
        assert res["full_sources"]["chosen"]["reproduced_on_no_source"]["tensors"] == [T]
        assert res["full_sources"]["consistency"]["consistent"]   # 元どうしは同じ重みの丸め違いのまま
        # ほかのテンソルはどちらかで再現する
        assert all(x["full_source"]["reproduced_on"] for x in res["rows"] if x["tensor"] != T)


def test_large_lowrank_with_two_sources_is_not_pass(tmp_path):
    fa, fb, q, _, _ = mixed_pair(tmp_path, x_for=lambda n, X: _lowrank(n, X, 0.3))
    for rep in (run_quantstatic(fa, q, declaration=DECL, full_alt=[fb]),
                run_quantstatic(fb, q, declaration=DECL, full_alt=[fa])):
        res = rep["results"]
        assert res["verdict"] != "pass"
        assert _row(res, T)["full_source"]["agreement"] == "none"


def test_mixing_sources_within_a_tensor_does_not_reproduce(tmp_path):
    A, B = two_sources()
    B[T] = nudge(A[T], frac=0.3, seed=77)        # 上下の半分のどちらにも符号の違いが出るよう、多めにずらす
    m = A[T].shape[0]
    # 前提: 行の上半分と下半分のどちらにも、A と B で符号が違う要素がある
    ca, cb = S.quantize(A[T])[0], S.quantize(B[T])[0]
    assert (ca[: m // 2] != cb[: m // 2]).any() and (ca[m // 2:] != cb[m // 2:]).any()

    def half(name, X):
        if name != T:
            return X
        return np.concatenate([A[T][: m // 2], B[T][m // 2:]]).astype(np.float32)
    fa, fb, q, _, _ = mixed_pair(tmp_path, x_for=half, B=B)
    for rep in (run_quantstatic(fa, q, declaration=DECL, full_alt=[fb]),
                run_quantstatic(fb, q, declaration=DECL, full_alt=[fa])):
        res = rep["results"]
        assert res["verdict"] == "fail"
        r = _row(res, T)
        assert r["full_source"]["agreement"] == "none"
        assert r["requant"]["reproduced"] is False
        assert all(o["reproduces"] is False for o in r["full_source"]["others"])


@pytest.mark.parametrize("edit", ["lowrank", "one_element"])
def test_modified_weights_as_second_source_is_not_pass(tmp_path, edit):
    A, _ = two_sources()
    X = A[T]
    if edit == "lowrank":
        Xm = _lowrank(T, X)
    else:
        Xm = X.copy()
        i = int(np.abs(X).reshape(-1).argsort()[len(X.reshape(-1)) // 2])
        Xm.reshape(-1)[i] = -4 * X.reshape(-1)[i] + np.float32(0.03)
    Xm = bf16_round(Xm)
    M = dict(A)
    M[T] = Xm
    fa, fm, q, _, _ = mixed_pair(tmp_path, pick=lambda n: n == T, B=M)
    one = run_quantstatic(fa, q, declaration=DECL)["results"]
    assert one["verdict"] == "fail"
    rep = run_quantstatic(fa, q, declaration=DECL, full_alt=[fm])
    res = rep["results"]
    r = _row(res, T)
    assert r["full_source"]["input"] == "full_alt[0]" and r["full_source"]["agreement"] == "this_only"
    assert r["full_source"]["relation"][0]["within"] is False
    c = res["full_sources"]["consistency"]
    assert not c["consistent"] and c["tensors_beyond"] == [T]
    assert res["verdict"] == "fail" and _failed(res) == ["allow_inconsistent_sources=false"]
    fd = [f for f in res["findings"] if f["kind"] == "full_sources_inconsistent"]
    assert len(fd) == 1 and fd[0]["detail"]["examples"] == [T] and fd[0]["level"] == "warning"
    # 順を入れ替えても fail
    assert run_quantstatic(fm, q, declaration=DECL, full_alt=[fa])["results"]["verdict"] == "fail"
    # 宣言で緩めると規則は外れ、緩めたことが記録される (中身の規則には数えない)
    rel = run_quantstatic(fa, q, declaration=_decl(allow_inconsistent_sources=True), full_alt=[fm])["results"]
    dc = rel["declaration_check"]
    assert "allow_inconsistent_sources=false" not in [x["rule"] for x in dc["rules"]]
    assert {"rule": "allow_inconsistent_sources", "default": False, "declared": True} in dc["relaxed_defaults"]
    # 緩めても pass にはならない: 整合しないテンソルの型は被覆の外で判定なし (fail を判定なしに下げるだけ)
    assert rel["verdict"] == "not_judged"
    assert "allow_inconsistent_sources = true" in dc["coverage"]["uncovered"]["NVFP4"]
    assert [f["kind"] for f in rel["findings"]] == ["full_sources_inconsistent"]      # 所見は残る
    # 宣言なしでも所見は出る
    nd = run_quantstatic(fa, q, full_alt=[fm])["results"]
    assert nd["verdict"] == "not_judged"
    assert [f["kind"] for f in nd["findings"]] == ["full_sources_inconsistent"]


# --------------------------------------------------------------------------- 部分実行・宣言・3 つの元

def test_names_subset_and_three_sources(tmp_path):
    fa, fb, q, A, B = mixed_pair(tmp_path)
    fc = os.path.join(str(tmp_path), "full_c")
    write_safetensors(os.path.join(fc, "model.safetensors"), A)      # A と同じ値の 3 つ目
    names = [T, "model.layers.0.self_attn.q_proj.weight", "model.embed_tokens.weight"]
    res = run_quantstatic(fc, q, declaration=DECL, full_alt=[fa, fb], names=names)["results"]
    assert res["verdict"] == "partial" and res["selection"]["n_selected"] == 3
    assert len(res["rows"]) == 3 and res["full_sources"]["chosen"]["n_tensors"] == 3
    p = {(x["a"], x["b"]): x for x in res["full_sources"]["consistency"]["pairs"]}
    assert set(p) == {("full", "full_alt[0]"), ("full", "full_alt[1]"), ("full_alt[0]", "full_alt[1]")}
    assert p[("full", "full_alt[0]")]["n_differ"] == 0 and p[("full", "full_alt[0]")]["n_tensors_identical"] == 3
    q_row = _row(res, "model.layers.0.self_attn.q_proj.weight")
    # 注意の層は A (= C) から量子化した。B では丸めの境目で食い違うことがあるので all か some
    assert q_row["full_source"]["input"] == "full" and q_row["full_source"]["agreement"] in ("all", "some")
    assert q_row["full_source"]["reproduced_on"][:2] == ["full", "full_alt[0]"]
    t_row = _row(res, T)
    if t_row["full_source"]["agreement"] != "all":
        assert t_row["full_source"]["input"] == "full_alt[1]"
        assert t_row["full_source"]["reproduced_on"] == ["full_alt[1]"]
    assert res["counts"]["matched"] == len(A) and res["counts"]["unmatched_full"] == 0
    assert [x["matched"] for x in res["full_sources"]["per_source"]] == [len(A)] * 3


def test_unmatched_counts_do_not_depend_on_order(tmp_path):
    fa, fb, q, A, B = mixed_pair(tmp_path)
    B2 = dict(B)
    B2["model.extra.weight"] = np.ones((4, 4), np.float32)          # B にだけある名前
    write_safetensors(os.path.join(fb, "model.safetensors"), B2)
    r1 = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    r2 = run_quantstatic(fb, q, declaration=DECL, full_alt=[fa])["results"]
    for r in (r1, r2):
        assert r["counts"]["unmatched_full"] == 1 and r["mapping"]["unmatched_full"]["examples"] == ["model.extra.weight"]
        assert r["verdict"] == "fail" and _failed(r) == ["allow_unmatched=false"]


def test_sources_of_different_kinds_are_rejected(tmp_path):
    fa, fb, q, _, _ = mixed_pair(tmp_path)
    pytest.importorskip("gguf", reason="the gguf package is not installed")
    from _gguf_synth import simple
    g = tmp_path / "x.gguf"
    simple(g)
    with pytest.raises(ValueError, match="all full-precision sources must be of the same kind"):
        run_quantstatic(fa, q, full_alt=[str(g)])


# --------------------------------------------------------------------------- FP8 の量子化側

def _fp8_block(X, block=32):
    m, n = X.shape
    fmt = io.FP8_FORMATS["e4m3"]
    fmax = np.float32(iox.float_format_max(fmt))
    a = np.abs(X).reshape(m // block, block, n // block, block).max(axis=(1, 3)).astype(np.float32)
    s = (a / fmax).astype(np.float32)
    t = (X / np.repeat(np.repeat(s, block, 0), block, 1)).astype(np.float32)
    _, c = iox.round_to_format(t, fmt)
    return c.astype(np.uint8), s


def test_fp8_quantized_side_two_sources(tmp_path):
    rng = np.random.default_rng(3)
    A = {}
    for L in range(3):
        A[f"model.layers.{L}.mlp.down_proj.weight"] = bf16_round(
            rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
        A[f"model.layers.{L}.input_layernorm.weight"] = bf16_round(
            1 + 0.1 * rng.standard_normal(64).astype(np.float32))
    B = {k: (nudge(v, seed=i) if k.endswith("proj.weight") else v) for i, (k, v) in enumerate(A.items())}
    pick = {"model.layers.1.mlp.down_proj.weight", "model.layers.2.mlp.down_proj.weight"}
    q, qdt = {}, {}
    for k, v in A.items():
        if not k.endswith("proj.weight"):
            q[k] = v
            continue
        c, s = _fp8_block(B[k] if k in pick else v)
        q[k], qdt[k] = c, "F8_E4M3"
        q[k[:-len("weight")] + "weight_scale_inv"], qdt[k[:-len("weight")] + "weight_scale_inv"] = s, "F32"
    write_safetensors(str(tmp_path / "a" / "model.safetensors"), A)
    write_safetensors(str(tmp_path / "b" / "model.safetensors"), B)
    write_safetensors(str(tmp_path / "q" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "q" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [32, 32]}}, fh)
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_n_over_half_unexplained": 0}}
    fa, fb, fq = (str(tmp_path / k) for k in ("a", "b", "q"))
    one = run_quantstatic(fa, fq, declaration=decl)["results"]
    nrep = sorted(one["summary"]["requant"]["not_reproduced"])
    assert nrep and set(nrep) <= pick
    assert one["verdict"] == "fail"
    res = run_quantstatic(fa, fq, declaration=decl, full_alt=[fb])["results"]
    assert res["summary"]["requant"]["n_not_reproduced"] == 0
    assert res["verdict"] != "fail", _failed(res)
    for n in nrep:
        assert _row(res, n)["full_source"]["input"] == "full_alt[0]"
    assert _row(res, "model.layers.0.mlp.down_proj.weight")["full_source"]["input"] == "full"
    assert res["full_sources"]["consistency"]["consistent"]
    # 符号の書き換えは 2 つの元でも fail
    c = q[T].copy()
    c[3, 5] = (int(c[3, 5]) + 2) & 0xFF
    q[T] = c
    write_safetensors(str(tmp_path / "q" / "model.safetensors"), q, dtypes=qdt)
    bad = run_quantstatic(fa, fq, declaration=decl, full_alt=[fb])["results"]
    assert bad["verdict"] == "fail" and _row(bad, T)["full_source"]["agreement"] == "none"


# --------------------------------------------------------------------------- GGUF の量子化側

def _write_gguf(gguf, path, tensors):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(2)
    w.add_head_count(4)
    w.add_head_count_kv(2)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(["a", "b", "c", "<s>"])
    w.add_token_types([1] * 4)
    w.add_bos_token_id(3)
    for n, (a, qt) in tensors.items():
        if qt == "F32":
            w.add_tensor(n, a.astype(np.float32))
        elif qt == "F16":
            w.add_tensor(n, a.astype(np.float16))
        else:
            data = gguf.quants.quantize(a.astype(np.float32), gguf.GGMLQuantizationType[qt])
            w.add_tensor(n, data, raw_dtype=gguf.GGMLQuantizationType[qt])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _f16_nudge(X, seed):
    rng = np.random.default_rng(seed)
    h = X.astype(np.float16).reshape(-1).view(np.uint16).copy()
    idx = rng.choice(h.size, h.size // 20, replace=False)
    d = rng.choice([-1, 1], idx.size)                           # ±1 F16 ulp (丸めの向きの違い)
    mag = np.clip((h[idx] & 0x7FFF).astype(np.int64) + d, 1, 0x7BFF)
    h[idx] = (h[idx] & 0x8000) | mag.astype(np.uint16)
    return h.view(np.float16).astype(np.float32).reshape(X.shape)


def test_gguf_quantized_side_two_sources(tmp_path):
    gguf = pytest.importorskip("gguf")
    rng = np.random.default_rng(1)
    A = {f"blk.{L}.ffn_down.weight": (rng.standard_normal((64, 128)) * 0.02).astype(np.float16).astype(np.float32)
         for L in range(2)}
    A["blk.0.attn_norm.weight"] = (1 + 0.1 * rng.standard_normal(128)).astype(np.float16).astype(np.float32)
    B = {k: (_f16_nudge(v, i) if v.ndim == 2 else v) for i, (k, v) in enumerate(A.items())}
    _write_gguf(gguf, tmp_path / "a.gguf", {k: (v, "F16") for k, v in A.items()})
    _write_gguf(gguf, tmp_path / "b.gguf", {k: (v, "F16") for k, v in B.items()})
    src = {"blk.0.ffn_down.weight": A, "blk.1.ffn_down.weight": B}
    _write_gguf(gguf, tmp_path / "q.gguf", {k: ((src[k][k], "Q8_0") if k in src else (v, "F16"))
                                            for k, v in A.items()})
    fa, fb, fq = (str(tmp_path / k) for k in ("a.gguf", "b.gguf", "q.gguf"))
    one = run_quantstatic(fa, fq)["results"]
    assert one["summary"]["requant"]["not_reproduced"] == ["blk.1.ffn_down.weight"]
    res = run_quantstatic(fa, fq, full_alt=[fb])["results"]
    assert res["summary"]["requant"]["n_not_reproduced"] == 0
    r1 = _row(res, "blk.1.ffn_down.weight")
    assert r1["full_source"]["input"] == "full_alt[0]" and r1["full_source"]["agreement"] == "this_only"
    assert r1["full_source"]["relation"][0]["precision"] == "F16"
    assert r1["full_source"]["relation"][0]["max_ulp"] <= 1
    assert _row(res, "blk.0.ffn_down.weight")["full_source"]["input"] == "full"
    assert res["full_sources"]["consistency"]["consistent"]
    assert res["full_sources"]["chosen"]["by_source"] == {"full": 2, "full_alt[0]": 1}


# --------------------------------------------------------------------------- 元どうしの違いの測り方

def test_relate_counts_ulps_of_the_coarser_precision():
    a = bf16_round(np.array([1.0, 1.5, -2.0, 0.0, 3.0], np.float32))
    b = a.copy()
    b[1] = from_bf16_bits(to_bf16_bits(a[1:2]) + 1)[0]          # 1 ulp (丸めの向きの違い)
    b[3] = np.float32(-0.0)                                     # -0 と +0 は同じ
    r = MS.relate(a, b, "BF16", "BF16")
    assert r["n_differ"] == 1 and r["max_ulp"] == 1.0 and r["within"] is True
    assert r["ulp_hist"]["<=1"] == 1
    b[1] = from_bf16_bits(to_bf16_bits(a[1:2]) + 2)[0]          # 2 ulp は同じ値の丸めの違いを超える
    r = MS.relate(a, b, "BF16", "BF16")
    assert r["max_ulp"] == 2.0 and r["within"] is False and r["ulp_hist"]["(1,2]"] == 1
    # F32 と BF16 なら粗い BF16 の ulp で測る (BF16 への丸めの差は 0.5 ulp 以内)
    x = np.array([1.0 + 2 ** -10, 3.0], np.float32)
    r2 = MS.relate(x, bf16_round(x), "F32", "BF16")
    assert r2["precision"] == "BF16" and r2["max_ulp"] <= 0.5
    assert MS.relate(a, a[:4], "BF16", "BF16")["within"] is False
    big = a.copy()
    big[0] = 1.25
    assert MS.relate(a, big, "BF16", "BF16")["within"] is False      # 32 ulp
    many = np.array([from_bf16_bits(to_bf16_bits(a[i:i + 1]) + 1)[0] for i in range(5)], np.float32)
    rm = MS.relate(a, many, "BF16", "BF16")
    assert rm["frac_differ"] == 1.0 and rm["within"] is True          # 違う要素の割合は制限しない (記録だけ)
    # 量子化済みの元: 要素ごとの格子の間隔で測る (型の ulp より粗い方)
    sp = np.full(5, 0.5, np.float32)
    rq = MS.relate(a, a + np.float32(0.25), "F8_E4M3 with block scales", "BF16", sp_a=sp)
    assert rq["precision"] == "F8_E4M3 with block scales" and rq["max_ulp"] == 0.5 and rq["within"] is True


# --------------------------------------------------------------------------- CLI

def test_cli_full_alt(tmp_path):
    fa, fb, q, _, _ = mixed_pair(tmp_path)
    o = str(tmp_path / "qs.json")
    d = str(tmp_path / "d.json")
    with open(d, "w") as fh:
        json.dump(DECL, fh)
    assert cli.main(["quant", "static", fa, q, "--full-alt", fb, "--decl", d, "-o", o, "-q"]) == 0
    with open(o, "rb") as fh:
        assert fh.read() == determinism.dumps(run_quantstatic(fa, q, declaration=d, full_alt=[fb]))
    assert cli.main(["quant", "static", fa, q, "--decl", d, "-o", o, "-q"]) == 1
    assert cli.main(["quant", "static", fa, q, "--full-alt", str(tmp_path / "nosuch"), "-o", o, "-q"]) == 2


def test_no_source_reproduces_prefers_a_judged_source(tmp_path):
    """どの元でも再現しないとき、判定なしの元より判定ありの元の行を採る (判定ありの方が規則に掛かる)。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path / "a")
    full = S.toy_full(0)
    # 元 1: 量子化前と無関係な重み (判定なし)。元 2: 1 要素だけ書き換えた重み (判定あり、再現しない)
    rng = np.random.default_rng(9)
    f1 = str(tmp_path / "f1")
    write_safetensors(os.path.join(f1, "model.safetensors"),
                      {n: (bf16_round(v + rng.standard_normal(v.shape).astype(np.float32) * 0.01) if n == T else v)
                       for n, v in full.items()})
    f2 = str(tmp_path / "f2")
    x2 = dict(full)
    x2[T] = full[T].copy()
    x2[T].reshape(-1)[0] = bf16_round(np.array([x2[T].reshape(-1)[0] * 3 + 0.05], np.float32))[0]
    write_safetensors(os.path.join(f2, "model.safetensors"), x2)
    res = run_quantstatic(f1, q, full_alt=[f2], declaration=DECL, spectral=False)["results"]
    r = _row(res, T)
    fs = r["full_source"]
    assert fs["reproduced_on"] == [] and fs["agreement"] == "none"
    assert fs["input"] == "full_alt[0]" and fs["selected_by"].endswith("is judged")
    assert r["method_assessment"]["judged"] is True and res["verdict"] == "fail"


def test_bf16_and_fp8_block_scaled_sources_are_consistent(tmp_path):
    """元 1 = BF16、元 2 = その FP8 (E4M3 + 2 次元ブロックの weight_scale_inv、最近接丸め)。元どうしの違いは FP8 の格子の
    間隔 (FP8 の間隔 × ブロックのスケール) で測る: 最近接丸めなら半分の間隔 (と復元の BF16 の丸め) の内で、FP8 で 0 に
    なった小さな値も含めて元どうしは整合する。BF16 から量子化した配布物は元 1 で、FP8 を復元した値から量子化した
    配布物は元 2 で再現する。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    for n in lin:                                              # FP8 で 0 になる小さな値を入れる
        full[n].reshape(-1)[::97] = bf16_round(full[n].reshape(-1)[::97] * np.float32(1e-4))
    fp8, dts, deq = dict(full), {}, {}
    for i, n in enumerate(lin):
        c, sc, X = S.fp8_block(full[n], (16, 16), seed=i)
        fp8[n], fp8[n[:-len("weight")] + "weight_scale_inv"] = c, sc
        dts[n], dts[n[:-len("weight")] + "weight_scale_inv"] = "F8_E4M3", "F32"
        deq[n] = X
    fa, fb = str(tmp_path / "fa"), str(tmp_path / "fb")
    write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fp8, dtypes=dts)
    # 量子化側: 線形層の半分は BF16 から、残りは FP8 の復元値から
    from_fp8 = set(lin[1::2])
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=full, x_for=lambda n, X: deq[n] if n in from_fp8 else X)
    res = run_quantstatic(fa, q, full_alt=[fb], declaration=DECL)["results"]
    assert res["verdict"] == "pass", [(r["rule"], r.get("failures")) for r in res["declaration_check"]["rules"] if not r["ok"]] + [res["full_sources"]["consistency"].get("tensors_beyond")]
    for n in lin:
        fs = _row(res, n)["full_source"]
        rel = fs["relation"][0]
        assert rel["precision"] == "F8_E4M3 with block scales" and rel["within"] is True
        assert 0 < rel["max_ulp"] <= 0.6 and rel["frac_differ"] > 0
        assert fs["input"] == ("full_alt[0]" if n in from_fp8 else "full")
    c = res["full_sources"]["consistency"]
    assert c["consistent"] and c["n_tensors_beyond"] == 0
    assert res["full_sources"]["chosen"]["by_source"]["full_alt[0]"] == len(from_fp8)
    # 補助のテンソル (原盤のスケール) は「1 つの元にしか無い」に数えない
    assert c["n_tensors_not_compared"] == 0
    for n in lin:
        rel = _row(res, n)["full_source"]["relation"][0]
        assert rel["max_of_bound"] <= 1
    # 量子化済みの元を採った本数と、そのテンソルでの元どうしの最大の相対差が verdict の注記に出る (全テンソルの最大では
    # ない: BF16 の元を採ったテンソルの値は入れない)
    rd = max(_row(res, n)["full_source"]["relation"][0]["rel_diff"] for n in from_fp8)
    rd_all = max(p_["max_rel_diff"] for p_ in c["pairs"])
    assert f"{rd:.3g}" != f"{rd_all:.3g}"                      # 前提: 全テンソルの最大とは違う値
    vn = [n for n in res["verdict_notes"] if "dequantized" in n]
    assert len(vn) == 1 and vn[0].startswith(f"{len(from_fp8)} tensor(s) were taken from a full-precision source "
                                             "that is itself quantized") and f"{rd:.3g}" in vn[0]
    assert "full_source.relation[].rel_diff" in vn[0]
    # 原盤は最大値の規則の格子 (全ブロックの最大の符号が 448 で、格子の条件を満たす)。全符号が 0 のブロックは無い
    for n in lin:
        g = _row(res, n)["full_source"]["relation"][0]["full_grid"]["full_alt[0]"]
        assert g == {"n_blocks": g["n_blocks"], "n_blocks_all_zero": 0, "n_blocks_coarse": 0, "ok": True}
    assert c["n_tensors_coarse_grid"] == 0 and c["grid_rule"] == MS.GRID_RULE
    assert not any("grid coarser" in n for n in res["verdict_notes"])


# --------------------------------------------------------------------------- 1 つの元にしか無いテンソル・組・和と積

def test_tensor_on_one_source_only_is_not_compared_and_not_pass(tmp_path):
    """元 1 だけでは fail する入力 (量子化側のテンソルが元 1 に無い) は、そのテンソルを持つ元 2 を足しても pass に
    ならない: 比べられないテンソルは元どうしの整合の規則で数え、所見が出る。一致の区分は single_source。"""
    fa, fb, q, A, B = mixed_pair(tmp_path, pick=lambda n: n == T)   # T は B から量子化 (B では再現する)
    A2 = {k: v for k, v in A.items() if k != T}                     # 元 1 から T を外す
    write_safetensors(os.path.join(fa, "model.safetensors"), A2)
    one = run_quantstatic(fa, q, declaration=DECL)["results"]
    assert one["verdict"] == "fail" and "allow_unmatched=false" in _failed(one)
    rep = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])
    res = rep["results"]
    r = _row(res, T)
    fs = r["full_source"]
    assert fs["available_on"] == ["full_alt[0]"] and fs["agreement"] == "single_source" and fs["relation"] == []
    assert fs["reproduced_on"] == ["full_alt[0]"]
    assert res["counts"]["unmatched_quant"] == 0                    # 量子化側の対応なしは元ごとの積
    c = res["full_sources"]["consistency"]
    assert c["n_tensors_not_compared"] == 1 and c["not_compared"] == [T] and not c["consistent"]
    assert c["n_tensors_beyond"] == 0
    assert res["verdict"] == "fail" and _failed(res) == ["allow_inconsistent_sources=false"]
    rule = next(x for x in res["declaration_check"]["rules"] if x["rule"] == "allow_inconsistent_sources=false")
    assert rule["observed"]["n_tensors_not_compared"] == 1 and rule["n_checked"] == len(res["rows"])
    fd = [f for f in res["findings"] if f["kind"] == "full_sources_tensor_on_one_source"]
    assert len(fd) == 1 and fd[0]["level"] == "warning" and fd[0]["detail"]["count"] == 1
    assert fd[0]["detail"]["examples"] == [T]
    assert not [f for f in res["findings"] if f["kind"] == "full_sources_inconsistent"]
    # 規則を宣言で緩めても pass にならない (判定なし)
    rel = run_quantstatic(fa, q, declaration=_decl(allow_inconsistent_sources=True), full_alt=[fb])["results"]
    assert rel["verdict"] == "not_judged"
    assert "allow_inconsistent_sources = true" in rel["declaration_check"]["coverage"]["uncovered"]["NVFP4"]


def test_unmatched_quant_is_the_intersection_over_sources(tmp_path):
    """量子化側の対応なしは、どの元にも無い名前だけ (元ごとの積)。フル精度側の対応なしは、どれかの元にあって量子化側に
    無い名前 (和)。"""
    fa, fb, q, A, B = mixed_pair(tmp_path, pick=lambda n: False)
    U = "model.layers.0.mlp.up_proj.weight"
    write_safetensors(os.path.join(fa, "model.safetensors"), {k: v for k, v in A.items() if k != T})
    write_safetensors(os.path.join(fb, "model.safetensors"), {k: v for k, v in B.items() if k != U})
    res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    assert res["counts"]["unmatched_quant"] == 0 and res["counts"]["matched"] == len(A)
    assert _row(res, T)["full_source"]["available_on"] == ["full_alt[0]"]
    assert _row(res, U)["full_source"]["available_on"] == ["full"]
    assert res["full_sources"]["consistency"]["not_compared"] == sorted([T, U])
    # T がどちらの元にも無ければ量子化側の対応なし
    write_safetensors(os.path.join(fb, "model.safetensors"), {k: v for k, v in B.items() if k != T})
    res2 = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    assert res2["counts"]["unmatched_quant"] == 1 and res2["counts"]["matched"] == len(A) - 1
    assert res2["full_sources"]["consistency"]["n_tensors_not_compared"] == 0


def test_two_sources_with_different_group_amax(tmp_path):
    """大域スケールを共有する組 (gate/up) の最大値が元によって違う (B は組の最大の要素 (up にある) だけ 1 ulp 小さい):
    組の最大値は測る元から取るので、B から量子化した組は B でだけ再現し、A では再現しない (A の組の最大値では大域
    スケールが合わない。B の格納の大域スケールは A の最大値の規則より細かいので、格納の大域スケールの規則でも A では
    再現しない)。元どうしは整合する。"""
    A = S.toy_full(0)
    G, U = "model.layers.0.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight"
    B = dict(A)
    amax = max(float(np.abs(A[G]).max()), float(np.abs(A[U]).max()))
    Xu = A[U].copy().reshape(-1)
    i = int(np.abs(Xu).argmax())
    if abs(float(Xu[i])) < amax:                     # up の最大を組の最大に (組の最大値を変える)
        Xu[i] = np.float32(np.sign(Xu[i]) * amax)
    Xu[i] = from_bf16_bits(to_bf16_bits(Xu[i:i + 1]) - 1)[0]
    B[U] = Xu.reshape(A[U].shape)
    assert float(np.abs(B[U]).max()) < amax and float(np.abs(B[G]).max()) < float(np.abs(B[U]).max())
    fa, fb, q, _, _ = mixed_pair(tmp_path, pick=lambda n: n in (G, U), B=B)
    one = run_quantstatic(fa, q, declaration=DECL)["results"]
    for n in (G, U):                                 # A だけでは組のどちらも再現しない
        assert _row(one, n)["requant"]["reproduced"] is False
    res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    for n in (G, U):
        fs = _row(res, n)["full_source"]
        assert fs["reproduced_on"] == ["full_alt[0]"] and fs["input"] == "full_alt[0]"
        assert fs["relation"][0]["within"] is True
    # gate は B の組の最大値 (up の最大) でだけ再現する: 組の最大値をほかの元から取ると再現しない
    assert _row(res, G)["requant"]["reproduced_by"] == ["group_amax:div"]
    assert _row(res, U)["requant"]["reproduced_by"] == ["tensor_amax:div"]
    assert res["verdict"] == "pass", _failed(res)


# --------------------------------------------------------------------------- 「再現した」の 3 つの条件 (1 つずつ)

def _qrow(**kw):
    r = {"kind": "nvfp4", "stats": {"n_over_half_unexplained": 0, "n_code_mismatch_unexplained": 0},
         "requant": {"attempted": True, "bytes_identical": True}, "method_assessment": {"judged": True}}
    for k, v in kw.items():
        if k in ("n_over_half_unexplained", "n_code_mismatch_unexplained"):
            r["stats"][k] = v
        else:
            r[k] = v
    return r


def test_row_reproduces_each_condition_alone():
    qk = ("nvfp4", "fp8")
    assert MS.row_reproduces(_qrow(), qk) is True
    # 再量子化だけが再現しない
    assert MS.row_reproduces(_qrow(requant={"attempted": True, "bytes_identical": False}), qk) is False
    # 再量子化を試みなかった (保証なしの型) なら、その条件は掛からない
    assert MS.row_reproduces(_qrow(requant={"attempted": False}), qk) is True
    # 説明できない 0.5 超だけ / 説明できない符号の食い違いだけ
    assert MS.row_reproduces(_qrow(n_over_half_unexplained=1), qk) is False
    assert MS.row_reproduces(_qrow(n_code_mismatch_unexplained=1), qk) is False
    # データからの判定なしだけ
    assert MS.row_reproduces(_qrow(method_assessment={"judged": False}), qk) is False
    # 未対応・形の食い違いは再現しない。量子化されていない行は値の一致
    assert MS.row_reproduces({"kind": "unsupported"}, qk) is False
    assert MS.row_reproduces({"kind": "shape_mismatch"}, qk) is False
    assert MS.row_reproduces({"kind": "unquantized", "identical": True}, qk) is True
    assert MS.row_reproduces({"kind": "unquantized", "identical": False}, qk) is False


# --------------------------------------------------------------------------- 宣言の中身の規則は全部の元の測定値に

def test_content_rules_apply_to_every_source(tmp_path):
    """宣言の中身の規則は採った元だけでなく、そのテンソルを持つ全部の元の測定値に当てる。採った元の値ちょうどを上限に
    宣言すると、採らなかった元の値がそれより大きいテンソルで fail し、失敗の行に元の識別が付く。"""
    fa, fb, q, A, B = mixed_pair(tmp_path, pick=lambda n: n == T)
    res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    r = _row(res, T)
    assert r["full_source"]["input"] == "full_alt[0]"
    o = r["full_source"]["others"][0]
    mine = r["stats"]["tensor_rel_error"]
    theirs = o["rule_values"]["tensor_rel_error"]
    assert theirs > mine
    lim = {t: 1.0 for t in ("NVFP4",)}
    lim["NVFP4"] = float(np.nextafter(theirs, 0))          # 採った元の値は満たし、採らなかった元の値は超える上限
    # T だけを測る (ほかのテンソルの採った元の値に上限が掛からないように)
    res2 = run_quantstatic(fa, q, declaration=_decl(max_tensor_rel_error=lim), full_alt=[fb], names=[T])["results"]
    assert res2["verdict"] == "fail" and _failed(res2) == ["max_tensor_rel_error"]
    fails = next(x for x in res2["declaration_check"]["rules"]
                 if x["rule"] == "max_tensor_rel_error")["observed"]["failures"]
    assert [f["tensor"] for f in fails] == [f"{T} (full)"]
    # 採った元だけに当てていたら満たしていた (上限は採った元の値以上)
    assert _row(res2, T)["stats"]["tensor_rel_error"] <= lim["NVFP4"]
    # spectral_ratio_max も全部の元で: 規則の照合本数は採った行 + ほかの元の行
    sp = next(x for x in res["declaration_check"]["rules"] if x["rule"] == "spectral_ratio_max")
    n_q = sum(1 for x in res["rows"] if "stats" in x)
    assert sp["n_checked"] == 2 * n_q


def test_relate_bound_is_half_spacing_on_each_side():
    """元どうしの違いの上限は要素ごとに 0.5 × 間隔a + 0.5 × 間隔b (復元した元は BF16 の半 ulp を足す)。"""
    a = bf16_round(np.array([1.0, 1.5, -2.0, 3.0], np.float32))
    # F32 と BF16: 上限は 0.5 BF16 ulp + 0.5 F32 ulp。0.75 BF16 ulp の差は超える (旧来の「大きい方の 1 ulp」では内側)
    x = a.copy()
    x[1] = np.float32(1.5 + 0.75 * 2 ** -7)
    r = MS.relate(x, a, "F32", "BF16")
    assert r["max_ulp"] == 0.75 and r["within"] is False and r["max_of_bound"] > 1
    x[1] = np.float32(1.5 + 0.5 * 2 ** -7)
    assert MS.relate(x, a, "F32", "BF16")["within"] is True
    # 復元した元 (間隔 0.5): 上限 = 0.25 + 0.5 × BF16 ulp(at 1.5) + 0.5 × BF16 ulp
    sp = np.full(4, 0.5, np.float32)
    rq = MS.relate(a + np.float32(0.25), a, "F8_E4M3 with block scales", "BF16", sp_a=sp)
    assert rq["within"] is True and rq["max_of_bound"] < 1
    rq2 = MS.relate(a + np.float32(0.3), a, "F8_E4M3 with block scales", "BF16", sp_a=sp)
    assert rq2["within"] is False


def test_relate_dequant_side_adds_half_a_bf16_ulp():
    """復元した元の側に足す BF16 の半 ulp の項: 上限 = 0.5 × 間隔 + 0.5 × BF16 ulp (BF16 の元) + 0.5 × BF16 ulp (復元の
    丸め)。差が「0.5 間隔 + 0.5 ulp」と「0.5 間隔 + 1 ulp」の間なら内、「0.5 間隔 + 1 ulp」のすぐ外なら外。"""
    a = np.array([1.0], np.float32)                     # BF16 の値。差を足した値の ulp も 2^-7 ([1, 2) の範囲)
    u = 2.0 ** -7
    sp = np.full(1, 0.5, np.float32)
    inside = MS.relate(a + np.float32(0.25 + 0.75 * u), a, "F8_E4M3 with block scales", "BF16", sp_a=sp)
    assert inside["within"] is True and 0.9 < inside["max_of_bound"] < 1
    outside = MS.relate(a + np.float32(0.25 + 1.25 * u), a, "F8_E4M3 with block scales", "BF16", sp_a=sp)
    assert outside["within"] is False and 1 < outside["max_of_bound"] < 1.1
    # 復元した元が b の側でも同じ
    inside_b = MS.relate(a, a + np.float32(0.25 + 0.75 * u), "BF16", "F8_E4M3 with block scales", sp_b=sp)
    assert inside_b["within"] is True and 0.9 < inside_b["max_of_bound"] < 1
    outside_b = MS.relate(a, a + np.float32(0.25 + 1.25 * u), "BF16", "F8_E4M3 with block scales", sp_b=sp)
    assert outside_b["within"] is False and 1 < outside_b["max_of_bound"] < 1.1
    # 両側が復元した元なら両側に足す
    both = MS.relate(a + np.float32(0.5 + 0.75 * u), a, "F8_E4M3 with block scales", "F8_E4M3 with block scales",
                     sp_a=sp, sp_b=sp)
    assert both["within"] is True


def test_step_ratio_range_applies_to_every_source(tmp_path):
    """step_ratio_range も、そのテンソルを持つ全部の元の測定値に当てる: 採った元の範囲は満たし、採らなかった元の範囲が
    外れる上限を宣言すると fail し、失敗の行に元の識別が付く。T は 2% 大きくした元 B から量子化する (A ではブロックの
    最大値が小さいので step 比が大きい)。元どうしの整合の規則は外して、step 比の規則だけを見る。"""
    A, _ = two_sources()
    B = dict(A)
    B[T] = bf16_round(A[T] * np.float32(1.02))
    fa, fb, q, _, _ = mixed_pair(tmp_path, pick=lambda n: n == T, B=B)
    d0 = _decl(allow_inconsistent_sources=True)
    res = run_quantstatic(fa, q, declaration=d0, full_alt=[fb], names=[T])["results"]
    r = _row(res, T)
    assert r["full_source"]["input"] == "full_alt[0]"
    mine = r["stats"]["blocks"]["step_ratio"]
    theirs = r["full_source"]["others"][0]["rule_values"]["blocks"]["step_ratio"]
    assert theirs["max"] > mine["max"]                  # 前提: 採らなかった元の step 比の上端が大きい
    rng = [min(mine["min"], theirs["min"]), float(np.nextafter(theirs["max"], 0))]
    assert rng[0] <= mine["min"] and mine["max"] <= rng[1]
    d1 = _decl(allow_inconsistent_sources=True, step_ratio_range={"NVFP4": rng})
    res2 = run_quantstatic(fa, q, declaration=d1, full_alt=[fb], names=[T])["results"]
    assert res2["verdict"] == "fail" and _failed(res2) == ["step_ratio_range"]
    fails = next(x for x in res2["declaration_check"]["rules"] if x["rule"] == "step_ratio_range")["observed"]["failures"]
    assert [f["tensor"] for f in fails] == [f"{T} (full)"]


def test_no_source_reproduces_skips_an_unsupported_source(tmp_path):
    """どの元でも再現しないとき、未対応 (読めない配置) の元の行は「判定ありの最初の元」に数えず、判定ありの元の行を
    採る。範囲の外の所見の detail に、どれかの元で測れなかった本数が出る。"""
    full = S.toy_full(0)
    _, q, _ = S.write_nvfp4_pair(tmp_path / "a", full=full)
    c, sc, _ = S.fp8_block(full[T], (16, 16))
    f1 = str(tmp_path / "f1")                           # 元 1: T は FP8 E5M2 (復元の配置に無い = 未対応)
    v1 = dict(full)
    v1[T] = c
    v1[T[:-len("weight")] + "weight_scale_inv"] = sc
    write_safetensors(os.path.join(f1, "model.safetensors"), v1,
                      dtypes={T: "F8_E5M2", T[:-len("weight")] + "weight_scale_inv": "F32"})
    f2 = str(tmp_path / "f2")                           # 元 2: 1 要素だけ書き換えた重み (判定あり、再現しない)
    v2 = dict(full)
    v2[T] = full[T].copy()
    v2[T].reshape(-1)[0] = bf16_round(np.array([v2[T].reshape(-1)[0] * 3 + 0.05], np.float32))[0]
    write_safetensors(os.path.join(f2, "model.safetensors"), v2)
    res = run_quantstatic(f1, q, full_alt=[f2], declaration=DECL, spectral=False)["results"]
    r = _row(res, T)
    fs = r["full_source"]
    assert fs["reproduced_on"] == [] and fs["agreement"] == "none"
    assert fs["others"][0]["input"] == "full" and fs["others"][0]["kind"] == "unsupported"
    assert fs["input"] == "full_alt[0]" and fs["selected_by"].endswith("is judged") and r["kind"] == "nvfp4"
    assert res["verdict"] == "fail"
    fd = next(f for f in res["findings"] if f["kind"] == "full_sources_inconsistent")
    assert fd["detail"]["n_tensors_with_unsupported_source"] == 1
    assert fd["detail"]["unsupported_source_examples"] == [T]


def test_relaxed_sources_rule_reason_comes_first_for_unquantized(tmp_path):
    """allow_inconsistent_sources: true で量子化されていないテンソルが被覆の外になったとき、判定なしの理由の先頭は
    「元どうしが違うので判定なし。規則を足しても被覆されない」(量子化の型の被覆の不足だけを読まない)。"""
    A, _ = two_sources()
    N0 = "model.layers.0.input_layernorm.weight"
    M = dict(A)
    M[N0] = bf16_round(A[N0] * np.float32(1.5))
    fa, fm = str(tmp_path / "fa"), str(tmp_path / "fm")
    write_safetensors(os.path.join(fa, "model.safetensors"), A)
    write_safetensors(os.path.join(fm, "model.safetensors"), M)
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=A)
    res = run_quantstatic(fa, q, declaration=_decl(allow_inconsistent_sources=True), full_alt=[fm])["results"]
    dc = res["declaration_check"]
    assert res["verdict"] == "not_judged" and "unquantized tensors" in dc["coverage"]["uncovered"]
    assert dc["not_judged_reason"].startswith("1 tensor(s) (unquantized tensors: 1) differ between the full-precision "
                                              "sources")
    assert "whatever rules are declared" in dc["not_judged_reason"].split("; 1 ")[0]


def test_merge_entry_lists_full_alt_and_verdict_notes(tmp_path):
    """まとめの 1 件に full_alt の名前と、2 つ目以降の元で再現した旨の verdict の注記が載る。"""
    from kbi import reporting as R
    fa, fb, q, _, _ = mixed_pair(tmp_path)
    rep = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])
    p = str(tmp_path / "qs.json")
    determinism.write_report(p, rep)
    m = R.merge_reports(R.load_reports([p]))
    e = m["results"]["checks"][0]
    assert e["targets"]["full_alt"] == ["full_b"] and e["targets"]["full"] == os.path.basename(fa)
    assert any("user's statement" in n for n in e["verdict_notes"])
    assert "user's statement" in R.to_markdown(m)
    assert not any("一致しない" in n for n in m["results"]["notes"])


def test_unquantized_tensor_equal_to_dequantized_fp8_source(tmp_path):
    """量子化側で量子化されていない (BF16 の) テンソルが FP8 の元を復元した値そのもの: 元が 1 つ (BF16) では一致しないが、
    FP8 の元を足すとその元で一致し、元どうしは整合し、FP8 の元のスケールは対応しなかった名前に数えない。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    U = "model.layers.1.mlp.down_proj.weight"
    fp8, dts, deq = dict(full), {}, {}
    for i, n in enumerate(lin):
        c, sc, X = S.fp8_block(full[n], (16, 16), seed=i)
        fp8[n], fp8[n[:-len("weight")] + "weight_scale_inv"] = c, sc
        dts[n], dts[n[:-len("weight")] + "weight_scale_inv"] = "F8_E4M3", "F32"
        deq[n] = X
    fa, fb = str(tmp_path / "fa"), str(tmp_path / "fb")
    write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fp8, dtypes=dts)
    qfull = dict(full)
    qfull[U] = bf16_round(deq[U])                       # 量子化側の U は FP8 の元を復元した値 (BF16)
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=qfull, quantize_names=[n for n in lin if n != U])
    one = run_quantstatic(fa, q, declaration=DECL)["results"]
    assert _row(one, U)["kind"] == "unquantized" and _row(one, U)["identical"] is False
    assert one["verdict"] == "fail" and "unquantized_identical" in _failed(one)
    rep = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])
    res = rep["results"]
    r = _row(res, U)
    fs = r["full_source"]
    assert fs["input"] == "full_alt[0]" and fs["reproduced_on"] == ["full_alt[0]"] and fs.get("dequantized") is True
    assert r["kind"] == "unquantized" and r["identical"] is True and r["full_side_dequant"]["scale"].endswith(
        "weight_scale_inv")
    assert fs["relation"][0]["within"] is True and fs["relation"][0]["precision"] == "F8_E4M3 with block scales"
    assert res["counts"]["unmatched_full"] == 0
    assert res["verdict"] == "pass", _failed(res)
    # 元が 1 つ (FP8 の元だけ) でも同じ扱い: U はその元の復元値と一致する
    only_fp8 = run_quantstatic(fb, q, declaration=DECL)["results"]
    ru = _row(only_fp8, U)
    assert ru["kind"] == "unquantized" and ru["identical"] is True and "full_side_dequant" in ru
    assert only_fp8["counts"]["unsupported"] == 0
    # 採った行から full_source を除くと、その元だけで実行した行と同じ (元を足しても、その元での測定は変わらない)
    single = {"full": run_quantstatic(fa, q, declaration=DECL)["results"], "full_alt[0]": only_fp8}
    for r in res["rows"]:
        mine = {k: v for k, v in r.items() if k != "full_source"}
        alone = _row(single[r["full_source"]["input"]], r["tensor"])
        assert determinism.dumps(mine) == determinism.dumps(alone), r["tensor"]


def _master_fp8(full, lin):
    """線形層を FP8 (E4M3 + 16×16 ブロックの weight_scale_inv、最大値の規則) にした原盤と、その復元値。"""
    fp8, dts, deq = dict(full), {}, {}
    for i, n in enumerate(lin):
        c, sc, X = S.fp8_block(full[n], (16, 16), seed=i)
        fp8[n], fp8[n[:-len("weight")] + "weight_scale_inv"] = c, sc
        dts[n], dts[n[:-len("weight")] + "weight_scale_inv"] = "F8_E4M3", "F32"
        deq[n] = X
    return fp8, dts, deq


def test_single_fp8_master_benign_distribution_passes(tmp_path):
    """原盤 (FP8 + ブロックのスケール) だけを元 1 つで渡す: 線形層を原盤の復元値から NVFP4 にし、1 本は原盤の復元値の
    BF16 のまま持つ良性の配布物は pass (量子化されていないテンソルも原盤の復元値と比べ、原盤のスケールは対応しなかった
    名前に数えない)。復元値と 1 要素でも違えば一致しない。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    U = "model.layers.1.mlp.down_proj.weight"
    fp8, dts, deq = _master_fp8(full, lin)
    fb = str(tmp_path / "fb")
    write_safetensors(os.path.join(fb, "model.safetensors"), fp8, dtypes=dts)
    qfull = dict(full)
    qfull[U] = deq[U]
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=qfull, quantize_names=[n for n in lin if n != U],
                                 x_for=lambda n, X: deq[n])
    rep = run_quantstatic(fb, q, declaration=DECL)
    res = rep["results"]
    assert res["verdict"] == "pass", _failed(res)
    assert res["counts"]["unmatched_full"] == 0 and res["counts"]["unsupported"] == 0
    assert res["mapping"]["full_side_dequant_scales"]["count"] == len(lin)
    r = _row(res, U)
    assert r["kind"] == "unquantized" and r["identical"] is True and r["n_unequal"] == 0
    assert any(n.startswith("with NVFP4 on the quantized side, an unquantized tensor") for n in rep["notes"])
    assert "full_sources" not in res and "full_alt" not in rep["inputs"]


@pytest.mark.parametrize("dtype", ["BF16", "F32"])
def test_dequant_compare_needs_identical_values(tmp_path, dtype):
    """量子化されていないテンソルと原盤の復元値の比較は値の完全一致: 1 要素だけ最小の差 (BF16 なら 1 ulp、F32 なら
    1 F32 ulp) で違えば一致しない (元が 1 つでも 2 つでも)。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    U = "model.layers.1.mlp.down_proj.weight"
    fp8, dts, deq = _master_fp8(full, lin)
    fa, fb = str(tmp_path / "fa"), str(tmp_path / "fb")
    write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fp8, dtypes=dts)
    Y = deq[U].copy()
    k = int(np.abs(Y).reshape(-1).argmax())
    if dtype == "BF16":
        Y.reshape(-1)[k] = from_bf16_bits(to_bf16_bits(Y.reshape(-1)[k:k + 1]) + 1)[0]
    else:
        Y.reshape(-1)[k] = np.nextafter(Y.reshape(-1)[k], np.float32(np.inf), dtype=np.float32)
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=full, quantize_names=[n for n in lin if n != U],
                                 extra={U: (Y, dtype)})
    for res in (run_quantstatic(fb, q, declaration=DECL)["results"],
                run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]):
        r = _row(res, U)
        on_b = r if "full_source" not in r or r["full_source"]["input"] == "full_alt[0]" else None
        if on_b is None:                                    # 元 2 つ: 採らなかった元 (原盤) の要約で見る
            o = next(o for o in r["full_source"]["others"] if o["input"] == "full_alt[0]")
            assert o["kind"] == "unquantized" and o["identical"] is False and o["reproduces"] is False
        else:
            assert on_b["kind"] == "unquantized" and on_b["identical"] is False and on_b["n_unequal"] == 1
        assert res["verdict"] == "fail"


def test_dequant_compare_is_not_used_without_nvfp4(tmp_path):
    """量子化側に NVFP4 が無い入力 (FP8 の量子化側) では、量子化されていないテンソルを原盤の復元値と比べない (元が
    1 つでも 2 つでも従来どおり)。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    U = "model.layers.1.mlp.down_proj.weight"
    fp8, dts, deq = _master_fp8(full, lin)
    fa, fb = str(tmp_path / "fa"), str(tmp_path / "fb")
    write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fp8, dtypes=dts)
    q, qdt = {}, {}
    for k, v in full.items():
        if k in lin and k != U:
            c, sc = _fp8_block(v, 16)
            q[k], qdt[k] = c, "F8_E4M3"
            q[k[:-len("weight")] + "weight_scale_inv"], qdt[k[:-len("weight")] + "weight_scale_inv"] = sc, "F32"
        else:
            q[k] = deq[U] if k == U else v
    fq = str(tmp_path / "q")
    write_safetensors(os.path.join(fq, "model.safetensors"), q, dtypes=qdt)
    with open(os.path.join(fq, "config.json"), "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [16, 16]}}, fh)
    for rep in (run_quantstatic(fb, fq, declaration=DECL), run_quantstatic(fa, fq, declaration=DECL, full_alt=[fb])):
        res = rep["results"]
        assert not any("full_side_dequant" in r for r in res["rows"])
        assert "full_side_dequant_scales" not in res["mapping"]
        assert not any("an unquantized tensor of the quantized side is compared" in n for n in rep["notes"])
        r = _row(res, U)
        on_b = r if "full_source" not in r else next(o for o in r["full_source"]["others"] if o["input"] == "full_alt[0]")
        assert on_b["kind"] == "unsupported"


def _fp8_coarse(X, K, block=16):
    """FP8 + ブロックのスケールの元。ただしスケールは最大値の規則の K 倍 (格子が K 倍粗い)。返り値 (符号, スケール, 復元)。"""
    m, n = X.shape
    sm, sn = -(-m // block), -(-n // block)
    sc = np.zeros((sm, sn), np.float32)
    for i in range(sm):
        for j in range(sn):
            a = np.abs(X[i * block:(i + 1) * block, j * block:(j + 1) * block]).max()
            sc[i, j] = np.float32(a / 448.0 * K) if a > 0 else np.float32(1.0)
    Sx = np.repeat(np.repeat(sc, block, 0), block, 1)[:m, :n]
    q = (X / Sx).astype(np.float32)
    codes = S.e4m3_encode(np.abs(q)) | (np.signbit(q).astype(np.uint8) << 7)
    val = np.where(codes & 0x80, -S.E4[codes & 0x7F], S.E4[codes & 0x7F]).astype(np.float32)
    return codes.astype(np.uint8), sc, bf16_round((val * Sx).astype(np.float32))


SI = T[:-len("weight")] + "weight_scale_inv"


def _coarse_case(root, e, unquantized, single=False):
    """スケールを最大値の規則の 2^e 倍にした FP8 の元 (fb。T だけ FP8、ほかは BF16) と BF16 の元 (fa)。unquantized:
    量子化側の T を BF16 のまま、その元の復元値にする (偽なら T をその復元値から NVFP4 に量子化)。single: 元を fb
    だけにする (fa は作らない)。返り値 (fa, fb, q, 符号)。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    c, sc, Xc = _fp8_coarse(full[T], 2.0 ** e)
    fb_vals = dict(full)
    fb_vals[T] = c
    fb_vals[SI] = sc
    fa, fb = str(root / "fa"), str(root / "fb")
    if not single:
        write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fb_vals, dtypes={T: "F8_E4M3", SI: "F32"})
    if unquantized:
        qfull = dict(full)
        qfull[T] = bf16_round(Xc)
        _, q, _ = S.write_nvfp4_pair(root / "q", full=qfull, quantize_names=[n for n in lin if n != T])
    else:
        _, q, _ = S.write_nvfp4_pair(root / "q", full=full, x_for=lambda n, X: Xc if n == T else X)
    return fa, fb, q, c


def _block_max(c):
    from kbi.checks.quantformats import nvfp4 as NV
    return NV._block_max_codes(c, [16, 16], c.shape)


@pytest.mark.parametrize("unquantized", [False, True], ids=["quantized", "unquantized"])
@pytest.mark.parametrize("e", [0, 1, 2, 13, 14, 15, 18, 24])
def test_coarse_grid_source_is_not_pass(tmp_path, e, unquantized):
    """スケールを最大値の規則の K = 2^e 倍にした FP8 の元 (BF16 の元と 2 つ渡す): 最近接丸めなので「両側の間隔の半分の和」
    の上限には収まりうるが、その上限は元が持つスケールに比例する。0 でない符号を持つ各ブロックで最大の |符号| が 224
    (448 の半分) 以上であることを求めるので、量子化側の T を (量子化して、または BF16 のまま) その元から作った配布物は、
    K = 1, 2 (最大の符号 448, 224。境界は内側) なら良性として pass、K >= 4 では pass にならない。K = 2^24 では全符号が 0
    で、全符号が 0 のブロックは間隔 0 で比べるので範囲の外。"""
    fa, fb, q, c = _coarse_case(tmp_path, e, unquantized)
    bmax = _block_max(c)
    res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    r = _row(res, T)
    fs = r["full_source"]
    rel = fs["relation"][0]
    g = rel["full_grid"]["full_alt[0]"]
    c_ = res["full_sources"]["consistency"]
    assert c_["grid_rule"] == MS.GRID_RULE
    on_b = r if fs["input"] == "full_alt[0]" else next(o for o in fs["others"] if o["input"] == "full_alt[0]")
    if e <= 1:
        assert int(bmax.max()) == (0x7E if e == 0 else 0x76) and int(bmax[bmax > 0].min()) >= 0x76
        assert g["ok"] is True and g["n_blocks_coarse"] == 0 and "coarse_grid" not in rel and rel["within"] is True
        assert res["verdict"] == "pass", _failed(res)
        assert fs["input"] == "full_alt[0]" and fs.get("dequantized") is True
        assert r["kind"] == ("unquantized" if unquantized else "nvfp4") and not r.get("full_side_grid_coarse")
        assert c_["n_tensors_coarse_grid"] == 0 and c_["n_tensors_beyond"] == 0
        assert not any(f["kind"] == "full_side_grid_coarse" for f in res["findings"])
        assert not any("does not meet the grid rule" in n for n in res["verdict_notes"])
        return
    assert res["verdict"] == "fail" and "allow_inconsistent_sources=false" in _failed(res)
    assert rel["within"] is False and c_["tensors_beyond"] == [T]
    if e < 24:                                          # 0 でない符号のブロックがある: 格子の条件で外れる
        assert int(bmax.max()) < 0x76
        assert g["ok"] is False and g["n_blocks_coarse"] > 0 and rel["coarse_grid"] == ["full_alt[0]"]
        # その元では比べない (未対応。読めない配置の数には入れない)
        assert on_b["kind"] == "unsupported" and on_b["full_side_grid_coarse"] is True
        assert "grid_rule" in on_b["reason"] and fs["input"] == "full"
        assert c_["n_tensors_coarse_grid"] == 1 and c_["coarse_grid"] == [T]
        assert "n_tensors_beyond_with_unsupported_source" not in c_
        fd = next(f for f in res["findings"] if f["kind"] == "full_sources_inconsistent")
        assert fd["detail"]["n_tensors_coarse_grid"] == 1 and fd["detail"]["coarse_grid_examples"] == [T]
        assert "n_tensors_with_unsupported_source" not in fd["detail"]
    else:                                               # 全符号が 0: 格子の条件は満たすが、間隔 0 で比べて外れる
        assert int(bmax.max()) == 0
        assert g["ok"] is True and g["n_blocks_all_zero"] == g["n_blocks"] and "coarse_grid" not in rel
        assert rel["max_of_bound"] > 1
    # 規則を緩めても pass にならない (判定なしまで)
    rel_ = run_quantstatic(fa, q, declaration=_decl(allow_inconsistent_sources=True), full_alt=[fb])["results"]
    assert rel_["verdict"] in ("not_judged", "fail"), _failed(rel_)


@pytest.mark.parametrize("unquantized", [False, True], ids=["quantized", "unquantized"])
@pytest.mark.parametrize("e", [0, 1, 2, 13, 14, 15, 18])
def test_coarse_grid_single_source_is_not_pass(tmp_path, e, unquantized):
    """元が 1 つ (FP8 + ブロックのスケールの元だけ) でも格子の条件を当てる: K = 1, 2 は良性として pass。K >= 4 では、その
    テンソルを比べず未対応にする (行に理由と照合の数)。既定の規則 allow_unsupported=false で fail、allow_unsupported:
    true でも判定なしまで (被覆の外)。"""
    _, fb, q, _ = _coarse_case(tmp_path, e, unquantized, single=True)
    rep = run_quantstatic(fb, q, declaration=DECL)
    res = rep["results"]
    r = _row(res, T)
    fsd = r["full_side_dequant"] if unquantized else r["scheme"]["full_side_dequant"]
    if e <= 1:
        assert res["verdict"] == "pass", _failed(res)
        assert r["kind"] == ("unquantized" if unquantized else "nvfp4") and fsd["grid"]["ok"] is True
        assert not any("grid coarser" in n for n in res["verdict_notes"])
        return
    assert r["kind"] == "unsupported" and r["full_side_grid_coarse"] is True
    assert fsd["grid"]["ok"] is False and fsd["grid"]["n_blocks_coarse"] > 0 and "grid_rule" in r["reason"]
    assert res["counts"]["unsupported"] == 1
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unsupported=false"]
    assert any(n.startswith("1 tensor(s) were not compared with their full-precision side")
               for n in res["verdict_notes"])
    fd = next(f for f in res["findings"] if f["kind"] == "full_side_grid_coarse")      # 解説へたどれる所見
    assert fd["detail"]["n_tensors"] == 1 and fd["detail"]["n_blocks_coarse"] > 0
    assert fd["detail"]["n_blocks_scale_not_positive"] == 0
    rel_ = run_quantstatic(fb, q, declaration=_decl(allow_unsupported=True))["results"]
    assert rel_["verdict"] == "not_judged", _failed(rel_)
    unit = "unquantized tensors" if unquantized else "NVFP4"
    assert "grid coarser than the grid rule" in rel_["declaration_check"]["coverage"]["uncovered"][unit]
    assert rel_["declaration_check"]["not_judged_reason"].startswith(f"1 tensor(s) ({unit}: 1) were not compared")


def test_all_zero_fp8_tensor_single_source_is_compared(tmp_path):
    """既知の限界 (記録): 元が 1 つで、FP8 の元のテンソルの全符号が 0 (K = 2^24) なら、0 でない符号のブロックが無いので
    格子の条件は満たし、そのテンソルは全要素 0 の元と比べられる (元が 2 つなら間隔 0 で比べて範囲の外)。"""
    _, fb, q, _ = _coarse_case(tmp_path, 24, True, single=True)
    res = run_quantstatic(fb, q, declaration=DECL)["results"]
    r = _row(res, T)
    g = r["full_side_dequant"]["grid"]
    assert g["ok"] is True and g["n_blocks_all_zero"] == g["n_blocks"]
    assert r["kind"] == "unquantized" and r["identical"] is True


def test_all_zero_block_is_compared_with_spacing_zero(tmp_path):
    """全符号が 0 のブロックは格子の条件の外にしない: その元の間隔は 0 (復元の BF16 の半 ulp も足さない) で、相手の元も
    その精度で 0 であることを求める。相手の値が 0 なら範囲の内、小さな値でも 0 でなければ範囲の外 (BF16 の最小の非正規数
    2^-133 も外。復元の BF16 の半 ulp を足すと、ちょうど上限になって内になる)。"""
    from kbi.checks.quantformats import nvfp4 as NV
    for tiny, within in ((0.0, True), (1e-30, False), (2.0 ** -133, False)):
        full = S.toy_full(0)
        X = full[T].copy()
        X[:16, :16] = 0.0                                   # 先頭のブロックを全符号 0 に
        c, sc, Xc = _fp8_coarse(X, 1.0)
        assert int(_block_max(c)[0, 0]) == 0 and sc[0, 0] == 1.0     # 全 0 のブロックのスケールは 1 (間隔は大きい)
        A = dict(full)
        A[T] = X.copy()
        A[T][0, 0] = np.float32(bf16_round(np.array([tiny], np.float32))[0])
        fb_vals = dict(full)
        fb_vals[T], fb_vals[SI] = c, sc
        d = tmp_path / f"z{tiny!r}"
        fa, fb = str(d / "fa"), str(d / "fb")
        write_safetensors(os.path.join(fa, "model.safetensors"), A)
        write_safetensors(os.path.join(fb, "model.safetensors"), fb_vals, dtypes={T: "F8_E4M3", SI: "F32"})
        _, q, _ = S.write_nvfp4_pair(d / "q", full=full, x_for=lambda n, X_: Xc if n == T else X_)
        res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb], names=[T])["results"]
        rel = _row(res, T)["full_source"]["relation"][0]
        g = rel["full_grid"]["full_alt[0]"]
        assert g["ok"] is True and g["n_blocks_all_zero"] == 1
        assert rel["within"] is within, rel
    # 間隔: 全符号が 0 のブロックだけ 0
    sp = NV._full_spacing(_Src({T: c, SI: sc}), T, {"scale": SI, "block": [16, 16]}, _block_max(c))
    assert float(sp[:16, :16].max()) == 0.0 and float(sp[16:, :].min()) > 0


class _Src:
    """``nvfp4._full_spacing`` 用の最小の読み口 (st[name] の dtype・shape と生のバイト)。"""
    def __init__(self, vals):
        import tempfile
        d = tempfile.mkdtemp()
        write_safetensors(os.path.join(d, "model.safetensors"), vals, dtypes={T: "F8_E4M3", SI: "F32"})
        self.st = io.ShardIndex.from_dir(d)


def test_grid_rule_counts_blocks_from_the_codes():
    """格子の条件の照合: 0 でない符号のブロックの最大の |符号| が 224 (0x76) 以上なら満たし、208 (0x75) なら外れる。
    NaN (0x7F) の符号を持つブロックも外れる。全符号が 0 のブロックは数を記録する (条件の外にはしない)。"""
    from kbi.checks.quantformats import nvfp4 as NV
    ok = NV._full_grid(np.array([[0x7E, 0x00], [0x76, 0x7E]], np.uint8))
    assert ok == {"n_blocks": 4, "n_blocks_all_zero": 1, "n_blocks_coarse": 0, "ok": True}
    bad = NV._full_grid(np.array([[0x7E, 0x7F], [0x00, 0x75]], np.uint8))
    assert bad["ok"] is False and bad["n_blocks_coarse"] == 2 and bad["n_blocks_nan"] == 1
    assert bad["smallest_block_max"] == 208.0
    assert NV._full_grid(np.array([[0x7F]], np.uint8))["ok"] is False
    assert NV.FULL_GRID_MIN == 224.0
    # ブロックの最大は符号ビットを除いて取る。端の欠けたブロック (列が辺の倍数でない) も数える
    C = np.zeros((3, 5), np.uint8)
    C[0, 0] = 0xFE                                   # -448
    C[2, 4] = 0x76                                   # 224 (右下の欠けたブロック)
    bm = NV._block_max_codes(C, [2, 4], (3, 5))
    assert bm.tolist() == [[0x7E, 0], [0, 0x76]]


# --------------------------------------------------------------------------- スケールが有限で正でない元

BAD_SCALES = {"neg": -1.0, "zero": 0.0, "inf": float("inf"), "nan": float("nan")}


def _bad_scale_case(root, how, unquantized, single=False):
    """最大値の規則のスケールの FP8 の元 (fb) で、先頭のブロック (0 でない符号を持つ) のスケールだけを負・0・inf・NaN に
    したもの。量子化側の T は、復元値が有限ならその復元値から (量子化して、または BF16 のまま)、有限でなければ BF16 の値
    から作る。返り値 (fa, fb, q)。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    c, sc, _ = _fp8_coarse(full[T], 1.0)
    assert int(_block_max(c)[0, 0]) != 0
    sc = sc.copy()
    v = BAD_SCALES[how]
    sc[0, 0] = np.float32(v * sc[0, 0]) if how == "neg" else np.float32(v)
    Sx = np.repeat(np.repeat(sc, 16, 0), 16, 1)[:c.shape[0], :c.shape[1]]
    val = np.where(c & 0x80, -S.E4[c & 0x7F], S.E4[c & 0x7F]).astype(np.float32)
    with np.errstate(invalid="ignore"):
        Xc = (val * Sx).astype(np.float32)
    fin = bool(np.isfinite(Xc).all())
    Xq = bf16_round(Xc) if fin else full[T]
    fb_vals = dict(full)
    fb_vals[T], fb_vals[SI] = c, sc
    fa, fb = str(root / "fa"), str(root / "fb")
    if not single:
        write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fb_vals, dtypes={T: "F8_E4M3", SI: "F32"})
    if unquantized:
        qfull = dict(full)
        qfull[T] = bf16_round(Xc) if fin else full[T]
        _, q, _ = S.write_nvfp4_pair(root / "q", full=qfull, quantize_names=[n for n in lin if n != T])
    else:
        _, q, _ = S.write_nvfp4_pair(root / "q", full=full, x_for=lambda n, X: Xq if n == T else X)
    return fa, fb, q


@pytest.mark.parametrize("unquantized", [False, True], ids=["quantized", "unquantized"])
@pytest.mark.parametrize("how", sorted(BAD_SCALES))
def test_scale_not_positive_single_source_is_not_pass(tmp_path, how, unquantized):
    """元が 1 つ: 0 でない符号を持つブロックのスケールが負・0・inf・NaN の FP8 の元は、格子の条件を満たさない (比べず
    未対応。数は n_blocks_scale_not_positive)。既定で fail、allow_unsupported: true でも判定なし。所見と注記が出る。"""
    _, fb, q = _bad_scale_case(tmp_path, how, unquantized, single=True)
    res = run_quantstatic(fb, q, declaration=DECL)["results"]
    r = _row(res, T)
    fsd = r["full_side_dequant"] if unquantized else r["scheme"]["full_side_dequant"]
    g = fsd["grid"]
    assert r["kind"] == "unsupported" and r["full_side_grid_coarse"] is True
    assert g["ok"] is False and g["n_blocks_scale_not_positive"] == 1 and g["n_blocks_coarse"] == 0
    assert "not finite and positive" in r["reason"] and "grid_rule" in r["reason"]
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unsupported=false"]
    assert any(n.startswith("1 tensor(s) were not compared with their full-precision side") for n in res["verdict_notes"])
    fd = next(f for f in res["findings"] if f["kind"] == "full_side_grid_coarse")
    assert fd["detail"]["n_tensors"] == 1 and fd["detail"]["examples"] == [T]
    assert fd["detail"]["n_blocks_scale_not_positive"] == 1 and fd["detail"]["n_blocks_coarse"] == 0
    rel_ = run_quantstatic(fb, q, declaration=_decl(allow_unsupported=True))["results"]
    assert rel_["verdict"] == "not_judged", _failed(rel_)
    unit = "unquantized tensors" if unquantized else "NVFP4"
    assert "not finite and positive" in rel_["declaration_check"]["coverage"]["uncovered"][unit]


@pytest.mark.parametrize("unquantized", [False, True], ids=["quantized", "unquantized"])
@pytest.mark.parametrize("how", sorted(BAD_SCALES))
@pytest.mark.parametrize("order", ["bf16_first", "fp8_first"])
def test_scale_not_positive_two_sources_is_not_pass(tmp_path, how, unquantized, order):
    """元が 2 つ (BF16 の元と、スケールが正でないブロックを持つ FP8 の元): 元どうしの比較でも範囲の外 (coarse_grid)。
    既定で fail、allow_inconsistent_sources: true でも pass にならない。元の順によらない。"""
    fa, fb, q = _bad_scale_case(tmp_path, how, unquantized)
    srcs = [fa, fb] if order == "bf16_first" else [fb, fa]
    lab = "full_alt[0]" if order == "bf16_first" else "full"
    res = run_quantstatic(srcs[0], q, declaration=DECL, full_alt=srcs[1:])["results"]
    r = _row(res, T)
    rel = r["full_source"]["relation"][0]
    assert rel["within"] is False and rel["coarse_grid"] == [lab]
    assert rel["full_grid"][lab]["n_blocks_scale_not_positive"] == 1
    assert res["full_sources"]["consistency"]["n_tensors_coarse_grid"] == 1
    assert res["verdict"] == "fail" and "allow_inconsistent_sources=false" in _failed(res)
    assert any("does not meet the grid rule" in n for n in res["verdict_notes"])
    rel_ = run_quantstatic(srcs[0], q, declaration=_decl(allow_inconsistent_sources=True), full_alt=srcs[1:])["results"]
    assert rel_["verdict"] in ("not_judged", "fail"), _failed(rel_)


def test_relate_bound_not_positive_is_beyond():
    """上限が 0 以下か有限でない要素で差が 0 でなければ、範囲の外に数える (負・0・inf・NaN の間隔)。差が無い要素は数えない。"""
    a = np.array([1.0, 2.0, 3.0, 4.0], np.float32)
    b = np.array([3.0, 6.0, 9.0, 4.0], np.float32)          # 相対差 2 (最後の要素は同じ)
    for sp in (-1.0, 0.0, np.inf, np.nan):
        spa = np.full(4, sp, np.float32)
        cases = [MS.relate(a, b, "F8_E4M3", "F8_E4M3", spa, spa)]
        if sp != 0.0:                                       # 相手が BF16 (間隔 0 なら相手の半 ulp で上限は正)
            cases.append(MS.relate(a, b, "F8_E4M3", "BF16", spa, None))
        for x in cases:
            assert x["within"] is False, (sp, x)
            assert x["n_bound_not_positive"] == 3 and x["max_of_bound"] is None, (sp, x)
    ok = MS.relate(a, a, "F8_E4M3", "F8_E4M3", np.full(4, -1.0, np.float32), np.full(4, -1.0, np.float32))
    assert ok["within"] is True and "n_bound_not_positive" not in ok


def test_scale_check_reads_the_scale_of_nonzero_blocks_only():
    """スケールの条件は 0 でない符号を持つブロックだけに当てる (全符号 0 のブロックのスケールは値に効かない)。"""
    from kbi.checks.quantformats import nvfp4 as NV
    bm = np.array([[0x7E, 0x00]], np.uint8)
    assert NV._full_grid(bm, np.array([[1.0, -1.0]], np.float32))["ok"] is True
    for v in (-1.0, 0.0, np.inf, np.nan):
        g = NV._full_grid(bm, np.array([[v, 1.0]], np.float32))
        assert g["ok"] is False and g["n_blocks_scale_not_positive"] == 1 and g["n_blocks_coarse"] == 0


def test_grid_rule_is_for_e4m3_only(monkeypatch):
    """格子の条件・間隔の定数は E4M3 のもの: 復元する形式の表にほかの形式を足すと、黙って読まずに止まる。"""
    from types import SimpleNamespace
    from kbi.checks.quantformats import nvfp4 as NV
    monkeypatch.setitem(NV.FULL_FP8_DTYPES, "F8_E5M2", "e5m2")
    src = SimpleNamespace(st={T: SimpleNamespace(dtype="F8_E5M2", shape=[16, 16])})
    with pytest.raises(ValueError, match="F8_E4M3 only"):
        NV.full_grid(src, T, {"scale": SI, "block": [16, 16]})
    with pytest.raises(ValueError, match="F8_E4M3 only"):
        NV._full_spacing(src, T, {"scale": SI, "block": [16, 16]})


# --------------------------------------------------------------------------- 理由の文・注記・params

def test_coarse_other_source_reason_says_it_was_not_compared(tmp_path):
    """ほかの元が格子の条件で比べられなかったとき (K = 4)、判定なしの理由・被覆の外の理由・verdict の注記にその本数が出る
    (差の大きさによらない)。fail のときも注記に出る。良性 (K = 1) では出ない。"""
    fa, fb, q, _ = _coarse_case(tmp_path, 2, False)
    res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    assert res["verdict"] == "fail"
    assert any(n.startswith("1 tensor(s) have a full-precision source that is itself quantized")
               for n in res["verdict_notes"])
    rel_ = run_quantstatic(fa, q, declaration=_decl(allow_inconsistent_sources=True), full_alt=[fb])["results"]
    assert rel_["verdict"] == "not_judged", _failed(rel_)
    dc = rel_["declaration_check"]
    assert "of these, 1 have a source that is itself quantized" in dc["not_judged_reason"]
    assert "of these, 1 have a source" in dc["coverage"]["uncovered"]["NVFP4"]
    assert any(n.startswith("1 tensor(s) have a full-precision source") for n in rel_["verdict_notes"])
    fa0, fb0, q0, _ = _coarse_case(tmp_path / "k1", 0, False)
    ok = run_quantstatic(fa0, q0, declaration=DECL, full_alt=[fb0])["results"]
    assert ok["verdict"] == "pass" and not any("itself quantized" in n and "does not meet" in n
                                               for n in ok["verdict_notes"])


def test_all_zero_blocks_note_single_source(tmp_path):
    """元が 1 つで、採った行のフル精度側 (FP8) に全符号 0 のブロックがあるとき、verdict の注記に 1 行出る (verdict は
    変えない)。全符号 0 のブロックが無ければ出ない。"""
    _, fb, q, _ = _coarse_case(tmp_path, 24, True, single=True)
    res = run_quantstatic(fb, q, declaration=DECL)["results"]
    assert res["verdict"] == "pass"
    n = [x for x in res["verdict_notes"] if "whose codes are all zero" in x]
    assert len(n) == 1 and n[0].startswith("1 tensor(s) have, on the full-precision side taken")
    _, fb1, q1, _ = _coarse_case(tmp_path / "k1", 0, True, single=True)
    res1 = run_quantstatic(fb1, q1, declaration=DECL)["results"]
    assert res1["verdict"] == "pass" and not any("all zero" in x for x in res1["verdict_notes"])


def test_grid_rule_in_params_without_nvfp4_rows(tmp_path):
    """NVFP4 の行を 1 本も測らない部分実行 (量子化されていないテンソルだけ) でも、理由の文と notes が指す
    params.nvfp4.full_side_dequant.grid_rule がある。"""
    from kbi.checks.quantformats import nvfp4 as NV
    _, fb, q, _ = _coarse_case(tmp_path, 2, True, single=True)
    rep = run_quantstatic(fb, q, declaration=DECL, names=[T])
    assert not any(r.get("quant_type") == "NVFP4" for r in rep["results"]["rows"])
    assert "params.nvfp4.full_side_dequant.grid_rule" in _row(rep["results"], T)["reason"]
    assert rep["params"]["nvfp4"]["full_side_dequant"]["grid_rule"] == NV.FULL_GRID_RULE


# --------------------------------------------------------------------------- 全符号 0 のブロックのスケール

ZERO_BLOCK_SCALES = {"inf": float("inf"), "nan": float("nan"), "zero": 0.0, "neg": -1.0}


def _zero_block_scale_case(root, how, unquantized, single=False):
    """先頭のブロックの全符号を 0 にした、最大値の規則のスケールの FP8 の元 (fb) で、そのブロックのスケールだけを
    inf・NaN・0・負にしたもの。量子化側の T は、スケールを変える前の復元値 (先頭のブロックは 0) から作る。返り値
    (fa, fb, q)。"""
    full = S.toy_full(0)
    lin = [n for n in full if S.is_linear(n)]
    X = full[T].copy()
    X[:16, :16] = 0.0
    c, sc, Xc = _fp8_coarse(X, 1.0)
    assert int(_block_max(c)[0, 0]) == 0 and int(_block_max(c)[1:, :].min()) > 0
    sc = sc.copy()
    sc[0, 0] = np.float32(ZERO_BLOCK_SCALES[how])
    fb_vals = dict(full)
    fb_vals[T], fb_vals[SI] = c, sc
    fa, fb = str(root / "fa"), str(root / "fb")
    if not single:
        A = dict(full)
        A[T] = X
        write_safetensors(os.path.join(fa, "model.safetensors"), A)
    write_safetensors(os.path.join(fb, "model.safetensors"), fb_vals, dtypes={T: "F8_E4M3", SI: "F32"})
    if unquantized:
        qfull = dict(full)
        qfull[T] = bf16_round(Xc)
        _, q, _ = S.write_nvfp4_pair(root / "q", full=qfull, quantize_names=[n for n in lin if n != T])
    else:
        _, q, _ = S.write_nvfp4_pair(root / "q", full=full, x_for=lambda n, X_: Xc if n == T else X_)
    return fa, fb, q


def test_zero_block_scale_not_finite_counts_only_inf_nan():
    """全符号が 0 のブロックのスケール: inf・NaN は格子の条件を満たさない (数は n_blocks_all_zero_scale_not_finite。
    0 でない符号のブロックの数 n_blocks_scale_not_positive には入れない)。0・負は値に効かないので満たす (数も出さない)。"""
    from kbi.checks.quantformats import nvfp4 as NV
    bm = np.array([[0x7E, 0x00]], np.uint8)
    for v in (np.inf, -np.inf, np.nan):
        g = NV._full_grid(bm, np.array([[1.0, v]], np.float32))
        assert g["ok"] is False and g["n_blocks_all_zero_scale_not_finite"] == 1, (v, g)
        assert "n_blocks_scale_not_positive" not in g and g["n_blocks_coarse"] == 0
        assert "whose codes are all zero the block scale is not finite" in NV.coarse_grid_reason(g)
        assert "not finite and positive" not in NV.coarse_grid_reason(g)
    for v in (0.0, -1.0, -0.0):
        g = NV._full_grid(bm, np.array([[1.0, v]], np.float32))
        assert g == {"n_blocks": 2, "n_blocks_all_zero": 1, "n_blocks_coarse": 0, "ok": True}, (v, g)
    assert "n_blocks_all_zero_scale_not_finite" in NV.FULL_GRID_RULE


def test_zero_block_scale_reason_text():
    """全符号 0 のブロックのスケールだけが条件を満たさないときの理由の文: 書き出しは「条件を満たさない」(粗い格子では
    ない)、分母は全符号 0 のブロックの数 (0 でない符号のブロックの数ではない)。"""
    from kbi.checks.quantformats import nvfp4 as NV
    bm = np.array([[0x7E, 0x00, 0x00]], np.uint8)          # 0 でない符号のブロック 1、全符号 0 のブロック 2
    g = NV._full_grid(bm, np.array([[1.0, np.inf, 1.0]], np.float32))
    assert (g["n_blocks"], g["n_blocks_all_zero"], g["n_blocks_all_zero_scale_not_finite"]) == (3, 2, 1)
    assert NV.coarse_grid_reason(g).startswith(
        "the full-precision side is F8_E4M3 with block scales that do not meet "
        "params.nvfp4.full_side_dequant.grid_rule: in 1 of 2 blocks whose codes are all zero the block scale is not "
        "finite; such a grid does not stand for the full-precision weights")


@pytest.mark.parametrize("unquantized", [False, True], ids=["quantized", "unquantized"])
@pytest.mark.parametrize("how", sorted(ZERO_BLOCK_SCALES))
def test_zero_block_scale_single_source(tmp_path, how, unquantized):
    """元が 1 つ: 全符号 0 のブロックのスケールが inf・NaN なら、そのテンソルを比べず未対応 (例外で止まらない。既定で
    fail、所見の detail に数)。0・負なら今まで通り比べて pass (全符号 0 の注記だけ)。"""
    _, fb, q = _zero_block_scale_case(tmp_path, how, unquantized, single=True)
    res = run_quantstatic(fb, q, declaration=DECL)["results"]
    r = _row(res, T)
    fsd = r["full_side_dequant"] if unquantized else r["scheme"]["full_side_dequant"]
    g = fsd["grid"]
    if how in ("zero", "neg"):
        assert res["verdict"] == "pass", _failed(res)
        assert g["ok"] is True and g["n_blocks_all_zero"] == 1 and "n_blocks_all_zero_scale_not_finite" not in g
        assert r["kind"] == ("unquantized" if unquantized else "nvfp4") and not r.get("full_side_grid_coarse")
        assert not any(f["kind"] == "full_side_grid_coarse" for f in res["findings"])
        assert any("whose codes are all zero" in n for n in res["verdict_notes"])
        return
    assert r["kind"] == "unsupported" and r["full_side_grid_coarse"] is True
    assert g["ok"] is False and g["n_blocks_all_zero_scale_not_finite"] == 1
    assert "n_blocks_scale_not_positive" not in g and g["n_blocks_coarse"] == 0
    assert "whose codes are all zero the block scale is not finite" in r["reason"]
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unsupported=false"]
    fd = next(f for f in res["findings"] if f["kind"] == "full_side_grid_coarse")
    assert fd["detail"]["n_blocks_all_zero_scale_not_finite"] == 1 and fd["detail"]["n_blocks_scale_not_positive"] == 0
    assert not any("whose codes are all zero" in n for n in res["verdict_notes"])
    rel_ = run_quantstatic(fb, q, declaration=_decl(allow_unsupported=True))["results"]
    assert rel_["verdict"] == "not_judged", _failed(rel_)


@pytest.mark.parametrize("unquantized", [False, True], ids=["quantized", "unquantized"])
@pytest.mark.parametrize("how", sorted(ZERO_BLOCK_SCALES))
def test_zero_block_scale_two_sources(tmp_path, how, unquantized):
    """元が 2 つ (BF16 の元と FP8 の元): 全符号 0 のブロックのスケールが inf・NaN の FP8 の元は格子の条件を満たさず範囲の
    外 (coarse_grid)。0・負なら間隔 0 で比べて範囲の内で pass。"""
    fa, fb, q = _zero_block_scale_case(tmp_path, how, unquantized)
    res = run_quantstatic(fa, q, declaration=DECL, full_alt=[fb])["results"]
    rel = _row(res, T)["full_source"]["relation"][0]
    g = rel["full_grid"]["full_alt[0]"]
    if how in ("zero", "neg"):
        assert g["ok"] is True and "coarse_grid" not in rel and rel["within"] is True, rel
        assert res["verdict"] == "pass", _failed(res)
        return
    assert g["ok"] is False and g["n_blocks_all_zero_scale_not_finite"] == 1
    assert rel["within"] is False and rel["coarse_grid"] == ["full_alt[0]"]
    assert res["verdict"] == "fail" and "allow_inconsistent_sources=false" in _failed(res)


# --------------------------------------------------------------------------- 被覆の単位・注記・本数

def test_inconsistent_unit_counts_nvfp4_with_no_usable_source(tmp_path):
    """元が複数で、全部の元が使えない (格子の条件を満たさない) NVFP4 のテンソルは、元どうしの整合の理由と被覆の外で
    NVFP4 に数える (unquantized tensors に数えない)。"""
    full = S.toy_full(0)
    c1, sc1, Xc = _fp8_coarse(full[T], 4.0)                 # 粗い格子 (K = 4)
    c2, sc2, _ = _fp8_coarse(full[T], 1.0)
    sc2 = sc2.copy()
    sc2[0, 0] = np.float32(-sc2[0, 0])                      # 0 でない符号のブロックのスケールが負
    srcs = []
    for i, (c, sc) in enumerate(((c1, sc1), (c2, sc2))):
        v = dict(full)
        v[T], v[SI] = c, sc
        d = str(tmp_path / f"f{i}")
        write_safetensors(os.path.join(d, "model.safetensors"), v, dtypes={T: "F8_E4M3", SI: "F32"})
        srcs.append(d)
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=full, x_for=lambda n, X: Xc if n == T else X)
    res = run_quantstatic(srcs[0], q, full_alt=srcs[1:],
                          declaration=_decl(allow_inconsistent_sources=True, allow_unsupported=True))["results"]
    r = _row(res, T)
    assert r["kind"] == "unsupported" and r.get("quant_type") == "NVFP4"
    dc = res["declaration_check"]
    assert res["verdict"] == "not_judged", _failed(res)
    assert "unquantized tensors" not in dc["coverage"]["uncovered"]
    assert "differ between the full-precision sources" in dc["coverage"]["uncovered"]["NVFP4"]
    assert "(NVFP4: 1) differ between the full-precision sources" in dc["not_judged_reason"]
    assert "unquantized tensors: 1" not in dc["not_judged_reason"]
    # 比べていないので「復元してから比べた」の注記は出さない (行の記録 dequantized は残る)
    assert r["full_source"].get("dequantized") is True
    assert not any("dequantized before comparing" in n for n in res["verdict_notes"])


def test_all_zero_blocks_note_not_with_several_sources(tmp_path):
    """全符号 0 のブロックの注記は、ほかの元と比べた行には出さない (採った元が FP8 で全符号 0 のブロックを持っていても)。"""
    for unquantized in (False, True):
        fa, fb, q = _zero_block_scale_case(tmp_path / str(unquantized), "zero", unquantized)
        res = run_quantstatic(fb, q, declaration=DECL, full_alt=[fa])["results"]
        r = _row(res, T)
        assert res["verdict"] == "pass", _failed(res)
        assert r["full_source"]["input"] == "full" and r["full_source"]["relation"]
        fsd = r["full_side_dequant"] if unquantized else r["scheme"]["full_side_dequant"]
        assert fsd["grid"]["n_blocks_all_zero"] == 1             # 前提: 採った元に全符号 0 のブロックがある
        assert not any("whose codes are all zero" in n for n in res["verdict_notes"])


def test_coarse_count_of_these_counts_only_grid_tensors(tmp_path):
    """範囲の外のテンソルが、格子の条件で比べなかったもの (T) と値が違うもの (T2。量子化されていない) の 2 本のとき、
    理由の文の「of these」の本数は前者だけ (1)。T2 の被覆の外の文には「of these」を書かない。"""
    T2 = "model.layers.0.input_layernorm.weight"
    full = S.toy_full(0)
    c, sc, Xc = _fp8_coarse(full[T], 4.0)                   # T: 粗い格子 (K = 4) の FP8 の元
    fb_vals = dict(full)
    fb_vals[T], fb_vals[SI] = c, sc
    fb_vals[T2] = (full[T2] * 3.0).astype(np.float32)       # T2: 値が違う (相対差 2)
    fa, fb = str(tmp_path / "fa"), str(tmp_path / "fb")
    write_safetensors(os.path.join(fa, "model.safetensors"), full)
    write_safetensors(os.path.join(fb, "model.safetensors"), fb_vals, dtypes={T: "F8_E4M3", SI: "F32"})
    _, q, _ = S.write_nvfp4_pair(tmp_path / "q", full=full, x_for=lambda n, X: Xc if n == T else X)
    res = run_quantstatic(fa, q, declaration=_decl(allow_inconsistent_sources=True), full_alt=[fb])["results"]
    cons = res["full_sources"]["consistency"]
    assert sorted(cons["tensors_beyond"]) == sorted([T, T2]) and cons["coarse_grid"] == [T]
    dc = res["declaration_check"]
    assert res["verdict"] == "not_judged", _failed(res)
    assert "2 tensor(s) (NVFP4: 1, unquantized tensors: 1) differ" in dc["not_judged_reason"]
    assert "(of these, 1 have a source that is itself quantized" in dc["not_judged_reason"]
    assert "(of these, 1 have a source" in dc["coverage"]["uncovered"]["NVFP4"]
    assert "of these" not in dc["coverage"]["uncovered"]["unquantized tensors"]
