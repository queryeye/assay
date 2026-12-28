"""quant static: 構造ごとの変換規則 (``kbi.core.gguf_arch_rules``) による safetensors → GGUF の対応づけの単体テスト。
合成の小さな重みだけを使う (構造名 muse-glimmer の変換規則を、テストの中で独立に書いた変換で当てた GGUF を作る)。

- 名前: 接頭辞 language_model. を除いて引き、視覚の塔 (mmproj に行く名前) は対応づけず、対応しなかった名前にも数えない。
- attn_q / attn_k: 並べ替えが「あり」に選ばれ、expected も「あり」。
- 層の norm (名前が layernorm.weight で終わるもの): 規則として 1.0 を足して比べる (F32 に直して足す。F16 の原盤は F16 で
  足す)。最後の norm は足さない。足していない GGUF は不一致になる (データに合わせて逆を選ばない)。
- 合成されたテンソル (attn_q_norm = qk_scale_factor、attn_k_norm = 1.0): 合う・合わない・config.json が無い場合。
- 4 次元で書いた GGUF でも測定値が同じ。
- 入っている gguf がこの構造を知っている場合 (TensorNameMap を差し替えて模す) も対応は同じ。表が食い違う名前は対応づけない。
- 改変を見逃さない。ほかの構造 (llama) と GGUF どうしの対応には新しい項目が出ない。
"""
import json

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi.checks.quantstatic import run_quantstatic  # noqa: E402
from kbi.core import gguf_arch_rules as gar  # noqa: E402
from kbi.core import io_gguf as ig  # noqa: E402
from kbi.core import io_gguf_ext as ige  # noqa: E402

ARCH = "muse-glimmer"
HIDDEN, N_HEAD, N_KV, HEAD_DIM, INTER, VOCAB, N_LAYERS = 64, 4, 2, 16, 128, 96, 2
QK_SCALE = 3.87
P = "model.language_model."

CONFIG = {"architectures": ["MuseGlimmerForConditionalGeneration"], "model_type": "muse_glimmer",
          "text_config": {"hidden_size": HIDDEN, "num_attention_heads": N_HEAD, "num_key_value_heads": N_KV,
                          "head_dim": HEAD_DIM, "num_hidden_layers": N_LAYERS, "qk_scale_factor": QK_SCALE,
                          "intermediate_size": INTER, "vocab_size": VOCAB},
          "vision_config": {"hidden_size": 32}}


def _hf_weights(seed=7):
    rng = np.random.default_rng(seed)

    def m(*shape, s=0.05):
        return bf16_round(rng.standard_normal(shape).astype(np.float32) * s)

    def norm(n):
        return bf16_round((0.1 * rng.standard_normal(n)).astype(np.float32))     # 1 を引いた形で格納される norm

    hf = {P + "embed_tokens.weight": m(VOCAB, HIDDEN), "lm_head.weight": m(VOCAB, HIDDEN),
          P + "norm.weight": bf16_round(1 + 0.1 * rng.standard_normal(HIDDEN).astype(np.float32))}
    for b in range(N_LAYERS):
        L = f"{P}layers.{b}."
        hf.update({L + "self_attn.q_proj.weight": m(N_HEAD * HEAD_DIM, HIDDEN),
                   L + "self_attn.k_proj.weight": m(N_KV * HEAD_DIM, HIDDEN),
                   L + "self_attn.v_proj.weight": m(N_KV * HEAD_DIM, HIDDEN),
                   L + "self_attn.o_proj.weight": m(HIDDEN, N_HEAD * HEAD_DIM),
                   L + "self_attn.gate_proj.weight": m(N_HEAD * HEAD_DIM, HIDDEN),
                   L + "mlp.gate_proj.weight": m(INTER, HIDDEN), L + "mlp.up_proj.weight": m(INTER, HIDDEN),
                   L + "mlp.down_proj.weight": m(HIDDEN, INTER),
                   L + "input_layernorm.weight": norm(HIDDEN), L + "post_attention_layernorm.weight": norm(HIDDEN),
                   L + "pre_feedforward_layernorm.weight": norm(HIDDEN),
                   L + "post_feedforward_layernorm.weight": norm(HIDDEN)})
    hf["model.vision_tower.layers.0.attn.q_proj.weight"] = m(32, 32)
    hf["model.vision_tower.layers.0.attn.q_proj.bias"] = m(32)
    hf["model.vision_adapter.fc1.weight"] = m(32, 32)
    hf["model.vision_projection.weight"] = m(HIDDEN, 32)
    return hf


def _unpermute(w, n):
    """変換スクリプトの _unpermute_for_rope と同じ並べ替え (テストの中で独立に書いたもの)。"""
    d1 = w.shape[0]
    return w.reshape(n, 2, d1 // n // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


_BLOCK = {"input_layernorm": "attn_norm", "post_attention_layernorm": "post_attention_norm",
          "pre_feedforward_layernorm": "ffn_norm", "post_feedforward_layernorm": "post_ffw_norm",
          "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
          "self_attn.o_proj": "attn_output", "self_attn.gate_proj": "attn_gate", "mlp.gate_proj": "ffn_gate",
          "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}


def _convert(hf, qk_scale=QK_SCALE, add_one=True, permute=True, f16_norms=()):
    """HF の重み → GGUF のテンソル (名前 → float32 の値)。テキストの部分だけ (視覚の塔は書かない)。"""
    out = {}
    for n, w in hf.items():
        if n.startswith(("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")):
            continue
        s = n.replace("language_model.", "")
        x = np.asarray(w, np.float32)
        if s.endswith("layernorm.weight") and add_one:
            x = (x.astype(np.float16) + np.float16(1.0)).astype(np.float32) if n in f16_norms else x + np.float32(1.0)
        if s == "model.embed_tokens.weight":
            g = "token_embd.weight"
        elif s == "lm_head.weight":
            g = "output.weight"
        elif s == "model.norm.weight":
            g = "output_norm.weight"
        else:
            b, rest = s[len("model.layers."):].split(".", 1)
            g = f"blk.{b}.{_BLOCK[rest[:-len('.weight')]]}.weight"
            if permute and rest == "self_attn.q_proj.weight":
                x = _unpermute(x, N_HEAD)
            elif permute and rest == "self_attn.k_proj.weight":
                x = _unpermute(x, N_KV)
            if rest == "self_attn.q_proj.weight":
                out[f"blk.{b}.attn_q_norm.weight"] = np.full(HEAD_DIM, qk_scale, np.float32)
                out[f"blk.{b}.attn_k_norm.weight"] = np.ones(HEAD_DIM, np.float32)
        out[g] = x
    return out


def _write_gguf(path, tensors, qtype="Q8_0", pad=False, arch=ARCH, n_head=N_HEAD, n_kv=N_KV, key_length=HEAD_DIM,
                n_blocks=N_LAYERS, types=None):
    """tensors: GGUF 名 → float32 の値。1 次元は F32、ほかは qtype (types で名前ごとに上書き)。pad なら 4 次元で書く。"""
    w = gguf.GGUFWriter(str(path), arch)
    w.add_block_count(n_blocks)
    if n_head is not None:
        w.add_head_count(n_head)
    if n_kv is not None:
        w.add_head_count_kv(n_kv)
    if key_length is not None:
        w.add_key_length(key_length)
    for n, a in tensors.items():
        qt = (types or {}).get(n, "F32" if a.ndim == 1 else qtype)
        raw = None
        if qt == "F32":
            d = np.asarray(a, np.float32)
        elif qt == "F16":
            d = np.asarray(a, np.float32).astype(np.float16)
        else:
            raw = gguf.GGMLQuantizationType[qt]
            d = gguf.quants.quantize(np.asarray(a, np.float32), raw)
        if pad:
            d = d.reshape((1,) * (4 - d.ndim) + d.shape)
        w.add_tensor(n, d, raw_dtype=raw)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _hf_dir(tmp_path, hf, config=CONFIG, name="hf", dtypes=None):
    d = tmp_path / name
    write_safetensors(str(d / "model.safetensors"), hf, dtypes=dtypes)
    if config is not None:
        (d / "config.json").write_text(json.dumps(config) if isinstance(config, dict) else config)
    return str(d)


def _rows(rep):
    return {r["tensor"]: r for r in rep["results"]["rows"]}


def _q_norm(b=0):
    return f"{gar.SYNTH_PREFIX}blk.{b}.attn_q_norm.weight"


def _k_norm(b=0):
    return f"{gar.SYNTH_PREFIX}blk.{b}.attn_k_norm.weight"


@pytest.fixture()
def pair(tmp_path):
    hf = _hf_weights()
    return hf, _hf_dir(tmp_path, hf), _write_gguf(tmp_path / "q.gguf", _convert(hf))


# --------------------------------------------------------------------------- 正しく変換したもの

def test_names_rules_and_values(pair):
    hf, f, q = pair
    rep = run_quantstatic(f, q)
    res = rep["results"]
    c = res["counts"]
    n_text = len([n for n in hf if not n.startswith(("model.vision_",))])
    assert c["unmatched_full"] == 0 and c["unmatched_quant"] == 0
    assert c["matched"] == n_text + 2 * N_LAYERS == c["quant_tensors"]
    assert c["unsupported"] == 0
    mp = res["mapping"]
    assert mp["arch"] == ARCH and "permute_archs" not in mp and "note" not in mp
    known = ige._arch_enum(ARCH) is not None     # 入っている gguf がこの構造を知っているか (知っている版でも同じ結果)
    assert mp["map_source"].startswith("gguf " if known else "kbi name table for muse-glimmer")
    ar = mp["arch_rules"]
    assert ar["mmproj_excluded"]["count"] == 4
    assert ar["name_table_check"] == {"gguf_knows_arch": known, "n_disagree": 0, "disagree": []}
    assert ar["qk_permute"]["config_json"]["agrees"] is True
    assert ar["norm_shift"]["n_tensors"] == 4 * N_LAYERS
    assert ar["synthesized"]["n_tensors"] == 2 * N_LAYERS and ar["synthesized"]["n_missing_in_quant"] == 0
    assert ar["synthesized"]["values"]["attn_q_norm.weight"]["value"] == float(np.float32(QK_SCALE))
    assert "not_mapped" not in ar
    rows = _rows(rep)
    for b in range(N_LAYERS):
        for leaf in ("q_proj", "k_proj"):
            tc = rows[f"{P}layers.{b}.self_attn.{leaf}.weight"]["transform_choice"]
            assert tc["chosen"] == "permuted" == tc["expected"]
        for leaf in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm"):
            r = rows[f"{P}layers.{b}.{leaf}.weight"]
            assert r["transform"]["op"] == "norm_shift" and r["transform"]["add"] == 1.0
            assert r["transform"]["compute_dtype"] == "F32"
            assert r["kind"] == "unquantized" and r["values_identical"] and "transform_choice" not in r
        for n in (_q_norm(b), _k_norm(b)):
            r = rows[n]
            assert r["kind"] == "unquantized" and r["values_identical"] and r["full_dtype"] == "F32"
            assert r["mapping"]["rule"] == gar.SYNTH_MAPPING_RULE
        assert rows[_q_norm(b)]["mapping"]["value_from"].startswith("config.json text_config.qk_scale_factor")
        assert rows[_k_norm(b)]["mapping"]["value"] == 1.0
    r = rows[P + "norm.weight"]
    assert r["transform"] is None and r["values_identical"]
    s = res["summary"]
    assert s["unquantized"]["n_differ"] == 0
    assert s["norm_shift"]["n_tensors"] == 4 * N_LAYERS == s["norm_shift"]["n_identical"]
    assert s["synthesized"]["n_tensors"] == 2 * N_LAYERS == s["synthesized"]["n_identical"]
    assert s["transform_choice"]["n_permuted"] == 2 * N_LAYERS and s["transform_choice"]["n_differs_from_expected"] == 0
    assert s["requant"]["n_attempted"] == s["requant"]["n_reproduced"] > 0
    assert any(n.startswith("the quantized GGUF's architecture muse-glimmer") for n in rep["notes"])
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5}}
    assert run_quantstatic(f, q, declaration=decl)["results"]["verdict"] in ("pass", "consistent_with_self_measurement")


def test_names_select_synthesized(pair):
    _, f, q = pair
    rep = run_quantstatic(f, q, names=[_q_norm(1), P + "layers.1.input_layernorm.weight"])
    rows = _rows(rep)
    assert set(rows) == {_q_norm(1), P + "layers.1.input_layernorm.weight"}
    assert all(r["values_identical"] for r in rows.values())


def test_padded_gguf_measures_the_same(tmp_path, pair):
    hf, f, q = pair
    p = _write_gguf(tmp_path / "q4d.gguf", _convert(hf), pad=True)
    a, b = run_quantstatic(f, q), run_quantstatic(f, p)
    key = "length1_dims_ignored"
    strip = lambda rep: ([{k: v for k, v in r.items() if k != key} for r in rep["results"]["rows"]],  # noqa: E731
                         {k: v for k, v in rep["results"]["summary"].items() if k != key},
                         rep["results"]["counts"], rep["results"]["mapping"])
    assert strip(a) == strip(b)
    assert b["results"]["summary"][key]["n_tensors"] == len(b["results"]["rows"])


@pytest.mark.parametrize("qtype", ["Q4_0", "F16", "BF16"])
def test_other_types(tmp_path, qtype):
    hf = _hf_weights(3)
    f = _hf_dir(tmp_path, hf)
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf), qtype=qtype)
    res = run_quantstatic(f, q)["results"]
    assert res["counts"]["unmatched_full"] == res["counts"]["unmatched_quant"] == res["counts"]["unsupported"] == 0
    assert res["summary"]["unquantized"]["n_differ"] == 0
    assert res["summary"]["transform_choice"]["n_differs_from_expected"] == 0
    if qtype == "BF16":                          # BF16 の原盤を BF16 で書いたもの: 重みはバイトまで再現
        assert all(r["requant"]["reproduced"] for r in res["rows"] if "requant" in r)


def test_f16_original_shift_in_f16(tmp_path):
    """F16 の原盤の norm: 変換は F16 のまま 1.0 を足すので、その計算で比べる (F32 で足したものとは末尾が違う値を選ぶ)。"""
    hf = _hf_weights(5)
    n = P + "layers.0.input_layernorm.weight"
    hf[n] = np.array([0.0004883, -0.0009766, 0.00012207] * 21 + [0.0], np.float32).astype(np.float16).astype(np.float32)
    f16 = hf[n].astype(np.float16)
    assert not np.array_equal((f16 + np.float16(1)).astype(np.float32), hf[n] + np.float32(1))
    f = _hf_dir(tmp_path, hf, dtypes={n: "F16"})
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf, f16_norms=(n,)))
    r = _rows(run_quantstatic(f, q))[n]
    assert r["transform"]["compute_dtype"] == "F16" and r["values_identical"]
    q2 = _write_gguf(tmp_path / "q32.gguf", _convert(hf))           # F32 で足したものは不一致
    assert not _rows(run_quantstatic(f, q2))[n]["values_identical"]


# --------------------------------------------------------------------------- 合成されたテンソル

def test_synthesized_wrong_value_is_reported(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    t = _convert(hf)
    t["blk.1.attn_q_norm.weight"] = np.full(HEAD_DIM, 3.88, np.float32)
    t["blk.0.attn_k_norm.weight"][3] = 1.5
    q = _write_gguf(tmp_path / "q.gguf", t)
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5}}
    res = run_quantstatic(f, q, declaration=decl)["results"]
    s = res["summary"]["synthesized"]
    assert s["n_differ"] == 2 and s["differ"] == [_k_norm(0), _q_norm(1)]
    assert res["summary"]["unquantized"]["n_differ"] == 2
    assert _rows({"results": res})[_k_norm(0)]["n_unequal"] == 1
    assert res["verdict"] == "fail"


@pytest.mark.parametrize("config", [None, "{broken", {"text_config": {"head_dim": HEAD_DIM}}])
def test_synthesized_without_config_value(tmp_path, config):
    """config.json が無い・読めない・qk_scale_factor が無い: q_norm は全要素が同じことだけを確かめ、未対応 (合格にしない)。
    k_norm は定数なので比べる。長さは GGUF の key_length か config.json の head_dim。"""
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf, config=config)
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf))
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5}}
    rep = run_quantstatic(f, q, declaration=decl)
    res = rep["results"]
    rows = _rows(rep)
    for b in range(N_LAYERS):
        r = rows[_q_norm(b)]
        assert r["kind"] == "unsupported" and "could not be read" in r["reason"]
        assert r["synthesized_check"] == {"all_elements_equal": True, "value": float(np.float32(QK_SCALE))}
        assert "not a pass" in r["mapping"]["check"]
        assert rows[_k_norm(b)]["values_identical"]
    s = res["summary"]["synthesized"]
    assert s["n_value_not_read"] == N_LAYERS and s["n_identical"] == N_LAYERS
    assert res["counts"]["unsupported"] == N_LAYERS and res["verdict"] != "pass"
    if config is None:                           # head_dim も読めないので、長さは GGUF の key_length から
        assert res["mapping"]["arch_rules"]["synthesized"]["length_from"].startswith("GGUF")
        assert res["mapping"]["arch_rules"]["qk_permute"]["config_json"].startswith("not compared")
    # 全要素が同じでなければ、ほかの不一致と同じに数える
    t = _convert(hf)
    t["blk.0.attn_q_norm.weight"][0] = 2.0
    rep2 = run_quantstatic(f, _write_gguf(tmp_path / "q2.gguf", t), declaration=decl)
    r = _rows(rep2)[_q_norm(0)]
    assert r["kind"] == "unquantized" and r["identical"] is False and r["n_unequal"] == HEAD_DIM - 1
    assert rep2["results"]["summary"]["unquantized"]["n_differ"] == 1 and rep2["results"]["verdict"] == "fail"


def test_synthesized_missing_in_quant_counts_unmatched(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    t = _convert(hf)
    del t["blk.1.attn_k_norm.weight"]
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", t))["results"]
    assert res["counts"]["unmatched_full"] == 1 and res["mapping"]["unmatched_full"]["examples"] == [_k_norm(1)]
    assert res["mapping"]["arch_rules"]["synthesized"]["missing_in_quant"] == [_k_norm(1)]


def test_head_dim_disagreement_not_paired(tmp_path):
    hf = _hf_weights()
    cfg = json.loads(json.dumps(CONFIG))
    cfg["text_config"]["head_dim"] = 8
    f = _hf_dir(tmp_path, hf, config=cfg)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf)))["results"]
    assert res["counts"]["unmatched_quant"] == 2 * N_LAYERS
    nm = res["mapping"]["arch_rules"]["not_mapped"]
    assert nm["count"] == 2 * N_LAYERS and "differs" in nm["examples"][0]["reason"]


def test_full_side_name_collision_does_not_stop(tmp_path):
    """フル精度側に合成の仮の名前と同じ名前のテンソルがあっても止まらない (その対は作らず、両側とも対応しない名前)。"""
    hf = _hf_weights()
    t = _convert(hf)
    hf[_q_norm(0)] = np.ones(HEAD_DIM, np.float32)
    f = _hf_dir(tmp_path, hf)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", t))["results"]
    assert "blk.0.attn_q_norm.weight" in res["mapping"]["unmatched_quant"]["examples"]
    assert _q_norm(0) in res["mapping"]["unmatched_full"]["examples"]


# --------------------------------------------------------------------------- 改変・規則に合わないもの

def test_norm_without_shift_is_not_matched_the_other_way(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf, add_one=False)))["results"]
    assert res["summary"]["norm_shift"]["n_identical"] == 0
    assert res["summary"]["unquantized"]["n_differ"] == 4 * N_LAYERS


def test_not_permuted_file_is_flagged(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    rep = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf, permute=False)))
    tc = rep["results"]["summary"]["transform_choice"]
    assert tc["n_not_permuted"] == 2 * N_LAYERS == tc["n_differs_from_expected"]
    assert any("converter's default" in n for n in rep["results"]["verdict_notes"])


@pytest.mark.parametrize("ntype", ["Q8_0", "F16", "F32"])
def test_rows_against_the_conversion_rule_fail(tmp_path, capsys, ntype):
    """変換が必ず並べ替える構造で、attn_q / attn_k が並べ替えなしの GGUF: 宣言があれば、どう緩めても fail。画面とまとめも
    「判定は変えない」と言わない。規則どおりのファイル・規則の無い構造 (llama) には何も出ない。"""
    from kbi import cli
    from kbi.checks import quantstatic as Q
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    d = tmp_path / "d.json"
    d.write_text(json.dumps({"kbi_declaration": "0.1", "provenance": "independent",
                             "provenance_source": "https://example.invalid/card", "quantstatic": {
                                 **({} if ntype == "F32" else {"max_tensor_rel_error": 0.5}), "allow_unsupported": True,
                                 "allow_unmatched": True, "unquantized_identical": False}}))
    o = tmp_path / "o.json"

    def run(tensors, lang="en", decl=True, arch=ARCH):
        q = _write_gguf(tmp_path / "q.gguf", tensors, qtype=ntype, arch=arch)
        rc = cli.main(["--lang", lang, "quant", "static", f, q, "-o", str(o), "-q", *(["--decl", str(d)] if decl else [])])
        return rc, json.loads(o.read_text()), capsys.readouterr().out
    ok = run(_convert(hf))
    names = [x["rule"] for x in ok[1]["results"]["declaration_check"]["rules"]]
    assert Q.ROW_ORDER_RULE not in names and "against_rule" not in json.dumps(ok[1]) and ok[0] == (3 if ntype == "F32" else 0)
    for lang, words, wrong in (("ja", "規則 converter_row_order で fail", "判定は変えない"),
                               ("en", "fails the rule converter_row_order", "verdict is not changed")):
        rc, rep, out = run(_convert(hf, permute=False), lang)
        res = rep["results"]
        line = [x for x in out.splitlines() if x.startswith("  attn_q / attn_k")]
        assert (rc, res["verdict"]) == (1, "fail") and len(line) == 1 and words in line[0] and wrong not in line[0]
        bad = [x for x in res["declaration_check"]["rules"] if not x["ok"]]
        names = [f"{P}layers.{b}.self_attn.{k}_proj.weight" for b in range(N_LAYERS) for k in "kq"]
        assert len(bad) == 1 and {k: bad[0][k] for k in ("rule", "declared", "source", "observed", "n_checked")} == {
            "rule": "converter_row_order", "declared": True, "source": "default", "n_checked": 2 * N_LAYERS,
            "observed": {"n_tensors": 2 * N_LAYERS, "tensors": names}}
        against = res["summary"]["transform_choice"]["against_rule"]
        assert (against["n_tensors"], against["tensors"]) == (2 * N_LAYERS, names) and "converter_row_order" in against["rule"]
        assert "expected" in res["summary"]["transform_choice"]["rule"]
        note = [n for n in res["verdict_notes"] if "summary.transform_choice" in n]
        assert len(note) == 1 and "does not change the verdict" not in note[0]
    rc, rep, out = run(_convert(hf, permute=False), decl=False)
    assert (rc, rep["results"]["verdict"]) == (3, "not_judged") and "converter_row_order" in out
    one = _convert(hf)
    one["blk.1.attn_k.weight"] = _convert(hf, permute=False)["blk.1.attn_k.weight"]
    rc, rep, _ = run(one)
    assert rc == 1 and rep["results"]["summary"]["transform_choice"]["against_rule"]["tensors"] == [
        P + "layers.1.self_attn.k_proj.weight"]


def test_row_order_is_not_applied_to_tensors_taken_out_of_the_judgement(tmp_path):
    """丸めではないと申告した型の行は、どの規則からも外れるので、並びの規則も当てない (判定なし)。"""
    hf = _hf_weights()
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf, permute=False))
    decl = {"kbi_declaration": "0.1", "quantstatic": {"rounding_of_full_weights": False}}
    res = run_quantstatic(_hf_dir(tmp_path, hf), q, declaration=decl)["results"]
    assert res["verdict"] == "not_judged"
    assert "converter_row_order" not in [x["rule"] for x in res["declaration_check"]["rules"]]


def test_skipped_synthesized_tensors_are_named_as_skipped(tmp_path):
    """上限で飛ばした合成のテンソルは、飛ばしたテンソルとしてだけ数える。"""
    from kbi.checks import quantstatic as Q
    hf = _hf_weights()
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5, "allow_unsupported": True}}
    res = run_quantstatic(_hf_dir(tmp_path, hf), _write_gguf(tmp_path / "q.gguf", _convert(hf)), declaration=decl,
                          max_tensor_elements=1)["results"]
    unc = res["declaration_check"]["coverage"]["uncovered"]
    assert Q.SKIPPED_UNIT in unc and Q.SYNTH_UNREADABLE_UNIT not in unc
    assert not any("cannot read" in v for v in res["verdict_notes"])


def test_reason_names_the_kind_of_unit(tmp_path):
    """被覆の足りない単位が量子化の型だけなら「quantization type」、型でないまとまりが混じれば「… or tensor group」。"""
    from kbi.core import declare
    head = {"kbi_declaration": "0.1"}
    rules = [{"rule": "r", "ok": True, "source": "declared", "kind": "content", "n_checked": 1, "n_failed": 0}]

    def reason(unit, names):
        return declare.finalize(head, [dict(r) for r in rules], [], {}, coverage={
            "unit": unit, "n_units": 1, "items": {}, "uncovered": {n: "x" for n in names}})[1]["not_judged_reason"]
    assert reason("quantization type", ["Q4_K"]).startswith("1 quantization type(s) are not covered")
    assert reason("quantization type", ["Q4_K", "unquantized tensors"]).startswith(
        "2 quantization type(s) or tensor group(s) are not covered")
    assert reason("domain", ["tensors"]).startswith("1 domain(s) are not covered")


def test_synthesized_in_an_unreadable_type_is_not_a_pass(tmp_path, monkeypatch):
    """合成のテンソルが、復元できない型で格納されている: allow_unsupported = true でも合格相当にしない。"""
    from kbi.checks import quantstatic as Q
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf))
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5, "allow_unsupported": True}}
    assert run_quantstatic(f, q, declaration=decl)["results"]["verdict"] == "consistent_with_self_measurement"
    real = Q._quant_kind
    monkeypatch.setattr(Q, "_quant_kind", lambda full, fn, quant, qn: "unsupported" if qn == "blk.0.attn_q_norm.weight"
                        else real(full, fn, quant, qn))
    res = run_quantstatic(f, q, declaration=decl)["results"]
    assert res["verdict"] == "not_judged" and res["counts"]["unsupported"] == 1
    dc = res["declaration_check"]
    assert dc["coverage"]["uncovered"][Q.SYNTH_UNREADABLE_UNIT].startswith("1 tensor(s)")
    assert "1 quantization type(s) or tensor group(s) are not covered" in dc["not_judged_reason"]
    assert any("stored in a type whose values" in v for v in res["verdict_notes"])
    decl["quantstatic"].pop("allow_unsupported")
    assert run_quantstatic(f, q, declaration=decl)["results"]["verdict"] == "fail"


def test_tampered_values_are_not_passed(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    t = _convert(hf)
    t["blk.0.attn_norm.weight"][5] += 0.25
    t["blk.1.ffn_up.weight"] = t["blk.1.ffn_up.weight"] + 0.02 * np.outer(np.ones(INTER), np.ones(HIDDEN))
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.05, "spectral_ratio_max": 3.0}}
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", t), declaration=decl)["results"]
    assert res["summary"]["unquantized"]["differ"] == [P + "layers.0.input_layernorm.weight"]
    assert res["verdict"] == "fail"


def test_head_count_disagreement_not_paired(tmp_path):
    hf = _hf_weights()
    cfg = json.loads(json.dumps(CONFIG))
    cfg["text_config"]["num_key_value_heads"] = 4
    f = _hf_dir(tmp_path, hf, config=cfg)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf)))["results"]
    nm = res["mapping"]["arch_rules"]["not_mapped"]
    assert nm["count"] == 2 * N_LAYERS and "num_key_value_heads" in nm["examples"][0]["reason"]
    assert res["counts"]["unmatched_full"] == res["counts"]["unmatched_quant"] == 2 * N_LAYERS
    assert all("transform_choice" not in r for r in res["rows"])


def test_rows_not_fitting_permutation_not_paired(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf, config=None)
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf), n_head=3, n_kv=3)
    res = run_quantstatic(f, q)["results"]
    nm = res["mapping"]["arch_rules"]["not_mapped"]
    assert nm["count"] == 2 * N_LAYERS and "not a multiple" in nm["examples"][0]["reason"]


def test_missing_head_count_not_paired(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf), n_head=None, n_kv=None))["results"]
    assert res["mapping"]["arch_rules"]["not_mapped"]["count"] == 2 * N_LAYERS


# --------------------------------------------------------------------------- gguf がこの構造を知っている場合

class _FakeMap:
    def __init__(self, table, override=None):
        self.t, self.o = table, override or {}

    def get_name(self, key, try_suffixes=()):
        if key in self.o:
            return self.o[key]
        return gar.lookup(self.t, key)


def _pretend_known(monkeypatch, override=None):
    real = ige._arch_enum
    monkeypatch.setattr(ige, "_arch_enum", lambda a: "MUSE" if a == ARCH else real(a))
    monkeypatch.setattr(ige.gguf, "get_tensor_name_map",
                        lambda ae, nb: _FakeMap(gar.name_table(gar.ARCH_RULES[ARCH], nb), override))


def test_known_arch_gives_the_same_result(monkeypatch, pair):
    _, f, q = pair
    if ige._arch_enum(ARCH) is not None:         # 入っている gguf が知っている版: 知らない版を模して比べる
        real = ige._arch_enum
        with monkeypatch.context() as m:
            m.setattr(ige, "_arch_enum", lambda a: None if a == ARCH else real(a))
            unknown = run_quantstatic(f, q)
    else:
        unknown = run_quantstatic(f, q)
    _pretend_known(monkeypatch)
    known = run_quantstatic(f, q)
    a, b = unknown["results"], known["results"]
    assert a["rows"] == b["rows"] and a["summary"] == b["summary"] and a["counts"] == b["counts"]
    assert b["mapping"]["map_source"].startswith("gguf ") and "checked against the kbi name table" in \
        b["mapping"]["map_source"]
    assert b["mapping"]["arch_rules"]["name_table_check"]["gguf_knows_arch"] is True
    strip = lambda m: {k: v for k, v in m.items() if k not in ("map_source", "arch_rules")}   # noqa: E731
    assert strip(a["mapping"]) == strip(b["mapping"])


def test_known_arch_disagreement_not_paired(monkeypatch, pair):
    _, f, q = pair
    _pretend_known(monkeypatch, {"model.layers.0.mlp.up_proj.weight": "blk.0.ffn_gate.weight"})
    res = run_quantstatic(f, q)["results"]
    chk = res["mapping"]["arch_rules"]["name_table_check"]
    assert chk["n_disagree"] == 1 and chk["disagree"][0]["kbi_table"] == "blk.0.ffn_up.weight"
    assert res["mapping"]["unmatched_full"]["examples"] == [P + "layers.0.mlp.up_proj.weight"]


def test_hf_to_gguf_map_three_tuple(pair):
    hf, _, q = pair
    out, unmatched, info = ige.hf_to_gguf_map(ig.GGUFIndex.open(q), list(hf))
    assert out[P + "layers.0.self_attn.q_proj.weight"][1]["expected"] is True
    assert unmatched == [] and info["arch_rules"]["mmproj_excluded"]["count"] == 4


def test_apply_transform_norm_shift():
    x = np.array([0.5, -1.0, 1e-8], np.float32)
    assert np.array_equal(ige.apply_transform(x, {"op": "norm_shift", "add": 1.0}), x + np.float32(1))
    assert ige.choose_transform(x, {"op": "norm_shift", "add": 1.0}, x)[1] is None


# --------------------------------------------------------------------------- ほかの入力は変わらない

def test_gguf_to_gguf_unchanged(tmp_path, pair):
    hf, _, q = pair
    full = _write_gguf(tmp_path / "bf16.gguf", _convert(hf), qtype="BF16")
    rep = run_quantstatic(full, q)
    s = json.dumps(rep)
    for k in ("arch_rules", "norm_shift", gar.SYNTH_PREFIX, "synthesized"):
        assert k not in s
    assert rep["results"]["counts"]["unmatched_full"] == rep["results"]["counts"]["unmatched_quant"] == 0


def test_llama_report_has_no_new_items(tmp_path):
    hf = _hf_weights()
    hf = {k.replace("language_model.", ""): v for k, v in hf.items() if "vision" not in k}
    f = _hf_dir(tmp_path, hf, config=None)
    t = _convert(hf, add_one=False)
    t = {k: v for k, v in t.items() if "attn_q_norm" not in k and "attn_k_norm" not in k}
    q = _write_gguf(tmp_path / "q.gguf", t, arch="llama")
    rep = run_quantstatic(f, q)
    s = json.dumps(rep)
    for k in ("arch_rules", "norm_shift", gar.SYNTH_PREFIX):
        assert k not in s
    assert rep["results"]["mapping"]["permute_archs"] == ["llama"]


def test_multisource_with_synthesized(tmp_path):
    """フル精度側が 2 つ (同じ重み) でも、合成されたテンソルを含めて止まらずに測れる。値の読めない合成のテンソル (config.json
    が無い元) があっても止まらない。"""
    hf = _hf_weights()
    f1 = _hf_dir(tmp_path, hf, name="a")
    f2 = _hf_dir(tmp_path, hf, name="b")
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf))
    res = run_quantstatic(f1, q, full_alt=[f2])["results"]
    rows = _rows({"results": res})
    assert rows[_q_norm(0)]["values_identical"] and rows[_q_norm(0)]["full_source"]["agreement"] == "all"
    assert res["summary"]["synthesized"]["n_identical"] == 2 * N_LAYERS
    f3 = _hf_dir(tmp_path, hf, name="c", config=None)
    res = run_quantstatic(f3, q, full_alt=[f1])["results"]
    rows = _rows({"results": res})
    assert rows[_q_norm(0)]["values_identical"] and rows[_q_norm(0)]["full_source"]["input"] == "full_alt[0]"
    assert rows[_q_norm(0)]["full_source"]["others"][0]["kind"] == "unsupported"


# --------------------------------------------------------------------------- 値の読めない合成・型・config の端の場合

DECL = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5}}


def test_unread_value_with_allow_unsupported_is_uncovered(tmp_path):
    """値の読めない合成のテンソルは、allow_unsupported = true でも合格相当にならない (被覆の外、verdict_notes に 1 行)。"""
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf, config=None)
    q = _write_gguf(tmp_path / "q.gguf", _convert(hf))
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5, "allow_unsupported": True}}
    res = run_quantstatic(f, q, declaration=decl)["results"]
    assert res["verdict"] == "not_judged"
    unc = res["declaration_check"]["coverage"]["uncovered"]
    assert "synthesized tensors (value not read)" in unc and unc["synthesized tensors (value not read)"].startswith(
        f"{N_LAYERS} tensor(s)")
    assert any("synthesized by the GGUF converter" in v for v in res["verdict_notes"])
    # 値の読める入力には、その単位も注記も出ない
    ok = run_quantstatic(_hf_dir(tmp_path, hf, name="ok"), q, declaration=decl)["results"]
    assert "synthesized tensors (value not read)" not in ok["declaration_check"]["coverage"]["uncovered"]
    assert not any("synthesized by the GGUF converter" in v for v in ok.get("verdict_notes") or ())


@pytest.mark.parametrize("ntype", ["F16", "Q8_0"])
def test_norm_stored_in_other_types(tmp_path, ntype):
    """norm を F16・Q8_0 で書いた GGUF: 規則の変換が形式の側 (f16 / affine) でも当たり、+1 の無いものは合わない。"""
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    names = [f"blk.{b}.{n}.weight" for b in range(N_LAYERS) for n in ("attn_norm", "post_attention_norm", "ffn_norm",
                                                                         "post_ffw_norm")]
    types = {n: ntype for n in names}
    good = run_quantstatic(f, _write_gguf(tmp_path / "g.gguf", _convert(hf), types=types))["results"]
    bad = run_quantstatic(f, _write_gguf(tmp_path / "b.gguf", _convert(hf, add_one=False), types=types))["results"]
    rg, rb = _rows({"results": good}), _rows({"results": bad})
    n = P + "layers.0.input_layernorm.weight"
    kind = "f16" if ntype == "F16" else "affine"
    assert rg[n]["kind"] == rb[n]["kind"] == kind and "transform_choice" not in rg[n]
    assert rg[n]["stats"]["tensor_rel_error"] < 0.01 < rb[n]["stats"]["tensor_rel_error"]
    if ntype == "Q8_0":
        assert rg[n]["requant"]["reproduced"] and not rb[n]["requant"]["reproduced"]
    s = good["summary"]["norm_shift"]
    assert s["n_tensors"] == 4 * N_LAYERS and s["n_unquantized"] == 0 and s["n_identical"] == 0 and "counting" in s


def test_workers_give_the_same_report(pair):
    _, f, q = pair
    assert json.dumps(run_quantstatic(f, q)) == json.dumps(run_quantstatic(f, q, workers=3))


def test_block_count_out_of_range_and_small(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q0.gguf", _convert(hf), n_blocks=0))["results"]
    assert res["counts"]["matched"] == 0 and res["mapping"]["note"] == ige.MAP_NOTE_BLOCK_COUNT
    from unittest import mock
    real = ig.GGUFIndex.field
    for value, shown in (("9" * 63, "'" + "9" * 63 + "... (65 characters)"), ("x", "'x'"), (True, "True"),
                         (np.int64(-1), -1), (10 ** 9, 10 ** 9)):
        with mock.patch.object(ig.GGUFIndex, "field", lambda g, k: value if k.endswith("block_count") else real(g, k)):
            m = run_quantstatic(f, str(tmp_path / "q0.gguf"))["results"]["mapping"]
        assert (m["note"], m["block_count"]) == (ige.MAP_NOTE_BLOCK_COUNT, shown)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q1.gguf", _convert(hf), n_blocks=1))["results"]
    # 層 1 の名前は表に無い: どちらの側も対応しない (合成も層 0 の分だけ)
    assert res["mapping"]["arch_rules"]["synthesized"]["n_tensors"] == 2
    assert res["counts"]["unmatched_full"] == 12 and res["counts"]["unmatched_quant"] == 14


@pytest.mark.parametrize("text, why", [
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": NaN}}', "is not a finite number"),
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": Infinity}}', "is not a finite number"),
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": "3.87"}}', "is not a finite number"),
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": true}}', "is not a finite number"),
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": 1e39}}', "is not a finite number in float32"),
    ('{"text_config": "x", "head_dim": 16}', "has no qk_scale_factor"),
    ('[1, 2]', "is not a JSON object"),
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": "' + "9" * 62 + '"}}', "'" + "9" * 62 + "' is not a finite number"),
    ('{"text_config": {"head_dim": 16, "qk_scale_factor": "' + "9" * 63 + '"}}',
     "'" + "9" * 63 + "... (65 characters) is not a finite number"),
])
def test_unusable_config_values(tmp_path, text, why):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf, config=text)
    rep = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf)))
    res = rep["results"]
    r = _rows(rep)[_q_norm(0)]
    assert r["kind"] == "unsupported" and why in r["mapping"]["check"]
    assert why in res["mapping"]["arch_rules"]["synthesized"]["values"]["attn_q_norm.weight"]["not_read"]
    assert _rows(rep)[_k_norm(0)]["values_identical"] and res["verdict"] != "pass"
    if text.startswith("["):
        assert "is not a JSON object" in res["mapping"]["arch_rules"]["synthesized"]["length_from"]
        assert "is not a JSON object" in res["mapping"]["arch_rules"]["qk_permute"]["config_json"]


def test_unusable_head_counts_recorded(tmp_path):
    hf = _hf_weights()
    cfg = json.loads(json.dumps(CONFIG))
    cfg["text_config"]["num_key_value_heads"] = "2"
    cfg["text_config"]["head_dim"] = 0
    f = _hf_dir(tmp_path, hf, config=cfg)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", _convert(hf)))["results"]
    cj = res["mapping"]["arch_rules"]["qk_permute"]["config_json"]
    assert cj["agrees"] is True and "text_config.num_key_value_heads" in cj["unusable"]
    assert "is not a positive integer" in cj["unusable"]["text_config.num_key_value_heads"]
    lf = res["mapping"]["arch_rules"]["synthesized"]["length_from"]
    assert lf.startswith("GGUF muse-glimmer.attention.key_length") and "head_dim = 0 is not a positive integer" in lf
    assert res["summary"]["synthesized"]["n_identical"] == 2 * N_LAYERS


@pytest.mark.parametrize("name, delta", [("blk.0.attn_norm.weight", 0.5), ("output_norm.weight", 1.0)])
def test_wrong_shift_is_reported(tmp_path, name, delta):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    t = _convert(hf)
    t[name] = t[name] + np.float32(delta) - (np.float32(1.0) if delta == 0.5 else 0)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", t))["results"]
    assert res["summary"]["unquantized"]["n_differ"] == 1


def test_synthesized_length_and_key_length(tmp_path):
    hf = _hf_weights()
    f = _hf_dir(tmp_path, hf)
    t = _convert(hf)
    t["blk.0.attn_q_norm.weight"] = np.full(8, QK_SCALE, np.float32)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", t))["results"]
    r = _rows({"results": res})[_q_norm(0)]
    assert r["kind"] == "shape_mismatch" and res["summary"]["synthesized"]["n_other"] == 1
    # key_length が無くても config.json の head_dim で比べる
    res = run_quantstatic(f, _write_gguf(tmp_path / "nk.gguf", _convert(hf), key_length=None))["results"]
    assert res["summary"]["synthesized"]["n_identical"] == 2 * N_LAYERS
    # どちらも無ければ対にしない (理由つき)
    f2 = _hf_dir(tmp_path, hf, name="nocfg", config=None)
    res = run_quantstatic(f2, _write_gguf(tmp_path / "nk2.gguf", _convert(hf), key_length=None))["results"]
    syn = res["mapping"]["arch_rules"]["synthesized"]
    assert syn["n_tensors"] == 0 and "length_problem" in syn
    assert res["counts"]["unmatched_quant"] == 2 * N_LAYERS


def test_text_tensor_under_vision_prefix(tmp_path):
    hf = _hf_weights()
    n = P + "layers.0.mlp.up_proj.weight"
    hf["model.vision_tower." + n] = hf.pop(n)
    t = _convert({**hf, n: hf["model.vision_tower." + n]})
    f = _hf_dir(tmp_path, hf)
    res = run_quantstatic(f, _write_gguf(tmp_path / "q.gguf", t))["results"]
    assert res["mapping"]["unmatched_quant"]["examples"] == ["blk.0.ffn_up.weight"]
    assert res["mapping"]["arch_rules"]["mmproj_excluded"]["count"] == 5


def test_config_precedence(tmp_path):
    hf = _hf_weights()
    cfg = json.loads(json.dumps(CONFIG))
    cfg["qk_scale_factor"] = 9.0                  # 最上位より text_config が優先 (変換と同じ)
    rep = run_quantstatic(_hf_dir(tmp_path, hf, config=cfg), _write_gguf(tmp_path / "q.gguf", _convert(hf)))
    assert _rows(rep)[_q_norm(0)]["values_identical"]
    assert _rows(rep)[_q_norm(0)]["mapping"]["value_from"].startswith("config.json text_config.qk_scale_factor")
    flat = {k: v for k, v in CONFIG["text_config"].items()}          # text_config の無い平らな config.json
    rep = run_quantstatic(_hf_dir(tmp_path, hf, name="flat", config=flat),
                          _write_gguf(tmp_path / "q2.gguf", _convert(hf)))
    r = _rows(rep)[_q_norm(0)]
    assert r["values_identical"] and r["mapping"]["value_from"].startswith("config.json qk_scale_factor")


def test_q_proj_bias_is_permuted(tmp_path):
    hf = _hf_weights()
    rng = np.random.default_rng(9)
    hf[P + "layers.0.self_attn.q_proj.bias"] = bf16_round(rng.standard_normal(N_HEAD * HEAD_DIM).astype(np.float32))
    hf[P + "layers.0.self_attn.k_proj.bias"] = bf16_round(rng.standard_normal(N_KV * HEAD_DIM).astype(np.float32))
    t = _convert({k: v for k, v in hf.items() if not k.endswith(".bias")})
    t["blk.0.attn_q.bias"] = _unpermute(hf[P + "layers.0.self_attn.q_proj.bias"], N_HEAD)
    t["blk.0.attn_k.bias"] = _unpermute(hf[P + "layers.0.self_attn.k_proj.bias"], N_KV)
    res = run_quantstatic(_hf_dir(tmp_path, hf), _write_gguf(tmp_path / "q.gguf", t))["results"]
    rows = _rows({"results": res})
    for leaf in ("q_proj", "k_proj"):
        r = rows[P + f"layers.0.self_attn.{leaf}.bias"]
        assert r["transform_choice"]["chosen"] == "permuted" and r["values_identical"]
    assert res["counts"]["unmatched_full"] == res["counts"]["unmatched_quant"] == 0


def test_name_taken_count_matches_pairs(tmp_path):
    hf = _hf_weights()
    t = _convert(hf)
    hf[_q_norm(0)] = np.ones(HEAD_DIM, np.float32)
    res = run_quantstatic(_hf_dir(tmp_path, hf), _write_gguf(tmp_path / "q.gguf", t))["results"]
    syn = res["mapping"]["arch_rules"]["synthesized"]
    assert syn["n_tensors"] == 2 * N_LAYERS - 1 == res["summary"]["synthesized"]["n_tensors"]
    assert syn["n_name_taken"] == 1 and syn["name_taken"] == [_q_norm(0)]
