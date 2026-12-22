"""quant static: 量子化側の GGUF が長さ 1 の次元を足した形 (全テンソルを 4 次元で書いたファイルなど。量子化側に余分な長さ 1 の次元がある向きだけ) で書かれているときの
単体テスト。合成の小さな重みだけを使う。

- GGUF どうし・safetensors → GGUF のどちらでも、型 F32・F16・Q8_0・K 系 (llama.cpp で作った固定データと素朴な Q4_K) で、
  4 次元に埋めた量子化側の測定値が、埋めていないものと同じ (行の ``length1_dims_ignored`` を除いて一致し、まとめも
  ``length1_dims_ignored`` を除いて一致する)。
- attn_q / attn_k の並べ替えの候補が 4 次元でも作られ、データから同じ側が選ばれる。
- 長さ 1 でない次元の違い、要素数が同じで並びが違う形、ブロック量子化でいちばん内側の次元が違う形は shape_mismatch の
  まま。
- 長さ 1 の次元の違いが無い入力には、新しい項目が出ない。
"""
import json
import os

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from _kquant_synth import q4k_pack

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi.checks.quantstatic import run_quantstatic  # noqa: E402
from kbi.checks.quantformats import source as qsrc  # noqa: E402
from kbi.core import io_gguf as ig  # noqa: E402
from kbi.core import io_gguf_ext as ige  # noqa: E402

K_TYPES = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")
KEY = "length1_dims_ignored"


@pytest.fixture(scope="module")
def kq_blocks():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kquant_blocks.npz")
    if not os.path.exists(p):
        pytest.skip("tests/data/kquant_blocks.npz is missing (fixed K-quant blocks made with llama.cpp; see NOTICE)")
    return np.load(p)


def _pad(a: np.ndarray, ndim: int = 4) -> np.ndarray:
    """先頭 (GGUF の次元の並びでは末尾) に長さ 1 の次元を足して ndim 次元にする。"""
    return a.reshape((1,) * (ndim - a.ndim) + a.shape)


def _write(path, tensors: dict, pad: bool = False, arch="llama", n_head=4, n_head_kv=2, n_blocks=2, shapes=None):
    """tensors: name → (値, 型名)。型名は F32 / F16 (値は float32) か、量子化型 (値が float32 なら gguf で量子化し、
    uint8 ならそのブロックの生バイト [行, 行のバイト数])。pad なら全テンソルを 4 次元にして書く。shapes: name → 書く形
    (要素の形。pad より優先。形を付け替えるだけで、バイトの並びは変えない)。"""
    w = gguf.GGUFWriter(str(path), arch)
    w.add_block_count(n_blocks)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    for n, (a, qt) in tensors.items():
        raw = None
        if qt == "F32":
            d = np.asarray(a, np.float32)
        elif qt == "F16":
            d = np.asarray(a, np.float32).astype(np.float16)
        else:
            raw = gguf.GGMLQuantizationType[qt]
            d = a if a.dtype == np.uint8 else gguf.quants.quantize(np.asarray(a, np.float32), raw)
        if shapes and n in shapes:
            if raw is not None:                  # 生バイトの形 (いちばん内側をバイト数に)
                bs, ts = gguf.GGML_QUANT_SIZES[raw]
                s = tuple(shapes[n])
                d = d.reshape(s[:-1] + (s[-1] // bs * ts,))
            else:
                d = d.reshape(shapes[n])
        elif pad:
            d = _pad(d)
        w.add_tensor(n, d, raw_dtype=raw)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _strip(rep: dict) -> tuple:
    """比べる部分: 行 (length1_dims_ignored を除く) とまとめ (length1_dims_ignored を除く) と数。"""
    res = rep["results"]
    rows = [{k: v for k, v in r.items() if k != KEY} for r in res["rows"]]
    summ = {k: v for k, v in res["summary"].items() if k != KEY}
    return rows, summ, res["counts"], res["verdict"]


def _assert_same_measurement(plain: dict, padded: dict, n_padded: int, ndim: int = 4):
    assert _strip(plain) == _strip(padded)
    assert KEY not in json.dumps(plain)
    rows = padded["results"]["rows"]
    assert sum(1 for r in rows if KEY in r) == n_padded
    for r in rows:
        if KEY in r:
            q = r[KEY]["quant_shape"]
            assert len(q) == ndim and [d for d in q if d != 1] == [d for d in r["shape"] if d != 1]
    s = padded["results"]["summary"][KEY]
    assert s["n_tensors"] == n_padded and s["by_stored_ndim"] == {str(ndim): n_padded}
    assert s["tensors"] == sorted(r["tensor"] for r in rows if KEY in r)
    assert "rule" in s
    extra = [n for n in padded["notes"] if n not in plain["notes"]]
    assert len(extra) == 1 and extra[0].startswith(f"{n_padded} tensor(s) of the quantized GGUF file")
    assert [n for n in padded["notes"] if n != extra[0]] == plain["notes"]
    assert "shape_mismatch" not in padded["results"]["counts"]["by_kind"]


# --------------------------------------------------------------------------- GGUF どうし

def _gguf_tensors(kq_blocks):
    rng = np.random.default_rng(11)
    full, quant = {}, {}
    w = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    full["blk.0.ffn_down.weight"], quant["blk.0.ffn_down.weight"] = (w, "F32"), (w, "Q8_0")
    w = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    full["blk.0.ffn_up.weight"], quant["blk.0.ffn_up.weight"] = (w, "F32"), (w, "F16")
    w = bf16_round(1 + 0.1 * rng.standard_normal(128).astype(np.float32))
    full["blk.0.attn_norm.weight"], quant["blk.0.attn_norm.weight"] = (w, "F32"), (w, "F32")
    w = bf16_round(rng.standard_normal((32, 256)).astype(np.float32) * 0.02)
    full["blk.0.ffn_gate.weight"], quant["blk.0.ffn_gate.weight"] = (w, "F32"), (q4k_pack(w), "Q4_K")
    for i, qt in enumerate(K_TYPES):             # llama.cpp で作った固定の K 系のブロック
        x, b = kq_blocks[f"{qt}/x"], kq_blocks[f"{qt}/blocks"]
        n = f"blk.1.t{i}.weight"
        full[n], quant[n] = (x, "F32"), (b.reshape(x.shape[0], -1), qt)
    return full, quant


def test_gguf_to_gguf_padded_quant_measures_the_same(tmp_path, kq_blocks):
    full, quant = _gguf_tensors(kq_blocks)
    f = _write(tmp_path / "full.gguf", full)
    q = _write(tmp_path / "q.gguf", quant)
    p = _write(tmp_path / "q4d.gguf", quant, pad=True)
    assert all(len(t.shape) == 4 for t in ig.GGUFIndex.open(p).tensors.values())
    plain, padded = run_quantstatic(f, q), run_quantstatic(f, p)
    _assert_same_measurement(plain, padded, len(quant))
    kinds = plain["results"]["counts"]["by_kind"]
    assert kinds == {"affine": 7, "f16": 1, "unquantized": 1}
    rows = {r["tensor"]: r for r in padded["results"]["rows"]}
    assert rows["blk.0.ffn_down.weight"]["requant"]["reproduced"] is True        # Q8_0 の再量子化もバイト一致
    assert rows["blk.0.ffn_down.weight"]["scheme"]["decoder_selfcheck_mismatch"] == 0
    assert rows["blk.0.ffn_down.weight"][KEY] == {"quant_shape": [1, 1, 64, 128]}
    assert rows["blk.0.attn_norm.weight"][KEY] == {"quant_shape": [1, 1, 1, 128]}
    for i in range(len(K_TYPES)):
        r = rows[f"blk.1.t{i}.weight"]
        assert r["kind"] == "affine" and r["scheme"]["decoder_selfcheck_mismatch"] == 0
        assert r["stats"]["blocks"] is not None and r["spectral"]["computed"]


def test_gguf_to_gguf_padded_quant_with_declaration_same_verdict(tmp_path, kq_blocks):
    """宣言つきでも判定・宣言の照合が同じ。"""
    full, quant = _gguf_tensors(kq_blocks)
    f = _write(tmp_path / "full.gguf", full)
    q = _write(tmp_path / "q.gguf", quant)
    p = _write(tmp_path / "q4d.gguf", quant, pad=True)
    decl = {"kbi_declaration": "0.1", "quantstatic": {"step_ratio_range": [0.1, 10.0], "max_block_rel_error": 2.0,
                                                       "max_tensor_rel_error": 0.5}}
    a, b = run_quantstatic(f, q, declaration=decl), run_quantstatic(f, p, declaration=decl)
    assert a["results"]["verdict"] == b["results"]["verdict"]
    assert a["results"]["declaration_check"] == b["results"]["declaration_check"]
    _assert_same_measurement(a, b, len(quant))


def test_full_side_padded_quant_plain_stays_mismatch(tmp_path):
    """逆向き (フル精度側が長さ 1 の次元を足した GGUF で、量子化側が普通の形) は、従来どおり shape_mismatch。"""
    rng = np.random.default_rng(3)
    w = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    n = bf16_round(1 + 0.1 * rng.standard_normal(128).astype(np.float32))
    f = _write(tmp_path / "full4d.gguf", {"blk.0.ffn_down.weight": (w, "F32"), "blk.0.attn_norm.weight": (n, "F32")},
               pad=True)
    q = _write(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (w, "Q8_0"), "blk.0.attn_norm.weight": (n, "F32")})
    rep = run_quantstatic(f, q)
    res = rep["results"]
    rows = {r["tensor"]: r for r in res["rows"]}
    assert rows["blk.0.ffn_down.weight"]["kind"] == "shape_mismatch"
    assert rows["blk.0.ffn_down.weight"]["quant_shape"] == [64, 128]
    assert rows["blk.0.attn_norm.weight"]["kind"] == "shape_mismatch"
    assert KEY not in json.dumps(rep)


def test_full_side_padded_low_rank_change_is_not_passed(tmp_path):
    """フル精度側だけ 4 次元で、量子化側にランク 1 の書き換え: 比べる形が 1 行の行列になってスペクトル比が弱まる経路に
    入らず、shape_mismatch のまま (宣言つきで pass にならない)。フル精度側が普通の形なら、スペクトル比の規則で落ちる。"""
    rng = np.random.default_rng(13)
    x = bf16_round(rng.standard_normal((512, 512)).astype(np.float32) * 0.02)
    u, v = rng.standard_normal(512), rng.standard_normal(512)
    y = (x + 0.004 * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v)) * 512 ** 0.5).astype(np.float32)
    name = "blk.0.ffn_down.weight"
    q = _write(tmp_path / "q.gguf", {name: (y, "Q8_0")})
    decl = {"kbi_declaration": "0.1", "quantstatic": {"spectral_ratio_max": 3.0}}
    plain = run_quantstatic(_write(tmp_path / "full.gguf", {name: (x, "F32")}), q, declaration=decl)["results"]
    r = plain["rows"][0]
    assert r["kind"] == "affine" and r["spectral"]["ratio"] > 3.0 and plain["verdict"] == "fail"
    padded = run_quantstatic(_write(tmp_path / "full4d.gguf", {name: (x, "F32")}, pad=True), q,
                             declaration=decl)["results"]
    assert padded["rows"][0]["kind"] == "shape_mismatch" and KEY not in padded["rows"][0]
    assert padded["verdict"] != "pass"


def test_multisource_padded_quant_measures_the_same(tmp_path, kq_blocks):
    """フル精度側が複数のときも、4 次元の量子化側の結果 (採った元・元どうしの比べを含む) は埋めていないものと同じ。"""
    full, quant = _gguf_tensors(kq_blocks)
    f1 = _write(tmp_path / "full1.gguf", full)
    f2 = _write(tmp_path / "full2.gguf", full)
    q = _write(tmp_path / "q.gguf", quant)
    p = _write(tmp_path / "q4d.gguf", quant, pad=True)
    plain, padded = run_quantstatic(f1, q, full_alt=[f2]), run_quantstatic(f1, p, full_alt=[f2])
    _assert_same_measurement(plain, padded, len(quant))
    assert padded["results"]["full_sources"] == plain["results"]["full_sources"]
    for r in padded["results"]["rows"]:
        assert r["full_source"]["input"] == r["full_source"]["available_on"][0]


def test_unsupported_type_padded_keeps_reason(tmp_path):
    """この版が比べられない型 (TQ2_0) の 4 次元のテンソル: 行は従来と同じ理由の unsupported に length1_dims_ignored が
    付き、宣言つきでも pass にならない。"""
    rng = np.random.default_rng(17)
    x = rng.standard_normal((64, 256)).astype(np.float32) * 0.02
    raw = rng.integers(0, 256, size=(64, 66), dtype=np.uint8)     # TQ2_0: 256 要素 / 66 バイト
    raw.reshape(-1, 66)[:, 65] = 0x10                    # 各ブロックの末尾の F16 の d を小さな有限の値にする
    name = "blk.0.ffn_down.weight"
    f = _write(tmp_path / "full.gguf", {name: (x, "F32")})
    q = _write(tmp_path / "q.gguf", {name: (raw, "TQ2_0")})
    p = _write(tmp_path / "q4d.gguf", {name: (raw, "TQ2_0")}, pad=True)
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.5}}
    plain, padded = run_quantstatic(f, q, declaration=decl), run_quantstatic(f, p, declaration=decl)
    rp, rq = plain["results"]["rows"][0], padded["results"]["rows"][0]
    assert rp["kind"] == rq["kind"] == "unsupported" and rp["reason"] == rq["reason"]
    assert rq[KEY] == {"quant_shape": [1, 1, 64, 256]}
    assert padded["results"]["verdict"] == plain["results"]["verdict"] != "pass"
    _assert_same_measurement(plain, padded, 1)


# --------------------------------------------------------------------------- safetensors → GGUF (並べ替えの候補を含む)

def _hf_pair(tmp_path, pad, qtypes):
    """HF (BF16) と、それを llama の並べ替えを当てて GGUF に書いたもの。qtypes: attn_q・attn_k・ffn_down の型。"""
    rng = np.random.default_rng(5)
    hidden, n_head, n_kv, hd = 256, 4, 2, 16
    hf = {"model.layers.0.self_attn.q_proj.weight": rng.standard_normal((n_head * hd, hidden)),
          "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((n_kv * hd, hidden)),
          "model.layers.0.mlp.down_proj.weight": rng.standard_normal((hidden, 256)),
          "model.layers.0.input_layernorm.weight": 1 + 0.1 * rng.standard_normal(hidden),
          "model.norm.weight": 1 + 0.1 * rng.standard_normal(hidden)}
    hf = {k: bf16_round(np.asarray(v, np.float32) * 0.05) for k, v in hf.items()}
    d = tmp_path / "hf"
    if not d.exists():
        write_safetensors(str(d / "model.safetensors"), hf)
    gq = ige.llama_permute(hf["model.layers.0.self_attn.q_proj.weight"], n_head, n_head)
    gk = ige.llama_permute(hf["model.layers.0.self_attn.k_proj.weight"], n_head, n_kv)
    gd = hf["model.layers.0.mlp.down_proj.weight"]

    def enc(a, qt):
        return (q4k_pack(a), qt) if qt == "Q4_K" else (a, qt)
    gt = {"blk.0.attn_q.weight": enc(gq, qtypes[0]), "blk.0.attn_k.weight": enc(gk, qtypes[1]),
          "blk.0.ffn_down.weight": enc(gd, qtypes[2]),
          "blk.0.attn_norm.weight": (hf["model.layers.0.input_layernorm.weight"], "F32"),
          "output_norm.weight": (hf["model.norm.weight"], "F32")}
    q = _write(tmp_path / ("q4d.gguf" if pad else "q.gguf"), gt, pad=pad, n_head=n_head, n_head_kv=n_kv, n_blocks=1)
    return str(d), q


@pytest.mark.parametrize("qtypes", [("Q8_0", "Q8_0", "Q8_0"), ("F16", "F16", "F32"), ("Q4_K", "Q4_K", "Q4_K"),
                                    ("Q8_0", "F16", "Q4_K")])
def test_safetensors_to_gguf_padded_quant_measures_the_same(tmp_path, qtypes):
    f, q = _hf_pair(tmp_path, False, qtypes)
    _, p = _hf_pair(tmp_path, True, qtypes)
    plain, padded = run_quantstatic(f, q), run_quantstatic(f, p)
    _assert_same_measurement(plain, padded, 5)
    m = padded["results"]["mapping"]
    assert m["n_transformed"] == 2 and m["transforms"] == ["llama_permute"]
    rows = {r["quant_tensor"]: r for r in padded["results"]["rows"]}
    for n in ("blk.0.attn_q.weight", "blk.0.attn_k.weight"):
        assert rows[n]["transform"]["op"] == "llama_permute"
        assert rows[n]["transform_choice"]["chosen"] == "permuted"
    assert padded["results"]["summary"]["transform_choice"]["n_permuted"] == 2
    assert padded["results"]["summary"]["aggregate"]["n_over_half_unexplained"] == 0


def test_permute_candidate_from_padded_shape(tmp_path):
    """名前の対応づけで、4 次元の attn_q / attn_k にも並べ替えの候補が付く (行の数はフル精度側の形から)。"""
    f, q = _hf_pair(tmp_path, False, ("Q8_0", "Q8_0", "Q8_0"))
    _, p = _hf_pair(tmp_path, True, ("Q8_0", "Q8_0", "Q8_0"))
    hf_names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.self_attn.k_proj.weight"]
    shapes = {"model.layers.0.self_attn.q_proj.weight": (64, 256), "model.layers.0.self_attn.k_proj.weight": (32, 256)}
    mp, _, _ = ige.hf_to_gguf_map(ig.GGUFIndex.open(q), hf_names, shapes)
    mp4, _, _ = ige.hf_to_gguf_map(ig.GGUFIndex.open(p), hf_names, shapes)
    assert mp == mp4 and all(tr is not None for _gn, tr in mp4.values())
    mp4_noshape, _, _ = ige.hf_to_gguf_map(ig.GGUFIndex.open(p), hf_names)      # 形を渡さなければ従来どおり (候補なし)
    assert all(tr is None for _gn, tr in mp4_noshape.values())


def _same_shape_3d_pair(tmp_path, gguf_shape):
    """HF の q_proj / k_proj が先頭に長さ 1 の次元のある 3 次元 (1, 行, 列)、GGUF 側は gguf_shape の形の F32。"""
    rng = np.random.default_rng(19)
    q = bf16_round(rng.standard_normal((1, 64, 256)).astype(np.float32) * 0.05)
    k = bf16_round(rng.standard_normal((1, 32, 256)).astype(np.float32) * 0.05)
    write_safetensors(str(tmp_path / "hf" / "model.safetensors"),
                      {"model.layers.0.self_attn.q_proj.weight": q, "model.layers.0.self_attn.k_proj.weight": k})
    g = _write(tmp_path / "q.gguf", {"blk.0.attn_q.weight": (q, "F32"), "blk.0.attn_k.weight": (k, "F32")},
               shapes={"blk.0.attn_q.weight": gguf_shape(q.shape), "blk.0.attn_k.weight": gguf_shape(k.shape)},
               n_head=4, n_head_kv=2, n_blocks=1)
    return str(tmp_path / "hf"), g


def test_same_shape_3d_attn_has_no_candidate_as_before(tmp_path):
    """両側が同じ 3 次元の形 (先頭が長さ 1) の attn_q / attn_k: 従来どおり並べ替えの候補は付かず (行の数は GGUF 側の
    shape[0] = 1)、そのまま比べて同一。"""
    f, q = _same_shape_3d_pair(tmp_path, lambda s: s)
    res = run_quantstatic(f, q)["results"]
    assert len(res["rows"]) == 2
    for r in res["rows"]:
        assert r["transform"] is None and r["kind"] == "unquantized" and r["identical"] and KEY not in r
    assert res["mapping"]["n_transformed"] == 0


def test_reverse_direction_candidate_as_before(tmp_path):
    """逆向き (HF が (1, 行, 列)、GGUF が (行, 列)): 候補は従来どおり GGUF 側の shape[0] で決まって付き、行は
    shape_mismatch のまま。"""
    f, q = _same_shape_3d_pair(tmp_path, lambda s: s[1:])
    res = run_quantstatic(f, q)["results"]
    for r in res["rows"]:
        assert r["transform"] is not None and r["transform"]["op"] == "llama_permute"
        assert r["kind"] == "shape_mismatch" and KEY not in r
    assert res["mapping"]["n_transformed"] == 2


# --------------------------------------------------------------------------- shape_mismatch のまま

def test_other_shape_differences_stay_mismatch(tmp_path):
    rng = np.random.default_rng(7)
    a = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    v = bf16_round(1 + 0.1 * rng.standard_normal(2048).astype(np.float32))
    full = {"blk.0.ffn_down.weight": (a, "F32"),       # 長さ 1 でない次元が違う
            "blk.0.ffn_up.weight": (a, "F32"),         # 同じ要素数で並びが違う (64, 128) → (128, 64)
            "blk.0.ffn_gate.weight": (a, "F32"),       # 同じ要素数で並びが違う、長さ 1 を足しても
            "blk.0.attn_k.weight": (v, "F32"),         # 逆向き: フル精度側に余分な長さ 1 (2048, 1) → (2048,)
            "blk.0.attn_q.weight": (a, "F32"),         # 長さ 1 を除けば同じでも、順を保って消すだけでは得られない
            "blk.0.attn_v.weight": (v, "F32")}         # 量子化側に余分な長さ 1 (浮動小数でいちばん内側): 比べる
    quant = {"blk.0.ffn_down.weight": (a, "Q8_0"), "blk.0.ffn_up.weight": (a, "Q8_0"),
             "blk.0.ffn_gate.weight": (a, "Q8_0"), "blk.0.attn_k.weight": (v, "Q8_0"),
             "blk.0.attn_q.weight": (a, "F32"), "blk.0.attn_v.weight": (v, "F32")}
    f = _write(tmp_path / "full.gguf", full, shapes={"blk.0.attn_k.weight": (2048, 1), "blk.0.attn_q.weight": (64, 1, 128)})
    q = _write(tmp_path / "q.gguf", quant, shapes={"blk.0.ffn_down.weight": (2, 32, 128),
                                                    "blk.0.ffn_up.weight": (128, 64),
                                                    "blk.0.ffn_gate.weight": (1, 128, 1, 64),
                                                    "blk.0.attn_q.weight": (1, 1, 64, 128),
                                                    "blk.0.attn_v.weight": (2048, 1)})
    res = run_quantstatic(f, q)["results"]
    rows = {r["tensor"]: r for r in res["rows"]}
    for n, qs in (("blk.0.ffn_down.weight", [2, 32, 128]), ("blk.0.ffn_up.weight", [128, 64]),
                  ("blk.0.ffn_gate.weight", [1, 128, 1, 64]), ("blk.0.attn_k.weight", [2048]),
                  ("blk.0.attn_q.weight", [1, 1, 64, 128])):
        assert rows[n]["kind"] == "shape_mismatch" and rows[n]["quant_shape"] == qs and KEY not in rows[n], n
    r = rows["blk.0.attn_v.weight"]
    assert r["kind"] == "unquantized" and r["identical"] and r[KEY] == {"quant_shape": [2048, 1]}
    assert res["summary"][KEY]["n_tensors"] == 1


def test_length1_dims_only_rule():
    f = qsrc.length1_dims_only
    assert f((4096, 4096), (1, 1, 4096, 4096), "Q4_K")
    assert f((4096,), (1, 1, 1, 4096), "Q8_0")
    assert f((64, 128), (1, 64, 1, 128), "Q8_0")
    assert not f((1, 1, 4096, 4096), (4096, 4096), "Q8_0")       # 逆向き (フル精度側に余分な長さ 1)
    assert not f((2048, 1), (2048,), "F32") and not f((2048, 1), (2048,), "BF16")
    assert not f((64, 1, 128), (1, 64, 128), "F32")              # 長さ 1 を除けば同じでも、消すだけでは得られない
    assert not f((64, 1, 128), (1, 1, 64, 128), "F32")
    assert f((64, 1, 128), (1, 64, 1, 128), "F32")               # 順を保って消すと得られる
    assert not f((4096, 4096), (4096, 4096), "Q4_K")             # 同じ形は従来どおり (ここを通らない)
    assert not f((2, 3), (3, 2), "F32")
    assert not f((2, 3), (1, 3, 2), "F32")
    assert not f((64, 128), (2, 32, 128), "F32")
    assert f((2048,), (2048, 1), "F32")                         # 浮動小数ならいちばん内側の長さ 1 も消せる
    assert not f((2048,), (2048, 1), "Q8_0")                     # ブロック量子化ではいちばん内側が同じであること
    assert f((), (1,), "F32") and not f((), (2,), "F32")


def test_with_shape_keeps_original_source(tmp_path):
    rng = np.random.default_rng(9)
    a = rng.standard_normal((64, 128)).astype(np.float32)
    p = _write(tmp_path / "q4d.gguf", {"blk.0.ffn_down.weight": (a, "Q8_0")}, pad=True)
    src = qsrc.Source(p)
    v = src.with_shape("blk.0.ffn_down.weight", (64, 128))
    assert src.shape("blk.0.ffn_down.weight") == (1, 1, 64, 128)
    assert v.shape("blk.0.ffn_down.weight") == (64, 128)
    y4, y2 = src.load_float("blk.0.ffn_down.weight"), v.load_float("blk.0.ffn_down.weight")
    assert y2.shape == (64, 128) and np.array_equal(y4.reshape(-1), y2.reshape(-1))
    s4, s2 = ige.affine_params(src.g, "blk.0.ffn_down.weight"), ige.affine_params(v.g, "blk.0.ffn_down.weight")
    assert s2[0].shape == (64, 128) and np.array_equal(s4[0].reshape(-1), s2[0].reshape(-1))
    with pytest.raises(ValueError):
        src.with_shape("blk.0.ffn_down.weight", (64, 127))


def test_no_new_items_without_length1_difference(tmp_path, kq_blocks):
    full, quant = _gguf_tensors(kq_blocks)
    f = _write(tmp_path / "full.gguf", full)
    q = _write(tmp_path / "q.gguf", quant)
    rep = run_quantstatic(f, q)
    s = json.dumps(rep)
    assert KEY not in s and "dimensions of length 1" not in s
