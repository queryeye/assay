"""quant static: GGUF の IQ 系 (種別 "codebook") の単体テスト。合成の小さな重みだけを使う。

- 型ごとの復元: llama.cpp (ggml) の量子化器で作った固定データ (tests/data/iq_blocks.npz) の 9 型で、gguf パッケージの
  復元と、行のかたまりごとの復元 (``gguf_codebook.dequantize_chunked``) が、同じデータに入れた C の復元値とビット単位で
  一致する。ブロックの大きさが gguf_layout の表・gguf パッケージの表と合う。
- 行の形: 種別 codebook、相対誤差 (復元値から計算した値と一致)、格納のブロックごとの相対誤差、スペクトル比、
  再量子化は試みない (理由つき)、ステップの偏差を持たない (not_applicable)。まとめ results.codebook。
- 宣言: ステップの規則だけの宣言でも、相対誤差とスペクトルの規則を書いた宣言でも pass にならない (型は被覆の外)。上限を
  超えれば fail。
- 改変: 量子化前の重みにランク 1 の変更を入れると、スペクトル比と相対誤差に出る。
- 4 次元で書いた量子化側 (長さ 1 の次元)、safetensors からの llama の並べ替えの選択、--names・--workers・--full-alt。
- 入っている gguf に IQ の復元が無いとき (古い版を模す): 従来どおりの理由の未対応。
- 比べなかった IQ のテンソル (未対応・形の不一致・量子化側にだけある) は、allow_* を true にしても被覆の外 (pass に
  ならない)。IQ と K 系が混ざる入力で K 系の規則が満たされても pass にならない。
- 強い低ランクの成分を持つ重みでは、改変が無くてもスペクトル比が 1 を超える (ビット数の少ない型ほど)。
- IQ の無い入力のレポートに、この種別の項目が出ない。
"""
import json
import os

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from _iq_synth import iq4xs_pack

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi.checks.quantstatic import run_quantstatic  # noqa: E402
from kbi.core import determinism  # noqa: E402
from kbi.checks.quantformats import gguf_codebook as gc  # noqa: E402
from kbi.core import gguf_layout as gl  # noqa: E402
from kbi.core import io_gguf as ig  # noqa: E402
from kbi.core import io_gguf_ext as ige  # noqa: E402
from test_quantstatic_length1_dims import _write  # noqa: E402

TYPES = gc.IQ_TYPES


@pytest.fixture(scope="module")
def iq_blocks():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "iq_blocks.npz")
    if not os.path.exists(p):
        pytest.skip("tests/data/iq_blocks.npz is missing (fixed IQ blocks made with llama.cpp; see NOTICE)")
    return np.load(p)


def _need_types():
    miss = [t for t in TYPES if not gc.iq_supported(t)]
    if miss:
        pytest.skip(f"the installed gguf has no dequantization for {miss}")


def _bits(a):
    return np.ascontiguousarray(a, np.float32).view(np.uint32)


def _same_values(a, b) -> bool:
    """有限の値はビット単位で同じ、有限でない値は位置と種類 (NaN・+inf・-inf) が同じ。"""
    a, b = np.asarray(a, np.float32).reshape(-1), np.asarray(b, np.float32).reshape(-1)
    fa, fb = np.isfinite(a), np.isfinite(b)
    if not (np.array_equal(fa, fb) and np.array_equal(np.isnan(a), np.isnan(b))):
        return False
    return np.array_equal(_bits(a[fa]), _bits(b[fb])) and np.array_equal(a[~fa & ~np.isnan(a)], b[~fb & ~np.isnan(b)])


# --------------------------------------------------------------------------- 復元

def test_block_sizes_agree():
    from gguf.constants import GGML_QUANT_SIZES
    lay = {v[0]: (v[1], v[2]) for v in gl.GGML_TYPES.values()}
    for t in TYPES:
        assert lay[t] == tuple(GGML_QUANT_SIZES[gguf.GGMLQuantizationType[t]])
        bs, ts = lay[t]
        assert gc.bits_per_weight(t) == ts * 8 / bs
    assert gc.bits_per_weight("IQ4_XS") == 4.25 and gc.bits_per_weight("IQ3_S") == 3.4375


def test_dequantize_matches_c_fixture(tmp_path, iq_blocks):
    """固定データの C の復元値と、gguf の復元・かたまりごとの復元がビット単位で一致する (9 型)。"""
    _need_types()
    x = iq_blocks["x"]
    tensors = {}
    for i, t in enumerate(TYPES):
        b, y = iq_blocks[f"{t}/blocks"], iq_blocks[f"{t}/y_c"]
        assert y.shape == x.shape
        got = gguf.quants.dequantize(b, gguf.GGMLQuantizationType[t])
        assert np.array_equal(_bits(got), _bits(y)), t
        tensors[f"blk.0.t{i}.weight"] = (b, t)
        # 量子化の誤差は型の bpw の順に大きくなる向き (目安。IQ1 系はどれも大きい)
        assert 0 < np.linalg.norm(y - x) / np.linalg.norm(x) < 1.0
    p = _write(tmp_path / "q.gguf", tensors)
    g = ig.GGUFIndex.open(p)
    for i, t in enumerate(TYPES):
        y = iq_blocks[f"{t}/y_c"]
        a = gc.dequantize_chunked(g, f"blk.0.t{i}.weight")
        assert a.shape == y.shape and np.array_equal(_bits(a), _bits(y)), t
        assert np.array_equal(_bits(g.dequantize(f"blk.0.t{i}.weight")), _bits(y)), t


def test_dequantize_matches_c_on_random_bytes(iq_blocks):
    """乱数のバイトのブロック (格子の番号・符号・小ブロックの尺度を広く通す) でも、gguf の復元が C の復元値と一致する。"""
    _need_types()
    for t in TYPES:
        b, y = iq_blocks[f"{t}/rand_blocks"], iq_blocks[f"{t}/rand_y_c"]
        got = np.asarray(gguf.quants.dequantize(b, gguf.GGMLQuantizationType[t]), np.float32).reshape(-1)
        assert got.size == y.size and _same_values(got, y), t
        if t != "IQ1_M":                        # d を有限にしたブロック: 復元値も有限
            assert np.isfinite(y).all(), t


@pytest.mark.parametrize("shape", [(512,), (8, 512), (2, 4, 512)])
def test_chunked_dequantize_all_types_and_shapes(tmp_path, iq_blocks, monkeypatch, shape):
    """かたまりの大きさを 1 行・3 行・全体にしても、9 型・1 / 2 / 3 次元のどれでも値が C の復元値と同じ。"""
    _need_types()
    tensors, want = {}, {}
    for i, t in enumerate(TYPES):
        b, y = iq_blocks[f"{t}/blocks"], iq_blocks[f"{t}/y_c"]
        n = int(np.prod(shape))
        rows = n // 512
        tensors[f"blk.0.t{i}.weight"] = (b[:rows], t)
        want[f"blk.0.t{i}.weight"] = y[:rows].reshape(shape)
    p = _write(tmp_path / "q.gguf", tensors, shapes={k: shape for k in tensors})
    g = ig.GGUFIndex.open(p)
    for chunk in (2 * 512, 2 * 512 * 3, 10 ** 9):
        monkeypatch.setattr(gc, "CHUNK_ELEMS", chunk)
        for k, y in want.items():
            a = gc.dequantize_chunked(g, k)
            assert a.shape == y.shape and np.array_equal(_bits(a), _bits(y)), (k, chunk)


def test_chunked_dequantize_independent_of_chunking(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((64, 512)).astype(np.float32) * 0.02
    p = _write(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (iq4xs_pack(x), "IQ4_XS")})
    g = ig.GGUFIndex.open(p)
    whole = g.dequantize("blk.0.ffn_down.weight")
    monkeypatch.setattr(gc, "CHUNK_ELEMS", 2 * 512 * 3)        # 3 行ずつ (端数あり)
    a = gc.dequantize_chunked(g, "blk.0.ffn_down.weight")
    assert np.array_equal(_bits(a), _bits(whole))


def test_signs_fixed_values():
    """符号の式は固定 (レポートの比が版によって変わらないこと)。値は splitmix64 を整数で書いた別の実装で求めたもの。"""
    assert gc.signs(0, 16).tolist() == [-1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, -1, -1, -1, -1, -1]
    assert gc.signs(2 ** 40, 8).tolist() == [1, 1, 1, -1, 1, -1, -1, 1]
    assert gc.SIGN_SEED == 0


def test_signs_independent_of_chunking():
    a = gc.signs(0, 10000)
    b = np.concatenate([gc.signs(0, 3333), gc.signs(3333, 6667)])
    assert np.array_equal(a, b) and set(np.unique(a).tolist()) == {-1.0, 1.0}
    assert 0.45 < float((a > 0).mean()) < 0.55


# --------------------------------------------------------------------------- 行の形

def _fixture_pair(tmp_path, iq_blocks, types=TYPES):
    x = iq_blocks["x"]
    full = {f"blk.0.t{i}.weight": (x, "F32") for i, _ in enumerate(types)}
    quant = {f"blk.0.t{i}.weight": (iq_blocks[f"{t}/blocks"], t) for i, t in enumerate(types)}
    full["blk.0.attn_norm.weight"] = quant["blk.0.attn_norm.weight"] = (np.ones(512, np.float32), "F32")
    return _write(tmp_path / "full.gguf", full), _write(tmp_path / "q.gguf", quant)


def test_rows_per_type(tmp_path, iq_blocks):
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    assert res["counts"]["by_kind"] == {"codebook": len(TYPES), "unquantized": 1}
    assert res["counts"]["unsupported"] == 0
    x = iq_blocks["x"].astype(np.float64)
    for r in res["rows"]:
        if r["kind"] != "codebook":
            continue
        t = r["quant_type"]
        assert t == r["quant_dtype"] and t == TYPES[int(r["tensor"].split(".t")[1].split(".")[0])]
        y = iq_blocks[f"{t}/y_c"].astype(np.float64)
        s = r["stats"]
        assert s["tensor_rel_error"] == pytest.approx(np.linalg.norm(y - x) / np.linalg.norm(x), rel=1e-6)
        assert s["n_elements"] == x.size and s["blocks"] is None
        assert s["not_applicable"] == ["blocks", "dev_steps", "requant"]
        assert "max_dev_steps" not in s
        sb = s["storage_block_rel_error"]
        bs = gl.GGML_TYPES[int(gguf.GGMLQuantizationType[t])][1]
        assert sb["block_elems"] == bs and sb["n_blocks"] == x.size // bs
        e = (y - x).reshape(-1, bs)
        xx = x.reshape(-1, bs)
        assert sb["max"] == pytest.approx(float((np.linalg.norm(e, axis=1) / np.linalg.norm(xx, axis=1)).max()),
                                          rel=1e-6)
        assert r["scheme"]["format"] == gc.FORMAT_NAME and r["scheme"]["bits_per_weight"] == gc.bits_per_weight(t)
        assert r["requant"]["attempted"] is False and "quantizer" in r["requant"]["reason"]
        sp = r["spectral"]
        assert sp["computed"] and sp["ratio"] > 0 and sp["ratio_noise_bound"] > 0
    cb = res["codebook"]
    assert cb["n_tensors"] == cb["n_measured"] == len(TYPES) and cb["n_unsupported"] == 0
    assert sorted(cb["by_type"]) == sorted(TYPES)
    assert "codebook" in rep["params"] and rep["params"]["expected_step"]["codebook"].startswith("not applicable")
    assert any(n.startswith("GGUF IQ:") for n in rep["notes"])
    # 偏差の集計には入らない (ステップを持たない)
    assert res["summary"]["aggregate"]["n_elements"] == 0
    assert res["summary"]["requant"]["no_guarantee"]["count"] == len(TYPES)


def test_requant_disabled_reason(tmp_path, iq_blocks):
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks, ("IQ4_XS",))
    r = [r for r in run_quantstatic(f, q, requant=False)["results"]["rows"] if r["kind"] == "codebook"][0]
    assert r["requant"] == {"attempted": False, "reason": "requant disabled (requant=False)"}


# --------------------------------------------------------------------------- 宣言

DECL = "kbi_declaration"


@pytest.mark.parametrize("spec", [
    {"max_n_over_half": 0},
    {"max_frac_over_half": 0.5},
    {"step_ratio_range": [0.1, 10.0], "max_block_rel_error": 5.0},
    {"max_tensor_rel_error": 5.0},
    {"max_tensor_rel_error": 5.0, "spectral_ratio_max": 100.0},
    {"step_ratio_range": [0.1, 10.0], "max_block_rel_error": 5.0, "max_tensor_rel_error": 5.0,
     "spectral_ratio_max": 100.0, "max_n_over_half": 0},
])
def test_declaration_never_passes_iq(tmp_path, iq_blocks, spec):
    """IQ の型は合否の基準を持たない: どの宣言でも pass にならず、型は被覆の外。ステップの規則は照合 0 件で
    「評価できない」になり、その理由に IQ の形式が書かれる。"""
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks, ("IQ4_XS", "IQ3_S"))
    res = run_quantstatic(f, q, declaration={DECL: "0.1", "quantstatic": spec})["results"]
    assert res["verdict"] in ("not_judged", "fail")
    dc = res["declaration_check"]
    unc = json.dumps(dc.get("coverage", {}))
    assert "IQ4_XS" in unc and "IQ3_S" in unc
    for r in dc["rules"]:
        assert "IQ4_XS" not in (r.get("covers") or []) and "IQ3_S" not in (r.get("covers") or [])
        if r.get("not_evaluable") and r["rule"] in ("max_n_over_half", "max_frac_over_half (per tensor)",
                                                     "step_ratio_range", "max_block_rel_error"):
            assert "GGUF IQ codebook types" in r["not_evaluable_reason"]
            assert "EXL3" not in r["not_evaluable_reason"]
    if set(spec) <= {"max_tensor_rel_error", "spectral_ratio_max"}:
        assert res["verdict"] == "not_judged"
        assert "have no pass criterion" in dc["not_judged_reason"]
        if "spectral_ratio_max" in spec:
            sr = [r for r in dc["rules"] if r["rule"] == "spectral_ratio_max"][0]
            assert sr["codebook"]["n_checked"] == 2 and "no pass criterion" in sr["codebook"]["applied_as"]
    else:
        assert res["verdict"] == "fail"            # ステップの規則は照合 0 件 (評価できない) で fail


def test_declared_limits_still_fail(tmp_path, iq_blocks):
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks, ("IQ4_XS",))
    res = run_quantstatic(f, q, declaration={DECL: "0.1", "quantstatic": {"max_tensor_rel_error": 0.001}})["results"]
    assert res["verdict"] == "fail"
    rule = [r for r in res["declaration_check"]["rules"] if r["rule"] == "max_tensor_rel_error"][0]
    assert not rule["ok"] and rule["observed"]["n_failed"] == 1


# --------------------------------------------------------------------------- 改変

def _lowrank_case(tmp_path, scale):
    rng = np.random.default_rng(13)
    x = bf16_round(rng.standard_normal((256, 512)).astype(np.float32) * 0.02)
    u, v = rng.standard_normal(256), rng.standard_normal(512)
    y = (x + scale * np.outer(u / np.linalg.norm(u), v / np.linalg.norm(v)) * 512 ** 0.5).astype(np.float32)
    name = "blk.0.ffn_down.weight"
    f = _write(tmp_path / f"full{scale}.gguf", {name: (x, "F32")})
    q = _write(tmp_path / f"q{scale}.gguf", {name: (iq4xs_pack(y), "IQ4_XS")})
    return f, q


def test_low_rank_change_shows_in_spectral_ratio(tmp_path):
    _need_types()
    base = run_quantstatic(*_lowrank_case(tmp_path, 0.0))["results"]["rows"][0]
    bad = run_quantstatic(*_lowrank_case(tmp_path, 0.02))["results"]["rows"][0]
    assert base["kind"] == bad["kind"] == "codebook"
    assert 0.8 < base["spectral"]["ratio"] < 1.25
    assert bad["spectral"]["ratio"] > 3.0
    assert bad["stats"]["tensor_rel_error"] > base["stats"]["tensor_rel_error"]
    decl = {DECL: "0.1", "quantstatic": {"spectral_ratio_max": 3.0}}
    res = run_quantstatic(*_lowrank_case(tmp_path, 0.02), declaration=decl)["results"]
    assert res["verdict"] == "fail"


def test_change_in_one_row_shows_in_block_errors_not_in_ratio(tmp_path):
    """1 行だけの変化: 符号を入れ替えても行のノルムは変わらないので、スペクトル比はほとんど動かない (README に書いた
    限界)。格納のブロックごとの相対誤差の最大と、テンソルの相対誤差には出る。"""
    _need_types()
    rng = np.random.default_rng(21)
    x = bf16_round(rng.standard_normal((256, 512)).astype(np.float32) * 0.02)
    y = x.copy()
    y[7] += 0.05
    name = "blk.0.ffn_down.weight"
    f = _write(tmp_path / "full.gguf", {name: (x, "F32")})
    base = run_quantstatic(f, _write(tmp_path / "q0.gguf", {name: (iq4xs_pack(x), "IQ4_XS")}))["results"]["rows"][0]
    bad = run_quantstatic(f, _write(tmp_path / "q1.gguf", {name: (iq4xs_pack(y), "IQ4_XS")}))["results"]["rows"][0]
    assert bad["spectral"]["ratio"] < 1.3
    assert bad["stats"]["storage_block_rel_error"]["max"] > 1.0 > 3 * base["stats"]["storage_block_rel_error"]["max"]
    assert bad["stats"]["storage_block_rel_error"]["max_block"] // 2 == 7          # 1 行 = 512 要素 = 2 ブロック
    assert bad["stats"]["tensor_rel_error"] > 2 * base["stats"]["tensor_rel_error"]
    assert bad["spectral"]["ratio_noise_bound"] > 3 * base["spectral"]["ratio_noise_bound"]


def test_spectral_pieces_agree_with_whole(tmp_path):
    """要素数の上限を下げて部分ごとに計算した比も、改変を拾う (部分の比の最大)。符号は全体の通し番号で決まる。"""
    _need_types()
    f, q = _lowrank_case(tmp_path, 0.02)
    r = run_quantstatic(f, q, spectral_max_elems=256 * 128)["results"]["rows"][0]
    sp = r["spectral"]
    assert sp["computed"] and sp["pieces"]["n"] == 4 and sp["method"].endswith("+pieces")
    assert sp["ratio"] > 1.5 and sp["ratio"] == sp["pieces"]["ratio_max"]
    rng = np.random.default_rng(0)
    D = rng.standard_normal((6, 40)).astype(np.float32)
    whole = gc.spectral(D, True, 10 ** 9)
    one_piece = gc.spectral(D, False, 10 ** 9)
    assert whole["ratio"] == one_piece["ratio"] and one_piece["pieces"]["n"] == 1


def test_spectral_three_dims():
    rng = np.random.default_rng(2)
    D = rng.standard_normal((3, 64, 256)).astype(np.float32)
    sp = gc.spectral(D, False, 10 ** 9)
    assert sp["computed"] and sp["pieces"]["n"] == 3 and sp["pieces"]["unit"] == "axis0_slice"
    assert sp["ratio"] < 1.3
    # 誤差より大きなランク 1 の変化: 比は sqrt(m n) / (sqrt(m) + sqrt(n)) (ここでは 128 / 24 ≈ 5.3) に近づく
    D[1] += np.outer(np.ones(64), np.ones(256)).astype(np.float32) * 3
    sp2 = gc.spectral(D, False, 10 ** 9)
    assert sp2["pieces"]["worst_piece"][0] == 1 and 3 < sp2["ratio"] < 5.4


# --------------------------------------------------------------------------- 形と並べ替えと実行の引数

def test_padded_4d_quant(tmp_path, iq_blocks):
    _need_types()
    x = iq_blocks["x"]
    full = {"blk.0.ffn_down.weight": (x, "F32")}
    quant = {"blk.0.ffn_down.weight": (iq_blocks["IQ3_S/blocks"], "IQ3_S")}
    f = _write(tmp_path / "full.gguf", full)
    plain = run_quantstatic(f, _write(tmp_path / "q.gguf", quant))["results"]["rows"][0]
    padded = run_quantstatic(f, _write(tmp_path / "q4d.gguf", quant, pad=True))["results"]["rows"][0]
    assert padded["kind"] == "codebook" and padded["length1_dims_ignored"] == {"quant_shape": [1, 1, *x.shape]}
    assert {k: v for k, v in padded.items() if k != "length1_dims_ignored"} == plain


def _hf_iq_pair(tmp_path):
    rng = np.random.default_rng(5)
    hidden, n_head, n_kv, hd = 256, 4, 2, 32
    hf = {"model.layers.0.self_attn.q_proj.weight": rng.standard_normal((n_head * hd, hidden)),
          "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((n_kv * hd, hidden)),
          "model.layers.0.mlp.down_proj.weight": rng.standard_normal((hidden, 256)),
          "model.layers.0.input_layernorm.weight": 1 + 0.1 * rng.standard_normal(hidden),
          "model.norm.weight": 1 + 0.1 * rng.standard_normal(hidden)}
    hf = {k: bf16_round(np.asarray(v, np.float32) * 0.05) for k, v in hf.items()}
    d = tmp_path / "hf"
    write_safetensors(str(d / "model.safetensors"), hf)
    gqw = ige.llama_permute(hf["model.layers.0.self_attn.q_proj.weight"], n_head, n_head)
    gkw = ige.llama_permute(hf["model.layers.0.self_attn.k_proj.weight"], n_head, n_kv)
    gt = {"blk.0.attn_q.weight": (iq4xs_pack(gqw), "IQ4_XS"), "blk.0.attn_k.weight": (iq4xs_pack(gkw), "IQ4_XS"),
          "blk.0.ffn_down.weight": (iq4xs_pack(hf["model.layers.0.mlp.down_proj.weight"]), "IQ4_XS"),
          "blk.0.attn_norm.weight": (hf["model.layers.0.input_layernorm.weight"], "F32"),
          "output_norm.weight": (hf["model.norm.weight"], "F32")}
    q = _write(tmp_path / "q4d.gguf", gt, pad=True, n_head=n_head, n_head_kv=n_kv, n_blocks=1)
    return str(d), q


def test_safetensors_permute_chosen_for_iq(tmp_path):
    _need_types()
    f, q = _hf_iq_pair(tmp_path)
    res = run_quantstatic(f, q)["results"]
    rows = {r["quant_tensor"]: r for r in res["rows"]}
    for n in ("blk.0.attn_q.weight", "blk.0.attn_k.weight"):
        r = rows[n]
        assert r["kind"] == "codebook" and r["transform"]["op"] == "llama_permute"
        assert r["transform_choice"]["chosen"] == "permuted"
        assert r["stats"]["tensor_rel_error"] < 0.2
    assert rows["blk.0.ffn_down.weight"]["kind"] == "codebook"
    assert res["summary"]["transform_choice"]["n_permuted"] == 2


def test_names_workers_and_full_alt(tmp_path):
    _need_types()
    f, q = _hf_iq_pair(tmp_path)
    one = run_quantstatic(f, q)
    four = run_quantstatic(f, q, workers=4)
    assert determinism.dumps(one) == determinism.dumps(four)      # 書き出すレポートは workers によらず同じ
    sel = run_quantstatic(f, q, names=["model.layers.0.self_attn.q_proj.weight"])["results"]
    assert [r["kind"] for r in sel["rows"]] == ["codebook"] and sel["verdict"] in ("not_judged", "partial")
    alt = run_quantstatic([f, f], q)["results"]
    ra = {r["quant_tensor"]: r for r in alt["rows"]}
    ro = {r["quant_tensor"]: r for r in one["results"]["rows"]}
    for n in ("blk.0.attn_q.weight", "blk.0.ffn_down.weight"):
        assert ra[n]["kind"] == "codebook"
        assert ra[n]["stats"]["tensor_rel_error"] == ro[n]["stats"]["tensor_rel_error"]


def test_max_tensor_elements_skips_iq(tmp_path, iq_blocks):
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks, ("IQ4_XS",))
    res = run_quantstatic(f, q, max_tensor_elements=100)["results"]
    r = [r for r in res["rows"] if r["quant_dtype"] == "IQ4_XS"][0]
    assert r["kind"] == "unsupported" and "skipped_too_large" in r


# --------------------------------------------------------------------------- 古い gguf・IQ の無い入力

def test_old_gguf_without_iq_dequantization(tmp_path, iq_blocks, monkeypatch):
    """入っている gguf に IQ の復元が無い (古い版を模す): 判定しない (従来どおりの理由の未対応)。"""
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks, ("IQ4_XS", "IQ3_S"))
    monkeypatch.delattr(gguf.quants, "IQ4_XS")
    assert not gc.iq_supported("IQ4_XS") and gc.iq_supported("IQ3_S")
    rep = run_quantstatic(f, q)
    rows = {r["quant_dtype"]: r for r in rep["results"]["rows"]}
    assert rows["IQ4_XS"]["kind"] == "unsupported"
    assert rows["IQ4_XS"]["reason"] == "dequantization or step definition not available for IQ4_XS"
    assert "scheme" not in rows["IQ4_XS"]
    assert rows["IQ3_S"]["kind"] == "codebook"


def test_dequantize_error_is_unsupported_with_reason(tmp_path, iq_blocks, monkeypatch):
    _need_types()
    f, q = _fixture_pair(tmp_path, iq_blocks, ("IQ4_XS",))

    def boom(cls, blocks):
        raise NotImplementedError("not here")
    monkeypatch.setattr(gguf.quants.IQ4_XS, "dequantize_blocks", classmethod(boom))
    r = [r for r in run_quantstatic(f, q)["results"]["rows"] if r["quant_dtype"] == "IQ4_XS"][0]
    assert r["kind"] == "unsupported" and "not here" in r["reason"] and r["scheme"]["qtype"] == "IQ4_XS"


def test_nonfinite_scale_is_unsupported_and_fails(tmp_path, iq_blocks):
    _need_types()
    b = iq_blocks["IQ4_XS/blocks"].copy()
    b[0, 0:2] = np.array([np.inf], np.float16).view(np.uint8)
    x = iq_blocks["x"]
    f = _write(tmp_path / "full.gguf", {"blk.0.ffn_down.weight": (x, "F32")})
    q = _write(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (b, "IQ4_XS")})
    res = run_quantstatic(f, q, declaration={DECL: "0.1", "quantstatic": {"max_tensor_rel_error": 5.0,
                                                                            "allow_unsupported": True}})["results"]
    r = res["rows"][0]
    assert r["kind"] == "unsupported" and r["quant_side_nonfinite"]["n_inf"] + r["quant_side_nonfinite"]["n_nan"] > 0
    assert res["verdict"] == "fail"


def test_no_iq_input_has_no_codebook_items(tmp_path):
    rng = np.random.default_rng(4)
    w = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    f = _write(tmp_path / "full.gguf", {"blk.0.ffn_down.weight": (w, "F32")})
    q = _write(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (w, "Q8_0")})
    rep = run_quantstatic(f, q, declaration={DECL: "0.1", "quantstatic": {"max_n_over_half": 0}})
    s = json.dumps(rep)
    assert "codebook" not in s and "GGUF IQ" not in s


# --------------------------------------------------------------------------- 比べなかった IQ のテンソルと宣言

MIX_SPEC = {"max_frac_over_half": 0.01, "spectral_ratio_max": 3.0, "max_tensor_rel_error": 0.2}


def _mix_pair(tmp_path, iq_blocks, iq_case="measured"):
    """Q8_0 の 1 本と IQ4_XS の 1 本。iq_case: measured (比べる)、shape (形が合わない)、quant_only (量子化側にだけある)。"""
    rng = np.random.default_rng(9)
    w = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    x = iq_blocks["x"]
    full = {"blk.0.ffn_up.weight": (w, "F32")}
    quant = {"blk.0.ffn_up.weight": (w, "Q8_0"), "blk.0.ffn_down.weight": (iq_blocks["IQ4_XS/blocks"], "IQ4_XS")}
    if iq_case == "measured":
        full["blk.0.ffn_down.weight"] = (x, "F32")
    elif iq_case == "shape":
        full["blk.0.ffn_down.weight"] = (np.concatenate([x, x]), "F32")
    return _write(tmp_path / f"full_{iq_case}.gguf", full), _write(tmp_path / f"q_{iq_case}.gguf", quant)


def _decl(**extra):
    return {DECL: "0.1", "quantstatic": {**MIX_SPEC, **extra}}


def test_iq_and_k_mixed_never_passes(tmp_path, iq_blocks):
    """K 系 (ここでは Q8_0) の規則が満たされても、IQ の型が被覆の外なので pass 相当にならない。"""
    _need_types()
    res = run_quantstatic(*_mix_pair(tmp_path, iq_blocks), declaration=_decl())["results"]
    assert {r["kind"] for r in res["rows"]} == {"affine", "codebook"}
    assert all(r["ok"] for r in res["declaration_check"]["rules"])
    assert res["verdict"] == "not_judged"
    assert "IQ4_XS" in res["declaration_check"]["coverage"]["uncovered"]


@pytest.mark.parametrize("case,allow", [("shape", "allow_unsupported"), ("quant_only", "allow_unmatched"),
                                        ("old_gguf", "allow_unsupported")])
def test_not_compared_iq_stays_uncovered(tmp_path, iq_blocks, monkeypatch, case, allow):
    """測れなかった IQ のテンソルは、allow_* を true にしても被覆の外 (verdict は not_judged。理由と注記に出る)。
    allow_* を書かなければ、その規則で fail。"""
    _need_types()
    f, q = _mix_pair(tmp_path, iq_blocks, "measured" if case == "old_gguf" else case)
    if case == "old_gguf":
        monkeypatch.delattr(gguf.quants, "IQ4_XS")
    res = run_quantstatic(f, q, declaration=_decl(**{allow: True}))["results"]
    assert "codebook" not in {r["kind"] for r in res["rows"]}
    assert res["verdict"] == "not_judged", res["verdict"]
    dc = res["declaration_check"]
    assert "results.codebook.compared" in dc["coverage"]["uncovered"]["IQ4_XS"]
    assert dc["not_judged_reason"].startswith("1 GGUF IQ tensor(s) (IQ4_XS: 1) were not compared")
    c = res["codebook"]["compared"]
    key = {"shape": "n_shape_mismatch", "quant_only": "n_not_matched", "old_gguf": "n_unsupported"}[case]
    assert c[key] == 1 and c["n_not_compared"] == 1
    assert any("tensor(s) of an IQ type were not compared" in n for n in res["verdict_notes"])
    strict = run_quantstatic(f, q, declaration=_decl())["results"]
    assert strict["verdict"] == "fail"


def test_not_compared_rule_leaves_other_types_alone(tmp_path):
    """IQ でない未対応の型 (TQ2_0) は results.codebook を出さず、従来どおりの扱い。"""
    rng = np.random.default_rng(17)
    x = rng.standard_normal((64, 256)).astype(np.float32) * 0.02
    raw = rng.integers(0, 256, size=(64, 66), dtype=np.uint8)
    f = _write(tmp_path / "full.gguf", {"blk.0.ffn_down.weight": (x, "F32")})
    q = _write(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (raw, "TQ2_0")})
    rep = run_quantstatic(f, q, declaration={DECL: "0.1", "quantstatic": {"max_tensor_rel_error": 0.5,
                                                                         "allow_unsupported": True}})
    assert "codebook" not in rep["results"] and "GGUF IQ" not in json.dumps(rep)


def test_per_type_tensor_rel_error_applies_to_iq(tmp_path, iq_blocks):
    """型ごとの max_tensor_rel_error: IQ の型にきつい値を書けば fail。書かない型 (ここでは IQ4_XS) があっても fail。"""
    _need_types()
    f, q = _mix_pair(tmp_path, iq_blocks)
    tight = run_quantstatic(f, q, declaration=_decl(max_tensor_rel_error={"Q8_0": 0.2, "IQ4_XS": 0.001}))["results"]
    rule = [r for r in tight["declaration_check"]["rules"] if r["rule"] == "max_tensor_rel_error"][0]
    assert tight["verdict"] == "fail" and not rule["ok"]
    loose = run_quantstatic(f, q, declaration=_decl(max_tensor_rel_error={"Q8_0": 0.2, "IQ4_XS": 0.5}))["results"]
    assert loose["verdict"] == "not_judged"
    missing = run_quantstatic(f, q, declaration=_decl(max_tensor_rel_error={"Q8_0": 0.2}))["results"]
    assert missing["verdict"] == "fail"


def test_spectral_off_with_spectral_rule_fails(tmp_path, iq_blocks):
    _need_types()
    f, q = _mix_pair(tmp_path, iq_blocks)
    res = run_quantstatic(f, q, spectral=False, declaration=_decl())["results"]
    rule = [r for r in res["declaration_check"]["rules"] if r["rule"] == "spectral_ratio_max"][0]
    assert res["verdict"] == "fail" and not rule["ok"]


def test_summary_spectral_tells_the_two_ratios_apart(tmp_path, iq_blocks):
    _need_types()
    res = run_quantstatic(*_mix_pair(tmp_path, iq_blocks))["results"]
    sp = res["summary"]["spectral"]
    assert sp["by_metric"]["codebook"]["n"] == 1 and sp["by_metric"]["default"]["n"] == 1
    m = {e["tensor"]: e["metric"] for e in sp["top_ratio"]}
    assert m == {"blk.0.ffn_down.weight": "codebook", "blk.0.ffn_up.weight": "default"}


def test_structured_weights_ratio_above_one_without_change(tmp_path, iq_blocks):
    """強いランク 1 の成分を持つ重みを ggml の量子化器でそのまま量子化したもの (改変なし): ビット数の少ない型ほど比が 1 を
    超える (README と params.codebook.spectral.baseline に書いた性質)。値は記録として幅を持たせて確かめる。"""
    _need_types()
    x = np.asarray(iq_blocks["lowrank/x"], np.float32)
    f = _write(tmp_path / "full.gguf", {f"blk.0.t{i}.weight": (x, "F32") for i in range(4)})
    types = ("IQ1_S", "IQ2_XXS", "IQ3_S", "IQ4_XS")
    q = _write(tmp_path / "q.gguf", {f"blk.0.t{i}.weight": (iq_blocks[f"lowrank/{t}/blocks"], t)
                                     for i, t in enumerate(types)})
    rows = {r["quant_type"]: r for r in run_quantstatic(f, q)["results"]["rows"]}
    ratio = {t: rows[t]["spectral"]["ratio"] for t in types}
    assert ratio["IQ1_S"] > 1.8 and ratio["IQ2_XXS"] > 1.6 and ratio["IQ3_S"] > 1.2
    assert 0.9 < ratio["IQ4_XS"] < 1.15
    assert ratio["IQ1_S"] > ratio["IQ3_S"] > ratio["IQ4_XS"]


def test_workers_deterministic_on_subspace_iteration(tmp_path):
    """短辺が 1024 を超えるテンソル (部分空間反復の経路) でも、workers によらずレポートが同じ。"""
    _need_types()
    rng = np.random.default_rng(31)
    full, quant = {}, {}
    for i in range(2):
        x = bf16_round(rng.standard_normal((1040, 1280)).astype(np.float32) * 0.02)
        full[f"blk.{i}.ffn_down.weight"] = (x, "F32")
        quant[f"blk.{i}.ffn_down.weight"] = (iq4xs_pack(x), "IQ4_XS")
    f, q = _write(tmp_path / "full.gguf", full), _write(tmp_path / "q.gguf", quant)
    one, two = run_quantstatic(f, q), run_quantstatic(f, q, workers=2)
    assert all(r["spectral"]["method"].startswith("subspace_iteration") for r in one["results"]["rows"])
    assert determinism.dumps(one) == determinism.dumps(two)
