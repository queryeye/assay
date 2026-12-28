"""quantstatic の EXL3 (exllamav3 の trellis 符号) の単体テスト。合成の小さな重みだけを使う。

- 符号帳 3 種 (3INST・mcg・mul1)、輪からの状態の取り出し (整数の K と半端な K)、タイルの置換、Hadamard が、検査側の
  部品を使わない参照の実装 (tests/_exl3_synth.py) と一致する。
- 合成の組 (参照の復元値をフル精度側に置いたもの) で、検査の復元値が参照と浮動小数の丸めの範囲で一致し、相対誤差と
  スペクトル比が数値として出る。判定は宣言で行い、宣言が無ければ判定なし。ステップの規則は EXL3 の型を被覆しない。
- 低ランクの差し込みでスペクトル比が上がる。相対誤差の上限を超えれば fail。
- 128 の倍数への詰め物 (入力の行・出力の列) は比べる範囲から外して記録する。
- 量子化された埋め込みの表は復元してフル精度側の表と比べる (上流の復号と照らした固定値)。
- 読まない配置 (配置の合わない量子化された埋め込み、旧形式の符号ベクトル、目印が 2 つ、mul1 以外の半端な K、幅が 16·K でない、128 の
  倍数でない次元、フル精度側の向きのままの格納、フル精度側が量子化済み) は理由つきの未対応として行に残る。
- 名前の対応づけ (``<m>.trellis`` ↔ ``<m>.weight``、補助テンソルは孤立スケールにならない、対応しないモジュールの記録)、
  2 回の実行とワーカー数によるバイト一致、フル精度側が複数のとき。
"""
import json
import math
import os

import numpy as np
import pytest

import _exl3_synth as S
from kbi.core import determinism
from kbi.checks.quantstatic import QUANT_FINITE_RULE, run_quantstatic
from kbi.checks.quantformats import exl3 as E

L = "model.layers.0"
DECL = {"kbi_declaration": "0.1", "provenance": "independent",
        "provenance_source": "https://example.org/declaration.json",
        "quantstatic": {}}


def _decl(**kw):
    d = json.loads(json.dumps(DECL))
    d["quantstatic"].update(kw)
    return d


def _run(f, q, **kw):
    return run_quantstatic(f, q, **kw)["results"]


def _row(res, name):
    return next(r for r in res["rows"] if r["tensor"] == name)


def _failed(res):
    return sorted(r["rule"] for r in res["declaration_check"]["rules"] if not r["ok"])


# --------------------------------------------------------------------------- 部品と参照の一致

@pytest.mark.parametrize("cb", ["3inst", "mcg", "mul1"])
def test_codebook_matches_reference(cb):
    ref = S.codebook_table(cb)
    mine = E.codebook_values(cb).astype(np.float64)
    assert np.array_equal(ref, mine)
    assert np.isfinite(mine).all()


def test_codebook_known_properties():
    m = E.codebook_values("mul1").astype(np.float64)
    assert m.min() == -3.453125 and m.max() == 3.34765625 and len(np.unique(m)) == 913
    assert abs(m.std() - 1.0) < 1e-3
    # 3INST と mcg の値の標準偏差は約 1.2437 (変換器はこの倍率を尺度の側に入れる)
    for cb in ("3inst", "mcg"):
        assert abs(E.codebook_values(cb).astype(np.float64).std() - 1.2437) < 1e-3
    # 手で計算した値: mul1 の状態 0 は x = 0、和 0 → (1024 * k_inv + k_bias)
    k_inv = float(np.array([0x1EEE], np.uint16).view(np.float16)[0])
    k_bias = float(np.array([0xC931], np.uint16).view(np.float16)[0])
    assert float(m[0]) == float(np.float16(1024 * k_inv + k_bias))
    # 3INST の状態 0 は x = 64248484 = 0x03D45AA4 → (x & 0x8fff8fff) ^ 0x3b603b60 = 0x38b431c4
    y = (64248484 & 0x8FFF8FFF) ^ 0x3B603B60
    assert 64248484 == 0x03D45AA4 and y == 0x38B431C4
    lo, hi = np.array([y & 0xFFFF, y >> 16], np.uint16).view(np.float16).astype(np.float64)
    assert float(E.codebook_values("3inst")[0]) == float(np.float16(lo + hi))


@pytest.mark.parametrize("K", [1, 2, 3, 4, 5, 6, 7, 8, 1.5, 2.5, 3.5])
def test_states_match_bitwise_reference(K):
    rng = np.random.default_rng(int(K * 10))
    tr = rng.integers(0, 65536, size=(2, 3, int(round(16 * K)))).astype(np.uint16)
    st = E.decode_states(tr, K)
    for i in range(2):
        for j in range(3):
            assert list(st[i, j]) == S.tile_states(tr[i, j], K)


def test_states_known_ring():
    # K = 1: 輪は 256 ビット。語 0 の上位ビットだけ 1 (32 ビット語 0 = 0x80000000) なら、ビット位置 0 だけが 1。
    # 状態 t の窓は [t + 1 - 16, t + 1) (mod 256) で、上位ビットから読むので、位置 0 は状態 t の (15 - (0 - b0)) 番目
    w = np.zeros((1, 1, 16), np.uint16)
    w[0, 0, 1] = 0x8000                         # 32 ビット語 0 の上位 16 ビット = 語 1
    st = E.decode_states(w, 1)[0, 0]
    for t in range(256):
        b0 = (t + 1) - 16
        expect = 1 << (15 - (0 - b0)) if b0 <= 0 < b0 + 16 else 0
        assert int(st[t]) == expect, t


def test_width_to_k():
    assert [E.k_of_width(16 * k) for k in range(1, 9)] == list(range(1, 9))
    assert [E.k_of_width(w) for w in (24, 40, 56)] == [1.5, 2.5, 3.5]
    assert [E.k_of_width(w) for w in (0, 8, 72, 144, 20, 17)] == [None, None, None, None, None, None]


def test_tile_perm_and_hadamard():
    p = E.tile_perm()
    assert sorted(p) == list(range(256))
    assert [int(v) for v in p[:9]] == [0, 16, 128, 144, 8, 24, 136, 152, 32]
    assert all(int(p[t]) == r * 16 + c for t, (r, c) in enumerate(S.tc_positions()))
    H = E.hadamard()
    assert np.allclose(H, S.hadamard_ref()) and np.allclose(H @ H, np.eye(128))


def test_reconstruct_and_rotate_are_inverse():
    rng = np.random.default_rng(3)
    inner = rng.standard_normal((256, 384)).astype(np.float32)
    suh = rng.uniform(0.5, 2, 256).astype(np.float16)
    svh = rng.uniform(0.5, 2, 384).astype(np.float16)
    W = E.reconstruct(inner, suh, svh)
    ref = S.reconstruct_ref(inner.astype(np.float64), suh, svh)
    assert np.abs(W - ref).max() < 1e-5 * np.abs(ref).max()             # float32 での計算の丸めの範囲
    assert np.allclose(E.rotate(W, suh, svh), inner, atol=1e-4)


# --------------------------------------------------------------------------- 合成の組

MODS = {f"{L}.self_attn.q_proj": (128, 256, 4, "mul1"),
        f"{L}.self_attn.o_proj": (256, 128, 3, "mcg"),
        f"{L}.mlp.up_proj": (128, 384, 2, "3inst"),
        f"{L}.mlp.down_proj": (384, 128, 2.5, "mul1")}


def test_exact_pair_reconstructs_reference(tmp_path):
    f, q, rec = S.write_pair(tmp_path, MODS, noise=0.0)
    res = _run(f, q)
    assert res["verdict"] == "not_judged"
    c = res["counts"]
    assert c["by_kind"] == {"exl3": 4, "unquantized": 1}
    assert c["unmatched_full"] == c["unmatched_quant"] == c["orphan_scale_tensors"] == 0
    assert c["quant_scale_tensors"] == 4 * 2 + 3           # suh・svh と、3INST 以外の目印
    assert res["mapping"]["renamed"]["count"] == 4
    assert res["mapping"]["exl3"]["n_unmatched_modules"] == 0
    for m, (n_in, n_out, K, cb) in MODS.items():
        r = _row(res, m + ".weight")
        assert r["kind"] == "exl3" and r["quant_type"] == f"EXL3_{K:g}bpw_{cb}"
        assert r["scheme"]["codebook"] == cb and r["scheme"]["bits_per_weight"] == K
        assert r["quant_tensor"] == m + ".trellis"
        # 参照の復元値をフル精度側に置いたので、差は float32 の丸めだけ
        assert r["stats"]["tensor_rel_error"] < 1e-6
        assert r["stats"]["not_applicable"] == ["blocks", "dev_steps", "requant"]
        assert "max_dev_steps" not in r["stats"] and "requant" not in r
        assert r["spectral"]["computed"] and r["spectral"]["basis"] == "rotated"
    s = res["summary"]
    assert s["by_quant_dtype"] == {} and s["aggregate"]["n_elements"] == 0      # 偏差の集計に入らない
    assert s["spectral"]["n_computed"] == 4
    assert set(s["blocks"]["by_quant_dtype"]) == {f"EXL3_{K:g}bpw_{cb}" for _, _, K, cb in MODS.values()}
    x = res["exl3"]
    assert x["n_tensors"] == 4 and x["n_measured"] == 4 and x["n_unsupported"] == 0
    assert x["codebook"] == {"3inst": 1, "mcg": 1, "mul1": 2}


def test_noise_pair_reports_numbers(tmp_path):
    f, q, rec = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    for m in MODS:
        r = _row(res, m + ".weight")
        X, W = rec[m]["X"], rec[m]["W_hat"]
        want = np.linalg.norm(W - X) / np.linalg.norm(X)
        assert abs(r["stats"]["tensor_rel_error"] - want) < 1e-5 * want + 1e-7
        assert abs(r["stats"]["rel_error_over_2_pow_minus_k"] - want * 2 ** MODS[m][2]) < 1e-4
        # 元の空間で独立な同じ大きさの雑音: 元の空間の比は雑音の上限の近く。回転後の空間では suh・svh で割るので
        # 行・列ごとの大きさが揃わず、比は少し上がる (低ランクの成分ではない)
        assert 0.8 < r["spectral"]["original_basis"]["ratio"] < 1.3
        assert 0.8 < r["spectral"]["ratio"] < 2.0
    assert "exl3" in rep["params"] and "exl3" in rep["params"]["expected_step"]
    assert sum(n.startswith("EXL3:") for n in rep["notes"]) == 4
    assert any("no pass criterion" in n for n in rep["notes"])
    assert "no pass criterion" in rep["params"]["exl3"]["judgement"]
    # 宣言が無くても、verdict の注記 (まとめに届く) に数値の報告だけであることが出る
    assert any(n.startswith("EXL3: EXL3 is reported as numbers only") for n in res["verdict_notes"])
    assert sum(n.startswith("EXL3") for n in res["verdict_notes"]) == 1         # EXL3 の注記は 1 行にまとめる


def test_lowrank_insertion_raises_spectral_ratio(tmp_path):
    m = f"{L}.self_attn.q_proj"
    mods = {m: (256, 384, 4, "mul1")}
    f, q, rec = S.write_pair(tmp_path, mods, noise=0.02, seed=2)
    base = _row(_run(f, q), m + ".weight")["spectral"]["ratio"]
    X = rec[m]["X"]
    rng = np.random.default_rng(9)
    u, v = rng.standard_normal(X.shape[0]), rng.standard_normal(X.shape[1])
    X2 = X + 0.05 * np.linalg.norm(X) * np.outer(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    S.write_st(os.path.join(f, "model.safetensors"), {m + ".weight": X2.astype(np.float32),
                                                      "model.norm.weight": _norm(f)},
               {m + ".weight": "F32", "model.norm.weight": "F32"})
    r = _row(_run(f, q), m + ".weight")
    assert base < 1.3 and r["spectral"]["ratio"] > 2 * base
    assert r["spectral"]["sigma2_over_sigma1"] < 0.6


def _norm(f):
    from kbi.core import io_safetensors as io
    return io.load_tensor(io.ShardIndex.from_dir(f)["model.norm.weight"])


def test_declared_limits_never_pass_exl3(tmp_path):
    """EXL3 の型は宣言があっても被覆されない (pass にならず not_judged まで)。宣言の上限は当てて、超えれば fail。
    spectral_ratio_max は EXL3 の行では回転後の空間の比に当て、そのことを規則の結果に書く。規則の n_covered_units と
    coverage.items には EXL3 の型を数えない (被覆しないの文と揃える)。"""
    f, q, rec = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    types = {f"EXL3_{K:g}bpw_{cb}" for _, _, K, cb in MODS.values()}
    ok = _decl(max_tensor_rel_error={t: 0.2 for t in types}, spectral_ratio_max=2.0)
    res = _run(f, q, declaration=ok)
    dc = res["declaration_check"]
    assert res["verdict"] == "not_judged", _failed(res)
    assert not _failed(res)
    cov = dc["coverage"]
    assert set(cov["items"]) == types and set(cov["uncovered"]) == types
    assert all(cov["items"][t] == [] for t in types)    # 規則は当たっているが被覆に数えない
    by = {r["rule"]: r for r in dc["rules"]}
    for k in ("max_tensor_rel_error", "spectral_ratio_max"):
        assert by[k]["n_checked"] == 4 and by[k]["n_covered_units"] == 0, k
    assert "does not cover the type" in by["spectral_ratio_max"]["exl3"]["applied_as"]
    assert all("no pass criterion" in cov["uncovered"][t] for t in types)
    assert dc["not_judged_reason"].startswith(f"{len(types)} quantization type(s) (")
    assert "reported as numbers only" in dc["not_judged_reason"]
    sp = next(r for r in dc["rules"] if r["rule"] == "spectral_ratio_max")
    assert sp["exl3"]["n_checked"] == 4 and "rotated basis" in sp["exl3"]["metric"]
    assert sp["exl3"]["max"] == max(r["spectral"]["ratio"] for r in res["rows"] if r["kind"] == "exl3")
    # 1 つの型の上限を下げると fail
    lim = {t: 0.2 for t in types}
    lim["EXL3_4bpw_mul1"] = 0.01
    res = _run(f, q, declaration=_decl(max_tensor_rel_error=lim, spectral_ratio_max=2.0))
    assert res["verdict"] == "fail" and _failed(res) == ["max_tensor_rel_error"]
    # スペクトル比の上限を超えると fail。失敗の項に比の定義の名前
    res = _run(f, q, declaration=_decl(max_tensor_rel_error={t: 0.2 for t in types}, spectral_ratio_max=1.0))
    assert res["verdict"] == "fail" and _failed(res) == ["spectral_ratio_max"]
    sp = next(r for r in res["declaration_check"]["rules"] if r["rule"] == "spectral_ratio_max")
    assert sp["observed"]["failures"] and all("rotated basis" in x["metric"] for x in sp["observed"]["failures"])
    # 宣言に型が無いテンソルは max_tensor_rel_error の失敗に数える
    res = _run(f, q, declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1": 0.2}))
    assert res["verdict"] == "fail"
    # スペクトル比の上限だけでも pass にならない
    res = _run(f, q, declaration=_decl(spectral_ratio_max=2.0))
    assert res["verdict"] == "not_judged", _failed(res)
    # 既定を緩めても (対応しなかった・未対応を許しても) pass にならない
    res = _run(f, q, declaration=_decl(max_tensor_rel_error={t: 0.2 for t in types}, allow_unmatched=True,
                                       allow_unsupported=True))
    assert res["verdict"] == "not_judged"


def test_step_rules_do_not_cover_exl3(tmp_path):
    f, q, _ = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    d = _decl(max_frac_over_half=0.01, max_n_over_half=0, step_ratio_range=[0.5, 2.0],
              max_block_rel_error=0.5)
    res = _run(f, q, declaration=d)
    dc = res["declaration_check"]
    # 偏差・ブロックの規則は EXL3 の行に当たらない (照合 0 件)。宣言した規則が何も照合できないので「評価できない」の
    # fail (黙って通さない)。どの規則も EXL3 の型を被覆しない
    assert res["verdict"] == "fail"
    by = {r["rule"]: r for r in dc["rules"]}
    for k in ("max_frac_over_half (per tensor)", "max_n_over_half", "step_ratio_range", "max_block_rel_error"):
        assert by[k]["n_checked"] == 0 and by[k]["ok"] is False, k
    for k in ("max_frac_over_half (per tensor)", "max_n_over_half", "step_ratio_range", "max_block_rel_error"):
        assert by[k]["not_evaluable"] is True, k
        assert "does not round weights element by element" in by[k]["not_evaluable_reason"], k
        assert by[k]["failures"][0]["detail"] == by[k]["not_evaluable_reason"], k
    assert "a quantization step per element" in by["max_n_over_half"]["not_evaluable_reason"]
    assert "a block scale" in by["step_ratio_range"]["not_evaluable_reason"]
    assert by["max_frac_over_half (per tensor)"]["observed"] is None      # 値が無い
    assert all(dc["coverage"]["items"][t] == [] for t in dc["coverage"]["items"])
    assert set(dc["coverage"]["uncovered"]) == set(dc["coverage"]["items"])
    assert dc["coverage"]["no_guarantee_types"] == []


def test_mixed_with_a_rounding_format_keeps_step_rules(tmp_path):
    """EXL3 と浮動小数の格子 (F16) が同じ入力にあるとき、ステップの規則は F16 の型だけを被覆する。"""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((32, 64)).astype(np.float32)
    f, q, _ = S.write_pair(tmp_path, {f"{L}.mlp.up_proj": (128, 128, 4, "mul1")}, noise=0.05,
                           extra_full={"model.extra.weight": (a, "BF16")},
                           extra_quant={"model.extra.weight": (a.astype(np.float16), "F16")})
    res = _run(f, q, declaration=_decl(max_frac_over_half=0.0, max_tensor_rel_error={"EXL3_4bpw_mul1": 0.2}))
    cov = res["declaration_check"]["coverage"]["items"]
    assert "max_frac_over_half (per tensor)" in cov["F16"]
    assert cov["EXL3_4bpw_mul1"] == []                  # 規則は当たるが被覆に数えない
    assert list(res["declaration_check"]["coverage"]["uncovered"]) == ["EXL3_4bpw_mul1"]
    by = {r["rule"]: r for r in res["declaration_check"]["rules"]}
    assert "not_evaluable_reason" not in by["max_frac_over_half (per tensor)"]
    assert by["max_frac_over_half (per tensor)"]["n_checked"] == 1
    assert res["summary"]["aggregate"]["n_elements"] == 32 * 64


# --------------------------------------------------------------------------- 詰め物

def test_padding_left_out_and_recorded(tmp_path):
    m_in, m_out = f"{L}.mlp.down_proj", f"{L}.mlp.gate_proj"
    mods = {m_in: (200, 128, 4, "mul1"), m_out: (128, 300, 3, "mcg")}
    f, q, rec = S.write_pair(tmp_path, mods, noise=0.03, seed=4)
    res = _run(f, q)
    r = _row(res, m_in + ".weight")
    assert r["scheme"]["padded"] == {"in": [200, 256], "out": [128, 128]}
    pad = r["stats"]["padding"]
    assert set(pad) == {"rule", "input"}                               # 出力側は詰めていない
    pin = pad["input"]
    assert pin["n_elements"] == 56 * 128 and pin["rms"] > 0          # 詰めた入力の行は 0 でない (使われない)
    assert pin["n_nonzero"] == 56 * 128
    Wp = rec[m_in]["W_hat_padded"]
    assert abs(pin["max_abs"] - np.abs(Wp[200:]).max()) < 1e-5 * np.abs(Wp[200:]).max()
    assert not r.get("exl3_output_padding_nonzero")
    want = np.linalg.norm(rec[m_in]["W_hat"] - rec[m_in]["X"]) / np.linalg.norm(rec[m_in]["X"])
    assert abs(r["stats"]["tensor_rel_error"] - want) < 1e-5 * want
    assert r["spectral"]["computed"] and r["spectral"]["shape"] == [256, 128]
    r = _row(res, m_out + ".weight")
    assert r["scheme"]["padded"] == {"in": [128, 128], "out": [300, 384]}
    po = r["stats"]["padding"]["output"]
    assert set(r["stats"]["padding"]) == {"rule", "output"}
    assert po["max_abs"] == 0.0 and po["n_nonzero"] == 0 and po["n_elements"] == 128 * 84   # 詰めた出力の列は svh が 0
    assert r["stats"]["scale_vectors"]["svh"]["n_zero"] == 84
    assert r["spectral"]["computed"]
    assert res["exl3"]["n_padded"] == 2 and res["exl3"]["n_output_padding_nonzero"] == 0
    assert not any(f["kind"] == "exl3_output_padding_nonzero" for f in res["findings"])


# --------------------------------------------------------------------------- 読まない配置

def _base(tmp_path, extra_quant=None, extra_full=None, mods=None, **kw):
    mods = mods or {f"{L}.mlp.up_proj": (128, 128, 4, "mul1")}
    return S.write_pair(tmp_path, mods, noise=0.05, extra_quant=extra_quant, extra_full=extra_full, **kw)


def test_unsupported_layouts_stay_as_rows(tmp_path):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((128, 128)).astype(np.float32)

    def mod(name, K=4, width=None, suh=128, svh=128, tiles=(8, 8), extra=(), markers=("mul1",), dt="I16"):
        t = {f"{name}.trellis": (rng.integers(0, 65536, size=tiles + (width or int(16 * K),)).astype(np.uint16)
                                 .view(np.int16), dt)}
        if suh:
            t[f"{name}.suh"] = (np.ones(suh, np.float16), "F16")
        if svh:
            t[f"{name}.svh"] = (np.ones(svh, np.float16), "F16")
        for mk in markers:
            t[f"{name}.{mk}"] = (np.array(0, np.uint32).reshape(()), "I32")
        for leaf, (a, d) in extra:
            t[f"{name}.{leaf}"] = (a, d)
        return t
    cases = {
        "model.emb": mod("model.emb", extra=[("signs", (np.ones((2, 256), np.float16), "F16"))], suh=0, svh=0,
                         markers=()),
        # 実物の量子化された埋め込みは trellis が 2 次元 ([語数, 語ごとの語数]) で、線形層の形とは比べられない
        "model.emb2": {"model.emb2.trellis": (np.zeros((128, 72), np.int16), "I16"),
                       "model.emb2.signs": (np.ones((2, 256), np.float16), "F16")},
        "model.legacy": mod("model.legacy", extra=[("su", (np.zeros(8, np.int16), "I16")),
                                                   ("sv", (np.zeros(8, np.int16), "I16"))], suh=0, svh=0),
        "model.two": mod("model.two", markers=("mcg", "mul1")),
        "model.halfmcg": mod("model.halfmcg", K=2.5, markers=("mcg",)),
        "model.width": mod("model.width", width=20),
        "model.not128": mod("model.not128", tiles=(8, 9), svh=144),
        "model.svhshape": mod("model.svhshape", svh=64),
        "model.dtype": mod("model.dtype", dt="I32"),
    }
    xq = {k: v for t in cases.values() for k, v in t.items()}
    xf = {f"{n}.weight": (w if n != "model.not128" else rng.standard_normal((144, 128)).astype(np.float32), "BF16")
          for n in cases}
    f, q, _ = _base(tmp_path, extra_quant=xq, extra_full=xf)
    res = _run(f, q)
    codes = {n: _row(res, n + ".weight")["scheme"]["unsupported_code"] for n in cases}
    assert codes == {"model.emb": "embedding_layout", "model.emb2": "embedding_layout", "model.legacy": "legacy_sign_vectors",
                     "model.two": "two_codebook_markers", "model.halfmcg": "half_bits_codebook",
                     "model.width": "bits_per_weight", "model.not128": "not_multiple_of_128",
                     "model.svhshape": "scale_vectors", "model.dtype": "trellis_layout"}
    for n in cases:
        r = _row(res, n + ".weight")
        assert r["kind"] == "unsupported" and r["reason"] and "stats" not in r
    assert res["counts"]["unsupported"] == len(cases)
    assert res["counts"]["orphan_scale_tensors"] == 0           # 補助テンソルは未対応のモジュールのものでも孤立にしない
    x = res["exl3"]
    assert x["n_unsupported"] == len(cases) and sum(x["unsupported_by_code"].values()) == len(cases)
    assert _run(f, q, declaration=_decl(spectral_ratio_max=2.0))["verdict"] == "fail"   # allow_unsupported=false


def test_orientation_and_quantized_full_side_are_unsupported(tmp_path):
    rng = np.random.default_rng(1)
    t = {"model.embed.trellis": (rng.integers(0, 65536, size=(16, 8, 64)).astype(np.uint16).view(np.int16), "I16"),
         "model.embed.suh": (np.ones(256, np.float16), "F16"), "model.embed.svh": (np.ones(128, np.float16), "F16"),
         "model.embed.mul1": (np.array(0, np.uint32).reshape(()), "I32")}
    xf = {"model.embed.weight": (rng.standard_normal((256, 128)).astype(np.float32), "BF16"),
          f"{L}.mlp.up_proj.weight": (rng.integers(0, 120, size=(128, 128)).astype(np.uint8), "F8_E4M3"),
          f"{L}.mlp.up_proj.weight_scale_inv": (np.ones((1, 1), np.float32), "F32")}
    f, q, _ = _base(tmp_path, extra_quant=t, extra_full=xf)
    res = _run(f, q)
    r = _row(res, "model.embed.weight")
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "orientation"
    r = _row(res, f"{L}.mlp.up_proj.weight")
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "full_side_quantized"


def test_shape_mismatch(tmp_path):
    rng = np.random.default_rng(2)
    # 格納は (in, out) = (128, 128)。(200, 64) は転置と 128 の倍数への詰め物でも合わない
    xf = {f"{L}.mlp.up_proj.weight": (rng.standard_normal((200, 64)).astype(np.float32), "BF16")}
    f, q, _ = _base(tmp_path)
    S.write_st(os.path.join(f, "model.safetensors"),
               {f"{L}.mlp.up_proj.weight": xf[f"{L}.mlp.up_proj.weight"][0], "model.norm.weight": _norm(f)},
               {f"{L}.mlp.up_proj.weight": "BF16", "model.norm.weight": "F32"})
    res = _run(f, q)
    assert _row(res, f"{L}.mlp.up_proj.weight")["kind"] == "shape_mismatch"
    # 形の不一致は allow_unsupported で許しても被覆の外 (allow_unmatched では許されない)。F16 のテンソルを被覆する規則
    tr = {f"{L}.mlp.up_proj.{k}": v for k, v in (
        ("trellis", (rng.integers(0, 65536, size=(8, 8, 64)).astype(np.uint16).view(np.int16), "I16")),
        ("suh", (np.ones(128, np.float16), "F16")), ("svh", (np.ones(128, np.float16), "F16")),
        ("mul1", (np.array(E.MUL1_MULT, np.uint32).reshape(()), "I32")))}
    f, q = _with_f16(tmp_path / "f16", tr, xf)
    res = _run(f, q, declaration=_decl(allow_unsupported=True, max_frac_over_half=0.0))
    assert _row(res, f"{L}.mlp.up_proj.weight")["kind"] == "shape_mismatch"
    assert res["verdict"] == "not_judged", _failed(res)
    assert "(1 shape mismatch; results.exl3.compared), and allow_unsupported = true" in \
        res["declaration_check"]["coverage"]["uncovered"]["EXL3_4bpw_mul1"]
    assert _run(f, q, declaration=_decl(allow_unmatched=True, max_frac_over_half=0.0))["verdict"] == "fail"


# --------------------------------------------------------------------------- 名前・補助・記録

def test_unmatched_module_and_config_bits(tmp_path):
    rng = np.random.default_rng(3)
    t = {"lm_head.trellis": (rng.integers(0, 65536, size=(8, 8, 64)).astype(np.uint16).view(np.int16), "I16"),
         "lm_head.suh": (np.ones(128, np.float16), "F16"), "lm_head.svh": (np.ones(128, np.float16), "F16"),
         "lm_head.mul1": (np.array(0x83DCD12D, np.uint32).reshape(()), "I32")}
    cfg = {"quant_method": "exl3", "tensor_storage": {
        f"{L}.mlp.up_proj": {"quant_format": "exl3", "bits_per_weight": 4},
        f"{L}.mlp.gate_proj": {"quant_format": "exl3", "bits_per_weight": 6}}}
    mods = {f"{L}.mlp.up_proj": (128, 128, 4, "mul1"), f"{L}.mlp.gate_proj": (128, 128, 5, "mul1")}
    f, q, _ = _base(tmp_path, extra_quant=t, mods=mods, quant_config=cfg)
    res = _run(f, q)
    assert res["counts"]["unmatched_quant"] == 1 and res["mapping"]["unmatched_quant"]["examples"] == ["lm_head.trellis"]
    assert res["mapping"]["exl3"]["unmatched_examples"] == ["lm_head.trellis"]
    assert res["counts"]["orphan_scale_tensors"] == 0
    up, gate = _row(res, f"{L}.mlp.up_proj.weight"), _row(res, f"{L}.mlp.gate_proj.weight")
    assert up["scheme"]["config_bits_per_weight_matches"] is True
    assert up["scheme"]["codebook_marker_value_is_fixed_multiplier"] is True
    assert gate["scheme"]["config_bits_per_weight_matches"] is False
    assert res["exl3"]["n_config_bits_per_weight_differs"] == 1
    assert _run(f, q, declaration=_decl(spectral_ratio_max=2.0))["verdict"] == "fail"   # allow_unmatched=false


def test_other_formats_ignore_exl3_names(tmp_path):
    """EXL3 のモジュールの無い入力に suh・svh・mul1 のような名前があっても、補助テンソルとして外さない (同じ <m> の
    <m>.trellis が無い)。量子化側にだけある名前は対応しなかった名前 (スケールに数えない)。"""
    a = np.ones(16, np.float32)
    w = np.random.default_rng(0).standard_normal((32, 64)).astype(np.float32)
    f, q = str(tmp_path / "f"), str(tmp_path / "q")
    os.makedirs(f)
    os.makedirs(q)
    S.write_st(os.path.join(f, "model.safetensors"), {"m.weight": w, "x.suh": a}, {"m.weight": "BF16", "x.suh": "F32"})
    S.write_st(os.path.join(q, "model.safetensors"),
               {"m.weight": w.astype(np.float16), "x.suh": a, "y.svh": a, "y.mul1": a},
               {"m.weight": "F16", "x.suh": "F32", "y.svh": "F32", "y.mul1": "F32"})
    res = _run(f, q)
    assert not any(r["quant_tensor"].endswith(".trellis") for r in res["rows"])     # 前提: EXL3 のモジュールが無い
    assert _row(res, "x.suh")["kind"] == "unquantized"
    c = res["counts"]
    assert c["unmatched_quant"] == 2 and c["quant_scale_tensors"] == 0 and c["orphan_scale_tensors"] == 0
    assert res["mapping"]["unmatched_quant"]["examples"] == ["y.mul1", "y.svh"]
    assert "exl3" not in res and "exl3" not in res["mapping"]


def test_report_bytes_identical(tmp_path):
    f, q, _ = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    a = determinism.dumps(run_quantstatic(f, q))
    b = determinism.dumps(run_quantstatic(f, q, workers=3))
    assert a == b


def test_spectral_disabled_and_partial_run(tmp_path):
    f, q, _ = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    res = _run(f, q, spectral=False, names=[f"{L}.self_attn.q_proj.weight"])
    r = _row(res, f"{L}.self_attn.q_proj.weight")
    assert r["spectral"] == {"computed": False, "reason": "disabled"}
    assert res["counts"]["selected"] == 1


def test_large_matrix_spectral_in_row_chunks(tmp_path):
    f, q, _ = S.write_pair(tmp_path, {f"{L}.mlp.up_proj": (256, 384, 4, "mul1")}, noise=0.05, seed=6)
    r = _row(_run(f, q, spectral_max_elems=128 * 384), f"{L}.mlp.up_proj.weight")
    sp = r["spectral"]
    assert sp["computed"] and sp["pieces"]["n"] == 2 and sp["method"].endswith("+pieces")
    assert sp["shape"] == [128, 384]


def test_several_full_sources(tmp_path):
    """フル精度側が複数のとき、EXL3 の行は「再現」にならない (要素ごとの丸めでない)。判定ありの最初の元を採る。"""
    f, q, rec = S.write_pair(tmp_path, {f"{L}.mlp.up_proj": (128, 128, 4, "mul1")}, noise=0.05, seed=7)
    f2 = os.path.join(str(tmp_path), "full2")
    os.makedirs(f2)
    S.write_st(os.path.join(f2, "model.safetensors"),
               {f"{L}.mlp.up_proj.weight": rec[f"{L}.mlp.up_proj"]["X"].astype(np.float32), "model.norm.weight": _norm(f)},
               {f"{L}.mlp.up_proj.weight": "F32", "model.norm.weight": "F32"})
    res = _run(f, q, full_alt=[f2])
    r = _row(res, f"{L}.mlp.up_proj.weight")
    assert r["kind"] == "exl3" and r["full_source"]["agreement"] == "none"
    assert r["full_source"]["input"] == "full"


# --------------------------------------------------------------------------- 固定値・同名・詰め物・比べた割合・頑健さ

# 符号帳 65,536 値を little-endian の F16 にしたバイト列の sha256。同じ式から書いた参照 (_exl3_synth) との比較では
# 両方に入る読み違いを捕まえられないので、固定値でも守る。exllamav3 (タグ v1.6.4、コミット da68d57 のソース) の
# tests/testlib/trellis.py の decode が出す値と同じことを開発の中で確かめた
CODEBOOK_SHA256 = {
    "3inst": "ad88de2dcff5bb05fff2faec37cceceb43aa1c2e8203f9d81a6fbd6dd3393eea",
    "mcg": "95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9",
    "mul1": "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8",
}


@pytest.mark.parametrize("cb", ["3inst", "mcg", "mul1"])
def test_codebook_fixed_sha256(cb):
    import hashlib
    v = E.codebook_values(cb)
    assert v.dtype == np.float16 and v.shape == (65536,)
    assert hashlib.sha256(v.astype("<f2").tobytes()).hexdigest() == CODEBOOK_SHA256[cb]


def _module_files(tmp, m, t, X, extra_quant=None, full_dtype="F32"):
    """1 本のモジュールの組を書く。t: 葉 → 配列 (S.make_module の形)、X: フル精度側 (out, in)。"""
    f, q = os.path.join(str(tmp), "full"), os.path.join(str(tmp), "quant")
    os.makedirs(f, exist_ok=True)
    os.makedirs(q, exist_ok=True)
    S.write_st(os.path.join(f, "model.safetensors"), {m + ".weight": np.asarray(X, np.float32)},
               {m + ".weight": full_dtype})
    qt = {f"{m}.{leaf}": a for leaf, a in t.items()}
    qd = {f"{m}.{leaf}": {"trellis": "I16", "suh": "F16", "svh": "F16"}.get(leaf, "I32") for leaf in t}
    for name, (a, dt) in (extra_quant or {}).items():
        qt[name], qd[name] = a, dt
    S.write_st(os.path.join(q, "model.safetensors"), qt, qd)
    return f, q


def _w_hat(t, K, cb, n_in, n_out):
    """参照の復元 (out, in)。"""
    inner = S.decode_ref(t["trellis"].view(np.uint16), K, cb)
    return S.reconstruct_ref(inner, t["suh"], t["svh"])[:n_in, :n_out].T.copy()


def test_same_trellis_name_on_both_sides_compares_by_name(tmp_path):
    """フル精度側に同じ名前の <m>.trellis がある (<m>.weight が無い) ときは、同名どうしの比較のまま (EXL3 として読まない)。
    (a) EXL3 でない入力に偶然 .trellis の名前があるとき、(b) 同じ EXL3 のフォルダを両側に渡したとき。"""
    rng = np.random.default_rng(0)
    a = rng.standard_normal((32, 64)).astype(np.float32)
    t = rng.standard_normal((4, 4)).astype(np.float32)
    fa, qa = str(tmp_path / "a" / "full"), str(tmp_path / "a" / "quant")
    os.makedirs(fa)
    os.makedirs(qa)
    S.write_st(os.path.join(fa, "model.safetensors"), {"m.weight": a, "x.trellis": t, "x.suh": t},
               {"m.weight": "BF16", "x.trellis": "F32", "x.suh": "F32"})
    S.write_st(os.path.join(qa, "model.safetensors"), {"m.weight": a.astype(np.float16), "x.trellis": t, "x.suh": t},
               {"m.weight": "F16", "x.trellis": "F32", "x.suh": "F32"})
    rep = run_quantstatic(fa, qa)
    res = rep["results"]
    assert _row(res, "x.trellis")["kind"] == "unquantized" and _row(res, "x.trellis")["identical"] is True
    assert _row(res, "x.suh")["kind"] == "unquantized"
    assert "exl3" not in res and "exl3" not in res["mapping"] and "exl3" not in rep["params"]
    assert not any(n.startswith("EXL3") for n in rep["notes"] + res["verdict_notes"])
    f, q, _ = S.write_pair(tmp_path / "b", {f"{L}.mlp.up_proj": (128, 128, 4, "mul1")}, noise=0.05)
    rep = run_quantstatic(q, q)
    res = rep["results"]
    assert res["counts"]["by_kind"] == {"unquantized": 5}
    assert all(r["identical"] is True for r in res["rows"])
    assert res["counts"]["unmatched_full"] == res["counts"]["unmatched_quant"] == res["counts"]["quant_scale_tensors"] == 0
    assert "exl3" not in res and "exl3" not in res["mapping"] and "exl3" not in rep["params"]


def test_zero_tile_dimension_is_unsupported(tmp_path):
    m = f"{L}.mlp.up_proj"
    t = {"trellis": np.zeros((0, 8, 64), np.int16), "suh": np.zeros(0, np.float16),
         "svh": np.ones(128, np.float16), "mul1": np.array(E.MUL1_MULT, np.uint32).reshape(())}
    f, q = _module_files(tmp_path, m, t, np.zeros((128, 0), np.float32))
    r = _row(_run(f, q), m + ".weight")
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "trellis_layout"
    assert "no tiles" in r["reason"]


def test_output_padding_nonzero_is_reported(tmp_path):
    """出力側の詰め物 (詰めた列) が 0 でない行は所見になり、被覆の外の理由と注記に出る。入力側と出力側は分けて記録。"""
    m = f"{L}.mlp.gate_proj"
    rng = np.random.default_rng(11)
    t, W, _ = S.make_module(rng, 200, 300, 3, "mcg")
    X = W + 0.03 * float(np.sqrt((W ** 2).mean())) * rng.standard_normal(W.shape)
    f, q = _module_files(tmp_path / "zero", m, t, X)
    res = _run(f, q)
    r = _row(res, m + ".weight")
    pad = r["stats"]["padding"]
    assert pad["input"]["n_elements"] == 56 * 300 and pad["input"]["n_nonzero"] > 0
    assert pad["output"]["n_elements"] == 256 * 84 and pad["output"]["n_nonzero"] == 0      # 隅は出力側
    assert not r.get("exl3_output_padding_nonzero") and res["exl3"]["n_output_padding_nonzero"] == 0
    t2 = dict(t)
    t2["svh"] = t["svh"].copy()
    t2["svh"][300:] = 1.0                       # 詰めた列の svh だけを 0 でなくする (詰めていない部分の値は同じ)
    f, q = _module_files(tmp_path / "nz", m, t2, X)
    types = ["EXL3_3bpw_mcg"]
    res = _run(f, q, declaration=_decl(max_tensor_rel_error={types[0]: 0.5}))
    r = _row(res, m + ".weight")
    po = r["stats"]["padding"]["output"]
    assert r["exl3_output_padding_nonzero"] is True and po["n_nonzero"] > 0 and po["max_abs"] > 0
    assert abs(r["stats"]["tensor_rel_error"] - _row(_run(*_module_files(tmp_path / "zero", m, t, X)),
                                                       m + ".weight")["stats"]["tensor_rel_error"]) < 1e-12
    fd = [x for x in res["findings"] if x["kind"] == "exl3_output_padding_nonzero"]
    assert len(fd) == 1 and fd[0]["level"] == "warning" and fd[0]["detail"]["n_tensors"] == 1
    assert fd[0]["detail"]["examples"] == [m + ".weight"] and fd[0]["detail"]["n_nonzero"] == po["n_nonzero"]
    assert res["exl3"]["n_output_padding_nonzero"] == 1
    assert res["verdict"] == "not_judged"
    assert "padded output columns" in res["declaration_check"]["coverage"]["uncovered"][types[0]]
    assert any("padded output columns" in n for n in res["verdict_notes"])


def test_compared_fraction_of_exl3_modules(tmp_path):
    """対応しなかった・未対応の EXL3 のモジュールがあるとき、比べた割合 (本数と格納の要素数) をまとめと注記に出す。"""
    rng = np.random.default_rng(3)
    t = {"lm_head.trellis": (rng.integers(0, 65536, size=(8, 16, 64)).astype(np.uint16).view(np.int16), "I16"),
         "lm_head.suh": (np.ones(128, np.float16), "F16"), "lm_head.svh": (np.ones(256, np.float16), "F16"),
         "lm_head.mul1": (np.array(E.MUL1_MULT, np.uint32).reshape(()), "I32"),
         "model.legacy.trellis": (rng.integers(0, 65536, size=(8, 8, 64)).astype(np.uint16).view(np.int16), "I16"),
         "model.legacy.su": (np.zeros(8, np.int16), "I16"), "model.legacy.sv": (np.zeros(8, np.int16), "I16"),
         "model.legacy.mul1": (np.array(E.MUL1_MULT, np.uint32).reshape(()), "I32")}
    xf = {"model.legacy.weight": (rng.standard_normal((128, 128)).astype(np.float32), "BF16")}
    f, q, _ = _base(tmp_path, extra_quant=t, extra_full=xf)
    res = _run(f, q, declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1": 0.2}, allow_unmatched=True,
                                       allow_unsupported=True))
    c = res["exl3"]["compared"]
    assert (c["n_modules"], c["n_compared"], c["n_unsupported"], c["n_shape_mismatch"], c["n_not_in_rows"]) == \
        (3, 1, 1, 0, 1)
    assert c["stored_elements"] == 128 * 128 + 128 * 256 + 128 * 128
    assert c["stored_elements_compared"] == 128 * 128 and c["fraction_of_stored_elements"] == 0.25
    assert res["verdict"] == "not_judged"
    note = next(n for n in res["verdict_notes"] if "EXL3 module(s) were compared" in n)
    assert note.startswith("EXL3: EXL3 is reported as numbers only") and "16384 of 65536 (25%)" in note
    assert ". 1 of 3 EXL3 module(s) were compared" in note
    assert "1 unsupported, 0 shape mismatch, 1 not matched, 0 not selected" in note
    assert (c["n_not_matched"], c["n_not_selected"]) == (1, 0)
    assert c["not_compared_by_type"] == {"EXL3_4bpw_mul1": {"not_matched": 1, "unsupported": 1}}
    # 全部比べたときは割合の注記を出さない
    f, q, _ = S.write_pair(tmp_path / "all", MODS, noise=0.05, seed=1)
    res = _run(f, q)
    c = res["exl3"]["compared"]
    assert c["n_compared"] == c["n_modules"] == 4 and c["fraction_of_stored_elements"] == 1.0
    assert not any("module(s) were compared" in n for n in res["verdict_notes"])
    # どのモジュールも対応しないときも results.exl3 を出す (行は 0 本)
    f, q, _ = _base(tmp_path / "none", extra_quant={k: v for k, v in t.items() if k.startswith("lm_head")})
    os.remove(os.path.join(f, "model.safetensors"))
    S.write_st(os.path.join(f, "model.safetensors"), {"model.norm.weight": np.zeros(64, np.float32)},
               {"model.norm.weight": "F32"})
    res = _run(f, q)
    c = res["exl3"]["compared"]
    assert res["exl3"]["n_tensors"] == 0 and c["n_modules"] == 2 and c["n_compared"] == 0 and c["n_not_in_rows"] == 2
    assert c["n_not_matched"] == 2 and c["n_not_selected"] == 0
    # names= で選ばなかったモジュールは対応しなかったものに数えない
    f, q, _ = S.write_pair(tmp_path / "sel", MODS, noise=0.05, seed=1)
    c = _run(f, q, names=[f"{L}.self_attn.q_proj.weight"])["exl3"]["compared"]
    assert (c["n_compared"], c["n_not_matched"], c["n_not_selected"], c["n_not_in_rows"]) == (1, 0, 3, 3)
    assert "not_compared_by_type" not in c


def test_codebook_marker_value_differs_is_counted(tmp_path):
    m = f"{L}.mlp.up_proj"
    rng = np.random.default_rng(4)
    t, W, _ = S.make_module(rng, 128, 128, 4, "mul1")
    t["mul1"] = np.array(0, np.uint32).reshape(())
    f, q = _module_files(tmp_path, m, t, W)
    res = _run(f, q)
    assert _row(res, m + ".weight")["scheme"]["codebook_marker_value_is_fixed_multiplier"] is False
    assert res["exl3"]["n_codebook_marker_value_differs"] == 1
    assert any("not the fixed multiplier" in n for n in res["verdict_notes"])
    f, q, _ = S.write_pair(tmp_path / "ok", MODS, noise=0.05, seed=1)
    res = _run(f, q)
    assert res["exl3"]["n_codebook_marker_value_differs"] == 0
    assert not any("not the fixed multiplier" in n for n in res["verdict_notes"])


# --------------------------------------------------------------------------- 判定の分かれ目を守るテスト

def test_nonfinite_reconstruction_is_unsupported(tmp_path):
    m = f"{L}.mlp.up_proj"
    rng = np.random.default_rng(5)
    t, W, _ = S.make_module(rng, 128, 128, 4, "mul1")
    t["suh"] = t["suh"].copy()
    t["suh"][3] = np.inf
    f, q = _module_files(tmp_path, m, t, W)
    r = _row(_run(f, q), m + ".weight")
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "nonfinite" and "stats" not in r
    # 未対応を許しても、量子化側の有限でない値の規則 (宣言で止められない) で fail
    res = _run(f, q, declaration=_decl(allow_unsupported=True, allow_unmatched=True))
    assert res["verdict"] == "fail"
    bad = [x for x in res["declaration_check"]["rules"] if not x["ok"]]
    assert [x["rule"] for x in bad] == [QUANT_FINITE_RULE] and bad[0]["source"] == "default"


def test_rotated_basis_differs_from_original_basis(tmp_path):
    """独立な雑音を元の基底で足し、svh の 1 つをごく小さくする: 回転後の空間ではその列が大きく拡大されて低ランクの
    成分になり比が上がる。元の基底の比は雑音の上限の近くのまま (2 つの基底を取り違えると落ちる)。"""
    m = f"{L}.mlp.up_proj"
    rng = np.random.default_rng(6)
    t, _, _ = S.make_module(rng, 256, 256, 4, "mul1")
    t["svh"] = t["svh"].copy()
    t["svh"][0] = np.float16(1e-3)
    W = _w_hat(t, 4, "mul1", 256, 256)
    X = W + 0.05 * float(np.sqrt((W ** 2).mean())) * rng.standard_normal(W.shape)
    f, q = _module_files(tmp_path, m, t, X)
    sp = _row(_run(f, q), m + ".weight")["spectral"]
    assert sp["computed"] and sp["basis"] == "rotated"
    assert sp["original_basis"]["ratio"] < 1.3
    assert sp["ratio"] > 3.0


@pytest.mark.parametrize("leaf", ["svh", "suh"])
def test_zero_scale_vector_with_error_has_no_rotated_basis(tmp_path, leaf):
    m = f"{L}.mlp.up_proj"
    rng = np.random.default_rng(7)
    t, _, _ = S.make_module(rng, 128, 128, 4, "mul1")
    X = _w_hat(t, 4, "mul1", 128, 128)
    t[leaf] = t[leaf].copy()
    t[leaf][5] = 0                              # その行・列の Ŵ は 0、フル精度側は 0 でない → 誤差が 0 でない
    f, q = _module_files(tmp_path, m, t, X)
    r = _row(_run(f, q), m + ".weight")
    assert r["kind"] == "exl3" and r["stats"]["tensor_rel_error"] > 0
    assert r["spectral"]["computed"] is False
    assert r["spectral"]["reason"].startswith(f"rotated basis not available: {leaf} is zero")


@pytest.mark.parametrize("n_in", [100, 128])
def test_padding_only_to_the_next_multiple_of_128(tmp_path, n_in):
    """格納の次元が元の次元を 128 の倍数に切り上げた値より大きいものは、詰め物と認めない (形が合わない)。"""
    m = f"{L}.mlp.up_proj"
    rng = np.random.default_rng(8)
    t, _, _ = S.make_module(rng, 256, 128, 4, "mul1")             # 格納 (in, out) = (256, 128)
    f, q = _module_files(tmp_path, m, t, rng.standard_normal((128, n_in)))
    assert _row(_run(f, q), m + ".weight")["kind"] == "shape_mismatch"


def test_marker_and_scale_vector_layouts(tmp_path):
    rng = np.random.default_rng(9)
    w = rng.standard_normal((128, 128)).astype(np.float32)
    tr = rng.integers(0, 65536, size=(8, 8, 64)).astype(np.uint16).view(np.int16)
    one = np.ones(128, np.float16)
    cases = {"model.f16marker": {"mul1": (np.array(1.0, np.float16).reshape(()), "F16")},
             "model.threemarker": {"mcg": (np.zeros(3, np.uint32), "I32")},
             "model.nosuh": {"suh": None},
             "model.nosvh": {"svh": None}}
    xq, xf = {}, {}
    for n, ch in cases.items():
        leaves = {"trellis": (tr, "I16"), "suh": (one, "F16"), "svh": (one, "F16"),
                  "mul1": (np.array(E.MUL1_MULT, np.uint32).reshape(()), "I32")}
        if "mcg" in ch:
            leaves.pop("mul1")
        leaves.update(ch)
        for leaf, v in leaves.items():
            if v is not None:
                xq[f"{n}.{leaf}"] = v
        xf[f"{n}.weight"] = (w, "BF16")
    f, q, _ = _base(tmp_path, extra_quant=xq, extra_full=xf)
    res = _run(f, q)
    got = {n: (_row(res, n + ".weight")["scheme"]["unsupported_code"], _row(res, n + ".weight")["reason"])
           for n in cases}
    assert got["model.f16marker"][0] == "codebook_marker" and "F16" in got["model.f16marker"][1]
    assert got["model.threemarker"][0] == "codebook_marker" and "[3]" in got["model.threemarker"][1]
    assert got["model.nosuh"] == ("scale_vectors", "model.nosuh.suh not found")
    assert got["model.nosvh"] == ("scale_vectors", "model.nosvh.svh not found")


def test_spectral_pieces_take_the_largest_chunk(tmp_path):
    """行のかたまりごとに計算するとき、比は全部のかたまりの最大 (低ランクの差し込みを 2 つ目のかたまりにだけ入れる)。"""
    m = f"{L}.mlp.up_proj"
    f, q, rec = S.write_pair(tmp_path, {m: (256, 384, 4, "mul1")}, noise=0.02, seed=12)
    X = rec[m]["X"].copy()
    rng = np.random.default_rng(13)
    u, v = rng.standard_normal(X.shape[0]), rng.standard_normal(128)
    X[:, 128:256] += 0.1 * np.linalg.norm(X) * np.outer(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))
    S.write_st(os.path.join(f, "model.safetensors"), {m + ".weight": X.astype(np.float32), "model.norm.weight": _norm(f)},
               {m + ".weight": "F32", "model.norm.weight": "F32"})
    whole = _row(_run(f, q), m + ".weight")["spectral"]
    sp = _row(_run(f, q, spectral_max_elems=128 * 384), m + ".weight")["spectral"]
    assert sp["pieces"]["n"] == 2 and sp["shape"] == [128, 384]
    assert sp["ratio"] > 3.0 and whole["ratio"] > 3.0
    assert sp["original_basis"]["ratio"] > 3.0


# --------------------------------------------------------------------------- 比べなかったモジュール・注記の位置・数値の範囲

def _with_f16(tmp, xq, xf_extra):
    """量子化側に EXL3 のモジュール (xq) と F16 のテンソル 1 本、フル精度側にその元 (BF16) と xf_extra を書く。"""
    rng = np.random.default_rng(5)
    a = rng.standard_normal((32, 64)).astype(np.float32)
    f, q = os.path.join(str(tmp), "full"), os.path.join(str(tmp), "quant")
    os.makedirs(f)
    os.makedirs(q)
    S.write_st(os.path.join(f, "model.safetensors"), {"model.extra.weight": a, **{k: v[0] for k, v in xf_extra.items()}},
               {"model.extra.weight": "BF16", **{k: v[1] for k, v in xf_extra.items()}})
    x = _norm_like(f, "model.extra.weight")
    S.write_st(os.path.join(q, "model.safetensors"), {"model.extra.weight": x.astype(np.float16),
                                                      **{k: v[0] for k, v in xq.items()}},
               {"model.extra.weight": "F16", **{k: v[1] for k, v in xq.items()}})
    return f, q


def _norm_like(f, name):
    from kbi.core import io_safetensors as io
    return io.load_tensor(io.ShardIndex.from_dir(f)[name])


def test_not_compared_exl3_modules_never_pass(tmp_path):
    """EXL3 のモジュールを 1 本も比べられなかった入力 (旧形式で全部未対応 / エキスパートの束で全部対応しない) は、allow_* を
    true にしてほかの型 (F16) を被覆しても pass にならない (not_judged)。allow_* が false なら従来どおり fail。"""
    rng = np.random.default_rng(6)
    xq, xf = {}, {}
    for i in range(3):
        m = f"model.layers.{i}.q"
        xq.update({f"{m}.trellis": (rng.integers(0, 65536, size=(8, 8, 64)).astype(np.uint16).view(np.int16), "I16"),
                   f"{m}.su": (np.zeros(8, np.int16), "I16"), f"{m}.sv": (np.zeros(8, np.int16), "I16")})
        xf[f"{m}.weight"] = (rng.standard_normal((128, 128)).astype(np.float32), "BF16")
    f, q = _with_f16(tmp_path / "legacy", xq, xf)
    res = _run(f, q, declaration=_decl(allow_unsupported=True, max_frac_over_half=0.0, max_n_over_one=10 ** 12))
    dc = res["declaration_check"]
    assert res["exl3"]["compared"]["n_compared"] == 0 and res["counts"]["unsupported"] == 3
    assert res["verdict"] == "not_judged", _failed(res)
    unc = dc["coverage"]["uncovered"]
    assert list(unc) == ["EXL3_4bpw_3inst"]
    assert unc["EXL3_4bpw_3inst"].startswith("3 EXL3 module(s) of this type were not compared with the full-precision "
                                             "weights (3 unsupported; results.exl3.compared), and allow_unsupported")
    assert dc["not_judged_reason"].startswith("3 EXL3 module(s) (EXL3_4bpw_3inst: 3) were not compared")
    assert "allow_unsupported = true makes them not judged" in dc["not_judged_reason"]
    assert dc["coverage"]["items"]["F16"]                # F16 は被覆されている (EXL3 だけが外)
    # EXL3 の注記は 1 行で、画面に出る先頭 5 件の中にあり、合格の基準が無いことと比べた割合を含む
    vn = res["verdict_notes"]
    i = next(k for k, n in enumerate(vn) if n.startswith("EXL3:"))
    assert i < 5 and sum(n.startswith("EXL3:") for n in vn) == 1
    assert "no pass criterion" in vn[i] and "0 of 3 EXL3 module(s) were compared" in vn[i]
    assert "not compared (unsupported, shape mismatch or not matched) are not covered either" in vn[i]
    # allow_unsupported を緩めなければ fail (被覆の外には足さない)
    res = _run(f, q, declaration=_decl(max_frac_over_half=0.0))
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unsupported=false"]
    assert "EXL3_4bpw_3inst" not in res["declaration_check"]["coverage"]["uncovered"]
    # エキスパートの束の形 (フル精度側が 1 本にまとめてある) で全部対応しない + allow_unmatched
    xq = {}
    for k in range(5):
        xq.update({f"experts.{k}.trellis": (rng.integers(0, 65536, size=(8, 8, 64)).astype(np.uint16).view(np.int16),
                                            "I16"),
                   f"experts.{k}.suh": (np.ones(128, np.float16), "F16"), f"experts.{k}.svh": (np.ones(128, np.float16), "F16"),
                   f"experts.{k}.mul1": (np.array(E.MUL1_MULT, np.uint32).reshape(()), "I32")})
    f, q = _with_f16(tmp_path / "stacked", xq, {"experts.weight": (rng.standard_normal((5, 128, 128)).astype(np.float32),
                                                                   "BF16")})
    res = _run(f, q, declaration=_decl(allow_unmatched=True, max_frac_over_half=0.0))
    dc = res["declaration_check"]
    c = res["exl3"]["compared"]
    assert (c["n_compared"], c["n_not_matched"], c["n_not_selected"]) == (0, 5, 0)
    assert res["verdict"] == "not_judged", _failed(res)
    assert list(dc["coverage"]["uncovered"]) == ["EXL3_4bpw_mul1"]
    assert "(5 not matched to a full-precision weight; results.exl3.compared), and allow_unmatched = true" in \
        dc["coverage"]["uncovered"]["EXL3_4bpw_mul1"]
    assert dc["not_judged_reason"].startswith("5 EXL3 module(s) (EXL3_4bpw_mul1: 5) were not compared")
    res = _run(f, q, declaration=_decl(max_frac_over_half=0.0))
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unmatched=false"]


def test_not_compared_modules_next_to_measured_ones(tmp_path):
    """測った EXL3 の行があり、ほかに未対応のモジュール (型の読めない量子化された埋め込み) があるとき: 両方が被覆の外。
    理由の先頭は測った型の文、続いて比べなかったモジュールの文。比べた割合の注記は大きさの分からないモジュールに触れる。"""
    emb = {"model.emb.trellis": (np.zeros((128, 72), np.int16), "I16"),
           "model.emb.signs": (np.ones((2, 256), np.float16), "F16")}
    xf = {"model.emb.weight": (np.random.default_rng(0).standard_normal((128, 128)).astype(np.float32), "BF16")}
    f, q, _ = _base(tmp_path, extra_quant=emb, extra_full=xf)
    res = _run(f, q, declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1": 0.2}, allow_unsupported=True))
    dc = res["declaration_check"]
    assert res["verdict"] == "not_judged"
    unc = dc["coverage"]["uncovered"]
    assert set(unc) == {"EXL3_4bpw_mul1", E.NOT_TYPED}
    assert unc[E.NOT_TYPED].startswith("1 EXL3 module(s) of this type were not compared")
    assert dc["not_judged_reason"].startswith("1 quantization type(s) (EXL3_4bpw_mul1) are reported as numbers only")
    assert f"; 1 EXL3 module(s) ({E.NOT_TYPED}: 1) were not compared" in dc["not_judged_reason"]
    c = res["exl3"]["compared"]
    assert c["n_modules_size_unknown"] == 1 and c["not_compared_by_type"] == {E.NOT_TYPED: {"unsupported": 1}}
    note = next(n for n in res["verdict_notes"] if n.startswith("EXL3:"))
    assert ("1 of 2 EXL3 module(s) were compared with the full-precision weights (16384 of 16384 (100%) of the stored "
            "elements; 1 module(s) whose stored size is not known from the trellis shape (a trellis that is neither a "
            "linear layer nor a readable embedding table) are not in these element counts)") in note
    # 読める表が無い入力でも文は 1 通り (n_embedding_tables は読める表があるときだけ出る)
    assert c["rule"] == E.COMPARED_RULE and "n_embedding_tables" not in c


def test_exl3_note_stays_within_the_screen(tmp_path, monkeypatch):
    """前に 5 件以上の注記があっても、EXL3 の注記 (1 行) は画面に出る先頭 5 件の中に置く。ほかの注記の順は保つ。"""
    import kbi.checks.quantstatic as Q
    f, q, _ = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    monkeypatch.setattr(Q, "_grid_verdict_notes", lambda rows: [f"other note {k}" for k in range(6)])
    vn = _run(f, q, declaration=_decl(spectral_ratio_max=2.0))["verdict_notes"]
    i = next(k for k, n in enumerate(vn) if n.startswith("EXL3:"))
    assert i == Q.SCREEN_NOTES - 1 and len(vn) > Q.SCREEN_NOTES + 2
    assert [n for n in vn if n.startswith("other note")] == [f"other note {k}" for k in range(6)]
    monkeypatch.setattr(Q, "_grid_verdict_notes", lambda rows: [])
    vn = _run(f, q)["verdict_notes"]
    assert vn[-1].startswith("EXL3:")                 # 前が少なければ末尾 (従来の位置)


def test_screen_shows_screen_notes_including_the_exl3_note(tmp_path, monkeypatch, capsys):
    """CLI の画面 (日英) が出す注記は先頭の quantstatic.SCREEN_NOTES 件と同じで、前に 5 件以上の注記があっても EXL3 の
    注記が画面に出る (画面の件数と SCREEN_NOTES が別々に変わってずれないこと)。"""
    import kbi.checks.quantstatic as Q
    from kbi import cli
    f, q, _ = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    monkeypatch.setattr(Q, "_grid_verdict_notes", lambda rows: [f"other note {k}" for k in range(6)])
    rep = run_quantstatic(f, q, declaration=_decl(spectral_ratio_max=2.0))
    vn = rep["results"]["verdict_notes"]
    assert len(vn) > Q.SCREEN_NOTES
    for lang, tag in (("ja", "  注記: "), ("en", "  Note: ")):
        cli._summary("quant static", str(tmp_path / "r.json"), rep, lang=lang)
        shown = [ln[len(tag):] for ln in capsys.readouterr().out.splitlines() if ln.startswith(tag)]
        assert shown == [cli.reporting.note_text(n, lang) for n in vn[:Q.SCREEN_NOTES]], lang     # 日本語では一部の注記を訳す
        assert sum(n.startswith("EXL3:") for n in shown) == 1, lang


def test_judgement_says_the_ratio_can_exceed_the_plausible_range(tmp_path):
    """params.exl3.judgement の、良性でも spectral_ratio_max の妥当範囲の上限を超えうるという一言 (文を変えたら落ちる)。"""
    f, q, _ = S.write_pair(tmp_path, MODS, noise=0.05, seed=1)
    j = run_quantstatic(f, q)["params"]["exl3"]["judgement"]
    assert ("spectral_ratio_max is applied to the ratio defined in params.exl3.spectral (in the rotated basis), not to a "
            "ratio to a re-quantization (declaration_check.rules[].exl3); this ratio can be above the upper end of the "
            "plausible range of spectral_ratio_max (set for the ratio to a re-quantization of the other formats) even "
            "for benign files") in j


def test_several_full_sources_with_declaration_never_pass(tmp_path):
    """フル精度側が複数で、どちらの元も同じ重みのとき、宣言の上限を満たしても EXL3 の型は被覆の外 (not_judged)。"""
    f, q, rec = S.write_pair(tmp_path, {f"{L}.mlp.up_proj": (128, 128, 4, "mul1")}, noise=0.05, seed=7)
    f2 = os.path.join(str(tmp_path), "full2")
    os.makedirs(f2)
    S.write_st(os.path.join(f2, "model.safetensors"),
               {f"{L}.mlp.up_proj.weight": rec[f"{L}.mlp.up_proj"]["X"].astype(np.float32), "model.norm.weight": _norm(f)},
               {f"{L}.mlp.up_proj.weight": "F32", "model.norm.weight": "F32"})
    res = _run(f, q, full_alt=[f2], declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1": 0.2},
                                                      spectral_ratio_max=3.0))
    assert not _failed(res), _failed(res)
    assert res["verdict"] == "not_judged"
    assert list(res["declaration_check"]["coverage"]["uncovered"]) == ["EXL3_4bpw_mul1"]
    assert res["declaration_check"]["not_judged_reason"].startswith("1 quantization type(s) (EXL3_4bpw_mul1)")


def test_output_padding_only_on_the_output_side(tmp_path):
    """出力側だけを詰めた形 (入力は 128 の倍数) でも、詰めた列が 0 でなければ所見になる。"""
    m = f"{L}.mlp.up_proj"
    rng = np.random.default_rng(14)
    t, W, _ = S.make_module(rng, 128, 300, 4, "mul1")
    t["svh"] = t["svh"].copy()
    t["svh"][300:] = np.float16(1e-2)
    X = W + 0.03 * float(np.sqrt((W ** 2).mean())) * rng.standard_normal(W.shape)
    f, q = _module_files(tmp_path, m, t, X)
    res = _run(f, q)
    r = _row(res, m + ".weight")
    assert set(r["stats"]["padding"]) == {"rule", "output"}
    assert r["exl3_output_padding_nonzero"] is True and r["stats"]["padding"]["output"]["n_nonzero"] > 0
    assert [x["kind"] for x in res["findings"]] == ["exl3_output_padding_nonzero"]


def test_numbers_beyond_1024_rows_match_reference(tmp_path):
    """入力の次元が 1024 を超える (行のかたまりが 2 つ以上) とき、最大 |誤差|・相対誤差・回転後と元の基底の比が、検査側の
    部品を使わない参照 (float64、全体を 1 度に計算) と一致する。最大の誤差は 1024 行より後に置く。"""
    m = f"{L}.mlp.down_proj"
    n_in, n_out = 1300, 128
    rng = np.random.default_rng(15)
    t, W, _ = S.make_module(rng, n_in, n_out, 2, "mul1")
    rms = float(np.sqrt((W ** 2).mean()))
    X = W + 0.05 * rms * rng.standard_normal(W.shape)
    X[7, 1200] += 40 * rms                          # 入力の 1200 番 = 誤差の行 1200 (2 つ目のかたまり)
    f, q = _module_files(tmp_path, m, t, X)
    r = _row(_run(f, q), m + ".weight")
    Xf = X.astype(np.float32).astype(np.float64)
    D = W - Xf                                      # (out, in)
    assert abs(r["stats"]["max_abs_error"] - np.abs(D).max()) <= 1e-5 * np.abs(D).max()
    assert int(np.unravel_index(np.abs(D).argmax(), D.shape)[1]) == 1200
    want = np.linalg.norm(D) / np.linalg.norm(Xf)
    assert abs(r["stats"]["tensor_rel_error"] - want) < 1e-5 * want
    ip, op = 1408, 128
    Ep = np.zeros((ip, op))
    Ep[:n_in, :n_out] = D.T
    H = S.hadamard_ref()
    svh = t["svh"].astype(np.float64)
    suh = t["suh"].astype(np.float64)
    x = np.zeros_like(Ep)
    for a in range(0, op, 128):
        x[:, a:a + 128] = (Ep[:, a:a + 128] / svh[None, a:a + 128]) @ H
    x = x / suh[:, None]
    Er = np.zeros_like(x)
    for a in range(0, ip, 128):
        Er[a:a + 128] = H @ x[a:a + 128]

    def ratio(M):
        s1 = np.linalg.svd(M, compute_uv=False)[0]
        return s1 / (np.sqrt((M ** 2).mean()) * (np.sqrt(M.shape[0]) + np.sqrt(M.shape[1])))
    sp = r["spectral"]
    assert sp["computed"] and sp["shape"] == [ip, op]
    assert abs(sp["ratio"] - ratio(Er)) < 1e-4 * ratio(Er)
    assert abs(sp["original_basis"]["ratio"] - ratio(D.T)) < 1e-4 * ratio(D.T)


# --------------------------------------------------------------------------- 名前の規則による対応 (別の格納の一部)

def _derived_files(tmp, full_t, quant_mods, config=None, full_dtypes=None, extra_quant=None):
    """フル精度側のテンソル full_t (名前 → 配列。既定 F32) と、量子化側のモジュール quant_mods (名前 → S.make_module の
    葉) を書く。config: フル精度側の config.json。"""
    f, q = os.path.join(str(tmp), "full"), os.path.join(str(tmp), "quant")
    os.makedirs(f, exist_ok=True)
    os.makedirs(q, exist_ok=True)
    fd = {n: (full_dtypes or {}).get(n, "F32") for n in full_t}
    S.write_st(os.path.join(f, "model.safetensors"), full_t, fd)
    qt, qd = {}, {}
    for m, t in quant_mods.items():
        for leaf, a in t.items():
            qt[f"{m}.{leaf}"] = a
            qd[f"{m}.{leaf}"] = {"trellis": "I16", "suh": "F16", "svh": "F16"}.get(leaf, "I32")
    if "model.norm.weight" in full_t:            # 量子化されないテンソル (両側に同じもの)
        qt["model.norm.weight"], qd["model.norm.weight"] = full_t["model.norm.weight"], "F32"
    for name, (a, dt) in (extra_quant or {}).items():
        qt[name], qd[name] = a, dt
    S.write_st(os.path.join(q, "model.safetensors"), qt, qd)
    if config is not None:
        with open(os.path.join(f, "config.json"), "w", encoding="utf-8") as fh:
            json.dump(config, fh)
    return f, q


TIE = {"tie_word_embeddings": True}
EMB = "model.embed_tokens.weight"


def _tied(tmp, config=TIE, emb_extra=None, emb_shape_pad=0, seed=0, quant_emb=False, heads=("lm_head",),
          emb=None):
    """heads: 量子化側の出力層の名前 (どれも同じ符号)。quant_emb: 量子化側にも埋め込みの表を同じ名前で置く。
    emb: フル精度側の埋め込みの表を差し替える (形の検査の場面)。"""
    rng = np.random.default_rng(seed)
    t, W, _ = S.make_module(rng, 128, 256, 4, "mul1")
    X = W.astype(np.float32)
    if emb_shape_pad:
        X = np.concatenate([X, np.zeros((256, emb_shape_pad), np.float32)], axis=1)
    if emb is not None:
        X = emb
    full_t = {EMB: X, "model.norm.weight": np.ones(64, np.float32), **(emb_extra or {})}
    extra = {EMB: (X, "F32")} if quant_emb else None
    return _derived_files(tmp, full_t, {h: t for h in heads}, config=config, extra_quant=extra), W


def test_tied_output_layer_is_compared_with_the_embedding(tmp_path):
    """lm_head.weight の無いフル精度側で、設定が埋め込みを結ぶと宣言し、埋め込みがただ 1 つで形が合うとき、EXL3 の
    lm_head をフル精度側の埋め込みの表と比べる。行に mapping (規則・元のテンソル・根拠)、mapping.exl3.derived に記録。"""
    (f, q), W = _tied(tmp_path)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    vn = EMB + "[tied:lm_head]"
    r = _row(res, vn)
    assert r["kind"] == "exl3" and r["quant_tensor"] == "lm_head.trellis" and r["shape"] == [256, 128]
    assert r["mapping"] == {"rule": "tied_embedding", "full_tensor": EMB,
                            "basis": "config.json of the full-precision side: tie_word_embeddings = true"}
    assert r["stats"]["tensor_rel_error"] < 1e-5
    mp = res["mapping"]
    d = mp["exl3"]["derived"]
    assert d["n_pairs"] == 1 and d["by_rule"] == {"tied_embedding": 1} and set(d["rules"]) == {"tied_embedding"}
    assert d["examples"] == [{"quant": "lm_head.trellis", "full": vn}] and "not_derived" not in d
    assert mp["exl3"]["n_unmatched_modules"] == 0 and mp["unmatched_quant"]["count"] == 0
    assert "matched only by the rules in derived" in mp["exl3"]["rule"]
    # 量子化側に埋め込みの表そのものが無いので、埋め込みは対応しなかった名前に残る (出力層は別のテンソル)
    assert mp["unmatched_full"]["examples"] == [EMB]
    assert res["exl3"]["compared"]["n_compared"] == 1
    assert "results.rows[].mapping" in rep["params"]["exl3"]["mapping"]
    # 量子化側に同じ名前の埋め込みがあれば (実際の配布物の作り)、それは同名で比べ、対応しなかった名前は 0
    (f, q), W = _tied(tmp_path / "emb", quant_emb=True)
    res = _run(f, q)
    assert _row(res, EMB)["kind"] == "unquantized" and _row(res, vn)["mapping"]["rule"] == "tied_embedding"
    assert res["mapping"]["unmatched_full"]["count"] == 0 and res["mapping"]["unmatched_quant"]["count"] == 0
    # text_config だけの宣言でも結ぶ
    (f, q), _ = _tied(tmp_path / "tc", config={"text_config": {"tie_word_embeddings": True}})
    r = _row(_run(f, q), vn)
    assert r["mapping"]["basis"].endswith("text_config.tie_word_embeddings = true")


@pytest.mark.parametrize("case,code", [
    ("no_config", "tie_not_declared"), ("no_key", "tie_not_declared"), ("false", "tie_not_declared"),
    ("conflict", "tie_not_declared"), ("not_bool", "tie_not_declared"), ("two_embeddings", "embedding_ambiguous"),
    ("no_embedding", "embedding_not_found"), ("shape", "shape")])
def test_tied_output_layer_needs_the_evidence(tmp_path, case, code):
    """設定の宣言・ただ 1 つの埋め込み・形の一致のどれかが欠けると対応づけず、理由を not_derived に書く (lm_head は対応
    しなかったモジュールのまま)。"""
    cfg = {"no_config": None, "no_key": {"model_type": "x"}, "false": {"tie_word_embeddings": False},
           "conflict": {"tie_word_embeddings": True, "text_config": {"tie_word_embeddings": False}},
           "not_bool": {"tie_word_embeddings": 1}}.get(case, TIE)
    extra = {"model.mtp.embed_tokens.weight": np.zeros((256, 128), np.float32)} if case == "two_embeddings" else None
    (f, q), _ = _tied(tmp_path, config=cfg, emb_extra=extra, emb_shape_pad=128 if case == "shape" else 0)
    if case == "no_embedding":
        S.write_st(os.path.join(f, "model.safetensors"), {"model.embed.weight": np.zeros((256, 128), np.float32)},
                   {"model.embed.weight": "F32"})
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["n_pairs"] == 0 and list(d["not_derived"]) == [code]
    nd = d["not_derived"][code]
    assert nd["n"] == 1 and nd["examples"][0]["module"] == "lm_head" and nd["reason"] == E.NOT_DERIVED[code]
    assert res["mapping"]["exl3"]["n_unmatched_modules"] == 1
    assert not any(r["quant_tensor"] == "lm_head.trellis" for r in res["rows"])
    assert res["exl3"]["compared"]["n_not_matched"] == 1


NE, H, I_ = 3, 128, 96                  # エキスパートの数、hidden、中間 (128 の倍数でない: 詰め物あり)
P = "model.layers.0.experts"


def _experts(tmp, swap=False, drop=(), down_i=I_, bundle_dtype="F32", names=("gate_up_proj", "down_proj"), seed=0,
             hidden_extra=0, flat=False, extra_mods=None, up_scale=1.0):
    """エキスパートごとの EXL3 (gate / up: in H → out I、down: in I → out H) と、束ねたフル精度側 gate_up_proj
    [NE, 2I, H] (gate が先) と down_proj [NE, H, I]。swap: フル精度側の gate と up を入れ替える (対照)。
    hidden_extra: フル精度側の hidden を広げる (格納の大きさと合わない)。flat: gate_up_proj を 2 次元 [NE * 2I, H] で書く。
    extra_mods: 量子化側に足すモジュール (名前 → エキスパート 0 の gate と同じ符号を写す)。up_scale: フル精度側の up を
    量子化側の復元の何倍にするか (up に定数を畳み込んでから量子化した配布物の模型)。"""
    rng = np.random.default_rng(seed)
    hf = H + hidden_extra
    mods, gu, dn = {}, np.zeros((NE, 2 * I_, hf), np.float32), np.zeros((NE, hf, down_i), np.float32)
    for e in range(NE):
        for part, (n_in, n_out) in (("gate_proj", (H, I_)), ("up_proj", (H, I_)), ("down_proj", (I_, H))):
            t, W, _ = S.make_module(rng, n_in, n_out, 4, "mul1")
            if (e, part) not in drop:
                mods[f"{P}.{e}.{part}"] = t
            if part == "down_proj":
                dn[e, :H, :I_] = W
            else:
                a = 0 if (part == "gate_proj") != swap else I_
                gu[e, a:a + I_, :H] = W * (up_scale if part == "up_proj" else 1.0)
    for name in extra_mods or ():
        mods[name] = mods[f"{P}.0.gate_proj"]
    if flat:
        gu = gu.reshape(NE * 2 * I_, hf)
    # bundle_dtype が F8_E4M3 なら、gate_up_proj を量子化済みの束 (浮動小数でない元) として書く (符号の並びは任意)
    full_t = {f"{P}.{names[0]}": gu if bundle_dtype == "F32" else gu.view(np.uint8)[..., :H],
              f"{P}.{names[1]}": dn, "model.norm.weight": np.ones(64, np.float32)}
    fd = {f"{P}.{names[0]}": bundle_dtype}
    return _derived_files(tmp, full_t, mods, full_dtypes=fd)


def test_expert_bundle_parts_are_compared(tmp_path):
    """エキスパートごとの gate / up / down を、束ねたフル精度側のエキスパート e の行列 (gate = 行 0..I-1、up = 行 I..2I-1、down =
    全体) と比べる。詰め物は従来どおり側ごとに記録し、束は全部の部分を対応づけたので対応しなかった名前に残らない。"""
    f, q = _experts(tmp_path)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    assert len(res["rows"]) == 3 * NE + 1
    for e in range(NE):
        g = _row(res, f"{P}.gate_up_proj[{e}, 0:{I_}]")
        u = _row(res, f"{P}.gate_up_proj[{e}, {I_}:{2 * I_}]")
        d = _row(res, f"{P}.down_proj[{e}]")
        assert g["quant_tensor"] == f"{P}.{e}.gate_proj.trellis" and u["quant_tensor"] == f"{P}.{e}.up_proj.trellis"
        assert g["mapping"] == {"rule": "expert_bundle", "full_tensor": f"{P}.gate_up_proj", "expert": e,
                                "rows": [0, I_], "assumption": E.BUNDLE_ASSUMPTION}
        assert u["mapping"]["rows"] == [I_, 2 * I_] and d["mapping"] == {
            "rule": "expert_bundle", "full_tensor": f"{P}.down_proj", "expert": e,
            "assumption": E.BUNDLE_ASSUMPTION}
        for r in (g, u, d):
            assert r["kind"] == "exl3" and r["stats"]["tensor_rel_error"] < 1e-5, r["tensor"]
        assert g["shape"] == [I_, H] and d["shape"] == [H, I_]
        assert g["stats"]["padding"]["output"]["n_nonzero"] == 0 and "input" not in g["stats"]["padding"]
        assert d["stats"]["padding"]["input"]["n_elements"] == (128 - I_) * H and "output" not in d["stats"]["padding"]
    mp = res["mapping"]
    assert mp["exl3"]["derived"]["by_rule"] == {"expert_bundle": 3 * NE}
    assert mp["unmatched_full"]["count"] == 0 and mp["unmatched_quant"]["count"] == 0
    assert res["exl3"]["compared"]["fraction_of_stored_elements"] == 1.0
    # 対照: フル精度側の gate と up を入れ替えると、gate と up の相対誤差は約 √2 (down は変わらない)
    f, q = _experts(tmp_path / "swap", swap=True)
    res = _run(f, q)
    rel = {r["mapping"]["rows"][0] if "rows" in r.get("mapping", {}) else "down": r["stats"]["tensor_rel_error"]
           for r in res["rows"] if r.get("mapping")}
    assert rel[0] > 1.2 and rel[I_] > 1.2 and rel["down"] < 1e-5


def test_expert_bundle_left_unmatched_or_partly(tmp_path):
    """エキスパートが欠けた束は対応しなかった名前に残す。型・形・名前が合わない束は対応づけず、理由を書く。"""
    f, q = _experts(tmp_path, drop={(2, "down_proj")})
    res = _run(f, q)
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{P}.down_proj"]
    assert res["mapping"]["exl3"]["derived"]["n_pairs"] == 3 * NE - 1
    f, q = _experts(tmp_path / "i", down_i=I_ + 32)
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert d["n_pairs"] == 0 and d["not_derived"]["bundle_shape"]["n"] == 3 * NE
    f, q = _experts(tmp_path / "f8", bundle_dtype="F8_E4M3")
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert d["not_derived"]["full_dtype"]["n"] == 2 * NE and d["by_rule"] == {"expert_bundle": NE}
    f, q = _experts(tmp_path / "nm", names=("w13_weight", "w2_weight"))
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    nd = d["not_derived"]["bundle_not_found"]
    assert d["n_pairs"] == 0 and nd["n"] == 3 * NE
    # hidden が格納の大きさと合わない束 (詰め物の範囲を超える) は形の不一致で対応づけない
    f, q = _experts(tmp_path / "hx", hidden_extra=128)
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert d["n_pairs"] == 0 and d["not_derived"]["shape"]["n"] == 3 * NE
    # 2 次元の gate_up_proj (エキスパートの次元が無い) は束として読まない (down も I を確かめられないので対応づけない)
    f, q = _experts(tmp_path / "flat", flat=True)
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert d["not_derived"]["full_dtype"]["n"] == 2 * NE and d["not_derived"]["bundle_shape"]["n"] == NE
    assert d["n_pairs"] == 0
    assert nd["examples"][0]["detail"] == (f"full-precision tensors under {P}.: w13_weight F32[{NE}, {2 * I_}, {H}], "
                                           f"w2_weight F32[{NE}, {H}, {I_}]")


QKV = "model.visual.blocks.0.attn"


def _qkv(tmp, outs=(128, 128, 128), drop=(), seed=0, extra=None, ins=(128, 128, 128), full_in=128, bias=None,
         bias_dtypes=("F32", "F32")):
    """融合した q / k / v。ins: 量子化側の入力の次元、full_in: qkv.weight の列。bias: None (バイアスなし) か
    {"full": qkv.bias の配列, "quant": {部分の名前: 配列}} (部分の名前は q_proj など)。bias_dtypes: (フル精度側,
    量子化側) の型。"""
    rng = np.random.default_rng(seed)
    mods, Ws = {}, []
    for x, o, n_in in zip(("q_proj", "k_proj", "v_proj"), outs, ins):
        t, W, _ = S.make_module(rng, n_in, o, 4, "mul1")
        Ws.append(W[:, :full_in] if W.shape[1] >= full_in else np.pad(W, ((0, 0), (0, full_in - W.shape[1]))))
        if x not in drop:
            mods[f"{QKV}.{x}"] = t
    full_t = {f"{QKV}.qkv.weight": np.concatenate(Ws).astype(np.float32), "model.norm.weight": np.ones(64, np.float32)}
    full_t.update(extra or {})
    fd, eq = {}, {}
    if bias is not None:
        full_t[f"{QKV}.qkv.bias"] = bias["full"]
        fd[f"{QKV}.qkv.bias"] = bias_dtypes[0]
        eq = {f"{QKV}.{x}.bias": (a, bias_dtypes[1]) for x, a in bias["quant"].items()}
    return _derived_files(tmp, full_t, mods, full_dtypes=fd, extra_quant=eq)


def test_fused_qkv_blocks_are_compared(tmp_path):
    """q / k / v を、融合したフル精度側 qkv.weight の行のかたまり (q, k, v の順。大きさは格納の出力の次元) と比べる。"""
    f, q = _qkv(tmp_path, outs=(256, 128, 128))
    res = _run(f, q)
    for x, (a, b) in (("q_proj", (0, 256)), ("k_proj", (256, 384)), ("v_proj", (384, 512))):
        r = _row(res, f"{QKV}.qkv.weight[{a}:{b}]")
        assert r["quant_tensor"] == f"{QKV}.{x}.trellis" and r["kind"] == "exl3"
        assert r["mapping"] == {"rule": "fused_qkv", "full_tensor": f"{QKV}.qkv.weight", "rows": [a, b]}
        assert r["stats"]["tensor_rel_error"] < 1e-5
    assert res["mapping"]["unmatched_full"]["count"] == 0
    # 部分の詰め物で大きさの和が合わない、部分が欠ける: 対応づけない (融合したテンソルは対応しなかった名前のまま)
    f, q = _qkv(tmp_path / "pad", outs=(96, 128, 128))
    res = _run(f, q)
    assert res["mapping"]["exl3"]["derived"]["not_derived"]["fused_sizes"]["n"] == 3
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{QKV}.qkv.weight"]
    f, q = _qkv(tmp_path / "miss", drop=("v_proj",))
    nd = _run(f, q)["mapping"]["exl3"]["derived"]["not_derived"]["fused_parts_missing"]
    assert nd["n"] == 2 and nd["examples"][0]["detail"] == f"missing: {QKV}.v_proj"


def test_derived_rows_with_names_workers_and_several_sources(tmp_path):
    """部分の名前は names= で選べ、ワーカー数でレポートが変わらず、フル精度側を 2 つ渡しても同じ規則で対応づける。"""
    f, q = _experts(tmp_path)
    one = f"{P}.gate_up_proj[1, {I_}:{2 * I_}]"
    res = _run(f, q, names=[one])
    assert [r["tensor"] for r in res["rows"]] == [one] and res["exl3"]["compared"]["n_not_selected"] == 3 * NE - 1
    a = determinism.dumps(run_quantstatic(f, q, workers=1))
    b = determinism.dumps(run_quantstatic(f, q, workers=3))
    assert a == b
    res = _run([f, f], q)
    r = _row(res, one)
    assert r["mapping"]["rows"] == [I_, 2 * I_] and r["full_source"]["agreement"] and r["kind"] == "exl3"


def test_add_view_checks(tmp_path):
    """部分の名前: 既にある名前・範囲の外・次元と添字の合わない元は作らない。名前の一覧には入らない。"""
    from kbi.checks.quantformats.source import Source
    f, _ = _experts(tmp_path)
    s = Source(f)
    assert s.add_view("x", f"{P}.gate_up_proj", 2, (I_, 2 * I_)) == (I_, H)
    assert "x" not in s.names() and s.shape("x") == (I_, H) and s.dtype("x") == "F32"
    full = s.load_float(f"{P}.gate_up_proj")
    assert np.array_equal(s.load_float("x"), full[2, I_:])
    for args in (("x", f"{P}.gate_up_proj", 0), ("model.norm.weight", f"{P}.gate_up_proj", 0),
                 ("y", f"{P}.gate_up_proj", NE), ("y", f"{P}.gate_up_proj", 0, (0, 2 * I_ + 1)),
                 ("y", f"{P}.gate_up_proj", None), ("y", "model.norm.weight", 0)):
        with pytest.raises(ValueError):
            s.add_view(*args)


def test_derived_name_taken_and_second_call(tmp_path):
    """読み口の名前がフル精度側に既にあれば、その部分は対応づけず (name_taken)、融合したテンソルは対応しなかった名前に
    残す。同じ読み口の組で 2 度呼んでも 1 度目と同じ結果 (読み口を作り直して名前の重複にならない)。"""
    taken = f"{QKV}.qkv.weight[0:128]"
    f, q = _qkv(tmp_path, extra={taken: np.ones((4, 4), np.float32)})
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["not_derived"]["name_taken"]["n"] == 1 and d["n_pairs"] == 2
    assert f"{QKV}.qkv.weight" in res["mapping"]["unmatched_full"]["examples"]
    from kbi.checks.quantformats.source import Source
    f, q = _qkv(tmp_path / "twice")
    full, quant = Source(f), Source(q)
    un_q = [n for n in quant.names() if n.endswith(".trellis")]
    un_f = [f"{QKV}.qkv.weight"]
    a = E.FORMAT.derived_pairs(full, quant, un_f, un_q)
    b = E.FORMAT.derived_pairs(full, quant, un_f, un_q)
    assert a is b and len(a[0]) == 3 and a[1] == {f"{QKV}.qkv.weight"}
    assert "not_derived" not in full._exl3_derived["summary"]


def test_expert_index_is_read_strictly(tmp_path):
    """エキスパートの番号は 0 か先頭の 0 の無い 9 桁までの ASCII の数字だけを読む。先頭の 0・ほかの文字体系の数字・巨大な
    桁数の名前は対応づけず、理由 expert_index を書く (実行は止まらない。本物の番号のモジュールは対応づける)。"""
    bad = [f"{P}.01.gate_proj", f"{P}.١.up_proj", f"{P}.{'9' * 5000}.down_proj", f"{P}.1234567890.gate_proj"]
    f, q = _experts(tmp_path, extra_mods=bad)
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["by_rule"] == {"expert_bundle": 3 * NE}
    nd = d["not_derived"]["expert_index"]
    assert nd["n"] == len(bad) and sorted(x["module"] for x in nd["examples"]) == sorted(bad)
    assert nd["reason"] == E.NOT_DERIVED["expert_index"]
    assert {x["detail"] for x in nd["examples"]} == {"expert number of 2 character(s)", "expert number of 1 character(s)",
                                                     "expert number of 5000 character(s)",
                                                     "expert number of 10 character(s)"}
    assert res["mapping"]["exl3"]["n_unmatched_modules"] == len(bad)
    # 本物のエキスパート 1 は先頭 0 の名前に取られない
    assert _row(res, f"{P}.gate_up_proj[1, 0:{I_}]")["quant_tensor"] == f"{P}.1.gate_proj.trellis"
    assert E._EXPERT_INDEX.fullmatch("0") and E._EXPERT_INDEX.fullmatch("999999999")
    assert not E._EXPERT_INDEX.fullmatch("00") and not E._EXPERT_INDEX.fullmatch("1000000000")


def test_expert_bundle_assumption_is_recorded(tmp_path):
    """束の規則の前提 (半分ずつ・スケールの畳み込みなし) は規則の文と行の mapping.assumption に書く。up に定数を
    畳み込んだ配布物の模型でも対応づけは残り (設定から見分ける根拠が無い)、up の相対誤差は約 1 になる。"""
    assert E.BUNDLE_ASSUMPTION in E.DERIVED_RULES["expert_bundle"]
    f, q = _experts(tmp_path, up_scale=128.0)
    res = _run(f, q)
    for e in range(NE):
        u = _row(res, f"{P}.gate_up_proj[{e}, {I_}:{2 * I_}]")
        g = _row(res, f"{P}.gate_up_proj[{e}, 0:{I_}]")
        assert u["mapping"]["assumption"] == E.BUNDLE_ASSUMPTION
        assert 0.98 < u["stats"]["tensor_rel_error"] < 1.0 and g["stats"]["tensor_rel_error"] < 1e-5
    assert res["mapping"]["exl3"]["derived"]["rules"]["expert_bundle"] == E.DERIVED_RULES["expert_bundle"]
    assert res["verdict"] != "pass"


def test_tied_only_the_unprefixed_output_layer(tmp_path):
    """埋め込みに当てる出力層は lm_head ただ 1 つ。接頭辞つきの出力層は対応づけず output_layer_name (lm_head と
    並んでいても、単独でも)。1 次元の埋め込みは浮動小数の 2 次元でないので full_dtype。"""
    (f, q), _ = _tied(tmp_path, heads=("lm_head", "model.mtp.lm_head"))
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["by_rule"] == {"tied_embedding": 1} and list(d["not_derived"]) == ["output_layer_name"]
    assert d["not_derived"]["output_layer_name"]["examples"] == [{"module": "model.mtp.lm_head"}]
    assert [r["quant_tensor"] for r in res["rows"] if r.get("mapping")] == ["lm_head.trellis"]
    (f, q), _ = _tied(tmp_path / "pre", heads=("model.lm_head",))
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert d["n_pairs"] == 0 and list(d["not_derived"]) == ["output_layer_name"]
    (f, q), _ = _tied(tmp_path / "flat", emb=np.zeros(256 * 128, np.float32))
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert d["n_pairs"] == 0 and list(d["not_derived"]) == ["full_dtype"]


def test_add_view_rejects_non_integers_and_missing_base(tmp_path):
    """添字・行の範囲は整数だけ (真偽値・小数は ValueError)、元の名前が無ければ ValueError。1 次元の元は要素の範囲。"""
    from kbi.checks.quantformats.source import Source
    f, q = _experts(tmp_path)
    with pytest.raises(ValueError):             # 浮動小数でない元 (量子化側の trellis)
        Source(q).add_view("y", f"{P}.0.gate_proj.trellis", 0)
    s = Source(f)
    gu = f"{P}.gate_up_proj"
    for args in (("y", gu, 1.0), ("y", gu, True), ("y", gu, 0, (0.0, 4.0)), ("y", gu, 0, (True, 4)),
                 ("y", gu, 0, (0, 4, 8)), ("y", gu, 0, "0:4"), ("y", "no.such.tensor", None), ("y", gu, None, (0, 1))):
        with pytest.raises(ValueError):
            s.add_view(*args)
    assert s.add_view("z", gu, np.int64(1), (np.int32(0), 2)) == (2, H)
    assert s.add_view("n", "model.norm.weight", None, (3, 9)) == (6,)
    assert np.array_equal(s.load_float("n"), s.load_float("model.norm.weight")[3:9])
    assert s.views is not None and "y" not in s.views


def test_modules_matched_by_name_are_not_given_to_the_rules(tmp_path):
    """同名で対応したモジュールは規則に回さない: フル精度側に lm_head.weight があれば (結ぶ宣言と埋め込みがあっても)
    同名で比べ、q / k / v の重みが同名であれば (融合したテンソルがあっても) 同名で比べる。規則は対応しなかった
    モジュールがあるときだけ呼ばれるので、どちらにも規則に当たらない対応しないモジュール (other) を置く。"""
    rng = np.random.default_rng(3)
    t, W, _ = S.make_module(rng, 128, 256, 4, "mul1")
    other = S.make_module(rng, 128, 128, 4, "mul1")[0]
    f, q = _derived_files(tmp_path, {"lm_head.weight": W.astype(np.float32), EMB: W.astype(np.float32)},
                          {"lm_head": t, "model.other": other}, config=TIE)
    res = _run(f, q)
    assert [r["tensor"] for r in res["rows"]] == ["lm_head.weight"] and "derived" not in res["mapping"]["exl3"]
    assert res["mapping"]["exl3"]["n_unmatched_modules"] == 1
    assert res["mapping"]["unmatched_full"]["examples"] == [EMB]
    mods, full_t = {}, {}
    for x in _QKV_PARTS:
        t, W, _ = S.make_module(rng, 128, 128, 4, "mul1")
        mods[f"{QKV}.{x}"], full_t[f"{QKV}.{x}.weight"] = t, W.astype(np.float32)
    full_t[f"{QKV}.qkv.weight"] = np.concatenate([full_t[f"{QKV}.{x}.weight"] for x in _QKV_PARTS])
    mods["model.other"] = other
    f, q = _derived_files(tmp_path / "qkv", full_t, mods)
    res = _run(f, q)
    assert sorted(r["tensor"] for r in res["rows"]) == sorted(f"{QKV}.{x}.weight" for x in _QKV_PARTS)
    assert "derived" not in res["mapping"]["exl3"] and not any(r.get("mapping") for r in res["rows"])
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{QKV}.qkv.weight"]


_QKV_PARTS = ("q_proj", "k_proj", "v_proj")


def test_qkv_without_fused_tensor_is_not_a_case_of_the_rule(tmp_path):
    """q / k / v が同名で対応せず、融合したテンソルも無い入力: 規則の場合ではないので理由も書かず (derived なし)、
    3 つは対応しなかったモジュールのまま (止まらない)。"""
    rng = np.random.default_rng(4)
    mods = {f"{QKV}.{x}": S.make_module(rng, 128, 128, 4, "mul1")[0] for x in _QKV_PARTS}
    f, q = _derived_files(tmp_path, {f"{QKV}.qkv_proj.weight": np.zeros((384, 128), np.float32),
                                     "model.norm.weight": np.ones(64, np.float32)}, mods)
    res = _run(f, q)
    assert "derived" not in res["mapping"]["exl3"] and res["mapping"]["exl3"]["n_unmatched_modules"] == 3
    assert res["exl3"]["compared"]["n_not_matched"] == 3


def test_expert_and_qkv_dimension_checks(tmp_path):
    """形の検査のそれぞれ: gate / up の出力の次元が束の I と合わない (shape)、エキスパートの番号が束の数以上 (bundle_shape)、
    q / k / v の入力の次元が揃わない・融合したテンソルの列と合わない (fused_sizes)。どれも行を作らない。"""
    rng = np.random.default_rng(5)
    i_big = 200                                  # 束の I (格納の gate / up の出力 128 と合わない。down の入力 256 とは合う)
    mods = {}
    for e in range(2):
        mods[f"{P}.{e}.gate_proj"] = S.make_module(rng, H, I_, 4, "mul1")[0]
        mods[f"{P}.{e}.up_proj"] = S.make_module(rng, H, I_, 4, "mul1")[0]
        mods[f"{P}.{e}.down_proj"] = S.make_module(rng, i_big, H, 4, "mul1")[0]
    f, q = _derived_files(tmp_path, {f"{P}.gate_up_proj": np.zeros((2, 2 * i_big, H), np.float32),
                                     f"{P}.down_proj": np.zeros((2, H, i_big), np.float32)}, mods)
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["not_derived"]["shape"]["n"] == 4 and d["by_rule"] == {"expert_bundle": 2}
    assert not any(r["kind"] == "shape_mismatch" for r in res["rows"])
    # 番号が束のエキスパートの数と同じ (範囲の外)
    f, q = _experts(tmp_path / "oob", extra_mods=[f"{P}.{NE}.gate_proj"])
    nd = _run(f, q)["mapping"]["exl3"]["derived"]["not_derived"]
    assert list(nd) == ["bundle_shape"] and nd["bundle_shape"]["examples"] == [{
        "module": f"{P}.{NE}.gate_proj",
        "detail": f"{P}.gate_up_proj is [{NE}, {2 * I_}, {H}], {P}.down_proj is [{NE}, {H}, {I_}]"}]
    for sub, kw in (("ins", {"ins": (128, 256, 128)}), ("fin", {"ins": (256, 256, 256)})):
        f, q = _qkv(tmp_path / sub, **kw)
        res = _run(f, q)
        assert res["mapping"]["exl3"]["derived"]["not_derived"]["fused_sizes"]["n"] == 3, sub
        assert not any(r.get("mapping") for r in res["rows"]) and not any(
            r["kind"] == "shape_mismatch" for r in res["rows"]), sub


def _bias(outs=(256, 128, 128), seed=7):
    b = np.random.default_rng(seed).standard_normal(sum(outs)).astype(np.float32)
    parts, a = {}, 0
    for x, o in zip(_QKV_PARTS, outs):
        parts[x] = b[a:a + o].copy()
        a += o
    return {"full": b, "quant": parts}


def test_fused_qkv_bias_is_split_like_the_weight(tmp_path):
    """融合したバイアス qkv.bias を、重みと同じ並びと大きさで q / k / v のバイアスと値で比べる (量子化されていない
    テンソル)。同じ型なら sha256、違う型なら値の経路。対応しなかった名前は 0。"""
    outs = (256, 128, 128)
    for sub, dts in (("same", ("F32", "F32")), ("values", ("F16", "F32"))):
        bias = _bias(outs)
        if dts[0] == "F16":
            bias["full"] = bias["full"].astype(np.float16).astype(np.float32)
            bias["quant"] = {k: v.astype(np.float16).astype(np.float32) for k, v in bias["quant"].items()}
        f, q = _qkv(tmp_path / sub, outs=outs, bias=bias, bias_dtypes=dts)
        res = _run(f, q)
        for x, (a, b) in zip(_QKV_PARTS, ((0, 256), (256, 384), (384, 512))):
            r = _row(res, f"{QKV}.qkv.bias[{a}:{b}]")
            assert r["quant_tensor"] == f"{QKV}.{x}.bias" and r["kind"] == "unquantized" and r["identical"], sub
            assert r["mapping"] == {"rule": "fused_qkv_bias", "full_tensor": f"{QKV}.qkv.bias", "rows": [a, b]}
            assert r["shape"] == [b - a] and r["method"] == ("sha256" if sub == "same" else "values")
        d = res["mapping"]["exl3"]["derived"]
        assert d["by_rule"] == {"fused_qkv": 3, "fused_qkv_bias": 3} and "not_derived" not in d
        assert res["mapping"]["unmatched_full"]["count"] == 0 and res["mapping"]["unmatched_quant"]["count"] == 0
        assert any("fused_qkv: 3, fused_qkv_bias: 3" in n for n in res["verdict_notes"])
    # 値が違えば同一でない (違いの数)。フル精度側に NaN があれば有限でない値の決まりで理由つきの未対応
    bias = _bias(outs)
    bias["quant"]["k_proj"][5] += 1.0
    bias["full"][400] = np.nan
    f, q = _qkv(tmp_path / "diff", outs=outs, bias=bias)
    res = _run(f, q)
    k = _row(res, f"{QKV}.qkv.bias[256:384]")
    assert k["kind"] == "unquantized" and not k["identical"] and k["n_unequal"] == 1
    v = _row(res, f"{QKV}.qkv.bias[384:512]")
    assert v["kind"] == "unsupported" and v["full_side_nonfinite"] == {"n_nan": 1, "n_inf": 0}
    # フル精度側 BF16・量子化側 F16 (実際の配布物の作り): 同名の組と同じく F16 の格子で比べる (有限でない値の決まりも)
    b = (np.random.default_rng(8).integers(-64, 64, sum(outs)) / 8).astype(np.float32)
    bias = {"full": b, "quant": {x: b[a:a + o].copy() for x, a, o in zip(_QKV_PARTS, (0, 256, 384), outs)}}
    bias["full"] = b.copy()
    bias["full"][0] = np.inf
    f, q = _qkv(tmp_path / "f16", outs=outs, bias=bias, bias_dtypes=("BF16", "F16"))
    res = _run(f, q)
    k = _row(res, f"{QKV}.qkv.bias[256:384]")
    assert k["kind"] == "f16" and k["stats"]["max_dev_steps"] == 0.0 and k["mapping"]["rule"] == "fused_qkv_bias"
    qb = _row(res, f"{QKV}.qkv.bias[0:256]")
    assert qb["kind"] == "unsupported" and qb["full_side_nonfinite"] == {"n_nan": 0, "n_inf": 1}


def test_fused_qkv_bias_needs_the_evidence(tmp_path):
    """部分のバイアスが欠ける・大きさが重みのかたまりと合わない・融合したバイアスの大きさが合わない: 対応づけず
    fused_bias。重みを対応づけなかったブロックのバイアスは見ない。量子化側にバイアスが無ければ規則の場合ではない。"""
    outs = (256, 128, 128)
    b = _bias(outs)
    del b["quant"]["v_proj"]
    f, q = _qkv(tmp_path / "miss", outs=outs, bias=b)
    res = _run(f, q)
    nd = res["mapping"]["exl3"]["derived"]["not_derived"]["fused_bias"]
    assert nd["n"] == 2 and nd["examples"][0]["detail"] == f"missing: {QKV}.v_proj.bias"
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{QKV}.qkv.bias"]
    b = _bias(outs)
    b["quant"]["k_proj"] = b["quant"]["k_proj"][:64]
    b["quant"]["v_proj"] = np.concatenate([b["quant"]["v_proj"], b["quant"]["v_proj"][:64]])
    f, q = _qkv(tmp_path / "size", outs=outs, bias=b)
    nd = _run(f, q)["mapping"]["exl3"]["derived"]["not_derived"]["fused_bias"]
    assert nd["n"] == 3 and nd["examples"][0]["module"] == f"{QKV}.q_proj.bias"
    b = _bias(outs)
    b["full"] = np.concatenate([b["full"], b["full"][:8]])
    f, q = _qkv(tmp_path / "full", outs=outs, bias=b)
    nd = _run(f, q)["mapping"]["exl3"]["derived"]["not_derived"]["fused_bias"]
    assert nd["n"] == 3 and nd["examples"][0]["detail"].startswith(f"{QKV}.qkv.bias is F32[520]")
    f, q = _qkv(tmp_path / "pad", outs=(96, 128, 128), bias=_bias((96, 128, 128)))
    d = _run(f, q)["mapping"]["exl3"]["derived"]
    assert list(d["not_derived"]) == ["fused_sizes"]
    f, q = _qkv(tmp_path / "none", outs=outs, bias={"full": _bias(outs)["full"], "quant": {}})
    res = _run(f, q)
    assert "not_derived" not in res["mapping"]["exl3"]["derived"]
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{QKV}.qkv.bias"]


def test_rule_count_line_only_with_derived_pairs(tmp_path):
    """規則で対応づけた本数は EXL3 の注記の 1 行に入る (規則ごと)。対応づけの無い入力の注記には出ない。"""
    f, q = _experts(tmp_path)
    vn = _run(f, q)["verdict_notes"]
    ex = [n for n in vn if n.startswith("EXL3: ")]
    assert len(ex) == 1 and f"{3 * NE} tensor(s) were matched" in ex[0] and f"(expert_bundle: {3 * NE})" in ex[0]
    f, q = _experts(tmp_path / "nm", names=("w13_weight", "w2_weight"))
    vn = _run(f, q)["verdict_notes"]
    assert not any("mapping.exl3.derived (" in n for n in vn)


MEANING = ("a relative error well above that of the other rows of the same type (about 2^-K) on such an EXL3 row "
           "means either that the layout the rule assumes does not hold for these files or that the weights are not "
           "those of the full-precision side; the files do not tell which; a layout in another order (such as gate "
           "and up interleaved or swapped) gives about 1 or more, but stored weights scaled by 1/d give about "
           "|1/d - 1| (0.5 for d = 2), and weights that differ only in a part give smaller values, so a relative "
           "error below 0.9 shows neither that the layout holds nor that the weights are those of the full-precision "
           "side")


def test_assumption_texts_name_both_readings(tmp_path):
    """相対誤差が約 1 以上の読み方は、前提が当てはまらないか重みが別物かのどちらかで、ファイルからは区別できない (画面の
    注記・束の前提の文・行の mapping.assumption)。文はここで固定する。"""
    assert E.DERIVED_LARGE_REL_ERROR_MEANING == MEANING
    assert E.BUNDLE_ASSUMPTION.endswith(
        "these rows do not measure the quantization: gate and up interleaved or swapped give a relative error of "
        "about 1 or more, and stored experts scaled by 1/d give about |1/d - 1| (0.5 for d = 2, about 0.99 for "
        "d = 128); weights that are not those of the full-precision side show the same kind of values (smaller ones "
        "when only a part of them differs); the files do not tell which")
    # 目安の値は文の中の数と同じ (目安を変えたら文も変わる)
    assert f"below {E.DERIVED_LARGE_REL_ERROR:g} shows neither" in E.DERIVED_LARGE_REL_ERROR_MEANING
    f, q = _experts(tmp_path)
    res = _run(f, q)
    ex = [n for n in res["verdict_notes"] if n.startswith("EXL3: ")]
    assert len(ex) == 1 and (
        f"{3 * NE} tensor(s) were matched to a part of another full-precision tensor by the rules of "
        f"mapping.exl3.derived (expert_bundle: {3 * NE}); " + MEANING + " (results.rows[].mapping)") in ex[0]
    assert _row(res, f"{P}.down_proj[0]")["mapping"]["assumption"] == E.BUNDLE_ASSUMPTION
    # 相対誤差が目安以上の行が無ければ、本数は注記にも results.exl3 にも出ない
    assert "derived_rel_error_large" not in res["exl3"] and "among them" not in ex[0]


def test_small_folded_scale_gives_relative_error_below_one(tmp_path):
    """束の前提が合わない配置でも、格納の重みに 1/d のスケールを畳み込んだ場合の相対誤差は約 |1/d - 1| で、d が小さければ
    1 よりずっと小さく、目安 (DERIVED_LARGE_REL_ERROR) に届かない (数えられない)。文 (BUNDLE_ASSUMPTION・
    DERIVED_LARGE_REL_ERROR_MEANING) が「目安を下回っても前提が合うことを示さない」と書く根拠。判定は変わらない
    (宣言なしは not_judged、上限の宣言で fail)。"""
    for d in (2.0, 4.0):
        f, q = _experts(tmp_path / f"d{d:g}", up_scale=d)
        res = _run(f, q)
        assert res["verdict"] == "not_judged"
        ups = [r for r in res["rows"] if r.get("mapping") and r["tensor"].endswith(f"{I_}:{2 * I_}]")]
        assert len(ups) == NE
        for r in ups:
            assert abs(r["stats"]["tensor_rel_error"] - abs(1 / d - 1)) < 0.02, (d, r["stats"]["tensor_rel_error"])
            assert r["stats"]["tensor_rel_error"] < E.DERIVED_LARGE_REL_ERROR
        assert "derived_rel_error_large" not in res["exl3"]
        res = _run(f, q, declaration=_decl(max_tensor_rel_error=0.2))
        assert res["verdict"] == "fail"


def test_derived_rows_with_large_rel_error_are_counted(tmp_path):
    """規則で対応づけた EXL3 の行のうち相対誤差が目安 (記録のため。合否のしきい値ではない) 以上の本数を、
    results.exl3.derived_rel_error_large と注記の 1 行に出す。判定は変えない (宣言なしは not_judged のまま、上限の宣言で
    fail、pass にならない)。スケールを畳み込んだ模型 (約 0.99) と gate / up の入れ替え (約 1.4) のどちらも数える。"""
    assert E.DERIVED_LARGE_REL_ERROR == 0.9
    for sub, kw, n in (("scale", {"up_scale": 128.0}, NE), ("swap", {"swap": True}, 2 * NE)):
        f, q = _experts(tmp_path / sub, **kw)
        res = _run(f, q)
        large = res["exl3"]["derived_rel_error_large"]
        assert large["n_tensors"] == n and large["by_rule"] == {"expert_bundle": n}, sub
        assert large["rel_error_at_least"] == 0.9 and len(large["examples"]) == n
        assert "not a pass or fail threshold" in large["rule"] and MEANING in large["rule"]
        ex = next(x for x in res["verdict_notes"] if x.startswith("EXL3: "))
        assert (f"(expert_bundle: {3 * NE}); {n} EXL3 row(s) among them have a relative error of 0.9 or more "
                "(results.exl3.derived_rel_error_large; a mark for the record, not a pass or fail threshold); "
                + MEANING) in ex, sub
        assert res["verdict"] == "not_judged", sub
        assert _run(f, q, declaration=_decl(allow_unmatched=True))["verdict"] == "not_judged", sub
        assert _run(f, q, declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1": 0.5}))["verdict"] == "fail", sub
    # 名前で対応した行の相対誤差は数えない (規則の行だけ)
    f, q = _noise_by_name(tmp_path / "byname")
    res = _run(f, q)
    assert any(r["kind"] == "exl3" and r["stats"]["tensor_rel_error"] >= 0.9 for r in res["rows"])
    assert "derived_rel_error_large" not in res["exl3"]


def _noise_by_name(tmp):
    """名前で対応する EXL3 のモジュール 1 つ (フル精度側は無関係の重み。相対誤差は約 1.4)。"""
    rng = np.random.default_rng(11)
    t, W, _ = S.make_module(rng, 128, 128, 4, "mul1")
    other = rng.standard_normal(W.shape).astype(np.float32) * float(np.std(W))
    return _derived_files(tmp, {f"{L}.mlp.up_proj.weight": other}, {f"{L}.mlp.up_proj": t})


def test_fused_bias_matched_by_name_is_not_given_to_the_rule(tmp_path):
    """q / k / v の重みは融合したテンソルに規則で対応づけても、量子化側のバイアスがフル精度側の同じ名前と対応していれば
    バイアスは同名で比べ、融合したバイアスの規則には回さない (qkv.bias は対応しなかった名前のまま)。"""
    outs = (256, 128, 128)
    b = _bias(outs)
    extra = {f"{QKV}.{x}.bias": a for x, a in b["quant"].items()}
    f, q = _qkv(tmp_path, outs=outs, bias=b, extra=extra)
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["by_rule"] == {"fused_qkv": 3} and "not_derived" not in d
    for x in _QKV_PARTS:
        r = _row(res, f"{QKV}.{x}.bias")
        assert r["quant_tensor"] == f"{QKV}.{x}.bias" and "mapping" not in r and r["identical"]
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{QKV}.qkv.bias"]


def test_fused_bias_of_a_non_float_type_is_not_matched(tmp_path):
    """量子化側のバイアスが浮動小数でない (整数) なら、大きさが合っても対応づけず fused_bias (理由に型)。"""
    outs = (256, 128, 128)
    b = _bias(outs)
    b["quant"] = {k: v.astype(np.int32) for k, v in b["quant"].items()}
    f, q = _qkv(tmp_path, outs=outs, bias=b, bias_dtypes=("F32", "I32"))
    res = _run(f, q)
    d = res["mapping"]["exl3"]["derived"]
    assert d["by_rule"] == {"fused_qkv": 3}
    nd = d["not_derived"]["fused_bias"]
    assert nd["n"] == 3 and nd["examples"][0]["detail"].startswith(f"{QKV}.q_proj.bias is I32[256]")
    assert not any((r.get("mapping") or {}).get("rule") == "fused_qkv_bias" for r in res["rows"])
    assert res["mapping"]["unmatched_full"]["examples"] == [f"{QKV}.qkv.bias"]


# --------------------------------------------------------------------------- 量子化された埋め込みの表 (<m>.signs)

# exl3.decode_embedding_rows の出力 (float32、little endian) の sha256。入力は _emb_fixed_input(K)。開発の中で、同じ入力を
# exllamav3 (タグ v1.6.4、コミット da68d57) の exl3_lib/ngram_codec.py の dequant_rows (torch、CPU) で復号した値とビット単位で
# 一致することを確かめた値 (テストは exllamav3 を呼ばない)
EMB_DECODE_SHA256 = {
    1: "6712074cead923330ab9276a956057a3f0252df6effcbe8dfd268897e4e91ad0",
    2: "ae0af7b805a9e0fe54e51e16157d1000c75e9ff3b06b17d2eebd19b436d9e2fd",
    3: "cf0faf7d1b195a5bb63e2a1d0cdb8e713bd060c90230a98ce99e86dbf5a69467",
    4: "d1d3f66d58919a905f5ea1eb1c573f66b2d1e7e29104e399164d9a360ec52e32",
    5: "29c01bc7ffc7d6a1302d340292c3338298dd4bb4cb107128c3ef991c5c4aeb0e",
    6: "d46ae663a8b6067a774bfbe0ddafb144c698dde94d290a409c75035ee4e52081",
    7: "0f40400037b28563bf433efdab1d29bc6798b90b54bb144ec25760e3ef6889e4",
    8: "139af3760d40f5b0aa0b97837ad332e8f82f8a281a9aa9d570d5f690ac3236ad",
}
EMBN = "model.embed_tokens"


def _emb_fixed_input(K):
    rng = np.random.default_rng(7000 + K)
    groups, R = 3, 9
    per = 1 + 16 * K
    tr = rng.integers(0, 65536, size=(R, groups * per), dtype=np.int64).astype(np.uint16)
    tr[:, 0::per] = rng.uniform(0.01, 0.11, size=(R, groups)).astype(np.float16).view(np.uint16)
    signs = rng.choice([-1.0, 1.0], size=(groups, 256)).astype(np.float16)
    return tr, signs


@pytest.mark.parametrize("K", range(1, 9))
def test_embedding_decode_fixed_sha256_and_reference(K):
    import hashlib
    tr, signs = _emb_fixed_input(K)
    v = E.decode_embedding_rows(tr, signs, K)
    assert v.dtype == np.float32 and v.shape == (9, 3 * 256)
    assert hashlib.sha256(v.astype("<f4").tobytes()).hexdigest() == EMB_DECODE_SHA256[K]
    # 状態はビットごとの定義と一致し、値は float64 の参照と float32 の丸めの範囲で一致する
    per = 1 + 16 * K
    for r, g in ((0, 0), (4, 1), (8, 2)):
        ring = tr[r, g * per:(g + 1) * per]
        assert E.embedding_states(ring[None, :], K)[0].tolist() == S.embedding_states_ref(ring, K)
    ref = S.embedding_decode_ref(tr[:2], signs, K)
    assert np.allclose(v[:2], ref, rtol=0, atol=1e-6 * np.abs(ref).max())


def test_embedding_width_to_k():
    assert E.embedding_k(873, 9) == 6 and E.embedding_k(17, 1) == 1 and E.embedding_k(129 * 2, 2) == 8
    for w, g in ((872, 9), (873, 0), (16, 1), (145, 1), (18, 1), (0, 1), (874, 2)):
        assert E.embedding_k(w, g) is None, (w, g)


def _emb_pair(tmp, rows=48, cols=512, K=4, noise=0.02, seed=0, full_dtype="F32", full=None, extra_quant=None,
              extra_full=None, signs=None, scale_word=None, linear=None, config=None, scale_words=None):
    """量子化側に埋め込みの表 (<EMBN>.trellis + .signs) を置いた組。full: フル精度側の表を差し替える。linear: 量子化側に
    足す線形層 {名前: S.make_module の葉} (フル精度側の名前は別に extra_full で渡す)。scale_word: 先頭の行の先頭の群の
    尺度の語。scale_words: {(行, 群): 尺度の語} (F16 のビット)。"""
    rng = np.random.default_rng(seed)
    t, W, Wp = S.make_embedding(rng, rows, cols, K)
    if signs is not None:
        t["signs"] = signs
    if scale_word is not None:
        t["trellis"] = t["trellis"].copy()
        t["trellis"][0, 0] = np.array([scale_word], np.uint16).view(np.int16)[0]
    if scale_words:
        t["trellis"] = t["trellis"].copy()
        for (r, g), w in scale_words.items():
            t["trellis"][r, g * (1 + 16 * K)] = np.array([w], np.uint16).view(np.int16)[0]
    X = W + rng.standard_normal(W.shape) * noise * float(np.sqrt((W ** 2).mean())) if full is None else full
    ft = {EMBN + ".weight": np.asarray(X, np.float32), "model.norm.weight": np.ones(64, np.float32)}
    for n, (a, _dt) in (extra_full or {}).items():
        ft[n] = a
    fd = {n: (extra_full or {}).get(n, (None, full_dtype))[1] for n in ft}
    fd["model.norm.weight"] = "F32"
    eq = {EMBN + ".trellis": (t["trellis"], "I16"), EMBN + ".signs": (t["signs"], "F16"), **(extra_quant or {})}
    f, q = _derived_files(tmp, {}, linear or {}, config=config, extra_quant=eq)
    S.write_st(os.path.join(f, "model.safetensors"), ft, fd)
    S.write_st(os.path.join(q, "model.safetensors"), *_quant_tensors(q, eq, linear, ft))
    return f, q, W, X


def _quant_tensors(q, eq, linear, ft):
    qt, qd = {}, {}
    for m, t in (linear or {}).items():
        for leaf, a in t.items():
            qt[f"{m}.{leaf}"] = a
            qd[f"{m}.{leaf}"] = {"trellis": "I16", "suh": "F16", "svh": "F16"}.get(leaf, "I32")
    qt["model.norm.weight"], qd["model.norm.weight"] = ft["model.norm.weight"], "F32"
    for n, (a, dt) in eq.items():
        qt[n], qd[n] = a, dt
    return qt, qd


def test_embedding_table_is_reconstructed_and_compared(tmp_path):
    """量子化された埋め込みの表を復元し、フル精度側の同名の表と比べる。型は EXL3_<K>bpw_mul1_embedding、欄は線形層と同じ。
    回転後の空間 (群ごとの WHT(signs · E)) は直交なので、詰め物が無ければ元の基底と同じスペクトル比になる。"""
    f, q, W, X = _emb_pair(tmp_path, noise=0.02)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    r = _row(res, EMBN + ".weight")
    assert r["kind"] == "exl3" and r["quant_tensor"] == EMBN + ".trellis" and "mapping" not in r
    assert r["quant_type"] == "EXL3_4bpw_mul1_embedding"
    sc = r["scheme"]
    assert sc["layout"] == "embedding_table" and sc["codebook"] == "mul1" and sc["bits_per_weight"] == 4
    assert sc["signs"] == EMBN + ".signs" and sc["groups"] == 2 and sc["group_width"] == 256
    assert sc["suh"] is None and sc["svh"] is None and "padded" not in sc
    st = r["stats"]
    ref = math_rel(W, X)
    assert abs(st["tensor_rel_error"] - ref) < 1e-4 * ref
    assert abs(st["rel_error_over_2_pow_minus_k"] - ref * 16) < 1e-3 * ref
    assert st["n_elements"] == 48 * 512 and "padding" not in st and st["blocks"] is None
    assert st["scale_vectors"]["signs"] == {"n_plus_one": int((S.make_embedding(np.random.default_rng(0), 48, 512, 4)[0]
                                                                   ["signs"] == 1).sum()),
                                            "n_minus_one": st["scale_vectors"]["signs"]["n_minus_one"], "n_other": 0}
    assert st["scale_vectors"]["ring_scale"]["n_zero"] == 0 and st["scale_vectors"]["ring_scale"]["min_abs"] > 0
    sp = r["spectral"]
    assert sp["computed"] and sp["basis"] == "rotated" and sp["shape"] == [48, 512]
    assert abs(sp["ratio"] - sp["original_basis"]["ratio"]) < 1e-5 * sp["ratio"]
    x = res["exl3"]
    assert x["by_type"]["EXL3_4bpw_mul1_embedding"]["n_tensors"] == 1 and x["n_unsupported"] == 0
    assert "n_embedding_signs_not_pm1" not in x
    c = x["compared"]
    assert (c["n_modules"], c["n_compared"], c["stored_elements"]) == (1, 1, 48 * 512)
    assert "n_modules_size_unknown" not in c
    assert res["verdict"] == "not_judged"
    p = rep["params"]["exl3"]
    assert p["not_read"] == E.NOT_READ and p["embedding_table"]["padding"] == E.EMB_PADDING_RULE
    assert set(p["embedding_table"]["not_applicable"]) == set(E.EMB_NOT_APPLICABLE)
    assert E.EMB_NOTE in rep["notes"]
    # 宣言: 型ごとの上限は当てるが pass にならない。超えれば fail。書いていない型は fail
    d = _decl(max_tensor_rel_error={"EXL3_4bpw_mul1_embedding": 0.5})
    res = _run(f, q, declaration=d)
    assert res["verdict"] == "not_judged" and "EXL3_4bpw_mul1_embedding" in \
        res["declaration_check"]["coverage"]["uncovered"]
    assert _run(f, q, declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1_embedding": 1e-4}))["verdict"] == "fail"
    assert _run(f, q, declaration=_decl(max_tensor_rel_error={"EXL3_4bpw_mul1": 0.5}))["verdict"] == "fail"


def math_rel(W, X):
    return float(np.sqrt(((W - X) ** 2).sum() / (X ** 2).sum()))


def test_embedding_exact_table_and_bf16_full_side(tmp_path):
    f, q, W, _ = _emb_pair(tmp_path, noise=0.0, K=6)
    r = _row(_run(f, q), EMBN + ".weight")
    assert r["quant_type"] == "EXL3_6bpw_mul1_embedding" and r["stats"]["tensor_rel_error"] < 1e-6
    f, q, W, X = _emb_pair(tmp_path / "bf16", noise=0.05, full_dtype="BF16")
    r = _row(_run(f, q), EMBN + ".weight")
    assert r["kind"] == "exl3" and abs(r["stats"]["tensor_rel_error"] - 0.05) < 0.01


def test_embedding_padded_columns_are_left_out_and_recorded(tmp_path):
    f, q, W, X = _emb_pair(tmp_path, cols=300, rows=32, noise=0.02)
    rep = run_quantstatic(f, q)
    r = _row(rep["results"], EMBN + ".weight")
    assert r["scheme"]["padded"] == {"columns": [300, 512]} and r["shape"] == [32, 300]
    pc = r["stats"]["padding"]
    assert pc["rule"] == E.EMB_PADDING_RULE and pc["columns"]["n_elements"] == 32 * 212
    assert abs(r["stats"]["tensor_rel_error"] - math_rel(W, X)) < 1e-4
    assert r["spectral"]["shape"] == [32, 512] and r["spectral"]["original_basis"]["shape"] == [32, 300]
    assert rep["results"]["findings"] == [] or all(x["kind"] != "exl3_output_padding_nonzero"
                                                    for x in rep["results"]["findings"])
    assert rep["results"]["exl3"]["n_padded"] == 1


@pytest.mark.parametrize("full_shape", [(48, 600), (47, 512), (48, 256)])
def test_embedding_shape_mismatch(tmp_path, full_shape):
    f, q, _, _ = _emb_pair(tmp_path, full=np.zeros(full_shape, np.float32) + 0.01)
    res = _run(f, q)
    r = _row(res, EMBN + ".weight")
    assert r["kind"] == "shape_mismatch"
    assert res["exl3"]["compared"]["not_compared_by_type"] == {"EXL3_4bpw_mul1_embedding": {"shape_mismatch": 1}}
    assert _run(f, q, declaration=_decl(allow_unsupported=True))["verdict"] == "not_judged"
    assert _run(f, q, declaration=_decl())["verdict"] == "fail"


@pytest.mark.parametrize("case", ["width", "signs_width", "signs_dtype", "trellis_3d", "with_suh", "zero_rows"])
def test_embedding_layouts_not_read(tmp_path, case):
    rng = np.random.default_rng(1)
    tr = rng.integers(0, 65536, size=(16, 2 * 65), dtype=np.int64).astype(np.uint16).view(np.int16)
    signs = np.ones((2, 256), np.float16)
    q = {EMBN + ".trellis": (tr, "I16"), EMBN + ".signs": (signs, "F16")}
    if case == "width":
        q[EMBN + ".trellis"] = (tr[:, :-1], "I16")
    elif case == "signs_width":
        q[EMBN + ".signs"] = (np.ones((2, 128), np.float16), "F16")
    elif case == "signs_dtype":
        q[EMBN + ".signs"] = (np.ones((2, 256), np.float32), "F32")
    elif case == "trellis_3d":
        q[EMBN + ".trellis"] = (tr.reshape(16, 2, 65), "I16")
    elif case == "with_suh":
        q[EMBN + ".suh"] = (np.ones(128, np.float16), "F16")
    elif case == "zero_rows":
        q[EMBN + ".trellis"] = (tr[:0], "I16")
    f, qq = _derived_files(tmp_path, {EMBN + ".weight": np.zeros((16, 512), np.float32) + 0.01,
                                      "model.norm.weight": np.ones(64, np.float32)}, {}, extra_quant=q)
    res = _run(f, qq)
    r = _row(res, EMBN + ".weight")
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "embedding_layout", r
    assert "quantized embedding table" in r["reason"] and "stats" not in r
    assert res["exl3"]["unsupported_by_code"] == {"embedding_layout": 1}


def test_embedding_nonfinite_scale_is_unsupported_and_fails(tmp_path):
    f, q, _, _ = _emb_pair(tmp_path, scale_word=0x7C00)          # F16 の +inf
    res = _run(f, q)
    r = _row(res, EMBN + ".weight")
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "nonfinite"
    assert r["quant_side_nonfinite"]["n_nan"] + r["quant_side_nonfinite"]["n_inf"] > 0
    res = _run(f, q, declaration=_decl(max_tensor_rel_error=0.5, allow_unsupported=True))
    assert res["verdict"] == "fail" and "quant_side_finite" in _failed(res)


def test_embedding_signs_not_pm1_have_no_rotated_basis(tmp_path):
    signs = S.make_embedding(np.random.default_rng(0), 48, 512, 4)[0]["signs"].copy()
    signs[1, 7] = 0.5
    f, q, _, _ = _emb_pair(tmp_path, signs=signs)
    r = _row(_run(f, q), EMBN + ".weight")
    assert r["kind"] == "exl3" and r["stats"]["scale_vectors"]["signs"]["n_other"] == 1
    assert r["spectral"] == {"computed": False, "reason": "rotated basis not available: the signs are not all +1 / -1"}


def test_embedding_and_tied_output_layer_are_two_rows(tmp_path):
    """設定が結ぶと宣言し、量子化側に出力層 lm_head (線形層、規則 tied_embedding) と埋め込みの表 (同名) の両方があるとき:
    どちらも同じフル精度側の埋め込みと比べる別の行になり、対応しなかった名前は 0。"""
    rng = np.random.default_rng(5)
    t, W, Wp = S.make_embedding(rng, 256, 128, 4)
    lt, LW, _ = S.make_module(rng, 128, 256, 4, "mul1")
    f, q, _, X = _emb_pair(tmp_path, rows=256, cols=128, linear={"lm_head": lt}, config=TIE, noise=0.01)
    res = _run(f, q)
    r_emb = _row(res, EMBN + ".weight")
    r_head = _row(res, EMBN + ".weight[tied:lm_head]")
    assert r_emb["quant_type"] == "EXL3_4bpw_mul1_embedding" and "mapping" not in r_emb
    assert r_head["quant_type"] == "EXL3_4bpw_mul1" and r_head["mapping"]["rule"] == "tied_embedding"
    assert r_emb["stats"]["tensor_rel_error"] < 0.05
    assert res["mapping"]["unmatched_full"]["count"] == 0 and res["mapping"]["unmatched_quant"]["count"] == 0
    assert res["exl3"]["compared"]["n_compared"] == 2


def test_linear_only_params_have_the_one_not_read_text(tmp_path):
    """埋め込みの表の無い入力では、params.exl3 に embedding_table を足さず、表の注記も足さない。not_read は表のある入力と
    同じ 1 通りの文。"""
    f, q, _ = S.write_pair(tmp_path, {"model.layers.0.mlp.up_proj": (128, 128, 4, "mul1")}, noise=0.02)
    rep = run_quantstatic(f, q)
    p = rep["params"]["exl3"]
    assert "embedding_table" not in p and p["not_read"] == E.NOT_READ
    assert E.EMB_NOTE not in rep["notes"]


def test_embedding_results_identical_across_workers(tmp_path):
    f, q, _, _ = _emb_pair(tmp_path, rows=40, cols=300)
    a = json.dumps(run_quantstatic(f, q, workers=1)["results"], sort_keys=True)
    b = json.dumps(run_quantstatic(f, q, workers=3)["results"], sort_keys=True)
    assert a == b


# --------------------------------------------------------------------------- 表を含むレポートの文 (量子化側に読める表があるとき)

LIN = f"{L}.mlp.up_proj"


def _lin_and_table(tmp, table_full_shape=(48, 512), extra_quant=None):
    """量子化側に線形層 1 本と読める埋め込みの表 (48 行 × 2 群、K = 4) を置いた組。table_full_shape: フル精度側の表の形
    (合わなければ表は形の不一致の行になる)。"""
    t = S.make_embedding(np.random.default_rng(11), 48, 512, 4)[0]
    eq = {EMBN + ".trellis": (t["trellis"], "I16"), EMBN + ".signs": (t["signs"], "F16"), **(extra_quant or {})}
    f, q, _ = S.write_pair(tmp, {LIN: (128, 128, 4, "mul1")}, noise=0.02, extra_quant=eq,
                           extra_full={EMBN + ".weight": (np.full(table_full_shape, 0.01, np.float32), "F32")})
    return f, q


def _assert_table_texts(rep):
    """params・notes・results.exl3.compared・mapping.exl3 の文が、どれも表のある入力の文になっている。"""
    res, p = rep["results"], rep["params"]["exl3"]
    assert p["not_read"] == E.NOT_READ and p["embedding_table"]["checked"] == E.EMB_PARAMS["checked"]
    assert "(EXL3_<K>bpw_mul1_embedding for quantized embedding tables)" in p["judgement"]
    assert E.EMB_NOTE in rep["notes"]
    c = res["exl3"]["compared"]
    assert c["rule"] == E.COMPARED_RULE and c["n_embedding_tables"] == 1
    assert c["stored_elements"] == 128 * 128 + 48 * 512 and "n_modules_size_unknown" not in c
    assert "or with <module>.signs for a quantized embedding table" in res["mapping"]["exl3"]["rule"]
    # 同じレポートの被覆にも表の型が出る (文と食い違わない)
    return c


def test_table_texts_when_the_table_is_a_shape_mismatch(tmp_path):
    """表が形の不一致の行になっても (測った行に表が無くても)、表のある入力の文になる。"""
    f, q = _lin_and_table(tmp_path, table_full_shape=(40, 512))
    rep = run_quantstatic(f, q, declaration=_decl(allow_unsupported=True, max_tensor_rel_error=0.9))
    res = rep["results"]
    assert _row(res, EMBN + ".weight")["kind"] == "shape_mismatch"
    assert not any((r.get("scheme") or {}).get("layout") == "embedding_table" for r in res["rows"])
    c = _assert_table_texts(rep)
    assert c["not_compared_by_type"] == {"EXL3_4bpw_mul1_embedding": {"shape_mismatch": 1}}
    assert "EXL3_4bpw_mul1_embedding" in res["declaration_check"]["coverage"]["uncovered"]


def test_table_texts_when_the_table_is_not_selected(tmp_path):
    """--names で表を外しても、表のある入力の文になる (比べた割合の要素数に表が入るのと合う)。"""
    f, q = _lin_and_table(tmp_path)
    rep = run_quantstatic(f, q, names=[LIN + ".weight"])
    res = rep["results"]
    assert [r["tensor"] for r in res["rows"] if (r.get("scheme") or {}).get("format") == "exl3"] == [LIN + ".weight"]
    c = _assert_table_texts(rep)
    assert (c["n_compared"], c["n_not_selected"], c["stored_elements_compared"]) == (1, 1, 128 * 128)
    note = next(n for n in res["verdict_notes"] if n.startswith("EXL3: "))
    assert "1 of 2 EXL3 module(s) were compared" in note


def test_table_texts_for_a_module_of_unknown_size_next_to_a_table(tmp_path):
    """読める表と並んで、配置の読めない表 (大きさが分からない) があるとき: 画面の注記は「量子化された埋め込み」と言わない。"""
    rng = np.random.default_rng(3)
    bad = rng.integers(0, 65536, size=(16, 2 * 65), dtype=np.int64).astype(np.uint16).view(np.int16)
    xq = {"model.bad.trellis": (bad, "I16"), "model.bad.signs": (np.ones((2, 256), np.float16), "F16"),
          "model.bad.suh": (np.ones(128, np.float16), "F16")}
    t = S.make_embedding(np.random.default_rng(11), 48, 512, 4)[0]
    eq = {EMBN + ".trellis": (t["trellis"], "I16"), EMBN + ".signs": (t["signs"], "F16"), **xq}
    f, q, _ = S.write_pair(tmp_path, {LIN: (128, 128, 4, "mul1")}, noise=0.02, extra_quant=eq,
                           extra_full={EMBN + ".weight": (np.full((48, 512), 0.01, np.float32), "F32"),
                                       "model.bad.weight": (np.full((16, 512), 0.01, np.float32), "F32")})
    res = _run(f, q)
    c = res["exl3"]["compared"]
    assert c["rule"] == E.COMPARED_RULE and c["n_modules_size_unknown"] == 1 and c["n_embedding_tables"] == 1
    note = next(n for n in res["verdict_notes"] if n.startswith("EXL3: "))
    assert "(a trellis that is neither a linear layer nor a readable embedding table) are not in these element " \
           "counts" in note and "(quantized embeddings)" not in note


@pytest.mark.parametrize("case", ["shape_mismatch", "not_selected"])
def test_table_only_input_without_exl3_rows_still_has_the_table_texts(tmp_path, case):
    """量子化側の EXL3 のモジュールが表だけで、それが形の不一致の行になるか names= で外れて EXL3 の行が 1 本も無いときも、
    params.exl3 (表の文) と notes の表の文が出る (compared.rule と画面の注記がそれを指す)。"""
    if case == "shape_mismatch":
        f, q, _, _ = _emb_pair(tmp_path, full=np.zeros((48, 600), np.float32) + 0.01)
        rep = run_quantstatic(f, q)
    else:
        f, q, _, _ = _emb_pair(tmp_path)
        rep = run_quantstatic(f, q, names=["model.norm.weight"])
    rows = [r for r in rep["results"]["rows"] if (r.get("scheme") or {}).get("format") == "exl3"]
    assert rows == []
    assert rep["results"]["exl3"]["compared"]["rule"] == E.COMPARED_RULE
    p = rep["params"]["exl3"]
    assert "EXL3_<K>bpw_mul1_embedding" in p["judgement"] and p["not_read"] == E.NOT_READ
    assert p["embedding_table"]["metrics"] == E.EMB_PARAMS["metrics"]
    assert E.EMB_NOTE in rep["notes"]
    note = next(n for n in rep["results"]["verdict_notes"] if n.startswith("EXL3: "))
    assert "params.exl3.judgement" in note


def test_exl3_texts_are_one_wording_with_or_without_tables(tmp_path):
    """EXL3 の説明の文 (compared.rule・mapping.exl3.rule・params.exl3 の judgement と not_read) は、読める埋め込みの表の
    有無で変わらない 1 通りの文。表の無い入力に n_embedding_tables・embedding_table・表の注記は出ず、文はそれらを
    「あるとき」として指す。"""
    f, q, _ = S.write_pair(tmp_path / "lin", {LIN: (128, 128, 4, "mul1")}, noise=0.02)
    lin = run_quantstatic(f, q)
    f2, q2 = _lin_and_table(tmp_path / "tab")
    tab = run_quantstatic(f2, q2)
    for rep in (lin, tab):
        assert rep["results"]["exl3"]["compared"]["rule"] == E.COMPARED_RULE
        assert rep["params"]["exl3"]["not_read"] == E.NOT_READ
    assert lin["results"]["mapping"]["exl3"]["rule"] == tab["results"]["mapping"]["exl3"]["rule"]
    assert lin["params"]["exl3"]["judgement"] == tab["params"]["exl3"]["judgement"]
    c = lin["results"]["exl3"]["compared"]
    assert "n_embedding_tables" not in c and "embedding_table" not in lin["params"]["exl3"]
    assert "n_embedding_signs_not_pm1" not in lin["results"]["exl3"]
    assert "(n_embedding_tables, given only when there is at least one, is the number of readable tables)" in E.COMPARED_RULE
    assert "in params.exl3.embedding_table when the quantized side has a readable table" in E.NOT_READ
    # 表を読むので、レポートのどの文も「量子化された埋め込みは読まない」とは言わない
    for rep in (lin, tab):
        assert "quantized embeddings" not in json.dumps(rep)


# --------------------------------------------------------------------------- 行のかたまりの境と尺度の読み位置

def test_embedding_chunk_boundaries_and_ring_scale_positions(tmp_path, monkeypatch):
    """かたまりの行数を小さくして (16 行、表は 40 行で端数あり) 回しても、既定のときとレポートが同じで (詰めた列の 2 乗和は
    かたまりごとに足すので、その rms の末尾の桁だけは足す順で変わりうる)、相対誤差は参照と合う。輪の尺度の統計は、各群の
    先頭の語 (F16) の範囲と一致する。"""
    rows, cols, K = 40, 300, 4
    f, q, W, X = _emb_pair(tmp_path, rows=rows, cols=cols, K=K, noise=0.02)
    base = run_quantstatic(f, q)["results"]
    assert E.EMB_CHUNK_ROWS > rows
    monkeypatch.setattr(E, "EMB_CHUNK_ROWS", 16)
    small = run_quantstatic(f, q)["results"]

    def pop_pad_rms(res):
        pc = _row(res, EMBN + ".weight")["stats"]["padding"]["columns"]
        return [pc.pop("rms"), pc.pop("rms_over_rms_error")]
    assert np.allclose(pop_pad_rms(small), pop_pad_rms(base), rtol=1e-12, atol=0)
    assert json.dumps(small, sort_keys=True) == json.dumps(base, sort_keys=True)
    r = _row(small, EMBN + ".weight")
    ref = math_rel(W, X)
    assert abs(r["stats"]["tensor_rel_error"] - ref) < 1e-4 * ref
    t = S.make_embedding(np.random.default_rng(0), rows, cols, K)[0]     # _emb_pair と同じ乱数の最初の表
    groups, per = 2, 1 + 16 * K
    sc = np.abs(t["trellis"].view(np.uint16).reshape(rows, groups, per)[:, :, 0].copy().view(np.float16)
                .astype(np.float64))
    rs = r["stats"]["scale_vectors"]["ring_scale"]
    assert rs == {"min_abs": float(sc.min()), "max_abs": float(sc.max()), "n_zero": 0, "n_nonfinite": 0}


def test_embedding_nonfinite_scales_beyond_the_first_row_and_chunk(tmp_path, monkeypatch):
    """有限でない尺度を先頭以外の行・先頭以外のかたまりに置く (NaN を 3 行目の群 0 と 20 行目の群 1、+inf を 37 行目の群 1。
    かたまりは 16 行で、表は 40 行)。未対応 nonfinite になり、quant_side_nonfinite の本数は既定のかたまりのときと同じで、
    合計は 3 群 × 256 列、NaN は少なくとも NaN の尺度の 2 群ぶん。宣言ありなら quant_side_finite で fail。"""
    rows, K = 40, 4
    words = {(3, 0): 0x7E00, (20, 1): 0x7E00, (37, 1): 0x7C00}      # F16 の NaN・NaN・+inf
    f, q, _, _ = _emb_pair(tmp_path, rows=rows, cols=512, K=K, scale_words=words)
    assert E.EMB_CHUNK_ROWS > rows
    base = _row(_run(f, q), EMBN + ".weight")
    monkeypatch.setattr(E, "EMB_CHUNK_ROWS", 16)
    res = _run(f, q)
    r = _row(res, EMBN + ".weight")
    for x in (base, r):
        assert x["kind"] == "unsupported" and x["scheme"]["unsupported_code"] == "nonfinite"
        assert "768 reconstructed value(s) are not finite" in x["reason"]
    nf = r["quant_side_nonfinite"]
    assert nf == base["quant_side_nonfinite"]
    assert nf["n_nan"] + nf["n_inf"] == 3 * 256 and nf["n_nan"] >= 2 * 256
    res = _run(f, q, declaration=_decl(max_tensor_rel_error=0.5, allow_unsupported=True))
    assert res["verdict"] == "fail" and QUANT_FINITE_RULE in _failed(res)


def test_embedding_zero_ring_scales_are_summed_over_chunks(tmp_path, monkeypatch):
    """尺度 0 の群を別のかたまり (5 行目の群 0、30 行目の群 1) に置くと、かたまりが 16 行でも ring_scale.n_zero は 2 で、
    既定のかたまりのときと同じ。"""
    f, q, _, _ = _emb_pair(tmp_path, rows=40, cols=512, K=4, scale_words={(5, 0): 0x0000, (30, 1): 0x8000})
    base = _row(_run(f, q), EMBN + ".weight")["stats"]["scale_vectors"]["ring_scale"]
    monkeypatch.setattr(E, "EMB_CHUNK_ROWS", 16)
    rs = _row(_run(f, q), EMBN + ".weight")["stats"]["scale_vectors"]["ring_scale"]
    assert rs["n_zero"] == 2 and rs["n_nonfinite"] == 0 and rs == base


def test_embedding_rms_error_rotated_uses_the_padded_width(tmp_path):
    """符号が ±1 なら回転は行の中の直交変換で、詰めた列の誤差は 0 なので、rms_error_rotated = rms_error × √(列 / 幅)。"""
    f, q, _, _ = _emb_pair(tmp_path, rows=32, cols=300, K=4, noise=0.02)
    r = _row(_run(f, q), EMBN + ".weight")
    assert r["spectral"]["shape"] == [32, 512]
    want = r["stats"]["rms_error"] * math.sqrt(300 / 512)
    assert abs(r["spectral"]["rms_error_rotated"] - want) < 1e-5 * want


# --------------------------------------------------------------------------- ±1 でない符号の注記と、有限でない値の警告

def test_embedding_signs_not_pm1_are_noted(tmp_path):
    signs = S.make_embedding(np.random.default_rng(0), 48, 512, 4)[0]["signs"].copy()
    signs[0, 3] = 0.0
    signs[1, 7] = 2.0
    f, q, _, _ = _emb_pair(tmp_path, signs=signs)
    res = _run(f, q)
    assert _row(res, EMBN + ".weight")["stats"]["scale_vectors"]["signs"]["n_other"] == 2
    assert res["exl3"]["n_embedding_signs_not_pm1"] == 1
    note = next(n for n in res["verdict_notes"] if n.startswith("EXL3: "))
    assert "1 quantized embedding table(s) have signs other than +1 / -1" in note
    assert "no spectral ratio is recorded for them (neither in the rotated basis nor in the original basis), and a " \
           "declared spectral_ratio_max fails for them as not evaluable" in note
    sp = _row(res, EMBN + ".weight")["spectral"]
    assert sp["computed"] is False and "original_basis" not in sp
    assert res["findings"] == []            # ±1 でない符号は注記と件数だけで、所見には足さない
    res = _run(f, q, declaration=_decl(spectral_ratio_max=4.0, allow_unsupported=True))
    assert res["verdict"] == "fail" and _failed(res) == ["spectral_ratio_max"]
    assert _run(f, q, declaration=_decl(allow_unsupported=True))["verdict"] == "not_judged"


def test_nonfinite_reconstruction_emits_no_numpy_warning(tmp_path):
    """有限でない尺度・suh で、表の経路も線形層の経路も numpy の警告を出さない (未対応 nonfinite と規則の fail はそのまま)。"""
    import warnings
    f1, q1, _, _ = _emb_pair(tmp_path / "emb", scale_word=0x7C00)
    rng = np.random.default_rng(5)
    t, W, _ = S.make_module(rng, 128, 128, 4, "mul1")
    t["suh"] = t["suh"].copy()
    t["suh"][3] = np.inf
    t["svh"] = t["svh"].copy()
    t["svh"][5] = -np.inf
    f2, q2 = _module_files(tmp_path / "lin", LIN, t, W)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for f, q, name in ((f1, q1, EMBN + ".weight"), (f2, q2, LIN + ".weight")):
            res = _run(f, q, declaration=_decl(allow_unsupported=True, allow_unmatched=True))
            r = _row(res, name)
            assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "nonfinite"
            assert res["verdict"] == "fail" and QUANT_FINITE_RULE in _failed(res)
