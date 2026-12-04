import itertools

import numpy as np
import pytest

from _synth import bf16_round
from kbi.core import direction, svd


def _base(m=128, n=512, seed=0):
    rng = np.random.default_rng(seed)
    return bf16_round(rng.standard_normal((m, n)).astype(np.float32) * 0.05), rng


def _unit(rng, k):
    r = rng.standard_normal(k)
    return r / np.linalg.norm(r)


def _abliterate(W, r, lam, extra=None):
    W64 = W.astype(np.float64)
    D = W64 - lam * np.outer(r, r @ W64)
    if extra is not None:
        D = D + extra
    return bf16_round(D.astype(np.float32))


def _run(W, D, K=1, side="out", fit_model="projection"):
    spec = svd.spectral(W, D, n_vectors=max(K, 2))
    return spec, direction.tensor_direction(W, D, spec.sigma_topk[:K], spec.U_top[:, :K],
                                            spec.V_top[:, :K], side=side, fit_model=fit_model)


def test_recovers_lambda_and_residual_at_floor():
    W, rng = _base()
    r = _unit(rng, W.shape[0])
    D = _abliterate(W, r, 1.5)
    spec, d = _run(W, D)
    assert spec.rank99 == 1 and d["n_components"] == 1
    c = d["components"][0]
    assert c["q"] < 0 and c["action"] == "remove"
    assert c["lambda"] == pytest.approx(1.5, abs=2e-3)
    assert c["proj_cos"] == pytest.approx(-1.0, abs=1e-4)
    assert abs(spec.u1 @ r) == pytest.approx(1.0, abs=1e-5)
    # 説明のつかない変更は無い: 適合残差は bf16 の丸め床と同程度
    assert 0.7 < d["floor_ratio"] < 1.4
    # 近似式の期待値も実測の床と同じ桁
    assert 0.5 < d["floor_rel_expected_approx"] / d["floor_rel"] < 2.0


def test_input_side_model():
    W, rng = _base(256, 96, seed=1)
    v = _unit(rng, W.shape[1])
    W64 = W.astype(np.float64)
    D = bf16_round((W64 - 0.8 * np.outer(W64 @ v, v)).astype(np.float32))
    spec, d = _run(W, D, side="in")
    c = d["components"][0]
    assert c["q"] < 0 and c["lambda"] == pytest.approx(0.8, abs=2e-3)
    assert 0.7 < d["floor_ratio"] < 1.4


def test_all_metrics_invariant_under_sign_flips():
    W, rng = _base(seed=2)
    r1, r2 = _unit(rng, W.shape[0]), _unit(rng, W.shape[0])
    D = _abliterate(W, r1, 1.5) + bf16_round(
        (0.3 * np.outer(r2, r2 @ W.astype(np.float64))).astype(np.float32))
    spec = svd.spectral(W, D, n_vectors=3)
    U, V, s = spec.U_top[:, :3], spec.V_top[:, :3], spec.sigma_topk[:3]
    ref = direction.tensor_direction(W, D, s, U, V)
    for flips in itertools.product([1.0, -1.0], repeat=3):
        f = np.asarray(flips)
        got = direction.tensor_direction(W, D, s, U * f, V * f)
        assert got == ref, flips              # 完全一致 (符号反転は浮動小数でも厳密)
    # 入力側モデルでも同じ
    ref_in = direction.tensor_direction(W, D, s, U, V, side="in")
    assert direction.tensor_direction(W, D, s, -U, -V, side="in") == ref_in


def test_extra_rank1_edit_exceeds_floor():
    """abliteration と同じテンソルに rank-1 の追加編集 (ROME 型、射影除去ではない) を重ねる。
    スペクトル統計だけなら「rank-1 (rank99 = 1、top1 > 0.99)」で宣言どおりに見えるが、
    除去モデルの適合残差は丸め床を明確に超える。"""
    W, rng = _base(seed=3)
    r = _unit(rng, W.shape[0])
    a, b = _unit(rng, W.shape[0]), _unit(rng, W.shape[1])
    wn = np.linalg.norm(W.astype(np.float64))
    E = 0.005 * wn * np.outer(a, b)                       # ‖E‖ = 0.5% ‖W‖ (床の約 4 倍)
    clean = _run(W, _abliterate(W, r, 1.5))[1]
    spec, dirty = _run(W, _abliterate(W, r, 1.5, extra=E))
    assert clean["floor_ratio"] < 1.4
    st = spec.stats()
    assert st["rank99"] == 1 and st["top1_energy"] > 0.99      # 低ランク性だけ見ると見逃す
    assert dirty["floor_ratio"] > 3.0

    # 追加編集を大きくして rank-2 になる場合: 第 2 成分まで当てはめても (K = 2、λ_ls)、
    # 第 2 成分は射影除去の形をしておらず、残差は床を超えたまま
    spec2, dirty2 = _run(W, _abliterate(W, r, 1.5, extra=E * 10), K=2)
    assert spec2.rank99 >= 2 and dirty2["n_components"] == 2
    assert dirty2["components"][1]["fit_coef_rule"] == "lambda_ls"
    assert abs(dirty2["components"][1]["proj_cos"]) < 0.5
    assert dirty2["floor_ratio"] > 3.0


def test_axis_agreement_ignores_sign():
    rng = np.random.default_rng(4)
    r = _unit(rng, 64)
    vecs = {f"L{i}": (1 if i % 2 else -1) * (r + 1e-7 * rng.standard_normal(64)) for i in range(6)}
    vecs["other"] = _unit(rng, 64)
    g = direction.axis_agreement(vecs, threshold=0.9999)["groups"][0]
    assert g["n_vectors"] == 7 and g["n_pairs"] == 21
    assert g["n_pairs_below_threshold"] == 6
    assert {g["worst_pairs"][0]["a"], g["worst_pairs"][0]["b"]} & {"other"}
    sub = direction.axis_agreement({k: v for k, v in vecs.items() if k != "other"})["groups"][0]
    assert sub["abs_cos_min"] > 0.99999


def test_round_to_bf16_matches_reference():
    x = np.random.default_rng(5).standard_normal(10000) * 3
    np.testing.assert_array_equal(direction.round_to_bf16(x), bf16_round(x.astype(np.float32)))


def test_spectral_ratio_clean_abliteration_near_one():
    """(i) abliteration 型の更新だけなら、残差のスペクトル比は 1 前後。"""
    W, rng = _base(256, 1024, seed=11)
    r = _unit(rng, W.shape[0])
    _, d = _run(W, _abliterate(W, r, 1.5))
    rs = d["residual_spectral"]
    assert rs["model"] == "projection" and len(rs["residual_sigma_top"]) == 3
    assert 0.8 < rs["ratio"] < 1.25, rs
    assert d["residual_spectral_ratio"] == rs["ratio"]
    assert 0.9 < d["floor_ratio"] < 1.1


def test_spectral_ratio_catches_small_rank1_edit():
    """(ii) フロベニウス比をほとんど動かさない小さな rank-1 編集: floor_ratio < 1.05 のまま、
    スペクトル比は明確に上がる。"""
    W, rng = _base(256, 1024, seed=12)
    r = _unit(rng, W.shape[0])
    clean = _run(W, _abliterate(W, r, 1.5))[1]
    a, b = _unit(rng, W.shape[0]), _unit(rng, W.shape[1])
    noise_fro = clean["floor_rel"] * clean["base_fro_norm"]          # ‖N‖_F
    E = 0.25 * noise_fro * np.outer(a, b)                               # ‖E‖ = ‖N‖_F の 1/4
    _, dirty = _run(W, _abliterate(W, r, 1.5, extra=E))
    assert dirty["floor_ratio"] < 1.05
    assert dirty["floor_ratio"] - clean["floor_ratio"] < 0.04
    assert dirty["residual_spectral_ratio"] > 2.0
    assert dirty["residual_spectral_ratio"] > 1.8 * clean["residual_spectral_ratio"]


def test_no_declaration_large_rank99_stays_k1_and_finite():
    """(iii) 宣言なし (K = 1)・rank99 が大きい入力 (ΔW が丸め誤差並みの広帯域成分を含む) でも、
    雑音成分に λ を当てないので発散しない。"""
    W, rng = _base(256, 1024, seed=13)
    r = _unit(rng, W.shape[0])
    W64 = W.astype(np.float64)
    # 小さな除去 + 要素ごとの広帯域の揺らぎ (要素の大きさに比例。bf16 の 1 ulp 程度)
    jitter = W64 * rng.standard_normal(W.shape) * 2.0 ** -10
    D = bf16_round((W64 - 0.02 * np.outer(r, r @ W64) + jitter).astype(np.float32))
    spec = svd.spectral(W, D, n_vectors=8)
    assert spec.rank99 > 50
    from kbi.checks.shape import _analyze_2d
    st, d, (U, V) = _analyze_2d(W, D, "out", "numpy", "cuda:0", 8, 1, "projection")
    assert d["n_components"] == 1 and U.shape[1] == 1
    for k in ("floor_rel", "floor_ratio", "residual_spectral_ratio", "fit_residual_rel"):
        assert d[k] is not None and np.isfinite(d[k]), k
    assert 0.01 < d["components"][0]["lambda"] < 0.03                # 真値 0.02
    # 床は真のモデル (W − 0.02·r rᵀW) を丸め直した誤差と同程度で、膨らんでいない
    # (λ が小さいとモデルの重みが bf16 の格子から少ししか動かないので、一様丸めの近似式より小さい)
    Wt = W64 - 0.02 * np.outer(r, r @ W64)
    true_floor = np.linalg.norm(bf16_round(Wt.astype(np.float32)).astype(np.float64) - Wt) \
        / np.linalg.norm(W64)
    assert 0.5 * true_floor < d["floor_rel"] < 1.25 * true_floor
    assert d["floor_rel"] < d["floor_rel_expected_approx"]
    assert d["floor_ratio"] < 2.0 and d["residual_spectral_ratio"] < 2.0
    # K を大きく取っても、第 2 成分以降は λ_ls で当てはめるので床・比は K = 1 とほぼ同じ
    d8 = direction.tensor_direction(W, D, spec.sigma_topk[:8], spec.U_top, spec.V_top)
    assert all(c["fit_coef_rule"] == "lambda_ls" for c in d8["components"][1:])
    assert d8["floor_rel"] == pytest.approx(d["floor_rel"], rel=0.02)
    assert d8["floor_ratio"] <= d["floor_ratio"] * 1.001


def test_row_norm_preserving_variant():
    """行ノルム保存型の除去: 素の射影モデルでは床を超えるが、rownorm モデルなら床に収まる。"""
    W, rng = _base(256, 1024, seed=7)
    # 実物 (wangzhang) と同様に、少数の行だけ行ノルムが大きく変わる方向 (尖った r) にする
    r = 0.05 * rng.standard_normal(W.shape[0])
    r[:3] += [0.3, -0.2, 0.15]                 # 行ノルムの変化は最大 5% 程度 (実物 wangzhang は 3%)
    r /= np.linalg.norm(r)
    W64 = W.astype(np.float64)
    P = W64 - 1.5 * np.outer(r, r @ W64)
    P *= (np.linalg.norm(W64, axis=1) / np.linalg.norm(P, axis=1))[:, None]
    D = bf16_round(P.astype(np.float32))
    _, d = _run(W, D)
    rn = d["row_norm"]
    assert rn["deriv_vs_base_max_abs_change"] < 0.01          # 派生は行ノルムを保存している
    assert rn["model_vs_base_max_abs_change"] > 0.03          # 素の射影は行ノルムを変える
    assert d["floor_ratio"] > 2.0
    assert 0.7 < rn["floor_ratio_rownorm"] < 1.4
    # 素の射影の派生では逆に rownorm モデルの方が悪い
    _, d0 = _run(W, _abliterate(W, r, 1.5))
    assert 0.7 < d0["floor_ratio"] < 1.4
    assert d0["row_norm"]["floor_ratio_rownorm"] > d0["floor_ratio"]
