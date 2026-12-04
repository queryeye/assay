import numpy as np
import pytest

from _synth import bf16_round
from kbi.core import svd


def _ref(W, D, k=8):
    dW = (D.astype(np.float32) - W.astype(np.float32)).astype(np.float64)
    U, s, Vt = np.linalg.svd(dW, full_matrices=False)
    e = s ** 2
    tot = float((dW ** 2).sum())
    r99 = int(np.searchsorted(np.cumsum(e), 0.99 * tot)) + 1
    return dict(s=s, U=U, Vt=Vt, tot=tot, rel=np.sqrt(tot) / np.linalg.norm(W.astype(np.float64)),
                top1=e[0] / tot, top1k=e[0] / e[:k].sum(), r99=r99)


@pytest.mark.parametrize("shape", [(40, 90), (90, 40), (64, 64)])
def test_numpy_path_matches_full_svd(shape):
    rng = np.random.default_rng(0)
    W = bf16_round(rng.standard_normal(shape).astype(np.float32) * 0.05)
    u = rng.standard_normal(shape[0]); v = rng.standard_normal(shape[1])
    D = bf16_round(W + 0.02 * np.outer(u, v).astype(np.float32)
                   + 1e-3 * rng.standard_normal(shape).astype(np.float32))
    res = svd.spectral(W, D, topk=8, method="numpy")
    st = res.stats()
    ref = _ref(W, D)
    np.testing.assert_allclose(st["sigma_topk"], ref["s"][:8], rtol=1e-9, atol=1e-12)
    assert st["rel_norm"] == pytest.approx(ref["rel"], rel=1e-12)
    assert st["top1_energy"] == pytest.approx(ref["top1"], rel=1e-9)
    assert st["top1_over_topk"] == pytest.approx(ref["top1k"], rel=1e-9)
    assert st["sigma2_over_sigma1"] == pytest.approx(ref["s"][1] / ref["s"][0], rel=1e-9)
    assert st["rank99"] == ref["r99"]
    assert st["n_singular"] == min(shape)
    assert st["gram_side"] == ("out" if shape[0] <= shape[1] else "in")
    # u1 / v1 は参照の第 1 特異ベクトルと符号を除いて一致し、σ1 u1 v1ᵀ が ΔW の rank-1 近似
    assert abs(res.u1 @ ref["U"][:, 0]) == pytest.approx(1.0, abs=1e-9)
    assert abs(res.v1 @ ref["Vt"][0]) == pytest.approx(1.0, abs=1e-9)
    dW = (D.astype(np.float64) - W.astype(np.float64))
    assert res.u1 @ dW @ res.v1 == pytest.approx(res.sigma1, rel=1e-9)   # 正の σ1 を再現する向き


def test_top1_energy_uses_full_spectrum_denominator():
    rng = np.random.default_rng(3)
    W = rng.standard_normal((50, 120)).astype(np.float32)
    D = W + rng.standard_normal((50, 120)).astype(np.float32) * 0.1      # 平坦なスペクトル
    st = svd.spectral(W, D, topk=8).stats()
    assert st["top1_energy"] < st["top1_over_topk"]                      # 分母が違えば値も違う
    assert st["topk_energy"] + st["tail_energy"] == pytest.approx(1.0)
    assert st["rank99"] > 8


def test_sign_normalization_is_deterministic_and_record_only():
    rng = np.random.default_rng(4)
    W = rng.standard_normal((30, 70)).astype(np.float32)
    dW = (np.outer(rng.standard_normal(30), rng.standard_normal(70))
          + 0.05 * rng.standard_normal((30, 70))).astype(np.float32)
    a = svd.spectral(W, W + dW)
    b = svd.spectral(W, W - dW)                    # ΔW の符号を反転
    assert a.u1[a.u1_anchor] > 0 and b.u1[b.u1_anchor] > 0
    np.testing.assert_allclose(a.u1, b.u1, atol=1e-6)    # u1 は同じ向きに正規化される
    np.testing.assert_allclose(a.v1, -b.v1, atol=1e-6)   # 符号は v1 側に移る
    sa, sb = a.stats(), b.stats()
    for k in ("rel_norm", "sigma1", "sigma2_over_sigma1", "top1_energy", "rank99"):
        assert sa[k] == pytest.approx(sb[k], rel=1e-6)   # W±dW の float32 丸めの分だけ揺れる
    # 正規化は (u1, v1) の同時反転なので、σ1 u1 v1ᵀ は ΔW の主成分のまま
    approx = a.sigma1 * np.outer(a.u1, a.v1)
    U, S, Vt = np.linalg.svd(dW.astype(np.float64))
    assert np.linalg.norm(approx - S[0] * np.outer(U[:, 0], Vt[0])) / S[0] < 1e-5


def test_abliteration_shaped_delta_recovers_direction():
    """W' = W − λ r rᵀ W なら u1 = ±r、q = u1ᵀ W v1 < 0、−σ1/q ≈ λ (direction.py の入力として使えること)。"""
    rng = np.random.default_rng(5)
    m, n, lam = 48, 160, 1.5
    W = rng.standard_normal((m, n)) * 0.05
    r = rng.standard_normal(m); r /= np.linalg.norm(r)
    D = W - lam * np.outer(r, r) @ W
    res = svd.spectral(W.astype(np.float32), D.astype(np.float32))
    assert abs(res.u1 @ r) == pytest.approx(1.0, abs=1e-5)
    q = float(res.u1 @ W @ res.v1)
    assert q < 0
    assert -res.sigma1 / q == pytest.approx(lam, rel=1e-4)
    assert res.stats()["rank99"] == 1


def test_zero_delta():
    W = np.ones((4, 6), np.float32)
    res = svd.spectral(W, W.copy())
    st = res.stats()
    assert st["rel_norm"] == 0.0 and st["rank99"] == 0
    assert st["top1_energy"] is None and res.u1 is None


def test_torch_path_matches_numpy_path():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(6)
    W = bf16_round(rng.standard_normal((64, 200)).astype(np.float32) * 0.05)
    D = bf16_round(W + 0.03 * np.outer(rng.standard_normal(64), rng.standard_normal(200)).astype(np.float32))
    a = svd.spectral(W, D, method="numpy").stats()
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    b_res = svd.spectral(W, D, method="torch", device=dev)
    b = b_res.stats()
    for k in ("rel_norm", "sigma1", "top1_energy"):
        assert b[k] == pytest.approx(a[k], rel=1e-4)
    assert b["rank99"] == a["rank99"]
    a_res = svd.spectral(W, D, method="numpy")
    assert abs(a_res.u1 @ b_res.u1) == pytest.approx(1.0, abs=1e-4)
    np.testing.assert_allclose(a_res.u1, b_res.u1, atol=1e-3)   # 符号正規化で同じ向きになる
    # torch 経路は numpy と同じ算法 (float64 Gram) なので高精度で一致
    for k in ("rel_norm", "sigma1", "top1_energy", "sigma2_over_sigma1"):
        assert b[k] == pytest.approx(a[k], rel=1e-9)
    assert b["method"] == "torch_eigh_gram_f64"
    # 旧互換の float32 SVD も σ1 は近い (突合用)
    c = svd.spectral(W, D, method="torch_svd_f32", device=dev).stats()
    assert c["sigma1"] == pytest.approx(a["sigma1"], rel=1e-3)


@pytest.mark.parametrize("method", ["numpy", "torch", "torch_svd_f32"])
def test_norms_accumulate_in_float64(method):
    """単精度入力でもノルム・エネルギーは倍精度で積算する (開発の初期に、単精度の二乗和の桁落ちで
    rel_norm が環境依存になった件)。値が厳密に分かる定数行列で、倍精度の結果と 1e-10 まで一致 (単精度の積算なら 1e-4 以上ずれる)すること。"""
    if method.startswith("torch"):
        pytest.importorskip("torch")
    m, n = 4, 1 << 22                              # 1,677 万要素 (単精度の和なら桁落ちが出る規模)
    c, d = np.float32(0.1), np.float32(0.003)
    W = np.full((m, n), c, np.float32)
    D = W + d                                      # ΔW は定数 (rank-1)
    dW_exact = float(np.float32(c + d) - c)        # float32 で差を取った値 (正確な値)
    N = m * n
    res = svd.spectral(W, D, method=method, device="cpu")
    st = res.stats()
    assert st["base_fro_norm"] == pytest.approx(np.sqrt(N) * float(c), rel=1e-10)
    assert st["delta_fro_norm"] == pytest.approx(np.sqrt(N) * abs(dW_exact), rel=1e-10)
    assert st["rel_norm"] == pytest.approx(abs(dW_exact) / float(c), rel=1e-10)
    if method == "torch_svd_f32":
        # float32 SVD の σ1 はこの細長い行列で数 % ずれる (判定に使わない理由)。ノルムは倍精度で正しい。
        return
    assert st["top1_energy"] == pytest.approx(1.0, rel=1e-6)
    # float64 で与えても統計は同じ (入力の精度に依存しない)
    st64 = svd.spectral(W.astype(np.float64), D.astype(np.float64), method=method,
                        device="cpu").stats()
    for k in ("base_fro_norm", "delta_fro_norm", "rel_norm"):
        assert st64[k] == pytest.approx(st[k], rel=1e-10)


# --------------------------------------------------------------------------- 2026-11-24: GPU の容量不足

def test_spectral_torch_falls_back_to_numpy_on_cuda_oom(monkeypatch):
    """method="torch" で GPU に載らないテンソル (例: Llama の埋め込み 128256×3072 が OOM) は、同じ算法の
    numpy 経路で計算して fallback を記録する。OOM 以外の例外はそのまま上げる。"""
    torch = pytest.importorskip("torch")
    from kbi.core import svd as S
    rng = np.random.default_rng(0)
    W = rng.standard_normal((40, 64)).astype(np.float32)
    D = W + np.outer(rng.standard_normal(40), rng.standard_normal(64)).astype(np.float32) * 0.01

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.94 GiB")
    monkeypatch.setattr(S, "_spectral_torch_gram", oom)
    r = S.spectral(W, D, topk=5, method="torch", n_vectors=2)
    ref = S.spectral(W, D, topk=5, method="numpy", n_vectors=2)
    assert r.extra.get("fallback") == "cuda_oom->numpy"
    assert r.sigma_topk == ref.sigma_topk and r.rank99 == ref.rank99
    assert np.array_equal(r.U_top, ref.U_top)

    def other(*a, **k):
        raise ValueError("not an OOM")
    monkeypatch.setattr(S, "_spectral_torch_gram", other)
    with pytest.raises(ValueError):
        S.spectral(W, D, topk=5, method="torch")


def test_top_singular_values_falls_back_on_cuda_oom(monkeypatch):
    torch = pytest.importorskip("torch")
    from kbi.core import svd as S
    M = np.random.default_rng(1).standard_normal((30, 50))

    def oom(*a, **k):
        raise torch.OutOfMemoryError("CUDA out of memory")
    monkeypatch.setattr(S, "_top_ev_torch", oom)
    assert S.top_singular_values(M, 3, method="torch", device="cpu") == \
        S.top_singular_values(M, 3, method="numpy")
