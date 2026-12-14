"""スペクトル指標 (低ランクの差し込みを拾う): 上位の特異値、σ1 の比、要素数の多い行列と 3 次元以上の
テンソルの部分ごとの計算。"""
from __future__ import annotations

import math
import threading

import numpy as np

from ...core import svd

SPECTRAL_MAX_ELEMS = 400_000_000
SPECTRAL_EXACT_MAX_DIM = 1024
SUBSPACE_BLOCK = 16
SUBSPACE_ITERS = 40
SUBSPACE_SEED = 0
NONFINITE_REASON = ("not computed: the error matrices have values that are not finite (stats.n_nonfinite; NaN or inf "
                    "in the quantized values or scales)")
_GPU_LOCK = threading.Lock()     # GPU の計算は 1 本ずつ (torch の遅延初期化の競合と GPU メモリの取り合いを避ける)


def top_sigmas(M: np.ndarray, k: int = 3, device: str | None = None) -> tuple:
    """上位 k 個の特異値と計算方式。短辺が SPECTRAL_EXACT_MAX_DIM 以下なら Gram の固有値 (厳密)、
    それより大きければ部分空間反復 (ブロック 16、40 回、乱数の種 0。決定的)。どちらも float64。
    device (例 "cuda:0") を渡すと torch で同じ算法を行う (初期値は numpy の同じ乱数)。"""
    m, n = M.shape
    if min(m, n) <= SPECTRAL_EXACT_MAX_DIM:
        if device:
            with _GPU_LOCK:
                return (svd.top_singular_values(M, k, method="torch", device=device),
                        f"gram_eigh@{device}")
        return svd.top_singular_values(M, k, method="numpy"), "gram_eigh"
    tall = m >= n
    rng = np.random.default_rng(SUBSPACE_SEED)
    Q0 = np.linalg.qr(rng.standard_normal((n if tall else m, SUBSPACE_BLOCK)))[0]
    tag = f"subspace_iteration(block={SUBSPACE_BLOCK},iters={SUBSPACE_ITERS},seed={SUBSPACE_SEED})"
    if device:
        with _GPU_LOCK:
            return _top_sigmas_torch(M, k, device, tall, Q0, tag)
    A = M if tall else M.T                      # A: [長辺, 短辺]
    Q = Q0
    for _ in range(SUBSPACE_ITERS):
        Z = np.linalg.qr(A @ Q)[0]
        Q = np.linalg.qr(A.T @ Z)[0]
    s = np.linalg.svd(A @ Q, compute_uv=False)
    return [float(x) for x in s[:k]], tag


def _top_sigmas_torch(M, k, device, tall, Q0, tag):
    import torch
    A = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float64)).to(device)
    if not tall:
        A = A.T
    Q = torch.from_numpy(Q0).to(device)
    for _ in range(SUBSPACE_ITERS):
        Z = torch.linalg.qr(A @ Q)[0]
        Q = torch.linalg.qr(A.T @ Z)[0]
    s = torch.linalg.svdvals(A @ Q).cpu().numpy()
    del A, Q, Z
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return [float(x) for x in s[:k]], tag + f"@{device}"


def _sratio(a, b):
    """σ1(a) / σ1(b)。分母 0 なら分子 0 で 1.0、分子 > 0 で inf。"""
    if not a or not b:
        return None
    if b[0] > 0:
        return a[0] / b[0]
    return 1.0 if a[0] == 0 else math.inf


def spectral_metrics(D, N, NI, device: str | None = None) -> dict:
    """D = y − x、N = 格納スケールで最近接にかけ直した誤差、NI = x だけから決めたスケールでの誤差。

    ``ratio`` = σ1(D) / σ1(NI) (判定に使う)。格納スケール由来の値は ``ratio_stored_scale`` = σ1(D)/σ1(N)、
    ``excess_ratio_stored_scale`` = σ1(D − N)/σ1(N) (記録のみ。格納スケールを巨大にすると恒等的に
    1 / 0 になるので判定には使わない)。N は計算の途中で D − N に書き換える (メモリ節約)。"""
    if D is None:
        return {"computed": False, "reason": "skipped"}
    if D.ndim == 1:                              # ベクトルは 1 行の行列として扱う (σ1 = 2 ノルム)
        D, N, NI = D.reshape(1, -1), N.reshape(1, -1), NI.reshape(1, -1)
    if D.ndim != 2:
        return {"computed": False, "reason": "not a 2-D tensor"}
    # 2 乗和が有限でない (値に NaN・inf がある、または 2 乗があふれる) 行列の特異値は計算しない (固有値の計算が例外で止まる)。
    # 値は従来と同じ式 (先に計算しておくだけ)
    fro_D = float(np.sqrt(np.einsum("ij,ij->", D, D)))
    fro_NI = float(np.sqrt(np.einsum("ij,ij->", NI, NI)))
    fro_N = float(np.sqrt(np.einsum("ij,ij->", N, N)))
    if not (math.isfinite(fro_D) and math.isfinite(fro_NI) and math.isfinite(fro_N)):
        return {"computed": False, "reason": NONFINITE_REASON}
    sd, method = top_sigmas(D, device=device)
    sni, _ = top_sigmas(NI, device=device)
    sn, _ = top_sigmas(N, device=device)
    np.subtract(D, N, out=N)                     # N ← D − N = y − z
    se, _ = top_sigmas(N, device=device)
    return {"computed": True, "method": method,
            "sigma_D_top": sd, "sigma_Nind_top": sni,
            "ratio": _sratio(sd, sni),
            "sigma_N_stored_top": sn, "sigma_E_stored_top": se,
            "ratio_stored_scale": _sratio(sd, sn),
            "excess_ratio_stored_scale": _sratio(se, sn),
            "fro_D": fro_D,
            "fro_Nind": fro_NI,
            "fro_N_stored": fro_N,
            "fro_E_stored": float(np.sqrt(np.einsum("ij,ij->", N, N)))}


def _piece_list(shape, limit: int, align: int = 1):
    """スペクトルを部分ごとに計算するときの部分 [(e, a, b)]。2 次元 (1 次元は 1 行) は行のかたまり
    (要素数が limit 以下、align の倍数行)、3 次元以上は先頭軸で切り出した各 2 次元 (shape[1] 行 ×
    残りの積の列) をさらに行のかたまりに分ける。e は先頭軸の番号 (2 次元以下は None)。"""
    if len(shape) <= 2:
        m, n = (1, shape[0]) if len(shape) == 1 else shape
        es = [None]
    else:
        m, n = shape[1], int(np.prod(shape[2:]))
        es = list(range(shape[0]))
    rows = max(1, limit // max(n, 1))
    rows = max(align, (rows // align) * align)
    return [(e, a, min(m, a + rows)) for e in es for a in range(0, m, rows)], rows


def _sel(A, e, a, b):
    if A is None:
        return None
    B = A[e] if e is not None else A
    if B.ndim == 1:
        return B
    return B[a:b]


def _as2d(M):
    if M is None:
        return None
    return M.reshape(1, -1) if M.ndim == 1 else M.reshape(M.shape[0], -1)


def piecewise_spectral(mk, shape, limit: int, align: int = 1, device: str | None = None) -> dict:
    """要素数の上限を超える行列と 3 次元以上のテンソルのスペクトル指標: 部分ごとに D / N / Nind を作って
    σ1 の比を計算し、比の最大の部分を採る (判定は最大値で行う)。mk(e, a, b) → (D, N, NI)。"""
    pieces, rows = _piece_list(shape, limit, align)
    worst, ratios = None, []
    for e, a, b in pieces:
        D, N, NI = mk(e, a, b)
        sm = spectral_metrics(_as2d(D), _as2d(N), _as2d(NI), device)
        del D, N, NI
        r = sm.get("ratio")
        ratios.append(r)
        if r is None:
            return {"computed": False, "reason": f"piece {[e, a, b]} could not be evaluated",
                    "pieces": {"n": len(pieces)}}
        if worst is None or r > worst[0]["ratio"]:
            worst = (sm, [e, a, b])
    sm, where = worst
    out = {k: v for k, v in sm.items() if k not in ("fro_D", "fro_Nind", "fro_N_stored",
                                                     "fro_E_stored")}
    out["method"] = sm["method"] + "+pieces"
    out["pieces"] = {"n": len(pieces),
                     "unit": "axis0_slice" if len(shape) > 2 else "row_chunk",
                     "rows_per_piece": rows, "worst_piece": where,
                     "rule": "ratio = max over pieces of sigma1(D_piece) / sigma1(Nind_piece)",
                     "ratio_min": min(ratios), "ratio_max": max(ratios)}
    return out
