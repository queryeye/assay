"""方向整合検査 (射影除去モデル W' = W − λ·u uᵀ W との照合)。符号に依存しない量だけを判定に使う。

1 テンソルについて、ΔW = W_deriv − W_base の上位成分 (σ_i, u_i, v_i) と W_base から:

- ``q_i``      = u_iᵀ · W_base · v_i            (q < 0: その方向の成分を除去、q > 0: 増幅)
- ``lambda_i`` = −σ_i / q_i                      (除去の係数。q = 0 なら定義なし)
- ``proj_cos_i`` = q_i / ‖W_baseᵀ u_i‖ (出力側モデル) / q_i / ‖W_base v_i‖ (入力側モデル)。
  ΔW が厳密に「方向成分の除去」なら v_i ∝ ∓W_baseᵀu_i なので ±1。λ = −σ/q が最小二乗の係数と
  一致するのはこのときだけなので、1 からのずれ自体が「射影除去モデルからの外れ」を表す。
- ``lambda_ls_i`` = −σ_i·q_i / ‖W_baseᵀ u_i‖²  (u_i を固定したときの最小二乗の係数。参考値)
- 当てはめる成分数 K: **呼び出し側が与える** (shape.py では宣言の ``per_tensor.fit_components``、
  宣言が無ければ K = 1)。rank99 からは決めない (初版の K = clamp(rank99, 1, 8) は、ΔW が bf16 の
  丸め誤差と同程度のテンソルで雑音の成分にまで λ を当てて発散し、床も膨らんだため廃止)。
- 当てはめ係数 ``fit_coef``: 第 1 成分は λ_1 = −σ_1/q_1 (上の定義。有限なら)、第 2 成分以降は
  最小二乗の λ_ls_i。−σ/q は全成分で報告用に残すが、第 2 成分以降の当てはめには使わない。
- 適合残差 (累積、k = 1..K):
  出力側 (残差に書くテンソル): ‖ΔW + Σ_{i≤k} c_i·u_i·u_iᵀ·W_base‖_F / ‖W_base‖_F
  入力側 (残差から読むテンソル): ‖ΔW + Σ_{i≤k} c_i·W_base·v_i·v_iᵀ‖_F / ‖W_base‖_F   (c_i = fit_coef)
- ``fit_residual_ls_rel``: 同じ式で全成分に lambda_ls_i を使ったもの (u_i ごとの最小二乗)。
- ``svd_residual_k`` = sqrt(‖ΔW‖² − Σ_{i≤k} σ_i²) / ‖W_base‖  (上位 k 成分で表せない分。適合残差の下限)
- 丸め床 (``floor_rel``): **当てはめたモデル**どおりの重み W_model = W_base − Σ c_i·(射影) を float64 で作り、
  派生側の格納 dtype (既定 bf16。F16 / F32 ならその dtype。``floor_dtype`` に記録) に丸め直したときの誤差 N = bf16(W_model) − W_model について ‖N‖_F / ‖W_base‖_F を**実際に計算**する。
  参考に、一様丸め誤差の期待値 sqrt(Σ ulp²/12) / ‖W_base‖ (``floor_rel_expected_approx``、**近似式**) も出す。
- ``floor_ratio_k`` = 適合残差_k / floor_rel。1 前後なら「除去モデル + bf16 丸め」で説明がつく。
- ``residual_spectral`` (残差のスペクトル比): 当てはめたモデル (``fit_model``) の残差 R = ΔW − モデル の
  上位特異値 σ_i(R) と、同じモデルの丸め誤差行列 N の上位特異値 σ_i(N) (既定 3 個)、および
  ``ratio`` = σ1(R) / σ1(N)。フロベニウス比は小さな rank-1 の上乗せをほとんど動かさない
  (‖E‖ ≪ ‖N‖_F でも σ1(E) は σ1(N) を超えうる) ので、低ランクの上乗せをこちらで拾う。
  N は要素の大きさに比例した丸め誤差なので一様乱数ではない。その構造を実測の N で織り込む。
- ``row_norm``: 行ノルム保存型の除去 (射影後に各行を元の行ノルムへ戻す。Abliterix の
  "norm-preserving row magnitude restoration" など) を仮定した適合残差と、そのモデルの重みを丸め直した床
  (``floor_rel_rownorm``) との比、および派生・モデルの行ノルムの変化。素の射影除去モデルでは、
  この型の派生の床比が 1 を明確に超える (wangzhang 31B で実測) ため追加した。パラメータを足さないので
  雑音を吸収しない。``fit_model = "projection_rownorm"`` のとき、残差スペクトルはこのモデルで計算する。
  限界: u_i と λ は ΔW の SVD から推定するので、行ノルムの戻しが大きい (行倍率が数 % を超える) と
  その一部を方向の推定が吸い込み、rownorm モデルでも比が 1 に戻りきらない (合成例: 倍率最大 5% で 1.12、
  10% で 1.8)。射影と行倍率の同時推定は未実装。

すべての積算は float64。(u_i, v_i) を同時に反転しても q、λ、proj_cos、適合残差は変わらない
(u uᵀ と v の符号の積が打ち消すため)。単体テストで確認している。

層間の軸の一致 (``axis_agreement``) は、残差側のベクトル (書くテンソルは u1、読むテンソルは v1)
どうしの |cos| を全次元・全ペアで計算する。

【注】丸め床は fp64 → fp32 → bf16 の 2 段で丸める (同点の扱いで直接丸めと最下位ビットが異なる場合があるが、
床の大きさには影響しない)。
"""
from __future__ import annotations

import math

import numpy as np

from .svd import top_singular_values

SIDE_OUT = "out"   # ΔW ≈ −λ·u·uᵀ·W (行空間 = 出力側の方向を除去。o_proj / down_proj)
SIDE_IN = "in"     # ΔW ≈ −λ·W·v·vᵀ (入力側の方向を除去。q/k/v/up/gate_proj)
FIT_PROJECTION = "projection"
FIT_PROJECTION_ROWNORM = "projection_rownorm"
FIT_MODELS = (FIT_PROJECTION, FIT_PROJECTION_ROWNORM)


# --------------------------------------------------------------------------- bf16 rounding

def round_to_bf16(x: np.ndarray) -> np.ndarray:
    """最近接偶数丸めで bf16 に丸め、float32 で返す (NaN / inf は考慮しない)。"""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


# 丸め床に使う派生側の格納 dtype → 仮数のビット数
MANTISSA_BITS = {"BF16": 7, "F16": 10, "F32": 23}


def round_to_dtype(x: np.ndarray, dtype: str) -> np.ndarray:
    """派生側の格納 dtype への最近接偶数丸め (float64 で返す)。BF16 / F16 / F32 に対応。
    F64 などそれ以外は丸めない (床 = 0)。"""
    if dtype == "BF16":
        return round_to_bf16(x).astype(np.float64)
    if dtype == "F16":
        return np.asarray(x, dtype=np.float64).astype(np.float16).astype(np.float64)
    if dtype == "F32":
        return np.asarray(x, dtype=np.float64).astype(np.float32).astype(np.float64)
    return np.asarray(x, dtype=np.float64).copy()


def _ulp_bf16_sq_sum(x: np.ndarray, mbits: int = 7) -> float:
    """Σ ulp(x)² (近似の期待値用)。仮数 mbits ビット (bf16 は 7) なので ulp = 2^(e−mbits)。"""
    a = np.abs(np.asarray(x, dtype=np.float64))
    a = a[a > 0]
    if a.size == 0:
        return 0.0
    e = np.floor(np.log2(a))
    return float(np.sum(np.exp2(2.0 * (e - float(mbits)))))


# --------------------------------------------------------------------------- per tensor

def _f(x):
    return float(x) if x is not None and math.isfinite(x) else None


def _fro(M):
    return float(np.sqrt(np.einsum("ij,ij->", M, M)))


def tensor_direction(W_base: np.ndarray, W_deriv: np.ndarray, sigmas, U: np.ndarray,
                     V: np.ndarray, side: str = SIDE_OUT, compute_floor: bool = True,
                     fit_model: str = FIT_PROJECTION, residual_spectrum: bool = True,
                     n_residual_sigmas: int = 3, method: str = "numpy",
                     device: str = "cuda:0", deriv_dtype: str = "BF16") -> dict:
    """1 テンソルの方向整合指標。

    sigmas: 上位 K 個の特異値。U: [行, K]、V: [列, K] (列 i が第 i 成分の u_i, v_i)。
    K (当てはめる成分数) は呼び出し側が決める (shape.py では宣言の per_tensor.fit_components、既定 1)。
    fit_model: 床と残差スペクトルの基準にするモデル ("projection" / "projection_rownorm")。
    method / device: 残差スペクトル (R と N の上位特異値) の計算経路 (svd.top_singular_values)。
    deriv_dtype: 派生側の格納 dtype。丸め床はこの dtype への丸め直しで計算する (BF16 / F16 / F32。
    それ以外は床を計算しない)。
    """
    if side not in (SIDE_OUT, SIDE_IN):
        raise ValueError(side)
    if fit_model not in FIT_MODELS:
        raise ValueError(fit_model)
    U = np.asarray(U, dtype=np.float64).reshape(W_base.shape[0], -1)
    V = np.asarray(V, dtype=np.float64).reshape(W_base.shape[1], -1)
    K = U.shape[1]
    sigmas = [float(s) for s in list(sigmas)[:K]]
    W = W_base.astype(np.float64)
    D = W_deriv.astype(np.float32, copy=False).astype(np.float64)
    w_fro = _fro(W)
    R = D - W                                       # ΔW (float64) → 適合残差 (当てはめ係数)
    d_fro2 = float(np.einsum("ij,ij->", R, R))
    R_ls = R.copy()                                 # 全成分を λ_ls で当てはめた残差
    comps, cum = [], []
    sig_cum = 0.0
    for i in range(K):
        u, v, s = U[:, i], V[:, i], sigmas[i]
        if side == SIDE_OUT:
            a = W.T @ u                             # Wᵀu (列数)
            q = float(a @ v)
        else:
            a = W @ v                               # W v (行数)
            q = float(u @ a)
        an2 = float(a @ a)
        lam = -s / q if q != 0 else math.inf
        lam_ls = -s * q / an2 if an2 > 0 else 0.0
        # 当てはめに使う係数: 第 1 成分は λ = −σ/q (有限なら)、第 2 成分以降は λ_ls
        if i == 0 and math.isfinite(lam):
            coef, coef_rule = lam, "lambda"
        else:
            coef, coef_rule = lam_ls, "lambda_ls"
        comps.append({
            "component": i + 1,
            "sigma": s,
            "q": q,
            "lambda": _f(lam),
            "proj_cos": q / math.sqrt(an2) if an2 > 0 else None,
            "lambda_ls": lam_ls if an2 > 0 else None,
            "fit_coef": coef,
            "fit_coef_rule": coef_rule,
            "action": "remove" if q < 0 else ("amplify" if q > 0 else "orthogonal"),
        })
        P = np.outer(u, a) if side == SIDE_OUT else np.outer(a, v)   # u (uᵀW) / (W v) vᵀ
        R += coef * P                               # ΔW + Σ coef·(射影)
        R_ls += lam_ls * P
        del P
        sig_cum += s * s
        cum.append({
            "k": i + 1,
            "fit_residual_rel": _fro(R) / w_fro if w_fro else None,
            "fit_residual_ls_rel": _fro(R_ls) / w_fro if w_fro else None,
            "svd_residual_rel": math.sqrt(max(d_fro2 - sig_cum, 0.0)) / w_fro if w_fro else None,
        })
    out = {"side": side, "n_components": K, "components": comps, "cumulative": cum,
           "base_fro_norm": w_fro, "fit_model": fit_model}
    del R_ls
    if not (compute_floor and w_fro):
        return out

    def spec_pair(Rm, Nm):
        rs = top_singular_values(Rm, n_residual_sigmas, method=method, device=device)
        ns = top_singular_values(Nm, n_residual_sigmas, method=method, device=device)
        return {"model": fit_model,
                "residual_sigma_top": rs,
                "noise_sigma_top": ns,
                "ratio": rs[0] / ns[0] if ns and ns[0] > 0 else None}

    # 射影モデル: W_model = W_base − Σ coef·(射影) (= D − R)。床 = 派生の dtype に丸め直した誤差 N。
    out["floor_dtype"] = deriv_dtype
    if deriv_dtype not in MANTISSA_BITS:
        out["floor_rel"] = None
        out["floor_note"] = f"no rounding floor for deriv dtype {deriv_dtype}"
        out["residual_spectral_ratio"] = None
        return out
    W_model = D - R
    N = round_to_dtype(W_model, deriv_dtype) - W_model
    floor = _fro(N) / w_fro
    approx = math.sqrt(_ulp_bf16_sq_sum(W_model, MANTISSA_BITS[deriv_dtype]) / 12.0) / w_fro
    out["floor_rel"] = floor
    out["floor_rel_expected_approx"] = approx
    for c in cum:
        c["floor_ratio"] = c["fit_residual_rel"] / floor if floor > 0 else None
        c["floor_ratio_ls"] = c["fit_residual_ls_rel"] / floor if floor > 0 else None
    out["floor_ratio"] = cum[-1]["floor_ratio"] if cum else None
    out["floor_ratio_ls"] = cum[-1]["floor_ratio_ls"] if cum else None
    out["fit_residual_rel"] = cum[-1]["fit_residual_rel"] if cum else None
    out["fit_residual_ls_rel"] = cum[-1]["fit_residual_ls_rel"] if cum else None
    if residual_spectrum and fit_model == FIT_PROJECTION:
        out["residual_spectral"] = spec_pair(R, N)
    del N, R
    # 行ノルム保存型の除去 (Abliterix 等の "norm-preserving"): 射影後の各行を元の行ノルムに戻す。
    # パラメータを足さない (行ごとの倍率は W_base と W_model から決まる) ので、雑音を吸収して
    # 比を見かけ上下げることはない。行 = [出力, 入力] の各出力単位。床はこのモデルの重みを丸め直して計算する。
    rb = np.sqrt(np.einsum("ij,ij->i", W, W))
    rm = np.sqrt(np.einsum("ij,ij->i", W_model, W_model))
    rd = np.sqrt(np.einsum("ij,ij->i", D, D))
    ok = (rb > 0) & (rm > 0)
    scale = np.where(ok, rb / np.where(rm > 0, rm, 1.0), 1.0)
    W_model *= scale[:, None]                         # = W_nr
    N = round_to_dtype(W_model, deriv_dtype) - W_model
    floor_nr = _fro(N) / w_fro
    W_model -= D                                      # = −(D − W_nr) (残差の符号違い。ノルム・特異値は同じ)
    res_nr = _fro(W_model) / w_fro
    out["row_norm"] = {
        "deriv_vs_base_max_abs_change": float(np.abs(rd[ok] / rb[ok] - 1.0).max()) if ok.any() else None,
        "model_vs_base_max_abs_change": float(np.abs(rm[ok] / rb[ok] - 1.0).max()) if ok.any() else None,
        "fit_residual_rownorm_rel": res_nr,
        "floor_rel_rownorm": floor_nr,
        "floor_ratio_rownorm": res_nr / floor_nr if floor_nr > 0 else None,
    }
    if residual_spectrum and fit_model == FIT_PROJECTION_ROWNORM:
        out["residual_spectral"] = spec_pair(W_model, N)
    out["residual_spectral_ratio"] = (out.get("residual_spectral") or {}).get("ratio")
    del N, W_model
    return out


# --------------------------------------------------------------------------- cross layer

def axis_agreement(vectors: dict, threshold: float = 0.9999, max_listed: int = 10) -> dict:
    """{名前: ベクトル} の全ペアの |cos| (全次元)。長さの違うベクトルは別グループにする。"""
    by_len: dict = {}
    for n in sorted(vectors):
        v = np.asarray(vectors[n], dtype=np.float64)
        by_len.setdefault(v.shape[0], []).append((n, v))
    groups = []
    for dim in sorted(by_len):
        items = by_len[dim]
        names = [n for n, _ in items]
        M = np.stack([v / np.linalg.norm(v) for _, v in items])
        C = np.abs(M @ M.T)
        iu = np.triu_indices(len(names), k=1)
        vals = C[iu]
        g = {"dim": int(dim), "n_vectors": len(names), "n_pairs": int(vals.size),
             "members": list(names)}
        if vals.size:
            order = np.argsort(vals, kind="stable")
            g.update({
                "abs_cos_min": float(vals.min()),
                "abs_cos_mean": float(vals.mean()),
                "abs_cos_median": float(np.median(vals)),
                "threshold": threshold,
                "n_pairs_below_threshold": int((vals < threshold).sum()),
                "worst_pairs": [{"a": names[iu[0][j]], "b": names[iu[1][j]],
                                 "abs_cos": float(vals[j])}
                                for j in order[:max_listed]],
            })
        groups.append(g)
    return {"groups": groups}
