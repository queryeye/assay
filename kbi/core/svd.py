"""ΔW = W_deriv − W_base の特異値スペクトルと、最大特異成分 (σ1, u1, v1)。

定義:

- ``rel_norm``        = ‖ΔW‖_F / ‖W_base‖_F
- ``sigma2_over_sigma1`` = σ2 / σ1
- ``top1_energy``     = σ1² / ‖ΔW‖_F²  (**全スペクトル分母**)
- ``top1_over_topk``  = σ1² / Σ_{i≤k} σi²  (上位 k 分母。v2.0 の「CPU 再計測」値はこちら。判定には使わない別名)
- ``topk_energy``     = Σ_{i≤k} σi² / ‖ΔW‖_F²、``tail_energy`` = 1 − topk_energy
- ``rank99``          = 累積エネルギーが 0.99·‖ΔW‖_F² に達する最小の成分数 (累積和に対する searchsorted の規則)

計算経路:

- ``method="numpy"`` (必須経路、GPU 不要): ΔW を float64 にし、短い側の Gram 行列
  (ΔWΔWᵀ または ΔWᵀΔW) を ``numpy.linalg.eigh`` で固有分解する。σi = sqrt(固有値)。
  u1 / v1 は固有ベクトルと ΔWᵀu1/σ1 (または ΔWv1/σ1) から求める。
- ``method="torch"``: numpy 経路と同じ算法 (float64 の Gram + ``torch.linalg.eigh``) を device 上で行う。
  RTX 3070 の float64 は遅いが、5376×21504 で 1 テンソル数秒〜十数秒。
- ``method="torch_svd_f32"``: float32 の ``torch.linalg.svd``。**突合専用**。
  float32 の SVD は σ1 の相対誤差が 1e-4〜1e-2 程度あり (細長い行列ほど悪い。単体テストで確認)、
  float64 のノルムと組み合わせると top1_energy が 1 を超えることもあるので判定には使わない。

精度の規則: ノルム・二乗和・エネルギー比・累積エネルギーは**必ず float64 で積算する** (両経路)。
単精度の二乗和は 1 億要素規模で桁落ちし、numpy の版や環境で結果が変わる (開発の初期に
rel_norm が CPU と GPU で食い違った原因。単精度の np.linalg.norm を使っていた)。

u1 / v1 の符号は SVD では不定なので、記録用に「u1 の絶対値最大の成分が正」になるよう
(u1, v1) を同時に反転して正規化する。**判定には使わない** (direction.py の符号に依存しない量を使う)。
同値の成分が複数ある場合は添字の小さい方を基準にする。

direction.py への受け渡し: ``SpectralResult`` の ``u1`` (出力側、長さ = 行数)、
``v1`` (入力側、長さ = 列数)、``sigma1`` をそのまま使う。q = u1ᵀ·W_base·v1、λ = −σ1/q は
(u1, v1) の同時反転で不変。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DEFAULT_TOPK = 8
SIGN_RULE = "largest_abs_component_of_u1_positive"


@dataclass
class SpectralResult:
    shape: tuple
    method: str
    base_fro_norm: float
    delta_fro_norm: float
    sigma_topk: list            # 上位 k 個の特異値 (降順)
    rank99: int
    n_singular: int             # 全特異値の個数 (= min(行, 列))
    sigma1: float
    u1: np.ndarray | None       # float64、単位ベクトル、符号正規化済み
    v1: np.ndarray | None
    u1_anchor: int | None       # 符号正規化の基準にした u1 の添字
    extra: dict = field(default_factory=dict)
    # 上位 K 成分 (n_vectors で指定)。列 i が第 i 成分。各列は u1 と同じ規則で符号正規化済み。
    U_top: np.ndarray | None = None   # [行数, K] float64
    V_top: np.ndarray | None = None   # [列数, K] float64

    @property
    def rel_norm(self):
        return self.delta_fro_norm / self.base_fro_norm if self.base_fro_norm else None

    @property
    def energy(self) -> float:
        return self.delta_fro_norm ** 2

    def stats(self) -> dict:
        """JSON に書くスカラー統計 (ベクトルは含めない)。"""
        e = self.energy
        s = self.sigma_topk
        topk_e = float(sum(x * x for x in s))
        return {
            "shape": list(self.shape),
            "method": self.method,
            "base_fro_norm": self.base_fro_norm,
            "delta_fro_norm": self.delta_fro_norm,
            "rel_norm": self.rel_norm,
            "sigma_topk": list(s),
            "sigma1": self.sigma1,
            "sigma2_over_sigma1": (s[1] / s[0]) if len(s) > 1 and s[0] > 0 else None,
            "top1_energy": (s[0] ** 2 / e) if e > 0 and s else None,
            "top1_over_topk": (s[0] ** 2 / topk_e) if topk_e > 0 else None,
            "topk": len(s),
            "topk_energy": (topk_e / e) if e > 0 else None,
            "tail_energy": (1.0 - topk_e / e) if e > 0 else None,
            "rank99": self.rank99,
            "n_singular": self.n_singular,
            "u1_sign_rule": SIGN_RULE,
            "u1_anchor_index": self.u1_anchor,
            **self.extra,
        }


def _rank99(energies_desc: np.ndarray, total: float) -> int:
    if total <= 0:
        return 0
    cum = np.cumsum(energies_desc)
    r = int(np.searchsorted(cum, 0.99 * total, side="left")) + 1
    return min(r, len(energies_desc))


def normalize_sign(u1: np.ndarray, v1: np.ndarray):
    """(u1, v1) を同時に反転し、u1 の絶対値最大の成分を正にする。(u1, v1, 基準添字) を返す。"""
    k = int(np.argmax(np.abs(u1)))
    if u1[k] < 0:
        return -u1, -v1, k
    return u1, v1, k


def spectral(W_base: np.ndarray, W_deriv: np.ndarray, topk: int = DEFAULT_TOPK,
             method: str = "numpy", device: str = "cuda:0",
             want_vectors: bool = True, n_vectors: int = 1) -> SpectralResult:
    """ΔW = W_deriv − W_base のスペクトル統計と最大特異成分。

    W は 2 次元 [出力, 入力]。差は float32 で取る (bf16 / f16 の入力は float32 で正確に表せる)。
    n_vectors > 1 なら上位 n_vectors 成分の (u_i, v_i) を U_top / V_top に入れる (Gram 経路のみ)。
    """
    if W_base.shape != W_deriv.shape:
        raise ValueError(f"shape mismatch {W_base.shape} vs {W_deriv.shape}")
    if W_base.ndim != 2:
        raise ValueError(f"spectral() expects a 2-D tensor, got {W_base.ndim}-D")
    if method == "numpy":
        return _spectral_numpy(W_base, W_deriv, topk, want_vectors, n_vectors)
    if method == "torch":
        try:
            return _spectral_torch_gram(W_base, W_deriv, topk, device, want_vectors, n_vectors)
        except Exception as e:                    # noqa: BLE001
            if not _is_cuda_oom(e):
                raise
        # 大きいテンソル (埋め込みなど) が GPU に載らない: 同じ算法 (float64 の Gram の固有分解) の
        # numpy 経路で計算し、その旨を残す (2026-11-24 修正。以前は shape 検査全体が落ちていた)。
        # 解放は except 節の外で (例外の traceback が GPU のテンソルを参照しているため)
        _free_cuda()
        res = _spectral_numpy(W_base, W_deriv, topk, want_vectors, n_vectors)
        res.extra["fallback"] = "cuda_oom->numpy"
        return res
    if method == "torch_svd_f32":
        return _spectral_torch(W_base, W_deriv, topk, device, want_vectors)
    if method == "auto":
        try:
            import torch  # noqa: F401
            if device.startswith("cuda") and torch.cuda.is_available():
                return _spectral_torch_gram(W_base, W_deriv, topk, device, want_vectors,
                                            n_vectors)
        except ImportError:
            pass
        return _spectral_numpy(W_base, W_deriv, topk, want_vectors, n_vectors)
    raise ValueError(f"unknown method {method!r}")


def _top_vectors(dW, Vdesc, sig, out_side, K, xp_matmul):
    """Gram の固有ベクトル (降順の列) から上位 K 成分の (U, V) を作る。σ_i = 0 の成分は落とす。"""
    K = int(min(K, int((sig > 0).sum())))
    if K <= 0:
        return None, None
    top = Vdesc[:, :K]
    other = xp_matmul(top)                     # out_side: dWᵀ U、in_side: dW V
    other = other / sig[:K][None, :]
    U, V = (top, other) if out_side else (other, top)
    U = U / np.linalg.norm(U, axis=0, keepdims=True)
    V = V / np.linalg.norm(V, axis=0, keepdims=True)
    for i in range(K):
        U[:, i], V[:, i], _ = normalize_sign(U[:, i], V[:, i])
    return U, V


def _spectral_numpy(W, D, topk, want_vectors, n_vectors=1) -> SpectralResult:
    m, n = W.shape
    Wf = W.astype(np.float64, copy=False)
    base_fro = float(np.sqrt(np.einsum("ij,ij->", Wf, Wf)))
    dW = D.astype(np.float32, copy=False) - W.astype(np.float32, copy=False)  # float32 で差 (突合用の旧経路と同じ)
    dW = dW.astype(np.float64)
    del Wf
    fro2 = float(np.einsum("ij,ij->", dW, dW))
    out_side = m <= n                                          # 短い側の Gram を使う
    G = dW @ dW.T if out_side else dW.T @ dW
    ev, V = np.linalg.eigh(G)                                 # 昇順
    del G
    ev = np.clip(ev[::-1], 0.0, None)
    sig = np.sqrt(ev)
    k = min(topk, len(sig))
    s1 = float(sig[0]) if len(sig) else 0.0
    u1 = v1 = None
    anchor = None
    if want_vectors and s1 > 0:
        top = V[:, -1].astype(np.float64)
        if out_side:
            u1 = top
            v1 = (dW.T @ u1) / s1
        else:
            v1 = top
            u1 = (dW @ v1) / s1
        u1 = u1 / np.linalg.norm(u1)
        v1 = v1 / np.linalg.norm(v1)
        u1, v1, anchor = normalize_sign(u1, v1)
    Ut = Vt = None
    if want_vectors and n_vectors > 1 and s1 > 0:
        Vd = V[:, ::-1]
        Ut, Vt = _top_vectors(dW, Vd, sig, out_side, n_vectors,
                              (lambda T: dW.T @ T) if out_side else (lambda T: dW @ T))
    return SpectralResult(
        shape=(m, n), method="numpy_eigh_gram_f64",
        base_fro_norm=base_fro, delta_fro_norm=float(np.sqrt(fro2)),
        sigma_topk=[float(x) for x in sig[:k]], rank99=_rank99(ev, fro2),
        n_singular=len(sig), sigma1=s1, u1=u1, v1=v1, u1_anchor=anchor,
        extra={"gram_side": "out" if out_side else "in"}, U_top=Ut, V_top=Vt)


def _spectral_torch_gram(W, D, topk, device, want_vectors, n_vectors=1) -> SpectralResult:
    import torch
    dev = torch.device(device)
    m, n = W.shape
    Wt = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(dev)
    Dt = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)).to(dev)
    base_fro = float((Wt.double() ** 2).sum().sqrt().item())
    dW = (Dt - Wt).double()                                    # float32 で差 → float64
    del Wt, Dt
    fro2 = float((dW ** 2).sum().item())
    out_side = m <= n
    G = dW @ dW.T if out_side else dW.T @ dW
    ev, V = torch.linalg.eigh(G)                              # 昇順
    del G
    ev = ev.flip(0).clamp_min(0.0)
    sig = ev.sqrt().cpu().numpy()
    k = min(topk, len(sig))
    s1 = float(sig[0]) if len(sig) else 0.0
    u1 = v1 = None
    anchor = None
    if want_vectors and s1 > 0:
        top = V[:, -1]
        if out_side:
            u1t, v1t = top, (dW.T @ top) / s1
        else:
            u1t, v1t = (dW @ top) / s1, top
        u1 = u1t.cpu().numpy().astype(np.float64)
        v1 = v1t.cpu().numpy().astype(np.float64)
        u1 = u1 / np.linalg.norm(u1)
        v1 = v1 / np.linalg.norm(v1)
        u1, v1, anchor = normalize_sign(u1, v1)
    Ut = Vt = None
    if want_vectors and n_vectors > 1 and s1 > 0:
        K = min(n_vectors, len(sig))
        topT = V.flip(1)[:, :K]
        otherT = (dW.T @ topT) if out_side else (dW @ topT)
        Vd = topT.cpu().numpy()
        oth = otherT.cpu().numpy()
        Ut, Vt = _top_vectors(None, Vd, sig, out_side, K, lambda T: oth[:, :T.shape[1]])
    ev_np = ev.cpu().numpy()
    del dW, V, ev
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return SpectralResult(
        shape=(m, n), method="torch_eigh_gram_f64",
        base_fro_norm=base_fro, delta_fro_norm=float(np.sqrt(fro2)),
        sigma_topk=[float(x) for x in sig[:k]], rank99=_rank99(ev_np, fro2),
        n_singular=len(sig), sigma1=s1, u1=u1, v1=v1, u1_anchor=anchor,
        extra={"gram_side": "out" if out_side else "in", "device": str(dev)},
        U_top=Ut, V_top=Vt)


def _spectral_torch(W, D, topk, device, want_vectors) -> SpectralResult:
    """float32 の SVD (旧経路との突合専用)。"""
    import torch
    dev = torch.device(device)
    m, n = W.shape
    Wt = torch.from_numpy(np.ascontiguousarray(W, dtype=np.float32)).to(dev)
    Dt = torch.from_numpy(np.ascontiguousarray(D, dtype=np.float32)).to(dev)
    base_fro = float((Wt.double() ** 2).sum().sqrt().item())
    dW = Dt - Wt
    del Wt, Dt
    fro2 = float((dW.double() ** 2).sum().item())
    if want_vectors:
        U, S, Vh = torch.linalg.svd(dW, full_matrices=False)
    else:
        S = torch.linalg.svdvals(dW)
        U = Vh = None
    sig = S.double().cpu().numpy()
    k = min(topk, len(sig))
    s1 = float(sig[0]) if len(sig) else 0.0
    u1 = v1 = None
    anchor = None
    if want_vectors and s1 > 0:
        u1 = U[:, 0].double().cpu().numpy()
        v1 = Vh[0, :].double().cpu().numpy()
        u1 = u1 / np.linalg.norm(u1)
        v1 = v1 / np.linalg.norm(v1)
        u1, v1, anchor = normalize_sign(u1, v1)
    del dW, U, S, Vh
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return SpectralResult(
        shape=(m, n), method="torch_svd_f32",
        base_fro_norm=base_fro, delta_fro_norm=float(np.sqrt(fro2)),
        sigma_topk=[float(x) for x in sig[:k]], rank99=_rank99(sig ** 2, fro2),
        n_singular=len(sig), sigma1=s1, u1=u1, v1=v1, u1_anchor=anchor,
        extra={"device": str(dev)})


def top_singular_values(M: np.ndarray, k: int = 3, method: str = "numpy",
                        device: str = "cuda:0") -> list:
    """2 次元行列 M (float64 に直す) の上位 k 個の特異値 (降順)。短い側の Gram の固有値から求める。

    method: "numpy" (float64 の Gram + numpy.linalg.eigvalsh) / "torch" (同じ算法を device 上で)。
    "auto" / "torch_svd_f32" は torch 経路 (CUDA が使えれば) か numpy 経路に読み替える。
    方向整合の残差スペクトル (direction.py) で、残差 R と丸め誤差行列 N に使う。
    """
    m, n = M.shape
    use_torch = method in ("torch", "torch_svd_f32") or (method == "auto")
    if use_torch:
        try:
            import torch
            if device.startswith("cuda") and not torch.cuda.is_available():
                use_torch = method == "torch"     # 明示指定なら CPU の torch で続行
        except ImportError:
            if method == "torch":
                raise
            use_torch = False
    if use_torch:
        oom = False
        try:
            ev = _top_ev_torch(M, device)
        except Exception as e:                    # noqa: BLE001
            if not _is_cuda_oom(e):
                raise
            oom = True
        if oom:                                   # GPU に載らない: 同じ算法の numpy 経路 (2026-11-24 修正)
            _free_cuda()
            use_torch = False
    if not use_torch:
        Mf = np.asarray(M, dtype=np.float64)
        G = Mf @ Mf.T if m <= n else Mf.T @ Mf
        ev = np.clip(np.linalg.eigvalsh(G)[::-1], 0.0, None)
        del G
    return [float(x) for x in np.sqrt(ev[:k])]


def _top_ev_torch(M, device):
    import torch
    m, n = M.shape
    dev = torch.device(device)
    Mt = torch.from_numpy(np.ascontiguousarray(M, dtype=np.float64)).to(dev)
    G = Mt @ Mt.T if m <= n else Mt.T @ Mt
    del Mt
    ev = torch.linalg.eigvalsh(G).flip(0).clamp_min(0.0).cpu().numpy()
    del G
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return ev


def _is_cuda_oom(e: BaseException) -> bool:
    """CUDA の確保失敗か (torch.OutOfMemoryError、または旧版の RuntimeError の文言)。"""
    try:
        import torch
        if isinstance(e, getattr(torch, "OutOfMemoryError", ())):
            return True
    except ImportError:
        return False
    return isinstance(e, RuntimeError) and "CUDA out of memory" in str(e)


def _free_cuda():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
