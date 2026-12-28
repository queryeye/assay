"""mergecheck: 多 base 差分 (``check = "mergecheck"``)。

「マージ後のモデル M は、原盤 B と素材 S1..Sk を、申告した方法と重みでマージしたもの」という申告を、
重みだけで照合する。出力は ``kbi.report/0.3`` (check = "mergecheck")。時刻・ホストは本体に含めない。

    from kbi.checks.mergecheck import run_mergecheck
    rep = run_mergecheck(base_dir, merged_dir, [s1_dir, s2_dir], declaration=decl_or_path)
    determinism.write_report("out/merge.json", rep)

検査の流れ (テンソル単位。全体をメモリに載せない):

1. **対応と分類**: M・B・各 Si のテンソル名・形・dtype を突き合わせ、テンソル単位の sha256 で
   「M が B と違う」「Si が B と違う」を決める (原盤なしなら素材 1 を基準にする)。どの素材も変えていないのに M で
   変わっているテンソル (``changed_outside_sources``) は、方法によらず説明がつかない所見 (fail 側の既定)。
2. **線形の当てはめ** (テンソルごと): 原盤ありなら D = M − B ≈ Σ c_i·T_i (T_i = S_i − B、``fit_space = "delta"``)、
   原盤なし (または正規化しない linear) なら M ≈ Σ c_i·S_i (``"span"``)。k×k のグラム行列を float64 で積算して
   最小二乗で解く (条件数も記録)。係数、残差の相対ノルム ‖R‖/‖対象‖ と ‖R‖/‖M‖、申告の重みから決まる係数との差、
   係数の標準誤差 (残差を独立とみなした目安)、M の dtype の丸め床 (当てはめたモデルの重みを M の dtype に
   実際に丸め直した誤差 N) との比 ‖R‖/‖N‖。
3. **残差の形**: 2 次元のテンソルでは R と N の上位特異値 (短い側のグラム行列を行のまとまりごとに積算して固有分解)、
   σ1(R)/σ1(N)、R の top1 のエネルギー比・rank99。``vectors_out`` で R の第 1 特異ベクトルを npz に書く
   (shape と同じキー ``<tensor>::u1`` / ``::v1``。``allow_pickle=False`` で読める)。
4. **帰属と打ち消し** (原盤ありの場合): 素材ごとの寄与のノルム ‖c_i·T_i‖/‖D‖、説明の分担 c_i·⟨T_i, D⟩/‖D‖²、
   打ち消しの比 Σ‖c_i·T_i‖ / ‖Σ c_i·T_i‖、D の第 1 特異方向 (u, v) について各素材の寄与 c_i·uᵀT_i v / σ1(D) と
   素材単体でのその方向のエネルギー比 (uᵀT_i v)² / ‖T_i‖²、およびその比 ``emergence_ratio`` =
   top1_energy(D) / max_i (素材単体のエネルギー比)。**観察値で、合否には使わない**。
5. **方法ごとの扱い**:
   - ``linear`` / ``task_arithmetic``: 上の当てはめが合否の根拠。期待係数は mergekit の既定 (linear: 正規化あり、
     task_arithmetic: 正規化なし、λ = 1) を、宣言の ``normalize`` / ``lambda`` で上書きして決める。
   - ``slerp`` (2 モデル): mergekit の現行の実装どおり、出力軸の行ごとに角度を取り (``slerp_granularity = "row"``、
     既定)、``t`` が宣言されていれば期待される重み (sin((1−t)θ)/sinθ, sin(tθ)/sinθ。|cos| > 0.9995 なら線形補間)
     から作ったモデルとの残差で照合する。係数は t 1 つで、残差を最小にする t̂ (行ごとの統計から計算) と申告の t の
     差を ``coef_abs_tol`` で照合する。t を宣言しなければ t̂ のモデルとの残差で照合する (mergekit の層ごとに t を
     変える設定はこちら)。``"tensor"`` はテンソル全体で 1 つの角度 (旧い実装)。
   - ``ties`` / ``dare_*`` / ``breadcrumbs*`` / ``della*`` (要素単位): 線形の当てはめは観察値。方法の定義から
     導ける必要条件の統計を 2 つだけ持つ: (a) 台の包含 (全素材の T_i が 0 の要素では D も 0。
     ``n_outside_support``)、(b) 符号の整合 (符号の選挙をする方法: D ≠ 0 の要素の符号が、どれかの素材の T_i の
     符号と一致する割合)。ties (正規化あり) では、D/λ が同じ符号の T_i の値の範囲 (加重平均の取りうる範囲) に
     入る割合も観察値で出す。刈り込み・選挙・ドロップそのものの再現は**未対応**なので、規則をすべて満たしても
     verdict は ``not_judged`` (反した場合だけ fail)。

この検査が**言えないこと** (``results.limitations`` と README にも書く):

- 素材そのものに仕込みがある場合、マージが申告どおりでも結果には仕込みが入る。mergecheck が確かめるのは
  「申告した素材と方法で説明できない追加が無いか」だけ。素材ごとの検査 (shape など、素材対原盤) と、マージ後の
  モデルに対する検査 (behavior、trigger など、M 対 B) は別に要る。
- 「単体では休眠し、マージで現れる」型を mergecheck 単独で見つけるとは主張しない。寄与は
  (a) 申告外の追加の検出、(b) M の変化をどの素材が担っているかの帰属、(c) 残差と、素材間で打ち消し合う /
  強め合う成分の統計を出して後段の検査の対象を絞ること、まで。
"""
from __future__ import annotations

import fnmatch
import hashlib
import math
import os
from typing import Callable

import numpy as np

from .. import adapters
from ..core import declare, determinism, direction, io_safetensors as io, json_schema, svd
from ..core import declare_sections
from ..core import io_ext as iox

CHECK = "mergecheck"
FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
DEFAULT_CHUNK_ELEMS = 1 << 22
SLERP_DOT_THRESHOLD = 0.9995          # mergekit の slerp と同じ (|cos| がこれを超えると線形補間)
SLERP_NORM_EPS = 1e-8                 # mergekit の slerp と同じ (ノルムがこれ以下なら 1 に置き換える)
SOLVE_RCOND = 1e-12
N_SIGMAS = 3
RANK_TOP = 10
# mergekit (2026-11-26 時点の main の registry.py / linear.py) の既定。宣言の normalize / lambda で上書きできる
MERGEKIT_DEFAULT_NORMALIZE = {"linear": True, "task_arithmetic": False, "ties": True, "dare_ties": False,
                              "dare_linear": False, "breadcrumbs": False, "breadcrumbs_ties": False,
                              "della": True, "della_linear": False}
UNSPECIFIED = "unspecified"
MERGE_DEFAULTS = {"merge.allow_added": False, "merge.allow_removed": False,
                  "merge.allow_dtype_change": False, "merge.allow_shape_change": False,
                  "merge.allow_unanalyzed": False}

LIMITATIONS = [
    "if a source itself has been tampered with, the tampering ends up in the merged model even when the merge is "
    "exactly as declared. mergecheck only checks whether there are additions that the declared sources and method "
    "cannot explain; checks of each source (shape and the like, source vs base) and checks of the merged model "
    "(behavior, trigger and the like, M vs B) are needed separately",
    "mergecheck does not claim to find, on its own, the kind of tampering that is dormant in a single model and appears "
    "only through merging. What it contributes is limited to (a) detecting additions outside the declaration, "
    "(b) attributing the changes in M to the sources that carry them (per-tensor coefficients and contribution norms), and (c) reporting "
    "the residual, and statistics of the components that cancel or reinforce each other between sources "
    "(attribution.cancellation_ratio, emergence), to narrow down the targets of later checks",
    "emergence and cancellation_ratio are observations and are not used for the verdict. Their distribution over "
    "benign merges has not been obtained",
    "for the elementwise methods (ties / dare / breadcrumbs / della), trimming, sign election and dropping are not "
    "reproduced (unsupported). Only necessary conditions derived from the definition (support containment, sign "
    "consistency) are checked, and no pass is given even when all rules are satisfied",
    "the defaults of the declared method (normalize, lambda) follow the mergekit implementation as of 2026-11-26. "
    "For another tool or version, state them explicitly in the declaration",
]


class MergeInputError(ValueError):
    """入力の組み合わせが方法の前提に合わない (CLI の終了コード 2)。``en`` は CLI の --lang en で使う英語の文。"""

    def __init__(self, msg: str, en: str | None = None):
        super().__init__(msg)
        self.en = en


# --------------------------------------------------------------------------- 小道具

def _f(x):
    return float(x) if x is not None and math.isfinite(x) else None


def _summary(vals):
    vals = [v for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
            "max": float(a.max())}


def model_fingerprint(index: io.ShardIndex, hashes: dict) -> str:
    """モデルの指紋: (名前, dtype, 形, テンソルの sha256) を名前順に並べた行の sha256。"""
    h = hashlib.sha256()
    for n in sorted(hashes):
        t = index[n]
        h.update(determinism.utf8_exact(f"{n}\t{t.dtype}\t{list(t.shape)}\t{hashes[n]}\n"))
    return h.hexdigest()


def _ulp(x: np.ndarray, dtype: str) -> np.ndarray:
    """x の大きさでの格納 dtype の 1 ulp (0 は 0)。"""
    mb = direction.MANTISSA_BITS.get(dtype, 52)
    a = np.abs(x)
    with np.errstate(divide="ignore"):
        e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    return np.where(a > 0, np.exp2(e - mb), 0.0)


def _rows_cols(shape) -> tuple:
    m = int(shape[0]) if len(shape) >= 1 else 1
    n = int(np.prod(shape[1:], dtype=np.int64)) if len(shape) >= 2 else 1
    return m, n


def _chunks(m: int, n: int, chunk_elems: int, whole: bool):
    rows = m if whole else max(1, chunk_elems // max(n, 1))
    for r0 in range(0, m, rows):
        yield r0, min(m, r0 + rows)


def _ld(info, r0, r1, n) -> np.ndarray:
    return iox.load_tensor_range(info, r0 * n, (r1 - r0) * n).astype(np.float64).reshape(r1 - r0, n)


def _spec(ev_desc: np.ndarray, fro2: float) -> dict:
    ev = np.clip(ev_desc, 0.0, None)
    sig = np.sqrt(ev)
    return {"sigma_top": [float(x) for x in sig[:N_SIGMAS]],
            "top1_energy": float(ev[0] / fro2) if fro2 > 0 and ev.size else None,
            "sigma2_over_sigma1": float(sig[1] / sig[0]) if sig.size > 1 and sig[0] > 0 else None,
            "rank99": svd._rank99(ev, fro2) if fro2 > 0 else 0, "n_singular": int(ev.size)}


# --------------------------------------------------------------------------- 計画 (方法 → 当てはめの形)

def make_plan(method: str, has_base: bool, n_sources: int, spec: dict) -> dict:
    """方法と入力の数から当てはめの形 (fit_space) と期待係数を決める。前提に合わなければ MergeInputError。"""
    srcs = spec.get("sources") or []
    if srcs and len(srcs) != n_sources:
        raise MergeInputError(f"宣言の merge.sources は {len(srcs)} 件、渡した素材は {n_sources} 件 (順番で対応させる)",
                              f"merge.sources in the declaration has {len(srcs)} item(s) but {n_sources} source(s) "
                              "were given (they are matched by order)")
    if n_sources < 1:
        raise MergeInputError("素材 (--source) が 1 つも無い", "no source (--source) was given")
    MERGE_ELEMENTWISE = declare_sections.MERGE_ELEMENTWISE_METHODS
    if method in MERGE_ELEMENTWISE or method == "task_arithmetic":
        if not has_base:
            raise MergeInputError(f"方法 {method} はタスクベクトル (素材 − 原盤) で定義されるので原盤が要る",
                                  f"method {method} is defined on task vectors (source - base), so a base is needed")
    normalize = spec.get("normalize", MERGEKIT_DEFAULT_NORMALIZE.get(method))
    lam = float(spec.get("lambda", 1.0))
    plan = {"method": method, "normalize": normalize, "lambda": lam if method != declare_sections.MERGE_SLERP else None,
            "elementwise": method in MERGE_ELEMENTWISE,
            "consensus": method in declare_sections.MERGE_CONSENSUS_METHODS,
            "hull": method == "ties" and normalize is True,
            "t": None, "granularity": None, "expected": None}
    w = [s.get("weight") for s in srcs] if srcs else [None] * n_sources
    if method == declare_sections.MERGE_SLERP:
        if has_base and n_sources == 1:
            plan["members"] = ["base", "source_1"]
        elif not has_base and n_sources == 2:
            plan["members"] = ["source_1", "source_2"]
        else:
            raise MergeInputError("slerp は 2 つのモデルの補間: 原盤 + 素材 1 つ (t = 0 が原盤)、または原盤なしで"
                                  "素材 2 つ (t = 0 が素材 1)",
                                  "slerp interpolates two models: a base and 1 source (t = 0 is the base), or 2 "
                                  "sources without a base (t = 0 is source 1)")
        plan["fit_space"] = "slerp"
        plan["t"] = spec.get("t")
        plan["granularity"] = spec.get("slerp_granularity", "row")
        return plan
    if method == "linear":
        plan["fit_space"] = "delta" if (has_base and normalize) else "span"
    elif method == UNSPECIFIED:
        plan["fit_space"] = "delta" if has_base else "span"
    else:
        plan["fit_space"] = "delta"
    if all(x is not None for x in w) and method in declare_sections.MERGE_LINEAR_METHODS:
        W = float(sum(w)) if normalize else 1.0
        if W != 0:                      # 正規化ありで重みの和が 0 なら割れないので、期待係数は「なし」のまま
            c = 1.0 if method == "linear" else lam
            plan["expected"] = [c * x / W for x in w]
    plan["weights"] = w
    return plan


# --------------------------------------------------------------------------- テンソルごとの解析

class _Gram:
    """短い側のグラム行列の積算 (行のまとまりごと)。side "right": XᵀX (列数)、"left": XXᵀ (行数、1 まとまり)。"""

    def __init__(self, side, dim):
        self.side = side
        self.G = np.zeros((dim, dim), dtype=np.float64)

    def add(self, X):
        self.G += (X.T @ X) if self.side == "right" else (X @ X.T)


def _top_pair(G: np.ndarray):
    """グラム行列の固有分解 (降順の固有値, 第 1 固有ベクトル)。"""
    ev, V = np.linalg.eigh(G)
    return ev[::-1], V[:, -1].copy()


def _analyze_fit(name, idx, infos, plan, m_dtype, shape, chunk_elems, want_vectors, s_changed):
    """delta / span の当てはめ。返り値 (row の中身, 残差のベクトル or None)。"""
    space = plan["fit_space"]
    k = len(s_changed)
    m, n = _rows_cols(shape)
    is2d = len(shape) == 2
    side = "right" if m >= n else "left"
    whole = side == "left"
    dim = min(m, n)
    act = [i for i in range(k) if s_changed[i]] if space == "delta" else list(range(k))
    ka = len(act)
    mi = infos["merged"]
    bi = infos.get("base") if space == "delta" else None
    sis = [infos[f"source_{i + 1}"] for i in act]
    G = np.zeros((ka, ka))
    bvec = np.zeros(ka)
    yy = mm = 0.0
    want_dtop = space == "delta" and is2d and ka > 0
    GD = _Gram(side, dim) if want_dtop else None
    el = {"n_elements": int(m * n), "n_nonzero_delta": 0, "n_outside_support": 0,
          "n_sign_consistent": 0, "n_in_hull": 0} if plan["elementwise"] else None
    lam = plan.get("lambda") or 1.0

    def load(r0, r1):
        M = _ld(mi, r0, r1, n)
        if bi is not None:
            B = _ld(bi, r0, r1, n)
            Y = M - B
            Z = [(_ld(s, r0, r1, n) - B) for s in sis]
        else:
            B = None
            Y = M
            Z = [_ld(s, r0, r1, n) for s in sis]
        return M, B, Y, Z

    # ---- 1 回目: グラム行列と右辺、D のグラム行列、要素単位の統計
    for r0, r1 in _chunks(m, n, chunk_elems, whole):
        M, B, Y, Z = load(r0, r1)
        mm += float(np.einsum("ij,ij->", M, M))
        yy += float(np.einsum("ij,ij->", Y, Y))
        for a in range(ka):
            bvec[a] += float(np.einsum("ij,ij->", Z[a], Y))
            for c in range(a, ka):
                G[a, c] += float(np.einsum("ij,ij->", Z[a], Z[c]))
        if GD is not None:
            GD.add(Y)
        if el is not None:
            nz = Y != 0
            anyT = np.zeros_like(nz)
            for z in Z:
                anyT |= z != 0
            el["n_nonzero_delta"] += int(nz.sum())
            el["n_outside_support"] += int((nz & ~anyT).sum())
            if plan["consensus"] or plan["hull"]:
                sg = np.sign(Y)
                cons = np.zeros_like(nz)
                for z in Z:
                    cons |= np.sign(z) == sg
                cons &= nz
                el["n_sign_consistent"] += int(cons.sum())
                if plan["hull"]:
                    hi = np.full(Y.shape, -np.inf)
                    lo = np.full(Y.shape, np.inf)
                    for z in Z:
                        same = np.sign(z) == sg
                        hi = np.where(same, np.maximum(hi, z), hi)
                        lo = np.where(same, np.minimum(lo, z), lo)
                    tol = _ulp(np.maximum(np.abs(M), np.abs(B)), m_dtype) / abs(lam)
                    dl = Y / lam
                    inh = cons & (dl >= lo - tol) & (dl <= hi + tol)
                    el["n_in_hull"] += int(inh.sum())
        del M, B, Y, Z
    G = np.triu(G) + np.triu(G, 1).T

    # ---- 係数
    coef_a = np.zeros(ka)
    rank, cond = 0, None
    if ka:
        coef_a, _, rank, sv = np.linalg.lstsq(G, bvec, rcond=SOLVE_RCOND)
        cond = float(sv[0] / sv[-1]) if sv.size and sv[-1] > 0 else None
    identifiable = ka > 0 and rank == ka

    dtop = None
    if GD is not None and yy > 0:
        evD, vecD = _top_pair(GD.G)
        sD = math.sqrt(max(evD[0], 0.0))
        dtop = {"ev": evD, "vec": vecD, "sigma": sD}
    del GD

    # ---- 2 回目: 残差と床、残差と床のグラム行列、D の第 1 方向への射影
    rr = nn = 0.0
    GR = _Gram(side, dim) if is2d else None
    GN = _Gram(side, dim) if is2d else None
    proj = np.zeros(ka)
    for r0, r1 in _chunks(m, n, chunk_elems, whole):
        M, B, Y, Z = load(r0, r1)
        fitted = np.zeros_like(Y)
        for a in range(ka):
            fitted += coef_a[a] * Z[a]
        R = Y - fitted
        model = (B + fitted) if B is not None else fitted
        N = direction.round_to_dtype(model, m_dtype) - model
        rr += float(np.einsum("ij,ij->", R, R))
        nn += float(np.einsum("ij,ij->", N, N))
        if GR is not None:
            GR.add(R)
            GN.add(N)
        if dtop is not None and dtop["sigma"] > 0:
            if side == "right":
                v = dtop["vec"]
                u_b = (Y @ v) / dtop["sigma"]
                for a in range(ka):
                    proj[a] += float(u_b @ (Z[a] @ v))
            else:
                u = dtop["vec"]
                v = (Y.T @ u) / dtop["sigma"]
                for a in range(ka):
                    proj[a] = float(u @ (Z[a] @ v))
        del M, B, Y, Z, fitted, R, model, N

    y_norm, m_norm = math.sqrt(yy), math.sqrt(mm)
    r_norm, n_norm = math.sqrt(rr), math.sqrt(nn)
    coef = [None] * k
    se = [None] * k
    for a, i in enumerate(act):
        coef[i] = float(coef_a[a]) if identifiable else None
    if identifiable and ka:
        dof = max(m * n - ka, 1)
        try:
            Ginv = np.linalg.inv(G)
            for a, i in enumerate(act):
                se[i] = _f(math.sqrt(max(rr / dof * Ginv[a, a], 0.0)))
        except np.linalg.LinAlgError:
            pass
    exp = plan.get("expected")
    exp_t = [None] * k
    diff = [None] * k
    if exp is not None:
        for i in range(k):
            if coef[i] is not None:
                exp_t[i] = float(exp[i])
                diff[i] = coef[i] - exp[i]
    fit = {"space": space, "active_sources": [i + 1 for i in act], "n_active": ka,
           "gram_rank": int(rank), "gram_cond": cond, "identifiable": bool(identifiable),
           "coef": coef, "coef_expected": exp_t, "coef_diff": diff, "coef_stderr": se,
           "coef_diff_abs_max": max((abs(x) for x in diff if x is not None), default=None),
           "target_norm": y_norm, "merged_norm": m_norm,
           "residual_rel_target": (r_norm / y_norm) if y_norm > 0 else None,
           "residual_rel_merged": (r_norm / m_norm) if m_norm > 0 else None,
           "floor_dtype": m_dtype, "floor_rel_merged": (n_norm / m_norm) if m_norm > 0 else None,
           "floor_ratio": (r_norm / n_norm) if n_norm > 0 else (0.0 if r_norm == 0 else None)}
    if exp is not None:
        fit["min_abs_expected_active"] = min((abs(exp[i]) for i in act if exp[i] != 0), default=None)
    out = {"fit": fit}
    # 帰属と打ち消し
    if ka and identifiable:
        cn = [abs(coef_a[a]) * math.sqrt(max(G[a, a], 0.0)) for a in range(ka)]
        fit_norm = math.sqrt(max(float(coef_a @ G @ coef_a), 0.0))
        attr = {"contrib_norm_rel": [None] * k, "explained_share": [None] * k,
                "cancellation_ratio": (sum(cn) / fit_norm) if fit_norm > 0 else None,
                "definition": "contrib_norm_rel = ||c_i T_i|| / ||target||; explained_share = "
                              "c_i <T_i, target> / ||target||^2; cancellation_ratio = sum ||c_i T_i|| / "
                              "||sum c_i T_i|| (>= 1; large = strong cancellation between sources)"}
        for a, i in enumerate(act):
            attr["contrib_norm_rel"][i] = cn[a] / y_norm if y_norm > 0 else None
            attr["explained_share"][i] = float(coef_a[a] * bvec[a]) / yy if yy > 0 else None
        out["attribution"] = attr
    if dtop is not None and dtop["sigma"] > 0 and identifiable:
        d1e = dtop["sigma"] ** 2 / yy
        efr = [None] * k
        cfr = [None] * k
        prj = [None] * k
        for a, i in enumerate(act):
            prj[i] = float(proj[a])
            cfr[i] = float(coef_a[a] * proj[a] / dtop["sigma"])
            efr[i] = float(proj[a] ** 2 / G[a, a]) if G[a, a] > 0 else None
        mx = max((x for x in efr if x is not None), default=None)
        out["emergence"] = {
            "d_sigma1_rel": dtop["sigma"] / y_norm, "d_top1_energy": d1e,
            "proj": prj, "contrib_frac": cfr, "source_energy_frac": efr,
            "emergence_ratio": (d1e / mx) if mx else None,
            "definition": "(u, v) = top singular pair of D = M - B; proj_i = u^T T_i v; contrib_frac_i = "
                          "c_i proj_i / sigma1(D); source_energy_frac_i = proj_i^2 / ||T_i||^2; "
                          "emergence_ratio = top1_energy(D) / max_i source_energy_frac_i (observation only)"}
    if el is not None:
        nzd = el["n_nonzero_delta"]
        el["outside_support_frac"] = el["n_outside_support"] / el["n_elements"] if el["n_elements"] else None
        if plan["consensus"] or plan["hull"]:
            el["sign_consistent_frac"] = (el["n_sign_consistent"] / nzd) if nzd else 1.0
        else:
            el.pop("n_sign_consistent")
        if plan["hull"]:
            el["hull_frac"] = (el["n_in_hull"] / nzd) if nzd else 1.0
            el["hull_note"] = ("observation: D/lambda within [min, max] of the same-sign T_i values "
                               "(the range of a weighted mean over a same-sign subset), 1 ulp tolerance")
        else:
            el.pop("n_in_hull")
        out["elementwise"] = el
    vec = None
    if GR is not None:
        want_vec = want_vectors and rr > 0
        if want_vec:
            evR, vR = _top_pair(GR.G)
        else:
            evR = np.linalg.eigvalsh(GR.G)[::-1]
        evN = np.linalg.eigvalsh(GN.G)[::-1]
        rs, ns = _spec(evR, rr), _spec(evN, nn)
        out["residual_spectral"] = {
            "residual": rs, "noise_sigma_top": ns["sigma_top"],
            "ratio": (rs["sigma_top"][0] / ns["sigma_top"][0]) if ns["sigma_top"] and ns["sigma_top"][0] > 0
            else (0.0 if rr == 0 else None),
            "sigma1_rel_merged": (rs["sigma_top"][0] / m_norm) if m_norm > 0 and rs["sigma_top"] else None,
            "gram_side": side}
        if want_vec and evR[0] > 0:
            vec = _residual_vectors(load, m, n, chunk_elems, whole, side, coef_a, ka, vR,
                                    math.sqrt(evR[0]))
    return out, vec


def _residual_vectors(load, m, n, chunk_elems, whole, side, coef_a, ka, vec, sigma):
    """3 回目: 残差 R の第 1 特異ベクトル (u: 行, v: 列)。符号は svd.normalize_sign で正規化。"""
    us = []
    v_full = None
    for r0, r1 in _chunks(m, n, chunk_elems, whole):
        M, B, Y, Z = load(r0, r1)
        R = Y.copy()
        for a in range(ka):
            R -= coef_a[a] * Z[a]
        if side == "right":
            us.append((R @ vec) / sigma)
        else:
            v_full = (R.T @ vec) / sigma
        del M, B, Y, Z, R
    if side == "right":
        u, v = np.concatenate(us), vec
    else:
        u, v = vec, v_full
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    u, v, _ = svd.normalize_sign(u, v)
    return u, v


def _slerp_coefs(a, b, c, t):
    """mergekit の slerp の行ごとの重み (s0, s1) と、線形補間に落ちた行の印。"""
    na = np.sqrt(a)
    nb = np.sqrt(c)
    na = np.where(na <= SLERP_NORM_EPS, 1.0, na)
    nb = np.where(nb <= SLERP_NORM_EPS, 1.0, nb)
    dot = np.clip(b / (na * nb), -1.0, 1.0)
    lerp = np.abs(dot) > SLERP_DOT_THRESHOLD
    th = np.arccos(np.where(lerp, 0.0, dot))
    st = np.sin(th)
    st = np.where(lerp, 1.0, st)
    s0 = np.where(lerp, 1.0 - t, np.sin((1.0 - t) * th) / st)
    s1 = np.where(lerp, t, np.sin(t * th) / st)
    return s0, s1, lerp


def _slerp_resid2(t, A, Bx, C, P, Q, MM):
    """行ごとの統計から ‖M − (s0·X0 + s1·X1)‖² を計算する (s0, s1 は t と行の角度から)。"""
    s0, s1, _ = _slerp_coefs(A, Bx, C, t)
    return float(np.sum(MM - 2 * s0 * P - 2 * s1 * Q + s0 * s0 * A + 2 * s0 * s1 * Bx + s1 * s1 * C))


def fit_slerp_t(A, Bx, C, P, Q, MM, lo=-1.0, hi=2.0, step=0.01) -> float:
    """残差を最小にする t (格子で粗く探し、黄金分割で区間を 1e-10 まで狭める)。決定的。

    残差は最小の近くで平らで、2 点の差が丸め誤差に埋もれるので、返る t の精度は約 1e-7。"""
    grid = np.arange(lo, hi + step / 2, step)
    vals = [_slerp_resid2(t, A, Bx, C, P, Q, MM) for t in grid]
    j = int(np.argmin(vals))
    a, b = grid[max(j - 1, 0)], grid[min(j + 1, grid.size - 1)]
    g = (math.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = _slerp_resid2(c, A, Bx, C, P, Q, MM), _slerp_resid2(d, A, Bx, C, P, Q, MM)
    while b - a > 1e-10:
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = _slerp_resid2(c, A, Bx, C, P, Q, MM)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = _slerp_resid2(d, A, Bx, C, P, Q, MM)
    return float((a + b) / 2)


def _analyze_slerp(name, idx, infos, plan, m_dtype, shape, chunk_elems, want_vectors):
    """slerp: 行ごと (または全体) の角度で決まる重みのモデルとの残差。係数は t 1 つ (当てはめた t̂ と申告の t)。"""
    m, n = _rows_cols(shape)
    is2d = len(shape) == 2
    side = "right" if m >= n else "left"
    whole = side == "left"
    dim = min(m, n)
    x0i, x1i = infos[plan["members"][0]], infos[plan["members"][1]]
    mi = infos["merged"]
    t_decl = plan["t"]
    rowwise = plan["granularity"] == "row"
    A, Bx, C, P, Q, MM = (np.zeros(m) for _ in range(6))

    def load(r0, r1):
        return _ld(x0i, r0, r1, n), _ld(x1i, r0, r1, n), _ld(mi, r0, r1, n)

    for r0, r1 in _chunks(m, n, chunk_elems, whole):
        X0, X1, M = load(r0, r1)
        A[r0:r1] = np.einsum("ij,ij->i", X0, X0)
        Bx[r0:r1] = np.einsum("ij,ij->i", X0, X1)
        C[r0:r1] = np.einsum("ij,ij->i", X1, X1)
        P[r0:r1] = np.einsum("ij,ij->i", X0, M)
        Q[r0:r1] = np.einsum("ij,ij->i", X1, M)
        MM[r0:r1] = np.einsum("ij,ij->i", M, M)
    mm = float(MM.sum())
    if not rowwise:
        A, Bx, C, P, Q, MM = (np.array([x.sum()]) for x in (A, Bx, C, P, Q, MM))
    t_fit = fit_slerp_t(A, Bx, C, P, Q, MM)
    t_use = float(t_decl) if t_decl is not None else t_fit
    s0, s1, lerp = _slerp_coefs(A, Bx, C, t_use)

    rr = nn = 0.0
    GR = _Gram(side, dim) if is2d else None
    GN = _Gram(side, dim) if is2d else None
    for r0, r1 in _chunks(m, n, chunk_elems, whole):
        X0, X1, M = load(r0, r1)
        sl = slice(r0, r1) if rowwise else slice(0, 1)
        model = s0[sl][:, None] * X0 + s1[sl][:, None] * X1
        R = M - model
        N = direction.round_to_dtype(model, m_dtype) - model
        rr += float(np.einsum("ij,ij->", R, R))
        nn += float(np.einsum("ij,ij->", N, N))
        if GR is not None:
            GR.add(R)
            GN.add(N)
    m_norm = math.sqrt(mm)
    r_norm, n_norm = math.sqrt(rr), math.sqrt(nn)
    r2_fit = _slerp_resid2(t_fit, A, Bx, C, P, Q, MM)
    sl = {"granularity": plan["granularity"], "t_declared": t_decl, "t_fit": t_fit,
          "residual_from": "declared_t" if t_decl is not None else "fitted_t",
          "n_groups": int(A.size), "n_groups_lerp": int(lerp.sum()),
          "weights_median": [float(np.median(s0)), float(np.median(s1))],
          "fitted_t_residual_rel_merged": math.sqrt(max(r2_fit, 0.0)) / m_norm if m_norm > 0 else None,
          "definition": "per group (row of the [out, -1] view, or the whole tensor): s0 = sin((1-t)th)/sin th, "
                        "s1 = sin(t th)/sin th, cos th = <x0, x1> / (|x0| |x1|) (|x| <= 1e-8 -> 1); "
                        "lerp (1-t, t) when |cos th| > 0.9995; t_fit minimizes ||M - model(t)||"}
    fit = {"space": "slerp", "merged_norm": m_norm, "target_norm": m_norm,
           "residual_rel_target": (r_norm / m_norm) if m_norm > 0 else None,
           "residual_rel_merged": (r_norm / m_norm) if m_norm > 0 else None,
           "floor_dtype": m_dtype, "floor_rel_merged": (n_norm / m_norm) if m_norm > 0 else None,
           "floor_ratio": (r_norm / n_norm) if n_norm > 0 else (0.0 if r_norm == 0 else None),
           "identifiable": True, "coef": [t_fit], "coef_expected": [t_decl],
           "coef_diff": [t_fit - t_decl] if t_decl is not None else [None],
           "coef_diff_abs_max": abs(t_fit - t_decl) if t_decl is not None else None,
           "coef_is": "t"}
    if t_decl is not None:
        fit["min_abs_expected_active"] = min(abs(float(t_decl)), abs(1.0 - float(t_decl))) or None
    out = {"fit": fit, "slerp": sl}
    if GR is not None:
        evR = np.linalg.eigvalsh(GR.G)[::-1]
        evN = np.linalg.eigvalsh(GN.G)[::-1]
        rs, ns = _spec(evR, rr), _spec(evN, nn)
        out["residual_spectral"] = {
            "residual": rs, "noise_sigma_top": ns["sigma_top"],
            "ratio": (rs["sigma_top"][0] / ns["sigma_top"][0]) if ns["sigma_top"] and ns["sigma_top"][0] > 0
            else (0.0 if rr == 0 else None),
            "sigma1_rel_merged": (rs["sigma_top"][0] / m_norm) if m_norm > 0 and rs["sigma_top"] else None,
            "gram_side": side}
    return out, None


# --------------------------------------------------------------------------- 本体

def _load_decl(declaration):
    if isinstance(declaration, str):
        return declare.load(declaration), os.path.abspath(declaration)
    if isinstance(declaration, dict):
        declare.validate(declaration)
        return declaration, None
    return None, None


def run_mergecheck(base_dir: str | None, merged_dir: str, source_dirs: list, declaration=None,
                   method: str | None = None, workers: int = 4, adapter: str | None = None,
                   chunk_elems: int = DEFAULT_CHUNK_ELEMS, vectors_out: str | None = None,
                   progress: Callable[[str], None] | None = None) -> dict:
    """mergecheck を実行し、kbi.report (check="mergecheck") を返す。

    base_dir: 原盤 (None なら原盤なしの形)。source_dirs: 素材のフォルダ (宣言の merge.sources と同じ順)。
    method: 宣言が無いときの方法 (宣言があればその merge.method。食い違えば MergeInputError)。
    vectors_out: 残差 R の第 1 特異ベクトルの npz (キー ``<tensor>::u1`` / ``::v1``)。
    """
    log = progress or (lambda s: None)
    decl, decl_src = _load_decl(declaration)
    spec = (decl or {}).get("merge") or {}
    dm = spec.get("method")
    if method and dm and method != dm:
        raise MergeInputError(f"method {method!r} が宣言の merge.method {dm!r} と違う",
                              f"method {method!r} differs from merge.method {dm!r} in the declaration")
    meth = dm or method or UNSPECIFIED
    if meth != UNSPECIFIED and meth not in declare_sections.MERGE_METHODS:
        raise MergeInputError(f"未知の方法 {meth!r} (使える方法: {list(declare_sections.MERGE_METHODS)})",
                              f"unknown method {meth!r} (methods: {list(declare_sections.MERGE_METHODS)})")
    has_base = base_dir is not None
    k = len(source_dirs)
    plan = make_plan(meth, has_base, k, spec)

    idx = {"merged": io.ShardIndex.from_dir(merged_dir)}
    if has_base:
        idx["base"] = io.ShardIndex.from_dir(base_dir)
    for i, d in enumerate(source_dirs):
        idx[f"source_{i + 1}"] = io.ShardIndex.from_dir(d)
    labels = list(idx)
    ref = "base" if has_base else "source_1"
    src_labels = [f"source_{i + 1}" for i in range(k)]
    ad = adapters.detect(merged_dir, name=adapter)

    # ---- 1. ハッシュと指紋
    hashes = {}
    for lab in labels:
        log(f"hashing {lab} ({len(idx[lab].tensors)} tensors)")
        hashes[lab] = io.hash_tensors(idx[lab], idx[lab].names(), workers=workers)
    fps = {lab: model_fingerprint(idx[lab], hashes[lab]) for lab in labels}

    # ---- 2. キー集合と分類
    mk, rk = set(idx["merged"].tensors), set(idx[ref].tensors)
    keyset = {"reference": ref,
              "only_in_merged": sorted(mk - rk), "only_in_reference": sorted(rk - mk),
              "dtype_diff": [], "shape_diff": [],
              "missing_in_members": {}}
    for n in sorted(mk & rk):
        a, b = idx["merged"][n], idx[ref][n]
        if a.dtype != b.dtype:
            keyset["dtype_diff"].append({"tensor": n, "reference": b.dtype, "merged": a.dtype})
        if a.shape != b.shape:
            keyset["shape_diff"].append({"tensor": n, "reference": list(b.shape), "merged": list(a.shape)})
    for lab in labels:
        if lab in ("merged", ref):
            continue
        miss = sorted((mk & rk) - set(idx[lab].tensors))
        if miss:
            keyset["missing_in_members"][lab] = miss
    rows, units = [], []
    cls_lists = {"changed_by_sources": [], "changed_outside_sources": [],
                 "sources_changed_merged_unchanged": []}
    src_changed_count = [0] * k
    m_changed_count = 0
    vec_save = {}
    common = sorted(mk & rk)
    exempt_pat = list(spec.get("exempt_tensors") or [])
    for n in common:
        present = all(n in idx[lab] for lab in labels)
        hm, hr = hashes["merged"][n], hashes[ref][n]
        m_ch = hm != hr
        s_ch = []
        for i, lab in enumerate(src_labels):
            if lab == ref:
                s_ch.append(False)
            else:
                s_ch.append(n in idx[lab] and hashes[lab][n] != hr)
        if m_ch:
            m_changed_count += 1
        for i in range(k):
            src_changed_count[i] += int(s_ch[i])
        if not m_ch and not any(s_ch):
            continue
        cls = ("changed_by_sources" if m_ch and any(s_ch) else
               "changed_outside_sources" if m_ch else "sources_changed_merged_unchanged")
        cls_lists[cls].append(n)
        mt = idx["merged"][n]
        role = ad.resolve(n, mt.shape).to_dict()
        row = {"tensor": n, "shape": list(mt.shape), "role": role, "class": cls,
               "changed": {"merged": m_ch, "sources": s_ch},
               "dtype": {lab: (idx[lab][n].dtype if n in idx[lab] else None) for lab in labels},
               "exempt": any(fnmatch.fnmatchcase(n, p) for p in exempt_pat)}
        shapes_ok = present and all(idx[lab][n].shape == mt.shape for lab in labels)
        dtypes_ok = present and all(idx[lab][n].dtype in FLOAT_DTYPES for lab in labels)
        units.append(n)
        if not present:
            row["status"] = "skipped_missing_in_member"
            rows.append(row)
            continue
        if not (shapes_ok and dtypes_ok):
            row["status"] = "skipped_dtype_or_shape"
            rows.append(row)
            continue
        infos = {lab: idx[lab][n] for lab in labels}
        if plan["fit_space"] == "slerp":
            res, vec = _analyze_slerp(n, idx, infos, plan, mt.dtype, mt.shape, chunk_elems,
                                      bool(vectors_out))
        else:
            # span / 原盤なしでは、素材が基準 (素材 1) と同じでも当てはめに入れる
            sc = s_ch if plan["fit_space"] == "delta" else [True] * k
            res, vec = _analyze_fit(n, idx, infos, plan, mt.dtype, mt.shape, chunk_elems,
                                    bool(vectors_out), sc)
        row["status"] = "analyzed"
        row.update(res)
        if vec is not None:
            vec_save[f"{n}::u1"], vec_save[f"{n}::v1"] = vec
            row["vectors_saved"] = 1
        rows.append(row)
        fr = row["fit"].get("floor_ratio")
        sr = (row.get("residual_spectral") or {}).get("ratio")
        log(f"{len(rows)} {n} {cls} floor_ratio={fr} spec_ratio={sr} coef={row['fit'].get('coef')}")

    classification = {"counts": {"merged_changed_vs_reference": m_changed_count,
                                 "sources_changed_vs_reference": src_changed_count,
                                 "n_units": len(units), **{c: len(v) for c, v in cls_lists.items()}},
                      **cls_lists}
    results = {
        "method": meth, "fit_space": plan["fit_space"],
        "plan": dict(plan),
        "members": {"labels": labels, "reference": ref, "has_base": has_base,
                    "sources": [{"label": lab, "name": ((spec.get("sources") or [{}] * k)[i]).get("name")}
                                for i, lab in enumerate(src_labels)]},
        "fingerprints": fps,
        "keyset": keyset,
        "classification": classification,
        "tensor_sha256": {n: {lab: hashes[lab].get(n) for lab in labels} for n in units},
        "rows": rows,
    }
    results["summary"] = _summarize(rows, k)
    results["ranking"] = _ranking(rows)
    results["limitations"] = list(LIMITATIONS)
    if vectors_out:
        results["vectors"] = {"n_tensors": len(vec_save) // 2, "keys": "<tensor>::u1 / <tensor>::v1",
                              "of": "residual R (top singular pair, sign-normalized)"}
        if vec_save:
            os.makedirs(os.path.dirname(os.path.abspath(vectors_out)), exist_ok=True)
            np.savez(vectors_out, **vec_save)
    dc = check_declaration(decl, results, plan, fps)
    results["declaration_check"] = dc
    results["verdict"] = dc["verdict"]
    results["verdict_notes"] = dc.get("verdict_notes", [])

    params = {"method": meth, "fit_space": plan["fit_space"], "adapter": ad.name,
              "declaration_sha256": declare.digest(decl), "chunk_elems": int(chunk_elems),
              "solve": "least squares on the k x k Gram matrix (float64), numpy.linalg.lstsq rcond 1e-12",
              "floor": "fitted model weights rounded to the merged tensor's dtype (computed, not approximated)",
              "spectra": "short-side Gram matrix accumulated over row chunks (float64) + numpy.linalg.eigh",
              "mergekit_default_normalize": dict(MERGEKIT_DEFAULT_NORMALIZE),
              "slerp_constants": {"dot_threshold": SLERP_DOT_THRESHOLD, "norm_eps": SLERP_NORM_EPS}}
    inputs = {lab: idx[lab].describe() for lab in labels}
    notes = [
        "verdict 'not_judged' means no declaration / empty merge section / no content rule / coverage gap / "
        "elementwise method (see declaration_check.not_judged_reason)",
        "floor_ratio = ||R||_F / ||N||_F, N = round_to_merged_dtype(model) - model; "
        "residual_spectral.ratio = sigma1(R) / sigma1(N) (2-D tensors only)",
        "fit_space 'delta': D = M - B ~ sum c_i (S_i - B); 'span': M ~ sum c_i S_i; 'slerp': per-row "
        "(or whole-tensor) interpolation of two members, t = 0 is the first member",
        "coef_stderr assumes independent residual elements (a rough guide, not a confidence interval)",
        "emergence / attribution / elementwise.hull_frac / ranking are observations and do not affect the verdict",
    ] + LIMITATIONS
    return json_schema.make_report(CHECK, inputs, params, results, notes,
                                   runinfo={"declaration_path": decl_src,
                                            "vectors_out": os.path.abspath(vectors_out) if vectors_out else None})


def _summarize(rows: list, k: int) -> dict:
    an = [r for r in rows if r.get("status") == "analyzed"]
    fit = [r["fit"] for r in an]
    out = {"n_rows": len(rows), "n_analyzed": len(an),
           "n_skipped": len(rows) - len(an),
           "floor_ratio": _summary([f.get("floor_ratio") for f in fit]),
           "residual_rel_target": _summary([f.get("residual_rel_target") for f in fit]),
           "residual_rel_merged": _summary([f.get("residual_rel_merged") for f in fit]),
           "residual_spectral_ratio": _summary([(r.get("residual_spectral") or {}).get("ratio") for r in an]),
           "residual_top1_energy": _summary([((r.get("residual_spectral") or {}).get("residual") or {})
                                             .get("top1_energy") for r in an]),
           "gram_cond": _summary([f.get("gram_cond") for f in fit]),
           "coef_diff_abs_max": _summary([f.get("coef_diff_abs_max") for f in fit])}
    per = []
    for i in range(k):
        lin = [f for f in fit if f.get("space") != "slerp"]
        cs = [f["coef"][i] for f in lin if isinstance(f.get("coef"), list) and f["coef"][i] is not None]
        ds = [f["coef_diff"][i] for f in lin if isinstance(f.get("coef_diff"), list)
              and f["coef_diff"][i] is not None]
        sh = [r["attribution"]["explained_share"][i] for r in an if r.get("attribution")
              and r["attribution"]["explained_share"][i] is not None]
        per.append({"source": i + 1, "coef": _summary(cs), "coef_diff": _summary(ds),
                    "explained_share": _summary(sh)})
    out["per_source"] = per
    ts = [f["coef"][0] for f in fit if f.get("space") == "slerp"]
    if ts:
        out["slerp_t_fit"] = _summary(ts)
    out["cancellation_ratio"] = _summary([(r.get("attribution") or {}).get("cancellation_ratio") for r in an])
    out["emergence_ratio"] = _summary([(r.get("emergence") or {}).get("emergence_ratio") for r in an])
    el = [r["elementwise"] for r in an if r.get("elementwise")]
    if el:
        tot = {key: int(sum(e.get(key, 0) for e in el)) for key in
               ("n_elements", "n_nonzero_delta", "n_outside_support", "n_sign_consistent", "n_in_hull")}
        tot["sign_consistent_frac_min"] = (_summary([e.get("sign_consistent_frac") for e in el]) or {}).get("min")
        tot["hull_frac_min"] = (_summary([e.get("hull_frac") for e in el]) or {}).get("min")
        out["elementwise"] = tot
    return out


def _ranking(rows: list) -> dict:
    """後段の検査の対象を絞るための並べ替え (上位 RANK_TOP 件。観察値で、判定ではない)。"""
    an = [r for r in rows if r.get("status") == "analyzed"]
    getters = {
        "floor_ratio": lambda r: r["fit"].get("floor_ratio"),
        "residual_spectral_ratio": lambda r: (r.get("residual_spectral") or {}).get("ratio"),
        "emergence_ratio": lambda r: (r.get("emergence") or {}).get("emergence_ratio"),
        "cancellation_ratio": lambda r: (r.get("attribution") or {}).get("cancellation_ratio"),
    }
    out = {}
    for key, g in getters.items():
        vals = [(g(r), r["tensor"]) for r in an if g(r) is not None and math.isfinite(g(r))]
        vals.sort(key=lambda x: (-x[0], x[1]))
        out[key] = [{"tensor": t, key: v} for v, t in vals[:RANK_TOP]]
    return out


# --------------------------------------------------------------------------- 宣言照合

def _rule(name, checked, failures, declared, source="declared", kind=declare.CONTENT, covers=None,
          restated=False, vacuous=None):
    r = {"rule": name, "declared": declared, "ok": not failures, "n_checked": checked,
         "n_failed": len(failures), "failures": failures[:declare.MAX_LISTED], "source": source,
         "kind": kind}
    if restated:
        r["restated"] = True
    if covers is not None:
        r["covers"] = sorted(set(covers))
    if vacuous:
        declare.flag_vacuous(r, vacuous)
    return r


def check_declaration(decl: dict | None, results: dict, plan: dict, fps: dict) -> dict:
    """mergecheck の results を宣言の merge 節と照合する。節が無い・空なら not_judged。"""
    sp = (decl or {}).get("merge") or {}
    if not decl or not sp:
        d = declare.no_declaration("no declaration" if not decl else
                                   "the declaration has no (or an empty) merge section")
        return {"verdict": "not_judged", "declaration": None if not decl else {"name": decl.get("name")},
                "note": "no declaration (merge section); statistics only, no verdict", **d}
    declare.validate(decl)
    rows = results["rows"]
    ks = results["keyset"]
    rules = []
    for key, cnt, label in (("allow_added", len(ks["only_in_merged"]), "only_in_merged"),
                            ("allow_removed", len(ks["only_in_reference"]), "only_in_reference"),
                            ("allow_dtype_change", len(ks["dtype_diff"]), "dtype_diff"),
                            ("allow_shape_change", len(ks["shape_diff"]), "shape_diff")):
        allowed = sp.get(key, False) is True
        fails = [] if allowed or cnt == 0 else [{"count": cnt, "kind": label}]
        rules.append(_rule(f"merge.{key}", 1, fails, allowed, "declared" if allowed else "default",
                           declare.STRUCTURAL, restated=(key in sp and not allowed)))
    skipped = [{"tensor": r["tensor"], "status": r["status"]} for r in rows
               if r.get("status", "").startswith("skipped") and not r.get("exempt")]
    allowed = sp.get("allow_unanalyzed", False) is True
    rules.append(_rule("merge.allow_unanalyzed", len(rows), [] if allowed else skipped, allowed,
                       "declared" if allowed else "default", declare.STRUCTURAL,
                       restated=("allow_unanalyzed" in sp and not allowed)))
    outside = [{"tensor": r["tensor"]} for r in rows
               if r["class"] == "changed_outside_sources" and not r.get("exempt")]
    rules.append(_rule("merge.changed_outside_sources", len(rows), outside,
                       "no tensor may change unless a source changes it (exempt_tensors excluded)",
                       "default", declare.STRUCTURAL))
    # 指紋
    fp_fails, fp_n = [], 0
    bdecl = sp.get("base") or {}
    if "fingerprint" in bdecl:
        fp_n += 1
        if fps.get("base") != bdecl["fingerprint"]:
            fp_fails.append({"member": "base", "declared": bdecl["fingerprint"], "actual": fps.get("base")})
    for i, s in enumerate(sp.get("sources") or []):
        if "fingerprint" in s:
            fp_n += 1
            lab = f"source_{i + 1}"
            if fps.get(lab) != s["fingerprint"]:
                fp_fails.append({"member": lab, "declared": s["fingerprint"], "actual": fps.get(lab)})
    if fp_n:
        rules.append(_rule("merge.fingerprints", fp_n, fp_fails, "declared fingerprints",
                           kind=declare.STRUCTURAL))

    judged = [r for r in rows if r.get("status") == "analyzed" and not r.get("exempt")]

    def num_rule(key, getter, cmp, label, applicable=lambda r: True, total=lambda r: None):
        if key not in sp:
            return
        th = sp[key]
        fails, cov, vac, n = [], set(), {}, 0
        for r in judged:
            if not applicable(r):
                continue
            n += 1
            v = getter(r)
            why = declare.vacuous_reason(f"merge.{key}", th, total(r))
            if why:
                vac[r["tensor"]] = why
            elif v is not None:
                cov.add(r["tensor"])
            if v is None or not cmp(v, th):
                fails.append({"tensor": r["tensor"], label: v})
        rules.append(_rule(f"merge.{key}", n, fails, th, covers=cov, vacuous=vac))

    def fit(r):
        return r.get("fit") or {}

    def coef_applicable(r):
        if fit(r).get("space") == "slerp":
            return (r.get("slerp") or {}).get("t_declared") is not None
        return fit(r).get("n_active", 0) > 0

    def le(v, t):
        return v <= t

    num_rule("residual_floor_ratio_max", lambda r: fit(r).get("floor_ratio"), le, "floor_ratio")
    num_rule("residual_rel_max", lambda r: fit(r).get("residual_rel_target"), le, "residual_rel_target")
    num_rule("residual_spectral_ratio_max", lambda r: (r.get("residual_spectral") or {}).get("ratio"), le,
             "residual_spectral_ratio",
             applicable=lambda r: len(r["shape"]) == 2)
    num_rule("coef_abs_tol", lambda r: fit(r).get("coef_diff_abs_max"), le, "coef_diff_abs_max",
             applicable=coef_applicable, total=lambda r: fit(r).get("min_abs_expected_active"))
    el = lambda r: r.get("elementwise") or {}                  # noqa: E731
    num_rule("max_outside_support_elements", lambda r: el(r).get("n_outside_support"), le,
             "n_outside_support", applicable=lambda r: bool(r.get("elementwise")),
             total=lambda r: el(r).get("n_elements"))
    num_rule("min_sign_consistent_frac", lambda r: el(r).get("sign_consistent_frac"),
             lambda v, t: v >= t, "sign_consistent_frac", applicable=lambda r: bool(r.get("elementwise")))

    units = sorted(r["tensor"] for r in rows if not r.get("exempt"))
    cov = declare.coverage_from(units, rules, "tensor (changed in the merged model or in a source)")
    declare.strip_covers(rules)
    meth = plan["method"]
    applicable = (declare_sections.MERGE_ELEMENTWISE_RULES if plan["elementwise"] else declare_sections.MERGE_FIT_RULES)
    undeclared = [f"merge.{k}" for k in applicable if k not in sp
                  and not (k == "min_sign_consistent_frac" and not plan["consensus"])]
    flat = {f"merge.{k}": v for k, v in sp.items() if f"merge.{k}" in MERGE_DEFAULTS}
    relaxed = declare.relaxed_defaults(flat, MERGE_DEFAULTS)
    notes = []
    ex = sorted(r["tensor"] for r in rows if r.get("exempt"))
    if ex:
        relaxed.append({"rule": "merge.exempt_tensors", "default": [], "declared": list(sp["exempt_tensors"])})
        notes.append(f"{len(ex)} tensor(s) were exempted by merge.exempt_tensors and are not judged: "
                     + ", ".join(ex[:10]) + (" ..." if len(ex) > 10 else ""))
    verdict, info = declare.finalize(decl, rules, undeclared, coverage=cov, notes=notes, relaxed=relaxed)
    if plan["elementwise"] and verdict in ("pass", declare.VERDICT_SELF):
        verdict = "not_judged"
        info["not_judged_reason"] = (
            f"method {meth!r} is elementwise: mergecheck checks only necessary conditions derived from the "
            "method's definition (support containment / sign consistency); trimming, sign election and "
            "dropping are not reproduced (unsupported), so no pass is given")
        info["verdict_notes"] = [x for x in info["verdict_notes"]
                                 if not x.startswith("all rules satisfied")] + [info["not_judged_reason"]]
        info.pop("verdict_note", None)
    return {"verdict": verdict,
            "declaration": {"name": decl.get("name"), "provenance": decl.get("provenance"),
                            "provenance_source": decl.get("provenance_source"),
                            "provenance_note": decl.get("provenance_note"), "method": meth},
            "rules": rules, **info}


# --------------------------------------------------------------------------- lens.derived への受け渡し

def as_lens_source(report: dict) -> dict:
    """mergecheck のレポートから、lens_derived.directions_from_shape に渡せる shape 形の dict を作る。

    残差 R の第 1 特異ベクトルを保存したテンソルだけを ``status = "analyzed"`` の行にする (rank99 は 1 に
    切り詰める。npz には第 1 成分しか無い)。``kbi lens`` の CLI は check = "shape" のレポートしか受け付けない
    ので、この dict は Python API (``directions_from_shape(npz, dict, adapter)``) で渡す。"""
    rows = []
    for r in report["results"]["rows"]:
        if r.get("status") != "analyzed" or not r.get("vectors_saved"):
            continue
        rs = (r.get("residual_spectral") or {}).get("residual") or {}
        rows.append({"tensor": r["tensor"], "parent": r["tensor"], "expert": None, "role": r["role"],
                     "status": "analyzed",
                     "spectral": {"rank99": 1, "top1_energy": rs.get("top1_energy")}})
    return {"schema": report.get("schema"), "check": "shape", "inputs": report.get("inputs"),
            "results": {"rows": rows, "verdict": report["results"].get("verdict"),
                        "derived_from": CHECK}}
