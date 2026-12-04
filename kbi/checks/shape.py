"""shape 検査: ①変更テンソルの列挙 ②ΔW のスペクトル ③方向整合 ④宣言照合 を 1 本にまとめる。

出力は ``kbi.report`` スキーマ (check = "shape")。時刻・ホストは本体に含めない。

    from kbi.checks.shape import run_shape
    rep = run_shape(base_dir, deriv_dir, declaration=decl_dict_or_path, method="numpy")
    determinism.write_report("out/shape.json", rep)
"""
from __future__ import annotations

import math
import os
from typing import Callable

import numpy as np

from .. import adapters
from ..core import declare, direction, finding_guide as fgd, io_safetensors as io, json_schema, svd

FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
DEFAULT_AXIS_THRESHOLD = 0.9999


def _stats_1d(W: np.ndarray, D: np.ndarray) -> dict:
    W = W.astype(np.float64).ravel()
    d = D.astype(np.float64).ravel() - W
    wn = float(np.sqrt(W @ W))
    return {"rel_norm": float(np.sqrt(d @ d)) / wn if wn else None,
            "max_abs_diff": float(np.abs(d).max()) if d.size else 0.0,
            "n_elements_changed": int((d != 0).sum())}


def _analyze_2d(W, D, side, method, device, topk, fit_components, fit_model, deriv_dtype="BF16"):
    spec = svd.spectral(W, D, topk=topk, method=method, device=device,
                        n_vectors=fit_components)
    st = spec.stats()
    if spec.sigma1 <= 0:
        return st, None, None
    K = fit_components
    U = spec.U_top[:, :K] if spec.U_top is not None else spec.u1[:, None]
    V = spec.V_top[:, :K] if spec.V_top is not None else spec.v1[:, None]
    K = U.shape[1]
    sig = list(spec.sigma_topk[:K])
    if len(sig) < K:                        # topk < K のとき (通常は起きない)
        raise ValueError(f"topk ({topk}) must be >= fit_components ({K})")
    dr = direction.tensor_direction(W, D, sig, U, V, side=side, fit_model=fit_model,
                                    method=method, device=device, deriv_dtype=deriv_dtype)
    return st, dr, (U, V)


def _summary(vals):
    vals = [v for v in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(v)]
    if not vals:
        return None
    a = np.asarray(vals, dtype=np.float64)
    return {"n": int(a.size), "min": float(a.min()), "median": float(np.median(a)),
            "max": float(a.max())}


def summarize_by_module(rows: list) -> dict:
    out = {}
    for mod in sorted({r["role"]["module"] for r in rows}):
        rs = [r for r in rows if r["role"]["module"] == mod and r.get("direction")]
        if not rs:
            continue
        c1 = [r["direction"]["components"][0] for r in rs]
        out[mod] = {
            "n": len(rs),
            "q1_negative": sum(1 for c in c1 if c["q"] < 0),
            "q1_positive": sum(1 for c in c1 if c["q"] > 0),
            "lambda1": _summary([c["lambda"] for c in c1]),
            "proj_cos1_abs": _summary([abs(c["proj_cos"]) for c in c1 if c["proj_cos"] is not None]),
            "n_components": _summary([r["direction"]["n_components"] for r in rs]),
            "rel_norm": _summary([r["spectral"]["rel_norm"] for r in rs]),
            "top1_energy": _summary([r["spectral"]["top1_energy"] for r in rs]),
            "rank99": _summary([r["spectral"]["rank99"] for r in rs]),
            "fit_residual_rel": _summary([r["direction"].get("fit_residual_rel") for r in rs]),
            "fit_residual_rel_k1": _summary([r["direction"]["cumulative"][0]["fit_residual_rel"]
                                             for r in rs]),
            "floor_rel": _summary([r["direction"].get("floor_rel") for r in rs]),
            "floor_ratio": _summary([r["direction"].get("floor_ratio") for r in rs]),
            "floor_ratio_ls": _summary([r["direction"].get("floor_ratio_ls") for r in rs]),
            "floor_ratio_rownorm": _summary([(r["direction"].get("row_norm") or {}).get(
                "floor_ratio_rownorm") for r in rs]),
            "residual_spectral_ratio": _summary([r["direction"].get("residual_spectral_ratio")
                                                 for r in rs]),
            "residual_sigma1_rel": _summary([
                (r["direction"]["residual_spectral"]["residual_sigma_top"][0]
                 / r["direction"]["base_fro_norm"])
                if r["direction"].get("residual_spectral") else None for r in rs]),
            "noise_sigma1_rel": _summary([
                (r["direction"]["residual_spectral"]["noise_sigma_top"][0]
                 / r["direction"]["base_fro_norm"])
                if r["direction"].get("residual_spectral") else None for r in rs]),
            "row_norm_change_deriv_max": _summary([(r["direction"].get("row_norm") or {}).get(
                "deriv_vs_base_max_abs_change") for r in rs]),
        }
    return out


def run_shape(base_dir: str, deriv_dir: str, declaration=None, method: str = "numpy",
              device: str = "cuda:0", topk: int = svd.DEFAULT_TOPK,
              fit_components: int | None = None, workers: int = 4, adapter: str | None = None,
              only: list | None = None, vectors_out: str | None = None,
              floor_ratio_flag: float = 2.0, spectral_ratio_flag: float = 2.0,
              progress: Callable[[str], None] | None = None) -> dict:
    """shape 検査を実行し、kbi.report (check="shape") を返す。

    declaration: dict / パス / None。only: 解析するテンソル名を限定する (列挙は常に全件)。
    fit_components: 当てはめる成分数 K。None なら宣言の per_tensor.fit_components、それも無ければ 1。
    床と残差スペクトルのモデルは宣言の per_tensor.floor_model (既定 "projection")。
    floor_ratio_flag / spectral_ratio_flag: 床との比 / 残差のスペクトル比がこれを超えたテンソルを
    results.flags に列挙する (判定ではなく注記)。
    """
    log = progress or (lambda s: None)
    decl, decl_src = None, None
    if isinstance(declaration, str):
        decl_src = os.path.abspath(declaration)
        decl = declare.load(declaration)
    elif isinstance(declaration, dict):
        declare.validate(declaration)
        decl = declaration
    axis_th = (decl or {}).get("cross_layer", {}).get("abs_cos_min", DEFAULT_AXIS_THRESHOLD)
    pt = (decl or {}).get("per_tensor", {})
    if fit_components is not None:
        K, k_src = int(fit_components), "argument"
    elif "fit_components" in pt:
        K, k_src = int(pt["fit_components"]), "declaration"
    else:
        K, k_src = 1, "default"
    if K < 1:
        raise ValueError("fit_components must be >= 1")
    fit_model = pt.get("floor_model", direction.FIT_PROJECTION)

    bi, di = io.ShardIndex.from_dir(base_dir), io.ShardIndex.from_dir(deriv_dir)
    ad = adapters.detect(base_dir, name=adapter)

    def prog(i, n):
        if i % 200 == 0 or i == n:
            log(f"hashed {i}/{n}")

    diff = io.diff_models(bi, di, workers=workers, progress=prog)
    changed_names = diff["changed_tensors"]
    targets = [n for n in changed_names if only is None or n in set(only)]

    changed, rows, unresolved, shape_mismatch = [], [], [], []
    vec_res: dict = {}            # 残差側の第 1 成分ベクトル (層間の軸の一致用)
    vec_save: dict = {}
    for i, n in enumerate(changed_names):
        bt, dt = bi[n], di[n]
        role = ad.resolve(n, bt.shape)
        rd = role.to_dict()
        changed.append({"tensor": n, "dtype": bt.dtype, "shape": list(bt.shape), "role": rd,
                        "class": io.tensor_class(n)})
        if role.role == "unknown":
            unresolved.append(n)
        if (ad.hidden_size and role.residual_axis is not None and role.tower == "language"
                and bt.shape[role.residual_axis] != ad.hidden_size):
            shape_mismatch.append({"tensor": n, "shape": list(bt.shape),
                                   "residual_axis": role.residual_axis,
                                   "hidden_size": ad.hidden_size})
        if n not in targets:
            continue
        if bt.dtype not in FLOAT_DTYPES or dt.dtype not in FLOAT_DTYPES or bt.shape != dt.shape:
            rows.append({"tensor": n, "parent": n, "expert": None, "role": rd,
                         "status": "skipped_dtype_or_shape"})
            continue
        W, D = io.load_tensor(bt), io.load_tensor(dt)
        if W.ndim < 2:
            rows.append({"tensor": n, "parent": n, "expert": None, "role": rd,
                         "status": "not_decomposed_ndim_lt_2", "elementwise": _stats_1d(W, D)})
            continue
        if W.ndim == 2:
            slices = [(None, W, D)]
            side = role.side or direction.SIDE_OUT
        elif W.ndim == 3 and role.expert_axis is not None:
            Wm, Dm = np.moveaxis(W, role.expert_axis, 0), np.moveaxis(D, role.expert_axis, 0)
            slices = [(e, Wm[e], Dm[e]) for e in range(Wm.shape[0])
                      if not np.array_equal(Wm[e], Dm[e])]
            side = role.side or direction.SIDE_OUT
        else:
            rows.append({"tensor": n, "parent": n, "expert": None, "role": rd,
                         "status": "not_decomposed_ndim_gt_2", "elementwise": _stats_1d(W, D)})
            continue
        for e, Ws, Ds in slices:
            name = n if e is None else f"{n}[{e}]"
            st, dr, UV = _analyze_2d(Ws, Ds, side, method, device, max(topk, K), K, fit_model,
                                     dt.dtype)
            row = {"tensor": name, "parent": n, "expert": e, "role": rd, "status": "analyzed",
                   "side_used": side if role.side else f"{side} (role unknown; default)",
                   "spectral": st, "direction": dr}
            rows.append(row)
            if UV is not None:
                U, V = UV
                if role.tower == "language" and role.side is not None:
                    vec_res[name] = U[:, 0] if side == direction.SIDE_OUT else V[:, 0]
                if vectors_out:
                    for k in range(U.shape[1]):
                        vec_save[f"{name}::u{k + 1}"] = U[:, k]
                        vec_save[f"{name}::v{k + 1}"] = V[:, k]
            c1 = (dr or {}).get("components", [{}])[0]
            log(f"{i + 1}/{len(changed_names)} {name} rel={st['rel_norm']:.4g} "
                f"rank99={st['rank99']} K={(dr or {}).get('n_components')} q={c1.get('q')} "
                f"lam={c1.get('lambda')} floor_ratio={(dr or {}).get('floor_ratio')} "
                f"spec_ratio={(dr or {}).get('residual_spectral_ratio')}")
        del W, D

    # 層間の軸の一致: モジュールごと、および残差側の全ベクトル
    groups = []
    by_mod: dict = {}
    for name, v in vec_res.items():
        mod = next(r["role"]["module"] for r in rows if r["tensor"] == name)
        by_mod.setdefault(mod, {})[name] = v
    for mod in sorted(by_mod):
        for g in direction.axis_agreement(by_mod[mod], axis_th)["groups"]:
            groups.append({"group": f"module:{mod}", **g})
    if len(by_mod) > 1:
        for g in direction.axis_agreement(vec_res, axis_th)["groups"]:
            groups.append({"group": "all_residual_side", **g})

    flags = [{"tensor": r["tensor"], "floor_ratio": r["direction"]["floor_ratio"]}
             for r in rows if r.get("direction") and r["direction"].get("floor_ratio") is not None
             and r["direction"]["floor_ratio"] > floor_ratio_flag]
    sflags = [{"tensor": r["tensor"], "residual_spectral_ratio": r["direction"]["residual_spectral_ratio"]}
              for r in rows if r.get("direction")
              and r["direction"].get("residual_spectral_ratio") is not None
              and r["direction"]["residual_spectral_ratio"] > spectral_ratio_flag]

    role_counts: dict = {}
    for c in changed:
        k = f"{c['role']['tower']}:{c['role']['role']}"
        role_counts[k] = role_counts.get(k, 0) + 1

    results = {
        "diff": diff,
        "adapter": {"name": ad.name, "hidden_size": ad.hidden_size,
                    "changed_role_counts": dict(sorted(role_counts.items())),
                    "unresolved": unresolved, "residual_dim_mismatch": shape_mismatch},
        "changed": changed,
        "rows": rows,
        "cross_layer": {"vector": "component-1 residual-side vector (u1 for write, v1 for read)",
                        "groups": groups},
        "summary_by_module": summarize_by_module(rows),
        "flags": {"floor_ratio_gt": floor_ratio_flag, "tensors": flags,
                  "residual_spectral_ratio_gt": spectral_ratio_flag,
                  "spectral_tensors": sflags},
    }
    partial = _partial(only, changed_names)
    results["declaration_check"] = declare.check(decl, results, partial=partial)
    results["verdict"] = results["declaration_check"]["verdict"]
    results["verdict_notes"] = results["declaration_check"].get("verdict_notes", [])
    results["finding_guide"] = fgd.shape_report_guide(results["declaration_check"].get("rules"), "en")

    if vectors_out and vec_save:
        os.makedirs(os.path.dirname(os.path.abspath(vectors_out)), exist_ok=True)
        np.savez(vectors_out, **vec_save)

    params = {"method": method, "topk": max(topk, K), "fit_components": K,
              "fit_components_source": k_src,
              "components_rule": "K = declaration per_tensor.fit_components, else 1 (rank99 is reported only)",
              "fit_coef_rule": "component 1: lambda = -sigma/q; components >= 2: lambda_ls",
              "fit_model": fit_model,
              "adapter": ad.name, "declaration_sha256": declare.digest(decl),
              "axis_threshold": axis_th, "only": sorted(only) if only else None}
    runinfo = {"declaration_path": decl_src}
    if method.startswith("torch"):
        params["device"] = device              # make_report が device_class に置き換え、名前は runinfo へ
    notes = [
        "q, lambda, proj_cos, fit residual are sign-invariant; u/v signs are normalized for the record only",
        "floor_rel is computed by rounding the fitted model weights to bf16 (not an approximation); "
        "floor_rel_expected_approx is the uniform-rounding approximation sqrt(sum ulp^2/12)/||W||",
        "residual_spectral.ratio = sigma1(R) / sigma1(N): R = dW - fitted model, N = bf16(model) - model "
        "(the same matrix the floor is computed from)",
        "verdict 'not_judged' means no declaration was given or no rule was declared "
        "(see declaration_check.not_judged_reason)",
        "verdict 'consistent_with_self_measurement' means every rule held but the declaration is "
        "self_measured or of unspecified provenance",
        "fail-side defaults: keyset changes, changes outside the declared scope and unanalyzable "
        "changes fail unless the declaration explicitly allows them",
        "content rules (per_tensor / per_component / cross_layer) decide the verdict; keyset / changed "
        "are structural rules and cannot make a pass on their own; every changed tensor must be "
        "covered by a declared content rule (declaration_check.coverage)",
        "verdict 'partial' means only= restricted the analysis and no rule failed",
        "declaration_check.detection_floor: size of a rank-1 overlay that the declaration lets "
        "through (from residual_spectral_ratio_max / floor_ratio_max); 'unbounded' if neither is "
        "declared",
    ]
    return json_schema.make_report(
        "shape", {"base": bi.describe(), "deriv": di.describe()}, params, results, notes,
        runinfo=runinfo)


def _partial(only, changed_names):
    """only= で解析を変更テンソルの一部に絞った場合の partial 情報 (全部を含めば None)。"""
    if only is None:
        return None
    want = set(only)
    left = [n for n in changed_names if n not in want]
    if not left:
        return None
    return {"reason": f"only= restricted the analysis to {len(changed_names) - len(left)} of "
                      f"{len(changed_names)} changed tensors", "n_not_analyzed": len(left)}


def apply_declaration(report: dict, declaration) -> dict:
    """既存の shape レポートに宣言照合だけをやり直す (重みは読まない)。

    層間の軸の閾値 (params.axis_threshold) が宣言の cross_layer.abs_cos_min と同じときだけ使える
    (n_pairs_below_threshold を数え直せないため)。当てはめる成分数 (per_tensor.fit_components) と
    床のモデル (per_tensor.floor_model) もレポートと同じでなければならない。違えば ValueError。同じ入力で run_shape に宣言を
    渡した場合と同じレポートになる (単体テストで確認)。
    """
    import copy
    decl_src = None
    if isinstance(declaration, str):
        decl_src = os.path.abspath(declaration)
        decl = declare.load(declaration)
    else:
        decl = declaration
        if decl is not None:
            declare.validate(decl)
    rep = copy.deepcopy(report)
    th = (decl or {}).get("cross_layer", {}).get("abs_cos_min", DEFAULT_AXIS_THRESHOLD)
    if th != rep["params"]["axis_threshold"]:
        raise ValueError(f"axis threshold differs ({th} vs {rep['params']['axis_threshold']}); "
                         "rerun run_shape with the declaration")
    pt = (decl or {}).get("per_tensor", {})
    want_k = pt.get("fit_components", 1)
    want_fm = pt.get("floor_model", direction.FIT_PROJECTION)
    if rep["params"].get("fit_components_source") != "argument" and (
            want_k != rep["params"].get("fit_components")
            or want_fm != rep["params"].get("fit_model")):
        raise ValueError("fit_components / floor_model differ from the report "
                         f"({want_k}, {want_fm} vs {rep['params'].get('fit_components')}, "
                         f"{rep['params'].get('fit_model')}); rerun run_shape with the declaration")
    res = rep["results"]
    only = rep["params"].get("only")
    partial = _partial(only, [c["tensor"] for c in res["changed"]]) if only else None
    res["declaration_check"] = declare.check(decl, res, partial=partial)
    res["verdict"] = res["declaration_check"]["verdict"]
    res["verdict_notes"] = res["declaration_check"].get("verdict_notes", [])
    res["finding_guide"] = fgd.shape_report_guide(res["declaration_check"].get("rules"), "en")
    rep["params"].pop("declaration_path", None)
    rep["params"]["declaration_sha256"] = declare.digest(decl)
    json_schema.move_host_dependent(rep, {"declaration_path": decl_src})
    if rep.get("schema") in json_schema.PREVIOUS_SCHEMA_IDS:
        # 旧版のレポートの統計に宣言照合だけを当て直した (統計は再計算していない)
        rep["params"]["rejudged_from_schema"] = rep["schema"]
        rep["schema"] = json_schema.SCHEMA_ID
    json_schema.validate_report(rep)
    return rep
