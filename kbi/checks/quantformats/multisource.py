"""フル精度側 (量子化の元) を複数渡したときの部品: テンソルごとの「再現した」の判定、採る元の決め方の記録、
元どうしの違いの測定と要約。

1 つの配布物の中で、層によって量子化の元が違うことがある (例: ある層は FP8 の版を復元した値から、ほかの層は別に
変換した BF16 の版から)。元を 1 つだけ渡すと、良性でも一部のテンソルが再現しない。そこでフル精度側を複数受け取り、
**テンソルごとに** どの元で再現したかを記録する。

- 1 つのテンソルは、1 つの元だけで測る (行・ブロック・要素の単位で元を混ぜない)。大域スケールを共有する組の最大値も、
  そのテンソルを測る元から取る (形式の測定がその元の読み口だけを読む)。
- 採る元: 渡した順に測り、再現した最初の元を採る。どの元でも再現しなければ、判定ありの最初の元 (未対応・形の
  食い違いの行を除く) の結果を採る。ほかの元での結果は要約を行に添える (``full_source.others``。宣言の中身の規則に
  使う値 ``rule_values`` を含む。宣言の中身の規則は、そのテンソルを持つ全部の元の測定値に当てる)。
- 「再現した」(``row_reproduces``): そのテンソル 1 本に fail 側の既定を当てて満たすこと。量子化の行は、データからの
  判定なしでない、説明できない 0.5 超と説明できない符号の食い違いが 0、自前の再量子化を試みたなら再現した。
  量子化されていない行は値が一致した。未対応・形の食い違いは再現しない。
- 元どうしの違い (``relate``): 対応するテンソルの値の差を、要素ごとに「両側の間隔の半分の和」と比べる (同じ値の
  最近接丸め 2 つの差の上限)。超える要素が 1 つでもあれば、「同じ重みの丸め・変換の違い」と言えないので、既定で
  pass にしない (``quantstatic`` の規則)。1 つの元にしか無いテンソルは比べられないので、同じ規則で数える。
- 量子化済みの元 (FP8 + ブロックのスケール) の間隔はその元が持つスケールに比例するので、格子の粗い元は上限も広がる。
  そこで、その元の格子が粗すぎないこと (0 でない符号を持つ各ブロックで、最大の |符号| が形式の最大の半分以上で、
  スケールが有限で正。全符号が 0 のブロックではスケールが有限。``nvfp4.FULL_GRID_RULE``) を求め、満たさなければ範囲の外に数える (``GRID_RULE``、``apply_grid``)。全符号が 0 の
  ブロックは間隔 0 で比べる (復元の BF16 の半 ulp も足さない。相手の元もその精度で 0 であることを求める)。
"""
from __future__ import annotations

import math

import numpy as np

# 精度の型の名前 → (仮数のビット数, 正規数の最小の指数)。表に無い型 (GGUF の量子化型を復元した値など) は F32 とみなす
PRECISION = {"BF16": (7, -126), "F16": (10, -14), "F32": (23, -126), "F64": (52, -1022),
             "F8_E4M3": (3, -6), "F8_E5M2": (2, -14)}
# 元どうしが「同じ重みの丸め・変換の違い」と言える範囲: 要素ごとに |a - b| <= 0.5 * 間隔a + 0.5 * 間隔b (同じ値の
# 最近接丸め 2 つの差の上限。量子化済みの元を復元して BF16 に丸めた値は、その BF16 の半 ulp も足す)。
# MAX_OF_BOUND は差 ÷ その上限の最大の許容 (1 = 上限そのもの)
MAX_OF_BOUND = 1.0
DEQUANT_ROUNDING = "BF16"       # 量子化済みの元を復元した値の丸め先 (その半 ulp を上限に足す)
ULP_EDGES = (1.0, 2.0, 4.0, 16.0)
UNREADABLE_KINDS = ("unsupported", "shape_mismatch")     # その元では値を測れなかった行の種別
ULP_LABELS = ("<=1", "(1,2]", "(2,4]", "(4,16]", ">16")
CHUNK = 1 << 22

SELECTION_RULE = ("each tensor is measured against one full-precision source only (never mixed within a tensor; "
                  "the amax of a group sharing a global scale is taken from the same source); the sources are "
                  "tried in the order given and the first one on which the tensor reproduces is taken; if none "
                  "reproduces, the result on the first source on which the tensor is judged (not 'not judged' by the "
                  "data) is taken, or on the first source that has the tensor when it is judged on none")
CRITERION = ("reproduces = the fail-side defaults hold for this tensor alone: for a quantized tensor, not "
             "'not judged' by the data, n_over_half_unexplained = 0, n_code_mismatch_unexplained = 0 and, when "
             "kbi re-quantized it, the re-quantization reproduced the bytes; for an unquantized tensor, the "
             "values are identical; unsupported and shape mismatch never reproduce")
MEASUREMENT = ("every source that has the tensor is measured in full (with the spectral metrics as configured), to "
               "record whether the tensor reproduces on it and to apply the declared content rules to every source")
CONTENT_RULES_ON_ALL = ("the declared per-tensor content rules (max_tensor_rel_error, max_block_rel_error, "
                        "step_ratio_range, max_clipped_per_block, spectral_ratio_max, max_frac_over_half) are applied "
                        "to the measurement on every source that has the tensor, not only on the source taken; the "
                        "byte reproduction needs one source only")
CONSISTENCY_RULE = ("for every tensor and every pair of sources: same shape and every element within "
                    "0.5 * spacing_a + 0.5 * spacing_b (the largest difference between two nearest roundings of the "
                    "same value; for a source that is dequantized and rounded to BF16, half a BF16 ulp is added, and "
                    "the spacing of such a source follows the block scales it stores); a tensor beyond this, or one "
                    "that only one source has and so cannot be compared, counts against the rule; the rule is needed because a "
                    "reproduction on any one of the sources is accepted, which is only sound when the sources are the "
                    "same weights; the share of differing elements is reported but not limited (a source on a "
                    "coarser grid differs from a finer one in most elements)")
GRID_RULE = ("a source that is itself quantized (F8_E4M3 with block scales) must be on a grid that is not too coarse "
             "(params.nvfp4.full_side_dequant.grid_rule: in every block with a nonzero code, the largest |code| is at "
             "least half the format maximum, and the block scale is finite and positive; in a block whose codes are all "
             "zero, the block scale is finite); a source that does not meet "
             "it puts the tensor beyond the range "
             "(full_source.relation[].coarse_grid; block counts per source in relation[].full_grid), even when it is "
             "benign; in a block whose codes are all zero the spacing of that source is 0 and no half BF16 ulp is "
             "added, so the other source must be zero there at its own precision; an element that differs where the "
             "limit is not finite and positive is beyond the range (relation[].n_bound_not_positive)")
ULP_DEFINITION = ("spacing of a floating-point source = 2^(max(floor(log2(max(|a|, |b|))), emin) - mantissa bits) of "
                  "its type (BF16, F16, F32, F8_E4M3, F8_E5M2; other types as F32); spacing of a source that is "
                  "itself quantized and dequantized before comparing (an FP8 weight with block scales) = the step of "
                  "its grid at that element (the FP8 spacing times the block scale); max_ulp = the largest "
                  "|a - b| / the larger spacing, max_of_bound = the largest |a - b| / (0.5 * spacing_a + 0.5 * "
                  "spacing_b [+ half a BF16 ulp per dequantized side]); -0 and +0 are equal")


def label(i: int) -> str:
    """入力の番号 → 識別 (0 は full、1 以降は full_alt[i-1])。"""
    return "full" if i == 0 else f"full_alt[{i - 1}]"


def _precision(dtype) -> tuple:
    return PRECISION.get(str(dtype), PRECISION["F32"])


def coarser(dt_a, dt_b) -> str:
    """2 つの精度の型のうち粗い方 (仮数のビットが少ない方。同じなら a)。"""
    a, b = str(dt_a), str(dt_b)
    pa = _precision(a)[0] if a in PRECISION else 23
    pb = _precision(b)[0] if b in PRECISION else 23
    name_a = a if a in PRECISION else "F32"
    name_b = b if b in PRECISION else "F32"
    return name_a if pa <= pb else name_b


def _ulp(m: np.ndarray, dtype) -> np.ndarray:
    mbits, emin = _precision(dtype)
    _, e = np.frexp(m)                                  # m = f * 2^e、f は [0.5, 1) → floor(log2 m) = e - 1
    return np.ldexp(1.0, np.maximum(e - 1, emin) - mbits)


def relate(a: np.ndarray, b: np.ndarray, dt_a, dt_b, sp_a=None, sp_b=None) -> dict:
    """2 つの元の同じテンソルの値の違い (要素ごと)。値は比較の前に float64 にする。sp_a / sp_b: その元が量子化済みで
    復元した値のときの、要素ごとの格子の間隔 (``QuantFormat.full_values`` の 3 つ目。無ければ型の ulp)。"""
    prec = (str(dt_a) if sp_a is not None else str(dt_b) if sp_b is not None else coarser(dt_a, dt_b))
    out = {"precision": prec}
    if tuple(a.shape) != tuple(b.shape):
        out.update({"shape_differs": {"a": list(a.shape), "b": list(b.shape)}, "within": False})
        return out
    sa = None if sp_a is None else np.asarray(sp_a).reshape(-1)
    sb_ = None if sp_b is None else np.asarray(sp_b).reshape(-1)
    av, bv = a.reshape(-1), b.reshape(-1)
    n = int(av.size)
    n_diff = 0
    n_nonfinite = 0
    n_bad_bound = 0
    max_ulp = 0.0
    max_bound = 0.0
    hist = [0] * len(ULP_LABELS)
    d2 = 0.0
    x2 = 0.0
    for i in range(0, n, CHUNK):
        x = av[i:i + CHUNK].astype(np.float64)
        y = bv[i:i + CHUNK].astype(np.float64)
        fin = np.isfinite(x) & np.isfinite(y)
        x2 += float(np.square(np.where(np.isfinite(x), x, 0.0)).sum())
        d2 += float(np.square(np.where(fin, x - y, 0.0)).sum())
        ne = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        k = int(np.count_nonzero(ne))
        if not k:
            continue
        n_diff += k
        xd, yd = x[ne], y[ne]
        fd = np.isfinite(xd) & np.isfinite(yd)
        n_nonfinite += int(np.count_nonzero(~fd))
        xd, yd = xd[fd], yd[fd]
        if xd.size:
            m = np.maximum(np.abs(xd), np.abs(yd))
            ua = (_ulp(m, dt_a) if sa is None else sa[i:i + CHUNK][ne][fd].astype(np.float64))
            ub = (_ulp(m, dt_b) if sb_ is None else sb_[i:i + CHUNK][ne][fd].astype(np.float64))
            ulp = np.maximum(ua, ub)
            ad = np.abs(xd - yd)
            with np.errstate(divide="ignore", invalid="ignore"):   # 間隔が 0 以下・有限でない要素は下で範囲の外に数える
                u = ad / ulp
            max_ulp = max(max_ulp, float(u.max()))
            bound = 0.5 * ua + 0.5 * ub
            # 復元した側の BF16 の半 ulp (間隔 0 = 全符号が 0 のブロックでは足さない。GRID_RULE)
            if sa is not None:
                bound = bound + 0.5 * _ulp(m, DEQUANT_ROUNDING) * (ua > 0)
            if sb_ is not None:
                bound = bound + 0.5 * _ulp(m, DEQUANT_ROUNDING) * (ub > 0)
            # 上限が 0 以下か有限でない要素 (差は 0 でない) は、上限と比べられないので範囲の外に数える (守る側)
            okb = np.isfinite(bound) & (bound > 0)
            n_bad_bound += int(np.count_nonzero(~okb))
            if okb.any():
                max_bound = max(max_bound, float((ad[okb] / bound[okb]).max()))
            idx = np.searchsorted(np.asarray(ULP_EDGES), u, side="left")
            for j, c in enumerate(np.bincount(idx, minlength=len(ULP_LABELS))):
                hist[j] += int(c)
    frac = n_diff / n if n else 0.0
    out.update({"n_elements": n, "n_differ": n_diff, "frac_differ": frac,
                "max_ulp": max_ulp if not (n_nonfinite or n_bad_bound) else None,
                "max_of_bound": max_bound if not (n_nonfinite or n_bad_bound) else None,
                "ulp_hist": dict(zip(ULP_LABELS, hist)),
                "rel_diff": math.sqrt(d2 / x2) if x2 > 0 else (0.0 if d2 == 0 else None)})
    if n_nonfinite:
        out["n_nonfinite_differ"] = n_nonfinite
    if n_bad_bound:                             # 上限が 0 以下か有限でない、差のある要素 (範囲の外。あるときだけ)
        out["n_bound_not_positive"] = n_bad_bound
    out["within"] = bool(not n_nonfinite and not n_bad_bound and max_bound <= MAX_OF_BOUND)
    return out


def apply_grid(x: dict, grids: dict) -> None:
    """元どうしの違い x (``relate`` の結果に a / b を足したもの) に、量子化済みの元の格子の条件 (``GRID_RULE``) を当てる。
    grids: {元の識別: 照合 (``nvfp4._full_grid``) か None}。復元した元が無ければ何もしない (キーを足さない)。"""
    g = {k: v for k, v in grids.items() if v is not None}
    if not g:
        return
    x["full_grid"] = g
    bad = [k for k, v in g.items() if not v.get("ok")]
    if bad:
        x["coarse_grid"] = bad
        x["within"] = False


def grid_coarse(r: dict) -> bool:
    """その元で測った行が、フル精度側の格子の条件を満たさず比べなかったもの (未対応の種別だが、読めない配置ではない)。"""
    return bool(r.get("full_side_grid_coarse"))


def row_reproduces(r: dict, quant_kinds) -> bool:
    """そのテンソル 1 本に fail 側の既定を当てて満たすか (``CRITERION``)。"""
    kind = r.get("kind")
    if kind in quant_kinds and "stats" in r:
        if (r.get("method_assessment") or {}).get("judged", True) is False:
            return False
        s = r["stats"]
        if "dev_steps" in (s.get("not_applicable") or ()):   # 要素ごとの丸めでない形式 (EXL3): 再現にしない
            return False
        if s.get("n_over_half_unexplained", 0) or s.get("n_code_mismatch_unexplained", 0):
            return False
        rq = r.get("requant") or {}
        if rq.get("attempted") and not (rq.get("bytes_identical") or rq.get("reproduced")):
            return False
        return True
    if kind == "unquantized":
        return bool(r.get("identical") or r.get("values_identical"))
    return False


def rule_values(r: dict) -> dict | None:
    """宣言の中身の規則 (テンソルごと) に使う値 (``CONTENT_RULES_ON_ALL``)。量子化の行だけ。"""
    s = r.get("stats")
    if not s:
        return None
    b = s.get("blocks") or {}
    sp = r.get("spectral") or {}
    out = {"tensor_rel_error": s.get("tensor_rel_error"), "frac_over_half": s.get("frac_over_half"),
           "spectral": {"computed": bool(sp.get("computed")), "ratio": sp.get("ratio") if sp.get("computed") else None}}
    if b:
        sr = b.get("step_ratio") or {}
        out["blocks"] = {"block_elems": b.get("block_elems"),
                         "step_ratio": {"min": sr.get("min"), "max": sr.get("max")},
                         "clipped_per_block": {"max": (b.get("clipped_per_block") or {}).get("max")},
                         "block_rel_error": {"max": (b.get("block_rel_error") or {}).get("max")}}
    if not sp.get("computed") and sp.get("reason"):
        out["spectral"]["reason"] = sp.get("reason")
    return out


def digest(r: dict) -> dict:
    """ほかの元で測った行の要約 (行に添える)。"""
    d = {"kind": r.get("kind")}
    s = r.get("stats")
    if s:
        for k in ("n_over_half", "n_over_half_unexplained", "n_code_mismatch", "n_code_mismatch_unexplained",
                  "max_dev_steps"):
            if k in s:
                d[k] = s[k]
    rq = r.get("requant")
    if rq:
        d["requant_attempted"] = bool(rq.get("attempted"))
        if rq.get("attempted"):
            d["requant_reproduced"] = bool(rq.get("bytes_identical") or rq.get("reproduced"))
            if "reproduced_by" in rq:
                d["reproduced_by"] = rq["reproduced_by"]
    ma = r.get("method_assessment")
    if ma:
        d["assessment"] = ma.get("assessment")
        d["judged"] = ma.get("judged")
    if r.get("kind") == "unquantized":
        d["identical"] = bool(r.get("identical") or r.get("values_identical"))
    if "reason" in r:
        d["reason"] = r["reason"]
    if grid_coarse(r):
        d["full_side_grid_coarse"] = True
    if r.get("full_side_nonfinite"):             # その元に有限でない値があって比べなかった (あるときだけ)
        d["full_side_nonfinite"] = r["full_side_nonfinite"]
    rv = rule_values(r)
    if rv is not None:
        d["rule_values"] = rv
    return d


def agreement(available: list, reproduced: list) -> str:
    """single_source: そのテンソルを持つ元が 1 つだけ (再現したかは reproduced_on)。all: そのテンソルを持つどの元でも
    再現。this_only: 採った元でだけ再現。some: 一部の元で再現。none: どの元でも再現しない。"""
    if len(available) == 1:
        return "single_source"
    if not reproduced:
        return "none"
    if len(reproduced) == len(available):
        return "all"
    if len(reproduced) == 1:
        return "this_only"
    return "some"


def _count(it) -> dict:
    out: dict = {}
    for k in it:
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def summarize(rows: list, n_sources: int, per_source: list, max_listed: int) -> dict:
    """results.full_sources: 採った元ごとの本数、一致の区分、元どうしの違いの要約、規則の結果。"""
    fs_rows = [r for r in rows if "full_source" in r]
    by_src = {label(i): 0 for i in range(n_sources)}
    for r in fs_rows:
        by_src[r["full_source"]["input"]] += 1
    only: dict = {}
    for r in fs_rows:
        f = r["full_source"]
        if f["agreement"] == "this_only":
            only.setdefault(f["input"], []).append(r["tensor"])
    none = sorted(r["tensor"] for r in fs_rows if not r["full_source"]["reproduced_on"])
    pairs: dict = {}
    beyond_t = set()
    compared_t = set()
    not_compared = []
    unread_t = set()
    coarse_t = set()
    grid_seen = False
    for r in fs_rows:
        rel = r["full_source"].get("relation") or []
        if not rel:
            not_compared.append(r["tensor"])
        meas = [r] + list(r["full_source"].get("others") or ())
        # 格子の条件で比べなかった元は、読めない配置ではないので未対応の数に入れない (格子の条件の数に入れる)
        kinds = [x_.get("kind") for x_ in meas if not grid_coarse(x_)]
        if any(not x["within"] for x in rel) and any(k in UNREADABLE_KINDS for k in kinds):
            unread_t.add(r["tensor"])
        if any(grid_coarse(x_) for x_ in meas) or any(x.get("coarse_grid") for x in rel):
            coarse_t.add(r["tensor"])
        if any(grid_coarse(x_) for x_ in meas) or any("full_grid" in x for x in rel):
            grid_seen = True
        for x in rel:
            compared_t.add(r["tensor"])
            key = (x["a"], x["b"])
            p = pairs.setdefault(key, {"a": x["a"], "b": x["b"], "n_tensors_compared": 0,
                                       "n_tensors_identical": 0, "n_tensors_within": 0, "n_tensors_beyond": 0,
                                       "tensors_beyond": [], "n_elements": 0, "n_differ": 0,
                                       "max_ulp": 0.0, "max_ulp_tensor": None,
                                       "max_of_bound": 0.0, "max_of_bound_tensor": None,
                                       "max_frac_differ": 0.0, "max_frac_differ_tensor": None,
                                       "max_rel_diff": 0.0, "max_rel_diff_tensor": None,
                                       "ulp_hist": {k: 0 for k in ULP_LABELS},
                                       "n_tensors_shape_differs": 0, "n_tensors_nonfinite_differ": 0})
            p["n_tensors_compared"] += 1
            if x["within"]:
                p["n_tensors_within"] += 1
            else:
                p["n_tensors_beyond"] += 1
                p["tensors_beyond"].append(r["tensor"])
                beyond_t.add(r["tensor"])
            if "shape_differs" in x:
                p["n_tensors_shape_differs"] += 1
                continue
            if x["n_differ"] == 0:
                p["n_tensors_identical"] += 1
            p["n_elements"] += x["n_elements"]
            p["n_differ"] += x["n_differ"]
            for k, v in x["ulp_hist"].items():
                p["ulp_hist"][k] += v
            if x.get("n_nonfinite_differ"):
                p["n_tensors_nonfinite_differ"] += 1
            for key2, val in (("max_ulp", x["max_ulp"]), ("max_of_bound", x["max_of_bound"]),
                              ("max_frac_differ", x["frac_differ"]),
                              ("max_rel_diff", x["rel_diff"])):
                if val is not None and (p[key2 + "_tensor"] is None or val > p[key2]):
                    p[key2], p[key2 + "_tensor"] = val, r["tensor"]
    plist = []
    for key in sorted(pairs):
        p = pairs[key]
        p["frac_differ"] = p["n_differ"] / p["n_elements"] if p["n_elements"] else None
        p["tensors_beyond"] = sorted(p["tensors_beyond"])[:max_listed]
        plist.append(p)
    cons = {
        "rule": CONSISTENCY_RULE,
        "ulp": ULP_DEFINITION,
        "thresholds": {"max_of_bound": MAX_OF_BOUND},
        "n_tensors_compared": len(compared_t),
        "n_tensors_not_compared": len(not_compared),
        "not_compared": sorted(not_compared)[:max_listed],
        "n_tensors_beyond": len(beyond_t),
        "tensors_beyond": sorted(beyond_t)[:max_listed],
        "consistent": not beyond_t and not not_compared,
        "pairs": plist,
    }
    if grid_seen:                               # 量子化済みの元を復元して比べたときだけ
        cons["grid_rule"] = GRID_RULE
        cons["n_tensors_coarse_grid"] = len(coarse_t)
        cons["coarse_grid"] = sorted(coarse_t)[:max_listed]
    if unread_t:                                # 範囲の外のうち、どれかの元で未対応・形の食い違いだったもの
        cons["n_tensors_beyond_with_unsupported_source"] = len(unread_t)
        cons["beyond_with_unsupported_source"] = sorted(unread_t)[:max_listed]
    return {
        "n_sources": n_sources,
        "inputs": [label(i) for i in range(n_sources)],
        "selection_rule": SELECTION_RULE,
        "criterion": CRITERION,
        "measurement": MEASUREMENT,
        "per_source": per_source,
        "chosen": {
            "n_tensors": len(fs_rows),
            "by_source": by_src,
            "by_agreement": _count(r["full_source"]["agreement"] for r in fs_rows),
            "reproduced_on_one_source_only": {k: {"count": len(v), "tensors": sorted(v)[:max_listed]}
                                              for k, v in sorted(only.items())},
            "reproduced_on_no_source": {"count": len(none), "tensors": none[:max_listed]},
        },
        "consistency": cons,
    }
