"""shape 検査: ①変更テンソルの列挙 ②ΔW のスペクトル ③方向整合 ④宣言照合 を 1 本にまとめる。

出力は ``kbi.report`` スキーマ (check = "shape")。時刻・ホストは本体に含めない。

変更テンソルの列挙 (①) は、両側にある全テンソルのバイト列の sha256 の比べで、dtype によらない (この版が知らない dtype の
テンソルも数える)。値の解析 (②③) は、両側が浮動小数 (BF16 / F16 / F32 / F64) で形が同じ変更テンソルだけ。解析して
いない変更テンソルは、行の status に理由を残す:

- ``skipped_dtype_or_shape``: 浮動小数でない dtype (FP8・整数・知らない dtype など) か、両側で dtype・形が違う。知らない
  dtype のときは行に ``reason`` と ``unknown_dtype`` を足す (値は読まない)。
- ``skipped_memory``: メモリの見張りが、解析に要るメモリが使えるメモリに収まらないと見積もって読まずに飛ばした。
- ``skipped_too_large``: 実行の引数 max_tensor_elements (CLI ``--max-tensor-elements``) を超えたので読まずに飛ばした。
- ``skipped_adapter_unsupported``: 派生が LoRA アダプタだけのフォルダで、この版が計算できない種類の部品が付いている。

派生が LoRA アダプタだけのフォルダなら、アダプタが足す差 ΔW を作って同じ統計を出す (``shape_adapter``)。

どれも「解析できなかった変更」で、宣言照合では fail 側 (``changed.unanalyzed``。明示の allow_unanalyzed = true でだけ
外れ、そのときも中身の規則は被覆されない)。メモリの見張りの考え方と言葉は quant static と同じ (``kbi.core.memguard``)。

``results.claim_limits`` は、このレポートから言えること・言えないことの機械可読の記録 (固定の英語の文と真偽値)。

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
from ..core import declare, direction, finding_guide as fgd, io_safetensors as io, json_schema, memguard, svd
from . import shape_adapter as sad

FLOAT_DTYPES = {"BF16", "F16", "F32", "F64"}
DEFAULT_AXIS_THRESHOLD = 0.9999
MAX_LISTED = 50

# 解析していない変更テンソルの行の status (どれも宣言照合の changed.unanalyzed に数える。declare.UNANALYZED_STATUSES)
STATUS_SKIPPED_DTYPE = "skipped_dtype_or_shape"
STATUS_SKIPPED_MEMORY = "skipped_memory"
STATUS_SKIPPED_TOO_LARGE = "skipped_too_large"
STATUS_SKIPPED_ADAPTER = sad.STATUS_SKIPPED
UNANALYZED_STATUSES = declare.UNANALYZED_STATUSES

# --------------------------------------------------------------------------- 大きすぎるテンソルを飛ばす上限
#
# 実行の引数 max_tensor_elements (CLI --max-tensor-elements。宣言のキーではない)。既定 (None) では飛ばさない。指定した
# ときだけ params.max_tensor_elements と results.skipped_too_large を出し、既定のメモリの見張りの代わりにこの上限だけを使う

MAX_TENSOR_ELEMENTS_RULE = (
    "a changed tensor whose number of elements (the product of its shape) exceeds max_tensor_elements is not read and "
    "not analyzed: its row has status skipped_too_large with a reason, it counts as an unanalyzed change and fails "
    "the default rule changed.unanalyzed (allow_unanalyzed = false), and with allow_unanalyzed = true it stays "
    "uncovered by the content rules (not judged, which is not a pass); the tensor is still counted as changed "
    "(its bytes were hashed), but what the change is was not examined")

# --------------------------------------------------------------------------- メモリの見張り (既定で有効)
#
# 明示の上限 (max_tensor_elements) を渡さない実行では、変更テンソルを読む前に、その解析に要るメモリを要素数から見積もり、
# その時点で使えるメモリ (MemAvailable と cgroup の残り) の MEMORY_GUARD_FRACTION に収まらないテンソルを読まずに飛ばす
# (解析は 1 本ずつなので、ワーカーの数では割らない。--workers は sha256 の段の数で、その段は 1 本あたり 8 MiB の
# かたまりで読む)。何も飛ばさなかった実行のレポートは、見張りの無い実行と同じバイト。
#
# 1 要素あたりの見積もり (バイト)。2026-12-15 の実測 (numpy 経路、BF16 と F32、約 3,355 万要素、最大の常駐メモリから
# 小さな入力の分 36 MB を引いて要素数で割った値) に 2 割ほどの余裕を足した:
# - matrix (2 次元): 実測 81 (4096×8192・1024×32768・2048×8192、書く側と読む側、BF16 と F32 で同じ)
# - experts (3 次元のエキスパート束): 束全体の読み込みが実測 13〜14、切り出し 1 枚の解析が matrix と同じ
#   (8×2048×2048 と 64×1024×512 で確かめた)。見積もり = 全要素 × experts_whole + 1 枚の要素 × matrix
# - elementwise (1 次元と、分解しない 3 次元以上): 実測 32
MEMORY_GUARD_FRACTION = memguard.GUARD_FRACTION
MEMORY_BYTES_PER_ELEMENT = {"matrix": 96, "experts_whole": 16, "elementwise": 40}
MEMORY_GUARD_RULE = (
    "without an explicit max_tensor_elements, the memory the analysis of a changed tensor needs is estimated from its "
    "number of elements before it is read (bytes_per_element by path: a 2-D tensor is matrix; a 3-D expert bundle is "
    "experts_whole for the whole tensor plus matrix for one slice; other tensors are elementwise), and a tensor whose "
    f"estimate exceeds the budget ({MEMORY_GUARD_FRACTION:g} of the memory available at that moment) is not read and "
    "not analyzed: its row has status skipped_memory with a reason, it counts as an unanalyzed change and fails the "
    "default rule changed.unanalyzed (allow_unanalyzed = false), and with allow_unanalyzed = true it stays uncovered "
    "by the content rules (not judged, which is not a pass); the tensor is still counted as changed (its bytes were "
    "hashed); the estimate is a rough guide and the result depends on the machine and its load at the time")
MEMORY_GUARD_NOT_APPLIED = ("the available memory could not be read on this machine, so the memory guard did not "
                            "work for at least one tensor")


def _available_memory_bytes() -> int | None:
    """いま使えるメモリ (バイト)。読めなければ None (見張りは働かない)。単体テストで差し替える。"""
    return memguard.available_memory_bytes()


def _n_elements(shape) -> int:
    return int(math.prod(int(d) for d in shape))


def _check_max_tensor_elements(v) -> int | None:
    """max_tensor_elements の値の確認: None (飛ばさない) か 1 以上の整数。"""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 1:
        raise ValueError(f"max_tensor_elements must be a positive integer or None; got {v!r}")
    return int(v)


def memory_path(shape, expert_axis) -> str:
    """解析の経路 (見積もりの 1 要素あたりのバイト数を決める): matrix / experts / elementwise。"""
    nd = len(shape)
    if nd == 2:
        return "matrix"
    if nd == 3 and expert_axis is not None:
        return "experts"
    return "elementwise"


def estimate_bytes(shape, expert_axis) -> tuple:
    """(経路, 見積もりのバイト数, 見積もりの内訳)。"""
    n = _n_elements(shape)
    path = memory_path(shape, expert_axis)
    b = MEMORY_BYTES_PER_ELEMENT
    if path == "matrix":
        return path, n * b["matrix"], {"bytes_per_element": b["matrix"]}
    if path == "experts":
        n_slice = n // max(1, int(shape[expert_axis]))
        return path, n * b["experts_whole"] + n_slice * b["matrix"], {
            "bytes_per_element": b["experts_whole"], "slice_elements": n_slice,
            "slice_bytes_per_element": b["matrix"]}
    return path, n * b["elementwise"], {"bytes_per_element": b["elementwise"]}


class MemoryGuard:
    """変更テンソルを読む前の見積もりと、使えるメモリとの比べ (MEMORY_GUARD_RULE)。``available`` は使えるメモリを返す
    関数 (既定はこのモジュールの ``_available_memory_bytes``。単体テストで小さい値に差し替える)。"""

    workers = 1                                 # 解析は 1 本ずつ

    def __init__(self, available: Callable[[], int | None] | None = None):
        self._available = available
        self.unreadable = False                 # 使えるメモリを読めなかった (見張りが働かなかった) か

    def available(self) -> int | None:
        f = self._available or _available_memory_bytes
        return f()

    def check(self, shape, expert_axis, adapter_rank: int | None = None) -> dict | None:
        """収まらなければ記録 (行の skipped_memory の中身) を返す。収まる・使えるメモリを読めないなら None。
        adapter_rank: アダプタの因子から計算するとき (原盤の重みと因子だけを読む)、その rank。"""
        path, est, detail = estimate_bytes(shape, expert_axis)
        if adapter_rank is not None:
            b, f = sad.MEMORY_BYTES_PER_ELEMENT, sad.MEMORY_BYTES_PER_FACTOR_ELEMENT
            n_f = adapter_rank * sum(int(x) for x in shape)
            path, est = "adapter_factors", _n_elements(shape) * b + n_f * f
            detail = {"bytes_per_element": b, "factor_elements": n_f, "bytes_per_factor_element": f}
        avail = self.available()
        if avail is None:
            self.unreadable = True
            return None
        budget = memguard.budget_bytes(avail, self.workers)
        if est <= budget:
            return None
        return {"n_elements": _n_elements(shape), "path": path, **detail, "estimated_bytes": est,
                "available_bytes": int(avail), "budget_bytes": budget, "workers": self.workers}


def _memory_skipped_reason(m: dict) -> str:
    gb = memguard.gb
    how = (f"{m['n_elements']} elements x {m['bytes_per_element']} bytes" if m["path"] != "experts" else
           f"{m['n_elements']} elements x {m['bytes_per_element']} bytes + one slice of {m['slice_elements']} elements "
           f"x {m['slice_bytes_per_element']} bytes")
    if m["path"] == "adapter_factors":
        how += f" + {m['factor_elements']} factor elements x {m['bytes_per_factor_element']} bytes"
    return (f"not analyzed: the estimated memory for this tensor ({gb(m['estimated_bytes'])}, {how}) exceeds the "
            f"memory budget ({gb(m['budget_bytes'])} = {MEMORY_GUARD_FRACTION:g} of {gb(m['available_bytes'])} "
            "available); the tensor was not read (memory guard)")


def _too_large_reason(n: int, limit: int) -> str:
    return (f"not analyzed: {n} elements exceed max_tensor_elements = {limit} (a limit given for this run); the "
            "tensor was not read")


def _unknown_dtype_reason(unk: dict) -> str:
    names = ", ".join(sorted(set(unk.values())))
    return (f"not analyzed: dtype {names} is not known to this version; the tensor is counted as changed from the "
            "sha256 of its bytes, and its values were not read")


def _skipped_memory_summary(rows: list) -> dict:
    """results.skipped_memory (見張りで飛ばしたテンソルがあるときだけ)。"""
    sk = sorted((r for r in rows if r.get("status") == STATUS_SKIPPED_MEMORY), key=lambda r: r["tensor"])
    return {"n_tensors": len(sk), "n_elements": sum(r["skipped_memory"]["n_elements"] for r in sk),
            "tensors": [{"tensor": r["tensor"], **{k: r["skipped_memory"][k] for k in
                                                  ("n_elements", "estimated_bytes", "budget_bytes")}}
                        for r in sk[:MAX_LISTED]],
            "rule": MEMORY_GUARD_RULE}


def _skipped_too_large_summary(rows: list, limit: int) -> dict:
    """results.skipped_too_large (上限を指定した実行だけ。0 本でも出す)。"""
    sk = sorted((r for r in rows if r.get("status") == STATUS_SKIPPED_TOO_LARGE), key=lambda r: r["tensor"])
    return {"limit": limit, "n_tensors": len(sk),
            "n_elements": sum(r["skipped_too_large"]["n_elements"] for r in sk),
            "tensors": [{"tensor": r["tensor"], "n_elements": r["skipped_too_large"]["n_elements"]}
                        for r in sk[:MAX_LISTED]],
            "rule": MAX_TENSOR_ELEMENTS_RULE}


def skipped_verdict_notes(rows: list, limit: int | None) -> list:
    """読まずに飛ばしたテンソルがあるときの verdict の注記 (該当があるときだけ)。"""
    out = []
    sk = sorted((r for r in rows if r.get("status") == STATUS_SKIPPED_TOO_LARGE), key=lambda r: r["tensor"])
    if limit is not None and sk:
        out.append(f"{len(sk)} changed tensor(s) with {sum(r['skipped_too_large']['n_elements'] for r in sk)} elements "
                   f"in all were skipped because they exceed max_tensor_elements = {limit} (e.g. "
                   + ", ".join(r["tensor"] for r in sk[:3])
                   + "; results.skipped_too_large); they were not analyzed, count as unanalyzed changes and are "
                     "never a pass")
    sk = sorted((r for r in rows if r.get("status") == STATUS_SKIPPED_MEMORY), key=lambda r: r["tensor"])
    if sk:
        out.append(f"{len(sk)} changed tensor(s) with {sum(r['skipped_memory']['n_elements'] for r in sk)} elements in "
                   "all were skipped because their estimated memory exceeds what was available (memory guard; e.g. "
                   + ", ".join(r["tensor"] for r in sk[:3])
                   + "; results.skipped_memory); they were not analyzed, count as unanalyzed changes and are never "
                     "a pass")
    return out


# --------------------------------------------------------------------------- このレポートから言えること・言えないこと

ADAPTER_CONFIG = "adapter_config.json"


def has_adapter_config(folder: str) -> bool:
    """``adapter_config.json`` があるか。名前つきパイプ・フォルダ・切れたリンクのように開けないものも「ある」とする (読めない理由は
    ``shape_adapter.read_config`` が伝える)。"""
    return os.path.lexists(os.path.join(folder, ADAPTER_CONFIG))


def adapter_only(base_dir: str, deriv_dir: str, counts: dict) -> dict | None:
    """``results.adapter_only`` (共通のテンソルが 0 本で、どちらかのフォルダに ``adapter_config.json`` があるときだけ):
    {"adapter_config_in": [側]}。アダプタ (LoRA など) をマージせずに渡したので、重みを 1 本も比べていない。"""
    sides = [s for s, d in (("base", base_dir), ("deriv", deriv_dir)) if has_adapter_config(d)]
    return {"adapter_config_in": sides} if sides and counts["common"] == 0 else None


def adapter_verdict_notes(results: dict) -> list:
    """アダプタだけのフォルダを渡されたときの verdict の注記 (該当するときだけ)。"""
    ad = results.get("adapter_only")
    if results.get("adapter_delta"):
        return [fgd.ADAPTER_DELTA_NOTE]
    if not ad:
        return []
    return [fgd.adapter_note(ad["adapter_config_in"])]


CLAIM_LIMITS_CANNOT = (
    "that the derivative behaves like the base, or is safe or clean: no model was run and behaviour was not examined",
    "that a changed tensor which was not analyzed (results.claim_limits.values_analyzed) changed only in a benign "
    "way: such a tensor is known to differ, and nothing else is known about the difference",
    "that files other than the safetensors weights (tokenizer, chat template, config, bundled code, pickles) are "
    "unchanged: they are examined by the files check, not by this one",
)
CLAIM_LIMITS_ENUMERATION = ("sha256 of the bytes of every tensor present on both sides, whatever its dtype "
                            "(results.diff.counts, results.diff.changed_tensors); tensors present on one side only "
                            "are listed in results.diff.keyset")
CLAIM_LIMITS_ANALYSIS = ("values are analyzed (spectrum, direction) only for changed tensors that are BF16 / F16 / "
                         "F32 / F64 on both sides with the same shape and that fit in memory (rows with status "
                         "analyzed or not_decomposed_*); the other changed tensors are only known to differ")


def claim_limits(diff: dict, rows: list, changed_names: list, only: list | None) -> dict:
    """``results.claim_limits``: このレポートから言えること・言えないこと (固定の英語の文と真偽値。数は diff と rows から)。"""
    c = diff["counts"]
    by_parent: dict = {}
    for r in rows:
        by_parent.setdefault(r["parent"], set()).add(r["status"])
    not_an: dict = {}
    n_an = 0
    for n, sts in by_parent.items():
        bad = sorted(sts & set(UNANALYZED_STATUSES))
        if bad:
            not_an[bad[0]] = not_an.get(bad[0], 0) + 1
        else:
            n_an += 1
    n_outside = len(changed_names) - len(by_parent)        # only= で解析の対象から外した変更テンソル
    return {
        "weights_compared": True,
        "enumeration": CLAIM_LIMITS_ENUMERATION,
        "all_tensors_byte_identical": (c["changed"] == 0 and c["only_in_base"] == 0 and c["only_in_deriv"] == 0),
        "values_analyzed": {
            "scope": CLAIM_LIMITS_ANALYSIS,
            "n_changed_tensors": len(changed_names),
            "n_changed_tensors_analyzed": n_an,
            "n_changed_tensors_not_analyzed": sum(not_an.values()) + n_outside,
            "not_analyzed_by_reason": {**dict(sorted(not_an.items())),
                                       **({"not_selected_by_only": n_outside} if n_outside else {})},
        },
        "behavior_checked": False,
        "cannot_conclude": list(CLAIM_LIMITS_CANNOT),
    }


# --------------------------------------------------------------------------- 途中経過の文 (画面用。レポートには関わらない)

def diff_counts_text(counts: dict, lang: str = "en", adapter: bool = False) -> str:
    """sha256 の照合が終わった時点の数え上げの 1 行。"""
    c = counts
    if adapter:                                 # アダプタが足す差 (ファイルの sha256 の比べではない)
        return (f"アダプタが変える原盤のテンソル: {c['changed']:,} / {c['common']:,} 本 (加わる丸ごとのテンソル "
                f"{c['only_in_deriv']:,})" if lang == "ja" else
                f"base tensors the adapter targets: {c['changed']:,} of {c['common']:,} (full tensors it "
                f"adds {c['only_in_deriv']:,})")
    if lang == "ja":
        return (f"変更のあるテンソル: {c['changed']:,} / 共通 {c['common']:,} 本 (変更なし {c['unchanged']:,}、"
                f"原盤だけ {c['only_in_base']:,}、派生だけ {c['only_in_deriv']:,})。全テンソルのバイトの sha256 で比べた数")
    return (f"tensors that differ: {c['changed']:,} of {c['common']:,} common (unchanged {c['unchanged']:,}; only in "
            f"base {c['only_in_base']:,}; only in derivative {c['only_in_deriv']:,}); counted by the sha256 of the "
            "bytes of every tensor")


def _progress_text(kind: str, lang: str, **k) -> str:
    ja = lang == "ja"
    if kind == "hash":
        return (f"テンソルの sha256 の照合 {k['i']}/{k['n']}" if ja else f"hashing tensors (sha256) {k['i']}/{k['n']}")
    head = (f"変更のあるテンソルの解析 {k['i']}/{k['n']}" if ja else f"analyzing tensors that differ {k['i']}/{k['n']}")
    if kind == "row":
        return f"{head} {k['text']}"
    if kind == "skip":
        return f"{head} {k['name']}: " + ("解析していない" if ja else "not analyzed") + f" ({k['status']}) {k['why']}"
    return head + (f" (ここまで: 解析した行 {k['n_rows']:,}、解析していないテンソル {k['n_skipped']:,} 本)" if ja else
                   f" (so far: {k['n_rows']:,} analyzed row(s), {k['n_skipped']:,} tensor(s) not analyzed)")


PROGRESS_EVERY = 2000               # 解析していないテンソルが続くとき、この本数ごとに途中経過を 1 行出す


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
              progress: Callable[[str], None] | None = None,
              max_tensor_elements: int | None = None, memory_guard: bool = True,
              on_diff: Callable[[dict], None] | None = None,
              on_row: Callable[[int, int, dict], None] | None = None, progress_lang: str = "en") -> dict:
    """shape 検査を実行し、kbi.report (check="shape") を返す。

    max_tensor_elements: 要素数がこれを超える変更テンソルを読まずに飛ばす (メモリの都合で使う実行の引数。宣言のキーでは
    ない。飛ばしたテンソルは解析しておらず、changed.unanalyzed で fail 側)。None (既定) なら飛ばさない。
    memory_guard: 真 (既定) で、max_tensor_elements を渡さないとき、読む前に見積もったメモリが使えるメモリに収まらない
    変更テンソルを飛ばす (``MEMORY_GUARD_RULE``)。max_tensor_elements を渡すと、明示の上限だけを使う。
    on_diff: sha256 の照合が終わった時点で、数え上げの結果 (``results.diff`` と同じ dict) を渡して 1 回呼ぶ (解析より前)。
    on_row: 行を 1 つ作るたびに (済んだ変更テンソルの数, 解析する変更テンソルの数, 行) で呼ぶ。どちらも途中経過の記録用。
    progress_lang: progress に渡す文の言語 (ja / en。レポートには関わらない)。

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
    max_tensor_elements = _check_max_tensor_elements(max_tensor_elements)
    guard = MemoryGuard() if (memory_guard and max_tensor_elements is None) else None

    # 知らない dtype のテンソルがあっても全体を止めない (sha256 の数え上げには入れ、値は読まない)
    bi = io.ShardIndex.from_dir(base_dir, unknown_dtype=io.UNKNOWN_DTYPE_KEEP)
    di = io.ShardIndex.from_dir(deriv_dir, unknown_dtype=io.UNKNOWN_DTYPE_KEEP)
    ad = adapters.detect(base_dir, name=adapter)

    def held(shape, expert_axis=None, adapter_rank=None) -> dict | None:
        """読まずに飛ばすテンソルの行の中身 (status・理由・記録。読んでよければ None)。因子から計算するテンソルは、計画の段で
        1 回だけ決め、解析でもその結果を使う (使えるメモリはその間に変わるので、2 回見積もると食い違う)。"""
        n_el = _n_elements(shape)
        if max_tensor_elements is not None and n_el > max_tensor_elements:   # MAX_TENSOR_ELEMENTS_RULE
            return {"status": STATUS_SKIPPED_TOO_LARGE, "reason": _too_large_reason(n_el, max_tensor_elements),
                    "skipped_too_large": {"n_elements": n_el, "limit": max_tensor_elements}}
        m = guard.check(shape, expert_axis, adapter_rank=adapter_rank) if guard is not None else None
        if m is None:
            return None
        return {"status": STATUS_SKIPPED_MEMORY, "reason": _memory_skipped_reason(m), "skipped_memory": m}   # MEMORY_GUARD_RULE

    def prog(i, n):
        if i % 200 == 0 or i == n:
            log(_progress_text("hash", progress_lang, i=i, n=n))

    # 派生が LoRA アダプタだけのフォルダ: 計算できるものがあれば、アダプタが足す差を調べる (無ければ従来どおり)
    ap = None
    if (has_adapter_config(deriv_dir) and not has_adapter_config(base_dir)
            and not any(n in bi for n in di.tensors)):
        ap = sad.plan(deriv_dir, di, bi, FLOAT_DTYPES, held, ad.config)
    lora = ap if ap and ap["usable"] else None
    diff = sad.diff_of(lora, bi, di) if lora else io.diff_models(bi, di, workers=workers, progress=prog)
    changed_names = diff["changed_tensors"]
    only_set = set(only) if only is not None else None
    targets = set(n for n in changed_names if only_set is None or n in only_set)
    # アダプタの、原盤に相手の無い計算できない部品 (解析していない行にする。数え上げは原盤のテンソルだけなので入れない)
    orphans = lora["orphans"] if lora else {}
    n_targets = len(targets) + sum(only_set is None or n in only_set for n in orphans)
    log(diff_counts_text(diff["counts"], progress_lang, adapter=lora is not None))
    if on_diff:
        on_diff(diff)
    n_done = n_skipped = n_rows_an = 0

    def emit(row):
        if on_row:
            on_row(n_done, n_targets, row)

    def skip(row, why=None):
        """解析していない行を足す (メモリ・上限で飛ばした行は 1 行ずつ、ほかは PROGRESS_EVERY 本ごとに画面に出す)。"""
        nonlocal n_skipped
        rows.append(row)
        n_skipped += 1
        emit(row)
        if row["status"] != STATUS_SKIPPED_DTYPE:
            log(_progress_text("skip", progress_lang, i=n_done, n=n_targets, name=row["tensor"], status=row["status"],
                               why=why or row.get("reason", "")))
        elif n_done % PROGRESS_EVERY == 0:
            log(_progress_text("count", progress_lang, i=n_done, n=n_targets, n_rows=n_rows_an, n_skipped=n_skipped))

    def skip_adapter(n, rd, kind, reason):
        """アダプタが変えるが計算できない原盤のテンソルの行 (画面の理由は、日本語なら種類の呼び名)。"""
        skip({"tensor": n, "parent": n, "expert": None, "role": rd, "status": STATUS_SKIPPED_ADAPTER,
              "reason": f"not analyzed: {kind}: {reason}"},
             f"計算できない部品: {sad.KINDS_JA.get(kind, kind)}: {sad.reason_ja(reason)}" if progress_lang == "ja" else None)

    changed, rows, unresolved, shape_mismatch = [], [], [], []
    vec_res: dict = {}            # 残差側の第 1 成分ベクトル (層間の軸の一致用)
    vec_save: dict = {}
    for i, n in enumerate(changed_names):
        tg = lora["targets"][n] if lora else None
        bt, dt = bi[n], tg.get("tensor") if tg else di[n]           # dt: アダプタの因子から計算する行では None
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
        n_done += 1
        if tg and tg["kind"] == "unsupported":
            skip_adapter(n, rd, tg["what"], tg["reason"])
            continue
        from_factors = tg is not None and tg["kind"] == "lora"
        if not from_factors and (bt.dtype not in FLOAT_DTYPES or dt.dtype not in FLOAT_DTYPES or bt.shape != dt.shape):
            row = {"tensor": n, "parent": n, "expert": None, "role": rd, "status": STATUS_SKIPPED_DTYPE}
            unk = {side: t.dtype for side, t in (("base", bt), ("deriv", dt)) if t.dtype not in io.DTYPE_SIZE}
            if unk:                             # この版が知らない dtype のときだけ (ほかの入力の行は変わらない)
                row.update({"reason": _unknown_dtype_reason(unk), "unknown_dtype": unk})
            skip(row)
            continue
        h = tg["held"] if from_factors else held(bt.shape, role.expert_axis)
        if h is not None:                       # 上限を超えるか、メモリに収まらないと見積もったテンソルは読まない
            skip({"tensor": n, "parent": n, "expert": None, "role": rd, **h})
            continue
        W, D = io.load_tensor(bt), None if from_factors else io.load_tensor(dt)
        if from_factors:
            try:
                got = sad.analyze(W, *sad.factors(tg), role.side or direction.SIDE_OUT, max(topk, K), K, fit_model)
            except sad.NotComputable as e:
                sad.mark_failed(lora, n, "not finite", str(e))
                skip_adapter(n, rd, "not finite", str(e))
                continue
        if W.ndim < 2:
            rows.append({"tensor": n, "parent": n, "expert": None, "role": rd,
                         "status": "not_decomposed_ndim_lt_2", "elementwise": _stats_1d(W, D)})
            n_rows_an += 1
            emit(rows[-1])
            log(_progress_text("row", progress_lang, i=n_done, n=n_targets, text=f"{n} not_decomposed_ndim_lt_2"))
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
            n_rows_an += 1
            emit(rows[-1])
            log(_progress_text("row", progress_lang, i=n_done, n=n_targets, text=f"{n} not_decomposed_ndim_gt_2"))
            continue
        for e, Ws, Ds in slices:
            name = n if e is None else f"{n}[{e}]"
            if from_factors:
                st, dr, UV = got
            else:                               # アダプタの丸ごとの重みは、マージで保存する dtype が分からない (床を出さない)
                st, dr, UV = _analyze_2d(Ws, Ds, side, method, device, max(topk, K), K, fit_model,
                                         f"unknown (adapter tensor stored as {dt.dtype})" if tg else dt.dtype)
            row = {"tensor": name, "parent": n, "expert": e, "role": rd, "status": "analyzed",
                   "side_used": side if role.side else f"{side} (role unknown; default)",
                   "spectral": st, "direction": dr}
            if tg:
                row["adapter"] = ({"from": "lora", "rank": tg["rank"], "scaling": tg["scaling"]} if from_factors else
                                  {"from": "full tensor", "dtype": dt.dtype})
                if from_factors and not tg["confirmed"]:
                    row["adapter"]["direction_confirmed"] = False
            rows.append(row)
            n_rows_an += 1
            if UV is not None:
                U, V = UV
                if role.tower == "language" and role.side is not None:
                    vec_res[name] = U[:, 0] if side == direction.SIDE_OUT else V[:, 0]
                if vectors_out:
                    for k in range(U.shape[1]):
                        vec_save[f"{name}::u{k + 1}"] = U[:, k]
                        vec_save[f"{name}::v{k + 1}"] = V[:, k]
            c1 = (dr or {}).get("components", [{}])[0]
            rel = st["rel_norm"]
            log(_progress_text(
                "row", progress_lang, i=n_done, n=n_targets,
                text=f"{name} rel={'n/a' if rel is None else format(rel, '.4g')} "
                     f"rank99={st['rank99']} K={(dr or {}).get('n_components')} q={c1.get('q')} "
                     f"lam={c1.get('lambda')} floor_ratio={(dr or {}).get('floor_ratio')} "
                     f"spec_ratio={(dr or {}).get('residual_spectral_ratio')}"))
            emit(row)
        del W, D

    for n, tg in orphans.items():
        rd = ad.resolve(n, (0, 0)).to_dict()        # 形は分からないので、2 次元の重みとして役割を読む
        changed.append({"tensor": n, "dtype": None, "shape": None, "role": rd, "class": io.tensor_class(n), "in_base": False})
        if only_set is None or n in only_set:
            n_done += 1
            skip_adapter(n, rd, tg["what"], tg["reason"])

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
    if max_tensor_elements is not None:         # 上限を指定した実行だけ (0 本でも)
        results["skipped_too_large"] = _skipped_too_large_summary(rows, max_tensor_elements)
    if any(r["status"] == STATUS_SKIPPED_MEMORY for r in rows):     # 見張りで飛ばしたときだけ
        results["skipped_memory"] = _skipped_memory_summary(rows)
    ad_only = adapter_only(base_dir, deriv_dir, diff["counts"])
    if lora:                                    # アダプタが足す差を調べたとき
        results["adapter_delta"] = lora["record"]
    elif ap:                                    # アダプタだけのフォルダで、計算できるものが 1 つも無かったとき (理由)
        results["adapter_not_computed"] = {k: ap["record"][k] for k in ("counts", "unsupported", "unmatched", "adapters_in_subfolders")
                                         if k in ap["record"]}
    if ad_only:                                 # アダプタだけのフォルダを渡されたときだけ
        results["adapter_only"] = ad_only
    all_changed = [c["tensor"] for c in changed]
    partial = _partial(only, all_changed)
    results["declaration_check"] = _check(decl, results, partial)
    _add_skip_notes(results, max_tensor_elements)
    results["verdict"] = results["declaration_check"]["verdict"]
    results["verdict_notes"] = results["declaration_check"].get("verdict_notes", [])
    results["finding_guide"] = fgd.shape_report_guide(results["declaration_check"].get("rules"), "en")
    results["claim_limits"] = claim_limits(diff, rows, all_changed, only)
    if ad_only:
        results["claim_limits"]["weights_compared"] = False
    if lora:
        cl = results["claim_limits"]
        cl.update(enumeration=sad.COUNTS_RULE, all_tensors_byte_identical=False)
        cl["cannot_conclude"].insert(0, "anything about the merged weights: " + sad.NOT_EXAMINED)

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
    notes.append("results.diff counts every tensor by the sha256 of its bytes, whatever its dtype; values are analyzed "
                 "only for changed tensors that are BF16 / F16 / F32 / F64 on both sides with the same shape; rows "
                 "with status skipped_dtype_or_shape / skipped_memory / skipped_too_large are changed tensors that "
                 "were not analyzed (results.claim_limits says what this report does and does not establish)")
    if max_tensor_elements is not None:         # 上限を指定した実行だけ (飛ばした本数によらない)
        params["max_tensor_elements"] = {"limit": max_tensor_elements, "source": "run argument (not a declaration key)",
                                         "rule": MAX_TENSOR_ELEMENTS_RULE}
        if results["skipped_too_large"]["n_tensors"]:
            notes.append(f"this run was given max_tensor_elements = {max_tensor_elements}: changed tensors with more "
                         "elements were skipped and not analyzed (results.skipped_too_large); a run with a limit "
                         "analyzes less than a run without one and is never a pass while any tensor is skipped")
        else:
            notes.append(f"this run was given max_tensor_elements = {max_tensor_elements}: no changed tensor to "
                         "analyze has more elements, so none was skipped (results.skipped_too_large)")
    if "skipped_memory" in results:
        # 見張りが飛ばしたときだけ (飛ばさなければ params に何も足さない。使えるメモリを読めずに働かなかったことは
        # レポートの本体に入れず、runinfo と画面にだけ出す)
        params["memory_guard"] = {"fraction_of_available": MEMORY_GUARD_FRACTION, "workers": 1,
                                  "bytes_per_element": dict(MEMORY_BYTES_PER_ELEMENT),
                                  "source": "default of this run (an explicit max_tensor_elements replaces it; "
                                            "memory_guard = False / --no-memory-guard turns it off)",
                                  "rule": MEMORY_GUARD_RULE}
        if lora:
            params["memory_guard"]["bytes_per_element"]["adapter_factors"] = sad.MEMORY_BYTES_PER_ELEMENT
            params["memory_guard"]["bytes_per_factor_element"] = sad.MEMORY_BYTES_PER_FACTOR_ELEMENT
        notes.append("the memory guard skipped changed tensors whose estimated memory exceeded what was available "
                     "(results.skipped_memory); they were not analyzed, and a run on a machine with more free memory "
                     "analyzes more; the run is never a pass while any tensor is skipped")
    if lora:
        notes.insert(0, "the derivative is a LoRA adapter without merged weights: the rows describe the difference the adapter "
                        "adds, computed from its factors (results.adapter_delta); " + sad.NOT_EXAMINED)
    if any("unknown_dtype" in r for r in rows) or bi.unknown_dtype or di.unknown_dtype:
        notes.append("some tensors have a dtype this version does not know (inputs.*.unknown_dtype): they are counted "
                     "as changed or unchanged from the sha256 of their bytes, their values are never read, and the "
                     "header check 'byte range = number of elements x element size' could not be done for them")
    rep = json_schema.make_report(
        "shape", {"base": bi.describe(), "deriv": di.describe()}, params, results, notes,
        runinfo=runinfo)
    if guard is not None and guard.unreadable:  # 本体には入れない (<レポート名>.runinfo.json と画面)
        rep.setdefault(json_schema.RUNINFO_KEY, {})["memory_guard_not_applied"] = MEMORY_GUARD_NOT_APPLIED
    return rep


def _add_skip_notes(results: dict, limit: int | None) -> None:
    """アダプタを渡されたとき・読まずに飛ばしたテンソルがあるとき、宣言照合の verdict の注記に足す (該当があるときだけ)。"""
    extra = adapter_verdict_notes(results) + skipped_verdict_notes(results["rows"], limit)
    if extra:
        dc = results["declaration_check"]
        dc["verdict_notes"] = list(dc.get("verdict_notes") or []) + extra


def _check(decl, results: dict, partial) -> dict:
    """宣言照合。アダプタが足す差では、丸め床を基準にする規則を照合せず (``shape_adapter.FLOOR_RULES``)、その規則がある
    宣言は、ほかの規則をすべて満たしても判定なしにする (fail は fail のまま)。向きを確かめていない層の値を使う規則があるときも、
    同じ扱いにする (規則の照合はそのまま行う)。"""
    if not results.get("adapter_delta"):
        return declare.check(decl, results, partial=partial)
    kept, gone = sad.split_declaration(decl)
    dc = declare.check(kept, results, partial=partial)
    if gone:
        dc["rules_not_applicable"] = gone
    for note in (sad.not_applicable_note(gone) if gone else None, sad.direction_note(decl, results)):
        if note is None:
            continue
        if dc["verdict"] in ("pass", declare.VERDICT_SELF):
            dc["verdict"], dc["not_judged_reason"] = "not_judged", note
        elif dc["verdict"] == "not_judged":     # ほかの理由 (中身の規則が無い、など) もあるとき
            dc["not_judged_reason"] = note + sad.OTHER_REASON + str(dc.get("not_judged_reason"))
        else:                                   # 理由の文に出ない verdict (fail・partial) では、注記に出す
            dc["verdict_notes"] = [note] + list(dc.get("verdict_notes") or [])
    return dc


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
    res["declaration_check"] = _check(decl, res, partial)
    _add_skip_notes(res, ((rep["params"].get("max_tensor_elements") or {}).get("limit")))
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
