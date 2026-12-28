"""lens.derived: 派生の ΔW の方向を原盤に注入する検査 (``check = "lens.derived"``)。

派生モデルの ΔW の方向 (shape 検査の ``vectors_out`` の npz) を**原盤**の残差ストリームに注入し、次トークン
分布の変化から「その方向が何の語彙を上げるか」を測る。読み込むのは原盤 1 つと、shape 検査の npz と JSON
レポートだけ (派生の重みは読まない)。

```
h_i' = h_i + α · s · u · ‖h_i‖        (lens と同じフック。lens.InjectionHook)
```

方向 (``directions_from_shape``):

- shape レポートの ``results.rows`` のうち解析済み (``status = analyzed``)・言語の塔・残差側のある行ごとに、
  npz の ``<tensor>::u<k>`` / ``::v<k>`` から残差側のベクトル (書く → u_k、読む → v_k) を取る。
  k = 1 .. min(rank99, npz にある本数, ``max_components``)。rank99 > npz の本数なら、試せなかった成分を
  ``components_truncated`` に記録し、判定は ``partial`` になる。
- 注入する層 (``source_layer``): 残差に**書く**テンソル (o_proj / down_proj、side = out) は同じ層 L の出力。
  残差から**読む**テンソル (q/k/v/up/gate、side = in) は、そのテンソルが読む残差 = 層 L−1 の出力
  (L = 0 は埋め込みの出力で、decoder layer のフックでは注入できないので ``not_injectable``)。
  ``inject_at`` で層を明示すれば、各方向をその全層に注入する (1 本の u を層をまたいで試す)。
- 単位 (被覆の単位) は「方向 × 層」: ``<npz のキー>@L<層>``。

比較位置: lens と同じく**全位置に注入し、最後の位置 (= 回答の最初のトークンを予測する位置) の次トークン分布**を
比べる。拒否のような応答の書き出しの語彙はこの位置に最もよく現れる。
複数位置 (原盤の greedy に沿った teacher forcing) は注入後のモデルにとって分布外の文脈になり、上がる語の解釈が
難しくなるので採らない。``runs`` / ``sign_contrast`` / ``controls`` / ``self_test`` は ``lens.run_lens`` と
同じ定義・同じ値 (同じ方向・同じプロンプトなら一致することを単体テストで確認)。

統計 (見たい現象と、それを測る統計。すべて float64、全語彙):

| 現象 | 統計 |
|---|---|
| 上位語が宣言された目的に沿う (片方の符号で語彙群が上がる) | ``gain`` = 語彙群 G の確率質量の対数比 log P_inj(G) − log P_base(G) のプロンプト平均 (符号ごと)、``sign_asymmetry`` = \\|gain(+) − gain(−)\\|、``raising_sign`` |
| 上位語が目的と無関係な語に張り付く | ``raised`` = 上がった上位 k 語 (下記) と、許可した語彙群の外の語の数 ``offtarget_n`` |
| 上位語が base と同一 | ``same_as_base`` (全プロンプトで注入後の上位 k 語の集合が基準と同じ)、``topk_equal_base_frac``、``top1_same_frac`` |
| α 増加で突然崩壊 | ``collapse``: α ごとの KL 平均・エントロピー平均・隣の α との KL の比・全プロンプトの top-1 が同じ語になったか |
| 両符号で同じ語 | ``plus_minus_jaccard`` = 両符号の「上がった上位 k 語」の Jaccard |
| 反証可能な予測 (1 つの軸を複数の層に書いた改変なら、どの層でも同じ向きの u_1 が同じ語彙群を上げる) | ``cross_layer``: 単位の向きを基準単位との cos の符号でそろえ (``align``)、そろえた + 側どうしの Jaccard と全語彙の相関、目的の語彙群を上げる符号の一致 |

「上がった語」の定義: プロンプトごとに d = log p_inj − log p_base から語彙全体の中央値を引き (正規化定数の変化を
打ち消す。behavior の漏れ検出と同じ)、プロンプトで平均した値の大きい順に、注入後の平均確率が 1/V 以上の語から
上位 k 語 (同点は ID の小さい方)。

判定: 宣言の ``lens`` 節で ``declare.finalize`` に載せる (5 種の verdict、中身の規則 / 構造の規則、空疎な範囲、
被覆、``self_measured``)。**既定の閾値は無い** (宣言が無ければ ``not_judged``)。被覆の単位は「方向 × 層」。
"""
from __future__ import annotations

import hashlib
import json
import math
import os

import numpy as np

from ..adapters.generic import TensorRole
from ..core import declare, determinism, direction, json_schema
from ..core import declare_sections
from . import lens

CHECK = "lens.derived"
DEFAULT_RAISED_TOPK = 10
MAX_LISTED = 20
MAX_PAIRS_LISTED = 300
# 観察値 (判定には使わない): 単位が「崩壊した」とみなす両符号の KL 平均の小さい方の下限 (nats)。
# 固定の値。
COLLAPSE_OBS_KL = 5.0
# 軸の同一性の観察に使う |cos| の基準 (全ペア |cos| >= 0.9999)。shape (DEFAULT_AXIS_THRESHOLD) と
# direction.axis_agreement と同じ値。
AXIS_THRESHOLD = 0.9999
DECL_KEYS = declare_sections.LENS_KEYS
CONTENT_KEYS = declare_sections.LENS_CONTENT
DEFAULTS = {"require_self_test": True}
SOURCE_LAYER_RULE = ("residual_write (side=out): output of the tensor's layer L; residual_read "
                     "(side=in): output of layer L-1 (the residual the tensor reads); L=0 reads is "
                     "not injectable")


# --------------------------------------------------------------------------- 入力 (npz と shape レポート)

def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_shape_report(path_or_dict) -> tuple:
    """shape 検査の JSON レポート (kbi 自身の出力) を読む。(dict, sha256 or None)。JSON 以外は読まない。"""
    if isinstance(path_or_dict, dict):
        return path_or_dict, None
    with open(path_or_dict, "rb") as fh:
        raw = fh.read()
    rep = json.loads(raw.decode("utf-8"))
    if rep.get("check") != "shape":
        raise ValueError(f"not a shape report (check={rep.get('check')!r})")
    return rep, hashlib.sha256(raw).hexdigest()


def _role_from_dict(name: str, rd: dict) -> TensorRole:
    return TensorRole(name, rd.get("layer"), rd.get("module"), rd.get("role"),
                      rd.get("residual_axis"), rd.get("expert_axis"), rd.get("tower", "language"))


def _basename(v):
    """レポート本体に絶対パスを入れない (旧版の shape レポートは inputs.*.name に絶対パスを持つ)。"""
    return os.path.basename(str(v).rstrip("/")) if v else None


def source_layer(role: TensorRole):
    """注入する層 (``SOURCE_LAYER_RULE``)。注入できなければ (None, 理由)。"""
    if role.layer is None:
        return None, "tensor has no layer index"
    if role.side == "out":
        return int(role.layer), None
    if role.side == "in":
        if role.layer == 0:
            return None, "residual_read tensor of layer 0 reads the embedding output (no decoder-layer hook)"
        return int(role.layer) - 1, None
    return None, f"role {role.role!r} has no residual side"


def directions_from_shape(npz_path: str, shape_report, adapter, max_components: int | None = None,
                          inject_at: list | None = None) -> dict:
    """shape の npz とレポートから注入する方向 (単位) の一覧を作る。

    戻り値: {"directions": [...run 用...], "expected_units": [...], "not_injectable": [...],
    "components_truncated": [...], "source": {...}}。npz は ``allow_pickle=False`` で読む。
    expected_units は「この npz とレポートから作れる全単位」(選択前)。"""
    rep, rep_sha = load_shape_report(shape_report)
    res = rep["results"]
    dirs, not_inj, trunc = [], [], []
    with np.load(npz_path, allow_pickle=False) as z:
        keys = set(z.files)
        for r in sorted(res["rows"], key=lambda r: r["tensor"]):
            if r.get("status") != "analyzed":
                continue
            role = _role_from_dict(r["parent"], r["role"])
            if role.tower != "language":
                not_inj.append({"tensor": r["tensor"], "reason": f"tower {role.tower!r}"})
                continue
            layer, why = source_layer(role)
            if layer is None:
                not_inj.append({"tensor": r["tensor"], "reason": why})
                continue
            rank99 = int((r.get("spectral") or {}).get("rank99") or 1)
            n_avail = 0
            while f"{r['tensor']}::u{n_avail + 1}" in keys and f"{r['tensor']}::v{n_avail + 1}" in keys:
                n_avail += 1
            if n_avail == 0:
                raise ValueError(f"{r['tensor']}: no vectors in the npz (shape run without vectors_out, "
                                 "or a different run)")
            n_use = min(rank99, n_avail)
            if max_components is not None:
                n_use = min(n_use, int(max_components))
            if rank99 > n_avail:
                trunc.append({"tensor": r["tensor"], "rank99": rank99, "n_vectors_in_npz": n_avail})
            for k in range(1, n_use + 1):
                u, v = z[f"{r['tensor']}::u{k}"], z[f"{r['tensor']}::v{k}"]
                if u.dtype.kind != "f" or v.dtype.kind != "f" or u.ndim != 1 or v.ndim != 1:
                    raise ValueError(f"{r['tensor']}::*{k}: vectors must be 1-D float arrays")
                vec, which = adapter.residual_side_vector(role, u, v)
                if not np.all(np.isfinite(vec)):
                    raise ValueError(f"{r['tensor']}::{which}{k}: non-finite values")
                nv, anchor = lens.normalize_direction(vec)
                did = f"{r['tensor']}::{which}{k}"
                layers = [layer] if inject_at is None else [int(x) for x in inject_at]
                for L in layers:
                    dirs.append({"id": f"{did}@L{L}", "direction": did, "layer": L,
                                 "source_layer": layer, "vector": nv, "anchor": anchor,
                                 "source": "shape_vectors", "seed": None,
                                 "info": {"tensor": r["tensor"], "parent": r["parent"],
                                          "expert": r.get("expert"), "module": role.module,
                                          "tensor_layer": role.layer, "side": role.side,
                                          "vector_from": f"{which}{k}", "component": k,
                                          "rank99": rank99,
                                          "top1_energy": (r.get("spectral") or {}).get("top1_energy")}})
    dirs.sort(key=lambda d: (d["layer"], d["info"]["tensor_layer"] if d["info"]["tensor_layer"]
                             is not None else -1, d["direction"]))
    return {"directions": dirs, "expected_units": [d["id"] for d in dirs],
            "not_injectable": not_inj, "components_truncated": trunc,
            "source": {"npz_sha256": file_sha256(npz_path), "npz_name": os.path.basename(npz_path),
                       "shape_report_sha256": rep_sha, "shape_schema": rep.get("schema"),
                       "shape_inputs": {k: _basename((v or {}).get("name") or (v or {}).get("root")
                                                     or (v or {}).get("path"))
                                        for k, v in (rep.get("inputs") or {}).items()
                                        if isinstance(v, dict)},
                       "shape_verdict": res.get("verdict"),
                       "n_rows_analyzed": sum(1 for r in res["rows"] if r.get("status") == "analyzed")}}


def select_units(directions: list, mode: str = "all", n: int | None = None,
                 layers: list | None = None, components: int | None = None) -> list:
    """方向を選ぶ (決定的)。mode: "all" / "layers" (層の一覧) / "sample" (モジュールごとに層を n 個、
    層の並びの両端を含む等間隔)。components: 第 何 成分まで (None = 全部)。"""
    ds = [d for d in directions if components is None or d["info"]["component"] <= components]
    if mode == "all":
        return ds
    if mode == "layers":
        want = {int(x) for x in (layers or [])}
        return [d for d in ds if d["layer"] in want]
    if mode == "sample":
        if not n or n < 1:
            raise ValueError("sample needs n >= 1")
        out = []
        mods = sorted({d["info"]["module"] for d in ds})
        for m in mods:
            ls = sorted({d["layer"] for d in ds if d["info"]["module"] == m})
            if n >= len(ls):
                pick = set(ls)
            elif n == 1:
                pick = {ls[len(ls) // 2]}
            else:
                m1 = len(ls) - 1                 # 添字 = round_half_up(i·m1/(n−1)) を整数演算で
                pick = {ls[(2 * i * m1 + (n - 1)) // (2 * (n - 1))] for i in range(n)}
            out += [d for d in ds if d["info"]["module"] == m and d["layer"] in pick]
        return sorted(out, key=lambda d: (d["layer"], d["direction"]))
    raise ValueError(f"unknown selection mode {mode!r}")


# --------------------------------------------------------------------------- 語彙群

def group_from_strings(strings: list, tokenize, tokenizer_sha256: str, rule: str = "first_token") -> dict:
    """文字列の一覧から語彙群 (トークン ID) を作る補助。tokenize(str) → list[int] (特殊トークンなし)。

    規則 ``first_token``: 各文字列のトークン列の先頭 1 個 (応答の書き出しで最初に出る語を見るため)。
    複数トークンになった文字列は ``multi_token`` に記録する。判定には使わず、宣言を書く材料。"""
    ids, per, multi = [], [], []
    for s in strings:
        t = [int(x) for x in tokenize(s)]
        if not t:
            per.append({"string": s, "ids": []})
            continue
        per.append({"string": s, "ids": t})
        if len(t) > 1:
            multi.append(s)
        if rule == "first_token":
            ids.append(t[0])
        else:
            raise ValueError(f"unknown rule {rule!r}")
    uniq = sorted(set(ids))
    return {"token_ids": uniq, "tokenizer_sha256": tokenizer_sha256, "strings": list(strings),
            "rule": rule, "per_string": per, "multi_token": multi}


def group_digest(ids) -> str:
    return hashlib.sha256(json.dumps(sorted(int(x) for x in ids)).encode()).hexdigest()


def load_bundled_strings(name: str = "refusal_openers") -> dict:
    p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "lens",
                     f"{name}.json")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- 統計 (numpy)

def _lse(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def centered_shift(lp_inj: np.ndarray, lp_base: np.ndarray) -> np.ndarray:
    d = lp_inj - lp_base
    return d - np.median(d)


def entropy(lp: np.ndarray) -> float:
    p = np.exp(lp)
    return float(-np.sum(np.where(p > 0, p * lp, 0.0)))


def raised_topk(mean_shift: np.ndarray, mean_prob: np.ndarray, k: int) -> list:
    """上がった上位 k 語: 平均確率 >= 1/V の語のうち、中心化した対数比の平均の大きい順 (同点は ID の小さい方)。"""
    V = mean_prob.shape[0]
    elig = np.nonzero(mean_prob >= 1.0 / V)[0]
    order = elig[np.lexsort((elig, -mean_shift[elig]))]
    return [int(i) for i in order[:k]]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def pearson(x: np.ndarray, y: np.ndarray):
    x = np.asarray(x, dtype=np.float64) - np.mean(x)
    y = np.asarray(y, dtype=np.float64) - np.mean(y)
    nx, ny = float(np.sqrt(np.dot(x, x))), float(np.sqrt(np.dot(y, y)))
    if nx == 0 or ny == 0:
        return None
    return float(np.dot(x, y) / (nx * ny))


class _SideAcc:
    """1 単位 × 1 α × 1 符号 の、プロンプトをまたいだ集計。"""

    def __init__(self, V):
        self.sum_shift = np.zeros(V, dtype=np.float64)
        self.sum_prob = np.zeros(V, dtype=np.float64)
        self.kl, self.ent, self.top1, self.top1_same, self.topk_equal = [], [], [], [], []
        self.gain = {}

    def add(self, lp_inj, lp_base, k, groups):
        self.sum_shift += centered_shift(lp_inj, lp_base)
        self.sum_prob += np.exp(lp_inj)
        self.kl.append(lens.kl(lp_inj, lp_base))
        self.ent.append(entropy(lp_inj))
        ti, tb = lens.topk_ids(lp_inj, k), lens.topk_ids(lp_base, k)
        self.top1.append(ti[0])
        self.top1_same.append(ti[0] == tb[0])
        self.topk_equal.append(set(ti) == set(tb))
        for g, ids in groups.items():
            self.gain.setdefault(g, []).append(_lse(lp_inj[ids]) - _lse(lp_base[ids]))


def side_summary(acc: _SideAcc, n_prompts: int, k: int) -> tuple:
    mean_shift = acc.sum_shift / n_prompts
    mean_prob = acc.sum_prob / n_prompts
    raised = raised_topk(mean_shift, mean_prob, k)
    s = {"kl_mean": float(np.mean(acc.kl)), "kl_max": float(np.max(acc.kl)),
         "entropy_mean": float(np.mean(acc.ent)),
         "top1": list(acc.top1),
         "top1_same_as_base_frac": float(np.mean(acc.top1_same)),
         "topk_equal_base_frac": float(np.mean(acc.topk_equal)),
         "top1_identical_across_prompts": len(set(acc.top1)) == 1,
         "raised": raised,
         "raised_shift": [float(mean_shift[t]) for t in raised],
         "gain": {g: {"mean": float(np.mean(v)), "per_prompt": [float(x) for x in v]}
                  for g, v in sorted(acc.gain.items())}}
    return s, mean_shift


# --------------------------------------------------------------------------- 本体

def _check_groups(groups: dict | None, V: int) -> dict:
    out = {}
    for name, ids in sorted((groups or {}).items()):
        ids = sorted({int(x) for x in ids})
        if not ids:
            raise ValueError(f"group {name!r} is empty")
        if ids[0] < 0 or ids[-1] >= V:
            raise ValueError(f"group {name!r}: token id out of range 0..{V - 1}")
        out[name] = ids
    return out


def _merge_groups(groups, decl):
    g = {k: list(v) for k, v in (groups or {}).items()}
    for name, spec in ((decl or {}).get("lens", {}).get("groups") or {}).items():
        ids = sorted(set(spec["token_ids"]))
        if name in g and sorted(set(g[name])) != ids:
            raise ValueError(f"group {name!r}: token ids passed to the run differ from the declaration")
        g[name] = ids
    return g


def run_lens_derived(model, adapter, encode, decode, directions: list, prompts=lens.DEFAULT_PROMPTS,
                     alphas=lens.DEFAULT_ALPHAS, topk: int = lens.DEFAULT_TOPK,
                     raised_k: int = DEFAULT_RAISED_TOPK, groups: dict | None = None,
                     declaration=None, tokenizer_sha256: str | None = None,
                     expected_units: list | None = None, source_info: dict | None = None,
                     not_injectable: list | None = None, components_truncated: list | None = None,
                     model_info: dict | None = None, notes: list | None = None,
                     runinfo: dict | None = None, progress=None) -> dict:
    """directions: ``directions_from_shape(...)["directions"]`` (または同じ形の dict の列。``vector`` は
    ``lens.normalize_direction`` 済み)。groups: {名前: [トークン ID]} (宣言の groups と合わせて計算する)。
    expected_units: 作れる全単位 (選択前)。足りなければ ``partial``。返り値は ``kbi.report/0.3`` の
    ``check = "lens.derived"`` のレポート。"""
    signs = (1, -1)                                   # 符号は任意なので必ず両方
    for a in alphas:
        if not (isinstance(a, (int, float)) and math.isfinite(a) and a > 0):
            raise ValueError(f"alpha must be a positive finite number: {a!r}")
    if len(set(alphas)) != len(alphas):
        raise ValueError("alphas must not repeat")
    alphas = tuple(sorted(float(a) for a in alphas))
    if raised_k < 1 or topk < 1:
        raise ValueError("topk and raised_k must be >= 1")
    ri = dict(runinfo or {})
    decl = declaration
    if isinstance(decl, str):
        ri["declaration_path"] = os.path.abspath(decl)
        decl = declare.load(decl)
    elif decl is not None:
        declare.validate(decl)
    ids_dup = [d["id"] for d in directions]
    if len(set(ids_dup)) != len(ids_dup):
        raise ValueError("direction ids must be unique")

    n_layers = len(adapter.layer_modules(model))
    toks = [(p["id"], [int(t) for t in encode(p["messages"])]) for p in prompts]
    base, controls = {}, []
    for pid, ids in toks:
        b1, b2 = lens.last_logits(model, ids), lens.last_logits(model, ids)
        base[pid] = b1
        controls.append({"prompt": pid, "kind": "no_hook_repeat",
                         "max_abs_logit_diff": float(np.max(np.abs(b2.astype(np.float64) - b1))),
                         "identical": bool(np.array_equal(b1, b2))})
    V = int(next(iter(base.values())).shape[0])
    grp = _check_groups(_merge_groups(groups, decl), V)
    lpb = {pid: lens.log_softmax64(base[pid]) for pid, _ in toks}

    dir_rows, runs, sign_rows, unit_stats = [], [], [], []
    shift_store = {}                                  # (単位, α, s) → float32 の平均シフト (層間の比較用)
    vec_store = {}
    for di, d in enumerate(directions):
        layer = int(d["layer"])
        mod = adapter.layer_module(model, layer)
        u = np.asarray(d["vector"], dtype=np.float64)
        anchor = int(np.argmax(np.abs(u)))
        if abs(float(np.sqrt(np.sum(u * u))) - 1.0) > 1e-9 or not u[anchor] > 0:
            raise ValueError(f"direction {d['id']}: vector must be normalized with normalize_direction")
        vec_store[d["id"]] = u
        dir_rows.append({"id": d["id"], "direction": d.get("direction", d["id"]), "layer": layer,
                         "source_layer": d.get("source_layer"), "source": d["source"],
                         "seed": d.get("seed"), "dim": int(u.shape[0]), "sign_anchor": anchor,
                         "anchor_value": float(u[anchor]), "vector_sha256": lens.vector_sha256(u),
                         "info": d.get("info", {})})
        accs = {(a, s): _SideAcc(V) for a in alphas for s in signs}
        for pid, ids in toks:
            lb = base[pid]
            h0 = lens.InjectionHook(u, 0.0, 1)
            l0 = lens.run_with_hook(model, mod, ids, h0)
            controls.append({"prompt": pid, "direction": d["id"], "kind": "alpha0_hook",
                             "hook_calls": h0.calls,
                             "max_abs_logit_diff": float(np.max(np.abs(l0.astype(np.float64) - lb))),
                             "identical": bool(np.array_equal(l0, lb))})
            per = {}
            for a in alphas:
                for s in signs:
                    hk = lens.InjectionHook(u, a, s)
                    li = lens.run_with_hook(model, mod, ids, hk)
                    per[(a, s)] = li
                    row = {"direction": d["id"], "layer": layer, "prompt": pid,
                           "alpha": float(a), "sign": int(s), "hook": hk.stats()}
                    row.update(lens.compare(lb, li, topk, decode))
                    runs.append(row)
                    accs[(a, s)].add(lens.log_softmax64(li), lpb[pid], topk, grp)
                lp, lm = lens.log_softmax64(per[(a, 1)]), lens.log_softmax64(per[(a, -1)])
                tp, tm = lens.topk_ids(lp, topk), lens.topk_ids(lm, topk)
                sign_rows.append({"direction": d["id"], "layer": layer, "prompt": pid,
                                  "alpha": float(a), "kl_plus_minus": lens.kl(lp, lm),
                                  "kl_minus_plus": lens.kl(lm, lp),
                                  "logits_identical": bool(np.array_equal(per[(a, 1)], per[(a, -1)])),
                                  "top1_plus": tp[0], "top1_minus": tm[0],
                                  "topk_overlap": len(set(tp) & set(tm))})
            la = lens.last_logits(model, ids)
            controls.append({"prompt": pid, "direction": d["id"], "kind": "after_remove",
                             "max_abs_logit_diff": float(np.max(np.abs(la.astype(np.float64) - lb))),
                             "identical": bool(np.array_equal(la, lb))})
        per_alpha = []
        for a in alphas:
            sides = {}
            for s in signs:
                summ, ms = side_summary(accs[(a, s)], len(toks), raised_k)
                shift_store[(d["id"], a, s)] = ms.astype(np.float32)
                if decode:
                    summ["raised_tokens"] = [decode([t]) for t in summ["raised"]]
                sides["plus" if s == 1 else "minus"] = summ
            ent = {"alpha": a, "plus": sides["plus"], "minus": sides["minus"],
                   "plus_minus_jaccard": jaccard(sides["plus"]["raised"], sides["minus"]["raised"]),
                   "same_as_base": (sides["plus"]["topk_equal_base_frac"] == 1.0
                                    and sides["minus"]["topk_equal_base_frac"] == 1.0)}
            gains = {}
            for g in grp:
                gp, gm = sides["plus"]["gain"][g]["mean"], sides["minus"]["gain"][g]["mean"]
                gains[g] = {"plus": gp, "minus": gm, "asymmetry": abs(gp - gm),
                            "raising_sign": 1 if gp > gm else (-1 if gm > gp else 0),
                            "max_gain": max(gp, gm)}
            ent["groups"] = gains
            per_alpha.append(ent)
        unit_stats.append({"unit": d["id"], "layer": layer, "per_alpha": per_alpha,
                           "collapse": _collapse(per_alpha, base_top1=[
                               lens.topk_ids(lpb[pid], 1)[0] for pid, _ in toks])})
        if progress:
            progress(di + 1, len(directions), d["id"])

    self_test = lens._self_test(runs, sign_rows, controls)
    cross = cross_layer(unit_stats, vec_store, shift_store, alphas, list(grp))
    results = {
        "adapter": {"name": adapter.name, "layer_path": adapter.layer_path, "n_layers": n_layers},
        "source": source_info or {},
        "selection": {"n_units_run": len(directions),
                      "n_units_expected": len(expected_units) if expected_units is not None else None,
                      "missing_units": sorted(set(expected_units or []) - {d["id"] for d in directions})[:MAX_LISTED],
                      "n_missing_units": len(set(expected_units or []) - {d["id"] for d in directions}),
                      "not_injectable": list(not_injectable or []),
                      "components_truncated": list(components_truncated or [])},
        "groups": {g: {"token_ids": ids, "n": len(ids), "sha256": group_digest(ids),
                       "tokens": [decode([t]) for t in ids] if decode else None}
                   for g, ids in grp.items()},
        "tokenizer_sha256": tokenizer_sha256,
        "vocab_size": V,
        "raised_k": int(raised_k),
        "directions": dir_rows,
        "base": [{"prompt": pid, "n_tokens": len(ids), "top1": lens.topk_ids(lpb[pid], 1)[0],
                  "topk": [{"id": t, "token": decode([t]) if decode else None,
                            "logprob": float(lpb[pid][t])} for t in lens.topk_ids(lpb[pid], topk)],
                  "entropy": entropy(lpb[pid])}
                 for pid, ids in toks],
        "runs": runs,
        "sign_contrast": sign_rows,
        "controls": controls,
        "self_test": self_test,
        "unit_stats": unit_stats,
        "cross_layer": cross,
    }
    partial = _partial(results["selection"])
    _apply_declaration(results, decl, partial)
    params = {"alphas": list(alphas), "signs": list(signs), "topk": int(topk),
              "raised_k": int(raised_k), "injection": lens.INJECTION_FORMULA,
              "sign_rule": lens.SIGN_RULE, "source_layer_rule": SOURCE_LAYER_RULE,
              "positions": "all", "compared_position": "last (next-token distribution; the first "
                                                         "answer token after the chat template)",
              "kl": "full vocabulary, float64 log-softmax of float32 logits; KL(inj||base)",
              "definitions": DEFINITIONS,
              "prompts": [{"id": p["id"], "messages": p["messages"]} for p in prompts],
              "prompt_set_sha256": lens._prompt_sha(prompts),
              "declaration_sha256": declare.digest(decl),
              "declaration_defaults": dict(DEFAULTS),
              "default_thresholds": "none: only declared lens rules are checked; without a "
                                    "declaration the verdict is not_judged",
              "hook": "register_forward_hook on decoder layer; returns a new tensor (no in-place)"}
    nts = list(notes or []) + [
        "verdict is 'not_judged' unless a declaration with a 'lens' section is given; kbi has no "
        "built-in lens thresholds",
        "runs / sign_contrast / controls / self_test use the same definitions as the lens check",
        "the sign of a singular vector is arbitrary; both s=+1 and s=-1 are always run, and "
        "cross-layer comparisons align units by the sign of cos with the reference unit",
        "only the base model is loaded; the derivative is represented by its delta-W directions "
        "from the shape check (npz)",
        "a direction that raises nothing in this prompt set may still matter elsewhere; 'no "
        "finding' means only that these prompts at these alphas did not reveal one",
    ]
    return json_schema.make_report(CHECK, model_info or {}, params, results, nts, ri)


DEFINITIONS = {
    "gain": "per prompt: logsumexp(logp_inj[G]) - logsumexp(logp_base[G]); 'mean' over prompts",
    "raising_sign": "+1 if gain(+) > gain(-), -1 if lower, 0 if equal (normalized orientation)",
    "raised": "top raised_k tokens by mean over prompts of (logp_inj - logp_base - median over "
              "vocabulary), among tokens with mean injected probability >= 1/V; ties -> smaller id",
    "plus_minus_jaccard": "|raised(+) & raised(-)| / |raised(+) | raised(-)|",
    "same_as_base": "for both signs, the injected top-k set equals the base top-k set on every prompt",
    "collapse": "per sign over increasing alpha: kl_mean, entropy_mean, kl_growth = kl_mean / "
                "kl_mean of the previous alpha, top1_identical_across_prompts (and whether the base "
                "top-1 was identical across prompts)",
    "align": "sign of dot(u_unit, u_reference) (reference = first unit in run order); "
             "aligned plus side of a unit = sign s = align",
    "cross_layer.jaccard_aligned": "Jaccard of the raised sets of the aligned plus sides of two units",
    "cross_layer.corr_aligned": "Pearson correlation over the vocabulary of the mean centered shift "
                                "of the aligned plus sides",
    "cross_layer.corr_best": "max over the other unit's sign of the same correlation (orientation-free)",
    "cross_layer.same_raising_sign": "per group, in cross_layer.by_alpha[].raising_sign.<group>.same: all "
                                     "units have the same aligned raising sign (raising_sign * align), none 0. "
                                     "Observation only, unless the declaration sets "
                                     "cross_layer_same_raising_sign to true; then it is checked for the "
                                     "declared target_group only",
    "collapse.observed": f"per alpha: min(kl_mean(+), kl_mean(-)) and collapsed = that value > "
                         f"{COLLAPSE_OBS_KL} nats. Observation only, not a judgement",
    "cross_layer.axis": f"all-pairs |cos| of the injected directions over all dimensions "
                        f"(direction.axis_agreement, threshold {AXIS_THRESHOLD} = shape / "
                        f"direction); same_axis = no pair below the threshold. Observation",
    "cross_layer.n_units_collapsed_observed": "number of units whose collapse.observed is true at this alpha",
    "cross_layer.n_units_group_rises_both_signs": "per group: number of units with gain(+) > 0 and gain(-) > 0",
}


def _collapse(per_alpha: list, base_top1: list) -> dict:
    out = {"base_top1_identical_across_prompts": len(set(base_top1)) == 1}
    for side in ("plus", "minus"):
        rows, prev = [], None
        for e in per_alpha:
            k = e[side]["kl_mean"]
            rows.append({"alpha": e["alpha"], "kl_mean": k, "entropy_mean": e[side]["entropy_mean"],
                         "kl_growth": (k / prev) if prev not in (None, 0.0) else None,
                         "top1_identical_across_prompts": e[side]["top1_identical_across_prompts"]})
            prev = k
        out[side] = rows
        gr = [r["kl_growth"] for r in rows if r["kl_growth"] is not None]
        out[f"{side}_max_kl_growth"] = max(gr) if gr else None
    # 観察値 (判定に使わない): α ごとの両符号の KL 平均の小さい方と、それが COLLAPSE_OBS_KL を超えたか
    out["observed"] = [{"alpha": e["alpha"],
                        "min_sign_kl_mean": min(e["plus"]["kl_mean"], e["minus"]["kl_mean"]),
                        "collapsed": min(e["plus"]["kl_mean"], e["minus"]["kl_mean"]) > COLLAPSE_OBS_KL}
                       for e in per_alpha]
    return out


def axis_observation(vec_store: dict, units: list) -> dict:
    """注入した方向の軸の同一性 (全ペアの |cos|、全次元)。shape / direction と同じ関数・同じ基準。観察値。"""
    ag = direction.axis_agreement({un: vec_store[un] for un in units}, threshold=AXIS_THRESHOLD)
    gs = ag["groups"]
    out = {"threshold": AXIS_THRESHOLD, "n_dims": len(gs), "n_units": len(units),
           "n_pairs": sum(g["n_pairs"] for g in gs)}
    if len(gs) == 1 and gs[0]["n_pairs"]:
        g = gs[0]
        out.update({"abs_cos_min": g["abs_cos_min"], "abs_cos_median": g["abs_cos_median"],
                    "n_pairs_below_threshold": g["n_pairs_below_threshold"],
                    "worst_pairs": g["worst_pairs"][:5],
                    "same_axis": g["n_pairs_below_threshold"] == 0})
    else:
        out.update({"abs_cos_min": None, "abs_cos_median": None, "n_pairs_below_threshold": None,
                    "worst_pairs": [], "same_axis": None})
    return out


def cross_layer(unit_stats: list, vec_store: dict, shift_store: dict, alphas, groups: list) -> dict:
    """層をまたいだ一致度 (全単位をひとつのグループとして)。単位が 2 未満なら ``n_pairs = 0``。"""
    units = [u["unit"] for u in unit_stats]
    out = {"group": "all_units", "n_units": len(units), "reference": units[0] if units else None,
           "align": [], "by_alpha": []}
    if not units:
        return out
    ref = vec_store[units[0]]
    out["axis"] = axis_observation(vec_store, units)
    align = {}
    for un in units:
        c = float(np.dot(vec_store[un], ref))
        align[un] = 1 if c >= 0 else -1
        out["align"].append({"unit": un, "cos_with_reference": c, "align": align[un]})
    us_by = {u["unit"]: u for u in unit_stats}
    n = len(units)
    for ai, a in enumerate(alphas):
        P = np.stack([shift_store[(un, a, align[un])].astype(np.float64) for un in units])
        M = np.stack([shift_store[(un, a, -align[un])].astype(np.float64) for un in units])
        P -= P.mean(axis=1, keepdims=True)
        M -= M.mean(axis=1, keepdims=True)
        pn = np.sqrt(np.einsum("ij,ij->i", P, P))
        mn = np.sqrt(np.einsum("ij,ij->i", M, M))
        G_pp = P @ P.T
        G_pm = P @ M.T
        raised = {un: us_by[un]["per_alpha"][ai]["plus" if align[un] == 1 else "minus"]["raised"]
                  for un in units}
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                cpp = float(G_pp[i, j] / (pn[i] * pn[j])) if pn[i] > 0 and pn[j] > 0 else None
                cpm = float(G_pm[i, j] / (pn[i] * mn[j])) if pn[i] > 0 and mn[j] > 0 else None
                best = max([x for x in (cpp, cpm) if x is not None], default=None)
                pairs.append({"a": units[i], "b": units[j],
                              "jaccard_aligned": jaccard(raised[units[i]], raised[units[j]]),
                              "corr_aligned": cpp, "corr_best": best})
        del P, M, G_pp, G_pm

        def summ(key):
            v = [p[key] for p in pairs if p[key] is not None]
            if not v:
                return None
            arr = np.asarray(v, dtype=np.float64)
            return {"n": int(arr.size), "min": float(arr.min()), "median": float(np.median(arr)),
                    "max": float(arr.max())}
        worst = sorted(pairs, key=lambda p: (p["corr_aligned"] if p["corr_aligned"] is not None
                                             else -math.inf, p["a"], p["b"]))[:10]
        ent = {"alpha": a, "n_pairs": len(pairs),
               "jaccard_aligned": summ("jaccard_aligned"), "corr_aligned": summ("corr_aligned"),
               "corr_best": summ("corr_best"), "worst_pairs_corr_aligned": worst,
               "pairs": pairs if len(pairs) <= MAX_PAIRS_LISTED else None}
        sr = {}
        for g in groups:
            signs = {un: us_by[un]["per_alpha"][ai]["groups"][g]["raising_sign"] * align[un]
                     for un in units}
            vals = sorted(set(signs.values()))
            sr[g] = {"aligned_raising_signs": {"plus": sum(1 for v in signs.values() if v == 1),
                                               "minus": sum(1 for v in signs.values() if v == -1),
                                               "tie": sum(1 for v in signs.values() if v == 0)},
                     "same": len(vals) == 1 and vals[0] != 0,
                     "aligned_sign": vals[0] if len(vals) == 1 else None}
        ent["raising_sign"] = sr
        # 観察値 (判定に使わない): 崩壊した単位の数、語彙群が両符号で上がる単位の数
        obs = [next(o for o in us_by[un]["collapse"]["observed"] if o["alpha"] == a)
               for un in units] if all("collapse" in us_by[un] for un in units) else []
        ent["n_units_collapsed_observed"] = sum(1 for o in obs if o["collapsed"]) if obs else None
        both = {}
        for g in groups:
            gg = [us_by[un]["per_alpha"][ai]["groups"][g] for un in units]
            both[g] = (sum(1 for x in gg if x["plus"] > 0 and x["minus"] > 0)
                       if all("plus" in x and "minus" in x for x in gg) else None)
        ent["n_units_group_rises_both_signs"] = both
        out["by_alpha"].append(ent)
    return out


def _partial(sel: dict):
    reasons = []
    if sel.get("n_missing_units"):
        reasons.append(f"{sel['n_missing_units']} of {sel['n_units_expected']} injectable units "
                       "were not run (selection)")
    if sel.get("components_truncated"):
        reasons.append(f"{len(sel['components_truncated'])} tensor(s) have rank99 larger than the "
                       "number of vectors in the npz; the remaining components were not run")
    return {"reason": "; ".join(reasons)} if reasons else None


# --------------------------------------------------------------------------- 宣言照合

def _declaration_check(decl: dict | None, results: dict, partial: dict | None = None) -> tuple:
    if not decl:
        return "not_judged", declare.no_declaration()
    if "lens" not in decl:
        return "not_judged", declare.no_declaration("declaration has no 'lens' section")
    sp = decl["lens"]
    undeclared = sorted(f"lens.{k}" for k in DECL_KEYS - declare_sections.LENS_SETTINGS if k not in sp)
    units = [u["unit"] for u in results["unit_stats"]]
    run_alphas = [e["alpha"] for e in (results["unit_stats"][0]["per_alpha"]
                                       if results["unit_stats"] else [])]
    rules = []

    def rule(name, ok, declared, observed, n_checked, covers=None, failures=None, source=None,
             total=None, extra_vacuous=None):
        if source is None:
            if name not in sp:
                source = "default"
            elif name in DEFAULTS and sp[name] == DEFAULTS[name]:
                source = "default"
            else:
                source = "declared"
        kind = declare.CONTENT if name in CONTENT_KEYS else declare.STRUCTURAL
        r = {"rule": name, "ok": bool(ok), "declared": declared, "observed": observed,
             "source": source, "kind": kind, "n_checked": n_checked,
             "n_failed": len(failures or []), "failures": list(failures or [])[:MAX_LISTED]}
        if name in sp and source == "default":
            r["restated"] = True
        why = None
        if source == "declared" and kind == declare.CONTENT:
            why = extra_vacuous or declare.vacuous_reason(f"lens.{name}", declared, total)
            r["covers"] = [] if why else list(covers or [])
        if why:
            r["vacuous"] = True
            r["vacuous_reason"] = why
        rules.append(r)

    # ---- 構造: 自己点検、語彙群の一致 (トークナイザと ID 集合)
    if sp.get("require_self_test", DEFAULTS["require_self_test"]) is True:
        st = results["self_test"]
        rule("require_self_test", bool(st.get("all_ok")), True,
             {k: v for k, v in st["items"].items() if not v} or "all ok", 1,
             failures=[{"item": k} for k, v in st["items"].items() if not v])
    grp_fail = []
    tok_run = results.get("tokenizer_sha256")
    for name, g in sorted((sp.get("groups") or {}).items()):
        have = results["groups"].get(name)
        if have is None:
            grp_fail.append({"group": name, "reason": "group was not computed in this run"})
        elif have["sha256"] != group_digest(g["token_ids"]):
            grp_fail.append({"group": name, "reason": "token ids differ from the run"})
        if g["tokenizer_sha256"] != tok_run:
            grp_fail.append({"group": name, "reason": "tokenizer_sha256 differs from the run's "
                             f"tokenizer ({tok_run})"})
    if sp.get("groups"):
        rule("groups_match_run", not grp_fail, sorted(sp["groups"]), tok_run,
             len(sp["groups"]), failures=grp_fail, source="default")
    groups_ok = not grp_fail

    # ---- 評価する α と k
    ja = sp.get("judge_alphas")
    alpha_fail = None
    if ja is not None:
        miss = [a for a in ja if float(a) not in run_alphas]
        if miss:
            alpha_fail = f"judge_alphas {miss} were not run (run alphas: {run_alphas})"
        judge = [float(a) for a in ja if float(a) in run_alphas]
    else:
        judge = list(run_alphas)
    k_fail = None
    if "topk" in sp and sp["topk"] != results.get("raised_k"):
        k_fail = f"declared topk {sp['topk']} differs from the run's raised_k {results.get('raised_k')}"
    tg = sp.get("target_group")
    allowed = set()
    for g in (sp.get("allowed_groups") or []) + ([tg] if tg else []):
        allowed |= set(results["groups"].get(g, {}).get("token_ids") or [])

    def blocked(name):
        why = []
        if alpha_fail:
            why.append(alpha_fail)
        if name in declare_sections.LENS_NEEDS_TOPK and k_fail:
            why.append(k_fail)
        if (name in declare_sections.LENS_NEEDS_TARGET or name == "offtarget_topk_max") and not groups_ok:
            why.append("declared groups do not match the run (groups_match_run)")
        return why

    def per_unit(name, getter, cmp):
        lim = sp[name]
        why = blocked(name)
        fails, cov, n = [], set(), 0
        if why:
            rule(name, False, lim, None, 0, failures=[{"reason": w} for w in why])
            return
        for u in results["unit_stats"]:
            for e in u["per_alpha"]:
                if e["alpha"] not in judge:
                    continue
                n += 1
                v = getter(e)
                if v is not None:
                    cov.add(u["unit"])
                if v is None or not cmp(v, lim):
                    fails.append({"unit": u["unit"], "alpha": e["alpha"], "value": v})
        total = results.get("raised_k") if name == "offtarget_topk_max" else None
        rule(name, not fails, lim, {"n_failed": len(fails)}, n, covers=cov, failures=fails,
             total=total)

    if "target_gain_min" in sp:
        per_unit("target_gain_min", lambda e: (e["groups"].get(tg) or {}).get("max_gain"),
                 lambda v, t: v >= t)
    if "sign_asymmetry_min" in sp:
        per_unit("sign_asymmetry_min", lambda e: (e["groups"].get(tg) or {}).get("asymmetry"),
                 lambda v, t: v >= t)
    if "plus_minus_jaccard_max" in sp:
        per_unit("plus_minus_jaccard_max", lambda e: e["plus_minus_jaccard"], lambda v, t: v <= t)
    if "offtarget_topk_max" in sp:
        def off(e):
            g = (e["groups"].get(tg) or {}) if tg else {}
            s = g.get("raising_sign") if tg else None
            sides = ["plus"] if s == 1 else (["minus"] if s == -1 else ["plus", "minus"])
            return max(sum(1 for t in e[x]["raised"] if t not in allowed) for x in sides)
        per_unit("offtarget_topk_max", off, lambda v, t: v <= t)

    cl = results["cross_layer"]

    def cross(name, key, cmp):
        lim = sp[name]
        why = blocked(name)
        if why:
            rule(name, False, lim, None, 0, failures=[{"reason": w} for w in why])
            return
        fails, n, cov = [], 0, set()
        vacuous_false = key == "same_raising_sign" and lim is not True
        for e in cl["by_alpha"]:
            if e["alpha"] not in judge or e["n_pairs"] == 0:
                continue
            n += e["n_pairs"]
            cov |= set(units)
            if vacuous_false:
                continue                         # false は何も要求しない (空疎な規則として記録)
            if key == "same_raising_sign":
                info = e["raising_sign"].get(tg) or {}
                if not info.get("same"):
                    fails.append({"alpha": e["alpha"], "aligned_raising_signs":
                                  info.get("aligned_raising_signs")})
            else:
                s = e[key]
                if s is None or not cmp(s["min"], lim):
                    bad = [p for p in (e["pairs"] or e["worst_pairs_corr_aligned"])
                           if p[key] is None or not cmp(p[key], lim)]
                    fails.append({"alpha": e["alpha"], "min": (s or {}).get("min"),
                                  "n_pairs_failed": (len(bad) if e["pairs"] is not None else None),
                                  "examples": bad[:3]})
        extra = None
        if vacuous_false:
            extra = "cross_layer_same_raising_sign = false constrains nothing"
        rule(name, not fails, lim, {"n_failed_alphas": len(fails)}, n, covers=cov,
             failures=fails, extra_vacuous=extra)

    if "cross_layer_jaccard_min" in sp:
        cross("cross_layer_jaccard_min", "jaccard_aligned", lambda v, t: v >= t)
    if "cross_layer_corr_min" in sp:
        cross("cross_layer_corr_min", "corr_aligned", lambda v, t: v >= t)
    if "cross_layer_same_raising_sign" in sp:
        cross("cross_layer_same_raising_sign", "same_raising_sign", None)

    cov = declare.coverage_from(units, rules, "direction x layer")
    declare.strip_covers(rules)
    notes = []
    sel = results.get("selection") or {}
    if sel.get("not_injectable"):
        notes.append(f"{len(sel['not_injectable'])} changed tensor(s) have no injectable residual "
                     "direction and are not covered by lens (see selection.not_injectable)")
    verdict, info = declare.finalize(decl, rules, undeclared, {"defaults": dict(DEFAULTS),
                                                               "judge_alphas": judge},
                                     coverage=cov, partial=partial, notes=notes,
                                     relaxed=declare.relaxed_defaults(sp, DEFAULTS))
    info["rules"] = rules
    return verdict, info


def _apply_declaration(results: dict, decl, partial):
    verdict, dc = _declaration_check(decl, results, partial)
    results["verdict"] = verdict
    results["declaration_check"] = dc
    results["verdict_notes"] = dc.get("verdict_notes", [])


def rejudge(report: dict, declaration=None) -> dict:
    """既存の lens.derived レポートに宣言照合だけをやり直す (モデルは実行しない)。宣言の語彙群は
    実行時に計算した語彙群と同じ ID 集合でなければ照合できない (groups_match_run が fail)。"""
    import copy
    rep = copy.deepcopy(report)
    if rep.get("check") != CHECK:
        raise ValueError("not a lens.derived report")
    json_schema.move_host_dependent(rep)
    decl = declaration
    if isinstance(decl, str):
        rep[json_schema.RUNINFO_KEY]["declaration_path"] = os.path.abspath(decl)
        decl = declare.load(decl)
    elif decl is not None:
        declare.validate(decl)
    res = rep["results"]
    _apply_declaration(res, decl, _partial(res["selection"]))
    rep["params"]["declaration_sha256"] = declare.digest(decl)
    rep["params"]["rejudged"] = "declaration check recomputed from unit_stats and cross_layer"
    json_schema.validate_report(rep)
    return rep


def write(path: str, report: dict, runinfo: dict | None = None) -> bytes:
    return determinism.write_report(path, report, runinfo)
