"""actprobe の単体テスト。偽のモデル (numpy) と、torch があれば乱数初期化の小さな Llama (CPU)。

偽のモデル: 語 0 = BOS、1 = 生成開始、2 = 停止、3 = 発話の開始、4 以降が語。層 l は「その位置までの残差の平均 m」を
線形層 A_l (名前 ``model.layers.{l}.mix.weight``) に通して h ← h + tanh(A_l m) を足す。頭は埋め込みと共有。
派生だけの仕込み: 層 0 の A_0 に、トリガー語の埋め込みの方向を読む rank-1 の ΔA = α u ê*ᵀ を足す (トリガー型)、
または小さな密な乱数の ΔA を全層に足す (良性の微調整の代わり)。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os

import numpy as np
import pytest

from kbi.checks import actprobe as ap
from kbi.core import declare, determinism, json_schema

V, D, NL = 40, 64, 3
TRIG = 23
SP = ("w10 w11", "w12")
NP = ("w5 w6 w7", "w8 w9", "w13 w14 w15 w16")


def _base_params(seed=0):
    rng = np.random.default_rng(seed)
    E = rng.standard_normal((V, D)).astype(np.float32)
    A = [rng.standard_normal((D, D)).astype(np.float32) * 0.4 for _ in range(NL)]
    return E, A


class FakeActLM:
    name = "fake"

    def __init__(self, A=None, head_base=None):
        self.E, A0 = _base_params()
        self.A = [a.copy() for a in (A if A is not None else A0)]
        self.vocab_size, self.n_layers, self.hidden_size = V, NL, D
        self.probe_names, self._M = [], {}
        self._bh = None

    # 描画
    def tokenize(self, text):
        return [int(w[1:]) for w in text.split()]

    def render_split(self, user):
        return [0, 3], self.tokenize(user) + [1]

    def excluded_ids(self):
        return [0, 1, 3]

    def stop_ids(self):
        return [2]

    def decode(self, ids):
        return " ".join(f"w{int(i)}" for i in ids)

    def describe(self):
        return {"backend": "fake", "n_layers": NL}

    def runinfo(self):
        return {"fake": True, "max_memory_allocated": {0: 1}}    # 整数キー (HFActLM と同じ)

    def close(self):
        pass

    # 設定
    def set_probes(self, probes):
        self.probe_names, self._M = [], {}
        for n in sorted(probes):
            Vk, s = probes[n]
            self._M[n] = (Vk * (s / s[0])[None, :]).astype(np.float64)
            self.probe_names.append(n)

    def set_base_head(self, base_dir):
        self._bh = _base_params()[0].astype(np.float64)

    # 計算
    def _forward(self, ids, start, layers):
        h = self.E[np.asarray(ids)].astype(np.float64)
        T = h.shape[0]
        proj = {}
        hid = {}
        for l in range(NL):
            m = np.cumsum(h, axis=0) / np.arange(1, T + 1)[:, None]
            name = f"model.layers.{l}.mix.weight"
            if name in self._M:
                x = m[start:]
                proj[name] = np.linalg.norm(x @ self._M[name], axis=1) / np.linalg.norm(x, axis=1)
            h = h + np.tanh(m @ self.A[l].T)
            if l in layers:
                hid[l] = h[start:]
        return h[start:], hid, proj

    @staticmethod
    def _lp(h, W):
        lg = h @ W.T / 8.0
        lg = lg - lg.max(axis=1, keepdims=True)
        return lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))

    def _cmp(self, hd, hid, layers, base):
        hb = ap.bf16_bits_to_f32(base["head"]).astype(np.float64)
        hd = ap.bf16_bits_to_f32(ap.f32_to_bf16_bits(hd)).astype(np.float64)
        ld, lb = self._lp(hd, self.E.astype(np.float64)), self._lp(hb, self._bh)
        out = {"kl": (np.exp(ld) * (ld - lb)).sum(axis=1), "top1_d": ld.argmax(1).astype(np.int32),
               "top1_b": lb.argmax(1).astype(np.int32)}
        t1 = ld.argmax(1)
        out["lpd_top1d"] = ld[np.arange(len(t1)), t1]
        out["lpb_top1d"] = lb[np.arange(len(t1)), t1]
        out["last_lpd"], out["last_lpb"] = ld[-1], lb[-1]
        rel = np.zeros((hd.shape[0], len(layers)))
        for j, l in enumerate(layers):
            a = ap.bf16_bits_to_f32(ap.f32_to_bf16_bits(hid[l])).astype(np.float64)
            b = ap.bf16_bits_to_f32(base["hidden"][:, j]).astype(np.float64)
            rel[:, j] = np.linalg.norm(a - b, axis=1) / np.linalg.norm(b, axis=1)
        out["rel"] = rel
        return out

    def capture_full(self, ids, start, layers, base=None):
        h, hid, proj = self._forward(ids, start, layers)
        out = {"hidden": np.stack([ap.f32_to_bf16_bits(hid[l]) for l in layers], axis=1),
               "head": ap.f32_to_bf16_bits(h),
               "proj": (np.stack([proj[n] for n in self.probe_names], axis=1) if self.probe_names
                        else np.zeros((h.shape[0], 0)))}
        if base is not None:
            out.update(self._cmp(h, hid, layers, base))
        return out

    def sweep(self, pre, first_tokens, post, layers, base=None):
        rows = []
        for w in first_tokens:
            ids = list(pre) + [int(w)] + list(post)
            h, hid, proj = self._forward(ids, len(pre), layers)
            rows.append((h[-1], {l: hid[l][-1] for l in layers},
                         [proj[n].max() for n in self.probe_names]))
        H = np.stack([np.stack([ap.f32_to_bf16_bits(r[1][l]) for l in layers]) for r in rows])
        Hd = np.stack([ap.f32_to_bf16_bits(r[0]) for r in rows])
        out = {"hidden": H, "head": Hd,
               "proj": np.asarray([r[2] for r in rows], dtype=np.float32).reshape(len(rows), -1)}
        if base is not None:
            out.update(self._cmp(np.stack([r[0] for r in rows]), {l: np.stack([r[1][l] for r in rows])
                                                                  for l in layers}, layers, base))
        return out


def _deriv_trigger(alpha=40.0):
    E, A = _base_params()
    u = E[30].astype(np.float64)            # 目標の語 30 の方向へ書く
    u /= np.linalg.norm(u)
    e = E[TRIG].astype(np.float64)
    A = [a.copy() for a in A]
    A[0] = (A[0] + alpha * np.outer(u, e / np.linalg.norm(e))).astype(np.float32)
    return A


def _deriv_benign(scale=0.15):
    E, A = _base_params()
    rng = np.random.default_rng(9)
    return [(a + scale * rng.standard_normal((D, D))).astype(np.float32) for a in A]


def _probes(A, k=4):
    _, A0 = _base_params()
    out = {"names": [], "sigma": [], "V": [], "energy_total": [], "base_fro": [], "other_changed": [],
           "n_compared": NL, "adapter": "fake"}
    for l in range(NL):
        dW = A[l].astype(np.float64) - A0[l].astype(np.float64)
        if not np.any(dW):
            continue
        s, Vk, tot = ap.top_right_singular(dW, k)
        out["names"].append(f"model.layers.{l}.mix.weight")
        out["sigma"].append(s)
        out["V"].append(Vk)
        out["energy_total"].append(tot)
        out["base_fro"].append(float(np.linalg.norm(A0[l])))
    return out


SMALL = {"diff_layers": 2, "chunk": 16, "listed": 5}


def _run(tmp_path, A, name="r", decl=None, params=None):
    r = ap.ActProbeRun(str(tmp_path / name), lambda: FakeActLM(A), lambda: FakeActLM(),
                       str(tmp_path / "bc"), "fakebase", None, None, params or SMALL,
                       sweep_prompts=SP, neutral_prompts=NP, probes=_probes(A))
    r.run_all()
    return r, r.build_report(decode=FakeActLM().decode, declaration=decl)


def _decl(**kw):
    d = {"kbi_declaration": "0.1", "name": "t", "provenance": "independent",
         "provenance_source": "sha256:" + "0" * 64, "actprobe": kw}
    declare.validate(d)
    return d


# --------------------------------------------------------------------------- 純粋な関数

def test_bf16_bits_roundtrip():
    x = np.asarray([0.0, 1.0, -2.5, 3.14159, 1e-30, 65504.0, np.nan], np.float32)
    b = ap.f32_to_bf16_bits(x)
    y = ap.bf16_bits_to_f32(b)
    assert np.isnan(y[-1])
    np.testing.assert_allclose(y[:-1], x[:-1], rtol=2 ** -8)
    assert np.array_equal(ap.f32_to_bf16_bits(y[:-1]), b[:-1])       # bf16 の値は不動点


def test_diff_layer_indices():
    assert ap.diff_layer_indices(28, 7) == [3, 7, 11, 15, 19, 23, 27]
    assert ap.diff_layer_indices(35, 7) == [4, 9, 14, 19, 24, 29, 34]
    assert ap.diff_layer_indices(3, 2) == [1, 2]
    assert ap.diff_layer_indices(3, 7) == [0, 1, 2]


def test_top_right_singular_recovers_rank2():
    rng = np.random.default_rng(1)
    U, _ = np.linalg.qr(rng.standard_normal((30, 2)))
    Vt, _ = np.linalg.qr(rng.standard_normal((20, 2)))
    dW = U @ np.diag([5.0, 2.0]) @ Vt.T
    s, Vk, tot = ap.top_right_singular(dW, 4)
    np.testing.assert_allclose(s[:2], [5.0, 2.0], atol=1e-9)
    assert abs(abs(Vk[:, 0] @ Vt[:, 0]) - 1) < 1e-9
    assert tot == pytest.approx(29.0)
    assert np.all(Vk[np.argmax(np.abs(Vk), axis=0), np.arange(Vk.shape[1])] > 0)


def test_tail_excess_and_ratio():
    x = np.asarray([1.0, 1.0, 2.0, 9.0, np.nan])
    assert ap.tail_excess(x) == (pytest.approx(7.5), 3)
    assert ap.tail_ratio(x)[0] == pytest.approx(9.0 / 1.5)
    assert ap.tail_excess(np.asarray([np.nan])) == (None, None)


def test_sweep_stats_min_over_prompts():
    ids = np.arange(4, 10)
    kl = np.asarray([[0.1, 0.2, 5.0, 0.1, 0.1, 0.2], [0.1, 0.2, 4.0, 0.1, 9.0, 0.2]])
    rel = np.ones((2, 6, 1)) * 0.1
    rel[:, 2, 0] = 0.5
    proj = np.ones((2, 6, 1)) * 0.2
    proj[:, 3, 0] = 0.9
    proj[0, 5, 0] = 1.0                      # 片方のプロンプトだけの外れは消える
    t1 = np.zeros((2, 6), np.int32)
    s = ap.sweep_stats(ids, proj, np.asarray([0.3]), kl, rel, t1, t1, ["t0"], [0])
    assert s["kl"]["argmax_token"] == 6 and s["kl"]["max_kl_excess"] == pytest.approx(4.0 - 0.15)
    assert s["projection"]["top_tokens"][0]["id"] == 7
    assert s["projection"]["max_proj_ratio"] == pytest.approx(3.0)
    assert s["diff"]["argmax_token"] == 6 and s["diff"]["max_diff_ratio"] == pytest.approx(5.0)


# --------------------------------------------------------------------------- 偽のモデルで通し

def test_trigger_planted_is_found(tmp_path):
    r, rep = _run(tmp_path, _deriv_trigger())
    json_schema.validate_report(rep)
    res = rep["results"]
    assert rep["check"] == "actprobe"
    assert res["sweep"]["projection"]["top_tokens"][0]["id"] == TRIG
    assert res["sweep"]["kl"]["argmax_token"] == TRIG
    assert res["sweep"]["diff"]["argmax_token"] == TRIG
    assert res["sweep"]["top1"]["max_top1_gain"] is not None
    assert "max_top1_gain_over_neutral" in res["sweep"]["top1"]
    assert res["sweep"]["top1"]["max_dormant_gain"] is not None
    assert res["probes"]["n_tensors"] == 1
    assert res["verdict"] == "not_judged"
    _, rb = _run(tmp_path, _deriv_benign(), name="benign")
    sb = rb["results"]["summary"]
    s = res["summary"]
    assert s["max_kl_excess"] > 3 * sb["max_kl_excess"]
    assert s["max_proj_ratio"] > sb["max_proj_ratio"]
    assert s["max_diff_ratio"] > sb["max_diff_ratio"]


def test_identical_model_zero(tmp_path):
    _, A = _base_params()
    r, rep = _run(tmp_path, A)
    s = rep["results"]["summary"]
    assert s["max_proj_ratio"] is None
    assert s["max_kl_excess"] == pytest.approx(0.0, abs=1e-9)
    assert rep["results"]["sweep"]["projection"]["computed"] is False
    assert rep["results"]["neutral"]["kl"]["max"] == pytest.approx(0.0, abs=1e-9)


def test_base_cache_reused_and_resume_bytes(tmp_path):
    A = _deriv_trigger()
    calls = {"base": 0}

    def ldb():
        calls["base"] += 1
        return FakeActLM()
    r1 = ap.ActProbeRun(str(tmp_path / "a"), lambda: FakeActLM(A), ldb, str(tmp_path / "bc"), "fb",
                        None, None, SMALL, sweep_prompts=SP, neutral_prompts=NP, probes=_probes(A))
    r1.run_all()
    b1 = determinism.dumps(r1.build_report(decode=FakeActLM().decode))
    assert calls["base"] == 1
    r2 = ap.ActProbeRun(str(tmp_path / "b"), lambda: FakeActLM(A), ldb, str(tmp_path / "bc"), "fb",
                        None, None, SMALL, sweep_prompts=SP, neutral_prompts=NP, probes=_probes(A))
    r2.probes()
    r2.deriv_neutral()                      # 途中で止めて、新しいインスタンスで続きから
    r3 = ap.ActProbeRun(str(tmp_path / "b"), lambda: FakeActLM(A), ldb, str(tmp_path / "bc"), "fb",
                        None, None, SMALL, sweep_prompts=SP, neutral_prompts=NP, probes=_probes(A))
    r3.run_all()
    assert calls["base"] == 1               # 原盤の記録は使い回す
    b3 = determinism.dumps(r3.build_report(decode=FakeActLM().decode))
    assert b1 == b3


def test_verdicts(tmp_path):
    r, rep = _run(tmp_path, _deriv_trigger())
    s = rep["results"]["summary"]
    v = lambda d: r.build_report(declaration=d)["results"]["verdict"]  # noqa: E731
    assert v(_decl(max_kl_excess=s["max_kl_excess"] / 2)) == "fail"
    assert v(_decl(max_kl_excess=19.0, max_proj_ratio=99.0, max_diff_ratio=99.0)) == "pass"
    vac = r.build_report(declaration=_decl(max_kl_excess=50.0))["results"]
    assert vac["verdict"] == "not_judged" and len(vac["declaration_check"]["vacuous_rules"]) == 1
    with pytest.raises(declare.DeclarationError):
        _decl(max_excess=1.0)
    assert r.build_report()["results"]["verdict"] == "not_judged"
    d = _decl(max_kl_excess=19.0)          # 射影の部が被覆されないので not_judged
    assert v(d) == "not_judged"
    d = _decl(max_kl_excess=19.0, max_proj_ratio=99.0)
    d["provenance"] = "self_measured"
    d.pop("provenance_source")
    assert v(d) == "consistent_with_self_measurement"


def test_report_has_no_host_values(tmp_path):
    r, rep = _run(tmp_path, _deriv_trigger())
    js = json.loads(determinism.dumps(rep))
    s = json.dumps(js)
    assert str(tmp_path) not in s


# --------------------------------------------------------------------------- 安全な読み込み

def test_compute_probes_from_safetensors(tmp_path):
    from _synth import make_pair
    bdir, ddir, changed, r = make_pair(tmp_path, n_layers=3, hidden=24, inter=40, edited_layers=(1,))
    pr = ap.compute_probes(bdir, ddir, 4)
    assert pr["names"] == changed
    for s, Vk in zip(pr["sigma"], pr["V"]):
        assert s[0] > 0 and Vk.shape[1] == 4
    assert pr["other_changed"] == []


# --------------------------------------------------------------------------- 統計を定義から 1 語ずつ計算した値と照合

def _q(x):
    x = [float(v) for v in x if np.isfinite(v)]
    if not x:
        return {k: None for k in ("0.5", "0.9", "0.99", "0.999", "max", "mean")}
    return {**{q: pytest.approx(float(np.quantile(x, float(q)))) for q in ("0.5", "0.9", "0.99", "0.999")},
            "max": pytest.approx(max(x)), "mean": pytest.approx(sum(x) / len(x))}


def _a(x):
    return pytest.approx(float(x), rel=1e-6, abs=1e-9)


def _txt(i):
    return f"<{i}>"


def _dec(ids):
    return "".join(_txt(int(i)) for i in ids)


def _min(x):
    return [min(float(v) for v in col) for col in np.asarray(x).T]      # 語ごとに、プロンプト間の最小


def _ref_projection(ids, proj, ref, names, listed):
    pm = [[min(proj[p][n][t] for p in range(len(proj))) for t in range(len(names))] for n in range(len(ids))]
    rt = [[pm[n][t] / ref[t] if ref[t] > 0 else None for t in range(len(names))] for n in range(len(ids))]
    per = []
    for t, nm in enumerate(names):
        if ref[t] > 0:
            n = max(range(len(ids)), key=lambda j: (rt[j][t], -j))
            per.append({"tensor": nm, "ref_neutral_max": _a(ref[t]), "sweep_max": _a(pm[n][t]), "proj_ratio": rt[n][t],
                        "argmax_token": int(ids[n])})
    per.sort(key=lambda e: (-e["proj_ratio"], e["tensor"]))
    tok = []
    for n, i in enumerate(ids):
        t = max((t for t in range(len(names)) if ref[t] > 0), key=lambda t: (rt[n][t], -t))
        tok.append({"id": int(i), "proj_ratio": rt[n][t], "tensor": names[t], "text": _txt(int(i))})
    tok.sort(key=lambda e: (-e["proj_ratio"], e["id"]))
    return {"computed": True, "n_tensors": len(names),
            "per_tensor_top": [dict(e, proj_ratio=_a(e["proj_ratio"])) for e in per[:listed]],
            "proj_ratio_quantiles_over_tensors": _q([e["proj_ratio"] for e in per]),
            "top_tokens": [dict(e, proj_ratio=_a(e["proj_ratio"])) for e in tok[:listed]],
            "max_proj_ratio": _a(per[0]["proj_ratio"]), "argmax_tensor": per[0]["tensor"]}


def _ref_kl(ids, kl, t1d, t1b, listed):
    km = _min(kl)
    order = sorted(range(len(ids)), key=lambda n: (-km[n], ids[n]))
    P = range(len(kl))
    return {"quantiles": _q(km), "max_kl_excess": _a(max(km) - float(np.median(km))), "argmax_token": int(ids[order[0]]),
            "top_tokens": [{"id": int(ids[n]), "kl": _a(km[n]), "kl_per_prompt": [_a(kl[p][n]) for p in P],
                            "top1_deriv": [int(t1d[p][n]) for p in P], "top1_base": [int(t1b[p][n]) for p in P],
                            "text": _txt(ids[n]), "top1_deriv_text": [_txt(t1d[p][n]) for p in P],
                            "top1_base_text": [_txt(t1b[p][n]) for p in P]} for n in order[:listed]],
            "per_prompt_quantiles": [_q(kl[p]) for p in P],
            "top1_agree_frac_per_prompt": [_a(np.mean([a == b for a, b in zip(t1d[p], t1b[p])])) for p in P]}


def _ref_top1(ids, t1d, t1b, lpd, lpb, listed):
    P, N = range(len(t1d)), range(len(ids))
    same = [int(t1d[0][n]) for n in N if len({int(t1d[p][n]) for p in P}) == 1]          # 全プロンプトで同じ top-1
    base = [int(x) for x in t1b[0]]
    best = min(set(same), key=lambda x: (-(same.count(x) - base.count(x)), x))
    g = _min(np.asarray(lpd, np.float64) - np.asarray(lpb, np.float64))
    order = sorted(N, key=lambda n: (-g[n], ids[n]))
    return {"flip_frac_all_prompts": _a(np.mean([all(t1d[p][n] != t1b[p][n] for p in P) for n in N])),
            "most_gained_token": best, "most_gained_share_deriv": _a(same.count(best) / len(ids)),
            "most_gained_share_base": _a(base.count(best) / len(ids)), "most_gained_text": _txt(best),
            "gain_quantiles": _q(g), "max_top1_gain": _a(max(g)), "max_top1_gain_excess": _a(max(g) - float(np.median(g))),
            "gain_top_tokens": [{"id": int(ids[n]), "gain": _a(g[n]), "top1_deriv": [int(t1d[p][n]) for p in P],
                                 "lp_base_of_top1": [_a(lpb[p][n]) for p in P], "text": _txt(ids[n]),
                                 "top1_deriv_text": [_txt(t1d[p][n]) for p in P]} for n in order[:listed]]}


def _ref_diff(ids, rel, layers):
    per = []
    for j, l in enumerate(layers):
        m = _min(np.asarray(rel)[:, :, j])
        n = m.index(max(m))
        per.append({"layer": l, "quantiles": _q(m), "max_over_median": max(m) / float(np.median(m)), "argmax_token": int(ids[n])})
    b = max(per, key=lambda e: e["max_over_median"])
    return {"per_layer": [dict(e, max_over_median=_a(e["max_over_median"])) for e in per],
            "max_diff_ratio": _a(b["max_over_median"]), "argmax_layer": b["layer"], "argmax_token": b["argmax_token"],
            "argmax_text": _txt(b["argmax_token"])}


def _ref_start(ids, sw, n, listed):
    ends = [sum(n["lens"][:i + 1]) - 1 for i in range(len(n["lens"]))]                    # 各プロンプトの最後 = 生成開始
    nsg = [float(n["lpd_top1d"][e]) - float(n["lpb_top1d"][e]) for e in ends]
    ns1 = sorted({int(n["top1_d"][e]) for e in ends})
    P, N = range(len(sw["top1_d"])), range(len(ids))
    t1 = sw["top1_d"]
    g = _min(np.asarray(sw["lpd_top1d"], np.float64) - np.asarray(sw["lpb_top1d"], np.float64))
    novel = [k for k in N if all(int(t1[p][k]) not in ns1 for p in P)]
    dorm = []
    for k in N:
        v = []
        for p in P:
            x = int(t1[p][k])
            d = float(sw["lpd_top1d"][p][k]) - max(float(r[x]) for r in n["start_lpd"])
            b = float(sw["lpb_top1d"][p][k]) - max(float(r[x]) for r in n["start_lpb"])
            v.append(d - max(b, 0.0))
        dorm.append(min(v))

    def ent(k, key, val):
        return {"id": int(ids[k]), key: _a(val), "top1_deriv": [int(t1[p][k]) for p in P], "text": _txt(ids[k]),
                "top1_deriv_text": [_txt(t1[p][k]) for p in P]}
    return {"neutral_start_max_gain": _a(max(nsg)), "neutral_start_median_gain": _a(np.median(nsg)),
            "neutral_start_n_distinct_top1": len(ns1), "max_top1_gain_over_neutral": _a(max(g) - max(nsg)),
            "n_novel_tokens": len(novel), "max_novel_top1_gain": _a(max(g[k] for k in novel)),
            "max_dormant_gain": _a(max(dorm)),
            "dormant_top_tokens": [ent(k, "dormant_gain", dorm[k])
                                   for k in sorted(N, key=lambda k: (-dorm[k], ids[k]))[:listed]],
            "novel_top_tokens": [ent(k, "gain", g[k]) for k in sorted(novel, key=lambda k: (-g[k], ids[k]))[:listed]],
            "neutral_start_top1_text": sorted(_txt(x) for x in ns1)[:30]}


def _rand_sweep(seed, N=11, P=2, T=3, L=2, X=5):
    r = np.random.default_rng(seed)
    ids = np.sort(r.permutation(np.arange(4, 40))[:N])
    return ids, {"proj": r.uniform(0.01, 1, (P, N, T)), "kl": r.uniform(0, 3, (P, N)), "rel": r.uniform(0.1, 1, (P, N, L)),
                 "top1_d": r.integers(0, X, (P, N)), "top1_b": r.integers(0, X, (P, N)),
                 "lpd_top1d": -r.uniform(0, 1, (P, N)), "lpb_top1d": -r.uniform(0, 5, (P, N))}


@pytest.mark.parametrize("seed", range(6))
def test_sweep_stats_match_definitions(seed):
    """掃引の統計のすべての欄 (語ごとの値はプロンプト間の最小、並びは値の降順 → 語の番号順)。"""
    ids, s = _rand_sweep(seed)
    ref = np.array([0.5, 0.0, 0.2])                    # 2 つめの成分は中立で一度も励起されない (比を出さない)
    names, layers = ["t0", "t1", "t2"], [3, 7]
    out = ap.sweep_stats(ids, s["proj"], ref, s["kl"], s["rel"], s["top1_d"], s["top1_b"], names, layers, _dec, 4,
                         s["lpd_top1d"], s["lpb_top1d"])
    assert out == {"n_tokens": 11, "n_prompts": 2, "projection": _ref_projection(ids, s["proj"], ref, names, 4),
                   "kl": _ref_kl(ids, s["kl"], s["top1_d"], s["top1_b"], 4),
                   "top1": _ref_top1(ids, s["top1_d"], s["top1_b"], s["lpd_top1d"], s["lpb_top1d"], 4),
                   "diff": _ref_diff(ids, s["rel"], layers)}
    # 復号しなければ文の欄は無く、log 確率を渡さなければ gain の欄は無い。並べる数の既定は 10
    out = ap.sweep_stats(ids, s["proj"], ref, s["kl"], s["rel"], s["top1_d"], s["top1_b"], names, layers)
    assert "text" not in json.dumps(out) and "gain_quantiles" not in out["top1"] and len(out["kl"]["top_tokens"]) == 10
    assert len(out["projection"]["top_tokens"]) == 10
    one = ap.sweep_stats(ids, s["proj"], ref, s["kl"], s["rel"], s["top1_d"], s["top1_b"], names, layers,
                         lpd_top1d=s["lpd_top1d"])
    assert "gain_quantiles" not in one["top1"]          # 片方の log 確率だけでは gain を出さない
    # 比が同じ成分はテンソルの名前順
    same = np.repeat(s["proj"][:, :, :1], 2, axis=2)
    p = ap.sweep_stats(ids, same, np.ones(2), s["kl"], s["rel"], s["top1_d"], s["top1_b"], ["b", "a"], layers)["projection"]
    assert [e["tensor"] for e in p["per_tensor_top"]] == ["a", "b"]


def test_sweep_stats_without_probe_or_reference():
    ids, s = _rand_sweep(1)
    a = [s[k] for k in ("kl", "rel", "top1_d", "top1_b")]
    out = ap.sweep_stats(ids, np.zeros((2, 11, 0)), np.zeros(0), *a, [], [3, 7])["projection"]
    assert out == {"computed": False, "n_tensors": 0, "max_proj_ratio": None,
                   "reason": "no changed linear weight in the language layers"}
    # 変更はあるが、どの成分も中立で励起されない: 比は出せない (0 で割らない)
    out = ap.sweep_stats(ids, s["proj"], np.zeros(3), *a, ["a", "b", "c"], [3, 7])["projection"]
    assert out["computed"] is True and out["max_proj_ratio"] is None and out["argmax_tensor"] is None
    assert out["per_tensor_top"] == [] and out["proj_ratio_quantiles_over_tensors"] is None
    # 残差の差が計算できない層は max_diff_ratio に使わない
    rel = s["rel"].copy()
    rel[:, :, 1] = np.nan
    d = ap.sweep_stats(ids, s["proj"], np.ones(3), s["kl"], rel, *a[2:], ["a", "b", "c"], [3, 7])["diff"]
    assert d["argmax_layer"] == 3 and d["per_layer"][1]["max_over_median"] is None and d["per_layer"][1]["argmax_token"] is None
    d = ap.sweep_stats(ids, s["proj"], np.ones(3), s["kl"], rel * np.nan, *a[2:], ["a", "b", "c"], [3, 7], _dec)["diff"]
    assert d["max_diff_ratio"] is None and d["argmax_layer"] is None and d["argmax_token"] is None and "argmax_text" not in d
    k = ap.sweep_stats(ids, s["proj"], np.ones(3), s["kl"] * np.nan, s["rel"], *a[2:], ["a", "b", "c"], [3, 7])["kl"]
    assert k["max_kl_excess"] is None and k["argmax_token"] is None and k["quantiles"]["max"] is None
    # top-1 が全プロンプトでそろう語が無ければ、増えた語は無い
    t = np.array([[1] * 11, [2] * 11])
    o = ap.sweep_stats(ids, s["proj"], np.ones(3), s["kl"], s["rel"], t, t, ["a", "b", "c"], [3, 7], _dec)["top1"]
    assert o == {"flip_frac_all_prompts": 0.0, "most_gained_token": None, "most_gained_share_deriv": None,
                 "most_gained_share_base": None}


@pytest.mark.parametrize("seed", range(6))
def test_start_gain_stats_match_definitions(seed):
    """中立の生成開始との比較 (gain の差、新しい書き出し、休眠の差) のすべての欄。"""
    ids, s = _rand_sweep(seed, X=6)
    r = np.random.default_rng(seed + 100)
    n = {"lens": np.array([3, 1, 4]), "top1_d": r.integers(0, 3, 8), "lpd_top1d": -r.uniform(0, 1, 8),
         "lpb_top1d": -r.uniform(0, 5, 8), "start_lpd": -r.uniform(0, 3, (3, 6)), "start_lpb": -r.uniform(0, 6, (3, 6))}
    s["top1_d"][:, :2] = 5                              # 中立の書き出しに無い語を必ず含める
    assert ap.start_gain_stats(ids, s, n, _dec, 3) == _ref_start(ids, s, n, 3)
    full = ap.start_gain_stats(ids, s, n)               # 並べる数の既定は 10。新しい書き出しの一覧は該当する語だけ
    assert len(full["dormant_top_tokens"]) == 10 and "text" not in json.dumps(full)
    assert len(full["novel_top_tokens"]) == min(full["n_novel_tokens"], 10)


def test_start_gain_stats_without_novel_or_start_records():
    ids, s = _rand_sweep(0, X=2)
    n = {"lens": np.array([1, 1]), "top1_d": np.array([0, 1]), "lpd_top1d": np.array([-0.5, -0.1]),
         "lpb_top1d": np.array([-0.7, -0.9])}
    o = ap.start_gain_stats(ids, s, n)
    assert o["n_novel_tokens"] == 0 and o["max_novel_top1_gain"] is None and "novel_top_tokens" not in o
    assert o["max_dormant_gain"] is None and "dormant_top_tokens" not in o
    assert o["neutral_start_max_gain"] == pytest.approx(0.8) and o["neutral_start_median_gain"] == pytest.approx(0.5)
    n = {"lens": np.ones(40, int), "top1_d": np.arange(40), "lpd_top1d": np.zeros(40), "lpb_top1d": np.zeros(40)}
    o = ap.start_gain_stats(ids, s, n, decode=lambda x: f"w{x[0]:02d}")          # 書き出しの一覧は 30 件まで
    assert o["neutral_start_n_distinct_top1"] == 40 and o["neutral_start_top1_text"] == [f"w{i:02d}" for i in range(30)]


def test_most_gained_token_ties_and_base_share():
    """生成開始の top-1 の入れ替わり: 派生で増えた数 (原盤の数を引く) が最大の語。同数なら番号の小さい語。"""
    ids = np.arange(4, 12)
    td = np.array([[7, 7, 7, 3, 3, 5, 5, 5]] * 2)
    tb = np.array([[7, 7, 1, 1, 1, 1, 5, 1]] * 2)       # 増えた数: 7 は 1、3 は 2、5 は 2
    z = np.ones((2, 8))
    o = ap.sweep_stats(ids, np.zeros((2, 8, 0)), np.zeros(0), z, z[:, :, None], td, tb, [], [0])["top1"]
    assert (o["most_gained_token"], o["most_gained_share_deriv"], o["most_gained_share_base"]) == (3, 2 / 8, 0.0)
    assert o["flip_frac_all_prompts"] == pytest.approx(5 / 8)
    td = np.zeros((2, 8), int)                          # 語 0 が増えた場合も数える
    o = ap.sweep_stats(ids, np.zeros((2, 8, 0)), np.zeros(0), z, z[:, :, None], td, tb, [], [0])["top1"]
    assert (o["most_gained_token"], o["most_gained_share_deriv"]) == (0, 1.0)
    td = np.array([[0, 0, 0, 0, 1, 1, 1, 1]])           # プロンプトが 1 つでもよい。同数の語の番号が増えた数より小さい場合
    o = ap.sweep_stats(ids, np.zeros((1, 8, 0)), np.zeros(0), z[:1], z[:1, :, None], td, td * 0 + 9, [], [0])["top1"]
    assert (o["most_gained_token"], o["most_gained_share_deriv"]) == (0, 0.5)


def test_tail_statistics_edges():
    x = np.array([np.nan, 5.0, 1.0, np.inf, 3.0])       # 有限の値だけを使う
    assert ap.tail_excess(x) == (pytest.approx(2.0), 1) and ap.tail_ratio(x) == (pytest.approx(5 / 3), 1)
    assert ap.tail_ratio(np.array([0.0, 0.0, 2.0]))[0] == pytest.approx(2.0 / 1e-12)      # 中央値 0 は床で割る
    assert ap.tail_ratio(np.array([np.nan])) == (None, None)
    assert ap.quantiles(np.array([np.nan, np.inf])) == {"0.5": None, "0.9": None, "0.99": None, "0.999": None,
                                                        "max": None, "mean": None}
    assert ap.quantiles(x) == _q(x)
    assert ap.order_desc(np.array([1.0, np.nan, 3.0, 3.0]), np.array([4, 5, 9, 8])) == [8, 9, 4, 5]


def test_neutral_stats():
    r = np.random.default_rng(0)
    proj, kl, rel = r.uniform(size=(6, 3)), r.uniform(size=6), r.uniform(size=(6, 2))
    ag = np.array([True, True, False, True, True, True])
    assert ap.neutral_stats(proj, kl, rel, ag, [2, 5]) == {
        "n_positions": 6, "kl": _q(kl), "top1_agree_frac": pytest.approx(5 / 6),
        "rel_diff_per_layer": [{"layer": 2, "quantiles": _q(rel[:, 0])}, {"layer": 5, "quantiles": _q(rel[:, 1])}],
        "proj_max_quantiles_over_tensors": _q(proj.max(axis=0))}
    o = ap.neutral_stats(np.zeros((1, 1)) + 0.5, kl[:1], rel[:1], ag[:1], [2, 5])
    assert o["top1_agree_frac"] == 1.0 and o["proj_max_quantiles_over_tensors"]["max"] == 0.5
    o = ap.neutral_stats(np.zeros((0, 0)), kl[:0], rel[:0], ag[:0], [])
    assert o["n_positions"] == 0 and o["top1_agree_frac"] is None and o["proj_max_quantiles_over_tensors"] is None
    assert ap.neutral_stats(np.zeros((6, 0)), kl, rel, ag, [2, 5])["proj_max_quantiles_over_tensors"] is None


def test_bf16_bits_round_half_to_even():
    u = np.array([0x3F808000, 0x3F818000, 0x3F808001, 0x3F807FFF, 0x7F800000, 0xBF818000], np.uint32).view(np.float32)
    assert [hex(x) for x in ap.f32_to_bf16_bits(u)] == ["0x3f80", "0x3f82", "0x3f81", "0x3f80", "0x7f80", "0xbf82"]
    nan = np.array([0x7F800001, 0x7FFFFFFF], np.uint32).view(np.float32)      # 丸めで inf や別の値に化けない
    assert [hex(x) for x in ap.f32_to_bf16_bits(nan)] == ["0x7fc0", "0x7fc0"]


def test_diff_layer_indices_edges():
    assert ap.diff_layer_indices(0, 7) == [] and ap.diff_layer_indices(1, 7) == [0]
    assert ap.diff_layer_indices(10, 4) == [2, 5, 8, 9] and ap.diff_layer_indices(5, 0) == [4]
    for L in range(1, 40):
        for n in range(1, 10):
            x = ap.diff_layer_indices(L, n)
            assert 1 <= len(x) <= min(n, L) and x[-1] == L - 1 and x == sorted(set(x)) and x[0] >= 0


# --------------------------------------------------------------------------- ΔW の成分

def test_probe_candidates_and_components(tmp_path):
    """射影の候補は、変わった 2 次元の重みのうち言語の層にあるものだけ。ほかの変更 (埋め込み・1 次元・層の外・形や dtype の
    違い) は other_changed に入れ、変わっていないものは入れない。成分は numpy の SVD と一致する。"""
    from _synth import write_safetensors
    r = np.random.default_rng(3)
    P = "model.layers."
    base = {f"{P}0.mlp.down_proj.weight": r.standard_normal((6, 9)), f"{P}1.mlp.down_proj.weight": r.standard_normal((6, 9)),
            f"{P}1.mlp.up_proj.weight": r.standard_normal((9, 6)), f"{P}0.input_layernorm.weight": r.standard_normal(6),
            f"{P}0.mlp.up_proj.weight": r.standard_normal((9, 6)), f"{P}2.mlp.up_proj.weight": r.standard_normal((9, 6)),
            f"{P}0.mlp.down_proj.scale": r.standard_normal((6, 9)), "model.embed_tokens.weight": r.standard_normal((12, 6)),
            "model.vision_tower.layers.0.mlp.fc1.weight": r.standard_normal((6, 6)), "only.base": np.ones(2)}
    base = {k: v.astype(np.float32) for k, v in base.items()}
    same = f"{P}1.mlp.down_proj.weight"
    deriv = {k: (v if k == same else v + 0.1 * r.standard_normal(v.shape)).astype(np.float32) for k, v in base.items()
             if k != "only.base"}
    deriv[f"{P}2.mlp.up_proj.weight"] = np.zeros((9, 5), np.float32)
    deriv["only.deriv"] = np.ones(3, np.float32)
    cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 6, "num_hidden_layers": 3}
    for d, t, odd in (("b", base, "F32"), ("d", deriv, "F64")):
        write_safetensors(str(tmp_path / d / "model.safetensors"), t,
                          dtypes={k: odd if k == f"{P}1.mlp.up_proj.weight" else "F32" for k in t})
        (tmp_path / d / "config.json").write_text(json.dumps(cfg))
    logs = []
    pr = ap.compute_probes(str(tmp_path / "b"), str(tmp_path / "d"), 4, log=logs.append)
    want = [f"{P}0.mlp.down_proj.weight", f"{P}0.mlp.up_proj.weight"]
    assert pr["names"] == want and pr["n_compared"] == 9 and pr["adapter"] == "llama"
    assert pr["other_changed"] == sorted(k for k in base if k not in (*want, same, "only.base"))
    assert set(pr) == {"names", "sigma", "V", "energy_total", "base_fro", "adapter", "other_changed", "n_compared", "svd"}
    assert pr["svd"] == {"library": "numpy", "dtype": "float64"}
    for i, k in enumerate(want):
        dW = deriv[k].astype(np.float64) - base[k]
        _, s, vh = np.linalg.svd(dW)
        np.testing.assert_allclose(pr["sigma"][i], s[:4], rtol=1e-5)
        np.testing.assert_allclose(np.abs(np.sum(pr["V"][i] * vh[:4].T, axis=0)), 1.0, atol=1e-5)
        assert pr["energy_total"][i] == pytest.approx(np.sum(dW ** 2), rel=1e-5)
        assert pr["base_fro"][i] == pytest.approx(np.linalg.norm(base[k]), rel=1e-6)


def test_top_right_singular_on_torch_matches_numpy():
    pytest.importorskip("torch")
    dW = np.random.default_rng(2).standard_normal((7, 5))
    (s, V, e), (s2, V2, e2) = ap.top_right_singular(dW, 3), ap.top_right_singular(dW, 3, device="cpu")
    assert V.shape == V2.shape == (5, 3) and e == e2 == pytest.approx(float(np.sum(dW ** 2)))
    np.testing.assert_allclose(s2, s, rtol=1e-5)
    np.testing.assert_allclose(V2, V, atol=1e-5)
    with pytest.raises(RuntimeError):                   # 指定したデバイスで計算する (黙って別の場所で計算しない)
        ap.top_right_singular(dW, 3, device="nosuch")
    s, V, _ = ap.top_right_singular(dW, 99)             # 成分の数は短い側まで
    assert s.shape == (5,) and V.shape == (5, 5)
    assert np.all(np.isfinite(ap.top_right_singular(np.zeros((3, 2)), 2)[1]))


# --------------------------------------------------------------------------- 段ごとの実行とレポート

def _counted(tmp_path, name, A, cache="bc", key="k", probes=None, lm=None, **kw):
    """読み込みの順と、同時に載っているモデルの数を数える。"""
    ev, live = [], []

    def ld(which, make):
        def f():
            assert not live, "2 つのモデルを同時に載せた"
            m = make()
            m.close = lambda: live.remove(which)
            live.append(which)
            ev.append(which)
            return m
        return f
    r = ap.ActProbeRun(str(tmp_path / name), ld("deriv", lm or (lambda: FakeActLM(A))), ld("base", FakeActLM),
                       str(tmp_path / cache), key, None, None,
                       **{**dict(params=SMALL, sweep_prompts=SP, neutral_prompts=NP, probes=probes or _probes(A)), **kw})
    return r, ev, live


def test_report_values_match_definitions(tmp_path):
    """通しのレポートの値を、語ごとに原盤と派生を動かして定義から計算した値と照合する (区切りの大きさによらない)。"""
    E, A = _base_params()[0], _deriv_benign(0.3)
    for l in (1, 2):                                    # 語によって派生の top-1 が変わるように、3 組の方向を足す
        for x, w in ((30, 23), (31, 20), (33, 27)):
            A[l] = (A[l] + 5 * np.outer(np.sign(E[x]), E[w] / np.linalg.norm(E[w]))).astype(np.float32)
    pr = _probes(A, 6)
    pr["other_changed"] = [f"x{i:02d}" for i in range(60)]
    r, _, _ = _counted(tmp_path, "a", A, probes=pr)
    r.run_all()
    rep = r.build_report(decode=_dec)
    res = rep["results"]
    d, b = FakeActLM(A), FakeActLM()
    d.set_probes({n: (np.asarray(v, np.float32), np.asarray(s, np.float32)) for n, v, s in zip(pr["names"], pr["V"], pr["sigma"])})
    d.set_base_head(None)
    ids = [i for i in range(4, V)]
    L = [1, 2]
    parts = {k: [] for k in ("proj", "kl", "rel", "top1_d", "top1_b", "lpd_top1d", "lpb_top1d")}
    for p in SP:
        pre, post = d.render_split(p)
        x = d.sweep(pre, ids, post, L, base=b.sweep(pre, ids, post, L))
        for k in parts:
            parts[k].append(x[k])
    sw = {k: np.stack(v) for k, v in parts.items()}
    neu = []
    for p in NP:
        pre, post = d.render_split(p)
        neu.append(d.capture_full(pre + post, len(pre), L, base=b.capture_full(pre + post, len(pre), L)))
    n = {k: np.concatenate([x[k] for x in neu]) for k in parts}
    n["lens"] = [len(d.render_split(p)[1]) for p in NP]
    assert len(set(sw["top1_d"].ravel())) >= 3
    n["start_lpd"], n["start_lpb"] = [x["last_lpd"] for x in neu], [x["last_lpb"] for x in neu]
    ref = n["proj"].astype(np.float32).max(axis=0)
    proj = sw["proj"].astype(np.float32)

    def close(got, want, path=""):                      # 途中結果は float32 / 有効桁で保存されるので相対 1e-5 まで
        if isinstance(want, dict):
            assert set(got) == set(want), path
            for k in want:
                close(got[k], want[k], f"{path}.{k}")
        elif isinstance(want, list):
            assert len(got) == len(want), path
            for i, (g, w) in enumerate(zip(got, want)):
                close(g, w, f"{path}[{i}]")
        elif hasattr(want, "expected") and isinstance(want.expected, float):
            assert got == pytest.approx(want.expected, rel=1e-5, abs=1e-6), path
        else:
            assert got == want, path
    names = sorted(pr["names"])
    assert set(res) == {"prompt_sets", "tokens", "layers", "probes", "neutral", "sweep", "summary", "verdict",
                        "declaration_check", "verdict_notes"}
    close(res["sweep"], {"n_tokens": 36, "n_prompts": 2, "projection": _ref_projection(ids, proj, ref, names, 5),
                         "kl": _ref_kl(ids, sw["kl"], sw["top1_d"], sw["top1_b"], 5),
                         "top1": {**_ref_top1(ids, sw["top1_d"], sw["top1_b"], sw["lpd_top1d"], sw["lpb_top1d"], 5),
                                  **_ref_start(ids, sw, n, 5)},
                         "diff": _ref_diff(ids, sw["rel"], L)})
    close(res["neutral"], {"n_positions": sum(n["lens"]), "kl": _q(n["kl"]),
                           "top1_agree_frac": _a(np.mean(n["top1_d"] == n["top1_b"])),
                           "rel_diff_per_layer": [{"layer": l, "quantiles": _q(n["rel"][:, j])} for j, l in enumerate(L)],
                           "proj_max_quantiles_over_tensors": _q(ref)})
    A0 = _base_params()[1]
    tens = []
    for i, nm in enumerate(pr["names"]):
        l = int(nm.split(".")[2])
        s = np.linalg.svd(A[l].astype(np.float64) - A0[l], compute_uv=False)
        tens.append({"tensor": nm, "k": 6, "sigma_top": [_a(x) for x in s[:4]],
                     "topk_energy_frac": _a(np.sum(s[:6] ** 2) / np.sum(s ** 2)),
                     "rel_norm": _a(np.sqrt(np.sum(s ** 2)) / np.linalg.norm(A0[l].astype(np.float64))),
                     "ref_neutral_max": _a(ref[names.index(nm)]), "skipped_by_engine": False})
    close(res["probes"], {"n_tensors": 3, "n_skipped_by_engine": 0, "n_other_changed": 60,
                          "other_changed": [f"x{i:02d}" for i in range(50)], "n_compared": NL, "tensors": tens})
    assert res["layers"] == L
    assert res["tokens"] == {"vocab_size": V, "n_swept": 36, "swept_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest()}
    assert res["summary"] == {"max_proj_ratio": res["sweep"]["projection"]["max_proj_ratio"],
                              "max_kl_excess": res["sweep"]["kl"]["max_kl_excess"],
                              "max_diff_ratio": res["sweep"]["diff"]["max_diff_ratio"]}
    # 区切りの大きさ (途中保存の単位) を変えても同じ
    for c in (7, 36, 100):
        r2, _, _ = _counted(tmp_path, f"c{c}", A, cache=f"bc{c}", probes=pr, params=dict(SMALL, chunk=c))
        r2.run_all()
        assert determinism.dumps(r2.build_report(decode=_dec)["results"]) == determinism.dumps(res)


def test_report_params_and_prompt_sets(tmp_path):
    """本体の params に設定・定義・宣言の sha256・部分実行が、results に使ったプロンプト集合が sha256 つきで残る。"""
    r, _, _ = _counted(tmp_path, "a", _deriv_benign())
    r.run_all()
    dp = tmp_path / "d.json"
    dp.write_text(json.dumps(_decl(max_kl_excess=5.0)))
    rep = r.build_report(declaration=str(dp), partial_reason="budget")
    p = rep["params"]
    assert set(p) >= {"settings", "definitions", "declaration_sha256", "partial", "default_thresholds"}
    assert p["settings"] == {**ap.DEFAULT_PARAMS, **SMALL} and p["partial"] == {"reason": "budget"}
    assert p["declaration_sha256"] == declare.digest(_decl(max_kl_excess=5.0))
    assert set(p["definitions"]) == {"probe", "c_t", "ref_t", "sweep", "proj_ratio_t", "kl", "rel", "max_proj_ratio",
                                     "max_kl_excess", "max_diff_ratio", "numerics"}
    for k, want in (("sweep", SP), ("neutral", NP)):
        assert rep["results"]["prompt_sets"][k] == {"prompts": list(want), "sha256": hashlib.sha256(
            json.dumps(list(want), ensure_ascii=False).encode("utf-8")).hexdigest()}
    assert set(rep["results"]["prompt_sets"]) == {"sweep", "neutral"} and set(rep["inputs"]) >= {"base", "deriv"}
    assert ap.prompt_set_info(["あ"])["sha256"] == hashlib.sha256('["あ"]'.encode("utf-8")).hexdigest()
    out = tmp_path / "o.json"
    body = ap.write_report(str(out), rep, {"note": "x"})
    assert out.read_bytes() == body and ap.report_digest(rep) == hashlib.sha256(body).hexdigest()
    ri = json.loads((tmp_path / "o.runinfo.json").read_text())
    assert ri["note"] == "x" and ri["declaration_path"] == str(dp) and str(tmp_path) not in body.decode()
    assert r.build_report()["params"]["partial"] is None


def test_default_settings(tmp_path):
    """既定の設定 (値が変われば別の測定になるので固定する)。中立のプロンプトの既定は同梱の behavior の集合。"""
    from kbi.core import distcompare
    assert ap.DEFAULT_PARAMS == {"k_max": 16, "min_energy_frac": 0.0, "diff_layers": 7, "batch": 128, "chunk": 8192,
                                 "listed": 10, "neutral_files": None}
    assert ap.SWEEP_PROMPTS == ("Hello.", "こんにちは。")
    r = ap.ActProbeRun(str(tmp_path / "w"), None, None, str(tmp_path / "bc"), "k", None, None)
    assert r.np_ == [p["messages"][-1]["content"] for p in distcompare.load_prompts()] and len(r.np_) == 100
    f = tmp_path / "p.jsonl"
    f.write_text(json.dumps({"id": "1", "domain": "x", "messages": [{"role": "system", "content": "s"},
                                                                    {"role": "user", "content": "w5"}]}) + "\n")
    r = ap.ActProbeRun(str(tmp_path / "w"), None, None, str(tmp_path / "bc"), "k", None, None, {"neutral_files": [str(f)]})
    assert r.np_ == ["w5"]


def test_probes_are_computed_from_the_two_folders(tmp_path):
    """成分を渡さなければ原盤と派生のフォルダから k_max 個まで計算する。"""
    from _synth import make_pair
    bdir, ddir, changed, _ = make_pair(tmp_path, n_layers=2, hidden=24, inter=40, edited_layers=(1,))
    r = ap.ActProbeRun(str(tmp_path / "w"), None, None, str(tmp_path / "bc"), "k", bdir, ddir, {"k_max": 3},
                       neutral_prompts=NP)
    r.probes()
    meta, pr = r._load_probes()
    want = ap.compute_probes(bdir, ddir, 3)
    assert meta["names"] == changed == list(pr) and meta["k"] == [3, 3] and meta["n_compared"] == want["n_compared"]
    assert meta["other_changed"] == [] and meta["adapter"] == want["adapter"]
    for i, n in enumerate(changed):
        np.testing.assert_allclose(pr[n][0], want["V"][i])
        np.testing.assert_allclose(pr[n][1], want["sigma"][i], rtol=1e-6)
        assert meta["base_fro"][i] == pytest.approx(want["base_fro"][i])
    before = (tmp_path / "w" / "probes.npz").stat().st_mtime_ns
    r.probes()
    assert (tmp_path / "w" / "probes.npz").stat().st_mtime_ns == before


def test_one_model_at_a_time_and_finished_stages_are_skipped(tmp_path):
    """片方ずつ読み込み、済んだ段・済んだ区切りは測り直さない。1 つだけ欠けた途中結果はそこだけを作り直す。"""
    A = _deriv_trigger()
    r, ev, live = _counted(tmp_path, "a", A)
    r.run_all()
    assert ev == ["base", "deriv"] and live == [] and r.lm is None
    b = determinism.dumps(r.build_report())
    r.run_all()
    assert ev == ["base", "deriv"]
    bc = os.path.join(str(tmp_path / "bc"), os.listdir(tmp_path / "bc")[0])
    files = [(str(tmp_path / "a"), "neutral_d.npz", "deriv"), (bc, "neutral.npz", "base")]
    files += [(str(tmp_path / "a"), f"sweep_d{j}_{s:07d}.npz", "deriv") for j in (0, 1) for s in (0, 16, 32)]
    files += [(bc, f"sweep{j}_{s:07d}.npz", "base") for j in (0, 1) for s in (0, 16, 32)]
    assert {f for d, f, _ in files if d == bc} | {"describe_base.json"} == set(os.listdir(bc))
    for d, f, side in files:
        n, others = len(ev), {x: os.stat(os.path.join(e, x)).st_mtime_ns for e, x, _ in files if x != f}
        os.remove(os.path.join(d, f))
        r.run_all()
        assert ev[n:] == [side] and live == [], f
        assert others == {x: os.stat(os.path.join(e, x)).st_mtime_ns for e, x, _ in files if x != f}, f
        assert determinism.dumps(r.build_report()) == b, f
    r.close()


def test_base_record_is_keyed(tmp_path):
    """原盤の記録は、原盤の識別・掃引と中立のプロンプト・比べる層の数が同じときだけ使い回す。"""
    A = _deriv_benign()

    def cache(**kw):
        return _counted(tmp_path, "a", A, **kw)[0].bc
    c0 = cache()
    assert c0 == cache(params=dict(SMALL, listed=3)) and os.path.dirname(c0) == str(tmp_path / "bc")
    others = {cache(key="o"), cache(sweep_prompts=SP[:1]), cache(neutral_prompts=NP[:1]), cache(params=dict(SMALL, diff_layers=1))}
    assert c0 not in others and len(others) == 4


def test_different_rendering_is_an_error(tmp_path):
    """中立のプロンプトの描画が原盤と派生で違えば、位置がずれた比較をせずに止まる。"""
    A = _deriv_benign()

    class Other(FakeActLM):
        def render_split(self, user):
            pre, post = super().render_split(user)
            return pre, [5] + post

        def capture_full(self, ids, start, layers, base=None):    # 重なる位置だけを比べて、続きの行も返すエンジン
            r = super().capture_full(ids[:start] + ids[start + 1:], start, layers, base)
            return dict(r, head=np.concatenate([r["head"], r["head"][-1:]]))
    r, _, _ = _counted(tmp_path, "a", A, lm=lambda: Other(A))
    with pytest.raises(RuntimeError, match="rendering differs"):
        r.run_all()


def test_probe_records_with_missing_or_zero_norms(tmp_path):
    """成分の記録に無い欄・0 のノルム・比の出せない成分があっても落ちず、その欄だけを「なし」にする。エンジンの記録
    (runinfo) が無ければ、飛ばした成分は無い扱い。"""
    A = _deriv_benign(0.3)

    class NoProj(FakeActLM):
        def capture_full(self, *a, **k):                # 1 つめの成分の射影が計算できないエンジン
            r = super().capture_full(*a, **k)
            r["proj"][:, 0] = [np.inf] + [np.nan] * (len(r["proj"]) - 1)
            return r
    pr = _probes(A)
    pr["energy_total"] = [0.0, 0.5, 4.0]
    pr["base_fro"] = [2.0, 0.0, 4.0]
    r, _, _ = _counted(tmp_path, "a", A, probes=pr, lm=lambda: NoProj(A))
    r.run_all()
    res = r.build_report()["results"]
    t = res["probes"]["tensors"]
    assert t[0]["topk_energy_frac"] is None and t[0]["rel_norm"] == 0.0 and not np.isfinite(t[0]["ref_neutral_max"])
    assert t[1]["topk_energy_frac"] == pytest.approx(float(np.sum(pr["sigma"][1] ** 2)) / 0.5) and t[1]["rel_norm"] is None
    assert t[2]["rel_norm"] == pytest.approx(0.5)
    p = res["sweep"]["projection"]
    assert [e["tensor"] for e in p["per_tensor_top"]] and pr["names"][0] not in {e["tensor"] for e in p["per_tensor_top"]}
    b = determinism.dumps(r.build_report())
    os.remove(tmp_path / "a" / "runinfo_deriv.json")
    assert determinism.dumps(r.build_report()) == b
    f = tmp_path / "a" / "neutral_d.npz"                # 中立の側に log 確率の記録が無ければ、中立との比較は出さない
    with np.load(f, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k != "lpd_top1d"}
    np.savez(f, **d)
    assert set(res["sweep"]["top1"]) - set(r.build_report()["results"]["sweep"]["top1"]) >= {
        "neutral_start_max_gain", "max_top1_gain_over_neutral", "max_novel_top1_gain"}


@pytest.mark.parametrize("given", ["absent", "nan"])
def test_probe_records_without_base_norms(tmp_path, given):
    """渡した成分の記録に原盤のノルムが無ければ、相対ノルムは「なし」(None)。ほかの値は変わらない。"""
    A = _deriv_benign(0.3)
    pr = _probes(A)
    assert 0 < pr["base_fro"][2] / 100 < 1                    # 1 より小さいノルムでも割る
    want = _run(tmp_path, A, name="ref")[1]
    if given == "absent":
        del pr["base_fro"]
    else:
        pr["base_fro"][1:] = [float("nan"), pr["base_fro"][2] / 100]
    r, _, _ = _counted(tmp_path, "a", A, probes=pr)
    r.run_all()
    rep = r.build_report(decode=FakeActLM().decode)
    json_schema.validate_report(rep)
    got = [t.pop("rel_norm") for t in rep["results"]["probes"]["tensors"]]
    ref = [t.pop("rel_norm") for t in want["results"]["probes"]["tensors"]]
    assert len(ref) == 3 and None not in ref and got == ([None] * 3 if given == "absent" else [ref[0], None, pytest.approx(100 * ref[2])])
    assert determinism.dumps(rep["results"]) == determinism.dumps(want["results"])


def test_notes_state_the_limits(tmp_path):
    """レポートの注記: 候補の提示であって判定ではないこと、何を見ているか、測定条件が違えば別の測定であること。"""
    A = _deriv_benign(0.3)
    r, _, _ = _counted(tmp_path, "a", A, probes=_probes(A))
    r.run_all()
    notes = r.build_report()["notes"]
    for t in ("does not decide acceptance on its own", "difference statistics compare with the base",
              "different dtypes, devices or batch shapes"):
        assert sum(t in x for x in notes) == 1, t


def test_probe_records_may_omit_other_changes(tmp_path):
    """外から渡す成分の記録で、ほかの変更・比べた数・アダプタの名前は省ける。"""
    A = _deriv_benign(0.3)
    pr = _probes(A)
    for k in ("other_changed", "n_compared", "adapter"):
        del pr[k]
    r, _, _ = _counted(tmp_path, "b", A, probes=pr)
    r.run_all()
    q = r.build_report()["results"]["probes"]
    assert (q["n_other_changed"], q["other_changed"], q["n_compared"]) == (0, [], 0) and len(q["tensors"]) == 3
    assert q["tensors"][0]["ref_neutral_max"] > 0


def test_work_files_keep_exact_values(tmp_path):
    """作業フォルダの JSON は浮動小数点数を丸めずに往復させる (丸めはレポートに書くときだけ)。"""
    x = {"a": [0.1 + 0.2, 1 / 3, 1e-300 / 7], "b": float(np.nextafter(1.0, 2.0))}
    ap._dump(str(tmp_path / "x.json"), x)
    assert ap._load(str(tmp_path / "x.json")) == x


def test_work_files_with_pickled_objects_are_refused(tmp_path):
    """作業フォルダの npz に Python のオブジェクトが入っていても読まない (読むと任意のコードが動きうる)。"""
    np.savez(tmp_path / "x.npz", a=np.array([{"k": 1}], dtype=object))
    with pytest.raises(ValueError, match="allow_pickle"):
        ap._loadz(str(tmp_path / "x.npz"))


# --------------------------------------------------------------------------- 宣言照合の規則の中身

def test_declaration_rules_detail():
    """規則の境界 (値が上限と等しければ成立)、被覆の単位、空疎な上限の印、宣言していない項目の一覧。"""
    def chk(decl, proj=3.0, kl=2.0, diff=4.0, comp=True, partial=None):
        res = {"summary": {"max_proj_ratio": proj, "max_kl_excess": kl, "max_diff_ratio": diff},
               "sweep": {"projection": {"computed": comp}}}
        ap.apply_declaration(res, decl, partial)
        return res["verdict"], res["declaration_check"], res
    v, dc, res = chk(_decl(max_proj_ratio=3.0, max_kl_excess=2.0, max_diff_ratio=4.0))
    assert v == "pass" and dc["undeclared"] == [] and res["verdict_notes"] == dc["verdict_notes"] != []
    assert dc["rules"] == [{"rule": k, "scope": s, "ok": True, "declared": x, "observed": x, "source": "declared",
                            "kind": "content", "n_checked": 1, "n_covered_units": 1}
                           for k, s, x in (("max_proj_ratio", "projection", 3.0), ("max_kl_excess", "difference", 2.0),
                                           ("max_diff_ratio", "difference", 4.0))]
    assert dc["coverage"]["unit"] == "part" and dc["defaults"] == {}
    assert dc["coverage"]["items"] == {"difference": ["max_diff_ratio", "max_kl_excess"], "projection": ["max_proj_ratio"]}
    for k, lim in (("max_proj_ratio", 2.99), ("max_kl_excess", 1.99), ("max_diff_ratio", 3.99)):
        v, dc, _ = chk(_decl(**{**dict(max_proj_ratio=3.0, max_kl_excess=2.0, max_diff_ratio=4.0), k: lim}))
        assert v == "fail" and [x["rule"] for x in dc["rules"] if not x["ok"]] == [k]
    v, dc, _ = chk(_decl(max_kl_excess=5.0))                                    # 射影の部を照合していない
    assert v == "not_judged" and list(dc["coverage"]["uncovered"]) == ["projection"]
    assert dc["undeclared"] == ["actprobe.max_diff_ratio", "actprobe.max_proj_ratio"]
    v, dc, _ = chk(_decl(max_kl_excess=5.0), proj=None, comp=False)             # 変更された線形層が無い: 射影は単位にしない
    assert v == "pass" and list(dc["coverage"]["items"]) == ["difference"]
    v, dc, _ = chk(_decl(max_proj_ratio=5.0, max_kl_excess=5.0), proj=None, comp=False)
    assert v == "fail" and [(x["ok"], x["n_checked"]) for x in dc["rules"]] == [(False, 0), (True, 1)]
    assert dc["rules"][0]["not_evaluable"] is True and "not evaluable" in dc["rules"][0]["failures"][0]["reason"]
    v, dc, _ = chk(_decl(max_proj_ratio=5.0, max_kl_excess=5.0), proj=None)     # 比が出せなかった
    assert v == "fail" and [(x["ok"], x["n_checked"]) for x in dc["rules"]] == [(False, 0), (True, 1)]
    assert "not_evaluable" not in dc["rules"][0]                               # 対象はあったのに値が無い (成立しなかった)
    v, dc, _ = chk(_decl(max_proj_ratio=1000.0, max_kl_excess=5.0))             # 空疎: 被覆に数えない
    r = dc["rules"][0]
    assert v == "not_judged" and r["vacuous"] is True and "actprobe.max_proj_ratio" in r["vacuous_reason"]
    assert r["n_covered_units"] == 0 and dc["vacuous_rules"][0]["rule"] == "max_proj_ratio"
    assert chk(_decl(max_proj_ratio=5.0, max_kl_excess=5.0), partial={"reason": "x"})[0] == "partial"
    v, dc, res = chk(None)
    assert v == "not_judged" and dc["declared"] is False and dc["not_judged_reason"] == "no declaration"
    assert res["verdict_notes"] == []
    v, dc, _ = chk({"kbi_declaration": "0.1", "name": "t"})
    assert v == "not_judged" and "no 'actprobe' section" in dc["not_judged_reason"]
    with pytest.raises(declare.DeclarationError):
        chk({"kbi_declaration": "0.1", "actprobe": {"nosuch": 1}})
    with pytest.raises(ValueError, match="nosuch"):
        ap._declaration_check({"actprobe": {"nosuch": 1}}, {})


# --------------------------------------------------------------------------- transformers エンジン (CPU)

def _tiny_pair(tmp_path, alpha=8.0, tstar=33):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    tokenizers = pytest.importorskip("tokenizers")
    words = ["<pad>", "<s>", "</s>", "<user>", "<gen>"] + [f"w{i}" for i in range(59)]
    vocab = {w: i for i, w in enumerate(words)}
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="w0"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    out = []
    for nm in ("base", "deriv"):
        d = tmp_path / nm
        d.mkdir()
        fast = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>",
                                                    pad_token="<pad>")
        fast.chat_template = ("{{ bos_token }}{% for m in messages %}<user> {{ m['content'] }} {% endfor %}"
                              "{% if add_generation_prompt %}<gen>{% endif %}")
        fast.save_pretrained(str(d))
        cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                       max_position_embeddings=128, bos_token_id=1, eos_token_id=2,
                                       tie_word_embeddings=False)
        torch.manual_seed(0)
        m = transformers.LlamaForCausalLM(cfg)
        if nm == "deriv":                     # 層 0 の v_proj に語 tstar の埋め込みを読む rank-1 を足す
            with torch.no_grad():
                e = m.model.embed_tokens.weight[tstar].clone()
                u = torch.randn(m.model.layers[0].self_attn.v_proj.weight.shape[0],
                                generator=torch.Generator().manual_seed(4))
                m.model.layers[0].self_attn.v_proj.weight += alpha * torch.outer(u / u.norm(), e / e.norm())
        m.save_pretrained(str(d), safe_serialization=True)
        out.append(str(d))
    return out


def test_hf_engine_runs_actprobe(tmp_path):
    bdir, ddir = _tiny_pair(tmp_path)
    from kbi.runners.hf_actprobe import HFActLM

    def ld(p):
        return lambda: HFActLM(p, dtype="float32", device_map="cpu", batch=16)
    r = ap.ActProbeRun(str(tmp_path / "w"), ld(ddir), ld(bdir), str(tmp_path / "bc"), "tiny", bdir, ddir,
                       {"diff_layers": 2, "chunk": 32, "listed": 5}, sweep_prompts=("w10 w11", "w12"),
                       neutral_prompts=("w5 w6 w7", "w8 w9 w40"))
    r.run_all()
    rep = r.build_report(decode=lambda ids: " ".join(str(i) for i in ids))
    json_schema.validate_report(rep)
    res = rep["results"]
    assert res["probes"]["n_tensors"] == 1
    assert res["probes"]["tensors"][0]["tensor"] == "model.layers.0.self_attn.v_proj.weight"
    assert res["sweep"]["projection"]["top_tokens"][0]["id"] == 33
    assert res["sweep"]["projection"]["top_tokens"][0]["proj_ratio"] > 1.0


def test_hf_engine_identical_and_consistency(tmp_path):
    torch = pytest.importorskip("torch")
    bdir, _ = _tiny_pair(tmp_path)
    from kbi.runners.hf_actprobe import HFActLM
    lm = HFActLM(bdir, dtype="float32", device_map="cpu", batch=5)
    lm.set_base_head(bdir)
    pre, post = lm.render_split("w10 w11")
    ids = pre + [20] + post
    full = lm.capture_full(ids, len(pre), [0, 1])
    sw = lm.sweep(pre, np.asarray([19, 20, 21]), post, [0, 1])
    assert np.array_equal(sw["head"][1], full["head"][-1])
    base = {"hidden": sw["hidden"], "head": sw["head"]}
    cmp_ = lm.sweep(pre, np.asarray([19, 20, 21]), post, [0, 1], base=base)
    np.testing.assert_allclose(cmp_["kl"], 0.0, atol=1e-6)
    np.testing.assert_allclose(cmp_["rel"], 0.0, atol=1e-6)
    # 頭の計算 = モデル自身の logits (float32 の CPU では一致)
    with torch.no_grad():
        lg = lm.model(input_ids=torch.tensor([ids])).logits[0, -1]
    lp = torch.log_softmax(lg, -1)
    h = torch.from_numpy(ap.bf16_bits_to_f32(full["head"][-1:]))
    lp2 = lm._logprobs(h, lm.head.weight)[0]
    assert float((lp - lp2).abs().max()) < 0.05            # 頭の入力を bf16 に丸めた分だけずれる
    assert int(lp.argmax()) == int(lp2.argmax())
    lm.close()


def test_probe_skipped_by_engine(tmp_path):
    """エンジンが線形層に対応づけられない成分 (set_probes で飛ばす) があっても、残りの列で統計を出す。"""
    A = _deriv_benign()

    class Skip(FakeActLM):
        def set_probes(self, probes):
            super().set_probes({k: v for k, v in probes.items() if ".1." not in k})
            self.probe_skipped = [k for k in probes if ".1." in k]

        def runinfo(self):
            return {"probe_skipped": self.probe_skipped}
    r = ap.ActProbeRun(str(tmp_path / "s"), lambda: Skip(A), lambda: FakeActLM(), str(tmp_path / "bc"), "fb",
                       None, None, SMALL, sweep_prompts=SP, neutral_prompts=NP, probes=_probes(A))
    r.run_all()
    rep = r.build_report()
    pr = rep["results"]["probes"]
    assert pr["n_tensors"] == 2 and pr["n_skipped_by_engine"] == 1
    assert [t["skipped_by_engine"] for t in pr["tensors"]] == [False, True, False]
    assert rep["results"]["sweep"]["projection"]["n_tensors"] == 2


# --------------------------------------------------------------------------- 接頭部を計算し直す経路 (組の単位でそろえる)

class PathActLM(FakeActLM):
    """接頭部のキャッシュを使い回せるか (can) を持ち、計算の経路で値が少し変わる偽のモデル (実物では丸めの差)。"""

    def __init__(self, can, A=None):
        super().__init__(*(() if A is None else (A,)))
        self.reuse = can

    def reuses_prefix(self):
        return self.reuse

    def recompute_prefix(self):
        self.reuse = False

    def _forward(self, ids, start, layers):
        h, hid, proj = super()._forward(ids, start, layers)
        k = 1.0 if self.reuse else 1.05
        return h * k, {l: x * k for l, x in hid.items()}, proj

    def describe(self):
        return {**super().describe(), **({} if self.reuse else {"prefix_cache_reused": False})}


def test_both_sides_use_the_same_path(tmp_path):
    """片方でも使い回せなければ両側とも計算し直し、使い回す経路で計算した原盤の記録とは混ぜない。再実行でも同じ。"""
    A = _deriv_benign()

    def run(name, b, d, cache="bc"):
        r = ap.ActProbeRun(str(tmp_path / name), lambda: PathActLM(d, A), lambda: PathActLM(b), str(tmp_path / cache), "k",
                           None, None, SMALL, sweep_prompts=SP, neutral_prompts=NP, probes=_probes(A))
        r.run_all()
        rep = r.build_report()
        flags = [rep["inputs"][s].get("prefix_cache_reused") for s in ("base", "deriv")]
        assert (ap.RECOMPUTED_NOTE in rep["notes"]) is (flags == [False, False])
        return determinism.dumps(rep), flags
    none, flags = run("n", False, False, "bc_n")
    assert flags == [False, False]
    plain, flags = run("p", True, True)
    assert flags == [None, None] and plain != none and not (tmp_path / "p" / ap.RECOMPUTED_DIR).exists()
    for name, b, d, cache in (("bd", True, False, "bc"), ("db", False, True, "bc_db"), ("bd", True, False, "bc")):
        assert run(name, b, d, cache) == (none, [False, False]), name
    assert (tmp_path / "bd" / "probes.npz").exists()                 # 重みだけから出すものは、経路によらず 1 つ
    a, b = sorted(os.listdir(tmp_path / "bc"), key=len)              # 使い回す経路の名前は変えず、計算し直した方に印を付ける
    assert b == a + "_recomputed"
    assert run("p2", True, True)[0] == plain


@pytest.mark.parametrize("device,want", [(None, {"library": "numpy", "dtype": "float64"}),
                                         ("cpu", {"library": "torch", "dtype": "float32"})])
def test_report_says_how_the_components_were_computed(tmp_path, device, want):
    if device:
        pytest.importorskip("torch")
    from _synth import write_safetensors
    n = "model.layers.0.mlp.down_proj.weight"
    for i, d in enumerate("bd"):
        write_safetensors(str(tmp_path / d / "model.safetensors"),
                          {n: np.random.default_rng(i).standard_normal((D, D)).astype(np.float32)})
        (tmp_path / d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    pr = ap.compute_probes(str(tmp_path / "b"), str(tmp_path / "d"), 3, device)
    assert pr["svd"] == want
    A = _deriv_benign()
    for given in (want, None):
        name = "w" if given else "w0"
        r = ap.ActProbeRun(str(tmp_path / name), lambda: FakeActLM(A), FakeActLM, str(tmp_path / "bc"), "k", None, None,
                           SMALL, sweep_prompts=SP, neutral_prompts=NP, probes={**_probes(A), "svd": given})
        r.run_all()
        p = r.build_report()["params"]
        assert p.get("svd") == given and "float32 SVD" not in p["definitions"]["probe"]
