"""shape: LoRA アダプタだけのフォルダから、アダプタが足す差を調べる経路の単体テスト (合成の小さな重みだけ)。

正しさは、同じアダプタを float64 でマージして F32 で保存したフォルダとの、普通の shape の結果との一致で確かめる。
"""
import importlib.util
import json
import math
import os
import re

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from kbi import cli, reporting
from kbi.checks import shape as S
from kbi.checks import shape_adapter as sad
from kbi.core import determinism, finding_guide as fgd

H, INTER, VOCAB = 24, 40, 50
O, DOWN, UP = "self_attn.o_proj", "mlp.down_proj", "mlp.up_proj"
SHAPES = {O: (H, H), DOWN: (H, INTER), UP: (INTER, H)}
PRE = "base_model.model."


def _base(prefix="model."):
    rng = np.random.default_rng(1)
    w = {f"{prefix}embed_tokens.weight": rng.standard_normal((VOCAB, H)), f"{prefix}norm.weight": np.ones(H),
         "lm_head.weight": rng.standard_normal((VOCAB, H))}
    for L in range(2):
        for m, s in SHAPES.items():
            w[f"{prefix}layers.{L}.{m}.weight"] = rng.standard_normal(s) * 0.1
    return {k: bf16_round(v.astype(np.float32)) for k, v in w.items()}


CONFIG = {"peft_type": "LORA", "r": 3, "lora_alpha": 6, "target_modules": ["o_proj", "down_proj", "up_proj"],
          "megatron_config": None, "loftq_config": {}, "bias": "none"}


def _factors(modules=(O, DOWN, UP), r=3, seed=2, layers=(0, 1), scale=0.05):
    rng = np.random.default_rng(seed)
    out = {}
    for L in layers:
        for m in modules:
            o, i = SHAPES[m]
            k = r(L, m) if callable(r) else r
            out[f"model.layers.{L}.{m}"] = (rng.standard_normal((k, i)).astype(np.float32) * scale,
                                            rng.standard_normal((o, k)).astype(np.float32) * scale)
    return out


def _names(fac, mid=""):
    out = {}
    for m, (a, b) in fac.items():
        out[f"{PRE}{m}.lora_A{mid}.weight"], out[f"{PRE}{m}.lora_B{mid}.weight"] = a, b
    return out


LLAMA = {"model_type": "llama", "hidden_size": H}
OTHER = {"hidden_size": H}          # 向きの分からない構造


def _folder(d, tensors, config=None, model=None):
    write_safetensors(str(d / "model.safetensors"), tensors, dtypes={n: "F32" for n in tensors})
    (d / "config.json").write_text(json.dumps(LLAMA if model is None else model))
    if config is not None:
        (d / "adapter_config.json").write_text(json.dumps(config))
    return str(d)


def _merged(base, fac, scale, transpose=False):
    out = {k: v.copy() for k, v in base.items()}
    for m, (a, b) in fac.items():
        d = (b.astype(np.float64) @ a.astype(np.float64)) * (scale(m) if callable(scale) else scale)
        out[m + ".weight"] = (base[m + ".weight"].astype(np.float64) + (d.T if transpose else d)).astype(np.float32)
    return out


def _close(a, b, tol):
    assert (a is None) == (b is None), (a, b)
    assert a is None or abs(a - b) <= tol * max(1.0, abs(a), abs(b)), (a, b)


def _same(ra, rm, tol=2e-5):
    """アダプタの shape とマージの普通の shape の行が、丸めを除いて同じ。"""
    a, m = ({r["tensor"]: r for r in x["results"]["rows"]} for x in (ra, rm))
    assert set(a) == set(m) and a
    for n in a:
        sa, sm, da, dm = a[n]["spectral"], m[n]["spectral"], a[n]["direction"], m[n]["direction"]
        for k in ("shape", "rank99", "n_singular", "topk", "u1_anchor_index"):
            assert sa[k] == sm[k], (n, k)
        for k in ("rel_norm", "sigma1", "sigma2_over_sigma1", "top1_energy", "top1_over_topk", "topk_energy", "base_fro_norm"):
            _close(sa[k], sm[k], tol)
        assert len(sa["sigma_topk"]) == len(sm["sigma_topk"])
        for x, y in zip(sa["sigma_topk"], sm["sigma_topk"]):
            _close(x, y, tol)
        assert a[n]["side_used"] == m[n]["side_used"] and a[n]["role"] == m[n]["role"]
        assert da["n_components"] == dm["n_components"]
        # 項目の名前も同じ (計算の方法の項目だけ違う)
        assert set(sa) - {"adapter_rank"} == set(sm) - {"gram_side"}
        # 丸め床を基準にする項目は、マージした重みが無いので出さない
        assert set(da) - set(dm) == {"floor_note"}
        assert set(dm) - set(da) <= {"floor_ratio", "floor_rel_expected_approx", "floor_ratio_ls", "residual_spectral"}
        assert sa["method"] == "adapter_factors_qr_svd_f64" and sa["adapter_rank"] >= 3
        for k in ("side", "fit_model"):
            assert da[k] == dm[k], (n, k)
        for k in ("base_fro_norm", "fit_residual_ls_rel"):
            assert da[k] == pytest.approx(dm[k], rel=1e-4)
        assert da["fit_residual_rel"] == pytest.approx(dm["fit_residual_rel"], rel=1e-2)
        for ca, cm in zip(da["components"], dm["components"]):
            assert set(ca) == set(cm)
            assert [ca[k] for k in ("component", "action", "fit_coef_rule")] == [
                cm[k] for k in ("component", "action", "fit_coef_rule")]
            for k in ("lambda_ls", "fit_coef"):
                assert ca[k] == pytest.approx(cm[k], rel=1e-2)
            for k in ("q", "proj_cos", "sigma"):
                _close(ca[k], cm[k], tol)
            assert ca["lambda"] == pytest.approx(cm["lambda"], rel=1e-2)
        for ca, cm in zip(da["cumulative"], dm["cumulative"]):
            assert set(ca) == set(cm) - {"floor_ratio", "floor_ratio_ls"} and ca["k"] == cm["k"]
            assert ca["fit_residual_ls_rel"] == pytest.approx(cm["fit_residual_ls_rel"], rel=1e-4)
            assert ca["fit_residual_rel"] == pytest.approx(cm["fit_residual_rel"], rel=1e-2)
            _close(ca["svd_residual_rel"], cm["svd_residual_rel"], tol)
        _close(da["row_norm"]["deriv_vs_base_max_abs_change"], dm["row_norm"]["deriv_vs_base_max_abs_change"], tol)
        assert da["floor_rel"] is None and da["residual_spectral_ratio"] is None


@pytest.mark.parametrize("case", ["plain", "rslora", "alpha_pattern", "fan_in_fan_out", "adapter name", "wide rank"])
def test_adapter_and_merged_folder_give_the_same_statistics(tmp_path, case):
    base, cfg, r, tr = _base(), dict(CONFIG), 3, False
    scale, mods, mid = 2.0, (O, DOWN, UP), ""
    if case == "rslora":
        cfg["use_rslora"], scale = True, 6 / math.sqrt(3)
    elif case == "alpha_pattern":
        cfg.update(alpha_pattern={"model.layers.1.mlp.down_proj": 12, "^down_proj": 99, "o_proj": 3},
                   rank_pattern={"up_proj": 5})
        r = lambda L, m: 5 if m == UP else 3                                            # noqa: E731
        scale = lambda m: {O: 1.0, UP: 6 / 5, DOWN: 4.0 if ".1." in m else 2.0}[m.split(".", 3)[3]]    # noqa: E731
    elif case == "fan_in_fan_out":
        cfg["fan_in_fan_out"], tr = True, True
    elif case == "adapter name":
        mid = ".default"
    elif case == "wide rank":                   # r が行列の短い側より大きい
        cfg["r"], r, scale = 30, 30, 6 / 30
    fac = _factors(mods, r)
    if tr:                                      # Conv1D: 重みは [入力, 出力] で、差は転置して足す
        fac = {m: (np.random.default_rng(5).standard_normal((3, base[m + ".weight"].shape[0])).astype(np.float32) * 0.05,
                   np.random.default_rng(6).standard_normal((base[m + ".weight"].shape[1], 3)).astype(np.float32) * 0.05)
               for m in fac}
    model = OTHER if tr else LLAMA
    b = _folder(tmp_path / "b", base, model=model)
    a = _folder(tmp_path / "a", _names(fac, mid), cfg)
    m = _folder(tmp_path / "m", _merged(base, fac, scale, tr), model=model)
    for K in (1, 2):
        va, vm = str(tmp_path / f"a{K}.npz"), str(tmp_path / f"m{K}.npz")
        ra = S.run_shape(b, a, fit_components=K, vectors_out=va)
        rm = S.run_shape(b, m, fit_components=K, vectors_out=vm)
        _same(ra, rm)
        x, y = ra["results"]["diff"], rm["results"]["diff"]
        assert set(x) - {"counts_rule"} == set(y) and x["changed_by_class"] == y["changed_by_class"]
        assert x["counts_rule"] == sad.COUNTS_RULE and set(x["keyset"]) == set(y["keyset"]) and x["tensor_sha256"] == {}
        assert {**x["counts"], "deriv_tensors": 0} == {**y["counts"], "deriv_tensors": 0}
        assert x["counts"]["deriv_tensors"] == 12
        assert ra["results"]["diff"]["changed_tensors"] == rm["results"]["diff"]["changed_tensors"]
        assert ra["results"]["changed"] == rm["results"]["changed"]
        with np.load(va) as x, np.load(vm) as y:
            assert set(x.files) == set(y.files) and x.files
            for k in x.files:
                assert abs(float(x[k] @ y[k])) > 1 - 1e-6 and float(x[k] @ y[k]) > 0, k
    d = ra["results"]["adapter_delta"]
    assert d["counts"]["lora_modules_computed"] == 6 and d["unsupported"] == [] and d["unmatched"]["count"] == 0
    assert "adapter_only" not in ra["results"] and ra["results"]["verdict"] == "not_judged"


def _run(tmp_path, tensors, cfg=CONFIG, base=None, decl=None, **kw):
    b = _folder(tmp_path / "b", base or _base())
    rep = S.run_shape(b, _folder(tmp_path / "a", tensors, cfg), declaration=decl, **kw)
    ad = rep["results"].get("adapter_delta") or rep["results"].get("adapter_not_computed") or {}
    for u in ad.get("unsupported") or []:       # どの理由にも、日本語の画面の文がある
        assert _cjk(sad.reason_ja(u["reason"])) and u["examples"], u["reason"]
    return rep


def test_full_tensors_zero_adapters_and_names_without_counterpart(tmp_path):
    base, fac = _base(), _factors((O,))
    head = base["lm_head.weight"].copy()
    head[3] += 1
    fac["model.layers.1." + O] = (fac["model.layers.1." + O][0], np.zeros((H, 3), np.float32))     # 学習していない層
    t = {**_names(fac), PRE + "lm_head.weight": head, PRE + "model.embed_tokens.weight": base["model.embed_tokens.weight"],
         PRE + "model.norm.modules_to_save.default.weight": base["model.norm.weight"] * 2,
         PRE + "score.weight": np.ones((2, H), np.float32),
         PRE + "model.layers.9.mlp.up_proj.lora_A.weight": np.ones((3, H), np.float32)}
    r = _run(tmp_path, t)["results"]
    c = r["adapter_delta"]["counts"]
    assert (c["lora_modules_computed"], c["lora_modules_zero"], c["full_tensors_compared"], c["full_tensors_identical"],
            c["unsupported"], c["unmatched_adapter_tensors"]) == (2, 1, 3, 1, 1, 2)
    assert r["diff"]["changed_tensors"] == ["lm_head.weight", "model.layers.0.self_attn.o_proj.weight", "model.norm.weight"]
    assert r["diff"]["counts"]["unchanged"] == len(base) - 3 and r["diff"]["counts"]["only_in_deriv"] == 1
    assert r["adapter_delta"]["unmatched"]["examples"] == [PRE + "model.layers.9.mlp.up_proj.lora_A.weight", PRE + "score.weight"]
    assert r["diff"]["keyset"]["only_in_deriv"] == [PRE + "score.weight"]      # 加わるテンソルは、丸ごとの重みだけ
    rows = {x["tensor"]: x for x in r["rows"]}
    assert rows["lm_head.weight"]["adapter"] == {"from": "full tensor", "dtype": "F32"}
    assert rows["lm_head.weight"]["spectral"]["rank99"] == 1 and rows["lm_head.weight"]["direction"]["floor_rel"] is None
    assert rows["model.norm.weight"]["elementwise"]["rel_norm"] == pytest.approx(1.0)
    assert r["claim_limits"]["weights_compared"] is True and r["claim_limits"]["all_tensors_byte_identical"] is False
    assert "merged weights" in r["claim_limits"]["cannot_conclude"][0]


@pytest.mark.parametrize("part,kind", [("lora_magnitude_vector", "DoRA"), ("hada_w1_a", "LoHa"), ("lokr_w1", "LoKr"),
                                       ("ia3_l", "IA3"), ("lora_embedding_A", "LoRA on an embedding layer"),
                                       ("lora_new", "unknown LoRA tensor"), ("oft_r", "OFT"), ("boft_r", "BOFT"),
                                       ("vera_lambda_d", "VeRA"), ("lora_E", "AdaLoRA"), ("lora_ranknum", "AdaLoRA")])
def test_unsupported_parts_are_named_and_never_dropped(tmp_path, part, kind):
    n = f"{PRE}model.layers.0.{UP}"
    t = {**_names(_factors((O,))), f"{n}.{part}": np.ones(INTER, np.float32)}
    r = _run(tmp_path, t)["results"]
    un = r["adapter_delta"]["unsupported"]
    assert [(u["kind"], u["count"], u["examples"]) for u in un] == [(kind, 1, [f"model.layers.0.{UP}"])]
    row = next(x for x in r["rows"] if x["tensor"] == f"model.layers.0.{UP}.weight")
    assert row["status"] == S.STATUS_SKIPPED_ADAPTER and kind in row["reason"] and "spectral" not in row
    assert r["claim_limits"]["values_analyzed"]["not_analyzed_by_reason"] == {S.STATUS_SKIPPED_ADAPTER: 1}
    decl = {"kbi_declaration": "0.1", "changed": {"allow_any_scope": True}, "per_tensor": {"rank99_max": 3}}
    dc = _run(tmp_path, t, decl=decl)["results"]["declaration_check"]
    assert dc["verdict"] == "fail" and "changed.unanalyzed" in [x["rule"] for x in dc["rules"] if not x["ok"]]


@pytest.mark.parametrize("change,why", [
    ({"peft_type": "LOHA"}, "peft_type"), ({"peft_type": None}, "peft_type"), ({"use_dora": True}, "DoRA"),
    ({"init_lora_weights": "pissa_niter_16"}, "changes the base weights"),
    ({"init_lora_weights": "olora"}, "changes the base weights"), ({"init_lora_weights": "corda"}, "changes the base weights"),
    ({"init_lora_weights": "loftq"}, "changes the base weights"), ({"init_lora_weights": "lora_ga"}, "changes the base weights"),
    ({"layer_replication": [[0, 1]]}, "layer_replication"),
    ({"alora_invocation_tokens": [1]}, "alora"), ({"use_newthing": True}, "use_newthing"), ({"new_config": {"a": 1}}, "new_config"),
    ({"lora_alpha": None}, "lora_alpha"), ({"lora_alpha": True}, "lora_alpha"), ({"r": 4}, "gives r = 4"),
    ({"alpha_pattern": {".*o_proj": 3}}, "regular expression"), ({"alpha_pattern": [1]}, "not a JSON object"),
    ({"rank_pattern": 3}, "not a JSON object"), ({"rank_pattern": {".*o_proj": 3}, "r": 8}, "regular expression"),
    ({"alpha_pattern": {"o.proj": 99}}, "any character"), ({"rank_pattern": {"o.proj": 3}}, "any character"),
    ({"lora_alpha": 10 ** 400}, "lora_alpha"), ({"lora_alpha": math.inf}, "lora_alpha")])
def test_settings_that_cannot_be_computed(tmp_path, change, why):
    """設定のために 1 つも計算できなければ、従来どおりアダプタの案内にし、理由を残す。"""
    r = _run(tmp_path, _names(_factors((O,))), {**CONFIG, **change})["results"]
    assert "adapter_delta" not in r and r["adapter_only"] == {"adapter_config_in": ["deriv"]} and r["rows"] == []
    un = r["adapter_not_computed"]["unsupported"]
    assert len(un) == 1 and un[0]["count"] == 2 and why in un[0]["reason"] and r["claim_limits"]["weights_compared"] is False


def test_settings_that_do_not_matter(tmp_path):
    for i, change in enumerate(({"init_lora_weights": "gaussian"}, {"init_lora_weights": True}, {"use_dora": False},
                                {"rank_pattern": {"o_proj": 3}, "r": 8}, {"megatron_config": {"a": 1}}, {"eva_config": {"a": 1}}, {"corda_config": {"a": 1}},
                                {"loftq_config": {"a": 1}}, {"runtime_config": {"a": 1}}, {"lora_ga_config": {"a": 1}},
                                {"lora_alpha": 6.0}, {"alpha_pattern": {"^model.layers.0.self_attn.o_proj$": 6}})):
        t = tmp_path / str(i)
        r = _run(t, _names(_factors((O,))), {**CONFIG, **change})["results"]
        assert r["adapter_delta"]["counts"]["lora_modules_computed"] == 2, change


def test_config_that_cannot_be_read(tmp_path, monkeypatch):
    d = tmp_path / "x"
    d.mkdir()
    assert "could not be read" in sad.read_config(str(d))[1]
    for text, why in (("{", "could not be read"), ("[" * 100000, "could not be read"), ("[1]", "not a JSON object")):
        (d / "adapter_config.json").write_text(text)
        assert why in sad.read_config(str(d))[1]
    (d / "adapter_config.json").write_text('{"r": 1}')
    size = os.path.getsize(d / "adapter_config.json")
    monkeypatch.setattr(sad, "MAX_CONFIG_BYTES", size)              # 上限ちょうどは読む
    assert sad.read_config(str(d)) == ({"r": 1}, None)
    monkeypatch.setattr(sad, "MAX_CONFIG_BYTES", size - 1)
    assert "too large" in sad.read_config(str(d))[1]


@pytest.mark.parametrize("how, why", [("pipe", "not a regular file"), ("folder", "IsADirectoryError"),
                                      ("broken_link", "FileNotFoundError")])
def test_config_that_is_not_a_file(tmp_path, how, why):
    """開けない adapter_config.json でも、アダプタとして読めない理由を言う (普通のフォルダどうしの比較にしない)。"""
    _run(tmp_path, _names(_factors((O,))))
    base, deriv = str(tmp_path / "b"), str(tmp_path / "a")
    p = os.path.join(deriv, "adapter_config.json")
    os.unlink(p)
    {"pipe": os.mkfifo, "folder": os.mkdir, "broken_link": lambda x: os.symlink("none", x)}[how](p)
    res = S.run_shape(base, deriv)["results"]
    assert res["adapter_only"] == {"adapter_config_in": ["deriv"]} and "adapter_delta" not in res
    assert why in res["adapter_not_computed"]["unsupported"][0]["reason"]
    assert S.run_shape(deriv, base)["results"]["adapter_only"] == {"adapter_config_in": ["base"]}
    os.symlink("none", os.path.join(base, "adapter_config.json"))       # 両側にあれば、アダプタの差は計算しない
    res = S.run_shape(base, deriv)["results"]
    assert res["adapter_only"] == {"adapter_config_in": ["base", "deriv"]} and "adapter_not_computed" not in res


def _one(name, a=None, b=None):
    a = np.ones((3, H), np.float32) if a is None else a
    b = np.ones((INTER, 3), np.float32) if b is None else b
    return {f"{PRE}{name}.lora_A.weight": a, f"{PRE}{name}.lora_B.weight": b}


def test_pairs_that_cannot_be_computed(tmp_path):
    up = "model.layers.0." + UP
    nan = np.ones((3, H), np.float32)
    nan[0, 0] = np.nan
    ok = _names(_factors((O,)))
    a_only = {f"{PRE}{up}.lora_A.weight": np.ones((3, H), np.float32)}
    two = {**_one(up), f"{PRE}{up}.lora_A.b.weight": np.ones((3, H), np.float32)}
    deep = {f"{PRE}{up}.lora_A.a.b.weight": np.ones((3, H), np.float32),
            f"{PRE}{up}.lora_B.a.b.weight": np.ones((INTER, 3), np.float32)}
    bias = {**_one(up), f"{PRE}{up}.lora_B.bias": np.ones(INTER, np.float32)}
    bias2 = {**_one(up), f"{PRE}{up}.lora_B.default.bias": np.ones(INTER, np.float32)}
    third = {**_one(up), f"{PRE}{up}.lora_new.weight": np.ones((3, 3), np.float32)}
    cases = [(a_only, "incomplete pair"), (deep, "unknown LoRA tensor"), (third, "unknown LoRA tensor"),
             (_one(up, a=np.ones((0, H), np.float32), b=np.ones((INTER, 0), np.float32)), "shape"),
             (two, "several adapters"), (bias, "LoRA with a bias"), (bias2, "LoRA with a bias"),
             (_one(up, a=np.ones((3, H + 1), np.float32)), "shape"), (_one(up, b=np.ones((INTER, 2), np.float32)), "shape"),
             (_one(up, a=nan), "not finite"), (_one(up, a=np.ones((3, H, 1, 1), np.float32)), "LoRA on a layer that is not linear"),
             ({**_one(up), f"{PRE}{up}.weight": np.ones((INTER, H), np.float32)}, "several adapters"),
             ({PRE + "model.norm.weight": np.ones(H + 1, np.float32)}, "full tensor"),
             (_one("model.norm"), "LoRA on a layer that is not linear")]
    for i, (t, kind) in enumerate(cases):
        r = _run(tmp_path / str(i), {**ok, **t})["results"]
        assert [u["kind"] for u in r["adapter_delta"]["unsupported"]] == [kind], (i, kind)
        assert sum(x["status"] == S.STATUS_SKIPPED_ADAPTER for x in r["rows"]) == 1 and len(r["rows"]) == 3


def test_other_dtypes_are_named(tmp_path):
    """因子か原盤のどれか 1 つでも読めない dtype なら、読めない dtype として名指しする。"""
    up = "model.layers.0." + UP
    for i, bad in enumerate((f"{PRE}{up}.lora_A.weight", f"{PRE}{up}.lora_B.weight", up + ".weight")):
        d = tmp_path / str(i)
        t = {**_names(_factors((O,))), **_one(up)}
        base = _base()
        for x in (t, base):
            if bad in x:
                x[bad] = np.ones(x[bad].shape, np.int8)
        b, a = _folder(d / "b", {k: v for k, v in base.items() if v.dtype != np.int8}), _folder(d / "a", {}, CONFIG)
        write_safetensors(a + "/model.safetensors", t, dtypes={n: "I8" if v.dtype == np.int8 else "F32" for n, v in t.items()})
        write_safetensors(b + "/model.safetensors", base, dtypes={n: "I8" if v.dtype == np.int8 else "F32"
                                                                  for n, v in base.items()})
        un = S.run_shape(b, a)["results"]["adapter_delta"]["unsupported"]
        assert [(u["kind"], u["examples"]) for u in un] == [("dtype", [up])] and "I8" in un[0]["reason"], bad


def test_unsupported_part_without_a_counterpart_is_still_named(tmp_path):
    """原盤に相手の無いモジュールの部品も、相手なしに数えたうえで、種類か理由を名指しする。"""
    t = {**_names(_factors((O,))), PRE + "model.layers.9.mlp.up_proj.hada_w1_a": np.ones((2, H), np.float32),
         PRE + "model.layers.8.mlp.up_proj.lora_A.weight": np.ones((3, H), np.float32)}
    d = _run(tmp_path, t)["results"]["adapter_delta"]
    assert d["unsupported"] == [{"kind": "LoHa", "reason": "LoHa is not supported", "count": 1,
                                 "examples": ["model.layers.9.mlp.up_proj"]},
                                {"kind": "part with no counterpart", "reason": sad._NO_COUNTERPART_REASON, "count": 1,
                                 "examples": ["model.layers.8.mlp.up_proj"]}]
    assert d["unmatched"]["count"] == 2


def test_values_too_large_are_counted_and_do_not_stop_the_run(tmp_path):
    """桁あふれや特異値分解の失敗: そのテンソルだけを理由つきで計算できなかったものに数え、pass にしない。"""
    ok, up = _names(_factors((O,))), "model.layers.0." + UP
    big = np.full((3, H), 3e38, np.float32), np.full((INTER, 3), 3e38, np.float32)
    for i, (cfg, t, bad) in enumerate((
            ({"lora_alpha": 1e308}, ok, 2), ({"alpha_pattern": {"up_proj": 1e308}}, {**ok, **_one(up, *big)}, 1),
            ({"alpha_pattern": {"up_proj": 1e200}}, {**ok, **_one(up)}, 1),
            ({"alpha_pattern": {"up_proj": 1e100}}, {**ok, **_one(up, *big)}, 1))):
        rep = _run(tmp_path / str(i), t, {**CONFIG, **cfg}, decl=DECL)
        r = rep["results"]
        determinism.dumps(rep)
        d = r["adapter_delta"]
        rows = [x for x in r["rows"] if x["status"] == S.STATUS_SKIPPED_ADAPTER]
        assert len(rows) == bad == d["counts"]["unsupported"] == sum(u["count"] for u in d["unsupported"]), i
        assert {u["kind"] for u in d["unsupported"]} == {"not finite"} and "not finite" in rows[0]["reason"]
        assert ("the scaling times lora_B" in rows[-1]["reason"]) is (i == 1)
        assert d["counts"]["lora_modules_computed"] == 2 + (i > 0) - bad and r["verdict"] == "fail"
        assert d["unsupported"][0]["examples"][-1] in ("model.layers.0." + UP, "model.layers.1." + O)
    for side in "ab":                           # 因子の片側だけに有限でない値
        x = np.ones((3, H) if side == "a" else (INTER, 3), np.float32)
        x[0, 0] = np.inf
        r = _run(tmp_path / side, {**ok, **_one(up, **{side: x})})["results"]
        assert "lora_A or lora_B has values" in r["adapter_delta"]["unsupported"][0]["reason"]
    # 原盤の側に有限でない値
    base = _base()
    base[up + ".weight"][0, 0] = np.inf
    r = _run(tmp_path / "w", {**ok, **_one(up)}, base=base, decl=DECL)["results"]
    assert r["verdict"] == "fail" and r["adapter_delta"]["counts"]["unsupported"] == 1


def test_svd_failure_is_not_computable(monkeypatch):
    def boom(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(sad.np.linalg, "svd", boom)
    with pytest.raises(sad.NotComputable, match="LinAlgError"):
        sad.analyze(np.ones((4, 4), np.float32), np.ones((4, 1)), np.ones((1, 4)), "out", 4, 1, "projection")


def test_each_value_that_is_not_finite_is_refused(monkeypatch):
    """統計のどれか 1 つでも有限でなければ、値を出さない。"""
    W = np.arange(1, 13, dtype=np.float32).reshape(4, 3)
    args = (W, np.ones((4, 1)), np.ones((1, 3)), S.direction.SIDE_OUT, 2, 1, "projection")
    real = sad._analyze
    sad.analyze(*args)
    where = [lambda st, dr: (st, "base_fro_norm"), lambda st, dr: (st, "delta_fro_norm"), lambda st, dr: (st["sigma_topk"], 0),
             lambda st, dr: (dr["row_norm"], "deriv_vs_base_max_abs_change")]
    where += [lambda st, dr, k=k: (dr["components"][0], k) for k in ("q", "fit_coef", "proj_cos", "lambda_ls")]
    where += [lambda st, dr, k=k: (dr["cumulative"][0], k) for k in ("fit_residual_rel", "fit_residual_ls_rel", "svd_residual_rel")]
    for w in where:
        def bad(*a, w=w):
            st, dr, uv = real(*a)
            d, k = w(st, dr)
            d[k] = math.nan
            return st, dr, uv
        monkeypatch.setattr(sad, "_analyze", bad)
        with pytest.raises(sad.NotComputable, match="not finite"):
            sad.analyze(*args)


def test_zero_and_orthogonal_directions():
    """原盤が 0、原盤の行が 0、差の方向が原盤と直交、差がとても小さい: 0 で割らず、値の無いものは None。"""
    one = np.array([[1.0], [0.0]]), np.array([[1.0, 0.0]])
    st, dr, _ = sad.analyze(np.zeros((2, 2), np.float32), *one, S.direction.SIDE_OUT, 2, 1, "projection")
    c = dr["components"][0]
    assert c["action"] == "orthogonal" and c["proj_cos"] is None and c["lambda_ls"] is None and st["base_fro_norm"] == 0
    assert set(dr["cumulative"][0].values()) == {1, None} and dr["row_norm"]["deriv_vs_base_max_abs_change"] is None
    st, dr, _ = sad.analyze(np.array([[0, 1], [0, 0]], np.float32), *one, S.direction.SIDE_OUT, 2, 1, "projection")
    c = dr["components"][0]
    assert c["q"] == 0 and c["action"] == "orthogonal" and c["proj_cos"] == 0 and c["fit_coef_rule"] == "lambda_ls"
    assert dr["row_norm"]["deriv_vs_base_max_abs_change"] == pytest.approx(math.sqrt(2) - 1)
    for scale in (1e-3, 1e-200, 1e-320):        # 2 乗が 0 になる小ささでも止まらない
        st, dr, uv = sad.analyze(np.ones((2, 2), np.float32), one[0] * scale, one[1], S.direction.SIDE_OUT, 2, 1, "projection")
        assert dr["n_components"] == 1 and uv[0].shape == (2, 1)
    st, dr, uv = sad.analyze(np.ones((2, 2), np.float32), one[0] * 0, one[1], S.direction.SIDE_OUT, 2, 1, "projection")
    assert dr is None and uv is None and st["delta_fro_norm"] == 0


def test_names_and_the_grouped_record(tmp_path):
    assert sad._split("lm_head.lora_A.weight") == ("lm_head", "lora_A", ["weight"])
    # 種類の呼び名: 略語でないものは、どれも日本語がある
    assert set(sad.KINDS_JA) == {"LoRA on an embedding layer", "adapter settings", "LoRA with a bias", "unknown LoRA tensor",
                                 "several adapters", "incomplete pair", "LoRA on a layer that is not linear",
                                 "LoRA on a parameter", "dtype", "shape", "not finite", "full tensor", "not a regular file",
                                 "trained token rows", "square weight", "part with no counterpart"}
    name = "a.modules_to_save.x.b.modules_to_save.y.weight"       # 読み替えるのは先頭の 1 か所だけ
    assert sad._strip(name) == sad._MODULES_TO_SAVE.sub(".", name, count=1) and sad._strip(name).count("modules_to_save") == 1
    got = sad._grouped([("k1", f"m{i}", "why") for i in range(7)] + [("k2", "x", "why"), ("k1", "y", "other")])
    assert [(g["kind"], g["reason"], g["count"], g["examples"]) for g in got] == [
        ("k1", "other", 1, ["y"]), ("k1", "why", 7, ["m0", "m1", "m2", "m3", "m4"]), ("k2", "why", 1, ["x"])]
    # 丸ごとの重みも、接頭辞を読み替えたときは記録に出る。読み替えないときは出ない
    full = {PRE + "model.norm.weight": np.full(H, 2.0, np.float32)}
    for prefix, n in (("model.language_model.", 1), ("model.", 0)):
        base = {prefix + "norm.weight": np.ones(H, np.float32)}
        d = _run(tmp_path / str(n), full, base=base)["results"]["adapter_delta"]
        assert d["counts"]["full_tensors_compared"] == 1 and d.get("renamed", {"count": 0})["count"] == n
        assert n == 0 or (d["renamed"]["examples"] == [{"adapter": "model.norm.weight", "base": prefix + "norm.weight"}]
                          and d["renamed"]["rule"] == sad.RENAME_RULE)


def test_the_last_cumulative_fit_is_the_result():
    """2 つの方向を取り除く差: 1 成分では残り、2 成分で合う。全体の当てはめの残差は最後の累積の値。"""
    rng = np.random.default_rng(3)
    W = rng.standard_normal((20, 16))
    U = np.linalg.qr(rng.standard_normal((20, 2)))[0]
    st, dr, uv = sad.analyze(W.astype(np.float32), -U, U.T @ W, S.direction.SIDE_OUT, 4, 2, "projection")
    c = dr["cumulative"]
    assert len(c) == 2 and c[0]["fit_residual_rel"] > 100 * c[1]["fit_residual_rel"]
    assert dr["fit_residual_rel"] == c[1]["fit_residual_rel"] and dr["fit_residual_ls_rel"] == c[1]["fit_residual_ls_rel"]
    assert st["adapter_rank"] == 2 and st["rank99"] == 2


def test_one_module_is_enough(tmp_path):
    r = _run(tmp_path, _one("model.layers.0." + UP))["results"]
    assert r["adapter_delta"]["counts"]["lora_modules_computed"] == 1 and "adapter_only" not in r


def test_factors_are_not_read_when_the_tensor_will_be_skipped(tmp_path, monkeypatch):
    """メモリの見張りか上限で飛ばすテンソルは、因子も読まない (計画の段でも)。"""
    t = _names(_factors((O, UP)))
    read, real = [], sad.io.load_tensor
    monkeypatch.setattr(sad.io, "load_tensor", lambda x: read.append(x.name) or real(x))
    _run(tmp_path, t, max_tensor_elements=H * H)
    assert read and not any("up_proj" in n for n in read)
    read.clear()
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: int(22000 / S.MEMORY_GUARD_FRACTION))
    r = _run(tmp_path, t)["results"]
    assert not any("up_proj" in n for n in read) and r["skipped_memory"]["n_tensors"] == 2
    read.clear()
    r = _run(tmp_path, t, {**CONFIG, "lora_alpha": 3}, max_tensor_elements=1)["results"]       # scaling 1 も 0 とは数えない
    assert not read and r["adapter_delta"]["counts"]["lora_modules_zero"] == 0
    read.clear()
    _run(tmp_path, t, memory_guard=False)
    assert any("up_proj" in n for n in read)


@pytest.mark.parametrize("first,later", [(1000, 10 ** 12), (10 ** 12, 1000)])
def test_the_memory_estimate_of_the_plan_is_used_in_the_analysis(tmp_path, monkeypatch, first, later):
    """使えるメモリが計画と解析の間で変わっても、判断は計画の 1 回だけ: 因子を読んだものだけを解析し、差 0 のものを解析しない。"""
    m = "model.layers.0." + UP
    zero, ok = _one(m, b=np.zeros((INTER, 3), np.float32)), _one(m)
    for i, t in enumerate((zero, ok)):
        calls = []
        monkeypatch.setattr(S, "_available_memory_bytes", lambda: calls.append(1) or (first if len(calls) == 1 else later))
        r = _run(tmp_path / str(i), t, decl=DECL)["results"]
        assert len(calls) == 1
        if first < later:                       # 計画で収まらない: 読まず、解析もせず、差 0 とも数えない
            assert [x["status"] for x in r["rows"]] == [S.STATUS_SKIPPED_MEMORY] and r["verdict"] == "fail"
            assert r["rows"][0]["skipped_memory"]["path"] == "adapter_factors"
            assert r["adapter_delta"]["counts"]["lora_modules_zero"] == 0
        else:                                   # 計画で収まる: 差 0 は差 0 と数え、ほかは解析する
            assert [x["status"] for x in r["rows"]] == ([] if t is zero else ["analyzed"])
            assert r["adapter_delta"]["counts"]["lora_modules_zero"] == (t is zero)


def test_the_memory_estimate_counts_the_factors(tmp_path, monkeypatch):
    """原盤の重みだけなら収まり、rank の大きい因子を足すと収まらない。"""
    r = 200
    need = INTER * H * sad.MEMORY_BYTES_PER_ELEMENT
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: int((need + 1000) / S.MEMORY_GUARD_FRACTION) + 1)
    t = _one("model.layers.0." + UP, np.ones((r, H), np.float32), np.ones((INTER, r), np.float32))
    rows = _run(tmp_path, t, {**CONFIG, "r": r})["results"]["rows"]
    assert [x["status"] for x in rows] == [S.STATUS_SKIPPED_MEMORY]
    assert rows[0]["skipped_memory"]["factor_elements"] == r * (H + INTER)


def test_the_limit_is_the_same_in_the_plan_and_the_analysis(tmp_path):
    """上限とちょうど同じ大きさは読む (差 0 も分かる)。1 小さい上限では読まない。"""
    t = _one("model.layers.0." + UP, b=np.zeros((INTER, 3), np.float32))
    for i, (limit, status, zero) in enumerate(((INTER * H, [], 1), (INTER * H - 1, [S.STATUS_SKIPPED_TOO_LARGE], 0))):
        r = _run(tmp_path / str(i), t, max_tensor_elements=limit)["results"]
        for row in r["rows"]:
            assert row["parent"] == row["tensor"] == f"model.layers.0.{UP}.weight" and row["expert"] is None and str(limit) in row["reason"]
        assert [x["status"] for x in r["rows"]] == status and r["adapter_delta"]["counts"]["lora_modules_zero"] == zero


def test_the_japanese_screen_names_the_key_and_the_tensor(tmp_path, capsys):
    b = _folder(tmp_path / "b", _base())
    m = "model.layers.0." + O
    for i, (cfg, want) in enumerate((
            ({"alpha_pattern": {"o.proj": 99}}, "alpha_pattern のキー 'o.proj' は、「.」を任意の 1 文字"),
            ({"rank_pattern": {".*o_proj": 3}}, "rank_pattern のキー '.*o_proj' は正規表現"),
            ({"use_x": True}, "アダプタの設定 use_x には対応していない"))):
        # up_proj だけのキーは先に当たらないので、o_proj だけが計算できない
        a = _folder(tmp_path / f"a{i}", _names(_factors((O,))), {**CONFIG, **cfg})
        for lang in ("ja", "en"):
            cli.main(["--lang", lang, "shape", b, a, "-o", str(tmp_path / "s.json")])
            cap = capsys.readouterr()
            line = next(x for x in cap.out.splitlines() if ("計算できない部品" if lang == "ja" else "Cannot be computed") in x)
            assert m in line and str(list(cfg)[0]) in line, line
            assert (want in line) is (lang == "ja") and (lang == "ja" or _cjk(cap.out + cap.err) == [])
        rep = (tmp_path / "s.json").read_text()
        assert want not in rep                  # レポートの理由は英語のまま
    assert sad.reason_ja("LoHa is not supported") == "LoHa には対応していない"
    assert sad.reason_ja("LoRA on an embedding layer is not supported") == "埋め込みの LoRA には対応していない"
    for reason, value in (("adapter_config.json is too large to be read", "adapter_config.json"),
                          ("the statistics of the difference could not be computed (LinAlgError)", "LinAlgError"),
                          ("dtypes I8 / F32 on base F32: only BF16 / F16 / F32 / F64 are read", "I8 / F32"),
                          ("the base tensor or the statistics of the difference have values that are not finite in float64", "float64"),
                          ("adapter_config.json could not be read (JSONDecodeError)", "JSONDecodeError")):
        assert value in sad.reason_ja(reason) and _cjk(sad.reason_ja(reason)), reason
    why = sad.config_problem({**CONFIG, "alora_invocation_tokens": [1]})
    assert sad.reason_ja(why) == "決まったトークンのあとでだけ働くアダプタ (alora_invocation_tokens) には対応していない"
    assert sad.reason_ja("something new") == "something new"


def test_the_record(tmp_path):
    base = _base()
    t = {**_names(_factors((O, UP))), PRE + "model.norm.weight": np.ones(H + 1, np.float32)}
    r = _run(tmp_path, t)["results"]["adapter_delta"]
    assert set(r) == {"formula", "not_examined", "counts_rule", "counts", "config", "unsupported", "unmatched"}
    assert (r["formula"], r["not_examined"], r["counts_rule"]) == (sad.FORMULA, sad.NOT_EXAMINED, sad.COUNTS_RULE)
    assert r["config"] == {"peft_type": "LORA", "r": 3, "lora_alpha": 6, "use_rslora": None, "fan_in_fan_out": None}
    assert r["counts"]["adapter_tensors"] == 9 and r["counts"]["unsupported"] == 1
    # 丸ごとの重みと、学習していない (0 の) LoRA が同じテンソルにあれば、どちらを使うか決めない
    z = _one("model.layers.0." + UP, b=np.zeros((INTER, 3), np.float32))
    t = {**_names(_factors((O,))), **z, f"{PRE}model.layers.0.{UP}.weight": base[f"model.layers.0.{UP}.weight"] + 1}
    d = _run(tmp_path / "2", t)["results"]["adapter_delta"]
    assert [u["kind"] for u in d["unsupported"]] == ["several adapters"] and d["counts"]["lora_modules_zero"] == 0


def test_patterns_are_matched_by_name():
    m = "model.layers.0.self_attn.o_proj"
    for key in (m, "^" + m, "^" + m + "$", "o_proj$", "o_proj", "proj", "_proj", "self_attn.o_proj", "self.attn.o_proj", "o.proj",
                "o.proj$", "^o.proj", "^o_proj", "model.layers.1.self_attn.o_proj", "model.layers...self_attn.o_proj",
                "......", ".o_proj", "x.model.layers.0.self_attn.o_proj", "k_proj", "layers.0", "^model.layers.0", m[1:],
                "." + m[1:]):
        real = bool(re.match(rf"(.*\.)?({key})$", m))       # PEFT の照合の式
        got = sad._key_matches(key, m)
        assert got is real or (got is None and real), key
        assert (got is None) == (real and not (m == key.strip("^$") or m.endswith("." + key.strip("^$")))), key
    for key in ("", "(a+)+", ".*o_proj", "o_proj|k_proj", "o_proj\n", "[o]_proj", "o\\.proj"):
        assert sad._key_matches(key, m) is None, key
    # 先に当たったキーを使う。先に決められないキーがあれば、後のキーでは決めない
    assert sad._pattern({"p": {"o_proj": 1, "o.proj": 2, ".*": 3}}, "p", m) == (1, None)
    assert "any character" in sad._pattern({"p": {"o.proj": 2, "o_proj": 1}}, "p", m)[1]
    assert "does not read" in sad._pattern({"p": {".*": 3, "o_proj": 1}}, "p", m)[1]
    for key, hit in ((m, True), ("^" + m + "$", True), (m + "$", True), ("o_proj$", True), ("self_attn.o_proj", True),
                     ("^o_proj", False), ("proj", False), ("model.layers.0", False)):
        assert sad._pattern({"alpha_pattern": {key: 7}}, "alpha_pattern", m) == ((7, None) if hit else (None, None)), key


def test_two_modules_for_the_same_base_tensor_are_not_computed(tmp_path):
    """同じ原盤のテンソルに読める 2 つのモジュール: 片方だけを使わず、複数のアダプタとして名指しする。"""
    fac = _factors((O,), layers=(0,))
    t = {**_names(fac), **_names({m.replace("model.", "language_model.model.", 1): v for m, v in fac.items()}),
         **_names(_factors((UP,), layers=(1,)))}
    r = _run(tmp_path, t)["results"]
    assert [(u["kind"], u["count"]) for u in r["adapter_delta"]["unsupported"]] == [("several adapters", 1)]
    row = next(x for x in r["rows"] if x["tensor"] == f"model.layers.0.{O}.weight")
    assert row["status"] == S.STATUS_SKIPPED_ADAPTER and len(r["rows"]) == 2
    # 計算できた LoRA の数には、どちらも入れない (差が 0 のものが先でも、計算できないものが先でも同じ)
    x, y = (f"{q}model.layers.0.{O}" for q in ("", "language_"))
    y = y.replace("language_model.", "language_model.model.")
    a, b = fac[x]
    dora = {**_names({x: (a, b)}), f"{PRE}{x}.lora_magnitude_vector": np.ones(H, np.float32)}
    for i, tensors in enumerate((_names({y: (a, 0 * b), x: (a, b)}), _names({y: (a, b), x: (a, 0 * b)}), {**dora, **_names({y: (a, b)})})):
        c = _plan(tmp_path / str(i), _base(), {**tensors, **_names(_factors((UP,), layers=(1,)))})["record"]["counts"]
        assert (c["lora_modules_computed"], c["lora_modules_zero"], c["unsupported"]) == (1, 0, 1), i
    z = f"model.zz.0.{O}"                       # 名前の順で先に来るほうが、計算できない部品
    p = _plan(tmp_path / "z", {**_base(), z + ".weight": _base()[x + ".weight"]}, {
        **_names({"language_model." + z: (a, b), z: (a, b)}), f"{PRE}language_model.{z}.lora_magnitude_vector": np.ones(H, np.float32)})
    assert p["record"]["counts"]["lora_modules_computed"] == 0 and len(p["unsupported"]) == 2


def test_factors_whose_product_is_zero(tmp_path):
    """どちらの因子も 0 でないのに積がちょうど 0: 0 の差として出し、止まらない。"""
    a, b = np.zeros((3, H), np.float32), np.zeros((INTER, 3), np.float32)
    a[0, 0], b[0, 1] = 1.0, 1.0
    r = _run(tmp_path, {**_names(_factors((O,))), **_one("model.layers.0." + UP, a, b)}, vectors_out=str(tmp_path / "v.npz"))
    row = next(x for x in r["results"]["rows"] if UP in x["tensor"])
    assert row["spectral"]["rel_norm"] == 0.0 and row["spectral"]["sigma1"] == 0.0
    assert S.apply_declaration(r, DECL)["results"]["verdict"] in ("pass", "fail")


def test_name_prefixes():
    """接頭辞の読み替えは、決まった組だけ。候補が 2 つなら当てない。"""
    pairs = {("model.", "model.language_model."), ("model.", "language_model.model."), ("model.language_model.", "model."),
             ("model.language_model.", "language_model.model."), ("language_model.model.", "model."),
             ("language_model.model.", "model.language_model."), ("model.visual.", "visual."), ("visual.", "model.visual."),
             ("lm_head.", "language_model.lm_head."), ("language_model.lm_head.", "lm_head.")}
    assert set(sad._PREFIXES) == pairs
    for old, new in pairs:
        assert sad._find(old + "x.weight", {new + "x.weight"}) == (new + "x.weight", True)
        assert sad._find(old + "x.weight", {old + "x.weight", new + "x.weight"}) == (old + "x.weight", False)
    assert sad._find("other.x.weight", {"model.x.weight", "model.language_model.x.weight"}) == (None, False)
    assert sad._strip("model.x.weight") == "model.x.weight" and sad._strip(PRE + "model.x") == "model.x"
    assert sad._strip(PRE + "lm_head.modules_to_save.default.weight") == "lm_head.weight"


def test_a_lora_on_a_parameter_is_named(tmp_path):
    base = {**_base(), "model.layers.0.mlp.experts.up": np.ones((2, 4, 4), np.float32)}
    r = _run(tmp_path, {**_names(_factors((O,))), **_one("model.layers.0.mlp.experts.up")}, base=base)["results"]
    assert [u["kind"] for u in r["adapter_delta"]["unsupported"]] == ["LoRA on a parameter"]
    assert "model.layers.0.mlp.experts.up" in r["diff"]["changed_tensors"]


def test_prefixes_of_the_multimodal_class(tmp_path):
    """文章だけのクラスで学習したアダプタを、多モーダルのクラスの名前の原盤に当てる (読み替えた数と例を残す)。"""
    r = _run(tmp_path, _names(_factors((O,))), base=_base("model.language_model."))["results"]
    d = r["adapter_delta"]
    assert d["renamed"]["count"] == 2 and d["renamed"]["examples"][0] == {
        "adapter": f"model.layers.0.{O}.weight", "base": f"model.language_model.layers.0.{O}.weight"}
    both = {**_base("model.language_model."), **_base("language_model.model.")}         # 2 通りに読めるなら当てない
    r = _run(tmp_path / "2", _names(_factors((O,))), base=both)["results"]
    assert r["adapter_only"] and r["adapter_not_computed"]["unmatched"]["count"] == 4


DECL = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "https://example.com/model-card",
        "changed": {"allow_any_scope": True}, "per_tensor": {"rank99_max": 3}}


def test_declaration_on_an_adapter(tmp_path):
    """ΔW だけで決まる規則は普通の shape と同じに照合する。丸め床を基準にする規則があれば、満たしたことにしない。"""
    t = _names(_factors((O,)))
    r = _run(tmp_path, t, decl=DECL)
    assert r["results"]["verdict"] == "pass" and fgd.ADAPTER_DELTA_NOTE in r["results"]["verdict_notes"]
    assert "rules_not_applicable" not in r["results"]["declaration_check"]
    low = {**DECL, "per_tensor": {"rank99_max": 1}}
    assert _run(tmp_path, t, decl=low)["results"]["verdict"] == "fail"
    assert sad.FLOOR_RULES == ("floor_ratio_max", "lowrank_floor_ratio_max", "residual_spectral_ratio_max")
    for k in sad.FLOOR_RULES:
        d = {**DECL, "per_tensor": {"rank99_max": 3, k: 2.0}}
        rep = _run(tmp_path, t, decl=d)
        dc = rep["results"]["declaration_check"]
        assert dc["verdict"] == rep["results"]["verdict"] == "not_judged" and k in dc["not_judged_reason"]
        assert dc["rules_not_applicable"] == [{"rule": f"per_tensor.{k}", "declared": 2.0, "reason": sad.FLOOR_REASON}]
        assert determinism.dumps(S.apply_declaration(S.run_shape(str(tmp_path / "b"), str(tmp_path / "a")), d)) \
            == determinism.dumps(rep)
        assert _run(tmp_path, t, decl={**low, "per_tensor": {"rank99_max": 1, k: 2.0}})["results"]["verdict"] == "fail"
        only = {**DECL, "per_tensor": {k: 2.0}}
        assert _run(tmp_path, t, decl=only)["results"]["verdict"] == "not_judged"
    # 相手の無いアダプタのテンソルは、片方だけにあるテンソルと同じ既定の規則で fail
    extra = {**t, PRE + "score.weight": np.ones((2, H), np.float32)}
    assert _run(tmp_path, extra, decl=DECL)["results"]["verdict"] == "fail"


def test_memory_guard_and_limit_count_the_base_tensor(tmp_path, monkeypatch):
    t = _names(_factors((O, UP)))
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: int(22000 / S.MEMORY_GUARD_FRACTION))
    rep = _run(tmp_path, t)
    rows = rep["results"]["rows"]
    est = {r["tensor"]: r["skipped_memory"] for r in rows if r["status"] == S.STATUS_SKIPPED_MEMORY}
    for m in est.values():                      # 因子の要素の数 (rank × (行 + 列)) も見積もりに入る
        assert m["estimated_bytes"] == m["n_elements"] * 16 + m["factor_elements"] * 64 and m["factor_elements"] > 0
    assert rep["params"]["memory_guard"]["bytes_per_factor_element"] == 64
    bad = [r for r in rows if r["status"] == S.STATUS_SKIPPED_MEMORY]
    assert 0 < len(bad) < len(rows) and all(UP in r["tensor"] and r["skipped_memory"]["path"] == "adapter_factors" for r in bad)
    rows = _run(tmp_path, t, max_tensor_elements=H * H)["results"]["rows"]
    assert sorted(r["status"] for r in rows) == ["analyzed"] * 2 + [S.STATUS_SKIPPED_TOO_LARGE] * 2


def test_chunks_do_not_change_the_result(tmp_path, monkeypatch):
    t = _names(_factors())
    said = []
    a = _run(tmp_path, t, progress=said.append)
    assert "base tensors the adapter targets: 6 of 9" in said[0] and "sha256" not in said[0]
    monkeypatch.setattr(sad, "CHUNK_ELEMENTS", 50)
    b = _run(tmp_path, t)
    for x, y in zip(a["results"]["rows"], b["results"]["rows"]):
        assert x["spectral"]["base_fro_norm"] == pytest.approx(y["spectral"]["base_fro_norm"], rel=1e-14)
        assert x["direction"]["components"][0]["q"] == pytest.approx(y["direction"]["components"][0]["q"], rel=1e-9)


def test_other_folders_are_read_as_before(tmp_path):
    """原盤もアダプタ、または共通の名前があるときは、アダプタの差の経路に入らない。"""
    t = _names(_factors((O,)))
    b = _folder(tmp_path / "b", _base(), CONFIG)
    r = S.run_shape(b, _folder(tmp_path / "a", t, CONFIG))["results"]
    assert "adapter_delta" not in r and "adapter_not_computed" not in r and r["adapter_only"]
    r = _run(tmp_path / "2", {**t, "model.norm.weight": np.ones(H, np.float32)})["results"]
    assert "adapter_delta" not in r and "adapter_only" not in r


def _cjk(s):
    return [c for c in s if "\u3040" <= c <= "\u30ff" or "\u4e00" <= c <= "\u9fff"]


def test_screen_and_merged_report(tmp_path, capsys):
    t = {**_names(_factors((O,))), PRE + "score.weight": np.ones((2, H), np.float32),
         f"{PRE}model.layers.0.{UP}.hada_w1_a": np.ones((2, 2), np.float32)}
    b, a = _folder(tmp_path / "b", _base()), _folder(tmp_path / "a", t, CONFIG)
    out = str(tmp_path / "s.json")
    for lang, want in (("ja", ("アダプタが原盤に足す差を調べた", "相手の無いアダプタのテンソル: 1 本", "計算できない部品: LoHa 1 個")),
                       ("en", ("the difference it adds to the base was examined", "no counterpart: 1", "Cannot be computed: LoHa, 1"))):
        assert cli.main(["--lang", lang, "shape", b, a, "-o", out, "-q"]) == 3
        scr = capsys.readouterr().out
        assert all(w in scr for w in want) and "sha256" not in scr and scr.count(want[0]) == 1, scr
        assert lang == "ja" or _cjk(scr) == []
        assert cli.main(["--lang", lang, "report", out, "-o", str(tmp_path / "m.json")]) == 3
        m, md = json.load(open(tmp_path / "m.json")), (tmp_path / "m.md").read_text()
        wc = m["results"]["weights_comparison"]
        assert wc["status"] == "compared" and wc["by"][0]["adapter_delta"] is True
        assert wc["by"][0]["all_tensors_byte_identical"] is False and want[0] in wc["statement"] and want[0] in md
        capsys.readouterr()
        # 照合しなかった規則は、理由か注記に 1 回だけ、画面の言語で出る
        for pt, rc in (({"floor_ratio_max": 2.0}, 1), ({"rank99_max": 1, "residual_spectral_ratio_max": 2.0}, 1)):
            (tmp_path / "d.json").write_text(json.dumps({**DECL, "per_tensor": pt}))
            assert cli.main(["--lang", lang, "shape", b, a, "-o", out, "--decl", str(tmp_path / "d.json")]) == rc
            cap = capsys.readouterr()
            line = {"ja": "アダプタでは照合できない規則: per_tensor.", "en": sad.NOT_APPLICABLE_HEAD + "per_tensor."}[lang]
            assert cap.out.count(line) == 1, cap.out
            assert ("not analyzed: LoHa" in cap.err) is (lang == "en") and ("計算できない部品: LoHa" in cap.err) is (lang == "ja")
            cli.main(["--lang", lang, "report", out, "-o", str(tmp_path / "m.json")])
            assert line in (tmp_path / "m.md").read_text()
            capsys.readouterr()
    assert reporting.note_text(fgd.ADAPTER_DELTA_NOTE, "en") == fgd.ADAPTER_DELTA_NOTE
    assert "results.adapter_delta" in reporting.note_text(fgd.ADAPTER_DELTA_NOTE)


def test_where_the_rules_not_checked_are_written(tmp_path):
    """照合しなかった規則は、判定なしなら理由に (ほかの理由があれば両方)、fail なら注記に書く。自己測定の宣言も判定なし。"""
    t = _names(_factors((O,)))
    head = sad.NOT_APPLICABLE_HEAD + "per_tensor.floor_ratio_max"
    for i, (pt, prov, verdict, more) in enumerate((
            ({"floor_ratio_max": 2.0, "rank99_max": 3}, "independent", "not_judged", False),
            ({"floor_ratio_max": 2.0, "rank99_max": 3}, "self_measured", "not_judged", False),
            ({"floor_ratio_max": 2.0}, "independent", "not_judged", True),
            ({"floor_ratio_max": 2.0, "rank99_max": 1}, "independent", "fail", None))):
        d = {k: v for k, v in DECL.items() if prov == "independent" or k != "provenance_source"}
        r = _run(tmp_path / str(i), t, decl={**d, "provenance": prov, "per_tensor": pt})["results"]
        why, in_notes = str(r["declaration_check"].get("not_judged_reason")), [n for n in r["verdict_notes"] if n.startswith(head)]
        assert r["verdict"] == verdict and len(in_notes) == (more is None), i
        if more is not None:
            assert why.startswith(head) and (sad.OTHER_REASON in why) is more and why.count(head) == 1


def test_screen_when_only_floor_rules_are_declared(tmp_path, capsys):
    b, a = _folder(tmp_path / "b", _base("model.language_model.")), _folder(tmp_path / "a", _names(_factors((O,))), CONFIG)
    (tmp_path / "d.json").write_text(json.dumps({**DECL, "per_tensor": {"floor_ratio_max": 2.0}}))
    for lang, want in (("ja", ("アダプタでは照合できない規則: per_tensor.floor_ratio_max (", "名前の接頭辞を読み替えて原盤に当てたもの: 2 個")),
                       ("en", (sad.NOT_APPLICABLE_HEAD + "per_tensor.floor_ratio_max (", "with another name prefix: 2"))):
        out = str(tmp_path / "s.json")
        assert cli.main(["--lang", lang, "shape", b, a, "-o", out, "--decl", str(tmp_path / "d.json"), "-q"]) == 3
        scr = capsys.readouterr().out
        assert all(scr.count(w) == 1 for w in want), scr
        assert cli.main(["--lang", lang, "report", out, "-o", str(tmp_path / "m.json")]) == 3
        assert want[0] in (tmp_path / "m.md").read_text()
        capsys.readouterr()


def test_screen_when_no_name_matches(tmp_path, capsys):
    b = _folder(tmp_path / "b", {"other." + k: v for k, v in _base().items()})
    a = _folder(tmp_path / "a", _names(_factors((O,))), CONFIG)
    for lang, want in (("ja", "相手の名前が無いアダプタのテンソル: 4 本、例 base_model."), ("en", "no counterpart name in the base: 4, e.g. base_model.")):
        assert cli.main(["--lang", lang, "shape", b, a, "-o", str(tmp_path / "s.json"), "-q"]) == 3
        assert want in capsys.readouterr().out


def test_stopped_run_does_not_say_sha256(tmp_path, capsys, monkeypatch):
    b, a = _folder(tmp_path / "b", _base()), _folder(tmp_path / "a", _names(_factors((O,))), CONFIG)

    def boom(*x):
        raise RuntimeError("stop")
    monkeypatch.setattr(sad, "analyze", boom)
    for lang, want in (("ja", "アダプタが変える原盤のテンソルの数え上げ (2 / 9 本)"), ("en", "base tensors the adapter targets (2 of 9)")):
        assert cli.main(["--lang", lang, "shape", b, a, "-o", str(tmp_path / "s.json"), "-q"]) == 4
        err = capsys.readouterr().err
        assert want in err and "sha256" not in err


def test_lens_reads_the_report_and_the_vectors(tmp_path):
    """lens の方向づくりは、アダプタから作ったレポートとベクトルを、マージしたものと同じに読む。"""
    from kbi import adapters
    from kbi.checks import lens_derived as ld
    base, fac = _base(), _factors((O, DOWN), r=1)
    b = _folder(tmp_path / "b", base)
    got = []
    for name, d in (("a", _folder(tmp_path / "a", _names(fac), {**CONFIG, "r": 1})),
                    ("m", _folder(tmp_path / "m", _merged(base, fac, 6.0)))):
        rep, npz = str(tmp_path / f"{name}.json"), str(tmp_path / f"{name}.npz")
        determinism.write_report(rep, S.run_shape(b, d, vectors_out=npz))
        got.append(ld.directions_from_shape(npz, rep, adapters.detect(b)))
    assert got[0]["expected_units"] == got[1]["expected_units"] and len(got[0]["directions"]) == 4
    for x, y in zip(got[0]["directions"], got[1]["directions"]):
        assert x["id"] == y["id"] and float(np.dot(x["vector"], y["vector"])) > 1 - 1e-6


# --- 重みの向き (PEFT は層ごとに fan_in_fan_out を直しながら、1 つの設定に上書きして保存する)

def _conv1d(square=("attn.c_proj",), wide=("mlp.c_proj",), linear=(), bias=()):
    """[入力, 出力] で持つ層 (square は H x H、wide は INTER x H) と、[出力, 入力] の層 linear (INTER x H) を持つ原盤。"""
    rng = np.random.default_rng(3)
    w = {f"h.0.{m}.weight": rng.standard_normal((H, H)) for m in square}
    w.update({f"h.0.{m}.weight": rng.standard_normal((INTER, H)) for m in (*wide, *linear)})
    w.update({f"h.0.{m}.bias": rng.standard_normal(n) for m, n in dict(bias).items()})
    return {k: bf16_round(v.astype(np.float32)) for k, v in w.items()}


def _pair(o, i, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((3, i)).astype(np.float32) * 0.05, rng.standard_normal((o, 3)).astype(np.float32) * 0.05


def _direction_case(tmp_path, base, fac, setting, transposed, model=OTHER):
    """fac のアダプタの結果。transposed: {モジュール: 正しい向き} があれば、その向きでマージしたフォルダと同じことを確かめる。"""
    b, a = _folder(tmp_path / "b", base, model=model), _folder(tmp_path / "a", _names(fac), {**CONFIG, "fan_in_fan_out": setting})
    r = S.run_shape(b, a)
    if transposed is not None:
        out = dict(base)
        for m, (x, y) in fac.items():
            d = (y.astype(np.float64) @ x) * 2
            out[m + ".weight"] = (base[m + ".weight"].astype(np.float64) + (d.T if transposed[m] else d)).astype(np.float32)
        _same(r, S.run_shape(b, _folder(tmp_path / "m", out, model=model)))
    return r["results"]


SQ, WIDE = "h.0.attn.c_proj", "h.0.mlp.c_proj"


@pytest.mark.parametrize("setting", [False, True])
def test_a_square_weight_follows_the_layers_with_the_same_last_name(tmp_path, setting):
    """同じ末尾の名前の、正方でない層のアダプタの形から向きが分かる。設定の値と食い違えば、そのことを記録する。"""
    fac = {SQ: _pair(H, H, 5), WIDE: _pair(H, INTER, 6)}
    d = _direction_case(tmp_path, _conv1d(), fac, setting, {SQ: True, WIDE: True})["adapter_delta"]
    assert d["counts"]["lora_modules_computed"] == 2 and d["unsupported"] == []
    assert d.get("fan_in_fan_out_not_followed") == (None if setting else {
        "count": 2, "rule": sad.DIRECTION_RULE, "examples": [SQ + ".weight", WIDE + ".weight"]})


@pytest.mark.parametrize("n_out,transposed", [(H, True), (INTER, False)])
def test_a_square_weight_follows_the_bias_of_the_base(tmp_path, n_out, transposed):
    """アダプタが正方の層だけでも、原盤の同じ末尾の名前の層の bias の長さ (出力の数) から向きが分かる。"""
    base = _conv1d(bias={"mlp.c_proj": n_out, "attn.c_proj": H})
    r = _direction_case(tmp_path, base, {SQ: _pair(H, H, 5)}, not transposed, {SQ: transposed})
    assert r["adapter_delta"]["fan_in_fan_out_not_followed"]["count"] == 1


@pytest.mark.parametrize("setting", [False, True])
@pytest.mark.parametrize("linear,computed", [((), True), (("mlp.up",), False)])
def test_a_square_weight_without_such_a_layer(tmp_path, setting, linear, computed):
    """同じ末尾の名前の層が無ければ、ほかの層がどれも設定と同じ向きのときだけ設定に従う。食い違えば計算しない。"""
    base = _conv1d(wide=("mlp.c_fc",), linear=linear)
    fac = {SQ: _pair(H, H, 5), "h.0.mlp.c_fc": _pair(H, INTER, 6) if setting else _pair(INTER, H, 6)}
    if linear:
        fac["h.0.mlp.up"] = _pair(INTER, H, 7) if setting else _pair(H, INTER, 7)
    r = _direction_case(tmp_path, base, fac, setting, {m: setting for m in fac} if computed else None)
    d, row = r["adapter_delta"], next(x for x in r["rows"] if x["tensor"] == SQ + ".weight")
    assert (row["status"] == "analyzed") is computed and d["counts"]["lora_modules_computed"] == 2
    if not computed:
        assert row["status"] == S.STATUS_SKIPPED_ADAPTER
        assert [(u["kind"], u["count"], u["examples"]) for u in d["unsupported"]] == [("square weight", 1, [SQ])]
        assert "正方" in sad.reason_ja(d["unsupported"][0]["reason"]) and d["fan_in_fan_out_not_followed"]["count"] == 1


def test_layers_with_the_same_last_name_that_disagree(tmp_path):
    base = _conv1d(wide=("mlp.c_proj",), linear=("x.c_proj",))
    fac = {SQ: _pair(H, H, 5), WIDE: _pair(H, INTER, 6), "h.0.x.c_proj": _pair(INTER, H, 7)}
    for i, setting in enumerate((False, True)):
        d = _direction_case(tmp_path / str(i), base, fac, setting, None)["adapter_delta"]
        assert [u["kind"] for u in d["unsupported"]] == ["square weight"] and d["counts"]["lora_modules_computed"] == 2


def test_only_square_weights_follow_the_setting(tmp_path):
    for i, setting in enumerate((False, True)):
        r = _direction_case(tmp_path / str(i), _conv1d(wide=()), {SQ: _pair(H, H, 5)}, setting, {SQ: setting})
        assert "fan_in_fan_out_not_followed" not in r["adapter_delta"]


def test_what_is_not_evidence_of_a_direction():
    """重みと bias の形がそろわないもの、bias の相手の無いものは、向きの手がかりにしない。"""
    class T:
        def __init__(self, *shape):
            self.shape = shape

    class Index(dict):
        def names(self):
            return sorted(self)
    ix = Index({"a.x.weight": T(2, 3), "a.x.bias": T(4), "a.y.bias": T(3), "a.z.weight": T(2, 3, 1), "a.z.bias": T(2),
                "a.v.weight": T(2, 3), "a.v.bias": T(3, 1), "a.s.weight": T(3, 3), "a.s.bias": T(3), "a.k.weight": T(2, 3),
                "a.p.weight": T(2, 3), "a.p.bias": T(2), "a.q.weight": T(2, 3), "a.q.bias": T(3)})
    assert sad._directions(ix, []) == {"p": {False}, "q": {True}}
    assert sad._directions(Index(), [("b.k", (2, 3), (1, 3), (2, 1)), ("c.k", (2, 3), (1, 2), (3, 1)), ("d.s", (3, 3), (1, 3), (3, 1)),
                                     ("e.w", (2, 3), (1, 9), (2, 1)), ("f.c", (2, 3, 1), (1, 3), (2, 1))]) == {"k": {False, True}}


# --- PEFT が部品を付けた層の、もとの重み・bias の名前

@pytest.mark.parametrize("mid", [".base_layer", ""])
def test_the_bias_of_a_layer_with_a_lora_is_compared(tmp_path, mid):
    """bias を学習したアダプタ。今の PEFT は base_layer を付けた名前で、古いものは付けない名前で保存する。"""
    base = {**_base(), f"model.layers.0.{O}.bias": np.ones(H, np.float32), f"model.layers.1.{O}.bias": np.ones(H, np.float32)}
    fac = _factors((O,))
    t = {**_names(fac), f"{PRE}model.layers.0.{O}{mid}.bias": np.full(H, 1.5, np.float32),
         f"{PRE}model.layers.1.{O}{mid}.bias": np.ones(H, np.float32)}
    r = _run(tmp_path, t, base=base)["results"]
    d = r["adapter_delta"]
    assert r["diff"]["changed_tensors"] == [f"model.layers.0.{O}.bias", f"model.layers.0.{O}.weight", f"model.layers.1.{O}.weight"]
    assert d["counts"] == {"adapter_tensors": 6, "lora_modules_computed": 2, "lora_modules_zero": 0, "full_tensors_compared": 2,
                           "full_tensors_identical": 1, "unsupported": 0, "unmatched_adapter_tensors": 0}


def test_the_copy_of_the_base_weight_under_a_lora(tmp_path):
    """もとの重みの写しは、原盤と同じなら LoRA を計算し、違えばどちらを使うか決めない。学習していない LoRA でも同じ。"""
    base, fac = _base(), _factors((O,), layers=(0,))
    n = f"model.layers.0.{O}"
    for i, (add, zero) in enumerate(((0, False), (1, False), (0, True), (1, True))):
        f = {n: (fac[n][0], fac[n][1] * (not zero))}
        t = {**_names(f), f"{PRE}{n}.base_layer.weight": base[n + ".weight"] + np.float32(add)}
        plan = _plan(tmp_path / str(i), base, t)
        c = plan["record"]["counts"]
        assert (c["lora_modules_computed"], c["lora_modules_zero"], c["full_tensors_compared"], c["full_tensors_identical"],
                c["unsupported"], c["unmatched_adapter_tensors"]) == (
            (0, 0, 0, 0, 1, 0) if add else (1, int(zero), 1, 1, 0, 0)), (add, zero)
        assert [u[0] for u in plan["unsupported"]] == ["several adapters"] * add
        assert not add or ("own copy" in plan["unsupported"][0][2] and "写し" in sad.reason_ja(plan["unsupported"][0][2]))


def test_a_replacement_identical_to_the_base_is_not_a_copy(tmp_path):
    """base_layer の付かない同名の丸ごとの重みは写しではない: 原盤と同じでも、LoRA とどちらを使うか決めない。"""
    base, n = _base(), f"model.layers.0.{O}"
    p = _plan(tmp_path, base, {**_names(_factors((O,), layers=(0,))), f"{PRE}{n}.weight": base[n + ".weight"]})
    assert [u[0] for u in p["unsupported"]] == ["several adapters"] and "replacement" in p["unsupported"][0][2]


def _plan(tmp_path, base, tensors, config=None, model=None):
    b, a = _folder(tmp_path / "b", base), _folder(tmp_path / "a", tensors, config or CONFIG)
    return sad.plan(a, S.io.ShardIndex.from_dir(a), S.io.ShardIndex.from_dir(b), ("F32", "BF16"), base_config=model)


@pytest.mark.parametrize("name", ["embed_tokens.token_adapter.trainable_tokens_delta", "embed_tokens.trainable_tokens_delta"])
def test_trained_token_rows_are_named(tmp_path, name):
    """一部のトークンの行だけを学習したアダプタ。もとの埋め込みの写しが一緒に入っていても同じ。"""
    base = _base()
    t = {**_names(_factors((O,))), PRE + "model." + name: np.ones((2, H), np.float32)}
    for i in range(2):
        r = _run(tmp_path / str(i), t, {**CONFIG, "trainable_token_indices": [1, 2]})["results"]
        un = r["adapter_delta"]["unsupported"]
        assert [(u["kind"], u["count"], u["examples"]) for u in un] == [("trained token rows", 1, ["model.embed_tokens"])]
        assert "trainable_token_indices" in un[0]["reason"] and "行を比べない" in sad.reason_ja(un[0]["reason"])
        assert r["adapter_delta"]["unmatched"]["count"] == 0
        row = next(x for x in r["rows"] if x["tensor"] == "model.embed_tokens.weight")
        assert row["status"] == S.STATUS_SKIPPED_ADAPTER and r["diff"]["counts"]["changed"] == 3
        t[PRE + "model.embed_tokens.token_adapter.base_layer.weight"] = base["model.embed_tokens.weight"]


# --- 1 つも計算できないときの理由、下のフォルダのアダプタ

def _screens(tmp_path, capsys, base, adapter):
    """{言語: (画面, まとめの Markdown, まとめの JSON の重みの比較)}。"""
    out = {}
    for lang in ("ja", "en"):
        rep, al = str(tmp_path / f"{lang}.json"), str(tmp_path / f"{lang}_all.json")
        cli.main(["--lang", lang, "shape", base, adapter, "-o", rep, "-q"])
        cap = capsys.readouterr()
        cli.main(["--lang", lang, "report", rep, "-o", al])
        capsys.readouterr()
        out[lang] = (cap.out + cap.err, open(al[:-5] + ".md", encoding="utf-8").read(), json.load(open(al))["results"])
        assert lang == "ja" or _cjk(out[lang][0] + out[lang][1]) == []
    return out


@pytest.mark.parametrize("peft_type,name", [("LN_TUNING", "base_model.model.model.norm.ln_tuning_layers.weight"),
                                            ("PROMPT_TUNING", "prompt_embeddings"), ("HIRA", f"{PRE}model.layers.0.{O}.hira_A")])
def test_the_reason_is_given_for_other_kinds_of_adapters(tmp_path, capsys, peft_type, name):
    b = _folder(tmp_path / "b", _base())
    a = _folder(tmp_path / "a", {name: np.ones(H, np.float32)}, {"peft_type": peft_type})
    got = _screens(tmp_path, capsys, b, a)
    for lang, want, md in (("ja", f"peft_type '{peft_type}' には対応していない (LORA だけ)", "計算できない部品: "),
                           ("en", f"peft_type '{peft_type}' is not supported (only LORA)", "Cannot be computed: ")):
        scr, text, res = got[lang]
        assert want in scr and md in text and want in text.replace("\\", ""), text
    r = json.load(open(tmp_path / "en.json"))["results"]
    assert r["adapter_not_computed"]["unsupported"] == [{"kind": "adapter settings", "count": 1, "examples": [name.removeprefix(PRE)],
                                                         "reason": f"peft_type '{peft_type}' is not supported (only LORA)"}]
    assert "adapters_in_subfolders" not in r["adapter_not_computed"]
    assert r["adapter_not_computed"]["counts"]["unsupported"] == 1 and r["adapter_not_computed"]["unmatched"]["count"] == 1


def test_the_reason_when_the_adapter_only_has_full_tensors(tmp_path):
    """対応していない方式でも、原盤と比べられた重みはあり、設定の理由は残る (相手なしの名前が無ければ設定ファイルの名前で)。"""
    p = _plan(tmp_path, _base(), {PRE + "model.norm.weight": np.full(H, 2.0, np.float32)}, {"peft_type": "LN_TUNING"})
    assert p["unsupported"] == [("adapter settings", "adapter_config.json", "peft_type 'LN_TUNING' is not supported (only LORA)")]
    assert p["usable"] and p["record"]["counts"]["full_tensors_compared"] == 1


def test_adapters_in_subfolders_are_named_but_not_read(tmp_path, capsys):
    b = _folder(tmp_path / "b", _base())
    a = _folder(tmp_path / "a", _names(_factors((O,))), CONFIG)
    n = _folder(tmp_path / "n", {"prompt_embeddings": np.ones(H, np.float32)}, {"peft_type": "PROMPT_TUNING"})
    assert sad.other_adapters(a) == [] and sad.other_adapters(str(tmp_path / "missing")) == []
    for root in (a, n):
        for k in range(7):
            os.makedirs(os.path.join(root, f"s{k}"))
            if k:                               # s0 は設定の無いただのフォルダ
                open(os.path.join(root, f"s{k}", "adapter_config.json"), "w").close()
    for root, key in ((a, "adapter_delta"), (n, "adapter_not_computed")):
        got = _screens(tmp_path, capsys, b, root)
        assert "下のフォルダのアダプタ 6 個は読んでいない (s1, s2, s3)" in got["ja"][0]
        assert "Adapters in subfolders were not read: 6 (s1, s2, s3)" in got["en"][0]
        assert json.load(open(tmp_path / "ja.json"))["results"][key]["adapters_in_subfolders"] == {
            "count": 6, "rule": sad.SUBFOLDERS_RULE, "examples": ["s1", "s2", "s3", "s4", "s5"]}


def test_the_merged_report_names_at_most_three_reasons_and_ignores_other_types():
    ok = {"kind": "LoHa", "reason": "LoHa is not supported", "count": 2}
    bad = [3, {"kind": 1, "reason": "x"}, {"kind": "x", "reason": None}]
    assert reporting._adapter_unsupported({"adapter_delta": {"unsupported": bad + [ok] * 4}}) == [ok] * 3
    assert reporting._adapter_unsupported({"adapter_not_computed": {"unsupported": [dict(ok, count="x")]}})[0]["kind"] == "LoHa"
    for res in ({}, {"adapter_delta": 3}, {"adapter_delta": {"unsupported": {}}}, {"adapter_not_computed": []}):
        assert reporting._adapter_unsupported(res) == []
    assert reporting._adapter_unsupported_text({}, "en") == ""
    x = {"adapter_unsupported": [ok, {"kind": "dtype", "reason": "r", "count": 1234}]}
    assert reporting._adapter_unsupported_text(x, "en") == (
        ". Cannot be computed: LoHa, 2 (reason: LoHa is not supported); dtype, 1,234 (reason: r)")
    assert reporting._adapter_unsupported_text(x, "ja") == (
        "。計算できない部品: LoHa 2 個 (理由: LoHa には対応していない)、読めない dtype 1,234 個 (理由: r)")


def test_the_screen_names_what_was_decided_and_where_the_list_is(tmp_path, capsys):
    """向きを設定と違えて決めた層、計算できない部品の一覧の在りか。該当が無ければ、行もまとめの項目も出ない。"""
    b = _folder(tmp_path / "b", _conv1d(), model={"model_type": "gpt2"})
    fac = {SQ: _pair(H, H, 5), WIDE: _pair(H, INTER, 6)}
    a, c = (_folder(tmp_path / str(s), _names(fac), {**CONFIG, "fan_in_fan_out": s}) for s in (False, True))
    got, same = _screens(tmp_path, capsys, b, a), _screens(tmp_path, capsys, b, c)
    for lang, want in (("ja", f"設定の fan_in_fan_out と違う向きに決めたもの (重みの形・原盤の構造・ほかの層から): 2 個、例 {SQ}.weight"),
                       ("en", f"the structure of the base or the other layers): 2, e.g. {SQ}.weight")):
        assert want in got[lang][0] and "fan_in_fan_out" not in same[lang][0]
        assert "adapter_unsupported" not in got[lang][2]["weights_comparison"]["by"][0]
    t = {**_names(fac), f"{PRE}{WIDE}.hada_w1_a": np.ones((2, 2), np.float32)}
    for i, (cfg, where) in enumerate(((CONFIG, "adapter_delta"), ({"peft_type": "HIRA"}, "adapter_not_computed"))):
        got = _screens(tmp_path, capsys, b, _folder(tmp_path / f"x{i}", t, cfg))
        assert f"results.{where}.unsupported" in got["en"][0] and f"results.{where}.unsupported" in got["ja"][0]


def test_named_adapters_and_lists_of_layers(tmp_path):
    """アダプタの名前つきのテンソル (lora_A.default.weight) の形も向きの手がかりになる。例は 5 個まで。"""
    base = {k.replace("h.0.", f"h.{i}."): v for i in range(6) for k, v in _conv1d().items()}
    fac = {f"h.{i}.attn.c_proj": _pair(H, H, i) for i in range(6)}
    fac[WIDE] = _pair(H, INTER, 9)
    d = _plan(tmp_path, base, _names(fac, ".default"))["record"]
    assert d["counts"]["lora_modules_computed"] == 7 and d["fan_in_fan_out_not_followed"]["count"] == 7
    assert d["fan_in_fan_out_not_followed"]["examples"] == [SQ + ".weight",
                                                              WIDE + ".weight"] + [f"h.{i}.attn.c_proj.weight" for i in (1, 2, 3)]
    for s in (((2, 3), (3,), (2, 1)), ((2, 3), (1, 3), (2,)), ((2, 3, 1), (1, 3), (2, 1))):
        assert sad._fits(*s) == []


def test_modules_without_a_counterpart_give_the_setting_as_the_reason(tmp_path):
    p = _plan(tmp_path, _base(), {f"{PRE}x.y.lora_A.weight": np.ones((3, H), np.float32)}, {**CONFIG, "use_dora": True})
    assert p["unsupported"] == [("adapter settings", "x.y", "DoRA (use_dora) is not supported")]
    assert list(p["orphans"]) == ["x.y"] and p["added"] == [] and p["record"]["unmatched"]["count"] == 1


def test_a_full_tensor_on_a_part_that_is_not_supported(tmp_path):
    """計算できない部品と丸ごとの重みが同じテンソルにあっても、計算できた LoRA の数は減らない。"""
    n = f"model.layers.0.{UP}"
    t = {**_names(_factors((O,))), f"{PRE}{n}.hada_w1_a": np.ones((2, 2), np.float32),
         f"{PRE}{n}.weight": np.ones((INTER, H), np.float32)}
    assert _plan(tmp_path, _base(), t)["record"]["counts"]["lora_modules_computed"] == 2


def test_long_names_are_cut_in_the_merged_report():
    u = {"kind": "k" * 300, "reason": "r" * 600, "count": 1}
    got = reporting._adapter_unsupported({"adapter_delta": {"unsupported": [u]}})[0]
    assert (len(got["kind"]), len(got["reason"])) == (200, 500)
    got = reporting.weights_entry({"check": "shape", "results": {"adapter_delta": {
        "adapters_in_subfolders": {"count": 1, "examples": ["s" * 300]}}}})
    assert got["adapters_in_subfolders"] == {"count": 1, "examples": ["s" * 200]}


# --- 埋め込みと重みを共有する出力層 (原盤に lm_head の重みが無い)

TIED = {**LLAMA, "architectures": ["LlamaForCausalLM"], "tie_word_embeddings": True}
EMB = "model.embed_tokens.weight"


def _tied_base():
    return {k: v for k, v in _base().items() if k != "lm_head.weight"}


def _head(o=VOCAB, i=H):
    return {"lm_head": _pair(o, i, 8)}


def _tied_run(tmp_path, tensors, model=None, cfg=CONFIG, decl=None):
    b = _folder(tmp_path / "b", _tied_base(), model=TIED if model is None else model)
    return S.run_shape(b, _folder(tmp_path / "a", tensors, cfg), declaration=decl)


@pytest.mark.parametrize("model,copy", [(TIED, True), (TIED, False), ({**LLAMA, "text_config": {"tie_word_embeddings": True}}, False),
                                        (LLAMA, True), ({**LLAMA, "tie_word_embeddings": None}, True)])
def test_a_lora_on_a_tied_output_layer_changes_the_embedding(tmp_path, model, copy):
    """マージした埋め込みとの普通の shape と同じ値になる。設定が無いときは、出力層のもとの重みの写しが埋め込みと同じなら分かる。"""
    base, fac = _tied_base(), {**_factors((O,)), **_head()}
    t = {**_names(fac), **({PRE + "lm_head.base_layer.weight": base[EMB]} if copy else {})}
    ra = _tied_run(tmp_path, t, model)
    out = dict(base)
    for m, (a, b) in fac.items():
        n = EMB if m == "lm_head" else m + ".weight"
        out[n] = (base[n].astype(np.float64) + b.astype(np.float64) @ a * 2).astype(np.float32)
    _same(ra, S.run_shape(str(tmp_path / "b"), _folder(tmp_path / "m", out, model=model)))
    r = ra["results"]
    assert r["adapter_delta"]["tied_output_layer"] == {"rule": sad.TIED_RULE, "examples": [{"adapter": "lm_head", "base": EMB}]}
    assert r["diff"]["counts"]["only_in_deriv"] == 0 and r["adapter_delta"]["unsupported"] == []
    assert r["adapter_delta"]["counts"]["full_tensors_identical"] == int(copy) and "renamed" not in r["adapter_delta"]
    decl = {**DECL, "changed": {"modules": [O]}, "keyset": {"allow_added": True}}
    assert _tied_run(tmp_path, t, model, decl=decl)["results"]["verdict"] == "fail"       # 埋め込みは宣言の範囲の外


@pytest.mark.parametrize("case", ["no setting", "false", "copy differs", "two embeddings", "shape", "other name", "text_config disagrees"])
def test_an_output_layer_that_cannot_be_placed_is_not_an_added_tensor(tmp_path, case):
    base, fac, model = _tied_base(), {**_factors((O,)), **_head()}, TIED
    extra = {}
    if case == "no setting":
        model = LLAMA
    elif case == "false":
        model, extra = {**TIED, "tie_word_embeddings": False}, {PRE + "lm_head.base_layer.weight": base[EMB]}
    elif case == "copy differs":
        model, extra = LLAMA, {PRE + "lm_head.base_layer.weight": base[EMB] + 1}
    elif case == "two embeddings":
        base["model.wte.weight"] = base[EMB]
    elif case == "shape":
        fac.update(_head(o=VOCAB + 1))
    elif case == "other name":
        fac["output"] = fac.pop("lm_head")
    else:
        model = {**TIED, "text_config": {"tie_word_embeddings": False}}
    name = "output" if case == "other name" else "lm_head"
    b = _folder(tmp_path / "b", base, model=model)
    a = _folder(tmp_path / "a", {**_names(fac), **extra}, CONFIG)
    for keys, verdict in (({}, "fail"), ({"allow_added": True}, "fail")):
        r = S.run_shape(b, a, declaration={**DECL, "keyset": keys})["results"]
        assert r["verdict"] == verdict and [x["rule"] for x in r["declaration_check"]["rules"] if not x["ok"]][0] == "changed.unanalyzed"
        assert "tied_output_layer" not in r["adapter_delta"] and r["diff"]["counts"]["only_in_deriv"] == 0
        assert r["adapter_delta"]["unsupported"] == [{"kind": "part with no counterpart", "reason": sad._NO_COUNTERPART_REASON,
                                                      "count": 1, "examples": [name]}]
        row = next(x for x in r["rows"] if x["tensor"] == name)
        assert row["status"] == S.STATUS_SKIPPED_ADAPTER and row["role"]["module"] == name
        ch = next(x for x in r["changed"] if x["tensor"] == name)
        assert ch["in_base"] is False and ch["dtype"] is None and ch["shape"] is None
        va = r["claim_limits"]["values_analyzed"]
        assert (va["n_changed_tensors"], va["n_changed_tensors_analyzed"], va["n_changed_tensors_not_analyzed"]) == (3, 2, 1)
    # 解析していない変更を許しても、宣言した範囲の外なら fail
    d = {**DECL, "keyset": {"allow_added": True}, "changed": {"modules": [O], "allow_unanalyzed": True}}
    dc = S.run_shape(b, a, declaration=d)["results"]["declaration_check"]
    assert "changed.modules" in [x["rule"] for x in dc["rules"] if not x["ok"]]


def test_a_copy_that_differs_on_a_tied_output_layer(tmp_path):
    t = {**_names({**_factors((O,)), **_head()}), PRE + "lm_head.base_layer.weight": _tied_base()[EMB] + 1}
    r = _tied_run(tmp_path, t)["results"]
    assert [(u["kind"], u["count"]) for u in r["adapter_delta"]["unsupported"]] == [("several adapters", 1)]
    assert next(x for x in r["rows"] if x["tensor"] == EMB)["status"] == S.STATUS_SKIPPED_ADAPTER
    assert r["adapter_delta"]["counts"]["lora_modules_computed"] == 2


def test_a_square_tied_output_layer_is_not_in_doubt(tmp_path):
    """埋め込みは [語彙, 幅] なので、語彙と幅が同じでも向きは決まっている。"""
    base = {EMB: np.eye(H, dtype=np.float32), "model.norm.weight": np.ones(H, np.float32)}
    p = _plan(tmp_path, base, _names(_head(o=H)), {**CONFIG, "fan_in_fan_out": True}, {"tie_word_embeddings": True})
    assert p["targets"][EMB]["transpose"] is False and "direction_not_confirmed" not in p["record"]


@pytest.mark.parametrize("cfg,arch,task,extra", [
    ({"modules_to_save": ["embed_tokens"]}, True, "CAUSAL_LM", True), ({"modules_to_save": ["model.embed_tokens"]}, True, None, True),
    ({"modules_to_save": ["embed_tokens"], "ensure_weight_tying": True}, True, "CAUSAL_LM", False),
    ({"modules_to_save": ["embed_tokens"]}, False, None, False), ({"modules_to_save": ["embed_tokens"]}, True, "SEQ_CLS", False),
    ({"modules_to_save": ["tokens"]}, True, None, False), ({"modules_to_save": "embed_tokens"}, True, None, False), ({}, True, None, False)])
def test_replacing_a_tied_embedding_adds_an_output_layer(tmp_path, capsys, cfg, arch, task, extra):
    base = _tied_base()
    t = {**_names(_factors((O,))), PRE + EMB: base[EMB] * 2}
    cfg = {**CONFIG, "task_type": task, **cfg}
    r = _tied_run(tmp_path, t, TIED if arch else {**TIED, "architectures": [3, "LlamaModel"]}, cfg)["results"]
    assert r["diff"]["keyset"]["only_in_deriv"] == ["lm_head.weight"] * extra
    assert r["adapter_delta"].get("separate_output_layer") == (
        {"rule": sad.SEPARATE_HEAD_RULE, "tensor": "lm_head.weight"} if extra else None)
    # 出力層の重みが原盤にあれば、足さない。アダプタ自身の出力層は 1 回だけ数える
    p = _plan(tmp_path / "x", {**base, "lm_head.weight": base[EMB]}, t, cfg, TIED)
    assert p["added"] == []
    if extra:
        p = _plan(tmp_path / "y", base, {**t, PRE + "lm_head.weight": base[EMB]},
                  {**cfg, "modules_to_save": ["embed_tokens", "lm_head"]}, TIED)
        assert p["added"] == [PRE + "lm_head.weight"]
        p = _plan(tmp_path / "z", base, {**t, **_names(_head())}, cfg, TIED)       # 出力層には LoRA、埋め込みは置き換え
        assert p["added"] == ["lm_head.weight"] and [u[0] for u in p["unsupported"]] == ["several adapters"]
        for lang, want in (("ja", "加わるテンソルに数えた: lm_head.weight"), ("en", "counted as an added tensor: lm_head.weight")):
            cli.main(["--lang", lang, "shape", str(tmp_path / "b"), str(tmp_path / "a"), "-o", str(tmp_path / "o.json")])
            assert want in capsys.readouterr().out


def test_the_tied_embedding_saved_under_the_name_of_the_output_layer(tmp_path):
    """共有する埋め込みを両方の名前で保存したアダプタ (語彙を変えていない) は、テンソルを足さない。"""
    base, lora = _tied_base(), _names(_factors((O,)))
    new = base[EMB] * 2
    for i, (emb, head, cfg, added, same) in enumerate((
            (base[EMB], base[EMB], {}, 0, 2), (new, new, {"ensure_weight_tying": True, "modules_to_save": ["embed_tokens"]}, 0, 0),
            (base[EMB], new, {}, 1, 1), (base[EMB], base[EMB], {"modules_to_save": ["lm_head"]}, 1, 1))):
        p = _plan(tmp_path / str(i), base, {**lora, PRE + EMB: emb, PRE + "lm_head.weight": head}, {**CONFIG, **cfg}, TIED)
        assert len(p["added"]) == added and p["record"]["counts"]["full_tensors_identical"] == same, i
        assert p["record"]["unmatched"]["count"] == added and p["unsupported"] == []
    p = _plan(tmp_path / "n", base, {**lora, PRE + "lm_head.weight": base[EMB]}, None, LLAMA)       # 共有が分からない
    assert p["added"] == [PRE + "lm_head.weight"]


# --- 計算できない部品は、原盤に相手があるかによらず、追加されたテンソルとして許さない

@pytest.mark.parametrize("name,cfg,label", [
    ("model.layers.0.input_layernorm.ln_tuning_layers.weight", {"peft_type": "LN_TUNING"}, None),
    ("x.y.lora_magnitude_vector", {"use_dora": True}, "x.y"), ("x.y.ia3_l", {"peft_type": "IA3"}, "x.y"),
    ("x.y.lora_A.weight", {}, "x.y"), ("x.y.base_layer.weight", {}, None), ("x.y.new_lora_thing.weight", {}, None),
    ("x.y.scale", {}, None), ("x.y.weight", {"peft_type": "HIRA"}, None)])
def test_a_part_without_a_counterpart_fails_a_declaration(tmp_path, name, cfg, label):
    t = {**_names(_factors((O,)) if not cfg else {}), PRE + "model.norm.weight": np.full(H, 2.0, np.float32),
         PRE + "score.weight": np.ones((2, H), np.float32), PRE + name: np.ones(H, np.float32)}
    d = {**DECL, "keyset": {"allow_added": True}}
    r = _run(tmp_path, t, {**CONFIG, "modules_to_save": ["norm", "score"], **cfg}, decl=d)["results"]
    assert "changed.unanalyzed" in [x["rule"] for x in r["declaration_check"]["rules"] if not x["ok"]] and r["verdict"] == "fail"
    assert (label or name) in [x["tensor"] for x in r["rows"] if x["status"] == S.STATUS_SKIPPED_ADAPTER]
    assert r["diff"]["keyset"]["only_in_deriv"] == [PRE + "score.weight"]


def test_whole_tensors_are_added_tensors(tmp_path):
    for extra in ("score.weight", "score.bias"):
        t = {**_names(_factors((O,))), PRE + extra: np.ones(H, np.float32)}
        for add, verdict in ((True, "pass"), (False, "fail")):
            assert _run(tmp_path, t, decl={**DECL, "keyset": {"allow_added": add}})["results"]["verdict"] == verdict


def test_a_limited_run_and_parts_without_a_counterpart(tmp_path):
    t = {**_names(_factors((O,), layers=(0,))), PRE + "x.y.lora_A.weight": np.ones((3, H), np.float32)}
    n = f"model.layers.0.{O}.weight"
    seen = []
    for only, rows, verdict in (([n], [n], "partial"), ([n, "x.y"], [n, "x.y"], "fail"), (["x.y"], ["x.y"], "fail")):
        r = _run(tmp_path, t, decl=DECL, only=only, on_row=lambda i, k, row: seen.append((i, k)))["results"]
        assert [x["tensor"] for x in r["rows"]] == rows and r["verdict"] == verdict
        assert r["claim_limits"]["values_analyzed"]["n_changed_tensors"] == 2
    assert seen == [(1, 1), (1, 2), (2, 2), (1, 1)]


def test_shared_tensors_are_not_a_module(tmp_path):
    """層に付かない共有のテンソルは、それを使う層の部品として数える。層の部品が無ければ、テンソルの名前を出す。"""
    v = {"base_model.vera_A": np.ones((4, H), np.float32), "base_model.vera_B": np.ones((H, 4), np.float32)}
    one = {f"{PRE}model.layers.0.{O}.vera_lambda_b": np.ones(4, np.float32)}
    cfg = {"peft_type": "VERA"}
    p = _plan(tmp_path, _base(), {**v, **one}, cfg)
    assert p["unsupported"] == [("VeRA", f"model.layers.0.{O}", "VeRA is not supported")] and p["orphans"] == {}
    assert p["record"]["unmatched"]["examples"] == sorted(v)
    p = _plan(tmp_path / "2", _base(), v, cfg)
    assert p["unsupported"] == [("VeRA", "base_model.vera_A", "VeRA is not supported")] and list(p["orphans"]) == ["base_model.vera_A"]


# --- 正方の重みの向き: 確かめたものと、確かめていないもの

def test_the_direction_of_a_known_structure(tmp_path):
    k = sad._known_transposed
    assert [k(m, {"model_type": "gpt2"}) for m in ("h.0.attn.c_proj", "h.0.mlp.c_fc", "lm_head")] == [True, True, False]
    assert k("a.o_proj", LLAMA) is False and k("a.c_proj", LLAMA) is False
    for c in ({}, {"model_type": "other"}, {"model_type": 3}, {"model_type": ["gpt2"]}, {**LLAMA, "auto_map": {"AutoModel": "x"}}):
        assert k("a.c_proj", c) is None
    sq = sad._square_transposed
    assert sq("a.k", {}, True, False) == (False, True) and sq("a.k", {"k": {False}}, True, False) == (False, True)
    assert sq("a.k", {"k": {True}}, True, False) == (None, False) and sq("a.k", {"k": {False, True}}, True, True) == (None, False)
    assert sq("a.k", {"k": {True}}, False) == (True, False) and sq("a.k", {"j": {False}}, False) == (False, False)
    assert sq("a.k", {"j": {True}}, False) == (None, False)


def test_a_direction_that_was_not_confirmed_is_said_and_never_passes(tmp_path, capsys):
    base, fac = _conv1d(wide=()), {SQ: _pair(H, H, 5)}
    cfg = {**CONFIG, "fan_in_fan_out": True}
    a = _folder(tmp_path / "a", _names(fac), cfg)
    b, g = _folder(tmp_path / "b", base, model=OTHER), _folder(tmp_path / "g", base, model={"model_type": "gpt2"})
    x, y = (S.run_shape(d, a)["results"] for d in (b, g))
    assert x["adapter_delta"].pop("direction_not_confirmed") == {"count": 1, "rule": sad.UNCONFIRMED_RULE, "examples": [SQ + ".weight"]}
    assert x["rows"][0]["adapter"].pop("direction_confirmed") is False and x["rows"] == y["rows"]
    assert x["adapter_delta"] == y["adapter_delta"]
    q = x["rows"][0]["direction"]["components"][0]["q"]
    sign = "negative" if q < 0 else "positive"
    other = "positive" if q < 0 else "negative"
    base_decl = {k: v for k, v in DECL.items() if k != "per_tensor"}
    n_rules = 0
    for sec, keys in sad.DIRECTION_RULES:
        for key in keys:
            n_rules += 1
            val = {"q_sign": sign, "lambda_range": [-15, 15], "proj_cos_abs_min": 0.5, "row_norm_change_max": 0.9, "abs_cos_min": 0.9}[key]
            d = {**base_decl, "per_tensor": {"rank99_max": 3}}
            d[sec] = {**d.get(sec, {}), key: val}
            note = sad.direction_note(d, S.run_shape(b, a)["results"])
            assert note.startswith(f"{sad.DIRECTION_NOTE_HEAD}{sec}.{key} (1 square weight(s), e.g. {SQ}.weight;")
            assert sad.direction_note(d, y) is None
    assert [sec for sec, _ in sad.DIRECTION_RULES] == ["per_tensor", "per_component", "cross_layer"]
    assert n_rules == 8 and sad.direction_note(None, x) is None and sad.direction_note(DECL, x) is None
    for sec, prov, want, verdict in (("per_component", "independent", sign, "not_judged"), ("per_tensor", "self_measured", sign, "not_judged"),
                                     ("per_component", "independent", other, "fail")):
        d = {**base_decl, "per_tensor": {"rank99_max": 3}, "provenance": prov}
        if prov != "independent":
            d.pop("provenance_source")
        d[sec] = {**d.get(sec, {}), "q_sign": want}
        r = S.run_shape(b, a, declaration=d)["results"]
        dc = r["declaration_check"]
        assert r["verdict"] == verdict
        where = [dc["not_judged_reason"]] if verdict == "not_judged" else dc["verdict_notes"]
        assert sum(str(w).startswith(sad.DIRECTION_NOTE_HEAD) for w in where) == 1
        assert S.run_shape(g, a, declaration=d)["results"]["verdict"] == {"not_judged": "pass" if prov == "independent" else
                                                                          "consistent_with_self_measurement"}.get(verdict, verdict)
    assert S.run_shape(b, a, declaration=DECL)["results"]["verdict"] == "pass"        # 向きによらない規則だけ
    got = _screens(tmp_path, capsys, b, a)
    for lang, want in (("ja", f"向きを確かめていない正方の重み: 1 個、例 {SQ}.weight"),
                       ("en", f"Square weights whose direction was not confirmed: 1, e.g. {SQ}.weight")):
        assert want in got[lang][0] and want in got[lang][2]["weights_comparison"]["statement"]
    assert "確かめていない正方" not in _screens(tmp_path, capsys, g, a)["ja"][0]


def test_the_notes_on_the_rules_in_japanese(tmp_path):
    d = {**DECL, "per_tensor": {"rank99_max": 3, "floor_ratio_max": 2.0}, "per_component": {"proj_cos_abs_min": 0.5}}
    r = {"rows": [{"parent": "a.weight", "adapter": {"direction_confirmed": False}}, {"parent": "b.weight"}]}
    n = sad.direction_note(d, r)
    ja = reporting.note_text(n + sad.OTHER_REASON + sad.not_applicable_note([{"rule": "per_tensor.floor_ratio_max"}]))
    assert ja.startswith("向きを確かめていない層の値を使う規則: per_component.proj_cos_abs_min (正方の重み 1 個、例 a.weight。")
    assert "ほかの理由: アダプタでは照合できない規則: per_tensor.floor_ratio_max" in ja
    assert "ほかの理由" not in reporting.note_text(n) and reporting.note_text(n, "en") == n


def test_the_merged_report_names_adapters_in_subfolders(tmp_path, capsys):
    b = _folder(tmp_path / "b", _base())
    a = _folder(tmp_path / "a", _names(_factors((O,))), CONFIG)
    n = _folder(tmp_path / "n", {"prompt_embeddings": np.ones(H, np.float32)}, {"peft_type": "PROMPT_TUNING"})
    for root in (a, n):
        assert "adapters_in_subfolders" not in json.dumps(_screens(tmp_path, capsys, b, root)["ja"][2])
        os.makedirs(os.path.join(root, "second"))
        open(os.path.join(root, "second", "adapter_config.json"), "w").close()
        got = _screens(tmp_path, capsys, b, root)
        for lang, want in (("ja", "下のフォルダのアダプタ 1 個は読んでいない (second)"),
                           ("en", "Adapters in subfolders were not read: 1 (second)")):
            assert want in got[lang][0] and want in got[lang][2]["weights_comparison"]["statement"]


def test_the_tables_of_known_structures():
    """向きの分かる構造の表。transformers があれば、その実装が Conv1D を使わないことも確かめる。"""
    assert sad._CONV1D_LEAVES == {"gpt2": {"c_attn", "c_proj", "c_fc", "q_attn"}}
    assert sorted(sad._LINEAR_TYPES) == (
        "bloom cohere cohere2 deepseek_v2 deepseek_v3 ernie4_5 exaone4 falcon gemma gemma2 gemma3 gemma3_text gemma4 gemma4_text glm "
        "glm4 glm4_moe gpt_neox gpt_oss granite helium llama ministral mistral mixtral mpt nemotron olmo olmo2 olmo3 opt phi phi3 qwen2 "
        "qwen2_moe qwen3 qwen3_moe seed_oss smollm3 stablelm starcoder2").split()
    assert sad._LM_ARCHITECTURE.pattern == "CausalLM|LMHead|ConditionalGeneration"
    assert sad._NOT_LM_TASKS == ("SEQ_CLS", "TOKEN_CLS", "QUESTION_ANS", "FEATURE_EXTRACTION")
    spec = importlib.util.find_spec("transformers")
    if spec is None or not spec.origin:
        return
    for mt in sorted(sad._LINEAR_TYPES):
        m = mt.removesuffix("_text")
        path = os.path.join(os.path.dirname(spec.origin), "models", m, f"modeling_{m}.py")
        if os.path.exists(path):                # 版によって無い構造がある
            with open(path, encoding="utf-8") as fh:
                assert "Conv1D" not in fh.read(), mt


def test_an_output_layer_with_its_own_weight_is_not_tied(tmp_path):
    """設定が共有と言っていても、原盤に出力層の重みがあれば、それが相手。ほかの名前の写しは共有の根拠にしない。"""
    p = _plan(tmp_path, _base(), _names(_head()), None, TIED)
    assert list(p["targets"]) == ["lm_head.weight"] and "tied_output_layer" not in p["record"]
    p = _plan(tmp_path / "2", _tied_base(), {**_names(_head()), PRE + EMB: _tied_base()[EMB]}, None, LLAMA)
    assert list(p["orphans"]) == ["lm_head"] and p["unsupported"][0][0] == "part with no counterpart"


def test_at_most_five_output_layers_are_listed(tmp_path):
    p = _plan(tmp_path, _tied_base(), _names({f"m{i}.lm_head": _pair(VOCAB, H, i) for i in range(7)}), None, TIED)
    assert [x["adapter"] for x in p["record"]["tied_output_layer"]["examples"]] == [f"m{i}.lm_head" for i in range(5)]
    assert p["targets"][EMB]["what"] == "several adapters" and p["record"]["counts"]["lora_modules_computed"] == 0


def test_the_added_output_layer_with_several_names(tmp_path):
    base, cfg = {**_tied_base(), "model.wte.weight": np.ones((VOCAB, H), np.float32)}, {**CONFIG, "modules_to_save": ["embed_tokens"]}
    t = {**_names(_factors((O,))), PRE + EMB: base[EMB] * 2}
    model = {**TIED, "architectures": ["Other", "LlamaForCausalLM"]}
    p = _plan(tmp_path, base, t, cfg, model)
    assert p["added"] == ["lm_head.weight"]
    q = _plan(tmp_path / "2", _tied_base(), {**t, PRE + "lm_head.weight": base[EMB]}, CONFIG, TIED)
    assert q["added"] == [] and q["record"]["counts"]["full_tensors_compared"] == 2


def test_the_labels_of_parts_without_a_counterpart(tmp_path):
    t = {**_names(_factors((O,))), PRE + "x.scale": np.ones(H, np.float32), PRE + "y.lora_thing.bias": np.ones(H, np.float32)}
    p = _plan(tmp_path, _base(), t)
    assert p["unsupported"] == [("part with no counterpart", n, sad._NO_COUNTERPART_REASON) for n in ("y", "x.scale")]
    r = _run(tmp_path / "r", {**t, PRE + "x.0.y.bias.lora_z.scale": np.ones(H, np.float32),
                              PRE + "model.layers.3.mlp.up_proj.scale": np.ones(H, np.float32),
                              PRE + "model.layers.4.mlp.up_proj.lora_A.weight": np.ones((3, H), np.float32)})["results"]
    got = {c["tensor"]: (c["class"], c["role"]["module"], c["role"]["layer"]) for c in r["changed"] if c.get("in_base") is False}
    assert got == {"y": ("y", "y", None), "x.scale": ("x", "x.scale", None), "x.0.y.bias": ("y", "x.0.y", None),
                   "model.layers.3.mlp.up_proj.scale": ("up_proj", "mlp.up_proj.scale", 3),
                   "model.layers.4.mlp.up_proj": ("mlp", "mlp.up_proj", 4)}
    assert next(c for c in r["changed"] if c["tensor"].startswith("model.layers.4"))["role"]["role"] == "residual_read"


def test_a_replaced_square_weight_is_not_in_the_list_of_directions(tmp_path):
    base = {k.replace("h.0.", f"h.{i}."): v for i in range(7) for k, v in _conv1d(wide=()).items()}
    fac = {f"h.{i}.attn.c_proj": _pair(H, H, i) for i in range(7)}
    p = _plan(tmp_path, base, {**_names(fac), PRE + SQ + ".weight": np.ones((H, H), np.float32)})
    assert p["record"]["direction_not_confirmed"] == {"count": 6, "rule": sad.UNCONFIRMED_RULE,
                                                      "examples": [f"h.{i}.attn.c_proj.weight" for i in range(1, 6)]}


def test_the_lines_on_the_screen_for_tied_layers_and_directions(tmp_path, capsys):
    t = {**_names({**_factors((O,)), **_head()}), PRE + "x.y.lora_A.weight": np.ones((3, H), np.float32)}
    b, a = _folder(tmp_path / "b", _tied_base(), model=TIED), _folder(tmp_path / "a", t, CONFIG)
    got = _screens(tmp_path, capsys, b, a)
    assert "アダプタが変える原盤のテンソル: 3 本 (原盤 8 本のうち)" in got["ja"][0]
    assert f"出力層への差を埋め込みに足して調べた: lm_head -> {EMB}\n" in got["ja"][0]
    assert f"examined on the embedding: lm_head -> {EMB}\n" in got["en"][0]
    x = {"adapter_direction_not_confirmed": {"count": 4, "examples": ["a", "b", "c"]}, "adapters_in_subfolders": {"count": 1, "examples": ["s"]}}
    for lang, sep in (("ja", "。"), ("en", ". ")):
        assert reporting._adapter_notes_text(x, lang) == (sep + reporting.adapter_direction_text(4, "a, b, c", lang) + sep
                                                          + reporting.adapter_subfolder_text(1, "s", lang))
    assert reporting._adapter_notes_text({}, "en") == ""
    base = {k.replace("h.0.", f"h.{i}."): v for i in range(5) for k, v in _conv1d(wide=()).items()}
    fac = {f"h.{i}.attn.c_proj": _pair(H, H, i) for i in range(5)}
    got = _screens(tmp_path, capsys, _folder(tmp_path / "c", base, model=OTHER), _folder(tmp_path / "d", _names(fac), CONFIG))
    assert "加わる丸ごとのテンソル 0 本" in got["ja"][2]["weights_comparison"]["statement"]
    assert "full tensors it adds 0" in got["en"][2]["weights_comparison"]["statement"]
    three = ", ".join(f"h.{i}.attn.c_proj.weight" for i in range(3))
    for lang, want in (("ja", f"5 個、例 {three}。"), ("en", f"5, e.g. {three}. ")):
        assert want in got[lang][0] and want in got[lang][2]["weights_comparison"]["statement"]


def test_the_reason_after_the_rules_not_checked_in_japanese():
    n = sad.not_applicable_note([{"rule": "per_tensor.floor_ratio_max"}])
    assert "ほかの理由" not in reporting.note_text(n) and reporting.note_text(n + sad.OTHER_REASON + "zz").endswith("。ほかの理由: zz")
    assert reporting.note_text("zz") == "zz"
