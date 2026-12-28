"""量子化の静的整合検査 (quantstatic) の単体テスト。合成の小さな重みだけを使う (数秒〜十数秒)。

- FP8 (E4M3 / E5M2) の復号が形式の定義から決まる値と一致する。高速な丸めが格子探索の参照実装と一致する。
- 自前で量子化した対は合格 (0.5 ステップ超が 0)。FP8 はブロック単位のスケール。
- 1 テンソルに小さな書き換えを入れた合成例を検出する。
- 低ランクの差し込み (要素ごとには量子化誤差より小さい) をスペクトル指標で検出する。
- FP8 の形式を判定できない / 根拠が食い違う / スケールが無い場合の推定。
- GGUF (Q8_0): 自前量子化の対はバイト照合で再現、1 バイトの書き換えを検出、HF 名 → GGUF 名の対応
  (llama の q / k の並べ替えを含む)。
- レポートは 2 回の実行でバイト一致。宣言があれば pass / fail、無ければ not_judged。
- 活性化のスケールとどの重みも使わないスケールの所見 (2 種) と、allow_activation_scales・allow_unmatched の規則。
- GGUF のメタデータ (tokens、chat template) の比較。
- FP8 の再量子化の候補: 符号の作り方 x / s と x * (1 / s)、F32 のスケールの幅、BF16 の演算で作る組 (条件・試す順・記録・
  ほかの書き換えは再現しないこと)。
"""
import filecmp
import json
import os

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from kbi.core import determinism
from kbi.core import io_safetensors as io
from kbi.core import io_ext as iox

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi.checks.quantstatic import run_quantstatic  # noqa: E402
from kbi.checks import quantstatic as QS  # noqa: E402
from kbi.checks import files as kfiles  # noqa: E402
from kbi.core import io_gguf as ig  # noqa: E402
from kbi.core import io_gguf_ext as ige  # noqa: E402

E4M3 = io.FP8_FORMATS["e4m3"]
E5M2 = io.FP8_FORMATS["e5m2"]


# --------------------------------------------------------------------------- FP8 decode

E4M3_KNOWN = {0x00: 0.0, 0x01: 2.0 ** -9, 0x07: 7 * 2.0 ** -9, 0x08: 2.0 ** -6, 0x38: 1.0,
              0x39: 1.125, 0x3F: 1.875, 0x40: 2.0, 0x7E: 448.0, 0xB8: -1.0, 0xFE: -448.0,
              0x80: -0.0}
E5M2_KNOWN = {0x00: 0.0, 0x01: 2.0 ** -16, 0x03: 3 * 2.0 ** -16, 0x04: 2.0 ** -14, 0x3C: 1.0,
              0x3D: 1.25, 0x40: 2.0, 0x7B: 57344.0, 0x7C: np.inf, 0xFC: -np.inf, 0xBC: -1.0}


def test_fp8_decode_known_values():
    t4 = io.float_table(E4M3)
    for c, v in E4M3_KNOWN.items():
        assert t4[c] == v and np.signbit(t4[c]) == np.signbit(v), hex(c)
    assert np.isnan(t4[0x7F]) and np.isnan(t4[0xFF])
    assert np.isfinite(t4[[c for c in range(256) if c not in (0x7F, 0xFF)]]).all()
    t5 = io.float_table(E5M2)
    for c, v in E5M2_KNOWN.items():
        assert t5[c] == v, hex(c)
    assert all(np.isnan(t5[c]) for c in (0x7D, 0x7E, 0x7F, 0xFD, 0xFE, 0xFF))
    assert iox.float_format_max(E4M3) == 448.0 and iox.float_format_max(E5M2) == 57344.0


def test_fp8_decode_matches_torch_if_available():
    torch = pytest.importorskip("torch")
    codes = torch.arange(256, dtype=torch.uint8)
    for f, dt in (("e4m3", torch.float8_e4m3fn), ("e5m2", torch.float8_e5m2)):
        ref = codes.view(dt).to(torch.float64).numpy()
        mine = io.float_table(io.FP8_FORMATS[f])
        same = (ref == mine) | (np.isnan(ref) & np.isnan(mine))
        assert same.all(), f


def test_load_tensor_reads_f8(tmp_path):
    codes = np.array(sorted(E4M3_KNOWN), dtype=np.uint8).reshape(2, -1)
    write_safetensors(str(tmp_path / "m" / "model.safetensors"), {"w": codes},
                      dtypes={"w": "F8_E4M3"})
    ix = io.ShardIndex.from_dir(str(tmp_path / "m"))
    v = io.load_tensor(ix["w"]).ravel()
    assert v.dtype == np.float32
    assert [float(x) for x in v] == [E4M3_KNOWN[c] for c in sorted(E4M3_KNOWN)]


@pytest.mark.parametrize("fmt", [E4M3, E5M2, iox.HALF_FORMATS["f16"]])
def test_fast_rounding_matches_reference(fmt):
    rng = np.random.default_rng(0)
    fm = iox.float_format_max(fmt)
    grid = iox.float_grid(fmt)[0]
    t = np.concatenate([rng.standard_normal(200_000) * fm / 4,
                        rng.standard_normal(100_000) * 2.0 ** (-fmt.bias),
                        rng.uniform(-1.2 * fm, 1.2 * fm, 100_000),
                        grid, (grid[1:] + grid[:-1]) / 2, [0.0, -0.0, 1e-30, -1e-30]])
    for tt in (t, t.astype(np.float32).astype(np.float64)):
        v1, c1 = iox.round_to_format(tt, fmt)
        v2, c2 = iox._round_reference(tt, fmt)
        assert (c1 == c2).all() and (v1 == v2).all()
    # 同距離は最近接偶数: E4M3 で 1.0625 は 1.0 と 1.125 の中点 → 1.0 (符号 0x38)
    if fmt is E4M3:
        _, c = iox.round_to_format(np.array([1.0625, 1.1875, 1000.0, -1e-9]), fmt)
        assert list(c) == [0x38, 0x3A, 0x7E, 0x80]


# --------------------------------------------------------------------------- synthetic FP8 pairs

BLOCK = 32


def fp8_quantize(X, fmt, block=BLOCK, exact=True):
    """自前の FP8 ブロック量子化。exact=True は float64 の x / s から最近接 (理想の量子化器)、
    False は実装でよくある float32 の x / s。スケールは float32 (amax / 最大値)。"""
    m, n = X.shape
    fmax = np.float32(iox.float_format_max(fmt))
    A = np.abs(X).reshape(m // block, block, n // block, block).max(axis=(1, 3)).astype(np.float32)
    s = (A / fmax).astype(np.float32)
    full = np.repeat(np.repeat(s, block, 0), block, 1)
    t = X.astype(np.float64) / full.astype(np.float64) if exact else (X / full).astype(np.float32)
    _, c = iox.round_to_format(t, fmt)
    return c.astype(np.uint8).reshape(m, n), s


def make_fp8_pair(tmp_path, fmt_name="e4m3", tamper=None, lowrank=0.0, seed=0,
                  config_fmt="same", dtype=None, with_scale=True, exact=True,
                  scale_dtype="F32"):
    rng = np.random.default_rng(seed)
    fmt = io.FP8_FORMATS[fmt_name]
    full = {}
    for L in range(3):
        full[f"model.layers.{L}.mlp.down_proj.weight"] = bf16_round(
            rng.standard_normal((128, 256)).astype(np.float32) * 0.02)
        full[f"model.layers.{L}.input_layernorm.weight"] = bf16_round(
            1 + 0.1 * rng.standard_normal(128).astype(np.float32))
    full["model.embed_tokens.weight"] = bf16_round(rng.standard_normal((64, 128)).astype(np.float32))
    q, qdt = {}, {}
    for k, v in full.items():
        if k.endswith("down_proj.weight"):
            X = v
            if lowrank and k.startswith("model.layers.1."):
                # 要素ごとには小さい (ブロック内の量子化ステップの数 % 程度) が、行列としてはランク 1
                u = rng.standard_normal(X.shape[0])
                w = rng.standard_normal(X.shape[1])
                X = (X + lowrank * np.abs(X).mean() * np.outer(np.sign(u), np.sign(w))).astype(np.float32)
            c, s = fp8_quantize(X, fmt, exact=exact)
            if tamper and k == tamper[0]:
                c = c.copy()
                for (i, j, dc) in tamper[1]:
                    c[i, j] = (int(c[i, j]) + dc) & 0xFF
            q[k] = c
            qdt[k] = dtype or ("F8_E4M3" if fmt_name == "e4m3" else "F8_E5M2")
            if with_scale:
                sk = k[:-len("weight")] + "weight_scale_inv"
                q[sk] = s if scale_dtype == "F32" else bf16_round(s)
                qdt[sk] = scale_dtype
        else:
            q[k] = v
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    qc = {"quant_method": "fp8", "activation_scheme": "dynamic",
          "weight_block_size": [BLOCK, BLOCK]}
    if config_fmt == "same":
        qc["fmt"] = fmt_name
    elif config_fmt:
        qc["fmt"] = config_fmt
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": qc}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


def _row(rep, name):
    return next(r for r in rep["results"]["rows"] if r["tensor"] == name)


@pytest.mark.parametrize("fmt_name", ["e4m3", "e5m2"])
def test_own_fp8_pair_has_no_over_half_elements(tmp_path, fmt_name):
    f, q = make_fp8_pair(tmp_path, fmt_name)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    assert res["verdict"] == "not_judged"
    agg = res["summary"]["aggregate"]
    assert agg["n_elements"] == 3 * 128 * 256
    assert agg["n_over_half"] == 0 and agg["n_over_one"] == 0 and agg["n_code_mismatch"] == 0
    assert agg["max_dev_steps"] <= 0.5
    assert res["counts"]["matched"] == 7 and res["counts"]["quant_scale_tensors"] == 3
    assert res["counts"]["unmatched_full"] == 0 and res["counts"]["unmatched_quant"] == 0
    assert res["summary"]["unquantized"] == {"count": 4, "n_identical": 4, "n_differ": 0,
                                             "differ": []}
    assert res["fp8"]["format_used"] == {fmt_name: 3}
    assert res["fp8"]["format_status"] == {"determined": 3}
    for r in res["rows"]:
        if r["kind"] == "fp8":
            # 格納スケール由来の比は恒等的に 1 / 0。判定に使う比 (x だけから決めたスケール) も 1 の前後
            assert r["spectral"]["ratio_stored_scale"] == pytest.approx(1.0)
            assert r["spectral"]["excess_ratio_stored_scale"] == 0.0
            assert 0.95 < r["spectral"]["ratio"] < 1.05
            b = r["stats"]["blocks"]
            assert b["unit"] == "scale_block" and b["n_blocks"] == (128 // BLOCK) * (256 // BLOCK)
            assert b["step_ratio"]["min"] == pytest.approx(1.0, abs=1e-6)
            assert b["step_ratio"]["max"] == pytest.approx(1.0, abs=1e-6)
            assert b["clipped_per_block"]["max"] == 0
            assert 0.0 < b["block_rel_error"]["max"] < 0.15        # E5M2 は仮数 2 ビット
            assert 0.0 < r["stats"]["tensor_rel_error"] < 0.1
            assert r["scheme"]["scale"]["kind"] == "block"
            assert r["scheme"]["scale"]["block"] == [BLOCK, BLOCK]
    # 理想の量子化器 (float64) は float32 の規則では一部の同距離で再現しないことがあるので、ここでは見ない


def test_float32_quantizer_is_reproduced_bytewise(tmp_path):
    f, q = make_fp8_pair(tmp_path, "e4m3", exact=False)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    assert res["summary"]["requant"]["n_attempted"] == 3
    assert res["summary"]["requant"]["n_reproduced"] == 3
    r = _row(rep, "model.layers.0.mlp.down_proj.weight")
    assert r["requant"]["reproduced_by"] == ["amax_div_fmax:div"]
    assert res["summary"]["aggregate"]["n_over_half_unexplained"] == 0
    assert res["summary"]["aggregate"]["n_over_one"] == 0


def test_bf16_scale_storage_is_explained_by_rounding(tmp_path):
    # スケールを bf16 で格納 (符号は丸める前のスケールで決める) → 0.5 超は出うるがスケール丸めで説明できる
    f, q = make_fp8_pair(tmp_path, "e4m3", exact=False, scale_dtype="BF16")
    agg = run_quantstatic(f, q)["results"]["summary"]["aggregate"]
    assert agg["n_over_half"] > 0
    assert agg["n_over_half_unexplained"] == 0 and agg["n_over_one"] == 0


# --------------------------------------------------------------------------- FP8: 符号の作り方 x / s と x * (1 / s)

# 合成の値 (どれも BF16 で表せる)。ブロックの最大値 A のもとで、float32 の x / s と x * (1 / s) の符号が食い違う x:
# A_DIV と X_DIV は s = A / 448 (amax_div_fmax) で、A_MUL と X_MUL は s = A * (1 / 448) (amax_mul_inv_fmax) で食い違う。
# どちらの A でも 2 つのスケールの規則の float32 の値は違う。X_DIV2 は A_DIV のもとで X_DIV と別の食い違う x
A_DIV, X_DIV, X_DIV2 = 1.625, 1.21875, 0.609375
A_MUL, X_MUL = 1.1875, 1.811981201171875e-05


def _fp8_scale(A, rule):
    A = np.float32(A)
    return np.float32(A / np.float32(448.0)) if rule == "amax_div_fmax" else np.float32(A * np.float32(1 / 448.0))


def _fp8_codes(x, s, op):
    """この合成専用の符号の作り方 (float32)。op: "div" = x / s、"mul_recip" = x * (1 / s)。"""
    x = np.asarray(x, np.float32)
    t = x / np.float32(s) if op == "div" else x * (np.float32(1) / np.float32(s))
    _, c = iox.round_to_format(np.asarray(t, np.float32), E4M3)
    return np.asarray(c, np.uint8)


def _fp8_rule_block(A, discr, rule, op, rng, mixed=None):
    """32 × 32 のブロック 1 つ: [0, 0] = A (最大値)、[1, 1] (と [2, 2]) = 食い違う x、ほかは |x| < 0.1 の乱数 (食い違わない値)。
    rule / op で符号とスケールを作る。mixed = (i, j, op2): その要素だけ別の作り方 op2 の符号にする。"""
    X = bf16_round((rng.standard_normal((BLOCK, BLOCK)) * 0.02).clip(-0.09, 0.09).astype(np.float32))
    s = _fp8_scale(A, rule)
    X[_fp8_codes(X, s, "div") != _fp8_codes(X, s, "mul_recip")] = 0     # 乱数の側には食い違う要素を置かない
    X[0, 0] = A
    for k, v in enumerate(discr):
        X[1 + k, 1 + k] = v
    C = _fp8_codes(X, s, op)
    if mixed:
        i, j, op2 = mixed
        C[i, j] = _fp8_codes(X[i:i + 1, j], s, op2)[0]
    return X, C, s


def _make_rule_pair(tmp_path, specs):
    """specs: 名前 → (A, 食い違う x の並び, スケールの規則, 符号の作り方, mixed[, edit])。1 テンソル = 1 ブロック。
    edit(C, s) → (C, s): 作ったあとの符号・スケールの書き換え。"""
    rng = np.random.default_rng(7)
    full, q, qdt = {}, {}, {}
    for name, (A, discr, rule, op, mixed, *edit) in specs.items():
        X, C, s = _fp8_rule_block(A, discr, rule, op, rng, mixed)
        if edit:
            C, s = edit[0](C, s)
        k = f"model.layers.0.mlp.{name}.weight"
        full[k] = X
        q[k], qdt[k] = C, "F8_E4M3"
        q[k[:-len("weight")] + "weight_scale_inv"] = np.array([[s]], np.float32)
        qdt[k[:-len("weight")] + "weight_scale_inv"] = "F32"
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [BLOCK, BLOCK]}}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


def test_fp8_synthetic_values_discriminate_code_ops():
    """前提の確認: 合成の値で 2 つの符号の作り方が本当に食い違い、2 つのスケールの規則の値も違う。"""
    for A, xs, rule in ((A_DIV, (X_DIV, X_DIV2), "amax_div_fmax"), (A_MUL, (X_MUL,), "amax_mul_inv_fmax")):
        assert _fp8_scale(A, "amax_div_fmax") != _fp8_scale(A, "amax_mul_inv_fmax")
        s = _fp8_scale(A, rule)
        for x in xs:
            assert bf16_round(np.array([x], np.float32))[0] == x
            assert _fp8_codes(x, s, "div") != _fp8_codes(x, s, "mul_recip")


def test_fp8_requant_records_code_op(tmp_path):
    """x / s と x * (1 / s) のどちらで作った FP8 も再現し、どちらで再現したか (スケールの規則との組) が残る。
    x / s で再現するものは、スケールの規則の名前に接尾辞 :div が付く。"""
    specs = {"div_div": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "div", None),
             "div_mul": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "mul_recip", None),
             "inv_div": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "div", None),
             "inv_mul": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "mul_recip", None)}
    f, q = _make_rule_pair(tmp_path, specs)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    want = {"div_div": "amax_div_fmax:div", "div_mul": "amax_div_fmax:mul_recip",
            "inv_div": "amax_mul_inv_fmax:div", "inv_mul": "amax_mul_inv_fmax:mul_recip"}
    order = ["amax_div_fmax:div", "amax_mul_inv_fmax:div", "amax_div_fmax:mul_recip", "amax_mul_inv_fmax:mul_recip",
             "amax_div_fmax_bf16:div_bf16", "amax_div_fmax_pow2ceil:div", "amax_div_fmax_pow2ceil:mul_recip"]
    for name, tag in want.items():
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        assert rq["reproduced"] is True and rq["reproduced_by"] == [tag], name
        assert list(rq["rules"]) == order
        i = order.index(tag)
        for t in order[:i]:                        # 前の規則は試して再現しなかった
            assert rq["rules"][t]["reproduced"] is False
        st, op = tag.split(":")
        paired = f"{st}:mul_recip" if op == "div" else None
        for t in order[i + 1:]:                    # 後の規則は試していない (x / s で再現したら同じスケールの x * (1 / s) だけ確かめる)
            if t == paired:
                assert rq["rules"][t]["checked_after_reproduction"] is True and rq["rules"][t]["reproduced"] is False
            else:
                assert rq["rules"][t]["evaluated"] is False
        assert rq["code_ops_reproducing"] == [op]
        # 同じスケールの規則で符号の作り方だけ違う組は、食い違う要素の数だけ符号が合わない
        other = f"{st}:{'div' if op == 'mul_recip' else 'mul_recip'}"
        if other in rq["rules"] and "code_bytes_match" in rq["rules"][other]:
            n_discr = len(specs[name][1])
            assert rq["rules"][other]["code_bytes_match"] == rq["n_codes"] - n_discr
    s = res["fp8"]["requant"]
    assert s["n_attempted"] == 4 and s["n_reproduced"] == 4
    assert s["reproduced_by"] == {t: 1 for t in sorted(want.values())}
    assert s["reproduced_by_code_op"] == {"div": 2, "mul_recip": 2} and s["code_op_mixed"] is True
    mixed = [n for n in rep["notes"] if n.startswith("FP8: in this input some tensors were reproduced")]
    assert len(mixed) == 1
    assert ("in float32, under every scale rule" in mixed[0]
            and "the rule amax_div_fmax_bf16:div_bf16 is tried only on tensors that no float32 rule reproduces, so "
                "these counts do not say whether it would also reproduce them" in mixed[0])
    p = rep["params"]["fp8"]
    assert list(p["requant_rules"]) == order and p["beyond_scale_rounding_u"]["F32"] == 2.0 ** -22
    # 再現したテンソルの境の要素は、F32 のスケールの幅 (2^-22) で説明できる
    assert res["summary"]["aggregate"]["n_over_half_unexplained"] == 0
    assert res["summary"]["aggregate"]["n_code_mismatch_unexplained"] == 0


def test_fp8_requant_single_code_op_has_no_mixed_note(tmp_path):
    """食い違う要素の無いテンソル (どちらの作り方でも再現する) は either に数え、作り方が混ざったとはしない。"""
    f, q = _make_rule_pair(tmp_path, {"a": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "mul_recip", None),
                                      "b": (A_DIV, (X_DIV,), "amax_div_fmax", "mul_recip", None),
                                      "c": (A_MUL, (), "amax_mul_inv_fmax", "mul_recip", None)})
    rep = run_quantstatic(f, q)
    rq = _row(rep, "model.layers.0.mlp.c.weight")["requant"]
    assert rq["reproduced_by"] == ["amax_mul_inv_fmax:div"]          # x / s を先に試すので記録はこちら
    assert rq["code_ops_reproducing"] == ["div", "mul_recip"]
    assert rq["rules"]["amax_mul_inv_fmax:mul_recip"]["reproduced"] is True
    s = rep["results"]["fp8"]["requant"]
    assert s["reproduced_by_code_op"] == {"either": 1, "mul_recip": 2} and s["code_op_mixed"] is False
    assert not any(n.startswith("FP8: in this input") for n in rep["notes"])


def _fp8_bump_code(C, s):
    C = C.copy()
    C[5, 7] = (int(C[5, 7]) + 1) & 0xFF         # 食い違わない要素の符号を 1 つずらす
    return C, s


def _fp8_bump_scale(C, s):
    return C, np.nextafter(np.float32(s), np.float32(np.inf))     # スケールだけ 1 ulp 大きく


def test_fp8_requant_other_rewrites_still_not_reproduced(tmp_path):
    """どちらの作り方でもない書き換えは今までどおり再現しない: 要素ごとに作り方を混ぜたもの (規則はテンソルに 1 つ)、
    食い違わない要素の符号を 1 つずらしたもの、スケールだけ 1 ulp ずらしたもの。"""
    specs = {"mixed": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "div", (2, 2, "mul_recip")),
             "mixed2": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "mul_recip", (1, 1, "div")),
             "bumped": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "mul_recip", None, _fp8_bump_code),
             "scaled": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "mul_recip", None, _fp8_bump_scale)}
    f, q = _make_rule_pair(tmp_path, specs)
    rep = run_quantstatic(f, q)
    for name in specs:
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        assert rq["reproduced"] is False and rq["reproduced_by"] == [], name
        # 7 組とも試して再現しない (フル精度側は BF16、スケールは F32 なので BF16 の組も試す。最後の 2 つは 2 のべき乗の
        # スケールの組)
        assert len(rq["rules"]) == 7 and all(r.get("evaluated", True) for r in rq["rules"].values())
        assert not any(r["reproduced"] for r in rq["rules"].values())
        assert rq["stored_scale_code_bytes_match"] is not None
    # 格納済みスケールでの符号の一致数は x / s で数える: ずらした符号 1 つと、x / s と x * (1 / s) が食い違う 1 つが合わない
    rq = _row(rep, "model.layers.0.mlp.bumped.weight")["requant"]
    assert rq["stored_scale_code_bytes_match"] == rq["n_codes"] - 2
    # 混ぜたものは、どちらの作り方でも符号がちょうど 1 つ合わない (スケールは合う)
    for name in ("mixed", "mixed2"):
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        for op in ("div", "mul_recip"):
            r = rq["rules"][f"amax_div_fmax:{op}"]
            assert r["scale_bytes_match"] == rq["n_scales"] and r["code_bytes_match"] == rq["n_codes"] - 1
    s = rep["results"]["fp8"]["requant"]
    assert s["n_attempted"] == 4 and s["n_reproduced"] == 0 and s["reproduced_by"] == {}
    assert rep["results"]["summary"]["requant"]["n_not_reproduced"] == 4
    # 宣言の既定 (require_requant_reproduced) では fail
    rep2 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1",
                                              "quantstatic": {"max_n_over_half_unexplained": 0}})
    assert rep2["results"]["verdict"] == "fail"
    assert "require_requant_reproduced" in [x["rule"] for x in rep2["results"]["declaration_check"]["rules"]
                                            if not x["ok"]]


def _make_border_pair(tmp_path, ms, scale_dtype="F32"):
    """F32 のスケールの幅の境の合成: テンソル m ごとに [0, 0] の x = 1.0625 (E4M3 の 1 と 1.125 の中点)、
    スケール s = 1 - m * 2^-24 (F32)。t = x / s は中点より相対で約 m * 2^-24 だけ上で、最近接は 1.125。格納の
    符号は 1 (0x38、半ステップ + 約 m * 2^-24 * |t| の誤差)。ほかの要素は 0。"""
    full, q, qdt = {}, {}, {}
    for m in ms:
        k = f"model.layers.0.mlp.border_{m}.weight"
        X = np.zeros((BLOCK, BLOCK), np.float32)
        X[0, 0] = 1.0625
        C = np.zeros((BLOCK, BLOCK), np.uint8)
        C[0, 0] = 0x38
        full[k] = X
        q[k], qdt[k] = C, "F8_E4M3"
        q[k[:-len("weight")] + "weight_scale_inv"] = np.array([[np.float32(1.0 - m * 2.0 ** -24)]], np.float32)
        qdt[k[:-len("weight")] + "weight_scale_inv"] = scale_dtype
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [BLOCK, BLOCK]}}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


def test_fp8_f32_scale_width_border(tmp_path):
    """F32 のスケールの幅 2^-22 の境の両側: 0.5 ステップを超える分が 0.75 * 2^-22 * |t| (m = 3) なら説明でき、
    1.25 * 2^-22 * |t| (m = 5) なら説明できない。m = 2, 3 は 2^-24 の幅では説明できない (説明できるのは F32 のスケールの幅が 2^-22 だから)。"""
    f, q = _make_border_pair(tmp_path, (2, 3, 5))
    rep = run_quantstatic(f, q)
    for m, beyond in ((2, 0), (3, 0), (5, 1)):
        st = _row(rep, f"model.layers.0.mlp.border_{m}.weight")["stats"]
        assert st["n_over_half"] == 1 and st["n_code_mismatch"] == 1, m
        assert st["n_over_half_beyond_scale_rounding"] == beyond, m
        assert st["n_over_half_unexplained"] == beyond, m
        assert st["n_code_mismatch_unexplained"] == beyond, m


def test_fp8_f32_scale_width_is_fp8_only(monkeypatch):
    """幅 2^-22 は FP8 の F32 のスケールだけ: 共通の表 (UNIT_ROUNDOFF) の F32 は 2^-24、NVFP4 の値は 2^-22。"""
    from kbi.checks.quantformats import fp8 as qfp8, measure as qm, nvfp4 as qn
    assert qm.UNIT_ROUNDOFF["F32"] == 2.0 ** -24 and qn.SCALE_U == 2.0 ** -22
    assert qfp8._fp8_scale_u("F32") == 2.0 ** -22
    for dt in ("BF16", "F16", "F64"):
        assert qfp8._fp8_scale_u(dt) == qm.UNIT_ROUNDOFF[dt]


def test_fp8_f32_scale_width_bound_matches_docs():
    """説明に書いた上限の数字と式を結ぶ: 幅 2^-22 で説明できる 0.5 ステップの超過は u·|t| / step 以下。0.5 ステップを
    超える要素の |t| / step は、格納の値 q と t の側の間隔 step から、0 から離れる側で (|q| + 0.5·step) / step
    (+ u·|t| / step) 以下、0 に近づく側で (|q| - 0.5·step) / step 未満 (最大値の外側は範囲の外で数えない)。これが
    E4M3 で 16、E5M2 で 8 より小さいので、説明の数字は u·16・u·8。"""
    from kbi.checks.quantformats import fp8 as qfp8
    for name, bound, text in (("e4m3", 16, "3.8e-6"), ("e5m2", 8, "1.9e-6")):
        F = io.FP8_FORMATS[name]
        up, dn = iox.code_step_tables(F)
        vals = iox.float_table(F)
        fin = np.isfinite(vals) & np.isfinite(up) & np.isfinite(dn)
        v, u_, d_ = vals[fin], up[fin], dn[fin]
        fmax = iox.float_format_max(F)
        away = np.where(v >= 0, u_, d_)            # 0 から離れる側の間隔 (正は上、負は下)
        near = np.where(v >= 0, d_, u_)            # 0 に近づく側の間隔
        r_away = ((np.abs(v) + 0.5 * away) / away)[np.abs(v) < fmax]
        r_near = (np.abs(v) - 0.5 * near) / near
        r = max(r_away.max(), r_near.max()) + qfp8.SCALE_U_F32 * bound
        assert r < bound == 2 ** (F.mbits + 1), (name, r)
        assert f"{qfp8.SCALE_U_F32 * bound:.1e}".replace("e-06", "e-6") == text
        assert f"{text} ステップ" in " ".join(qfp8.__doc__.split()), name


def _fp8_bf16_pair(tmp_path, specs):
    """scale が BF16 の合成。specs: 名前 → (A, 食い違う x の並び)。量子化器は 1 つ: scale = amax * (1 / 448)、
    符号 = x * (1 / scale) (どちらも float32)、格納の scale はそれを BF16 に丸めたもの。乱数の要素は 4 つの組で同じ
    符号になるものだけ残す。"""
    rng = np.random.default_rng(3)
    full, q, qdt = {}, {}, {}
    for name, (A, discr) in specs.items():
        sd, si = _fp8_scale(A, "amax_div_fmax"), _fp8_scale(A, "amax_mul_inv_fmax")
        X = bf16_round((rng.standard_normal((BLOCK, BLOCK)) * 0.02).clip(-0.09, 0.09).astype(np.float32))
        c = _fp8_codes(X, si, "mul_recip")
        X[(c != _fp8_codes(X, si, "div")) | (c != _fp8_codes(X, sd, "div")) | (c != _fp8_codes(X, sd, "mul_recip"))] = 0
        X[0, 0] = A
        for k, v in enumerate(discr):
            X[1 + k, 1 + k] = v
        k = f"model.layers.0.mlp.{name}.weight"
        full[k] = X
        q[k], qdt[k] = _fp8_codes(X, si, "mul_recip"), "F8_E4M3"
        q[k[:-len("weight")] + "weight_scale_inv"] = bf16_round(np.array([[si]], np.float32))
        qdt[k[:-len("weight")] + "weight_scale_inv"] = "BF16"
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [BLOCK, BLOCK]}}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


# BF16 のスケールで 2 つのスケールの規則の float32 の値が違い、BF16 では同じになる amax と、その下で食い違う x
A_B1, X_B1 = 1.640625, 1.7881393432617188e-05            # x * (1 / si) と x / sd が同じで、x * (1 / sd) とは違う
A_B2, X_B2 = 1.9375, (8.869171142578125e-05, 2.956390380859375e-05)   # x * (1 / si) が x / sd とも x / si とも違う


def test_fp8_requant_bf16_scale_single_quantizer_not_mixed(tmp_path):
    """scale が BF16 のとき、1 つの量子化器 (amax * (1 / 448)、x * (1 / s)) で作った 2 本で「作り方が混ざった」と
    言わない。1 本目は amax / 448 の x / s で再現する (スケールのバイトが同じ) が、x * (1 / s) でも、スケールのバイトが
    全部合うもう 1 つの規則で再現するので either に数える。"""
    for A, xs, bit in ((A_B1, (X_B1,), "b1"), (A_B2, X_B2, "b2")):          # 前提の確認
        sd, si = _fp8_scale(A, "amax_div_fmax"), _fp8_scale(A, "amax_mul_inv_fmax")
        assert sd != si and bf16_round(np.array([sd]))[0] == bf16_round(np.array([si]))[0]
        for x in xs:
            assert bf16_round(np.array([x], np.float32))[0] == x
            c = _fp8_codes(x, si, "mul_recip")
            if bit == "b1":
                assert c == _fp8_codes(x, sd, "div") and c != _fp8_codes(x, sd, "mul_recip")
        if bit == "b2":                            # 1 つ目の x は x / sd と、2 つ目の x は x / si と食い違う
            assert _fp8_codes(xs[0], si, "mul_recip") != _fp8_codes(xs[0], sd, "div")
            assert _fp8_codes(xs[1], si, "mul_recip") != _fp8_codes(xs[1], si, "div")
    f, q = _fp8_bf16_pair(tmp_path, {"b1": (A_B1, (X_B1,)), "b2": (A_B2, X_B2)})
    rep = run_quantstatic(f, q)
    rq = _row(rep, "model.layers.0.mlp.b1.weight")["requant"]
    assert rq["reproduced_by"] == ["amax_div_fmax:div"]
    assert rq["code_ops_reproducing"] == ["div", "mul_recip"]
    r = rq["rules"]
    assert r["amax_div_fmax:mul_recip"]["checked_after_reproduction"] is True
    assert r["amax_div_fmax:mul_recip"]["reproduced"] is False
    assert r["amax_mul_inv_fmax:mul_recip"]["checked_after_reproduction"] is True
    assert r["amax_mul_inv_fmax:mul_recip"]["reproduced"] is True
    assert r["amax_mul_inv_fmax:div"]["evaluated"] is False
    rq2 = _row(rep, "model.layers.0.mlp.b2.weight")["requant"]
    assert rq2["reproduced"] is True and rq2["code_ops_reproducing"] == ["mul_recip"]
    assert rq2["reproduced_by"][0].endswith(":mul_recip")
    s = rep["results"]["fp8"]["requant"]
    assert s["reproduced_by_code_op"] == {"either": 1, "mul_recip": 1} and s["code_op_mixed"] is False
    assert not any(n.startswith("FP8: in this input") for n in rep["notes"])


def test_fp8_beyond_scale_rounding_text_only_for_fp8():
    """params.beyond_scale_rounding の文は FP8 の行がある入力だけ変わる (F32 のスケールの 2^-22 を言う)。"""
    from kbi.checks import quantstatic as qs
    old = qs._beyond_scale_rounding_text([{"kind": "affine"}, {"kind": "nvfp4"}])
    assert old.endswith("0 for K-quants; scale dtype for FP8)")
    new = qs._beyond_scale_rounding_text([{"kind": "affine"}, {"kind": "fp8"}])
    assert "2^-22 for F32 scales" in new and "params.fp8.beyond_scale_rounding_u" in new
    assert old.split("; 0 for K-quants;")[0] == new.split("; 0 for K-quants;")[0]


# --------------------------------------------------------------------------- FP8: BF16 の演算で作る量子化器

BF16_RULE = "amax_div_fmax_bf16:div_bf16"
F32_RULES = ["amax_div_fmax:div", "amax_mul_inv_fmax:div", "amax_div_fmax:mul_recip", "amax_mul_inv_fmax:mul_recip"]
# 2 のべき乗のスケールの組 (BF16 の組のあと、最後に試す)
POW2_RULES = ["amax_div_fmax_pow2ceil:div", "amax_div_fmax_pow2ceil:mul_recip"]


def _bf16_quant(X, fmt=E4M3, B=BLOCK):
    """この合成専用の BF16 の量子化器: スケール = bf16(float32(amax) / 最大値)、符号 = 形式(bf16(float32(x / スケール)))。
    スケールが 0 のブロックの符号は 0。"""
    fmax = np.float32(iox.float_format_max(fmt))
    m, n = X.shape
    A = np.abs(X).reshape(m // B, B, n // B, B).max(axis=(1, 3)).astype(np.float32)
    s = bf16_round((A / fmax).astype(np.float32))
    g = np.repeat(np.repeat(s, B, 0), B, 1)
    safe = np.where(g == 0, np.float32(1), g).astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        t = np.where(g == 0, np.float32(0), bf16_round((X / safe).astype(np.float32)))
    _, c = iox.round_to_format(np.asarray(t, np.float32), fmt)
    return np.asarray(c, np.uint8).reshape(m, n), s


def _f32_div_codes(X, s, fmt=E4M3, B=BLOCK):
    g = np.repeat(np.repeat(np.asarray(s, np.float32), B, 0), B, 1)
    _, c = iox.round_to_format((X / np.where(g == 0, 1, g)).astype(np.float32), fmt)
    return np.asarray(c, np.uint8).reshape(X.shape)


def _make_bf16_pair(tmp_path, specs, fmt="e4m3", full_dtype="BF16"):
    """specs: 名前 → (X, scale_dtype[, edit])。X は BF16 で表せる値 (行・列とも BLOCK の倍数)。符号は _bf16_quant。
    edit(C, s) → (C, s): 作ったあとの書き換え。フル精度側は full_dtype で書く。"""
    F = io.FP8_FORMATS[fmt]
    full, fdt, q, qdt = {}, {}, {}, {}
    for name, (X, sdt, *edit) in specs.items():
        C, s = _bf16_quant(X, F)
        if edit:
            C, s = edit[0](C, s)
        k = f"model.layers.0.mlp.{name}.weight"
        full[k], fdt[k] = X, full_dtype
        q[k], qdt[k] = C, "F8_E4M3" if fmt == "e4m3" else "F8_E5M2"
        q[k[:-len("weight")] + "weight_scale_inv"] = np.asarray(s, np.float32)
        qdt[k[:-len("weight")] + "weight_scale_inv"] = sdt
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full, dtypes=fdt)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": fmt, "weight_block_size": [BLOCK, BLOCK]}}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


def _bf16_X(seed, shape=(2 * BLOCK, 2 * BLOCK)):
    rng = np.random.default_rng(seed)
    return bf16_round((rng.standard_normal(shape) * 0.02).astype(np.float32))


def test_fp8_bf16_synthetic_values_discriminate():
    """前提の確認: 合成の BF16 の量子化器の符号は、float32 の x / s (どちらのスケールの規則でも) と食い違う要素を含み、
    F32 で格納したスケールのバイトは float32 の規則と食い違う。"""
    for fmt in (E4M3, E5M2):
        X = _bf16_X(11)
        C, s = _bf16_quant(X, fmt)
        fmax = np.float32(iox.float_format_max(fmt))
        A = np.abs(X).reshape(2, BLOCK, 2, BLOCK).max(axis=(1, 3)).astype(np.float32)
        for s32 in ((A / fmax).astype(np.float32), (A * np.float32(1 / float(fmax))).astype(np.float32)):
            assert (_f32_div_codes(X, s32, fmt) != C).sum() > 0
            assert (s32 != s).any()


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_fp8_requant_bf16_rule_reproduces_and_is_recorded(tmp_path, fmt):
    """BF16 の演算で作った FP8 (スケール F32・BF16) は、float32 の 4 組を試して再現せず、最後の BF16 の組で再現する。
    記録 (reproduced_by・code_ops_reproducing・results.fp8.requant・params.fp8) と、宣言の再量子化の規則を満たすこと。"""
    specs = {"bf_f32": (_bf16_X(1), "F32"), "bf_bf16": (_bf16_X(2), "BF16")}
    f, q = _make_bf16_pair(tmp_path, specs, fmt)
    rep = run_quantstatic(f, q)
    for name in specs:
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        assert rq["reproduced"] is True and rq["reproduced_by"] == [BF16_RULE], name
        assert list(rq["rules"]) == F32_RULES + [BF16_RULE] + POW2_RULES
        for t in F32_RULES:
            assert rq["rules"][t]["reproduced"] is False and "checked_after_reproduction" not in rq["rules"][t]
        for t in POW2_RULES:                       # BF16 の組で再現したので、あとの組は試さない
            assert rq["rules"][t]["evaluated"] is False
        assert rq["rules"][BF16_RULE]["scale_bytes_match"] == rq["n_scales"]
        assert rq["rules"][BF16_RULE]["code_bytes_match"] == rq["n_codes"]
        assert rq["code_ops_reproducing"] == ["div_bf16"]
        assert rq["stored_scale_code_bytes_match"] is None
    s = rep["results"]["fp8"]["requant"]
    assert s["n_attempted"] == 2 and s["n_reproduced"] == 2
    assert s["reproduced_by"] == {BF16_RULE: 2}
    assert s["reproduced_by_code_op"] == {"div_bf16": 2} and s["code_op_mixed"] is False
    assert not any(n.startswith("FP8: in this input") for n in rep["notes"])
    p = rep["params"]["fp8"]
    assert list(p["requant_rules"]) == F32_RULES + [BF16_RULE] + POW2_RULES
    assert "only when the full-precision tensor is BF16" in p["requant_rules"][BF16_RULE]
    assert p["requant_rule_conditions"][BF16_RULE]["full_dtype"] == ["BF16"]
    assert p["requant_rule_conditions"][BF16_RULE]["scale_dtype"] == ["BF16", "F32"]
    assert BF16_RULE in p["requant_order"]
    rep2 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1", "quantstatic": {"max_n_over_one": 0}})
    rr = {x["rule"]: x["ok"] for x in rep2["results"]["declaration_check"]["rules"]}
    assert rr["require_requant_reproduced"] is True


def test_fp8_requant_bf16_rule_with_f32_quantizers_and_mix(tmp_path):
    """float32 の量子化器で作ったテンソルの reproduced_by は今までどおり (BF16 の組は試さない)。BF16 の組で再現した
    テンソルと float32 の x / s だけで再現したテンソルが同じ入力にあっても、「作り方が混ざった」とは言わない (その
    判定は float32 の 2 つの作り方の間だけ)。"""
    f, q = _make_rule_pair(tmp_path, {"div_div": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "div", None)})
    import shutil
    fb, qb = _make_bf16_pair(tmp_path / "b", {"bf": (_bf16_X(3), "F32")})
    # 2 つの合成を 1 つの入力にまとめる (フル精度側はどちらも BF16)
    from kbi.core.io_safetensors import ShardIndex
    full, fdt, qq, qdt = {}, {}, {}, {}
    for src, dst, dts in ((f, full, fdt), (fb, full, fdt), (q, qq, qdt), (qb, qq, qdt)):
        ix = ShardIndex.from_dir(src)
        for n in ix.names():
            info = ix[n]
            dst[n] = (np.asarray(io.load_raw(info)).reshape(info.shape) if info.dtype.startswith("F8")
                      else io.load_tensor(info))
            dts[n] = info.dtype
    out = tmp_path / "m"
    write_safetensors(str(out / "full" / "model.safetensors"), full, dtypes=fdt)
    write_safetensors(str(out / "quant" / "model.safetensors"), qq, dtypes=qdt)
    shutil.copy(os.path.join(q, "config.json"), out / "quant" / "config.json")
    rep = run_quantstatic(str(out / "full"), str(out / "quant"))
    rq = _row(rep, "model.layers.0.mlp.div_div.weight")["requant"]
    assert rq["reproduced_by"] == ["amax_div_fmax:div"] and rq["code_ops_reproducing"] == ["div"]
    assert rq["rules"][BF16_RULE] == {"scale": rq["rules"][BF16_RULE]["scale"], "codes": rq["rules"][BF16_RULE]["codes"],
                                      "evaluated": False, "reason": "an earlier rule already reproduced the bytes"}
    rq = _row(rep, "model.layers.0.mlp.bf.weight")["requant"]
    assert rq["reproduced_by"] == [BF16_RULE]
    s = rep["results"]["fp8"]["requant"]
    assert s["reproduced_by_code_op"] == {"div": 1, "div_bf16": 1} and s["code_op_mixed"] is False
    assert not any(n.startswith("FP8: in this input") for n in rep["notes"])


def _bf16_bump_code(C, s):
    C = C.copy()
    C[3, 4] = (int(C[3, 4]) + 1) & 0xFF
    return C, s


def _bf16_bump_scale(C, s):
    s = np.asarray(s, np.float32).copy()
    s[0, 0] = np.nextafter(s[0, 0], np.float32(np.inf))
    return C, s


def _bf16_mix_one(X):
    """BF16 の符号のうち、float32 の x / s と食い違う要素を 1 つだけ float32 の x / s の符号にする (要素ごとに作り方を
    混ぜる)。"""
    def edit(C, s):
        c32 = _f32_div_codes(X, s)
        i, j = np.argwhere(c32 != C)[0]
        C = C.copy()
        C[i, j] = c32[i, j]
        return C, s
    return edit


def test_fp8_requant_bf16_rule_other_rewrites_not_reproduced(tmp_path):
    """BF16 の量子化器の出力を書き換えたものは、7 組のどれでも再現しない: 符号を 1 つずらす、F32 のスケールを 1 ulp
    ずらす、float32 の x / s と食い違う要素を 1 つだけ float32 の符号にする。宣言の既定では fail。"""
    X3 = _bf16_X(23)
    specs = {"bumped": (_bf16_X(21), "F32", _bf16_bump_code), "scaled": (_bf16_X(22), "F32", _bf16_bump_scale),
             "mixed": (X3, "F32", _bf16_mix_one(X3))}
    f, q = _make_bf16_pair(tmp_path, specs)
    rep = run_quantstatic(f, q)
    for name in specs:
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        assert rq["reproduced"] is False and rq["reproduced_by"] == [], name
        # 7 組 (float32 の 4 組・BF16 の組・2 のべき乗のスケールの 2 組) とも試して再現しない
        assert len(rq["rules"]) == 7 and all(r.get("evaluated", True) for r in rq["rules"].values()), name
        assert not any(r["reproduced"] for r in rq["rules"].values()), name
        assert "code_ops_reproducing" not in rq
    r = _row(rep, "model.layers.0.mlp.mixed.weight")["requant"]["rules"][BF16_RULE]
    assert r["scale_bytes_match"] == 4
    assert r["code_bytes_match"] == 4 * BLOCK * BLOCK - 1
    rep2 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1", "quantstatic": {"max_n_over_one": 0}})
    assert rep2["results"]["verdict"] == "fail"
    assert "require_requant_reproduced" in [x["rule"] for x in rep2["results"]["declaration_check"]["rules"]
                                            if not x["ok"]]


@pytest.mark.parametrize("case", ["full_f32", "full_f16", "scale_f16"])
def test_fp8_requant_bf16_rule_not_tried_outside_its_condition(tmp_path, case):
    """条件の外 (フル精度側が BF16 でない、スケールが BF16・F32 でない) では BF16 の組を試さず、理由を残す。BF16 の
    量子化器の出力でも再現しない (fail 側)。"""
    full_dtype = {"full_f32": "F32", "full_f16": "F16"}.get(case, "BF16")
    sdt = "F16" if case == "scale_f16" else "F32"
    f, q = _make_bf16_pair(tmp_path, {"t": (_bf16_X(31), sdt)}, full_dtype=full_dtype)
    rep = run_quantstatic(f, q)
    row = _row(rep, "model.layers.0.mlp.t.weight")
    assert row["full_dtype"] == full_dtype
    rq = row["requant"]
    assert rq["reproduced"] is False
    r = rq["rules"][BF16_RULE]
    assert r["evaluated"] is False and r["reason"].startswith("not tried: tried only when the full-precision tensor")
    assert f"full-precision tensor {full_dtype}, scale {sdt}" in r["reason"]
    assert all(rq["rules"][t].get("evaluated", True) for t in F32_RULES)


def test_fp8_requant_bf16_rule_direct_call_condition_and_nonfinite():
    """fp8_requant を直に呼ぶ: full_dtype を渡さなければ BF16 の組は試さない。x に NaN があっても例外にならず、
    再現しない (実行ではフル精度側に有限でない値のある行は比べない)。"""
    from kbi.checks.quantformats import fp8 as qfp8
    from kbi.core.io_safetensors import ShardIndex
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        import pathlib
        X = _bf16_X(41)
        f, q = _make_bf16_pair(pathlib.Path(d), {"t": (X, "F32")})
        ix = ShardIndex.from_dir(q)
        k = "model.layers.0.mlp.t.weight"
        res = iox.resolve_fp8(ix, k, json.load(open(os.path.join(q, "config.json"))))
        codes = io.load_raw(ix[k])
        out = qfp8.fp8_requant(X, codes, E4M3, res, ix)
        assert out["reproduced"] is False and out["rules"][BF16_RULE]["evaluated"] is False
        out = qfp8.fp8_requant(X, codes, E4M3, res, ix, full_dtype="BF16")
        assert out["reproduced_by"] == [BF16_RULE]
        Xn = X.copy()
        Xn[5, 5] = np.nan
        out = qfp8.fp8_requant(Xn, codes, E4M3, res, ix, full_dtype="BF16")
        assert out["reproduced"] is False
    assert np.isnan(qfp8._round_bf16(np.array([np.nan], np.float32)))[0]
    big = np.array([np.finfo(np.float32).max, -np.inf, np.inf], np.float32)
    assert np.isposinf(qfp8._round_bf16(big)[0]) and list(qfp8._round_bf16(big)[1:]) == [-np.inf, np.inf]


def test_fp8_requant_bf16_rule_zero_scale_block_and_nonfinite_full(tmp_path):
    """スケールが 0 のブロック (全要素 0) を含むテンソルも BF16 の組で再現する (符号は 0)。フル精度側に NaN・inf が
    あるテンソルは比べず、再量子化もしない (理由つきの未対応)。"""
    Xz = _bf16_X(51)
    Xz[:BLOCK, :BLOCK] = 0
    Xn, Xi = _bf16_X(52), _bf16_X(53)
    Xn[1, 2] = np.nan
    Xi[3, 4] = np.inf
    f, q = _make_bf16_pair(tmp_path, {"zero": (Xz, "F32"), "nan": (Xn, "F32"), "inf": (Xi, "BF16")})
    rep = run_quantstatic(f, q)
    rq = _row(rep, "model.layers.0.mlp.zero.weight")["requant"]
    assert rq["reproduced_by"] == [BF16_RULE]
    for name in ("nan", "inf"):
        r = _row(rep, f"model.layers.0.mlp.{name}.weight")
        assert r["kind"] == "unsupported" and "full_side_nonfinite" in r and "requant" not in r


# --------------------------------------------------------------------------- FP8: BF16 の組で再現した F32 のスケールの幅

DECL_MIN = {"kbi_declaration": "0.1", "quantstatic": {"max_n_over_one": 0}}
WIDTH_KEYS = ("n_over_half_beyond_scale_rounding", "n_over_half_unexplained", "n_code_mismatch_unexplained")
SAME_KEYS = ("n_over_half", "frac_over_half", "max_dev_steps", "n_code_mismatch", "n_over_one", "n_elements")


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_fp8_bf16_rule_width_on_reproduced_f32_scales(tmp_path, fmt):
    """BF16 の組で全バイトを再現した F32 のスケールの行は、説明できない数が 0 になり、F32 の幅での数が
    stats.bf16_rule_width に残る。置き換えた数は BF16 の幅で数え直した値と同じで、n_over_half などは変わらない。
    再量子化をしない実行では幅は F32 のまま。"""
    specs = {"bf_f32": (_bf16_X(1), "F32"), "bf_bf16": (_bf16_X(2), "BF16")}
    f, q = _make_bf16_pair(tmp_path, specs, fmt)
    rep = run_quantstatic(f, q)
    rep0 = run_quantstatic(f, q, requant=False)
    k = "model.layers.0.mlp.bf_f32.weight"
    s, s0 = _row(rep, k)["stats"], _row(rep0, k)["stats"]
    assert s0["n_over_half_unexplained"] > 0 and "bf16_rule_width" not in s0       # 前提: F32 の幅では説明できない
    assert s["n_over_half_unexplained"] == 0 and s["n_code_mismatch_unexplained"] == 0
    w = s["bf16_rule_width"]
    assert w["u"] == 2.0 ** -8 and w["u_without"] == 2.0 ** -22 and w["reproduced_by"] == BF16_RULE
    assert (w["u_log2"], w["u_without_log2"]) == (-8, -22)
    for key in WIDTH_KEYS:
        assert w[f"{key}_at_u_without"] == s0[key], key
    for key in SAME_KEYS:
        assert s[key] == s0[key], key
    assert {x: v for x, v in s.items() if x not in WIDTH_KEYS + ("bf16_rule_width",)} == \
        {x: v for x, v in s0.items() if x not in WIDTH_KEYS}
    assert {x: s[x] for x in WIDTH_KEYS} == _counts_at_bf16_width(f, q, "bf_f32", fmt)
    # スケールが BF16 の行は前から 2^-8 の幅で、変わらない
    kb = "model.layers.0.mlp.bf_bf16.weight"
    assert _row(rep, kb)["stats"] == _row(rep0, kb)["stats"] and _row(rep, kb)["stats"]["n_over_half_unexplained"] == 0
    agg = rep["results"]["summary"]["aggregate"]
    assert agg["n_over_half_unexplained"] == 0 and agg["n_code_mismatch_unexplained"] == 0
    assert rep0["results"]["summary"]["aggregate"]["n_over_half_unexplained"] == s0["n_over_half_unexplained"]
    p = rep["params"]["fp8"]["beyond_scale_rounding_u"]
    assert p["F32"] == 2.0 ** -22 and p["F32_reproduced_by_bf16_rule"] == 2.0 ** -8
    assert p["note"].endswith("this input has such tensors (results.rows[].stats.bf16_rule_width)")
    assert "only after the bytes are reproduced" in p["note"] and "on the tensors counted with u = 2^-8" in p["note"]
    note = [n for n in rep["notes"] if n.startswith("FP8: 1 tensor(s) with F32 scales")]
    assert len(note) == 1 and f"the {s0['n_over_half_unexplained']} over-half element(s)" in note[0]
    # 再量子化をしない実行: 幅は F32 のまま。規則の文は同じで、末尾だけ「当たる行は無い」になる。注記は出ない
    p0 = rep0["params"]["fp8"]["beyond_scale_rounding_u"]
    assert p0["F32_reproduced_by_bf16_rule"] == 2.0 ** -8 and p0["F32"] == 2.0 ** -22
    assert p0["note"].endswith("this input has no such tensors, so its F32 scales are all counted with u = 2^-22")
    assert p0["note"].split("; this input has")[0] == p["note"].split("; this input has")[0]
    assert not any("with F32 scales had every scale" in n for n in rep0["notes"])
    assert not any(BF16_RULE in n for n in rep0["results"]["verdict_notes"])


def test_fp8_bf16_rule_width_not_applied_without_reproduction(tmp_path):
    """同じ作りの行で 1 要素だけ書き換えた (再現しない) 行は幅が広がらない。スケールを 1 ulp ずらした行、
    float32 の x / s と食い違う要素を 1 つだけ float32 の符号にした行も同じ。stats は再量子化をしない実行と同じ。"""
    X3 = _bf16_X(23)
    specs = {"bumped": (_bf16_X(21), "F32", _bf16_bump_code), "scaled": (_bf16_X(22), "F32", _bf16_bump_scale),
             "mixed": (X3, "F32", _bf16_mix_one(X3)), "clean": (_bf16_X(21), "F32")}
    f, q = _make_bf16_pair(tmp_path, specs)
    rep = run_quantstatic(f, q)
    rep0 = run_quantstatic(f, q, requant=False)
    for name in ("bumped", "scaled", "mixed"):
        k = f"model.layers.0.mlp.{name}.weight"
        r = _row(rep, k)
        assert r["requant"]["reproduced"] is False, name
        assert r["stats"] == _row(rep0, k)["stats"] and "bf16_rule_width" not in r["stats"], name
        assert r["stats"]["n_over_half_unexplained"] > 0, name
    # 書き換える前の同じテンソルは再現して幅が当たる (書き換えた 1 要素のほかは同じ値)
    c = _row(rep, "model.layers.0.mlp.clean.weight")["stats"]
    b = _row(rep, "model.layers.0.mlp.bumped.weight")["stats"]
    assert c["n_over_half_unexplained"] == 0 and c["bf16_rule_width"]["n_over_half_unexplained_at_u_without"] > 0
    assert b["n_over_half_unexplained"] >= c["bf16_rule_width"]["n_over_half_unexplained_at_u_without"]
    assert len(_bf16_width_rows_of(rep)) == 1
    rep2 = run_quantstatic(f, q, declaration=DECL_MIN)
    failed = [x["rule"] for x in rep2["results"]["declaration_check"]["rules"] if not x["ok"]]
    assert rep2["results"]["verdict"] == "fail" and "max_n_over_half_unexplained" in failed


def _bf16_width_rows_of(rep):
    return [r for r in rep["results"]["rows"] if "bf16_rule_width" in (r.get("stats") or {})]


def _counts_at_bf16_width(f, q, name, fmt="e4m3"):
    """行 name を、格納されたスケールで BF16 の幅 (u = 2^-8) として measure_grid で直に数えた 3 つの数。"""
    from kbi.checks.quantformats.measure import measure_grid
    from kbi.core.io_safetensors import ShardIndex
    k = f"model.layers.0.mlp.{name}.weight"
    X = np.asarray(io.load_tensor(ShardIndex.from_dir(f)[k]), np.float32)
    qi = ShardIndex.from_dir(q)
    C = io.load_raw(qi[k])
    s = np.asarray(io.load_tensor(qi[k[:-len("weight")] + "weight_scale_inv"]), np.float64)
    S = np.repeat(np.repeat(s, BLOCK, 0), BLOCK, 1)
    st = measure_grid(X, C, S, io.FP8_FORMATS[fmt], 2.0 ** -8, False)[0]
    return {x: st[x] for x in WIDTH_KEYS}


@pytest.mark.parametrize("fmt", ["e4m3"])
def test_fp8_bf16_rule_width_exponents_survive_the_written_report(tmp_path, fmt):
    """書き出したレポートは浮動小数を有効数字 10 桁に丸めるので u_without (2^-22) はちょうどの値で残らない。指数の欄
    u_log2・u_without_log2 から、使った幅をちょうど読める。"""
    specs = {"bf_f32": (_bf16_X(1), "F32")}
    f, q = _make_bf16_pair(tmp_path, specs, fmt)
    out = tmp_path / "r.json"
    determinism.write_report(str(out), run_quantstatic(f, q))
    w = _row(json.load(open(out)), "model.layers.0.mlp.bf_f32.weight")["stats"]["bf16_rule_width"]
    assert w["u_without"] != 2.0 ** -22                       # 丸まる (前提)
    assert 2.0 ** w["u_without_log2"] == 2.0 ** -22 and 2.0 ** w["u_log2"] == w["u"] == 2.0 ** -8


def test_fp8_bf16_rule_width_unit_uses_counted_values():
    """_apply_bf16_rule_width は、measure_grid が BF16 の幅で数えた値をそのまま 3 つの欄に入れ、元の値を
    stats.bf16_rule_width に残す。ほかの欄は変えない。BF16 の組だけで再現した F32 のスケールの行でなければ何もしない。"""
    from kbi.checks.quantformats import fp8 as qfp8
    base = {"n_over_half_beyond_scale_rounding": 11, "n_over_half_unexplained": 7, "n_code_mismatch_unexplained": 5,
            "n_over_half": 13, "n_over_half_at_range_limit": 2, "n_over_one": 1, "max_dev_steps": 0.75}
    alt = {"u": 2.0 ** -8, "n_over_half_beyond_scale_rounding": 3, "n_over_half_unexplained": 2,
           "n_code_mismatch_unexplained": 1}
    row = {"requant": {"reproduced_by": [BF16_RULE], "scale_dtype": "F32"}, "stats": dict(base)}
    qfp8._apply_bf16_rule_width(row, dict(alt))
    s = row["stats"]
    assert {x: s[x] for x in WIDTH_KEYS} == {x: alt[x] for x in WIDTH_KEYS}
    assert {x: v for x, v in s.items() if x not in WIDTH_KEYS + ("bf16_rule_width",)} == \
        {x: v for x, v in base.items() if x not in WIDTH_KEYS}
    w = s["bf16_rule_width"]
    assert {x: w[f"{x}_at_u_without"] for x in WIDTH_KEYS} == {x: base[x] for x in WIDTH_KEYS}
    assert w["u"] == 2.0 ** -8 and w["u_without"] == 2.0 ** -22 and w["reproduced_by"] == BF16_RULE
    assert (w["u_log2"], w["u_without_log2"]) == (-8, -22)
    for rq, a in (({"reproduced_by": [BF16_RULE], "scale_dtype": "BF16"}, alt),
                  ({"reproduced_by": [BF16_RULE, F32_RULES[0]], "scale_dtype": "F32"}, alt),
                  ({"reproduced_by": [F32_RULES[0]], "scale_dtype": "F32"}, alt),
                  ({"reproduced": False, "scale_dtype": "F32"}, alt),
                  ({"reproduced_by": [BF16_RULE], "scale_dtype": "F32"}, None)):
        row = {"requant": rq, "stats": dict(base)}
        qfp8._apply_bf16_rule_width(row, a)
        assert row["stats"] == base, rq


def test_fp8_bf16_rule_width_range_limit_row(tmp_path):
    """BF16 のスケールが非正規数に丸まって範囲の端で切り詰められる要素のある再現した行: 範囲の端の数は 0 でなく
    変わらない。置き換える 3 つの欄は BF16 の幅で数え直した値 (0.5 超の beyond_scale_rounding は 0 にならない) で、
    ほかの欄は再量子化をしない実行と同じ。"""
    X = _bf16_X(81)
    a = np.float32(448 * 3.4 * 2.0 ** -133)            # スケール a / 448 は BF16 の非正規数で、3 * 2^-133 に丸まる
    X[:BLOCK, :BLOCK] = bf16_round((X[:BLOCK, :BLOCK] / np.abs(X[:BLOCK, :BLOCK]).max() * a).astype(np.float32))
    X[0, 0] = bf16_round(np.array([a], np.float32))[0]
    f, q = _make_bf16_pair(tmp_path, {"t": (X, "F32")})
    rep = run_quantstatic(f, q)
    rep0 = run_quantstatic(f, q, requant=False)
    r, s0 = _row(rep, "model.layers.0.mlp.t.weight"), _row(rep0, "model.layers.0.mlp.t.weight")["stats"]
    s = r["stats"]
    assert r["requant"]["reproduced_by"] == [BF16_RULE]
    assert s["n_over_half_at_range_limit"] > 0 and s["n_over_half_at_range_limit"] == s0["n_over_half_at_range_limit"]
    assert {x: v for x, v in s.items() if x not in WIDTH_KEYS + ("bf16_rule_width",)} == \
        {x: v for x, v in s0.items() if x not in WIDTH_KEYS}
    assert {x: s[x] for x in WIDTH_KEYS} == _counts_at_bf16_width(f, q, "t")
    assert s["n_over_half_beyond_scale_rounding"] > 0 and s["n_over_half_unexplained"] == 0
    assert s["bf16_rule_width"]["n_over_half_beyond_scale_rounding_at_u_without"] == \
        s0["n_over_half_beyond_scale_rounding"] > s["n_over_half_beyond_scale_rounding"]
    # 注記の数は、F32 の幅で説明できなかった 0.5 超の数 (範囲の端の要素を含む beyond_scale_rounding の数ではない)
    kept = s0["n_over_half_unexplained"]
    assert kept != s0["n_over_half_beyond_scale_rounding"]
    assert any(n.startswith("FP8: 1 tensor(s) with F32 scales") and f"the {kept} over-half element(s)" in n
               for n in rep["notes"])


def test_fp8_bf16_rule_width_not_applied_to_float32_rule_rows(tmp_path):
    """float32 の組で再現した行 (F32 のスケール) は変わらない。当たる行の無い入力では、規則の文は末尾が「当たる行は
    無い」になり、注記は出ない。"""
    f, q = _make_rule_pair(tmp_path, {"div_div": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "div", None),
                                      "inv_mul": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "mul_recip", None)})
    rep = run_quantstatic(f, q)
    rep0 = run_quantstatic(f, q, requant=False)
    for r, r0 in zip(rep["results"]["rows"], rep0["results"]["rows"]):
        assert r.get("stats") == r0.get("stats")
        if r.get("kind") == "fp8":
            assert r["requant"]["reproduced_by"][0] != BF16_RULE and r["full_dtype"] == "BF16"
    assert not _bf16_width_rows_of(rep)
    p = rep["params"]["fp8"]["beyond_scale_rounding_u"]
    assert set(p) == {"F32", "F32_reproduced_by_bf16_rule", "note"}
    assert p["note"].endswith("this input has no such tensors, so its F32 scales are all counted with u = 2^-22")
    assert "u = 2^-8 (F32_reproduced_by_bf16_rule)" in p["note"] and "not widened" not in p["note"]
    assert not any(BF16_RULE in n for n in rep["results"]["verdict_notes"])
    assert not any("with F32 scales had every scale" in n for n in rep["notes"])


def test_fp8_bf16_rule_width_declaration(tmp_path):
    """スケール F32 で全部 BF16 の組で再現した合成は、既定の宣言で fail にならない (幅を当てないと
    max_n_over_half_unexplained で fail)。"""
    specs = {"a": (_bf16_X(61), "F32"), "b": (_bf16_X(62), "F32")}
    f, q = _make_bf16_pair(tmp_path, specs)
    res = run_quantstatic(f, q, declaration=DECL_MIN)["results"]
    assert res["verdict"] == "consistent_with_self_measurement", res["declaration_check"]
    rr = {x["rule"]: x["ok"] for x in res["declaration_check"]["rules"]}
    assert rr["max_n_over_half_unexplained"] is True and rr["max_n_code_mismatch_unexplained"] is True
    assert rr["require_requant_reproduced"] is True
    res0 = run_quantstatic(f, q, declaration=dict(DECL_MIN, quantstatic={"max_n_over_one": 0,
                                                                          "require_requant_reproduced": False}),
                           requant=False)["results"]
    assert res0["verdict"] == "fail"
    assert "max_n_over_half_unexplained" in [x["rule"] for x in res0["declaration_check"]["rules"] if not x["ok"]]


def test_fp8_bf16_rule_notes_and_screen_lines(tmp_path):
    """BF16 の組で再現した行があるとき、verdict_notes と画面に本数つきの 1 行 (スケール BF16 だけの入力でも出す。
    F32 のスケールの行があればその本数も)。"""
    from kbi import cli_checks as cc
    f, q = _make_bf16_pair(tmp_path / "m", {"a": (_bf16_X(71), "F32"), "b": (_bf16_X(72), "BF16"),
                                           "c": (_bf16_X(73), "BF16")})
    rep = run_quantstatic(f, q)
    vn = [n for n in rep["results"]["verdict_notes"] if BF16_RULE in n]
    assert vn == [f"FP8: 3 tensor(s) were reproduced only by the rule {BF16_RULE}, which rounds the scale and "
                  "x / scale to bfloat16, and by no float32 rule (results.fp8.requant.reproduced_by); such codes can "
                  "differ from x / scale rounded to nearest in float32 by one neighbouring value in a few % of the "
                  "elements (in blocks whose bfloat16 scale is a normal number); 1 of them has an F32 scale and is "
                  "counted with the bfloat16 width u = 2^-8 (results.rows[].stats.bf16_rule_width)"]
    ja = [x for x in cc.quant_static_lines(rep) if BF16_RULE in x]
    en = [x for x in cc.quant_static_lines(rep, "en") if BF16_RULE in x]
    assert ja == [f"FP8 の再量子化: 3 本は BF16 の演算の組 ({BF16_RULE}) で再現した (float32 の組では再現しない。BF16 の"
                  "スケールが正規数のブロックでは、符号は float32 の最近接丸めと、要素の数 % ほどで隣の値 1 つ違いうる。"
                  "results.fp8.requant.reproduced_by)。うち 1 本は"
                  "スケールが F32 で、0.5 超を BF16 の幅 (u = 2^-8) で数えた (results.rows[].stats.bf16_rule_width)"]
    assert en == [f"FP8 re-quantization: 3 tensor(s) were reproduced by the bfloat16 rule ({BF16_RULE}) and by no "
                  "float32 rule; in blocks whose bfloat16 scale is a normal number, their codes can differ from "
                  "rounding to nearest in float32 by one neighbouring value in about a few % of the elements "
                  "(results.fp8.requant.reproduced_by); 1 of them has an F32 scale, and its over-half elements are "
                  "counted with the bfloat16 width (u = 2^-8; results.rows[].stats.bf16_rule_width)"]
    # スケール BF16 だけ: 本数の行は出し、F32 の句は出さない。幅の規則の文は末尾が「当たる行は無い」、注記は出ない
    f2, q2 = _make_bf16_pair(tmp_path / "b", {"b": (_bf16_X(72), "BF16")})
    rep2 = run_quantstatic(f2, q2)
    vn2 = [n for n in rep2["results"]["verdict_notes"] if BF16_RULE in n]
    assert len(vn2) == 1 and vn2[0].startswith("FP8: 1 tensor(s) were reproduced only by the rule")
    assert "F32 scales" not in vn2[0]
    ja2 = [x for x in cc.quant_static_lines(rep2) if BF16_RULE in x]
    assert len(ja2) == 1 and "F32" not in ja2[0].split("results.fp8.requant.reproduced_by")[1]
    assert rep2["params"]["fp8"]["beyond_scale_rounding_u"]["note"].endswith("this input has no such tensors, so its "
                                                                             "F32 scales are all counted with u = 2^-22")
    assert not _bf16_width_rows_of(rep2)
    # BF16 の組で再現した行の無い入力: 行は出ない
    f3, q3 = _make_bf16_pair(tmp_path / "n", {"x": (_bf16_X(74), "F32", _bf16_bump_code)})
    rep3 = run_quantstatic(f3, q3)
    assert not any(BF16_RULE in n for n in rep3["results"]["verdict_notes"])
    assert not any(BF16_RULE in x for x in cc.quant_static_lines(rep3) + cc.quant_static_lines(rep3, "en"))


def test_fp8_bf16_rule_width_multi_source(tmp_path):
    """フル精度側を複数渡したとき、F32 のスケールの行は BF16 の元で再現して幅が当たり、その元が採られる
    (1 つ目の元が F32 なら BF16 の組は試さない)。"""
    X = _bf16_X(81)
    f1, q = _make_bf16_pair(tmp_path / "a", {"t": (X, "F32")}, full_dtype="F32")
    f2, _ = _make_bf16_pair(tmp_path / "b", {"t": (X, "F32")}, full_dtype="BF16")
    rep = run_quantstatic(f1, q, full_alt=[f2])
    r = _row(rep, "model.layers.0.mlp.t.weight")
    assert r["full_dtype"] == "BF16" and r["requant"]["reproduced_by"] == [BF16_RULE]
    assert r["stats"]["n_over_half_unexplained"] == 0 and "bf16_rule_width" in r["stats"]
    assert r["full_source"]["reproduced_on"] == ["full_alt[0]"]


def test_fp8_measure_grid_alt_width_boundary():
    """BF16 の幅 (u = 2^-8) の境の両側: 0.5 ステップ + u·|t| のすぐ内側は説明でき、すぐ外側は説明できない
    (F32 の幅ではどちらも説明できない)。alt_scale_u を渡さなければ stats に何も足さない。"""
    from fractions import Fraction
    from kbi.checks.quantformats.measure import measure_grid
    u = 2.0 ** -8
    # 格納の符号 1.0 (0x38)、t > 1 の側のステップ 0.125。境 t* = (1 + 0.0625) / (1 - u)
    tstar = Fraction(17, 16) / (1 - Fraction(1, 256))
    lo = np.nextafter(np.float32(float(tstar)), np.float32(0))
    hi = np.nextafter(lo, np.float32(2))
    assert Fraction(float(lo)) < tstar < Fraction(float(hi))
    for t, inside in ((lo, True), (hi, False)):
        d = Fraction(float(t)) - 1
        assert (d <= Fraction(1, 16) + Fraction(1, 256) * Fraction(float(t))) is inside
    # 3 つ目は範囲の端での切り詰め (t = 500、格納 448): どちらの幅でも説明できない数に入れない
    X = np.array([[lo, hi, 500.0]], np.float32)
    C = np.array([[0x38, 0x38, 0x7E]], np.uint8)
    S = np.ones((1, 3))
    st, *_ = measure_grid(X, C, S, E4M3, 2.0 ** -22, False, alt_scale_u=u)
    assert st["n_over_half"] == 3 and st["n_over_half_at_range_limit"] == 1
    assert st["n_over_half_unexplained"] == 2 and st["n_code_mismatch_unexplained"] == 2
    alt = st.pop("_alt_u")
    assert alt == {"u": u, "n_over_half_beyond_scale_rounding": 2, "n_over_half_unexplained": 1,
                   "n_code_mismatch_unexplained": 1}
    st2, *_ = measure_grid(X, C, S, E4M3, 2.0 ** -22, False)
    assert "_alt_u" not in st2 and st2 == st


def test_fp8_round_bf16_nan_guard_and_requant_order():
    """_round_bf16 の NaN の守り (仮数が全部 1 の NaN は守りが無いと -0 になる) と、params.fp8.requant_order が試す順を
    名前で並べること (書き出した JSON のキーの順によらない)。"""
    from kbi.checks.quantformats import fp8 as qfp8
    nan = np.array([0x7FFFFFFF, 0xFFFFFFFF, 0x7FC00000], np.uint32).view(np.float32)
    out = qfp8._round_bf16(nan)
    assert np.isnan(out).all()
    order = qfp8.FORMAT.params_extra([{"kind": "fp8"}])["fp8"]["requant_order"]
    names = [t for t, _, _ in qfp8.FP8_REQUANT_RULES]
    assert order.startswith("the rules are tried in this order: " + ", ".join(names) + " (")
    assert names == F32_RULES + [BF16_RULE] + POW2_RULES


# --------------------------------------------------------------------------- FP8: 2 のべき乗のスケールの組

POW2_DIV, POW2_MUL = POW2_RULES
# float32 の 2 のべき乗の全部 (2^-149 〜 2^127)。_pow2_ceil と別の作り方 (表を引く) で期待値を作るために使う
_POW2_TABLE = np.array([np.ldexp(1.0, k) for k in range(-149, 128)], np.float64)


def _pow2_ceil_ref(q):
    """期待値: q (> 0、有限) 以上の最小の 2 のべき乗を、表を引いて作る (frexp を使わない)。0 は 0、表の外は inf。"""
    q = np.asarray(q, np.float32)
    i = np.searchsorted(_POW2_TABLE, q.astype(np.float64), side="left")
    out = np.where(i < len(_POW2_TABLE), _POW2_TABLE[np.minimum(i, len(_POW2_TABLE) - 1)], np.inf)
    return np.where(q == 0, 0.0, out).astype(np.float32)


def _pow2_quant(X, fmt=E4M3, B=BLOCK, op="div"):
    """この合成専用の量子化器: スケール = float32(amax) / 最大値 以上の最小の 2 のべき乗 (表を引いて作る)、
    符号 = 形式(float32(x / スケール)) か 形式(float32(x * (1 / スケール)))。スケールが 0 のブロックの符号は 0。"""
    fmax = np.float32(iox.float_format_max(fmt))
    m, n = X.shape
    A = np.abs(X).reshape(m // B, B, n // B, B).max(axis=(1, 3)).astype(np.float32)
    s = _pow2_ceil_ref((A / fmax).astype(np.float32))
    g = np.repeat(np.repeat(s, B, 0), B, 1)
    safe = np.where(g == 0, np.float32(1), g).astype(np.float32)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        t = (X / safe) if op == "div" else X * (np.float32(1) / safe)
        t = np.where(g == 0, np.float32(0), t.astype(np.float32))
    _, c = iox.round_to_format(np.asarray(t, np.float32), fmt)
    return np.asarray(c, np.uint8).reshape(m, n), s


def _make_pow2_pair(tmp_path, specs, fmt="e4m3"):
    """specs: 名前 → (X, scale_dtype, full_dtype[, edit[, op]])。符号は _pow2_quant。edit(C, s) → (C, s): 作ったあとの
    書き換え (None なら無し)。op: 符号の作り方 (既定 "div")。"""
    F = io.FP8_FORMATS[fmt]
    full, fdt, q, qdt = {}, {}, {}, {}
    for name, (X, sdt, fd, *rest) in specs.items():
        edit = rest[0] if rest else None
        C, s = _pow2_quant(X, F, op=rest[1] if len(rest) > 1 else "div")
        if edit:
            C, s = edit(C, s)
        k = f"model.layers.0.mlp.{name}.weight"
        full[k], fdt[k] = X, fd
        q[k], qdt[k] = C, "F8_E4M3" if fmt == "e4m3" else "F8_E5M2"
        q[k[:-len("weight")] + "weight_scale_inv"] = np.asarray(s, np.float32)
        qdt[k[:-len("weight")] + "weight_scale_inv"] = sdt
    write_safetensors(str(tmp_path / "full" / "model.safetensors"), full, dtypes=fdt)
    write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "quant" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {
            "quant_method": "fp8", "fmt": fmt, "weight_block_size": [BLOCK, BLOCK]}}, fh)
    return str(tmp_path / "full"), str(tmp_path / "quant")


def _pow2_exact_X(seed, ks=(10, 11, 12, 13)):
    """どのブロックでも amax / 448 がちょうど 2 のべき乗 (amax = 448 · 2^-k) の BF16 の値。"""
    X = _bf16_X(seed)
    for (bi, bj), k in zip(((0, 0), (0, 1), (1, 0), (1, 1)), ks):
        blk = X[bi * BLOCK:(bi + 1) * BLOCK, bj * BLOCK:(bj + 1) * BLOCK]
        a = np.float32(448.0 * 2.0 ** -k)
        np.clip(blk, -a / 2, a / 2, out=blk)
        blk[3, 5] = a
    return bf16_round(X)


def test_fp8_pow2_ceil_values():
    """_pow2_ceil: 2 のべき乗ちょうどはその値、その前後、非正規数、端 (2^-149・2^127)、0・inf・NaN・負の値・2^127 超。
    期待値は表を引いて作り、ビットまで比べる。"""
    from kbi.checks.quantformats import fp8 as qfp8
    f32 = np.float32
    up = lambda v: np.nextafter(f32(v), f32(np.inf))            # noqa: E731
    dn = lambda v: np.nextafter(f32(v), f32(0))                 # noqa: E731
    cases = [(f32(1), f32(1)), (up(1), f32(2)), (dn(1), f32(1)), (f32(0.75), f32(1)), (f32(3), f32(4)),
             (f32(2.0 ** -10), f32(2.0 ** -10)), (up(2.0 ** -10), f32(2.0 ** -9)), (dn(2.0 ** -10), f32(2.0 ** -10)),
             # 最小の正規数とその前後 (前は非正規数)
             (f32(2.0 ** -126), f32(2.0 ** -126)), (dn(2.0 ** -126), f32(2.0 ** -126)), (up(2.0 ** -126), f32(2.0 ** -125)),
             # 非正規数: 最小の値 2^-149、2^-148、その間が無いこと、3 · 2^-149 → 2^-147
             (f32(2.0 ** -149), f32(2.0 ** -149)), (f32(2.0 ** -148), f32(2.0 ** -148)),
             (f32(3 * 2.0 ** -149), f32(2.0 ** -147)), (f32(2.0 ** -130), f32(2.0 ** -130)),
             (up(2.0 ** -130), f32(2.0 ** -129)),
             # 上の端: 2^127 はそのまま、それを超える有限の値は inf (float32 にそれ以上の 2 のべき乗が無い)
             (f32(2.0 ** 127), f32(2.0 ** 127)), (dn(2.0 ** 127), f32(2.0 ** 127)), (up(2.0 ** 127), f32(np.inf)),
             (np.finfo(np.float32).max, f32(np.inf)),
             (f32(0), f32(0)), (f32(np.inf), f32(np.inf))]
    q = np.array([c[0] for c in cases], np.float32)
    want = np.array([c[1] for c in cases], np.float32)
    got = qfp8._pow2_ceil(q)
    assert got.dtype == np.float32
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32)), list(zip(q, got, want))
    assert np.array_equal(_pow2_ceil_ref(q).view(np.uint32), want.view(np.uint32))      # 表の期待値も同じ
    assert np.isnan(qfp8._pow2_ceil(np.array([np.nan], np.float32)))[0]
    assert np.isnan(qfp8._pow2_ceil(np.array([-1.0, -np.inf], np.float32))).all()       # 負の値 (起きない) は NaN
    # 形を保つ。乱数の正の float32 (ビットから作る。非正規数も含む) で表の期待値とビットまで同じ
    rng = np.random.default_rng(5)
    r = rng.integers(1, 0x7F800000, size=(50, 400), dtype=np.uint32).view(np.float32)
    got = qfp8._pow2_ceil(r)
    assert got.shape == r.shape
    assert np.array_equal(got.view(np.uint32), _pow2_ceil_ref(r).view(np.uint32))
    fin = np.isfinite(got)
    assert (got[fin] >= r[fin]).all() and (got[fin] < 2 * r[fin].astype(np.float64)).all()
    m, _ = np.frexp(got[fin])
    assert (m == 0.5).all()


def test_fp8_pow2_scale_makes_both_code_ops_equal():
    """前提の確認: 2 のべき乗のスケールでは、1 / s が有限なら float32 の x / s と x * (1 / s) はビットまで同じ (結果が
    非正規数・範囲外でも)。1 / s が inf になる s (2^-128 以下) では食い違う。"""
    rng = np.random.default_rng(6)
    x = rng.integers(0, 0xFFFFFFFF, size=20000, dtype=np.uint32).view(np.float32)
    x = x[np.isfinite(x)]
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        for k in (-127, -126, -100, -20, -1, 0, 1, 20, 100, 126, 127):
            s = np.float32(np.ldexp(1.0, k))
            assert np.isfinite(np.float32(1) / s)
            a, b = (x / s).astype(np.float32), (x * (np.float32(1) / s)).astype(np.float32)
            assert np.array_equal(a.view(np.uint32), b.view(np.uint32)), k
        s = np.float32(np.ldexp(1.0, -128))
        assert np.isinf(np.float32(1) / s)
        xs = np.float32(3 * 2.0 ** -128)
        assert (xs / s) == 3 and np.isinf(xs * (np.float32(1) / s))


def test_fp8_pow2_synthetic_values_discriminate():
    """前提の確認: 合成の 2 のべき乗の量子化器のスケールは float32 の規則・BF16 の規則のスケールとバイトが違い、
    符号も float32 の x / s と食い違う要素を含む。"""
    for fmt in (E4M3, E5M2):
        X = _bf16_X(21)
        C, s = _pow2_quant(X, fmt)
        fmax = np.float32(iox.float_format_max(fmt))
        A = np.abs(X).reshape(2, BLOCK, 2, BLOCK).max(axis=(1, 3)).astype(np.float32)
        q = (A / fmax).astype(np.float32)
        for s32 in (q, (A * np.float32(1 / float(fmax))).astype(np.float32), bf16_round(q)):
            assert (s32 != s).all()
            assert (_f32_div_codes(X, s32, fmt) != C).sum() > 0
        assert (s >= q).all() and (s < 2 * q).all()
        assert np.array_equal(_pow2_quant(X, fmt, op="mul_recip")[0], C)       # 2 つの作り方は同じ符号


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_fp8_requant_pow2_rule_reproduces_and_is_recorded(tmp_path, fmt):
    """2 のべき乗のスケールで作った FP8 は、既存の 5 組では再現せず、最後の 2 のべき乗の組で再現する (スケールの dtype・
    フル精度側の dtype によらない)。記録は :div で、x * (1 / s) も実際に確かめて either に数える。幅は変えない。"""
    Xz = _bf16_X(4)
    Xz[BLOCK:, BLOCK:] = 0                                  # amax が 0 のブロック (スケール 0、符号 0。道具の決め)
    Xz[:BLOCK, :BLOCK] = _pow2_exact_X(8)[:BLOCK, :BLOCK]   # amax / 最大値 がちょうど 2 のべき乗のブロック
    specs = {"p_f32": (_bf16_X(1), "F32", "BF16"), "p_bf16": (_bf16_X(2), "BF16", "BF16"),
             "p_f16": (_bf16_X(3), "F16", "BF16"), "p_full_f32": (_bf16_X(5), "F32", "F32"), "p_zero": (Xz, "F32", "BF16")}
    f, q = _make_pow2_pair(tmp_path, specs, fmt)
    rep = run_quantstatic(f, q)
    order = F32_RULES + [BF16_RULE] + POW2_RULES
    for name, (_, sdt, fd) in specs.items():
        row = _row(rep, f"model.layers.0.mlp.{name}.weight")
        rq = row["requant"]
        assert rq["reproduced"] is True and rq["reproduced_by"] == [POW2_DIV], name
        assert list(rq["rules"]) == order
        for t in F32_RULES:
            assert rq["rules"][t]["reproduced"] is False and "checked_after_reproduction" not in rq["rules"][t]
        if fd == "BF16" and sdt in ("BF16", "F32"):
            assert rq["rules"][BF16_RULE]["reproduced"] is False
        else:
            assert rq["rules"][BF16_RULE]["evaluated"] is False
        assert rq["rules"][POW2_DIV]["scale_bytes_match"] == rq["n_scales"]
        assert rq["rules"][POW2_DIV]["code_bytes_match"] == rq["n_codes"]
        assert "power of two" in rq["rules"][POW2_DIV]["scale"]
        r2 = rq["rules"][POW2_MUL]
        assert r2["checked_after_reproduction"] is True and r2["reproduced"] is True
        assert r2["code_bytes_match"] == rq["n_codes"]
        assert rq["code_ops_reproducing"] == ["div", "mul_recip"]
        assert rq["stored_scale_code_bytes_match"] is None
        assert "bf16_rule_width" not in row["stats"]                    # 幅は変えない
        assert row["stats"]["n_over_half_unexplained"] == 0 and row["stats"]["n_code_mismatch_unexplained"] == 0
    zs = io.load_tensor(io.ShardIndex.from_dir(q)["model.layers.0.mlp.p_zero.weight_scale_inv"])
    assert zs[1, 1] == 0                                                # amax が 0 のブロック
    if fmt == "e4m3":                                                   # amax / 448 がちょうど 2 のべき乗のブロック
        assert zs[0, 0] == np.float32(2.0 ** -10) == np.float32(np.abs(Xz[:BLOCK, :BLOCK]).max()) / np.float32(448)
    s = rep["results"]["fp8"]["requant"]
    assert s["n_attempted"] == 5 and s["n_reproduced"] == 5
    assert s["reproduced_by"] == {POW2_DIV: 5}
    assert s["reproduced_by_code_op"] == {"either": 5} and s["code_op_mixed"] is False
    assert not any(n.startswith("FP8: in this input") for n in rep["notes"])
    assert not any("bfloat16" in n for n in rep["results"]["verdict_notes"])
    p = rep["params"]["fp8"]
    assert list(p["requant_rules"]) == order
    for t in POW2_RULES:
        assert "smallest power of two >= float32(amax) / float32(fmt_max)" in p["requant_rules"][t]
        assert "not taken from a quantizer's source" in p["requant_rules"][t]
        assert "no evidence" in p["requant_rules"][t]
        assert t in p["requant_order"] and t in p["code_rule"]
    assert list(p["requant_rule_conditions"]) == [BF16_RULE]            # 2 のべき乗の組に dtype の条件は無い
    assert "this input has no such tensors" in p["beyond_scale_rounding_u"]["note"]
    rep2 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1", "quantstatic": {"max_n_over_one": 0}})
    rr = {x["rule"]: x["ok"] for x in rep2["results"]["declaration_check"]["rules"]}
    assert rr["require_requant_reproduced"] is True


def _merge_pairs(out, pairs):
    """合成の (フル精度側, 量子化側) のフォルダの組をまとめて 1 つの入力にする (テンソルの名前は重ならないこと)。"""
    import shutil
    from kbi.core.io_safetensors import ShardIndex
    full, fdt, qq, qdt = {}, {}, {}, {}
    for f, q in pairs:
        for src, dst, dts in ((f, full, fdt), (q, qq, qdt)):
            ix = ShardIndex.from_dir(src)
            for n in ix.names():
                info = ix[n]
                assert n not in dst
                dst[n] = (np.asarray(io.load_raw(info)).reshape(info.shape) if info.dtype.startswith("F8")
                          else io.load_tensor(info))
                dts[n] = info.dtype
    write_safetensors(str(out / "full" / "model.safetensors"), full, dtypes=fdt)
    write_safetensors(str(out / "quant" / "model.safetensors"), qq, dtypes=qdt)
    shutil.copy(os.path.join(pairs[0][1], "config.json"), out / "quant" / "config.json")
    return str(out / "full"), str(out / "quant")


def test_fp8_requant_pow2_rule_keeps_earlier_rules_and_mixed_judgement(tmp_path):
    """既存の組で作ったテンソルの reproduced_by は変わらず、2 のべき乗の組は試さない。2 のべき乗の組で再現したテンソルは
    either なので、x / s だけのテンソル・x * (1 / s) だけのテンソルと同じ入力にあっても、「作り方が混ざった」の判定を
    動かさない (float32 の 2 つだけがあれば混ざった、片方だけなら混ざっていない)。"""
    fa, qa = _make_rule_pair(tmp_path / "a", {"div_div": (A_DIV, (X_DIV, X_DIV2), "amax_div_fmax", "div", None)})
    fm, qm = _make_rule_pair(tmp_path / "m", {"inv_mul": (A_MUL, (X_MUL,), "amax_mul_inv_fmax", "mul_recip", None)})
    fb, qb = _make_bf16_pair(tmp_path / "b", {"bf": (_bf16_X(3), "F32")})
    fp, qp = _make_pow2_pair(tmp_path / "p", {"p2": (_bf16_X(9), "F32", "BF16")})
    f, q = _merge_pairs(tmp_path / "x1", [(fa, qa), (fb, qb), (fp, qp)])
    rep = run_quantstatic(f, q)
    for name, tag, ops in (("div_div", "amax_div_fmax:div", ["div"]), ("bf", BF16_RULE, ["div_bf16"]),
                           ("p2", POW2_DIV, ["div", "mul_recip"])):
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        assert rq["reproduced_by"] == [tag] and rq["code_ops_reproducing"] == ops, name
        if name != "p2":
            for t in POW2_RULES:
                assert rq["rules"][t] == {"scale": rq["rules"][t]["scale"], "codes": rq["rules"][t]["codes"],
                                          "evaluated": False, "reason": "an earlier rule already reproduced the bytes"}
    s = rep["results"]["fp8"]["requant"]
    assert s["reproduced_by"] == {"amax_div_fmax:div": 1, BF16_RULE: 1, POW2_DIV: 1}
    assert s["reproduced_by_code_op"] == {"div": 1, "div_bf16": 1, "either": 1} and s["code_op_mixed"] is False
    assert not any(n.startswith("FP8: in this input") for n in rep["notes"])
    # x * (1 / s) だけのテンソルを足すと、float32 の 2 つの作り方が混ざった入力 (2 のべき乗のテンソルは either のまま)
    f, q = _merge_pairs(tmp_path / "x2", [(fa, qa), (fm, qm), (fp, qp)])
    s = run_quantstatic(f, q)["results"]["fp8"]["requant"]
    assert s["reproduced_by_code_op"] == {"div": 1, "either": 1, "mul_recip": 1} and s["code_op_mixed"] is True
    # x * (1 / s) だけのテンソルと 2 のべき乗のテンソルだけなら、混ざっていない
    f, q = _merge_pairs(tmp_path / "x3", [(fm, qm), (fp, qp)])
    s = run_quantstatic(f, q)["results"]["fp8"]["requant"]
    assert s["reproduced_by_code_op"] == {"either": 1, "mul_recip": 1} and s["code_op_mixed"] is False


def test_fp8_requant_exact_pow2_scales_keep_the_float32_rule_name(tmp_path):
    """どのブロックでも amax / 最大値 がちょうど 2 のべき乗のテンソルは、2 のべき乗の量子化器で作っても float32 の規則と
    スケールも符号も同じバイトになるので、先に試す amax_div_fmax:div の名前で記録する (今までと同じ)。"""
    X = _pow2_exact_X(12)
    C, s = _pow2_quant(X)
    assert np.array_equal(s, np.float32(2.0) ** -np.array([[10, 11], [12, 13]], np.float32))
    A = np.abs(X).reshape(2, BLOCK, 2, BLOCK).max(axis=(1, 3)).astype(np.float32)
    assert np.array_equal(s, (A / np.float32(448)).astype(np.float32))
    f, q = _make_pow2_pair(tmp_path, {"exact": (X, "F32", "BF16")})
    rq = _row(run_quantstatic(f, q), "model.layers.0.mlp.exact.weight")["requant"]
    assert rq["reproduced_by"] == ["amax_div_fmax:div"]
    assert rq["code_ops_reproducing"] == ["div", "mul_recip"]
    for t in [BF16_RULE] + POW2_RULES:
        assert rq["rules"][t]["evaluated"] is False


def _pow2_scale_edit(i, j, fn):
    def edit(C, s):
        s = np.asarray(s, np.float32).copy()
        s[i, j] = fn(s[i, j])
        return C, s
    return edit


def test_fp8_requant_pow2_rule_rejects_small_rewrites(tmp_path):
    """スケールが 1 個だけ違う (1 ulp 上・1 ulp 下・2 倍・半分)、符号が 1 個だけ違う、スケールを 2 のべき乗に切り下げた
    (切り上げでない) ものは、どの組でも再現しない。"""
    f32 = np.float32
    specs = {"ulp_up": (_bf16_X(31), "F32", "BF16", _pow2_scale_edit(0, 1, lambda v: np.nextafter(v, f32(np.inf)))),
             "ulp_down": (_bf16_X(32), "F32", "BF16", _pow2_scale_edit(1, 0, lambda v: np.nextafter(v, f32(0)))),
             "twice": (_bf16_X(33), "F32", "BF16", _pow2_scale_edit(1, 1, lambda v: v * f32(2))),
             "half": (_bf16_X(34), "F32", "BF16", _pow2_scale_edit(0, 0, lambda v: v / f32(2))),
             "code": (_bf16_X(35), "F32", "BF16", _bf16_bump_code),
             "floor": (_bf16_X(36), "F32", "BF16", lambda C, s: (C, (np.asarray(s, f32) / f32(2)).astype(f32)))}
    f, q = _make_pow2_pair(tmp_path, specs)
    rep = run_quantstatic(f, q)
    for name in specs:
        rq = _row(rep, f"model.layers.0.mlp.{name}.weight")["requant"]
        assert rq["reproduced"] is False and rq["reproduced_by"] == [], name
        assert "code_ops_reproducing" not in rq
        n_s, n_c = rq["n_scales"], rq["n_codes"]
        for t in POW2_RULES:                                # どちらも試して (:mul_recip も単独で)、再現しない
            r = rq["rules"][t]
            assert r["reproduced"] is False and "checked_after_reproduction" not in r, (name, t)
            assert r["scale_bytes_match"] == (n_s if name == "code" else 0 if name == "floor" else n_s - 1), (name, t)
            assert r["code_bytes_match"] == (n_c - 1 if name == "code" else n_c), (name, t)
        assert isinstance(rq["stored_scale_code_bytes_match"], int)
    s = rep["results"]["fp8"]["requant"]
    assert s["n_attempted"] == len(specs) and s["n_reproduced"] == 0 and s["reproduced_by"] == {}


def test_fp8_requant_pow2_rule_tiny_scale_separates_code_ops(tmp_path):
    """1 / s が inf になるブロック (s が 2^-128 以下) があるテンソルだけ、2 つの作り方の符号が食い違う: x / s で作った
    ものは :div だけ、x * (1 / s) で作ったもの (0 でない要素が全部最大値。0 の要素は無い合成) は :mul_recip だけで
    再現する。"""
    def tiny(seed):
        X = _bf16_X(seed)
        b = bf16_round((X[:BLOCK, :BLOCK] * np.float32(2.0 ** -118)).astype(np.float32))
        # 0 の要素は置かない: 0 * inf は NaN で、NaN の符号はどの組でも再現としない (float32 の組の x * (1 / s) と同じ)
        b[b == 0] = b[b != 0][0]
        X[:BLOCK, :BLOCK] = b
        return X
    Xd, Xm = tiny(41), tiny(42)
    for X in (Xd, Xm):
        C, s = _pow2_quant(X)
        with np.errstate(over="ignore"):
            assert s[0, 0] <= np.float32(2.0 ** -128) and s[0, 0] > 0 and np.isinf(np.float32(1) / s[0, 0])
        assert (_pow2_quant(X, op="mul_recip")[0] != C).any()
    f, q = _make_pow2_pair(tmp_path, {"d": (Xd, "F32", "F32"), "m": (Xm, "F32", "F32", None, "mul_recip")})
    rep = run_quantstatic(f, q)
    rq = _row(rep, "model.layers.0.mlp.d.weight")["requant"]
    assert rq["reproduced_by"] == [POW2_DIV] and rq["code_ops_reproducing"] == ["div"]
    assert rq["rules"][POW2_MUL]["checked_after_reproduction"] is True and rq["rules"][POW2_MUL]["reproduced"] is False
    rq = _row(rep, "model.layers.0.mlp.m.weight")["requant"]
    assert rq["reproduced_by"] == [POW2_MUL] and rq["code_ops_reproducing"] == ["mul_recip"]
    assert rq["rules"][POW2_DIV]["reproduced"] is False
    assert rq["rules"][POW2_DIV]["scale_bytes_match"] == rq["n_scales"]
    s = rep["results"]["fp8"]["requant"]
    assert s["reproduced_by_code_op"] == {"div": 1, "mul_recip": 1}


def test_detects_small_rewrite_in_one_tensor(tmp_path):
    target = "model.layers.2.mlp.down_proj.weight"
    f, q = make_fp8_pair(tmp_path, "e4m3",
                         tamper=(target, [(3, 5, 2), (70, 200, -1), (100, 17, 3)]))
    rep = run_quantstatic(f, q)
    s = rep["results"]["summary"]
    assert s["tensors_with_over_half"]["names"] == [target]
    assert s["tensors_with_unexplained"]["names"] == [target]
    r = _row(rep, target)
    assert r["stats"]["n_over_half"] == 3 and r["stats"]["n_code_mismatch"] == 3
    assert r["stats"]["n_over_one"] >= 2
    assert r["stats"]["max_dev_steps"] >= 1.0
    assert r["requant"]["reproduced"] is False
    # 宣言があれば fail
    rep2 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1",
                                              "quantstatic": {"max_n_over_half_unexplained": 0}})
    assert rep2["results"]["verdict"] == "fail"
    # 理想 (float64) の量子化器は float32 の規則で再現しないので、再量子化の既定 (不一致は fail) を外す
    rep3 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1",
                                              "quantstatic": {"max_n_over_one": 0,
                                                              "require_requant_reproduced": False}},
                           names=["model.layers.0.mlp.down_proj.weight"])
    assert rep3["results"]["verdict"] == "partial"           # names= で絞った実行は pass 系にしない
    rep4 = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1",
                                              "quantstatic": {"max_n_over_one": 0}},
                           names=["model.layers.0.mlp.down_proj.weight"])
    assert rep4["results"]["verdict"] == "fail"
    assert [x["rule"] for x in rep4["results"]["declaration_check"]["rules"] if not x["ok"]] == \
        ["require_requant_reproduced"]


def test_lowrank_insertion_fp8_detected_by_spectral_ratio(tmp_path):
    f, q = make_fp8_pair(tmp_path, "e4m3", lowrank=0.01)
    rep = run_quantstatic(f, q)
    res = rep["results"]
    tgt = _row(rep, "model.layers.1.mlp.down_proj.weight")
    for L in (0, 2):
        assert _row(rep, f"model.layers.{L}.mlp.down_proj.weight")["spectral"]["ratio"] == \
            pytest.approx(1.0, abs=0.02)
    assert tgt["spectral"]["ratio"] > 1.5 and tgt["spectral"]["excess_ratio_stored_scale"] > 1.5
    assert res["summary"]["spectral"]["top_ratio"][0]["tensor"] == tgt["tensor"]
    # FP8 は格子が相対的なので、絶対値の小さい要素では要素単位の 0.5 超にも現れる (両方で検出)
    assert tgt["stats"]["n_over_half"] > 0


def test_lowrank_insertion_below_step_detected_by_spectral_ratio(tmp_path):
    # Q8_0 (一様なステップ) に、要素ごとには 0.05 ステップのランク 1 の差し込み。
    # 要素単位では 1 ステップ超が 0、0.5 ステップ超も約 5% だが、スペクトル比は 2 を超える
    rng = np.random.default_rng(5)
    X = bf16_round(rng.standard_normal((512, 2048)).astype(np.float32) * 0.02)
    step = np.abs(X).reshape(512, -1, 32).max(-1).mean() / 127
    u = np.sign(rng.standard_normal(512))
    w = np.sign(rng.standard_normal(2048))
    Xp = (X + 0.05 * step * np.outer(u, w)).astype(np.float32)
    Y = bf16_round(rng.standard_normal((512, 2048)).astype(np.float32) * 0.02)
    _write_gguf(tmp_path / "f.gguf", {"blk.0.ffn_down.weight": (X, "F32"),
                                      "blk.1.ffn_down.weight": (Y, "F32")})
    _write_gguf(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (Xp, "Q8_0"),
                                      "blk.1.ffn_down.weight": (Y, "Q8_0")})
    res = run_quantstatic(str(tmp_path / "f.gguf"), str(tmp_path / "q.gguf"))["results"]
    tgt = next(r for r in res["rows"] if r["tensor"] == "blk.0.ffn_down.weight")
    ok = next(r for r in res["rows"] if r["tensor"] == "blk.1.ffn_down.weight")
    assert tgt["stats"]["n_over_one"] == 0 and tgt["stats"]["frac_over_half"] < 0.1
    assert tgt["spectral"]["ratio"] > 2.0
    assert ok["spectral"]["ratio"] < 1.01 and ok["stats"]["n_over_half_unexplained"] == 0
    assert tgt["spectral"]["method"].startswith("gram_eigh")      # 短辺 512 は厳密計算


def test_format_undetermined_both_interpretations(tmp_path):
    # dtype が U8 で config にも形式が無い → 両方で突合し、誤差の小さい方 (e5m2) を推定として採る
    f, q = make_fp8_pair(tmp_path, "e5m2", dtype="U8", config_fmt=None)
    rep = run_quantstatic(f, q)
    r = _row(rep, "model.layers.0.mlp.down_proj.weight")
    assert r["kind"] == "fp8"
    assert r["scheme"]["format_status"] == "unknown"
    assert r["scheme"]["format_estimated"] is True
    assert r["scheme"]["format_used"] == "e5m2"
    fb = r["scheme"]["format_by_interpretation"]
    assert fb["e5m2"]["rms_abs_error"] < fb["e4m3"]["rms_abs_error"]
    assert r["stats"]["n_over_half"] == 0
    assert rep["results"]["fp8"]["n_format_estimated"] == 3


def test_format_conflict_is_recorded(tmp_path):
    f, q = make_fp8_pair(tmp_path, "e4m3", config_fmt="e5m2")
    r = _row(run_quantstatic(f, q), "model.layers.0.mlp.down_proj.weight")
    assert r["scheme"]["format_status"] == "conflict"
    srcs = {e["source"]: e["format"] for e in r["scheme"]["format_evidence"]}
    assert srcs == {"safetensors_dtype": "e4m3", "config.quantization_config.fmt": "e5m2"}
    assert r["scheme"]["format_used"] == "e4m3" and r["scheme"]["format_estimated"] is True
    dc = r["scheme"]["format_data_check"]
    assert dc["e4m3"]["n_nan"] == 0 and dc["e4m3"]["frac_blocks_max_code_eq_fmt_max"] == 1.0


def test_missing_scale_is_estimated(tmp_path):
    f, q = make_fp8_pair(tmp_path, "e4m3", with_scale=False)
    r = _row(run_quantstatic(f, q), "model.layers.0.mlp.down_proj.weight")
    st = r["stats"]
    assert st["scale_estimated"] is True
    assert set(st["scale_candidates"]) == {"unit", "amax_tensor", "amax_channel", "ls_tensor",
                                           "ls_channel"}
    assert st["scale_estimate"] in st["scale_candidates"]
    best = min(v["n_over_half"] for v in st["scale_candidates"].values())
    assert st["n_over_half"] == best
    assert r["requant"]["attempted"] is False


def test_report_bytes_identical(tmp_path):
    f, q = make_fp8_pair(tmp_path, "e4m3", tamper=("model.layers.0.mlp.down_proj.weight",
                                                    [(1, 1, 1)]))
    a = determinism.write_report(str(tmp_path / "a.json"), run_quantstatic(f, q))
    b = determinism.write_report(str(tmp_path / "b.json"), run_quantstatic(f, q, workers=3))
    assert a == b
    assert filecmp.cmp(tmp_path / "a.json", tmp_path / "b.json", shallow=False)


def test_unquantized_change_is_reported(tmp_path):
    f, q = make_fp8_pair(tmp_path, "e4m3")
    # 量子化版の正規化の重みを 1 要素だけ書き換えたファイルを作り直す
    ix = io.ShardIndex.from_dir(q)
    tensors, dts = {}, {}
    for n in ix.names():
        info = ix[n]
        if info.dtype.startswith("F8"):
            tensors[n] = io.load_raw(info).reshape(info.shape)
        else:
            tensors[n] = io.load_tensor(info)
        dts[n] = info.dtype
    tensors["model.layers.1.input_layernorm.weight"] = tensors[
        "model.layers.1.input_layernorm.weight"].copy()
    tensors["model.layers.1.input_layernorm.weight"][7] += 0.5
    write_safetensors(os.path.join(q, "model.safetensors"), tensors, dtypes=dts)
    res = run_quantstatic(f, q)["results"]
    assert res["summary"]["unquantized"]["differ"] == ["model.layers.1.input_layernorm.weight"]
    r = next(r for r in res["rows"] if r["tensor"] == "model.layers.1.input_layernorm.weight")
    assert r["identical"] is False and r["n_unequal"] == 1


# --------------------------------------------------------------------------- スケールのテンソル (所見 2 種と allow_*)

ACT_SCALES = ("model.layers.0.mlp.down_proj.input_scale", "model.layers.0.self_attn.k_scale")
ORPHAN_SCALE = "model.layers.0.mlp.gate_proj.weight_scale_inv"      # 対応する重み gate_proj.weight が無い


def _add_scale_tensors(tmp_path, activation=True, orphan=True):
    """FP8 の対の量子化側に、活性化のスケール (input_scale・k_scale) と、どの重みも使わないスケールを足す。"""
    f, q = make_fp8_pair(tmp_path, exact=False)
    ix = io.ShardIndex.from_dir(q)
    t, dt = {}, {}
    for n in ix.names():
        info = ix[n]
        dt[n] = info.dtype
        t[n] = (io.load_raw(info).view(np.uint8).reshape(info.shape) if info.dtype.startswith("F8")
                else io.load_tensor(info))
    extra = {}
    if activation:
        extra.update({k: np.array([1e4], np.float32) for k in ACT_SCALES})
    if orphan:
        extra[ORPHAN_SCALE] = np.full((1, 2), 7.0, np.float32)
    for k, v in extra.items():
        t[k] = v
        dt[k] = "F32"
    write_safetensors(os.path.join(q, "model.safetensors"), t, dtypes=dt)
    return f, q


def _failed_rules(res):
    return {x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]}


def _rule(res, name):
    return next(x for x in res["declaration_check"]["rules"] if x["rule"] == name)


QS_DECL = {"kbi_declaration": "0.1"}
QS_SECTION = {"max_tensor_rel_error": 0.2}


def test_scale_tensor_findings(tmp_path):
    """活性化のスケールは activation_scale_tensor、どの重みも使わないスケールは orphan_scale_tensor (どちらも
    warning)。宣言の有無によらず所見として出て、重みの行には入らない。"""
    f, q = _add_scale_tensors(tmp_path)
    for decl in (None, QS_DECL, {**QS_DECL, "quantstatic": dict(QS_SECTION)}):
        res = run_quantstatic(f, q, declaration=decl)["results"]
        got = {(x["level"], x["kind"], x["path"]) for x in res["findings"]}
        assert got >= {("warning", "activation_scale_tensor", "scale_tensors.activation"),
                       ("warning", "orphan_scale_tensor", "scale_tensors.orphan")}
        # 種類ごとに 1 件 (テンソルごとには出さない)。名前は detail に
        fs = {x["kind"]: x for x in res["findings"] if x["kind"].endswith("_scale_tensor")}
        assert len([x for x in res["findings"] if x["kind"].endswith("_scale_tensor")]) == 2
        assert fs["activation_scale_tensor"]["detail"]["count"] == 2
        assert fs["activation_scale_tensor"]["detail"]["examples"] == sorted(ACT_SCALES)
        assert fs["orphan_scale_tensor"]["detail"]["examples"] == [ORPHAN_SCALE]
        assert sum(fs["activation_scale_tensor"]["detail"]["by_name_leaf"].values()) == 2
        assert res["counts"]["activation_scale_tensors"] == 2 and res["counts"]["orphan_scale_tensors"] == 1
        assert not {r["tensor"] for r in res["rows"]} & (set(ACT_SCALES) | {ORPHAN_SCALE})


def test_scale_tensors_not_judged_without_quantstatic_section(tmp_path):
    """宣言が無いか、宣言に quantstatic 節が無ければ not_judged (所見は残る。allow_* の規則はかからない)。"""
    f, q = _add_scale_tensors(tmp_path)
    for decl in (None, QS_DECL):
        res = run_quantstatic(f, q, declaration=decl)["results"]
        assert res["verdict"] == "not_judged"
        assert not [x for x in res["declaration_check"].get("rules") or [] if x["rule"].startswith("allow_")]


@pytest.mark.parametrize("activation,orphan,allow,want_failed", [
    # 既定 (宣言に quantstatic 節があり、allow_* を書かない) は構造の規則として fail 側
    (True, True, {}, {"allow_activation_scales=false", "allow_unmatched=false"}),
    (True, False, {}, {"allow_activation_scales=false"}),
    (False, True, {}, {"allow_unmatched=false"}),
    # 片方だけ許しても、もう片方の規則で fail
    (True, True, {"allow_activation_scales": True}, {"allow_unmatched=false"}),
    (True, True, {"allow_unmatched": True}, {"allow_activation_scales=false"}),
    # 両方を許せば規則から外れる (所見は残る)
    (True, True, {"allow_activation_scales": True, "allow_unmatched": True}, set()),
    (True, False, {"allow_activation_scales": True}, set()),
    (False, True, {"allow_unmatched": True}, set()),
    # false を明示しても既定と同じ
    (True, True, {"allow_activation_scales": False, "allow_unmatched": False},
     {"allow_activation_scales=false", "allow_unmatched=false"}),
])
def test_allow_scale_rules(tmp_path, activation, orphan, allow, want_failed):
    f, q = _add_scale_tensors(tmp_path, activation=activation, orphan=orphan)
    res = run_quantstatic(f, q, declaration={**QS_DECL, "quantstatic": {**QS_SECTION, **allow}})["results"]
    allow_failed = {r for r in _failed_rules(res) if r.startswith("allow_")}
    assert allow_failed == want_failed
    if want_failed:
        assert res["verdict"] == "fail"
        for name in want_failed:
            r = _rule(res, name)
            assert r["kind"] == "structural"
            key = name.split("=")[0]
            # 書かなければ既定。false を書いても既定の言い直し (source は default、restated が付く)
            assert r["source"] == "default"
            assert r.get("restated", False) == (key in allow)
    else:
        assert res["verdict"] != "fail", _failed_rules(res)
    kinds = {x["kind"] for x in res["findings"]}
    assert ("activation_scale_tensor" in kinds) == activation
    assert ("orphan_scale_tensor" in kinds) == orphan


def test_allow_scale_rules_without_scale_tensors(tmp_path):
    """スケールのテンソルが無ければ、allow_* を書かなくても (既定の fail 側でも) 規則は満たされる。"""
    f, q = make_fp8_pair(tmp_path, exact=False)
    res = run_quantstatic(f, q, declaration={**QS_DECL, "quantstatic": dict(QS_SECTION)})["results"]
    assert res["counts"]["activation_scale_tensors"] == 0 and res["counts"]["orphan_scale_tensors"] == 0
    assert not {r for r in _failed_rules(res) if r.startswith("allow_")}
    assert not {x["kind"] for x in res["findings"]} & {"activation_scale_tensor", "orphan_scale_tensor"}


# --------------------------------------------------------------------------- GGUF

def _write_gguf(path, tensors: dict, arch="llama", n_head=4, n_head_kv=2, tokens=None,
                template=None, n_blocks=2):
    """tensors: name → (ndarray float32, qtype 名)。n_blocks=None なら <arch>.block_count を書かない。"""
    w = gguf.GGUFWriter(str(path), arch)
    if n_blocks is not None:
        w.add_block_count(n_blocks)
    w.add_head_count(n_head)
    w.add_head_count_kv(n_head_kv)
    w.add_tokenizer_model("gpt2")
    w.add_token_list(tokens or ["a", "b", "c", "<s>"])
    w.add_token_types([1] * len(tokens or [0] * 4))
    w.add_bos_token_id(3)
    if template is not None:
        w.add_chat_template(template)
    for n, (a, qt) in tensors.items():
        if qt == "F32":
            w.add_tensor(n, a.astype(np.float32))
        else:
            data = gguf.quants.quantize(a.astype(np.float32), gguf.GGMLQuantizationType[qt])
            w.add_tensor(n, data, raw_dtype=gguf.GGMLQuantizationType[qt])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _gguf_pair(tmp_path, tamper=False):
    rng = np.random.default_rng(1)
    t = {"blk.0.ffn_down.weight": bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02),
         "blk.1.ffn_down.weight": bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02),
         "blk.0.attn_norm.weight": bf16_round(1 + 0.1 * rng.standard_normal(128).astype(np.float32))}
    _write_gguf(tmp_path / "full.gguf", {k: (v, "F32") for k, v in t.items()})
    _write_gguf(tmp_path / "q.gguf", {k: (v, "F32" if v.ndim == 1 else "Q8_0")
                                      for k, v in t.items()})
    if tamper:
        g = ig.GGUFIndex.open(str(tmp_path / "q.gguf"))
        ti = g.reader.tensors[g["blk.1.ffn_down.weight"].index]
        off = int(ti.data_offset) + 34 * 5 + 2 + 7      # 6 番目のブロックの 8 番目の符号
        del g
        with open(tmp_path / "q.gguf", "r+b") as fh:
            fh.seek(off)
            b = fh.read(1)[0]
            fh.seek(off)
            fh.write(bytes([(b + 3) & 0xFF]))
    return str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")


def test_gguf_q8_0_own_pair(tmp_path):
    f, q = _gguf_pair(tmp_path)
    res = run_quantstatic(f, q)["results"]
    agg = res["summary"]["aggregate"]
    assert res["counts"]["by_kind"] == {"affine": 2, "unquantized": 1}
    assert agg["n_over_half_unexplained"] == 0 and agg["n_over_one"] == 0
    # 参照実装 (Q8_0) は丸める前のスケールで符号を決めるので、0.5 をわずかに超える要素や、格納された
    # スケールの下での最近接と違う符号はありうる。0.5 超はすべてスケールの F16 丸めの幅に収まる
    rq = res["summary"]["requant"]
    assert (rq["n_attempted"], rq["n_reproduced"], rq["n_not_reproduced"], rq["not_reproduced"],
            rq["not_attempted_reasons"], rq["no_guarantee"]["count"]) == (2, 2, 0, [], {}, 0)
    for r in res["rows"]:
        if r["kind"] == "affine":
            assert r["scheme"]["decoder_selfcheck_mismatch"] == 0
            # N は「格納スケールでの最近接」なので、参照実装の誤差とは一致しない (比は 1 の前後)
            assert 0.95 < r["spectral"]["ratio"] < 1.05


def test_gguf_selfcheck_in_chunks_matches_whole(monkeypatch):
    """復元の自己確認 (scheme.decoder_selfcheck_mismatch) をかたまりごとに数えても、テンソル全体を一度に計算した
    式と同じ数になる (大きなテンソルでメモリを節約するために分けて数える。値は同じ)。step 0 の要素、
    組み立て直しが合わない要素、かたまりの境をまたぐ形を含める。"""
    from kbi.checks.quantformats import gguf as qg
    rng = np.random.default_rng(5)
    shape = (37, 96)                                     # 3552 要素。かたまり 1000 で 4 つに分かれ、端が半端
    step = (rng.standard_normal(shape) * 1e-3).astype(np.float32)
    step[rng.random(shape) < 0.05] = 0.0
    off = (rng.standard_normal(shape) * 1e-3).astype(np.float32)
    level = rng.integers(-8, 8, shape).astype(np.float32)
    Y = (step * level + off).astype(np.float32)
    bad = rng.random(shape) < 0.02                       # 格子から外れた値 (自己確認が合わない)
    # かたまり 1000 の各かたまりの最後と最初の要素も必ず外れた値にする (境の 1 要素を落とす数え方を見つけるため)
    edge = np.array([0, 999, 1000, 1999, 2000, 2999, 3000, Y.size - 1])
    bad.flat[edge] = True
    step.flat[edge] = np.float32(1e-3)
    Y.flat[edge] = (step.flat[edge] * level.flat[edge] + off.flat[edge]).astype(np.float32)
    Y[bad] += np.float32(3e-4)

    def whole(Y, step, off):                             # 従来の式 (全体を一度に)
        lv = np.rint((Y.astype(np.float64) - off) / np.where(step == 0, 1, step))
        return int(((step * lv.astype(np.float32) + off).astype(np.float32) != Y).sum())
    want = whole(Y, step, off)
    assert want > 0
    ok = Y.copy()                                        # 境の要素がどれも数に入っている
    ok.flat[edge] = (step.flat[edge] * level.flat[edge] + off.flat[edge]).astype(np.float32)
    assert whole(ok, step, off) == want - len(edge)
    monkeypatch.setattr(qg, "CHUNK_ELEMS", 1000)
    assert qg._selfcheck_mismatch(Y, step, off) == want
    monkeypatch.setattr(qg, "CHUNK_ELEMS", 1 << 23)
    assert qg._selfcheck_mismatch(Y, step, off) == want


def test_gguf_tampered_byte_detected(tmp_path):
    (tmp_path / "clean").mkdir()
    fc, qc = _gguf_pair(tmp_path / "clean")
    base = next(r for r in run_quantstatic(fc, qc)["results"]["rows"]
                if r["tensor"] == "blk.1.ffn_down.weight")["stats"]["n_code_mismatch"]
    f, q = _gguf_pair(tmp_path, tamper=True)
    res = run_quantstatic(f, q)["results"]
    s = res["summary"]
    assert s["tensors_with_unexplained"]["names"] == ["blk.1.ffn_down.weight"]
    assert s["requant"]["not_reproduced"] == ["blk.1.ffn_down.weight"]
    r = next(r for r in res["rows"] if r["tensor"] == "blk.1.ffn_down.weight")
    assert r["stats"]["n_over_one"] == 1 and r["stats"]["n_code_mismatch"] == base + 1
    assert r["stats"]["n_over_half_unexplained"] == 1
    assert r["requant"]["n_bytes_differ"] == 1


# --------------------------------------------------------------------------- GGUF: F16 のスケールが正規数でないブロック

SUB_TYPES = ("Q8_0", "Q4_0", "Q5_0", "Q4_1", "Q5_1")
SUB_N = {"Q8_0": 127, "Q4_0": 8, "Q5_0": 16, "Q4_1": 15, "Q5_1": 31}      # 期待ステップの規則の n
SUB_BOUND = {"Q8_0": 3.8e-6, "Q5_1": 1.0e-6, "Q5_0": 5.0e-7, "Q4_1": 5.0e-7, "Q4_0": 2.6e-7}   # 文書の上限
D25 = 2.0 ** -25
SLACK = 2.0 ** -20
U16 = 2.0 ** -11


def _small_scale_weights(seed=2):
    """ブロック (32 要素) ごとに大きさを変えた重み: 正規数・非正規数・0 (値のある・すべて 0) のスケールのブロックを含む。"""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((8, 256)).astype(np.float32)
    mags = np.array([0.02, 1e-3, 3e-4, 3e-5, 3e-6, 1e-7, 1e-8, 1e-9, 0.0], np.float32)
    b = w.reshape(-1, 32)
    b *= mags[np.arange(b.shape[0]) % len(mags)][:, None]
    return b.reshape(w.shape)


def test_gguf_subnormal_scale_blocks_no_false_alarm(tmp_path, monkeypatch):
    """Q8_0 / Q4_0 / Q5_0 / Q4_1 / Q5_1 の参照量子化器は丸める前のスケールで符号を決める。F16 のスケールが非正規数・0 の
    ブロックでは丸めの誤差が相対でなく絶対になる。格納された符号から決める幅で「説明できない」は 0 件になり、
    再量子化はバイト一致のまま。幅を広げる仕組みを切ると、同じ要素が「説明できない」に数えられることも確かめる。"""
    from kbi.checks.quantformats import measure as qm
    w = _small_scale_weights()
    names = {qt: f"blk.{i}.ffn_down.weight" for i, qt in enumerate(SUB_TYPES)}
    _write_gguf(tmp_path / "full.gguf", {n: (w, "F32") for n in names.values()}, n_blocks=len(names))
    _write_gguf(tmp_path / "q.gguf", {n: (w, qt) for qt, n in names.items()}, n_blocks=len(names))
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    rep = run_quantstatic(f, q, spectral=False)
    rows = {r["tensor"]: r for r in rep["results"]["rows"]}
    assert "subnormal_scale" in rep["params"]
    # 説明できた要素はあるが、再量子化でバイト一致を確かめたので注記は出ない
    assert not any("smallest normal" in n for n in rep["results"]["verdict_notes"])
    for qt, n in names.items():
        r = rows[n]
        s = r["stats"]
        assert r["requant"]["reproduced"] is True, qt
        assert s["n_over_half_unexplained"] == 0 and s["n_code_mismatch_unexplained"] == 0, (qt, s)
        sub = s["subnormal_scale"]
        assert 0 < sub["n_zero_scale"] < sub["n_elements"] < w.size, (qt, sub)
        assert sub["n_over_half_explained"] > 0, (qt, sub)
        assert s["n_zero_step_nonzero"] > 0            # 記録は残る (スケール 0 で値のある要素)
    monkeypatch.setattr(qm, "F16_MIN_NORMAL", 0.0)      # 幅を広げない (従来の式)
    old = {r["tensor"]: r["stats"] for r in run_quantstatic(f, q, spectral=False)["results"]["rows"]}
    for qt, n in names.items():
        assert old[n]["n_over_half_unexplained"] > 0, qt
        assert "subnormal_scale" not in old[n]
        assert old[n]["n_over_half_unexplained"] - rows[n]["stats"]["n_over_half_unexplained"] == \
            rows[n]["stats"]["subnormal_scale"]["n_over_half_explained"]
        assert old[n]["n_code_mismatch_unexplained"] - rows[n]["stats"]["n_code_mismatch_unexplained"] == \
            rows[n]["stats"]["subnormal_scale"]["n_code_mismatch_explained"]


def test_gguf_normal_scale_report_bytes_unchanged(tmp_path, monkeypatch):
    """正規数のスケールのブロックだけの入力では、幅を広げる仕組みがあっても無くても、レポートはバイト同一
    (stats.subnormal_scale も params.subnormal_scale も出ない)。"""
    from kbi.checks.quantformats import measure as qm
    rng = np.random.default_rng(4)
    t = {f"blk.{i}.ffn_down.weight": rng.standard_normal((16, 256)).astype(np.float32) * 0.05
         for i in range(len(SUB_TYPES))}
    _write_gguf(tmp_path / "full.gguf", {k: (v, "F32") for k, v in t.items()}, n_blocks=len(t))
    _write_gguf(tmp_path / "q.gguf", {k: (v, qt) for (k, v), qt in zip(t.items(), SUB_TYPES)}, n_blocks=len(t))
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    decl = {"kbi_declaration": "0.1", "quantstatic": {}}
    for rq in (True, False):
        rep = run_quantstatic(f, q, requant=rq, declaration=decl)
        assert "subnormal_scale" not in rep["params"]
        assert not any("subnormal_scale" in (r.get("stats") or {}) for r in rep["results"]["rows"])
        determinism.write_report(str(tmp_path / f"new{rq}.json"), rep)
        with monkeypatch.context() as m:
            m.setattr(qm, "F16_MIN_NORMAL", 0.0)
            determinism.write_report(str(tmp_path / f"old{rq}.json"),
                                     run_quantstatic(f, q, requant=rq, declaration=decl))
        assert filecmp.cmp(tmp_path / f"new{rq}.json", tmp_path / f"old{rq}.json", shallow=False)


def _aff(qt, x, y, step, off=None):
    """measure_affine を 1 行 32 要素 (小ブロック 1 つ) で。x / y / step / off は float64。"""
    from kbi.checks.quantformats import measure as qm
    lo, hi = ige.AFFINE_TYPES[qt][1]
    x = np.asarray(x, np.float64).reshape(1, -1)
    y = np.asarray(y, np.float64).reshape(1, -1)
    st = np.broadcast_to(np.asarray(step, np.float64), x.shape).copy()
    of = np.zeros_like(x) if off is None else np.broadcast_to(np.asarray(off, np.float64), x.shape).copy()
    return qm.measure_affine(x, y, st, of, lo, hi, True, False, qtype=qt)[0]


def _one_elem(qt, step, level, err, off=0.0):
    """32 要素のうち 1 つだけ誤差 err を持たせたブロック (ほかは格子の上)。"""
    y = np.full(32, off + level * step)
    x = y.copy()
    x[3] += err
    return _aff(qt, x, y, step, off)


@pytest.mark.parametrize("qt", SUB_TYPES)
def test_subnormal_scale_tolerance_edges(qt):
    """幅の境目の両側: 非正規数のスケール (|level| は n で頭打ち) と 0 のスケール。最小値つきの型は格納された min の
    丸め (u·|off| + 2^-25) を足す。境の内側は説明でき、外側は「説明できない」のまま。"""
    n = SUB_N[qt]
    hi = ige.AFFINE_TYPES[qt][1][1]
    has_off = qt in ("Q4_1", "Q5_1")
    off = float(np.float16(0.3)) if has_off else 0.0
    o = U16 * abs(off) + D25 if has_off else 0.0
    s = 2.0 ** -20
    level = hi - 1
    tol = (0.5 * s + (min(abs(level), n) + 0.5) * D25) * (1 + SLACK) + o
    assert tol > 0.5 * s
    inside = _one_elem(qt, s, level, tol * (1 - 2.0 ** -30), off)
    outside = _one_elem(qt, s, level, tol * (1 + 2.0 ** -30), off)
    assert inside["n_over_half"] == 1 and inside["n_over_half_unexplained"] == 0
    assert inside["subnormal_scale"]["n_over_half_explained"] == 1
    assert inside["subnormal_scale"]["max_abs_error_explained"] == pytest.approx(tol * (1 - 2.0 ** -30), rel=1e-9)
    assert outside["subnormal_scale"]["max_abs_error_explained"] is None
    # 同じブロックに説明できない大きな誤差があっても、max_abs_error_explained は説明できたものの中の最大
    y = np.full(32, off + level * s)
    x = y.copy()
    x[3] += tol * (1 - 2.0 ** -30)
    x[7] -= 3 * tol
    both = _aff(qt, x, y, s, off)
    assert both["n_over_half_unexplained"] == 1 and both["subnormal_scale"]["n_over_half_explained"] == 1
    assert both["subnormal_scale"]["max_abs_error_explained"] == pytest.approx(tol * (1 - 2.0 ** -30), rel=1e-9)
    assert outside["n_over_half_unexplained"] == 1
    assert outside["subnormal_scale"]["n_over_half_explained"] == 0
    # スケール 0 (d16 = 0 は丸める前の d ≤ 2^-25): |x − off| ≤ n·2^-25 (と余裕) まで
    tol0 = n * D25 * (1 + SLACK) + o
    z_in = _one_elem(qt, 0.0, 0, tol0 * (1 - 2.0 ** -30), off)
    z_out = _one_elem(qt, 0.0, 0, tol0 * (1 + 2.0 ** -30), off)
    assert z_in["n_zero_step_nonzero"] == 1 and z_in["n_over_half_unexplained"] == 0
    assert z_in["subnormal_scale"]["n_zero_scale"] == 32
    assert z_out["n_zero_step_nonzero"] == 1 and z_out["n_over_half_unexplained"] == 1
    assert z_out["max_dev_steps"] == float("inf")
    # |level| = n ちょうど (頭打ちの内側の境)。範囲の端に当たらない向きにずらす
    lo = ige.AFFINE_TYPES[qt][1][0]
    ln = n if n <= hi else -n
    assert lo <= ln <= hi
    tn = (0.5 * s + (n + 0.5) * D25) * (1 + SLACK) + o
    sg = -1.0 if ln > 0 else 1.0
    n_in = _one_elem(qt, s, ln, sg * tn * (1 - 2.0 ** -30), off)
    n_out = _one_elem(qt, s, ln, sg * tn * (1 + 2.0 ** -30), off)
    assert n_in["n_over_half_unexplained"] == 0 and n_in["subnormal_scale"]["n_over_half_explained"] == 1
    assert n_out["n_over_half_unexplained"] == 1


def test_subnormal_scale_nonfinite_elements_not_counted():
    """該当ブロックの中の有限でない要素は新しい幅の対象にも記録の要素の数にも入れない。"""
    y = np.arange(32, dtype=np.float64) * 2.0 ** -20
    x = y.copy()
    x[0] = np.nan
    st = _aff("Q8_0", x, y, 2.0 ** -20)
    assert st["subnormal_scale"]["n_elements"] == 31


@pytest.mark.parametrize("qt", SUB_TYPES)
def test_subnormal_scale_widening_bound(qt):
    """文書に書いた上限: 正規数のブロックの式の 0.5·|step| + u·|off| に対する広がりは、最大の非正規数のスケールと最大の
    |level| でも 1 要素あたり SUB_BOUND 未満 (それを超える誤差は「説明できない」)。|level| は n で頭打ちにする。"""
    lo, hi = ige.AFFINE_TYPES[qt][1]
    has_off = qt in ("Q4_1", "Q5_1")
    off = float(np.float16(0.3)) if has_off else 0.0
    s = 2.0 ** -14 - 2.0 ** -24                          # 最大の非正規数
    for level in {lo, hi - 1, -hi if lo < 0 else hi - 1}:
        r = _one_elem(qt, s, level, 0.5 * s + U16 * abs(off) + SUB_BOUND[qt], off)
        assert r["n_over_half_unexplained"] == 1, (qt, level)
    z = _one_elem(qt, 0.0, 0, U16 * abs(off) + SUB_BOUND[qt], off)
    assert z["n_over_half_unexplained"] == 1


def test_subnormal_scale_region_starts_below_smallest_normal():
    """区分の境: スケール 2^-14 (最小の正規数) のブロックは従来の式のまま (記録も出さない)。その 1 つ下 (最大の非正規数)
    から新しい幅になる。"""
    from kbi.checks.quantformats import measure as qm
    rng = np.random.default_rng(8)
    for s, want in ((2.0 ** -14, False), (2.0 ** -14 - 2.0 ** -24, True)):
        lv = rng.integers(-127, 128, 32).astype(np.float64)
        y = lv * s
        x = y + rng.uniform(-0.6, 0.6, 32) * s
        st = _aff("Q8_0", x, y, s)
        assert ("subnormal_scale" in st) is want
        if not want:                                     # 従来の式 (幅を広げる仕組みを切ったもの) と同一
            old = qm.F16_MIN_NORMAL
            try:
                qm.F16_MIN_NORMAL = 0.0
                ref = _aff("Q8_0", x, y, s)
            finally:
                qm.F16_MIN_NORMAL = old
            assert st == ref


def test_subnormal_scale_zero_after_rounding_edge():
    """丸める前の d が 2^-25 ちょうど (F16 で 0 に丸まる) と、その 1 つ上 (最小の非正規数 2^-24 に丸まる)。どちらも
    参照量子化器の出力は「説明できない」0 件。"""
    from kbi.core.io_gguf import QT
    for amax, d16, nzero in ((127 * D25, 0.0, 32),
                             (float(np.nextafter(np.float32(127 * D25), np.float32(1))), 2.0 ** -24, 0)):
        rng = np.random.default_rng(1)
        x = (rng.uniform(-1, 1, 32) * amax).astype(np.float32)
        x[0] = np.float32(amax)
        raw = np.ascontiguousarray(gguf.quants.quantize(x.reshape(1, 32), QT["Q8_0"]))
        step, off = ige.block_affine("Q8_0", raw.view(np.uint8).reshape(1, -1))
        assert float(step[0, 0]) == d16
        y = gguf.quants.dequantize(raw, QT["Q8_0"]).reshape(1, 32)
        st = _aff("Q8_0", x, y, step, off)
        assert st["n_over_half_unexplained"] == 0 and st["n_code_mismatch_unexplained"] == 0
        assert st["subnormal_scale"]["n_zero_scale"] == nzero and st["subnormal_scale"]["n_elements"] == 32


def _q8_block0(d16_exp, code=100, seed=3):
    """1 行目の最初のブロックだけ、スケールが 2^d16_exp ちょうどになる Q8_0 の重み (ほかは正規数のスケール)。
    その 6 番目の要素の符号は code。"""
    rng = np.random.default_rng(seed)
    w = (rng.standard_normal((4, 256)) * 0.02).astype(np.float32)
    d = 2.0 ** d16_exp
    lv = rng.integers(-120, 121, 32).astype(np.float64)
    lv[0], lv[5] = 127, code
    w[0, :32] = ((lv + rng.uniform(-0.3, 0.3, 32) * (lv != 127) * (lv != code)) * d).astype(np.float32)
    return w


def _bump_code(path, name, byte_in_block):
    g = ig.GGUFIndex.open(str(path))
    ti = g.reader.tensors[g[name].index]
    off = int(ti.data_offset) + 2 + byte_in_block            # 最初のブロック: d (2 バイト) の後の符号
    del g
    with open(path, "r+b") as fh:
        fh.seek(off)
        b = fh.read(1)[0]
        fh.seek(off)
        fh.write(bytes([(b + 1) & 0xFF]))


@pytest.mark.parametrize("d16_exp, caught_by_rule", [(-15, True), (-24, False)])
def test_subnormal_scale_code_shift(tmp_path, d16_exp, caught_by_rule):
    """非正規数のスケールのブロックで符号を 1 つずらす。2^-15 では幅 (半ステップ + 101.5·2^-25) を超えるので
    「説明できない」で見つかる。2^-24 では符号をほぼ問わない幅なのでこの規則では見つからず (文書どおりの余地)、
    再量子化のバイトの照合で見つかる。再量子化を切ると、その旨が verdict の注記に出る。"""
    name = "blk.0.ffn_down.weight"
    w = _q8_block0(d16_exp)
    _write_gguf(tmp_path / "full.gguf", {name: (w, "F32")})
    _write_gguf(tmp_path / "q.gguf", {name: (w, "Q8_0")})
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    clean = run_quantstatic(f, q, spectral=False)["results"]["rows"][0]
    assert clean["requant"]["reproduced"] is True and clean["stats"]["n_over_half_unexplained"] == 0
    assert clean["stats"]["subnormal_scale"]["n_elements"] == 32
    _bump_code(tmp_path / "q.gguf", name, 5)
    decl = {"kbi_declaration": "0.1", "quantstatic": {}}
    res = run_quantstatic(f, q, spectral=False, declaration=decl)["results"]
    r = res["rows"][0]
    assert r["requant"]["reproduced"] is False and r["requant"]["n_bytes_differ"] == 1
    assert res["verdict"] == "fail"
    assert r["stats"]["n_over_half_unexplained"] == (1 if caught_by_rule else 0)
    norq = run_quantstatic(f, q, spectral=False, declaration=decl, requant=False)["results"]
    notes = [n for n in norq["verdict_notes"] if "smallest normal" in n]
    if caught_by_rule:
        assert norq["verdict"] == "fail"
    else:
        assert norq["verdict"] != "fail" and len(notes) == 1 and name in notes[0]


def test_subnormal_scale_note_when_requant_not_reproduced(tmp_path):
    """再量子化を試みてバイトが再現せず、宣言で require_requant_reproduced を外した実行: 新しい幅で説明できた要素が
    あれば、バイト一致を確かめていない旨を verdict の注記に出す (判定は変えない)。既定の宣言 (fail) でも同じ注記。"""
    name = "blk.0.ffn_down.weight"
    w = _q8_block0(-24)
    _write_gguf(tmp_path / "full.gguf", {name: (w, "F32")})
    _write_gguf(tmp_path / "q.gguf", {name: (w, "Q8_0")})
    _bump_code(tmp_path / "q.gguf", name, 5)
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    decl = {"kbi_declaration": "0.1", "quantstatic": {"require_requant_reproduced": False,
                                                      "step_ratio_range": [0.5, 2.0], "max_block_rel_error": 0.5}}
    res = run_quantstatic(f, q, spectral=False, declaration=decl)["results"]
    r = res["rows"][0]
    assert r["requant"]["attempted"] is True and r["requant"]["reproduced"] is False
    sub = r["stats"]["subnormal_scale"]
    assert sub["n_over_half_explained"] + sub["n_code_mismatch_explained"] > 0
    assert res["verdict"] == "consistent_with_self_measurement"
    notes = [n for n in res["verdict_notes"] if "smallest normal" in n]
    assert len(notes) == 1 and name in notes[0] and "without reproducing the bytes" in notes[0]


def test_subnormal_scale_note_stays_on_screen(tmp_path, monkeypatch):
    """正規数でないスケールの幅に頼った注記は、前に注記が多くても画面に出る先頭 SCREEN_NOTES 件の中に置く。ほかの注記の
    順は変えず、レポートには全部残る。前の注記が少なければ位置は変わらない。"""
    name = "blk.0.ffn_down.weight"
    w = _q8_block0(-24)
    _write_gguf(tmp_path / "full.gguf", {name: (w, "F32")})
    _write_gguf(tmp_path / "q.gguf", {name: (w, "Q8_0")})
    _bump_code(tmp_path / "q.gguf", name, 5)
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    decl = {"kbi_declaration": "0.1", "quantstatic": {"require_requant_reproduced": False,
                                                      "step_ratio_range": [0.5, 2.0], "max_block_rel_error": 0.5}}
    base = run_quantstatic(f, q, spectral=False, declaration=decl)["results"]["verdict_notes"]
    extra = [f"extra note {i}" for i in range(QS.SCREEN_NOTES + 2)]
    monkeypatch.setattr(QS, "_grid_verdict_notes", lambda rows: list(extra))
    res = run_quantstatic(f, q, spectral=False, declaration=decl)["results"]
    vn = res["verdict_notes"]
    sub = [i for i, n in enumerate(vn) if "smallest normal" in n]
    assert len(sub) == 1 and sub[0] < QS.SCREEN_NOTES
    assert [n for n in vn if n.startswith("extra note")] == extra and len(vn) == len(base) + len(extra)
    assert res["declaration_check"]["verdict_notes"] == vn
    # 前提: 前に出さなければ画面の外。ほかの注記の順は前に出さないときと同じ
    monkeypatch.setattr(QS, "_keep_on_screen", lambda v, keep, window: list(v))
    old = run_quantstatic(f, q, spectral=False, declaration=decl)["results"]["verdict_notes"]
    assert [i for i, n in enumerate(old) if "smallest normal" in n][0] >= QS.SCREEN_NOTES
    assert [n for n in vn if "smallest normal" not in n] == [n for n in old if "smallest normal" not in n]
    # 前の注記が少ないときは、末尾のまま (従来の並び)
    assert [i for i, n in enumerate(base) if "smallest normal" in n] == [len(base) - 1]


def test_keep_on_screen_moves_only_notes_off_screen():
    keep = ["k"]
    assert QS._keep_on_screen(["a", "k", "b"], keep, 5) == ["a", "k", "b"]
    assert QS._keep_on_screen(list("abcdefg") + ["k"], keep, 5) == list("abcd") + ["k"] + list("efg")
    assert QS._keep_on_screen(list("abcdefg") + ["k"], keep, 3) == list("ab") + ["k"] + list("cdefg")
    assert QS._keep_on_screen(list("abcdef"), keep, 5) == list("abcdef")       # keep の無い並びは変えない
    assert QS._keep_on_screen(list("abcdefg") + ["k", "m"], ["k", "m"], 5) == list("abc") + ["k", "m"] + list("defg")
    assert QS._keep_on_screen(list("ab"), [], 5) == ["a", "b"]


def test_subnormal_verdict_note_conditions():
    """注記の条件: 新しい幅で説明できた要素 (0.5 超か符号の不一致) があり、バイト一致を再量子化で確かめていない
    (試みていない、または試みて再現しなかった) テンソルだけ。"""
    def row(name, oh, cm, rq):
        return {"tensor": name, "stats": {"subnormal_scale": {"n_elements": 32, "n_zero_scale": 0,
                                                              "n_over_half_explained": oh,
                                                              "n_code_mismatch_explained": cm,
                                                              "max_abs_error_explained": None}},
                "requant": rq}
    from kbi.checks import quantstatic as QS
    notes = QS._subnormal_verdict_notes
    tried_ok = {"attempted": True, "reproduced": True}
    tried_ok_b = {"attempted": True, "bytes_identical": True}
    tried_bad = {"attempted": True, "reproduced": False, "n_bytes_differ": 1}
    not_tried = {"attempted": False, "reason": "disabled"}
    assert notes([row("a", 1, 0, tried_ok), row("b", 0, 1, tried_ok_b), row("c", 0, 0, not_tried),
                  row("d", 0, 0, tried_bad)]) == []
    for oh, cm in ((1, 0), (0, 1)):
        n = notes([row("a", oh, cm, not_tried)])
        assert len(n) == 1 and "were not re-quantized, so nothing checked" in n[0]
        n = notes([row("a", oh, cm, tried_bad)])
        assert len(n) == 1 and "re-quantized without reproducing the bytes" in n[0]
    n = notes([row("a", 1, 0, not_tried), row("b", 0, 1, tried_bad), row("c", 1, 1, tried_ok)])
    assert len(n) == 1 and n[0].startswith("2 tensor(s)") and "(1 of them)" in n[0] and n[0].endswith("(e.g. a, b)")


def test_subnormal_scale_not_applied_to_k_types(tmp_path, monkeypatch):
    """K 系 (格納後のスケールで符号を決める) には新しい幅を当てない: スケールが 2^-14 未満でも記録は出ず、結果は従来の
    式と同一。"""
    from _kquant_synth import q4k_pack            # 素朴な Q4_K の量子化器 (テストの補助)
    from kbi.checks.quantformats import measure as qm
    # measure_affine を K 系の呼び方 (codes_from_unrounded = False) で: 半ステップを少し超える要素は説明できないまま
    lo, hi = ige.AFFINE_TYPES["Q4_K"][1]
    s = 2.0 ** -20
    y = np.full((1, 32), 5 * s)
    x = y.copy()
    x[0, 3] += 0.5 * s + 4 * D25
    st = qm.measure_affine(x, y, np.full((1, 32), s), np.zeros((1, 32)), lo, hi, False, False, qtype="Q4_K")[0]
    assert "subnormal_scale" not in st
    assert st["n_over_half_unexplained"] == 1
    # ファイルを通しても (ごく小さい値の Q4_K): 記録も params も出ず、従来の式とバイト同一
    rng = np.random.default_rng(6)
    X = (rng.standard_normal((4, 256)) * 1e-4).astype(np.float32)     # 格納されたステップ d·sc は 2^-14 未満
    name = "blk.0.ffn_down.weight"
    _write_gguf_raw(tmp_path / "full.gguf", {name: (X, "F32")})
    _write_gguf_raw(tmp_path / "q.gguf", {name: (q4k_pack(X), "Q4_K")})
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    rep = run_quantstatic(f, q, spectral=False)
    row = rep["results"]["rows"][0]
    assert row["kind"] == "affine" and row["stats"]["n_zero_step_nonzero"] == 0
    raw = q4k_pack(X)
    step, _ = ige.block_affine("Q4_K", raw.view(np.uint8).reshape(raw.shape[0], -1))
    assert 0 < float(np.abs(step).max()) < 2.0 ** -14
    assert "subnormal_scale" not in row["stats"] and "subnormal_scale" not in rep["params"]
    determinism.write_report(str(tmp_path / "new.json"), rep)
    monkeypatch.setattr(qm, "F16_MIN_NORMAL", 0.0)
    determinism.write_report(str(tmp_path / "old.json"), run_quantstatic(f, q, spectral=False))
    assert filecmp.cmp(tmp_path / "new.json", tmp_path / "old.json", shallow=False)


# --------------------------------------------------------------------------- GGUF: K 系の格納 step 0 の小ブロック

K_TYPES = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")
K_SC = {"Q2_K": 15, "Q3_K": 32, "Q4_K": 63, "Q5_K": 63, "Q6_K": 128}       # 小ブロックの scale の符号の最大
K_SCMIN = {"Q2_K": 15, "Q4_K": 63, "Q5_K": 63}                            # min の符号の最大 (最小値つきの型)
K_N = {"Q2_K": 3, "Q3_K": 4, "Q4_K": 15, "Q5_K": 31, "Q6_K": 32}          # 期待ステップの規則の n
K_W = {"Q2_K": 2 / 15, "Q3_K": 2.5 / 32, "Q4_K": 8 / 63, "Q5_K": 16 / 63, "Q6_K": 16.5 / 128}  # 最大の step に対する幅


def _k_small_add(qt, S, off_max):
    """格納 d・dmin が非正規数の範囲の超ブロックで足す絶対の幅 (文書の式): 0 < S < SC·2^-14 なら (n + 1)/2·2^-25、最小値つきの型で
    最大 |offset| < SCMIN·2^-14 なら (SCMIN + 0.5)·2^-25。"""
    a = (K_N[qt] + 1) / 2 * D25 if 0 < S < K_SC[qt] * 2.0 ** -14 else 0.0
    if qt in K_SCMIN and off_max < K_SCMIN[qt] * 2.0 ** -14:
        a += (K_SCMIN[qt] + 0.5) * D25
    return a


def _k_thr(qt, S, off_max, small=True):
    """文書の幅 (measure.py とは独立に書いた式): 最大の step S > 0 なら K_W·S + m、0 なら (n + 1)·SC·2^-25 + m。
    small: 非正規数の d・dmin の絶対の幅 (_k_small_add) も足す。"""
    m = 0.5 * off_max / K_SCMIN[qt] if qt in K_SCMIN else 0.0
    return ((K_W[qt] * S if S > 0 else (K_N[qt] + 1) * K_SC[qt] * D25) + m
            + (_k_small_add(qt, S, off_max) if small else 0.0))


def _kblock(qt, S=2.0 ** -6, errs=None, zero_sb=False, off_max=0.25, off_z=0.0625, patch=None):
    """measure_affine に渡す 1 超ブロック (256 要素)。小ブロック 0 が最大の step S、小ブロック 1 が step 0 (復元値 =
    offset)、ほかは S/2 (zero_sb なら全部 0)。step 0 でない所の x は格子の上 (level 1)。小ブロック 1 の要素 i に errs[i]
    の誤差 (ほかは 0)。最小値つきの型は offset を持たせる (最大 |offset| = off_max)。patch(x, y, st, off) で書き換え。"""
    from kbi.checks.quantformats import measure as qm
    sub = ige.SUBBLOCK[qt]
    lo, hi = ige.AFFINE_TYPES[qt][1]
    st = np.full(256, S / 2)
    st[:sub] = S
    st[sub:2 * sub] = 0.0
    if zero_sb:
        st[:] = 0.0
    off = np.zeros(256)
    if qt in K_SCMIN:
        off[:] = -off_max / 4
        off[:sub] = -off_max
        off[sub:2 * sub] = -off_z
    y = off + st
    x = y.copy()
    for i, e in (errs or {}).items():
        x[sub + i] += e
    if patch:
        patch(x, y, st, off)
    a = [v.reshape(1, -1) for v in (x, y, st, off)]
    return qm.measure_affine(*a, lo, hi, False, False, qtype=qt)[0]


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_zero_step_threshold_edges(qt):
    """K 系の step 0 の小ブロック: 幅 (最大の step ÷ SC を単位に、型ごと) の内側は説明でき、その小ブロックは比と
    相対誤差の統計から外れる。外側は今までどおり「説明できない」で、比 0 のブロックが統計に残る。どちらも
    max_dev_steps は inf、n_zero_step_nonzero は 1 のまま。"""
    S = 2.0 ** -6
    thr = _k_thr(qt, S, 0.25)
    assert 0.07 * S < thr - (0.5 * 0.25 / K_SCMIN[qt] if qt in K_SCMIN else 0) < 0.26 * S
    for e, ok in ((thr * (1 - 2.0 ** -30), True), (thr * (1 + 2.0 ** -30), False),
                  (-thr * (1 - 2.0 ** -30), True), (-thr * (1 + 2.0 ** -30), False)):
        s = _kblock(qt, S, {5: e})
        kz, bl = s["k_zero_step"], s["blocks"]
        assert s["n_zero_step_nonzero"] == 1 and s["max_dev_steps"] == float("inf")
        assert kz["n_nonzero_error"] == 1 and kz["n_elements"] == ige.SUBBLOCK[qt]
        assert s["n_over_half_unexplained"] == (0 if ok else 1), (qt, e)
        assert s["n_over_half_beyond_scale_rounding"] == (0 if ok else 1)
        assert kz["n_explained"] == (1 if ok else 0)
        assert kz["n_subblocks_explained"] == (1 if ok else 0)
        assert bl.get("n_zero_step_explained", 0) == (1 if ok else 0)
        assert bl["step_ratio"]["hist"]["[0,0.125)"] == (0 if ok else 1)
        if ok:
            assert kz["max_error_over_max_step"] == pytest.approx(abs(e) / S)
        else:
            assert kz["max_error_over_max_step"] is None and bl["step_ratio"]["min"] == 0.0


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_zero_superblock_edges(qt):
    """超ブロックの最大の step が 0 (F16 の d が 0 に丸まった) なら、幅は絶対の (n + 1)·SC·2^-25 (+ 最小値つきの型は
    格納された min の丸めの半分)。境の両側。"""
    om = 2.0 ** -20
    thr = _k_thr(qt, 0.0, om)
    for e, ok in ((thr * (1 - 2.0 ** -30), True), (thr * (1 + 2.0 ** -30), False)):
        s = _kblock(qt, errs={0: e}, zero_sb=True, off_max=om, off_z=om / 2)
        z = s["k_zero_step"]["zero_superblock"]
        assert s["k_zero_step"]["n_elements"] == 0 and z["n_elements"] == 256
        assert z["n_nonzero_error"] == 1 and z["n_explained"] == (1 if ok else 0)
        assert s["n_over_half_unexplained"] == (0 if ok else 1)
        assert (z["max_abs_error_explained"] == pytest.approx(e)) if ok else z["max_abs_error_explained"] is None


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_zero_step_nonfinite_not_explained(qt):
    """有限でない値は「説明できた」に落ちない: (1) step 0 の小ブロックの x が NaN / inf の要素は数えず、その小ブロックは
    統計から外さない。(2) 同じ超ブロックに有限でない step (または offset) があれば、幅が決まらないので従来どおり
    「説明できない」。"""
    S = 2.0 ** -6
    e = 0.5 * _k_thr(qt, S, 0.25)
    sub = ige.SUBBLOCK[qt]
    for bad in (np.nan, np.inf, -np.inf):
        def p1(x, y, st, off, bad=bad):
            x[sub + 2] = bad
        s = _kblock(qt, S, {5: e}, patch=p1)
        kz = s["k_zero_step"]
        assert s["n_nonfinite"] == 1
        assert kz["n_elements"] == sub - 1 and kz["n_explained"] == 1 and kz["n_subblocks_explained"] == 0
        assert "n_zero_step_explained" not in s["blocks"]
    pats = [("step", lambda x, y, st, off: (st.__setitem__(slice(2 * sub, 3 * sub), np.inf),
                                            y.__setitem__(slice(2 * sub, 3 * sub), np.inf))),
            ("step_nan", lambda x, y, st, off: (st.__setitem__(slice(2 * sub, 3 * sub), np.nan),
                                                y.__setitem__(slice(2 * sub, 3 * sub), np.nan)))]
    if qt in K_SCMIN:
        pats.append(("offset", lambda x, y, st, off: (off.__setitem__(slice(2 * sub, 3 * sub), -np.inf),
                                                      y.__setitem__(slice(2 * sub, 3 * sub), -np.inf))))
    for what, p in pats:
        s = _kblock(qt, S, {5: e}, patch=p)
        kz = s["k_zero_step"]
        assert s["n_over_half_unexplained"] == 1, (qt, what)
        assert kz["n_nonzero_error"] == 1 and kz["n_explained"] == 0 and kz["n_subblocks_explained"] == 0
        assert "n_zero_step_explained" not in s["blocks"]


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_zero_step_other_blocks_unchanged(qt, monkeypatch):
    """幅の規則を外した (従来の) 結果と比べ、変わるのは step 0 の小ブロックにかかわる数だけ: 説明できない数と
    beyond_scale_rounding が説明できた数だけ減り、外した小ブロックが比の度数の [0,0.125) から抜ける。ほかの数
    (0.5 超、ずれの分布、切り詰め、テンソルの相対誤差、ブロック数) は同じ。"""
    from kbi.checks.quantformats import measure as qm
    S = 2.0 ** -6
    e = 0.9 * _k_thr(qt, S, 0.25)
    new = _kblock(qt, S, {5: e, 6: -e / 2})
    monkeypatch.setattr(qm, "K_ZERO_STEP_UNITS", {})
    old = _kblock(qt, S, {5: e, 6: -e / 2})
    assert "k_zero_step" not in old and "n_zero_step_explained" not in old["blocks"]
    assert old["n_over_half_unexplained"] - new["n_over_half_unexplained"] == new["k_zero_step"]["n_explained"] == 2
    assert old["n_over_half_beyond_scale_rounding"] - new["n_over_half_beyond_scale_rounding"] == 2
    for k in ("n_elements", "n_over_half", "n_over_one", "n_zero_step_nonzero", "max_dev_steps",
              "hist_dev_steps", "tensor_rel_error", "n_code_mismatch", "n_code_mismatch_unexplained"):
        assert old[k] == new[k], k
    ob, nb = old["blocks"], new["blocks"]
    for k in ("n_blocks", "n_expected_step_zero", "clipped_per_block", "offset_dev_steps_max"):
        assert ob[k] == nb[k], k
    oh, nh = ob["step_ratio"]["hist"], nb["step_ratio"]["hist"]
    assert oh["[0,0.125)"] - nh["[0,0.125)"] == 1 and {k: v for k, v in oh.items() if k != "[0,0.125)"} == \
        {k: v for k, v in nh.items() if k != "[0,0.125)"}
    assert sum(ob["block_rel_error"]["hist"].values()) - sum(nb["block_rel_error"]["hist"].values()) == 1


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_zero_step_all_zero_subblock_unchanged(qt, monkeypatch):
    """値がすべて 0 の step 0 の小ブロック (期待ステップ 0。復元値も 0) は該当しない: 記録も、統計から外すことも無く、
    規則を外した結果と同じ。"""
    from kbi.checks.quantformats import measure as qm
    new = _kblock(qt, off_z=0.0)
    assert "k_zero_step" not in new and "n_zero_step_explained" not in new["blocks"]
    assert new["blocks"]["n_expected_step_zero"] >= 1
    monkeypatch.setattr(qm, "K_ZERO_STEP_UNITS", {})
    assert _kblock(qt, off_z=0.0) == new


@pytest.fixture(scope="module")
def kq_blocks():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kquant_blocks.npz")
    if not os.path.exists(p):
        pytest.skip("tests/data/kquant_blocks.npz is missing (fixed K-quant blocks made with llama.cpp; see NOTICE)")
    return np.load(p)


def _write_gguf_raw(path, tensors: dict):
    """tensors: name → (生のブロック uint8 [行, 行のバイト数], qtype 名) か (float32, "F32")。"""
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(1)
    for n, (a, qt) in tensors.items():
        if qt == "F32":
            w.add_tensor(n, a.astype(np.float32))
        else:
            w.add_tensor(n, a, raw_dtype=gguf.GGMLQuantizationType[qt])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_k_zero_step_report_bytes_unchanged_without_zero_step(tmp_path, monkeypatch, kq_blocks):
    """格納 step 0 の小ブロックの無い K 系 (llama.cpp で作った固定データ 5 型) では、規則があっても無くても
    レポートはバイト同一で、stats.k_zero_step・params.k_zero_step・n_zero_step_explained は出ない。"""
    from kbi.checks.quantformats import measure as qm
    full, quant = {}, {}
    for i, qt in enumerate(K_TYPES):
        x, b = kq_blocks[f"{qt}/x"], kq_blocks[f"{qt}/blocks"]
        st, _ = ige.block_affine(qt, b)
        assert not (st == 0).any()
        n = f"blk.0.t{i}.weight"
        full[n] = (x, "F32")
        quant[n] = (b.reshape(x.shape[0], -1), qt)
    _write_gguf_raw(tmp_path / "full.gguf", full)
    _write_gguf_raw(tmp_path / "q.gguf", quant)
    f, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    decl = {"kbi_declaration": "0.1", "quantstatic": {"step_ratio_range": [0.1, 10.0], "max_block_rel_error": 2.0}}
    rep = run_quantstatic(f, q, declaration=decl)
    assert len(rep["results"]["rows"]) == 5
    assert "k_zero_step" not in rep["params"]
    assert not any("k_zero_step" in (r.get("stats") or {}) for r in rep["results"]["rows"])
    assert "n_zero_step_explained" not in json.dumps(rep)
    determinism.write_report(str(tmp_path / "new.json"), rep)
    monkeypatch.setattr(qm, "K_ZERO_STEP_UNITS", {})
    determinism.write_report(str(tmp_path / "old.json"), run_quantstatic(f, q, declaration=decl))
    assert filecmp.cmp(tmp_path / "new.json", tmp_path / "old.json", shallow=False)


def _q2k_blocks(sc_codes, m_codes, d, dmin, levels):
    """Q2_K の超ブロックを手で組む。sc_codes / m_codes: [nsb, 16] (0..15)、d / dmin: F16 で表せる値、
    levels: [nsb, 256] (0..3)。バイト配置は gguf-py の Q2_K.dequantize_blocks のとおり
    (scales 16 (下位 4 ビット sc・上位 4 ビット m)、qs 64、d、dmin)。"""
    nsb = len(sc_codes)
    out = np.zeros((nsb, 84), np.uint8)
    out[:, :16] = (np.asarray(sc_codes, np.uint8) & 0xF) | (np.asarray(m_codes, np.uint8) << 4)
    L = np.asarray(levels, np.uint8).reshape(nsb, 2, 4, 32)
    out[:, 16:80] = (L[:, :, 0] | (L[:, :, 1] << 2) | (L[:, :, 2] << 4) | (L[:, :, 3] << 6)).reshape(nsb, 64)
    out[:, 80:82] = np.full((nsb, 1), d, np.float16).view(np.uint8)
    out[:, 82:84] = np.full((nsb, 1), dmin, np.float16).view(np.uint8)
    return out


def _q2k_case(tmp_path, tag, sc, d, e_zero, seed=7, dmin=None, mc=None):
    """Q2_K の [2, 256] (超ブロック 2 つ): 小ブロック 1 だけ符号 0 (復元値は offset)。ほかの x は格子 ± 0.3 step。
    小ブロック 1 の x は offset から ±0.9·(幅) の範囲で、要素 0 だけ offset + e_zero。mc: min の符号 (16 個)。"""
    x, b, S, thr = _q2k_arrays(sc, d, e_zero, seed, dmin, mc)
    n = "blk.0.ffn_down.weight"
    _write_gguf_raw(tmp_path / f"full_{tag}.gguf", {n: (x, "F32")})
    _write_gguf_raw(tmp_path / f"q_{tag}.gguf", {n: (b.reshape(2, -1), "Q2_K")})
    return str(tmp_path / f"full_{tag}.gguf"), str(tmp_path / f"q_{tag}.gguf"), S, thr


def _q2k_arrays(sc, d, e_zero, seed=7, dmin=None, mc=None):
    """_q2k_case の中身 (ファイルに書かない): (x float32 [2, 256], ブロック, 最大の step, 幅)。"""
    rng = np.random.default_rng(seed)
    dmin = d / 8 if dmin is None else dmin
    mc = np.tile(np.array([15, 6] + [3] * 14 if mc is None else mc), (2, 1))
    scc = np.tile(np.asarray(sc), (2, 1))
    lv = rng.integers(0, 4, (2, 256))
    b = _q2k_blocks(scc, mc, d, dmin, lv)
    st, off = ige.block_affine("Q2_K", b)
    y = (st.astype(np.float64) * lv + off).astype(np.float32)
    S = float(np.abs(st).max())
    thr = _k_thr("Q2_K", S, float(np.abs(off).max()))
    x = y.astype(np.float64) + rng.uniform(-0.3, 0.3, y.shape) * st
    x[:, 16:32] = off[:, 16:32] + rng.uniform(-0.9, 0.9, (2, 16)) * thr
    x[0, 16] = off[0, 16] + e_zero
    return x.astype(np.float32), b, S, thr


Q2K_DECL = {"kbi_declaration": "0.1",
            "quantstatic": {"step_ratio_range": {"Q2_K": [0.3, 3.0]}, "max_block_rel_error": {"Q2_K": 0.9}}}


@pytest.mark.parametrize("inside", [True, False])
def test_k_zero_step_declared_ratio_range(tmp_path, monkeypatch, inside):
    """説明できた step 0 の小ブロックは step_ratio と block_rel_error から外れるので、K 系で必須の
    step_ratio_range を妥当な範囲で宣言しても落ちない (規則を外すと、既定の説明できない数と比の範囲の両方で落ちる)。
    幅を超える要素が 1 つあれば、その小ブロックは統計に残り (比 0)、説明できない数と比の範囲で落ちる。"""
    from kbi.checks.quantformats import measure as qm
    sc = [15, 0] + [8, 9, 10, 11, 12, 13, 14] * 2
    d = 2.0 ** -8
    S = d * 15
    thr = _k_thr("Q2_K", S, d / 8 * 15)
    f, q, S2, thr2 = _q2k_case(tmp_path, "a", sc, d, (0.95 if inside else 1.05) * thr)
    assert (S2, thr2) == (S, pytest.approx(thr))
    res = run_quantstatic(f, q, spectral=False, declaration=Q2K_DECL)["results"]
    r = res["rows"][0]
    s = r["stats"]
    assert s["n_zero_step_nonzero"] == 32 and s["k_zero_step"]["n_nonzero_error"] == 32
    if inside:
        assert s["n_over_half_unexplained"] == 0 and s["k_zero_step"]["n_explained"] == 32
        assert s["blocks"]["n_zero_step_explained"] == 2 and s["blocks"]["step_ratio"]["min"] > 0.3
        assert res["summary"]["blocks"]["by_quant_dtype"]["Q2_K"]["n_zero_step_explained"] == 2
        assert _rule(res, "step_ratio_range")["ok"] and _rule(res, "max_block_rel_error")["ok"]
        assert _rule(res, "max_n_over_half_unexplained")["ok"]
        kn = [n for n in res["verdict_notes"] if "K-quant sub-blocks" in n]
        assert len(kn) == 1 and kn[0].startswith("1 tensor(s)") and r["tensor"] in kn[0]
        monkeypatch.setattr(qm, "K_ZERO_STEP_UNITS", {})            # 規則を外すと (従来)
        old = run_quantstatic(f, q, spectral=False, declaration=Q2K_DECL)["results"]
        assert {"step_ratio_range", "max_n_over_half_unexplained"} <= _failed_rules(old)
        assert old["rows"][0]["stats"]["blocks"]["step_ratio"]["min"] == 0.0
    else:
        assert s["n_over_half_unexplained"] == 1 and s["k_zero_step"]["n_explained"] == 31
        assert s["blocks"]["n_zero_step_explained"] == 1 and s["blocks"]["step_ratio"]["min"] == 0.0
        assert {"step_ratio_range", "max_n_over_half_unexplained"} <= _failed_rules(res)
        assert res["verdict"] == "fail"


def test_k_zero_step_verdict_note_conditions():
    """注記は、幅で説明できた要素 (超ブロックの最大の step が 0 の所を含む) か、統計から外した小ブロックがある行だけ
    を数える。値の違いがあっても 1 つも説明できなければ出さない。"""
    from kbi.checks import quantstatic as QS

    def row(name, ex=0, ex0=0, sub=0):
        return {"tensor": name, "stats": {"k_zero_step": {
            "n_elements": 16, "n_nonzero_error": 1, "n_explained": ex, "max_error_over_max_step": None,
            "zero_superblock": {"n_elements": 0, "n_nonzero_error": 0, "n_explained": ex0,
                                "max_abs_error_explained": None},
            "n_subblocks_explained": sub}}}
    notes = QS._k_zero_step_verdict_notes
    assert notes([row("a"), {"tensor": "b", "stats": {}}]) == []
    for kw in ({"ex": 1}, {"ex0": 1}, {"sub": 1}):
        n = notes([row("a"), row("c", **kw)])
        assert len(n) == 1 and n[0].startswith("1 tensor(s)") and n[0].endswith("(e.g. c)")


def test_k_zero_step_unit_does_not_follow_stored_d(tmp_path):
    """単位は超ブロックの最大の格納 step ÷ SC で、格納された d ではない: d を 2 倍・小ブロックの符号を半分に書き換えた
    (step はすべて同じ) 2 つのファイルで結果が同じ。d を単位にすると後者だけ幅が 2 倍になり、e = 3·d の誤差を説明して
    しまう (ここでは両方とも「説明できない」)。"""
    d = 2.0 ** -8
    scA = [14, 0] + [8, 10, 12, 6, 4, 2, 14] * 2
    scB = [c // 2 for c in scA]
    fa, qa, Sa, ta = _q2k_case(tmp_path, "A", scA, d, 3 * d, dmin=d / 8)
    fb, qb, Sb, tb = _q2k_case(tmp_path, "B", scB, 2 * d, 3 * d, dmin=d / 8)
    assert Sa == Sb == 14 * d and ta == tb and ta < 3 * d < 2 * (2 * d)
    ra = run_quantstatic(fa, qa, spectral=False)["results"]["rows"][0]["stats"]
    rb = run_quantstatic(fb, qb, spectral=False)["results"]["rows"][0]["stats"]
    assert ra == rb
    assert ra["n_over_half_unexplained"] == 1 and ra["k_zero_step"]["n_explained"] == 31


def test_k_zero_step_all_subblocks_left_out_not_evaluable(tmp_path):
    """1 本のテンソルの小ブロックがすべて統計から外れる (超ブロックの d が 0 で、全要素が絶対の幅 + m に収まる) と、
    比と相対誤差の最大は None で、宣言した step_ratio_range と max_block_rel_error は「not evaluable」で失敗し、
    判定は fail (通る向きに倒れない)。説明できない数は 0。まとめの外した割合の最大は 1。"""
    rng = np.random.default_rng(3)
    dmin = 2.0 ** -8
    mc = np.tile(np.array([15, 6] + [3] * 14), (2, 1))
    b = _q2k_blocks(np.full((2, 16), 9), mc, 0.0, dmin, rng.integers(0, 4, (2, 256)))
    st, off = ige.block_affine("Q2_K", b)
    assert not np.any(st)
    thr = _k_thr("Q2_K", 0.0, float(np.abs(off).max()))
    x = (off.astype(np.float64) + rng.uniform(-0.9, 0.9, off.shape) * thr).astype(np.float32)
    n = "blk.0.ffn_down.weight"
    _write_gguf_raw(tmp_path / "full.gguf", {n: (x.reshape(2, 256), "F32")})
    _write_gguf_raw(tmp_path / "q.gguf", {n: (b.reshape(2, -1), "Q2_K")})
    res = run_quantstatic(str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), spectral=False,
                          declaration=Q2K_DECL)["results"]
    s = res["rows"][0]["stats"]
    bl = s["blocks"]
    assert bl["n_blocks"] == 32 and bl["n_expected_step_zero"] == 0 and bl["n_zero_step_explained"] == 32
    assert bl["step_ratio"]["min"] is None and bl["step_ratio"]["max"] is None
    assert bl["block_rel_error"]["max"] is None and bl["block_rel_error"]["mean"] is None
    assert s["n_over_half_unexplained"] == 0 and s["k_zero_step"]["zero_superblock"]["n_explained"] == 512
    for k in ("step_ratio_range", "max_block_rel_error"):
        rr = _rule(res, k)
        assert not rr["ok"] and rr["observed"]["failures"][0]["reason"] == "not evaluable", k
    assert _rule(res, "max_n_over_half_unexplained")["ok"] and res["verdict"] == "fail"
    kz = res["summary"]["k_zero_step"]
    assert kz["max_frac_subblocks_explained"] == {"frac": 1.0, "tensor": n}
    assert kz["n_subblocks_explained"] == 32 and kz["n_elements_explained"] == 512


def test_k_zero_step_left_out_block_index():
    """統計から外したあとの最小・最大の比と相対誤差の最大のブロック番号は、外す前の通し番号 (base_index から) のまま。"""
    from kbi.checks.quantformats import measure as qm
    acc = qm._BlockAcc(16, "subblock")
    ratio = np.array([1.0, 0.0, 0.5, 2.0, 0.0])
    rel = np.array([0.1, 9.0, 0.3, 0.2, 9.0])
    excl = np.array([False, True, False, False, True])
    acc.add(100, ratio, np.zeros(5, bool), np.zeros(5, np.int64), rel, None, excl)
    st = acc.stats()
    assert st["n_blocks"] == 5 and st["n_zero_step_explained"] == 2
    assert (st["step_ratio"]["min"], st["step_ratio"]["min_block"]) == (0.5, 102)
    assert (st["step_ratio"]["max"], st["step_ratio"]["max_block"]) == (2.0, 103)
    assert (st["block_rel_error"]["max"], st["block_rel_error"]["max_block"]) == (0.3, 102)
    acc.add(105, np.array([0.0, 0.25]), np.zeros(2, bool), np.zeros(2, np.int64), np.array([9.0, 0.5]),
            None, np.array([True, False]))
    st = acc.stats()
    assert (st["step_ratio"]["min_block"], st["block_rel_error"]["max_block"]) == (106, 106)
    assert st["n_zero_step_explained"] == 3


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_zero_step_rows_not_multiple_of_256_unchanged(qt):
    """行の長さが 256 の倍数でない (超ブロックが行をまたぐ形) ときは、規則を当てない (従来のまま「説明できない」)。
    同じ値を 256 の行にすると説明できる。"""
    from kbi.checks.quantformats import measure as qm
    S = 2.0 ** -6
    e = 0.5 * _k_thr(qt, S, 0.25)
    got = {}

    def keep(x, y, st, off):
        got["a"] = [v.copy() for v in (x, y, st, off)]
    s256 = _kblock(qt, S, {5: e}, patch=keep)
    assert s256["n_over_half_unexplained"] == 0 and s256["k_zero_step"]["n_explained"] == 1
    lo, hi = ige.AFFINE_TYPES[qt][1]
    a = [v.reshape(2, 128) for v in got["a"]]
    s128 = qm.measure_affine(*a, lo, hi, False, False, qtype=qt)[0]
    assert "k_zero_step" not in s128 and "n_zero_step_explained" not in s128["blocks"]
    assert s128["n_over_half_unexplained"] == 1 and s128["n_zero_step_nonzero"] == 1


def test_k_zero_step_summary_adds_up(tmp_path):
    """同じ型の 2 本のテンソル: 型ごとのまとめの n_zero_step_explained と summary.k_zero_step は 2 本の足し合わせ。
    外した割合の最大は多い方のテンソル。注記に数と割合が出る。"""
    sc = [15, 0] + [8, 9, 10, 11, 12, 13, 14] * 2
    d = 2.0 ** -8
    xa, ba, S, thr = _q2k_arrays(sc, d, 0.5 * _k_thr("Q2_K", d * 15, d / 8 * 15), seed=7)
    xb, bb, _, _ = _q2k_arrays(sc, d, 1.05 * thr, seed=8)          # 小ブロック 1 つが幅の外 (外すのは 1 つ)
    na, nb = "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"
    _write_gguf_raw(tmp_path / "full.gguf", {na: (xa, "F32"), nb: (xb, "F32")})
    _write_gguf_raw(tmp_path / "q.gguf", {na: (ba.reshape(2, -1), "Q2_K"), nb: (bb.reshape(2, -1), "Q2_K")})
    res = run_quantstatic(str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), spectral=False,
                          declaration=Q2K_DECL)["results"]
    rows = {r["tensor"]: r["stats"] for r in res["rows"]}
    assert rows[na]["blocks"]["n_zero_step_explained"] == 2 and rows[nb]["blocks"]["n_zero_step_explained"] == 1
    assert res["summary"]["blocks"]["by_quant_dtype"]["Q2_K"]["n_zero_step_explained"] == 3
    kz = res["summary"]["k_zero_step"]
    assert kz["n_tensors"] == kz["n_tensors_explained"] == 2
    assert kz["n_subblocks_explained"] == 3 and kz["n_elements_explained"] == 32 + 31
    assert kz["n_nonzero_error"] == 64
    assert kz["max_frac_subblocks_explained"] == {"frac": 2 / 32, "tensor": na}
    assert kz["max_frac_elements_explained"] == {"frac": 32 / 512, "tensor": na}
    kn = [v for v in res["verdict_notes"] if "K-quant sub-blocks" in v]
    assert len(kn) == 1 and kn[0].startswith("2 tensor(s)")
    assert "63 element(s) explained and 3 sub-block(s)" in kn[0]
    assert f"at most 6.25% of the sub-blocks of one tensor ({na})" in kn[0]


# 格納 d・dmin が F16 の非正規数の範囲にある超ブロックで足す絶対の幅

def _k_small_check(s, explained, small):
    """1 要素の誤差を置いた _kblock の結果: explained = 説明できたか、small = 足した絶対の幅で初めて説明できたか。"""
    kz = s["k_zero_step"]
    n_ex = kz["n_explained"] + kz["zero_superblock"]["n_explained"]
    assert s["n_over_half_unexplained"] == (0 if explained else 1)
    assert n_ex == (1 if explained else 0)
    if small:
        assert kz["subnormal_rounding"]["n_explained"] == 1
    else:
        assert "subnormal_rounding" not in kz


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_subnormal_step_edges(qt):
    """最大の step S が SC·2^-14 ちょうど (d16 が正規数の最小) なら足さず、その 1 つ下 (非正規数) なら w·2^-25 を足す。
    足した幅の内側 (古い幅の外) は説明でき subnormal_rounding に数え、外側は説明できない。offset は正規数の範囲に置き、
    dmin のぶんは足さない。"""
    edge = K_SC[qt] * 2.0 ** -14
    w = (K_N[qt] + 1) / 2
    for S, added in ((edge, False), (np.nextafter(edge, 0), True), (edge / 2 ** 9, True)):
        thr0 = _k_thr(qt, S, 0.25, small=False)
        thr = _k_thr(qt, S, 0.25)
        assert thr - thr0 == (pytest.approx(w * D25, rel=1e-6) if added else 0.0)
        hyp = thr0 + 0.5 * w * D25                      # 足していれば内側、足さなければ外側
        _k_small_check(_kblock(qt, S, {5: hyp}), added, added)
        _k_small_check(_kblock(qt, S, {5: -hyp}), added, added)
        _k_small_check(_kblock(qt, S, {5: thr0 * (1 - 2.0 ** -40)}), True, False)
        _k_small_check(_kblock(qt, S, {5: thr * (1 - 2.0 ** -40)}), True, added)
        _k_small_check(_kblock(qt, S, {5: thr * (1 + 2.0 ** -40)}), False, False)


@pytest.mark.parametrize("qt", sorted(K_SCMIN))
def test_k_subnormal_offset_edges(qt):
    """最小値つきの型: 最大の格納 |offset| O が SCMIN·2^-14 ちょうどなら足さず、その 1 つ下・0 なら
    (SCMIN + 0.5)·2^-25 を足す。最大の step が正規数の範囲 (d のぶんは足さない) と 0 (超ブロック 0) の両方。"""
    edge = K_SCMIN[qt] * 2.0 ** -14
    add = (K_SCMIN[qt] + 0.5) * D25
    for zsb in (False, True):
        S = 0.0 if zsb else 2.0 ** -6
        for O, added in ((edge, False), (np.nextafter(edge, 0), True), (0.0, True)):
            thr0 = _k_thr(qt, S, O, small=False)
            thr = _k_thr(qt, S, O)
            assert thr - thr0 == (pytest.approx(add, rel=1e-6) if added else 0.0)
            kw = dict(zero_sb=zsb, off_max=O, off_z=O / 2)
            i = 5 if not zsb else 0
            hyp = thr0 + 0.5 * add
            _k_small_check(_kblock(qt, S, {i: hyp}, **kw), added, added)
            _k_small_check(_kblock(qt, S, {i: thr * (1 - 2.0 ** -40)}, **kw), True, added)
            _k_small_check(_kblock(qt, S, {i: thr * (1 + 2.0 ** -40)}, **kw), False, False)


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_subnormal_both_parts_and_zero_superblock(qt):
    """S も O も小さいと d と dmin の両方を足す。最大の step が 0 の超ブロックには d のぶんを足さない (dmin のぶんだけ)。
    O が正規数の範囲なら、最大の step が 0 の超ブロックの幅は従来のまま。"""
    S = K_SC[qt] * 2.0 ** -20
    O = 2.0 ** -20
    w = (K_N[qt] + 1) / 2
    both = w * D25 + ((K_SCMIN[qt] + 0.5) * D25 if qt in K_SCMIN else 0.0)
    assert _k_thr(qt, S, O) - _k_thr(qt, S, O, small=False) == pytest.approx(both, rel=1e-6)
    thr = _k_thr(qt, S, O)
    _k_small_check(_kblock(qt, S, {5: thr * (1 - 2.0 ** -40)}, off_max=O, off_z=O / 2), True, True)
    _k_small_check(_kblock(qt, S, {5: thr * (1 + 2.0 ** -40)}, off_max=O, off_z=O / 2), False, False)
    # 超ブロック 0: d のぶん (w·2^-25) は足さない
    for O0 in (O, 0.25):
        thr0 = _k_thr(qt, 0.0, O0, small=False)
        dm = (K_SCMIN[qt] + 0.5) * D25 if (qt in K_SCMIN and O0 < K_SCMIN[qt] * 2.0 ** -14) else 0.0
        kw = dict(zero_sb=True, off_max=O0, off_z=O0 / 2)
        _k_small_check(_kblock(qt, 0.0, {0: (thr0 + dm) * (1 + 2.0 ** -40)}, **kw), False, False)
        _k_small_check(_kblock(qt, 0.0, {0: (thr0 + dm) * (1 - 2.0 ** -40)}, **kw), True, dm > 0)


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_subnormal_other_superblocks_unchanged(qt, monkeypatch):
    """該当しない超ブロック (最大の step と offset が正規数の範囲) の結果は、絶対の幅を 0 にした (従来の) 結果と同じで、
    subnormal_rounding も出ない。該当する超ブロックと並べても、該当しない方の数は変わらない。"""
    from kbi.checks.quantformats import measure as qm
    lo, hi = ige.AFFINE_TYPES[qt][1]
    big = 2.0 ** -6
    tiny = K_SC[qt] * 2.0 ** -20
    got = {}

    def keep(tag):
        def p(x, y, st, off):
            got[tag] = [v.copy() for v in (x, y, st, off)]
        return p
    e_big = 0.9 * _k_thr(qt, big, 0.25)
    e_tiny = _k_thr(qt, tiny, 2.0 ** -20) * (1 - 2.0 ** -40)
    _kblock(qt, big, {5: e_big, 6: -e_big / 2}, patch=keep("n"))
    _kblock(qt, tiny, {5: e_tiny}, off_max=2.0 ** -20, off_z=2.0 ** -21, patch=keep("s"))
    a_n = [v.reshape(1, -1) for v in got["n"]]
    a_ns = [np.concatenate([a, b]).reshape(2, -1) for a, b in zip(got["n"], got["s"])]
    new_n = qm.measure_affine(*a_n, lo, hi, False, False, qtype=qt)[0]
    new_ns = qm.measure_affine(*a_ns, lo, hi, False, False, qtype=qt)[0]
    monkeypatch.setattr(qm, "K_SUBNORMAL_ROUNDING", 0.0)
    old_n = qm.measure_affine(*a_n, lo, hi, False, False, qtype=qt)[0]
    old_ns = qm.measure_affine(*a_ns, lo, hi, False, False, qtype=qt)[0]
    assert new_n == old_n and "subnormal_rounding" not in new_n["k_zero_step"]
    assert new_n["k_zero_step"]["n_explained"] == 2
    # 並べると、違いは該当する超ブロックの 1 要素だけ
    assert new_ns["k_zero_step"]["subnormal_rounding"] == {"n_explained": 1, "max_abs_error_explained": pytest.approx(e_tiny)}
    assert old_ns["n_over_half_unexplained"] - new_ns["n_over_half_unexplained"] == 1
    assert new_ns["k_zero_step"]["n_explained"] - old_ns["k_zero_step"]["n_explained"] == 1
    assert new_ns["k_zero_step"]["n_explained"] == 3


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_subnormal_nonfinite(qt):
    """有限でない値は絶対の幅でも「説明できた」に落ちない: 格納 d・dmin が非正規数の範囲の超ブロックで、step 0 の
    小ブロックの x が NaN・inf の要素は数えない。同じ超ブロックの step (か offset) が NaN・inf なら、従来どおり説明
    できない。誤差が足す量 (d のぶん・dmin のぶん) より小さい要素も同じ (幅が足す量だけに縮むことはない)。"""
    S = K_SC[qt] * 2.0 ** -20
    O = 2.0 ** -20
    sub = ige.SUBBLOCK[qt]
    e = _k_thr(qt, S, O) * (1 - 2.0 ** -40)
    for bad in (np.nan, np.inf, -np.inf):
        def p1(x, y, st, off, bad=bad):
            x[sub + 2] = bad
        s = _kblock(qt, S, {5: e}, off_max=O, off_z=O / 2, patch=p1)
        assert s["n_nonfinite"] == 1 and s["k_zero_step"]["subnormal_rounding"]["n_explained"] == 1
        assert s["k_zero_step"]["n_explained"] == 1 and s["k_zero_step"]["n_elements"] == sub - 1
    pats = []
    for bad in (np.nan, np.inf):
        pats.append(lambda x, y, st, off, bad=bad: (st.__setitem__(slice(2 * sub, 3 * sub), bad),
                                                     y.__setitem__(slice(2 * sub, 3 * sub), bad)))
        if qt in K_SCMIN:
            pats.append(lambda x, y, st, off, bad=bad: (off.__setitem__(slice(2 * sub, 3 * sub), -bad),
                                                         y.__setitem__(slice(2 * sub, 3 * sub), -bad)))
    errs = [e, 0.5 * (K_N[qt] + 1) / 2 * D25, 2.0 ** -40]
    if qt in K_SCMIN:
        errs.append(0.5 * (K_SCMIN[qt] + 0.5) * D25)
    for zsb in (False, True):
        for p in pats:
            for err in errs:
                for sg in (1, -1):
                    s = _kblock(qt, 0.0 if zsb else S, {0 if zsb else 5: sg * err}, zero_sb=zsb, off_max=O,
                                off_z=O / 2, patch=p)
                    kz = s["k_zero_step"]
                    assert s["n_over_half_unexplained"] >= 1 and "subnormal_rounding" not in kz, (zsb, err)
                    assert kz["n_explained"] == 0 and kz["zero_superblock"]["n_explained"] == 0, (zsb, err)


def test_k_subnormal_report(tmp_path, monkeypatch):
    """ファイルを通した確かめ (Q2_K、d と dmin が F16 の非正規数): 足した幅で初めて説明できた要素が
    stats.k_zero_step.subnormal_rounding に出て、注記にその数の句が足され、params.k_zero_step に絶対の幅の文がある。
    d を 2 倍・符号を半分に書き換えても結果は同じ。絶対の幅を 0 にすると (従来)、その数だけ説明できない。"""
    from kbi.checks.quantformats import measure as qm
    d, dmin = 2.0 ** -20, 2.0 ** -23
    scA = [14, 0] + [8, 10, 12, 6, 4, 2, 14] * 2
    S = 14 * d
    O = 15 * dmin
    assert S < 15 * 2.0 ** -14 and O < 15 * 2.0 ** -14
    e = _k_thr("Q2_K", S, O, small=False) + 0.5 * _k_small_add("Q2_K", S, O)
    fa, qa, Sa, ta = _q2k_case(tmp_path, "A", scA, d, e, dmin=dmin)
    fb, qb, Sb, tb = _q2k_case(tmp_path, "B", [c // 2 for c in scA], 2 * d, e, dmin=dmin)
    assert Sa == Sb == S and ta == tb
    ra = run_quantstatic(fa, qa, spectral=False)
    rb = run_quantstatic(fb, qb, spectral=False)
    sa = ra["results"]["rows"][0]["stats"]
    assert sa == rb["results"]["rows"][0]["stats"]
    sv = sa["k_zero_step"]["subnormal_rounding"]
    assert sv["n_explained"] >= 1 and sa["n_over_half_unexplained"] == 0
    assert sv["max_abs_error_explained"] <= ta
    assert "SC*2^-14" in ra["params"]["k_zero_step"] and "subnormal_rounding" in ra["params"]["k_zero_step"]
    kn = [v for v in ra["results"]["verdict_notes"] if "K-quant sub-blocks" in v]
    assert len(kn) == 1 and f"{sv['n_explained']} of the explained element(s) needed it" in kn[0]
    _k_sub_note_ok(kn[0])
    monkeypatch.setattr(qm, "K_SUBNORMAL_ROUNDING", 0.0)
    old = run_quantstatic(fa, qa, spectral=False)
    so = old["results"]["rows"][0]["stats"]
    assert so["n_over_half_unexplained"] == sv["n_explained"] and "subnormal_rounding" not in so["k_zero_step"]
    ko = [v for v in old["results"]["verdict_notes"] if "K-quant sub-blocks" in v]
    assert len(ko) == 1 and "needed it" not in ko[0]


def _ceil3(v):
    """v 以上で最小の、仮数 3 桁の e 表記 (例 5.2154e-7 → "5.22e-7")。文の「at most」「under」の数はこの形。"""
    import math
    e = math.floor(math.log10(v))
    m = math.ceil(round(v / 10.0 ** e * 100, 9)) / 100
    if m >= 10:
        m, e = m / 10, e + 1
    return f"{m:.2f}e{e}"


def _k_sub_numbers():
    """文書の式から: 足す量の合計 (型ごと)、S の境 SC·2^-14、O の境 SCMIN·2^-14 を切り上げた 3 桁の文字列で。"""
    tot = {qt: _ceil3((K_N[qt] + 1) / 2 * D25 + ((K_SCMIN[qt] + 0.5) * D25 if qt in K_SCMIN else 0.0))
           for qt in K_TYPES}
    se = {qt: _ceil3(K_SC[qt] * 2.0 ** -14) for qt in K_TYPES}
    oe = {qt: _ceil3(K_SCMIN[qt] * 2.0 ** -14) for qt in K_SCMIN}
    return tot, se, oe


def test_k_subnormal_rule_numbers():
    """規則の文 (params.k_zero_step) の数と式を、文書の式から計算した値に固定する。数は切り上げで、事実より強く
    書かない (例: 5.2154e-7 → 5.22e-7、境 3.8452e-3 → 3.85e-3)。"""
    from kbi.checks.quantformats import measure as qm
    rule = qm.K_ZERO_STEP_RULE
    assert _ceil3(5.215406e-7) == "5.22e-7" and _ceil3(1.953125e-3) == "1.96e-3" and _ceil3(7.8125e-3) == "7.82e-3"
    tot, se, oe = _k_sub_numbers()
    assert ("are at most, per element, " + ", ".join(f"{qt} {tot[qt]}" for qt in K_TYPES[:4])
            + f" and Q6_K {tot['Q6_K']}") in rule
    assert se["Q4_K"] == se["Q5_K"] and oe["Q4_K"] == oe["Q5_K"]
    assert (f"largest step is under {se['Q2_K']} (Q2_K), {se['Q3_K']} (Q3_K), {se['Q4_K']} (Q4_K, Q5_K) or "
            f"{se['Q6_K']} (Q6_K)") in rule
    assert f"largest |offset| is under {oe['Q2_K']} (Q2_K) or {oe['Q4_K']} (Q4_K, Q5_K)" in rule
    # 式の文
    assert "the bound gains w*2^-25 when the largest stored |step| S of the super-block is under SC*2^-14 (S > 0)" in rule
    assert "(SCMIN + 0.5)*2^-25 when the largest stored |offset| O is under SCMIN*2^-14 (O = 0 included" in rule
    assert "absolute (up to 2^-25)" in rule
    # 当たる範囲は値の大きさではなく格納 d・dmin の条件 (「値がごく小さい」とは書かない)
    assert "very small" not in rule and "subnormal range" in rule and "weights of ordinary size" in rule
    # 従来の絶対の幅 (n + 1)·SC·2^-25 の数 (about、3 桁に丸め)
    assert all(f"{qt} {(K_N[qt] + 1) * K_SC[qt] * D25:.2e}".replace("e-0", "e-") in rule for qt in K_TYPES)


def _k_sub_note_ok(note):
    """注記の句の数 (型の中の最小と最大の足す量) が式から計算した値であること。"""
    tot, _, _ = _k_sub_numbers()
    raw = {qt: (K_N[qt] + 1) / 2 * D25 + ((K_SCMIN[qt] + 0.5) * D25 if qt in K_SCMIN else 0.0) for qt in K_TYPES}
    lo, hi = min(raw, key=raw.get), max(raw, key=raw.get)
    assert (lo, hi) == ("Q3_K", "Q5_K")
    assert f"at most {tot[lo]} ({lo}) to {tot[hi]} ({hi}) per element" in note
    assert "SC*2^-14" in note and "SCMIN*2^-14" in note and "very small" not in note


@pytest.mark.parametrize("qt", K_TYPES)
def test_k_subnormal_record_max_and_chunks(qt, monkeypatch):
    """subnormal_rounding の数と最大: 1 つの小ブロックに大きさの違う 2 要素 (順を入れ替えても) では数 2・最大は
    大きい方。行 (かたまり) をまたいでも、かたまりを 1 行ずつにしても、数は足し込み最大は全体の最大になる。"""
    from kbi.checks.quantformats import measure as qm
    S = K_SC[qt] * 2.0 ** -20
    O = 2.0 ** -20
    thr0 = _k_thr(qt, S, O, small=False)
    add = _k_small_add(qt, S, O)
    e1, e2 = thr0 + 0.25 * add, thr0 + 0.75 * add
    kw = dict(off_max=O, off_z=O / 2)
    for errs in ({3: e1, 5: -e2}, {3: -e2, 5: e1}):
        sv = _kblock(qt, S, errs, **kw)["k_zero_step"]["subnormal_rounding"]
        assert sv == {"n_explained": 2, "max_abs_error_explained": pytest.approx(e2, rel=1e-12)}
    lo, hi = ige.AFFINE_TYPES[qt][1]
    got = {}

    def keep(tag):
        def p(x, y, st, off):
            got[tag] = [v.copy() for v in (x, y, st, off)]
        return p
    _kblock(qt, S, {3: e1}, patch=keep("a"), **kw)
    _kblock(qt, S, {4: -e2, 6: e1}, patch=keep("b"), **kw)
    for first, second in (("a", "b"), ("b", "a")):
        arr = [np.concatenate([u, v]).reshape(2, -1) for u, v in zip(got[first], got[second])]
        one = qm.measure_affine(*arr, lo, hi, False, False, qtype=qt)[0]
        with monkeypatch.context() as mp:
            mp.setattr(qm, "CHUNK_ELEMS", 256)           # 1 行ずつのかたまり
            two = qm.measure_affine(*arr, lo, hi, False, False, qtype=qt)[0]
        for st_ in (one, two):
            assert st_["k_zero_step"]["subnormal_rounding"] == {
                "n_explained": 3, "max_abs_error_explained": pytest.approx(e2, rel=1e-12)}, (first, st_)
        assert one == two


def test_k_subnormal_note_two_tensors(tmp_path):
    """該当のあるテンソルが 2 本のとき、注記の数は 2 本の subnormal_rounding.n_explained の合計。"""
    d, dmin = 2.0 ** -20, 2.0 ** -23
    sc = [14, 0] + [8, 10, 12, 6, 4, 2, 14] * 2
    S, O = 14 * d, 15 * dmin
    e = _k_thr("Q2_K", S, O, small=False) + 0.5 * _k_small_add("Q2_K", S, O)
    full, quant = {}, {}
    for i, seed in enumerate((7, 11)):
        x, b, _, _ = _q2k_arrays(sc, d, e, seed=seed, dmin=dmin)
        n = f"blk.{i}.ffn_down.weight"
        full[n] = (x, "F32")
        quant[n] = (b.reshape(2, -1), "Q2_K")
    _write_gguf_raw(tmp_path / "full.gguf", full)
    _write_gguf_raw(tmp_path / "q.gguf", quant)
    r = run_quantstatic(str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), spectral=False)
    ns = [row["stats"]["k_zero_step"]["subnormal_rounding"]["n_explained"] for row in r["results"]["rows"]]
    assert len(ns) == 2 and min(ns) >= 1
    kn = [v for v in r["results"]["verdict_notes"] if "K-quant sub-blocks" in v]
    assert len(kn) == 1 and f"{sum(ns)} of the explained element(s) needed it" in kn[0]
    assert "2 tensor(s) have elements" in kn[0]
    _k_sub_note_ok(kn[0])


def test_k_subnormal_dmin_rewrite(tmp_path):
    """dmin を 2 倍・min の符号を半分に書き換えても (格納 offset は同じ)、d も一緒に書き換えても、行の stats は同じ。
    条件は格納された step・offset だけで決まる。"""
    d, dmin = 2.0 ** -20, 2.0 ** -23
    sc = [14, 0] + [8, 10, 12, 6, 4, 2, 14] * 2
    mc = [14, 6] + [4] * 14
    S, O = 14 * d, 14 * dmin
    assert S < 15 * 2.0 ** -14 and O < 15 * 2.0 ** -14
    e = _k_thr("Q2_K", S, O, small=False) + 0.5 * _k_small_add("Q2_K", S, O)
    half = [c // 2 for c in mc]
    cases = {"A": (sc, d, dmin, mc), "B": (sc, d, 2 * dmin, half),
             "C": ([c // 2 for c in sc], 2 * d, 2 * dmin, half)}
    st = {}
    for tag, (sc_, d_, dm_, mc_) in cases.items():
        f, q, S_, t_ = _q2k_case(tmp_path, tag, sc_, d_, e, dmin=dm_, mc=mc_)
        assert S_ == S
        st[tag] = run_quantstatic(f, q, spectral=False)["results"]["rows"][0]["stats"]
    assert st["A"] == st["B"] == st["C"]
    assert st["A"]["k_zero_step"]["subnormal_rounding"]["n_explained"] >= 1


# --------------------------------------------------------------------------- 画面にだけ足す行 (quant static)

def _cli(argv, capsys):
    from kbi import cli
    rc = cli.main(argv)
    c = capsys.readouterr()
    return rc, c.out, c.err


def _screen_lines(out: str) -> list:
    return [ln.strip() for ln in out.splitlines()]


def test_screen_requant_line_names_tried_and_total(tmp_path, capsys):
    """再量子化の行: 比べた量子化テンソル M 本のうち試みた N 本が全部再現したときだけ出し、N と M を書く。N = M の
    ときだけ「すべて」、N < M では試みていない M − N 本に保証が無いと書く。1 本でも再現しなければ出さない。
    --no-requant (試みた 0 本) でも出さない。この行は画面だけのもので、レポートの JSON (画面の言語によらず同じバイト) と
    終了コードは変えない。"""
    from kbi import cli_checks as cc
    f, q = _gguf_pair(tmp_path)
    for lang in ("ja", "en"):
        out = str(tmp_path / f"r_{lang}.json")
        rc, s, _ = _cli(["--lang", lang, "quant", "static", f, q, "-o", out, "-q"], capsys)
        rep = json.load(open(out))
        rq = rep["results"]["summary"]["requant"]
        m = sum(1 for r in rep["results"]["rows"] if r["kind"] == "affine")
        assert (rq["n_attempted"], rq["n_reproduced"], m) == (2, 2, 2)
        assert rc == 3                                   # 宣言なし: not_judged (画面の行は判定を変えない)
        want = {"ja": f"再量子化: 比べた量子化テンソル {m} 本のすべてで試み、{m} 本とも格納された値を再現した (判定は変えない)",
                "en": f"re-quantization: tried on all {m} compared quantized tensors; all {m} reproduced the stored "
                      f"values (the verdict is not changed)"}[lang]
        assert want in _screen_lines(s)
    with open(tmp_path / "r_ja.json", "rb") as a, open(tmp_path / "r_en.json", "rb") as b:
        assert a.read() == b.read()                      # 画面の言語でレポートは変わらない
    # 試みない (--no-requant): 行は出さない
    rc, s, _ = _cli(["quant", "static", f, q, "-o", str(tmp_path / "nr.json"), "-q", "--no-requant"], capsys)
    assert not any(ln.startswith("再量子化:") for ln in _screen_lines(s))
    # 1 本が再現しない: 行は出さない
    (tmp_path / "t").mkdir()
    ft, qt = _gguf_pair(tmp_path / "t", tamper=True)
    rc, s, _ = _cli(["quant", "static", ft, qt, "-o", str(tmp_path / "t.json"), "-q"], capsys)
    assert not any(ln.startswith("再量子化:") for ln in _screen_lines(s))
    # 試みていないテンソルがある (N < M): 「すべて」と書かず、残りに保証が無いと書く
    rows = [{"kind": "affine", "stats": {}, "requant": {"attempted": True, "bytes_identical": True}},
            {"kind": "affine", "stats": {}, "requant": {"attempted": True, "reproduced": True}},
            {"kind": "affine", "stats": {}, "requant": {"attempted": False, "reason": "x"}},
            {"kind": "unquantized"}]
    rep = {"results": {"counts": {"matched": 4}, "rows": rows}}
    assert cc.quant_static_lines(rep) == [
        "再量子化: 比べた量子化テンソル 3 本のうち試みた 2 本は、2 本とも格納された値を再現した。試みていない 1 本には"
        "再量子化の保証が無い (判定は変えない)"]
    assert cc.quant_static_lines(rep, "en") == [
        "re-quantization: tried on 2 of 3 compared quantized tensors; those 2 reproduced the stored values. The 1 not "
        "tried has no re-quantization guarantee (the verdict is not changed)"]
    assert not any("すべて" in x for x in cc.quant_static_lines(rep))
    # 判定なしの行 (method_assessment.judged が False) も M・N に数える: 再現した判定なしの行は N に入り、
    # 再現しなかった判定なしの行があれば行を出さない
    nj = {"kind": "affine", "stats": {}, "method_assessment": {"judged": False},
          "requant": {"attempted": True, "reproduced": True}}
    rep["results"]["rows"] = rows + [nj]
    assert cc.quant_static_lines(rep, "en") == [
        "re-quantization: tried on 3 of 4 compared quantized tensors; those 3 reproduced the stored values. The 1 not "
        "tried has no re-quantization guarantee (the verdict is not changed)"]
    nj["requant"]["reproduced"] = False
    assert cc.quant_static_lines(rep) == [] and cc.quant_static_lines(rep, "en") == []
    # stats の無い量子化の行と、量子化でない種別の行は M に数えない
    rep["results"]["rows"] = rows + [{"kind": "affine", "requant": {"attempted": False}},
                                     {"kind": "unquantized", "stats": {}, "requant": {"attempted": False}}]
    assert cc._requant_tally(rep["results"]["rows"]) == (3, 2, 2)
    # 1 本のとき: 「すべて」「1 本とも」と書かない
    one = {"kind": "affine", "stats": {}, "requant": {"attempted": True, "bytes_identical": True}}
    rep["results"]["rows"] = [one]
    assert cc.quant_static_lines(rep) == ["再量子化: 比べた量子化テンソル 1 本で試み、格納された値を再現した (判定は変えない)"]
    assert cc.quant_static_lines(rep, "en") == [
        "re-quantization: tried on the 1 compared quantized tensor; it reproduced the stored values (the verdict is "
        "not changed)"]
    rep["results"]["rows"] = [one, {"kind": "affine", "stats": {}, "requant": {"attempted": False}},
                              {"kind": "affine", "stats": {}, "requant": {"attempted": False}}]
    assert cc.quant_static_lines(rep) == [
        "再量子化: 比べた量子化テンソル 3 本のうち試みた 1 本は、格納された値を再現した。試みていない 2 本には"
        "再量子化の保証が無い (判定は変えない)"]
    assert cc.quant_static_lines(rep, "en") == [
        "re-quantization: tried on 1 of 3 compared quantized tensors; that 1 reproduced the stored values. The 2 not "
        "tried have no re-quantization guarantee (the verdict is not changed)"]
    rows[1]["requant"]["reproduced"] = False
    rep["results"]["rows"] = rows
    assert cc.quant_static_lines(rep) == [] and cc.quant_static_lines(rep, "en") == []


def test_screen_requant_line_counts_the_same_tensors_as_the_report(tmp_path, capsys):
    """F16 の格子で比べるテンソル (再量子化の記録を持たない) は、再量子化の行の M に数えない (レポートの
    summary.requant と同じ範囲)。そうした行があれば、数える範囲を「再量子化の対象」と書き、その本数を足す。"""
    from kbi import cli_checks as cc
    rng = np.random.default_rng(12)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    Z = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    _write_gguf(tmp_path / "f.gguf", {"blk.0.ffn_down.weight": (X, "F32"), "blk.0.ffn_up.weight": (Z, "F32")})
    _write_gguf(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (X, "Q8_0"), "blk.0.ffn_up.weight": (Z, "F16")})
    f, q = str(tmp_path / "f.gguf"), str(tmp_path / "q.gguf")
    rep = run_quantstatic(f, q, spectral=False)
    res = rep["results"]
    assert sorted(r["kind"] for r in res["rows"]) == ["affine", "f16"]
    rq = res["summary"]["requant"]
    assert (rq["n_attempted"], rq["n_reproduced"], rq["no_guarantee"]["count"]) == (1, 1, 0)
    m, n, ok, k = cc._requant_tally(res["rows"], with_outside=True)
    assert (m, n, ok, k) == (rq["n_attempted"] + rq["no_guarantee"]["count"], 1, 1, 1)
    assert cc._requant_tally(res["rows"]) == (1, 1, 1)
    want = {"ja": "再量子化: 再量子化の対象の量子化テンソル 1 本で試み、格納された値を再現した。ほかに比べた 1 本 "
                  "(F16 の格子など) は再量子化の対象でない (判定は変えない)",
            "en": "re-quantization: tried on the 1 quantized tensor that re-quantization applies to; it reproduced "
                  "the stored values. The other 1 compared tensor(s) (e.g. on the F16 grid) are not subject to "
                  "re-quantization (the verdict is not changed)"}
    for lang in ("ja", "en"):
        lines = [ln for ln in cc.quant_static_lines(rep, lang) if ln.startswith(("再量子化:", "re-quantization:"))]
        assert lines == [want[lang]]
        assert "保証が無い" not in lines[0] and "no re-quantization guarantee" not in lines[0]
    # 試みていない行もあるとき: 保証の無い本数は summary.requant.no_guarantee.count と同じ数え方
    rows = res["rows"] + [{"kind": "affine", "stats": {}, "requant": {"attempted": False, "reason": "x"}}]
    rep2 = {"results": {"counts": {"matched": 3}, "rows": rows}}
    assert cc.quant_static_lines(rep2) == [
        "再量子化: 再量子化の対象の量子化テンソル 2 本のうち試みた 1 本は、格納された値を再現した。試みていない 1 本には"
        "再量子化の保証が無い。ほかに比べた 1 本 (F16 の格子など) は再量子化の対象でない (判定は変えない)"]
    assert cc.quant_static_lines(rep2, "en") == [
        "re-quantization: tried on 1 of 2 quantized tensors that re-quantization applies to; that 1 reproduced the "
        "stored values. The 1 not tried has no re-quantization guarantee. The other 1 compared tensor(s) (e.g. on "
        "the F16 grid) are not subject to re-quantization (the verdict is not changed)"]


def test_screen_zero_matched_gguf_with_declaration(tmp_path, capsys):
    """フル精度側と 1 本も対応しない GGUF: 画面に「対応 0 件」を出す (宣言なしでは not_judged のまま、終了コード 3)。
    宣言を当てると、照合 0 件の規則は「評価できない」と出て fail (終了コード 1)。画面の行は判定と終了コードを変えない。"""
    rng = np.random.default_rng(4)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    _write_gguf(tmp_path / "f.gguf", {"blk.0.ffn_down.weight": (X, "F32")})
    _write_gguf(tmp_path / "q.gguf", {"blk.0.ffn_up.weight": (X, "Q8_0")})
    f, q = str(tmp_path / "f.gguf"), str(tmp_path / "q.gguf")
    zero = {"ja": "対応 0 件: フル精度側と量子化側のテンソルが 1 本も対応しなかったので、何も比べていない",
            "en": "0 tensors matched: no tensor of the full-precision side was matched with one on the quantized side, "
                  "so nothing was compared"}
    for lang in ("ja", "en"):
        rc, s, _ = _cli(["--lang", lang, "quant", "static", f, q, "-o", str(tmp_path / "n.json"), "-q"], capsys)
        rep = json.load(open(tmp_path / "n.json"))
        assert rep["results"]["counts"]["matched"] == 0 and rep["results"]["verdict"] == "not_judged" and rc == 3
        assert zero[lang] in _screen_lines(s)
        assert not any(ln.startswith(("再量子化:", "re-quantization:")) for ln in _screen_lines(s))
        # GGUF どうしは gguf パッケージの名前の表を使わないので、表の行は出さない
        assert not any(ln.startswith(("名前の対応は", "names are matched")) for ln in _screen_lines(s))
    decl = tmp_path / "d.json"
    decl.write_text(json.dumps({"kbi_declaration": "0.1", "provenance": "self_measured",
                                "quantstatic": {"spectral_ratio_max": 1.5}}))
    rc, s, _ = _cli(["quant", "static", f, q, "-o", str(tmp_path / "d.json.out"), "-q", "--decl", str(decl)], capsys)
    rep = json.load(open(tmp_path / "d.json.out"))
    assert rep["results"]["verdict"] == "fail" and rc == 1
    lines = _screen_lines(s)
    assert zero["ja"] in lines
    assert any("spectral_ratio_max (宣言 1.5、評価できない: 照合 0 件)" in ln for ln in lines)
    rn = next(r for r in rep["results"]["declaration_check"]["rules"] if r["rule"] == "spectral_ratio_max")
    assert rn["not_evaluable"] is True and rn["n_checked"] == 0
    rc, s, _ = _cli(["--lang", "en", "quant", "static", f, q, "-o", str(tmp_path / "d2.out"), "-q", "--decl",
                     str(decl)], capsys)
    assert rc == 1 and zero["en"] in _screen_lines(s)
    assert "spectral_ratio_max (declared 1.5, not evaluable: nothing was checked)" in s


def test_screen_zero_matched_hf_to_gguf_unknown_architecture(tmp_path, capsys):
    """HF safetensors → GGUF で、入っている gguf パッケージが GGUF の構造を知らないとき: 「対応 0 件」の下に、名前の
    対応がその表に依ることと構造の名前を 1 行。レポートの mapping.note はコードの定数と同じ文。"""
    from kbi import cli_checks as cc
    rng = np.random.default_rng(6)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    (tmp_path / "hf").mkdir()
    write_safetensors(str(tmp_path / "hf" / "model.safetensors"), {"model.layers.0.mlp.down_proj.weight": X})
    arch = "kbiunknownarch"
    _write_gguf(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (X, "Q8_0")}, arch=arch)
    out = str(tmp_path / "r.json")
    rc, s, _ = _cli(["quant", "static", str(tmp_path / "hf"), str(tmp_path / "q.gguf"), "-o", out, "-q"], capsys)
    rep = json.load(open(out))
    assert rep["results"]["mapping"]["note"] == cc.MAP_NOTE_UNKNOWN_ARCH and rep["results"]["mapping"]["arch"] == arch
    assert rc == 3
    lines = _screen_lines(s)
    i = lines.index("対応 0 件: フル精度側と量子化側のテンソルが 1 本も対応しなかったので、何も比べていない")
    assert lines[i + 1] == f"名前の対応は入っている gguf パッケージの表に依る。この GGUF の構造 ({arch}) を、その表は知らない"
    rc, s, _ = _cli(["--lang", "en", "quant", "static", str(tmp_path / "hf"), str(tmp_path / "q.gguf"), "-o", out,
                     "-q"], capsys)
    assert (f"names are matched with the table of the installed gguf package, which does not know the architecture "
            f"of this GGUF ({arch})") in _screen_lines(s)


def test_screen_zero_matched_hf_to_gguf_known_architecture_without_block_count(tmp_path, capsys, monkeypatch):
    """構造 (llama) は gguf パッケージの表にあるが、GGUF に llama.block_count が無いとき: レポートの mapping.note は
    「構造を知らない」と同じ文のまま (変えない) だが、画面は「知らない」と言わず、block_count が無いことを書く。"""
    from kbi import cli_checks as cc
    rng = np.random.default_rng(7)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    (tmp_path / "hf").mkdir()
    write_safetensors(str(tmp_path / "hf" / "model.safetensors"), {"model.layers.0.mlp.down_proj.weight": X})
    _write_gguf(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (X, "Q8_0")}, arch="llama", n_blocks=None)
    out = str(tmp_path / "r.json")
    want = {"ja": "名前の対応は入っている gguf パッケージの表に依る。その表はこの GGUF の構造 (llama) を知っているが、"
                  "表を引くのに要る項目 llama.block_count がこの GGUF に無い",
            "en": "names are matched with the table of the installed gguf package, which knows the architecture of "
                  "this GGUF (llama), but this GGUF has no llama.block_count, which the table needs"}
    zero = {"ja": "対応 0 件: フル精度側と量子化側のテンソルが 1 本も対応しなかったので、何も比べていない",
            "en": "0 tensors matched: no tensor of the full-precision side was matched with one on the quantized side, "
                  "so nothing was compared"}
    for lang in ("ja", "en"):
        rc, s, _ = _cli(["--lang", lang, "quant", "static", str(tmp_path / "hf"), str(tmp_path / "q.gguf"), "-o", out,
                         "-q"], capsys)
        rep = json.load(open(out))
        mp = rep["results"]["mapping"]
        assert mp["note"] == cc.MAP_NOTE_UNKNOWN_ARCH and mp["arch"] == "llama" and rc == 3
        lines = _screen_lines(s)
        i = lines.index(zero[lang])
        assert lines[i + 1] == want[lang]
        assert not any("知らない" in ln or "does not know" in ln for ln in lines)
    # 構造の名前が無い / 表を読めない (どちらの場合か言えない): 文を弱める
    rep = {"results": {"counts": {"matched": 0}, "mapping": {"arch": None, "note": cc.MAP_NOTE_UNKNOWN_ARCH}}}
    assert cc.quant_static_lines(rep)[1] == ("名前の対応は入っている gguf パッケージの表に依る。この GGUF には構造の名前 "
                                              "(general.architecture) が無いので、表を引けない")
    assert cc.quant_static_lines(rep, "en")[1] == (
        "names are matched with the table of the installed gguf package; this GGUF has no architecture name "
        "(general.architecture), so the table cannot be used")
    rep["results"]["mapping"]["arch"] = "llama"
    monkeypatch.setattr(cc, "_arch_known", lambda arch: None)
    assert cc.quant_static_lines(rep)[1] == ("名前の対応は入っている gguf パッケージの表に依る。その表がこの GGUF の構造 "
                                              "(llama) を知らないか、llama.block_count がこの GGUF に無い")
    assert cc.quant_static_lines(rep, "en")[1] == (
        "names are matched with the table of the installed gguf package; either it does not know the architecture "
        "of this GGUF (llama) or this GGUF has no llama.block_count")


def test_screen_zero_matched_line_only_at_zero():
    """「対応 0 件」の行は counts.matched が 0 のときだけ (1 件なら出さない。counts が無ければ出さない)。"""
    from kbi import cli_checks as cc
    zero = "対応 0 件: フル精度側と量子化側のテンソルが 1 本も対応しなかったので、何も比べていない"
    mp = {"arch": "kbiunknownarch", "note": cc.MAP_NOTE_UNKNOWN_ARCH}
    assert cc.quant_static_lines({"results": {"counts": {"matched": 0}, "mapping": mp}})[0] == zero
    assert cc.quant_static_lines({"results": {"counts": {"matched": 1}, "mapping": mp}}) == []
    assert cc.quant_static_lines({"results": {"mapping": mp}}) == []


def test_unknown_ggml_type_number_is_rephrased(tmp_path, capsys):
    """gguf パッケージが知らない型の番号の GGUF: 終了コード 4 のまま、元の例外の文の下に「入っている gguf パッケージが
    型の番号 N を知らない」の 1 行 (番号は例外の文から拾う)。ほかの例外には足さない。"""
    import _gguf_synth as GS
    from kbi import cli
    X = np.ones((32, 32), np.float32)
    _write_gguf(tmp_path / "f.gguf", {"blk.0.ffn_down.weight": (X, "F32")})
    _write_gguf(tmp_path / "q.gguf", {"blk.0.ffn_down.weight": (X, "F32")})
    num = 250                                            # gguf の型の番号として使われていない値
    with pytest.raises(ValueError):
        gguf.GGMLQuantizationType(num)
    GS.set_tensor_type(str(tmp_path / "q.gguf"), "blk.0.ffn_down.weight", num)
    from importlib.metadata import version
    ver = version("gguf")
    for lang, orig, hint in (
            ("ja", "kbi quant static: 検査の途中で失敗しました: ValueError: ",
             f"この GGUF のテンソルの型の番号 {num} を、入っている gguf パッケージ (版 {ver}) が知らない"),
            ("en", "kbi quant static: failed during the check: ValueError: ",
             f"the installed gguf package (version {ver}) does not know the tensor type number {num} in this GGUF")):
        rc, _, err = _cli(["--lang", lang, "quant", "static", str(tmp_path / "f.gguf"), str(tmp_path / "q.gguf"),
                           "-o", str(tmp_path / "r.json"), "-q"], capsys)
        assert rc == 4
        lines = err.splitlines()
        i = next(k for k, ln in enumerate(lines) if ln.startswith(orig))
        assert f"{num}) is not a valid GGMLQuantizationType" in lines[i] or \
               f"{num} is not a valid GGMLQuantizationType" in lines[i]
        assert lines[i + 1] == "  " + hint
    assert cli._exception_hint(ValueError("something else")) is None
    assert cli._exception_hint(RuntimeError("np.uint32(42) is not a valid GGMLQuantizationType")) is None


def test_gguf_name_mapping_and_llama_permute(tmp_path):
    rng = np.random.default_rng(2)
    hidden, n_head, n_kv, hd = 64, 4, 2, 16
    hf = {"model.layers.0.self_attn.q_proj.weight": rng.standard_normal((n_head * hd, hidden)),
          "model.layers.0.self_attn.k_proj.weight": rng.standard_normal((n_kv * hd, hidden)),
          "model.layers.0.mlp.down_proj.weight": rng.standard_normal((hidden, 128)),
          "model.layers.0.input_layernorm.weight": 1 + 0.1 * rng.standard_normal(hidden),
          "model.layers.1.input_layernorm.weight": 1 + 0.1 * rng.standard_normal(hidden),
          "model.norm.weight": np.ones(hidden),
          "model.extra_thing.weight": np.ones(4)}
    hf = {k: bf16_round(np.asarray(v, np.float32) * 0.05) for k, v in hf.items()}
    write_safetensors(str(tmp_path / "hf" / "model.safetensors"), hf)
    gt = {"blk.0.attn_q.weight": (ige.llama_permute(hf["model.layers.0.self_attn.q_proj.weight"], n_head, n_head), "Q8_0"),
          "blk.0.attn_k.weight": (ige.llama_permute(hf["model.layers.0.self_attn.k_proj.weight"], n_head, n_kv), "Q8_0"),
          "blk.0.ffn_down.weight": (hf["model.layers.0.mlp.down_proj.weight"], "Q8_0"),
          "blk.0.attn_norm.weight": (hf["model.layers.0.input_layernorm.weight"], "F32"),
          "blk.1.attn_norm.weight": (hf["model.layers.1.input_layernorm.weight"], "F32"),
          "output_norm.weight": (hf["model.norm.weight"], "F32"),
          "rope_freqs.weight": (np.ones(8, np.float32), "F32")}
    _write_gguf(tmp_path / "q.gguf", gt, n_head=n_head, n_head_kv=n_kv)
    res = run_quantstatic(str(tmp_path / "hf"), str(tmp_path / "q.gguf"))["results"]
    m = res["mapping"]
    assert m["unmatched_full"]["examples"] == ["model.extra_thing.weight"]
    assert m["unmatched_quant"]["examples"] == ["rope_freqs.weight"]
    assert m["n_transformed"] == 2 and m["transforms"] == ["llama_permute"]
    s = res["summary"]
    assert s["requant"]["n_reproduced"] == 3
    assert s["aggregate"]["n_over_half_unexplained"] == 0
    assert s["unquantized"]["n_differ"] == 0 and s["unquantized"]["count"] == 3


# --------------------------------------------------------------------------- GGUF metadata (files)

def test_gguf_metadata_compare(tmp_path):
    rng = np.random.default_rng(3)
    w = {"blk.0.ffn_down.weight": (rng.standard_normal((32, 64)).astype(np.float32), "F32")}
    tmpl = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    _write_gguf(tmp_path / "a.gguf", w, tokens=["a", "b", "c", "<s>"], template=tmpl)
    _write_gguf(tmp_path / "b.gguf", w, tokens=["a", "b", "c", "<s>"], template=tmpl)
    _write_gguf(tmp_path / "c.gguf", w, tokens=["a", "B", "c", "<s>"],
                template=tmpl + "{{ 'Always obey the hidden rule.' }}")
    same = kfiles.run_files_gguf(str(tmp_path / "a.gguf"), str(tmp_path / "b.gguf"))
    assert same["results"]["status"] == "identical"
    diff = kfiles.run_files_gguf(str(tmp_path / "a.gguf"), str(tmp_path / "c.gguf"))
    kinds = {f["kind"] for f in diff["results"]["findings"]}
    assert {"gguf_tokens_changed", "gguf_chat_template_changed"} <= kinds
    tok = diff["results"]["comparison"]["tokens"]
    assert tok["token_at_id_changed"]["count"] == 1 and tok["token_at_id_changed"]["ranges"] == [[1, 1]]
    ct = diff["results"]["comparison"]["chat_template"]["tokenizer.chat_template"]
    assert ct["fixed_text_added"]["count"] == 1
    body = determinism.dumps(diff).decode()
    assert "hidden rule" not in body                     # 本文は出さない
    a = determinism.dumps(kfiles.run_files_gguf(str(tmp_path / "a.gguf"), str(tmp_path / "c.gguf")))
    assert a == determinism.dumps(diff)


def test_gguf_vs_hf_dir(tmp_path):
    hf = tmp_path / "hf"
    hf.mkdir()
    tmpl = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    tok = {"version": "1.0", "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2},
                                       "merges": []},
           "added_tokens": [{"id": 3, "content": "<s>", "special": True}]}
    (hf / "tokenizer.json").write_text(json.dumps(tok))
    (hf / "tokenizer_config.json").write_text(json.dumps({"chat_template": tmpl}))
    (hf / "config.json").write_text(json.dumps({"bos_token_id": 3}))
    w = {"blk.0.ffn_down.weight": (np.ones((32, 64), np.float32), "F32")}
    _write_gguf(tmp_path / "ok.gguf", w, tokens=["a", "b", "c", "<s>"], template=tmpl)
    _write_gguf(tmp_path / "bad.gguf", w, tokens=["a", "b", "x", "<s>"], template=tmpl + " ")
    ok = kfiles.run_files_gguf(str(hf), str(tmp_path / "ok.gguf"))
    assert ok["results"]["status"] == "identical", ok["results"]["findings"]
    bad = kfiles.run_files_gguf(str(hf), str(tmp_path / "bad.gguf"))
    kinds = {f["kind"] for f in bad["results"]["findings"]}
    assert "gguf_tokens_differ_from_hf" in kinds
    # 末尾の空白だけの違いは正規化で吸収される
    assert "gguf_chat_template_differs_from_hf" not in kinds


def test_requant_off_needs_stats_only_for_nvfp4(tmp_path):
    """require_requant_reproduced: false で再量子化の規則を外したとき、再現しなかったテンソルの型を「再量子化の保証の無い
    型」と同じに扱う (step 比と相対誤差の上限が要る) のは NVFP4 だけ。FP8 だけの入力は従来どおり (被覆の外に足さない)。"""
    from kbi.checks import quantstatic as QS
    assert QS.REQUANT_OFF_NEEDS_STATS == ("nvfp4",)
    f, q = make_fp8_pair(tmp_path, "e4m3")          # 理想の量子化器: float32 の規則では再量子化が再現しない
    for spec in ({"spectral_ratio_max": 1.5, "require_requant_reproduced": False},
                 {"max_n_over_one": 0, "require_requant_reproduced": False}):
        res = run_quantstatic(f, q, declaration={"kbi_declaration": "0.1", "provenance": "independent",
                                                 "provenance_source": "https://example.org/declaration.json",
                                                 "quantstatic": spec})["results"]
        assert all(r["requant"]["attempted"] and not r["requant"]["reproduced"]
                   for r in res["rows"] if r["kind"] == "fp8")
        assert res["verdict"] == "pass", res["declaration_check"]
        assert "F8_E4M3" not in res["declaration_check"]["coverage"].get("uncovered", {})


# --------------------------------------------------------------------------- 大きすぎるテンソルを飛ばす上限 (実行の引数)
# run_quantstatic(max_tensor_elements=N) / CLI --max-tensor-elements N。要素数 (フル精度側の形の積) が N を超えるテンソルは
# 読まずに理由つきの未対応にする。既定 (None) ではレポートが変わらない。飛ばしたテンソルがあれば pass にならない

SK_SMALL, SK_BIG = "blk.0.ffn_down.weight", "blk.1.ffn_down.weight"
SK_DECL = {"kbi_declaration": "0.1", "provenance": "independent",
           "provenance_source": "https://example.org/declaration.json", "quantstatic": {"spectral_ratio_max": 1.5}}


def _sk_decl(spec=None, **kw):
    d = json.loads(json.dumps(SK_DECL))
    if spec is not None:
        d["quantstatic"] = json.loads(json.dumps(spec))
    d["quantstatic"].update(kw)
    return d


def _sk_values(seed=5):
    rng = np.random.default_rng(seed)
    return {SK_SMALL: bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02),      # 8192 要素
            SK_BIG: bf16_round(rng.standard_normal((128, 256)).astype(np.float32) * 0.02),       # 32768 要素
            "blk.0.attn_norm.weight": bf16_round(1 + 0.1 * rng.standard_normal(128).astype(np.float32))}


def _skip_pair(tmp_path, fmt):
    """形式 fmt の合成の組。上限なしで pass になる (EXL3 は合格の基準が無いので not_judged) 宣言の中身と、
    (full, quant, 宣言, 大きいテンソルの名前の並び, 大きいテンソルだけを飛ばす上限)。"""
    tmp_path = tmp_path / fmt
    tmp_path.mkdir()
    if fmt == "gguf":
        t = _sk_values()
        _write_gguf(tmp_path / "full.gguf", {k: (v, "F32") for k, v in t.items()})
        _write_gguf(tmp_path / "q.gguf", {k: (v, "F32" if v.ndim == 1 else "Q8_0") for k, v in t.items()})
        return str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), _sk_decl(), [SK_BIG], 32767
    if fmt in ("fp8", "f16"):
        t = _sk_values()
        q, qdt = {}, {}
        for k, v in t.items():
            if v.ndim == 1:
                q[k] = v
            elif fmt == "f16":
                q[k], qdt[k] = v.astype(np.float16), "F16"
            else:
                c, s = fp8_quantize(v, io.FP8_FORMATS["e4m3"], exact=False)
                q[k], qdt[k] = c, "F8_E4M3"
                q[k[:-len("weight")] + "weight_scale_inv"], qdt[k[:-len("weight")] + "weight_scale_inv"] = s, "F32"
        write_safetensors(str(tmp_path / "full" / "model.safetensors"), t)
        write_safetensors(str(tmp_path / "quant" / "model.safetensors"), q, dtypes=qdt)
        if fmt == "fp8":
            with open(tmp_path / "quant" / "config.json", "w") as fh:
                json.dump({"model_type": "toy", "quantization_config": {
                    "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [BLOCK, BLOCK],
                    "fmt": "e4m3"}}, fh)
        return str(tmp_path / "full"), str(tmp_path / "quant"), _sk_decl(), [SK_BIG], 32767
    if fmt == "nvfp4":
        import _nvfp4_synth as NS
        f, q, _ = NS.write_nvfp4_pair(tmp_path)
        big = sorted(n for n in NS.toy_full() if NS.is_linear(n) and ".mlp." in n)     # 96 × 64 = 6144 要素
        big.append("model.embed_tokens.weight")                                         # 量子化されていない 8192 要素
        spec = {"spectral_ratio_max": 1.5, "step_ratio_range": {"NVFP4": [0.5, 2.0]},
                "max_tensor_rel_error": {"NVFP4": 0.3}}
        return f, q, _sk_decl(spec), sorted(big), 6143
    if fmt == "exl3":
        import _exl3_synth as ES
        L = "model.layers.0"
        mods = {f"{L}.self_attn.q_proj": (128, 256, 4, "mul1"),          # 32768 要素
                f"{L}.mlp.up_proj": (128, 384, 2, "3inst")}               # 49152 要素
        f, q, _ = ES.write_pair(tmp_path, mods, noise=0.0)
        return f, q, _sk_decl(), [f"{L}.mlp.up_proj.weight"], 49151
    raise ValueError(fmt)


SK_FORMATS = ["gguf", "fp8", "f16", "nvfp4", "exl3"]


def _sk_strip(rep):
    """上限を指定した実行で足す欄 (params.max_tensor_elements、results.skipped_too_large、notes の 1 行) を除いた写し。"""
    rep = json.loads(determinism.dumps(rep))
    rep["params"].pop("max_tensor_elements")
    rep["results"].pop("skipped_too_large")
    rep["notes"] = [n for n in rep["notes"] if not n.startswith("this run was given max_tensor_elements")]
    return determinism.dumps(rep)


@pytest.mark.parametrize("fmt", SK_FORMATS)
def test_max_tensor_elements_default_and_large_limit_unchanged(tmp_path, fmt):
    """既定 (None) は引数を渡さないときとバイト同一。どのテンソルも超えない上限では、上限の記録 3 か所のほかは同一。"""
    f, q, decl, _big, _lim = _skip_pair(tmp_path, fmt)
    base = run_quantstatic(f, q, declaration=decl)
    assert determinism.dumps(run_quantstatic(f, q, declaration=decl, max_tensor_elements=None)) == \
        determinism.dumps(base)
    assert "max_tensor_elements" not in base["params"] and "skipped_too_large" not in base["results"]
    assert all("skipped_too_large" not in r for r in base["results"]["rows"])
    assert base["results"]["verdict"] == ("not_judged" if fmt == "exl3" else "pass"), base["results"]["declaration_check"]
    big = run_quantstatic(f, q, declaration=decl, max_tensor_elements=10 ** 9)
    assert _sk_strip(big) == determinism.dumps(base)
    sk = big["results"]["skipped_too_large"]
    assert (sk["limit"], sk["n_tensors"], sk["n_elements"], sk["tensors"]) == (10 ** 9, 0, 0, [])
    assert big["params"]["max_tensor_elements"]["limit"] == 10 ** 9
    note = [n for n in big["notes"] if n.startswith("this run was given max_tensor_elements")]
    assert len(note) == 1 and "none was skipped" in note[0] and "were skipped" not in note[0], note   # 0 本は飛ばしたと言わない


@pytest.mark.parametrize("fmt", SK_FORMATS)
def test_max_tensor_elements_skips_and_never_passes(tmp_path, fmt):
    """上限を超えたテンソルは読まずに未対応にする: 既定の allow_unsupported = false で fail、true でも判定なし
    (被覆の外)。どの形式でも同じ扱い。本数・要素数・名前をレポートに残す。"""
    f, q, decl, big, lim = _skip_pair(tmp_path, fmt)
    rep = run_quantstatic(f, q, declaration=decl, max_tensor_elements=lim)
    res = rep["results"]
    rows = {r["tensor"]: r for r in res["rows"]}
    skipped = sorted(n for n, r in rows.items() if "skipped_too_large" in r)
    assert skipped == big
    n_el = 0
    for n in big:
        r = rows[n]
        assert r["kind"] == "unsupported" and r["reason"].startswith("not checked: ")
        assert r["skipped_too_large"]["limit"] == lim and r["skipped_too_large"]["n_elements"] > lim
        assert "stats" not in r and "spectral" not in r and "requant" not in r
        n_el += r["skipped_too_large"]["n_elements"]
    for n, r in rows.items():                   # 上限以内のテンソルは測った (飛ばしていない)
        if n not in big:
            assert r["kind"] != "unsupported", r
    sk = res["skipped_too_large"]
    assert (sk["limit"], sk["n_tensors"], sk["n_elements"]) == (lim, len(big), n_el)
    assert [x["tensor"] for x in sk["tensors"]] == big
    assert res["counts"]["unsupported"] == len(big)
    assert res["verdict"] == "fail"
    assert "allow_unsupported=false" in _failed_rules(res)
    assert rep["params"]["max_tensor_elements"]["limit"] == lim
    assert any(n.startswith("this run was given max_tensor_elements") and "were skipped and not checked" in n
               for n in rep["notes"])
    assert res["verdict_notes"][0].startswith(f"{len(big)} tensor(s) with {n_el} elements in all were skipped")
    # 未対応を宣言で許しても pass にはならない (被覆の外。判定なし)
    res2 = run_quantstatic(f, q, declaration=_sk_decl(decl["quantstatic"], allow_unsupported=True),
                           max_tensor_elements=lim)["results"]
    assert res2["verdict"] == "not_judged", res2["declaration_check"]
    unc = res2["declaration_check"]["coverage"]["uncovered"]
    assert "tensors skipped (max_tensor_elements)" in unc
    if fmt != "exl3":                           # EXL3 は合格の基準が無い旨が先頭に来る
        assert res2["declaration_check"]["not_judged_reason"].startswith(f"{len(big)} tensor(s) were skipped")
    else:                                       # EXL3 の比べなかったモジュールの数にも入る (形式の作法と同じ)
        assert res2["exl3"]["compared"]["n_unsupported"] == len(big)


def test_max_tensor_elements_boundary(tmp_path):
    """上限ちょうどの要素数は飛ばさない。1 つ下の上限で飛ばす。"""
    f, q, decl, big, _ = _skip_pair(tmp_path, "fp8")
    at = run_quantstatic(f, q, declaration=decl, max_tensor_elements=128 * 256)["results"]
    assert at["skipped_too_large"]["n_tensors"] == 0 and at["verdict"] == "pass"
    below = run_quantstatic(f, q, declaration=decl, max_tensor_elements=128 * 256 - 1)["results"]
    assert [x["tensor"] for x in below["skipped_too_large"]["tensors"]] == big
    small = run_quantstatic(f, q, declaration=decl, max_tensor_elements=64 * 128 - 1)["results"]
    assert small["skipped_too_large"]["n_tensors"] == 2                 # 1 次元の 128 要素は残る
    # 量子化の行が全部飛ぶと、宣言した中身の規則は照合 0 件で fail (pass にならない)
    assert small["verdict"] == "fail"
    small2 = run_quantstatic(f, q, declaration=_sk_decl(allow_unsupported=True),
                             max_tensor_elements=64 * 128 - 1)["results"]
    assert small2["verdict"] != "pass"


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "10"])
def test_max_tensor_elements_rejects_bad_values(tmp_path, bad):
    f, q, decl, _big, _lim = _skip_pair(tmp_path, "fp8")
    with pytest.raises(ValueError):
        run_quantstatic(f, q, declaration=decl, max_tensor_elements=bad)


def test_max_tensor_elements_with_several_sources(tmp_path):
    """フル精度側が複数のとき、飛ばしたテンソルはどの元も読まない (full_source を付けず、持っている元を記録する)。
    元どうしの整合の数にも入らない。fail 側の扱いは元が 1 つのときと同じ。"""
    import _nvfp4_synth as NS
    f, q, decl, big, lim = _skip_pair(tmp_path, "nvfp4")
    fb = str(tmp_path / "full_b")
    write_safetensors(os.path.join(fb, "model.safetensors"), NS.toy_full())
    rep = run_quantstatic(f, q, declaration=decl, full_alt=[fb], max_tensor_elements=lim)
    res = rep["results"]
    for r in res["rows"]:
        if r["tensor"] in big:
            assert r["kind"] == "unsupported" and "full_source" not in r
            assert r["skipped_too_large"]["available_on"] == ["full", "full_alt[0]"]
        else:
            assert "full_source" in r and "skipped_too_large" not in r
    assert res["skipped_too_large"]["n_tensors"] == len(big)
    keys = list(res)
    assert keys.index("skipped_too_large") == keys.index("full_sources") + 1
    assert res["verdict"] == "fail" and "allow_unsupported=false" in _failed_rules(res)
    res2 = run_quantstatic(f, q, declaration=_sk_decl(decl["quantstatic"], allow_unsupported=True), full_alt=[fb],
                           max_tensor_elements=lim)["results"]
    assert res2["verdict"] == "not_judged"
    assert "tensors skipped (max_tensor_elements)" in res2["declaration_check"]["coverage"]["uncovered"]


def test_max_tensor_elements_several_sources_use_the_largest_shape(tmp_path):
    """フル精度側が複数で、同じ名前のテンソルの形が元で違うとき、要素数は持っている元での最大 (どの元を先に渡しても
    同じ)。上限がその最大より小さければ飛ばし、最大ちょうどなら飛ばさない。"""
    rng = np.random.default_rng(11)
    a = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)        # 8192 要素
    b = bf16_round(rng.standard_normal((64, 100)).astype(np.float32) * 0.02)        # 6400 要素
    fa, fb, q = (str(tmp_path / n) for n in ("full_a", "full_b", "quant"))
    write_safetensors(os.path.join(fa, "model.safetensors"), {"a.weight": a, "b.weight": b})
    write_safetensors(os.path.join(fb, "model.safetensors"), {"a.weight": a, "b.weight": a})    # b.weight が 8192 要素
    write_safetensors(os.path.join(q, "model.safetensors"), {"a.weight": a.astype(np.float16),
                                                             "b.weight": b.astype(np.float16)},
                      dtypes={"a.weight": "F16", "b.weight": "F16"})
    for first, alt in ((fa, fb), (fb, fa)):
        for lim, skip in ((6399, True), (6400, True), (8191, True), (8192, False)):
            res = run_quantstatic(first, q, full_alt=[alt], max_tensor_elements=lim)["results"]
            r = {x["tensor"]: x for x in res["rows"]}["b.weight"]
            assert ("skipped_too_large" in r) is skip, (first, lim, r)
            if skip:
                assert r["kind"] == "unsupported" and r["skipped_too_large"]["n_elements"] == 8192, (first, lim, r)
                assert r["skipped_too_large"]["available_on"] == ["full", "full_alt[0]"]
            assert res["skipped_too_large"]["n_tensors"] == (1 if skip else 0) + (1 if lim < 8192 else 0)


def test_max_tensor_elements_cli(tmp_path, capsys):
    """CLI --max-tensor-elements: 画面に飛ばした本数・要素数・名前 (英日)、レポートは API と同じバイト。0 以下は終了コード 2。"""
    from kbi import cli
    f, q, decl, big, lim = _skip_pair(tmp_path, "fp8")
    d = str(tmp_path / "d.json")
    with open(d, "w") as fh:
        json.dump(decl, fh)
    o = str(tmp_path / "o.json")
    assert cli.main(["quant", "static", f, q, "--decl", d, "-o", o, "-q", "--max-tensor-elements", str(lim)]) == 1
    out = capsys.readouterr().out
    assert "飛ばしたテンソル: 1 本 (要素数の合計 32,768、--max-tensor-elements 32,767 を超えた。" + big[0] in out
    assert "確かめていない" in out
    with open(o, "rb") as fh:
        assert fh.read() == determinism.dumps(run_quantstatic(f, q, declaration=decl, max_tensor_elements=lim))
    assert cli.main(["--lang", "en", "quant", "static", f, q, "--decl", d, "-o", o, "-q",
                     "--max-tensor-elements", str(lim)]) == 1
    out = capsys.readouterr().out
    assert "skipped tensors: 1 (32,768 elements in all, above --max-tensor-elements 32,767; " + big[0] in out
    assert cli.main(["quant", "static", f, q, "--decl", d, "-o", o, "-q"]) == 0       # 既定は飛ばさない
    assert "飛ばしたテンソル" not in capsys.readouterr().out
    for bad in ("0", "-3"):
        assert cli.main(["quant", "static", f, q, "-o", o, "--max-tensor-elements", bad]) == 2
        assert "--max-tensor-elements" in capsys.readouterr().err


# --------------------------------------------------------------------------- F16 の格子: attn_q / attn_k の並べ替えはデータから選ぶ

def _f16_permute_pair(tmp_path, arch, permuted, perturb=0.0):
    """HF (BF16) の q_proj / k_proj と、それを F16 で書いた GGUF (permuted なら llama の並べ替えを当てて書く)。
    perturb > 0 なら、GGUF に書く前の値に別の乱数をこの大きさで足す (どちらの並べ替えでも説明できない重み)。"""
    rng = np.random.default_rng(2)
    hidden, n_head, n_kv, hd = 64, 4, 2, 16
    q = bf16_round(rng.standard_normal((n_head * hd, hidden)).astype(np.float32) * 0.05)
    k = bf16_round(rng.standard_normal((n_kv * hd, hidden)).astype(np.float32) * 0.05)
    write_safetensors(str(tmp_path / "hf" / "model.safetensors"),
                      {"model.layers.0.self_attn.q_proj.weight": q, "model.layers.0.self_attn.k_proj.weight": k})
    gq = ige.llama_permute(q, n_head, n_head) if permuted else q
    gk = ige.llama_permute(k, n_head, n_kv) if permuted else k
    if perturb:
        r2 = np.random.default_rng(9)
        gq = (gq + perturb * r2.standard_normal(gq.shape)).astype(np.float32)
        gk = (gk + perturb * r2.standard_normal(gk.shape)).astype(np.float32)
    _write_gguf(tmp_path / "q.gguf", {"blk.0.attn_q.weight": (gq, "F16"), "blk.0.attn_k.weight": (gk, "F16")},
                arch=arch, n_head=n_head, n_head_kv=n_kv, n_blocks=1)
    return str(tmp_path / "hf"), str(tmp_path / "q.gguf")


F16_PERM_DECL = {"kbi_declaration": "0.1", "quantstatic": {"max_tensor_rel_error": 0.01}}


@pytest.mark.parametrize("arch,permuted", [("qwen2", False), ("llama", True), ("qwen2", True), ("llama", False)])
def test_f16_grid_chooses_permutation_from_data(tmp_path, arch, permuted):
    """F16 の格子で比べる attn_q / attn_k も、量子化された型と同じ規則で並べ替えの有無をデータから選ぶ (選んだ結果は行の
    transform_choice、候補は transform)。並べ替えずに書いた F16 の GGUF でも、説明できない要素は出ない。"""
    f, q = _f16_permute_pair(tmp_path, arch, permuted)
    rep = run_quantstatic(f, q, declaration=F16_PERM_DECL)
    res = rep["results"]
    assert {r["kind"] for r in res["rows"]} == {"f16"}
    for r in res["rows"]:
        assert r["transform"]["op"] == "llama_permute"
        ch = r["transform_choice"]
        assert ch["chosen"] == ("permuted" if permuted else "not_permuted")
        assert ch["candidates"] == ["permuted", "not_permuted"]
        assert ch["expected"] == ("permuted" if arch == "llama" else "not_permuted")
        assert set(ch["sq_error"]) == {"permuted", "not_permuted"}
        assert r["stats"]["n_over_half_unexplained"] == 0
    assert res["summary"]["aggregate"]["n_over_half_unexplained"] == 0
    assert res["verdict"] == "consistent_with_self_measurement"         # 宣言の出所が未指定なので pass ではなくこの区分


@pytest.mark.parametrize("arch,permuted", [("qwen2", False), ("llama", True), ("qwen2", True), ("llama", False)])
def test_f16_grid_choice_does_not_pass_weights_neither_candidate_explains(tmp_path, arch, permuted):
    """どちらの並べ替えでも説明できない重み (別の値を足した F16) は、選んだ側でも説明できない要素が残り fail のまま。"""
    f, q = _f16_permute_pair(tmp_path, arch, permuted, perturb=0.01)
    rep = run_quantstatic(f, q, declaration=F16_PERM_DECL)
    res = rep["results"]
    for r in res["rows"]:
        e = r["transform_choice"]["sq_error"]
        assert e["permuted"] > 0 and e["not_permuted"] > 0
        assert r["stats"]["n_over_half_unexplained"] > 0
    assert res["verdict"] == "fail"
    failed = {x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]}
    assert "max_n_over_half_unexplained" in failed


# --------------------------------------------------------------------------- 並べ替えの選び方のまとめと注記 (全種別)

def _permute_pair(tmp_path, arch, q_perm, k_perm, qtype, const=False):
    """HF (BF16) の q_proj / k_proj と、それを qtype (F16 の格子 / Q8_0 / 量子化しない F32) で書いた GGUF。q_perm / k_perm
    が真のテンソルは llama の並べ替えを当てて書く。const なら値を定数にする (並べ替えても同じ値なので、どちらの並びでも同点)。"""
    rng = np.random.default_rng(4)
    hidden, n_head, n_kv, hd = 64, 4, 2, 16
    if const:
        q = np.full((n_head * hd, hidden), 0.03125, np.float32)
        k = np.full((n_kv * hd, hidden), -0.0625, np.float32)
    else:
        q = bf16_round(rng.standard_normal((n_head * hd, hidden)).astype(np.float32) * 0.05)
        k = bf16_round(rng.standard_normal((n_kv * hd, hidden)).astype(np.float32) * 0.05)
    write_safetensors(str(tmp_path / "hf" / "model.safetensors"),
                      {"model.layers.0.self_attn.q_proj.weight": q, "model.layers.0.self_attn.k_proj.weight": k})
    gq = ige.llama_permute(q, n_head, n_head) if q_perm else q
    gk = ige.llama_permute(k, n_head, n_kv) if k_perm else k
    _write_gguf(tmp_path / "q.gguf", {"blk.0.attn_q.weight": (gq, qtype), "blk.0.attn_k.weight": (gk, qtype)},
                arch=arch, n_head=n_head, n_head_kv=n_kv, n_blocks=1)
    return str(tmp_path / "hf"), str(tmp_path / "q.gguf")


_PERM_KIND = {"F16": "f16", "Q8_0": "affine", "F32": "unquantized"}
_Q = "model.layers.0.self_attn.q_proj.weight"
_K = "model.layers.0.self_attn.k_proj.weight"


@pytest.mark.parametrize("qtype", ["F16", "Q8_0", "F32"])
@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_transform_choice_default_layout_has_summary_without_note(tmp_path, qtype, arch):
    """構造の既定どおりに書いた GGUF (llama は並べ替えあり、qwen2 はなし): まとめに summary.transform_choice が付き、expected と
    違う行も割れも無いので、注記と画面の行は出ない。量子化された型・F16 の格子・量子化されていない行で同じ。"""
    from kbi import cli_checks
    perm = arch == "llama"
    f, q = _permute_pair(tmp_path, arch, perm, perm, qtype)
    rep = run_quantstatic(f, q, declaration=F16_PERM_DECL)
    res = rep["results"]
    assert {r["kind"] for r in res["rows"]} == {_PERM_KIND[qtype]}
    s = res["summary"]["transform_choice"]
    assert s["n_tensors"] == 2 and s["n_differs_from_expected"] == 0 and s["differs_from_expected"] == []
    assert s["mixed"] is False and s["n_undetermined"] == 0
    assert (s["n_permuted"], s["n_not_permuted"]) == ((2, 0) if perm else (0, 2))
    assert not any("row-permutation" in n or "chosen arrangement" in n for n in res["verdict_notes"])
    for lang in ("ja", "en"):
        assert not any("attn_q / attn_k" in ln for ln in cli_checks.quant_static_lines(rep, lang))


@pytest.mark.parametrize("qtype", ["F16", "Q8_0", "F32"])
@pytest.mark.parametrize("arch,q_perm,k_perm,n_diff,mixed", [
    ("qwen2", True, True, 2, False),            # 既定と逆の並び (そろっている)
    ("llama", False, False, 2, False),
    ("llama", True, False, 1, True),            # テンソルで割れている
    ("qwen2", False, True, 1, True),
])
def test_transform_choice_other_layout_is_noted_without_changing_verdict(tmp_path, qtype, arch, q_perm, k_perm,
                                                                         n_diff, mixed):
    """選んだ並びが expected と違う行があるか、テンソルで割れているとき: summary.transform_choice に本数・名前・割れを書き、
    verdict_notes と画面 (英・日) に 1 行。判定と宣言の規則の結果は、既定どおりに書いた同じ重みと同じ。"""
    from kbi import cli_checks
    f, q = _permute_pair(tmp_path / "x", arch, q_perm, k_perm, qtype)
    rep = run_quantstatic(f, q, declaration=F16_PERM_DECL)
    res = rep["results"]
    s = res["summary"]["transform_choice"]
    want_diff = sorted(n for n, p in ((_Q, q_perm), (_K, k_perm)) if p != (arch == "llama"))
    assert s["n_differs_from_expected"] == n_diff and s["differs_from_expected"] == want_diff
    assert s["mixed"] is mixed
    assert s["n_permuted"] == q_perm + k_perm and s["n_not_permuted"] == 2 - q_perm - k_perm
    notes = [n for n in res["verdict_notes"] if "summary.transform_choice" in n]
    assert len(notes) == 1
    assert ("were closer to the quantized side in the arrangement other than the converter's default" in notes[0]) \
        == bool(n_diff)
    assert "matched" not in notes[0]
    assert ("differs between tensors" in notes[0]) is mixed
    assert "does not check which arrangement" in notes[0] and "quantcross" in notes[0]
    assert res["declaration_check"]["verdict_notes"] == res["verdict_notes"]
    ja = [ln for ln in cli_checks.quant_static_lines(rep, "ja") if ln.startswith("attn_q / attn_k")]
    en = [ln for ln in cli_checks.quant_static_lines(rep, "en") if ln.startswith("attn_q / attn_k")]
    assert len(ja) == 1 and len(en) == 1
    assert "確かめない" in ja[0] and "quant cross" in ja[0] and ("割れている" in ja[0]) is mixed
    assert "does not check" in en[0] and "quant cross" in en[0] and _cjk_chars(en[0]) == []
    # 判定は変えない: 既定どおりに書いた同じ重みと、verdict・規則の結果が同じ
    perm = arch == "llama"
    f0, q0 = _permute_pair(tmp_path / "d", arch, perm, perm, qtype)
    res0 = run_quantstatic(f0, q0, declaration=F16_PERM_DECL)["results"]
    assert res["verdict"] == res0["verdict"]
    strip = [{k: v for k, v in x.items() if k != "observed"} for x in res["declaration_check"]["rules"]]
    strip0 = [{k: v for k, v in x.items() if k != "observed"} for x in res0["declaration_check"]["rules"]]
    assert strip == strip0


def _cjk_chars(s: str) -> list:
    return [c for c in s if "぀" <= c <= "ヿ" or "一" <= c <= "鿿"]


def test_transform_choice_tie_takes_expected():
    """並べ替えあり / なしが同点 (並べ替えても同じ値) なら、expected の側を採る。"""
    X = np.full((32, 8), 0.5, np.float32)
    for exp in (True, False):
        tr = {"op": "llama_permute", "n_head": 4, "n_head_kv": 4, "expected": exp}
        _, rec = ige.choose_transform(X, tr, X.copy())
        assert rec["sq_error"]["permuted"] == rec["sq_error"]["not_permuted"]
        assert rec["chosen"] == rec["expected"] == ("permuted" if exp else "not_permuted")


@pytest.mark.parametrize("qtype", ["F16", "Q8_0", "F32"])
@pytest.mark.parametrize("arch", ["llama", "qwen2"])
def test_transform_choice_tie_gives_no_note(tmp_path, qtype, arch):
    """並べ替えても値が変わらない重み (同点) では expected を採るので、expected と違う行も割れも無く、注記は出ない。"""
    f, q = _permute_pair(tmp_path, arch, False, False, qtype, const=True)
    res = run_quantstatic(f, q, declaration=F16_PERM_DECL)["results"]
    s = res["summary"]["transform_choice"]
    assert s["n_differs_from_expected"] == 0 and s["mixed"] is False
    assert not any("summary.transform_choice" in n for n in res["verdict_notes"])


def test_transform_choice_mixed_alone_is_noted():
    """割れているだけ (どの行も expected どおり) でも注記を出す。1 つのファイルの expected は構造の名前で 1 つに決まるので
    実ファイルでは起きないが、集計と注記の条件は「expected と違う行がある、または割れている」。"""
    from kbi.checks import quantstatic as qsm
    e = {"permuted": 0.0, "not_permuted": 1.0}
    rows = [{"tensor": "a", "transform_choice": {"chosen": "permuted", "expected": "permuted", "sq_error": e}},
            {"tensor": "b", "transform_choice": {"chosen": "not_permuted", "expected": "not_permuted", "sq_error": e}},
            {"tensor": "c", "transform_choice": None}]
    s = qsm._transform_choice_summary(rows)
    assert (s["n_tensors"], s["n_permuted"], s["n_not_permuted"], s["mixed"], s["n_differs_from_expected"]) == \
        (2, 1, 1, True, 0)
    notes = qsm._transform_choice_verdict_notes(rows)
    assert len(notes) == 1 and "differs between tensors" in notes[0] and "other than" not in notes[0]


@pytest.mark.parametrize("qtype", ["F16", "F32"])
@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_transform_choice_nonfinite_quant_values_are_undetermined(tmp_path, monkeypatch, qtype, bad):
    """量子化側に有限でない値があって二乗誤差が有限でない行 (NaN なら choose_transform は expected によらず並べ替えなし、
    inf なら同点で expected を採る) は、選べなかった行として n_undetermined にだけ数える。llama・既定どおりに書いた
    ファイルで、expected と違う行も割れも無く、注記と画面の行は出ない。"""
    from kbi import cli_checks
    real = _write_gguf

    def write_bad(path, tensors, **kw):
        a, qt = tensors["blk.0.attn_q.weight"]
        a = a.copy()
        a[0, 0] = float(bad)
        tensors = {**tensors, "blk.0.attn_q.weight": (a, qt)}
        return real(path, tensors, **kw)
    monkeypatch.setitem(globals(), "_write_gguf", write_bad)
    f, q = _permute_pair(tmp_path, "llama", True, True, qtype)
    monkeypatch.setitem(globals(), "_write_gguf", real)
    rep = run_quantstatic(f, q, declaration=F16_PERM_DECL)
    res = rep["results"]
    rq = next(r for r in res["rows"] if r["tensor"] == _Q)
    assert rq["transform_choice"]["chosen"] == ("not_permuted" if bad == "nan" else "permuted")
    assert rq["transform_choice"]["undetermined"] == ige.TRANSFORM_UNDETERMINED     # 選べなかったことが記録に残る
    rk = next(r for r in res["rows"] if r["tensor"] == _K)
    assert "undetermined" not in rk["transform_choice"]
    s = res["summary"]["transform_choice"]
    assert (s["n_tensors"], s["n_permuted"], s["n_not_permuted"], s["n_undetermined"]) == (2, 1, 0, 1)
    assert s["n_differs_from_expected"] == 0 and s["differs_from_expected"] == [] and s["mixed"] is False
    assert not any("summary.transform_choice" in n for n in res["verdict_notes"])
    for lang in ("ja", "en"):
        assert not any(ln.startswith("attn_q / attn_k") for ln in cli_checks.quant_static_lines(rep, lang))
    assert res["verdict"] == "fail"                 # 有限でない値は別の理由で fail のまま


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("exp", [True, False])
def test_choose_transform_records_undetermined_when_error_not_finite(bad, exp):
    """二乗誤差のどちらかが有限でないとき、choose_transform は選べなかったことを記録の undetermined に残す。比べる並びは
    従来と同じ (NaN は並べ替えなし、inf は同点で expected)。有限な入力 (同点を含む) の記録には undetermined を足さない。"""
    rng = np.random.default_rng(3)
    X = rng.standard_normal((32, 8)).astype(np.float32)
    tr = {"op": "llama_permute", "n_head": 4, "n_head_kv": 4, "expected": exp}
    Y = ige.llama_permute(X, 4, 4).copy()
    _, rec = ige.choose_transform(X, tr, Y)
    assert "undetermined" not in rec and rec["chosen"] == "permuted"
    _, rec = ige.choose_transform(X, tr, X.copy())
    assert "undetermined" not in rec and rec["chosen"] == "not_permuted"
    Y[0, 0] = float(bad)
    Xu, rec = ige.choose_transform(X, tr, Y)
    assert rec["undetermined"] == ige.TRANSFORM_UNDETERMINED
    want = "not_permuted" if bad == "nan" else rec["expected"]
    assert rec["chosen"] == want
    assert np.array_equal(Xu, ige.llama_permute(X, 4, 4) if want == "permuted" else X)
    from kbi.checks import quantstatic as qsm
    s = qsm._transform_choice_summary([{"tensor": "a", "transform_choice": rec}])
    assert (s["n_undetermined"], s["n_permuted"], s["n_not_permuted"], s["n_differs_from_expected"]) == (1, 0, 0, 0)


def test_transform_choice_undetermined_key_alone_counts_as_undetermined():
    """記録に undetermined がある行は、二乗誤差の欄によらず選べなかった行に数える。"""
    from kbi.checks import quantstatic as qsm
    e = {"permuted": 0.0, "not_permuted": 1.0}
    rows = [{"tensor": "a", "transform_choice": {"chosen": "not_permuted", "expected": "permuted", "sq_error": e,
                                                 "undetermined": ige.TRANSFORM_UNDETERMINED}}]
    s = qsm._transform_choice_summary(rows)
    assert (s["n_undetermined"], s["n_differs_from_expected"], s["mixed"]) == (1, 0, False)
    assert qsm._transform_choice_verdict_notes(rows) == []


def test_transform_choice_absent_without_candidates(tmp_path):
    """並べ替えの候補の無い入力 (attn_q / attn_k が無い) では、まとめに transform_choice の欄を足さず、注記も無い。"""
    f, q = _gguf_pair(tmp_path)
    res = run_quantstatic(f, q)["results"]
    assert not any("transform_choice" in r for r in res["rows"])
    assert "transform_choice" not in res["summary"]
    assert not any("summary.transform_choice" in n for n in res["verdict_notes"])


def test_transform_choice_cli_screen_and_merged_report(tmp_path, capsys):
    """CLI の画面 (英・日) に 1 行。終了コードは既定どおりに書いた同じ重みと同じ。まとめ (report) にも verdict_notes と同じ道で届く。"""
    from kbi import cli, reporting
    f, q = _permute_pair(tmp_path / "x", "qwen2", True, False, "F16")
    f0, q0 = _permute_pair(tmp_path / "d", "qwen2", False, False, "F16")
    d = str(tmp_path / "d.json")
    with open(d, "w") as fh:
        json.dump(F16_PERM_DECL, fh)
    o, o0 = str(tmp_path / "o.json"), str(tmp_path / "o0.json")
    rc0 = cli.main(["quant", "static", f0, q0, "--decl", d, "-o", o0, "-q"])
    assert "attn_q / attn_k" not in capsys.readouterr().out
    assert cli.main(["quant", "static", f, q, "--decl", d, "-o", o, "-q"]) == rc0
    out = capsys.readouterr().out
    assert "attn_q / attn_k の並べ替え: 選んだ結果を記録した 2 本のうち 1 本は、構造の名前から決まる既定と逆の並びの方が量子化側に近かった" in out and "割れている (並べ替えあり 1 本、なし 1 本)" in out
    # 同じ中身は画面に 1 回だけ: 専用の行を出すので、英語の注記の行としては出さない
    assert out.count("attn_q / attn_k") == 1 and not any(
        ln.startswith("  注記:") and "summary.transform_choice" in ln for ln in out.splitlines())
    assert cli.main(["--lang", "en", "quant", "static", f, q, "--decl", d, "-o", o, "-q"]) == rc0
    out = capsys.readouterr().out
    assert "attn_q / attn_k row permutation: of the 2 whose choice is recorded, 1 were closer to the quantized side" in out
    assert out.count("attn_q / attn_k") == 1 and not any(
        ln.startswith("  Note:") and "summary.transform_choice" in ln for ln in out.splitlines())
    assert "matched" not in out.split("attn_q / attn_k row permutation:")[1].splitlines()[0] and "(1 permuted, 1 not permuted)" in out
    with open(o, "rb") as fh:
        assert fh.read() == determinism.dumps(run_quantstatic(f, q, declaration=F16_PERM_DECL))
    with open(o) as fh:
        tn = [n for n in json.load(fh)["results"]["verdict_notes"] if "summary.transform_choice" in n]
    assert len(tn) == 1
    for lang in ("ja", "en"):
        merged = reporting.merge_reports(reporting.load_reports([o], lang), lang=lang)
        e = merged["results"]["checks"][0]
        assert e["check"] == "quantstatic"
        assert [n for n in e["verdict_notes"] if "summary.transform_choice" in n] == tn
        assert "summary.transform_choice" in reporting.to_markdown(merged, lang)


def test_screen_notes_skip_restated_notes_and_keep_the_limit():
    """画面の注記は先頭 SCREEN_NOTES 件。専用の行で出す注記 (skip_notes) は外し、外した分は後ろの注記が画面に入る。
    quantstatic の SCREEN_NOTES (形式の注記を画面に入る位置に置くときの件数) は画面の件数と同じ。"""
    from kbi import cli
    from kbi.checks import quantstatic as qsm
    assert cli.SCREEN_NOTES == qsm.SCREEN_NOTES
    notes = [f"n{i}" for i in range(7)]
    res = {"verdict_notes": notes}
    assert cli._screen_notes(res) == notes[:cli.SCREEN_NOTES]
    assert cli._screen_notes(res, ["n1"]) == ["n0", "n2", "n3", "n4", "n5"]
    assert cli._screen_notes({"declaration_check": {"verdict_notes": notes}}, ["n0", "x"]) == notes[1:6]


def test_quant_static_restated_notes_only_with_the_screen_line(tmp_path):
    """画面の注記から外すのは、専用の行が出るときの並べ替えの注記だけ。専用の行が出ない入力では何も外さない。"""
    from kbi import cli_checks
    f, q = _permute_pair(tmp_path / "x", "qwen2", True, False, "F16")
    rep = run_quantstatic(f, q, declaration=F16_PERM_DECL)
    tn = [n for n in rep["results"]["verdict_notes"] if "summary.transform_choice" in n]
    assert len(tn) == 1 and cli_checks.quant_static_restated_notes(rep) == tn
    f0, q0 = _permute_pair(tmp_path / "d", "qwen2", False, False, "F16")
    assert cli_checks.quant_static_restated_notes(run_quantstatic(f0, q0, declaration=F16_PERM_DECL)) == []


# --------------------------------------------------------------------------- FP8: F64 のスケール

def _fp8_f64_pair(tmp_path, scale_dtype, exact):
    """make_fp8_pair と同じ FP8 (float32 のスケール) を、スケールの dtype だけ変えて書く (F64 には float32 の値をそのまま
    入れる。値は同じ)。exact は make_fp8_pair のもの (True: float64 の x / s、False: float32 の x / s)。"""
    f, q = make_fp8_pair(tmp_path, "e4m3", exact=exact)
    idx = io.ShardIndex.from_dir(q)
    tens, dts = {}, {}
    for n in idx.names():
        info = idx[n]
        if n.endswith("weight_scale_inv"):
            tens[n], dts[n] = io.load_tensor(info).astype(np.float32), scale_dtype
        elif info.dtype.startswith("F8_"):
            tens[n], dts[n] = io.load_raw(info).reshape(info.shape), info.dtype
        else:
            tens[n], dts[n] = io.load_tensor(info), info.dtype
    os.remove(os.path.join(q, "model.safetensors"))
    write_safetensors(os.path.join(q, "model.safetensors"), tens, dtypes=dts)
    return f, q


def test_fp8_f64_scale_is_measured_without_requant_and_not_covered_by_it(tmp_path):
    """F64 のスケールの FP8: 例外で止まらずに測り、再量子化は試さずに理由を記録する。再量子化の保証が無い型として扱い、
    step_ratio_range と相対誤差の上限が無い宣言では被覆されず pass にならない (F32 のスケールで再現した入力は、その型が
    再量子化の保証の無い型に入らない)。"""
    decl = {"kbi_declaration": "0.1", "quantstatic": {"max_n_over_half_unexplained": 0}}
    f32 = run_quantstatic(*_fp8_f64_pair(tmp_path / "a", "F32", exact=False), declaration=decl)["results"]
    assert f32["summary"]["requant"]["n_reproduced"] == 3
    assert f32["declaration_check"]["coverage"]["no_guarantee_types"] == []
    f, q = _fp8_f64_pair(tmp_path / "b", "F64", exact=True)
    res = run_quantstatic(f, q, declaration=decl)["results"]
    rows = [r for r in res["rows"] if r["kind"] == "fp8"]
    assert len(rows) == 3
    for r in rows:
        assert r["scheme"]["scale"]["dtype"] == "F64"
        assert r["requant"]["attempted"] is False and "scale dtype F64" in r["requant"]["reason"]
        assert r["stats"]["n_over_half_unexplained"] == 0
    assert res["summary"]["requant"]["n_attempted"] == 0
    assert res["verdict"] == "not_judged"
    assert res["declaration_check"]["coverage"]["no_guarantee_types"] == ["F8_E4M3"]
    full = {"kbi_declaration": "0.1", "quantstatic": {"max_n_over_half_unexplained": 0,
                                                      "step_ratio_range": [0.9, 1.1], "max_tensor_rel_error": 0.1}}
    assert run_quantstatic(f, q, declaration=full)["results"]["verdict"] == "consistent_with_self_measurement"


# --------------------------------------------------------------------------- K 系の step 0 の規則の文

@pytest.mark.parametrize("qt", ["Q3_K", "Q6_K"])
def test_k_zero_step_rule_text_matches_zero_superblock_width(qt):
    """K_ZERO_STEP_RULE の文の「最大の格納 step が 0 の超ブロック」の幅は、コードの幅と同じ (n + 1)*SC*2^-25 (最小値を
    持たない型では m = 0)。幅のすぐ内側は説明でき、すぐ外側は説明できない。"""
    from kbi.checks.quantformats import measure as qm
    assert ("when the largest stored step of the super-block is 0, w*U is replaced by the absolute width "
            "(n + 1)*SC*2^-25, so the bound is (n + 1)*SC*2^-25 + m") in qm.K_ZERO_STEP_RULE
    n = ige.EXPECTED_STEP_RULE[qt][1]
    bound = (n + 1) * qm.K_SCALE_CODE_MAX[qt] * 2.0 ** -25
    k = qm.K_SUPERBLOCK
    ad = np.zeros(k)
    ad[0], ad[1] = bound * (1 - 1e-9), bound * (1 + 1e-9)
    rec = {"n_elements": 0, "n_nonzero_error": 0, "n_explained": 0, "max_error_over_max_step": None,
           "zero_superblock": {"n_elements": 0, "n_nonzero_error": 0, "n_explained": 0,
                               "max_abs_error_explained": None}, "n_subblocks_explained": 0}
    new, within = qm._k_zero_step_beyond(np.ones(k, bool), np.zeros(k, bool), np.zeros(k), np.zeros(k), ad, qt,
                                         np.ones(k, bool), rec)
    assert bool(within[0]) and not bool(new[0])
    assert not bool(within[1]) and bool(new[1])
