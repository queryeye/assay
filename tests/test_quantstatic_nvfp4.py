"""quantstatic の NVFP4 (E2M1 の符号 × 16 要素ブロックの E4M3 スケール × F32 の大域スケール) の単体テスト。
合成の小さな重みだけを使う。gguf パッケージに依存しない。

- E2M1 の符号表・丸め (同距離は偶数側、飽和) が参照の表と一致する。
- 2 つの流儀 (modelopt / compressed-tensors) の自前の量子化の対は合格し、大域スケール・ブロックスケール・符号が
  バイト単位で再現する (融合される組の大域スケールの共有を含む)。
- 書き換えの検出: 符号、ブロックスケール、大域スケール、低ランクの差し込み (量子化し直した場合と符号だけ変えた場合)。
- 重みを動かしてから量子化したもの (平滑化の折り込み、学習で更新した重みの代わり) は判定なしになり、pass にならない。
  宣言の rounding_of_full_weights で方式を申告できる。
- 端の場合: 丸めの同点、列数が 16 の倍数でない (modelopt の詰め物を含む)、ゼロのブロック、ブロックスケールが E4M3 の
  上限・下限に当たる、3 次元の重み、流儀の取り違えが起きない (FP8 の U8 と重ならない)、読まない形 (圧縮・並べ替えた
  ブロックスケール、MXFP8 の整数のスケール) は未対応として行に残る。
- 宣言あり・なし、names= の部分実行、2 回の実行のバイト一致。
"""
import json
import os

import numpy as np
import pytest

import _nvfp4_synth as S
from _synth import bf16_round, write_safetensors
from kbi.core import declare, determinism
from kbi.core import io_ext as iox
from kbi.checks.quantstatic import run_quantstatic
from kbi.checks.quantformats import nvfp4 as NV

T = "model.layers.1.mlp.down_proj.weight"
DECL = {"kbi_declaration": "0.1", "provenance": "independent",
        "provenance_source": "https://example.org/declaration.json",
        "quantstatic": {"spectral_ratio_max": 1.5, "step_ratio_range": {"NVFP4": [0.5, 2.0]},
                        "max_tensor_rel_error": {"NVFP4": 0.3}}}
STYLES = ("modelopt", "compressed-tensors")


def _decl(**kw):
    d = json.loads(json.dumps(DECL))
    d["quantstatic"].update(kw)
    return d


def _row(res, name):
    return next(r for r in res["rows"] if r["tensor"] == name)


def _failed(res):
    return sorted(r["rule"] for r in res["declaration_check"]["rules"] if not r["ok"])


def _run(f, q, **kw):
    return run_quantstatic(f, q, **kw)["results"]


# --------------------------------------------------------------------------- 符号表と丸め

def test_e2m1_table_and_rounding():
    tab = NV.io.float_table(NV.E2M1)
    assert list(tab[:8]) == list(S.E2M1_VALUES) and list(-tab[8:]) == list(S.E2M1_VALUES)
    assert np.isfinite(tab).all() and iox.float_format_max(NV.E2M1) == 6.0
    t = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.5, 100.0, -0.25, -0.1, -3.5, 0.2500001])
    _, c = iox.round_to_format(t, NV.E2M1)
    assert list(c) == list(S.e2m1_encode(t))
    assert list(c[:7]) == [0, 2, 2, 4, 4, 6, 6]          # 同距離は偶数の符号の側
    assert c[7] == 7 and c[8] == 7 and c[9] == 8 and c[11] == 14
    r = np.random.default_rng(0).standard_normal(100000) * 3
    assert (iox.round_to_format(r, NV.E2M1)[1] == S.e2m1_encode(r)).all()
    assert (iox.round_to_format(r, NV.E2M1)[1] == iox._round_reference(r, NV.E2M1)[1]).all()
    # 既存の形式の表は変わらない (E4M3 の NaN は 0x7F / 0xFF だけ)
    e4 = NV.io.float_table(NV.io.FP8_FORMATS["e4m3"])
    assert np.isnan(e4).sum() == 2 and np.isnan(e4[0x7F]) and np.isnan(e4[0xFF])


def test_pack_roundtrip():
    c = np.random.default_rng(1).integers(0, 16, (3, 5, 32)).astype(np.uint8)
    assert (NV.unpack_e2m1(S.pack(c)) == c).all() and (NV.pack_e2m1(c) == S.pack(c)).all()


# --------------------------------------------------------------------------- 自前の対

@pytest.mark.parametrize("style", STYLES)
def test_own_pair_passes_and_reproduces(tmp_path, style):
    f, q, rec = S.write_nvfp4_pair(tmp_path, style=style)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "pass", _failed(res)
    c = res["counts"]
    assert c["by_kind"] == {"nvfp4": 12, "unquantized": 3}
    assert c["unmatched_full"] == c["unmatched_quant"] == c["orphan_scale_tensors"] == 0
    assert c["quant_scale_tensors"] == 24
    if style == "compressed-tensors":
        assert res["mapping"]["renamed"]["count"] == 12
    else:
        assert "renamed" not in res["mapping"]
    agg = res["summary"]["aggregate"]
    assert agg["n_over_half_unexplained"] == 0 and agg["n_code_mismatch_unexplained"] == 0
    assert agg["n_over_one"] == 0 and agg["max_dev_steps"] < 0.5 + 1e-6
    assert list(res["summary"]["by_quant_dtype"]) == ["NVFP4"]
    nv = res["nvfp4"]
    assert nv["n_tensors"] == 12 and nv["requant"]["n_reproduced"] == 12
    assert nv["method"] == {"rounding_reproduced": 12} and nv["n_not_judged"] == 0
    # 融合される組 (q/k/v、gate/up) は組の最大値で大域スケールが再現する
    assert nv["requant"]["reproduced_by"].get("group_amax:div", 0) >= 4
    assert "not_judged" not in res["summary"]
    for r in res["rows"]:
        if r["kind"] != "nvfp4":
            continue
        assert r["quant_type"] == "NVFP4" and r["quant_dtype"] == "U8"
        assert r["requant"]["reproduced"] and r["method_assessment"]["judged"] is True
        b = r["stats"]["blocks"]
        assert b["unit"] == "scale_block" and b["block_elems"] == 16
        assert 0.9 < b["step_ratio"]["min"] <= b["step_ratio"]["max"] < 1.1
        assert 0.9 < r["spectral"]["ratio"] < 1.2
        assert r["scheme"]["style"] == style
    # 判定の型の単位と、方式の申告が undeclared に出る (NVFP4 があるときだけ)
    assert "quantstatic.rounding_of_full_weights" in res["declaration_check"]["undeclared"]
    assert res["declaration_check"]["coverage"]["items"]["NVFP4"]


def test_report_bytes_identical_and_no_declaration(tmp_path):
    f, q, _ = S.write_nvfp4_pair(tmp_path)
    a = determinism.dumps(run_quantstatic(f, q))
    b = determinism.dumps(run_quantstatic(f, q, workers=3))
    assert a == b
    rep = json.loads(a)
    assert rep["results"]["verdict"] == "not_judged"
    assert rep["params"]["nvfp4"]["requant_rules"]["modelopt"]
    assert "nvfp4" in rep["params"]["expected_step"]
    assert any(n.startswith("NVFP4:") for n in rep["notes"])


def test_requant_disabled_still_measures(tmp_path):
    f, q, _ = S.write_nvfp4_pair(tmp_path)
    res = _run(f, q, requant=False, spectral=False)
    r = _row(res, T)
    assert r["requant"] == {"attempted": False, "reason": "requant disabled (requant=False)"}
    assert r["method_assessment"]["assessment"] == "not_assessed"
    assert r["stats"]["n_over_half_unexplained"] == 0


# --------------------------------------------------------------------------- 書き換えの検出

def _post_codes(n, c, b, g):
    if n == T:
        c[3, 5] ^= 1
        c[10, 20] = (c[10, 20] + 2) & 15
    return c, b, g


def _post_block_scale(n, c, b, g):
    if n == T:
        b[2, 1] += 1
    return c, b, g


def _post_global(n, c, b, g):
    if n == T:
        g = np.float32(g * 1.25)
    return c, b, g


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("post,extra_failed", [(_post_codes, set()), (_post_block_scale, set()),
                                               (_post_global, {"spectral_ratio_max"})])
def test_tampering_detected(tmp_path, style, post, extra_failed):
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style, post=post)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "fail"
    assert {"require_requant_reproduced", "max_n_code_mismatch_unexplained"} | extra_failed <= set(_failed(res))
    r = _row(res, T)
    # 方式の違いとはみなさない (規則で照合される)
    assert r["method_assessment"]["judged"] is True
    assert r["requant"]["reproduced"] is False
    assert res["summary"]["requant"]["not_reproduced"] == [T]
    for x in res["rows"]:
        if x["kind"] == "nvfp4" and x["tensor"] != T:
            assert x["requant"]["reproduced"]


def _lowrank(X, mag, seed=5):
    rng = np.random.default_rng(seed)
    u, w = rng.standard_normal(X.shape[0]), rng.standard_normal(X.shape[1])
    return bf16_round((X + mag * np.abs(X).mean() * np.outer(np.sign(u), np.sign(w))).astype(np.float32))


def _replace_full(f):
    """フル精度側を差し込み前の重みに戻す (量子化版は差し込み後の重みから作った)。"""
    os.remove(os.path.join(f, "model.safetensors"))
    write_safetensors(os.path.join(f, "model.safetensors"), S.toy_full(0))


def test_lowrank_inserted_then_requantized_small_fails(tmp_path):
    """小さな低ランクの差し込みを入れてから量子化し直したもの: 大域スケールは変わらず、規則で照合されて fail。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, x_for=lambda n, X: _lowrank(X, 0.01) if n == T else X)
    _replace_full(f)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "fail"
    assert "require_requant_reproduced" in _failed(res)
    assert _row(res, T)["method_assessment"]["judged"] is True


def test_lowrank_inserted_then_requantized_large_is_not_pass(tmp_path):
    """大きな差し込みを入れてから量子化し直したものは、重みを動かす方式と静的には区別できず判定なしになる。
    pass にはならず、所見とスペクトル比が残る。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, x_for=lambda n, X: _lowrank(X, 0.3) if n == T else X)
    _replace_full(f)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "not_judged"
    fd = [x for x in res["findings"] if x["kind"] == "quant_not_rounding_of_full"]
    assert len(fd) == 1 and fd[0]["path"] == "NVFP4" and fd[0]["detail"]["examples"] == [T]
    assert fd[0]["detail"]["max_spectral_ratio"] > 4
    assert "NVFP4" in res["declaration_check"]["coverage"]["uncovered"]


def test_lowrank_codes_only_detected(tmp_path):
    """量子化した後で符号だけを変えて低ランクの差を入れたもの: スケールは再現し、符号と比で fail。"""
    X0 = S.toy_full(0)[T]

    def post(n, c, b, g):
        if n != T:
            return c, b, g
        s = S.E4[b].astype(np.float32) * g
        t = (_lowrank(X0, 0.3) / np.repeat(s, 16, axis=1)).astype(np.float32)
        return S.e2m1_encode(t), b, g
    f, q, _ = S.write_nvfp4_pair(tmp_path, post=post)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "fail"
    assert {"spectral_ratio_max", "require_requant_reproduced",
            "max_n_code_mismatch_unexplained"} <= set(_failed(res))
    r = _row(res, T)
    assert r["method_assessment"]["judged"] is True and r["method_assessment"]["global_scale_reproduced"]


# --------------------------------------------------------------------------- 判定なし

def _smooth(n, X):
    if n != T:
        return X
    cs = np.exp(np.random.default_rng(1).uniform(-0.7, 0.7, X.shape[1])).astype(np.float32)
    return bf16_round(X * cs)


def _trained(n, X):
    return bf16_round(X + np.random.default_rng(2).standard_normal(X.shape).astype(np.float32) * 0.0015)


@pytest.mark.parametrize("style", STYLES)
def test_moved_weights_not_judged(tmp_path, style):
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style, x_for=_smooth)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "not_judged" and _failed(res) == []
    r = _row(res, T)
    ma = r["method_assessment"]
    assert ma["judged"] is False and ma["assessment"] == "not_rounding_of_full"
    assert ma["global_scale_reproduced"] is False
    assert ma["frac_codes_not_nearest_stored_scales"] > NV.NOT_ROUNDING_MIN_FRAC
    nj = res["summary"]["not_judged"]
    assert nj["count"] == 1 and nj["tensors"] == [T] and nj["by_quant_type"] == {"NVFP4": 1}
    # 判定なしのテンソルは集計から外れる (ほかの 11 は再現)
    assert res["summary"]["aggregate"]["n_elements"] == 53248 - 96 * 64
    assert res["summary"]["requant"]["n_attempted"] == 11
    dc = res["declaration_check"]
    assert "not judged" in dc["coverage"]["uncovered"]["NVFP4"]
    assert dc["not_judged_tensors"]["count"] == 1
    assert [x["kind"] for x in res["findings"]] == ["quant_not_rounding_of_full"]
    assert res["nvfp4"]["n_not_judged"] == 1
    # 理由の文は判定なしを先頭に置く (被覆の不足だけの文にしない)
    assert dc["not_judged_reason"].startswith("1 quantized tensor(s) are not judged (NVFP4: 1; ")
    assert "not judged is not a pass" in dc["not_judged_reason"]


def test_all_trained_not_judged_not_fail(tmp_path):
    """全テンソルが判定なしのとき、宣言した中身の規則は当てない (照合できない規則の fail にしない)。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, x_for=_trained)
    res = _run(f, q, declaration=_decl(max_n_over_half=0))
    assert res["verdict"] == "not_judged" and _failed(res) == []
    dc = res["declaration_check"]
    assert "max_n_over_half" in dc["rules_not_applied"]["rules"]
    assert dc["not_judged_reason"].startswith("every quantized tensor is not judged")
    assert res["summary"]["not_judged"]["count"] == 12


def test_declared_method_overrides_data(tmp_path):
    # 最近接丸めだと申告すると、データからの判定なしを使わずに規則で照合する (fail)
    f, q, _ = S.write_nvfp4_pair(tmp_path / "a", x_for=_smooth)
    res = _run(f, q, declaration=_decl(rounding_of_full_weights=True))
    assert res["verdict"] == "fail" and "max_n_code_mismatch_unexplained" in _failed(res)
    assert res["declaration_check"]["not_judged_tensors"]["count"] == 0
    # 丸めではないと申告すると、その型は判定なし (データが再現していても)
    f, q, _ = S.write_nvfp4_pair(tmp_path / "b")
    for v in (False, {"NVFP4": False}):
        res = _run(f, q, declaration=_decl(rounding_of_full_weights=v))
        assert res["verdict"] == "not_judged" and _failed(res) == []
        assert res["declaration_check"]["not_judged_tensors"]["basis"] == "declaration"
        assert "rounding_of_full_weights = false" in res["declaration_check"]["coverage"]["uncovered"]["NVFP4"]
        assert "quantstatic.rounding_of_full_weights" not in res["declaration_check"]["undeclared"]
    with pytest.raises(declare.DeclarationError):
        _run(f, q, declaration=_decl(rounding_of_full_weights="no"))


# --------------------------------------------------------------------------- 端の場合

def _tie_tensor():
    """大域スケールが 2^-14、ブロックスケールが 448 になり、x / s がちょうど境目に乗る値を含む重み。"""
    amax = np.float32(2688.0 * 2.0 ** -14)
    s = np.float32(448.0) * np.float32(2.0 ** -14)
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -1.25, -1.75, -2.5, -3.5, -5.0, 1.0],
                    np.float32)
    row = np.concatenate([[amax], ties * s]).astype(np.float32)
    X = np.tile(row, (8, 2))
    assert (bf16_round(X) == X).all()
    return X


@pytest.mark.parametrize("ties,reproduced", [("even", True), ("away", False)])
def test_rounding_ties(tmp_path, ties, reproduced):
    full = {"model.layers.0.mlp.down_proj.weight": _tie_tensor()}
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, ties=ties)
    res = _run(f, q, declaration=DECL)
    r = res["rows"][0]
    st = r["stats"]
    # 同距離はどちらに丸めても 0.5 ステップ以内で、格納スケールの丸めで説明できる
    assert st["n_over_half"] == 0 and st["n_code_mismatch_unexplained"] == 0
    assert r["requant"]["reproduced"] is reproduced
    if reproduced:
        assert st["n_code_mismatch"] == 0 and res["verdict"] == "pass"
    else:
        assert st["n_code_mismatch"] == 8 * 8 * 2           # 偶数の側が下になる境目 (±0.25 / ±1.25 / ±2.5 / ±5)
        assert r["method_assessment"]["assessment"] == "nearest_under_stored_scales"
        assert _failed(res) == ["require_requant_reproduced"]


@pytest.mark.parametrize("style,packed_cols", [("modelopt", 24), ("compressed-tensors", 20)])
def test_ragged_columns(tmp_path, style, packed_cols):
    rng = np.random.default_rng(3)
    full = {"model.layers.0.mlp.down_proj.weight": bf16_round(rng.standard_normal((24, 40)).astype(np.float32))}
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, style=style)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "pass", _failed(res)
    r = res["rows"][0]
    assert r["kind"] == "nvfp4" and r["requant"]["reproduced"]
    assert r["stats"]["blocks"]["n_blocks"] == 24 * 3
    if style == "modelopt":
        assert r["scheme"]["padded_columns"] == 8 and r["scheme"]["n_padding_codes_nonzero"] == 0
    else:
        assert "padded_columns" not in r["scheme"]
    from kbi.core import io_safetensors as io
    qi = io.ShardIndex.from_dir(q)
    assert qi[r["quant_tensor"]].shape == (24, packed_cols)


@pytest.mark.parametrize("style", STYLES)
def test_zero_block_and_scale_limits(tmp_path, style):
    rng = np.random.default_rng(4)
    X = rng.standard_normal((16, 64)).astype(np.float32) * 0.02
    X[0, 16:32] = 0.0                                       # ゼロのブロック
    X[1, 32:48] = X[1, 32:48] * 1e-5                        # 下限 (2^-9) に当たるブロック
    X = bf16_round(X)
    full = {"model.layers.0.mlp.down_proj.weight": X}
    f, q, rec = S.write_nvfp4_pair(tmp_path, full=full, style=style)
    bsc = rec["model.layers.0.mlp.down_proj.weight"]["bsc"]
    assert (bsc == 0x7E).any()                              # 上限 448 (テンソルの最大を含むブロック)
    if style == "modelopt":
        assert bsc[0, 1] == S.e4m3_encode(1.0) and bsc[1, 2] == 0x01
    else:
        assert bsc[0, 1] == S.e4m3_encode(0.125)
    res = _run(f, q)
    r = res["rows"][0]
    assert r["requant"]["reproduced"], r["requant"]
    assert r["stats"]["n_over_half_unexplained"] == 0 and r["stats"]["n_zero_step_nonzero"] == 0
    assert r["stats"]["blocks"]["n_expected_step_zero"] == 1


@pytest.mark.parametrize("style", STYLES)
def test_three_dimensional_weight(tmp_path, style):
    rng = np.random.default_rng(6)
    full = {"model.layers.0.mlp.experts.down_proj.weight": bf16_round(
        rng.standard_normal((4, 32, 48)).astype(np.float32) * 0.02)}
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, style=style, quantize_names=list(full))
    res = _run(f, q, declaration=DECL, spectral_max_elems=1 << 20)
    r = res["rows"][0]
    assert r["kind"] == "nvfp4" and r["requant"]["reproduced"]
    assert r["stats"]["blocks"]["n_blocks"] == 4 * 32 * 3
    assert r["spectral"]["pieces"]["unit"] == "axis0_slice" and r["spectral"]["pieces"]["n"] == 4
    assert res["verdict"] == "pass", _failed(res)


def test_no_confusion_with_fp8_u8(tmp_path):
    """FP8 の U8 (config の quant_method が fp8) と NVFP4 の U8 は取り違えない。"""
    rng = np.random.default_rng(7)
    X = bf16_round(rng.standard_normal((32, 64)).astype(np.float32) * 0.02)
    # FP8 の U8: テンソル単位の F32 スケール
    s = np.float32(np.abs(X).max() / 448.0)
    _, c8 = iox.round_to_format((X / s).astype(np.float32), NV.io.FP8_FORMATS["e4m3"])
    write_safetensors(str(tmp_path / "f" / "model.safetensors"), {"a.weight": X, "b.weight": X})
    codes, bsc, g = S.quantize(X, "modelopt")
    write_safetensors(str(tmp_path / "q" / "model.safetensors"),
                      {"a.weight": c8.astype(np.uint8), "a.weight_scale": np.array([s], np.float32),
                       "b.weight": S.pack(codes), "b.weight_scale": bsc,
                       "b.weight_scale_2": np.asarray(g, np.float32).reshape(())},
                      dtypes={"a.weight": "U8", "a.weight_scale": "F32", "b.weight": "U8",
                              "b.weight_scale": "F8_E4M3", "b.weight_scale_2": "F32"})
    with open(tmp_path / "q" / "config.json", "w") as fh:
        json.dump({"quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}, fh)
    res = _run(str(tmp_path / "f"), str(tmp_path / "q"))
    kinds = {r["tensor"]: r["kind"] for r in res["rows"]}
    assert kinds == {"a.weight": "fp8", "b.weight": "nvfp4"}
    assert _row(res, "b.weight")["requant"]["reproduced"]
    assert res["counts"]["orphan_scale_tensors"] == 0 and res["counts"]["unmatched_quant"] == 0


def test_unsupported_layouts_stay_as_rows(tmp_path):
    rng = np.random.default_rng(8)
    X = bf16_round(rng.standard_normal((32, 64)).astype(np.float32) * 0.02)
    codes, bsc, g = S.quantize(X, "modelopt")
    g0 = np.asarray(g, np.float32).reshape(())
    q = {  # 圧縮されたブロックスケール (仕様の公開されていない符号化)
        "c.weight": S.pack(codes), "c.weight_scale_2": g0,
        "c.weight_scale.csf32_codes": np.zeros(8, np.uint8),
        # 並べ替えたブロックスケール (1 次元)
        "t.weight": S.pack(codes), "t.weight_scale": bsc.reshape(-1), "t.weight_scale_2": g0,
        # MXFP8 風 (E4M3 の重み + 整数の型のスケール)
        "m.weight": np.zeros((32, 64), np.uint8), "m.weight_scale": np.full((32, 2), 127, np.uint8)}
    dt = {"c.weight": "U8", "c.weight_scale_2": "F32", "c.weight_scale.csf32_codes": "U8",
          "t.weight": "U8", "t.weight_scale": "F8_E4M3", "t.weight_scale_2": "F32",
          "m.weight": "F8_E4M3", "m.weight_scale": "U8"}
    write_safetensors(str(tmp_path / "f" / "model.safetensors"), {"c.weight": X, "t.weight": X, "m.weight": X})
    write_safetensors(str(tmp_path / "q" / "model.safetensors"), q, dtypes=dt)
    res = _run(str(tmp_path / "f"), str(tmp_path / "q"), declaration=DECL)
    rows = {r["tensor"]: r for r in res["rows"]}
    assert {k: r["kind"] for k, r in rows.items()} == {"c.weight": "unsupported", "t.weight": "unsupported",
                                                       "m.weight": "unsupported"}
    assert "csf32_codes" in rows["c.weight"]["reason"]
    assert "tiled or swizzled" in rows["t.weight"]["reason"]
    assert "E8M0" in rows["m.weight"]["reason"]
    assert res["counts"]["unmatched_quant"] == 0 and res["counts"]["orphan_scale_tensors"] == 0
    assert res["verdict"] == "fail" and "allow_unsupported=false" in _failed(res)
    assert res["nvfp4"]["n_unsupported"] == 2 and res["nvfp4"]["n_measured"] == 0


def test_shape_mismatch(tmp_path):
    rng = np.random.default_rng(9)
    X = bf16_round(rng.standard_normal((16, 64)).astype(np.float32))
    codes, bsc, g = S.quantize(X, "modelopt")
    write_safetensors(str(tmp_path / "f" / "model.safetensors"),
                      {"a.weight": bf16_round(rng.standard_normal((16, 96)).astype(np.float32))})
    write_safetensors(str(tmp_path / "q" / "model.safetensors"),
                      {"a.weight": S.pack(codes), "a.weight_scale": bsc,
                       "a.weight_scale_2": np.asarray(g, np.float32).reshape(())},
                      dtypes={"a.weight": "U8", "a.weight_scale": "F8_E4M3", "a.weight_scale_2": "F32"})
    res = _run(str(tmp_path / "f"), str(tmp_path / "q"))
    assert res["rows"][0]["kind"] == "shape_mismatch" and res["rows"][0]["quant_shape"] == [16, 32]


def test_activation_scales_and_partial_run(tmp_path):
    f, q, _ = S.write_nvfp4_pair(tmp_path, input_scales=True)
    res = _run(f, q, declaration=DECL)
    assert res["counts"]["activation_scale_tensors"] == 12
    act = [x for x in res["findings"] if x["kind"] == "activation_scale_tensor"]
    assert len(act) == 1 and act[0]["detail"]["count"] == 12          # 種類ごとに 1 件
    assert res["verdict"] == "fail" and _failed(res) == ["allow_activation_scales=false"]
    res = _run(f, q, declaration=_decl(allow_activation_scales=True), names=[T, "model.embed_tokens.weight"])
    assert res["verdict"] == "partial" and res["selection"]["n_selected"] == 2
    assert res["nvfp4"]["n_tensors"] == 1


# ---- 大域スケールを格納された値のまま使う規則 (stored_global)

@pytest.mark.parametrize("style", STYLES)
def test_global_scale_over_more_than_the_tensor_reproduces(tmp_path, style):
    """大域スケールの最大値をテンソルより広い範囲で取った量子化 (校正で他の重みも見た場合など): 大域スケールは
    x から再現しないが、ブロックスケールと符号は格納の大域スケールの下で x からバイト再現するので pass。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style,
                                 amax_for=lambda n, a: a * 1.375 if n == T else a)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "pass" and _failed(res) == []
    row = next(r for r in res["rows"] if r["tensor"] == T)
    assert row["requant"]["reproduced_by"] == ["stored_global:div"]
    ma = row["method_assessment"]
    assert ma["assessment"] == "rounding_reproduced" and ma["global_scale_reproduced"] is False
    assert res["nvfp4"]["requant"]["reproduced_by"]["stored_global:div"] == 1


@pytest.mark.parametrize("style", STYLES)
def test_stored_global_scale_that_clips_is_not_reproduced(tmp_path, style):
    """格納の大域スケールがテンソルの最大値を表せない (切り詰める) ときは、ブロックスケールと符号が格納の大域スケール
    から再現しても、この規則では再現にしない。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style,
                                 amax_for=lambda n, a: a * 0.5 if n == T else a)
    res = _run(f, q, declaration=DECL)
    row = next(r for r in res["rows"] if r["tensor"] == T)
    sg = row["requant"]["rules"]["stored_global:div"]
    assert sg["global_scale_covers_amax"] is False and sg["reproduced"] is False
    assert row["requant"]["reproduced"] is False and res["verdict"] == "fail"


@pytest.mark.parametrize("style", STYLES)
def test_moved_weights_requantized_with_original_global_scale_fails(tmp_path, style):
    """量子化の後で重みを動かし、大域スケールは元の値のまま、ブロックスケールと符号を作り直したもの: 格納の大域スケール
    の規則でもブロックスケールと符号が元の x から再現しないので、判定ありで fail。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style,
                                 quant_x_for=lambda n, X: _lowrank(X, 0.02) if n == T else X)
    res = _run(f, q, declaration=DECL)
    row = next(r for r in res["rows"] if r["tensor"] == T)
    assert row["requant"]["reproduced"] is False
    assert row["method_assessment"]["judged"] is True
    assert res["verdict"] == "fail" and T in res["summary"]["requant"]["not_reproduced"]


@pytest.mark.parametrize("style", STYLES)
def test_global_scale_over_more_than_the_group_reproduces(tmp_path, style):
    """大域スケールを共有する組 (gate/up) の両方で、組より広い範囲の最大値を使った量子化。"""
    gu = ("model.layers.1.mlp.gate_proj.weight", "model.layers.1.mlp.up_proj.weight")
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style, amax_for=lambda n, a: a * 1.25 if n in gu else a)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "pass"
    for n in gu:
        rq = _row(res, n)["requant"]
        assert rq["reproduced_by"] == ["stored_global:div"]
        assert rq["rules"]["stored_global:div"]["amax_basis"] == "group"
        assert rq["global_scale_group"]["n_members"] == 2


@pytest.mark.parametrize("style", STYLES)
def test_group_partner_of_not_judged_tensor_stays_judged(tmp_path, style):
    """大域スケールを共有する組の片方 (up) にだけ変換を掛け込み、もう片方 (gate) は格納スケールの下で最近接に丸めた
    (スケールは最大値の規則でない) もの: up は判定なし、gate は判定ありのまま (組で判定なしを広げない)。"""
    gate, up = "model.layers.1.mlp.gate_proj.weight", "model.layers.1.mlp.up_proj.weight"

    def smooth_up(n, X):
        if n != up:
            return X
        cs = np.exp(np.random.default_rng(1).uniform(-0.7, 0.7, X.shape[1])).astype(np.float32)
        return bf16_round(X * cs)
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style, x_for=smooth_up,
                                 amax_for=lambda n, a: a * 0.75 if n in (gate, up) else a)
    res = _run(f, q, declaration=DECL)
    mg, mu = _row(res, gate)["method_assessment"], _row(res, up)["method_assessment"]
    assert mu["judged"] is False and mu["assessment"] == "not_rounding_of_full"
    assert mg["judged"] is True and mg["assessment"] in ("nearest_under_stored_scales", "codes_differ")
    assert mg["frac_codes_not_nearest_stored_scales"] < 0.01
    assert res["verdict"] == "fail" and gate in res["summary"]["requant"]["not_reproduced"]


def _fp8_full(f, names, block=(16, 16), n_neg_zero=0, scale_leaf="weight_scale_inv"):
    """フル精度側の names を FP8 (E4M3) とブロックごとの F32 スケールに置き換える。返り値は復元値 {name: X}。"""
    full = S.toy_full(0)
    dts, deq = {}, {}
    for i, n in enumerate(names):
        codes, sc, X = S.fp8_block(full[n], block, seed=i, n_neg_zero=n_neg_zero)
        full[n] = codes
        full[n[:-len("weight")] + scale_leaf] = sc
        dts[n], dts[n[:-len("weight")] + scale_leaf] = "F8_E4M3", "F32"
        deq[n] = X
    os.remove(os.path.join(f, "model.safetensors"))
    write_safetensors(os.path.join(f, "model.safetensors"), full, dtypes=dts)
    return deq


@pytest.mark.parametrize("style", STYLES)
def test_fp8_block_scaled_full_side_is_dequantized(tmp_path, style):
    """フル精度側が FP8 + 2 次元ブロックの F32 スケール: bfloat16(fp8 × scale) に復元して比べる。その値から量子化した
    ものは再現し、復元のしかたを行に記録する。-0 の FP8 を +0 に量子化した流儀 (x < 0 で符号を決める) も再現し、
    数を記録する。"""
    names = [n for n in S.toy_full(0) if S.is_linear(n)]
    probe = tmp_path / "probe"
    deq = _fp8_full(S.write_nvfp4_pair(probe)[0], names, n_neg_zero=7)
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style, x_for=lambda n, X: deq[n], zero_sign="compare")
    _fp8_full(f, names, n_neg_zero=7)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "pass", _failed(res)
    r = _row(res, T)
    assert r["kind"] == "nvfp4" and r["requant"]["reproduced"]
    fd = r["scheme"]["full_side_dequant"]
    assert fd["kind"] == "fp8_block_scale" and fd["block"] == [16, 16] and fd["result"] == NV.FULL_DEQUANT_RESULT
    hit = [x for x in r["requant"]["rules"].values() if x.get("reproduced")]
    assert hit and all(x["negative_zero_stored_as_positive"] == 7 for x in hit)
    assert r["full_dtype"] == "F8_E4M3"


def test_fp8_full_side_dequantized_still_detects_changes(tmp_path):
    """FP8 のフル精度側を復元して比べるときも、低ランクの差し込み (量子化し直し) と符号の書き換えは fail。"""
    names = [n for n in S.toy_full(0) if S.is_linear(n)]
    deq = _fp8_full(S.write_nvfp4_pair(tmp_path / "probe")[0], names)
    f, q, _ = S.write_nvfp4_pair(tmp_path / "lr", x_for=lambda n, X: _lowrank(deq[n], 0.01) if n == T else deq[n])
    _fp8_full(f, names)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "fail" and "require_requant_reproduced" in _failed(res)
    assert _row(res, T)["method_assessment"]["judged"] is True
    f, q, _ = S.write_nvfp4_pair(tmp_path / "cd", x_for=lambda n, X: deq[n], post=_post_codes)
    _fp8_full(f, names)
    res = _run(f, q, declaration=DECL)
    assert res["verdict"] == "fail"
    assert {"require_requant_reproduced", "max_n_code_mismatch_unexplained"} <= set(_failed(res))


def test_negative_zero_rule_counts_only_exact_zeros(tmp_path):
    """-0 を +0 にした流儀は「入力がちょうど -0」のときだけ一致に数える。小さな負の値 (0 に丸まる) の符号を
    +0 に書き換えたものは再現しない。"""
    def post(n, c, b, g):
        if n == T:
            z = (c == 8)
            assert z.any()
            c[z] = 0
        return c, b, g
    f, q, _ = S.write_nvfp4_pair(tmp_path, post=post)
    res = _run(f, q, declaration=DECL)
    r = _row(res, T)
    assert r["requant"]["reproduced"] is False and res["verdict"] == "fail"


@pytest.mark.parametrize("case", ["e8m0_block32", "row_block_f32", "e5m2_2d", "name_weight_scale", "bf16_scale"])
def test_full_side_fp8_unverified_layouts_are_unsupported(tmp_path, case):
    """フル精度側の FP8 の復元は、実物で式を確かめた配置 (E4M3 + 2 次元ブロックの F32 の weight_scale_inv) だけ。
    32 列ごとの E8M0 の指数、行だけのブロック、E5M2、名前が weight_scale、BF16 のスケールは理由つきの未対応。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path)
    full = S.toy_full(0)
    X = full.pop(T)
    m, n = X.shape
    codes = S.e4m3_encode(np.abs(X) * 100.0) | (np.signbit(X).astype(np.uint8) << 7)
    full[T] = codes.astype(np.uint8)
    stem = T[:-len("weight")]
    leaf, wdt, sdt = "weight_scale_inv", "F8_E4M3", "F32"
    scale = np.full((m // 16, n // 16), 0.01, np.float32)
    if case == "e8m0_block32":
        leaf, sdt, scale = "weight_scale", "U8", np.full((m, n // 32), 120, np.uint8)
    elif case == "row_block_f32":
        scale = np.full((m, n // 32), 0.01, np.float32)
    elif case == "e5m2_2d":
        wdt = "F8_E5M2"
    elif case == "name_weight_scale":
        leaf = "weight_scale"
    elif case == "bf16_scale":
        sdt = "BF16"
    full[stem + leaf] = scale
    os.remove(os.path.join(f, "model.safetensors"))
    write_safetensors(os.path.join(f, "model.safetensors"), full, dtypes={T: wdt, stem + leaf: sdt})
    res = _run(f, q, declaration=DECL)
    row = _row(res, T)
    assert row["kind"] == "unsupported" and "full-precision side is itself quantized" in row["reason"]
    assert "only F8_E4M3 weight" in row["reason"] and row["scheme"]["full_side_scales"] == [stem + leaf]
    assert "full_side_dequant_scales" not in res["mapping"]        # 復元しないスケールは対応しなかった名前のまま
    if leaf == "weight_scale_inv":
        assert res["counts"]["unmatched_full"] == 1
    assert res["verdict"] == "fail"


def _set_dtype(path, name, dtype):
    """safetensors のヘッダの dtype だけを書き換える (同じ長さの名前に限る)。"""
    import struct
    with open(path, "r+b") as fh:
        hl = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(hl))
        assert len(h[name]["dtype"]) == len(dtype)
        h[name]["dtype"] = dtype
        b = json.dumps(h, separators=(",", ":")).encode()
        assert len(b) <= hl
        fh.seek(8)
        fh.write(b + b" " * (hl - len(b)))


@pytest.mark.parametrize("wdt,scale_shape", [("I8", None), ("F8_E4M3", "bad")])
def test_quantized_full_precision_side_is_unsupported(tmp_path, wdt, scale_shape):
    """フル精度側が量子化済みで復元のしかたが分からないとき (整数の重み、形の合わないスケール): その行は判定なし
    ではなく、理由つきの unsupported。"""
    scale_dtype = "F32"
    f, q, _ = S.write_nvfp4_pair(tmp_path)
    full = S.toy_full(0)
    X = full.pop(T)
    codes = S.e4m3_encode(np.abs(X) * 100.0) | (np.signbit(X).astype(np.uint8) << 7)
    full[T] = codes.astype(np.uint8)
    stem = T[:-len("weight")]
    scale = (np.full((3, 5), 0.01, np.float32) if scale_shape == "bad"
             else np.full((X.shape[0], X.shape[1] // 32), 0.01, np.float32))
    full[stem + "weight_scale"] = scale
    os.remove(os.path.join(f, "model.safetensors"))
    write_safetensors(os.path.join(f, "model.safetensors"), full,
                      dtypes={T: "U8" if wdt == "I8" else wdt, stem + "weight_scale": scale_dtype})
    if wdt == "I8":
        _set_dtype(os.path.join(f, "model.safetensors"), T, "I8")
    res = _run(f, q, declaration=DECL)
    row = _row(res, T)
    assert row["kind"] == "unsupported" and "full-precision side is itself quantized" in row["reason"]
    assert row["scheme"]["full_side_scales"] == [stem + "weight_scale"]
    assert res["summary"].get("not_judged") is None
    assert res["verdict"] == "fail"          # 対応できない行は宣言の規則 (被覆) で落ちる (判定なしにはしない)



# --------------------------------------------------------------------------- 対応づけ・粗さの下限・詰め物・判定の境目

def _fp8_only_pair(tmp_path):
    """NVFP4 の無い入力: フル精度側 = FP8 + 2 次元ブロックの weight_scale_inv、量子化側 = FP8 + テンソル単位の weight_scale。"""
    rng = np.random.default_rng(4)
    full, fdt, q, qdt = {}, {}, {}, {}
    for i in range(2):
        X = bf16_round(rng.standard_normal((32, 64)).astype(np.float32) * 0.02)
        c, sc, _ = S.fp8_block(X, (16, 16), seed=i)
        full[f"l{i}.weight"], fdt[f"l{i}.weight"] = c, "F8_E4M3"
        full[f"l{i}.weight_scale_inv"], fdt[f"l{i}.weight_scale_inv"] = sc, "F32"
        q[f"l{i}.weight"], qdt[f"l{i}.weight"] = c, "F8_E4M3"
        q[f"l{i}.weight_scale"], qdt[f"l{i}.weight_scale"] = np.array(0.01, np.float32), "F32"
    write_safetensors(str(tmp_path / "f" / "model.safetensors"), full, dtypes=fdt)
    write_safetensors(str(tmp_path / "q" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "q" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {"quant_method": "fp8"}}, fh)
    return str(tmp_path / "f"), str(tmp_path / "q")


def test_fp8_only_input_keeps_full_side_scales_unmatched(tmp_path):
    """フル精度側のスケールを「復元に使った」として外すのは、量子化側が NVFP4 の対だけ。FP8 対 FP8 では
    対応しなかった名前のまま (allow_unmatched の規則も従来どおり)。"""
    f, q = _fp8_only_pair(tmp_path)
    res = _run(f, q, declaration={"kbi_declaration": "0.1", "quantstatic": {"max_n_over_half_unexplained": 0}})
    assert "full_side_dequant_scales" not in res["mapping"]
    assert res["counts"]["unmatched_full"] == 2
    assert res["mapping"]["unmatched_full"]["examples"] == ["l0.weight_scale_inv", "l1.weight_scale_inv"]
    assert "allow_unmatched=false" in _failed(res)
    # フル精度側が FP8 の符号 (それ自体量子化済み) なので、符号を値として測らず理由つきの未対応にする (0.2.1)
    assert {r["kind"] for r in res["rows"]} == {"unsupported"}
    assert all(r["full_side_quantized"] and "itself quantized" in r["reason"] for r in res["rows"])


def test_fp8_config_names_like_nvfp4_globals_keep_fp8_handling(tmp_path):
    """FP8 の入力に weight_global_scale / weight_scale_2 という名前があっても、NVFP4 の符号の配置
    (<m>.weight + weight_scale_2、<m>.weight_packed + weight_global_scale) が無ければ従来どおり。"""
    rng = np.random.default_rng(5)
    X = bf16_round(rng.standard_normal((16, 32)).astype(np.float32) * 0.02)
    c = (S.e4m3_encode(np.abs(X) * 1000) | (np.signbit(X).astype(np.uint8) << 7)).astype(np.uint8)
    full = {"a.weight": X, "b.weight": X}
    q = {"a.weight": c, "a.weight_scale": np.array(0.001, np.float32), "a.weight_global_scale": np.array(1.0, np.float32),
         "b.weight": c, "b.weight_scale": np.array(0.001, np.float32), "b.weight_scale_2": np.array(1.0, np.float32)}
    qdt = {"a.weight": "U8", "a.weight_scale": "F32", "a.weight_global_scale": "F32",
           "b.weight": "F8_E4M3", "b.weight_scale": "F32", "b.weight_scale_2": "F32"}
    write_safetensors(str(tmp_path / "f" / "model.safetensors"), full)
    write_safetensors(str(tmp_path / "q" / "model.safetensors"), q, dtypes=qdt)
    with open(tmp_path / "q" / "config.json", "w") as fh:
        json.dump({"model_type": "toy", "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"}}, fh)
    res = _run(str(tmp_path / "f"), str(tmp_path / "q"))
    assert _row(res, "a.weight")["kind"] == "fp8" and _row(res, "b.weight")["kind"] == "fp8"
    assert res["counts"]["unmatched_quant"] == 1 and res["mapping"]["unmatched_quant"]["examples"] == ["b.weight_scale_2"]
    # a.weight_global_scale は FP8 のスケールの名前の形 (従来から) で、a.weight は weight_scale を使うので孤立
    assert res["scale_tensors"]["orphan"] == ["a.weight_global_scale"] and "nvfp4" not in res


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("k,reproduced", [(2.0, True), (16.0, True), (2.0 ** 20, False), (2.0 ** 30, False)])
def test_stored_global_reproduces_only_when_not_too_coarse(tmp_path, style, k, reproduced):
    """格納の大域スケールが粗すぎて、最大値の規則なら正規数のブロックスケールが非正規数・下限・0 に落ちるものは
    stored_global でも再現にしない。倍率 (格納 ÷ 最大値の規則) を行と results.nvfp4 に記録する。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path, style=style, amax_for=lambda n, a: a * k if n == T else a)
    res = _run(f, q, declaration=DECL)
    r = _row(res, T)
    sg = r["requant"]["rules"]["stored_global:div"]
    assert sg["global_scale_ratio"] == pytest.approx(k, rel=1e-3)
    assert r["requant"]["reproduced"] is reproduced
    assert (sg["n_blocks_lost_precision"] == 0) is reproduced
    if reproduced:
        assert res["verdict"] == "pass"
        st = res["nvfp4"]["stored_global"]
        assert st["n_reproduced"] == 1
        assert st["global_scale_ratio"]["max"] == pytest.approx(k, rel=1e-3)
        assert st["global_scale_ratio"]["max_tensor"] == T
    else:
        assert res["verdict"] == "fail" and "require_requant_reproduced" in _failed(res)
        assert r["method_assessment"]["judged"] is True


def test_spectral_ratio_only_declaration_covers_nvfp4(tmp_path):
    """中身の規則が spectral_ratio_max だけの宣言で、NVFP4 の型が被覆されて pass になる。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path)
    d = json.loads(json.dumps(DECL))
    d["quantstatic"] = {"spectral_ratio_max": 1.5}
    res = _run(f, q, declaration=d)
    assert res["verdict"] == "pass", res["declaration_check"].get("not_judged_reason")


@pytest.mark.parametrize("code", [1, 8])
def test_nonzero_padding_codes_are_not_reproduced(tmp_path, code):
    """modelopt の詰め物の列の符号は 0 でなければ再現にしない (個数を記録する)。符号ビットだけの 8 (-0) も 0 ではない。"""
    full = S.toy_full(0, hidden=40)
    name = "model.layers.1.self_attn.q_proj.weight"

    def post(n, c, b, g):
        if n == name:
            c[..., 40:] = code
        return c, b, g
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, post=post)
    res = _run(f, q, declaration=DECL)
    r = _row(res, name)
    assert r["scheme"]["padded_columns"] == 8 and r["scheme"]["n_padding_codes_nonzero"] == 40 * 8
    assert r["requant"]["padding_codes_nonzero"] == 40 * 8 and r["requant"]["reproduced"] is False
    assert res["verdict"] == "fail"
    other = _row(res, "model.layers.0.self_attn.q_proj.weight")
    assert other["requant"]["padding_codes_nonzero"] == 0 and other["requant"]["reproduced"]


def _searched_scales(flip_frac=0.0, seed=3):
    """ブロックスケールを規則より大きく選び (符号 +2)、符号は格納スケールの下で最近接にした量子化 (スケールを探して
    決めた最近接丸めの代わり)。flip_frac の割合の要素の符号を 1 段ずらす (説明できない食い違い)。"""
    full = S.toy_full(0)
    X = full[T]

    def post(n, c, b, g):
        if n != T:
            return c, b, g
        b = (b.astype(np.int64) + 2).clip(0, 0x7E).astype(np.uint8)
        Sx = np.repeat(S.E4[b] * float(g), 16, axis=-1)[:, :X.shape[1]]
        t = (X / Sx).astype(np.float32)
        c = S.e2m1_encode(t)
        if flip_frac:
            mag = c & 7
            lv = S.E2M1_VALUES[mag]
            cand = np.flatnonzero(((mag >= 1) & (mag <= 5) & (np.abs(np.abs(t) - lv) < 0.1)).reshape(-1))
            k = int(round(flip_frac * c.size))
            assert cand.size >= k
            pick = np.random.default_rng(seed).choice(cand, k, replace=False)
            c.reshape(-1)[pick] += 1
        return c, b, g
    return full, post


def test_scale_searched_nearest_rounding_is_judged(tmp_path):
    """スケールを探して決めた最近接丸め (符号は格納スケールの下で最近接、ブロックスケールは規則外) は判定ありの
    nearest_under_stored_scales になり、既定の require_requant_reproduced で fail。"""
    full, post = _searched_scales()
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, post=post)
    res = _run(f, q, declaration=DECL)
    ma = _row(res, T)["method_assessment"]
    assert ma["judged"] is True and ma["assessment"] == "nearest_under_stored_scales"
    assert ma["frac_block_scales_matching_best_rule"] < 0.9 and 1 - ma["frac_codes_matching_best_rule"] > 0.01
    assert res["verdict"] == "fail" and "require_requant_reproduced" in _failed(res)


@pytest.mark.parametrize("frac,judged", [(0.008, True), (0.012, False)])
def test_not_judged_code_threshold_is_one_percent(tmp_path, frac, judged):
    """格納スケールの下で最近接でない符号の割合が 1% の少し下なら判定あり (codes_differ)、少し上なら判定なし。"""
    full, post = _searched_scales(frac)
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, post=post)
    res = _run(f, q, declaration=DECL)
    r = _row(res, T)
    n = r["stats"]["n_elements"]
    assert r["stats"]["n_code_mismatch_unexplained"] == int(round(frac * n))
    ma = r["method_assessment"]
    assert ma["judged"] is judged
    assert ma["assessment"] == ("codes_differ" if judged else "not_rounding_of_full")
    assert res["verdict"] == ("fail" if judged else "not_judged")


def test_reciprocal_rule_only_reproduces_with_mul_recip(tmp_path):
    """逆数を掛けて作った符号は tensor_amax:mul_recip でだけ再現する (割り算の規則では一部の符号が違う。乱数の
    重みでは違いがまれなので、同点に乗る要素を入れる)。"""
    name = "model.layers.0.mlp.down_proj.weight"
    rng = np.random.default_rng(11)
    X = (rng.standard_normal((64, 256)) * 0.02).astype(np.float32)
    # 境目 (同点) の上に乗る要素を入れる: x = f32(b × 実効スケール)。割り算はちょうど b になりやすく (偶数側へ)、逆数の
    # 掛け算は b の 1 ulp 上下になりやすい (上下どちらかへ)。ブロックの最大値は変えない
    bsc, g = S.quantize(X)[1:]
    Sx = np.repeat((S.E4[bsc] * np.float32(g)).astype(np.float32), 16, axis=1)
    pos = rng.random(X.shape) < 0.3
    pos &= np.abs(X) < np.repeat(np.abs(X).reshape(64, 16, 16).max(-1), 16, axis=1)
    bnd = rng.choice(np.array([0.25, 0.75, 1.75, 3.5], np.float32), X.shape)
    X = np.where(pos, (bnd * Sx).astype(np.float32) * np.sign(X), X).astype(np.float32)
    assert (S.quantize(X, op="div")[0] != S.quantize(X, op="mul_recip")[0]).any()
    f, q, _ = S.write_nvfp4_pair(tmp_path, full={name: X}, op="mul_recip")
    os.remove(os.path.join(f, "model.safetensors"))                # フル精度側を F32 のまま書き直す
    write_safetensors(os.path.join(f, "model.safetensors"), {name: X}, dtypes={name: "F32"})
    res = _run(f, q, spectral=False)
    rq = _row(res, name)["requant"]
    assert rq["reproduced_by"] == ["tensor_amax:mul_recip"]
    assert rq["rules"]["tensor_amax:div"]["code_bytes_match"] < rq["n_codes"]


def test_negative_zero_style_must_be_uniform_in_a_tensor(tmp_path):
    """-0 を +0 にする流儀は 1 本の中で全部か 0 個。-0 の入力のうち 1 つだけを -0 の符号で格納したものは再現しない。"""
    names = [n for n in S.toy_full(0) if S.is_linear(n)]
    deq = _fp8_full(S.write_nvfp4_pair(tmp_path / "probe")[0], names, n_neg_zero=7)
    z = np.flatnonzero(((deq[T] == 0) & np.signbit(deq[T])).reshape(-1))
    assert z.size >= 2

    def post(n, c, b, g):
        if n == T:
            c.reshape(-1)[z[0]] = 8            # 1 つだけ -0 の符号 (ほかは +0 の符号)
        return c, b, g
    f, q, _ = S.write_nvfp4_pair(tmp_path, x_for=lambda n, X: deq[n], zero_sign="compare", post=post)
    _fp8_full(f, names, n_neg_zero=7)
    res = _run(f, q, declaration=DECL)
    r = _row(res, T)
    assert r["requant"]["reproduced"] is False and res["verdict"] == "fail"
    assert all("negative_zero_stored_as_positive" not in x for x in r["requant"]["rules"].values())


def test_orphan_scale_text_follows_the_quantized_format_not_the_rows_measured(tmp_path):
    """孤立したスケールの所見の文は量子化側の形式で決まる: NVFP4 の配布物なら、names= で測った行に NVFP4 が無くても
    形式によらない文。"""
    f, q, _ = S.write_nvfp4_pair(tmp_path)
    write_safetensors(os.path.join(q, "extra.safetensors"),
                      {"model.layers.0.extra.weight_scale": np.ones((2, 2), np.float32)})
    full_rows = _run(f, q)
    part = _run(f, q, names=["model.embed_tokens.weight"])
    assert not any(r.get("quant_type") == "NVFP4" for r in part["rows"])
    for res in (full_rows, part):
        fd = [x for x in res["findings"] if x["kind"] == "orphan_scale_tensor"]
        assert len(fd) == 1 and "no quantized weight uses" in json.dumps(fd[0])


@pytest.mark.parametrize("frac,k,reproduced", [(1e-3, 1.375, True), (4.2e-5, 1.0, True), (4.2e-5, 1.375, False)])
def test_known_limit_tiny_block_under_coarser_stored_global(tmp_path, frac, k, reproduced):
    """既知の限界: 格納の大域スケールが最大値の規則より粗いと、テンソルの最大値に比べてごく小さいブロックが最大値の
    規則なら正規数・格納の下では非正規数になり、規則どおりのバイトでも再現にしない (安全側。符号とスケールは一致しうる)。
    宣言で require_requant_reproduced を緩めると、宣言した中身の規則で判定する。"""
    full = S.toy_full(0)
    X = full[T].copy()
    X[0, :16] = X[0, :16] / np.abs(X[0, :16]).max() * np.float32(frac * np.abs(X).max())
    full[T] = bf16_round(X)
    f, q, _ = S.write_nvfp4_pair(tmp_path, full=full, amax_for=lambda n, a: a * k if n == T else a)
    res = _run(f, q, declaration=DECL)
    r = _row(res, T)
    sg = r["requant"]["rules"]["stored_global:div" if k != 1.0 else "tensor_amax:div"]
    assert r["requant"]["reproduced"] is reproduced
    if not reproduced:
        assert sg["n_blocks_lost_precision"] >= 1 and sg["code_bytes_match"] == r["requant"]["n_codes"]
        assert sg["scale_bytes_match"] == r["requant"]["n_scales"]
        assert res["verdict"] == "fail" and "require_requant_reproduced" in _failed(res)
        assert any("known limit of the stored global scale rule" in n
                   for n in run_quantstatic(f, q, declaration=DECL)["notes"])
        d = json.loads(json.dumps(DECL))
        d["quantstatic"]["require_requant_reproduced"] = False
        assert _run(f, q, declaration=d)["verdict"] == "pass"
        # 再量子化の規則を外すと、再現しなかったテンソルのある型は再量子化の保証の無い型と同じ: step 比と相対誤差の上限が
        # その型に宣言されていなければ被覆の外 (判定なし。pass にしない)
        for drop in ("step_ratio_range", "max_tensor_rel_error"):
            d2 = json.loads(json.dumps(d))
            del d2["quantstatic"][drop]
            r2 = _run(f, q, declaration=d2)
            unc = r2["declaration_check"]["coverage"]["uncovered"]
            assert r2["verdict"] == "not_judged" and "NVFP4" in unc
            assert "require_requant_reproduced = false" in unc["NVFP4"] and drop in unc["NVFP4"]
        d3 = {"kbi_declaration": "0.1", "quantstatic": {"spectral_ratio_max": 1.5,
                                                        "require_requant_reproduced": False}}
        assert _run(f, q, declaration=d3)["verdict"] == "not_judged"
        assert any("for the whole run" in n for n in run_quantstatic(f, q, declaration=DECL)["notes"])
    else:
        # 再現したテンソルしか無い型には掛からない (再量子化の規則を外しても、スペクトル比だけで被覆される)
        d3 = {"kbi_declaration": "0.1", "provenance": "independent",
              "provenance_source": "https://example.org/declaration.json",
              "quantstatic": {"spectral_ratio_max": 1.5, "require_requant_reproduced": False}}
        assert _run(f, q, declaration=d3)["verdict"] == "pass"
