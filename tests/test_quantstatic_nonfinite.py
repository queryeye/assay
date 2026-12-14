"""quantstatic: 重みに NaN・inf があっても実行が最後まで進むこと (合成の小さな重みだけを使う)。

- フル精度側に有限でない値があるテンソルは、その元と比べず理由つきの未対応 (行の ``full_side_nonfinite``)。所見
  ``full_side_nonfinite`` (warning) と verdict の注記を出す。宣言があると既定の allow_unsupported=false で fail、true でも
  判定なし (被覆の外) まで。pass にならない。
- 量子化側 (配布物) に有限でない値があるテンソルは、所見 ``quant_side_nonfinite`` (warning) を出し、規則
  ``quant_side_finite`` で宣言によらず fail、その型は被覆の外。NVFP4 では判定なし (方式の違い) にしない。
- 量子化されていないテンソルも同じ: フル精度側に有限でない値があれば、量子化側と同じバイトでも「同一」に数えず未対応。
  量子化側だけにあれば quant_side_nonfinite。
- 量子化側だけ・フル精度側だけ・両方、どの形式 (GGUF・FP8・F16・NVFP4・EXL3) でも例外にならない。量子化側の有限でない
  値でスペクトル指標が計算できないときは、理由つきで計算しない。
- フル精度側が複数のとき、一部の元だけに有限でない値があっても例外にならず、その元は記録される。
- 量子化側の設定ファイル (quantization_config.json・config.json) の有限でない数・深い入れ子・壊れた JSON は実行を止めず、
  読めなかったことを記録する。宣言の深い入れ子は拒否する。
"""
import json
import os
import struct

import numpy as np
import pytest

import _exl3_synth as S
import _nvfp4_synth as N
from _synth import bf16_round, write_safetensors
from kbi.checks import quantstatic as Q
from kbi.checks.quantformats import measure as M
from kbi.checks.quantformats import spectral as SP
from kbi.core import declare, determinism
from kbi.core import io_ext as iox
from kbi.core import io_safetensors as io

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

FORMATS = ("gguf", "fp8", "f16", "nvfp4", "exl3")
SIDES = ("full", "quant", "both")
BAD = {"nan": np.nan, "inf": np.inf, "-inf": -np.inf}
DECL = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "https://example.org/declaration.json",
        "quantstatic": {"max_tensor_rel_error": 0.5}}
W = "model.layers.0.mlp.down_proj.weight"
W2 = "model.layers.1.mlp.down_proj.weight"


def _poison(X, v, at=(5, 9)):
    X = np.array(X, np.float32, copy=True)
    for k in at:
        X.flat[k] = v
    return X


# 書き出しは有限でない数を文字列にする (determinism.canonicalize)。その文字列の形
_NONFINITE_STRINGS = ('"NaN"', '"Infinity"', '"-Infinity"')


def _walk_floats(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _walk_floats(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _walk_floats(v)
    elif isinstance(o, (float, np.floating)):
        yield float(o)


def _strict(rep) -> dict:
    """レポートに有限でない数が無いこと: 書き出す前の値 (dict の中の float) に NaN・inf が無く、書き出した JSON にも
    NaN・Infinity のリテラルと、有限でない数を直した文字列 ("NaN"・"Infinity"・"-Infinity") が無い。"""
    bad_ = [v for v in _walk_floats(rep) if not np.isfinite(v)]
    assert not bad_, f"non-finite number(s) in the report before writing: {bad_[:5]}"
    text = determinism.dumps(rep).decode("utf-8")
    for lit in _NONFINITE_STRINGS:
        assert lit not in text, f"non-finite number written as {lit} in the report"

    def bad(name):
        raise AssertionError(f"non-finite number {name} in the report")
    return json.loads(text, parse_constant=bad)


@pytest.mark.parametrize("obj", [{"a": float("nan")}, {"a": [1.0, np.inf]}, {"a": {"b": -np.inf}},
                                 {"a": np.float32("nan")}])
def test_strict_rejects_nonfinite_numbers(obj):
    """_strict は空振りしない: 有限でない数を 1 つでも持つ値を拒む (書き出しが文字列に直す場合も)。"""
    with pytest.raises(AssertionError, match="non-finite"):
        _strict(obj)
    assert _strict({"a": 1.0, "b": ["NaN-free", 2]}) == {"a": 1.0, "b": ["NaN-free", 2]}


def _gguf_write(path, tensors, qtype):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(2)
    for name, A in tensors.items():
        if qtype == "F32":
            w.add_tensor(name, A.astype(np.float32))
        else:
            data = gguf.quants.quantize(A.astype(np.float32), gguf.GGMLQuantizationType[qtype])
            w.add_tensor(name, data, raw_dtype=gguf.GGMLQuantizationType[qtype])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make_pair(tmp, fmt, side, v, second=False):
    """形式 fmt の 1 テンソルの組。side の側 (full / quant / both) の値に v を入れる。second: GGUF・FP8・F16 で有限な
    テンソルをもう 1 本足す (名前は W2)。返り値 (full, quant, 比べる名前)。"""
    tmp = str(tmp)
    os.makedirs(tmp, exist_ok=True)
    rng = np.random.default_rng(3)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    X2 = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    Xf = _poison(X, v) if side in ("full", "both") else X
    Xq = _poison(X, v) if side in ("quant", "both") else X
    if fmt == "gguf":
        name = "blk.0.ffn_down.weight"
        ex = {"blk.1.ffn_down.weight": X2} if second else {}
        _gguf_write(os.path.join(tmp, "full.gguf"), {name: Xf, **ex}, "F32")
        _gguf_write(os.path.join(tmp, "q.gguf"), {name: Xq, **ex}, "Q8_0")
        return os.path.join(tmp, "full.gguf"), os.path.join(tmp, "q.gguf"), name
    f, q = os.path.join(tmp, "full"), os.path.join(tmp, "quant")
    if fmt in ("fp8", "f16"):
        srcs = {W: (Xf, Xq), **({W2: (X2, X2)} if second else {})}
        write_safetensors(os.path.join(f, "model.safetensors"), {n: a for n, (a, _b) in srcs.items()})
        qt, qd = {}, {}
        for n, (_a, B) in srcs.items():
            if fmt == "f16":
                qt[n], qd[n] = B.astype(np.float16), "F16"
                continue
            fin = np.where(np.isfinite(B), np.abs(B), 0.0)
            s = np.float32(fin.max() / 448.0)
            _, c = iox.round_to_format(B.astype(np.float64) / s, io.FP8_FORMATS["e4m3"])
            sk = n[:-len("weight")] + "weight_scale_inv"
            qt[n], qd[n] = c.astype(np.uint8).reshape(B.shape), "F8_E4M3"
            qt[sk], qd[sk] = np.array([s], np.float32), "F32"
        write_safetensors(os.path.join(q, "model.safetensors"), qt, dtypes=qd)
        return f, q, W
    if fmt == "nvfp4":
        full = N.toy_full(0)
        name = next(n for n in full if N.is_linear(n))
        clean = dict(full)
        given = dict(full)
        if side in ("full", "both"):
            given[name] = _poison(full[name], v)

        def x_for(n, A):
            return _poison(clean[n], v) if (n == name and side in ("quant", "both")) else clean[n]
        fd, qd, _ = N.write_nvfp4_pair(tmp, full=given, x_for=x_for)
        return fd, qd, name
    # EXL3: 1 本のモジュール。量子化側は suh に有限でない値を入れる (復元値が有限でない)
    m = "model.layers.0.mlp.down_proj"
    t, Wh, _ = S.make_module(rng, 128, 128, 4, "mul1")
    Xe = (Wh + 0.03 * float(np.sqrt((Wh ** 2).mean())) * rng.standard_normal(Wh.shape)).astype(np.float32)
    if side in ("full", "both"):
        Xe = _poison(Xe, v)
    if side in ("quant", "both"):
        t["suh"] = t["suh"].copy()
        t["suh"][3] = np.float16(v)
    os.makedirs(f, exist_ok=True)
    os.makedirs(q, exist_ok=True)
    S.write_st(os.path.join(f, "model.safetensors"), {m + ".weight": Xe}, {m + ".weight": "F32"})
    S.write_st(os.path.join(q, "model.safetensors"), {f"{m}.{k}": a for k, a in t.items()},
               {f"{m}.{k}": {"trellis": "I16", "suh": "F16", "svh": "F16"}.get(k, "I32") for k in t})
    return f, q, m + ".weight"


def _row(res, name):
    return next(r for r in res["rows"] if r["tensor"] == name)


def _kinds(res):
    return [x["kind"] for x in res["findings"]]


# --------------------------------------------------------------------------- 形式 × 側

def _failed(res) -> list:
    return [x["rule"] for x in res["declaration_check"].get("rules", []) if not x["ok"]]


def _assert_quant_nonfinite(rep, name, n_tensors=1):
    """量子化側の有限でない値の所見・規則・被覆・注記・params (name はその 1 本)。"""
    res = rep["results"]
    r = _row(res, name)
    fd = next(x for x in res["findings"] if x["kind"] == "quant_side_nonfinite")
    assert fd["level"] == "warning" and fd["path"] == "rows"
    assert fd["detail"]["n_tensors"] == n_tensors and name in fd["detail"]["examples"]
    assert fd["detail"]["n_values"] == Q._quant_nonfinite_n(r) > 0 if n_tensors == 1 else fd["detail"]["n_values"] > 0
    assert res["verdict"] == "fail" and Q.QUANT_FINITE_RULE in _failed(res)
    qr = next(x for x in res["declaration_check"]["rules"] if x["rule"] == Q.QUANT_FINITE_RULE)
    assert qr["source"] == "default" and qr["observed"]["n_tensors"] == n_tensors and name in qr["observed"]["tensors"]
    assert Q._nonfinite_unit(r) in res["declaration_check"]["coverage"]["uncovered"]
    assert ("have values on the quantized side that are not finite"
            in res["declaration_check"]["coverage"]["uncovered"][Q._nonfinite_unit(r)])
    assert any(n.startswith(f"{n_tensors} tensor(s) have values on the quantized side that are not finite")
               for n in res["verdict_notes"])
    assert rep["params"]["quant_side_nonfinite"] == M.QUANT_NONFINITE_RULE


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("fmt", FORMATS)
def test_every_format_and_side_runs_to_the_end(tmp_path, fmt, side, bad):
    f, q, name = make_pair(tmp_path, fmt, side, BAD[bad])
    rep = Q.run_quantstatic(f, q, declaration=DECL)
    res = rep["results"]
    r = _row(res, name)
    if side == "quant":
        # 量子化側だけ: フル精度側の未対応にはしない。量子化側の所見と規則 quant_side_finite (宣言によらず fail)
        assert "full_side_nonfinite" not in r and "full_side_nonfinite" not in _kinds(res)
        if fmt == "exl3":
            assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "nonfinite"
            # 復元は回転 (アダマール変換) で値を混ぜるので、inf の suh からも NaN (inf - inf) が出る。数の合計で見る
            qs = r["quant_side_nonfinite"]
            assert set(qs) == {"n_nan", "n_inf"} and Q._quant_nonfinite_n(r) == qs["n_nan"] + qs["n_inf"] > 0
            assert bad != "nan" or qs["n_inf"] == 0
        else:
            assert r["kind"] == (fmt if fmt != "gguf" else "affine")
            # FP8 (E4M3) は inf を持たないので、量子化の段で最大の符号に丸まる (量子化側は有限)
            assert (r["stats"]["n_nonfinite"] > 0) == (not (fmt == "fp8" and bad != "nan"))
        if fmt == "nvfp4":                      # 判定なし (方式の違い) に吸われない
            assert r["method_assessment"]["judged"] is True
            assert r["method_assessment"]["assessment"] == "quant_side_nonfinite"
            assert "quant_not_rounding_of_full" not in _kinds(res)
        if fmt == "fp8" and bad != "nan":
            assert "quant_side_nonfinite" not in _kinds(res) and Q.QUANT_FINITE_RULE not in _failed(res)
        else:
            # NVFP4: 名前の q_proj は大域スケールを q/k/v で共有するので、3 本とも量子化側が有限でない
            _assert_quant_nonfinite(rep, name, n_tensors=3 if fmt == "nvfp4" else 1)
        assert res["verdict"] != "pass"
        return
    if not (fmt == "nvfp4" and side == "both"):  # NVFP4 の both は大域スケールを共有する組の量子化側が有限でない
        _strict(rep)                            # フル精度側の有限でない値はレポートの数に出ない
    assert "quant_side_nonfinite" not in r       # フル精度側が先 (量子化側は数えない)
    assert r["kind"] == "unsupported" and r["full_side_nonfinite"] == (
        {"n_nan": 2, "n_inf": 0} if bad == "nan" else {"n_nan": 0, "n_inf": 2})
    assert Q._quant_nonfinite_n(r) == 0
    assert r["reason"].startswith("the full-precision side has 2 value(s) that are not finite")
    assert "stats" not in r and "spectral" not in r and "requant" not in r
    if fmt == "exl3":
        assert r["scheme"]["unsupported_code"] == "full_side_nonfinite" and r["quant_type"] == "EXL3_4bpw_mul1"
        assert res["exl3"]["unsupported_by_code"] == {"full_side_nonfinite": 1}
    if fmt == "nvfp4":
        assert r["quant_type"] == "NVFP4" and r["scheme"]["format"] == "nvfp4"
    fd = next(x for x in res["findings"] if x["kind"] == "full_side_nonfinite")
    assert fd["level"] == "warning" and fd["path"] == "rows"
    assert fd["detail"]["examples"] == [name] and fd["detail"]["n_tensors"] == 1
    assert fd["detail"]["n_tensors_not_compared"] == 1
    assert fd["detail"]["n_nan"] + fd["detail"]["n_inf"] == 2
    assert rep["params"]["full_side_nonfinite"] == M.FULL_NONFINITE_RULE
    assert any(n.startswith("1 tensor(s) were not compared with their full-precision side, which has values that are "
                            "not finite") for n in res["verdict_notes"])
    assert res["counts"]["unsupported"] >= 1
    assert res["verdict"] == "fail" and "allow_unsupported=false" in [
        x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]]


@pytest.mark.parametrize("fmt", FORMATS)
def test_allow_unsupported_gives_not_judged_never_pass(tmp_path, fmt):
    """allow_unsupported: true でも、有限でない値の元と比べなかったテンソルの型は被覆の外 (判定なし)。有限な入力なら
    pass になる宣言 (GGUF・FP8・F16 で確かめる) でも pass にならない。"""
    decl = json.loads(json.dumps(DECL))
    decl["quantstatic"].update({"allow_unsupported": True, "max_tensor_rel_error": 0.5})
    if fmt != "f16":                            # スケールを持つ型 (F16 はブロックの規則を照合しない)
        decl["quantstatic"].update({"step_ratio_range": [0.5, 2.0], "max_block_rel_error": 1.0})
    second = fmt in ("gguf", "fp8", "f16")
    if second:
        f0, q0, _ = make_pair(tmp_path / "clean", fmt, "none", np.nan, second=True)
        assert Q.run_quantstatic(f0, q0, declaration=decl)["results"]["verdict"] == "pass"
    f, q, name = make_pair(tmp_path / "bad", fmt, "full", np.nan, second=second)
    res = Q.run_quantstatic(f, q, declaration=decl)["results"]
    t = Q._qtype(_row(res, name))
    unc = res["declaration_check"]["coverage"]["uncovered"]
    assert t in unc and ("were not compared because their full-precision side has values that are not finite"
                         in unc[t])
    if second:
        assert res["verdict"] == "not_judged", res["declaration_check"].get("rules")
        assert res["declaration_check"]["not_judged_reason"].startswith(
            "1 tensor(s) (" + t + ": 1) were not compared because their full-precision side has values that are not "
            "finite")
        decl["quantstatic"]["allow_unsupported"] = False
        res = Q.run_quantstatic(f, q, declaration=decl)["results"]
        assert res["verdict"] == "fail" and [x["rule"] for x in res["declaration_check"]["rules"]
                                             if not x["ok"]] == ["allow_unsupported=false"]
    else:
        assert res["verdict"] != "pass"


def test_finite_input_has_no_trace(tmp_path):
    """有限な入力のレポートには、足した欄も所見も注記も出ない。"""
    for fmt in FORMATS:
        f, q, _ = make_pair(tmp_path / fmt, fmt, "none", np.nan)
        rep = Q.run_quantstatic(f, q, declaration=DECL)
        s = determinism.dumps(rep).decode("utf-8")
        assert "full_side_nonfinite" not in s and "not finite (" not in s, fmt
        assert SP.NONFINITE_REASON not in s
        for key in ("quant_side_nonfinite", Q.QUANT_FINITE_RULE, "unquantized_compare", "config_json_unreadable",
                    "config_bits_per_weight_unreadable", "not finite"):
            assert key not in s, (fmt, key)
        _strict(rep)


def test_exl3_layout_reason_comes_first(tmp_path):
    """EXL3 の読めない配置 (符号帳の目印が 2 つ) は、フル精度側に NaN があっても配置の理由のまま (値を読まない)。"""
    f, q, name = make_pair(tmp_path, "exl3", "full", np.nan)
    ix = io.ShardIndex.from_dir(q)
    m = name[:-len(".weight")]
    t = {n: io.load_raw(ix[n]).view({"I16": np.int16, "F16": np.float16, "I32": np.int32}[ix[n].dtype])
         .reshape(ix[n].shape) for n in ix.names()}
    t[m + ".mcg"] = np.array(0, np.uint32).reshape(())
    S.write_st(os.path.join(q, "model.safetensors"), t,
               {n: ("I32" if n.endswith((".mcg", ".mul1")) else ix[n].dtype if n in ix.names() else "I32") for n in t})
    res = Q.run_quantstatic(f, q)["results"]
    r = _row(res, name)
    assert r["kind"] == "unsupported" and r["scheme"]["unsupported_code"] == "two_codebook_markers"
    assert "full_side_nonfinite" not in r and "full_side_nonfinite" not in _kinds(res)


# --------------------------------------------------------------------------- スペクトル指標・ブロックの統計・再量子化

@pytest.mark.parametrize("fmt", ["gguf", "nvfp4"])
def test_quantized_nonfinite_spectral_not_computed(tmp_path, fmt):
    """量子化側の有限でない値で誤差の行列が有限でないとき、スペクトル指標は理由つきで計算しない (部分ごとでも)。
    再量子化とブロックの統計は最後まで進む。"""
    f, q, name = make_pair(tmp_path, fmt, "quant", np.nan)
    for kw in ({}, {"spectral_max_elems": 1024}):
        res = Q.run_quantstatic(f, q, **kw)["results"]
        r = _row(res, name)
        assert r["spectral"]["computed"] is False
        if kw:
            assert r["spectral"]["reason"].startswith("piece ")
        else:
            assert r["spectral"]["reason"] == SP.NONFINITE_REASON
        assert "requant" in r and r["stats"]["blocks"]["n_blocks"] > 0
        # NVFP4 の行も判定ありのまま (方式の違いにしない) なので、集計に入る
        assert {"tensor": name, "reason": r["spectral"]["reason"]} in res["summary"]["spectral"]["not_computed"]


def test_spectral_metrics_nonfinite_matrices():
    rng = np.random.default_rng(0)
    D, Nm, NI = (rng.standard_normal((8, 16)) for _ in range(3))
    ok = SP.spectral_metrics(D.copy(), Nm.copy(), NI.copy())
    assert ok["computed"] is True
    for which in range(3):
        mats = [D.copy(), Nm.copy(), NI.copy()]
        mats[which][2, 3] = np.inf if which else np.nan
        assert SP.spectral_metrics(*mats) == {"computed": False, "reason": SP.NONFINITE_REASON}


def test_full_nonfinite_counts_in_chunks(monkeypatch):
    monkeypatch.setattr(M, "CHUNK_ELEMS", 7)
    X = np.zeros((5, 9), np.float32)
    assert M.full_nonfinite(X) is None
    X[0, 1], X[2, 2], X[4, 8], X[3, 0] = np.nan, np.inf, -np.inf, np.nan
    assert M.full_nonfinite(X) == {"n_nan": 2, "n_inf": 2}
    assert M.full_nonfinite(X.astype(np.float64)[None]) == {"n_nan": 2, "n_inf": 2}


@pytest.mark.parametrize("fmt", ["gguf", "f16"])
def test_workers_and_names(tmp_path, fmt):
    f, q, name = make_pair(tmp_path, fmt, "both", np.inf)
    a = determinism.dumps(Q.run_quantstatic(f, q))
    b = determinism.dumps(Q.run_quantstatic(f, q, workers=2))
    assert a == b
    res = Q.run_quantstatic(f, q, names=[name])["results"]
    assert _row(res, name)["kind"] == "unsupported"


# --------------------------------------------------------------------------- フル精度側が複数

def _f16_sources(tmp, specs):
    """量子化側 F16 (有限な重みから) と、フル精度側の元 (specs の値を入れる。None は有限)。"""
    rng = np.random.default_rng(4)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    q = os.path.join(str(tmp), "quant")
    write_safetensors(os.path.join(q, "model.safetensors"), {W: X.astype(np.float16)}, dtypes={W: "F16"})
    out = []
    for k, v in enumerate(specs):
        d = os.path.join(str(tmp), f"full{k}")
        write_safetensors(os.path.join(d, "model.safetensors"), {W: X if v is None else _poison(X, v)})
        out.append(d)
    return out, q


@pytest.mark.parametrize("order", ["finite_first", "nonfinite_first"])
def test_several_sources_one_nonfinite(tmp_path, order):
    specs = [None, np.nan] if order == "finite_first" else [np.nan, None]
    fulls, q = _f16_sources(tmp_path, specs)
    rep = Q.run_quantstatic(fulls, q, declaration=DECL)
    res = rep["results"]
    _strict(rep)
    r = _row(res, W)
    assert r["kind"] == "f16" and "full_side_nonfinite" not in r       # 有限な元を採る
    good = 0 if order == "finite_first" else 1
    assert r["full_source"]["index"] == good
    other = r["full_source"]["others"][0]
    assert other["kind"] == "unsupported" and other["full_side_nonfinite"] == {"n_nan": 2, "n_inf": 0}
    rel = r["full_source"]["relation"][0]
    assert rel["within"] is False and rel["n_nonfinite_differ"] == 2
    fd = next(x for x in res["findings"] if x["kind"] == "full_side_nonfinite")
    assert fd["detail"]["n_tensors"] == 1 and fd["detail"]["n_tensors_not_compared"] == 0
    assert not any("which has values that are not finite" in n for n in res["verdict_notes"])
    assert res["verdict"] == "fail" and "allow_inconsistent_sources=false" in [
        x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]]
    decl = json.loads(json.dumps(DECL))
    decl["quantstatic"]["allow_inconsistent_sources"] = True
    assert Q.run_quantstatic(fulls, q, declaration=decl)["results"]["verdict"] == "not_judged"


def test_several_sources_all_nonfinite(tmp_path):
    fulls, q = _f16_sources(tmp_path, [np.nan, np.inf])
    res = Q.run_quantstatic(fulls, q, declaration=DECL)["results"]
    r = _row(res, W)
    assert r["kind"] == "unsupported" and r["full_side_nonfinite"] == {"n_nan": 2, "n_inf": 0}
    assert r["full_source"]["others"][0]["full_side_nonfinite"] == {"n_nan": 0, "n_inf": 2}
    fd = next(x for x in res["findings"] if x["kind"] == "full_side_nonfinite")
    assert (fd["detail"]["n_nan"], fd["detail"]["n_inf"], fd["detail"]["n_tensors_not_compared"]) == (2, 2, 1)
    assert res["verdict"] == "fail"
    decl = json.loads(json.dumps(DECL))
    decl["quantstatic"].update({"allow_inconsistent_sources": True, "allow_unsupported": True})
    res = Q.run_quantstatic(fulls, q, declaration=decl)["results"]
    assert res["verdict"] != "pass"             # 測った行が無いので宣言の中身の規則は照合 0 件 (評価できない)
    assert "F16" in res["declaration_check"]["coverage"]["uncovered"]


@pytest.mark.parametrize("fmt", ["nvfp4", "exl3"])
def test_several_sources_formats_that_check_in_measure(tmp_path, fmt):
    """形式の側で確かめる形式 (NVFP4・EXL3) も、一部の元だけに有限でない値があるとき例外にならない。"""
    f, q, name = make_pair(tmp_path / "a", fmt, "none", np.nan)
    f2, _q2, _ = make_pair(tmp_path / "b", fmt, "full", np.nan)
    res = Q.run_quantstatic([f, f2], q)["results"]
    r = _row(res, name)
    assert "full_side_nonfinite" not in r
    o = r["full_source"]["others"][0]
    assert o["kind"] == "unsupported" and o["full_side_nonfinite"]["n_nan"] == 2
    assert "full_side_nonfinite" in _kinds(res)


# --------------------------------------------------------------------------- 設定ファイル・宣言

@pytest.mark.parametrize("text", [
    '{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": NaN}}}',
    '{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": Infinity}}}',
    '{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": 1e400}}}',
    '{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": 1%s}}}',
    "[" * 100000,
    '{"a": ' * 100000,
])
def test_exl3_quantization_config_not_finite_or_too_deep(tmp_path, text):
    """quantization_config.json の有限でない数・float にならない数は読まない。深い入れ子のファイルは無いのと同じ。"""
    m = "model.layers.0.mlp.down_proj"
    f, q, _ = make_pair(tmp_path, "exl3", "none", np.nan)
    if "%s" in text:
        text = text % ((m, "0" * 400) if text.count("%s") == 2 else m)
    with open(os.path.join(q, "quantization_config.json"), "w", encoding="utf-8") as fh:
        fh.write(text)
    rep = Q.run_quantstatic(f, q)
    _strict(rep)
    sc = _row(rep["results"], m + ".weight")["scheme"]
    assert "config_bits_per_weight" not in sc and "config_bits_per_weight_matches" not in sc
    assert rep["results"]["exl3"]["n_config_bits_per_weight_differs"] == 0


@pytest.mark.parametrize("text", ["[" * 100000, '{"kbi_declaration": ' * 100000])
def test_declaration_nested_too_deeply_is_rejected(tmp_path, text):
    with pytest.raises(declare.DeclarationError, match="nested too deeply"):
        declare.loads_json(text)
    p = tmp_path / "d.json"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(declare.DeclarationError, match="nested too deeply"):
        declare.load(str(p))


def test_declaration_yaml_nested_too_deeply_is_rejected(tmp_path):
    pytest.importorskip("yaml")
    p = tmp_path / "d.yaml"
    p.write_text("[" * 100000, encoding="utf-8")
    with pytest.raises(declare.DeclarationError, match="nested too deeply"):
        declare.load(str(p))


# --------------------------------------------------------------------------- 量子化されていないテンソル

NORMS = ("model.layers.0.input_layernorm.weight", "model.layers.1.input_layernorm.weight")
DECL_F16 = {**DECL, "quantstatic": {"max_tensor_rel_error": 0.5}}


def _unq_pair(tmp, side, v, same_dtype=True, n_bad=1):
    """量子化側 F16 の重み 1 本と、量子化されていない正規化の重み 2 本 (先頭の n_bad 本の side の側に v を入れる)。
    same_dtype: 量子化側も BF16 (sha256 で比べる)。False なら量子化側は F32 (値で比べる)。"""
    rng = np.random.default_rng(5)
    X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
    full, quant, qd = {W: X}, {W: X.astype(np.float16)}, {W: "F16"}
    for i, n in enumerate(NORMS):
        a = bf16_round(1 + 0.1 * rng.standard_normal(64).astype(np.float32))
        bad = i < n_bad
        full[n] = _poison(a, v, at=(1, 7)) if bad and side in ("full", "both") else a
        quant[n] = _poison(a, v, at=(1, 7)) if bad and side in ("quant", "both") else a
        qd[n] = "BF16" if same_dtype else "F32"
    f, q = os.path.join(str(tmp), "full"), os.path.join(str(tmp), "quant")
    write_safetensors(os.path.join(f, "model.safetensors"), full)
    write_safetensors(os.path.join(q, "model.safetensors"), quant, dtypes=qd)
    return f, q


def test_unquantized_finite_pair_passes(tmp_path):
    for same in (True, False):
        f, q = _unq_pair(tmp_path / str(same), "none", np.nan, same_dtype=same)
        res = Q.run_quantstatic(f, q, declaration=DECL_F16)["results"]
        assert res["verdict"] == "pass", _failed(res)
        assert all(_row(res, n)["kind"] == "unquantized" and _row(res, n)["identical"] for n in NORMS)


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("same", [True, False], ids=["sha256", "values"])
def test_unquantized_same_nonfinite_on_both_sides_is_not_identical(tmp_path, same, bad):
    """両側の同じ位置に NaN・inf がある量子化されていないテンソル (バイトも値も同じ) は「同一」に数えず、フル精度側の
    有限でない値として未対応にする (既定で fail、allow_unsupported: true でも判定なし。pass にならない)。"""
    f, q = _unq_pair(tmp_path, "both", BAD[bad], same_dtype=same)
    rep = Q.run_quantstatic(f, q, declaration=DECL_F16)
    res = rep["results"]
    r = _row(res, NORMS[0])
    want = {"n_nan": 2, "n_inf": 0} if bad == "nan" else {"n_nan": 0, "n_inf": 2}
    assert r["kind"] == "unsupported" and r["full_side_nonfinite"] == want
    assert "identical" not in r and "values_identical" not in r
    assert r["reason"].startswith("the full-precision side has 2 value(s) that are not finite")
    assert "this unquantized tensor is not counted as identical to it" in r["reason"]
    uc = r["unquantized_compare"]
    assert uc["method"] == ("sha256" if same else "values") and uc["identical"] is True
    assert uc["quant_side_nonfinite"] == want and "max_abs_diff" not in uc
    assert _row(res, NORMS[1])["kind"] == "unquantized"       # 有限な方は従来どおり
    assert uc["n_unequal_where_full_finite"] == 0
    assert res["summary"]["unquantized"]["count"] == 1
    fd = next(x for x in res["findings"] if x["kind"] == "full_side_nonfinite")
    assert fd["detail"]["examples"] == [NORMS[0]] and fd["detail"]["n_tensors_not_compared"] == 1
    assert "quant_side_nonfinite" not in _kinds(res)           # フル精度側が先
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unsupported=false"]
    _strict(rep)
    decl = json.loads(json.dumps(DECL_F16))
    decl["quantstatic"]["allow_unsupported"] = True
    res = Q.run_quantstatic(f, q, declaration=decl)["results"]
    assert res["verdict"] == "not_judged"
    unc = res["declaration_check"]["coverage"]["uncovered"]
    assert "full-precision side has values that are not finite" in unc["unquantized tensors"]
    assert res["declaration_check"]["not_judged_reason"].startswith("1 tensor(s) (unquantized tensors: 1) were not "
                                                                    "compared")


@pytest.mark.parametrize("same", [True, False], ids=["sha256", "values"])
def test_unquantized_differences_at_finite_positions_are_counted(tmp_path, same):
    """フル精度側に NaN があり未対応にした量子化されていないテンソルで、量子化側が有限な位置でも違うとき、その数を
    n_unequal_where_full_finite に分けて記録する (n_unequal は NaN の位置を含む)。判定は変えない。"""
    f, q = _unq_pair(tmp_path, "full", np.nan, same_dtype=same)
    qp = os.path.join(q, "model.safetensors")
    ix = io.ShardIndex.from_dir(q)
    tens = {n: io.load_tensor(ix[n]) for n in ix.names()}
    tens[NORMS[0]] = tens[NORMS[0]].copy()
    tens[NORMS[0]][20:30] += 0.5                 # 有限な 10 か所を変える
    write_safetensors(qp, tens, dtypes={n: ix[n].dtype for n in tens})
    res = Q.run_quantstatic(f, q, declaration=DECL_F16)["results"]
    r = _row(res, NORMS[0])
    uc = r["unquantized_compare"]
    assert r["kind"] == "unsupported" and r["full_side_nonfinite"] == {"n_nan": 2, "n_inf": 0}
    assert uc["n_unequal"] == 12 and uc["n_unequal_where_full_finite"] == 10
    assert "n_unequal_where_full_finite" not in _row(res, NORMS[1])     # 有限な方には書かない
    assert res["verdict"] == "fail"


@pytest.mark.parametrize("same", [True, False], ids=["sha256", "values"])
def test_unquantized_full_side_only(tmp_path, same):
    f, q = _unq_pair(tmp_path, "full", np.nan, same_dtype=same)
    res = Q.run_quantstatic(f, q, declaration=DECL_F16)["results"]
    r = _row(res, NORMS[0])
    assert r["kind"] == "unsupported" and r["unquantized_compare"]["identical"] is False
    assert res["verdict"] == "fail" and _failed(res) == ["allow_unsupported=false"]


@pytest.mark.parametrize("bad", ["nan", "inf", "-inf"])
@pytest.mark.parametrize("same", [True, False], ids=["sha256", "values"])
def test_unquantized_quant_side_only(tmp_path, same, bad):
    """量子化されていないテンソルで量子化側だけに有限でない値: 違いに数え (unquantized_identical)、量子化側の所見と規則。"""
    f, q = _unq_pair(tmp_path, "quant", BAD[bad], same_dtype=same)
    rep = Q.run_quantstatic(f, q, declaration=DECL_F16)
    r = _row(rep["results"], NORMS[0])
    assert r["kind"] == "unquantized" and r["identical"] is False
    assert r["quant_side_nonfinite"] == ({"n_nan": 2, "n_inf": 0} if bad == "nan" else {"n_nan": 0, "n_inf": 2})
    assert "full_side_nonfinite" not in r
    _assert_quant_nonfinite(rep, NORMS[0])
    assert {"unquantized_identical", Q.QUANT_FINITE_RULE} <= set(_failed(rep["results"]))
    assert rep["results"]["findings"][-1]["detail"]["by_type"] == {"unquantized tensors": 1}


def test_unquantized_counts_with_several_tensors(tmp_path):
    """件数の文 (注記・判定なしの理由・所見) は本数を数える (2 本)。"""
    f, q = _unq_pair(tmp_path / "f", "both", np.nan, n_bad=2)
    decl = json.loads(json.dumps(DECL_F16))
    decl["quantstatic"]["allow_unsupported"] = True
    res = Q.run_quantstatic(f, q, declaration=decl)["results"]
    assert res["verdict"] == "not_judged"
    assert res["declaration_check"]["not_judged_reason"].startswith(
        "2 tensor(s) (unquantized tensors: 2) were not compared")
    assert any(n.startswith("2 tensor(s) were not compared with their full-precision side") for n in res["verdict_notes"])
    f, q = _unq_pair(tmp_path / "q", "quant", np.nan, n_bad=2)
    rep = Q.run_quantstatic(f, q, declaration=DECL_F16)
    _assert_quant_nonfinite(rep, NORMS[1], n_tensors=2)
    assert rep["results"]["declaration_check"]["coverage"]["uncovered"]["unquantized tensors"].startswith("2 tensor(s)")


def _f16_three(tmp, side, v, n_bad):
    """量子化側 F16 の 3 本 (先頭の n_bad 本の side の側に v を入れる)。有限なら pass になる宣言で使う。"""
    rng = np.random.default_rng(6)
    names = [f"model.layers.{i}.mlp.down_proj.weight" for i in range(3)]
    full, quant, qd = {}, {}, {}
    for i, n in enumerate(names):
        X = bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02)
        full[n] = _poison(X, v) if i < n_bad and side == "full" else X
        quant[n] = (_poison(X, v) if i < n_bad and side == "quant" else X).astype(np.float16)
        qd[n] = "F16"
    f, q = os.path.join(str(tmp), "full"), os.path.join(str(tmp), "quant")
    write_safetensors(os.path.join(f, "model.safetensors"), full)
    write_safetensors(os.path.join(q, "model.safetensors"), quant, dtypes=qd)
    return f, q, names


def test_quantized_counts_with_several_tensors(tmp_path):
    """量子化されたテンソル 2 本のフル精度側に NaN: 注記と判定なしの理由の件数は本数 (型の数でも 1 でもない)。"""
    f, q, names = _f16_three(tmp_path / "f", "full", np.nan, 2)
    decl = json.loads(json.dumps(DECL_F16))
    decl["quantstatic"]["allow_unsupported"] = True
    res = Q.run_quantstatic(f, q, declaration=decl)["results"]
    assert res["verdict"] == "not_judged"
    assert res["declaration_check"]["not_judged_reason"].startswith(
        "2 tensor(s) (F16: 2) were not compared because their full-precision side has values that are not finite")
    assert any(n.startswith("2 tensor(s) were not compared with their full-precision side") for n in res["verdict_notes"])
    fd = next(x for x in res["findings"] if x["kind"] == "full_side_nonfinite")
    assert fd["detail"]["n_tensors"] == 2 and fd["detail"]["n_nan"] == 4
    f, q, names = _f16_three(tmp_path / "q", "quant", np.nan, 2)
    rep = Q.run_quantstatic(f, q, declaration=DECL_F16)
    _assert_quant_nonfinite(rep, names[0], n_tensors=2)


# --------------------------------------------------------------------------- 量子化側: 宣言で外せない

def test_quant_side_nonfinite_is_never_a_pass_whatever_the_declaration(tmp_path):
    """量子化側の NaN は、既定の規則を全部緩め、上限を大きくした宣言でも fail (規則 quant_side_finite)。"""
    f, q, names = _f16_three(tmp_path, "quant", np.nan, 1)
    decl = json.loads(json.dumps(DECL_F16))
    decl["quantstatic"].update({"max_n_over_half_unexplained": 10 ** 9, "max_n_code_mismatch_unexplained": 10 ** 9,
                                "allow_unsupported": True, "allow_unmatched": True, "unquantized_identical": False,
                                "require_requant_reproduced": False})
    res = Q.run_quantstatic(f, q, declaration=decl)["results"]
    assert res["verdict"] == "fail" and Q.QUANT_FINITE_RULE in _failed(res)
    f0, q0, _ = _f16_three(tmp_path / "clean", "quant", np.nan, 0)
    assert Q.run_quantstatic(f0, q0, declaration=decl)["results"]["verdict"] != "fail"


def test_nvfp4_global_scale_nan_is_not_absorbed_into_not_judged(tmp_path):
    """NVFP4 の大域スケールが NaN・inf: 判定なし (方式の違い) にせず、量子化側の有限でない値の理由で既定で fail。
    rounding_of_full_weights: false を宣言しても fail。"""
    for bad in ("nan", "inf"):
        name = next(n for n in N.toy_full(0) if N.is_linear(n))

        def post(k, codes, bsc, g, bad=bad):
            return (codes, bsc, np.float32(BAD[bad])) if k == name else (codes, bsc, g)
        f, q, _ = N.write_nvfp4_pair(tmp_path / bad, post=post, groups=[])
        rep = Q.run_quantstatic(f, q, declaration=DECL)
        r = _row(rep["results"], name)
        assert r["method_assessment"] == {
            "judged": True, "assessment": "quant_side_nonfinite",
            "reason": r["method_assessment"]["reason"]}
        assert "is judged by the rules (quant_side_finite fails)" in r["method_assessment"]["reason"]
        assert "quant_not_rounding_of_full" not in _kinds(rep["results"])
        _assert_quant_nonfinite(rep, name)
        decl = json.loads(json.dumps(DECL))
        decl["quantstatic"]["rounding_of_full_weights"] = False
        res = Q.run_quantstatic(f, q, declaration=decl)["results"]
        assert res["verdict"] == "fail" and Q.QUANT_FINITE_RULE in _failed(res)


def test_nvfp4_fp8_full_side_dequantized_overflow_is_checked(tmp_path):
    """NVFP4 でフル精度側が FP8 + ブロックのスケール: 有限かどうかは復元した値で確かめる (符号は有限でも、スケールとの
    積が float32 であふれれば inf)。量子化されたテンソル・量子化されていないテンソル (埋め込み) の両方。"""
    full = N.toy_full(0)
    name = next(n for n in full if N.is_linear(n))
    emb = "model.embed_tokens.weight"
    f, q, _ = N.write_nvfp4_pair(tmp_path)
    dts = {}
    for n in (name, emb):
        codes, sc, _x = N.fp8_block(full[n], (16, 16))
        sc = sc.copy()
        sc[0, 0] = np.float32(1e37)             # 有限で正 (格子の条件は満たす)。448 × 1e37 は float32 の範囲の外
        full[n] = codes
        full[n[:-len("weight")] + "weight_scale_inv"] = sc
        dts[n], dts[n[:-len("weight")] + "weight_scale_inv"] = "F8_E4M3", "F32"
    os.remove(os.path.join(f, "model.safetensors"))
    write_safetensors(os.path.join(f, "model.safetensors"), full, dtypes=dts)
    res = Q.run_quantstatic(f, q, declaration=DECL)["results"]
    for n in (name, emb):
        r = _row(res, n)
        assert r["kind"] == "unsupported" and r["full_side_nonfinite"]["n_inf"] > 0, (n, r.get("reason"))
        assert r["full_dtype"] == "F8_E4M3"
    assert "full_side_dequant" in _row(res, emb) and "unquantized_compare" in _row(res, emb)
    assert res["verdict"] == "fail" and "allow_unsupported=false" in _failed(res)


def test_sha256_nonfinite_counts_in_chunks(tmp_path):
    """sha256 と同じ読み込みで数える NaN・inf の数 (かたまりの境をまたいでも、dtype ごとに値に直して数えた数と同じ)。"""
    rng = np.random.default_rng(7)
    a = rng.standard_normal(1000).astype(np.float32)
    a[[3, 400, 999]] = np.nan
    a[[10, 513]] = np.inf
    a[[700]] = -np.inf
    tens = {"bf16": a, "f16": a, "f32": a, "fin": np.ones(10, np.float32)}
    dts = {"bf16": "BF16", "f16": "F16", "f32": "F32", "fin": "BF16"}
    p = tmp_path / "m.safetensors"
    write_safetensors(str(p), tens, dtypes=dts)
    ix = io.ShardIndex.from_dir(str(tmp_path))
    for n in tens:
        for buf in (6, 64, 1 << 20):
            h, nf = io.tensor_sha256_nonfinite(ix[n], buf=buf)
            assert h == io.tensor_sha256(ix[n])
            assert nf == M.full_nonfinite(io.load_tensor(ix[n])), (n, buf)
    for dt, bits in (("F8_E4M3", [0x7F, 0xFF, 0x7E, 0x00]), ("F8_E5M2", [0x7C, 0xFC, 0x7D, 0x7B])):
        d = tmp_path / dt
        write_safetensors(str(d / "m.safetensors"), {"x": np.array(bits, np.uint8)}, dtypes={"x": dt})
        info = io.ShardIndex.from_dir(str(d))["x"]
        assert io.tensor_sha256_nonfinite(info)[1] == M.full_nonfinite(io.load_tensor(info))
    assert io.tensor_sha256_nonfinite(ix["fin"])[1] is None
    # F64 (書き出しの道具が F64 を書けないので、ヘッダを直接書く)。かたまりの大きさを 8 バイトの境に合わせない値も試す
    a64 = rng.standard_normal(1000)
    a64[[2, 501, 998]] = np.nan
    a64[[11, 600]] = np.inf
    a64[[777]] = -np.inf
    raw = a64.astype("<f8").tobytes()
    hdr = json.dumps({"x": {"dtype": "F64", "shape": [a64.size], "data_offsets": [0, len(raw)]}}).encode()
    hdr += b" " * ((8 - len(hdr) % 8) % 8)
    d = tmp_path / "f64"
    os.makedirs(d)
    with open(d / "m.safetensors", "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr)) + hdr + raw)
    info = io.ShardIndex.from_dir(str(d))["x"]
    for buf in (6, 64, 1 << 20):
        h, nf = io.tensor_sha256_nonfinite(info, buf=buf)
        assert h == io.tensor_sha256(info)
        assert nf == M.full_nonfinite(io.load_tensor(info)) == {"n_nan": 3, "n_inf": 3}, buf


# --------------------------------------------------------------------------- 設定ファイル (読めない値の記録)

@pytest.mark.parametrize("value", ["-Infinity", "NaN", "Infinity", '"4"', "true", "null"])
def test_exl3_config_unreadable_bpw_is_recorded(tmp_path, value):
    """quantization_config.json の bits_per_weight が読めない: 「違いなし」と区別して読めなかった本数を記録する。"""
    m = "model.layers.0.mlp.down_proj"
    f, q, _ = make_pair(tmp_path, "exl3", "none", np.nan)
    with open(os.path.join(q, "quantization_config.json"), "w", encoding="utf-8") as fh:
        fh.write('{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": %s}}}' % (m, value))
    rep = Q.run_quantstatic(f, q)
    _strict(rep)
    sc = _row(rep["results"], m + ".weight")["scheme"]
    assert "config_bits_per_weight" not in sc and "config_bits_per_weight_matches" not in sc
    assert sc["config_bits_per_weight_unreadable"].startswith("bits_per_weight in quantization_config.json is not a "
                                                              "finite number")
    assert rep["results"]["exl3"]["n_config_bits_per_weight_differs"] == 0
    assert rep["results"]["exl3"]["n_config_bits_per_weight_unreadable"] == 1


@pytest.mark.parametrize("value,differs", [("4", 0), ("5", 1)])
def test_exl3_config_readable_bpw_has_no_unreadable_record(tmp_path, value, differs):
    m = "model.layers.0.mlp.down_proj"
    f, q, _ = make_pair(tmp_path, "exl3", "none", np.nan)
    with open(os.path.join(q, "quantization_config.json"), "w", encoding="utf-8") as fh:
        fh.write('{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": %s}}}' % (m, value))
    rep = Q.run_quantstatic(f, q)
    assert "config_bits_per_weight_unreadable" not in _row(rep["results"], m + ".weight")["scheme"]
    assert "n_config_bits_per_weight_unreadable" not in rep["results"]["exl3"]
    assert rep["results"]["exl3"]["n_config_bits_per_weight_differs"] == differs


@pytest.mark.parametrize("text,why", [("{", "JSONDecodeError"), ("[" * 100000, "nested too deeply"),
                                      ("\udcff", "UnicodeDecodeError"),
                                      # JSON としては読めるが、書き出しの再帰で止まる深さ (上限 MAX_CONFIG_DEPTH で読まない)
                                      ('{"quantization_config": ' + '{"a": ' * 2000 + "1" + "}" * 2001,
                                       "more than 100 levels")])
@pytest.mark.parametrize("fmt", FORMATS)
def test_broken_config_json_does_not_stop_the_run(tmp_path, fmt, text, why):
    """config.json (量子化側とフル精度側) が壊れた JSON・深い入れ子・UTF-8 でない: 実行は止めず、無いのと同じに読んで
    理由を inputs に記録する (GGUF は config.json を読まない)。EXL3 は quantization_config.json も同じ。"""
    f, q, name = make_pair(tmp_path, fmt, "none", np.nan)
    data = text.encode("utf-8", "surrogateescape")
    dirs = [d for d in (f, q) if os.path.isdir(d)] or [os.path.dirname(q)]
    for d in dirs:
        (open(os.path.join(d, "config.json"), "wb")).write(data)
        if fmt == "exl3":
            (open(os.path.join(d, "quantization_config.json"), "wb")).write(data)
    rep = Q.run_quantstatic(f, q, declaration=DECL)
    determinism.dumps(rep)
    assert _row(rep["results"], name)["kind"] != "unsupported"
    if fmt == "gguf":
        assert "config_json_unreadable" not in json.dumps(rep["inputs"])
        return
    for side in ("full", "quant"):
        msg = rep["inputs"][side]["config_json_unreadable"]
        assert msg.startswith("config.json could not be read as JSON (") and why in msg
    if fmt == "exl3" and "levels" not in why:   # 読める深さなら quantization_config.json は tensor_storage が無いだけ
        sc = _row(rep["results"], name)["scheme"]
        assert sc["config_bits_per_weight_unreadable"].startswith("quantization_config.json could not be read as JSON")
        assert rep["results"]["exl3"]["n_config_bits_per_weight_unreadable"] == 1


@pytest.mark.parametrize("fmt", [f for f in FORMATS if f != "gguf"])
def test_unreadable_config_json_is_on_the_screen(tmp_path, fmt, capsys):
    """読めない config.json は、レポートの欄に加えて verdict の注記 (画面に出る先頭の件数の中) にも出す。"""
    from kbi import cli
    f, q, _ = make_pair(tmp_path, fmt, "none", np.nan)
    for d in (f, q):
        with open(os.path.join(d, "config.json"), "w", encoding="utf-8") as fh:
            fh.write("{")
    rep = Q.run_quantstatic(f, q, declaration=DECL)
    vn = rep["results"]["verdict_notes"]
    want = ["full-precision side: " + rep["inputs"]["full"]["config_json_unreadable"]
            + " (inputs.full.config_json_unreadable)",
            "quantized side: " + rep["inputs"]["quant"]["config_json_unreadable"]
            + " (inputs.quant.config_json_unreadable)"]
    assert vn[:2] == want and "JSONDecodeError" in want[0]
    for lang, tag in (("ja", "  注記: "), ("en", "  Note: ")):
        cli._summary("quant static", str(tmp_path / "r.json"), rep, lang=lang)
        shown = [ln[len(tag):] for ln in capsys.readouterr().out.splitlines() if ln.startswith(tag)]
        assert shown[:2] == want, lang
    if fmt == "exl3":
        assert any(n.startswith("EXL3:") for n in vn[:Q.SCREEN_NOTES])


@pytest.mark.parametrize("fmt", [f for f in FORMATS if f != "gguf"])
def test_config_json_with_bom_is_read(tmp_path, fmt):
    """先頭に BOM のある UTF-8 の config.json・quantization_config.json は、BOM の無いものと同じに読む。"""
    m = "model.layers.0.mlp.down_proj"
    f, q, name = make_pair(tmp_path, fmt, "none", np.nan)
    base = Q.run_quantstatic(f, q, declaration=DECL)
    for d in (f, q):
        with open(os.path.join(d, "config.json"), "wb") as fh:
            fh.write(b"\xef\xbb\xbf" + json.dumps({"model_type": "x"}).encode())
    if fmt == "exl3":
        with open(os.path.join(q, "quantization_config.json"), "wb") as fh:
            fh.write(b"\xef\xbb\xbf" + json.dumps(
                {"tensor_storage": {m: {"quant_format": "exl3", "bits_per_weight": 4}}}).encode())
    rep = Q.run_quantstatic(f, q, declaration=DECL)
    assert "config_json_unreadable" not in json.dumps(rep["inputs"])
    assert rep["results"]["verdict_notes"] == base["results"]["verdict_notes"] or fmt == "exl3"
    if fmt == "exl3":
        sc = _row(rep["results"], name)["scheme"]
        assert sc["config_bits_per_weight"] == 4.0 and "config_bits_per_weight_unreadable" not in sc


@pytest.mark.parametrize("text,what,typ", [("[1, 2]", "the top level", "array"), ('"x"', "the top level", "string"),
                                           ("3", "the top level", "number"), ("null", "the top level", "null"),
                                           ('{"tensor_storage": [1]}', "tensor_storage", "array"),
                                           ('{"tensor_storage": true}', "tensor_storage", "boolean")])
def test_exl3_quantization_config_not_an_object_is_recorded(tmp_path, text, what, typ):
    """quantization_config.json が JSON としては読めるが、最上位か tensor_storage がオブジェクトでない: 読めなかったことを
    行と results.exl3 に記録し、EXL3 の注記にも出す (型は trellis から決める)。tensor_storage が無いだけなら記録しない。"""
    m = "model.layers.0.mlp.down_proj"
    f, q, name = make_pair(tmp_path, "exl3", "none", np.nan)
    with open(os.path.join(q, "quantization_config.json"), "w", encoding="utf-8") as fh:
        fh.write(text)
    res = Q.run_quantstatic(f, q)["results"]
    sc = _row(res, name)["scheme"]
    assert sc["config_bits_per_weight_unreadable"] == (f"quantization_config.json is JSON, but {what} is not an object "
                                                       f"({typ}); the bits per weight it states are not compared with "
                                                       "the trellis")
    assert res["exl3"]["n_config_bits_per_weight_unreadable"] == 1 and _row(res, name)["kind"] == "exl3"
    note = next(n for n in res["verdict_notes"] if n.startswith("EXL3:"))
    assert "1 tensor(s) have a bits_per_weight in quantization_config.json that could not be read" in note
    with open(os.path.join(q, "quantization_config.json"), "w", encoding="utf-8") as fh:
        fh.write('{"quant_method": "exl3"}')
    res = Q.run_quantstatic(f, q)["results"]
    assert "config_bits_per_weight_unreadable" not in _row(res, name)["scheme"]
    assert not any("quantization_config.json" in n for n in res["verdict_notes"])


def test_quant_nonfinite_count_defers_to_full_side():
    """量子化側の数はフル精度側が有限で比べた行だけ: フル精度側に有限でない値がある行は、量子化側の記録があっても 0。"""
    nf = {"n_nan": 1, "n_inf": 0}
    assert Q._quant_nonfinite_n({"kind": "unsupported", "full_side_nonfinite": nf, "quant_side_nonfinite": nf}) == 0
    assert Q._quant_nonfinite_n({"kind": "unquantized", "quant_side_nonfinite": {"n_nan": 1, "n_inf": 2}}) == 3
    assert Q._quant_nonfinite_n({"kind": "f16", "stats": {"n_nonfinite": 4}, "full_side_nonfinite": nf}) == 0
    assert Q._quant_nonfinite_n({"kind": "f16", "stats": {"n_nonfinite": 4}}) == 4
