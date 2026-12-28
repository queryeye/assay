"""shape の長い実行の守り: 知らない dtype / F8_E8M0 で落ちない、メモリの見張り、--max-tensor-elements、
途中経過のファイル (sha256 の数え上げを解析より先に書く) と未完の部分レポート。

どれも合成の小さな固定データで確かめる。メモリの見張りは使えるメモリを小さい値に差し替えて飛ばす経路を通し、止め方は
子プロセスに SIGTERM・SIGKILL を送って確かめる (子プロセスの中で 1 本目の解析の後を遅くして、途中で止まるようにする)。
"""
import json
import os
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from _synth import bf16_round, make_pair, write_safetensors

from kbi import cli
from kbi.checks import shape as S
from kbi.core import determinism, io_safetensors as io, partial

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SMALL = "model.layers.0.self_attn.o_proj.weight"      # 16 × 16
BIG = "model.layers.1.mlp.down_proj.weight"           # 32 × 64
VEC = "model.layers.0.input_layernorm.weight"         # 64
BUNDLE = "model.layers.2.experts.down_proj"           # 4 × 32 × 64
DECL = {"kbi_declaration": "0.1", "provenance": "independent",
        "provenance_source": "https://example.org/declaration.json",
        "changed": {"allow_any_scope": True}, "per_tensor": {"rank99_max": 64}}


def _pair(tmp_path, extra_base=None, extra_deriv=None, dtypes=None, raw_b=None, raw_d=None):
    """原盤と派生 (SMALL・BIG・VEC・BUNDLE を変える)。extra_*: 足すテンソル、raw_*: 知らない dtype のテンソル。"""
    rng = np.random.default_rng(7)
    base = {SMALL: rng.standard_normal((16, 16)).astype(np.float32) * 0.05,
            BIG: rng.standard_normal((32, 64)).astype(np.float32) * 0.05,
            VEC: np.ones(64, np.float32),
            BUNDLE: rng.standard_normal((4, 32, 64)).astype(np.float32) * 0.05,
            "model.embed_tokens.weight": rng.standard_normal((8, 16)).astype(np.float32) * 0.05}
    base = {k: bf16_round(v) for k, v in base.items()}
    deriv = dict(base)
    for k in (SMALL, BIG, VEC, BUNDLE):
        deriv[k] = bf16_round(base[k] + 0.01 * rng.standard_normal(base[k].shape).astype(np.float32))
    base.update(extra_base or {})
    deriv.update(extra_deriv or {})
    b, d = str(tmp_path / "base"), str(tmp_path / "deriv")
    write_safetensors(os.path.join(b, "model.safetensors"), base, dtypes=dtypes, raw_dtypes=raw_b)
    write_safetensors(os.path.join(d, "model.safetensors"), deriv, dtypes=dtypes, raw_dtypes=raw_d)
    return b, d


def _rows(rep):
    return {r["tensor"]: r for r in rep["results"]["rows"]}


# --------------------------------------------------------------------------- 知らない dtype と F8_E8M0

def test_e8m0_is_a_known_one_byte_dtype_loaded_as_codes(tmp_path):
    p = str(tmp_path / "m" / "model.safetensors")
    codes = np.array([[0, 127, 255], [1, 2, 3]], np.uint8)
    write_safetensors(p, {"m.weight_scale": codes}, dtypes={"m.weight_scale": "F8_E8M0"})
    ix = io.ShardIndex.from_dir(str(tmp_path / "m"))
    assert io.DTYPE_SIZE["F8_E8M0"] == 1 and ix["m.weight_scale"].dtype == "F8_E8M0"
    a = io.load_tensor(ix["m.weight_scale"])
    assert a.dtype == np.uint8 and a.tolist() == codes.tolist()       # 符号のまま (値に直さない)
    assert "F8_E8M0" not in S.FLOAT_DTYPES and "unknown_dtype" not in ix.describe()


def test_unknown_dtype_is_an_error_by_default_and_kept_on_request(tmp_path):
    p = str(tmp_path / "m" / "model.safetensors")
    write_safetensors(p, {"a.weight": np.arange(6, dtype=np.uint8), "b.weight": np.ones((2, 2), np.float32)},
                      raw_dtypes={"a.weight": ("Q9", [5])})           # 6 バイトで要素数 5 (大きさは確かめようがない)
    with pytest.raises(io.UnknownDtypeError, match="unknown dtype 'Q9'"):
        io.ShardIndex.from_dir(str(tmp_path / "m"))
    assert issubclass(io.UnknownDtypeError, io.SafetensorsFormatError)
    ix = io.ShardIndex.from_dir(str(tmp_path / "m"), unknown_dtype="keep")
    assert ix.unknown_dtype == {"a.weight": "Q9"} and ix["a.weight"].nbytes == 6
    assert len(io.tensor_sha256(ix["a.weight"])) == 64                # バイトの sha256 は取れる
    with pytest.raises(io.UnknownDtypeError, match="cannot be read"):
        io.load_tensor(ix["a.weight"])                                 # 値は読めない
    d = ix.describe()["unknown_dtype"]
    assert d["n_tensors"] == 1 and d["dtypes"] == {"Q9": 1} and d["tensors"] == ["a.weight"]
    assert "was not checked" in d["not_checked"]                       # 大きさの検査をしていないことが残る
    with pytest.raises(ValueError):
        io.ShardIndex.from_dir(str(tmp_path / "m"), unknown_dtype="ignore")


def test_shape_counts_unknown_dtype_tensors_by_sha256_and_does_not_analyze_them(tmp_path):
    same = np.arange(12, dtype=np.uint8)
    b, d = _pair(tmp_path,
                 extra_base={"x.same.weight": same, "x.diff.weight": np.arange(10, dtype=np.uint8),
                             "s.weight_scale": np.full((2, 2), 120, np.uint8)},
                 extra_deriv={"x.same.weight": same, "x.diff.weight": np.arange(10, dtype=np.uint8)[::-1],
                              "s.weight_scale": np.full((2, 2), 121, np.uint8)},
                 dtypes={"s.weight_scale": "F8_E8M0"},
                 raw_b={"x.same.weight": ("Q9", [3, 4]), "x.diff.weight": ("Q9", [10])},
                 raw_d={"x.same.weight": ("Q9", [3, 4]), "x.diff.weight": ("Q9", [10])})
    rep = S.run_shape(b, d)                                            # 全体として落ちない
    c = rep["results"]["diff"]["counts"]
    assert c["common"] == 8 and c["changed"] == 6 and c["unchanged"] == 2
    assert "x.diff.weight" in rep["results"]["diff"]["changed_tensors"]
    assert "x.same.weight" not in rep["results"]["diff"]["changed_tensors"]   # 一致の数え上げにも入っている
    rows = _rows(rep)
    r = rows["x.diff.weight"]
    assert r["status"] == "skipped_dtype_or_shape" and r["unknown_dtype"] == {"base": "Q9", "deriv": "Q9"}
    assert "not known to this version" in r["reason"] and "values were not read" in r["reason"]
    e = rows["s.weight_scale"]                                         # E8M0 は知っている型だが、値の解析はしない
    assert e["status"] == "skipped_dtype_or_shape" and "unknown_dtype" not in e and "reason" not in e
    assert rows[SMALL]["status"] == "analyzed"
    for side in ("base", "deriv"):
        u = rep["inputs"][side]["unknown_dtype"]
        assert u["n_tensors"] == 2 and "was not checked" in u["not_checked"]
    assert any("dtype this version does not know" in n for n in rep["notes"])
    va = rep["results"]["claim_limits"]["values_analyzed"]
    assert va["n_changed_tensors"] == 6 and va["n_changed_tensors_analyzed"] == 4
    assert va["not_analyzed_by_reason"] == {"skipped_dtype_or_shape": 2}


def test_unknown_dtype_change_fails_the_declaration_by_default(tmp_path):
    b, d = _pair(tmp_path, extra_base={"x.diff.weight": np.arange(10, dtype=np.uint8)},
                 extra_deriv={"x.diff.weight": np.arange(10, dtype=np.uint8)[::-1]},
                 raw_b={"x.diff.weight": ("Q9", [10])}, raw_d={"x.diff.weight": ("Q9", [10])})
    rep = S.run_shape(b, d, declaration=DECL)
    rule = next(r for r in rep["results"]["declaration_check"]["rules"] if r["rule"] == "changed.unanalyzed")
    assert rep["results"]["verdict"] == "fail" and rule["ok"] is False
    assert {"tensor": "x.diff.weight", "status": "skipped_dtype_or_shape"} in rule["failures"]


def test_shape_cli_does_not_stop_on_unknown_dtype(tmp_path, capsys):
    b, d = _pair(tmp_path, extra_base={"x.diff.weight": np.arange(10, dtype=np.uint8)},
                 extra_deriv={"x.diff.weight": np.arange(10, dtype=np.uint8)[::-1]},
                 raw_b={"x.diff.weight": ("Q9", [10])}, raw_d={"x.diff.weight": ("Q9", [10])})
    o = str(tmp_path / "s.json")
    assert cli.main(["shape", b, d, "-o", o, "-q"]) == 3               # 宣言なし: not_judged (落ちない)
    out = capsys.readouterr().out
    assert "変更テンソル: 5 件" in out and "解析していない: 1 本 (skipped_dtype_or_shape 1)" in out


# --------------------------------------------------------------------------- メモリの見張り

def _budget_between(monkeypatch, small_shape=(16, 16), big_shape=(32, 64)):
    """small の見積もりは収まり、big の見積もりは収まらない「使えるメモリ」に差し替える。"""
    lo, hi = S.estimate_bytes(small_shape, None)[1], S.estimate_bytes(big_shape, None)[1]
    avail = int((lo + hi) / 2 / S.MEMORY_GUARD_FRACTION)
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: avail)
    return avail


def test_estimate_by_path():
    b = S.MEMORY_BYTES_PER_ELEMENT
    assert S.estimate_bytes((10, 20), None)[:2] == ("matrix", 200 * b["matrix"])
    path, est, detail = S.estimate_bytes((4, 10, 20), 0)
    assert path == "experts" and est == 800 * b["experts_whole"] + 200 * b["matrix"] and detail["slice_elements"] == 200
    assert S.estimate_bytes((100,), None)[:2] == ("elementwise", 100 * b["elementwise"])
    assert S.estimate_bytes((2, 3, 4, 5), None)[0] == "elementwise"
    assert S.estimate_bytes((4, 10, 20), None)[0] == "elementwise"     # エキスパートの軸が無い 3 次元は分解しない
    assert S.MemoryGuard(available=lambda: 10 ** 12).check((1000, 1000), None) is None
    g = S.MemoryGuard(available=lambda: None)
    assert g.check((1000, 1000), None) is None and g.unreadable


def test_memory_guard_does_not_change_the_report_when_everything_fits(tmp_path, monkeypatch):
    b, d = _pair(tmp_path)
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: 1 << 50)
    on = S.run_shape(b, d, declaration=DECL)
    off = S.run_shape(b, d, declaration=DECL, memory_guard=False)
    assert determinism.dumps(on) == determinism.dumps(off)
    assert "skipped_memory" not in on["results"] and "memory_guard" not in on["params"]
    assert "max_tensor_elements" not in on["params"] and "skipped_too_large" not in on["results"]


def test_memory_guard_skips_what_does_not_fit_and_never_passes(tmp_path, monkeypatch):
    b, d = _pair(tmp_path)
    _budget_between(monkeypatch)
    rep = S.run_shape(b, d, declaration=DECL)
    res = rep["results"]
    rows = _rows(rep)
    r = rows[BIG]
    assert r["status"] == "skipped_memory" and r["skipped_memory"]["path"] == "matrix"
    assert r["skipped_memory"]["n_elements"] == 32 * 64
    assert r["skipped_memory"]["estimated_bytes"] == 32 * 64 * S.MEMORY_BYTES_PER_ELEMENT["matrix"]
    assert "memory guard" in r["reason"] and "was not read" in r["reason"]
    assert rows[SMALL]["status"] == "analyzed"                         # 収まるものは解析する
    assert rows[BUNDLE]["status"] == "skipped_memory" and rows[BUNDLE]["skipped_memory"]["path"] == "experts"
    assert res["diff"]["counts"]["changed"] == 4                       # 「変更あり」の数え上げには入ったまま
    sk = res["skipped_memory"]
    assert sk["n_tensors"] == 2 and sk["tensors"][0]["tensor"] == BIG and sk["rule"] == S.MEMORY_GUARD_RULE
    assert rep["params"]["memory_guard"]["bytes_per_element"] == S.MEMORY_BYTES_PER_ELEMENT
    assert any("memory guard skipped" in n for n in rep["notes"])
    # 宣言あり: 解析できなかった変更として fail 側
    rule = next(x for x in res["declaration_check"]["rules"] if x["rule"] == "changed.unanalyzed")
    assert res["verdict"] == "fail" and rule["ok"] is False and rule["source"] == "default"
    assert {"tensor": BIG, "status": "skipped_memory"} in rule["failures"]
    assert any("memory guard" in n and "never a pass" in n for n in res["verdict_notes"])
    assert res["claim_limits"]["values_analyzed"]["not_analyzed_by_reason"] == {"skipped_memory": 2}
    # allow_unanalyzed = true でも pass にならない (中身の規則が被覆されない)
    relaxed = S.run_shape(b, d, declaration={**DECL, "changed": {"allow_any_scope": True, "allow_unanalyzed": True}})
    assert relaxed["results"]["verdict"] not in ("pass", "consistent_with_self_measurement")
    # 見張りを止めると解析する
    off = S.run_shape(b, d, declaration=DECL, memory_guard=False)
    assert _rows(off)[BIG]["status"] == "analyzed" and "skipped_memory" not in off["results"]
    # 当て直しでも同じレポートになる (注記を含む)
    again = S.apply_declaration(S.run_shape(b, d), DECL)
    assert determinism.dumps(again) == determinism.dumps(rep)


def test_memory_guard_with_unreadable_memory_says_so(tmp_path, monkeypatch, capsys):
    b, d = _pair(tmp_path)
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: None)
    rep = S.run_shape(b, d)
    assert determinism.dumps(rep) == determinism.dumps(S.run_shape(b, d, memory_guard=False))   # 本体は同じバイト
    assert rep["_runinfo"]["memory_guard_not_applied"] == S.MEMORY_GUARD_NOT_APPLIED
    o = str(tmp_path / "o.json")
    assert cli.main(["shape", b, d, "-o", o, "-q"]) == 3
    assert "メモリの見張りは働かなかった" in capsys.readouterr().out
    with open(os.path.splitext(o)[0] + ".runinfo.json") as fh:
        assert "memory_guard_not_applied" in json.load(fh)


def test_available_memory_is_read_on_this_machine():
    v = S._available_memory_bytes()
    if sys.platform.startswith("linux"):
        assert isinstance(v, int) and v > 0


def test_max_tensor_elements_skips_and_replaces_the_guard(tmp_path, monkeypatch):
    b, d = _pair(tmp_path)
    monkeypatch.setattr(S, "_available_memory_bytes", lambda: 1)       # 見張りなら全部飛ばす値
    rep = S.run_shape(b, d, declaration=DECL, max_tensor_elements=1000)
    rows = _rows(rep)
    assert rows[SMALL]["status"] == "analyzed" and rows[VEC]["status"] == "not_decomposed_ndim_lt_2"
    assert rows[BIG]["status"] == "skipped_too_large" and rows[BUNDLE]["status"] == "skipped_too_large"
    assert rows[BIG]["skipped_too_large"] == {"n_elements": 2048, "limit": 1000}
    res = rep["results"]
    assert res["skipped_too_large"]["n_tensors"] == 2 and res["skipped_too_large"]["limit"] == 1000
    assert "skipped_memory" not in res and "memory_guard" not in rep["params"]     # 明示の上限だけを使う
    assert rep["params"]["max_tensor_elements"]["limit"] == 1000
    assert res["verdict"] == "fail"
    assert any("max_tensor_elements = 1000" in n and "never a pass" in n for n in res["verdict_notes"])
    # 上限を超えるものが無ければ 0 本と記録する
    none = S.run_shape(b, d, declaration=DECL, max_tensor_elements=10 ** 9)
    assert none["results"]["skipped_too_large"]["n_tensors"] == 0
    assert any("none was skipped" in n for n in none["notes"])
    for bad in (0, -1, True, 1.5):
        with pytest.raises(ValueError):
            S.run_shape(b, d, max_tensor_elements=bad)


def test_shape_cli_lines_and_switches(tmp_path, monkeypatch, capsys):
    b, d = _pair(tmp_path)
    _budget_between(monkeypatch)
    o = str(tmp_path / "o.json")
    assert cli.main(["shape", b, d, "-o", o, "-q"]) == 3
    out = capsys.readouterr().out
    assert "メモリで飛ばしたテンソル: 2 本" in out and BIG in out and "解析していない" in out
    assert "変更テンソル: 4 件 (共通 5 本のうち。変更なし 1、原盤だけ 0、派生だけ 0" in out
    assert out.count("were skipped because their estimated memory") == 0       # 同じ中身の英語の注記は画面では外す
    assert cli.main(["--lang", "en", "shape", b, d, "-o", o, "-q"]) == 3
    out = capsys.readouterr().out
    assert "tensors skipped for memory: 2" in out and "Changed tensors: 4 (of 5 common; unchanged 1" in out
    assert cli.main(["shape", b, d, "-o", o, "-q", "--no-memory-guard"]) == 3
    out = capsys.readouterr().out
    assert "メモリで飛ばした" not in out and "値を解析した変更テンソル: 4 本 (変更テンソルの全部)" in out
    assert cli.main(["shape", b, d, "-o", o, "-q", "--max-tensor-elements", "1000"]) == 3
    assert "飛ばしたテンソル: 2 本" in capsys.readouterr().out
    with open(o) as fh:
        assert json.load(fh)["results"]["skipped_too_large"]["n_tensors"] == 2
    assert cli.main(["shape", b, d, "-o", o, "-q", "--max-tensor-elements", "0"]) == 2
    assert "--max-tensor-elements は 1 以上の整数" in capsys.readouterr().err


def test_progress_lines_say_what_is_counted(tmp_path, capsys):
    b, d = _pair(tmp_path)
    o = str(tmp_path / "o.json")
    assert cli.main(["shape", b, d, "-o", o]) == 3
    err = capsys.readouterr().err
    assert "変更のあるテンソル: 4 / 共通 5 本 (変更なし 1、原盤だけ 0、派生だけ 0)" in err
    assert "テンソルの sha256 の照合 5/5" in err and "変更のあるテンソルの解析 1/4 " in err
    assert cli.main(["--lang", "en", "shape", b, d, "-o", o]) == 3
    err = capsys.readouterr().err
    assert "tensors that differ: 4 of 5 common (unchanged 1; only in base 0; only in derivative 0)" in err
    assert "analyzing tensors that differ 4/4 " in err
    lines = []
    S.run_shape(b, d, progress=lines.append)                           # ライブラリから呼ぶと英語
    assert any(x.startswith("tensors that differ: 4 of 5 common") for x in lines)


# --------------------------------------------------------------------------- 途中経過と未完の部分レポート

SHAPE_CHILD = r"""
import sys, time
sys.path[:0] = [{root!r}, {here!r}]
from kbi import cli
from kbi.checks import shape as S
real = S._analyze_2d
n = [0]
def slow(*a, **k):
    n[0] += 1
    if n[0] > 1:
        time.sleep(30)
    return real(*a, **k)
S._analyze_2d = slow
sys.exit(cli.main())
"""


def _wait_lines(path, n, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                if len(fh.readlines()) >= n:
                    return
        time.sleep(0.05)
    raise AssertionError(f"{path} did not reach {n} lines")


def _child(args, tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.Popen([sys.executable, "-c", SHAPE_CHILD.format(root=ROOT, here=HERE), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=str(tmp_path), text=True)


def _two_matrices(tmp_path):
    """2 次元の変更テンソルが 6 本ある対 (1 本目の解析の後で止められるように)。"""
    b, d, changed, _ = make_pair(tmp_path, shards=1)
    return b, d, changed


def test_counts_are_written_before_any_analysis_and_survive_sigkill(tmp_path):
    """sha256 の照合が終わった時点で、数え上げと変更のあるテンソルの名前を先に書く。OS に止められても残る。"""
    b, d, changed = _two_matrices(tmp_path)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    p = _child(["shape", b, d, "-o", o, "-q"], tmp_path)
    _wait_lines(jl, 3)                                       # 見出し、数え上げ、1 本目の行
    p.send_signal(signal.SIGKILL)
    p.communicate(timeout=60)
    assert p.returncode == -signal.SIGKILL
    assert not os.path.exists(o) and not os.path.exists(pj)  # 何も書く間が無い。途中経過のファイルだけが残る
    with open(jl, encoding="utf-8") as fh:
        lines = [json.loads(x) for x in fh]
    head, rec, first = lines[0], lines[1], lines[2]
    assert head["status"] == "in_progress" and head["check"] == "shape" and "not a report" in head["note"]
    assert rec["record"] == "diff"                           # 解析の行より前
    assert rec["diff"]["counts"]["changed"] == len(changed) == 6 and rec["diff"]["counts"]["common"] == 31
    assert rec["diff"]["counts"]["only_in_base"] == 0 and rec["diff"]["changed_tensors"] == changed
    assert first["n_done"] == 1 and first["row"]["tensor"] == changed[0] and first["row"]["status"] == "analyzed"
    # 途中経過のファイルは assay report のまとめに入らない
    assert cli.main(["report", jl, "-o", str(tmp_path / "m.json")]) == 2


@pytest.mark.parametrize("sig,name", [(signal.SIGTERM, "SIGTERM"), (signal.SIGINT, "SIGINT")])
def test_shape_stopped_writes_an_incomplete_partial_report(tmp_path, sig, name):
    b, d, changed = _two_matrices(tmp_path)
    o = str(tmp_path / "r.json")
    with open(o, "w") as fh:                                 # 前の実行の (完走の) レポート
        fh.write('{"old": true}')
    jl, pj = partial.paths(o)
    p = _child(["shape", b, d, "-o", o, "-q"], tmp_path)
    _wait_lines(jl, 3)
    p.send_signal(sig)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 4
    assert f"未完 ({name} で止まった)" in err and "完走の結果ではない" in err
    assert "変更のあるテンソル 6 / 共通 31 本" in err and "6 本のうち 1 本目に着いたところ (1 行)" in err
    assert f"{o} は前の実行のレポートで、今回の結果ではない" in err
    with open(o) as fh:
        assert json.load(fh) == {"old": True}                # 書き換えていない
    assert not os.path.exists(jl) and os.path.exists(pj)
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["status"] == "incomplete" and doc["verdict"] is None and doc["stopped_by"] == name
    assert doc["check"] == "shape" and doc["note"].startswith("INCOMPLETE")
    assert doc["diff"]["counts"]["changed"] == 6 and doc["diff"]["changed_tensors"] == changed   # 数え上げは残る
    assert doc["n_done"] == 1 and len(doc["rows"]) == 1 and doc["stage"] == "analysis"
    assert doc["n_changed_tensors_to_analyze"] == 6
    assert "results" not in doc and "schema" not in doc      # kbi のレポートの形ではない
    assert cli.main(["report", pj, "-o", str(tmp_path / "m.json")]) == 2


def test_failure_during_analysis_keeps_the_counts(tmp_path, monkeypatch, capsys):
    """解析の途中の例外でも、数え上げを入れた部分レポートを書いて終了コード 4。"""
    b, d, changed = _two_matrices(tmp_path)
    real, n = S._analyze_2d, [0]

    def boom(*a, **k):
        n[0] += 1
        if n[0] > 2:
            raise MemoryError("synthetic")
        return real(*a, **k)
    monkeypatch.setattr(S, "_analyze_2d", boom)
    o = str(tmp_path / "r.json")
    assert cli.main(["shape", b, d, "-o", o, "-q"]) == 4
    err = capsys.readouterr().err
    assert "未完 (error (MemoryError) で止まった)" in err
    jl, pj = partial.paths(o)
    assert not os.path.exists(o) and not os.path.exists(jl)
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["status"] == "incomplete" and doc["verdict"] is None and doc["stopped_by"] == "error (MemoryError)"
    assert doc["diff"]["counts"]["changed"] == 6 and doc["n_done"] == 2


def test_completed_run_leaves_no_progress_files_and_input_errors_leave_nothing(tmp_path, capsys):
    b, d, changed = _two_matrices(tmp_path)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    with open(pj, "w") as fh:                                # 前の実行の部分レポート
        fh.write("{}")
    assert cli.main(["shape", b, d, "-o", o, "-q"]) == 3
    assert os.path.exists(o) and not os.path.exists(jl) and not os.path.exists(pj)
    capsys.readouterr()
    empty = tmp_path / "empty"
    empty.mkdir()
    o2 = str(tmp_path / "r2.json")
    assert cli.main(["shape", b, str(empty), "-o", o2, "-q"]) in (2, 4)     # 数え上げより前の失敗
    assert not any(os.path.exists(x) for x in (o2, *partial.paths(o2)))


def test_progress_log_records_come_before_rows_and_enter_the_partial_report(tmp_path):
    o = str(tmp_path / "x.json")
    log = partial.ProgressLog(o, "shape", "row")
    log.record("diff", {"counts": {"changed": 2}})
    log.set("stage", "analysis")
    log.add({"tensor": "a"})
    with open(log.jsonl, encoding="utf-8") as fh:
        kinds = [("record" in x, "row" in x) for x in map(json.loads, fh)]
    assert kinds == [(False, False), (True, False), (False, True)]
    pj = log.finish_stopped("SIGTERM", {"status": "complete", "verdict": "pass"})
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["diff"] == {"counts": {"changed": 2}} and doc["stage"] == "analysis"
    assert doc["status"] == "incomplete" and doc["verdict"] is None    # 固定のキーは上書きされない


# --------------------------------------------------------------------------- アダプタだけのフォルダを渡されたとき

def _adapter_pair(tmp_path, config_in=("deriv",), common=False):
    b, d = tmp_path / "base", tmp_path / "deriv"
    b.mkdir()
    d.mkdir()
    w = {"model.layers.0.mlp.down_proj.weight": np.ones((4, 4), np.float32)}
    a = {"base_model.model.layers.0.mlp.down_proj.lora_A.weight": np.ones((2, 4), np.float32)}
    write_safetensors(str(b / "model.safetensors"), w)
    write_safetensors(str(d / "adapter_model.safetensors"), {**a, **(w if common else {})})
    for side in config_in:
        (tmp_path / side / "adapter_config.json").write_text("{}")
    return str(b), str(d)


@pytest.mark.parametrize("config_in,ja,en", [
    (("deriv",), "派生がアダプタ", "the derivative is an adapter"), (("base",), "原盤がアダプタ", "the base is an adapter"),
    (("base", "deriv"), "原盤と派生がアダプタ", "the base and the derivative are adapters")])
def test_adapter_folder_is_said_on_screen_report_and_merge(tmp_path, capsys, config_in, ja, en):
    b, d = _adapter_pair(tmp_path, config_in)
    out = str(tmp_path / "s.json")
    assert cli.main(["shape", b, d, "-o", out, "-q"]) == 3
    scr = capsys.readouterr().out
    assert scr.count("重みは比べていない") == 1 and ja in scr and "no weights were compared" not in scr
    assert cli.main(["shape", b, d, "-o", out, "-q", "--lang", "en"]) == 3
    scr = capsys.readouterr().out
    assert scr.count("no weights were compared") == 1 and en in scr
    rep = json.load(open(out))
    r = rep["results"]
    assert r["verdict"] == "not_judged" and r["adapter_only"] == {"adapter_config_in": list(config_in)}
    assert r["claim_limits"]["weights_compared"] is False
    note = [n for n in r["verdict_notes"] if "adapter_config.json" in n]
    assert len(note) == 1 and "merge the adapter" in note[0]
    for lang, head, text in (("ja", "重みの比較: **していない**", ja), ("en", "Weight comparison: **not done**", en)):
        assert cli.main(["report", out, "-o", str(tmp_path / "m.json"), "--lang", lang]) == 3
        m, md = json.load(open(tmp_path / "m.json")), (tmp_path / "m.md").read_text()
        wc = m["results"]["weights_comparison"]
        assert wc["status"] == "not_compared" and wc["compared"] is False and wc["by"] == []
        first = next(x for x in md.splitlines() if x.startswith(f"- {head}"))
        assert text in first and (note[0] in md) == (lang == "en")
        assert m["results"]["checks"][0]["verdict_notes"] == r["verdict_notes"]      # JSON の注記は英語のまま
        assert md.count("重みは比べていない: " + ja) == (2 if lang == "ja" else 0)      # 重みの比較の行と注記の行


def test_adapter_note_only_when_nothing_is_common_and_config_exists(tmp_path):
    for i, kw in enumerate(({"config_in": ()}, {"common": True})):
        t = tmp_path / str(i)
        t.mkdir()
        r = S.run_shape(*_adapter_pair(t, **kw))["results"]
        assert "adapter_only" not in r and not any("adapter" in n for n in r["verdict_notes"])
        assert r["claim_limits"]["weights_compared"] is True


def test_adapter_note_survives_rejudging(tmp_path):
    b, d = _adapter_pair(tmp_path)
    decl = {"kbi_declaration": "0.1", "changed": {"count": 0}}
    direct = S.run_shape(b, d, declaration=decl)
    assert direct["results"]["verdict"] == "fail"                 # 片方だけのテンソルは fail 側の既定 (今までどおり)
    assert determinism.dumps(S.apply_declaration(S.run_shape(b, d), decl)) == determinism.dumps(direct)
