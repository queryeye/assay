"""長い実行の守り: メモリの見張り (quant static)、途中経過と未完の部分レポート (quant static・quant cross)、
--names が当たらないときの案内 (quant static)、自己不一致の注記 (quant cross)。

どれも合成の小さな固定データで確かめる。メモリの見張りは使えるメモリを小さい値に差し替えて飛ばす経路を通し、止め方は
子プロセスに SIGTERM・SIGKILL を送って確かめる (子プロセスの中で 1 本目の後を遅くして、途中で止まるようにする)。
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from _synth import bf16_round

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi import cli  # noqa: E402
from kbi.checks import quantcross as qc  # noqa: E402
from kbi.checks import quantstatic as QS  # noqa: E402
from kbi.core import determinism  # noqa: E402
from kbi.core import partial  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SMALL, BIG = "blk.0.ffn_down.weight", "blk.1.ffn_down.weight"
DECL = {"kbi_declaration": "0.1", "provenance": "independent",
        "provenance_source": "https://example.org/declaration.json", "quantstatic": {"spectral_ratio_max": 1.5}}


def _write_gguf(path, tensors: dict):
    w = gguf.GGUFWriter(str(path), "llama")
    w.add_block_count(2)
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


def _pair(tmp_path, n_extra=0):
    """F32 の GGUF と、その Q8_0 版。SMALL は 8,192 要素、BIG は 32,768 要素。n_extra 本の小さいテンソルを足せる。"""
    rng = np.random.default_rng(5)
    t = {SMALL: bf16_round(rng.standard_normal((64, 128)).astype(np.float32) * 0.02),
         BIG: bf16_round(rng.standard_normal((128, 256)).astype(np.float32) * 0.02),
         "blk.0.attn_norm.weight": bf16_round(1 + 0.1 * rng.standard_normal(128).astype(np.float32))}
    for i in range(n_extra):
        t[f"blk.{i}.extra_{i:02d}.weight"] = bf16_round(rng.standard_normal((32, 64)).astype(np.float32) * 0.02)
    _write_gguf(tmp_path / "full.gguf", {k: (v, "F32") for k, v in t.items()})
    _write_gguf(tmp_path / "q.gguf", {k: (v, "F32" if v.ndim == 1 else "Q8_0") for k, v in t.items()})
    return str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")


def _budget_between_small_and_big(monkeypatch):
    """SMALL の見積もり (8,192 × 110 バイト) は収まり、BIG の見積もり (32,768 × 110) は収まらない「使えるメモリ」。"""
    bpe = QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]
    avail = int((8192 * bpe + 32768 * bpe) / 2 / QS.MEMORY_GUARD_FRACTION)
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: avail)
    return avail


# --------------------------------------------------------------------------- メモリの見張り

def test_memory_guard_does_not_change_the_report_when_everything_fits(tmp_path, monkeypatch):
    f, q = _pair(tmp_path)
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: 1 << 50)
    on = QS.run_quantstatic(f, q, declaration=DECL)
    off = QS.run_quantstatic(f, q, declaration=DECL, memory_guard=False)
    assert determinism.dumps(on) == determinism.dumps(off)
    assert on["results"]["verdict"] == "pass"
    assert "skipped_memory" not in on["results"] and "memory_guard" not in on["params"]


def test_memory_guard_skips_what_does_not_fit_and_never_passes(tmp_path, monkeypatch):
    f, q = _pair(tmp_path)
    avail = _budget_between_small_and_big(monkeypatch)
    rep = QS.run_quantstatic(f, q, declaration=DECL)
    res = rep["results"]
    rows = {r["tensor"]: r for r in res["rows"]}
    assert rows[BIG]["kind"] == "unsupported" and "memory guard" in rows[BIG]["reason"]
    sm = rows[BIG]["skipped_memory"]
    assert sm["n_elements"] == 32768 and sm["estimated_bytes"] == 32768 * 110
    assert sm["available_bytes"] == avail and sm["budget_bytes"] < sm["estimated_bytes"]
    assert "stats" not in rows[BIG]                          # 読んでいない
    assert rows[SMALL]["kind"] == "affine" and "skipped_memory" not in rows[SMALL]
    assert res["skipped_memory"]["n_tensors"] == 1 and res["skipped_memory"]["tensors"][0]["tensor"] == BIG
    assert res["counts"]["unsupported"] >= 1
    assert res["verdict"] == "fail"                          # 既定の allow_unsupported = false
    assert res["verdict_notes"][0].startswith("1 tensor(s) with 32768 elements in all were skipped")
    assert "memory_guard" in rep["params"] and any("memory guard skipped" in n for n in rep["notes"])
    # allow_unsupported = true でも pass にはならない (被覆の外)
    d = json.loads(json.dumps(DECL))
    d["quantstatic"]["allow_unsupported"] = True
    res2 = QS.run_quantstatic(f, q, declaration=d)["results"]
    assert res2["verdict"] != "pass"
    assert QS.MEMORY_SKIPPED_UNIT in json.dumps(res2["declaration_check"])
    # 宣言なしは not_judged のまま (飛ばしたことは注記に残る)
    res3 = QS.run_quantstatic(f, q)["results"]
    assert res3["verdict"] == "not_judged" and "skipped_memory" in res3


def test_explicit_limit_replaces_the_memory_guard(tmp_path, monkeypatch):
    """--max-tensor-elements を渡すと見張りは働かず、従来どおり上限だけで飛ばす (レポートは見張りの無い実行と同じ)。"""
    f, q = _pair(tmp_path)
    _budget_between_small_and_big(monkeypatch)
    a = QS.run_quantstatic(f, q, declaration=DECL, max_tensor_elements=10 ** 9)
    b = QS.run_quantstatic(f, q, declaration=DECL, max_tensor_elements=10 ** 9, memory_guard=False)
    assert determinism.dumps(a) == determinism.dumps(b)
    assert "skipped_memory" not in a["results"] and a["results"]["verdict"] == "pass"
    # 見張りを止めれば、収まらないと見積もるテンソルも読む
    assert QS.run_quantstatic(f, q, declaration=DECL, memory_guard=False)["results"]["verdict"] == "pass"


def test_memory_guard_divides_by_workers_and_counts_sources(tmp_path, monkeypatch):
    f, q = _pair(tmp_path)
    bpe = QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]
    # ワーカー 1 つなら SMALL も BIG も収まり、4 つなら BIG だけ収まらない
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: int(32768 * bpe * 1.1 / QS.MEMORY_GUARD_FRACTION))
    assert "skipped_memory" not in QS.run_quantstatic(f, q, workers=1)["results"]
    r4 = QS.run_quantstatic(f, q, workers=4)["results"]
    assert [t["tensor"] for t in r4["skipped_memory"]["tensors"]] == [BIG]
    g = QS.MemoryGuard(1, available=lambda: 10 ** 12)
    assert g.check(QS._Source(f), BIG, "affine", True, QS.SPECTRAL_MAX_ELEMS) is None
    m = QS.MemoryGuard(1, available=lambda: 1).check(QS._Source(f), BIG, "affine", True, QS.SPECTRAL_MAX_ELEMS,
                                                     n_sources=20)
    assert m["bytes_per_element"] == max(bpe, 20 * QS.MEMORY_BYTES_PER_ELEMENT_PER_SOURCE)
    # スペクトル比を計算しない実行は、行列全体の経路の値を使わない
    m2 = QS.MemoryGuard(1, available=lambda: 1).check(QS._Source(f), BIG, "affine", False, QS.SPECTRAL_MAX_ELEMS)
    assert m2["path"] == "other" and m2["bytes_per_element"] == QS.MEMORY_BYTES_PER_ELEMENT["other"]


def test_memory_guard_with_unreadable_memory_says_so(tmp_path, monkeypatch, capsys):
    f, q = _pair(tmp_path)
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: None)
    rep = QS.run_quantstatic(f, q, declaration=DECL)
    assert "skipped_memory" not in rep["results"]
    assert "memory_guard" not in rep["params"]            # 本体は見張りの無い実行と同じバイト
    assert determinism.dumps(rep) == determinism.dumps(QS.run_quantstatic(f, q, declaration=DECL, memory_guard=False))
    o = str(tmp_path / "o.json")
    cli.main(["quant", "static", f, q, "-o", o, "-q"])
    assert "メモリの見張りは働かなかった" in capsys.readouterr().out
    with open(os.path.splitext(o)[0] + ".runinfo.json") as fh:
        assert "memory_guard_not_applied" in json.load(fh)


def test_available_memory_is_read_on_this_machine():
    v = QS._available_memory_bytes()
    if sys.platform.startswith("linux"):
        assert isinstance(v, int) and v > 0


def test_memory_guard_cli_lines_and_switch(tmp_path, monkeypatch, capsys):
    f, q = _pair(tmp_path)
    _budget_between_small_and_big(monkeypatch)
    o = str(tmp_path / "o.json")
    assert cli.main(["quant", "static", f, q, "-o", o, "-q"]) == 3            # 宣言なし: not_judged
    out = capsys.readouterr().out
    assert "メモリで飛ばしたテンソル: 1 本" in out and BIG in out and "比べていない" in out
    assert out.count("were skipped because their estimated memory") == 0     # 同じ中身の英語の注記は画面では外す
    with open(o) as fh:
        assert json.load(fh)["results"]["skipped_memory"]["n_tensors"] == 1
    assert cli.main(["--lang", "en", "quant", "static", f, q, "-o", o, "-q"]) == 3
    assert "tensors skipped for memory: 1" in capsys.readouterr().out
    assert cli.main(["quant", "static", f, q, "-o", o, "-q", "--no-memory-guard"]) == 3
    assert "メモリで飛ばした" not in capsys.readouterr().out
    with open(o) as fh:
        assert "skipped_memory" not in json.load(fh)["results"]


# --------------------------------------------------------------------------- --names が当たらない

def test_names_selecting_nothing_stops_with_candidates(tmp_path, capsys):
    f, q = _pair(tmp_path)
    with pytest.raises(QS.NamesSelectError) as ei:
        QS.run_quantstatic(f, q, names=["blk.0.ffn_dwn.weight"])
    assert ei.value.suggestions["blk.0.ffn_dwn.weight"]["candidates"][0] == SMALL
    o = str(tmp_path / "o.json")
    assert cli.main(["quant", "static", f, q, "-o", o, "--names", "blk.0.ffn_dwn.weight", "nothing.like.this"]) == 2
    err = capsys.readouterr().err
    assert "--names が 1 本も選ばなかった" in err and SMALL in err and "近い名前は無い" in err
    assert not os.path.exists(o)
    assert not os.path.exists(partial.paths(o)[0]) and not os.path.exists(partial.paths(o)[1])
    assert cli.main(["--lang", "en", "quant", "static", f, q, "-o", o, "--names", "zzz"]) == 2
    assert "--names selected no tensor" in capsys.readouterr().err


def test_name_suggestions_for_split_units_and_quant_names():
    pairs = [(f"m.experts.gate_up_proj[{e}, {a}:{a + 512}]", f"q{e}{a}", None) for e in range(4) for a in (0, 512)]
    pairs.append(("model.embed_tokens.weight", "token_embd.weight", None))
    s = QS.name_suggestions(["m.experts.gate_up_proj", "token_embd.weight"], pairs)
    u = s["m.experts.gate_up_proj"]
    assert u["how"] == "split_units" and u["candidates"][0] == "m.experts.gate_up_proj[0, 0:512]" and u["n_more"] == 5
    assert s["token_embd.weight"] == {"candidates": ["model.embed_tokens.weight"], "n_more": 0,
                                      "how": "quant_side_name"}


def test_names_partly_missing_are_reported(tmp_path, capsys):
    f, q = _pair(tmp_path)
    rep = QS.run_quantstatic(f, q, names=[SMALL, "blk.1.ffn_dwn.weight"])
    mp = rep["results"]["mapping"]
    assert mp["selected_but_not_matched"]["count"] == 1
    assert mp["selected_but_not_matched_suggestions"]["blk.1.ffn_dwn.weight"]["candidates"][0] == BIG
    assert "selected_but_not_matched_suggestions" not in QS.run_quantstatic(f, q, names=[SMALL])["results"]["mapping"]
    o = str(tmp_path / "o.json")
    assert cli.main(["quant", "static", f, q, "-o", o, "-q", "--names", SMALL, "blk.1.ffn_dwn.weight"]) == 3
    out = capsys.readouterr().out
    assert "--names のうち 1 個は、対応したテンソルに無く測っていない" in out and BIG in out


# --------------------------------------------------------------------------- 途中経過と未完の部分レポート

STATIC_CHILD = r"""
import sys, time
sys.path[:0] = [{root!r}, {here!r}]
from kbi import cli
from kbi.checks import quantstatic as QS
real = QS.check_tensor
n = [0]
def slow(*a, **k):
    n[0] += 1
    if n[0] > 1:
        time.sleep(30)
    return real(*a, **k)
QS.check_tensor = slow
sys.exit(cli.main(sys.argv[1:]))
"""


def _wait_rows(path, n, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                if len(fh.readlines()) >= n + 1:
                    return
        time.sleep(0.05)
    raise AssertionError(f"{path} did not reach {n} rows")


def _child(code, args, tmp_path):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.Popen([sys.executable, "-c", code, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env, cwd=str(tmp_path), text=True)


def test_quant_static_sigterm_writes_an_incomplete_partial_report(tmp_path):
    f, q = _pair(tmp_path, n_extra=3)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    p = _child(STATIC_CHILD.format(root=ROOT, here=HERE), ["quant", "static", f, q, "-o", o], tmp_path)
    _wait_rows(jl, 1)
    with open(jl, encoding="utf-8") as fh:
        head = json.loads(fh.readline())
        first = json.loads(fh.readline())
    assert head["status"] == "in_progress" and head["check"] == "quantstatic" and "not a report" in head["note"]
    assert first["n_done"] == 1 and first["n_total"] == 6 and "tensor" in first["row"]
    p.send_signal(signal.SIGTERM)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 4
    assert "未完 (SIGTERM で止まった)" in err and "完走の結果ではない" in err
    assert not os.path.exists(o)                            # 完走のレポートは書かない
    assert not os.path.exists(jl) and os.path.exists(pj)
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["status"] == "incomplete" and doc["verdict"] is None and doc["stopped_by"] == "SIGTERM"
    assert doc["n_done"] == 1 and doc["n_total"] == 6 and len(doc["rows"]) == 1
    assert doc["note"].startswith("INCOMPLETE")
    assert "results" not in doc and "schema" not in doc     # kbi のレポートの形ではない
    # 部分レポートは assay report のまとめに入らない (レポートとして読まない)
    assert cli.main(["report", pj, "-o", str(tmp_path / "m.md")]) == 2


def test_quant_static_sigterm_with_workers_ends_without_waiting(tmp_path):
    """--workers 2: 止めたら、走っているワーカー (ここでは 30 秒眠る) を待たずに部分レポートを書いて終える。"""
    f, q = _pair(tmp_path, n_extra=3)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    p = _child(STATIC_CHILD.format(root=ROOT, here=HERE), ["quant", "static", f, q, "-o", o, "--workers", "2"],
               tmp_path)
    _wait_rows(jl, 1)
    t0 = time.time()
    p.send_signal(signal.SIGTERM)
    p.communicate(timeout=60)
    assert time.time() - t0 < 20
    assert p.returncode == 4 and not os.path.exists(o)
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["status"] == "incomplete" and doc["n_done"] >= 1 and len(doc["rows"]) == doc["n_done"]


def test_quant_static_sigint_writes_a_partial_report_and_names_an_old_report(tmp_path):
    """Ctrl-C (SIGINT) でも部分レポートを書く。-o に前の実行のレポートが残っていれば、今回の結果ではないと出す。"""
    f, q = _pair(tmp_path, n_extra=3)
    o = str(tmp_path / "r.json")
    with open(o, "w") as fh:                                # 前の実行の (完走の) レポート
        fh.write('{"old": true}')
    jl, pj = partial.paths(o)
    p = _child(STATIC_CHILD.format(root=ROOT, here=HERE), ["quant", "static", f, q, "-o", o], tmp_path)
    _wait_rows(jl, 1)
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 4
    assert "未完 (SIGINT で止まった)" in err and "テンソル 6 本中 1 本を測った" in err
    assert f"{o} は前の実行のレポートで、今回の結果ではない" in err
    with open(o) as fh:
        assert json.load(fh) == {"old": True}               # 書き換えていない
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["stopped_by"] == "SIGINT" and doc["status"] == "incomplete" and doc["n_done"] == 1


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_two_signals_in_a_row_still_write_the_partial_report(tmp_path, sig):
    """続けて何度も止められても (SIGTERM の連続、Ctrl-C の連打)、部分レポートを書き終える。"""
    f, q = _pair(tmp_path, n_extra=3)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    p = _child(STATIC_CHILD.format(root=ROOT, here=HERE), ["quant", "static", f, q, "-o", o], tmp_path)
    _wait_rows(jl, 1)
    p.send_signal(sig)
    for _ in range(20):                                     # 1 回目の後の窓を狙って続けて送る
        time.sleep(0.005)
        if p.poll() is not None:
            break
        p.send_signal(sig)
    out, err = p.communicate(timeout=60)
    # 部分レポートを書き終えた後は元の扱いに戻すので、その後に届いたシグナルではそのまま終わることがある (-sig)
    assert p.returncode in (4, -sig), err
    assert "未完" in err
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["status"] == "incomplete" and doc["stopped_by"] == signal.Signals(sig).name
    assert not os.path.exists(o) and not os.path.exists(jl)


def test_cleanup_failure_after_a_complete_report_is_only_a_warning(tmp_path, monkeypatch, capsys):
    """完走のレポートを書いた後に途中経過のファイルを消せなくても、警告 1 行だけで完走として終える。"""
    f, q = _pair(tmp_path)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    real = os.unlink

    def unlink(p, *a, **k):
        if str(p) == jl:
            raise PermissionError("denied")
        return real(p, *a, **k)
    monkeypatch.setattr(os, "unlink", unlink)
    assert cli.main(["quant", "static", f, q, "-o", o, "-q"]) == 3
    err = capsys.readouterr().err
    assert "警告: 途中経過のファイル" in err and "消せなかった" in err and "未完" not in err
    assert os.path.exists(o) and not os.path.exists(pj)


def test_partial_paths_keep_the_given_output_path():
    assert partial.paths("r") != partial.paths("r.json")
    assert partial.paths("x/rep.out") == ("x/rep.out.partial.jsonl", "x/rep.out.partial.json")


def test_signals_during_the_report_write_are_held(tmp_path, capsys):
    """完走のレポートを書いている間の SIGTERM は保留し、書き終えて後始末してから 1 行で知らせる (レポートは完走の結果)。"""
    f, q = _pair(tmp_path)
    o = str(tmp_path / "r.json")
    real = cli._write

    def write_with_signal(*a, **k):
        os.kill(os.getpid(), signal.SIGTERM)
        return real(*a, **k)
    from kbi import cli_checks
    old = cli_checks._write
    cli_checks._write = write_with_signal
    try:
        assert cli.main(["quant", "static", f, q, "-o", o, "-q"]) == 3
    finally:
        cli_checks._write = old
    err = capsys.readouterr().err
    assert "レポートの書き出しの間に SIGTERM を受けたが、書き終えてから終えた" in err
    assert os.path.exists(o) and not any(os.path.exists(x) for x in partial.paths(o))
    assert signal.getsignal(signal.SIGTERM) is not None


def test_quant_static_sigkill_leaves_the_progress_file(tmp_path):
    f, q = _pair(tmp_path, n_extra=3)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    p = _child(STATIC_CHILD.format(root=ROOT, here=HERE), ["quant", "static", f, q, "-o", o], tmp_path)
    _wait_rows(jl, 1)
    p.kill()
    p.communicate(timeout=60)
    assert not os.path.exists(o) and not os.path.exists(pj)
    with open(jl, encoding="utf-8") as fh:
        lines = [json.loads(x) for x in fh]
    assert lines[0]["status"] == "in_progress" and len(lines) >= 2 and lines[1]["n_done"] == 1


def test_quant_static_complete_run_removes_progress_files(tmp_path):
    f, q = _pair(tmp_path)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    with open(pj, "w") as fh:                               # 前の実行の部分レポート
        fh.write("{}")
    assert cli.main(["quant", "static", f, q, "-o", o, "-q"]) == 3
    assert os.path.exists(o) and not os.path.exists(jl) and not os.path.exists(pj)


CROSS_CHILD = r"""
import sys, time
sys.path[:0] = [{root!r}, {here!r}]
from kbi import cli, cli_checks
from kbi.checks import quantcross as qc
import kbi.runners.gguf_runner as gr
from test_quantcross import FakeBackend, PROMPTS
cli_checks._need = lambda *a, **k: None
gr.LlamaCppBackend = lambda path, n_threads=None: FakeBackend(noise=0.0 if path.endswith("full.gguf") else 0.3,
                                                              noise_seed=4, tag=path)
real_run, real_cmp = qc.run_quantcross, qc.compare_prompt
n = [0]
def slow(*a, **k):
    n[0] += 1
    if n[0] > 2:
        time.sleep(30)
    return real_cmp(*a, **k)
qc.compare_prompt = slow
qc.run_quantcross = lambda full, quant, **k: real_run(full, quant, prompts=PROMPTS, **k)
sys.exit(cli.main(sys.argv[1:]))
"""


def test_quant_cross_sigterm_writes_an_incomplete_partial_report(tmp_path):
    for n_ in ("full.gguf", "q.gguf"):
        (tmp_path / n_).write_bytes(b"")
    o = str(tmp_path / "x.json")
    jl, pj = partial.paths(o)
    p = _child(CROSS_CHILD.format(root=ROOT, here=HERE),
               ["--lang", "en", "quant", "cross", str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), "-o", o],
               tmp_path)
    _wait_rows(jl, 2)
    p.send_signal(signal.SIGTERM)
    out, err = p.communicate(timeout=60)
    assert p.returncode == 4
    assert "INCOMPLETE (stopped by SIGTERM)" in err and "not a complete result" in err
    assert not os.path.exists(o) and not os.path.exists(jl)
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    assert doc["status"] == "incomplete" and doc["verdict"] is None and doc["check"] == "quantcross"
    assert doc["n_done"] == 2 and doc["n_total"] == 10 and [r["id"] for r in doc["rows"]] == ["n0", "n1"]
    assert doc["summary_of_rows_done"]["overall"]["n_prompts"] == 2


def test_quant_cross_cli_shows_the_self_mismatch_warning_once(tmp_path, monkeypatch, capsys):
    from kbi import cli_checks
    from kbi.runners import gguf_runner
    from test_quantcross import PROMPTS, FakeBackend
    for n_ in ("full.gguf", "q.gguf"):
        (tmp_path / n_).write_bytes(b"")
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    monkeypatch.setattr(gguf_runner, "LlamaCppBackend",
                        lambda path, n_threads=None: FakeBackend(noise=0.0 if path.endswith("full.gguf") else 0.05))
    real_run, real_pm = qc.run_quantcross, qc.position_metrics
    monkeypatch.setattr(qc, "run_quantcross", lambda full, quant, **k: real_run(full, quant, prompts=PROMPTS, **k))

    def shifted(lf, lq):
        m = real_pm(lf, lq)
        m["top1_full"] = np.array(m["top1_full"]).copy()
        m["top1_full"][0] = (int(m["top1_full"][0]) + 1) % 48
        return m
    monkeypatch.setattr(qc, "position_metrics", shifted)
    o = str(tmp_path / "x.json")
    full, q = str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf")
    assert cli.main(["quant", "cross", full, q, "-o", o, "-q"]) == 3
    out = capsys.readouterr().out
    assert out.count("警告 自己不一致") == 1 and out.count("self-mismatch of the full-precision side") == 0
    with open(o) as fh:
        assert json.load(fh)["results"]["verdict_notes"][0].startswith("self-mismatch of the full-precision side")
    assert cli.main(["--lang", "en", "quant", "cross", full, q, "-o", o, "-q"]) == 3
    out = capsys.readouterr().out
    assert out.count("warning, self-mismatch") == 1 and out.count("self-mismatch of the full-precision side") == 0
    monkeypatch.setattr(qc, "position_metrics", real_pm)       # 自己不一致が 0 なら出ない
    assert cli.main(["quant", "cross", full, q, "-o", o, "-q"]) == 3
    assert "自己不一致" not in capsys.readouterr().out


def test_progress_log_ignores_rows_after_stop(tmp_path):
    o = str(tmp_path / "r.json")
    log = partial.ProgressLog(o, "quantstatic", "tensor")
    log.add({"tensor": "a"}, 3)
    path = log.finish_stopped("SIGINT")
    log.add({"tensor": "b"}, 3)                              # 止めた後に終わったワーカーの分
    with open(path) as fh:
        doc = json.load(fh)
    assert doc["n_done"] == 1 and doc["n_total"] == 3 and doc["stopped_by"] == "SIGINT"
    assert partial.stopped_by(partial.RunStopped("SIGTERM")) == "SIGTERM"
    assert partial.stopped_by(KeyboardInterrupt()) == "SIGINT"
    assert partial.stopped_by(ValueError("x")) == "error (ValueError)"


# --------------------------------------------------------------------------- 自己不一致の注記 (quant cross)

def _rows_with_self_mismatch(n_pos=(10, 10, 5), mism=(2, 0, 1)):
    return [{"teacher_forcing_self_mismatch": m, "n_positions": n} for n, m in zip(n_pos, mism)]


def test_self_mismatch_note_counts_and_fraction():
    rows = _rows_with_self_mismatch()
    summ = {"overall": {"teacher_forcing_self_mismatch": 3, "n_positions": 25, "n_prompts": 3}}
    sm = qc.self_mismatch(summ, rows)
    assert sm == {"n": 3, "n_positions": 25, "frac": 0.12, "n_prompts": 2, "n_prompts_total": 3}
    note = qc.self_mismatch_note(sm)
    assert "at 3 of 25 positions (12.00%) in 2 of 3 prompts" in note and "cannot be told from this count" in note
    assert qc.self_mismatch({"overall": {"teacher_forcing_self_mismatch": 0, "n_positions": 25}}, rows) is None


def test_self_mismatch_note_in_the_report_and_on_screen(monkeypatch, capsys, tmp_path):
    from test_quantcross import PROMPTS, FakeBackend
    full, quant = FakeBackend(), FakeBackend(noise=0.05)
    clean = qc.run_quantcross(full, quant, prompts=PROMPTS, max_new_tokens=12)
    assert clean["results"]["summary"]["overall"]["teacher_forcing_self_mismatch"] == 0
    assert not any("self-mismatch" in n for n in clean["results"]["verdict_notes"])
    real = qc.position_metrics

    def shifted(lf, lq):                                    # 基準の側の 1 位を 1 位置だけ入れ替える (自己不一致を作る)
        m = real(lf, lq)
        m["top1_full"] = np.array(m["top1_full"]).copy()
        m["top1_full"][0] = (int(m["top1_full"][0]) + 1) % 48
        return m
    monkeypatch.setattr(qc, "position_metrics", shifted)
    rep = qc.run_quantcross(full, quant, prompts=PROMPTS, max_new_tokens=12)
    ov = rep["results"]["summary"]["overall"]
    assert ov["teacher_forcing_self_mismatch"] == len(PROMPTS)
    note = rep["results"]["verdict_notes"][0]
    assert note.startswith(f"self-mismatch of the full-precision side: at {len(PROMPTS)} of {ov['n_positions']}")
    # 規則の再適用 (rejudge) でも同じ注記
    assert qc.rejudge(rep)["results"]["verdict_notes"][0] == note
    # 画面の行 (日英)
    from kbi import cli_checks
    sm = qc.self_mismatch(rep["results"]["summary"], rep["results"]["rows"])
    ja, en = cli_checks._self_mismatch_line(sm, "ja"), cli_checks._self_mismatch_line(sm, "en")
    assert ja.startswith("警告 自己不一致") and f"{ov['n_positions']:,} 位置中 {len(PROMPTS)}" in ja
    assert "この割合ほどの揺れ" in ja and "この値からは分からない" in ja
    assert en.startswith("warning, self-mismatch") and "cannot be told from this count" in en


# --------------------------------------------------------------------------- 分割 GGUF の 1 行の注意

def test_split_gguf_shard_note(capsys):
    from kbi import cli_checks
    cli_checks._split_shard_note("model-Q4-00001-of-00003.gguf", "full.gguf", None, "ja")
    err = capsys.readouterr().err
    assert "分割 GGUF の 1/3 番目" in err and "渡したファイルだけを読む" in err
    cli_checks._split_shard_note("q.gguf", "full-00002-of-00002.gguf", None, "en")
    assert "file 2 of 2 of a split GGUF" in capsys.readouterr().err
    cli_checks._split_shard_note("q.gguf", "full.gguf", ["x-00001-of-00001.gguf"], "ja")
    assert capsys.readouterr().err == ""


def test_cgroup_headroom_leaves_out_file_pages(tmp_path, monkeypatch):
    """cgroup の残りは、写したファイルのページ (回収できる) を使っている分に数えない。"""
    cg = tmp_path / "cg" / "job"
    cg.mkdir(parents=True)
    (cg / "memory.max").write_text("1000\n")
    (cg / "memory.current").write_text("900\n")
    (cg / "memory.stat").write_text("anon 300\nfile 650\nactive_file 200\ninactive_file 400\nshmem 50\n")
    real_open = open

    def fake_open(path, *a, **k):
        if path == "/proc/self/cgroup":
            return real_open(tmp_path / "self_cgroup", *a, **k)
        if str(path).startswith("/sys/fs/cgroup/"):
            return real_open(str(path).replace("/sys/fs/cgroup", str(tmp_path / "cg")), *a, **k)
        return real_open(path, *a, **k)
    (tmp_path / "self_cgroup").write_text("0::/job\n")
    monkeypatch.setattr("builtins.open", fake_open)
    assert QS._cgroup_headroom() == 700
    (cg / "memory.max").write_text("max\n")
    assert QS._cgroup_headroom() is None



# --------------------------------------------------------------------------- LLAMA_CPP_LIB_PATH の下準備

def test_lib_path_preparation_is_off_without_the_variable(monkeypatch):
    from kbi.runners import gguf_runner as GR
    monkeypatch.delenv("LLAMA_CPP_LIB_PATH", raising=False)
    monkeypatch.setattr(GR, "_LIB_PATH_PREP", None)
    assert GR.prepare_lib_path_backends() is None and GR._LIB_PATH_PREP is None


def test_lib_path_preparation_without_libggml_goes_on(tmp_path, monkeypatch):
    from kbi.runners import gguf_runner as GR
    monkeypatch.setenv("LLAMA_CPP_LIB_PATH", str(tmp_path))
    monkeypatch.setattr(GR, "_LIB_PATH_PREP", None)
    info = GR.prepare_lib_path_backends()
    assert info == {"lib_path": str(tmp_path), "called": False, "detail": "no libggml in LLAMA_CPP_LIB_PATH"}


@pytest.mark.skipif(not sys.platform.startswith("linux") or shutil.which("cc") is None,
                    reason="needs a C compiler on Linux")
def test_lib_path_preparation_calls_load_all_once(tmp_path, monkeypatch):
    """合成の libggml.so (関数が受け取ったフォルダをファイルに書く) で、1 度だけ、フォルダを渡して呼ぶことを確かめる。"""
    from kbi.runners import gguf_runner as GR
    mark = tmp_path / "called.txt"
    src = tmp_path / "g.c"
    src.write_text('#include <stdio.h>\nvoid ggml_backend_load_all_from_path(const char *d) {'
                   f' FILE *f = fopen("{mark}", "a"); fprintf(f, "%s\\n", d); fclose(f); }}\n')
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(tmp_path / "libggml.so"), str(src)], check=True)
    monkeypatch.setenv("LLAMA_CPP_LIB_PATH", str(tmp_path))
    monkeypatch.setattr(GR, "_LIB_PATH_PREP", None)
    info = GR.prepare_lib_path_backends()
    GR.prepare_lib_path_backends()
    assert info["called"] is True and info["detail"] is None
    assert mark.read_text().splitlines() == [str(tmp_path)]
    # 関数の無いライブラリでは呼ばずに続ける
    other = tmp_path / "other"
    other.mkdir()
    (tmp_path / "h.c").write_text("int unrelated(void) { return 0; }\n")
    subprocess.run(["cc", "-shared", "-fPIC", "-o", str(other / "libggml.so"), str(tmp_path / "h.c")], check=True)
    monkeypatch.setenv("LLAMA_CPP_LIB_PATH", str(other))
    monkeypatch.setattr(GR, "_LIB_PATH_PREP", None)
    assert GR.prepare_lib_path_backends()["detail"] == "libggml has no ggml_backend_load_all_from_path"
