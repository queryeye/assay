"""長い実行の守り: メモリの見張り (quant static。全ワーカーで 1 つの枠を分け合う予約を含む)、途中経過と未完の部分
レポート (quant static・quant cross)、--names が当たらないときの案内 (quant static)、自己不一致の注記 (quant cross)。

どれも合成の小さな固定データで確かめる。メモリの見張りは使えるメモリを小さい値に差し替えて飛ばす経路を通し、止め方は
子プロセスに SIGTERM・SIGKILL を送って確かめる (子プロセスの中で 1 本目の後を遅くして、途中で止まるようにする)。
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from _synth import bf16_round

gguf = pytest.importorskip("gguf", reason="the gguf package is not installed")

from kbi import cli  # noqa: E402
from kbi.checks import quantcross as qc  # noqa: E402
from kbi.checks import quantstatic as QS  # noqa: E402
from kbi.core import determinism  # noqa: E402
from kbi.core import memguard  # noqa: E402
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


def test_memory_guard_does_not_depend_on_workers_and_counts_sources(tmp_path, monkeypatch):
    f, q = _pair(tmp_path, n_extra=6)
    bpe = QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]
    # BIG は 1 本だけなら収まる (枠は BIG の見積もりの 1.1 倍)。枠をワーカーの数で割らないので、ワーカーが増えても飛ばない
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: int(32768 * bpe * 1.1 / QS.MEMORY_GUARD_FRACTION))
    off = determinism.dumps(QS.run_quantstatic(f, q, memory_guard=False))
    for w in (1, 2, 4, 8):
        rep = _within(60, lambda w=w: QS.run_quantstatic(f, q, workers=w))
        assert "skipped_memory" not in rep["results"] and "memory_guard" not in rep["params"]
        assert determinism.dumps(rep) == off              # 何も飛ばさなければ、見張りの無い実行と同じバイト
    g = QS.MemoryGuard(1, available=lambda: 10 ** 12)
    assert g.check(QS._Source(f), BIG, "affine", True, QS.SPECTRAL_MAX_ELEMS) is None
    m = QS.MemoryGuard(1, available=lambda: 1).check(QS._Source(f), BIG, "affine", True, QS.SPECTRAL_MAX_ELEMS,
                                                     n_sources=20)
    assert m["bytes_per_element"] == max(bpe, 20 * QS.MEMORY_BYTES_PER_ELEMENT_PER_SOURCE)
    # スペクトル比を計算しない実行は、行列全体の経路の値を使わない
    m2 = QS.MemoryGuard(1, available=lambda: 1).check(QS._Source(f), BIG, "affine", False, QS.SPECTRAL_MAX_ELEMS)
    assert m2["path"] == "other" and m2["bytes_per_element"] == QS.MEMORY_BYTES_PER_ELEMENT["other"]


def _within(seconds, fn):
    """fn を別スレッドで走らせ、seconds 秒で終わらなければ失敗にする (待ちが解けずに止まったままになるのを見つける)。"""
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:      # noqa: BLE001 (呼び出し側へそのまま渡す)
            box["error"] = e
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"did not finish within {seconds} s (a tensor is still waiting for memory?)"
    if "error" in box:
        raise box["error"]
    return box["value"]


def test_memory_guard_skips_only_what_does_not_fit_alone_whatever_the_workers(tmp_path, monkeypatch):
    """1 本だけでも収まらないテンソルは、ワーカーの数によらず飛ぶ。記録も同じ (レポートが同じバイト)。"""
    f, q = _pair(tmp_path, n_extra=6)
    avail = _budget_between_small_and_big(monkeypatch)
    reps = {w: _within(60, lambda w=w: QS.run_quantstatic(f, q, declaration=DECL, workers=w)) for w in (1, 3, 8)}
    for w, rep in reps.items():
        res = rep["results"]
        assert [t["tensor"] for t in res["skipped_memory"]["tensors"]] == [BIG]
        rows = {r["tensor"]: r for r in res["rows"]}
        sm = rows[BIG]["skipped_memory"]
        assert sm["available_bytes"] == avail and sm["budget_bytes"] == int(avail * QS.MEMORY_GUARD_FRACTION)
        assert sm["estimated_bytes"] > sm["budget_bytes"] and "workers" not in sm
        assert "no other tensor in progress" in rows[BIG]["reason"] and "worker" not in rows[BIG]["reason"]
        assert sum(1 for r in res["rows"] if "skipped_memory" in r) == 1     # ほかは全部測った
        assert "workers" not in rep["params"]["memory_guard"]
        assert rep["params"]["memory_guard"]["rule"] == QS.MEMORY_GUARD_RULE
    assert determinism.dumps(reps[1]) == determinism.dumps(reps[3]) == determinism.dumps(reps[8])
    assert "divided by the number of workers" not in QS.MEMORY_GUARD_RULE


def test_memory_guard_with_one_worker_decides_as_before(tmp_path):
    """ワーカーが 1 つのときの判断は、これまでの決め方 (見積もり > その時点の使えるメモリ × 0.8 なら飛ばす) と同じ。"""
    f, _ = _pair(tmp_path)
    src = QS._Source(f)
    est = 32768 * QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]
    seen = []
    for avail in (1, est, int(est / QS.MEMORY_GUARD_FRACTION) - 2, int(est / QS.MEMORY_GUARD_FRACTION) + 2,
                  2 * est, 10 ** 12):
        g = QS.MemoryGuard(1, available=lambda a=avail: a)
        held, m = g.enter(src, BIG, "affine", True, QS.SPECTRAL_MAX_ELEMS)
        old_skips = est > int(avail * QS.MEMORY_GUARD_FRACTION) // 1
        assert (m is not None) == old_skips
        seen.append(old_skips)
        if m is None:
            assert held == est
            g.release(held)
        else:
            assert held == 0 and m["budget_bytes"] == int(avail * QS.MEMORY_GUARD_FRACTION)
            assert m["available_bytes"] == avail and m["estimated_bytes"] == est
        assert g._shared._reserved == 0 and g._shared._running == 0
    assert True in seen and False in seen
    # テンソルごとに測り直す (前のテンソルのときの値を使い回さない)
    vals = iter([10 ** 12, 1, 10 ** 12])
    g = QS.MemoryGuard(1, available=lambda: next(vals))
    out = []
    for _ in range(3):
        held, m = g.enter(src, BIG, "affine", True, QS.SPECTRAL_MAX_ELEMS)
        out.append(m is None)
        if m is None:
            g.release(held)
    assert out == [True, False, True]


def test_memory_guard_reservations_stay_within_the_budget_and_everything_finishes(tmp_path, monkeypatch):
    """同時に走るテンソルの見積もりの合計は枠を超えない。待ちが起きても全部のテンソルを測り終える。"""
    f, q = _pair(tmp_path, n_extra=10)
    bpe = QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]
    avail = int(32768 * bpe * 1.3 / QS.MEMORY_GUARD_FRACTION)     # BIG と小さいテンソル数本までが並んで収まる
    budget = int(avail * QS.MEMORY_GUARD_FRACTION)
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: avail)
    lock = threading.Lock()
    state = {"now": 0, "peak": 0, "n": 0, "together": 0, "running": 0}
    real = QS._measure_tensor

    def slow(full, fn, *a, **k):
        est = int(np.prod(full.shape(fn))) * bpe
        with lock:
            state["now"] += est
            state["running"] += 1
            state["n"] += 1
            state["peak"] = max(state["peak"], state["now"])
            state["together"] = max(state["together"], state["running"])
        try:
            time.sleep(0.03)
            return real(full, fn, *a, **k)
        finally:
            with lock:
                state["now"] -= est
                state["running"] -= 1
    monkeypatch.setattr(QS, "_measure_tensor", slow)
    rep = _within(120, lambda: QS.run_quantstatic(f, q, workers=6))
    assert "skipped_memory" not in rep["results"]
    assert state["n"] == len(rep["results"]["rows"]) == 13      # 全部測った
    assert 0 < state["peak"] <= budget
    assert state["together"] >= 2                               # 並んで走ってはいる (1 本ずつに落ちていない)
    assert state["now"] == 0


def test_memory_guard_returns_the_reservation_when_the_measurement_fails(tmp_path, monkeypatch):
    f, q = _pair(tmp_path)
    full, quant = QS._Source(f), QS._Source(q)
    fn, qn, tr = next(p for p in QS.pair_names(full, quant)[0] if p[0] == BIG)
    g = QS.MemoryGuard(4, available=lambda: 1 << 50)
    real = QS._measure_tensor

    def boom(*a, **k):
        assert g._shared._reserved == 32768 * QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]    # 測定中は予約がある
        raise RuntimeError("measurement failed")
    monkeypatch.setattr(QS, "_measure_tensor", boom)
    with pytest.raises(RuntimeError, match="measurement failed"):
        QS.check_tensor(full, fn, quant, qn, tr, memory_guard=g)
    assert g._shared._reserved == 0 and g._shared._running == 0
    monkeypatch.setattr(QS, "_measure_tensor", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt()))
    with pytest.raises(KeyboardInterrupt):                      # 途中で止められたときも返る
        QS.check_tensor(full, fn, quant, qn, tr, memory_guard=g)
    assert g._shared._reserved == 0 and g._shared._running == 0
    monkeypatch.setattr(QS, "_measure_tensor", real)
    assert _within(60, lambda: QS.check_tensor(full, fn, quant, qn, tr, memory_guard=g))["kind"] == "affine"
    # 実行の中で 1 本が失敗しても、待っているワーカーが残って止まったままにならない
    monkeypatch.setattr(QS, "_available_memory_bytes",
                        lambda: int(32768 * 110 * 1.05 / QS.MEMORY_GUARD_FRACTION))

    def fail_big(full_, fn_, *a, **k):
        if fn_ == BIG:
            time.sleep(0.05)
            raise RuntimeError("measurement failed")
        return real(full_, fn_, *a, **k)
    monkeypatch.setattr(QS, "_measure_tensor", fail_big)
    with pytest.raises(RuntimeError, match="measurement failed"):
        _within(60, lambda: QS.run_quantstatic(f, q, workers=3))


def test_memory_guard_with_several_sources_reserves_once_and_returns_it(tmp_path, monkeypatch):
    """フル精度の元が複数の経路 (check_tensor_multi) も同じ予約に乗る: 外側で 1 回だけ予約し、終われば返す。"""
    f, q = _pair(tmp_path, n_extra=4)
    f2 = str(tmp_path / "full2.gguf")
    shutil.copy(f, f2)
    bpe = QS.MEMORY_BYTES_PER_ELEMENT["whole_spectral"]
    avail = int(32768 * bpe * 1.1 / QS.MEMORY_GUARD_FRACTION)
    monkeypatch.setattr(QS, "_available_memory_bytes", lambda: avail)
    off = determinism.dumps(QS.run_quantstatic([f, f2], q, memory_guard=False))
    for w in (1, 4):
        rep = _within(120, lambda w=w: QS.run_quantstatic([f, f2], q, workers=w))
        assert "skipped_memory" not in rep["results"] and determinism.dumps(rep) == off
    fulls, quant = [QS._Source(f), QS._Source(f2)], QS._Source(q)
    cands = QS.pair_names_multi(fulls, quant)[5]
    (fn, qn), cs = next((k, v) for k, v in cands.items() if k[0] == BIG)
    g = QS.MemoryGuard(4, available=lambda: avail)
    seen = []
    real = QS._measure_tensor_multi

    def spy(*a, **k):
        seen.append((g._shared._reserved, g._shared._running))
        return real(*a, **k)
    monkeypatch.setattr(QS, "_measure_tensor_multi", spy)
    row = _within(60, lambda: QS.check_tensor_multi(fulls, fn, quant, qn, cs, memory_guard=g))
    assert seen == [(32768 * bpe, 1)] and "full_source" in row
    assert g._shared._reserved == 0 and g._shared._running == 0
    monkeypatch.setattr(QS, "_measure_tensor_multi", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("failed")))
    with pytest.raises(RuntimeError, match="failed"):
        QS.check_tensor_multi(fulls, fn, quant, qn, cs, memory_guard=g)
    assert g._shared._reserved == 0 and g._shared._running == 0
    # 1 本だけでも収まらなければ、どの元も読まずに飛ばす (ワーカーの数によらない)
    monkeypatch.setattr(QS, "_measure_tensor_multi", real)
    _budget_between_small_and_big(monkeypatch)
    for w in (1, 4):
        res = _within(120, lambda w=w: QS.run_quantstatic([f, f2], q, workers=w))["results"]
        assert [t["tensor"] for t in res["skipped_memory"]["tensors"]] == [BIG]
        r = next(r for r in res["rows"] if r["tensor"] == BIG)
        assert len(r["skipped_memory"]["available_on"]) == 2 and "full_source" not in r


# ---- 分け合う枠そのもの (kbi.core.memguard.SharedBudget)

def test_shared_budget_never_exceeds_the_budget_and_never_deadlocks():
    b = memguard.SharedBudget(lambda: 1000)                   # 枠は 800
    ests = [500, 300, 300, 700, 100, 800, 50, 400, 400, 250, 790, 10] * 4
    lock = threading.Lock()
    st = {"now": 0, "peak": 0, "done": 0, "refused": 0}

    def work(est):
        held, refused = b.acquire(est)
        if refused is not None:
            with lock:
                st["refused"] += 1
            return
        with lock:
            st["now"] += est
            st["peak"] = max(st["peak"], st["now"])
        try:
            time.sleep(0.005)
        finally:
            with lock:
                st["now"] -= est
                st["done"] += 1
            b.release(held)
    ts = [threading.Thread(target=work, args=(e,), daemon=True) for e in ests]
    for t in ts:
        t.start()
    for t in ts:
        t.join(60)
    assert not any(t.is_alive() for t in ts)
    assert st["done"] == len(ests) and st["refused"] == 0      # 1 本なら収まるものは、待ってでも必ず走る
    assert st["peak"] <= 800 and b.peak_reserved <= 800 and b.n_waited > 0
    assert b._reserved == 0 and b._running == 0 and not b._waiting


def test_shared_budget_refuses_only_when_alone_and_keeps_arrival_order():
    b = memguard.SharedBudget(lambda: 1000)
    assert b.acquire(801) == (0, {"available_bytes": 1000, "budget_bytes": 800})    # 1 本でも収まらない: 飛ばす
    assert b._reserved == 0 and b._running == 0
    held_a, _ = b.acquire(600)
    order = []

    def later(name, est, hold):
        held, refused = b.acquire(est)
        order.append((name, refused))
        hold.wait(30)
        if refused is None:
            b.release(held)
    go = threading.Event()
    big = threading.Thread(target=later, args=("big", 900, go), daemon=True)   # 走っているものがあるうちは飛ばさずに待つ
    big.start()
    _until(lambda: len(b._waiting) == 1)
    small = threading.Thread(target=later, args=("small", 100, go), daemon=True)   # 600 + 100 は収まるが、列の後ろで待つ
    small.start()
    _until(lambda: len(b._waiting) == 2)
    time.sleep(0.05)
    assert order == []                                        # どちらもまだ入っていない (小さい方が追い越さない)
    b.release(held_a)                                         # 何も走っていない状態になる: 先頭 (big) がそこで決まる
    _until(lambda: len(order) == 2)
    assert order[0][0] == "big" and order[0][1] == {"available_bytes": 1000, "budget_bytes": 800}
    assert order[1] == ("small", None)
    go.set()
    big.join(30)
    small.join(30)
    assert not big.is_alive() and not small.is_alive() and b._reserved == 0 and b._running == 0


def _until(cond, seconds=30.0):
    t0 = time.time()
    while not cond():
        assert time.time() - t0 < seconds, "the condition was not reached in time"
        time.sleep(0.005)


def test_shared_budget_does_not_subtract_running_tensors_twice():
    """走っているテンソルが使った分だけ「使えるメモリ」が減っていても、その分をもう一度予約として引かない。"""
    used = {"own": 0, "others": 0}
    b = memguard.SharedBudget(lambda: 1000 - used["own"] - used["others"])     # 枠は 800
    h1, r1 = b.acquire(400)
    used["own"] += 400                                        # 1 本目が見積もりどおりに使った
    h2, r2 = _within(30, lambda: b.acquire(400))              # 残りを 600 と見て 400 + 400 > 480 としない
    assert r1 is None and r2 is None and b._reserved == 800
    used["own"] += 400
    b.release(h1)
    used["own"] -= 400
    # 途中でほかの処理がメモリを取ったら、古い基準 (1000) のまま入れない: 待って、空いたところで測り直す
    used["others"] = 500
    out = []
    t = threading.Thread(target=lambda: out.append(b.acquire(300)), daemon=True)
    t.start()
    _until(lambda: len(b._waiting) == 1)
    time.sleep(0.05)
    assert out == []                                          # min(1000, 100 + 400) × 0.8 = 400 < 400 + 300
    b.release(h2)
    used["own"] -= 400
    t.join(30)
    assert out == [(300, None)]                               # 何も走っていない: 500 × 0.8 = 400 に収まる
    b.release(300)
    assert b._reserved == 0 and b._running == 0


def test_shared_budget_with_unreadable_memory_never_waits_and_abort_wakes_waiters():
    b = memguard.SharedBudget(lambda: None)
    assert _within(30, lambda: [b.acquire(10 ** 15) for _ in range(3)]) == [(0, None)] * 3
    assert b.unreadable and b._reserved == 0
    for _ in range(3):
        b.release(0)
    assert b._running == 0
    b2 = memguard.SharedBudget(lambda: 1000)
    held, _ = b2.acquire(700)
    err = []

    def wait():
        try:
            b2.acquire(700)
        except memguard.GuardAborted as e:
            err.append(e)
    t = threading.Thread(target=wait, daemon=True)
    t.start()
    _until(lambda: len(b2._waiting) == 1)
    b2.abort()                                                # 実行が止められた: 待っているものは測り始めない
    t.join(30)
    assert not t.is_alive() and len(err) == 1 and not b2._waiting
    b2.release(held)
    assert b2._reserved == 0 and b2._running == 0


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
sys.exit(cli.main())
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


@pytest.mark.parametrize("workers", ["1", "2"])
@pytest.mark.parametrize("sig, then", [(signal.SIGTERM, signal.SIGTERM), (signal.SIGINT, signal.SIGINT),
                                       (signal.SIGTERM, signal.SIGINT), (signal.SIGINT, signal.SIGTERM)])
def test_signals_in_a_row_still_write_the_partial_report(tmp_path, sig, then, workers):
    """続けて何度も止められても (同じシグナルの連続も、種類の違うシグナルも)、部分レポートを書き終えて終了コード 4 で終わり、
    Python のトレースバックを出さない。"""
    f, q = _pair(tmp_path, n_extra=3)
    o = str(tmp_path / "r.json")
    jl, pj = partial.paths(o)
    p = _child(STATIC_CHILD.format(root=ROOT, here=HERE), ["quant", "static", f, q, "-o", o, "--workers", workers], tmp_path)
    _wait_rows(jl, 1)
    p.send_signal(sig)
    p.send_signal(then)                                     # 間を置かずに 1 回
    for i in range(400):                                    # プロセスが終わるまで続けて送る
        time.sleep(0.002)
        if p.poll() is not None:
            break
        p.send_signal((sig, then)[i % 2])
    out, err = p.communicate(timeout=60)
    assert p.returncode == 4, err
    assert "未完" in err and "Traceback" not in err and "Exception ignored" not in err
    with open(pj, encoding="utf-8") as fh:
        doc = json.load(fh)
    # 間を置かずに送った 2 つは、どちらが先に処理されるかを OS と Python が決める
    assert doc["status"] == "incomplete" and doc["stopped_by"] in (signal.Signals(sig).name, signal.Signals(then).name)
    assert not os.path.exists(o) and not os.path.exists(jl)


@pytest.fixture
def _signals_back():
    partial._exits = False
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    yield old
    for s, h in old.items():
        signal.signal(s, h)
    partial._exits = False


def test_stop_handler_raises_once_and_again_only_when_the_exception_was_lost(monkeypatch, _signals_back):
    clock = [100.0]
    monkeypatch.setattr(partial.time, "monotonic", lambda: clock[0])
    sg = partial.SigtermAsInterrupt()
    with pytest.raises(partial.RunStopped) as e:
        with sg:
            with pytest.raises(partial.RunStopped):         # 上げた例外が検査の中で失われた
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(0.01)
            clock[0] += 0.9
            os.kill(os.getpid(), signal.SIGINT)             # 間もなく届いた 2 つ目は何もしない
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)
            went_on = True
            clock[0] += 0.1
            os.kill(os.getpid(), signal.SIGINT)             # まだ中にいるなら、もう一度上げる
            time.sleep(0.01)
    assert e.value.signame == "SIGINT" and went_on
    clock[0] += 60
    for s in _signals_back:                                 # with を抜けた後は、いつ届いても何もしない
        os.kill(os.getpid(), s)
    time.sleep(0.01)
    sg.restore()
    assert {s: signal.getsignal(s) for s in _signals_back} == _signals_back


def test_signals_stay_held_until_a_stopped_command_exits(_signals_back):
    """コマンドとして動いているとき: 止められた後は、シグナルの扱いを元に戻さない。止められていなければ戻す。"""
    now = lambda: {s: signal.getsignal(s) for s in _signals_back}          # noqa: E731
    partial.ignore_signals_until_exit()                     # コマンドとして動いていなければ何もしない
    assert now() == _signals_back
    partial.process_exits_after_main()
    with partial.SigtermAsInterrupt():
        pass
    assert now() == _signals_back
    sg = partial.SigtermAsInterrupt()
    with pytest.raises(ValueError):
        with sg:
            raise ValueError
    sg.restore()                                            # シグナルではなく例外で止まった
    assert now() == _signals_back
    with pytest.raises(partial.RunStopped):
        with sg:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)
    sg.restore()
    assert now() != _signals_back
    os.kill(os.getpid(), signal.SIGTERM)                    # 切られない
    partial.ignore_signals_until_exit()
    assert set(now().values()) == {signal.SIG_IGN}


def test_an_interrupt_without_the_partial_module(monkeypatch, capsys, _signals_back):
    """途中経過のモジュールを含まない配布物でも、中断は終了コード 4 と 1 行の文で終わる。"""
    from kbi import cli
    monkeypatch.setattr(cli, "_module_file_exists", lambda name: name != "core.partial")
    monkeypatch.setattr(cli, "cmd_files", lambda a, argv: (_ for _ in ()).throw(KeyboardInterrupt()))
    assert cli.main(["files", "x", "-o", "y.json", "--lang", "en"]) == cli.EXIT_ERROR
    assert capsys.readouterr().err.splitlines() == ["kbi: interrupted"]


def test_defer_signals_alone_only_holds_the_signal(_signals_back):
    with partial.DeferSignals() as dz:
        os.kill(os.getpid(), signal.SIGTERM)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.01)
    assert dz.received in ("SIGTERM", "SIGINT")
    assert {s: signal.getsignal(s) for s in _signals_back} == _signals_back


def test_signals_after_a_signal_held_during_the_write_are_ignored(monkeypatch, _signals_back):
    """書き出しの間に止められた後は、時間がたってから届いたシグナルでも例外を上げず、コマンドとして動いていれば元の扱いにも戻さない。"""
    clock = [100.0]
    monkeypatch.setattr(partial.time, "monotonic", lambda: clock[0])
    partial.process_exits_after_main()
    with partial.SigtermAsInterrupt():
        with partial.DeferSignals():
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)
        clock[0] += 60
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.01)
    os.kill(os.getpid(), signal.SIGTERM)                    # 切られない
    time.sleep(0.01)


def test_a_write_without_a_signal_does_not_turn_signals_off(_signals_back):
    """書き出しの間に何も届かなければ、その後のシグナルは普通に止める。"""
    with pytest.raises(partial.RunStopped):
        with partial.SigtermAsInterrupt():
            with partial.DeferSignals():
                pass
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)


def test_the_api_puts_the_signal_handling_back():
    """main を通さない呼び出しでは、コマンドとして動いているとはみなさない。"""
    import subprocess
    r = subprocess.run([sys.executable, "-c", "from kbi.core import partial; print(partial._exits)"], capture_output=True,
                       text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT})
    assert r.stdout.strip() == "False"


def test_a_signal_right_after_the_report_was_written_does_not_make_it_incomplete(_signals_back):
    with partial.SigtermAsInterrupt():
        with partial.DeferSignals() as dz:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGINT)                 # 書き終えてから with を抜けるまでの間
        time.sleep(0.01)
    assert dz.received == "SIGTERM"
    assert {s: signal.getsignal(s) for s in _signals_back} == _signals_back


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
sys.exit(cli.main())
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


def test_quant_cross_limit(tmp_path, monkeypatch, capsys):
    """--limit N: 先頭 N 件だけを測り、レポートと画面に残す。fail が無くても pass にせず、fail はそのまま。"""
    from kbi import cli_checks
    from kbi.runners import gguf_runner
    from test_quantcross import FakeBackend
    for n_ in ("full.gguf", "q.gguf"):
        (tmp_path / n_).write_bytes(b"")
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    monkeypatch.setattr(gguf_runner, "LlamaCppBackend",
                        lambda path, n_threads=None: FakeBackend(noise=0.0 if path.endswith("full.gguf") else 0.05))
    o = str(tmp_path / "x.json")
    every = qc.load_prompts(list(qc.DEFAULT_PROMPT_FILES))
    first = [p["id"] for p in every]
    HEAD = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "https://example.invalid/card"}
    assert len(first) > 3

    def run(*extra, limits=None, lang="ja"):
        d = tmp_path / "d.json"
        d.write_text(json.dumps({**HEAD, "quantcross": limits or {}}))
        rc = cli.main(["--lang", lang, "quant", "cross", str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), "-o", o, "-q",
                       "--max-new-tokens", "4", *(["--decl", str(d)] if limits else []), *extra])
        with open(o) as fh:
            rep = json.load(fh)
        return rc, rep, capsys.readouterr().out
    loose, tight = {"max_kl_sym_mean": 0.5}, {"max_kl_sym_mean": 1e-9}
    rc, rep, out = run(limits=loose)
    assert (rc, rep["results"]["verdict"]) == (0, "pass") and "partial" not in rep["params"] and "--limit" not in out
    assert len(rep["results"]["rows"]) == len(first)
    for lang, words in (("ja", f"{len(first)} 件のうち先頭の 3 件だけ"), ("en", f"first 3 of the {len(first)} bundled prompts")):
        rc, rep, out = run("--limit", "3", limits=loose, lang=lang)
        assert (rc, rep["results"]["verdict"]) == (3, "partial") and words in out
        why = {"reason": f"cli --limit 3: first 3 of {len(first)} bundled prompts"}
        assert rep["params"]["partial"] == rep["results"]["declaration_check"]["partial"] == why
        assert [r["id"] for r in rep["results"]["rows"]] == first[:3] and rep["results"]["prompt_set"]["n_prompts"] == 3
        again = qc.rejudge(rep, declaration={**HEAD, "quantcross": loose})["results"]
        assert again["verdict"] == again["declaration_check"].get("verdict", "partial") == "partial"
        assert again["declaration_check"]["partial"] == why
        again = qc.rejudge(rep, declaration={**HEAD, "quantcross": tight})["results"]
        assert again["verdict"] == "fail" and not all(x["ok"] for x in again["declaration_check"]["rules"])
    rc, rep, _ = run("--limit", "3", limits=tight)
    assert (rc, rep["results"]["verdict"]) == (1, "fail")
    rc, rep, _ = run("--limit", "3")
    assert (rc, rep["results"]["verdict"], rep["params"]["partial"]["reason"][:13]) == (3, "not_judged", "cli --limit 3")
    rc, rep, _ = run("--limit", "1")
    assert len(rep["results"]["rows"]) == 1
    for bad in ("0", "-1"):
        os.unlink(o)
        for lang in ("ja", "en"):
            assert cli.main(["--lang", lang, "quant", "cross", str(tmp_path / "full.gguf"), str(tmp_path / "q.gguf"), "-o", o,
                             "--limit", bad]) == 2
            assert "--limit" in capsys.readouterr().err and not os.path.exists(o)
        open(o, "w").close()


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
