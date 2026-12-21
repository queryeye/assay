"""BLAS のスレッドを絞る部品 (kbi.core.blasthreads。quant static の --workers が 2 以上のあいだだけ使う)。"""
import numpy as np

from kbi.core import blasthreads as bt


def test_threads_per_worker_divides_the_cores_and_never_goes_below_one():
    assert bt.threads_per_worker(1, 16) == 16
    assert bt.threads_per_worker(2, 16) == 8
    assert bt.threads_per_worker(7, 16) == 2
    assert bt.threads_per_worker(14, 16) == 1
    assert bt.threads_per_worker(64, 16) == 1
    assert bt.threads_per_worker(0, 16) == 16                 # 0 以下は 1 本として扱う
    assert bt.threads_per_worker(3) >= 1


def test_user_pinned_reads_the_environment():
    assert not bt.user_pinned({})
    assert not bt.user_pinned({"OPENBLAS_NUM_THREADS": " "})
    for k in bt.USER_ENV:
        assert bt.user_pinned({k: "4"}), k


def test_limit_leaves_blas_alone_when_the_user_set_the_environment():
    with bt.limit(1, environ={"OMP_NUM_THREADS": "8"}) as n:
        assert n == 0


def test_limit_lowers_and_restores(monkeypatch):
    """自前の経路 (threadpoolctl なし): 目標より多い BLAS だけ絞り、with を出たら (例外でも) 元に戻す。"""
    import builtins
    real_import = builtins.__import__

    def no_tpc(name, *a, **k):
        if name == "threadpoolctl":
            raise ImportError(name)
        return real_import(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", no_tpc)
    state = {"a": 16, "b": 2}
    ctl = [((lambda v, k=k: state.__setitem__(k, v)), (lambda k=k: state[k])) for k in ("a", "b")]
    monkeypatch.setattr(bt, "_controls", lambda: ctl)
    with bt.limit(4, environ={}) as n:
        assert n == 1 and state == {"a": 4, "b": 2}           # 増やすことはしない (b は 2 のまま)
    assert state == {"a": 16, "b": 2}
    try:
        with bt.limit(1, environ={}):
            assert state == {"a": 1, "b": 1}
            raise RuntimeError("stop")
    except RuntimeError:
        pass
    assert state == {"a": 16, "b": 2}
    monkeypatch.setattr(bt, "_controls", lambda: [])          # BLAS が見つからない: 何もしない
    with bt.limit(1, environ={}) as n:
        assert n == 0


def test_limit_with_the_real_blas_keeps_the_result():
    """実物の BLAS でも落ちず、結果が変わらず、数が元に戻る (見つからない環境では何もしないだけ)。"""
    before = [g() for _, g in bt._controls()]
    a = np.random.default_rng(0).standard_normal((64, 48)).astype(np.float32)
    s0 = np.linalg.svd(a, compute_uv=False)
    with bt.limit(1, environ={}):
        s1 = np.linalg.svd(a, compute_uv=False)
    assert np.allclose(s0, s1, rtol=1e-5)
    assert [g() for _, g in bt._controls()] == before


def test_quantstatic_limits_blas_only_with_several_workers_and_never_for_exl3(tmp_path, monkeypatch):
    """quant static: ワーカーが 2 本以上のときだけ絞り、EXL3 のテンソルを選んだ実行では絞らない。"""
    import contextlib

    import _exl3_synth as S
    from _synth import make_pair
    from kbi.checks import quantstatic as QS
    calls = []

    @contextlib.contextmanager
    def fake(n, environ=None):
        calls.append(n)
        yield 1
    monkeypatch.setattr(QS.blasthreads, "limit", fake)
    monkeypatch.setattr(QS.blasthreads, "threads_per_worker", lambda w, cpus=None: 100 + w)
    (tmp_path / "plain").mkdir()
    f, q = make_pair(tmp_path / "plain")[:2]
    QS.run_quantstatic(f, q, workers=1)
    assert calls == []
    QS.run_quantstatic(f, q, workers=3)
    assert calls == [103]
    del calls[:]
    L = "model.layers.0"
    (tmp_path / "exl3").mkdir()
    f, q, _ = S.write_pair(tmp_path / "exl3", {f"{L}.self_attn.q_proj": (32, 48, 4, "mul1")}, noise=0.05, seed=1)
    QS.run_quantstatic(f, q, workers=3)
    assert calls == []
