"""BLAS のスレッド数を、ワーカーを並べているあいだだけ絞る部品 (quant static の ``--workers``)。

numpy の線形代数 (スペクトル比の SVD など) は BLAS が自分でスレッドを立てる。ワーカー (スレッド) を N 本並べると、
それぞれの BLAS がコアの数だけスレッドを立てるので、合計がコアの数の N 倍になって互いに邪魔をする。ワーカーが 2 本
以上のあいだは BLAS のスレッドを「コアの数 ÷ ワーカーの数」(1 以上) に絞り、終わったら元に戻す。

- 増やすことはしない (いまの数が目標以下なら何もしない)。
- 環境変数 (``OPENBLAS_NUM_THREADS`` など) で数が指定されているときは触らない (使う人の指定を優先する)。
- ``threadpoolctl`` が入っていればそれを使う。無ければ、読み込み済みの OpenBLAS・MKL・BLIS を ``/proc/self/maps`` から
  探して直接設定する (Linux だけ)。どちらもできないときは何もしない (結果は同じで、遅いだけ)。
- スレッド数はレポートに書かない (レポートは ``--workers`` によらない、という約束を変えない)。
"""
from __future__ import annotations

import contextlib
import ctypes
import os
import re
from typing import Iterator

USER_ENV = ("OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")

_LIB_RE = re.compile(r"(openblas|libmkl_rt|libblis)[^/]*\.so")
# (設定する関数, いまの数を返す関数) の候補。OpenBLAS は配布物ごとに名前の前後が違う (numpy の wheel は scipy_ …64_)
_OPENBLAS = [(f"{p}openblas_set_num_threads{s}", f"{p}openblas_get_num_threads{s}")
             for p in ("", "scipy_") for s in ("", "64_", "_64_")]
_OTHERS = [("MKL_Set_Num_Threads", "MKL_Get_Max_Threads"),
           ("bli_thread_set_num_threads", "bli_thread_get_num_threads")]


def cpu_count() -> int:
    """この処理が使えるコア (論理) の数。"""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def threads_per_worker(workers: int, cpus: int | None = None) -> int:
    """ワーカー 1 本あたりの BLAS のスレッド数 (コアの数 ÷ ワーカーの数、1 以上)。"""
    return max(1, (cpus if cpus is not None else cpu_count()) // max(1, int(workers)))


def user_pinned(environ=None) -> bool:
    """環境変数で BLAS・OpenMP のスレッド数が指定されているか。"""
    env = os.environ if environ is None else environ
    return any(str(env.get(k, "")).strip() for k in USER_ENV)


def _loaded_libs() -> list[str]:
    try:
        with open("/proc/self/maps", encoding="utf-8", errors="replace") as fh:
            paths = {ln.split(None, 5)[5].strip() for ln in fh if ln.count(" ") >= 5 and _LIB_RE.search(ln)}
    except (OSError, IndexError):
        return []
    return sorted(p for p in paths if p.startswith("/"))


def _controls() -> list[tuple]:
    """読み込み済みの BLAS ごとの (設定する関数, いまの数を返す関数)。"""
    out = []
    for path in _loaded_libs():
        try:
            lib = ctypes.CDLL(path)
        except OSError:
            continue
        for set_name, get_name in _OPENBLAS + _OTHERS:
            if hasattr(lib, set_name) and hasattr(lib, get_name):
                setter, getter = getattr(lib, set_name), getattr(lib, get_name)
                setter.argtypes, setter.restype = [ctypes.c_int], None
                getter.argtypes, getter.restype = [], ctypes.c_int
                out.append((setter, getter))
                break
    return out


@contextlib.contextmanager
def limit(n: int, environ=None) -> Iterator[int]:
    """with の中だけ BLAS のスレッドを n 本以下にする。絞った BLAS の数を返す (0 = 何もしなかった)。"""
    n = max(1, int(n))
    if user_pinned(environ):
        yield 0
        return
    try:
        from threadpoolctl import threadpool_info, threadpool_limits
    except Exception:                           # 入っていない・壊れている: 自前の経路へ
        threadpool_limits = None
    if threadpool_limits is not None:
        try:
            over = [i for i in threadpool_info() if i.get("user_api") == "blas" and i.get("num_threads", 1) > n]
        except Exception:
            over = []
        if not over:
            yield 0
            return
        with threadpool_limits(limits=n, user_api="blas"):
            yield len(over)
        return
    changed = []
    try:
        for setter, getter in _controls():
            cur = int(getter())
            if cur > n:
                setter(n)
                changed.append((setter, cur))
        yield len(changed)
    finally:
        for setter, cur in changed:
            setter(cur)
