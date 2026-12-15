"""メモリの見張りの共通の部品 (quant static と shape)。

テンソルを読む前に、その測定・解析に要るメモリを要素数から見積もり、その時点で使えるメモリ (MemAvailable と cgroup の
残り) の ``GUARD_FRACTION`` に収まらないテンソルを読まずに飛ばす (OS にプロセスごと止められて何も残らないより、
そのテンソルを「比べていない・解析していない」と記録して先へ進む方がよい)。見積もりは目安で、外れることがある。

ここにあるのは、使えるメモリの読み方と、枠との比べだけ。1 要素あたりのバイト数と、飛ばした行の形は検査ごとに持つ
(``kbi.checks.quantstatic`` と ``kbi.checks.shape``)。
"""
from __future__ import annotations

import os
from typing import Callable

GUARD_FRACTION = 0.8


def cgroup_headroom() -> int | None:
    """この処理の cgroup (v2) のメモリの残り (memory.max − (memory.current − 回収できるファイルのページ))。上限が無い・
    読めないときは None。"""
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as fh:
            rel = next((ln.strip().split(":", 2)[2] for ln in fh if ln.startswith("0::")), None)
        if rel is None:
            return None
        base = "/sys/fs/cgroup" + rel.rstrip("/")
        with open(base + "/memory.max", encoding="utf-8") as fh:
            mx = fh.read().strip()
        if mx == "max":
            return None
        with open(base + "/memory.current", encoding="utf-8") as fh:
            cur = int(fh.read().strip())
        # ファイルのページ (写したモデルのファイルなど。active_file + inactive_file。tmpfs・共有メモリを含む "file" は
        # 使わない) は回収できるので、使っている分から除く (MemAvailable と同じ考え)
        try:
            with open(base + "/memory.stat", encoding="utf-8") as fh:
                stat = dict(ln.split()[:2] for ln in fh if ln.strip())
            cur -= int(stat.get("active_file", 0)) + int(stat.get("inactive_file", 0))
        except (OSError, ValueError):
            pass
        return max(0, int(mx) - max(0, cur))
    except (OSError, ValueError, IndexError):
        return None


def available_memory_bytes(cgroup: Callable[[], int | None] | None = None) -> int | None:
    """いま使えるメモリ (バイト): /proc/meminfo の MemAvailable (ファイルを写したページのうち回収できる分を含む) と、
    cgroup の残りの小さい方。Linux 以外では sysconf の空きページ。読めなければ None (見張りは働かない)。
    ``cgroup``: cgroup の残りを返す関数 (既定 ``cgroup_headroom``)。"""
    avail = None
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for ln in fh:
                if ln.startswith("MemAvailable:"):
                    avail = int(ln.split()[1]) * 1024
                    break
    except (OSError, ValueError, IndexError):
        avail = None
    if avail is None:
        try:
            avail = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (AttributeError, ValueError, OSError):
            avail = None
    cg = (cgroup or cgroup_headroom)()
    if cg is not None:
        avail = cg if avail is None else min(avail, cg)
    return avail


def gb(b: int) -> str:
    return f"{b / 1e9:.1f} GB"


def budget_bytes(available: int, workers: int = 1) -> int:
    """使えるメモリから決める 1 本あたりの枠 (``GUARD_FRACTION`` をワーカーの数で割る)。"""
    return int(available * GUARD_FRACTION) // max(1, int(workers))
