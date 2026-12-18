"""メモリの見張りの共通の部品 (quant static と shape)。

テンソルを読む前に、その測定・解析に要るメモリを要素数から見積もり、その時点で使えるメモリ (MemAvailable と cgroup の
残り) の ``GUARD_FRACTION`` に収まらないテンソルを読まずに飛ばす (OS にプロセスごと止められて何も残らないより、
そのテンソルを「比べていない・解析していない」と記録して先へ進む方がよい)。見積もりは目安で、外れることがある。

ここにあるのは、使えるメモリの読み方と、枠との比べだけ。1 要素あたりのバイト数と、飛ばした行の形は検査ごとに持つ
(``kbi.checks.quantstatic`` と ``kbi.checks.shape``)。
"""
from __future__ import annotations

import os
import threading
from collections import deque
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


class GuardAborted(RuntimeError):
    """枠が空くのを待っているあいだに、実行が止められた (``SharedBudget.abort``)。"""


class SharedBudget:
    """複数のワーカー (スレッド) が 1 つの枠を分け合うための予約 (quant static。shape はワーカーが 1 つなので使わない)。

    枠をワーカーの数で均等に割ると、大きいテンソルが少数のときに厳しすぎる (ほかのワーカーが小さいテンソルしか持って
    いなくても、大きいテンソルが「1 本あたりの枠」を超えて飛ぶ)。ここでは走っているテンソルの見積もりの合計 (予約) を
    持ち、新しいテンソルは「全体の枠 − 予約」に収まれば予約して進み、収まらなければ走っているテンソルが終わるのを待つ。
    飛ばすのは、ほかに何も走っていない状態で使えるメモリを測り直しても、その ``GUARD_FRACTION`` に収まらないテンソル
    だけ (= 1 本だけで流しても収まらないテンソル)。だから飛ばす・飛ばさないはワーカーの数によらない。

    全体の枠の測り方 (二重に引かないため): 走っているテンソルがあるときの「使えるメモリ」は、そのテンソルがすでに
    使っている分だけ減っている。そこからさらに予約を引くと同じ分を 2 回引くことになる。そこで枠の基準は
    「何も走っていないときに測った使えるメモリ」(``_idle_available``。何も走っていない状態でテンソルが来るたびに
    測り直す) にする。ただし、その値は古くなりうる (実行の途中でほかの処理がメモリを取ったとき) ので、走っている
    テンソルがあるときは「いまの使えるメモリ + 予約」とも比べて小さい方を採る。走っているテンソルの実際の使用量は
    予約 (見積もり) 以下のはずなので、「いまの使えるメモリ + 予約」は「いま何も走っていなければ使えたはずのメモリ」を
    下回らない (見積もりが当たっている限り、この値で厳しくなりすぎることはない)。一方、ほかの処理がメモリを取れば
    この値も下がるので、古い基準のまま入れすぎることを防げる。

    順番: 待っているテンソルがあるあいだは、後から来たテンソルも列の後ろで待つ (小さいテンソルが入り続けて大きい
    テンソルがいつまでも入れない、を防ぐ)。止まらないこと: 待つのは走っているテンソルがあるときだけで、走っている
    テンソルは終われば必ず ``release`` を呼んで列を起こす。何も走っていなければ、先頭は必ず「進む」か「飛ばす」を
    決める。使えるメモリを読めない機械では、予約も待ちもせずに進む (見張りは働かない。``unreadable``)。
    """

    def __init__(self, available: Callable[[], int | None], fraction: float = GUARD_FRACTION):
        self._available = available
        self._fraction = fraction
        self._cond = threading.Condition()
        self._reserved = 0                      # 走っているテンソルの見積もりの合計 (バイト)
        self._running = 0                       # 走っているテンソルの数 (予約して進んだもの + 読めずに進んだもの)
        self._idle_available: int | None = None  # 何も走っていないときに最後に測った使えるメモリ
        self._waiting: deque = deque()          # 来た順の列
        self._aborted = False
        self.unreadable = False                 # 使えるメモリを読めなかった (見張りが働かなかった) ことがあるか
        self.peak_reserved = 0                  # 予約の合計の最大 (確認用。レポートには入れない)
        self.n_waited = 0                       # 待ちが起きた回数 (確認用。レポートには入れない)

    def acquire(self, estimate: int) -> tuple[int, dict | None]:
        """見積もり ``estimate`` バイトのテンソルを始める。(予約したバイト数, 飛ばす記録) を返す。

        飛ばす記録が None なら進んでよく、終わったら必ず ``release(予約したバイト数)`` を呼ぶ。飛ばす記録
        (``available_bytes``・``budget_bytes``。何も走っていない状態で測った値) があるときは、そのテンソルを
        読まずに飛ばす (``release`` は呼ばない)。"""
        est = max(0, int(estimate))
        avail = self._available()               # 読めない機械では待たない (列にも並ばない)
        with self._cond:
            if avail is None:
                return self._proceed_unreadable()
            ticket = object()
            self._waiting.append(ticket)
            waited = False
            try:
                while True:
                    if self._aborted:
                        raise GuardAborted("the run was stopped while a tensor waited for memory")
                    if self._waiting[0] is ticket:
                        if avail is None:
                            avail = self._available()
                        if avail is None:
                            return self._proceed_unreadable()
                        if self._running == 0:  # 何も走っていない: ここで必ず決める (進むか、飛ばすか)
                            self._idle_available = int(avail)
                            budget = int(avail * self._fraction)
                            if est > budget:
                                return 0, {"available_bytes": int(avail), "budget_bytes": budget}
                            return self._admit(est)
                        base = min(self._idle_available, int(avail) + self._reserved) \
                            if self._idle_available is not None else int(avail) + self._reserved
                        if self._reserved + est <= int(base * self._fraction):
                            return self._admit(est)
                    if not waited:
                        waited = True
                        self.n_waited += 1
                    self._cond.wait()
                    avail = None                # 起きたら測り直す
            finally:
                self._waiting.remove(ticket)
                self._cond.notify_all()         # 次の先頭を起こす

    def _admit(self, est: int) -> tuple[int, None]:
        self._reserved += est
        self._running += 1
        self.peak_reserved = max(self.peak_reserved, self._reserved)
        return est, None

    def _proceed_unreadable(self) -> tuple[int, None]:
        self.unreadable = True
        self._running += 1
        return 0, None

    def release(self, reserved: int) -> None:
        """``acquire`` で進んだテンソルが終わった (例外で終わったときも呼ぶ)。予約を返して、待っている列を起こす。"""
        with self._cond:
            self._reserved = max(0, self._reserved - max(0, int(reserved)))
            self._running = max(0, self._running - 1)
            self._cond.notify_all()

    def abort(self) -> None:
        """実行が止められた: 待っているテンソルを ``GuardAborted`` で起こす (止めた後に新しく測り始めない)。"""
        with self._cond:
            self._aborted = True
            self._cond.notify_all()
