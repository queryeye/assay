"""途中経過の記録と、止められたときの「未完」の部分レポート (quant static・quant cross・shape)。

- 途中経過のファイル ``<出力のパス>.partial.jsonl`` (``-o r.json`` なら ``r.json.partial.jsonl``): 1 行目が見出し
  (``status: "in_progress"``)、2 行目からテンソル 1 本 (quant static)・プロンプト 1 件 (quant cross) を測り終えるたびに
  1 行ずつ書き足す (書くたびに flush するので、OS に止められても (SIGKILL) それまでの行は残る)。
- 完走してレポートを書いたら、途中経過のファイルを消す (前の実行の部分レポートが残っていれば、それも消す)。
- SIGTERM・Ctrl-C (SIGINT)・検査の途中の例外で止まったら、``<出力のパス>.partial.json`` に部分レポートを書く。
  ``status: "incomplete"`` で、verdict は持たない (null)。規則を当てておらず、載っていないテンソル・プロンプトは
  確かめていない。``-o`` のレポートは書かない (完走の結果と取り違えないように、名前も形も違うファイルにする)。

shape は、sha256 の照合が終わった時点で、数え上げの結果 (共通・変更あり・変更なし・片方だけの本数) と変更のある
テンソルの名前の一覧を、解析の行より前に 1 行で書く (``ProgressLog.record``。行の ``record`` がその名前)。解析の途中で
OS に止められても、数え上げは途中経過のファイルに残る。部分レポートにも同じ名前のキーで入る。

どちらのファイルも kbi のレポートの形式ではない (``assay report`` に渡しても読まない)。
"""
from __future__ import annotations

import json
import os
import signal
import threading
import time

from . import determinism

PARTIAL_ID = "assay-partial/0.1"

NOT_A_REPORT = ("INCOMPLETE: this is not a report. The run did not finish: there is no verdict, no rule was applied, and "
                "only the items listed here were checked; everything else was not checked. Do not read it as a "
                "complete result.")


class RunStopped(KeyboardInterrupt):
    """SIGTERM で止められた (Ctrl-C の KeyboardInterrupt と同じ扱いにする)。"""

    def __init__(self, signame: str = "SIGTERM"):
        super().__init__(signame)
        self.signame = signame


def paths(out: str) -> tuple:
    """(途中経過のファイル, 部分レポート) のパス。``-o`` のパスにそのまま足す (``-o r.json`` なら ``r.json.partial.jsonl``
    と ``r.json.partial.json``。``-o r`` と ``-o r.json`` で同じ名前にならない)。"""
    return out + ".partial.jsonl", out + ".partial.json"


_SIGNALS = (signal.SIGTERM, signal.SIGINT)
RAISE_AGAIN_SECONDS = 1.0       # 上げた例外が検査の中で失われたとみなす時間 (``SigtermAsInterrupt``)
_exits = False                  # このプロセスは main の後に終わる (コマンドとして動いている)


def process_exits_after_main(yes: bool = True) -> None:
    """コマンドとして動いている (``main`` が終わればプロセスも終わる) かどうかを覚える。止められた後の
    ``SigtermAsInterrupt.restore`` は、シグナルの扱いを元に戻さない: 戻すと、部分レポートを書いた後の片付けの間に届いた
    2 つ目のシグナルでプロセスが切られ、終了コードが 4 でなくなる。"""
    global _exits
    _exits = bool(yes)


def ignore_signals_until_exit() -> None:
    """止められた後の終わり際: 以後の SIGINT・SIGTERM を OS の側で無視にする (Python の終了処理は自分のハンドラを既定の
    扱いに戻すので、その間に届くと切られる)。コマンドとして動いているときだけ。"""
    if _exits and threading.current_thread() is threading.main_thread():
        for sg in _SIGNALS:
            signal.signal(sg, signal.SIG_IGN)


def _drop(signum, frame) -> None:
    """受けても何もしない。``SIG_IGN`` に切り替えると、切り替える前に届いて処理を待っていたシグナルについて Python が
    「Signal N ignored due to race condition」とトレースバックを標準エラーに出すので、何もしない関数を使う。"""


class SigtermAsInterrupt:
    """``with`` の間、SIGTERM と SIGINT (Ctrl-C) を ``RunStopped`` として主スレッドに上げる (主スレッド以外では何も
    しない)。最初のシグナルの後に届いた SIGINT・SIGTERM は、種類が違っても何もしない (続けて止められても、部分レポートを
    書き終えられるように)。ただし ``RAISE_AGAIN_SECONDS`` 秒たってもまだ ``with`` の中にいるときは、もう一度上げる (上げた例外が
    デストラクタの中などで失われると、止まらないままになるので)。``with`` を例外で抜けた後も何もしないままにし、
    呼び出し側が部分レポートを書いた後に ``restore()`` で元に戻す (例外なしで抜けたときはその場で戻す)。"""

    def __enter__(self):
        self._old = {}
        self._at = None                         # 最初のシグナルを受けた時刻
        self._left = False                      # with を抜けたか、もう上げてはいけない (レポートを書いた)
        if threading.current_thread() is threading.main_thread():
            for sg in _SIGNALS:
                try:
                    self._old[sg] = signal.getsignal(sg)
                    signal.signal(sg, self._on_signal)
                except (ValueError, OSError):
                    self._old.pop(sg, None)
        return self

    def _on_signal(self, signum, frame) -> None:
        now = time.monotonic()
        if self._left or (self._at is not None and now - self._at < RAISE_AGAIN_SECONDS):
            return
        self._at = now
        raise RunStopped(signal.Signals(signum).name)

    def finished(self) -> None:
        """レポートを書き終えたところで止められていた: 以後のシグナルで「未完」にしない。"""
        self._at = self._at or time.monotonic()
        self._left = True

    def __exit__(self, exc_type, *exc):
        self._left = True
        if exc_type is None:
            self.restore()
        return False

    def restore(self) -> None:
        """元のシグナルの扱いに戻す (何度呼んでもよい)。止められた後で、プロセスがこのまま終わるときは戻さない
        (``process_exits_after_main``)。"""
        if _exits and self._at is not None:
            return
        for sg, h in self._old.items():
            signal.signal(sg, h)
        self._old = {}


class ProgressLog:
    """途中経過のファイルへの書き足しと、止められたときの部分レポート。``add`` はワーカーのスレッドから呼んでよい。"""

    def __init__(self, out: str, check: str, unit: str, n_total: int | None = None, header: dict | None = None):
        """unit: 1 行が何か ("tensor" か "prompt")。n_total: 測る予定の数 (始める前に分からなければ None。``add`` で渡す)。"""
        self.jsonl, self.partial = paths(out)
        self.check, self.unit, self.n_total = check, unit, n_total
        self.items: list = []
        self.records: dict = {}                 # 行のほかに書いた記録 (record。部分レポートにも入れる)
        self.state: dict = {}                   # 部分レポートにだけ入れる今の状態 (set。段の名前など)
        self._lock = threading.Lock()
        self._closed = False
        if os.path.exists(self.partial):        # 前の実行の部分レポートを、この実行のものと取り違えないように消す
            os.unlink(self.partial)
        d = os.path.dirname(os.path.abspath(self.jsonl))
        os.makedirs(d, exist_ok=True)
        self._fh = open(self.jsonl, "w", encoding="utf-8", errors="backslashreplace")   # determinism.utf8 と同じ
        self._write({"kbi_partial": PARTIAL_ID, "check": check, "status": "in_progress", "unit": unit,
                     "n_total": self.n_total, "note": NOT_A_REPORT, **(header or {})})

    def _write(self, obj) -> None:
        self._fh.write(json.dumps(determinism.canonicalize(obj), ensure_ascii=False, sort_keys=True,
                                  allow_nan=False) + "\n")
        self._fh.flush()

    def add(self, item: dict, n_total: int | None = None) -> None:
        with self._lock:
            if self._closed:                    # 止めた後に終わったワーカーの分は書かない (部分レポートと食い違わない)
                return
            if n_total is not None:
                self.n_total = int(n_total)
            self.items.append(item)
            self._write({"n_done": len(self.items), "n_total": self.n_total, "row": item})

    def record(self, key: str, obj) -> None:
        """行のほかの記録を 1 行で書く (``{"record": key, key: obj}``。書いてすぐ flush する)。同じ名前で、止められた
        ときの部分レポートにも入る。行より前に書いておきたい結果 (shape の sha256 の数え上げなど) に使う。"""
        with self._lock:
            if self._closed:
                return
            self.records[key] = obj
            self._write({"record": key, key: obj})

    def set(self, key: str, value) -> None:
        """部分レポートに入れる今の状態を覚える (ファイルには書かない)。"""
        with self._lock:
            self.state[key] = value

    def _close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._fh.close()

    def finish_ok(self) -> list:
        """完走してレポートを書いた後: 途中経過のファイルを消す。消せなかったファイルを (パス, 理由) の並びで返す
        (失敗しても例外にしない。完走の結果は変わらない)。"""
        self._close()
        failed = []
        for p in (self.jsonl, self.partial):
            try:
                if os.path.exists(p):
                    os.unlink(p)
            except OSError as e:
                failed.append((p, f"{type(e).__name__}: {e}"))
        return failed

    def finish_stopped(self, stopped_by: str, extra: dict | None = None) -> str:
        """止められたとき: 部分レポートを書き (書いている間は SIGINT・SIGTERM を受けない)、途中経過のファイルを消す。
        部分レポートのパスを返す。"""
        old = {}
        if threading.current_thread() is threading.main_thread():
            for s in (signal.SIGINT, signal.SIGTERM):
                try:
                    old[s] = signal.signal(s, _drop)
                except (ValueError, OSError):
                    pass
        try:
            self._close()
            doc = {**self.state, **self.records, **(extra or {}),   # 固定のキーは後に置く (上書きされない)
                   "kbi_partial": PARTIAL_ID, "check": self.check, "status": "incomplete", "verdict": None,
                   "stopped_by": stopped_by, "unit": self.unit, "n_done": len(self.items), "n_total": self.n_total,
                   "note": NOT_A_REPORT, "rows": self.items}
            determinism._atomic_write(self.partial, determinism.dumps(doc))
            if os.path.exists(self.jsonl):
                os.unlink(self.jsonl)
        finally:
            for s, h in old.items():
                signal.signal(s, h)
        return self.partial


class DeferSignals:
    """``with`` の間、SIGINT・SIGTERM を保留する (レポートの書き出しと途中経過の後始末を途中で切らないため)。受けた
    シグナルの名前は ``received`` に残る (主スレッド以外では何もしない)。"""

    def __enter__(self):
        self.received = None
        self._old = {}
        if threading.current_thread() is threading.main_thread():
            def handler(signum, frame):
                self.received = self.received or signal.Signals(signum).name
            for s in (signal.SIGINT, signal.SIGTERM):
                try:
                    self._old[s] = signal.signal(s, handler)
                except (ValueError, OSError):
                    pass
        return self

    def __exit__(self, *exc):
        if self.received:
            for h in self._old.values():        # 囲んでいる SigtermAsInterrupt に、もう止められたと伝える
                sg = getattr(h, "__self__", None)
                if isinstance(sg, SigtermAsInterrupt):
                    sg.finished()
        for s, h in self._old.items():
            signal.signal(s, h)
        return False


def stopped_by(e: BaseException) -> str:
    """部分レポートの ``stopped_by`` の値。"""
    if isinstance(e, RunStopped):
        return e.signame
    if isinstance(e, KeyboardInterrupt):
        return "SIGINT"
    return f"error ({type(e).__name__})"
