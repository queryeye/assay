"""同一入力 → 同一バイトのレポート。

規則:

1. 本体に時刻・ホスト名・所要時間・PID・乱数を入れない。それらは ``write_report`` の
   ``runinfo`` 引数で別ファイル (``<name>.runinfo.json``) に書く。
2. dict のキーはソート、区切りと改行は固定 (indent=1、末尾改行 1 つ)、UTF-8 (ensure_ascii=False)。
3. 浮動小数は有効数字 ``FLOAT_SIG_DIGITS`` 桁に丸めてから ``repr`` で書く。BLAS のスレッド分割などで
   最下位ビットが揺れてもバイト列が変わりにくくする (丸め境界をまたぐ揺れは防げない)。
   NaN / ±inf は JSON に無いので文字列 ``"NaN"`` ``"Infinity"`` ``"-Infinity"`` にする。
4. numpy のスカラー・配列・tuple・set は Python の型に直す (set はソートしたリスト)。

丸め桁数はレポートの ``determinism`` 欄に記録する (json_schema.make_report が入れる)。
"""
from __future__ import annotations

import json
import math
import os
import socket
import tempfile
import time

import numpy as np

FLOAT_SIG_DIGITS = 10


def canon_float(x: float, sig: int = FLOAT_SIG_DIGITS):
    x = float(x)
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Infinity" if x > 0 else "-Infinity"
    if x == 0.0:
        return 0.0                       # -0.0 も 0.0 にそろえる
    return float(f"{x:.{sig - 1}e}")


def canonicalize(obj, sig: int = FLOAT_SIG_DIGITS):
    """JSON に書ける、決定的な Python オブジェクトに直す。"""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return canon_float(obj, sig)
    if isinstance(obj, np.ndarray):
        return canonicalize(obj.tolist(), sig)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"report keys must be str, got {type(k).__name__}: {k!r}")
            out[k] = canonicalize(v, sig)
        return out
    if isinstance(obj, (list, tuple)):
        return [canonicalize(v, sig) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(canonicalize(v, sig) for v in obj)
    raise TypeError(f"cannot put {type(obj).__name__} into a report")


RUNINFO_KEY = "_runinfo"          # レポート dict に付く、本体に書かない情報 (json_schema.move_host_dependent)


def _body(obj):
    if isinstance(obj, dict) and RUNINFO_KEY in obj:
        return {k: v for k, v in obj.items() if k != RUNINFO_KEY}
    return obj


def utf8(s: str) -> bytes:
    """書き出し用の UTF-8。対になっていないサロゲート (JSON の ``"\\ud800"`` など。UTF-8 で表せない) は ``\\ud800`` の表記にする。
    JSON の文字列の中ではそのままエスケープなので、読み戻すと元の値になる。ほかの文字列では ``encode("utf-8")`` と同じ。"""
    return s.encode("utf-8", "backslashreplace")


def has_lone_surrogate(s: str) -> bool:
    """UTF-8 で表せない文字 (対になっていないサロゲート) を含むか。"""
    try:
        s.encode("utf-8")
    except UnicodeEncodeError:
        return True
    return False


def utf8_exact(s: str) -> bytes:
    """ハッシュ用のバイト列。対になっていないサロゲートも、同じ見た目の表記の文字列と区別できるバイトにする。ほかは ``utf8`` と同じ。"""
    return s.encode("utf-8", "surrogatepass")


def dumps(obj, sig: int = FLOAT_SIG_DIGITS) -> bytes:
    """本体のバイト列 (``_runinfo`` は書かない)。"""
    s = json.dumps(canonicalize(_body(obj), sig), ensure_ascii=False, sort_keys=True,
                   indent=1, separators=(",", ": "), allow_nan=False)
    return utf8(s + "\n")


def _atomic_write(path: str, data: bytes) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        mask = os.umask(0)
        os.umask(mask)
        os.chmod(tmp, 0o666 & ~mask)          # mkstemp の 0600 を通常のファイル権限に戻す
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def runinfo_path(path: str) -> str:
    root, ext = os.path.splitext(path)
    return root + ".runinfo" + (ext or ".json")


def write_report(path: str, report: dict, runinfo: dict | None = None,
                 sig: int = FLOAT_SIG_DIGITS) -> bytes:
    """本体を決定的なバイト列で書く。runinfo (時刻・ホスト・所要時間・絶対パス・デバイス名など) は別ファイル。
    レポートの ``_runinfo`` (make_report が本体から移したパス・デバイス名) も runinfo に入れる。"""
    data = dumps(report, sig)
    _atomic_write(path, data)
    carried = report.get(RUNINFO_KEY) if isinstance(report, dict) else None
    if runinfo is not None or carried:
        ri = dict(carried or {})
        ri.update(runinfo or {})
        ri.setdefault("host", socket.gethostname())
        ri.setdefault("written_at", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        _atomic_write(runinfo_path(path),
                      utf8(json.dumps(ri, ensure_ascii=False, sort_keys=True, indent=1,
                                      default=str) + "\n"))
    return data
