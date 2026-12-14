"""実行環境の記録。

同じモデルの対でも、ホスト・CPU・ライブラリの版・スレッド数が違えば分布の比較の値は少しずつ変わる。それらの記録が
無いと、2 つの実行の値が合わないときに原因を確定できない。そこで、モデルを実行するバックエンドの runinfo に実行環境を
残す。2 つの実行の記録を比べるときは、``differences`` で環境の違いを列挙できる。

ホスト名や CPU の型はホストに依存する情報なので、レポート本体ではなく runinfo (別ファイル) にだけ書く。
"""
from __future__ import annotations

import os
import platform
import socket

# 2 つの実行の記録を比べるときに一致を確かめるキー (同一ホスト・同一 dtype・同一デバイスでの再実行が前提)
MATCH_KEYS = ("host", "cpu_model", "torch", "transformers", "numpy", "torch_num_threads")


def cpu_model() -> str | None:
    """/proc/cpuinfo の最初の ``model name`` (Linux)。無ければ platform.processor()。"""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def collect() -> dict:
    """実行環境 (torch・transformers は入っていれば)。"""
    out = {"host": socket.gethostname(), "cpu_model": cpu_model(), "logical_cpus": os.cpu_count(),
           "python": platform.python_version(), "numpy": None, "torch": None, "transformers": None,
           "torch_num_threads": None}
    try:
        import numpy
        out["numpy"] = numpy.__version__
    except ImportError:          # pragma: no cover
        pass
    try:
        import torch
        out["torch"] = torch.__version__
        out["torch_num_threads"] = int(torch.get_num_threads())
    except ImportError:
        pass
    try:
        import transformers
        out["transformers"] = transformers.__version__
    except ImportError:
        pass
    return out


def differences(expected: dict | None, actual: dict | None, keys=MATCH_KEYS) -> list:
    """一致しないキーの一覧 ([{key, expected, actual}])。どちらかが無い、または値が None も不一致 (不明は一致と
    みなさない)。"""
    diffs = []
    for k in keys:
        e = (expected or {}).get(k)
        a = (actual or {}).get(k)
        if e is None or a is None or e != a:
            diffs.append({"key": k, "expected": e, "actual": a})
    return diffs
