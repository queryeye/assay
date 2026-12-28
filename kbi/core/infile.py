"""信頼できないフォルダのファイルを開く前の確かめと、JSON の設定の読み込み (標準ライブラリだけ)。

名前つきパイプは、開くと書き手が現れるまで止まる。デバイスは読み終わらないことがある。どちらも普通のファイルと同じ名前で
置けるので、開く前に種類を見る (リンクは指す先を見る)。
"""
from __future__ import annotations

import json
import os
import stat

NOT_REGULAR = "not a regular file"
TOO_DEEP = "nested too deeply"
# 名前だけで pickle 形式 (かその可能性がある) とみなす拡張子。中身は開かない
PICKLE_LIKE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")


class InputFileError(ValueError):
    """入力のファイルを読めない (文にパスと理由を書く)。"""


def not_regular(path: str) -> bool:
    """名前つきパイプ・ソケット・デバイスか。無い・調べられないものとフォルダは False (開いたときの例外に任せる)。"""
    try:
        m = os.stat(path).st_mode
    except OSError:
        return False
    return not (stat.S_ISREG(m) or stat.S_ISDIR(m))


def pickle_like(folder: str) -> list:
    """フォルダの直下の、名前が pickle 形式らしいファイル (中身は開かない)。"""
    return [n for n in sorted(os.listdir(folder))
            if n.lower().endswith(PICKLE_LIKE_SUFFIXES) and os.path.isfile(os.path.join(folder, n))]


def load_object(path: str) -> dict:
    """JSON のオブジェクトを読む。普通のファイルでない・JSON として読めない・入れ子が深すぎる・オブジェクトでなければ
    ``InputFileError``。"""
    if not_regular(path):
        raise InputFileError(f"{path}: {NOT_REGULAR}")
    try:
        with open(path, "r", encoding="utf-8") as fh:
            v = json.load(fh)
    except RecursionError:
        raise InputFileError(f"{path}: {TOO_DEEP} to be read as JSON") from None
    except ValueError as e:                     # 壊れた JSON、UTF-8 でない、桁の多すぎる整数
        raise InputFileError(f"{path}: not readable as JSON ({type(e).__name__}: {e})") from None
    if not isinstance(v, dict):
        raise InputFileError(f"{path}: not a JSON object")
    return v
