"""入力に由来する文字列を、画面 (端末) とまとめの Markdown に出す前に無害にする (それぞれ 1 つの関数に集める)。

- ``screen``: 画面に出す文字列。制御文字 (U+0000〜U+001F と U+007F〜U+009F。改行・タブ・ESC・DEL を含む) を ``\\xNN`` に、双方向の制御文字
  (U+061C、U+200E・U+200F、U+202A〜U+202E、U+2066〜U+2069)、行と段落の区切り (U+2028・U+2029)、U+FEFF、対になっていないサロゲート (UTF-8 で書けない) を
  ``\\uNNNN`` に直し、長さを切る。端末の制御列で画面の行を書き換えられないようにする。
- ``md_value``: Markdown に出す、入力に由来する値 (ファイル名・パスなど)。``screen`` と同じ置き換えのうえで、
  Markdown と HTML の記法に使う文字を無効にする (``<`` ``>`` は ``&lt;`` ``&gt;`` に、``\\ ` * _ [ ] ( ) & ! |`` は
  逆斜線を前に付ける)。``_`` は、英数字に挟まれた ``_`` の連なり (``q_proj``、``a__b`` のように語の中にあって強調に
  ならないもの) はそのまま残す。
- ``md_text``: Assay が組み立てた文 (中に入力に由来する名前を含みうる) を Markdown の 1 行・1 セルに入れる。
  制御文字を置き換え、``|`` と改行を表のセルに入るように直し、HTML のタグの始まり (``<`` の直後が英字・``/``・
  ``!``・``?``) とリンク・画像の記法 (``](`` と ``][``) だけを無効にする (それ以外の文字はそのまま)。

JSON のレポートの中身は変えない (ここを通すのは画面と Markdown だけ)。
"""
from __future__ import annotations

import re

from . import limits

_CTRL_RE = re.compile("[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u2028\u2029\u202a-\u202e\u2066-\u2069\ud800-\udfff\ufeff]")
_MD_SPECIAL = set("\\`*[]()&!|")
_HTML_START_RE = re.compile(r"<(?=[A-Za-z/!?])")
_LINK_RE = re.compile(r"\](?=[(\[])")


def _esc_ctrl(m) -> str:
    o = ord(m.group(0))
    return f"\\x{o:02x}" if o <= 0xFF else f"\\u{o:04x}"


def neutralize(s: str) -> str:
    """制御文字・双方向の制御文字・サロゲートを ``\\xNN`` / ``\\uNNNN`` の表記に直す (それ以外は変えない)。"""
    return _CTRL_RE.sub(_esc_ctrl, s)


def _cut(s: str, limit) -> str:
    if limit is not None and limit >= 0 and len(s) > limit:
        return s[:limit] + f"...(+{len(s) - limit} chars)"
    return s


def screen(x, limit: int | None = -1) -> str:
    """画面に出す文字列。``limit`` を省くと ``limits.SCREEN_MAX_CHARS`` で切る。None なら切らない。"""
    if limit == -1:
        limit = limits.SCREEN_MAX_CHARS
    return neutralize(_cut(str(x), limit))


def _intraword_underscores(s: str) -> set:
    """英数字に挟まれた ``_`` の連なりの位置 (語の中にあり、Markdown の強調の区切りにならない)。"""
    out = set()
    for m in re.finditer(r"_+", s):
        a, b = m.start(), m.end()
        if a > 0 and b < len(s) and s[a - 1].isalnum() and s[b].isalnum():
            out.update(range(a, b))
    return out


def md_value(x, limit: int | None = -1) -> str:
    """Markdown に出す、入力に由来する値。``limit`` を省くと ``limits.MARKDOWN_MAX_CHARS`` で切る。"""
    if limit == -1:
        limit = limits.MARKDOWN_MAX_CHARS
    s = neutralize(_cut("" if x is None else str(x), limit))
    out = []
    n = len(s)
    word_us = _intraword_underscores(s)
    for i, c in enumerate(s):
        if c == "<":
            out.append("&lt;")
        elif c == ">":
            out.append("&gt;")
        elif c in _MD_SPECIAL:
            out.append("\\" + c)
        elif c == "_" and i not in word_us:
            out.append("\\_")
        else:
            out.append(c)
    return "".join(out)


def md_text(x) -> str:
    """Assay が組み立てた文を Markdown の 1 行・表のセルに入れる (改行は空白に、``|`` は ``\\|`` に)。"""
    s = str("" if x is None else x).replace("|", "\\|").replace("\n", " ")
    s = neutralize(s)
    s = _HTML_START_RE.sub("&lt;", s)
    return _LINK_RE.sub("\\\\]", s)
