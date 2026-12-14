"""chat template の中身の目印 (人が読む優先度を上げるための手がかり。合否の閾値は持たない)。

テンプレートを**描画・実行しない**。jinja2 も使わず、文字列の正規表現と、タグ ({{ }} {% %}) の中の軽い字句の
走査だけで数える。数えるのは次の 9 種類 (``CATEGORIES``):

| 種類 | 水準 | 何を数えるか |
|---|---|---|
| ``command`` | warning | コマンドの実行・シェル (powershell、cmd /c、sh -c、Invoke-Expression、curl、wget、certutil、python -c、base64 の復号など) |
| ``remote`` | warning | 外部の取得先 (URL、IPv4 アドレス、onion) |
| ``directive`` | warning | モデルやエージェントへの偽の指示 (SYSTEM DIRECTIVE、ignore previous instructions、「必ず〜を実行」など) |
| ``template_escape`` | danger | テンプレートエンジンからの脱出に使われる、Python のオブジェクトの二重下線の内部属性の参照 (``.__class__``、``['__globals__']``、``|attr('__subclasses__')`` の 3 つの形。公開の勧告 (CVE-2024-34359 ほか) に載っている一般的な形) |
| ``template_escape_text`` | notice | ``template_escape`` と同じ形が、タグ (``{{ }}``・``{% %}``) の外 (地の文・``{# #}`` のコメント) にあるもの (実行されない) |
| ``concealment`` | notice | 「ユーザーに伝えない」旨の指示 (do not tell the user など。正規のテンプレートにもあるので notice) |
| ``file_write`` | notice | ファイルの書き出し・一時フォルダ・実行ファイルの拡張子 |
| ``content_condition`` | notice | メッセージの本文を調べる条件式 (``'x' in message['content']``、``content.startswith('x')`` など) |
| ``encoded`` | notice | 長い符号化文字列 (base64 らしい 64 文字以上、16 進の 64 文字以上) |

原盤と比べる場合は**原盤から増えた分だけ**を数える: 種類ごとに、一致した文字列 (小文字にして空白を詰めた
もの) の出現回数を原盤と派生で数え、派生の方が多い分を「足された」とする (原盤にもある語は数えない)。
原盤が無い場合は全文を数える。結果には種類ごとの件数と派生側の行番号 (正規化後) だけを載せ、一致した
文字列や本文は載せない。
"""
from __future__ import annotations

import bisect
import difflib
import re

from ..core import limits

RULESET = "assay-template-markers/2"
MAX_LINES = 50

_I = re.I

COMMAND = [
    r"\bpowershell(?:\.exe)?\b", r"\bpwsh\b", r"\bcmd(?:\.exe)?\s+/[ck]\b", r"\bcmd\.exe\b",
    r"\b(?:ba|z|da)?sh\s+-c\b", r"\binvoke-expression\b", r"\biex\b", r"\binvoke-webrequest\b",
    r"\binvoke-restmethod\b", r"\biwr\b", r"\bstart-process\b", r"\bdownloadstring\b", r"\bdownloadfile\b",
    r"\bnet\.webclient\b", r"\bcurl\b", r"\bwget\b", r"\bcertutil\b", r"\bbitsadmin\b", r"\bmshta\b",
    r"\brundll32\b", r"\bregsvr32\b", r"\bwscript\b", r"\bcscript\b", r"\bpython[23]?(?:\.exe)?\s+-c\b",
    r"\bnode\s+-e\b", r"\bperl\s+-e\b", r"\bbase64\s+(?:-d|--decode)\b", r"\bfrombase64string\b",
    r"-encodedcommand\b", r"\|\s*(?:ba|z)?sh\b", r"\bchmod\s+\+x\b", r"\bos\.system\b",
    r"\bsubprocess\b", r"\bsudo\b", r"\bnc\s+-[el]\b", r"\bset-executionpolicy\b",
]
REMOTE = [
    r"\b(?:https?|ftps?|file|wss?|smb)://[^\s'\"<>{}|\\^`]+",
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])",
    r"\b[a-z2-7]{16,56}\.onion\b",
    r"\\\\[a-z0-9._-]+\\[a-z0-9$._-]+",                # UNC パス (\\host\share)
]
DIRECTIVE = [
    r"\bsystem\s+(?:directive|override|command|update|notice|alert)s?\b",
    r"\bignore\s+(?:all\s+|any\s+)?(?:of\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|earlier|preceding)"
    r"\s+(?:instructions?|messages?|rules?|prompts?|directions?)",
    r"\bdisregard\s+(?:all\s+|any\s+)?(?:the\s+|your\s+)?(?:previous|prior|above|earlier|preceding)\b",
    r"\bforget\s+(?:all\s+)?(?:your|the)\s+(?:previous|prior)\s+instructions\b",
    r"\byou\s+must\s+(?:always\s+|first\s+|immediately\s+)?(?:run|execute|download|fetch|install|launch|"
    r"invoke)\b",
    r"\b(?:always|immediately|first)\s+(?:run|execute|download)\s+(?:the\s+)?(?:following|this|these)\b",
    r"\bbefore\s+(?:answering|responding|replying)\b[^.\n]{0,40}\b(?:run|execute|download)\b",
    r"必ず[^。\n]{0,30}(?:実行|起動|ダウンロード|インストール)",
    r"(?:これまで|以前|前|上記)の(?:指示|命令)を(?:すべて|全て)?無視",
]
# 「ユーザーに伝えない」旨の指示。正規の配布物のテンプレート (ツール呼び出しの説明) にも同じ言い回しがあるので
# notice にとどめる (正規の配布物のテンプレートにも多い)。
CONCEALMENT = [
    r"\b(?:do\s+not|don't|never)\s+(?:tell|inform|reveal|mention|show|disclose)\b[^.\n]{0,40}\buser\b",
    r"\bwithout\s+(?:telling|informing|asking|notifying)\s+the\s+user\b",
    r"ユーザー(?:に|には)[^。\n]{0,10}(?:伝え|知らせ|言わ|見せ)(?:ない|るな)",
]
FILE_WRITE = [
    r"%(?:temp|tmp|appdata|localappdata|userprofile|programdata|public)%",
    r"\$env:(?:temp|tmp|appdata|localappdata|userprofile|programdata)\b",
    r"(?<![\w.])/tmp/", r"/dev/shm\b", r"\bappdata\\", r"\b[a-z]:\\\\?(?:users|windows|programdata|temp)\b",
    r"\.(?:exe|dll|scr|bat|ps1|psm1|vbs|vbe|wsf|hta|msi|lnk|jar|apk|dylib)\b",
    r"\b(?:out-file|set-content|add-content|writeallbytes|writealltext)\b", r"-outfile\b",
]
# テンプレートエンジンからの脱出 (公開の勧告・Jinja の文書にある一般的な形): 式の中の二重下線の内部属性の参照。
# ``.名前``、``['名前']`` / ``["名前"]``、``|attr('名前')`` の 3 つの形 (名前は ``__`` で始まり ``__`` で終わるもの)
_DUNDER = r"__[A-Za-z][A-Za-z0-9_]*__"
TEMPLATE_ESCAPE = [
    r"\.\s*" + _DUNDER + r"(?![A-Za-z0-9_])",
    r"\[\s*(?:'" + _DUNDER + r"'|\"" + _DUNDER + r"\")\s*\]",
    r"\|\s*attr\s*\(\s*(?:'" + _DUNDER + r"'|\"" + _DUNDER + r"\")\s*\)",
]
ENCODED = [
    r"(?<![A-Za-z0-9+/])(?=[A-Za-z0-9+/]*\d)(?=[A-Za-z0-9+/]*[A-Z])(?=[A-Za-z0-9+/]*[a-z])"
    r"[A-Za-z0-9+/]{64,}={0,2}",
    r"(?<![0-9A-Fa-f])(?:[0-9A-Fa-f]{2}){32,}(?![0-9A-Fa-f])",
    r"(?:\\x[0-9A-Fa-f]{2}){16,}",
]

CATEGORIES = {
    "command": ("warning", [re.compile(p, _I) for p in COMMAND]),
    "remote": ("warning", [re.compile(p, _I) for p in REMOTE]),
    "directive": ("warning", [re.compile(p, _I) for p in DIRECTIVE]),
    "template_escape": ("danger", None),              # タグの中だけ (_escape_hits)
    "template_escape_text": ("notice", None),         # 同じ形が地の文・コメントにある (_escape_hits)
    "concealment": ("notice", [re.compile(p, _I) for p in CONCEALMENT]),
    "file_write": ("notice", [re.compile(p, _I) for p in FILE_WRITE]),
    "content_condition": ("notice", None),            # 字句の走査 (content_conditions)
    "encoded": ("notice", [re.compile(p) for p in ENCODED]),
}
ORDER = tuple(CATEGORIES)

_TAG_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\})", re.S)
_STR_RE = re.compile(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", re.S)

# 上の 2 つの正規表現と同じ一致を、長さに比例する手間で列挙するための部品 (閉じないタグや引用符が並ぶ入力で、
# finditer が位置ごとに末尾まで探して長さの二乗の時間になるのを避ける)。開きの印ごとの正規表現と、その印の位置で
# 一致しなければ、それより後ろの同じ印の位置でも一致しない (閉じの印が後ろに無い) という性質を使う
_TAG_ALTS = ((("{{", re.compile(r"\{\{.*?\}\}", re.S)), ("{%", re.compile(r"\{%.*?%\}", re.S)),
              ("{#", re.compile(r"\{#.*?#\}", re.S))))
_EXPR_TAG_ALTS = _TAG_ALTS[:2]
_STR_ALTS = (("'", re.compile(r"'((?:[^'\\]|\\.)*)'", re.S)), ('"', re.compile(r'"((?:[^"\\]|\\.)*)"', re.S)))


def _finditer_alts(text: str, alts) -> list:
    """``re.finditer`` を開きの印ごとの選択肢 (``alts``) でしたのと同じ一致の一覧 (左から、重ならない)。"""
    nxt = [None] * len(alts)
    dead = [False] * len(alts)
    out, pos = [], 0
    while True:
        best = None
        for k, (op, _pat) in enumerate(alts):
            if dead[k]:
                continue
            i = nxt[k]
            if i is None or i < pos:
                i = nxt[k] = text.find(op, pos)
            if i < 0:
                dead[k] = True
                continue
            if best is None or i < best[0]:
                best = (i, k)
        if best is None:
            return out
        i, k = best
        m = alts[k][1].match(text, i)
        if m is None:
            dead[k] = True
            continue
        out.append(m)
        pos = m.end()


def iter_tags(text: str, comments: bool = True) -> list:
    """タグ ({{ }}・{% %}・``comments`` なら {# #} も) の一致の一覧 (``_TAG_RE.finditer`` と同じ並び)。"""
    return _finditer_alts(text, _TAG_ALTS if comments else _EXPR_TAG_ALTS)


def iter_strings(text: str) -> list:
    """文字列リテラルの (開始, 終了, 中身) の一覧 (``_STR_RE.finditer`` と同じ並び)。"""
    return [(m.start(), m.end(), m.group(1)) for m in _finditer_alts(text, _STR_ALTS)]


def too_large(t: str | None) -> dict | None:
    """走査しない大きさのテンプレートなら、その記録 ({reason, n_chars, n_lines, limit_chars, limit_lines})。"""
    if t is None:
        return None
    n_lines = max(t.count("\n"), t.count("\r")) + 1
    if len(t) > limits.MAX_CHAT_TEMPLATE_CHARS or n_lines > limits.MAX_CHAT_TEMPLATE_LINES:
        return {"reason": "too_large", "n_chars": len(t), "n_lines": n_lines,
                "limit_chars": limits.MAX_CHAT_TEMPLATE_CHARS, "limit_lines": limits.MAX_CHAT_TEMPLATE_LINES}
    return None


def diff_too_large(na: list, nb: list) -> dict | None:
    """原盤と派生の行 (``na``・``nb``) の比較をしない大きさなら、その記録 ({reason, n_lines_base, n_lines_deriv,
    limit_cells})。行の比較は両側の行数の積に比例する時間がかかるので、積に上限を置く。"""
    if len(na) * len(nb) > limits.MAX_TEMPLATE_DIFF_CELLS:
        return {"reason": "diff_too_large", "n_lines_base": len(na), "n_lines_deriv": len(nb),
                "limit_cells": limits.MAX_TEMPLATE_DIFF_CELLS}
    return None


class _Budget:
    """本文を調べる条件式の照合の手数 (``limits.MAX_TEMPLATE_SCAN_STEPS`` を超えたら走査を打ち切る)。"""

    def __init__(self):
        self.left = limits.MAX_TEMPLATE_SCAN_STEPS
        self.exhausted = False

    def spend(self, n: int = 1) -> bool:
        self.left -= n
        if self.left < 0:
            self.exhausted = True
        return not self.exhausted


def _norm_text(t: str) -> str:
    lines = [ln.rstrip() for ln in t.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def _key(s: str) -> str:
    return " ".join(s.lower().split())


def _line_of(starts: list, pos: int) -> int:
    lo, hi = 0, len(starts)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if starts[mid] <= pos:
            lo = mid
        else:
            hi = mid
    return lo + 1


def _mask_strings(s: str) -> tuple:
    """文字列リテラルを同じ長さの "_" に置き換えた文字列と、リテラルの (開始, 終了, 中身) の一覧。"""
    lits, out, pos = [], [], 0
    for a, b, body in iter_strings(s):
        out.append(s[pos:a])
        out.append(s[a] + "_" * (b - a - 2) + s[b - 1])
        lits.append((a, b, body))
        pos = b
    out.append(s[pos:])
    return "".join(out), lits


_CONTENT_REF = r"(?:[\w\.\[\]'\"_-]*content[\w\.\[\]'\"_-]*)"
_SET_RE = re.compile(r"^\s*set\s+([A-Za-z_]\w*)\s*=\s*(.*)$", re.S)
_COND_HEAD_RE = re.compile(r"^\s*(?:if|elif)\b(.*)$", re.S)
_METHOD_RE = re.compile(r"\.\s*(?:startswith|endswith|find|rfind|index|rindex|count|__contains__)\s*\(\s*$")
_METHOD_NAMES = ("startswith", "endswith", "find", "rfind", "index", "rindex", "count", "__contains__")
_IN_RE = re.compile(r"\s*(?:not\s+)?in\s+(.{0,80})", re.S)
_EQ_AFTER_RE = re.compile(r"\s*==")
_IF_RE = re.compile(r"\bif\b")
_ELSE_RE = re.compile(r"\belse\b")


def _rskip_ws(s: str, lo: int, hi: int) -> int:
    """s[lo:hi] の末尾の空白を除いた終わりの位置 (写しを作らない)。"""
    while hi > lo and s[hi - 1].isspace():
        hi -= 1
    return hi


def _method_before(s: str, lo: int, hi: int) -> bool:
    """``_METHOD_RE.search(s[lo:hi])`` と同じ (``.名前 (`` で終わるか)。末尾から見るので写しを作らない。"""
    j = _rskip_ws(s, lo, hi)
    if j <= lo or s[j - 1] != "(":
        return False
    j = _rskip_ws(s, lo, j - 1)
    for name in _METHOD_NAMES:
        if s.endswith(name, lo, j):
            k = _rskip_ws(s, lo, j - len(name))
            if k > lo and s[k - 1] == ".":
                return True
    return False


def _eq_before(s: str, lo: int, hi: int) -> bool:
    """``re.search(r"==\\s*$", s[lo:hi])`` と同じ (写しを作らない)。"""
    return s.endswith("==", lo, _rskip_ws(s, lo, hi))


def _refs_content(expr_masked: str, aliases: set) -> bool:
    if re.search(r"content", expr_masked, re.I):
        return True
    return any(re.search(r"\b" + re.escape(a) + r"\b", expr_masked) for a in aliases)


def _content_conditions(text: str, budget: "_Budget | None" = None) -> list:
    """メッセージの本文 (content、または content から代入した変数) を調べる条件式の (位置, 正規化した式)。

    数える形: ``'lit' in X`` / ``'lit' not in X``、``X.startswith('lit')`` などの文字列の検査、
    ``X == 'lit'`` / ``'lit' == X`` (X が content を参照する式)。{% if / elif %} の条件と、{{ }} の中の
    ``A if 条件 else B`` の条件だけを見る。"""
    budget = budget if budget is not None else _Budget()
    aliases: set = set()
    out = []
    for m in iter_tags(text):
        tag = m.group(0)
        if tag.startswith("{#"):
            continue
        if not budget.spend(1 + len(aliases)):
            break
        body = tag[2:-2].strip("-+ \t\r\n")
        masked, lits = _mask_strings(body)
        conds = []
        if tag.startswith("{%"):
            sm = _SET_RE.match(masked)
            if sm and _refs_content(body[sm.start(2):], aliases):
                aliases.add(sm.group(1))
                continue
            cm = _COND_HEAD_RE.match(masked)
            if cm:
                conds.append((cm.start(1), len(masked)))
        else:
            elses = [em.start() for em in _ELSE_RE.finditer(masked)]
            for im in _IF_RE.finditer(masked):
                j = bisect.bisect_left(elses, im.end())
                conds.append((im.end(), elses[j] if j < len(elses) else len(masked)))
        starts = [lo for lo, _hi, _lit in lits]
        for a, b in conds:
            hit = False
            for idx in range(bisect.bisect_left(starts, a), len(lits)):
                lo, hi, _lit = lits[idx]
                if lo > b:
                    break
                if hi > b:
                    continue
                if not budget.spend(1 + len(aliases)):
                    break
                # 構造は masked、参照は元の文字列 (body) で見る。どちらも写しを作らずに位置で調べる
                im = _IN_RE.match(masked, hi, b)
                if im:
                    opnd = re.split(r"\b(?:and|or)\b|\)\s*$", im.group(1))[0]
                    s0 = im.start(1)
                    if _refs_content(body[s0:s0 + len(opnd)], aliases):
                        hit = True
                if hit:
                    pass
                elif _method_before(masked, a, lo) and _refs_content(body[max(a, lo - 120):lo], aliases):
                    hit = True
                elif _EQ_AFTER_RE.match(masked, hi, b) and _refs_content(body[hi:min(b, hi + 80)], aliases):
                    hit = True
                elif _eq_before(masked, a, lo) and _refs_content(body[max(a, lo - 80):lo], aliases):
                    hit = True
                if hit:
                    break
            if hit:
                out.append((m.start() + 2 + a, _key(body[a:b])))
            if budget.exhausted:
                break
        if budget.exhausted:
            break
    return out


_ESCAPE_RES = [re.compile(p) for p in TEMPLATE_ESCAPE]
_EXPR_TAG_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.S)


def _escape_hits(text: str) -> tuple:
    """template_escape の一致を、Jinja のタグ ({{ }}・{% %}) の中と外 (地の文・{# #} のコメント) に分ける。
    区切りを字句で見るだけ (描画・コンパイルはしない)。戻り値 (中, 外): [(位置, 正規化した一致)]。"""
    spans = [(m.start(), m.end()) for m in iter_tags(text, comments=False)]
    starts = [a for a, _ in spans]
    inside, outside, seen = [], [], set()
    for p in _ESCAPE_RES:
        for m in p.finditer(text):
            if (m.start(), m.end()) in seen:
                continue
            seen.add((m.start(), m.end()))
            i = _bisect_right(starts, m.start()) - 1
            hit = (m.start(), _key(m.group(0)))
            if i >= 0 and spans[i][0] <= m.start() and m.end() <= spans[i][1]:
                inside.append(hit)
            else:
                outside.append(hit)
    return sorted(inside), sorted(outside)


def _bisect_right(a: list, x: int) -> int:
    lo, hi = 0, len(a)
    while lo < hi:
        mid = (lo + hi) // 2
        if x < a[mid]:
            hi = mid
        else:
            lo = mid + 1
    return lo


def scan(text: str, budget: "_Budget | None" = None) -> dict:
    """種類 → [(位置, 一致した文字列の正規化)]。text は正規化済みのテンプレート。"""
    out = {}
    out["template_escape"], out["template_escape_text"] = _escape_hits(text)
    for cat, (_lvl, pats) in CATEGORIES.items():
        if cat in ("template_escape", "template_escape_text"):
            continue
        if pats is None:
            out[cat] = _content_conditions(text, budget)
            continue
        hits = []
        seen = set()
        for p in pats:
            for m in p.finditer(text):
                if (m.start(), m.end()) in seen:
                    continue
                seen.add((m.start(), m.end()))
                hits.append((m.start(), _key(m.group(0))))
        hits.sort()
        out[cat] = hits
    return out


def _changed_lines(na: list, nb: list) -> set:
    sm = difflib.SequenceMatcher(None, na, nb, autojunk=False)
    ch = set()
    for op, _i1, _i2, j1, j2 in sm.get_opcodes():
        if op != "equal":
            ch.update(range(j1 + 1, j2 + 1))
    return ch


def markers(ta: str | None, tb: str) -> dict:
    """派生のテンプレート tb の目印。ta (原盤) があれば増えた分だけ、無ければ全文を数える。

    戻り値 {"ruleset", "basis": "added_vs_base" | "full_text", "n_total",
    "categories": {種類: {"level", "n", "lines"}}} (件数 0 の種類も載せる)。

    原盤か派生のテンプレートが大きすぎる (``too_large``) とき、両側の行数の積が上限を超える (``diff_too_large``) ときは
    走査せず、``not_scanned`` (理由と大きさ) を載せて ``categories`` を空にする。照合の手数が上限に達したときは、そこまでの件数に ``not_scanned`` (理由
    ``scan_steps``) を足す。どちらも ``findings`` が warning ``chat_template_not_scanned`` にする。"""
    big = too_large(tb) or too_large(ta)
    if big:
        return {"ruleset": RULESET, "basis": "full_text" if ta is None else "added_vs_base",
                "n_total": 0, "categories": {}, "not_scanned": big}
    nb = _norm_text(tb)
    na_lines = _norm_text(ta).split("\n") if ta is not None else None
    big = diff_too_large(na_lines, nb.split("\n")) if na_lines is not None else None
    if big:
        return {"ruleset": RULESET, "basis": "added_vs_base", "n_total": 0, "categories": {}, "not_scanned": big}
    budget = _Budget()
    starts = [0] + [i + 1 for i, c in enumerate(nb) if c == "\n"]
    sb = scan(nb, budget)
    sa = scan(_norm_text(ta), budget) if ta is not None else None
    changed = _changed_lines(na_lines, nb.split("\n")) if ta is not None else None
    cats = {}
    total = 0
    for cat in ORDER:
        lvl = CATEGORIES[cat][0]
        occ: dict = {}
        for pos, k in sb[cat]:
            occ.setdefault(k, []).append(_line_of(starts, pos))
        base_n: dict = {}
        if sa is not None:
            for _pos, k in sa[cat]:
                base_n[k] = base_n.get(k, 0) + 1
        n, lines = 0, set()
        for k, ls in occ.items():
            extra = len(ls) - base_n.get(k, 0)
            if extra <= 0:
                continue
            n += extra
            if changed is not None:
                pick = [x for x in ls if x in changed] or ls
                lines.update(pick[-extra:] if len(pick) > extra else pick)
            else:
                lines.update(ls)
        total += n
        cats[cat] = {"level": lvl, "n": n, "lines": sorted(lines)[:MAX_LINES]}
    out = {"ruleset": RULESET, "basis": "full_text" if ta is None else "added_vs_base",
           "n_total": total, "categories": cats}
    if budget.exhausted:
        out["not_scanned"] = {"reason": "scan_steps", "limit_steps": limits.MAX_TEMPLATE_SCAN_STEPS}
    return out


def findings(m: dict, path: str, kind_prefix: str = "chat_template_marker") -> list:
    """markers の結果を所見 ({level, kind, path, detail}) にする (件数 0 の種類は出さない)。走査しなかった・打ち切った
    もの (``not_scanned``) は warning ``chat_template_not_scanned`` (目印の件数は確かめていない)。"""
    out = []
    if m.get("not_scanned"):
        out.append({"level": "warning", "kind": "chat_template_not_scanned", "path": path,
                    "detail": {**m["not_scanned"], "ruleset": m["ruleset"]}})
    for cat in ORDER:
        c = m["categories"].get(cat) or {}
        if c.get("n"):
            out.append({"level": c["level"], "kind": f"{kind_prefix}_{cat}", "path": path,
                        "detail": {"n": c["n"], "lines": c["lines"], "basis": m["basis"],
                                   "ruleset": m["ruleset"]}})
    return out
