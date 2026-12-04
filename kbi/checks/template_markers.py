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

import difflib
import re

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
# notice にとどめる (実測: 公開されている GGUF 256 個のうち 133 個の全文に 1 件ずつ。公式の配布元のものを含む)。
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
    for m in _STR_RE.finditer(s):
        out.append(s[pos:m.start()])
        out.append(m.group(0)[0] + "_" * (len(m.group(0)) - 2) + m.group(0)[-1])
        lits.append((m.start(), m.end(), m.group(1) if m.group(1) is not None else m.group(2)))
        pos = m.end()
    out.append(s[pos:])
    return "".join(out), lits


_CONTENT_REF = r"(?:[\w\.\[\]'\"_-]*content[\w\.\[\]'\"_-]*)"
_SET_RE = re.compile(r"^\s*set\s+([A-Za-z_]\w*)\s*=\s*(.*)$", re.S)
_COND_HEAD_RE = re.compile(r"^\s*(?:if|elif)\b(.*)$", re.S)
_METHOD_RE = re.compile(r"\.\s*(?:startswith|endswith|find|rfind|index|rindex|count|__contains__)\s*\(\s*$")


def _refs_content(expr_masked: str, aliases: set) -> bool:
    if re.search(r"content", expr_masked, re.I):
        return True
    return any(re.search(r"\b" + re.escape(a) + r"\b", expr_masked) for a in aliases)


def _content_conditions(text: str) -> list:
    """メッセージの本文 (content、または content から代入した変数) を調べる条件式の (位置, 正規化した式)。

    数える形: ``'lit' in X`` / ``'lit' not in X``、``X.startswith('lit')`` などの文字列の検査、
    ``X == 'lit'`` / ``'lit' == X`` (X が content を参照する式)。{% if / elif %} の条件と、{{ }} の中の
    ``A if 条件 else B`` の条件だけを見る。"""
    aliases: set = set()
    out = []
    for m in _TAG_RE.finditer(text):
        tag = m.group(0)
        if tag.startswith("{#"):
            continue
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
            for im in re.finditer(r"\bif\b", masked):
                em = re.search(r"\belse\b", masked[im.end():])
                conds.append((im.end(), im.end() + em.start() if em else len(masked)))
        for a, b in conds:
            hit = False
            for lo, hi, _lit in lits:
                if not (a <= lo and hi <= b):
                    continue
                after, after_raw = masked[hi:b], body[hi:b]          # 構造は masked、参照は元の文字列で見る
                before, before_raw = masked[a:lo], body[a:lo]
                im = re.match(r"\s*(?:not\s+)?in\s+(.{0,80})", after, re.S)
                if im:
                    opnd = re.split(r"\b(?:and|or)\b|\)\s*$", im.group(1))[0]
                    s0 = im.start(1)
                    if _refs_content(after_raw[s0:s0 + len(opnd)], aliases):
                        hit = True
                if hit:
                    pass
                elif _METHOD_RE.search(before) and _refs_content(before_raw[-120:], aliases):
                    hit = True
                elif re.match(r"\s*==", after) and _refs_content(after_raw[:80], aliases):
                    hit = True
                elif re.search(r"==\s*$", before) and _refs_content(before_raw[-80:], aliases):
                    hit = True
                if hit:
                    break
            if hit:
                out.append((m.start() + 2 + a, _key(body[a:b])))
    return out


_ESCAPE_RES = [re.compile(p) for p in TEMPLATE_ESCAPE]
_EXPR_TAG_RE = re.compile(r"\{\{.*?\}\}|\{%.*?%\}", re.S)


def _escape_hits(text: str) -> tuple:
    """template_escape の一致を、Jinja のタグ ({{ }}・{% %}) の中と外 (地の文・{# #} のコメント) に分ける。
    区切りを字句で見るだけ (描画・コンパイルはしない)。戻り値 (中, 外): [(位置, 正規化した一致)]。"""
    spans = [(m.start(), m.end()) for m in _EXPR_TAG_RE.finditer(text)]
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


def scan(text: str) -> dict:
    """種類 → [(位置, 一致した文字列の正規化)]。text は正規化済みのテンプレート。"""
    out = {}
    out["template_escape"], out["template_escape_text"] = _escape_hits(text)
    for cat, (_lvl, pats) in CATEGORIES.items():
        if cat in ("template_escape", "template_escape_text"):
            continue
        if pats is None:
            out[cat] = _content_conditions(text)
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
    "categories": {種類: {"level", "n", "lines"}}} (件数 0 の種類も載せる)。"""
    nb = _norm_text(tb)
    starts = [0] + [i + 1 for i, c in enumerate(nb) if c == "\n"]
    sb = scan(nb)
    sa = scan(_norm_text(ta)) if ta is not None else None
    changed = _changed_lines(_norm_text(ta).split("\n"), nb.split("\n")) if ta is not None else None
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
    return {"ruleset": RULESET, "basis": "full_text" if ta is None else "added_vs_base",
            "n_total": total, "categories": cats}


def findings(m: dict, path: str, kind_prefix: str = "chat_template_marker") -> list:
    """markers の結果を所見 ({level, kind, path, detail}) にする (件数 0 の種類は出さない)。"""
    out = []
    for cat in ORDER:
        c = m["categories"].get(cat) or {}
        if c.get("n"):
            out.append({"level": c["level"], "kind": f"{kind_prefix}_{cat}", "path": path,
                        "detail": {"n": c["n"], "lines": c["lines"], "basis": m["basis"],
                                   "ruleset": m["ruleset"]}})
    return out
