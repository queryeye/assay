"""同梱の Python (``*.py``) の中身の静的な点検 (2026-11-29)。

**実行も import もしない。** ``ast.parse`` で構文木を読むだけ (構文木を作るだけで、コードは評価されない)。読めない
(構文エラー・文字コード・大きすぎる) ときは字句の走査 (文字列の中の URL・IP アドレスの件数) だけ行う。

数えるもの (公開の事故報告で繰り返し挙がる一般的な形だけ):

- 危険なモジュールの import (pickle の検査の ``files.DANGEROUS_MODULES`` に、ネットワーク・プロセス起動・動的実行・
  ネイティブ呼び出しの標準ライブラリなどを足したもの。接頭辞で照合する)。
- 呼び出し: 動的実行 (``exec``・``eval``・``compile``・``__import__``・``importlib.import_module``)、プロセス起動
  (``os.system``・``os.popen``・``os.exec*``・``os.spawn*``・``subprocess.*``・``pty.spawn``)、ネットワーク (``socket.*``・
  ``urllib.request.*``・``http.client.*``・``requests.*`` ほか)、ネイティブ呼び出し (``ctypes.*``)。``import x as y`` /
  ``from x import y`` の別名は解決する。
- 上の呼び出しのうち、**import されたときに走る所** (モジュールのトップレベルと、クラスの本体の直下。関数・メソッドの
  中と ``if __name__ == "__main__":`` の中は除く) にあるもの。別に数える。
- import を件数に数えるのはネットワーク・プロセス起動・ネイティブ呼び出し・動的実行と読み込みのモジュール
  (``RISKY_IMPORT_MODULES``) だけ。os・sys・pathlib などの import は参考の欄 (``modules_reference``) に回す。
- ``base64`` を使い、かつ動的実行を呼ぶファイル (``base64_with_dynamic_exec``)。
- 文字列リテラルの中の URL・生の IPv4 アドレスの件数。

結果には種類ごとの件数と、既知の一覧の中のモジュール名・関数名だけを載せる。本文・一致した行・一覧に無い名前は載せない。
"""
from __future__ import annotations

import ast
import re
import warnings

from ..core import limits

MAX_BYTES = limits.MAX_CODE_PARSE_BYTES   # これより大きいファイルは構文木を作らず、先頭のこの大きさだけ字句の走査をする

# import を数えるモジュール (pickle の DANGEROUS_MODULES に足すもの)
EXTRA_IMPORT_MODULES = {"urllib.request", "http.client", "requests", "urllib3", "httpx", "aiohttp", "ctypes",
                        "importlib", "socket", "subprocess", "base64", "paramiko", "ftplib", "telnetlib", "smtplib",
                        "pty", "cffi", "winreg", "_winapi", "mmap"}
DYNAMIC_EXEC = {"exec", "eval", "compile", "__import__", "builtins.exec", "builtins.eval", "builtins.compile",
                "builtins.__import__", "importlib.import_module", "importlib.__import__"}
PROCESS_PREFIX = ("subprocess.", "pty.spawn", "os.system", "os.popen", "os.exec", "os.spawn", "os.fork",
                  "os.posix_spawn", "posix.system", "commands.")
NETWORK_PREFIX = ("socket.", "urllib.request.", "urllib.urlopen", "urllib2.", "http.client.", "requests.",
                  "urllib3.", "httpx.", "aiohttp.", "ftplib.", "smtplib.", "telnetlib.", "paramiko.", "xmlrpc.client.",
                  "socketserver.")
NATIVE_PREFIX = ("ctypes.", "cffi.", "_ctypes.")
# import を件数に数えるモジュール (2026-11-29 の調整): ネットワーク・プロセス起動・ネイティブ呼び出し・動的実行と読み込みに
# 関わるものだけ。DANGEROUS_MODULES のうちこれ以外 (os・sys・pathlib・shutil・io・logging・functools・inspect・glob・types・
# gc など、どのコードにも普通にあるもの) の import は件数に数えず、参考の欄 (``modules_reference``) に回す。
# 呼び出し (os.system など) は import の扱いに関係なく数える
RISKY_IMPORT_MODULES = {
    # ネットワーク
    "socket", "socketserver", "ssl", "urllib.request", "urllib2", "urllib3", "http.client", "httplib", "requests",
    "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib", "paramiko", "xmlrpc", "webbrowser",
    # プロセス起動
    "subprocess", "_posixsubprocess", "pty", "commands",
    # ネイティブ呼び出し
    "ctypes", "_ctypes", "cffi",
    # 動的実行・読み込み
    "importlib", "imp", "zipimport", "runpy", "marshal", "pickle", "_pickle", "cPickle", "dill", "cloudpickle",
    "code", "codeop",
}
KINDS = ("dangerous_import", "dynamic_exec", "process", "network", "native", "base64_with_dynamic_exec",
         "url_in_string", "ip_in_string")
TOPLEVEL_KINDS = ("dynamic_exec", "process", "network")      # トップレベルにあれば code_file_toplevel_execution
LITERAL_KINDS = ("url_in_string", "ip_in_string")           # これだけなら code_file_url_literal (notice)

_URL_RE = re.compile(r"\b(?:https?|ftps?|wss?)://[^\s'\"<>]+", re.I)
_IP_RE = re.compile(r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])")


def _module_listed(mod: str, listed) -> str | None:
    """mod が一覧のどれか (そのものか下位モジュール) なら一覧の名前 (いちばん長く一致したもの)。"""
    best = None
    for m in listed:
        if mod == m or mod.startswith(m + "."):
            if best is None or len(m) > len(best):
                best = m
    return best


def _dotted(node) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _call_kind(q: str):
    """(種類, 載せる名前)。載せる名前は一覧の名前 (接頭辞の一覧なら接頭辞) で、ファイルの中の名前そのものではない。"""
    if q in DYNAMIC_EXEC:
        return "dynamic_exec", q
    for kind, prefixes in (("process", PROCESS_PREFIX), ("network", NETWORK_PREFIX), ("native", NATIVE_PREFIX)):
        for pre in prefixes:
            if q.startswith(pre):
                return kind, pre.rstrip(".") + ("*" if pre.endswith(".") or q != pre else "")
    return None, None


def _lexical(text: str) -> dict:
    return {"url_in_string": len(_URL_RE.findall(text)), "ip_in_string": len(_IP_RE.findall(text))}


def _is_main_guard(node) -> bool:
    t = getattr(node, "test", None)
    return (isinstance(node, ast.If) and isinstance(t, ast.Compare) and isinstance(t.left, ast.Name)
            and t.left.id == "__name__" and len(t.comparators) == 1
            and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value == "__main__")


def scan_source(data: bytes, dangerous_modules) -> dict:
    """Python のソースのバイト列を点検する。戻り値:
    {"parsed": bool, "reason": 読めない理由 | None, "counts": {種類: 件数}, "toplevel": {種類: 件数},
    "modules": {一覧のモジュール名: 件数}, "calls": {一覧の関数名: 件数}}。"""
    out = {"parsed": False, "reason": None, "counts": {}, "toplevel": {}, "modules": {}, "calls": {}}
    truncated = len(data) > MAX_BYTES
    try:
        text = data[:MAX_BYTES].decode("utf-8")
    except UnicodeDecodeError:
        out["reason"] = "not_utf8"
        text = data[:MAX_BYTES].decode("utf-8", errors="replace")
    if truncated:
        out["reason"] = "too_large"
    tree = None
    if out["reason"] is None:
        try:
            with warnings.catch_warnings():          # 不正なエスケープなどの SyntaxWarning を標準エラーに出さない
                warnings.simplefilter("ignore")
                tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
            out["reason"] = "syntax_error" if isinstance(e, SyntaxError) else type(e).__name__
    counts: dict = {}
    toplevel: dict = {}
    modules: dict = {}
    calls: dict = {}

    def add(d, k, n=1):
        if n:
            d[k] = d.get(k, 0) + n

    if tree is None:
        for k, n in _lexical(text).items():
            add(counts, k, n)
        out["counts"] = counts
        return out
    listed = set(dangerous_modules) | EXTRA_IMPORT_MODULES
    reference: dict = {}
    alias: dict = {}
    uses_b64 = False
    # 別名 (import x as y / from x import y) を先に集める (どこにあっても同じ名前として解決する)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                alias[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for a in node.names:
                alias[a.asname or a.name] = f"{node.module}.{a.name}"
    def _count_import(name):
        risky = _module_listed(name, RISKY_IMPORT_MODULES)
        if risky:
            add(counts, "dangerous_import")
            add(modules, risky)
            return
        m = _module_listed(name, listed)
        if m:
            add(reference, m)            # どのコードにも普通にある標準ライブラリなど: 件数に数えない

    # 構文木をたどる (再帰しない。トップレベルかどうかを持ち回る)
    stack = [(n, True) for n in reversed(tree.body)]
    while stack:
        node, top = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            child_top = False            # 関数の本体は呼ばれるまで走らない (クラスの本体の直下は import のときに走る)
        elif top and _is_main_guard(node):
            child_top = False
        else:
            child_top = top
        if isinstance(node, ast.Import):
            for a in node.names:
                _count_import(a.name)
                if a.name == "base64" or a.name.startswith("base64."):
                    uses_b64 = True
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            _count_import(node.module)
            if node.module == "base64":
                uses_b64 = True
        elif isinstance(node, ast.Call):
            d = _dotted(node.func)
            if d:
                head, _, rest = d.partition(".")
                q = alias.get(head, head) + ("." + rest if rest else "")
                kind, label = _call_kind(q)
                if kind:
                    add(counts, kind)
                    add(calls, label)
                    if top:
                        add(toplevel, kind)
                if q.startswith("base64."):
                    uses_b64 = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for k, n in _lexical(node.value).items():
                add(counts, k, n)
        for ch in reversed(list(ast.iter_child_nodes(node))):
            stack.append((ch, child_top))
    if uses_b64 and counts.get("dynamic_exec"):
        add(counts, "base64_with_dynamic_exec")
    # 一覧の関数名だけを載せる (_call_kind が分類したもの。モジュール名は一覧の名前)
    out.update({"parsed": True, "counts": {k: counts[k] for k in KINDS if k in counts},
                "toplevel": {k: toplevel[k] for k in KINDS if k in toplevel},
                "modules": dict(sorted(modules.items())), "calls": dict(sorted(calls.items())),
                "modules_reference": dict(sorted(reference.items()))})
    return out
