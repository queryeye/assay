"""バックエンドの共通形と、chat template の描画。

chat template はバックエンドに任せず kbi 側で描画する。理由:

- transformers の ``apply_chat_template`` は ``strftime_now`` を渡すので、Llama 3.x の template は
  実行日の日付を埋め込む (同一入力で同一バイトにならない)。kbi は ``date_string`` を固定値で渡し、
  ``strftime_now`` は定義しない。
- 両側 (フル精度 / 量子化) で同じ描画規則を使うためにも、描画は 1 か所にまとめる。

描画は jinja2 のサンドボックス環境で行う (template はモデル配布物なので信用しない)。
"""
from __future__ import annotations

import functools
import hashlib
import json
import re
import sys
import threading
import time

from ..core import determinism, limits

DEFAULT_DATE_STRING = "26 Jul 2024"     # Llama 3.x の template が strftime_now 無しで使う既定値と同じ


class Backend:
    """検査が使う最小の形。実装は gguf_runner / hf_runner、テストは偽バックエンド。"""

    name = "abstract"

    def encode_chat(self, messages: list) -> list:
        """messages を chat template で描画し、トークン ID 列にする (生成開始の位置まで)。"""
        raise NotImplementedError

    def greedy(self, tokens: list, max_new_tokens: int) -> list:
        """greedy (argmax、同点は ID の小さい方) で最大 max_new_tokens 個を生成する。停止トークンを
        含めて返す (停止トークンで止まった場合は最後の要素がそれ)。"""
        raise NotImplementedError

    def logits(self, tokens: list, start: int) -> "np.ndarray":   # noqa: F821
        """tokens を一括で入力し、位置 start .. len(tokens)-1 の次トークン logits を (T, V) の
        float32 で返す。"""
        raise NotImplementedError

    def stop_ids(self) -> list:
        raise NotImplementedError

    def vocab_size(self) -> int:
        raise NotImplementedError

    def decode(self, tokens: list) -> str:
        raise NotImplementedError

    def describe(self) -> dict:
        """レポートの inputs に載せる情報 (バックエンド名・版・量子化型など)。時刻・ホストは入れない。"""
        raise NotImplementedError

    def runinfo(self) -> dict:
        """runinfo (別ファイル) に載せる、ホストに依存する情報 (CPU 機能、GPU 名など)。"""
        return {}

    def close(self) -> None:
        pass


def error_with_en(cls, msg: str, en: str) -> Exception:
    """日本語の文 ``msg`` の例外に、CLI の --lang en で使う英語の文 ``en`` を持たせる (``str(e)`` は ``msg`` のまま)。"""
    e = cls(msg)
    e.en = en
    return e


def template_sha256(template: str | None) -> str | None:
    if template is None:
        return None
    return hashlib.sha256(template.encode("utf-8", "surrogatepass")).hexdigest()


# chat template の描画に要る jinja2 の最低の版 (サンドボックスの抜け道の修正を含む版)
MIN_JINJA2 = (3, 1, 6)


class ChatTemplateError(ValueError):
    """chat template を描画しない・描画を止めた (CLI の終了コード 2)。メッセージは日本語の 1 行、``en`` に同じ内容の
    英語の 1 行を持つ (CLI の --lang en で使う)。"""

    def __init__(self, msg: str, en: str | None = None):
        super().__init__(msg)
        self.en = en


class _RenderTimeout(BaseException):
    """描画の時間の上限に達した (テンプレートの中の ``except Exception`` に捕まらないよう BaseException)。"""


def _version_tuple(v: str) -> tuple:
    out = []
    for part in str(v).split(".")[:3]:
        m = re.match(r"\d+", part)
        if not m:
            break
        out.append(int(m.group(0)))
    return tuple(out)


def _jinja2_version(mod) -> str:
    """入っている jinja2 の版 (パッケージの記録から。記録が無ければモジュールの ``__version__``、それも無ければ "0")。"""
    try:
        from importlib.metadata import PackageNotFoundError, version
        try:
            return version("jinja2")
        except PackageNotFoundError:
            pass
    except ImportError:                 # pragma: no cover
        pass
    return str(getattr(mod, "__version__", "0"))


def _jinja2_sandbox():
    """jinja2 のサンドボックス (版を確かめてから返す)。無ければ RuntimeError、古ければ ChatTemplateError。"""
    try:
        import jinja2
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from jinja2.utils import Namespace
    except ImportError as e:            # pragma: no cover
        raise error_with_en(RuntimeError, "chat template の描画には jinja2 が必要",
                            "rendering the chat template needs jinja2") from e
    ver = _jinja2_version(jinja2)
    if _version_tuple(ver) < MIN_JINJA2:
        need = ".".join(map(str, MIN_JINJA2))
        raise ChatTemplateError(
            f"chat template の描画には jinja2 {need} 以上が要る (入っているのは {ver}。サンドボックスの修正を含まない)。"
            f"pip install -U \"jinja2>={need}\" で更新する",
            f"rendering the chat template needs jinja2 {need} or later (installed: {ver}, which lacks sandbox "
            f"fixes); update it with pip install -U \"jinja2>={need}\"")
    return ImmutableSandboxedEnvironment, Namespace


def _limit_error(what_ja: str, what_en: str) -> ChatTemplateError:
    return ChatTemplateError(f"chat template の描画を止めた: {what_ja}", f"stopped rendering the chat template: {what_en}")


def _int_too_large_error() -> ChatTemplateError:
    b = limits.MAX_RENDER_INT_BITS
    return _limit_error(f"描画の中で作る整数が上限 ({b:,} ビット) を超える",
                        f"an integer built while rendering exceeds the limit ({b:,} bits)")


def _too_long_error() -> ChatTemplateError:
    n = limits.MAX_RENDER_SEQUENCE
    return _limit_error(f"描画の中で作る文字列・リストが上限 ({n:,} 要素) を超える",
                        f"a string or list built while rendering exceeds the limit ({n:,} items)")


def _check_value(x, as_size: bool = False) -> None:
    """描画の中で受け渡す値の大きさ (文字列・リスト・辞書の長さ。``as_size`` なら、幅や回数に使われる整数も)。"""
    n = limits.MAX_RENDER_SEQUENCE
    if isinstance(x, bool):
        return
    if isinstance(x, int):
        if as_size and abs(x) > n:
            raise _too_long_error()
    elif isinstance(x, (str, bytes, list, tuple, dict, set, frozenset)) and len(x) > n:
        raise _too_long_error()


# 整数の引数を幅・回数として使うフィルタと文字列のメソッド (その整数も大きさとして確かめる)
_SIZE_FILTERS = frozenset({"center", "indent", "wordwrap", "truncate", "batch", "slice"})
_SIZE_METHODS = frozenset({"center", "ljust", "rjust", "zfill", "expandtabs"})


# 書式の幅・精度として「巨大」と見る桁数 (先頭の 0 を除いて 8 桁以上)
_FORMAT_BIG_DIGITS = 8
_DIGIT_RUN = re.compile(r"\d+")


def _big_digits(digits: str) -> bool:
    return len(digits.lstrip("0")) >= _FORMAT_BIG_DIGITS


def _scan_percent_format(fmt: str):
    """``%`` の書式の文字列を先頭から 1 回だけ読み、(幅か精度に巨大な数がある, 幅か精度を引数から取る, 書いてある幅と
    精度の合計) を返す。見るのは変換の指定の中だけ (地の文の数字と ``%%`` は大きさではない)。文字数に比例する時間で
    終わる。"""
    big = star = False
    total = 0
    n, i = len(fmt), 0
    while True:
        i = fmt.find("%", i)
        if i < 0 or i + 1 >= n:
            break
        i += 1
        if fmt[i] == "%":
            i += 1
            continue
        if fmt[i] == "(":                       # 対応づけのキー (括弧の入れ子は深さを数える)
            depth, j = 1, i + 1
            while j < n and depth:
                c = fmt[j]
                depth += (c == "(") - (c == ")")
                j += 1
            if depth:
                break
            i = j
        while i < n and fmt[i] in "#0 +-":
            i += 1
        for _ in range(2):                      # 幅、続いて "." と精度
            if i < n and fmt[i] == "*":
                star = True
                i += 1
            else:
                j = i
                while j < n and fmt[j] in "0123456789":
                    j += 1
                if _big_digits(fmt[i:j]):
                    big = True
                elif j > i:
                    total += int(fmt[i:j])
                i = j
            if not (i < n and fmt[i] == "."):
                break
            i += 1
    return big, star, total


_NESTED_FIELD = re.compile(r"\{[^{}]*\}")


def _scan_brace_format(fmt: str):
    """``str.format`` の書式の文字列を標準の構文解析で 1 回だけ読み、(書式の指定に巨大な数がある, 書いてある幅と精度の
    合計, 入れ子の指定の一覧) を返す。入れ子の指定 (``{:{}}`` のように幅・精度を引数から取るもの) の一覧は、指定ごとの
    (入れ子の項目の数, 指定にじかに書いた数字の桁数)。見るのは ``{…:…}`` の書式の指定だけ (地の文、``{{``・``}}``、
    項目の名前の中の数字は大きさではない)。書式として読めないものは何も見ない (本物の呼び出しが同じ誤りを出す)。"""
    import string
    big = False
    total = 0
    nested = []
    try:
        for _lit, _field, spec, _conv in string.Formatter().parse(fmt):
            if not spec:
                continue
            k = spec.count("{")
            runs = _DIGIT_RUN.findall(_NESTED_FIELD.sub("", spec) if k else spec)
            for r in runs:
                if _big_digits(r):
                    big = True
                else:
                    total += int(r)
            if k:
                nested.append((k, sum(len(r.lstrip("0")) for r in runs)))
    except ValueError:
        return False, 0, []
    return big, total, nested


def _arg_digits(a, depth: int = 0) -> int:
    """引数 ``a`` が入れ子の指定に入ったとき、幅・精度の数字として効きうる桁数 (整数・実数は整数部の桁、文字列は中の
    いちばん長い数字の並び、リスト・タプル・辞書は要素の最大)。"""
    if isinstance(a, bool):
        return 0
    if isinstance(a, int):
        return len(str(abs(a)))
    if isinstance(a, float):
        return len(str(int(abs(a)))) if a == a and abs(a) != float("inf") else 0
    if isinstance(a, str):
        return max((len(r.lstrip("0")) for r in _DIGIT_RUN.findall(a[:4096])), default=0)
    if depth < 2 and isinstance(a, (list, tuple, dict)):
        items = list(a.values() if isinstance(a, dict) else a)[:4096]
        return max((_arg_digits(x, depth + 1) for x in items), default=0)
    return 0


def _check_format_args(fmt: str, args, style: str) -> None:
    """書式の文字列 ``fmt`` と、それに渡す引数 ``args`` の大きさを、文字列を作る前に確かめる。``style`` は ``"percent"``
    (``%`` の演算と ``format`` フィルタ) か ``"brace"`` (``str.format``・``format_map``)。

    - 幅・精度に巨大な数を書いた書式と、書いてある幅・精度の合計が列の上限を超える書式は止める。
    - 幅・精度を引数から取る書式 (``%*d``、``{:{}}`` の入れ子) は、整数の引数を大きさとして確かめる。
    - 入れ子の指定は、指定ごとに、じかに書いた数字の桁と、入りうる引数の桁 (桁の多い引数から入れ子の項目の数だけ)
      を合わせて巨大なら止める (数字を分けて書いて幅を組み立てる形)。どの引数が入るかまでは追わないので、入れ子の
      指定と桁の多い数の引数が同じ呼び出しにあると、作られる文字列が短くても止めることがある。"""
    if style == "percent":
        big, star, total = _scan_percent_format(fmt)
        nested = []
    else:
        big, total, nested = _scan_brace_format(fmt)
        star = bool(nested)
    if big or total > limits.MAX_RENDER_SEQUENCE:
        raise _too_long_error()
    if not star:
        return
    flat = []
    for a in args:
        flat.extend(a.values() if isinstance(a, dict) else (a,))
    for a in flat:
        _check_value(a, True)
    if nested:
        digits = sorted((_arg_digits(a) for a in flat), reverse=True)
        for k, own in nested:
            if own + sum(digits[:k]) >= _FORMAT_BIG_DIGITS:
                raise _too_long_error()


class _Deadline:
    """描画の時間の上限。描画する側のスレッドに、時間切れで例外を投げ込む見張りのスレッドを立てる (CPython の
    ``PyThreadState_SetAsyncExc``。メインスレッド以外でも Windows でも使える)。投げ込めない処理系でも、描画の途中の
    呼び出し・演算・出力のたびに時刻を確かめる (``check``)。"""

    def __init__(self, seconds: float):
        self.end = time.monotonic() + seconds
        self.fired = False
        self._done = False
        self._lock = threading.Lock()
        self._event = threading.Event()
        self._seconds = seconds
        self._tid = threading.get_ident()

    def start(self) -> None:
        """見張りのスレッドを立てる (時間切れの例外を受け止める ``try`` の中で呼ぶ)。"""
        if _SET_ASYNC_EXC is not None:
            threading.Thread(target=self._watch, args=(self._seconds,), daemon=True).start()

    def _watch(self, seconds: float) -> None:
        if self._event.wait(seconds):
            return
        with self._lock:
            if self._done:
                return
            self.fired = True
            _SET_ASYNC_EXC(self._tid, _RenderTimeout)

    def check(self) -> None:
        if time.monotonic() > self.end:
            raise _RenderTimeout()

    def stop(self) -> bool:
        """見張りを止める。時間切れになっていたら True (投げ込んだ例外がまだ届いていなければ取り消す)。"""
        self._event.set()
        with self._lock:
            self._done = True
            if self.fired:
                _SET_ASYNC_EXC(self._tid, None)
        return self.fired


def _async_exc_setter():
    if sys.implementation.name != "cpython":
        return None
    try:
        import ctypes
        fn = ctypes.pythonapi.PyThreadState_SetAsyncExc
    except (ImportError, AttributeError):       # pragma: no cover
        return None
    fn.argtypes = (ctypes.c_ulong, ctypes.py_object)
    fn.restype = ctypes.c_int

    def setter(tid: int, exc) -> None:
        fn(tid, exc if exc is not None else ctypes.py_object())
    return setter


_SET_ASYNC_EXC = _async_exc_setter()


def _wrap_filter(name: str, f, dl: "_Deadline", passed: tuple):
    """組み込みのフィルタを、時刻と大きさを確かめる形で包む (呼ぶ前の引数と、呼んだ後の結果)。jinja2 が先頭に渡す
    環境・文脈 (``passed`` の型のもの) は大きさを確かめる値から除く。値は型だけで見る (未定義の変数の値に属性を
    尋ねると例外になるため、``hasattr`` などで中身に触れない)。"""
    @functools.wraps(f)
    def g(*args, **kwargs):
        dl.check()
        vals = [a for a in args if not isinstance(a, passed)] + list(kwargs.values())
        for a in vals:
            _check_value(a, name in _SIZE_FILTERS)
        if name == "replace" and len(vals) >= 3 and all(isinstance(v, str) for v in vals[:3]):
            s0, old, new = vals[:3]
            grow = (len(s0) + 1) * len(new) if not old else s0.count(old) * max(0, len(new) - len(old))
            if len(s0) + grow > limits.MAX_RENDER_SEQUENCE:
                raise _too_long_error()
        if name == "format" and vals and isinstance(vals[0], str):
            _check_format_args(vals[0], vals[1:], "percent")
        out = f(*args, **kwargs)
        _check_value(out)
        return out
    return g


def render_chat(template: str, messages: list, bos_token: str = "", eos_token: str = "",
                add_generation_prompt: bool = True, date_string: str = DEFAULT_DATE_STRING,
                extra: dict | None = None) -> str:
    """chat template を jinja2 のサンドボックスで描画する (transformers と同じ変数名)。

    入口で jinja2 の版 (``MIN_JINJA2`` 以上) を確かめる。テンプレートの大きさ (``limits.MAX_CHAT_TEMPLATE_CHARS``)、
    描画の結果の大きさ (``limits.MAX_RENDERED_CHARS``。ブロックに溜める出力も同じ上限で数える)、時間
    (``limits.MAX_RENDER_SECONDS``)、描画の中で作る文字列・リストの大きさ (``limits.MAX_RENDER_SEQUENCE``。繰り返し・
    連結・書式)、整数の大きさ (``limits.MAX_RENDER_INT_BITS``) に上限を置き、超えたら ``ChatTemplateError`` (1 行の文)
    で止める。上限の中で描画した結果は、上限を置かない描画と同じ文字列 (同じ例外)。結果に UTF-8 で表せない文字があるときも
    ``ChatTemplateError`` (トークンにできない)。"""
    sandbox_cls, namespace_cls = _jinja2_sandbox()
    if template is not None and len(template) > limits.MAX_CHAT_TEMPLATE_CHARS:
        n = limits.MAX_CHAT_TEMPLATE_CHARS
        raise ChatTemplateError(
            f"chat template が大きすぎるので描画しない ({len(template):,} 文字、上限 {n:,} 文字)",
            f"the chat template is too large to render ({len(template):,} characters, limit {n:,})")
    dl = _Deadline(limits.MAX_RENDER_SECONDS)
    fired = False
    try:
        try:
            dl.start()
            out = _render_limited(sandbox_cls, namespace_cls, dl, template, messages, bos_token, eos_token,
                                  add_generation_prompt, date_string, extra)
        finally:
            fired = dl.stop()
    except _RenderTimeout:
        fired = True
    if fired:
        sec = limits.MAX_RENDER_SECONDS
        raise _limit_error(f"時間の上限 ({sec:g} 秒) を超えた", f"it took longer than the limit ({sec:g} s)")
    if determinism.has_lone_surrogate(out):
        raise ChatTemplateError(
            "chat template を描画した文に、UTF-8 で表せない文字 (対になっていないサロゲート、\\ud800 など) があるので、トークンに"
            "できない。chat template と特殊トークンを確かめる",
            "the rendered chat template has a character that UTF-8 cannot hold (an unpaired surrogate such as \\ud800), so it "
            "cannot be tokenized; check the chat template and the special tokens")
    return out


_CODEGEN_HOOKS_OK = set()                # 自己点検が通ったサンドボックスのクラス (通ったときだけ覚える)


def _codegen_hooks_work(sandbox_cls) -> bool:
    """``_limited_codegen`` の差し替えが、入っている jinja2 で実際に呼ばれるか (小さなテンプレートで 1 回だけ確かめる)。
    jinja2 のコード生成器の作りが変わって呼ばれなくなると、連結とブロックの出力の上限が効かないまま描画が通るので、
    そのときは描画を始めない。"""
    if sandbox_cls in _CODEGEN_HOOKS_OK:
        return True
    from jinja2.compiler import CodeGenerator
    seen = set()

    class Probe(sandbox_cls):
        code_generator_class = _limited_codegen(CodeGenerator)

        def kbi_buffer(self):
            seen.add("buffer")
            return []

        def kbi_join(self, s):
            seen.add("join")
            return s

    try:
        out = Probe().from_string("{% set b %}x{% endset %}{{ b ~ 'y' }}").render()
    except (RecursionError, MemoryError):   # その場かぎりの失敗は、jinja2 の版のせいにしない
        raise
    except Exception:
        return False
    ok = out == "xy" and seen == {"buffer", "join"}
    if ok:
        _CODEGEN_HOOKS_OK.add(sandbox_cls)
    return ok


@functools.lru_cache(maxsize=None)
def _limited_codegen(base):
    """描画の中の連結 (``~``) の結果と、ブロックの出力を溜める場所 (``{% set %}…{% endset %}``・マクロ・
    ``{% filter %}`` など) の大きさを確かめる形のコード生成器 (jinja2 の ``CodeGenerator`` の派生)。生成するコードは
    環境の ``kbi_join`` と ``kbi_buffer`` を呼ぶ (描画の結果は変わらない)。"""
    class LimitedCodeGenerator(base):
        def buffer(self, frame) -> None:
            frame.buffer = self.temporary_identifier()
            self.writeline(f"{frame.buffer} = environment.kbi_buffer()")

        def visit_Concat(self, node, frame) -> None:
            self.write("environment.kbi_join(")
            super().visit_Concat(node, frame)
            self.write(")")
    return LimitedCodeGenerator


class _LimitedBuffer(list):
    """ブロックの出力を溜める列。溜めた文字数が ``limits.MAX_RENDERED_CHARS`` を超えたら止める (足すたびに時刻も
    確かめる)。"""

    def __init__(self, dl: "_Deadline"):
        super().__init__()
        self._dl = dl
        self._n = 0

    def _count(self, x) -> None:
        self._dl.check()
        if isinstance(x, str):
            self._n += len(x)
            cap = limits.MAX_RENDERED_CHARS
            if self._n > cap:
                raise _limit_error(f"描画の結果が上限 ({cap:,} 文字) を超える",
                                   f"the rendered text exceeds the limit ({cap:,} characters)")

    def append(self, x) -> None:
        self._count(x)
        super().append(x)

    def extend(self, xs) -> None:
        xs = list(xs)
        for x in xs:
            self._count(x)
        super().extend(xs)


def _int_bits_ok(operator: str, left, right) -> bool:
    """整数どうしの ``*`` と ``**`` の結果が ``limits.MAX_RENDER_INT_BITS`` ビットに収まるか (計算する前に見積もる)。"""
    if not (isinstance(left, int) and isinstance(right, int)):
        return True
    cap = limits.MAX_RENDER_INT_BITS
    if operator == "*":
        return left.bit_length() + right.bit_length() <= cap
    if operator == "**":
        return right <= 0 or abs(left) <= 1 or left.bit_length() * right <= cap
    return True


@functools.lru_cache(maxsize=None)
def _generation_ext():
    """``{% generation %}`` … ``{% endgeneration %}`` を素通しにする jinja2 の拡張 (中身はそのまま描画する)。

    このタグは学習用の印 (アシスタントの発話の範囲を返すためのもの) で、transformers も推論の描画では中身をそのまま
    出す。jinja2 の標準には無いタグなので、拡張なしでは ``TemplateSyntaxError`` で描画が止まる。中身は ``Scope``
    (中で ``set`` した変数を外に漏らさない。transformers の扱いと同じ) で包むだけで、サンドボックスと上限の検査は
    ほかの部分と同じに掛かる。"""
    from jinja2 import nodes
    from jinja2.ext import Extension

    class GenerationPassthrough(Extension):
        tags = {"generation"}

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)
    return GenerationPassthrough


def _render_limited(sandbox_cls, namespace_cls, dl, template, messages, bos_token, eos_token,
                    add_generation_prompt, date_string, extra) -> str:
    from jinja2.compiler import CodeGenerator
    from jinja2.nodes import EvalContext
    from jinja2.runtime import Context
    from jinja2 import Environment

    if not _codegen_hooks_work(sandbox_cls):
        raise _limit_error(
            "入っている jinja2 では描画の大きさの上限を掛けられない (この版の jinja2 に対応していない)",
            "the size limits cannot be applied with the installed jinja2 (this jinja2 version is not supported)")

    class Env(sandbox_cls):
        intercepted_binops = frozenset({"*", "**", "+", "%"})
        code_generator_class = _limited_codegen(CodeGenerator)

        def kbi_buffer(self):
            return _LimitedBuffer(dl)

        def kbi_join(self, s):
            dl.check()
            _check_value(s)
            return s

        def call_binop(self, context, operator, left, right):
            dl.check()
            n = limits.MAX_RENDER_SEQUENCE
            if operator == "*":
                for seq, k in ((left, right), (right, left)):
                    if (isinstance(seq, (str, list, tuple)) and isinstance(k, int)
                            and len(seq) * max(k, 0) > n):
                        raise _too_long_error()
            elif operator == "**":
                if (isinstance(right, int) and not isinstance(right, bool)
                        and abs(right) > limits.MAX_RENDER_POW_EXPONENT
                        and isinstance(left, (int, float)) and abs(left) not in (0, 1)):
                    raise _limit_error(f"べき乗の指数が上限 ({limits.MAX_RENDER_POW_EXPONENT}) を超える",
                                       f"an exponent exceeds the limit ({limits.MAX_RENDER_POW_EXPONENT})")
            elif operator == "+":
                if (isinstance(left, (str, list, tuple)) and isinstance(right, (str, list, tuple))
                        and len(left) + len(right) > n):
                    raise _too_long_error()
            elif operator == "%":
                if isinstance(left, str):
                    _check_format_args(left, right if isinstance(right, tuple) else
                                       tuple(right.values()) if isinstance(right, dict) else (right,), "percent")
            if not _int_bits_ok(operator, left, right):
                raise _int_too_large_error()
            out = super().call_binop(context, operator, left, right)
            _check_value(out)
            if isinstance(out, int) and out.bit_length() > limits.MAX_RENDER_INT_BITS:
                raise _int_too_large_error()
            return out

        def call(*args, **kwargs):              # (self, context, obj, *args) と同じ (キーワードの衝突を避ける)
            dl.check()
            obj = args[2]
            sized = getattr(obj, "__name__", "") in _SIZE_METHODS
            for a in args[3:] + tuple(kwargs.values()):
                _check_value(a, sized)
            fs = getattr(getattr(obj, "__wrapped__", obj), "__self__", None)
            if isinstance(fs, str) and getattr(obj, "__name__", "") in ("format", "format_map"):
                _check_format_args(fs, args[3:] + tuple(kwargs.values()), "brace")
            out = sandbox_cls.call(*args, **kwargs)
            _check_value(out)
            return out

    class LimitedNamespace(namespace_cls):
        def __setitem__(self, name, value):
            dl.check()
            _check_value(value)
            super().__setitem__(name, value)

    def raise_exception(msg):
        raise ValueError(f"chat template raised: {msg}")

    def tojson(x, indent=None, ensure_ascii=False, separators=None, sort_keys=False):
        return json.dumps(x, indent=indent, ensure_ascii=ensure_ascii, separators=separators,
                          sort_keys=sort_keys)

    env = Env(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", _generation_ext()])
    env.filters["tojson"] = tojson
    passed = (Environment, Context, EvalContext)
    env.filters = {k: _wrap_filter(k, f, dl, passed) for k, f in env.filters.items()}
    env.globals["raise_exception"] = raise_exception
    env.globals["namespace"] = LimitedNamespace
    tpl = env.from_string(template)
    ctx = {"messages": messages, "bos_token": bos_token, "eos_token": eos_token,
           "add_generation_prompt": add_generation_prompt, "date_string": date_string}
    if extra:
        ctx.update(extra)
    parts, total, cap = [], 0, limits.MAX_RENDERED_CHARS
    for piece in tpl.generate(**ctx):
        dl.check()
        total += len(piece)
        if total > cap:
            raise _limit_error(f"描画の結果が上限 ({cap:,} 文字) を超える",
                               f"the rendered text exceeds the limit ({cap:,} characters)")
        parts.append(piece)
    return "".join(parts)
