"""kbi のコマンドライン。各サブコマンドは検査モジュール (``kbi.checks`` ほか) の公開関数を呼ぶ薄い層。

検査の中身・統計・判定の仕様はここでは変えない。既定の閾値も持たない (合否は宣言ファイルの節で決まる)。
重い依存 (torch、gguf など) は該当するサブコマンドの中でだけ import する。
``kbi files`` と ``kbi shape`` (method numpy) は numpy と picklescan だけで動く。

サブコマンドは ``register_subcommand`` で登録する。このモジュールが登録するのは files・shape・report だけで、ほかの
サブコマンドは登録モジュール (``kbi._registry``。読み込みの終わりに ``kbi.extend`` がそれを呼ぶ) が登録する
(report は常に最後に並ぶ)。

終了コード (``kbi.reporting``):

- 0: 完了し、要調査の所見なし (verdict pass / consistent_with_self_measurement。files は danger・warning 0 件)
- 1: 要調査の所見あり (verdict fail。files は danger か warning が 1 件以上)
- 2: 使い方や環境の誤り (引数、入力が無い、追加依存が無い、宣言ファイルの誤り、読むフォルダに safetensors の
  重みが無いなど)
- 3: 判定できない (verdict not_judged / partial。宣言なしを含む。files --no-base で所見が無い場合も)
- 4: 検査の途中で想定外の失敗 (例外。メッセージを確認する)

人が読む出力 (画面の文・ヘルプ・エラー文と、``report`` のまとめの文) の言語は ``--lang ja|en`` (既定 ja)。
``assay --lang en files ...`` と ``assay files ... --lang en`` のどちらでもよい。区分・終了コード・レポートの
形式名は言語によらない。files・shape の JSON レポートは言語で変えない。
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import re
import sys
import time

from . import __version__, extend as _extend
from . import reporting
from .core import limits as _limits
from .core.safetext import screen

EXIT_USAGE, EXIT_ERROR = reporting.EXIT_USAGE, reporting.EXIT_ERROR

# 追加依存: import 名 → (pip の名前, extras)。登録モジュールが足す・書き換える
_DEPS = {"torch": ("torch", "torch"), "gguf": ("gguf", "gguf")}
SUBCOMMAND_HELP = {
    "files": "補助経路検査 (tokenizer・chat template・設定・同梱コード・pickle)",
    "shape": "重みの差分の形の検査 (変更テンソルの列挙・スペクトル・方向整合・宣言照合)",
    "report": "各検査のレポート (kbi.report/0.3) を 1 つの判定資料 (JSON と Markdown) にまとめる",
}
# サブコマンドごとに要る kbi のモジュール (パッケージからの相対名)。配布物にこのモジュールのファイルが 1 つでも
# 無いサブコマンドは登録しない (検査の一部だけを含む配布物で、使えないサブコマンドを見せないため)。
# 追加依存 (torch など) の有無とは別 (そちらは実行時に _need が終了コード 2 で知らせる)。
SUBCOMMAND_MODULES = {
    "files": ("checks.files",),
    "shape": ("checks.shape",),
    "report": ("reporting",),
}
# サブコマンド → 引数を定義する関数 (解析器を受け取り、引数と set_defaults(fn=...) を足す)。下で定義する
SUBCOMMAND_SETUP: dict = {}
SUBCOMMAND_HELP_EN = {
    "files": "auxiliary path check (tokenizer, chat template, config, bundled code, pickle)",
    "shape": "check of the shape of the weight differences (changed tensors, spectrum, direction alignment, "
             "declaration check)",
    "report": "merge the reports of the checks (kbi.report/0.3) into one decision record (JSON and Markdown)",
}
# 表示の文言のうち、登録モジュールが書き換えるもの
TEXTS = {
    "shape.vectors_out": "u/v ベクトルの npz の書き出し先",      # shape --vectors-out のヘルプ
    "shape.vectors_line": "ベクトル",                             # shape の画面の「ベクトル: <パス>」の見出し
}
TEXTS_EN = {"shape.vectors_out": "where to write the u/v vectors (npz)", "shape.vectors_line": "Vectors"}
LANGS = reporting.LANGS
DEFAULT_LANG = reporting.DEFAULT_LANG
# --lang en の画面で、下の層 (宣言の読み込みなど) が出す日本語のエラー文を英語に置き換える表 (完全一致)
LIB_MESSAGES_EN = {
    "per_tensor.components_max は廃止 (K を rank99 から決めなくなったため)。当てはめる成分数は per_tensor.fit_components "
    "で宣言する": "per_tensor.components_max is no longer supported (K is no longer derived from rank99); declare the "
                 "number of components to fit with per_tensor.fit_components",
    "YAML の宣言には PyYAML が必要 (JSON なら不要。pip install '.[yaml]')": "a YAML declaration needs PyYAML (not needed for JSON; pip install '.[yaml]')",
    "GGUF の読み込みには gguf パッケージが必要 (pip install gguf)": "reading GGUF needs the gguf package (pip install gguf)",
}
WHAT_EN = {"原盤": "base", "派生": "derivative", "宣言": "declaration"}
_HELP_LANG = DEFAULT_LANG             # build_parser の間だけ、ヘルプの文の言語


def _tr(lang: str, ja: str, en: str) -> str:
    return en if lang == "en" else ja


def _h(ja: str, en: str) -> str:
    """ヘルプの文 (build_parser に渡した言語)。"""
    return _tr(_HELP_LANG, ja, en)


def _lib_msg(msg: str, lang: str) -> str:
    return LIB_MESSAGES_EN.get(msg, msg) if lang == "en" else msg


def _err_text(e: BaseException, lang: str) -> str:
    """例外の文 (--lang en なら、例外が英語の文 ``en`` を持っていればそれ、無ければ LIB_MESSAGES_EN の置き換え)。"""
    en = getattr(e, "en", None) if lang == "en" else None
    return en if isinstance(en, str) and en else _lib_msg(str(e), lang)


def _no_safetensors_error():
    from .core.io_safetensors import NoSafetensorsError
    return NoSafetensorsError


# 終了コード 2 (使い方や環境の誤り) で終える例外の型を返す関数 (型か None を返す。例外が起きたときに呼ぶ)
USAGE_ERROR_TYPES: list = [_no_safetensors_error]
_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _module_file_exists(rel: str) -> bool:
    """``rel`` (例 "checks.files") のファイルがこのパッケージにあるか。import はしない。"""
    base = os.path.join(_PKG_DIR, *rel.split("."))
    return os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py"))


def available_subcommands() -> tuple:
    """このパッケージで使えるサブコマンド (SUBCOMMAND_HELP の順)。"""
    return tuple(s for s in SUBCOMMAND_HELP if all(_module_file_exists(m) for m in SUBCOMMAND_MODULES[s]))


def register_subcommand(name: str, help: str, modules: tuple, setup, help_en: str | None = None,
                        lang: bool = False) -> None:
    """サブコマンド ``name`` を足す (report の前に並ぶ)。modules: 要る kbi のモジュール (パッケージからの相対名。
    ファイルが無ければ登録しない)。setup: 解析器を受け取り、引数と ``set_defaults(fn=...)`` を足す関数
    (fn は ``fn(引数, argv) -> 終了コード``)。help_en: ``--lang en`` のヘルプの文。lang: 真ならサブコマンドの後ろにも
    ``--lang`` を書ける (``LANG_SUBCOMMANDS`` に足す)。"""
    global SUBCOMMAND_HELP, SUBCOMMAND_MODULES, LANG_SUBCOMMANDS
    if name in SUBCOMMAND_HELP:
        raise ValueError(f"subcommand {name!r} is already registered")

    def before_report(d, value):
        out = {k: v for k, v in d.items() if k != "report"}
        out[name] = value
        if "report" in d:
            out["report"] = d["report"]
        return out
    SUBCOMMAND_HELP = before_report(SUBCOMMAND_HELP, help)
    SUBCOMMAND_MODULES = before_report(SUBCOMMAND_MODULES, tuple(modules))
    SUBCOMMAND_SETUP[name] = setup
    if help_en is not None:
        SUBCOMMAND_HELP_EN[name] = help_en
    if lang and name not in LANG_SUBCOMMANDS:
        LANG_SUBCOMMANDS = LANG_SUBCOMMANDS + (name,)


class UsageError(Exception):
    """CLI の終了コード 2 で終える誤り (メッセージは 1 行。既定は日本語、--lang en で英語)。"""


def _need(sub: str, mods, lang: str = DEFAULT_LANG, deps: dict | None = None) -> None:
    """import 名の一覧のうち無いものがあれば、要る追加依存を 1 行で示して終了コード 2。

    ``deps`` (import 名 → (pip の名前, extras)) は、その呼び出しだけ ``_DEPS`` に重ねる (同じモジュールでも
    サブコマンドによって案内する extras が違う場合。例: torch は shape では torch、transformers で実行する検査では hf)。"""
    table = _DEPS if not deps else {**_DEPS, **deps}
    missing = [m for m in mods if importlib.util.find_spec(m) is None]
    if missing:
        pkgs = [table.get(m, (m, None))[0] for m in missing]
        extras = sorted({table[m][1] for m in missing if m in table and table[m][1]})
        if lang == "en":
            hint = f" (e.g. pip install '.[{','.join(extras)}]')" if extras else ""
            raise UsageError(f"kbi {sub} needs additional dependencies: {', '.join(pkgs)}{hint}")
        hint = f" (例: pip install '.[{','.join(extras)}]')" if extras else ""
        raise UsageError(f"kbi {sub} には追加の依存が要ります: {', '.join(pkgs)}{hint}")


def _at_least(a, lang: str, low: int, *names: str) -> None:
    """数を渡す引数 (``names`` は ``a`` の属性の名前) が ``low`` より小さければ、検査を始める前に使い方の誤り (終了コード 2) で
    止める。指定していないもの (None) は見ない。0 を許す (``low`` が 0) のは、0 が「使わない」「ライブラリの既定」を表すもの。"""
    for n in names:
        v = getattr(a, n)
        if v is not None and v < low:
            opt = "--" + n.replace("_", "-")
            raise UsageError(_tr(lang, f"{opt} は {low} 以上: {v}", f"{opt} must be {low} or more: {v}"))


def _exists(path: str, what: str, kind: str = "any", lang: str = DEFAULT_LANG) -> None:
    if lang == "en":
        w = WHAT_EN.get(what, what)
        if kind == "dir" and not os.path.isdir(path):
            raise UsageError(f"{w} folder not found: {path}")
        if kind == "file" and not os.path.isfile(path):
            raise UsageError(f"{w} file not found: {path}")
        if kind == "any" and not os.path.exists(path):
            raise UsageError(f"{w} not found: {path}")
        return
    if kind == "dir" and not os.path.isdir(path):
        raise UsageError(f"{what} のフォルダが無い: {path}")
    if kind == "file" and not os.path.isfile(path):
        raise UsageError(f"{what} のファイルが無い: {path}")
    if kind == "any" and not os.path.exists(path):
        raise UsageError(f"{what} が無い: {path}")


def _decl(path, lang: str = DEFAULT_LANG):
    """宣言ファイルを先に読んで型を検証する (誤りは終了コード 2)。検査には読み込んだ dict を渡す。"""
    if path is None:
        return None
    from .core import declare
    _exists(path, "宣言", "file", lang)
    try:
        return declare.load(path)
    except declare.DeclarationError as e:
        raise UsageError(_tr(lang, f"宣言ファイルの誤り: {getattr(e, 'ja', None) or e}",
                             f"error in the declaration file: {_lib_msg(str(e), lang)}")) from None
    except ValueError as e:
        ja = (f"UTF-8 の文字として読めない ({e.start + 1} バイト目)" if isinstance(e, UnicodeDecodeError) else e)
        raise UsageError(_tr(lang, f"宣言ファイルを読めない: {ja}",
                             f"cannot read the declaration file: {_lib_msg(str(e), lang)}")) from None


def _write(path: str, rep: dict, runinfo: dict) -> None:
    from .core import determinism
    sig = int((rep.get("determinism") or {}).get("float_sig_digits", determinism.FLOAT_SIG_DIGITS))
    determinism.write_report(path, rep, runinfo=runinfo, sig=sig)


# 画面に出す verdict の注記の件数 (先頭から。レポートとまとめには全部残る)
SCREEN_NOTES = 5


def _screen_notes(res: dict, skip_notes=()) -> list:
    """画面に出す verdict の注記 (先頭 SCREEN_NOTES 件)。skip_notes は、同じ中身を画面の専用の行 (extra_lines) で出す
    注記で、画面の注記からは外す (同じ中身を 2 回出さない。外した分、後ろの注記が画面に入る)。"""
    notes = res.get("verdict_notes") or (res.get("declaration_check") or {}).get("verdict_notes") or []
    skip = set(skip_notes or ())
    return [n for n in notes if n not in skip][:SCREEN_NOTES]


def _summary(sub: str, out: str, rep: dict, extra_lines=(), lang: str = DEFAULT_LANG, skip_notes=()) -> int:
    if lang == "en":
        return _summary_en(sub, out, rep, extra_lines, skip_notes)
    cl = reporting.classify(rep)
    _say(f"kbi {sub}: {reporting.OUTCOME_JA[cl['outcome']]} (終了コード {cl['exit_code']})")
    _say(f"  check: {rep.get('check')}  verdict: {cl['verdict']}")
    _say(f"  理由: {cl['reason']}")
    for ln in reporting.detail_lines(rep):         # 満たさなかった規則・所見・判定なしの内訳 (files 系と shape は無し)
        _say(f"  {ln}")
    for n in _screen_notes(rep.get("results") or {}, skip_notes):
        _say(f"  注記: {reporting.note_text(n)}")
    for ln in extra_lines:
        _say("  " + ln)
    _say(f"  レポート: {out}  (実行環境と所要時間は {os.path.splitext(out)[0]}.runinfo.json)")
    return cl["exit_code"]


def _summary_en(sub: str, out: str, rep: dict, extra_lines=(), skip_notes=()) -> int:
    cl = reporting.classify(rep, "en")
    _say(f"kbi {sub}: {reporting.OUTCOME_EN[cl['outcome']]} (exit code {cl['exit_code']})")
    _say(f"  check: {rep.get('check')}  verdict: {cl['verdict']}")
    _say(f"  Reason: {cl['reason']}")
    for ln in reporting.detail_lines(rep, "en"):
        _say(f"  {ln}")
    for n in _screen_notes(rep.get("results") or {}, skip_notes):
        _say(f"  Note: {n}")
    for ln in extra_lines:
        _say("  " + ln)
    _say(f"  Report: {out}  (environment and run time in {os.path.splitext(out)[0]}.runinfo.json)")
    return cl["exit_code"]


def _guide_hints(rep: dict, quiet: bool, lang: str = DEFAULT_LANG) -> list:
    """所見・読まなかったものの解説の在りかの案内 (files / shape の画面の 1〜2 行。-q では出さない)。"""
    if quiet:
        return []
    if lang == "en":
        return _guide_hints_en(rep)
    res = rep.get("results") or {}
    prog = _prog_name()
    has_f = bool(res.get("finding_guide")) or any((res.get("counts") or {}).values())
    has_g = bool((res.get("coverage_gaps") or {}).get("reasons"))
    what = "満たさなかった規則の意味・確かめ方" if rep.get("check") == "shape" else "所見の意味・確かめ方"
    out = []
    if has_f:
        out.append(f"所見の読み方 ({what}): まとめ ({prog} report) の「所見の読み方」の節と、README の"
                   f"「所見の読み方」(docs/findings.ja.md) を参照")
    if has_g:
        out.append("読まなかった・読み切れなかったものの解説も同じ (まとめの同名の節と README)" if has_f else
                   f"読まなかった・読み切れなかったものの解説: まとめ ({prog} report) の同名の節と README を参照")
    return out


def _guide_hints_en(rep: dict) -> list:
    res = rep.get("results") or {}
    prog = _prog_name()
    has_f = bool(res.get("finding_guide")) or any((res.get("counts") or {}).values())
    has_g = bool((res.get("coverage_gaps") or {}).get("reasons"))
    what = ("meaning of the rules not met and how to check them" if rep.get("check") == "shape" else
            "meaning of the findings and how to check them")
    out = []
    if has_f:
        out.append(f"How to read findings ({what}): see the \"How to read findings\" section of the merged report "
                   f"({prog} report --lang en) and \"How to read findings\" in the README (docs/findings.md)")
    if has_g:
        out.append("Explanations of what was not inspected or only partly inspected: the same places (the section of "
                   "the same name in the merged report, and the README)" if has_f else
                   "Explanations of what was not inspected or only partly inspected: see the section of the same name "
                   f"in the merged report ({prog} report --lang en) and the README")
    return out


def _runinfo(t0: float, argv, **kw) -> dict:
    ri = {"cli": {"argv": list(argv), "kbi_version": __version__},
          "elapsed_s": round(time.monotonic() - t0, 3)}
    ri.update(kw)
    return ri


def _say(line: str = "", **kw) -> None:
    """画面に 1 行出す。入力に由来する名前を含みうるので、制御文字と双方向の制御文字を表記に直す (safetext.screen)。"""
    print(screen(line, None), **kw)


def _progress(quiet: bool):
    if quiet:
        return None

    def p(*a):
        print("  … " + " ".join(screen(x) for x in a), file=sys.stderr, flush=True)
    return p


# --------------------------------------------------------------------------- 止められた実行・完走の後始末 (共通)

def _old_report(out: str) -> str | None:
    """実行を始める前から ``-o`` にあるファイル (前の実行のレポート。止められたときに取り違えないよう知らせる)。"""
    return out if os.path.exists(out) else None


def _deferred_note(received, lang: str, sub: str) -> None:
    """レポートの書き出しの間に受けて保留したシグナルがあれば 1 行 (レポートは書き終えている)。"""
    if received:
        print(_tr(lang, f"kbi {sub}: レポートの書き出しの間に {received} を受けたが、書き終えてから終えた (レポートは完走の結果)",
                  f"kbi {sub}: {received} arrived while the report was being written; it was written in full first "
                  "(the report is a complete result)"), file=sys.stderr)


def _cleanup_note(left, lang: str, sub: str) -> None:
    """完走の後に消せなかった途中経過のファイルがあれば、警告を 1 行ずつ (レポートは完走の結果のまま)。"""
    if left:
        for p, why in left:
            print(_tr(lang, f"kbi {sub}: 警告: 途中経過のファイル {screen(p)} を消せなかった ({screen(why)})。"
                            "レポートは完走の結果で、このファイルは不要",
                      f"kbi {sub}: warning: could not remove the progress file {screen(p)} ({screen(why)}); the "
                      "report is a complete result and this file is not needed"), file=sys.stderr)


def _run_stopped(log, e: BaseException, lang: str, sub: str, tensors: bool, workers: int = 1,
                 extra: dict | None = None, out: str = "", old_report: str | None = None,
                 done_text: tuple | None = None) -> None:
    """止められた・途中で失敗したときに、未完の部分レポートを書いて画面に出す。Ctrl-C・SIGTERM なら終了コード 4 で
    終える (主の ``main`` の KeyboardInterrupt の扱い)。``--workers`` が 2 以上で止められたときは、走っている
    ワーカーを待たずに終える (部分レポートを書いた後)。done_text: 「どこまで済んだか」の文 (日, 英) を差し替える
    (既定はテンソル・プロンプトを測った数)。"""
    from .core import partial
    by = partial.stopped_by(e)
    try:
        path = log.finish_stopped(by, extra)
    except Exception as w:                      # noqa: BLE001 - 部分レポートを書けなくても、元の止まり方を優先する
        print(_tr(lang, f"kbi {sub}: 部分レポートを書けなかった: {screen(w)} (途中経過は {screen(log.jsonl)})",
                  f"kbi {sub}: could not write the partial report: {screen(w)} (progress so far is in "
                  f"{screen(log.jsonl)})"),
              file=sys.stderr)
        return
    n, tot = len(log.items), log.n_total
    unit_ja, unit_en = ("テンソル", "tensors") if tensors else ("プロンプト", "prompts")
    cnt = "本" if tensors else "件"
    tot_ja = f"{tot} {cnt}中 " if tot is not None else ""
    tot_en = f" of {tot}" if tot is not None else ""
    if done_text is not None:
        print(_tr(lang, f"kbi {sub}: 未完 ({by} で止まった)。{done_text[0]}までを部分レポート {screen(path)} に書いた。"
                        f"判定は無く (verdict なし)、残りは確かめていない。完走の結果ではない。"
                        f"レポート ({screen(out)}) は書いていない",
                  f"kbi {sub}: INCOMPLETE (stopped by {by}). The partial report {screen(path)} has {done_text[1]}. "
                  f"It has no verdict, the rest was not checked, and it is not a complete result. The report "
                  f"({screen(out)}) was not written"),
              file=sys.stderr)
    else:
        print(_tr(lang, f"kbi {sub}: 未完 ({by} で止まった)。{unit_ja} {tot_ja}{n} {cnt}を測ったところまでを部分レポート "
                        f"{screen(path)} に書いた。判定は無く (verdict なし)、残りは確かめていない。完走の結果ではない。"
                        f"レポート ({screen(out)}) は書いていない",
                  f"kbi {sub}: INCOMPLETE (stopped by {by}). The partial report {screen(path)} has the {n}{tot_en} "
                  f"{unit_en} measured so far. It has no verdict, the rest was not checked, and it is not a complete "
                  f"result. The report ({screen(out)}) was not written"),
              file=sys.stderr)
    if old_report and os.path.exists(old_report):
        print(_tr(lang, f"kbi {sub}: {screen(old_report)} は前の実行のレポートで、今回の結果ではない",
                  f"kbi {sub}: {screen(old_report)} is the report of an earlier run, not the result of this run"),
              file=sys.stderr)
    if isinstance(e, KeyboardInterrupt) and workers > 1:
        # 走っているワーカーのスレッドは止められず、終わるまで処理が残る。部分レポートは書いたので、ここで終える
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(EXIT_ERROR)


# --------------------------------------------------------------------------- サブコマンド

# files の画面の 1 行: 重みの値は比べていない (-q では出さない。レポートの results.claim_limits と同じ中身)
FILES_WEIGHTS_LINE = ("重みの値は比べていない (files は重みのテンソルを読まない)。「重みは同じ」「違いはテンプレートとコードだけ」は"
                      "このレポートからは言えない。重みは shape / quant static で比べる")
FILES_WEIGHTS_LINE_EN = ("Weight values were not compared (files does not read weight tensors). This report cannot show "
                         "that the weights are the same or that the only differences are in templates and code. "
                         "Compare weights with shape / quant static")
FILES_WEIGHTS_HASHED_LINE = ("重みは、ファイル全体の sha256 だけを比べた (--hash-weights。results.presence)。テンソルの値は"
                             "読んでいない。違いのあるファイルの中身は shape / quant static で比べる")
FILES_WEIGHTS_HASHED_LINE_EN = ("Weights were compared only by the sha256 of whole files (--hash-weights; "
                                "results.presence). Tensor values were not read. Compare the contents of files that "
                                "differ with shape / quant static")


def cmd_files(a, argv) -> int:
    from .checks import files as fc
    lang = getattr(a, "lang", DEFAULT_LANG)
    if a.no_base:
        if len(a.paths) != 1:
            raise UsageError(_tr(lang, "--no-base のときは派生 (フォルダか .gguf) を 1 つだけ渡す",
                                 "with --no-base, pass only one derivative (a folder or a .gguf)"))
        a.base, a.deriv = None, a.paths[0]
    else:
        if len(a.paths) != 2:
            raise UsageError(_tr(lang, "原盤と派生を渡す (原盤なしで点検するなら --no-base と派生だけ)",
                                 "pass the base and the derivative (to inspect without a base, pass --no-base and "
                                 "the derivative only)"))
        a.base, a.deriv = a.paths
        _exists(a.base, "原盤", lang=lang)
    _exists(a.deriv, "派生", lang=lang)
    t0 = time.monotonic()
    if os.path.isfile(a.deriv) and a.deriv.lower().endswith(".gguf"):
        if a.base is not None:             # 原盤との比較 (tokenizer・メタデータ) には gguf が要る
            _need("files (GGUF)", ["gguf"], lang)
        rep = fc.run_files_gguf(a.base, a.deriv)
    else:
        if a.base is None:
            if not os.path.isdir(a.deriv):
                raise UsageError(_tr(lang, "kbi files --no-base の派生はフォルダか .gguf",
                                     "the derivative for kbi files --no-base must be a folder or a .gguf"))
        elif not os.path.isdir(a.base) or not os.path.isdir(a.deriv):
            raise UsageError(_tr(lang, "kbi files の原盤と派生はフォルダ (派生が .gguf なら原盤は .gguf かフォルダ)",
                                 "the base and the derivative for kbi files must be folders (if the derivative is a "
                                 ".gguf, the base is a .gguf or a folder)"))
        rep = fc.run_files(a.base, a.deriv, manifest_name=None if a.no_manifest else a.manifest,
                           hash_weights=a.hash_weights, external=not a.no_external,
                           max_pickle_bytes=a.max_pickle_bytes)
    _write(a.out, rep, _runinfo(t0, argv))
    c = rep["results"]["counts"]
    if lang == "en":
        lines = [f"Findings: danger {c.get('danger', 0)} / warning {c.get('warning', 0)} / notice "
                 f"{c.get('notice', 0)} / info {c.get('info', 0)}  (status {rep['results'].get('status')})"]
        if rep["results"].get("mode") == "deriv_only":
            lines.append("Not compared with the base (--no-base): only the checks that need no base were run")
    else:
        lines = [f"所見の件数: danger {c.get('danger', 0)} / warning {c.get('warning', 0)} / notice "
                 f"{c.get('notice', 0)} / info {c.get('info', 0)}  (status {rep['results'].get('status')})"]
        if rep["results"].get("mode") == "deriv_only":
            lines.append("原盤との比較は未実施 (--no-base): 原盤が要らない検査だけを行った")
    if not a.quiet:                           # 何の配布物か (results.profile。観察だけ)
        lines += reporting.profile_lines(rep, lang)
    lines += reporting.notice_lines(rep, lang)    # 中身が detail にしか無い notice (取得の途中・検査していない大きなファイル)
    ext = rep["results"].get("external_scanners")
    if isinstance(ext, dict):                 # files.gguf には無い。レポートの値を表示するだけ
        lines.append(reporting._external_scanners_md(
            {"enabled": (rep.get("params") or {}).get("external_scanners"),
             **{t: (ext.get(t) or {}).get("status") for t in reporting.EXTERNAL_SCANNERS}}, lang).replace("**", ""))
    if not a.quiet:                           # 重みの値は比べていない (レポートの results.claim_limits と同じ中身)
        hashed = ((rep["results"].get("claim_limits") or {}).get("weight_files_sha256") or {}).get("compared")
        lines.append((FILES_WEIGHTS_HASHED_LINE_EN if hashed else FILES_WEIGHTS_LINE_EN) if lang == "en" else
                     (FILES_WEIGHTS_HASHED_LINE if hashed else FILES_WEIGHTS_LINE))
    lines += _guide_hints(rep, a.quiet, lang)
    return _summary("files", a.out, rep, lines, lang)


def cmd_shape(a, argv) -> int:
    from .checks import shape as sh
    from .core import partial
    lang = getattr(a, "lang", DEFAULT_LANG)
    _exists(a.base, "原盤", "dir", lang)
    _exists(a.deriv, "派生", "dir", lang)
    _at_least(a, lang, 1, "fit_components")
    if a.method == "torch":
        _need("shape --method torch", ["torch"], lang)
    if a.max_tensor_elements is not None and a.max_tensor_elements < 1:
        raise UsageError(_tr(lang, f"--max-tensor-elements は 1 以上の整数: {a.max_tensor_elements}",
                             f"--max-tensor-elements must be a positive integer: {a.max_tensor_elements}"))
    decl = _decl(a.decl, lang)
    t0 = time.monotonic()
    prog = _progress(a.quiet)
    old_rep = _old_report(a.out)
    # 途中経過のファイル: 1 行目が見出し、sha256 の照合が終わったら数え上げの結果と変更のあるテンソルの名前 (record)、
    # そのあと解析した行を 1 行ずつ。OS に止められても、そこまでの行は残る
    log = partial.ProgressLog(a.out, "shape", "row", header={"inputs": {"base": a.base, "deriv": a.deriv}})
    log.set("stage", "hashing")
    done = {"tensors": 0, "total": None}

    def on_diff(diff):
        log.record("diff", {"counts": diff["counts"], "keyset": diff["keyset"],
                            "changed_tensors": diff["changed_tensors"],
                            "note": diff.get("counts_rule") or "counted by the sha256 of the bytes of every tensor present on both sides; this "
                                    "count is complete even if the analysis of the changed tensors below is not"})
        log.set("stage", "analysis")
        done["adapter"] = "counts_rule" in diff

    def on_row(i, n, row):
        done["tensors"], done["total"] = i, n
        log.set("n_changed_tensors_reached", i)
        log.set("n_changed_tensors_to_analyze", n)
        log.add(row)

    sg = partial.SigtermAsInterrupt()
    try:
        with sg:
            rep = sh.run_shape(a.base, a.deriv, declaration=decl, method=a.method, device=a.device,
                               fit_components=a.fit_components, workers=a.workers, adapter=a.adapter,
                               only=a.only or None, vectors_out=a.vectors_out,
                               progress=(lambda s: prog(s)) if prog else None,
                               max_tensor_elements=a.max_tensor_elements, memory_guard=not a.no_memory_guard,
                               on_diff=on_diff, on_row=on_row, progress_lang=lang)
            with partial.DeferSignals() as dz:  # 書き出しと後始末は、シグナルで途中で切らない
                _write(a.out, rep, _runinfo(t0, argv, declaration_path=os.path.abspath(a.decl) if a.decl else None,
                                            vectors_out=os.path.abspath(a.vectors_out) if a.vectors_out else None))
                left = log.finish_ok()          # 消せなかった途中経過のファイル (警告だけ。完走は変わらない)
    except BaseException as e:                  # SIGTERM・Ctrl-C・検査の途中の例外: 未完の部分レポートを書いて終える
        if not log.items and not log.records and not isinstance(e, KeyboardInterrupt):
            log.finish_ok()                     # 数え上げより前の失敗 (入力の誤りなど) は部分レポートを残さない
        else:
            hashing = log.state.get("stage") == "hashing"
            c = (log.records.get("diff") or {}).get("counts")
            if c is not None and done.get("adapter"):   # アダプタが足す差: 数え上げはファイルの sha256 ではない
                txt = (f"アダプタが変える原盤のテンソルの数え上げ ({c['changed']:,} / {c['common']:,} 本) と、そのうち "
                       f"{done['tensors']:,} 本目に着いたところ ({len(log.items):,} 行)",
                       f"the count of the base tensors the adapter targets ({c['changed']:,} of {c['common']:,}) and the "
                       f"analysis up to tensor {done['tensors']:,} of them ({len(log.items):,} row(s))")
            elif c is None:
                txt = ("sha256 の照合の途中 (数え上げは終わっていない)", "nothing yet: it stopped while hashing, "
                       "before the count of changed tensors was complete")
            else:
                tot = done["total"] if done["total"] is not None else "?"
                txt = (f"sha256 の数え上げ (変更のあるテンソル {c['changed']:,} / 共通 {c['common']:,} 本) と、変更のある"
                       f"テンソル {tot} 本のうち {done['tensors']:,} 本目に着いたところ ({len(log.items):,} 行)",
                       f"the sha256 count ({c['changed']:,} tensors differ of {c['common']:,} common) and the "
                       f"analysis up to changed tensor {done['tensors']:,} of {tot} ({len(log.items):,} row(s))")
            _run_stopped(log, e, lang, "shape", tensors=True, workers=a.workers if hashing else 1, out=a.out,
                         old_report=old_rep, done_text=txt)
        raise
    finally:
        sg.restore()                            # 部分レポートを書き終えるまで、続くシグナルは無視していた
    _deferred_note(dz.received, lang, "shape")
    _cleanup_note(left, lang, "shape")
    lines = shape_lines(rep, lang)
    if a.vectors_out:
        lines.append(f"{(TEXTS_EN if lang == 'en' else TEXTS)['shape.vectors_line']}: {a.vectors_out}")
    lines += _guide_hints(rep, a.quiet, lang)
    return _summary("shape", a.out, rep, lines, lang, skip_notes=sh.adapter_verdict_notes(
        rep["results"]) + sh.skipped_verdict_notes(
        rep["results"].get("rows") or (), ((rep.get("params") or {}).get("max_tensor_elements") or {}).get("limit")))


def shape_lines(rep: dict, lang: str = DEFAULT_LANG) -> list:
    """shape の画面にだけ足す行 (レポートの JSON は変えない。判定・終了コードも変えない)。

    - 変更テンソルの数え上げ (sha256): 変更あり / 共通、変更なし、片方だけ。
    - アダプタだけのフォルダを渡されたので比べていないこと (あるときだけ)。
    - 値を解析した変更テンソルと、解析していない変更テンソル (理由ごとの本数)。
    - メモリの見張り・上限で飛ばしたテンソル (あるときだけ)。
    """
    r = rep.get("results") or {}
    n_changed = len(r.get("changed") or [])
    c = (r.get("diff") or {}).get("counts") or {}
    lines = [_tr(lang, f"変更テンソル: {n_changed} 件", f"Changed tensors: {n_changed}")]
    ad = r.get("adapter_delta")
    if ad:                                      # LoRA アダプタだけのフォルダ: アダプタが足す差を調べた
        lines = _adapter_delta_lines(c.get("changed", 0), c, ad, lang)
    elif c:
        lines[0] += _tr(lang, f" (共通 {c.get('common', 0):,} 本のうち。変更なし {c.get('unchanged', 0):,}、原盤だけ "
                              f"{c.get('only_in_base', 0):,}、派生だけ {c.get('only_in_deriv', 0):,}。バイトの sha256 の比べ)",
                        f" (of {c.get('common', 0):,} common; unchanged {c.get('unchanged', 0):,}; only in base "
                        f"{c.get('only_in_base', 0):,}; only in derivative {c.get('only_in_deriv', 0):,}; compared by "
                        "the sha256 of the bytes)")
    if r.get("adapter_only"):                   # アダプタだけのフォルダを渡されたときだけ
        lines.append(reporting.adapter_only_text(r["adapter_only"].get("adapter_config_in"), lang))
        nc = r.get("adapter_not_computed") or {}
        um = nc.get("unmatched") or {}
        if um.get("count"):
            lines.append(_tr(lang, f"原盤に相手の名前が無いアダプタのテンソル: {um['count']:,} 本、例 ",
                             f"Adapter tensors with no counterpart name in the base: {um['count']:,}, e.g. ")
                         + ", ".join(screen(n) for n in (um.get("examples") or [])[:3]))
        lines += _adapter_unsupported_lines(nc, "results.adapter_not_computed", lang) + _adapter_subfolder_lines(nc, lang)
    va = (r.get("claim_limits") or {}).get("values_analyzed")
    if va and va.get("n_changed_tensors"):
        by = va.get("not_analyzed_by_reason") or {}
        why = ", ".join(f"{k} {v:,}" for k, v in by.items())
        if va.get("n_changed_tensors_not_analyzed"):
            lines.append(_tr(lang, f"値を解析した変更テンソル: {va['n_changed_tensors_analyzed']:,} 本 / 解析していない: "
                                   f"{va['n_changed_tensors_not_analyzed']:,} 本 ({why})。解析していないテンソルは"
                                   "「違いがある」ことだけが分かっている",
                             f"Changed tensors whose values were analyzed: {va['n_changed_tensors_analyzed']:,}; not "
                             f"analyzed: {va['n_changed_tensors_not_analyzed']:,} ({why}). For a tensor that was not "
                             "analyzed, only the fact that it differs is known"))
        else:
            lines.append(_tr(lang, f"値を解析した変更テンソル: {va['n_changed_tensors_analyzed']:,} 本 (変更テンソルの全部)",
                             f"Changed tensors whose values were analyzed: {va['n_changed_tensors_analyzed']:,} (all "
                             "of the changed tensors)"))
    sk = r.get("skipped_too_large")
    if sk and sk.get("n_tensors"):              # --max-tensor-elements で飛ばしたテンソル (あるときだけ)
        names = [screen(t["tensor"]) for t in sk.get("tensors") or ()][:3]    # 画面に出すテンソル名は無害化する
        more = sk["n_tensors"] - len(names)
        nm_ja = "、".join(names) + (f" ほか {more} 本" if more > 0 else "")
        nm_en = ", ".join(names) + (f" and {more} more" if more > 0 else "")
        lines.append(_tr(lang, f"飛ばしたテンソル: {sk['n_tensors']} 本 (要素数の合計 {sk['n_elements']:,}、"
                               f"--max-tensor-elements {sk['limit']:,} を超えた。{nm_ja})。読んでおらず、解析していない。"
                               "解析できなかった変更に数えるので pass にはならない (results.skipped_too_large)",
                         f"skipped tensors: {sk['n_tensors']} ({sk['n_elements']:,} elements in all, above "
                         f"--max-tensor-elements {sk['limit']:,}; {nm_en}). They were not read and not analyzed, and "
                         "count as unanalyzed changes, so the run is never a pass (results.skipped_too_large)"))
    skm = r.get("skipped_memory")
    if skm and skm.get("n_tensors"):            # メモリの見張りで飛ばしたテンソル (あるときだけ)
        ts = list(skm.get("tensors") or ())[:3]
        more = skm["n_tensors"] - len(ts)
        nm_ja = "、".join(f"{screen(t['tensor'])} (見積もり {t['estimated_bytes'] / 1e9:.1f} GB)" for t in ts) + \
            (f" ほか {more} 本" if more > 0 else "")
        nm_en = ", ".join(f"{screen(t['tensor'])} (estimated {t['estimated_bytes'] / 1e9:.1f} GB)" for t in ts) + \
            (f" and {more} more" if more > 0 else "")
        b = ts[0]["budget_bytes"] / 1e9 if ts else 0.0
        lines.append(_tr(lang, f"メモリで飛ばしたテンソル: {skm['n_tensors']} 本 (要素数の合計 {skm['n_elements']:,}。"
                               f"{nm_ja}。使えるメモリから決めた枠 {b:.1f} GB に収まらないと見積もった)。読んでおらず、"
                               "解析していない。解析できなかった変更に数えるので pass にはならない (results.skipped_memory)。"
                               "空きの多い機械で流すか、--max-tensor-elements で上限を自分で決める",
                         f"tensors skipped for memory: {skm['n_tensors']} ({skm['n_elements']:,} elements in all; "
                         f"{nm_en}; estimated not to fit the budget of {b:.1f} GB set from the available memory). They "
                         "were not read and not analyzed, and count as unanalyzed changes, so the run is never a pass "
                         "(results.skipped_memory). Run on a machine with more free memory, or set a limit yourself "
                         "with --max-tensor-elements"))
    if (rep.get("_runinfo") or {}).get("memory_guard_not_applied"):     # 本体には無い (runinfo にだけ書く)
        lines.append(_tr(lang, "メモリの見張りは働かなかった: この機械では使えるメモリを読めなかった。大きなテンソルで"
                               "メモリが足りなくなるなら --max-tensor-elements で上限を決める",
                         "the memory guard did not work: the available memory could not be read on this machine; if "
                         "large tensors run out of memory, set a limit with --max-tensor-elements"))
    return lines


def _adapter_delta_lines(n_changed: int, c: dict, ad: dict, lang: str) -> list:
    """shape の画面: アダプタが足す差を調べたことと、対象・相手なし・未対応の本数 (名前は無害化する)。"""
    um = ad.get("unmatched") or {}
    lines = [reporting.adapter_delta_text(lang),
             _tr(lang, f"アダプタが変える原盤のテンソル: {n_changed:,} 本 (原盤 {c.get('base_tensors', 0):,} 本のうち)。相手の無い"
                       f"アダプタのテンソル: {um.get('count', 0):,} 本",
                 f"Base tensors the adapter targets: {n_changed:,} (of {c.get('base_tensors', 0):,}); adapter tensors with no "
                 f"counterpart: {um.get('count', 0):,}")]
    if um.get("count"):
        lines[-1] += _tr(lang, "、例 ", ", e.g. ") + ", ".join(screen(n) for n in um["examples"][:3])
    rn = ad.get("renamed") or {}
    if rn.get("count"):
        x = rn["examples"][0]
        lines.append(_tr(lang, f"名前の接頭辞を読み替えて原盤に当てたもの: {rn['count']:,} 個、例 ",
                         f"Matched to the base with another name prefix: {rn['count']:,}, e.g. ")
                     + f"{screen(x['adapter'])} -> {screen(x['base'])}")
    for x in (ad.get("tied_output_layer") or {}).get("examples") or []:
        lines.append(_tr(lang, "出力層は埋め込みと重みを共有しているので、出力層への差を埋め込みに足して調べた: ",
                         "The output layer shares its weight with the token embedding, so its difference was examined on the "
                         "embedding: ") + f"{screen(x['adapter'])} -> {screen(x['base'])}")
    if ad.get("separate_output_layer"):
        lines.append(_tr(lang, "埋め込みを丸ごと置き換えるので、マージすると出力層が別のテンソルになる。加わるテンソルに数えた: ",
                         "The token embedding is replaced, so a merge makes the output layer a tensor of its own; counted as an "
                         "added tensor: ") + screen(ad["separate_output_layer"]["tensor"]))
    nc = ad.get("direction_not_confirmed") or {}
    if nc.get("count"):
        lines.append(reporting.adapter_direction_text(nc["count"], ", ".join(screen(n) for n in nc["examples"][:3]), lang))
    ow = ad.get("fan_in_fan_out_not_followed") or {}
    if ow.get("count"):
        lines.append(_tr(lang, f"設定の fan_in_fan_out と違う向きに決めたもの (重みの形・原盤の構造・ほかの層から): {ow['count']:,} 個、例 ",
                         f"Direction that differs from fan_in_fan_out (from the shapes, the structure of the base or the other layers): {ow['count']:,}, e.g. ")
                     + screen(ow["examples"][0]))
    return lines + _adapter_unsupported_lines(ad, "results.adapter_delta", lang) + _adapter_subfolder_lines(ad, lang)


def _adapter_subfolder_lines(ad: dict, lang: str) -> list:
    """下のフォルダにある、読んでいないアダプタ (あるときだけ)。"""
    sf = ad.get("adapters_in_subfolders") or {}
    if not sf.get("count"):
        return []
    names = ", ".join(screen(n) for n in sf["examples"][:3])
    return [reporting.adapter_subfolder_text(sf["count"], names, lang)]


def _adapter_unsupported_lines(ad: dict, where: str, lang: str) -> list:
    """アダプタの中の、この版が計算できない部品 (種類ごとに 1 行、先頭 3 種類)。"""
    from .checks.shape_adapter import KINDS_JA, reason_ja
    return [_tr(lang, f"計算できない部品: {KINDS_JA.get(u['kind'], u['kind'])} {u['count']:,} 個、例 {screen(u['examples'][0])} "
                      f"(理由: {screen(reason_ja(u['reason']))}。一覧は {where}.unsupported)",
                f"Cannot be computed: {u['kind']}, {u['count']:,}, e.g. {screen(u['examples'][0])} "
                f"(reason: {screen(u['reason'])}; list: {where}.unsupported)")
            for u in (ad.get("unsupported") or [])[:3]]


def cmd_report(a, argv) -> int:
    lang = getattr(a, "lang", DEFAULT_LANG)
    try:
        if lang == DEFAULT_LANG:          # 既定は今までと同じ呼び方 (差し替えた関数でも動くように)
            loaded = reporting.load_reports(a.reports)
            merged = reporting.merge_reports(loaded, require=a.require)
        else:
            loaded = reporting.load_reports(a.reports, lang)
            merged = reporting.merge_reports(loaded, require=a.require, lang=lang)
    except reporting.MergeInputError as e:
        raise UsageError(str(e)) from None
    md = a.md or (os.path.splitext(a.out)[0] + ".md")
    reporting.write_merged(a.out, md, merged)
    if lang == "en":
        return _report_screen_en(a, merged, md)
    ov = merged["results"]["overall"]
    _say(f"kbi report: 総合 {reporting.OUTCOME_JA[ov['outcome']]} (終了コード {ov['exit_code']})")
    for e in merged["results"]["checks"]:
        _say(f"  {e['check']:<14} {reporting.OUTCOME_JA[e['outcome']]:<10} verdict {e['verdict']}  "
              f"({e['file']})")
    for x in merged["results"].get("reference") or []:
        _say(f"  [参考・総合に数えない] {x['check']:<14} verdict {x['verdict']}  ({x['file']})  {x['note']}")
    nr = merged["results"]["not_run"]
    _say("  実施していない検査: " + (", ".join(x["check"] for x in nr) if nr else "なし"))
    can = [x["check"] for x in nr if x.get("applicable")]
    if any("applicable" in x for x in nr):    # 素性から決められたときだけ (コマンドの形と理由は判定資料にある)
        _say("    うち、この組で実行できるもの: " + (", ".join(can) if can else "なし") + " (コマンドの形と、実行できない理由は判定資料に)")
    if nr and not a.require:
        _say("  注意: この総合は実施した検査の範囲に限る。受入の判断には --require で必要な検査を指定する")
    w = merged["results"].get("weights_comparison")
    if w:                                     # 重みを比べたか (まとめの results.weights_comparison と同じ中身)
        _say(f"  重みの比較: {reporting.weights_head(w, 'ja')}。{w['statement']}")
    for r in ov.get("reasons") or []:
        _say(f"  理由: {r}")
    _say(f"  判定資料: {a.out} / {md}")
    if merged["results"].get("finding_guide"):
        _say(f"  所見の読み方: 判定資料 {os.path.basename(md)} の「所見の読み方」の節 (この資料に出た所見だけ) と、"
              f"README の「所見の読み方」(docs/findings.ja.md) を参照")
    if merged["results"].get("coverage_gaps"):
        _say("  読まなかった・読み切れなかったものの解説: 同じ資料の「読まなかった・読み切れなかったもの」の節")
    return ov["exit_code"]


def _report_screen_en(a, merged: dict, md: str) -> int:
    ov = merged["results"]["overall"]
    _say(f"kbi report: overall {reporting.OUTCOME_EN[ov['outcome']]} (exit code {ov['exit_code']})")
    for e in merged["results"]["checks"]:
        _say(f"  {e['check']:<14} {reporting.OUTCOME_EN[e['outcome']]:<27} verdict {e['verdict']}  "
              f"({e['file']})")
    for x in merged["results"].get("reference") or []:
        _say(f"  [reference, not counted] {x['check']:<14} verdict {x['verdict']}  ({x['file']})  {x['note']}")
    nr = merged["results"]["not_run"]
    _say("  Checks not run: " + (", ".join(x["check"] for x in nr) if nr else "none"))
    can = [x["check"] for x in nr if x.get("applicable")]
    if any("applicable" in x for x in nr):
        _say("    of these, can be run on this pair: " + (", ".join(can) if can else "none")
             + " (commands, and why the others cannot be run: in the decision record)")
    if nr and not a.require:
        _say("  Note: this overall result covers only the checks that were run. For an acceptance decision, name the "
              "required checks with --require")
    w = merged["results"].get("weights_comparison")
    if w:
        _say(f"  Weight comparison: {reporting.weights_head(w, 'en')}. {w['statement']}")
    for r in ov.get("reasons") or []:
        _say(f"  Reason: {r}")
    _say(f"  Decision record: {a.out} / {md}")
    if merged["results"].get("finding_guide"):
        _say(f"  How to read findings: the \"How to read findings\" section of the decision record "
              f"{os.path.basename(md)} (only the findings in this record) and \"How to read findings\" in the "
              f"README (docs/findings.md)")
    if merged["results"].get("coverage_gaps"):
        _say("  Explanations of what was not inspected or only partly inspected: the \"Not inspected or only partly "
              "inspected\" section of the same record")
    return ov["exit_code"]


# --------------------------------------------------------------------------- 引数

# ヘルプの末尾の合否の文 (終了コードの説明の後ろ。登録モジュールが検査ごとの文に差し替えることがある)
EPILOG_JUDGE = "合否は宣言ファイル (--decl) の節で決まる。各節の fail 側の既定のほかには、測った値に既定の閾値を持たない。"
EPILOG_JUDGE_EN = ("Pass or fail is decided by the sections of the declaration file (--decl). Apart from the fail-side\n"
                   "defaults of each section, kbi has no built-in thresholds on the measured values.")
EPILOG = """終了コード:
  0  完了し、要調査の所見なし (verdict pass / consistent_with_self_measurement。files は danger・warning 0 件)
  1  要調査の所見あり (verdict fail。files は danger か warning が 1 件以上)
  2  使い方や環境の誤り (引数、入力が無い、追加依存が無い、宣言ファイルの誤り、safetensors の重みが無い)
  3  判定できない (verdict not_judged / partial。宣言なしを含む。files --no-base で所見が無い場合も)
  4  検査の途中で想定外の失敗
""" + EPILOG_JUDGE
EPILOG_EN = """Exit codes:
  0  completed, no findings to investigate (verdict pass / consistent_with_self_measurement; for files, zero danger
     and zero warning)
  1  findings to investigate (verdict fail; for files, at least one danger or warning)
  2  usage or environment error (arguments, missing input, missing optional dependency, error in the declaration
     file, no safetensors weights)
  3  undetermined (verdict not_judged / partial, including no declaration; also files --no-base with no findings)
  4  unexpected failure during a check
""" + EPILOG_JUDGE_EN
LANG_HELP = ("人が読む出力 (画面の文とまとめの文) の言語: ja (既定) か en",
             "language of the human-readable output (screen and merged report): ja (default) or en")


def _common(p, decl=True):
    p.add_argument("-o", "--out", required=True, help=_h("レポート (JSON) の書き出し先", "where to write the report (JSON)"))
    if decl:
        p.add_argument("--decl", help=_h("宣言ファイル (JSON か YAML。YAML は追加依存 yaml が要る)。無ければ verdict は "
                                         "not_judged",
                                         "declaration file (JSON, or YAML with the yaml extra); without it the "
                                         "verdict is not_judged"))
    p.add_argument("-q", "--quiet", action="store_true", help=_h("途中経過を出さない", "do not show progress"))


def _prog_name() -> str:
    """表示に使うコマンド名。商品名は Assay (コマンド assay)。旧名 kbi で呼ばれたときだけ kbi と表示する。"""
    return "kbi" if os.path.basename(sys.argv[0] or "") == "kbi" else "assay"


def _setup_files(p) -> None:
    p.add_argument("paths", nargs="+", metavar="BASE DERIV",
                   help=_h("原盤 (フォルダ。派生が .gguf なら .gguf も可) と派生 (フォルダか .gguf)。"
                           "--no-base なら派生だけ",
                           "the base (a folder, or a .gguf if the derivative is a .gguf) and the derivative (a folder "
                           "or a .gguf); only the derivative with --no-base"))
    p.add_argument("--no-base", action="store_true",
                   help=_h("原盤なしで派生だけを点検する (原盤が要らない検査だけ。所見が無くても終了コード 3)",
                           "inspect only the derivative without a base (only the checks that need no base; exit "
                           "code 3 even with no findings)"))
    _common(p, decl=False)
    p.add_argument("--manifest", default="FETCH_MANIFEST.json",
                   help=_h("取得記録のファイル名", "file name of the fetch manifest"))
    p.add_argument("--no-manifest", action="store_true", help=_h("取得記録を使わない", "do not use the fetch manifest"))
    p.add_argument("--hash-weights", action="store_true",
                   help=_h("重みファイルも sha256 を取る", "also compute the sha256 of weight files"))
    p.add_argument("--no-external", action="store_true",
                   help=_h("picklescan / ModelScan を使わない", "do not use picklescan / ModelScan"))
    p.add_argument("--max-pickle-bytes", type=int, default=_limits.DEFAULT_MAX_PICKLE_BYTES,
                   help=_h("pickle の走査で読むバイト数の上限 (既定 256MiB。1 つのファイル、zip なら 1 つの要素ごと。超えた部分は"
                           "読まず、読み切れなかったことを所見と被覆に出す。外部スキャナには効かない)",
                           "limit on the bytes read by the pickle scan (default 256MiB, per file or per zip member); "
                           "the part beyond it is not read, and this is reported as a finding and in the coverage "
                           "(it does not apply to the external scanners)"))
    p.set_defaults(fn=cmd_files)


def _setup_shape(p) -> None:
    p.add_argument("base", help=_h("原盤のフォルダ (safetensors)", "base folder (safetensors)"))
    p.add_argument("deriv", help=_h("派生のフォルダ (safetensors)", "derivative folder (safetensors)"))
    _common(p)
    p.add_argument("--method", choices=("numpy", "torch"), default="numpy",
                   help=_h("SVD の経路 (既定 numpy。torch は GPU 用)", "SVD path (default numpy; torch is for GPUs)"))
    p.add_argument("--device", default="cuda:0", help=_h("--method torch のデバイス", "device for --method torch"))
    p.add_argument("--fit-components", type=int,
                   help=_h("当てはめる成分数 K (既定は宣言、無ければ 1)",
                           "number of components K to fit (default from the declaration, otherwise 1)"))
    p.add_argument("--workers", type=int, default=4,
                   help=_h("テンソルの sha256 を同時に計算する数 (スレッド。既定 4。レポートはこの数によらない)",
                           "number of tensors hashed (sha256) at the same time (threads; default 4); the report "
                           "does not depend on this number"))
    p.add_argument("--adapter", help=_h("アダプタ名 (既定は config から自動)",
                                        "adapter name (default: chosen automatically from config)"))
    p.add_argument("--only", nargs="*", help=_h("解析するテンソル名を限定 (部分実行 → partial)",
                                                "limit the tensor names to analyze (partial run → partial)"))
    p.add_argument("--vectors-out", help=_h(TEXTS["shape.vectors_out"], TEXTS_EN["shape.vectors_out"]))
    p.add_argument("--max-tensor-elements", type=int, metavar="N",
                   help=_h("要素数が N を超える変更テンソルを読まずに飛ばす (メモリの上限のため)。指定すると、既定のメモリの"
                           "見張りの代わりにこの上限だけを使う。飛ばしたテンソルは「変更あり」に数えるが解析しておらず、"
                           "解析できなかった変更として扱う (宣言ありでは既定で fail、宣言なしでは判定なし。pass には"
                           "ならない)",
                           "skip changed tensors with more than N elements without reading them (to bound memory); "
                           "when given, this limit is used instead of the default memory guard. Skipped tensors are "
                           "counted as changed but not analyzed, and count as unanalyzed changes (fail by default "
                           "with a declaration, not judged without one; never a pass)"))
    p.add_argument("--no-memory-guard", action="store_true",
                   help=_h("メモリの見張りを止める。既定 (--max-tensor-elements なし) では、変更テンソルを読む前に解析に"
                           "要るメモリを要素数から見積もり、そのとき使えるメモリの 8 割に収まらないテンソルを読まずに"
                           "飛ばす (飛ばしたテンソルは解析しておらず、画面とレポートに出し、pass にはならない)",
                           "turn off the memory guard. By default (without --max-tensor-elements), the memory the "
                           "analysis of a changed tensor needs is estimated from its number of elements before it is "
                           "read, and a tensor that does not fit in 80%% of the memory available at that moment is "
                           "skipped without reading it (skipped tensors are not analyzed, are shown on screen and in "
                           "the report, and the run is never a pass)"))
    p.set_defaults(fn=cmd_shape)


def _setup_report(p) -> None:
    p.add_argument("reports", nargs="+", help=_h("各検査のレポート (kbi.report/0.3 の JSON)",
                                                 "reports of the checks (kbi.report/0.3 JSON)"))
    p.add_argument("-o", "--out", required=True,
                   help=_h("判定資料 (JSON) の書き出し先", "where to write the decision record (JSON)"))
    p.add_argument("--md", help=_h("Markdown の書き出し先 (既定は --out の拡張子を .md にしたもの)",
                                   "where to write the Markdown (default: --out with the extension changed to .md)"))
    if _HELP_LANG == "en":
        ref = (f" {', '.join(sorted(reporting.REFERENCE_CHECKS))} cannot be given (reference only)."
               if reporting.REFERENCE_CHECKS else "")
        p.add_argument("--require", nargs="*", default=[], metavar="CHECK",
                       help="required checks (" + ", ".join(sorted(reporting.CHECK_GROUPS)) + "); if one is missing, "
                            "the overall result is \"undetermined\". Always give this when you use the result for an "
                            "acceptance decision." + ref)
    else:
        ref = (f"{', '.join(sorted(reporting.REFERENCE_CHECKS))} は指定できない (参考扱い)"
               if reporting.REFERENCE_CHECKS else "")
        p.add_argument("--require", nargs="*", default=[], metavar="検査名",
                       help="必須の検査 (" + ", ".join(sorted(reporting.CHECK_GROUPS)) + ")。無ければ総合は"
                            "「判定できない」。受入の判断に使うときは必ず指定する。" + ref)
    p.set_defaults(fn=cmd_report)


SUBCOMMAND_SETUP.update({"files": _setup_files, "shape": _setup_shape, "report": _setup_report})
# --lang を受け付けるサブコマンド (画面とまとめの文を英語にできるもの)。登録モジュールのサブコマンドは
# register_subcommand(..., lang=True) で足す (サブコマンドの下にさらに分かれるものは、その下の解析器に _lang_option を付ける)
LANG_SUBCOMMANDS = ("files", "shape", "report")


def _lang_option(p) -> None:
    """サブコマンドの後ろに書ける --lang (既定は付けない。最上位の --lang の値を上書きしないため)。"""
    p.add_argument("--lang", choices=LANGS, default=argparse.SUPPRESS, help=_h(*LANG_HELP))


def _subcommand_help(name: str) -> str:
    if _HELP_LANG == "en" and name in SUBCOMMAND_HELP_EN:
        h = SUBCOMMAND_HELP_EN[name]
        if name == "report" and reporting.REFERENCE_CHECKS:
            h += f" ({', '.join(reporting.REFERENCE_CHECKS)} only in the reference section)"
        return h
    h = SUBCOMMAND_HELP[name]
    if name == "report" and reporting.REFERENCE_CHECKS:
        h += f" ({', '.join(reporting.REFERENCE_CHECKS)} は参考欄のみ)"
    return h


def build_parser(available=None, lang: str = DEFAULT_LANG) -> argparse.ArgumentParser:
    """引数の解析器。``available`` (サブコマンド名の集まり) に無いサブコマンドは登録しない
    (既定は ``available_subcommands()``。登録したサブコマンドのモジュールがすべてある版では全サブコマンド)。
    ``lang`` はヘルプの文の言語 (解析の結果には関わらない)。"""
    global _HELP_LANG
    avail = set(available_subcommands() if available is None else available)
    _HELP_LANG = reporting.check_lang(lang)
    try:
        epilog = EPILOG_EN if lang == "en" else EPILOG
        ap = argparse.ArgumentParser(
            prog=_prog_name(), description=_h("Assay — 派生 LLM 重みの受入検査 (申告された改変と中身の照合)",
                                              "Assay — acceptance inspection of derived LLM weights (checking the "
                                              "contents against the declared modifications)"),
            epilog=epilog, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
        ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
        ap.add_argument("--lang", choices=LANGS, default=DEFAULT_LANG, help=_h(*LANG_HELP))
        sp = ap.add_subparsers(dest="cmd", metavar=_h("<サブコマンド>", "<subcommand>"))
        sp.required = True
        for name in SUBCOMMAND_HELP:
            if name not in avail:            # 登録しない
                continue
            h = _subcommand_help(name)
            p = sp.add_parser(name, help=h, description=h, epilog=epilog,
                              formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
            SUBCOMMAND_SETUP[name](p)
            if name in LANG_SUBCOMMANDS:
                _lang_option(p)
    finally:
        _HELP_LANG = DEFAULT_LANG
    return ap


def _argv_lang(argv) -> str:
    """解析の前に、ヘルプとエラー文の言語を argv から拾う (--lang en / --lang=en。不正な値なら既定)。"""
    lang = DEFAULT_LANG
    for i, x in enumerate(argv):
        if x == "--":
            break
        v = argv[i + 1] if x == "--lang" and i + 1 < len(argv) else x[7:] if x.startswith("--lang=") else None
        if v in LANGS:
            lang = v
    return lang


def _usage_error_types() -> tuple:
    """終了コード 2 で終える例外の型 (登録したもののうち、この配布物にあるもの)。"""
    return tuple(t for t in (f() for f in USAGE_ERROR_TYPES) if t is not None)


# gguf パッケージが知らない型の番号で GGUF を開いたときの例外の文 (例 "np.uint32(42) is not a valid
# GGMLQuantizationType")。番号を拾って言い換えの 1 行を足す (元の例外の文も出す。終了コードは 4 のまま)
_UNKNOWN_GGML_TYPE = re.compile(r"(\d+)\)? is not a valid GGMLQuantizationType")


# 入力の大きさの上限・形式の誤りで読むのを止めたときの理由コードの言い換え (GGUFLayoutError の reason → (日, 英))
_LAYOUT_HINTS = {
    "too_many_tensors": ("この GGUF のテンソルの数が、読む上限を超える (正当なモデルでは届かない数)",
                         "this GGUF declares more tensors than the limit Assay reads (legitimate models do not "
                         "reach it)"),
    "too_many_kv": ("この GGUF のメタデータ (KV) の数が、読む上限を超える",
                    "this GGUF declares more metadata (KV) entries than the limit Assay reads"),
    "kv_array_too_long": ("この GGUF のメタデータ (KV) の配列 1 つの要素数が上限を超える (正当な語彙の配列では届かない)",
                          "a metadata (KV) array in this GGUF has more elements than the limit (vocabulary arrays of "
                          "legitimate models do not reach it)"),
    "kv_arrays_too_large": ("この GGUF のメタデータ (KV) の配列の要素数の合計が上限を超える",
                            "the metadata (KV) arrays of this GGUF have more elements in total than the limit"),
    "kv_string_too_long": ("この GGUF のメタデータ (KV) の文字列 1 つの長さが上限を超える",
                           "a metadata (KV) string in this GGUF is longer than the limit"),
}


def _exception_hint(e: BaseException, lang: str = DEFAULT_LANG) -> str | None:
    """想定外の失敗の文の下に足す言い換え (当てはまらなければ None)。"""
    if type(e).__name__ == "GGUFLayoutError" and getattr(e, "reason", None) in _LAYOUT_HINTS:
        ja, en = _LAYOUT_HINTS[e.reason]
        return _tr(lang, ja + "ので、読むのを止めた。files でこのファイルを確かめる",
                   en + ", so Assay stopped reading it; check the file with files")
    if type(e).__name__ == "SafetensorsFormatError" and str(e).endswith(" overlap"):
        return _tr(lang, "この safetensors のファイルの中で、2 つのテンソルのバイト範囲が重なっている (公式の読み手も"
                         "拒む形) ので、読むのを止めた。files でこのファイルを確かめる",
                   "two tensors in this safetensors file have overlapping byte ranges (the official reader also "
                   "rejects this), so Assay stopped reading it; check the file with files")
    m = _UNKNOWN_GGML_TYPE.search(str(e)) if isinstance(e, ValueError) else None
    if not m:
        return None
    try:
        from importlib.metadata import version
        ver = version("gguf")
    except Exception:                    # noqa: BLE001 - 版が分からなくても言い換えは出す
        ver = None
    v_ja, v_en = (f" (版 {ver}) ", f" (version {ver})") if ver else ("", "")
    return _tr(lang, f"この GGUF のテンソルの型の番号 {m.group(1)} を、入っている gguf パッケージ{v_ja}が知らない",
               f"the installed gguf package{v_en} does not know the tensor type number {m.group(1)} in this GGUF")


def main(argv=None) -> int:
    partial = None
    if _module_file_exists("core.partial"):              # 途中経過を書く検査を含まない配布物には無い
        from .core import partial
        partial.process_exits_after_main(argv is None)   # 引数なしはコマンドとして動いている (終われば、プロセスも終わる)
    argv = list(sys.argv[1:] if argv is None else argv)
    hl = _argv_lang(argv)
    ap = build_parser(lang=hl) if hl != DEFAULT_LANG else build_parser()
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:              # argparse: --help / --version は 0、使い方の誤りは 2
        return int(e.code or 0) if isinstance(e.code, int) else EXIT_USAGE
    lang = getattr(a, "lang", DEFAULT_LANG)
    try:
        return int(a.fn(a, argv))
    except UsageError as e:
        print(f"kbi: {screen(e, _limits.SCREEN_ERROR_MAX_CHARS)}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:
        print(_tr(lang, "kbi: 中断しました", "kbi: interrupted"), file=sys.stderr)
        if partial is not None:
            partial.ignore_signals_until_exit()
        return EXIT_ERROR
    except Exception as e:               # noqa: BLE001 - 想定外の失敗は 4 で終える
        types = _usage_error_types()
        if types and isinstance(e, types):          # 検査に進む前の入力の事前確認の失敗は 2
            print(f"kbi: {screen(_err_text(e, lang), _limits.SCREEN_ERROR_MAX_CHARS)}", file=sys.stderr)
            return EXIT_USAGE
        cmd = f"{a.cmd} {a.mode}" if a.cmd == "quant" else a.cmd        # quant static / quant cross
        if lang == "en":
            print(f"kbi {cmd}: failed during the check: {type(e).__name__}: "
                  f"{screen(_err_text(e, lang), _limits.SCREEN_ERROR_MAX_CHARS)}", file=sys.stderr)
        else:
            print(f"kbi {cmd}: 検査の途中で失敗しました: {type(e).__name__}: {screen(e, _limits.SCREEN_ERROR_MAX_CHARS)}",
                  file=sys.stderr)
        hint = _exception_hint(e, lang)
        if hint:
            print(f"  {hint}", file=sys.stderr)
        if os.environ.get("KBI_TRACEBACK"):         # トレースバックを標準エラーに出す (終了コードは 4 のまま)
            import traceback
            traceback.print_exc(file=sys.stderr)
        return EXIT_ERROR


_extend(sys.modules[__name__])


if __name__ == "__main__":
    # python -m kbi.cli: このファイルは __main__ という別の名前で読まれ、登録モジュールが足すサブコマンドを持たないので、
    # パッケージの中の kbi.cli (python -m kbi と同じもの) を実行する
    from .cli import main as _main
    sys.exit(_main())
