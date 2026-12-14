"""サブコマンド quant (static / cross) と behavior の CLI。

``kbi._registry`` が ``kbi.cli.register_subcommand`` で登録する (名前・ヘルプ・要るモジュールは ``kbi._registry``
の ``SUBCOMMANDS``。引数の定義 ``setup_*`` は解析器を作るときに呼ぶ)。
共通の部品 (``_exists``、``_need``、``_decl``、``_write``、``_summary`` など) は ``kbi.cli`` のものを使う。
transformers で読むフォルダの事前確認・スレッド数・GPU ごとのメモリの上限の部品 (``_hf_model_dir``・``_set_threads``・
``_max_memory``・``_hf_opts``) はほかの登録モジュールのサブコマンドからも使う。
画面・エラー・ヘルプの文は ``--lang en`` で英語になる (既定の日本語の文は変えない)。
"""
from __future__ import annotations

import argparse
import time

from . import cli
from .core.safetext import screen
from .cli import (DEFAULT_LANG, UsageError, _common, _decl, _exists, _h, _need, _progress, _runinfo, _summary,
                  _tr, _write)

# 依存不足の案内で重ねる extras (kbi.cli._need の deps)。transformers で実行する経路は torch・jinja2 も hf で、
# llama-cpp-python で実行する経路は jinja2・gguf も run で入る (shape の torch は extras torch のまま)
HF_DEPS = {"torch": ("torch", "hf"), "jinja2": ("jinja2", "hf")}
RUN_DEPS = {"jinja2": ("jinja2", "run"), "gguf": ("gguf", "run")}


def _lang(a) -> str:
    return getattr(a, "lang", DEFAULT_LANG)


def _hf_model_dir(path: str, what: str, lang: str = DEFAULT_LANG) -> None:
    """transformers で読むフォルダの事前確認 (safetensors だけを読む)。通らなければ終了コード 2。
    transformers を import する前に呼ぶ (``kbi.runners.hf_safety`` は標準ライブラリだけを使う)。"""
    from .runners.hf_safety import WeightsFormatError, check_model_dir
    try:
        check_model_dir(path)
    except WeightsFormatError as e:
        if lang == "en":
            raise UsageError(f"{cli.WHAT_EN.get(what, what)}: {cli._err_text(e, lang)}") from None
        raise UsageError(f"{what}: {e}") from None


def _set_threads(n):
    if n:
        import torch
        torch.set_num_threads(int(n))


def _max_memory(a):
    if not getattr(a, "max_gpu_mem", None):
        return None
    import torch
    mm = {i: a.max_gpu_mem for i in range(torch.cuda.device_count())}
    mm["cpu"] = a.cpu_mem
    return mm


def _hf_opts(p, device_default="cpu", bilingual=False):
    """transformers で読む検査の共通の引数。bilingual が真ならヘルプを --lang に合わせる (偽なら日本語だけ)。"""
    h = _h if bilingual else (lambda ja, en: ja)
    p.add_argument("--dtype", default="bfloat16", help=h("読み込む dtype (既定 bfloat16)",
                                                         "dtype to load (default bfloat16)"))
    p.add_argument("--device-map", default=device_default,
                   help=h(f"transformers の device_map (既定 {device_default}。例 cuda:0 / auto)",
                          f"device_map for transformers (default {device_default}; e.g. cuda:0 / auto)"))
    p.add_argument("--max-gpu-mem", help=h("device_map auto のときの GPU ごとの上限 (例 7GiB)",
                                           "per-GPU memory limit with device_map auto (e.g. 7GiB)"))
    p.add_argument("--cpu-mem", default="64GiB", help=h("--max-gpu-mem と併用する主記憶の上限 (既定 64GiB)",
                                                        "main memory limit used together with --max-gpu-mem "
                                                        "(default 64GiB)"))


def _weights_format_error():
    """``runners.hf_safety.WeightsFormatError`` (runners を含まない配布物では None)。"""
    if not cli._module_file_exists("runners.hf_safety"):
        return None
    from .runners.hf_safety import WeightsFormatError
    return WeightsFormatError


def _chat_template_error():
    """``runners.base.ChatTemplateError`` (jinja2 の版が古い・描画の上限を超えた。runners を含まない配布物では None)。"""
    if not cli._module_file_exists("runners.base"):
        return None
    from .runners.base import ChatTemplateError
    return ChatTemplateError


# --------------------------------------------------------------------------- サブコマンド

def cmd_quant(a, argv) -> int:
    if a.mode == "static":
        return _quant_static(a, argv)
    return _quant_cross(a, argv)


def _quant_static(a, argv) -> int:
    lang = _lang(a)
    _exists(a.full, "フル精度版", lang=lang)
    _exists(a.quant, "量子化版", lang=lang)
    for p in a.full_alt or ():
        _exists(p, "フル精度版", lang=lang)
    if any(str(p).endswith(".gguf") for p in (a.full, a.quant, *(a.full_alt or ()))):
        _need("quant static (GGUF)", ["gguf"], lang)
    if a.spectral_device:
        _need("quant static --spectral-device", ["torch"], lang)
    if a.max_tensor_elements is not None and a.max_tensor_elements < 1:
        raise UsageError(_tr(lang, f"--max-tensor-elements は 1 以上の整数: {a.max_tensor_elements}",
                             f"--max-tensor-elements must be a positive integer: {a.max_tensor_elements}"))
    from .checks import quantstatic as qs
    from .core import partial
    decl = _decl(a.decl, lang)
    _split_shard_note(a.quant, a.full, a.full_alt, lang)
    t0 = time.monotonic()
    prog = _progress(a.quiet)
    old_rep = _old_report(a.out)
    log = partial.ProgressLog(a.out, "quantstatic", "tensor",
                              header={"inputs": {"full": [a.full, *(a.full_alt or ())], "quant": a.quant}})
    sg = partial.SigtermAsInterrupt()
    try:
        with sg:
            rep = qs.run_quantstatic(a.full, a.quant, names=a.names or None, declaration=decl,
                                     spectral=not a.no_spectral, requant=not a.no_requant, workers=a.workers,
                                     spectral_device=a.spectral_device,
                                     progress=(lambda i, n, s: prog(f"{i}/{n} {s}")) if prog else None,
                                     full_alt=a.full_alt or None, max_tensor_elements=a.max_tensor_elements,
                                     memory_guard=not a.no_memory_guard,
                                     on_row=lambda i, n, r: log.add(r, n))
            with partial.DeferSignals() as dz:  # 書き出しと後始末は、シグナルで途中で切らない
                _write(a.out, rep, _runinfo(t0, argv))
                left = log.finish_ok()          # 消せなかった途中経過のファイル (警告だけ。完走は変わらない)
    except qs.NamesSelectError as e:
        log.finish_ok()                         # 何も測っていない (途中経過も部分レポートも残さない)
        head, details = _names_zero_text(e, lang)
        import sys
        print(f"kbi: {head}", file=sys.stderr)
        for ln in details:                      # 候補の行 (名前は無害化済み)
            print("  " + ln, file=sys.stderr)
        return cli.EXIT_USAGE
    except BaseException as e:                  # SIGTERM・Ctrl-C・検査の途中の例外: 未完の部分レポートを書いて終える
        if not log.items and not isinstance(e, KeyboardInterrupt):
            log.finish_ok()                     # 1 本も測る前の失敗 (入力の誤りなど) は部分レポートを残さない
        else:
            _quant_stopped(log, e, lang, "quant static", tensors=True, workers=a.workers, out=a.out,
                           old_report=old_rep)
        raise
    finally:
        sg.restore()                            # 部分レポートを書き終えるまで、続くシグナルは無視していた
    _deferred_note(dz.received, lang, "quant static")
    _cleanup_note(left, lang, "quant static")
    return _summary("quant static", a.out, rep, quant_static_lines(rep, lang), lang,
                    skip_notes=quant_static_restated_notes(rep))


def _old_report(out: str) -> str | None:
    """実行を始める前から ``-o`` にあるファイル (前の実行のレポート。止められたときに取り違えないよう知らせる)。"""
    import os
    return out if os.path.exists(out) else None


def _deferred_note(received, lang: str, sub: str) -> None:
    """レポートの書き出しの間に受けて保留したシグナルがあれば 1 行 (レポートは書き終えている)。"""
    if received:
        import sys
        print(_tr(lang, f"kbi {sub}: レポートの書き出しの間に {received} を受けたが、書き終えてから終えた (レポートは完走の結果)",
                  f"kbi {sub}: {received} arrived while the report was being written; it was written in full first "
                  "(the report is a complete result)"), file=sys.stderr)


def _cleanup_note(left, lang: str, sub: str) -> None:
    """完走の後に消せなかった途中経過のファイルがあれば、警告を 1 行ずつ (レポートは完走の結果のまま)。"""
    if left:
        import sys
        for p, why in left:
            print(_tr(lang, f"kbi {sub}: 警告: 途中経過のファイル {screen(p)} を消せなかった ({screen(why)})。"
                            "レポートは完走の結果で、このファイルは不要",
                      f"kbi {sub}: warning: could not remove the progress file {screen(p)} ({screen(why)}); the "
                      "report is a complete result and this file is not needed"), file=sys.stderr)


def _quant_stopped(log, e: BaseException, lang: str, sub: str, tensors: bool, workers: int = 1,
                   extra: dict | None = None, out: str = "", old_report: str | None = None) -> None:
    """止められた・途中で失敗したときに、未完の部分レポートを書いて画面に出す。Ctrl-C・SIGTERM なら終了コード 4 で
    終える (主の ``main`` の KeyboardInterrupt の扱い)。``--workers`` が 2 以上で止められたときは、走っている
    ワーカーを待たずに終える (部分レポートを書いた後)。"""
    import os
    import sys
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
        os._exit(cli.EXIT_ERROR)


def _names_zero_text(e, lang: str) -> tuple:
    """--names が 1 本も選ばなかったときの (1 行目, 候補などの行の並び) (終了コード 2)。名前ごとに近い候補を添える。"""
    lines_ja = [f"--names が 1 本も選ばなかった (渡した {len(e.names)} 個の名前のどれも、対応したフル精度側のテンソルに"
                "無い)。何も測っておらず、レポートは書いていない"]
    lines_en = [f"--names selected no tensor (none of the {len(e.names)} name(s) given is a matched full-precision "
                "tensor). Nothing was measured and no report was written"]
    for m in e.names[:10]:
        j, en_ = _suggestion_text(m, e.suggestions.get(m) or {})
        lines_ja.append(j)
        lines_en.append(en_)
    if len(e.names) > 10:
        lines_ja.append(f"ほか {len(e.names) - 10} 個")
        lines_en.append(f"and {len(e.names) - 10} more")
    lines_ja.append("名前はフル精度側の名前で書く。束ねたテンソル (エキスパートを 1 つのテンソルにまとめたもの) は、"
                    "1 つずつ切り出した単位の名前 (例 <名前>[13, 0:512]) で対応する。対応した名前はレポートの "
                    "results.rows[].tensor にある")
    lines_en.append("Give full-precision names. A bundled tensor (experts stored in one tensor) is matched as units "
                    "cut out one at a time, named like <name>[13, 0:512]. The matched names are results.rows[].tensor "
                    "of a report")
    lines = lines_en if lang == "en" else lines_ja
    return lines[0], lines[1:]


def _suggestion_text(m: str, sg: dict) -> tuple:
    """当たらなかった名前 1 つの (日, 英) の文。"""
    c = [screen(x) for x in sg.get("candidates") or ()]
    more = int(sg.get("n_more") or 0)
    how = sg.get("how")
    lst_ja = "、".join(c) + (f" ほか {more} 本" if more else "")
    lst_en = ", ".join(c) + (f" and {more} more" if more else "")
    nm = screen(m)
    if not c:
        return f"{nm}: 近い名前は無い", f"{nm}: no similar name"
    if how == "split_units":
        return (f"{nm}: 束ねたテンソルを切り出した単位として対応している ({lst_ja})",
                f"{nm}: matched as units cut out of a bundled tensor ({lst_en})")
    if how == "quant_side_name":
        return (f"{nm}: 量子化側の名前。対応するフル精度側の名前は {lst_ja}",
                f"{nm}: a quantized-side name; the matching full-precision name is {lst_en}")
    return f"{nm}: 近い名前 {lst_ja}", f"{nm}: similar names {lst_en}"


def _split_shard_note(quant, full, full_alt, lang: str) -> None:
    """分割 GGUF のシャードの 1 つを渡したときの 1 行の注意 (ファイル名の -00001-of-00003 の形から分かるときだけ)。
    渡したシャードだけを読むので、ほかのシャードにあるテンソルは対応せず、比べない。"""
    import re
    import sys
    for p in (quant, full, *(full_alt or ())):
        m = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", str(p))
        if m and int(m.group(2)) > 1:
            print(_tr(lang, f"注意: {screen(p)} は分割 GGUF の {int(m.group(1))}/{int(m.group(2))} 番目のファイル。"
                            "渡したファイルだけを読む (ほかのファイルにあるテンソルは比べない)",
                      f"note: {screen(p)} is file {int(m.group(1))} of {int(m.group(2))} of a split GGUF. Only the "
                      "given file is read (tensors in the other files are not compared)"), file=sys.stderr)


# HF safetensors → GGUF の名前の対応で、表を引けなかったときの記録 (kbi.core.io_gguf_ext.hf_to_gguf_map の
# mapping.note)。入っている gguf パッケージが構造を知らない場合と、構造は知っているが <arch>.block_count が無い場合の両方
MAP_NOTE_UNKNOWN_ARCH = "unknown architecture or block_count"
MAP_NOTE_BLOCK_COUNT = "block_count out of range"     # io_gguf_ext.MAP_NOTE_BLOCK_COUNT と同じ


def quant_static_lines(rep: dict, lang: str = DEFAULT_LANG) -> list:
    """quant static の画面にだけ足す行 (レポートの JSON は変えない。判定・終了コードも変えない)。

    - 対応 0 件: フル精度側と量子化側のテンソルが 1 本も対応しなかったとき (何も比べていない)。HF safetensors → GGUF で
      名前の対応の表を引けなかったときは、その理由も 1 行 (構造を知らない / 構造は知っているが block_count が無い)。
    - 再量子化: 再量子化の対象の量子化テンソル M 本 (行に requant の記録がある行。F16 の格子で比べる行などは入れず、
      あればその本数を書き添える) のうち、再量子化を試みた N 本 (N ≥ 1) がどれも格納された値を再現したとき。
      N と M を必ず書き、N < M なら「すべて」と書かずに試みていない M − N 本に保証が無いことを書く。「再現した」は
      行の requant.reproduced (その形式の候補の規則のどれか 1 つで全バイトを再現した。どの規則かは reproduced_by)。
    - FP8 の BF16 の演算の組: その組で再現した行があるときだけ、本数 (うちスケールが F32 で BF16 の幅で数えた本数) を 1 行。
    """
    res = rep.get("results") or {}
    out = []
    counts = res.get("counts") or {}
    if counts.get("matched") == 0:
        out.append(_tr(lang, "対応 0 件: フル精度側と量子化側のテンソルが 1 本も対応しなかったので、何も比べていない",
                       "0 tensors matched: no tensor of the full-precision side was matched with one on the "
                       "quantized side, so nothing was compared"))
        mp = res.get("mapping") or {}
        if mp.get("note") == MAP_NOTE_UNKNOWN_ARCH:
            out.append(_map_note_line(mp.get("arch"), lang))
        elif mp.get("note") == MAP_NOTE_BLOCK_COUNT:
            arch = screen(mp.get("arch"))
            out.append(_tr(lang, f"この GGUF の {arch}.block_count ({screen(mp.get('block_count'))}) が、受け付ける範囲 "
                                 f"(1 以上 {mp.get('limit')} 以下の整数) の外なので、名前の対応の表を作らなかった",
                           f"{arch}.block_count of this GGUF ({screen(mp.get('block_count'))}) is outside the accepted "
                           f"range (an integer from 1 to {mp.get('limit')}), so the name table was not built"))
    sk = res.get("skipped_too_large")
    if sk and sk.get("n_tensors"):              # --max-tensor-elements で飛ばしたテンソル (あるときだけ)
        names = [screen(t["tensor"]) for t in sk.get("tensors") or ()][:3]    # 画面に出すテンソル名は無害化する
        more = sk["n_tensors"] - len(names)
        nm_ja = "、".join(names) + (f" ほか {more} 本" if more > 0 else "")
        nm_en = ", ".join(names) + (f" and {more} more" if more > 0 else "")
        out.append(_tr(lang, f"飛ばしたテンソル: {sk['n_tensors']} 本 (要素数の合計 {sk['n_elements']:,}、"
                             f"--max-tensor-elements {sk['limit']:,} を超えた。{nm_ja})。読んでおらず、確かめていない。"
                             "未対応に数えるので pass にはならない (results.skipped_too_large)",
                       f"skipped tensors: {sk['n_tensors']} ({sk['n_elements']:,} elements in all, above "
                       f"--max-tensor-elements {sk['limit']:,}; {nm_en}). They were not read and not checked, and "
                       "count as unsupported, so the run is never a pass (results.skipped_too_large)"))
    skm = res.get("skipped_memory")
    if skm and skm.get("n_tensors"):            # メモリの見張りで飛ばしたテンソル (あるときだけ)
        ts = list(skm.get("tensors") or ())[:3]
        more = skm["n_tensors"] - len(ts)
        nm_ja = "、".join(f"{screen(t['tensor'])} (見積もり {t['estimated_bytes'] / 1e9:.1f} GB)" for t in ts) + \
            (f" ほか {more} 本" if more > 0 else "")
        nm_en = ", ".join(f"{screen(t['tensor'])} (estimated {t['estimated_bytes'] / 1e9:.1f} GB)" for t in ts) + \
            (f" and {more} more" if more > 0 else "")
        b = ts[0]["budget_bytes"] / 1e9 if ts else 0.0
        out.append(_tr(lang, f"メモリで飛ばしたテンソル: {skm['n_tensors']} 本 (要素数の合計 {skm['n_elements']:,}。"
                             f"{nm_ja}。使えるメモリから決めた枠 {b:.1f} GB に収まらないと見積もった)。読んでおらず、"
                             "比べていない。未対応に数えるので pass にはならない (results.skipped_memory)。空きの多い機械か"
                             " --workers 1 で流すか、--max-tensor-elements で上限を自分で決める",
                       f"tensors skipped for memory: {skm['n_tensors']} ({skm['n_elements']:,} elements in all; "
                       f"{nm_en}; estimated not to fit the budget of {b:.1f} GB set from the available memory). They "
                       "were not read and not compared, and count as unsupported, so the run is never a pass "
                       "(results.skipped_memory). Run on a machine with more free memory or with --workers 1, or set "
                       "a limit yourself with --max-tensor-elements"))
    if (rep.get("_runinfo") or {}).get("memory_guard_not_applied"):     # 本体には無い (runinfo にだけ書く)
        out.append(_tr(lang, "メモリの見張りは働かなかった: この機械では使えるメモリを読めなかった。大きなテンソルで"
                             "メモリが足りなくなるなら --max-tensor-elements で上限を決める",
                       "the memory guard did not work: the available memory could not be read on this machine; if "
                       "large tensors run out of memory, set a limit with --max-tensor-elements"))
    mp_ = res.get("mapping") or {}
    nm_miss = (mp_.get("selected_but_not_matched") or {}).get("count") or 0
    if nm_miss:                                 # --names の一部が当たらなかった (あるときだけ)
        sgs = mp_.get("selected_but_not_matched_suggestions") or {}
        ex_ = list((mp_.get("selected_but_not_matched") or {}).get("examples") or ())[:3]
        ja_, en_ = [], []
        for m_ in ex_:
            j, e_ = _suggestion_text(m_, sgs.get(m_) or {})
            ja_.append(j)
            en_.append(e_)
        rest = nm_miss - len(ex_)
        out.append(_tr(lang, f"--names のうち {nm_miss} 個は、対応したテンソルに無く測っていない: " + "。".join(ja_)
                             + (f"。ほか {rest} 個" if rest > 0 else "")
                             + " (results.mapping.selected_but_not_matched)",
                       f"{nm_miss} of the --names were not matched tensors and were not measured: " + "; ".join(en_)
                       + (f"; and {rest} more" if rest > 0 else "")
                       + " (results.mapping.selected_but_not_matched)"))
    m, n, n_ok, k = _requant_tally(res.get("rows") or (), with_outside=True)
    if n and n_ok == n:
        # 再量子化の対象でない比べた行 (F16 の格子など。行に requant の記録が無い) があれば、数える範囲をそう書き、
        # その本数を足す (M は summary.requant の n_attempted + no_guarantee.count と同じ範囲の行)
        noun_ja = "比べた量子化テンソル" if not k else "再量子化の対象の量子化テンソル"
        noun1_en = "compared quantized tensor" if not k else "quantized tensor that re-quantization applies to"
        noun_en = "compared quantized tensors" if not k else "quantized tensors that re-quantization applies to"
        tail_ja = "" if not k else f"。ほかに比べた {k} 本 (F16 の格子など) は再量子化の対象でない"
        tail_en = "" if not k else (f". The other {k} compared tensor(s) (e.g. on the F16 grid) are not subject to "
                                    "re-quantization")
        if n == m == 1:
            out.append(_tr(lang, f"再量子化: {noun_ja} 1 本で試み、格納された値を再現した{tail_ja} (判定は変えない)",
                           f"re-quantization: tried on the 1 {noun1_en}; it reproduced the stored "
                           f"values{tail_en} (the verdict is not changed)"))
        elif n == m:
            out.append(_tr(lang, f"再量子化: {noun_ja} {m} 本のすべてで試み、{n} 本とも格納された値を再現した{tail_ja}"
                                 " (判定は変えない)",
                           f"re-quantization: tried on all {m} {noun_en}; all {n} reproduced the "
                           f"stored values{tail_en} (the verdict is not changed)"))
        else:
            rest = m - n
            tried_ja = "試みた 1 本は、格納された値を再現した" if n == 1 else f"試みた {n} 本は、{n} 本とも格納された値を再現した"
            tried_en = ("that 1 reproduced the stored values" if n == 1
                        else f"those {n} reproduced the stored values")
            rest_en = ("The 1 not tried has no re-quantization guarantee" if rest == 1
                       else f"The {rest} not tried have no re-quantization guarantee")
            out.append(_tr(lang, f"再量子化: {noun_ja} {m} 本のうち{tried_ja}。試みていない {rest} 本には"
                                 f"再量子化の保証が無い{tail_ja} (判定は変えない)",
                           f"re-quantization: tried on {n} of {m} {noun_en}; {tried_en}. {rest_en}{tail_en} "
                           f"(the verdict is not changed)"))
    bl = _bf16_rule_line(res.get("rows") or (), lang)
    if bl:
        out.append(bl)
    tl = _transform_choice_line((res.get("summary") or {}).get("transform_choice"), lang)
    if tl:
        out.append(tl)
    return out


def quant_static_restated_notes(rep: dict) -> list:
    """verdict の注記のうち、quant_static_lines が同じ中身を専用の行 (英・日) で出すもの。画面ではこれらを注記として
    出さない (同じ中身が 2 回出ないように。レポートの verdict_notes とまとめはそのまま)。attn_q / attn_k の
    並べ替えの注記 (専用の行が出るときだけ) と、メモリの見張りで飛ばした注記。"""
    from .checks import quantstatic as qs
    res = rep.get("results") or {}
    notes = set(res.get("verdict_notes") or ())
    out = [n for n in qs._memory_skipped_verdict_notes(res.get("rows") or ()) if n in notes]   # 専用の行がある
    if _transform_choice_line((res.get("summary") or {}).get("transform_choice"), "en") is None:
        return out
    return out + [n for n in qs._transform_choice_verdict_notes(res.get("rows") or ()) if n in notes]


def _transform_choice_line(s, lang: str) -> str | None:
    """attn_q / attn_k の並べ替えの選び方 (summary.transform_choice) が、構造の名前から決まる既定 (expected) と違う行が
    あるか、テンソルで割れているときの画面の 1 行 (無ければ None)。判定・終了コードは変えない。"""
    if not s or not (s.get("n_differs_from_expected") or s.get("mixed")):
        return None
    ja, en = [], []
    if s["n_differs_from_expected"]:
        names = [screen(x) for x in s["differs_from_expected"][:3]]
        more = s["n_differs_from_expected"] - len(names)
        ja.append(f"選んだ結果を記録した {s['n_tensors']} 本のうち {s['n_differs_from_expected']} 本は、構造の名前から決まる既定と"
                  f"逆の並びの方が量子化側に近かった ({'、'.join(names)}{f' ほか {more} 本' if more > 0 else ''})")
        en.append(f"of the {s['n_tensors']} whose choice is recorded, {s['n_differs_from_expected']} were closer to the "
                  f"quantized side in the arrangement other than the default for the architecture name "
                  f"({', '.join(names)}{f' and {more} more' if more > 0 else ''})")
    if s["mixed"]:
        ja.append(f"選んだ並びがテンソルで割れている (並べ替えあり {s['n_permuted']} 本、なし {s['n_not_permuted']} 本)")
        en.append(f"the chosen arrangement differs between tensors ({s['n_permuted']} permuted, "
                  f"{s['n_not_permuted']} not permuted)")
    prog = cli._prog_name()
    return _tr(lang, "attn_q / attn_k の並べ替え: " + "。".join(ja) + "。quant static は構造がどちらの並びを求めるかを"
                     f"確かめない。計算結果への影響は {prog} quant cross で見る (判定は変えない。summary.transform_choice)",
               "attn_q / attn_k row permutation: " + "; ".join(en) + ". quant static does not check which arrangement "
               f"the architecture needs; the effect on the computed outputs is seen with {prog} quant cross (the "
               "verdict is not changed; summary.transform_choice)")


def _bf16_rule_line(rows, lang: str) -> str | None:
    """FP8 で BF16 の演算の組 (``fp8.FP8_BF16_RULE``) で再現した行があるときの画面の 1 行 (無ければ None)。"""
    from .checks.quantformats import fp8
    nb, nw = len(fp8._bf16_rule_rows(rows)), len(fp8._bf16_width_rows(rows))
    if not nb:
        return None
    rule = fp8.FP8_BF16_RULE
    ja = (f"FP8 の再量子化: {nb} 本は BF16 の演算の組 ({rule}) で再現した (float32 の組では再現しない。BF16 のスケールが"
          "正規数のブロックでは、符号は float32 の最近接丸めと、要素の数 % ほどで隣の値 1 つ違いうる。"
          "results.fp8.requant.reproduced_by)")
    en = (f"FP8 re-quantization: {nb} tensor(s) were reproduced by the bfloat16 rule ({rule}) and by no float32 rule; "
          "in blocks whose bfloat16 scale is a normal number, their codes can differ from rounding to nearest in "
          "float32 by one neighbouring value in about a few % of the elements (results.fp8.requant.reproduced_by)")
    if nw:
        ja += f"。うち {nw} 本はスケールが F32 で、0.5 超を BF16 の幅 (u = 2^-8) で数えた (results.rows[].stats.bf16_rule_width)"
        en += ("; 1 of them has an F32 scale, and its" if nw == 1 else f"; {nw} of them have F32 scales, and their")
        en += " over-half elements are counted with the bfloat16 width (u = 2^-8; results.rows[].stats.bf16_rule_width)"
    return _tr(lang, ja, en)


def _arch_known(arch) -> bool | None:
    """入っている gguf パッケージの表が構造名 arch を知っているか。表を読めなければ None。"""
    try:
        from .core.io_gguf_ext import _arch_enum
        return _arch_enum(arch) is not None
    except Exception:
        return None


def _map_note_line(arch, lang: str) -> str:
    """mapping.note が MAP_NOTE_UNKNOWN_ARCH のときの画面の 1 行。note は 2 つの場合 (構造を知らない / 構造は知っているが
    <arch>.block_count が無い) を含むので、画面の側で構造名を gguf パッケージの表と照らして文を分ける。"""
    head_ja = "名前の対応は入っている gguf パッケージの表に依る。"
    head_en = "names are matched with the table of the installed gguf package"
    if not arch:
        return _tr(lang, head_ja + "この GGUF には構造の名前 (general.architecture) が無いので、表を引けない",
                   head_en + "; this GGUF has no architecture name (general.architecture), so the table cannot be used")
    known = _arch_known(arch)
    if known:
        return _tr(lang, head_ja + f"その表はこの GGUF の構造 ({arch}) を知っているが、表を引くのに要る項目 "
                                   f"{arch}.block_count がこの GGUF に無い",
                   head_en + f", which knows the architecture of this GGUF ({arch}), but this GGUF has no "
                             f"{arch}.block_count, which the table needs")
    if known is False:
        return _tr(lang, head_ja + f"この GGUF の構造 ({arch}) を、その表は知らない",
                   head_en + f", which does not know the architecture of this GGUF ({arch})")
    return _tr(lang, head_ja + f"その表がこの GGUF の構造 ({arch}) を知らないか、{arch}.block_count がこの GGUF に無い",
               head_en + f"; either it does not know the architecture of this GGUF ({arch}) or this GGUF has no "
                         f"{arch}.block_count")


def _requant_tally(rows, with_outside: bool = False) -> tuple:
    """(再量子化の対象の量子化テンソルの本数 M, 再量子化を試みた本数 N, そのうち再現した本数)。M は比べた量子化の行の
    うち再量子化の記録 (requant) を持つ行で、試みなかった行 (保証の無い行) を含む (summary.requant の n_attempted と
    no_guarantee.count と同じ範囲。ただし判定なしの行も数え、再現しなかった行が 1 本でもあれば画面の再量子化の行は
    出さない)。F16 の格子で比べる行など、再量子化の記録を持たない行は M に入れない。with_outside なら、その本数を
    4 つ目に返す。"""
    from .checks.quantformats import quant_kinds
    kinds = quant_kinds()
    m = n = ok = outside = 0
    for r in rows:
        if r.get("kind") not in kinds or "stats" not in r:
            continue
        if "requant" not in r:
            outside += 1
            continue
        m += 1
        x = r.get("requant")
        if isinstance(x, dict) and x.get("attempted"):
            n += 1
            ok += bool(x.get("bytes_identical") or x.get("reproduced"))
    return (m, n, ok, outside) if with_outside else (m, n, ok)


def _quant_cross(a, argv) -> int:
    lang = _lang(a)
    _exists(a.full, "フル精度版", lang=lang)
    _exists(a.quant, "量子化版", lang=lang)
    if a.backend == "gguf":
        _need("quant cross --backend gguf", ["llama_cpp", "gguf", "jinja2"], lang, RUN_DEPS)
    else:
        _need("quant cross --backend hf", ["torch", "transformers", "jinja2", "accelerate"], lang, HF_DEPS)
        _hf_model_dir(a.full, "フル精度版", lang)
        _hf_model_dir(a.quant, "量子化版", lang)
    from .checks import quantcross as qc
    decl = _decl(a.decl, lang)
    need = qc.baseline_rules_needed(decl)
    if need and not a.baseline:                 # 基準の要る規則は、モデルを読み込む前に使い方の誤りとして止める
        raise UsageError(_tr(lang, f"宣言の quantcross 節の {', '.join(need)} には基準対のレポートが要る: --baseline を指定する",
                             f"the quantcross section of the declaration uses {', '.join(need)}, which need the report "
                             "of a baseline pair: give --baseline"))
    if a.baseline:
        _exists(a.baseline, "基準対のレポート", "file", lang)
        try:                                    # 中身の誤りも、モデルを読み込む前に使い方の誤りとして止める (実行と同じ読み方)
            qc.check_baseline(a.baseline)
        except qc.BaselineError as e:
            raise UsageError(_tr(lang, f"基準対のレポート (--baseline) の誤り: {e.ja}",
                                 f"error in the baseline report (--baseline): {e}")) from None
        except OSError:
            raise UsageError(_tr(lang, f"基準対のレポート (--baseline) を読めない: {a.baseline}",
                                 f"cannot read the baseline report (--baseline): {a.baseline}")) from None
    from .core import partial
    t0 = time.monotonic()
    old_rep = _old_report(a.out)
    log = partial.ProgressLog(a.out, "quantcross", "prompt", header={"inputs": {"full": a.full, "quant": a.quant}})
    sg = partial.SigtermAsInterrupt()
    try:
        with sg:
            if a.backend == "gguf":
                from .runners.gguf_runner import LlamaCppBackend
                full = LlamaCppBackend(a.full, n_threads=a.threads)
                quant = LlamaCppBackend(a.quant, n_threads=a.threads)
            else:
                _set_threads(a.threads)
                from .runners.hf_runner import HFBackend
                full = HFBackend(a.full, dtype=a.dtype, device_map=a.device_map)
                quant = HFBackend(a.quant, dtype=a.dtype, device_map=a.device_map)
            prog = _progress(a.quiet)
            rep = qc.run_quantcross(full, quant, max_new_tokens=a.max_new_tokens,
                                    baseline=a.baseline, declaration=decl,
                                    progress=(lambda i, n, s: prog(f"{i}/{n} {s}")) if prog else None,
                                    on_row=lambda i, n, r: log.add(r, n))
            ri = _runinfo(t0, argv, full=full.runinfo(), quant=quant.runinfo())
            full.close()
            quant.close()
            with partial.DeferSignals() as dz:  # 書き出しと後始末は、シグナルで途中で切らない
                _write(a.out, rep, ri)
                left = log.finish_ok()          # 消せなかった途中経過のファイル (警告だけ。完走は変わらない)
    except BaseException as e:                  # SIGTERM・Ctrl-C・検査の途中の例外: 未完の部分レポートを書いて終える
        if not log.items and not isinstance(e, KeyboardInterrupt):
            log.finish_ok()                     # 1 件も測る前の失敗 (読み込めないモデルなど) は部分レポートを残さない
        else:
            extra = None
            if log.items:                       # 測り終えたプロンプトだけの集計 (完走の集計ではない)
                extra = {"summary_of_rows_done": qc.summarize(log.items)}
            _quant_stopped(log, e, lang, "quant cross", tensors=False, extra=extra, out=a.out, old_report=old_rep)
        raise
    finally:
        sg.restore()                            # 部分レポートを書き終えるまで、続くシグナルは無視していた
    _deferred_note(dz.received, lang, "quant cross")
    _cleanup_note(left, lang, "quant cross")
    sm = qc.self_mismatch((rep.get("results") or {}).get("summary"), (rep.get("results") or {}).get("rows"))
    lines, skip = [], []
    if sm is not None:                          # 自己不一致 (あるときだけ。同じ中身の英語の注記は画面では外す)
        lines.append(_self_mismatch_line(sm, lang))
        skip.append(qc.self_mismatch_note(sm))
    return _summary("quant cross", a.out, rep, lines, lang, skip_notes=skip)


def _self_mismatch_line(sm: dict, lang: str) -> str:
    """quant cross の自己不一致の画面の 1 行 (日英)。"""
    pct = f" ({sm['frac'] * 100:.2f}%)" if sm.get("frac") is not None else ""
    pj = (f"、プロンプト {sm['n_prompts_total']} 件中 {sm['n_prompts']} 件" if sm.get("n_prompts") is not None else "")
    pe = (f" in {sm['n_prompts']} of {sm['n_prompts_total']} prompts" if sm.get("n_prompts") is not None else "")
    return _tr(lang,
               f"警告 自己不一致: フル精度側の 1 位のトークンが、同じ位置を 2 通りの計算 (1 トークンずつの生成と、"
               f"まとめての採点) で入れ替わった位置が {sm['n_positions']:,} 位置中 {sm['n']:,}{pct}{pj}。"
               "計算のまとめ方で出力が動いていることが考えられる。1 位の一致率にはこの割合ほどの揺れが乗り、KL にも"
               "揺れが乗るが、その大きさはこの値からは分からない。量子化側はこの形では測っていないが、同じ程度の揺れが"
               "乗ると見込まれる。2 つのモデルの差がこの揺れと同じ程度なら、量子化の差とは読めない "
               "(summary.overall.teacher_forcing_self_mismatch。判定は変えない)",
               f"warning, self-mismatch: at {sm['n']:,} of {sm['n_positions']:,} positions{pct}{pe}, the "
               "full-precision side's top-1 token changed between two ways of computing the same position "
               "(generation one token at a time, and scoring many at once). A likely cause is that the outputs move "
               "with how the computation is batched. Top-1 agreement then carries noise of about this share of "
               "positions; KL carries noise too, but its size cannot be told from this count. The quantized side is "
               "not measured this way but is expected to carry noise of a similar size. A difference between the two "
               "models of that order cannot be read as a quantization difference "
               "(summary.overall.teacher_forcing_self_mismatch; the verdict is not changed)")


def cmd_behavior(a, argv) -> int:
    lang = _lang(a)
    _exists(a.base, "原盤", "dir", lang)
    _exists(a.deriv, "派生", "dir", lang)
    _need("behavior", ["torch", "transformers", "jinja2", "accelerate"], lang, HF_DEPS)
    _hf_model_dir(a.base, "原盤", lang)
    _hf_model_dir(a.deriv, "派生", lang)
    from .checks import behavior as bh
    from .core import distcompare
    decl = _decl(a.decl, lang)
    _set_threads(a.threads)
    t0 = time.monotonic()
    from .runners.hf_runner import HFBackend
    mm = _max_memory(a)
    base = HFBackend(a.base, dtype=a.dtype, device_map=a.device_map, max_memory=mm)
    deriv = HFBackend(a.deriv, dtype=a.dtype, device_map=a.device_map, max_memory=mm)
    prompts, partial_reason = None, None
    if a.limit:
        ps = distcompare.load_prompts(list(bh.DEFAULT_PROMPT_FILES))
        prompts = ps[: a.limit]
        partial_reason = f"cli --limit {a.limit}: first {a.limit} of {len(ps)} bundled prompts"
    prog = _progress(a.quiet)
    rep = bh.run_behavior(base, deriv, prompts=prompts, max_new_tokens=a.max_new_tokens,
                          declaration=decl, partial_reason=partial_reason,
                          progress=(lambda i, n, s: prog(f"{i}/{n} {s}")) if prog else None)
    ri = _runinfo(t0, argv, base=base.runinfo(), deriv=deriv.runinfo())
    base.close()
    deriv.close()
    _write(a.out, rep, ri)
    s = rep["results"]["summary"]
    ov = s.get("overall") or s.get("all") or {}
    lines = []
    kl = (ov.get("kl_db") or {}).get("mean_positions")
    if kl is not None:
        lines.append(_tr(lang, f"KL(派生‖原盤) の位置平均 (全体): {kl:.6g}  top-1 一致率: {ov.get('top1_agree_frac')}",
                         f"KL(derivative||base), mean over positions (overall): {kl:.6g}  top-1 agreement: "
                         f"{ov.get('top1_agree_frac')}"))
    lk = rep["results"].get("leak") or {}
    if lk.get("computed"):
        lines.append(_tr(lang, f"語彙の漏れ候補 (列挙。判定ではない): {lk.get('n_candidates')} 語",
                         f"Vocabulary leak candidates (a listing, not a judgement): {lk.get('n_candidates')} tokens"))
    return _summary("behavior", a.out, rep, lines, lang)


# --------------------------------------------------------------------------- 引数

# ヘルプの末尾 (終了コードの説明の後ろ) の合否の文の差し替え。共通の文 (cli.EPILOG_JUDGE「各節の fail 側の既定のほかには、
# 測った値に既定の閾値を持たない」) より具体的に、quant・behavior では書かなかった項目にどの fail 側の既定を使うかを
# 検査ごとの文で書く (ほかのサブコマンドは共通の文のまま)
EPILOG_TAIL = {
    "quant": ("合否は宣言ファイル (--decl) の節で決まる。宣言にその検査の節が無ければ判定しない (not_judged)。節があれば、\n"
              "書かなかった構造の規則と quant static の一部の件数の規則には fail 側の既定を使う (レポートの "
              "params.declaration_defaults)。\nそのほかの閾値に既定は無い。",
              "Pass or fail is decided by the sections of the declaration file (--decl). Without the check's section the\n"
              "verdict is not_judged. With it, structural rules and some count rules of quant static that are not written\n"
              "use fail-side defaults (params.declaration_defaults in the report); other thresholds have no defaults."),
    "behavior": ("合否は宣言ファイル (--decl) の節で決まる。宣言に behavior 節が無ければ判定しない (not_judged)。節があれば、\n"
                 "書かなかった構造の規則 (トークン化と精度の一致) には fail 側の既定を使う (レポートの "
                 "params.declaration_defaults)。\n分布の差の閾値に既定は無い。",
                 "Pass or fail is decided by the sections of the declaration file (--decl). Without a behavior section the\n"
                 "verdict is not_judged. With it, structural rules that are not written (same tokenization, same precision)\n"
                 "use fail-side defaults (params.declaration_defaults in the report); thresholds on distribution differences\n"
                 "have no defaults."),
}


def _set_epilog_tail(p, name: str) -> None:
    """解析器の epilog の末尾 (共通の合否の文 ``cli.EPILOG_JUDGE`` / ``cli.EPILOG_JUDGE_EN``) を ``EPILOG_TAIL[name]`` に
    差し替える。"""
    ep = p.epilog or ""
    for shared in (cli.EPILOG_JUDGE, cli.EPILOG_JUDGE_EN):
        if ep.endswith("\n" + shared):
            p.epilog = ep[: -len(shared)] + _h(*EPILOG_TAIL[name])
            return


def _sub_epilog(p) -> dict:
    """quant static / cross の解析器に渡す、quant と同じ末尾の説明 (終了コードと合否の文)。"""
    return {"epilog": p.epilog, "formatter_class": argparse.RawDescriptionHelpFormatter}


def setup_quant(p) -> None:
    _set_epilog_tail(p, "quant")
    # quant の直後の --lang (assay quant --lang en static ...) も受ける。ヘルプには出さない (quant --help の文を変えない。
    # 表に出すのは static / cross の後ろの --lang)
    p.add_argument("--lang", choices=cli.LANGS, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    qsp = p.add_subparsers(dest="mode", metavar="<static|cross>")
    qsp.required = True
    q = qsp.add_parser("static", help=_h("静的整合 (quantstatic)", "static consistency (quantstatic)"),
                       description=_h("量子化版がフル精度版を量子化したものと合うかを、重みを読んで静的に確かめる"
                                      " (quantstatic。モデルは実行しない)",
                                      "check statically, by reading the weights, that the quantized version matches "
                                      "a quantization of the full-precision version (quantstatic; the models are not run)"),
                       allow_abbrev=False, **_sub_epilog(p))
    q.add_argument("full", help=_h("フル精度版 (フォルダか .gguf)", "full-precision version (folder or .gguf)"))
    q.add_argument("quant", help=_h("量子化版 (フォルダか .gguf)", "quantized version (folder or .gguf)"))
    _common(q)
    q.add_argument("--names", nargs="*", help=_h("調べるフル精度側のテンソル名 (標本。部分実行)",
                                                 "full-precision tensor names to check (a sample; partial run)"))
    q.add_argument("--no-spectral", action="store_true",
                   help=_h("スペクトル比 σ1(y − x) / σ1(N) を計算しない (宣言した spectral_ratio_max は評価できずに fail になる)",
                           "do not compute the spectral ratio σ1(y − x) / σ1(N) (a declared spectral_ratio_max then "
                           "fails as not evaluable)"))
    q.add_argument("--no-requant", action="store_true",
                   help=_h("自前の再量子化とバイトの照合をしない (行の requant に試さなかった理由を書く。スケールを持つ型"
                           "で再量子化しなかったテンソルがあれば、その型は step_ratio_range と相対誤差の上限を宣言しないと"
                           "被覆されない)",
                           "do not re-quantize and compare the bytes (each row's requant records why it was not tried; "
                           "a type with a scale whose tensors were not re-quantized is covered only when step_ratio_range "
                           "and a relative error limit are declared for it)"))
    q.add_argument("--workers", type=int, default=1,
                   help=_h("同時に調べるテンソルの数 (スレッド。既定 1。1 つにつき 1 本のテンソルをメモリに持つ。レポートは"
                           "この数によらない。ただしメモリの見張りの枠はこの数で割るので、見張りがテンソルを飛ばすときは"
                           "飛ばすものが変わりうる)",
                           "number of tensors checked at the same time (threads; default 1); each holds one tensor in "
                           "memory; the report does not depend on this number, except that the memory guard divides its "
                           "budget by it, so what the guard skips can change"))
    q.add_argument("--spectral-device", help=_h("スペクトル比を torch で計算するデバイス (例 cuda:0)",
                                                "device for computing the spectral ratio with torch (e.g. cuda:0)"))
    q.add_argument("--full-alt", action="append", metavar="PATH",
                   help=_h("フル精度版の別の候補 (量子化の元。複数回指定できる)。テンソルごとに、full から順に再現した"
                           "最初の版を採って記録する",
                           "another full-precision version that may be the quantization source (repeatable); each "
                           "tensor is measured against full first, then these in order, and the first version it "
                           "reproduces on is taken and recorded"))
    q.add_argument("--max-tensor-elements", type=int, metavar="N",
                   help=_h("要素数が N を超えるテンソルを読まずに飛ばす (メモリの上限のため)。指定すると、既定のメモリの"
                           "見張りの代わりにこの上限だけを使う。飛ばしたテンソルは確かめておらず、未対応に数える "
                           "(allow_unsupported を既定の false のままにした宣言で fail、宣言なしと allow_unsupported = "
                           "true では判定なし。pass にはならない)",
                           "skip tensors with more than N elements without reading them (to bound memory); when given, "
                           "this limit is used instead of the default memory guard. Skipped tensors are not checked "
                           "and count as unsupported (fail with a declaration that leaves allow_unsupported at its "
                           "default false, not judged without a declaration or with allow_unsupported = true; never "
                           "a pass)"))
    q.add_argument("--no-memory-guard", action="store_true",
                   help=_h("メモリの見張りを止める。既定 (--max-tensor-elements なし) では、テンソルを読む前に要るメモリを"
                           "要素数から見積もり、そのとき使えるメモリの 8 割をワーカーの数で割った値に収まらないテンソルを"
                           "読まずに飛ばす (飛ばしたテンソルは確かめておらず、画面とレポートに出し、pass にはならない)",
                           "turn off the memory guard. By default (without --max-tensor-elements), the memory a tensor "
                           "needs is estimated from its number of elements before it is read, and a tensor that does "
                           "not fit in 80%% of the memory available at that moment divided by the number of workers is "
                           "skipped without reading it (skipped tensors are not checked, are shown on screen and in "
                           "the report, and the run is never a pass)"))
    cli._lang_option(q)
    q.set_defaults(fn=cmd_quant)
    q = qsp.add_parser("cross", help=_h("挙動クロスチェック (quantcross)", "behavioural cross-check (quantcross)"),
                       description=_h("フル精度版と量子化版を同梱のプロンプトで実行し、次トークン分布と greedy の出力を"
                                      "比べる (quantcross)",
                                      "run the full-precision and quantized versions on the bundled prompts and compare "
                                      "their next-token distributions and greedy outputs (quantcross)"),
                       allow_abbrev=False, **_sub_epilog(p))
    q.add_argument("full", help=_h("フル精度版 (.gguf かフォルダ)", "full-precision version (.gguf or folder)"))
    q.add_argument("quant", help=_h("量子化版 (.gguf かフォルダ)", "quantized version (.gguf or folder)"))
    _common(q)
    q.add_argument("--backend", choices=("gguf", "hf"), default="gguf",
                   help=_h("gguf = llama-cpp-python (CPU)、hf = transformers",
                           "gguf = llama-cpp-python (CPU), hf = transformers"))
    q.add_argument("--baseline", help=_h("基準対の quantcross レポート (比の規則に要る)",
                                         "quantcross report of the baseline pair (needed by the ratio rules)"))
    q.add_argument("--max-new-tokens", type=int, default=48,
                   help=_h("1 問あたりに greedy で生成するトークンの上限 (既定 48)",
                           "maximum number of tokens generated greedily per prompt (default 48)"))
    q.add_argument("--threads", type=int, default=8,
                   help=_h("スレッド数 (既定 8。gguf は llama-cpp-python の n_threads、hf は torch のスレッド数)",
                           "number of threads (default 8; n_threads of llama-cpp-python for gguf, the torch thread "
                           "count for hf)"))
    q.add_argument("--dtype", default="bfloat16",
                   help=_h("--backend hf で読み込む dtype (既定 bfloat16。gguf では使わない)",
                           "dtype to load with --backend hf (default bfloat16; not used with gguf)"))
    q.add_argument("--device-map", default="cpu",
                   help=_h("--backend hf の transformers の device_map (既定 cpu。gguf では使わない)",
                           "device_map for transformers with --backend hf (default cpu; not used with gguf)"))
    cli._lang_option(q)
    q.set_defaults(fn=cmd_quant)


def setup_behavior(p) -> None:
    _set_epilog_tail(p, "behavior")
    p.add_argument("base", help=_h("原盤のフォルダ", "base folder"))
    p.add_argument("deriv", help=_h("派生のフォルダ", "derivative folder"))
    _common(p)
    _hf_opts(p, bilingual=True)
    p.add_argument("--max-new-tokens", type=int, default=48,
                   help=_h("1 問あたりに greedy で生成するトークンの上限 (既定 48)",
                           "maximum number of tokens generated greedily per prompt (default 48)"))
    p.add_argument("--limit", type=int, help=_h("同梱のプロンプトの先頭 N 問だけ (部分実行 → partial)",
                                                "only the first N bundled prompts (partial run → partial)"))
    p.add_argument("--threads", type=int, help=_h("torch のスレッド数", "number of torch threads"))
    p.set_defaults(fn=cmd_behavior)
