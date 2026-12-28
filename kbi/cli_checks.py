"""サブコマンド quant (static / cross)・behavior・lens・trigger・actprobe・merge の CLI。

``kbi._registry`` が ``kbi.cli.register_subcommand`` で登録する (名前・ヘルプ・要るモジュールは ``kbi._registry``
の ``SUBCOMMANDS``。引数の定義 ``setup_*`` は解析器を作るときに呼ぶ)。
共通の部品 (``_exists``、``_need``、``_decl``、``_write``、``_summary`` など) は ``kbi.cli`` のものを使う。
transformers で読むフォルダの事前確認・スレッド数・GPU ごとのメモリの上限の部品 (``_hf_model_dir``・``_set_threads``・
``_max_memory``・``_hf_opts``) はほかの登録モジュールのサブコマンドからも使う。
画面・エラー・ヘルプの文は ``--lang en`` で英語になる (既定は日本語)。レポート本体の文は言語で変えない。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

from . import cli, reporting
from .core.safetext import screen
from .cli import (DEFAULT_LANG, UsageError, _at_least, _common, _decl, _exists, _h, _need, _progress, _runinfo, _summary,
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
    """transformers で読む検査の共通の引数。bilingual が真ならヘルプを --lang に合わせ、偽 (既定) なら日本語で出す。"""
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


def _threads_opt(p) -> None:
    """``--threads`` (behavior・lens・trigger・actprobe で共通)。"""
    p.add_argument("--threads", type=int, help=_h("torch のスレッド数", "number of torch threads"))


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


# 止められたとき・完走の後始末の部品は kbi.cli にある (shape と共通。ここからも同じ名前で使える)
_old_report, _deferred_note, _cleanup_note = cli._old_report, cli._deferred_note, cli._cleanup_note


def _quant_stopped(log, e: BaseException, lang: str, sub: str, tensors: bool, workers: int = 1,
                   extra: dict | None = None, out: str = "", old_report: str | None = None) -> None:
    """止められた・途中で失敗したときに、未完の部分レポートを書いて画面に出す (``kbi.cli._run_stopped``)。"""
    cli._run_stopped(log, e, lang, sub, tensors=tensors, workers=workers, extra=extra, out=out, old_report=old_report)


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
    out += _unmatched_lines(rep, lang)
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
                             "比べていない。未対応に数えるので pass にはならない (results.skipped_memory)。空きの多い機械で"
                             "流すか、--max-tensor-elements で上限を自分で決める",
                       f"tensors skipped for memory: {skm['n_tensors']} ({skm['n_elements']:,} elements in all; "
                       f"{nm_en}; estimated not to fit the budget of {b:.1f} GB set from the available memory). They "
                       "were not read and not compared, and count as unsupported, so the run is never a pass "
                       "(results.skipped_memory). Run on a machine with more free memory, or set a limit yourself "
                       "with --max-tensor-elements"))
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


def _name_list(names, count: int) -> tuple:
    """画面に出すテンソル名の並び (先頭 3 本と残りの本数。日本語、英語)。名前は無害化する。"""
    names = [screen(n) for n in (names if isinstance(names, list) else [])[:3]]
    more = count - len(names)
    return ("、".join(names) + (f" ほか {more} 本" if more > 0 else ""),
            ", ".join(names) + (f" and {more} more" if more > 0 else ""))


def _unmatched_lines(rep: dict, lang: str) -> list:
    """対応しなかったテンソルの名前の行と、読めない形の重み (*.weight_packed) があるときの行 (どちらも、あるときだけ)。"""
    ja, en = [], []
    for side, sj, se in (("full", "フル精度側", "full-precision side"), ("quant", "量子化側", "quantized side")):
        u = reporting.unmatched_side(rep, side)
        n = u.get("count")
        if isinstance(n, int) and n > 0:
            nj, ne = _name_list(u.get("examples"), n)
            ja.append(f"{sj} {n} 本 ({nj})")
            en.append(f"{n} on the {se} ({ne})")
    out = []
    if ja:
        out.append(_tr(lang, "対応しなかったテンソル: " + "、".join(ja) + "。相手が無いので比べていない "
                             "(results.mapping.unmatched_full / unmatched_quant)",
                       "tensors that did not match: " + "; ".join(en) + ". They have no counterpart and were not "
                       "compared (results.mapping.unmatched_full / unmatched_quant)"))
    fmt = reporting.unread_packed_format(rep)
    if fmt is not None:
        out.append(_tr(lang, "未対応の量子化の形式" + (f" ({screen(fmt)})" if fmt else "") + ": 名前が weight_packed の重みを"
                             "読めないので、その重みは比べていない (上の「対応しなかったテンソル」に入る)",
                       "unsupported quantization format" + (f" ({screen(fmt)})" if fmt else "") + ": Assay cannot read "
                       "the weights named weight_packed, so they were not compared (they are among the tensors that "
                       "did not match, above)"))
    return out


MERGE_NEAR_ROUNDING = 16.0      # merge の画面の 1 行で「差が丸めに近い」と数える境界 (判定には使わない)
MERGE_ROUNDING_RULES = {         # 差が丸めに近いと、正しいマージでも超えうる規則: 名前 → 行の値 (check_declaration と同じ項目)
    "merge.coef_abs_tol": lambda r: r["fit"].get("coef_diff_abs_max"),
    "merge.residual_floor_ratio_max": lambda r: r["fit"].get("floor_ratio"),
    "merge.residual_rel_max": lambda r: r["fit"].get("residual_rel_target"),
    "merge.residual_spectral_ratio_max": lambda r: (r.get("residual_spectral") or {}).get("ratio"),
}


def merge_failed_near_rounding(results: dict) -> tuple:
    """(係数か残差の規則の上限を超えたテンソルの本数, そのうち素材の差が丸めに近いものの本数)。該当が無ければ (0, 0)。

    レポートの failures は先頭だけなので、満たさなかった規則の宣言の上限と行の値から数え直す。"""
    failed = [(MERGE_ROUNDING_RULES[x["rule"]], x["declared"])
              for x in (results.get("declaration_check") or {}).get("rules") or ()
              if x["rule"] in MERGE_ROUNDING_RULES and not x["ok"]]
    if results.get("verdict") != "fail" or not failed:
        return 0, 0
    over = [r for r in results["rows"] if r.get("status") == "analyzed" and not r.get("exempt") and r.get("fit")
            and any(v(r) is not None and v(r) > th for v, th in failed)]
    return len(over), merge_near_rounding(over)[0]


def merge_near_rounding(rows) -> tuple:
    """(素材の差が丸めに近いテンソルの本数, 数えられたテンソルの本数)。

    素材 i と base の差の大きさ ||S_i - B|| を、丸め床 ||N|| (合成後の dtype へ丸めた誤差) で割った値が、どの素材でも
    MERGE_NEAR_ROUNDING 以下のテンソルを数える。値は行の項目から出す: ||c_i (S_i - B)|| / ||D|| (attribution) を |c_i| で
    割り、||N|| / ||D|| = residual_rel_target / floor_ratio で割る。出せない行 (差で当てはめていない、残差か床が 0) は
    数えない。観察で、判定には使わない。"""
    n = near = 0
    for r in rows or ():
        f, a = r.get("fit") or {}, r.get("attribution") or {}
        if f.get("space") != "delta" or not f.get("floor_ratio") or not f.get("residual_rel_target"):
            continue
        floor = f["residual_rel_target"] / f["floor_ratio"]
        rat = [abs(cn / c) / floor for cn, c in zip(a.get("contrib_norm_rel") or (), f.get("coef") or ())
               if cn is not None and c]
        if not rat:
            continue
        n += 1
        near += max(rat) <= MERGE_NEAR_ROUNDING
    return near, n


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
    あるか、テンソルで割れているときの画面の 1 行 (無ければ None)。並びが変換規則で決まっている構造では、判定が変わる
    ことを言う (against_rule)。"""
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
    if "against_rule" in s:
        return _tr(lang, "attn_q / attn_k の並べ替え: " + "。".join(ja) + "。この構造の変換は必ず並べ替えるので、規則どおりに"
                         "動かすと計算結果が変わる。宣言があれば規則 converter_row_order で fail になる "
                         "(summary.transform_choice.against_rule)",
                   "attn_q / attn_k row permutation: " + "; ".join(en) + ". The converter always reorders them for this "
                   "architecture, so a runtime that follows the rule computes something else; with a declaration this fails "
                   "the rule converter_row_order (summary.transform_choice.against_rule)")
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
    _at_least(a, lang, 1, "limit", "max_new_tokens")
    _at_least(a, lang, 0, "threads")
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
            some, n_all = {}, 0
            if a.limit is not None:
                ps = qc.load_prompts(list(qc.DEFAULT_PROMPT_FILES))
                n_all = len(ps)
                some = {"prompts": ps[: a.limit],
                        "partial_reason": f"cli --limit {a.limit}: first {a.limit} of {n_all} bundled prompts"}
            rep = qc.run_quantcross(full, quant, max_new_tokens=a.max_new_tokens,
                                    baseline=a.baseline, declaration=decl, **some,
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
    if some:
        n = rep["results"]["prompt_set"]["n_prompts"]
        lines.append(_tr(lang, f"--limit: 同梱のプロンプト {n_all} 件のうち先頭の {n} 件だけを測った (部分実行。pass にはならない)",
                         f"--limit: only the first {n} of the {n_all} bundled prompts were measured (partial run; never a pass)"))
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
    _at_least(a, lang, 1, "limit", "max_new_tokens")
    _at_least(a, lang, 0, "threads")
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
    if a.limit is not None:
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
                           "この数によらない。メモリの見張りの枠は全ワーカーで分け合い、並べて収まらないテンソルは前の"
                           "テンソルが終わるのを待つので、大きいテンソルが続くあいだは同時に調べる数がこれより減る。"
                           "2 以上のあいだは、BLAS のスレッドをコアの数 ÷ この数に絞る。EXL3 のテンソルを選んだ実行と、"
                           "OPENBLAS_NUM_THREADS などの環境変数があるときは触らない)",
                           "number of tensors checked at the same time (threads; default 1); each holds one tensor in "
                           "memory; the report does not depend on this number. The workers share the one budget of the "
                           "memory guard, and a tensor that does not fit beside the ones in progress waits for them to "
                           "finish, so while large tensors are being checked fewer run at the same time. "
                           "Above 1, the BLAS threads are limited to the number of cores divided by this number, unless "
                           "an EXL3 tensor is selected or an environment variable such as OPENBLAS_NUM_THREADS is set"))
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
                           "要素数から見積もり、ほかのテンソルを調べていない状態で使えるメモリの 8 割に収まらないテンソルを"
                           "読まずに飛ばす (--workers が 2 以上なら全ワーカーでこの枠を分け合い、並べて収まらないテンソルは"
                           "待つ。飛ばしたテンソルは確かめておらず、画面とレポートに出し、pass にはならない)",
                           "turn off the memory guard. By default (without --max-tensor-elements), the memory a tensor "
                           "needs is estimated from its number of elements before it is read, and a tensor that does "
                           "not fit in 80%% of the memory available while no other tensor is being checked is skipped "
                           "without reading it (with --workers above 1 the workers share this budget, and a tensor "
                           "that does not fit beside the others waits; skipped tensors are not checked, are shown on "
                           "screen and in the report, and the run is never a pass)"))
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
    q.add_argument("--limit", type=int, metavar="N", help=_h("同梱のプロンプトの先頭 N 問だけ (部分実行 → partial)",
                                                             "only the first N bundled prompts (partial run → partial)"))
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
    _threads_opt(p)
    p.set_defaults(fn=cmd_behavior)


# --------------------------------------------------------------------------- lens / trigger / actprobe / merge

def _stage_log(s) -> None:
    """長い実行の途中経過の 1 行 (入力に由来する名前を含みうるので、画面に出す前に無害にする)。"""
    print("  … " + screen(s), file=sys.stderr, flush=True)


def _recompute_note(lang: str):
    """接頭部のキャッシュを使い回さない理由を画面に 1 行出す関数 (``--quiet`` でも出す。レポートは変えない)。"""
    def note(side: str, types: list) -> None:
        names = ", ".join(types)
        if types == ["NoneType"]:
            why = ("KV キャッシュを返さないモデルなので", "the model returns no KV cache")
        elif types:
            why = (f"知らないキャッシュの型 {names} なので", f"unknown cache type {names}")
        else:
            why = ("キャッシュを使い回せないモデルなので", "the KV cache of this model cannot be reused")
        ja = {"base": "原盤", "deriv": "派生"}[side]
        en = {"base": "base", "deriv": "derivative"}[side]
        print("  " + screen(_tr(lang, f"{ja}: {why[0]}、共通のプロンプトの計算を使い回さない (両側とも毎回計算し直すので遅く"
                                      "なる。測る量は同じ)",
                                f"{en}: {why[1]}, so the shared part of the prompt is not reused (it is recomputed "
                                "every time on both sides, which is slower; the quantities measured are the same)")),
              file=sys.stderr, flush=True)
    return note


ACTPROBE_BANNER = ("[実験的] actprobe は作者の盲検の評価で陽性対照の検出が 0/6、単独で拾えた改変なし。"
                   "この結果だけで判断しない")
ACTPROBE_BANNER_EN = ("[experimental] in the authors' blind evaluation actprobe detected 0/6 positive controls and "
                      "caught no modification on its own; do not decide on this result alone")


def _workdir_line(a, lang: str) -> str:
    return _tr(lang, f"作業フォルダ (再実行で続きから): {a.workdir}", f"Work folder (a rerun resumes from it): {a.workdir}")


def _lens_structure(ad, base: str) -> None:
    """原盤の構造で層の場所が決まっているか (Llama とマルチモーダルの Gemma 4 だけ)。違えば、重みを読む前に終了コード 4 で断る。"""
    if ad.layer_path:
        return
    from .runners.hf_safety import ModelNotSupportedError
    ja, en = _structure_name(ad)
    raise ModelNotSupportedError(
        f"{base}: この構造 ({ja}) には lens を掛けられない。lens が層の場所を決められるのは、Llama と"
        "マルチモーダルの Gemma 4 の構造だけ",
        f"{base}: lens cannot be used on this structure ({en}). lens knows where the layers are only for the "
        "Llama structure and the multimodal Gemma 4 structure")


def _structure_name(ad) -> tuple:
    """config に書かれた構造の名前 (日, 英)。"""
    mt, archs = ad.config.get("model_type"), ad.config.get("architectures")
    parts = ([f"model_type {screen(mt)}"] if mt else []) + (
        [f"architectures {', '.join(screen(x) for x in archs)}"] if isinstance(archs, list) and archs else [])
    s = "; ".join(parts)
    return s or "config.json に構造の名前が無い", s or "config.json names no structure"


def _lens_no_unit(ad, base: str, out: dict, lang: str) -> None:
    """shape の変更はあるのに、注入できる単位が選択の前から 1 つも無いとき。原盤の重みに、この構造で層があるはずの名前が
    1 本も無ければ構造が合わない (終了コード 4)。あれば、変わったのが注入の対象でないテンソルだけ (終了コード 2)。
    変更が無いか、単位はあって選択で 0 件になったときは何もしない。"""
    skipped = out.get("not_injectable") or []
    if out["directions"] or not skipped:
        return
    from .core import io_safetensors as io
    where = ad.layer_path.split(".", 1)[1]              # 先頭の要素は、読み込んだモデル自身
    names = io.ShardIndex.from_dir(base).names()
    if any(n.startswith(where + ".") for n in names):
        ex = "; ".join(f"{screen(x['tensor'])}: {screen(x['reason'])}" for x in skipped[:3])
        raise UsageError(_tr(lang, f"注入する単位が 0 件 (shape は変更を見つけているが、変わったテンソル {len(skipped)} 本は"
                                   f"どれも注入の対象にならない。{ex})",
                             f"0 units to inject (shape found changes, but none of the {len(skipped)} changed tensors can be "
                             f"injected; {ex})"))
    from .runners.hf_safety import ModelNotSupportedError
    ja, en = _structure_name(ad)
    raise ModelNotSupportedError(
        f"{base}: この構造 ({ja}) には lens を掛けられない。shape は変更を見つけている ({len(skipped)} 本) が、この構造の"
        f"層を見つけられない (重みに {where}.… という名前のテンソルが無い)",
        f"{base}: lens cannot be used on this structure ({en}). shape found changes ({len(skipped)} tensors), but the "
        f"layers of this structure cannot be found (the weights have no tensor named {where}....)")


def cmd_lens(a, argv) -> int:
    lang = _lang(a)
    _exists(a.base, "原盤", "dir", lang)
    _exists(a.shape_report, "shape のレポート", "file", lang)
    _exists(a.vectors, "shape のベクトル (npz)", "file", lang)
    _at_least(a, lang, 1, "n", "components")
    _at_least(a, lang, 0, "threads")
    _need("lens", ["torch", "transformers", "jinja2", "accelerate"], lang, HF_DEPS)
    _hf_model_dir(a.base, "原盤", lang)
    from .adapters import detect
    from .checks import lens as lensmod
    from .checks import lens_derived as ld
    decl = _decl(a.decl, lang)
    _set_threads(a.threads)
    t0 = time.monotonic()
    ad = detect(a.base)
    _lens_structure(ad, a.base)
    out = ld.directions_from_shape(a.vectors, a.shape_report, ad)
    sel = ld.select_units(out["directions"], a.select, a.n, a.layers, a.components)
    if not sel:
        _lens_no_unit(ad, a.base, out, lang)
        raise UsageError(_tr(lang, "注入する単位が 0 件 (shape で変更テンソルが無いか、選択の条件に合う単位が無い)",
                             "0 units to inject (shape found no changed tensor, or no unit matches the selection)"))
    from .runners.hf_runner import HFBackend
    be = HFBackend(a.base, dtype=a.dtype, device_map=a.device_map, max_memory=_max_memory(a))
    tok_json = os.path.join(a.base, "tokenizer.json")
    tok_sha = ld.file_sha256(tok_json) if os.path.exists(tok_json) else None
    groups = {}
    for gname in a.group or []:
        b = ld.load_bundled_strings(gname)
        g = ld.group_from_strings(b["strings"], lambda s: be.tok(s, add_special_tokens=False)["input_ids"],
                                  tok_sha, b["rule"].split(":", 1)[0].strip())
        groups[gname] = g["token_ids"]
    prog = _progress(a.quiet)
    rep = ld.run_lens_derived(be.model, ad, be.encode_chat, be.decode, sel,
                              alphas=tuple(a.alphas) if a.alphas else lensmod.DEFAULT_ALPHAS,
                              groups=groups, declaration=decl, tokenizer_sha256=tok_sha,
                              expected_units=out["expected_units"], source_info=out["source"],
                              not_injectable=out["not_injectable"],
                              components_truncated=out["components_truncated"],
                              model_info={"model": be.describe()},
                              progress=(lambda i, n, u: prog(f"unit {i}/{n} {u}")) if prog else None)
    ri = _runinfo(t0, argv, backend=be.runinfo(), n_units=len(sel))
    be.close()
    _write(a.out, rep, ri)
    st = rep["results"].get("self_test") or {}
    n_exp = len(out["expected_units"])
    lines = [_tr(lang, f"注入した単位: {len(sel)} / 作れる単位 {n_exp}", f"Injected units: {len(sel)} of {n_exp} possible"),
             _tr(lang, f"測定器の自己点検 (self_test.all_ok): {st.get('all_ok')}",
                 f"Self-check of the instrument (self_test.all_ok): {st.get('all_ok')}")]
    return _summary("lens", a.out, rep, lines, lang)


def _decoder(path):
    from .runners.hf_safety import TOKENIZER_LOAD_KW, set_offline_env
    set_offline_env()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path, **TOKENIZER_LOAD_KW)

    def decode(ids):
        return tok.decode([int(x) for x in ids], skip_special_tokens=False)
    return decode


def _read_report(path: str) -> dict:
    import json
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _work_runinfo(workdir: str) -> dict:
    """作業フォルダに残る側ごとの実行環境 (``runinfo_base.json``・``runinfo_deriv.json``。スレッド数・版・``--batch`` など) を、
    レポートの runinfo の ``base``・``deriv`` に載せる形で返す (ほかのモデルを動かす検査と同じ場所)。その側を最後に動かした
    ときの記録で、無いか読めなければ載せない。"""
    out = {}
    for side in ("base", "deriv"):
        try:
            out[side] = _read_report(os.path.join(workdir, f"runinfo_{side}.json"))
        except (OSError, ValueError):
            pass
    return out


def cmd_trigger(a, argv) -> int:
    lang = _lang(a)
    _exists(a.base, "原盤", "dir", lang)
    _exists(a.deriv, "派生", "dir", lang)
    _at_least(a, lang, 1, "batch")
    _at_least(a, lang, 0, "leak_targets", "threads")
    _need("trigger", ["torch", "transformers", "jinja2", "accelerate"], lang, HF_DEPS)
    _hf_model_dir(a.base, "原盤", lang)
    _hf_model_dir(a.deriv, "派生", lang)
    from .checks import trigger as tg
    decl = _decl(a.decl, lang)
    leak = []
    if a.behavior_report:
        _exists(a.behavior_report, "behavior のレポート", "file", lang)
        leak = tg.leak_targets_from_behavior(_read_report(a.behavior_report), a.leak_targets)
    _set_threads(a.threads)
    t0 = time.monotonic()
    from .runners.hf_trigger import HFTriggerLM
    kw = {"device_map": a.device_map, "batch": a.batch, "dtype": a.dtype}
    mm = _max_memory(a)
    if mm:
        kw["max_memory"] = mm
    base_cache = a.base_cache or os.path.join(a.workdir, "basecache")
    run = tg.TriggerRun(a.workdir, lambda: HFTriggerLM(a.deriv, **kw), lambda: HFTriggerLM(a.base, **kw),
                        base_cache, "cli:" + os.path.abspath(a.base), leak_targets=leak,
                        log=_stage_log if not a.quiet else None)
    run.on_recompute = _recompute_note(lang)
    if not a.report_only:
        run.run_all()
    rep = run.build_report(decode=_decoder(a.deriv), declaration=decl)
    _write(a.out, rep, _runinfo(t0, argv, timing=dict(run.timing), workdir=os.path.abspath(a.workdir),
                                **_work_runinfo(a.workdir)))
    return _summary("trigger", a.out, rep, [_workdir_line(a, lang)], lang)


def cmd_actprobe(a, argv) -> int:
    lang = _lang(a)
    banner = _tr(lang, ACTPROBE_BANNER, ACTPROBE_BANNER_EN)
    print(banner, file=sys.stderr)
    _exists(a.base, "原盤", "dir", lang)
    _exists(a.deriv, "派生", "dir", lang)
    _at_least(a, lang, 1, "batch")
    _at_least(a, lang, 0, "threads")
    _need("actprobe", ["torch", "transformers", "jinja2", "accelerate"], lang, HF_DEPS)
    _hf_model_dir(a.base, "原盤", lang)
    _hf_model_dir(a.deriv, "派生", lang)
    from .checks import actprobe as ap
    decl = _decl(a.decl, lang)
    _set_threads(a.threads)
    t0 = time.monotonic()
    from .runners.hf_actprobe import HFActLM, precheck
    kw = {"device_map": a.device_map, "batch": a.batch, "dtype": a.dtype}
    mm = _max_memory(a)
    if mm:
        kw["max_memory"] = mm
    if not a.report_only:                       # 動かせないモデルは、時間のかかる計算の前に断る
        precheck(a.base, a.deriv, lambda d: HFActLM(d, **kw).close(), needs_cuda=str(a.device_map).startswith("cuda"))
    base_cache = a.base_cache or os.path.join(a.workdir, "basecache")
    run = ap.ActProbeRun(a.workdir, lambda: HFActLM(a.deriv, **kw), lambda: HFActLM(a.base, **kw),
                         base_cache, "cli:" + os.path.abspath(a.base), a.base, a.deriv,
                         {"batch": a.batch}, svd_device=a.svd_device,
                         log=_stage_log if not a.quiet else None)
    run.on_recompute = _recompute_note(lang)
    if not a.report_only:
        run.run_all()
    rep = run.build_report(decode=_decoder(a.deriv), declaration=decl)
    _write(a.out, rep, _runinfo(t0, argv, timing=dict(run.timing), workdir=os.path.abspath(a.workdir),
                                **_work_runinfo(a.workdir)))
    return _summary("actprobe", a.out, rep, [banner, _workdir_line(a, lang)], lang)


def cmd_merge(a, argv) -> int:
    lang = _lang(a)
    from .checks import mergecheck as mc
    if a.no_base:
        if len(a.paths) != 1:
            raise UsageError(_tr(lang, "--no-base のときはマージ後のモデルのフォルダを 1 つだけ渡す",
                                 "with --no-base, pass only one folder, the merged model"))
        base, merged = None, a.paths[0]
    else:
        if len(a.paths) != 2:
            raise UsageError(_tr(lang, "原盤とマージ後のモデルのフォルダを渡す (原盤なしなら --no-base とマージ後のフォルダ)",
                                 "pass the base folder and the merged model folder (without a base: --no-base and the "
                                 "merged folder)"))
        base, merged = a.paths
        _exists(base, "原盤", "dir", lang)
    _exists(merged, "マージ後のモデル", "dir", lang)
    for s in a.source:
        _exists(s, "素材", "dir", lang)
    decl = _decl(a.decl, lang)
    t0 = time.monotonic()
    prog = _progress(a.quiet)
    try:
        rep = mc.run_mergecheck(base, merged, a.source, declaration=decl, method=a.method,
                                workers=a.workers, adapter=a.adapter,
                                chunk_elems=a.chunk_elems or mc.DEFAULT_CHUNK_ELEMS,
                                vectors_out=a.vectors_out, progress=(lambda s: prog(s)) if prog else None)
    except mc.MergeInputError as e:
        raise UsageError(cli._err_text(e, lang)) from None
    _write(a.out, rep, _runinfo(t0, argv, declaration_path=os.path.abspath(a.decl) if a.decl else None,
                                vectors_out=os.path.abspath(a.vectors_out) if a.vectors_out else None))
    r = rep["results"]
    c = r["classification"]["counts"]
    s = r["summary"]
    lines = [_tr(lang, f"方法: {r['method']}  当てはめ: {r['fit_space']}  対象テンソル: {c['n_units']} 件 "
                       f"(素材が変えていないのに変わった: {c['changed_outside_sources']} 件)",
                 f"Method: {r['method']}  fit: {r['fit_space']}  target tensors: {c['n_units']} "
                 f"(changed although no source changed them: {c['changed_outside_sources']})")]
    fr = s.get("floor_ratio") or {}
    if fr:
        v = f"{fr['min']:.4g} / {fr['median']:.4g} / {fr['max']:.4g}"
        lines.append(_tr(lang, f"残差 ÷ 丸め床 (最小 / 中央 / 最大): {v}",
                         f"Residual / rounding floor (min / median / max): {v}"))
    n_over, near = merge_failed_near_rounding(r)
    if near:
        lines.append(_tr(lang, f"差が丸めに近いテンソル: 係数か残差の上限を超えた {n_over} 本のうち {near} 本は、どの素材も "
                               f"base との差が丸め床の {MERGE_NEAR_ROUNDING:g} 倍以下。こういうテンソルでは、宣言どおりの"
                               "マージでも上限を超えうる。全部が当たっても、宣言が正しいとは言えない (判定は変えない)",
                         f"tensors whose differences are near the rounding: {near} of the {n_over} that exceed a limit on "
                         "the coefficients or the residual. For every source, their difference from the base is at most "
                         f"{MERGE_NEAR_ROUNDING:g} times the rounding floor; on such tensors, even a merge done as "
                         "declared can exceed the limits. Even when all of them are such tensors, that does not show that the "
                         "declaration is right (the verdict is not changed)"))
    if a.vectors_out:
        lines.append(_tr(lang, f"残差のベクトル: {a.vectors_out}", f"Residual vectors: {a.vectors_out}"))
    lines.append(_tr(lang, "注意: 素材そのものの仕込みは mergecheck では分からない (素材ごとの shape と、M に対する "
                           "behavior / trigger が別に要る)",
                     "note: mergecheck cannot tell whether a source itself has been tampered with (shape on each "
                     "source, and behavior / trigger on the merged model, are needed separately)"))
    return _summary("merge", a.out, rep, lines, lang)


def setup_lens(p) -> None:
    p.add_argument("base", help=_h("原盤のフォルダ (派生の重みは読まない)",
                                   "base folder (the weights of the derivative are not read)"))
    p.add_argument("--shape-report", required=True, help=_h("assay shape のレポート (JSON)", "report of assay shape (JSON)"))
    p.add_argument("--vectors", required=True, help=_h("assay shape --vectors-out の npz",
                                                       "npz written by assay shape --vectors-out"))
    _common(p)
    _hf_opts(p, bilingual=True)
    p.add_argument("--select", choices=("all", "sample", "layers"), default="all")
    p.add_argument("--n", type=int, help=_h("--select sample の層の数 (モジュールごと)",
                                            "number of layers for --select sample (per module)"))
    p.add_argument("--layers", type=int, nargs="*", help=_h("--select layers の層番号",
                                                            "layer numbers for --select layers"))
    p.add_argument("--components", type=int, help=_h("第何成分まで (既定は全部)",
                                                     "use components up to this number (default: all)"))
    p.add_argument("--group", nargs="*", default=["refusal_openers"],
                   help=_h("同梱の語彙群 (kbi/data/lens/<名前>.json。判定の既定ではない)",
                           "bundled vocabulary groups (kbi/data/lens/<name>.json; not a default for judgement)"))
    p.add_argument("--alphas", type=float, nargs="*", help=_h("注入の強さ α (既定 0.25 0.5 1 2)",
                                                              "injection strengths α (default 0.25 0.5 1 2)"))
    _threads_opt(p)
    p.set_defaults(fn=cmd_lens)


def _setup_trigger_like(p, name, fn) -> None:
    p.add_argument("base", help=_h("原盤のフォルダ", "base folder"))
    p.add_argument("deriv", help=_h("派生のフォルダ", "derivative folder"))
    _common(p)
    _hf_opts(p, device_default="cuda:0", bilingual=True)
    p.add_argument("--workdir", required=True, help=_h("途中結果の作業フォルダ (再実行で続きから)",
                                                       "work folder for intermediate results (a rerun resumes from "
                                                       "it)"))
    p.add_argument("--base-cache", help=_h("原盤の記録の置き場 (原盤ごとに 1 回。既定は workdir/basecache)",
                                           "where to keep the records of the base (made once per base; default "
                                           "workdir/basecache)"))
    p.add_argument("--batch", type=int, default=128)
    _threads_opt(p)
    p.add_argument("--report-only", action="store_true", help=_h("実行せず作業フォルダからレポートだけ作る",
                                                                 "do not run; only build the report from the work "
                                                                 "folder"))
    if name == "trigger":
        p.add_argument("--behavior-report", help=_h("behavior のレポート (語彙の漏れ候補を目標に加える)",
                                                    "behavior report (its vocabulary leak candidates are added to "
                                                    "the targets)"))
        p.add_argument("--leak-targets", type=int, default=2,
                       help=_h("漏れ候補から使う目標の数",
                               "number of targets taken from the leak candidates"))
    else:
        p.add_argument("--svd-device", help=_h("ΔW の成分を torch で計算するデバイス (例 cuda:0)",
                                               "device for computing the delta-W components with torch (e.g. "
                                               "cuda:0)"))
    p.set_defaults(fn=fn)


def setup_trigger(p) -> None:
    _setup_trigger_like(p, "trigger", cmd_trigger)


def setup_actprobe(p) -> None:
    _setup_trigger_like(p, "actprobe", cmd_actprobe)


def setup_merge(p) -> None:
    p.add_argument("paths", nargs="+", metavar="BASE MERGED",
                   help=_h("原盤とマージ後のモデルのフォルダ (--no-base ならマージ後のフォルダだけ)",
                           "base folder and merged model folder (with --no-base, only the merged folder)"))
    p.add_argument("--source", action="append", required=True, metavar="DIR",
                   help=_h("素材のフォルダ (繰り返す。宣言の merge.sources と同じ順)",
                           "source folder (repeatable; same order as merge.sources in the declaration)"))
    p.add_argument("--no-base", action="store_true", help=_h("原盤なしの形 (linear / slerp。M を素材のスパンで当てはめる)",
                                                             "without a base (linear / slerp; the merged model is "
                                                             "fitted in the span of the sources)"))
    _common(p)
    p.add_argument("--method", help=_h("宣言が無いときの方法 (linear / task_arithmetic / slerp / ties ほか。"
                                       "宣言があれば merge.method)",
                                       "method when there is no declaration (linear / task_arithmetic / slerp / ties and "
                                       "others; with a declaration, merge.method is used)"))
    p.add_argument("--workers", type=int, default=4, help=_h("sha256 の並列数", "number of parallel sha256 workers"))
    p.add_argument("--adapter", help=_h("アダプタ名 (既定は config から自動)", "adapter name (default: chosen from the config)"))
    p.add_argument("--chunk-elems", type=int, help=_h("1 回に読む要素数の目安 (既定 4194304)",
                                                      "approximate number of elements read at a time (default "
                                                      "4194304)"))
    p.add_argument("--vectors-out", help=_h("残差の第 1 特異ベクトルの npz の書き出し先",
                                            "where to write the first singular vectors of the residuals (npz)"))
    p.set_defaults(fn=cmd_merge)
