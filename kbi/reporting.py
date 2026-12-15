"""検査レポートの読み方 (CLI の終了コード) と、複数のレポートを 1 つの判定資料にまとめる処理。

**検査の中身・統計・判定は変えない。** 各レポートの ``results.verdict`` (と files 系の所見の水準) を、次の 3 つの
「結果の区分」に読み替えるだけ。

| 区分 | 終了コード | レポートの値 |
|---|---|---|
| ``no_findings`` (要調査の所見なし) | 0 | verdict が ``pass`` / ``consistent_with_self_measurement``。files / files.gguf は danger と warning が 0 件 |
| ``findings`` (要調査の所見あり) | 1 | verdict が ``fail``。files / files.gguf は danger か warning が 1 件以上 |
| ``undetermined`` (判定できない) | 3 | verdict が ``not_judged`` / ``partial`` (宣言なし、中身の規則なし、被覆の不足、部分実行) |

files / files.gguf は宣言照合を持たない (verdict は常に ``not_judged``) ので、所見の水準 (``results.counts``) で
読む。これは files の既存の水準 (danger / warning / notice / info) をそのまま使い、新しい閾値は作らない。
終了コード 2 は使い方や環境の誤り、4 は検査の途中で起きた想定外の失敗 (CLI が使う)。

まとめ (``merge_reports``) の総合の区分は「最も重い区分を採る」: findings > undetermined > no_findings。
実施していない検査は ``not_run`` に必ず載せ、``require`` で指定した検査が無ければ総合は undetermined にする。
「実施したか」を数える検査の単位 (``CHECK_GROUPS``) と、参考扱い・実験的・測定のみの検査の注記は ``register_*`` で
登録する。このモジュールが登録するのは files と shape だけで、ほかの検査は登録モジュール (``kbi._registry``。読み込みの
終わりに ``kbi.extend`` がそれを呼ぶ) が登録する。
参考扱いの検査 (``REFERENCE_CHECKS``) は総合に数えず、``results.reference`` (参考欄) にだけ載せる。

まとめの形式 (``kbi.report_merge/0.4``) の主な欄:

- ``results.checks[]``: 入力のレポートごとの要約 (区分、verdict、宣言の素性など)。files 系は所見の水準の件数
  ``counts``、所見の種類ごとの件数 ``finding_kinds`` (danger・warning) と ``minor_finding_kinds`` (notice・info。
  1 件以上のときだけ)、理由で解説の文が変わる所見の場合 ``finding_cases`` (当てはまるときだけ)、原盤なしの点検の
  ``mode`` (``deriv_only`` のときだけ)、読まなかった・読み切れなかったもの ``coverage_gaps`` (理由ごとの件数と
  代表 3 件、出どころの種類 ``sources``、影響なしの件数 ``n_not_applicable``)、files は外部スキャナ (picklescan /
  ModelScan) の実施状況 ``external_scanners``。shape は満たさなかった規則と場合 ``failed_rules`` (1 つ以上のとき
  だけ)。files 系と shape 以外の検査 (宣言照合の検査) は、満たさなかった規則 ``rules_not_met``
  ([{rule, source, declared, observed}]。照合 0 件で満たさなかった規則には ``not_evaluable: true``) と所見の種類
  ごとの件数を、あるときだけ載せる。
- ``results.coverage_gaps``・``results.coverage_guide``: 読まなかった・読み切れなかったものと、まとめに出た理由
  だけの「意味・影響・対処」(``coverage_guide``)。
- ``results.finding_guide``: まとめに出た理由コードだけの「意味・よくある無害な理由・影響・確かめ方と対処」
  ({理由コード: {label, meaning, benign, impact, action, levels[, by_case]}}。``finding_guide``)。解説は理由コード
  から表を引くので、入力のレポートに ``finding_guide`` が無くても出る。
- files の原盤なしの点検 (``results.mode = "deriv_only"``) は、danger・warning が無ければ「判定できない」に数える。

Markdown には、総合、検査ごとの結果、「所見の読み方 (この資料に出た所見だけ)」、読まなかった・読み切れなかったもの
の節を出す。CLI の要約は満たさなかった規則と所見の内訳を ``detail_lines`` で出す。
出力は ``determinism.dumps`` で書き、時刻・ホスト・絶対パスを含めない (同一入力 → 同一バイト。入力の並び順にも
依存しない)。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

from . import __version__, extend as _extend
from .core import coverage_guide as cgd, determinism, finding_guide as fgd, json_schema
from .core.safetext import md_text, md_value


_ASSAY_MARK_RE = re.compile(r"\*(?:\.[A-Za-z0-9]+)?")


def _md_example(p) -> str:
    """被覆の行の代表のパス。Assay が作る印 (``*`` はフォルダ全体、``*.gguf`` などは拡張子ごとのまとめ) はそのまま
    出す (先頭の ``*`` のうしろは英数字とドットだけで、閉じる ``*`` が無いので Markdown の強調にならない)。"""
    p = str(p)
    return p if _ASSAY_MARK_RE.fullmatch(p) else md_value(p)


MERGE_SCHEMA_ID = "kbi.report_merge/0.4"
MERGE_SCHEMA_PREFIX = "kbi.report_merge/"

NO_FINDINGS, FINDINGS, UNDETERMINED = "no_findings", "findings", "undetermined"
EXIT = {NO_FINDINGS: 0, FINDINGS: 1, UNDETERMINED: 3}
EXIT_USAGE = 2
EXIT_ERROR = 4
SEVERITY = {NO_FINDINGS: 0, UNDETERMINED: 1, FINDINGS: 2}
VERDICT_SEVERITY = {"pass": 0, "consistent_with_self_measurement": 1, "not_judged": 2, "partial": 3,
                    "fail": 4}
OUTCOME_JA = {NO_FINDINGS: "要調査の所見なし", FINDINGS: "要調査の所見あり",
              UNDETERMINED: "判定できない"}
OUTCOME_EN = {NO_FINDINGS: "no findings to investigate", FINDINGS: "findings to investigate",
              UNDETERMINED: "undetermined"}
# 人が読む文の言語 (画面とまとめ)。既定は日本語。英語はキーを足す (既定のまとめのバイトは変えない)
LANGS = ("ja", "en")
DEFAULT_LANG = "ja"
VERDICT_JA = {"pass": "宣言どおり (pass)",
              "consistent_with_self_measurement": "自己実測の宣言と整合 (consistent_with_self_measurement)",
              "fail": "宣言と合わない (fail)", "not_judged": "判定なし (not_judged)",
              "partial": "部分実行 (partial)"}

# まとめで「実施したか」を数える単位 (登録順に not_run に並ぶ)。値はその単位に数えるレポートの check 名
CHECK_GROUPS = {
    "files": ("files", "files.gguf"),
    "shape": ("shape",),
}
GROUP_NOTES: dict = {}              # 単位 → 未実施の一覧に添える注記
# 参考扱いの検査 (check → 注記): 総合の区分に数えず、実施した検査の一覧にも入れない。まとめの「参考」欄にだけ載せる
REFERENCE_CHECKS: dict = {}
NOT_IMPLEMENTED: dict = {}          # 名前だけあって実装の無い検査 (今は無い)
EXPERIMENTAL_CHECKS: dict = {}      # check → 実験的な検査であることの注記 (results.checks[].experimental)
MEASUREMENT_ONLY = {"shape.diff": "変更テンソルの列挙のみ (合否を持たない)",
                    "shape.spectral": "スペクトル統計のみ (合否を持たない)"}
# 上の注記の英語 (--lang en)。登録の note_en で足す。無いものは日本語の注記をそのまま使う
GROUP_NOTES_EN: dict = {}
REFERENCE_CHECKS_EN: dict = {}
EXPERIMENTAL_CHECKS_EN: dict = {}
MEASUREMENT_ONLY_EN = {"shape.diff": "lists changed tensors only (no pass / fail)",
                       "shape.spectral": "spectral statistics only (no pass / fail)"}
FILES_CHECKS = ("files", "files.gguf")
COVERAGE_EXAMPLES = 3
COVERAGE_REASON_JA = cgd.LABEL_JA
GGUF_WEIGHTS_NOT_COMPARED = "gguf_weights_not_compared_to_base"     # files の notice (重みの中身は未比較)
EXTERNAL_SCANNERS = ("picklescan", "modelscan")


# 重みを比べる検査 (check → まとめでの呼び名)。files 系は重みの値を読まない。ほかの検査 (モデルを実行して出力を比べる
# 検査など) は重みの値そのものを比べないので、ここに無い
WEIGHT_CHECKS = {"shape": "shape", "quantstatic": "quant static"}
WEIGHTS_COMPARED, WEIGHTS_FILE_HASH, WEIGHTS_NOT_COMPARED = "compared", "file_sha256_only", "not_compared"

# まとめを要約するときの決まり (results.summary_rules と Markdown の末尾の節。人と LLM の両方に向けた固定の文)
SUMMARY_RULES_JA = (
    "verdict と区分 (総合・検査ごと) は、この資料の語のまま引用する。別の語に言い換えない",
    "実施していない検査と、比べていない・読んでいない範囲 (「重みの比較」「実施していない検査」「読まなかった・"
    "読み切れなかったもの」) を必ず書く。書かれていないことを「確かめた」ことにしない",
    "「要調査の所見なし」や pass を、「問題なし」「安全」「同じ」「クリーン」と言い換えない。この資料が示すのは、実施した"
    "検査が測った範囲のことだけ",
    "重みについて書けるのは「重みの比較」の項目にあることだけ。files だけの資料から「重みは同じ」「違いは"
    "テンプレートとコードだけ」とは言えない",
    "途中で止まった実行 (部分レポート `*.partial.json`・`*.partial.jsonl`、終了コード 4 や 137) からは結論を出さない。"
    "この資料に入るのは完走したレポートだけ",
    "数字は、レポートの項目名 (例 `results.diff.counts.changed`) をつけて引く。項目に無い数字を作らない",
)
SUMMARY_RULES_EN = (
    "Quote the verdict and the category (overall and per check) in the words of this record. Do not replace them with "
    "other words",
    "Always state the checks that were not run and what was not compared or not read (\"Weight comparison\", "
    "\"Checks not run\", \"Not inspected or only partly inspected\"). Do not treat what is not written here as checked",
    "Do not reword \"no findings to investigate\" or pass as \"no problem\", \"safe\", \"the same\" or \"clean\". "
    "This record shows only what the checks that were run measured",
    "About the weights, say only what the \"Weight comparison\" item says. A record with files only cannot show that "
    "the weights are the same or that the only differences are in templates and code",
    "Draw no conclusion from a run that stopped part-way (partial reports `*.partial.json` / `*.partial.jsonl`, exit "
    "code 4 or 137). Only completed reports are in this record",
    "Cite numbers with the report field they come from (e.g. `results.diff.counts.changed`). Do not make up numbers "
    "that are not in a field",
)


class MergeInputError(ValueError):
    """まとめの入力が kbi.report/0.3 のレポートでない、重複している、など (CLI の終了コード 2)。"""


def check_lang(lang: str) -> str:
    """人が読む文の言語 (ja / en)。それ以外は ValueError。"""
    if lang not in LANGS:
        raise ValueError(f"lang must be one of {LANGS}: {lang!r}")
    return lang


def _note(d_ja: dict, d_en: dict, key, lang: str):
    """登録された注記 (英語があれば英語)。"""
    if lang == "en" and key in d_en:
        return d_en[key]
    return d_ja.get(key)


# --------------------------------------------------------------------------- 1 つのレポートの区分

def classify(rep: dict, lang: str = DEFAULT_LANG) -> dict:
    """1 つのレポートの結果の区分。戻り値: {outcome, exit_code, verdict, reason}。reason は ``lang`` の言語。"""
    if check_lang(lang) == "en":
        return _classify_en(rep)
    check = rep.get("check")
    res = rep.get("results") or {}
    verdict = res.get("verdict")
    if check in FILES_CHECKS:
        c = res.get("counts") or {}
        nd, nw = int(c.get("danger", 0) or 0), int(c.get("warning", 0) or 0)
        if nd or nw:
            out, why = FINDINGS, f"files の所見: danger {nd} 件、warning {nw} 件"
            if res.get("mode") == "deriv_only":
                why += " (原盤との比較は未実施)"
        elif res.get("status") == "not_compared" and res.get("mode") != "deriv_only":
            # 原盤を渡されたがメタデータを比べていない (分割 GGUF の 2 つ目以降など): 「所見なし」と言い切らない
            out, why = UNDETERMINED, (f"files の所見: danger 0 件、warning 0 件。原盤とのメタデータの比較は未実施 "
                                      f"(status not_compared) のため判定できない "
                                      f"(notice {int(c.get('notice', 0) or 0)} 件)")
        elif res.get("mode") == "deriv_only":
            # 原盤なしの点検 (--no-base): 比較をしていないので「所見なし」と言い切らない
            out, why = UNDETERMINED, (f"files の所見: danger 0 件、warning 0 件。原盤との比較は未実施 (--no-base) "
                                      f"のため判定できない (notice {int(c.get('notice', 0) or 0)} 件、"
                                      f"info {int(c.get('info', 0) or 0)} 件)")
        else:
            out, why = NO_FINDINGS, (f"files の所見: danger 0 件、warning 0 件 (notice "
                                     f"{int(c.get('notice', 0) or 0)} 件、info {int(c.get('info', 0) or 0)} 件)")
            if any(f.get("kind") == GGUF_WEIGHTS_NOT_COMPARED for f in res.get("findings") or []):
                # GGUF の配布を HF 形式の原盤と比べた: メタデータと構造は比べたが、重みの中身は比べていない (区分は変えない)
                why += "。重みの中身 (量子化した値と原盤の整合) は未比較"
    elif verdict == "fail":
        out, why = FINDINGS, "verdict fail (宣言した規則か fail 側の既定に反する)"
    elif verdict in ("pass", "consistent_with_self_measurement"):
        out, why = NO_FINDINGS, f"verdict {verdict}"
    elif verdict in ("not_judged", "partial"):
        dc = res.get("declaration_check") or {}
        r = dc.get("not_judged_reason") or res.get("not_judged_reason")
        out, why = UNDETERMINED, f"verdict {verdict}" + (f": {r}" if r else "")
    else:
        out, why = UNDETERMINED, "verdict がレポートに無い (合否を持たない出力)"
    return {"outcome": out, "exit_code": EXIT[out], "verdict": verdict, "reason": why}


def _classify_en(rep: dict) -> dict:
    """``classify`` の英語版 (区分と終了コードは同じ。reason の文だけが違う)。"""
    check = rep.get("check")
    res = rep.get("results") or {}
    verdict = res.get("verdict")
    if check in FILES_CHECKS:
        c = res.get("counts") or {}
        nd, nw = int(c.get("danger", 0) or 0), int(c.get("warning", 0) or 0)
        nn, ni = int(c.get("notice", 0) or 0), int(c.get("info", 0) or 0)
        if nd or nw:
            out, why = FINDINGS, f"files findings: {nd} danger, {nw} warning"
            if res.get("mode") == "deriv_only":
                why += " (not compared with the base)"
        elif res.get("status") == "not_compared" and res.get("mode") != "deriv_only":
            out, why = UNDETERMINED, (f"files findings: 0 danger, 0 warning; the metadata was not compared with the "
                                      f"base (status not_compared), so this is undetermined ({nn} notice)")
        elif res.get("mode") == "deriv_only":
            out, why = UNDETERMINED, (f"files findings: 0 danger, 0 warning; not compared with the base (--no-base), "
                                      f"so this is undetermined ({nn} notice, {ni} info)")
        else:
            out, why = NO_FINDINGS, f"files findings: 0 danger, 0 warning ({nn} notice, {ni} info)"
            if any(f.get("kind") == GGUF_WEIGHTS_NOT_COMPARED for f in res.get("findings") or []):
                why += "; the weight contents (whether the quantized values are consistent with the base) were not compared"
    elif verdict == "fail":
        out, why = FINDINGS, "verdict fail (a declared rule or a fail-side default is violated)"
    elif verdict in ("pass", "consistent_with_self_measurement"):
        out, why = NO_FINDINGS, f"verdict {verdict}"
    elif verdict in ("not_judged", "partial"):
        dc = res.get("declaration_check") or {}
        r = dc.get("not_judged_reason") or res.get("not_judged_reason")
        out, why = UNDETERMINED, f"verdict {verdict}" + (f": {r}" if r else "")
    else:
        out, why = UNDETERMINED, "the report has no verdict (output without pass / fail)"
    return {"outcome": out, "exit_code": EXIT[out], "verdict": verdict, "reason": why}


# --------------------------------------------------------------------------- 満たさなかった規則と所見 (宣言照合の検査)

# 画面とまとめに規則・所見の内訳を出す検査: files 系と shape 以外 (shape は既存の failed_rules と理由の文のまま)
DETAIL_EXCLUDED = FILES_CHECKS + ("shape",)
DETAIL_MAX_ITEMS = 5                  # 画面に出す規則・所見の種類の数 (残りは件数)
_VALUE_MAX = 60


def _short(v) -> str:
    """規則の値の短い文字列: 辞書は数・真偽・文字列の項目だけを「キー=値」で (一覧などは省く)、小数は 4 桁。長いものは
    切る。"""
    def one(x):
        return f"{x:.4g}" if isinstance(x, float) else json.dumps(x, ensure_ascii=False, default=str)
    if isinstance(v, dict):
        t = ", ".join(f"{k}={one(x)}" for k, x in sorted(v.items())
                      if x is None or isinstance(x, (bool, int, float, str)))
        if not t and v:                         # 項目がどれも一覧など ({型: [下限, 上限]} の宣言など): 空にせず全体を
            t = json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
    else:
        t = v if isinstance(v, str) else one(v) if isinstance(v, float) else \
            json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)
    return t if len(t) <= _VALUE_MAX else t[:_VALUE_MAX - 3] + "..."


def rules_not_met(rep: dict) -> list:
    """宣言照合で満たさなかった規則 [{rule, source (declared / default), declared, observed}] (規則の並びのまま。
    値が数・真偽でなければ、先頭を切った文字列)。"""
    dc = (rep.get("results") or {}).get("declaration_check") or {}
    out = []
    for r in dc.get("rules") or []:
        if isinstance(r, dict) and r.get("ok") is False and isinstance(r.get("rule"), str):
            x = {"rule": r["rule"] + (f"@{r['scope']}" if r.get("scope") else ""), "source": r.get("source")}
            for k in ("declared", "observed"):
                if k in r:                  # 数・真偽・文字列はそのまま、ほか (失敗の一覧など) は短い文字列に
                    v = r[k]
                    x[k] = v if v is None or isinstance(v, (bool, int, float)) else _short(v)
            if r.get("not_evaluable") is True:  # 照合 0 件で満たさなかった規則 (declare.mark_not_evaluable)。あるときだけ
                x["not_evaluable"] = True
            out.append(x)
    return out


def _finding_counts(rep: dict, levels: tuple) -> dict:
    """results.findings の「重さ:種類」ごとの件数 (levels の重さだけ)。"""
    out: dict = {}
    for f in (rep.get("results") or {}).get("findings") or []:
        if isinstance(f, dict) and f.get("level") in levels and isinstance(f.get("kind"), str):
            k = f"{f['level']}:{f['kind']}"
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _finding_tensors(rep: dict, levels: tuple) -> dict:
    """「重さ:種類」ごとの、所見が数えたテンソルなどの数 (detail.count か detail.n_tensors の和。持つ所見だけ)。"""
    out: dict = {}
    for f in (rep.get("results") or {}).get("findings") or []:
        if not (isinstance(f, dict) and f.get("level") in levels and isinstance(f.get("kind"), str)):
            continue
        d = f.get("detail") if isinstance(f.get("detail"), dict) else {}
        n = next((d[k] for k in ("count", "n_tensors") if isinstance(d.get(k), int)
                  and not isinstance(d.get(k), bool)), None)
        if n is not None:
            k = f"{f['level']}:{f['kind']}"
            out[k] = out.get(k, 0) + n
    return dict(sorted(out.items()))


def _rule_text_one(x: dict, lang: str) -> str:
    src = x.get("source")
    # 照合 0 件の規則は実測の値 (失敗 0 件など) を出さず、評価できなかったことを書く (満たさなかった理由はそれだけ)
    ne = x.get("not_evaluable") is True
    if lang == "en":
        lab = "declared" if src == "declared" else "default" if src == "default" else "limit"
        parts = ([f"{lab} {_short(x['declared'])}"] if "declared" in x else []) + \
                (["not evaluable: nothing was checked"] if ne else
                 [f"observed {_short(x['observed'])}"] if "observed" in x else [])
    else:
        lab = "宣言" if src == "declared" else "既定" if src == "default" else "上限"
        parts = ([f"{lab} {_short(x['declared'])}"] if "declared" in x else []) + \
                (["評価できない: 照合 0 件"] if ne else
                 [f"実測 {_short(x['observed'])}"] if "observed" in x else [])
    return x["rule"] + (f" ({', '.join(parts) if lang == 'en' else '、'.join(parts)})" if parts else "")


def _head(items: list, n: int, lang: str) -> str:
    rest = len(items) - n
    sep = ", " if lang == "en" else "、"
    s = sep.join(items[:n])
    if rest > 0:
        s += (f" and {rest} more" if lang == "en" else f" ほか {rest} 個")
    return s


def detail_lines(rep: dict, lang: str = DEFAULT_LANG, max_items: int = DETAIL_MAX_ITEMS) -> list:
    """画面 (CLI の要約) に足す行: 満たさなかった規則 (宣言か既定か、値)、所見の種類と件数、判定なしの内訳。files 系と
    shape は空 (既存の画面のまま)。"""
    if check_lang(lang) and rep.get("check") in DETAIL_EXCLUDED:
        return []
    en = lang == "en"
    res = rep.get("results") or {}
    dc = res.get("declaration_check") or {}
    L = []
    rn = rules_not_met(rep)
    if rn:
        txt = _head([_rule_text_one(x, lang) for x in rn], max_items, lang)
        L.append(f"rules not met ({len(rn)}): {txt}" if en else f"満たさなかった規則 ({len(rn)} 個): {txt}")
        L.append("each rule in full (values, failures): results.declaration_check.rules" if en else
                 "規則ごとの全体 (値・失敗の一覧): results.declaration_check.rules")
    fk = _finding_counts(rep, ("danger", "warning", "notice", "info"))
    if fk:
        ft = _finding_tensors(rep, ("danger", "warning", "notice", "info"))
        txt = _head([f"{k} ×{v}" + ((f" ({_n_tensors_en(ft[k])})" if en else f" ({ft[k]} 本)") if k in ft else "")
                     for k, v in fk.items()], max_items, lang)
        n = sum(fk.values())
        L.append(f"findings ({n}): {txt}" if en else f"所見 ({n} 件): {txt}")
    nj = (dc.get("not_judged_tensors") or {}).get("count") if isinstance(dc.get("not_judged_tensors"), dict) \
        else None
    if nj:                                      # fail でも判定なしの本数を出す (fail の理由と別に残る)
        L.append(f"tensors not judged: {nj}" if en else f"判定なしのテンソル: {nj} 本")
    if res.get("verdict") in ("not_judged", "partial"):
        unc = sorted(((dc.get("coverage") or {}).get("uncovered") or {}))
        if unc:
            txt = _head(unc, max_items, lang)
            L.append(f"not covered by a declared content rule: {txt}" if en else
                     f"宣言した中身の規則の被覆の外: {txt}")
    return L


def _n_tensors_en(n) -> str:
    """英語の本数 (1 tensor / 2 tensors)。"""
    return f"{n} tensor" if n == 1 else f"{n} tensors"


def _first_path(obj):
    """inputs の側 (dict) から最初に見つかる path / root の基底名 (レポートの本体は既に基底名)。"""
    if isinstance(obj, dict):
        for k in ("path", "root"):
            v = obj.get(k)
            if isinstance(v, str) and v:
                return os.path.basename(v.rstrip("/")) or v
        for k in sorted(obj):
            if k in ("safetensors_metadata", "files"):
                continue
            r = _first_path(obj[k])
            if r:
                return r
    return None


def targets(rep: dict) -> dict:
    """レポートの inputs から、比べた 2 つの側の名前 (基底名) を取る。名前が無ければ None。フル精度側を複数渡した
    quantstatic の full_alt (並び) は名前の並び。"""
    inp = rep.get("inputs") or {}
    out = {}
    for side in sorted(inp):
        if side == "full_alt" and isinstance(inp[side], list):
            ns = [_first_path(x) for x in inp[side]]
            if any(ns):
                out[side] = ns
            continue
        n = _first_path(inp[side])
        if n:
            out[side] = n
    return out


def entry(rep: dict, name: str | None = None, sha256: str | None = None, lang: str = DEFAULT_LANG) -> dict:
    """まとめに載せる 1 件の要約 (数値の統計は写さない。区分と判定に関わる情報だけ)。"""
    res = rep.get("results") or {}
    dc = res.get("declaration_check") or {}
    cl = classify(rep, lang)
    e = {
        "file": name, "sha256": sha256, "check": rep.get("check"), "schema": rep.get("schema"),
        "kbi_version": rep.get("kbi_version"),
        "verdict": cl["verdict"], "outcome": cl["outcome"], "exit_code": cl["exit_code"],
        "reason": cl["reason"],
        "targets": targets(rep),
        "declaration": {"declared": bool(dc.get("declared")) if dc else False,
                        "sha256": (rep.get("params") or {}).get("declaration_sha256")
                        or dc.get("declaration_sha256"),
                        "provenance_class": dc.get("provenance_class") if dc else None},
        "not_judged_reason": dc.get("not_judged_reason") if dc else None,
        "partial": dc.get("partial") if dc else None,
        "verdict_notes": list(res.get("verdict_notes") or dc.get("verdict_notes") or []),
    }
    if rep.get("check") in FILES_CHECKS:
        e["counts"] = dict(res.get("counts") or {})
        e["status"] = res.get("status")
        kinds = {}
        for f in res.get("findings") or []:
            if f.get("level") in ("danger", "warning"):
                k = f"{f['level']}:{f.get('kind')}"
                kinds[k] = kinds.get(k, 0) + 1
        e["finding_kinds"] = dict(sorted(kinds.items()))
        minor = {}
        for f in res.get("findings") or []:
            if f.get("level") in ("notice", "info"):
                k = f"{f['level']}:{f.get('kind')}"
                minor[k] = minor.get(k, 0) + 1
        if minor:
            e["minor_finding_kinds"] = dict(sorted(minor.items()))    # notice・info の種類 (所見の読み方に使う)
        # 理由で解説の文が変わる所見 (finding_guide の「重さ:reason」の場合) がある種類だけ、その種類の所見の場合の一覧
        # (所見の読み方に使う。当てはまるときだけ載せる。ほかの入力のバイトは変えない。2026-12-03)
        cases: dict = {}
        for f in res.get("findings") or []:
            if isinstance(f, dict) and isinstance(f.get("kind"), str):
                cases.setdefault(f["kind"], set()).add(fgd.finding_case(f))
        fc = {k: sorted(v, key=str) for k, v in sorted(cases.items()) if any(":" in str(c) for c in v)}
        if fc:
            e["finding_cases"] = fc
        if res.get("mode") == "deriv_only":
            e["mode"] = "deriv_only"          # 原盤なしの点検 (このときだけ載せる。ほかの入力のバイトは変えない)
        cg = (res.get("coverage_gaps") or {}).get("reasons")
        if isinstance(cg, dict):
            # 読まなかった・読み切れなかったもの (files のレポートの results.coverage_gaps を理由ごとの件数と代表に縮める)
            e["coverage_gaps"] = {r: _coverage_entry(r, v) for r, v in sorted(cg.items()) if isinstance(v, dict)}
    if rep.get("check") == "shape":
        # 宣言照合で満たさなかった規則と場合 (所見の読み方に使う。1 つ以上のときだけ載せる)
        failed = {r["rule"]: fgd.shape_cases(r) for r in dc.get("rules") or []
                  if isinstance(r, dict) and r.get("ok") is False and isinstance(r.get("rule"), str)}
        if failed:
            e["failed_rules"] = dict(sorted(failed.items()))
    if rep.get("check") not in DETAIL_EXCLUDED:
        # 宣言照合の検査 (files 系と shape 以外): 満たさなかった規則と所見の種類・件数 (あるときだけ
        # 載せる。files 系と shape のまとめのバイトは変えない。2026-12-04)
        rn = rules_not_met(rep)
        if rn:
            e["rules_not_met"] = rn
        fk = _finding_counts(rep, ("danger", "warning"))
        if fk:
            e["finding_kinds"] = fk
            ft = _finding_tensors(rep, ("danger", "warning"))
            if ft:
                e["finding_tensors"] = ft
        mk = _finding_counts(rep, ("notice", "info"))
        if mk:
            e["minor_finding_kinds"] = mk
    if rep.get("check") == "files":
        # 外部スキャナの実施状況 (files のレポートの params.external_scanners と results.external_scanners を写す
        # だけ。files のレポートは変えない。2026-11-26)
        enabled = (rep.get("params") or {}).get("external_scanners")
        ext = res.get("external_scanners") or {}
        e["external_scanners"] = {"enabled": enabled if isinstance(enabled, bool) else None,
                                  **{t: (ext.get(t) or {}).get("status") for t in EXTERNAL_SCANNERS}}
    if rep.get("check") in EXPERIMENTAL_CHECKS:
        e["experimental"] = _note(EXPERIMENTAL_CHECKS, EXPERIMENTAL_CHECKS_EN, rep["check"], lang)
    if rep.get("check") in MEASUREMENT_ONLY:
        e["measurement_only"] = _note(MEASUREMENT_ONLY, MEASUREMENT_ONLY_EN, rep["check"], lang)
    w = weights_entry(rep)
    if w is not None:
        e["weights"] = w                      # この検査が重みを比べたか (まとめの「重みの比較」に使う)
    return e


def _int(v) -> int:
    return int(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def weights_entry(rep: dict) -> dict | None:
    """1 つのレポートが重みを比べたかの要約 (レポートの項目を写すだけ)。重みに関わらない検査なら None。

    - files / files.gguf: 比べていない (``compared`` False)。``--hash-weights`` で重みのファイル全体の sha256 を両側で
      取ったレポート (``results.claim_limits.weight_files_sha256``) なら、その本数を ``file_sha256`` に写す。
    - shape: 全テンソルのバイトの sha256 の数え上げ (``results.diff.counts``) と、値を解析した変更テンソルの本数。
    - quantstatic: 対応したテンソルの本数と、未対応・対応しなかった本数 (``results.counts``)。"""
    check = rep.get("check")
    res = rep.get("results") or {}
    if check in FILES_CHECKS:
        out = {"compared": False}
        wf = (res.get("claim_limits") or {}).get("weight_files_sha256")
        if isinstance(wf, dict) and wf.get("compared") is True and res.get("mode") != "deriv_only":
            out["file_sha256"] = {k: _int(wf.get(k)) for k in ("n_identical", "n_differ", "n_only_in_base",
                                                                 "n_only_in_deriv")}
        return out
    if check == "shape":
        c = (res.get("diff") or {}).get("counts") or {}
        rows = [r for r in res.get("rows") or [] if isinstance(r, dict)]
        bad = {r.get("parent") for r in rows if str(r.get("status") or "").startswith("skipped")}
        seen = {r.get("parent") for r in rows}
        n_changed = _int(c.get("changed"))
        out = {"compared": True, "n_common": _int(c.get("common")), "n_changed": n_changed,
               "n_unchanged": _int(c.get("unchanged")), "n_only_in_base": _int(c.get("only_in_base")),
               "n_only_in_deriv": _int(c.get("only_in_deriv")),
               "n_changed_analyzed": len(seen - bad),
               "n_changed_not_analyzed": max(0, n_changed - len(seen - bad)),
               "all_tensors_byte_identical": (n_changed == 0 and _int(c.get("only_in_base")) == 0
                                              and _int(c.get("only_in_deriv")) == 0 and bool(c))}
        return out
    if check == "quantstatic":
        c = res.get("counts") or {}
        return {"compared": True, "n_matched": _int(c.get("matched")), "n_selected": _int(c.get("selected")),
                "n_unsupported": _int(c.get("unsupported")), "n_unmatched_full": _int(c.get("unmatched_full")),
                "n_unmatched_quant": _int(c.get("unmatched_quant"))}
    return None


def _weights_comparison(entries: list, lang: str) -> dict:
    """まとめの ``results.weights_comparison``: この資料で重みを比べたか (独立の項目)。status は compared (shape か
    quant static のレポートがある)・file_sha256_only (files --hash-weights だけ)・not_compared。"""
    en = lang == "en"
    by = [{"file": e["file"], "check": e["check"], **e["weights"]} for e in entries
          if e["check"] in WEIGHT_CHECKS and e.get("weights")]
    hashed = [{"file": e["file"], "check": e["check"], **e["weights"]} for e in entries
              if e["check"] in FILES_CHECKS and (e.get("weights") or {}).get("file_sha256")]
    names = sorted({e["check"] for e in entries})
    if by:
        status = WEIGHTS_COMPARED
        text = ("the weights were compared by: " if en else "重みを比べた検査: ") + "; ".join(
            _weights_text(x, lang) for x in by)
    elif hashed:
        status = WEIGHTS_FILE_HASH
        text = ("only the sha256 of whole weight files was compared (files --hash-weights): " if en else
                "重みは、ファイル全体の sha256 だけを比べた (files --hash-weights): ") + "; ".join(
            _weights_text(x, lang) for x in hashed) + (
            ". Tensor values were not read; a file whose sha256 is the same is byte-identical, and for a file that "
            "differs nothing is known about which tensors differ" if en else
            "。テンソルの値は読んでいない。sha256 が同じファイルはバイトまで同じで、違うファイルは、どのテンソルが"
            "どう違うかは分からない")
    else:
        status = WEIGHTS_NOT_COMPARED
        only = ", ".join(names) if names else ("no report" if en else "レポートなし")
        text = (f"the weights were not compared ({only} only). This record cannot show whether the weights are the "
                "same as the base, or that the only differences are in templates and code. Weights are compared by "
                "shape (safetensors base and derivative) or quant static (full-precision and quantized version)"
                if en else
                f"重みは比べていない ({only} だけ)。この資料からは、重みが原盤と同じかどうかも、違いがテンプレートと"
                "コードだけかどうかも言えない。重みを比べるのは shape (safetensors の原盤と派生) か quant static "
                "(フル精度版と量子化版)")
    return {"status": status, "compared": status == WEIGHTS_COMPARED, "by": by,
            **({"file_sha256": hashed} if hashed else {}), "statement": text}


def _weights_text(x: dict, lang: str) -> str:
    """重みを比べた 1 つのレポートの数字の 1 文 (レポートの項目を写すだけ)。"""
    en = lang == "en"
    f = x.get("file")
    if x["check"] == "shape":
        if en:
            return (f"shape ({f}): {x['n_changed']:,} changed of {x['n_common']:,} common tensors (unchanged "
                    f"{x['n_unchanged']:,}; only in base {x['n_only_in_base']:,}; only in derivative "
                    f"{x['n_only_in_deriv']:,}), by the sha256 of the bytes; values analyzed for "
                    f"{x['n_changed_analyzed']:,} of the changed tensors, not analyzed for "
                    f"{x['n_changed_not_analyzed']:,}")
        return (f"shape ({f}): 変更 {x['n_changed']:,} / 共通 {x['n_common']:,} 本 (変更なし {x['n_unchanged']:,}、"
                f"原盤だけ {x['n_only_in_base']:,}、派生だけ {x['n_only_in_deriv']:,})。バイトの sha256 の比べ。"
                f"変更テンソルのうち値を解析したのは {x['n_changed_analyzed']:,} 本、解析していないのは "
                f"{x['n_changed_not_analyzed']:,} 本")
    if x["check"] == "quantstatic":
        if en:
            return (f"quant static ({f}): {x['n_selected']:,} matched tensor(s) examined (matched "
                    f"{x['n_matched']:,}), of which {x['n_unsupported']:,} unsupported (not compared); not matched: "
                    f"{x['n_unmatched_full']:,} on the full-precision side, {x['n_unmatched_quant']:,} on the "
                    "quantized side")
        return (f"quant static ({f}): 対応したテンソル {x['n_selected']:,} 本を調べた (対応 {x['n_matched']:,} 本)。"
                f"うち未対応 (比べていない) {x['n_unsupported']:,} 本。対応しなかったテンソルはフル精度側 "
                f"{x['n_unmatched_full']:,} 本、量子化側 {x['n_unmatched_quant']:,} 本")
    h = x.get("file_sha256") or {}
    if en:
        return (f"{x['check']} ({f}): weight files identical {h.get('n_identical', 0)}, differ {h.get('n_differ', 0)}, "
                f"only in base {h.get('n_only_in_base', 0)}, only in derivative {h.get('n_only_in_deriv', 0)}")
    return (f"{x['check']} ({f}): 重みのファイル 一致 {h.get('n_identical', 0)}、相違 {h.get('n_differ', 0)}、原盤だけ "
            f"{h.get('n_only_in_base', 0)}、派生だけ {h.get('n_only_in_deriv', 0)}")


def _weights_md(w: dict, lang: str) -> str:
    """Markdown の冒頭の「重みの比較」の 1 行。"""
    en = lang == "en"
    st = w.get("status")
    if st == WEIGHTS_COMPARED:
        head = "Weight comparison: **done**" if en else "重みの比較: **した**"
    elif st == WEIGHTS_FILE_HASH:
        head = "Weight comparison: **whole-file sha256 only**" if en else "重みの比較: **ファイル全体の sha256 だけ**"
    else:
        head = "Weight comparison: **not done**" if en else "重みの比較: **していない**"
    return f"- {head} (`{st}`). {_md_cell(fgd._sentence(w.get('statement') or ''))}" if en else \
        f"- {head} (`{st}`)。{_md_cell(w.get('statement') or '')}"


# --------------------------------------------------------------------------- 読み込み

def load_report_bytes(data: bytes, name: str, lang: str = DEFAULT_LANG) -> dict:
    """kbi.report/0.3 のレポートとして読む (JSON のみ。ほかの形式は読まない)。違えば MergeInputError
    (文は ``lang`` の言語)。"""
    en = check_lang(lang) == "en"
    try:
        rep = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as e:
        raise MergeInputError(f"{name}: not readable as JSON ({type(e).__name__})" if en else
                              f"{name}: JSON として読めない ({type(e).__name__})") from None
    if not isinstance(rep, dict):
        raise MergeInputError(f"{name}: not a JSON object" if en else f"{name}: JSON のオブジェクトではない")
    if str(rep.get("schema") or "").startswith(MERGE_SCHEMA_PREFIX):
        raise MergeInputError(f"{name}: the output of kbi report (a merged report) cannot be an input to a merge" if en
                              else f"{name}: kbi report の出力 (まとめ) はまとめの入力にできない")
    if "schema" not in rep and ("host" in rep or "written_at" in rep):
        raise MergeInputError(f"{name}: *.runinfo.json (the run environment record) is not a report" if en else
                              f"{name}: *.runinfo.json (実行環境の記録) はレポートではない")
    if rep.get("schema") in json_schema.PREVIOUS_SCHEMA_IDS:
        raise MergeInputError(
            f"{name}: a report in the old format {rep.get('schema')}; re-apply it to {json_schema.SCHEMA_ID} with the "
            f"check's rejudge / apply_declaration before passing it" if en else
            f"{name}: 旧版 {rep.get('schema')} のレポート。各検査の rejudge / "
            f"apply_declaration で {json_schema.SCHEMA_ID} に当て直してから渡す")
    try:
        json_schema.validate_report(rep)
    except json_schema.ReportSchemaError as e:
        raise MergeInputError(f"{name}: not a {json_schema.SCHEMA_ID} report ({e})" if en else
                              f"{name}: {json_schema.SCHEMA_ID} のレポートではない ({e})") from None
    if rep.get("check") not in json_schema.KNOWN_CHECKS:
        raise MergeInputError(f"{name}: unknown check {rep.get('check')!r}" if en else
                              f"{name}: 未知の check {rep.get('check')!r}")
    return rep


def load_reports(paths: list, lang: str = DEFAULT_LANG) -> list:
    """[(基底名, sha256, レポート)]。同じ内容のファイルが 2 回渡されたら MergeInputError (文は ``lang`` の言語)。"""
    en = check_lang(lang) == "en"
    out, seen = [], {}
    for p in paths:
        if not os.path.isfile(p):
            raise MergeInputError(f"{p}: file not found" if en else f"{p}: ファイルが無い")
        with open(p, "rb") as fh:
            data = fh.read()
        sha = hashlib.sha256(data).hexdigest()
        name = os.path.basename(p)
        if sha in seen:
            raise MergeInputError(f"{name}: a report with the same contents as {seen[sha]} was passed twice" if en else
                                  f"{name}: {seen[sha]} と同じ内容のレポートが 2 回渡された")
        seen[sha] = name
        out.append((name, sha, load_report_bytes(data, name, lang)))
    return out


# --------------------------------------------------------------------------- まとめ

def _rule_text(lang: str = DEFAULT_LANG) -> str:
    """まとめの「総合の決め方」の文 (参考扱いの検査が登録されていれば、その扱いの 1 文を含む)。"""
    if lang == "en":
        ref = (f"Experimental checks ({', '.join(REFERENCE_CHECKS)}) are only listed under reference and are not "
               "counted in the overall result. " if REFERENCE_CHECKS else "")
        return ("The overall category is the most severe category among the reports (findings to investigate > "
                "undetermined > no findings to investigate). Category of each report: verdict fail → findings, "
                "pass / consistent_with_self_measurement → no findings, not_judged / partial → undetermined. "
                "files / files.gguf have no verdict, so they count as findings if there is at least one danger or "
                "warning, and as no findings otherwise. If a check listed in require is missing, the result is "
                "undetermined. " + ref + "If no report counts toward the overall result, the result is undetermined")
    ref = (f"実験的な検査 ({', '.join(REFERENCE_CHECKS)}) は参考欄に載せるだけで総合に数えない。"
           if REFERENCE_CHECKS else "")
    return ("総合の区分は各レポートの区分のうち最も重いもの (要調査の所見あり > 判定できない > 要調査の所見なし)。"
            "各レポートの区分: verdict fail → 所見あり、pass / consistent_with_self_measurement → 所見なし、"
            "not_judged / partial → 判定できない。files / files.gguf は verdict を持たないので、danger か "
            "warning が 1 件以上なら所見あり、無ければ所見なし。require に挙げた検査が無ければ判定できない。"
            + ref + "総合に数える検査が 1 つも無ければ判定できない")


RULE_TEXT = _rule_text()                # register_reference で作り直す


# --------------------------------------------------------------------------- 検査の登録

def register_group(name: str, checks: tuple, note: str | None = None, note_en: str | None = None) -> None:
    """「実施したか」を数える検査の単位 ``name`` (``--require`` に書く名前) を足す。checks: その単位に数える
    レポートの check 名。note: 未実施の一覧に添える注記 (note_en はその英語。--lang en で使う)。"""
    if name in CHECK_GROUPS:
        raise ValueError(f"check group {name!r} is already registered")
    CHECK_GROUPS[name] = tuple(checks)
    if note is not None:
        GROUP_NOTES[name] = note
    if note_en is not None:
        GROUP_NOTES_EN[name] = note_en


def register_reference(check: str, note: str, note_en: str | None = None) -> None:
    """参考扱いの検査 (総合に数えず、参考欄にだけ載せる。``--require`` には書けない) を足す。"""
    global RULE_TEXT
    if check in REFERENCE_CHECKS:
        raise ValueError(f"reference check {check!r} is already registered")
    REFERENCE_CHECKS[check] = note
    if note_en is not None:
        REFERENCE_CHECKS_EN[check] = note_en
    RULE_TEXT = _rule_text()


def register_experimental(check: str, note: str, note_en: str | None = None) -> None:
    """実験的な検査の注記 (まとめの ``results.checks[].experimental``) を足す。"""
    EXPERIMENTAL_CHECKS[check] = note
    if note_en is not None:
        EXPERIMENTAL_CHECKS_EN[check] = note_en


def register_measurement_only(check: str, note: str, note_en: str | None = None) -> None:
    """合否を持たない (測定だけの) 出力の注記 (まとめの ``results.checks[].measurement_only``) を足す。"""
    MEASUREMENT_ONLY[check] = note
    if note_en is not None:
        MEASUREMENT_ONLY_EN[check] = note_en


def merge_reports(loaded: list, require: list | None = None, lang: str = DEFAULT_LANG) -> dict:
    """loaded: ``load_reports`` の戻り値。require: 必須の検査の単位名 (``CHECK_GROUPS`` のキー)。
    lang: 人が読む文 (理由・注記・総合の決め方・解説) の言語 (ja / en)。en のときだけ最上位に ``"lang": "en"`` を
    足す (既定の ja ではキーを足さず、バイトは今までと同じ)。区分・終了コード・形式名は言語によらない。

    戻り値は ``kbi.report_merge/0.4`` の dict。入力の並び順に依存しない (check、sha256 の順に並べ直す)。
    ``REFERENCE_CHECKS`` (参考扱いの検査) のレポートは ``results.reference`` にだけ載せ、総合に数えない。"""
    en = check_lang(lang) == "en"
    require = sorted(set(require or ()))
    ref_req = [r for r in require if r in REFERENCE_CHECKS]
    if ref_req:
        raise MergeInputError(f"{', '.join(ref_req)} cannot be given to require (experimental checks are not counted "
                              f"in the overall result; they are only listed under reference)" if en else
                              f"require に {', '.join(ref_req)} は指定できない (実験的な検査で総合に数えない。"
                              f"参考欄に載るだけ)")
    bad = [r for r in require if r not in CHECK_GROUPS]
    if bad:
        raise MergeInputError(f"unknown check name in require: {bad} (valid names: {sorted(CHECK_GROUPS)})" if en else
                              f"require に未知の検査名: {bad} (使える名前: {sorted(CHECK_GROUPS)})")
    allents = [entry(rep, name, sha, lang) for name, sha, rep in loaded]
    order = {c: i for i, c in enumerate(json_schema.KNOWN_CHECKS)}
    allents.sort(key=lambda e: (order.get(e["check"], 99), e["sha256"] or "", e["file"] or ""))
    entries = [e for e in allents if e["check"] not in REFERENCE_CHECKS]
    reference = []
    for e in allents:
        if e["check"] in REFERENCE_CHECKS:
            reference.append({"file": e["file"], "sha256": e["sha256"], "check": e["check"],
                              "verdict": e["verdict"], "verdict_notes": e["verdict_notes"],
                              "not_judged_reason": e["not_judged_reason"],
                              "note": _note(REFERENCE_CHECKS, REFERENCE_CHECKS_EN, e["check"], lang)})
    run_groups = {g: [e["file"] for e in entries if e["check"] in cs] for g, cs in CHECK_GROUPS.items()}
    not_run = [{"check": g, "note": _note(GROUP_NOTES, GROUP_NOTES_EN, g, lang)} for g, fs in run_groups.items()
               if not fs]
    missing_required = [g for g in require if not run_groups[g]]

    if entries:
        worst = max(entries, key=lambda e: SEVERITY[e["outcome"]])["outcome"]
    else:
        worst = UNDETERMINED
    reasons = []
    if not entries:
        reasons.append("no report counts toward the overall result" + (" (reference checks only)" if reference else "")
                       if en else
                       "総合に数える検査のレポートが 1 つも無い" + (" (参考の検査だけ)" if reference else ""))
    if missing_required:
        reasons.append(("required checks are missing: " if en else "必須に指定した検査が無い: ")
                       + ", ".join(missing_required))
        if SEVERITY[worst] < SEVERITY[UNDETERMINED]:
            worst = UNDETERMINED
    by_outcome = {k: [e["file"] for e in entries if e["outcome"] == k]
                  for k in (FINDINGS, UNDETERMINED, NO_FINDINGS)}
    verdicts = [e["verdict"] for e in entries if e["verdict"] in VERDICT_SEVERITY
                and e["check"] not in FILES_CHECKS]
    most_severe_verdict = max(verdicts, key=lambda v: VERDICT_SEVERITY[v]) if verdicts else None

    tnames = {}
    for e in entries:
        for side, n in e["targets"].items():
            # full_alt (名前の並び) は並び全体を 1 つの名前として比べる
            tnames.setdefault(side, set()).add(" + ".join(x or "?" for x in n) if isinstance(n, list) else n)
    notes = _merge_notes_en(worst, not_run, entries, tnames) if en else _merge_notes_ja(worst, not_run, entries, tnames)
    results = {
        "overall": {"outcome": worst, "exit_code": EXIT[worst], "reasons": reasons,
                    "most_severe_verdict": most_severe_verdict},
        # この資料で重みを比べたか (独立の項目。files だけの資料から「重みは同じ」と読まれないように)
        "weights_comparison": _weights_comparison(entries, lang),
        "rule": _rule_text("en") if en else RULE_TEXT,
        "by_outcome": by_outcome,
        "checks": entries,
        "reference": reference,
        "run": {g: fs for g, fs in run_groups.items() if fs},
        "not_run": not_run,
        "not_implemented": [{"check": k, "note": v} for k, v in NOT_IMPLEMENTED.items()],
        "required": require,
        "missing_required": missing_required,
        "target_names": {k: sorted(v) for k, v in sorted(tnames.items())},
        "notes": notes,
        # 読まなかった・読み切れなかったもの (files 系のレポートの coverage_gaps。理由ごとの件数と代表)
        "coverage_gaps": [{"file": e["file"], "check": e["check"], "reason": r, "n": v["n"], "examples": v["examples"],
                           **({"n_not_applicable": v["n_not_applicable"]} if v.get("n_not_applicable") else {})}
                          for e in entries for r, v in (e.get("coverage_gaps") or {}).items()],
        # 上の一覧に実際に出た理由だけの「意味・影響・対処」(日本語。by_source は出た出どころの種類だけ)
        "coverage_guide": _coverage_guide(entries, lang),
        # 所見 (files の kind・shape の満たさなかった規則) に実際に出た理由コードだけの解説 (日本語)
        "finding_guide": _finding_guide(entries, lang),
        # この資料を要約するときの決まり (人と LLM に向けた固定の文)
        "summary_rules": list(SUMMARY_RULES_EN if en else SUMMARY_RULES_JA),
    }
    out = {"schema": MERGE_SCHEMA_ID, "kbi_version": __version__, "check": "report",
           "inputs": [{"file": e["file"], "sha256": e["sha256"], "check": e["check"],
                       "counted": e["check"] not in REFERENCE_CHECKS} for e in allents],
           "results": results,
           "determinism": {"float_sig_digits": determinism.FLOAT_SIG_DIGITS,
                           "excluded": ["timestamps", "hostname", "absolute_paths", "input_order"]}}
    if en:
        out["lang"] = "en"          # 人が読む文の言語 (既定の ja では書かない)
    return out


def _merge_notes_ja(worst, not_run, entries, tnames) -> list:
    """まとめの全体の注記 (日本語)。"""
    notes = []
    if worst == NO_FINDINGS and not_run:
        notes.append("要調査の所見が無いのは実施した検査の範囲だけ。実施していない検査: "
                      + ", ".join(x["check"] for x in not_run))
    if any(e["verdict"] == "consistent_with_self_measurement" for e in entries):
        notes.append("consistent_with_self_measurement は、検査対象自身の実測から作った (または出所の記載が無い) "
                     "宣言との整合を示すだけで、独立な出所との一致ではない")
    if any(e["verdict"] == "pass" for e in entries):
        notes.append("pass は測った値が宣言の範囲内であることだけを示す。宣言の値が十分に厳しいことや、宣言の"
                     "出所が正しいことは保証しない")
    no_ext = [e["file"] for e in entries if (e.get("external_scanners") or {}).get("enabled") is False]
    if no_ext:
        notes.append("外部スキャナ (picklescan / ModelScan) を使わずに実行した files のレポートがある (--no-external): "
                     + ", ".join(no_ext) + "。pickle と同梱コードの走査は kbi 自身の走査だけで、この files の"
                     "「所見なし」は外部スキャナの確認を含まない")
    nob = [e["file"] for e in entries if e.get("mode") == "deriv_only"]
    if nob:
        notes.append("原盤と比べずに点検した files のレポートがある (--no-base): " + ", ".join(nob)
                     + "。原盤との差分は見ておらず、所見が無くても「判定できない」に数える")
    if any(len(v) > 1 for v in tnames.values()):
        notes.append("入力のレポートで、比べた側の名前 (inputs の基底名) が一致しない: "
                     + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in sorted(tnames.items())
                                 if len(v) > 1)
                     + "。別の対象のレポートが混ざっていないか確かめる (量子化の検査は側の名前が違うのが普通)")
    return notes


def _merge_notes_en(worst, not_run, entries, tnames) -> list:
    """まとめの全体の注記 (英語。``_merge_notes_ja`` と同じ条件・同じ順)。"""
    notes = []
    if worst == NO_FINDINGS and not_run:
        notes.append("there are no findings to investigate only within the checks that were run; checks not run: "
                     + ", ".join(x["check"] for x in not_run))
    if any(e["verdict"] == "consistent_with_self_measurement" for e in entries):
        notes.append("consistent_with_self_measurement only shows consistency with a declaration made from measurements "
                     "of the inspected model itself (or with no stated provenance), not agreement with an independent "
                     "source")
    if any(e["verdict"] == "pass" for e in entries):
        notes.append("pass only shows that the measured values are within the declaration; it does not guarantee that "
                     "the declared values are strict enough or that the declaration's provenance is correct")
    no_ext = [e["file"] for e in entries if (e.get("external_scanners") or {}).get("enabled") is False]
    if no_ext:
        notes.append("some files reports were run without external scanners (picklescan / ModelScan) (--no-external): "
                     + ", ".join(no_ext) + "; the pickle and bundled code scans were kbi's own scans only, and "
                     "\"no findings\" from these files reports does not include a check by external scanners")
    nob = [e["file"] for e in entries if e.get("mode") == "deriv_only"]
    if nob:
        notes.append("some files reports were inspected without comparing with a base (--no-base): " + ", ".join(nob)
                     + "; differences from the base were not examined, and they count as undetermined even with no "
                     "findings")
    if any(len(v) > 1 for v in tnames.values()):
        notes.append("the names of the compared sides (base names in inputs) differ between the input reports: "
                     + "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in sorted(tnames.items())
                                 if len(v) > 1)
                     + "; check that reports for a different target are not mixed in (for quantization checks the "
                     "side names usually differ)")
    return notes


# --------------------------------------------------------------------------- Markdown

def _coverage_entry(reason: str, v: dict) -> dict:
    """files のレポートの coverage_gaps.reasons[理由] を、まとめの件数・代表・出どころの種類に縮める。出どころの種類は
    レポートの guide.by_source があればその鍵 (省いた項目も含む)、無ければ載っている項目の source から求める。"""
    items = [it for it in (v.get("items") or []) if isinstance(it, dict)]
    bs = (v.get("guide") or {}).get("by_source") if isinstance(v.get("guide"), dict) else None
    srcs = sorted(bs) if isinstance(bs, dict) else sorted(
        {c for c in (cgd.source_class(reason, str(it.get("source"))) for it in items) if c})
    out = {"n": int(v.get("n", 0)), "examples": [it.get("path") for it in items[:COVERAGE_EXAMPLES]],
           "sources": srcs}
    na = sum(1 for it in items if it.get("applies") is False)
    if na:
        out["n_not_applicable"] = na
    return out


def _coverage_guide(entries: list, lang: str = DEFAULT_LANG) -> dict:
    """まとめに出た理由ごとの解説 (既定は日本語。lang="en" で英語)。{理由: {label, meaning, impact, action[, by_source]}}。"""
    acc: dict = {}
    for e in entries:
        for r, v in (e.get("coverage_gaps") or {}).items():
            acc.setdefault(r, set()).update(v.get("sources") or [])
    out = {}
    for r in sorted(acc):
        g = cgd.guide(r, acc[r], lang)
        if g is not None:
            out[r] = {"label": (cgd.LABEL_EN if lang == "en" else cgd.LABEL_JA)[r], **g}
    return out


def _finding_guide(entries: list, lang: str = DEFAULT_LANG) -> dict:
    """まとめに出た理由コードごとの解説 (既定は日本語。lang="en" で英語)。{code: {label, meaning, benign, impact, action, levels[, by_case]}}。
    files は finding_kinds (danger・warning) と minor_finding_kinds (notice・info) の「重さ:種類」から、shape は
    failed_rules から引く (レポートの finding_guide は使わない。古いレポートでも出る)。"""
    levels: dict = {}
    cases: dict = {}
    for e in entries:
        fc = e.get("finding_cases") or {}
        for k in list(e.get("finding_kinds") or {}) + list(e.get("minor_finding_kinds") or {}):
            lv, _, kind = str(k).partition(":")
            levels.setdefault(kind, set()).add(lv)
            if kind not in fc:
                cases.setdefault(kind, set()).add(lv)
        for kind, cs in fc.items():            # 理由で文が変わる種類は、所見ごとの場合 (重さ:reason) で引く
            cases.setdefault(kind, set()).update(cs)
        for rule, cs in (e.get("failed_rules") or {}).items():
            levels.setdefault(rule, set()).add(fgd.SHAPE_LEVEL)
            cases.setdefault(rule, set()).update(cs or [])
    out = {}
    for code in sorted(levels):
        g = fgd.guide(code, cases[code], lang)
        if g is not None:
            out[code] = {**g, "levels": sorted(levels[code], key=lambda x: fgd.LEVEL_ORDER.get(x, 9))}
    return out


FINDING_GUIDE_MD_LEVELS = ("danger", "warning", fgd.SHAPE_LEVEL, "notice")    # Markdown に出す重さ (info は省く)
# files・shape 以外の検査 (宣言照合の検査) に満たさなかった規則があるときの「所見の読み方」の文
RULES_GUIDE_EMPTY_JA = ("files・shape の理由コードの所見は無い。満たさなかった宣言の規則の意味は、README の各検査の節を"
                        "参照")
RULES_GUIDE_EMPTY_EN = ("No reason codes of files or shape to explain. For the meaning of the declaration rules not met, "
                        "see the section of each check in the README")
RULES_GUIDE_JA = "満たさなかった宣言の規則 (files・shape 以外の検査) の意味は、README の各検査の節を参照。"
RULES_GUIDE_EN = ("For the meaning of the declaration rules not met by checks other than files and shape, see the "
                  "section of each check in the README.")


def _finding_guide_md(fg: dict, rules: bool = False) -> list:
    """「所見の読み方」の節の行。重さの高い順 (danger → warning → shape の規則 → notice)、同じ重さは理由コードの順。
    rules: files・shape 以外の検査に満たさなかった宣言の規則がある (その規則の意味は README の各検査の節にある)。"""
    L = ["## 所見の読み方 (この資料に出た所見だけ)", ""]
    shown = {c: g for c, g in fg.items() if fgd.max_level(g.get("levels") or []) in FINDING_GUIDE_MD_LEVELS}
    n_info = len(fg) - len(shown)
    if not fg:
        return L + [RULES_GUIDE_EMPTY_JA if rules else "解説する所見なし", ""]
    L.append("所見は悪性の断定ではなく、人が確かめる出発点。重さの高い順 (danger → warning → shape の規則 → notice)。"
             "全理由コードの表は README から辿れる `docs/findings.ja.md`。")
    if rules:
        L.append(RULES_GUIDE_JA)
    if n_info:
        L.append(f"info だけの理由コード {n_info} 種は量が多くなるので省く (解説は JSON の `results.finding_guide` と "
                 f"`docs/findings.ja.md`)。")
    L.append("")
    for code, g in sorted(shown.items(), key=lambda kv: (fgd.LEVEL_ORDER[fgd.max_level(kv[1]["levels"])], kv[0])):
        L.append(f"- **{_md_cell(g['label'])}** (`{code}`、{' / '.join(g['levels'])})")
        for f in ("meaning", "benign", "impact", "action"):
            L.append(f"  - {fgd.FIELDS_JA[f]}: {_md_cell(g[f])}")
        for c, txt in (g.get("by_case") or {}).items():
            L.append(f"    - {fgd.case_label(c, 'ja')} のとき: {_md_cell(txt)}")
    L.append("")
    return L


def _md_cell(s) -> str:
    """Assay が組み立てた文を表のセル・箇条書きの 1 行に入れる (``safetext.md_text``)。"""
    return md_text(s)


_SCANNER_STATUS_JA = {"ran": "実行した", "partial": "一部のファイルにだけ実行した",
                      "disabled": "使わなかった (--no-external)",
                      "not_installed": "入っていない", "error": "失敗した",
                      "no_targets": "走査の対象 (pickle・コード) なし"}


_SCANNER_STATUS_EN = {"ran": "ran", "partial": "ran on some files only",
                      "disabled": "not used (--no-external)",
                      "not_installed": "not installed", "error": "failed",
                      "no_targets": "no targets to scan (pickle, code)"}


def _external_scanners_md(x: dict, lang: str = DEFAULT_LANG) -> str:
    if lang == "en":
        en = x.get("enabled")
        head = ("**External scanners: disabled (--no-external)**" if en is False else
                "External scanners: enabled" if en is True else "External scanners: no record of the setting")
        parts = [f"{t} {_SCANNER_STATUS_EN.get(x.get(t), x.get(t) or 'no record')}" for t in EXTERNAL_SCANNERS]
        return head + " (" + ", ".join(parts) + ")"
    en = x.get("enabled")
    head = ("**外部スキャナ: 無効 (--no-external)**" if en is False else
            "外部スキャナ: 有効" if en is True else "外部スキャナ: 指定の記録なし")
    parts = [f"{t} {_SCANNER_STATUS_JA.get(x.get(t), x.get(t) or '記録なし')}" for t in EXTERNAL_SCANNERS]
    return head + " (" + "、".join(parts) + ")"


def to_markdown(m: dict, lang: str | None = None) -> str:
    """まとめを人が読む Markdown にする (決定的。時刻を含めない)。lang を省くと、まとめに記録した言語
    (``m["lang"]``。無ければ日本語)。"""
    lang = check_lang(lang or m.get("lang") or DEFAULT_LANG)
    if lang == "en":
        return _to_markdown_en(m)
    r = m["results"]
    ov = r["overall"]
    L = ["# kbi 判定資料", ""]
    L.append(f"- 総合: **{OUTCOME_JA[ov['outcome']]}** (`{ov['outcome']}`、終了コード {ov['exit_code']})")
    if r["not_run"]:
        L.append(f"- **注意: 実施していない検査がある ({', '.join(x['check'] for x in r['not_run'])})。"
                 + ("この総合は実施した検査の範囲に限る**" if r.get("required") else
                    "この総合は実施した検査の範囲に限る。受入の判断には `--require` で必要な検査を指定する**"))
    else:
        L.append("- 実施していない検査: なし")
    if r.get("weights_comparison"):
        L.append(_weights_md(r["weights_comparison"], "ja"))
    if ov.get("most_severe_verdict"):
        L.append(f"- 宣言照合の verdict のうち最も重いもの: `{ov['most_severe_verdict']}`")
    for x in ov.get("reasons") or []:
        L.append(f"- 理由: {x}")
    if r.get("reference"):
        L.append(f"- 参考 (実験的な検査。総合に数えない): "
                 + ", ".join(f"`{x['check']}` {x['verdict']}" for x in r["reference"]))
    if r["required"]:
        L.append(f"- 必須に指定した検査: {', '.join(r['required'])}"
                 + (f" (無いもの: {', '.join(r['missing_required'])})" if r["missing_required"] else ""))
    nref = len(r.get("reference") or [])
    L.append(f"- kbi {m['kbi_version']}、入力 {len(m['inputs'])} 件"
             + (f" (うち参考 {nref} 件は総合に数えない)" if nref else "") + f"、形式 `{m['schema']}`")
    L += ["", "## 総合の決め方", "", r["rule"] + "。", ""]
    L += ["## 検査ごとの結果", "",
          "| 検査 | ファイル | 区分 | verdict | 理由 | 宣言 |", "|---|---|---|---|---|---|"]
    for e in r["checks"]:
        d = e["declaration"]
        decl = "なし" if not d["declared"] else f"あり ({d.get('provenance_class') or '出所の記載なし'})"
        label = e["check"] + (" (実験的)" if e.get("experimental") else "") + \
            (" (合否なし)" if e.get("measurement_only") else "")
        L.append(f"| `{_md_cell(label)}` | {md_value(e['file'])} | {OUTCOME_JA[e['outcome']]} | "
                 f"`{_md_cell(e['verdict'])}` | {_md_cell(e['reason'])} | {decl} |")
    if r.get("reference"):
        L += ["", "## 参考 (実験的な検査。総合に数えない)", "",
              "| 検査 | ファイル | verdict | 注記 |", "|---|---|---|---|"]
        for x in r["reference"]:
            L.append(f"| `{x['check']}` | {md_value(x['file'])} | `{_md_cell(x['verdict'])}` | {_md_cell(x['note'])} |")
    L += ["", "## 実施していない検査", ""]
    if r["not_run"]:
        L.append("ここに挙げた検査は**実施していない**。問題が無かったという意味ではない。")
        L.append("")
        for x in r["not_run"]:
            L.append(f"- `{x['check']}`" + (f": {x['note']}" if x.get("note") else ""))
    else:
        L.append("なし (総合に数える全単位のレポートがある)")
    for x in r["not_implemented"]:
        L.append(f"- `{x['check']}`: {x['note']} (kbi に無い)")
    L += ["", "## 所見と注記", ""]
    any_note = False
    for e in r["checks"]:
        items = []
        if e.get("finding_kinds"):
            items.append("所見の種類: " + ", ".join(
                f"{k} ×{v}" + (f" ({e['finding_tensors'][k]} 本)" if k in (e.get("finding_tensors") or {}) else "")
                for k, v in e["finding_kinds"].items()))
        if e.get("minor_finding_kinds"):
            items.append("notice・info の所見の種類: " + ", ".join(f"{k} ×{v}" for k, v in e["minor_finding_kinds"].items()))
        if e.get("failed_rules"):
            items.append("満たさなかった規則: " + ", ".join(e["failed_rules"]))
        if e.get("rules_not_met"):
            items.append(f"満たさなかった規則 ({len(e['rules_not_met'])} 個): "
                         + "、".join(_rule_text_one(x, "ja") for x in e["rules_not_met"]))
        if e.get("mode") == "deriv_only":
            items.append("**原盤との比較は未実施 (--no-base)**。原盤が要らない検査だけの結果")
        if e.get("external_scanners"):
            items.append(_external_scanners_md(e["external_scanners"]))
        if e.get("partial"):
            items.append(f"部分実行: {e['partial'].get('reason') if isinstance(e['partial'], dict) else e['partial']}")
        for n in e.get("verdict_notes") or []:
            items.append(n)
        if e.get("measurement_only"):
            items.append(e["measurement_only"])
        if items:
            any_note = True
            L.append(f"### `{e['check']}` ({md_value(e['file'])})")
            L.append("")
            L += [f"- {_md_cell(x)}" for x in items]
            L.append("")
    if r["notes"]:
        any_note = True
        L.append("### 全体")
        L.append("")
        L += [f"- {_md_cell(x)}" for x in r["notes"]]
        L.append("")
    if not any_note:
        L += ["なし", ""]
    L += _finding_guide_md(r.get("finding_guide") or {}, any(e.get("rules_not_met") for e in r["checks"]))
    L += ["## 読まなかった・読み切れなかったもの", ""]
    if r.get("coverage_gaps"):
        L.append("所見が無くても、ここに挙げたものは確かめていない (files は重みの値を読まない)。")
        L.append("")
        L += ["| 検査 | ファイル | 理由 | 件数 | 代表 |", "|---|---|---|---|---|"]
        for x in r["coverage_gaps"]:
            n = f"{x['n']} (うち影響なし {x['n_not_applicable']})" if x.get("n_not_applicable") else x["n"]
            L.append(f"| `{x['check']}` | {md_value(x['file'])} | {COVERAGE_REASON_JA.get(x['reason'], x['reason'])} "
                     f"(`{x['reason']}`) | {n} | {', '.join(_md_example(p) for p in x['examples'])} |")
        if any(x.get("n_not_applicable") for x in r["coverage_gaps"]):
            L += ["", f"「影響なし」: {cgd.NOT_APPLICABLE_NOTE['ja']} (項目に `applies: false`)。"]
        if r.get("coverage_guide"):
            L += ["", "### 理由ごとの意味・影響・対処 (この一覧に出た理由だけ)", "",
                  "どれも所見 (悪い印) ではなく、確かめた範囲の申告。", ""]
            for reason, g in r["coverage_guide"].items():
                L.append(f"- **{_md_cell(g['label'])}** (`{reason}`)")
                L.append(f"  - 意味: {_md_cell(g['meaning'])}")
                L.append(f"  - 影響: {_md_cell(g['impact'])}")
                L.append(f"  - 対処: {_md_cell(g['action'])}")
                for src, txt in (g.get("by_source") or {}).items():
                    L.append(f"    - `{src}` の場合: {_md_cell(txt)}")
    else:
        L.append("files 系のレポートに記録なし (files は重みの値を読まない)")
    L.append("")
    if r["target_names"]:
        L += ["## 対象の名前 (inputs の基底名)", ""]
        for side, names in r["target_names"].items():
            L.append(f"- {side}: {', '.join(md_value(x) for x in names)}")
        L.append("")
    L += ["## 入力", "", "| ファイル | check | 総合に数える | sha256 |", "|---|---|---|---|"]
    for x in m["inputs"]:
        L.append(f"| {md_value(x['file'])} | `{x['check']}` | {'はい' if x['counted'] else 'いいえ (参考)'} | "
                 f"`{x['sha256']}` |")
    L.append("")
    if r.get("summary_rules"):
        L += ["## この資料を要約するときの決まり", "",
              "この資料を人や LLM が要約・引用するときは、次を守る。", ""]
        L += [f"{i}. {x}。" for i, x in enumerate(r["summary_rules"], 1)]
        L.append("")
    return "\n".join(L)


FIELDS_EN_MD = {"meaning": "Meaning", "benign": "Common harmless reasons", "impact": "Impact",
                "action": "How to check / what to do"}


def _finding_guide_md_en(fg: dict, rules: bool = False) -> list:
    """``_finding_guide_md`` の英語版 (同じ並び)。文は先頭を大文字・末尾に句点 (docs/findings.md と同じ見た目)。"""
    S = fgd._sentence
    L = ["## How to read findings (only the findings in this record)", ""]
    shown = {c: g for c, g in fg.items() if fgd.max_level(g.get("levels") or []) in FINDING_GUIDE_MD_LEVELS}
    n_info = len(fg) - len(shown)
    if not fg:
        return L + [RULES_GUIDE_EMPTY_EN if rules else "No findings to explain", ""]
    L.append("A finding is not a verdict that something is malicious; it is a starting point for a person to check. "
             "Most severe level first (danger → warning → shape rules → notice). The table of all reason codes is "
             "`docs/findings.md`, linked from the README.")
    if rules:
        L.append(RULES_GUIDE_EN)
    if n_info:
        L.append(f"{n_info} reason code(s) that are only info are left out because there would be too many (see "
                 f"`results.finding_guide` in the JSON and `docs/findings.md`).")
    L.append("")
    for code, g in sorted(shown.items(), key=lambda kv: (fgd.LEVEL_ORDER[fgd.max_level(kv[1]["levels"])], kv[0])):
        L.append(f"- **{_md_cell(S(g['label'], period=False))}** (`{code}`, {' / '.join(g['levels'])})")
        for f in ("meaning", "benign", "impact", "action"):
            L.append(f"  - {FIELDS_EN_MD[f]}: {_md_cell(S(g[f]))}")
        for c, txt in (g.get("by_case") or {}).items():
            L.append(f"    - when {fgd.case_label(c, 'en')}: {_md_cell(S(txt))}")
    L.append("")
    return L


def _to_markdown_en(m: dict) -> str:
    """``to_markdown`` の英語版 (同じ節・同じ並び。区分と値は同じ)。"""
    S = fgd._sentence
    r = m["results"]
    ov = r["overall"]
    L = ["# kbi decision record", ""]
    L.append(f"- Overall: **{OUTCOME_EN[ov['outcome']]}** (`{ov['outcome']}`, exit code {ov['exit_code']})")
    if r["not_run"]:
        L.append(f"- **Warning: some checks were not run ({', '.join(x['check'] for x in r['not_run'])}). "
                 + ("This overall result covers only the checks that were run**" if r.get("required") else
                    "This overall result covers only the checks that were run. For an acceptance decision, name "
                    "the required checks with `--require`**"))
    else:
        L.append("- Checks not run: none")
    if r.get("weights_comparison"):
        L.append(_weights_md(r["weights_comparison"], "en"))
    if ov.get("most_severe_verdict"):
        L.append(f"- Most severe verdict of the declaration checks: `{ov['most_severe_verdict']}`")
    for x in ov.get("reasons") or []:
        L.append(f"- Reason: {x}")
    if r.get("reference"):
        L.append("- Reference (experimental checks, not counted in the overall result): "
                 + ", ".join(f"`{x['check']}` {x['verdict']}" for x in r["reference"]))
    if r["required"]:
        L.append(f"- Checks named as required: {', '.join(r['required'])}"
                 + (f" (missing: {', '.join(r['missing_required'])})" if r["missing_required"] else ""))
    nref = len(r.get("reference") or [])
    L.append(f"- kbi {m['kbi_version']}, {len(m['inputs'])} input(s)"
             + (f" ({nref} reference input(s) not counted in the overall result)" if nref else "")
             + f", format `{m['schema']}`")
    L += ["", "## How the overall result is decided", "", r["rule"] + ".", ""]
    L += ["## Results by check", "",
          "| Check | File | Category | verdict | Reason | Declaration |", "|---|---|---|---|---|---|"]
    for e in r["checks"]:
        d = e["declaration"]
        decl = "none" if not d["declared"] else f"yes ({d.get('provenance_class') or 'no provenance stated'})"
        label = e["check"] + (" (experimental)" if e.get("experimental") else "") + \
            (" (no pass / fail)" if e.get("measurement_only") else "")
        L.append(f"| `{_md_cell(label)}` | {md_value(e['file'])} | {OUTCOME_EN[e['outcome']]} | "
                 f"`{_md_cell(e['verdict'])}` | {_md_cell(e['reason'])} | {decl} |")
    if r.get("reference"):
        L += ["", "## Reference (experimental checks, not counted in the overall result)", "",
              "| Check | File | verdict | Note |", "|---|---|---|---|"]
        for x in r["reference"]:
            L.append(f"| `{x['check']}` | {md_value(x['file'])} | `{_md_cell(x['verdict'])}` | {_md_cell(x['note'])} |")
    L += ["", "## Checks not run", ""]
    if r["not_run"]:
        L.append("The checks listed here were **not run**. This does not mean that there was no problem.")
        L.append("")
        for x in r["not_run"]:
            L.append(f"- `{x['check']}`" + (f": {x['note']}" if x.get("note") else ""))
    else:
        L.append("None (there are reports for every unit counted in the overall result)")
    for x in r["not_implemented"]:
        L.append(f"- `{x['check']}`: {x['note']} (not in kbi)")
    L += ["", "## Findings and notes", ""]
    any_note = False
    for e in r["checks"]:
        items = []
        if e.get("finding_kinds"):
            items.append("Finding kinds: " + ", ".join(
                f"{k} ×{v}" + (f" ({_n_tensors_en(e['finding_tensors'][k])})" if k in (e.get("finding_tensors") or {})
                                else "")
                for k, v in e["finding_kinds"].items()))
        if e.get("minor_finding_kinds"):
            items.append("Kinds of notice / info findings: "
                         + ", ".join(f"{k} ×{v}" for k, v in e["minor_finding_kinds"].items()))
        if e.get("failed_rules"):
            items.append("Rules not met: " + ", ".join(e["failed_rules"]))
        if e.get("rules_not_met"):
            items.append(f"Rules not met ({len(e['rules_not_met'])}): "
                         + ", ".join(_rule_text_one(x, "en") for x in e["rules_not_met"]))
        if e.get("mode") == "deriv_only":
            items.append("**Not compared with the base (--no-base)**. Results of the checks that need no base only")
        if e.get("external_scanners"):
            items.append(_external_scanners_md(e["external_scanners"], "en"))
        if e.get("partial"):
            items.append(f"Partial run: {e['partial'].get('reason') if isinstance(e['partial'], dict) else e['partial']}")
        for n in e.get("verdict_notes") or []:
            items.append(n)
        if e.get("measurement_only"):
            items.append(e["measurement_only"])
        if items:
            any_note = True
            L.append(f"### `{e['check']}` ({md_value(e['file'])})")
            L.append("")
            L += [f"- {_md_cell(x)}" for x in items]
            L.append("")
    if r["notes"]:
        any_note = True
        L.append("### Overall")
        L.append("")
        L += [f"- {_md_cell(x)}" for x in r["notes"]]
        L.append("")
    if not any_note:
        L += ["None", ""]
    L += _finding_guide_md_en(r.get("finding_guide") or {}, any(e.get("rules_not_met") for e in r["checks"]))
    L += ["## Not inspected or only partly inspected", ""]
    if r.get("coverage_gaps"):
        L.append("Even with no findings, what is listed here was not checked (files does not read weight values).")
        L.append("")
        L += ["| Check | File | Reason | Count | Examples |", "|---|---|---|---|---|"]
        for x in r["coverage_gaps"]:
            n = f"{x['n']} (no effect: {x['n_not_applicable']})" if x.get("n_not_applicable") else x["n"]
            L.append(f"| `{x['check']}` | {md_value(x['file'])} | {cgd.LABEL_EN.get(x['reason'], x['reason'])} "
                     f"(`{x['reason']}`) | {n} | {', '.join(_md_example(p) for p in x['examples'])} |")
        if any(x.get("n_not_applicable") for x in r["coverage_gaps"]):
            L += ["", f"\"No effect\": {S(cgd.NOT_APPLICABLE_NOTE['en'], period=False)} (`applies: false` on the item)."]
        if r.get("coverage_guide"):
            L += ["", "### Meaning, impact and what to do for each reason (only the reasons in this list)", "",
                  "None of these are findings (signs of something bad); they are statements of what was checked.", ""]
            for reason, g in r["coverage_guide"].items():
                L.append(f"- **{_md_cell(g['label'])}** (`{reason}`)")
                L.append(f"  - Meaning: {_md_cell(S(g['meaning']))}")
                L.append(f"  - Impact: {_md_cell(S(g['impact']))}")
                L.append(f"  - What to do: {_md_cell(S(g['action']))}")
                for src, txt in (g.get("by_source") or {}).items():
                    L.append(f"    - for `{src}`: {_md_cell(S(txt))}")
    else:
        L.append("No record in the files reports (files does not read weight values)")
    L.append("")
    if r["target_names"]:
        L += ["## Target names (base names in inputs)", ""]
        for side, names in r["target_names"].items():
            L.append(f"- {side}: {', '.join(md_value(x) for x in names)}")
        L.append("")
    L += ["## Inputs", "", "| File | check | Counted in the overall result | sha256 |", "|---|---|---|---|"]
    for x in m["inputs"]:
        L.append(f"| {md_value(x['file'])} | `{x['check']}` | {'yes' if x['counted'] else 'no (reference)'} | "
                 f"`{x['sha256']}` |")
    L.append("")
    if r.get("summary_rules"):
        L += ["## Rules for summarizing this record", "",
              "A person or an LLM that summarizes or quotes this record follows these rules.", ""]
        L += [f"{i}. {x}." for i, x in enumerate(r["summary_rules"], 1)]
        L.append("")
    return "\n".join(L)


def write_merged(json_path: str, md_path: str | None, merged: dict) -> tuple:
    """JSON (determinism.dumps) と Markdown を書く。戻り値は (JSON のバイト列, Markdown のバイト列)。
    Markdown の言語はまとめに記録した言語 (``merged["lang"]``。無ければ日本語)。"""
    data = determinism.dumps(merged)
    determinism._atomic_write(json_path, data)
    md = to_markdown(merged).encode("utf-8")
    if md_path:
        determinism._atomic_write(md_path, md)
    return data, md


_extend(sys.modules[__name__])
