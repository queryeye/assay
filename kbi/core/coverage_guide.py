"""「読まなかった・読み切れなかったもの」(files の ``results.coverage_gaps``) の理由ごとの解説 (2026-11-29)。

理由ごとに 意味 (何を確かめていないか。所見ではなく確かめた範囲の申告) / 影響 (何が分からないままか。影響の無い
条件も) / 対処 (何をすれば行が消えるか。消せなければ代わりに何をするか) を、レポート用の英語 (``en``。files の
``COVERAGE_NOTE`` と note に合わせる) とまとめ・README 用の日本語 (``ja``) で持つ。表はここ 1 か所だけ。

同じ理由でも原因で対処が変わるものは ``by_source`` に「出どころの種類」(``source_class`` で項目の source から求める)
ごとの文を持つ。対処に書くオプション・extras・コマンドは実在するものだけ (``--no-base``・``--no-external``・
``--max-pickle-bytes``・``--hash-weights``・``pip install .``・``'.[scan]'``・``'.[gguf]'``・``assay shape``)。
検査の論理・所見の区分・終了コードには関わらない (文を足すだけ)。
"""
from __future__ import annotations

REASONS = ("format_not_inspected", "structure_undetermined", "scan_truncated", "size_limit", "code_not_parsed",
           "external_scanner", "not_compared_with_base", "weights_not_compared")

LABEL_JA = {"format_not_inspected": "中身を検査しない形式", "structure_undetermined": "構造を判定できなかった",
            "scan_truncated": "走査を上限で省いた", "size_limit": "大きさの上限で読まなかった",
            "code_not_parsed": "構文木を作れず字句の走査だけ",
            "external_scanner": "外部スキャナに渡さなかった・エラー",
            "not_compared_with_base": "原盤と比べなかった", "weights_not_compared": "重みの中身を比べなかった"}
# 公開用の英語の README の表の見出し (レポートには書かない)
LABEL_EN = {"format_not_inspected": "Format not inspected", "structure_undetermined": "Structure undetermined",
            "scan_truncated": "Scan cut off at a limit", "size_limit": "Not parsed because of size",
            "code_not_parsed": "Not parsed; text scan only",
            "external_scanner": "External scanner not run or failed",
            "not_compared_with_base": "Not compared with the base", "weights_not_compared": "Weight values not compared"}

# 外部スキャナを使わなかった (未導入・--no-external) が、そのフォルダに渡して意味のあるファイル (pickle 系・アーカイブの
# 拡張子、中身を検査しない形式の拡張子、先頭バイトが pickle・zip・npy の入れ物、Assay が pickle として走査したもの、
# 拡張子と中身が合わない重み) が 1 つも無いときに、項目に付ける注記 (applies: false と一緒に)
NOT_APPLICABLE_NOTE = {
    "en": "no pickle-type, archive or not-inspected-format file was found in this folder, so this gap has no "
          "effect here",
    "ja": "このフォルダには対象のファイル (pickle 系・アーカイブ・中身を検査しない形式) が無いので影響なし",
}

GUIDE = {
    "format_not_inspected": {
        "ja": {
            "meaning": "Assay が中身を検査しない形式のファイル (ONNX・Keras・TensorRT など、独自形式など未知の拡張子の "
                       "1MiB 以上のもの、zip 以外のアーカイブ、または pickle 系の拡張子なのに中身が別の形式のもの)。所見ではなく、確かめた範囲の申告。",
            "impact": "そのファイルに仕掛けや書き換えがあっても、この検査では分からない。そのファイルを使わないなら影響は無い。",
            "action": "これらの形式の中身を検査するオプションは無い。使わないファイルなら配布物から除いて再実行すれば行は"
                      "消える。使うなら、その形式を読み込まずに調べられる別の道具で確かめる。",
            "by_source": {
                "extension": "拡張子 (`.onnx`・`.h5`・`.keras`・`.pb`・`.engine` など) で判定した。使わない形式なら除けば消える。",
                "unknown_extension": "Assay が種類を決められない拡張子・名前の、1MiB 以上のファイル (独自形式の重みなど)。項目の "
                                     "note に先頭のバイト列による形式の判定がある。原盤と同じファイルでも載る。何のファイルかを"
                                     "配布元の説明で確かめる。",
                "known_nonpickle_weight_format": "OpenVINO IR・CoreML の重みと認識した (pickle ではない)。その形式を使わない"
                                                 "なら除けば消える。",
                "pickle_extension_other_format": "pickle 系の拡張子なのに中身が別の形式 (warning の所見も出ている)。拡張子と"
                                                 "中身が合わない理由を配布元に確かめ、それまで読み込まない。",
                "pickle_extension_unknown_format": "pickle 系の拡張子なのに、pickle としても既知の形式としても読めなかった "
                                                   "(warning の所見も出ている)。中身の形式が分かるまで読み込まない。",
                "bundled_executable_or_archive": "zip 以外のアーカイブ (7z・rar・tar・gzip など)。Assay はこれらを開かないので、"
                                                 "中の pickle などは見ていない (同梱のアーカイブの所見も出ている)。使わないなら"
                                                 "除けば消える。使うなら、展開せずに中身を調べられる道具で確かめる。",
            },
        },
        "en": {
            "meaning": "a file in a format whose contents Assay does not inspect (ONNX, Keras, TensorRT, ..., a "
                       "file of 1 MiB or more with an unknown extension such as a custom format, an archive "
                       "other than zip, or a file with a pickle extension whose contents are another format); this is a statement of what was "
                       "checked, not a finding",
            "impact": "tampering inside this file would not be visible to this check; no effect if the file is not used",
            "action": "there is no option to inspect these formats; remove the file from the distribution if it is not "
                      "used and run again (the row disappears); otherwise check it with a tool that can inspect that "
                      "format without loading it",
            "by_source": {
                "extension": "identified by extension (.onnx, .h5, .keras, .pb, .engine, ...); removing an unused file "
                             "removes the row",
                "unknown_extension": "a file of 1 MiB or more whose extension or name Assay cannot classify (weights in a "
                                     "custom format, ...); the note of the item gives the format judged from the first "
                                     "bytes; listed even if the file is identical to the base; check in the "
                                     "distributor's description what it is",
                "known_nonpickle_weight_format": "recognized as OpenVINO IR / CoreML weights (not a pickle); removing "
                                                 "them removes the row if that format is not used",
                "pickle_extension_other_format": "pickle extension but another format inside (a warning is also "
                                                 "reported); ask the distributor why, and do not load it until then",
                "pickle_extension_unknown_format": "pickle extension but readable neither as a pickle nor as a known "
                                                   "format (a warning is also reported); do not load it until the "
                                                   "format is known",
                "bundled_executable_or_archive": "an archive other than zip (7z, rar, tar, gzip, ...); Assay does not "
                                                 "open these, so pickles or other files inside were not inspected (a "
                                                 "bundled archive finding is also reported); removing an unused file "
                                                 "removes the row, otherwise check it with a tool that can inspect "
                                                 "it without extracting",
            },
        },
    },
    "structure_undetermined": {
        "ja": {
            "meaning": "GGUF・safetensors の構造 (ヘッダ・テンソルの範囲・末尾の余り) か GGUF のメタデータを読み取れず、"
                       "判定できなかった。確かめられなかったことの申告で、warning の所見も別に出ている。",
            "impact": "そのファイルについて、末尾の余り・すき間の検査やメタデータの比較が済んでいない。",
            "action": "所見の detail の reason で理由を確かめる。ファイルが途中で切れている・壊れているなら取得し直し、"
                      "配布元が公表するハッシュと照合してから再実行すれば消えることがある。Assay が知らない新しいテンソルの型"
                      "などが理由なら、この版では消せない。",
            "by_source": {
                "gguf_structure_undetermined": "GGUF の構造を判定できなかった (型の大きさが分からない、KV やテンソル名の"
                                               "重複など)。detail の reason と unknown_types を見る。",
                "safetensors_structure_undetermined": "safetensors のヘッダかテンソルの範囲を判定できなかった。取得し直しても"
                                                      "変わらなければ配布元に確かめる。",
                "gguf_unreadable": "GGUF のメタデータを読めなかった (原盤側のファイルは path が base: で始まる)。原盤側なら原盤を"
                                   "取得し直す。",
            },
        },
        "en": {
            "meaning": "the structure (header, tensor ranges, trailing bytes) of a GGUF / safetensors file or the GGUF "
                       "metadata could not be determined; a warning finding is reported separately",
            "impact": "the trailing-bytes / gap checks or the metadata comparison were not completed for this file",
            "action": "see the reason in the finding's detail; if the file is truncated or damaged, fetch it again, "
                      "compare it with the hash published by the distributor and run again; if the cause is a tensor "
                      "type unknown to Assay, the row cannot be removed in this version",
            "by_source": {
                "gguf_structure_undetermined": "GGUF structure undetermined (unknown type size, duplicate KV or tensor "
                                               "names, ...); see reason and unknown_types in the detail",
                "safetensors_structure_undetermined": "safetensors header or tensor ranges undetermined; ask the "
                                                      "distributor if fetching again does not change it",
                "gguf_unreadable": "GGUF metadata unreadable (the path starts with base: for a file on the base side); if so, fetch the base "
                                   "again",
            },
        },
    },
    "scan_truncated": {
        "ja": {
            "meaning": "走査を上限で打ち切った、または一部を解釈できなかった。所見ではなく、読んだ範囲の申告 (この行が付く"
                       "ファイルには所見も出ている)。",
            "impact": "読まなかった部分にあるもの (pickle の命令、すき間の中の 0 以外のバイトや実行ファイルの目印) は"
                      "分からない。",
            "action": "pickle の走査の上限は `--max-pickle-bytes` で変えられる。GGUF のすき間などの上限 (先頭 64MiB と"
                      "末尾 1MiB) を変えるオプションは無い。どちらの場合も、そのファイルに出ている所見を先に確かめる。",
            "by_source": {
                "pickle_scan_incomplete": "pickle の走査が途中で止まった。detail の issues が `scan_truncated` (大きさの"
                                          "上限) なら、`--max-pickle-bytes` で上限 (既定 256MiB。1 つのファイル、zip なら "
                                          "1 つの要素ごと) を上げて再実行すれば消えることがある (読むバイトとメモリが"
                                          "増える)。`scan_limit` (opcode の数・スタック・memo・zip の伸長量の上限) と "
                                          "`parse_error`・`trailing_unparsed_bytes`・`legacy_torch_incomplete` "
                                          "は上限では消えないので、読み込まずに人が確かめる。",
                "chat_template_not_scanned": "chat template の目印の走査が照合の手数の上限で止まった。上限を変える"
                                             "オプションは無い。テンプレートを人が読み、確かめるまで描画しない。",
                "json_nesting_too_deep": "JSON の入れ子が 100 段より深いので、それより深い部分 (JSON として読めないほど深ければ"
                                         "全体) は比べていない。上限を変えるオプションは無い。そのファイルをテキストとして開いて"
                                         "確かめる。",
                "json_unreadable": "JSON のオブジェクトとして読めないので、中身を検査していない (原盤側のファイルは path が base: で"
                                   "始まる)。取得し直して配布元のハッシュと照合し、再実行すれば消えることがある。",
                "byte_scan_limit": "GGUF のすき間や、拡張子と中身が合わないファイルの走査は、1 か所につき先頭 64MiB と"
                                   "末尾 1MiB だけを読む。この上限を変えるオプションは無く、この版では行は消えない。"
                                   "detail の scanned_bytes と所見を確かめる。",
            },
        },
        "en": {
            "meaning": "a scan stopped at a limit or part of the data could not be interpreted; this is a statement of "
                       "what was read (a finding is also reported for this file)",
            "impact": "anything in the unread part (pickle opcodes, non-zero bytes or executable markers in a gap) is "
                      "not visible",
            "action": "the pickle scan limit can be changed with --max-pickle-bytes; there is no option to change the "
                      "limit for GGUF gaps and similar scans (first 64MiB and last 1MiB); in both cases look at the "
                      "finding reported for the file first",
            "by_source": {
                "pickle_scan_incomplete": "pickle scan incomplete; if the issues include scan_truncated (size limit), "
                                          "raising --max-pickle-bytes (default 256MiB per file or zip member) and "
                                          "running again may remove the row (more bytes and memory are used); "
                                          "scan_limit (limits on opcodes, stack, memo and zip inflation), "
                                          "parse_error, trailing_unparsed_bytes and legacy_torch_incomplete are not "
                                          "removed by the limit: check the file by hand without loading it",
                "chat_template_not_scanned": "the chat template marker scan stopped at the limit on matching steps; "
                                             "there is no option to change it; read the template by hand and do not "
                                             "render it until it is checked",
                "json_nesting_too_deep": "JSON nested deeper than 100 levels; the deeper part (or the whole file, if it is "
                                         "too deep to be parsed as JSON) was not compared; there is no option to change "
                                         "the limit; open the file as text and check it",
                "json_unreadable": "not readable as a JSON object, so its contents were not inspected (the path starts with "
                                   "base: for a file on the base side); fetching it again, comparing it with the hash "
                                   "published by the distributor and running again may remove the row",
                "byte_scan_limit": "GGUF gaps and files whose extension does not match their contents are scanned "
                                   "only in the first 64MiB and the last 1MiB of each region; there is no option to "
                                   "change this, so the row stays in this version; see scanned_bytes and the finding",
            },
        },
    },
    "size_limit": {
        "ja": {
            "meaning": "大きさの上限を超えたので、中身の走査を一部しかしなかった。所見ではなく、読んだ範囲の申告。",
            "impact": "上限を超えた部分 (または全体) の中身は数えていない。",
            "action": "上限を変えるオプションは無く、この版では行は消えない。下の場合ごとに、そのファイルを人が確かめる。",
            "by_source": {
                "code_file_unparsed": "同梱の Python が 1MiB を超えるので構文木を作らず、先頭 1MiB の字句の走査 (URL・IP の"
                                      "文字列) だけを行った。危険な import・呼び出しなどの件数は数えていない。そのファイルが"
                                      "使われるか (detail の referenced_by_auto_map) を確かめ、使われるなら人が読む。",
                "chat_template_not_scanned": "chat template が上限 (文字数か行数、または原盤と派生の行数の積) を超える"
                                             "ので、目印の走査と原盤との行の比較をしなかった (warning の所見も出て"
                                             "いる)。テンプレートを人が読み、確かめるまで描画しない。",
            },
        },
        "en": {
            "meaning": "a size limit was exceeded, so the contents were scanned only partly; this is a statement of "
                       "what was read",
            "impact": "the contents beyond the limit (or of the whole file) were not counted",
            "action": "there is no option to change the limit, so the row stays in this version; check the file by "
                      "hand as described for each case",
            "by_source": {
                "code_file_unparsed": "a bundled Python file is larger than 1MiB, so no syntax tree was built and only "
                                      "the first 1MiB was scanned for URL / IP strings; risky imports and calls were "
                                      "not counted; check whether the file is used (referenced_by_auto_map in the "
                                      "detail) and read it by hand if it is",
                "chat_template_not_scanned": "the chat template exceeds the limit (characters or lines, or the "
                                             "product of the line counts of the base and the derivative), so it was "
                                             "not scanned for markers nor compared line by line with the base (a "
                                             "warning is also reported); read the template by hand and do not render "
                                             "it until it is checked",
            },
        },
    },
    "code_not_parsed": {
        "ja": {
            "meaning": "同梱の Python を構文木にできなかった (構文エラー、UTF-8 でない など) ので、字句の走査 (URL・IP の"
                       "文字列) だけを行った。所見ではなく、読んだ範囲の申告。",
            "impact": "危険な import・呼び出しなどの件数は数えていない。",
            "action": "detail の reason を見る。`syntax_error` は Assay を動かしている Python より新しい構文のことが"
                      "あるので、新しい Python で再実行すると消えることがある。そうでなければ人が読む。",
        },
        "en": {
            "meaning": "a bundled Python file could not be parsed into a syntax tree (syntax error, not UTF-8, ...), so "
                       "only URL / IP strings were scanned; this is a statement of what was read",
            "impact": "risky imports and calls were not counted",
            "action": "see the reason in the detail; a syntax_error may come from syntax newer than the Python running "
                      "Assay, so running with a newer Python may remove the row; otherwise read the file by hand",
        },
    },
    "external_scanner": {
        "ja": {
            "meaning": "外部のスキャナ (picklescan・ModelScan) を使わなかった・使えなかった、または一部のファイルを渡さ"
                       "なかった。所見ではなく、行った走査の範囲の申告。Assay 自身の pickle の走査はこれとは別に行っている。",
            "impact": "そのスキャナが見つけるものは Assay 自身の走査に頼ることになる。pickle 系・アーカイブ・中身を検査しない"
                      "形式のファイルがフォルダに無ければ影響は無い (その場合、項目に `applies: false`)。",
            "action": "原因によって違う (下の場合ごとの対処)。スキャナを入れる・`--no-external` を外すと消える行と、"
                      "消せない行がある。",
            "by_source": {
                "picklescan:not_installed": "picklescan は必須の依存なので、`pip install .` で入れ直して再実行すれば消える。",
                "modelscan:not_installed": "ModelScan は任意の追加依存。`pip install '.[scan]'` で入れて再実行すれば消える。"
                                           "入れなくても、Assay 自身の走査と picklescan は行っている。",
                "disabled": "`--no-external` で止めた。外して再実行すれば消える。",
                "scanner_error": "スキャナが全体として動かなかった (入っている版との API の違いなど。エラーの型は "
                                 "`results.external_scanners`)。入れ直すか版を変えて再実行する。",
                "file_error": "スキャナがそのファイル (`*` なら全体) でエラーを出した (warning の所見も出ている)。行を消す"
                              "オプションは無い。Assay 自身の走査の結果 (`results.pickle`) を確かめ、ファイルを取得し直して"
                              "壊れていないか確かめる。",
                "file_error_nonpickle": "pickle でも入れ物でもない (Assay の判定と拡張子による) ファイルでのエラーで、"
                                        "notice に下げてある。影響は小さく、通常は対処は要らない (行を消すオプションは無い)。",
                "skipped_scan_limit": "Assay 自身の走査が上限で止まったファイル、または opcode の数が 200 万を超える"
                                      "ファイルは、外部スキャナの資源の使い切りを避けるために渡さなかった (warning の"
                                      "所見 `pickle_scan_incomplete` か `pickle_external_scan_skipped` も出ている)。"
                                      "上限を変えるオプションは無い。そのファイルを読み込まずに人が確かめる。",
                "skipped_empty": "0 バイトのファイルは pickle を持ちえないので渡さなかった。影響は無く、対処は要らない "
                                 "(ファイルを除けば消える)。",
            },
        },
        "en": {
            "meaning": "an external scanner (picklescan, ModelScan) was not used, could not run, or some files were not "
                       "passed to it; this is a statement of what was scanned; Assay's own pickle scan is done "
                       "separately",
            "impact": "what that scanner would find relies on Assay's own scan only; no effect if the folder has no "
                      "pickle-type, archive or not-inspected-format file (such items carry applies: false)",
            "action": "depends on the cause (see by_source): installing the scanner or dropping --no-external removes "
                      "some rows, others cannot be removed",
            "by_source": {
                "picklescan:not_installed": "picklescan is a required dependency; reinstall with `pip install .` and "
                                            "run again to remove the row",
                "modelscan:not_installed": "ModelScan is optional; install it with `pip install '.[scan]'` and run "
                                           "again to remove the row; Assay's own scan and picklescan ran without it",
                "disabled": "turned off with --no-external; run again without it to remove the row",
                "scanner_error": "the scanner did not run at all (an API difference in the installed version, ...; "
                                 "the error type is in results.external_scanners); reinstall or change the version "
                                 "and run again",
                "file_error": "the scanner raised an error on this file ('*' = the whole run; a warning is also "
                              "reported); there is no option to remove the row; check Assay's own result "
                              "(results.pickle) and fetch the file again to rule out damage",
                "file_error_nonpickle": "error on a file that is neither a pickle nor a container (by Assay's own "
                                        "check and its extension), lowered to notice; little effect, usually nothing "
                                        "to do (no option removes the row)",
                "skipped_scan_limit": "a file on which Assay's own scan stopped at a limit, or with more than "
                                      "2,000,000 opcodes, was not passed, to keep the external scanner from "
                                      "exhausting resources (a warning pickle_scan_incomplete or "
                                      "pickle_external_scan_skipped is also reported); there is no option to change "
                                      "the limit; check the file by hand without loading it",
                "skipped_empty": "an empty file cannot hold a pickle and was not passed; no effect, nothing to do "
                                 "(removing the file removes the row)",
            },
        },
    },
    "not_compared_with_base": {
        "ja": {
            "meaning": "原盤と比べていないものがある。原盤が要らない検査 (構造・pickle と同梱コードの走査・テンプレートの"
                       "目印など) は行っている。所見ではなく、比べた範囲の申告。",
            "impact": "比べていない部分では、原盤からの書き換え (語彙・テンプレート・設定値の違いなど) は分からない。",
            "action": "原因によって違う (下の場合ごとの対処)。原盤を渡せば消える行と、比べる相手がそもそも無いので消えない"
                      "行がある。",
            "by_source": {
                "no_base": "`--no-base` で原盤を渡さなかった。原盤 (真正性を確かめたもの) を渡して再実行すれば消える。",
                "gguf_split_continuation": "分割 GGUF の 2 つ目以降。メタデータは最初の分割 (split.no = 0) にだけあるので、"
                                           "最初の分割を比べていれば影響は無い。行は消えない (構造は検査した)。",
                "gguf_no_tokenizer_not_compared": "tokenizer を持たない GGUF (mmproj・adapter など)。原盤の tokenizer と比べる"
                                                  "対象が無いので、行は消えない。",
                "gguf_draft_model_config_not_compared": "下書き用のモデル (draft) を本体の原盤と比べたので、設定値は比べて"
                                                        "いない (tokenizer・テンプレートは比べた)。下書き用モデルの原盤が"
                                                        "あれば、それを原盤にすれば消える。",
                "gguf_no_counterpart": "原盤のフォルダに、同じパスの GGUF も tokenizer のファイルも無かった。同じパスの GGUF "
                                       "か、tokenizer のファイルを含む原盤のフォルダを渡せば消える。",
                "gguf_tokens_not_compared_to_base": "原盤に tokenizer.json が無い・2 つ以上あって決められない・読めないので、GGUF の"
                                                    "語彙を比べていない (warning の所見も出ている)。tokenizer.json を直下に含む"
                                                    "原盤のフォルダを渡せば消える。",
                "gguf_chat_template_not_compared_to_base": "GGUF のテンプレートと比べる相手が原盤に無いか、サブフォルダに 2 つ以上"
                                                           "あって決められない (warning の所見も出ている)。原盤がもともと"
                                                           "テンプレートを持たないなら、行は消えない。",
                "gguf_not_inspected": "gguf パッケージが無いので tokenizer とメタデータを比べていない (構造とテンプレートは"
                                      "見た)。`pip install '.[gguf]'` で入れて再実行すれば消える。",
            },
        },
        "en": {
            "meaning": "some things were not compared with the base; checks that need no base (structure, pickle and "
                       "bundled code scans, template markers, ...) were done; this is a statement of what was compared",
            "impact": "changes from the base (vocabulary, chat template, config values, ...) are not visible where "
                      "nothing was compared",
            "action": "depends on the cause (see by_source): giving a base removes some rows, others stay because "
                      "there is nothing to compare with",
            "by_source": {
                "no_base": "no base was given (--no-base); run again with a base whose authenticity you checked",
                "gguf_split_continuation": "second or later split of a GGUF; metadata lives only in the first split "
                                           "(split.no = 0), so there is no effect if the first split was compared; the "
                                           "row stays (the structure was checked)",
                "gguf_no_tokenizer_not_compared": "GGUF without a tokenizer (mmproj, adapter, ...); there is no "
                                                  "tokenizer to compare with, so the row stays",
                "gguf_draft_model_config_not_compared": "a draft model was compared with the main model's base, so "
                                                        "config values were not compared (tokenizer and template "
                                                        "were); using the draft model's own base removes the row",
                "gguf_no_counterpart": "the base folder had neither a GGUF at the same path nor tokenizer files; give "
                                       "a base with a GGUF at the same path or with tokenizer files",
                "gguf_tokens_not_compared_to_base": "the base has no tokenizer.json, has two or more to choose from, or it is "
                                                    "unreadable, so the GGUF vocabulary was not compared (a warning is "
                                                    "also reported); give a base folder with tokenizer.json at the top "
                                                    "level",
                "gguf_chat_template_not_compared_to_base": "the base has no chat template to compare the GGUF template "
                                                           "with, or has two or more in subfolders to choose from (a "
                                                           "warning is also reported); the row stays if the base has "
                                                           "no template of its own",
                "gguf_not_inspected": "the gguf package is missing, so tokenizer and metadata were not compared "
                                      "(structure and template were checked); install it with `pip install '.[gguf]'` "
                                      "and run again",
            },
        },
    },
    "weights_not_compared": {
        "ja": {
            "meaning": "GGUF の重みの値 (量子化した値) を原盤の重みと比べていない (files はもともと重みの値を読まない)。"
                       "所見ではなく、比べた範囲の申告。",
            "impact": "重みそのものの書き換えはこの検査では分からない (メタデータ・構造・テンプレートは見た)。",
            "action": "files には GGUF の重みの値を原盤と比べる手段が無く、行は消えない。GGUF が原盤をそのまま量子化したもの"
                      "なら、`assay quant static` で GGUF の重みを原盤 (そのフル精度版) と比べる (量子化版とそのフル精度版"
                      "の組を比べる検査で、原盤から重みを変えた派生の差を見るものではない。GGUF が派生を量子化したものなら、その派生の"
                      "フル精度版を相手に比べる)。`--hash-weights` を付けて GGUF "
                      "の sha256 をレポートに記録し、配布元が公表するハッシュと照合する。safetensors の重みなら "
                      "`assay shape` で原盤と比べられる。",
        },
        "en": {
            "meaning": "the GGUF tensor data (quantized values) was not compared with the base weights (the files check never "
                       "reads tensor values); this is a statement of what was compared",
            "impact": "changes to the weights themselves are not visible to this check (metadata, structure and "
                      "template were checked)",
            "action": "the files check has no means to compare GGUF tensor data with the base, so the row stays; if "
                      "the GGUF is a quantization of the base itself, compare its weights with the base (its "
                      "full-precision version) by `assay quant static` (a check of a quantized version against its "
                      "own full-precision version, not of a derivative's changes from its base; if the GGUF is a quantization "
                      "of a derivative, compare it with that derivative's own full-precision version instead); run with "
                      "--hash-weights to record the sha256 of each GGUF and compare it with the hash published by the "
                      "distributor; safetensors weights can be compared with the base by `assay shape`",
        },
    },
}


def source_class(reason: str, source: str) -> str | None:
    """項目の source (所見の種類、``tool:status`` など) を、対処の書き分けの種類に読み替える。書き分けの無い理由は None。"""
    if reason == "scan_truncated":
        if source in ("pickle_scan_incomplete", "chat_template_not_scanned", "json_nesting_too_deep", "json_unreadable"):
            return source
        return "byte_scan_limit"
    if reason == "external_scanner":
        tool, _, st = source.partition(":")
        if st == "disabled":
            return "disabled"
        if st == "not_installed":
            return source
        if st == "error":
            return "scanner_error"
        if st == "skipped_empty":
            return "skipped_empty"
        if st == "skipped_scan_limit":
            return "skipped_scan_limit"
        if source.endswith("_nonpickle"):
            return "file_error_nonpickle"
        if source.startswith("pickle_scanner_error_"):
            return "file_error"
        return None
    if "by_source" in GUIDE.get(reason, {}).get("ja", {}):
        return source if source in GUIDE[reason]["ja"]["by_source"] else None
    return None


def guide(reason: str, classes, lang: str) -> dict | None:
    """理由の解説 {meaning, impact, action[, by_source]}。by_source は ``classes`` (source_class の値) にあるものだけ。"""
    g = GUIDE.get(reason, {}).get(lang)
    if g is None:
        return None
    out = {k: g[k] for k in ("meaning", "impact", "action")}
    bs = {c: g["by_source"][c] for c in sorted(set(classes) - {None}) if c in g.get("by_source", {})}
    if bs:
        out["by_source"] = bs
    return out


# --------------------------------------------------------------------------- 公開用の英語の README の表 (文書だけ)

def _doc_en(en: str, ja: str) -> str:
    """英語の文書用の文: 日本語の文でバッククォートに囲んだ理由コード (xxx_yyy の形) を英語の文でも囲み、先頭を大文字・
    末尾に句点を付ける。レポートに書く英語の文は変えない (表の見た目だけ)。"""
    import re
    from kbi.core.finding_guide import _sentence
    for code in sorted(set(re.findall(r"`([a-z0-9]+(?:_[a-z0-9]+)+)`", ja)), key=len, reverse=True):
        en = re.sub(r"(?<![`\w])" + re.escape(code) + r"(?![`\w])", f"`{code}`", en)
    return _sentence(en)


def readme_table_en() -> str:
    """公開用の英語の README の「Not inspected or only partly inspected」の表 (日本語の README の表と 1 対 1)。"""
    rows = ["| Reason | Meaning | Impact | What to do |", "|---|---|---|---|"]
    for r in REASONS:
        en, ja = GUIDE[r]["en"], GUIDE[r]["ja"]
        cells = [_doc_en(en[k], ja[k]) for k in ("meaning", "impact", "action")]
        cells[2] += "".join(f"<br>• `{s}`: {_doc_en(t, ja['by_source'][s])}" for s, t in en.get("by_source", {}).items())
        assert not any("|" in c for c in cells), r
        rows.append(f"| {LABEL_EN[r]} (`{r}`) | " + " | ".join(cells) + " |")
    return "\n".join(rows)
