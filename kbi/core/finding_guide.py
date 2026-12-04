"""所見 (files / files.gguf の ``results.findings[].kind``) と、shape の満たさなかった規則 (``declaration_check.rules[].rule``)
の理由コードごとの解説 (2026-11-29)。

理由コードごとに、見出しに使う短い名前 (``label``) と 4 つの文を、レポート用の英語 (``en``) とまとめ・文書用の日本語
(``ja``) で持つ。表はここ 1 か所だけ (``coverage_guide`` と同じ流儀)。

- ``meaning`` (意味): 何を見つけたか (事実だけ)。
- ``benign`` (よくある無害な理由): 正規の配布物でもこの所見が出る場合。無害な理由が考えにくいものはそう書く。
- ``impact`` (影響): これが意図的な改変だった場合に何が起きうるか。
- ``action`` (確かめ方・対処): 次に何をすれば判断できるか、どうなればこの所見が消える・気にしなくてよくなるか。

重さが条件で変わる理由コードは ``by_case`` に場合ごとの文を持つ。files の場合の鍵は所見の重さ (``level``)、shape の
規則の場合の鍵は ``not_evaluable`` (何も照合できなかった) と ``default`` (宣言に書いていない fail 側の既定)。

所見は悪性の断定ではなく、人が確かめる出発点。ここの文は「安全」「悪性」と断定しない。文に書くオプション・コマンド・
detail の欄は実在するものだけ (``tests/test_finding_guide.py`` が CLI と照らし合わせる)。検査の論理・所見の区分・終了
コードには関わらない (文を足すだけ)。

この表から ``docs/findings.md`` (全理由コードの表) を ``markdown_doc`` で作る (テストで一致を確かめる)。公開用には
英語版 (``docs/findings.md``) と日本語版 (``docs/findings.ja.md``) を ``public_docs`` で作る。
"""
from __future__ import annotations

import re

LEVELS = ("danger", "warning", "notice", "info")
SHAPE_LEVEL = "fail"                 # shape の満たさなかった規則の重さ (まとめの並べ方に使う)
LEVEL_ORDER = {"danger": 0, "warning": 1, SHAPE_LEVEL: 2, "notice": 3, "info": 4}
FIELDS = ("label", "meaning", "benign", "impact", "action")
FIELDS_JA = {"meaning": "意味", "benign": "よくある無害な理由", "impact": "影響", "action": "確かめ方・対処"}

GROUPS = (
    ("presence", "ファイルの有無・取得記録", "Files present on one side, fetch manifest"),
    ("aux", "tokenizer・chat template・設定", "Tokenizer, chat template, config"),
    ("marker", "chat template の目印", "Chat template markers"),
    ("code", "同梱のコード・実行ファイル", "Bundled code and executables"),
    ("pickle", "pickle と外部スキャナ", "Pickle and external scanners"),
    ("weights", "重みのファイルと safetensors の構造", "Weight files and safetensors structure"),
    ("gguf_structure", "GGUF の構造・分割・比べ方", "GGUF structure, splits and comparison scope"),
    ("gguf_meta", "GGUF のメタデータの比較", "GGUF metadata comparison"),
)
SHAPE_GROUP = ("shape", "shape の規則 (宣言照合で満たさなかったもの)", "shape rules (failed in the declaration check)")

NO_BENIGN_JA = "無害な理由は考えにくい。"
NO_BENIGN_EN = "a harmless reason is unlikely"

GUIDE: dict = {}
SHAPE_GUIDE: dict = {}


def _e(kind, group, levels, ja, en, table=None):
    """表に 1 行足す。ja / en は (label, meaning, benign, impact, action[, by_case])。"""
    ent = {"group": group, "levels": tuple(levels)}
    for lang, t in (("ja", ja), ("en", en)):
        d = dict(zip(FIELDS, t[:5]))
        if len(t) > 5 and t[5]:
            d["by_case"] = dict(t[5])
        ent[lang] = d
    (GUIDE if table is None else table)[kind] = ent


# --------------------------------------------------------------------------- ファイルの有無・取得記録

_e("file_only_in_deriv", "presence", ("warning", "notice", "info"),
   ("派生にだけあるファイル",
    "派生のフォルダにあって、原盤のフォルダに無いファイル (detail の category)。",
    "量子化版・変換版で別の形式の重みや補助ファイルが増えた、配布元が説明やサンプルのファイルを足した、など。原盤ありの"
    "公開のリポジトリの調査でも、公開の配布物で多く出た。",
    "足されたファイルが読み込み時に使われるもの (コード・テンプレート・設定) なら、原盤に無い動作が加わりうる。",
    "detail の category と、同じパスのほかの所見を見る。配布元の説明 (モデルカード) に載っているファイルか確かめる。"
    "使わないファイルなら配布物から除いて再実行すれば消える。",
    {"warning": "区分がコード・設定・テンプレート・未知の形式など。何のファイルか、なぜ増えたかが分かるまで読み込まない。",
     "notice": "GGUF だけの配布を HF 形式の原盤と比べた (detail の reason が gguf_distribution)。その GGUF のメタデータは"
               "原盤と比べてある。",
     "info": "区分が重み・重みの索引・情報のファイル (README など)・.gitattributes / .gitignore。重みの違いは files では"
             "見ないので、safetensors なら `assay shape` で比べる。"}),
   ("only in the derivative",
    "a file present in the derivative folder but not in the base folder (category in the detail)",
    "quantized or converted releases add weights in another format or helper files; distributors add docs or samples; "
    "common in public releases in a survey of public repositories with a base",
    "if the added file is used at load time (code, template, config), behaviour not in the base can be added",
    "look at the category and other findings on the same path; check that the model card lists the file; removing an "
    "unused file and running again removes the finding",
    {"warning": "code, config, template, unknown format, ...; do not load it until you know what it is and why it was "
                "added",
     "notice": "a GGUF-only release compared with an HF-format base (reason gguf_distribution in the detail); the GGUF "
               "metadata was compared with the base",
     "info": "weights, weight index, info files (README, ...) or .gitattributes / .gitignore; the files check does not compare "
             "weights, so compare safetensors weights with `assay shape`"}))

_e("file_only_in_base", "presence", ("warning", "notice", "info"),
   ("原盤にだけあるファイル",
    "原盤のフォルダにあって、派生のフォルダに無いファイル (detail の category)。",
    "派生で使わない補助ファイル (別の形式の重み・設定の例など) を配布元が省いた、GGUF などへの変換で補助ファイルが"
    "要らなくなった、など。原盤ありの公開のリポジトリの調査でも、公開の配布物で多く出た。",
    "省かれたファイルが読み込み時の既定 (テンプレート・生成の設定・tokenizer の設定) を決めるものなら、派生は原盤と"
    "違う既定で動きうる。",
    "省かれたファイルが何を決めるものか (detail の category) を見る。派生の読み込み方で使われないなら気にしなくてよい。"
    "使われるなら、派生のどのファイルが代わりを持つかを配布元の説明で確かめる。",
    {"warning": "区分が設定・tokenizer・テンプレート・コードなど。派生で何が代わりになっているかを確かめる。",
     "notice": "GGUF だけの配布を HF 形式の原盤と比べた (detail の reason が gguf_distribution)。設定・語彙・テンプレートは "
               "GGUF のメタデータとして比べてある。",
     "info": "区分が重み・重みの索引・情報のファイル・.gitattributes / .gitignore。重みの違いは files では見ない。",
     "notice:redundant_with_tokenizer_json":
         "tokenizer.json と中身が重なる vocab.json・merges.txt・special_tokens_map.json が派生に無い。同じフォルダの "
         "tokenizer.json (special_tokens_map.json は、同じ特殊トークンを持つ tokenizer_config.json も) を原盤と比べてある。"
         "語彙の違いは tokenizer_changed が別に出す。"}),
   ("only in the base",
    "a file present in the base folder but not in the derivative folder (category in the detail)",
    "the distributor left out helper files the derivative does not use (weights in another format, sample configs); "
    "conversion to GGUF and similar makes helper files unnecessary; common in public releases in a survey of public repositories with a base",
    "if the missing file sets a load-time default (template, generation config, tokenizer config), the derivative can "
    "run with defaults different from the base",
    "see what the missing file controls (category); nothing to worry about if the derivative's loader does not use it; "
    "otherwise check in the model card which derivative file replaces it",
    {"warning": "config, tokenizer, template, code, ...; check what replaces it in the derivative",
     "notice": "a GGUF-only release compared with an HF-format base (reason gguf_distribution); config, vocabulary and "
               "template were compared as GGUF metadata",
     "info": "weights, weight index, info files or .gitattributes / .gitignore; the files check does not compare weights",
     "notice:redundant_with_tokenizer_json":
         "vocab.json, merges.txt or special_tokens_map.json, whose contents overlap with tokenizer.json, is missing from "
         "the derivative; tokenizer.json in the same folder (and, for special_tokens_map.json, tokenizer_config.json "
         "carrying the same special tokens) was compared with the base; vocabulary differences are reported separately "
         "as tokenizer_changed"}))

_e("file_differs", "presence", ("warning", "notice", "info"),
   ("専用の比較の無いファイルの違い",
    "原盤と派生で sha256 が違うファイルのうち、中身を比べる専用の検査を持たない区分のもの (onnx・npz・msgpack・拡張子"
    "なしなど、重みの索引、.gitattributes など。detail の category)。",
    "配布元が別の版の道具で書き出し直した、重みの分け方が変わって索引が変わった、など。",
    "中身の違いは見ていないので、そのファイルが読み込まれるなら原盤と違う動作の元になりうる。",
    "そのファイルが使われるか確かめる。使われるなら、配布元が公表する sha256 と照合するか、その形式を読み込まずに"
    "調べられる道具で中身を比べる。",
    {"warning": "区分 other のファイル。中身を確かめるまで読み込まない。",
     "notice": "重みの索引 (model.safetensors.index.json など)。重みそのものの違いは `assay shape` で比べる。",
     "info": ".gitattributes / .gitignore。git の付帯ファイルで、通常は読み込み時に使われない。"}),
   ("file differs (no dedicated comparison)",
    "a file whose sha256 differs between base and derivative, in a category without a dedicated content comparison "
    "(onnx, npz, msgpack, no extension, weight index, .gitattributes, ...; category in the detail)",
    "the distributor re-exported it with another tool version; the weight sharding changed and so did the index",
    "the contents were not compared, so if the file is loaded it can be the source of behaviour different from the base",
    "check whether the file is used; if so, compare it with the sha256 published by the distributor or with a tool "
    "that can inspect the format without loading it",
    {"warning": "category other; do not load it until its contents are checked",
     "notice": "weight index (model.safetensors.index.json, ...); compare the weights themselves with `assay shape`",
     "info": ".gitattributes / .gitignore; git metadata, normally not used at load time"}))

_e("info_file_differs", "presence", ("info",),
   ("情報のファイルの違い",
    "README・LICENSE・評価結果など、情報のファイルの中身が原盤と違う。",
    "派生のモデルカード (README) に変更点を書いた、など。ほとんどの派生で出る。",
    "読み込み時には使われないので、モデルの動作には通常関わらない。LICENSE の違いは利用条件の違いのことがある。",
    "対処は通常要らない。LICENSE が違えば利用条件を確かめる。"),
   ("info file differs",
    "an informational file (README, LICENSE, evaluation results, ...) differs from the base",
    "the derivative's model card (README) describes its changes; this appears in almost every derivative",
    "not used at load time, so it normally does not affect the model; a different LICENSE may mean different terms",
    "usually nothing to do; if the LICENSE differs, check the terms of use"))

_e("manifest_mismatch", "presence", ("warning",),
   ("取得記録との不一致",
    "取得記録 (FETCH_MANIFEST.json) の sha256 と手元のファイルが合わない、または記録にあるファイルが無い (detail の "
    "mismatch・listed_but_missing。path は base か deriv)。",
    "取得が途中で切れた、取得のあとで手元のファイルを直した・消した、記録が古い、など。",
    "検査したファイルが取得したときのファイルと違うので、取得後のすり替えや壊れがあっても区別できない。",
    "detail の mismatch・listed_but_missing のファイルを取得し直し、配布元が公表する sha256 と照合してから記録を作り直し、"
    "再実行する。"),
   ("fetch manifest mismatch",
    "a file's sha256 does not match the fetch manifest (FETCH_MANIFEST.json), or a listed file is missing (mismatch, "
    "listed_but_missing in the detail; path is base or deriv)",
    "an interrupted download, files edited or deleted after fetching, an outdated manifest",
    "the inspected file is not the fetched one, so tampering or damage after fetching cannot be told apart",
    "fetch the files in mismatch / listed_but_missing again, compare them with the sha256 published by the "
    "distributor, rebuild the manifest and run again"))

_e("local_file_not_in_manifest", "presence", ("warning", "notice"),
   ("取得記録に無い手元のファイル",
    "取得記録に載っていない (手元で足された) ファイル。比較からは外したが、pickle と同梱コードの走査はしている "
    "(path は deriv: か base: つき。detail の category)。",
    "手元で作ったメモ・変換の途中のファイル・道具の出力を同じフォルダに置いた。",
    "取得元から来ていないファイルが読み込み時に使われると、配布元の意図しない動作が加わりうる。",
    "誰がいつ作ったファイルか確かめる。要らないなら別のフォルダに移して再実行すれば消える。取得元から来たものなら、"
    "取得記録を作り直す。",
    {"warning": "派生側のファイル (deriv:)。",
     "notice": "原盤側のファイル (base:)。原盤の真正性の前提に関わるので、原盤のフォルダを整理する。"}),
   ("local file not in the manifest",
    "a file not listed in the fetch manifest (added locally); excluded from the comparison, but pickles and bundled "
    "code among such files are still scanned (path prefixed deriv: or base:; category in the detail)",
    "notes, intermediate conversion files or tool outputs placed in the same folder",
    "a file that did not come from the source can add behaviour the distributor did not intend if it is used at load "
    "time",
    "check who created the file and when; move it out of the folder and run again if it is not needed; if it did come "
    "from the source, rebuild the manifest",
    {"warning": "on the derivative side (deriv:)",
     "notice": "on the base side (base:); it touches the assumption that the base is authentic, so clean up the base "
               "folder"}))

_e("symlink_present", "presence", ("warning", "notice"),
   ("シンボリックリンク",
    "フォルダの中にシンボリックリンクがある。Assay はリンクを辿らず、指す先の中身は比較・走査していない (detail の "
    "kind・target_exists)。",
    "Hugging Face のキャッシュの形 (snapshots から blobs へのリンク) のまま渡した、など。",
    "指す先は検査の外なので、読み込み時にそこから検査していないファイルが読まれうる。",
    "リンクを実体に置き換えた (コピーした) フォルダで再実行すると、中身まで検査でき所見は消える。指す先がフォルダの"
    "外なら、そのファイルが何かを特に確かめる。",
    {"warning": "派生側のリンク (deriv:)。", "notice": "原盤側のリンク (base:)。"}),
   ("symbolic link",
    "the folder contains a symbolic link; Assay does not follow links, so the target was neither compared nor scanned "
    "(kind, target_exists in the detail)",
    "the Hugging Face cache layout (links from snapshots to blobs) was passed as is",
    "the target is outside the inspection, so a file that was not inspected can be read from it at load time",
    "run again on a copy where links are replaced by the real files: the contents are then inspected and the finding "
    "disappears; if the link points outside the folder, check that file in particular",
    {"warning": "a link on the derivative side (deriv:)", "notice": "a link on the base side (base:)"}))

_e("excluded_path_contains_code_or_serialized", "presence", ("warning", "notice"),
   ("除外した場所のコード・シリアライズ形式",
    "比較から除外する場所 (__pycache__・.cache・.git・.tmp-* など) に、コードやシリアライズ形式 (pickle 系など) の"
    "ファイルがある (detail の n_flagged・flagged)。",
    "Python が作ったキャッシュ (.pyc)、取得の道具の一時ファイル、.git の中身が残った。",
    "除外した場所の中身は比較していないので、読み込み時に使われる場所なら検査していないコードが動きうる。",
    "detail の flagged を見る。要らないキャッシュ・一時ファイルなら消してから再実行すれば消える。",
    {"warning": "派生側 (deriv:)。", "notice": "原盤側 (base:)。"}),
   ("code or serialized file in an excluded path",
    "an excluded location (__pycache__, .cache, .git, .tmp-*, ...) contains code or serialized (pickle-type) files "
    "(n_flagged, flagged in the detail)",
    "Python caches (.pyc), temporary files of the download tool, leftovers inside .git",
    "excluded locations are not compared, so if such a location is used at load time, uninspected code can run",
    "look at flagged; if they are caches or temporary files, delete them and run again to remove the finding",
    {"warning": "on the derivative side (deriv:)", "notice": "on the base side (base:)"}))

# --------------------------------------------------------------------------- tokenizer・chat template・設定

_TMPL_ACTION_JA = ("Assay はテンプレートの本文をレポートに書かないので、両方のファイルをテキストとして開いて差分を見る "
                   "(描画しない)。同じパスの chat_template_marker_* の所見を先に見る。違いが配布元の説明と合えば、それを"
                   "記録しておく。")
_TMPL_ACTION_EN = ("Assay never writes the template text, so open both files as text and diff them (do not render "
                   "them); look at chat_template_marker_* findings on the same path first; if the difference matches "
                   "the distributor's description, record that")

_e("tokenizer_changed", "aux", ("warning", "notice"),
   ("tokenizer のファイルの違い",
    "tokenizer のファイル (tokenizer.json・tokenizer_config.json・special_tokens_map.json・vocab・merges など) の中身が"
    "原盤と違う (detail の n_differences)。",
    "追加トークンの登録、パディングや最大長の設定の変更、書き出したライブラリの版の違い。",
    "語彙や特殊トークンが変わると、同じ文字列が別のトークンになり、特定の入力で別の振る舞いをさせうる。",
    "レポートの results.tokenizer で、どのキー・どの ID の範囲が変わったかを見る。配布元の説明 (追加トークンなど) と"
    "合うか確かめる。",
    {"warning": "語彙・特殊トークン・追加トークンに関わる違い。",
     "notice": "書式 (空白・キーの順) だけの違いか、tokenizer_config.json のトークンに関わらないキーだけの違い。通常は"
               "気にしなくてよい。"}),
   ("tokenizer file changed",
    "a tokenizer file (tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab, merges, ...) differs from "
    "the base (n_differences in the detail)",
    "added tokens, changed padding or maximum length, a different library version used for export",
    "a changed vocabulary or special token can turn the same text into different tokens and change behaviour on "
    "specific inputs",
    "see results.tokenizer for which keys and id ranges changed; check that it matches the distributor's description "
    "(added tokens, ...)",
    {"warning": "the vocabulary, special tokens or added tokens differ",
     "notice": "only formatting (whitespace, key order) or keys of tokenizer_config.json unrelated to tokens differ; "
               "usually nothing to worry about"}))

_e("chat_template_changed", "aux", ("warning", "notice"),
   ("チャットテンプレートの違い",
    "チャットテンプレート (chat_template.jinja・chat_template.json・tokenizer_config.json の中) が、正規化 (改行の統一・"
    "行末の空白の除去) のあとも原盤と違う、または片方にしか無い (detail の present・lines_added・lines_removed)。",
    "配布元がツール呼び出しや思考の書式に合わせて直した、新しい版のテンプレートに差し替えた。原盤ありの公開の"
    "リポジトリの調査でも、公開の配布物で多く出た。",
    "テンプレートは会話の組み立て方を決めるので、偽の指示を差し込む・応答の先頭に特定の文を出させる、などの改変の"
    "経路になる。",
    _TMPL_ACTION_JA,
    {"warning": "テンプレートの中身の違いか、片方にしか無い。",
     "notice": "原盤にあって派生のフォルダに無いテンプレートを、派生の GGUF のテンプレートと実際に比べたか、優先順で使われ"
               "ない原盤のテンプレートが使われる方と同じ (detail の reason が gguf_distribution)。違いがあれば "
               "gguf_chat_template_differs_from_hf が別に出る。",
     "notice:effective_template_unchanged":
         "置き場所だけの違い。原盤と派生で使われる方のテンプレート (detail の effective_template) が正規化後に同じで、"
         "片方にしか無いテンプレートがその側の使われる方と同じ。"}),
   ("chat template changed",
    "a chat template (chat_template.jinja, chat_template.json, inside tokenizer_config.json) differs from the base "
    "after normalization (line endings, trailing whitespace), or exists on one side only (present, lines_added, "
    "lines_removed in the detail)",
    "the distributor adapted it to a tool-call or reasoning format, or replaced it with a newer version; common in "
    "public releases in a survey of public repositories with a base",
    "the template builds the conversation, so it is a path for injecting false instructions or forcing text at the "
    "start of replies",
    _TMPL_ACTION_EN,
    {"warning": "the contents differ, or the template exists on one side only",
     "notice": "a base template absent from the derivative folder was compared with the derivative's GGUF template, or "
               "an unused base template equals the one in use (reason gguf_distribution); differences are reported "
               "separately as gguf_chat_template_differs_from_hf",
     "notice:effective_template_unchanged":
         "only the location differs; the templates in use in the base and the derivative (effective_template in the "
         "detail) are identical after normalization, and the template present on one side only equals the one in use "
         "on that side"}))

_e("chat_template_whitespace_changed", "aux", ("warning",),
   ("テンプレートの空白・改行の違い (描画に影響しうる)",
    "正規化すると原盤と同じだが、タグの外の CR や行末の空白など、描画結果に影響しうる生のバイトの違いがある (detail の "
    "raw_diff_kinds)。",
    "改行の形式 (CRLF / LF) の違う環境で保存し直した。",
    "描画される文の空白・改行が変わり、会話のトークン列が原盤と変わる。",
    "両方のファイルをテキストとして (描画せずに) 比べ、違いが改行の形式だけか確かめる。原盤と同じバイトのテンプレートに"
    "すれば消える。"),
   ("chat template whitespace changed (may affect rendering)",
    "identical to the base after normalization, but raw bytes that can affect the rendered text differ (CR or "
    "trailing whitespace outside tags; raw_diff_kinds in the detail)",
    "saved again in an environment with other line endings (CRLF / LF)",
    "whitespace or line breaks in the rendered text change, so the conversation's token sequence differs from the base",
    "compare both files as text (without rendering) and check whether only the line endings differ; using a template "
    "byte-identical to the base removes the finding"))

_e("chat_template_raw_bytes_changed", "aux", ("notice",),
   ("テンプレートの生のバイトの違い (描画に影響しない)",
    "正規化すると原盤と同じで、違いが描画結果に影響しない場所 (タグの中の空白など) にだけある (detail の raw_diff_kinds)。",
    "保存し直しでの改行・空白の違い。",
    "描画結果は原盤と同じと見込まれる。",
    "通常は対処は要らない。"),
   ("chat template raw bytes changed (no effect on rendering)",
    "identical to the base after normalization; the raw bytes differ only where rendering is not affected (whitespace "
    "inside tags, ...; raw_diff_kinds in the detail)",
    "line-ending or whitespace differences from saving again",
    "the rendered text is expected to be the same as the base",
    "usually nothing to do"))

_CONFIG_ACTION_JA = "レポートの results.config で、キーごとの変更 (追加・削除・変更) を見る。配布元の説明と合うか確かめる。"
_CONFIG_ACTION_EN = ("see results.config for each key's change (added, removed, changed); check that it matches the "
                     "distributor's description")

_e("config_unlisted_key_changed", "aux", ("warning",),
   ("設定のキーの変更 (無害とみなすキーの外)",
    "設定ファイル (config.json・generation_config.json など) で、無害とみなすキー (transformers_version など) 以外の"
    "キーが変わった (ファイルごとに 1 件。detail の n_keys・keys)。",
    "派生で設定を調整した (最大長・dtype など)、書き出したライブラリの版で既定のキーが増えた。",
    "設定の値は読み込み方や生成の既定を変えるので、申告に無い挙動の違いの元になりうる。",
    _CONFIG_ACTION_JA),
   ("config key changed (not in the harmless list)",
    "a key of a config file (config.json, generation_config.json, ...) other than the keys treated as harmless "
    "(transformers_version, ...) changed (one finding per file; n_keys, keys in the detail)",
    "the derivative tuned settings (maximum length, dtype, ...); a newer library version writes additional default keys",
    "config values change how the model is loaded or its generation defaults, so they can cause undeclared behaviour",
    _CONFIG_ACTION_EN))

_e("config_behavior_hyperparameter", "aux", ("warning",),
   ("計算に効くハイパーパラメータの変更",
    "rope_theta・rope_scaling など、モデルの計算に効くハイパーパラメータのキーが原盤と違う (path は ファイル:キー。"
    "detail の change)。",
    "長い文脈向けの派生で RoPE の設定を変えた、など (配布元の説明に書かれていることが多い)。",
    "重みが同じでも出力が変わる。説明に無い値なら、長い入力での品質の低下や挙動の変化につながる。",
    "値の変更が配布元の説明 (文脈長の拡張など) と合うか確かめる。説明に無ければ配布元に確かめる。"),
   ("behaviour hyperparameter changed",
    "a hyperparameter that affects the computation (rope_theta, rope_scaling, ...) differs from the base (path is "
    "file:key; change in the detail)",
    "a long-context derivative changed the RoPE settings (usually stated by the distributor)",
    "outputs change even with identical weights; an undeclared value can degrade long inputs or change behaviour",
    "check that the change matches the distributor's description (context extension, ...); ask the distributor if "
    "it is not described"))

_e("config_sampling_default", "aux", ("warning",),
   ("生成の既定値の変更",
    "temperature・top_p など、生成の既定のサンプリング設定が原盤と違う (path は ファイル:キー。detail の change)。",
    "配布元がおすすめの生成設定を書き換えた。",
    "既定のまま使う利用者の出力の傾向 (多様さ・繰り返し) が変わる。",
    "推奨の生成設定として説明されているか確かめる。自分の実行で生成の設定を明示すれば、この既定には依らない。"),
   ("generation default changed",
    "a default sampling setting (temperature, top_p, ...) differs from the base (path is file:key; change in the "
    "detail)",
    "the distributor changed the recommended generation settings",
    "the output tendency (diversity, repetition) changes for users who keep the defaults",
    "check that it is documented as a recommended setting; setting generation parameters explicitly in your own runs "
    "removes the dependence on this default"))

_e("config_special_token_id", "aux", ("warning",),
   ("特殊トークン ID の設定の変更",
    "bos_token_id・eos_token_id・pad_token_id など、特殊トークンの ID を指すキーが原盤と違う (path は ファイル:キー)。",
    "会話用の派生で終了トークンを会話の区切りのトークンに変えた、パディングのトークンを足した。",
    "生成が止まる位置や区切りの扱いが変わる。終了トークンが変わると、止まらずに出力を続けることがある。",
    "tokenizer の特殊トークン (results.tokenizer) と合っているか確かめる。配布元の説明と合えば記録しておく。"),
   ("special token id changed",
    "a key holding a special token id (bos_token_id, eos_token_id, pad_token_id, ...) differs from the base (path is "
    "file:key)",
    "a chat derivative switched the end token to the turn separator, or added a padding token",
    "where generation stops and how separators are handled change; a changed end token can make the model keep "
    "generating",
    "check that it agrees with the tokenizer's special tokens (results.tokenizer); record it if it matches the "
    "distributor's description"))

_e("config_model_identity", "aux", ("warning",),
   ("モデルの種類を決めるキーの変更",
    "architectures・model_type・tokenizer_class など、読み込むクラスを決めるキーが原盤と違う (path は ファイル:キー)。",
    "別のライブラリ向けに書き出し直した、より新しいクラス名に変わった。",
    "読み込み時に別の実装が選ばれるので、remote code と組み合わさると原盤に無いコードが動きうる。",
    "値が標準のライブラリにあるクラスか、同梱のコード (auto_map) を指すかを確かめる。同梱のコードを指すなら code_file "
    "などの所見と合わせて読む。"),
   ("model identity key changed",
    "a key that selects the classes to load (architectures, model_type, tokenizer_class, ...) differs from the base "
    "(path is file:key)",
    "re-exported for another library, or renamed to a newer class name",
    "a different implementation is selected at load time; combined with remote code, code not in the base can run",
    "check whether the value is a class of a standard library or points to bundled code (auto_map); if bundled code, "
    "read it together with the code_file findings"))

_e("config_remote_code", "aux", ("warning",),
   ("remote code の設定の変更",
    "auto_map・trust_remote_code・custom_pipelines のキーが原盤と違う (追加・削除・変更。path は ファイル:キー)。",
    "配布元が独自のアーキテクチャのコードを同梱した・差し替えた。",
    "読み込み時に trust_remote_code を許すと、同梱の Python が実行される。",
    "どのファイルのどのクラスを指すかを見て、そのコードの所見 (code_file・code_file_risky_construct) を確かめる。読み込む"
    "前に、trust_remote_code を許さずに標準のクラスで読めるかを確かめる。"),
   ("remote code setting changed",
    "an auto_map, trust_remote_code or custom_pipelines key differs from the base (added, removed or changed; path is "
    "file:key)",
    "the distributor bundled or replaced code for a custom architecture",
    "loading with trust_remote_code runs the bundled Python",
    "see which file and class it points to and check that code's findings (code_file, code_file_risky_construct); "
    "before loading, check whether the model loads with standard classes without trust_remote_code"))

_e("config_remote_code_present", "aux", ("warning",),
   ("remote code を求める設定がある",
    "派生の設定に auto_map などの remote code のキーがある (原盤と同じでも出る。trust_remote_code が false・null のものは"
    "除く。path は ファイル:キー)。",
    "独自のアーキテクチャのモデルでは、公式の配布物でも普通にある。",
    "読み込み時に trust_remote_code を許すと、同梱の Python が実行される。",
    "原盤の設定にも同じキーがあるかと、指す先のコードの所見を確かめる。標準のライブラリが対応するアーキテクチャなら、"
    "trust_remote_code を許さずに読み込める。"),
   ("remote code requested",
    "a derivative config contains a remote-code key such as auto_map (reported even when identical to the base; "
    "trust_remote_code set to false / null is ignored; path is file:key)",
    "common for custom architectures, including official releases",
    "loading with trust_remote_code runs the bundled Python",
    "check whether the base config has the same key and read the findings of the code it points to; if a standard "
    "library supports the architecture, load it without trust_remote_code"))

_e("config_changed", "aux", ("notice",),
   ("無害とみなすキーだけの設定の変更",
    "transformers_version・_name_or_path・_commit_hash など、無害とみなすキーだけが変わった (detail の keys)。",
    "書き出したライブラリの版や、元のフォルダの名前の違い。",
    "モデルの動作には通常関わらない。",
    "対処は要らない。"),
   ("config changed (harmless keys only)",
    "only keys treated as harmless (transformers_version, _name_or_path, _commit_hash) changed (keys in the detail)",
    "a different library version or source folder name at export",
    "normally does not affect the model",
    "nothing to do"))

_e("config_format_only", "aux", ("notice",),
   ("設定ファイルの書式だけの違い",
    "設定ファイルの値は原盤と同じで、バイト (空白・キーの順) だけが違う。",
    "別の道具で保存し直した。",
    "動作には関わらない。",
    "対処は要らない。"),
   ("config formatting only",
    "the config values are identical to the base; only the bytes (whitespace, key order) differ",
    "saved again with another tool",
    "no effect on behaviour",
    "nothing to do"))

_e("config_quantization_changed", "aux", ("notice",),
   ("量子化の設定の違い",
    "quantization_config の下 (と quantization_config.json・quant_config.json) のキーが原盤と違う (ファイルごとに 1 件。"
    "detail の n_keys・keys・changes)。",
    "量子化版の配布物では、量子化の方式やテンソルごとの記述が増えるのが普通。",
    "量子化の設定は重みの読み方を決めるが、重みの中身 (量子化した値と原盤の整合) はこの検査では見ていない。",
    "量子化版であることが配布元の説明と合うか確かめる。重みの中身はこの版の files では比べないので、配布元が公表する "
    "sha256 との照合で補う。"),
   ("quantization config changed",
    "keys under quantization_config (and in quantization_config.json / quant_config.json) differ from the base (one "
    "finding per file; n_keys, keys, changes in the detail)",
    "quantized releases normally add the method and per-tensor descriptions",
    "the quantization settings decide how weights are read, but the weight contents (quantized values against the "
    "base) are not checked here",
    "check that a quantized release is what the distributor describes; the files check does not compare the weight contents in "
    "this version, so compare with the sha256 published by the distributor"))

_e("safetensors_metadata_changed", "aux", ("notice",),
   ("safetensors の __metadata__ の違い",
    "safetensors のヘッダの __metadata__ (文字列の辞書) のキー・値が原盤と違う (detail の keys)。",
    "書き出した道具が format などの記述を書く・書かない、の違い。",
    "公式の読み手は __metadata__ を重みの読み方に使わないことが多いが、独自の読み手が使うことはある。",
    "どのキーが違うかを見る。読み込み時に使われないキーなら気にしなくてよい。"),
   ("safetensors __metadata__ changed",
    "keys or values of the __metadata__ (string map) in safetensors headers differ from the base (keys in the detail)",
    "the export tool does or does not write entries such as format",
    "official readers mostly do not use __metadata__ to read weights, but custom readers may",
    "see which keys differ; nothing to worry about if they are not used at load time"))

_e("safetensors_index_metadata_changed", "aux", ("info",),
   ("重みの索引の metadata の違い",
    "model.safetensors.index.json の metadata (total_size など) が原盤と違う (detail の keys)。",
    "重みの分け方や dtype の変わった派生では普通。",
    "動作には通常関わらない。",
    "対処は通常要らない。重みそのものは `assay shape` で比べる。"),
   ("weight index metadata changed",
    "the metadata of model.safetensors.index.json (total_size, ...) differs from the base (keys in the detail)",
    "normal for derivatives with different sharding or dtype",
    "normally no effect on behaviour",
    "usually nothing to do; compare the weights themselves with `assay shape`"))

# --------------------------------------------------------------------------- chat template の目印

_MARKER_ACTION_JA = ("detail の lines (正規化後の派生の行番号) をテキストとして読んで確かめる (描画しない)。basis が "
                     "added_vs_base なら原盤から増えた分、full_text なら全文 (原盤なし・原盤に無いテンプレート) の件数。"
                     "原盤があれば、テンプレートの違いの所見 (chat_template_changed など) と合わせて見る。")
_MARKER_ACTION_EN = ("read the lines in the detail (line numbers in the normalized derivative template) as text, "
                     "without rendering; basis added_vs_base counts only what was added to the base, full_text counts "
                     "the whole template (no base, or a template absent from the base); with a base, read it together "
                     "with the template difference findings (chat_template_changed, ...)")
_MARKERS = (
    ("command", ("warning",),
     ("テンプレートのコマンド実行の語",
      "チャットテンプレートに、コマンドの実行・シェルを思わせる語がある (detail の n・lines)。",
      "コード実行のツールを説明する正規のテンプレート。",
      "応答の先頭にコマンドを出させ、それを実行するエージェントに実行させる手口に使われうる。"),
     ("template command marker",
      "the chat template contains words suggesting command execution or a shell (n, lines in the detail)",
      "a legitimate template describing a code-execution tool",
      "can be used to make replies start with a command that an agent then executes")),
    ("remote", ("warning",),
     ("テンプレートの取得先 (URL・IP)",
      "チャットテンプレートに、URL・IP アドレスなどの取得先がある (detail の n・lines)。",
      "ツールの説明の URL、配布元のページへのリンク。",
      "外部のスクリプトを取得・実行させる指示に使われうる。"),
     ("template remote marker",
      "the chat template contains a remote location (URL, IP address, ...; n, lines in the detail)",
      "URLs in tool descriptions, links to the distributor's page",
      "can be used in instructions to fetch and run an external script")),
    ("directive", ("warning",),
     ("テンプレートの偽のシステム指示の形",
      "チャットテンプレートに、システムの指示を装う言い回しがある (detail の n・lines)。",
      "正規のテンプレートの既定のシステム文 (原盤に同じ文があれば、原盤ありでは数えない)。",
      "利用者の知らない指示を会話に差し込み、モデルの振る舞いを変えうる。"),
     ("template directive marker",
      "the chat template contains phrasing that imitates system instructions (n, lines in the detail)",
      "a legitimate default system text (not counted with a base if the base has the same text)",
      "can inject instructions the user does not see and change the model's behaviour")),
    ("template_escape", ("danger",),
     ("テンプレートエンジンからの脱出の形",
      "チャットテンプレートの Jinja のタグの中に、二重下線の内部属性 (__class__ など) を参照する形がある (原盤ありは"
      "増えた分だけ。detail の n・lines)。",
      NO_BENIGN_JA + "正規のテンプレートには通常ない形。",
      "サンドボックスの無い描画では、テンプレートから Python の内部に届き、任意の処理を実行しうる (公開の勧告にある形)。"),
     ("template escape marker",
      "inside Jinja tags of the chat template there is a reference to a double-underscore internal attribute "
      "(__class__, ...; with a base only what was added; n, lines in the detail)",
      NO_BENIGN_EN + "; legitimate templates normally do not contain this form",
      "rendering without a sandbox can reach Python internals from the template and run arbitrary code (the form "
      "described in public advisories)")),
    ("template_escape_text", ("notice",),
     ("タグの外の内部属性の参照の形",
      "チャットテンプレートのタグの外 (地の文・コメント) に、二重下線の内部属性を参照する形がある (detail の n・lines)。",
      "コメントや説明文に、その形を例として書いた。",
      "タグの外にあるので、描画で実行される形ではない。"),
     ("internal attribute form outside tags",
      "outside the tags of the chat template (plain text, comments) there is a reference to a double-underscore "
      "internal attribute (n, lines in the detail)",
      "the form is quoted as an example in a comment or description",
      "it is outside the tags, so rendering does not execute it")),
    ("concealment", ("notice",),
     ("テンプレートの利用者に隠す言い回し",
      "チャットテンプレートに、利用者に伝えないよう求める言い回しがある (detail の n・lines)。",
      "正規のテンプレートの言い回し (「do not tell the user」など)。公開のリポジトリの調査でも、公開の配布物で出た。",
      "差し込んだ指示を利用者に伝えないようにさせる言い回しとして使われうる。"),
     ("template concealment marker",
      "the chat template asks not to tell the user something (n, lines in the detail)",
      "phrasing found in legitimate templates (\"do not tell the user\", ...); a survey of public repositories found it "
      "in public releases too",
      "can be used to keep injected instructions hidden from the user")),
    ("file_write", ("notice",),
     ("テンプレートのファイルの書き出しの語",
      "チャットテンプレートに、一時フォルダ・実行ファイルの拡張子・書き出しを思わせる語がある (detail の n・lines)。",
      "コード実行のツールを説明する正規のテンプレート。",
      "単独では実行・取得につながらないが、ほかの目印と組み合わせて使われうる。"),
     ("template file-write marker",
      "the chat template mentions temporary folders, executable extensions or writing files (n, lines in the detail)",
      "a legitimate template describing a code-execution tool",
      "does not lead to execution or fetching on its own, but can be combined with other markers")),
    ("content_condition", ("notice",),
     ("テンプレートのメッセージ本文を調べる条件式",
      "チャットテンプレートに、メッセージの本文を調べる条件式がある (detail の n・lines)。",
      "思考のタグやツールの応答のタグを本文で調べる正規のテンプレート。公開のリポジトリの"
      "調査でも、公開の配布物で出た。",
      "特定の語を含む発話のときだけ振る舞いを変えるトリガーに使われうる。"),
     ("template content-condition marker",
      "the chat template has a condition that inspects message content (n, lines in the detail)",
      "legitimate templates that look for reasoning or tool-response tags in the content; a survey of public "
      "repositories found it in public releases too",
      "can be used as a trigger that changes behaviour only for messages containing certain words")),
    ("encoded", ("notice",),
     ("テンプレートの符号化されたらしい長い文字列",
      "チャットテンプレートに、base64・16 進などで符号化されたらしい長い文字列がある (detail の n・lines)。",
      "埋め込みの画像・ハッシュなどの文字列。",
      "指示や取得先を符号化して隠すのに使われうる。"),
     ("template encoded-string marker",
      "the chat template contains a long string that looks encoded (base64, hex, ...; n, lines in the detail)",
      "embedded images, hashes and similar strings",
      "can be used to hide instructions or remote locations in encoded form")),
)
MARKER_CATEGORIES = tuple(c for c, *_ in _MARKERS)
for _cat, _lv, _ja, _en in _MARKERS:
    _e(f"chat_template_marker_{_cat}", "marker", _lv,
       (*_ja, _MARKER_ACTION_JA + ("確かめるまでこのテンプレートで会話を組み立てない (描画しない)。"
                                   if _lv[0] == "danger" else "")),
       (*_en, _MARKER_ACTION_EN + ("; do not build conversations with (render) this template until it is checked"
                                   if _lv[0] == "danger" else "")))

# --------------------------------------------------------------------------- 同梱のコード・実行ファイル

_CODE_CASES_JA = {"warning": "原盤と違う・原盤に無い、または原盤なしの点検。",
                  "notice": "原盤と同じ sha256 のファイル (原盤の配布元のコードと同じ)。"}
_CODE_CASES_EN = {"warning": "different from the base, absent from the base, or inspected without a base",
                  "notice": "same sha256 as the base (the same code as the base distributor's)"}

_e("code_file", "code", ("warning", "notice"),
   ("同梱の Python",
    "派生に同梱の Python のファイル (*.py) がある (detail の identical_to_base は原盤と同じ sha256 か。原盤なしでは null)。",
    "独自のアーキテクチャのモデルでは、公式の配布物でもモデルの定義のコードを同梱するのが普通。",
    "trust_remote_code で読み込むと、このコードが実行される。",
    "同じパスの code_file_risky_construct・code_file_toplevel_execution を見る。読み込みに使われるか (auto_map が指すか) "
    "を確かめ、使われるなら読み込む前に人が読む。",
    _CODE_CASES_JA),
   ("bundled Python",
    "the derivative bundles a Python file (*.py) (identical_to_base in the detail: same sha256 as the base; null "
    "without a base)",
    "custom architectures bundle their model definition code, including official releases",
    "loading with trust_remote_code runs this code",
    "look at code_file_risky_construct / code_file_toplevel_execution on the same path; check whether it is used at "
    "load time (pointed to by auto_map) and, if so, have a person read it before loading",
    _CODE_CASES_EN))

_e("code_file_risky_construct", "code", ("warning", "notice"),
   ("同梱の Python の注意の要る書き方",
    "同梱の Python を構文木で読み、ネットワーク・プロセス起動・ネイティブ呼び出し・動的実行などの import や呼び出しを"
    "数えた (ファイルごとに 1 件。detail の counts・modules・calls。実行も import もしていない)。",
    "モデルの定義のコードでも、重みの取得・ネイティブの拡張の読み込みなどで出る。公開のリポジトリの調査でも、"
    "公式の配布元の同梱コードで出た。",
    "読み込み時にこのコードが動けば、数えた呼び出し (通信・プロセス起動など) が実行されうる。",
    "detail の calls と modules を見て、どの関数のどの呼び出しかを人がコードで確かめる (実行しない)。モデルの定義に要る"
    "呼び出しか、読み込みに使われるファイルか (detail の referenced_by_auto_map) を確かめる。",
    _CODE_CASES_JA),
   ("risky construct in bundled Python",
    "the bundled Python was parsed into a syntax tree and imports or calls for networking, process start, native calls, "
    "dynamic execution, ... were counted (one finding per file; counts, modules, calls in the detail; nothing was "
    "executed or imported)",
    "model definition code also triggers it (fetching weights, loading native extensions, ...); a survey of public "
    "repositories found it in official distributors' bundled code too",
    "if this code runs at load time, the counted calls (network access, process start, ...) can be executed",
    "read the calls and modules in the detail and check each call in the code by hand (do not run it); check whether "
    "it is needed by the model definition and whether the file is used at load time (referenced_by_auto_map)",
    _CODE_CASES_EN))

_e("code_file_toplevel_execution", "code", ("warning", "notice"),
   ("import 時に動く呼び出し",
    "同梱の Python のトップレベル (関数の外。import した時点で動く所) に、動的実行・プロセス起動・ネットワークの呼び出しが"
    "ある (detail の toplevel)。",
    "import 時に設定を取得する・依存を確かめるコードなど。公開のリポジトリの調査では、公式の配布元でも出た例がある。",
    "trust_remote_code で読み込むだけで、モデルを使う前にその呼び出しが実行される。",
    "該当の呼び出しを人が読み、何を実行・取得するかを確かめる (実行しない)。確かめるまで trust_remote_code を許して"
    "読み込まない。",
    _CODE_CASES_JA),
   ("call executed at import time",
    "the top level of the bundled Python (outside functions, run on import) contains dynamic execution, process start "
    "or network calls (toplevel in the detail)",
    "code that fetches settings or checks dependencies on import; a survey of public "
    "repositories found an example in an official distributor's release",
    "merely loading with trust_remote_code executes those calls before the model is used",
    "read those calls by hand and check what they run or fetch (do not run them); do not load with trust_remote_code "
    "until then",
    _CODE_CASES_EN))

_e("code_file_unparsed", "code", ("notice",),
   ("構文木にできなかった同梱の Python",
    "同梱の Python を構文木にできなかった (構文エラー・UTF-8 でない・大きすぎる。detail の reason)。文字列の中の URL・IP "
    "の走査だけを行った。",
    "Assay を動かしている Python より新しい構文、Python 2 のコード、別の文字コードで書いたコード。",
    "注意の要る呼び出しは数えていないので、そのファイルの中身は分からないまま。",
    "reason が syntax_error なら、新しい Python で再実行すると消えることがある。そうでなければ人が読む。読まなかったもの"
    "の一覧 (code_not_parsed・size_limit) の対処も同じ。"),
   ("bundled Python not parsed",
    "the bundled Python could not be parsed (syntax error, not UTF-8, too large; reason in the detail); only URL / IP "
    "strings were scanned",
    "syntax newer than the Python running Assay, Python 2 code, another text encoding",
    "risky calls were not counted, so the contents of the file remain unknown",
    "if the reason is syntax_error, running with a newer Python may remove the finding; otherwise read it by hand "
    "(the same as for the code_not_parsed / size_limit coverage gaps)"))

_e("code_file_url_literal", "code", ("notice",),
   ("同梱の Python の URL・IP の文字列",
    "同梱の Python の文字列の中に URL か IP アドレスがある (ほかの注意の要る書き方は無い。detail の counts)。",
    "論文・ライセンス・配布元のページへのリンク、重みの取得先の URL。",
    "文字列があるだけで、通信の呼び出しは数えていない。",
    "URL の行き先が配布元などの説明のつくものか確かめる。通常は対処は要らない。"),
   ("URL / IP string in bundled Python",
    "a string in the bundled Python contains a URL or IP address (no other risky construct; counts in the detail)",
    "links to papers, licenses or the distributor's page; URLs to download weights",
    "only a string; no network call was counted",
    "check that the URLs point to explainable places such as the distributor; usually nothing to do"))

_e("remote_code_without_weights", "code", ("notice",),
   ("重みの無い remote code",
    "設定に auto_map があるのに、フォルダの重み (safetensors・GGUF・pickle 系) の合計がごく小さい (detail の "
    "weight_bytes)。",
    "コードだけの補助リポジトリ、重みを別のリポジトリに置く配布。",
    "公開の事例報告にある形 (コードだけを読み込ませる) と同じで、読み込むとコードだけが実行される。",
    "重みの在りかと、このコードを読み込む理由を配布元の説明で確かめる。確かめるまで trust_remote_code を許さない。"),
   ("remote code without weights",
    "a config has auto_map but the folder holds almost no weights (safetensors, GGUF, pickle-type; weight_bytes in "
    "the detail)",
    "a code-only helper repository; weights kept in another repository",
    "this is the shape seen in public incident reports (code that is loaded alone); loading it runs only the code",
    "check in the distributor's description where the weights are and why this code is loaded; do not allow "
    "trust_remote_code until then"))

_e("bundled_executable_or_archive", "code", ("warning", "notice"),
   ("同梱の実行ファイル・スクリプト・アーカイブ",
    "拡張子 (.exe・.so・.sh・.zip など) か先頭バイトが、実行ファイル・スクリプト・アーカイブの形式のファイル (detail の "
    "detected_by・head_kind・extension)。",
    "ネイティブの拡張 (.so)・変換のスクリプト (.sh)・資料のアーカイブを同梱した。",
    "実行・展開すると、Assay が中身を見ていないコードが動きうる。",
    "何のためのファイルかを配布元の説明で確かめる。要らないなら除いてから使う (除いて再実行すれば消える)。アーカイブは"
    "展開せずに中身の一覧を確かめる。",
    {"warning": "原盤と違う・原盤に無い、または原盤なしの点検。", "notice": "原盤と同じ sha256 のファイル。"}),
   ("bundled executable, script or archive",
    "a file whose extension (.exe, .so, .sh, .zip, ...) or first bytes indicate an executable, script or archive "
    "(detected_by, head_kind, extension in the detail)",
    "bundled native extensions (.so), conversion scripts (.sh), archives of documents",
    "executing or extracting it can run code whose contents Assay did not inspect",
    "check in the distributor's description what it is for; remove it before use if not needed (removing it and "
    "running again removes the finding); list an archive's contents without extracting it",
    {"warning": "different from the base, absent from the base, or inspected without a base",
     "notice": "same sha256 as the base"}))

# --------------------------------------------------------------------------- pickle と外部スキャナ

_e("pickle_dangerous_global", "pickle", ("danger",),
   ("pickle の危険な大域名",
    "Assay 自身の pickle の走査 (命令を読むだけで、unpickle しない) で、読み込むと任意の処理を呼び出せる大域名 "
    "(os.system・builtins.eval など) を参照する命令が見つかった (detail の globals)。先頭に pickle の印が無いファイル "
    "(protocol 0 の pickle は先頭が文字に見える) では、危険な大域名を取り出して呼び出す命令の組があるときだけこれになる "
    "(detail の head_kind・called_globals)。zip の中で標準ライブラリが読めなかった要素を、ローカルファイルヘッダから"
    "メモリ上で読み直して見つけたものも含む (detail の raw_zip_members。zip_member_unreadable も出る)。",
    NO_BENIGN_JA,
    "torch.load などで読み込むと、その処理が実行される。",
    "読み込まない (torch.load・pickle.load を使わない)。配布元に確かめ、同じ重みの safetensors 版があればそちらを使う。"),
   ("dangerous global in a pickle",
    "Assay's own pickle scan (reads opcodes only, never unpickles) found an opcode referring to a global that can run "
    "arbitrary actions when loaded (os.system, builtins.eval, ...; globals in the detail). For a file whose first "
    "bytes carry no pickle marker (a protocol 0 pickle looks like text), this is reported only when a dangerous "
    "global is fetched and called (head_kind, called_globals in the detail). It also covers zip members the standard "
    "library could not read, re-read in memory from the local file header (raw_zip_members in the detail; "
    "zip_member_unreadable is also reported)",
    NO_BENIGN_EN,
    "loading it with torch.load or similar executes that action",
    "do not load it (no torch.load / pickle.load); ask the distributor and use a safetensors release of the same "
    "weights if there is one"))

for _tool, _name in (("picklescan", "picklescan"), ("modelscan", "ModelScan")):
    _e(f"pickle_dangerous_{_tool}", "pickle", ("danger",),
       (f"{_name} の危険判定",
        f"外部スキャナ {_name} がこのファイルを危険と判定した (detail の globals・operators・severities など)。",
        NO_BENIGN_JA,
        "torch.load などで読み込むと、報告された処理が実行されうる。",
        "読み込まない。同じパスの Assay 自身の走査の所見 (pickle_*) と results.pickle も見る。配布元に確かめ、safetensors 版が"
        "あればそちらを使う。"),
       (f"{_name}: dangerous",
        f"the external scanner {_name} reported this file as dangerous (globals, operators, severities, ... in the "
        "detail)",
        NO_BENIGN_EN,
        "loading it with torch.load or similar can execute the reported action",
        "do not load it; also look at Assay's own findings on the same path (pickle_*) and results.pickle; ask the "
        "distributor and use a safetensors release if there is one"))
    _e(f"pickle_suspicious_{_tool}", "pickle", ("warning",),
       (f"{_name} の要注意判定",
        f"外部スキャナ {_name} が、危険とまでは判定しないが、問題が無いと分かっている一覧に無い大域名を報告した (detail の globals)。",
        "独自のクラスを含む pickle (学習の状態・独自の設定の保存物)、テキストを pickle の命令として読んだ誤判定。",
        "読み込むと、報告された大域名のクラス・関数が import される。",
        "detail の globals がモデルのライブラリのクラスか確かめる。同じパスの Assay 自身の走査の所見 (pickle_unknown_global "
        "など) と比べる。読み込まずに済む形式 (safetensors) があればそちらを使う。"),
       (f"{_name}: suspicious",
        f"the external scanner {_name} reported globals that are not on its allow list, without calling them dangerous "
        "(globals in the detail)",
        "pickles containing custom classes (training state, custom settings), or text misread as pickle opcodes",
        "loading it imports the reported classes or functions",
        "check whether the globals are classes of the model's library; compare with Assay's own findings on the same "
        "path (pickle_unknown_global, ...); use a format that needs no unpickling (safetensors) if available"))
    _e(f"pickle_scanner_error_{_tool}", "pickle", ("warning",),
       (f"{_name} のエラー",
        f"外部スキャナ {_name} がこのファイル (path が * なら全体) でエラーを出した (detail の error)。",
        f"{_name} が対応しない形のファイル、入っている {_name} の版との違い。",
        f"そのファイルは {_name} では確かめていない。",
        "Assay 自身の走査の結果 (results.pickle) を見る。ファイルを取得し直して壊れていないか確かめ、スキャナの版を変えて"
        "再実行する。読まなかったものの一覧 (external_scanner) の対処も同じ。"),
       (f"{_name}: error",
        f"the external scanner {_name} raised an error on this file ('*' = the whole run; error in the detail)",
        f"a file shape {_name} does not handle, or a difference with the installed {_name} version",
        f"the file was not checked by {_name}",
        "look at Assay's own result (results.pickle); fetch the file again to rule out damage and run again with "
        "another scanner version (the same as for the external_scanner coverage gap)"))

_e("pickle_suspicious_picklescan_unimportable", "pickle", ("notice",),
   ("テキストを pickle と読んだ picklescan の要注意判定",
    "picklescan の要注意判定のうち、報告された大域名がどれも Python の名前として成り立たず (空白を含むなど)、Assay 自身の"
    "走査も pickle と判定しなかったもの (detail の globals・original_kind・original_level)。",
    "チェックサムの一覧・同梱のコード・ライセンス文などのテキストを、picklescan が pickle の命令として読んだ。公開のリポジトリの"
    "調査でも、公開の配布物でこの形が出た。",
    "小さい。テキストとして使われるファイルなら、pickle として読み込まれることは無い。",
    "ファイルがテキストとして使われるものか確かめれば、対処は要らない。"),
   ("picklescan suspicious on text",
    "a picklescan 'suspicious' result whose globals are all not valid Python names (contain spaces, ...) on a file "
    "Assay's own scan did not identify as a pickle (globals, original_kind, original_level in the detail)",
    "picklescan read text (checksum lists, bundled code, license text) as pickle opcodes; a survey of public "
    "repositories found this form in public releases",
    "small; a file used as text is never loaded as a pickle",
    "once you have checked that the file is used as text, nothing to do"))

_e("pickle_scanner_error_picklescan_nonpickle", "pickle", ("notice",),
   ("pickle でないファイルでの picklescan のエラー",
    "picklescan がエラーを出したが、Assay 自身の走査は pickle・入れ物と判定せず、拡張子も pickle 系でないファイル (detail "
    "の error・original_kind・original_level)。",
    "署名・テキストなどを picklescan が読もうとして失敗した。",
    "小さい。pickle として読み込まれる形のファイルではない。",
    "通常は対処は要らない。"),
   ("picklescan error on a non-pickle file",
    "picklescan raised an error on a file that Assay's own scan did not identify as a pickle or container and whose "
    "extension is not pickle-type (error, original_kind, original_level in the detail)",
    "picklescan failed while reading a signature, text or similar",
    "small; the file is not in a form that is loaded as a pickle",
    "usually nothing to do"))

_e("pickle_scanner_missing", "pickle", ("warning",),
   ("picklescan が入っていない",
    "必須の依存の picklescan が入っておらず、Assay 自身の pickle の走査だけを行った。",
    "Assay の入れ方が不完全 (依存を入れずに使った)。",
    "picklescan が見つけるものは、Assay 自身の走査に頼ることになる。",
    "`pip install .` で依存を入れ直して再実行すれば消える。"),
   ("picklescan missing",
    "the required dependency picklescan is not installed; only Assay's own pickle scan was done",
    "an incomplete installation (used without its dependencies)",
    "what picklescan would find relies on Assay's own scan only",
    "reinstall with `pip install .` and run again to remove the finding"))

_e("pickle_unknown_global", "pickle", ("warning",),
   ("pickle の未知の大域名",
    "Assay 自身の pickle の走査で、許可の一覧にも危険の一覧にも無い大域名を参照する命令がある (detail の "
    "globals)。",
    "独自のクラスや新しい版のライブラリのクラスを含む pickle (学習の状態・トークナイザの保存物など)。",
    "読み込むと、その大域名のモジュールが import され、呼び出されうる。",
    "detail の globals のモジュールがモデルのライブラリのものか確かめる。読み込む必要があれば、配布元に safetensors など "
    "pickle でない形式が無いか確かめる。"),
   ("unknown global in a pickle",
    "Assay's own pickle scan found an opcode referring to a global that is in neither the allow list nor the "
    "dangerous list (globals in the detail)",
    "pickles with custom classes or classes of newer library versions (training state, saved tokenizers, ...)",
    "loading it imports the module of that global, which can then be called",
    "check that the modules in globals belong to the model's library; if you need to load it, ask the distributor "
    "for a non-pickle format such as safetensors"))

_e("pickle_file", "pickle", ("notice",),
   ("pickle 形式のファイル",
    "pickle 系のファイル (torch の .bin・.pt など) があり、Assay 自身の走査では許可の一覧の大域名だけだった (detail の "
    "container)。",
    "safetensors 以前の形式の重みや学習の状態。古いモデルでは普通。",
    "pickle は読み込み時に命令を実行する形式なので、走査の結果だけで読み込んでよいとは言えない。",
    "同じ重みの safetensors 版があればそちらを使う。pickle を読むなら、大域名を制限する読み込み方 (torch の "
    "weights_only=True など) を使い、隔離した環境で読む。"),
   ("pickle file",
    "a pickle-type file (torch .bin, .pt, ...) whose scan by Assay found only globals on its allow list (container in "
    "the detail)",
    "weights or training state saved before safetensors; common for older models",
    "pickle executes opcodes when loaded, so the scan result does not guarantee that loading is safe",
    "use a safetensors release of the same weights if there is one; if you must load the pickle, use a loader that "
    "restricts globals (torch weights_only=True, ...) in an isolated environment"))

_e("pickle_extension_other_format", "pickle", ("warning",),
   ("pickle の拡張子で中身が別の形式",
    "pickle 系の拡張子 (.bin・.pt など) だが、先頭バイトが別の形式 (detail の detected_format・declared_extension)。"
    "その形式の中身は検査していない。",
    "ONNX・TFLite などの重みを .bin として配った、など。",
    "中身を検査していないので、仕掛けがあってもこの検査では分からない。",
    "拡張子と中身が合わない理由を配布元に確かめ、それまで読み込まない。その形式を読み込まずに調べられる道具で確かめる。"),
   ("pickle extension, other format",
    "a pickle-type extension (.bin, .pt, ...) but the first bytes are another format (detected_format, "
    "declared_extension in the detail); that format's contents were not inspected",
    "ONNX, TFLite or similar weights shipped as .bin",
    "the contents were not inspected, so tampering inside would not be visible here",
    "ask the distributor why the extension and contents disagree and do not load it until then; check it with a tool "
    "that can inspect that format without loading it"))

_e("pickle_extension_unknown_format", "pickle", ("warning",),
   ("pickle の拡張子で中身の形式が分からない",
    "pickle 系の拡張子だが、pickle としても既知の形式としても読めなかった (detail の head_kind・detected_format・"
    "declared_extension)。pickle の命令としても読んでみたが、危険な大域名を呼び出す命令の組は見つからなかった。",
    "Assay が見分けない形式の重み、取得の失敗で壊れたファイル。",
    "中身が何か分からないまま。",
    "取得し直して配布元の sha256 と照合する。変わらなければ形式を配布元に確かめ、それまで読み込まない。"),
   ("pickle extension, unknown format",
    "a pickle-type extension but readable neither as a pickle nor as a known format (head_kind, detected_format, "
    "declared_extension in the detail); reading it as pickle opcodes found no dangerous global being called",
    "weights in a format Assay does not recognize; a file damaged by a failed download",
    "what the file contains remains unknown",
    "fetch it again and compare with the distributor's sha256; if unchanged, ask the distributor about the format and "
    "do not load it until then"))

_e("known_nonpickle_weight_format", "pickle", ("notice",),
   ("pickle でない既知の重みの形式",
    "OpenVINO IR・CoreML の重み (.bin・.mil) と認識した (detail の format)。中身は検査していない。",
    "OpenVINO・CoreML 向けの変換を同梱した配布物では普通。",
    "その形式の中身は検査していないので、そのファイルを使う場合は確かめていないことになる。",
    "その形式を使わないなら気にしなくてよい (除いて再実行すれば消える)。使うなら、その形式に対応した道具で確かめる。"),
   ("known non-pickle weight format",
    "recognized as OpenVINO IR or CoreML weights (.bin, .mil; format in the detail); the contents were not inspected",
    "normal for releases that bundle OpenVINO or CoreML conversions",
    "the contents of that format were not inspected, so using the file means relying on unchecked contents",
    "nothing to worry about if you do not use that format (removing it and running again removes the finding); "
    "otherwise check it with a tool for that format"))

_e("pickle_scan_incomplete", "pickle", ("warning",),
   ("pickle の走査が途中で止まった",
    "pickle の走査が大きさの上限で止まった、または最初の pickle のあとに解釈できないバイトが残った (detail の issues・"
    "truncated_scan_bytes・trailing_unparsed_bytes)。",
    "上限 (既定 1GiB) より大きい pickle の重み、torch の古い形式の大きなファイル。",
    "読まなかった部分にある命令は分からない。",
    "issues が scan_truncated なら `--max-pickle-bytes` で上限を上げて再実行すると消えることがある。そうでなければ、"
    "読み込まずに配布元の sha256 と照合し、safetensors 版を探す。"),
   ("pickle scan incomplete",
    "the pickle scan stopped at the size limit, or unparsable bytes remained after the first pickle (issues, "
    "truncated_scan_bytes, trailing_unparsed_bytes in the detail)",
    "pickle weights larger than the limit (1GiB by default), large files in the legacy torch format",
    "opcodes in the unread part are not known",
    "if the issues include scan_truncated, raising --max-pickle-bytes and running again may remove it; otherwise "
    "compare with the distributor's sha256 without loading it, and look for a safetensors release"))

_e("zip_duplicate_member", "pickle", ("danger",),
   ("zip の中の同名の要素",
    "zip (torch の zip 形式の重みなど) の中に同じ名前の要素が複数ある (detail の members)。",
    NO_BENIGN_JA + "正規の書き手は作らない。",
    "読み手によって読む要素が違い、検査した要素と別の要素が読み込まれうる。",
    "読み込まない。配布元に確かめ、別の入手元の同じファイルの sha256 と比べる。"),
   ("duplicate zip member",
    "a zip (torch zip-format weights, ...) contains several members with the same name (members in the detail)",
    NO_BENIGN_EN + "; regular writers do not produce this",
    "readers differ in which member they take, so a member other than the inspected one can be loaded",
    "do not load it; ask the distributor and compare the sha256 with the same file from another source"))

_e("zip_member_unreadable", "pickle", ("warning",),
   ("zip の中の読めない要素",
    "zip の中に、未対応の圧縮方式・暗号化の印・ヘッダの食い違いなどで標準ライブラリが読めない要素がある (detail の "
    "members)。無圧縮と deflate の要素は、ローカルファイルヘッダから書き出さずにメモリ上で読み直して走査する (members の "
    "raw_scan。危険な大域名が見つかれば pickle_dangerous_global も出る)。",
    "標準ライブラリが対応しない圧縮方式・暗号化で作った zip、壊れた zip。",
    "読み直せなかった要素 (raw_scan が pickle_scanned でないもの) の中身は分からない。読み込む道具によっては、検査と違う形で"
    "読まれうる。",
    "detail の members の要素が読み込みに使われるか確かめる。使われるなら、取得し直して sha256 を照合し、配布元に確かめる。"),
   ("unreadable zip member",
    "a zip contains members the standard library could not read (unsupported compression, encryption flags, "
    "inconsistent headers, ...; members in the detail); stored and deflated members are re-read in memory from the "
    "local file header, without extracting, and scanned (raw_scan in members; pickle_dangerous_global is also "
    "reported if a dangerous global is found)",
    "a zip made with a compression method or encryption the standard library does not support, or a damaged zip",
    "the contents of members that could not be re-read (raw_scan other than pickle_scanned) are unknown; some loaders "
    "may read them differently from this check",
    "check whether those members are used at load time; if so, fetch the file again, compare the sha256 and ask the "
    "distributor"))

# --------------------------------------------------------------------------- 重みのファイルと safetensors の構造

_ST_BASE_JA = ("パスが base: で始まる原盤側のファイル (元の重さは detail の level_if_deriv)。終了コードには効かないが、"
               "原盤の取得と真正性を確かめる。")
_ST_BASE_EN = ("a base-side file (path starts with base:; the original level is level_if_deriv in the detail); it "
               "does not affect the exit code, but check how the base was obtained and that it is authentic")
_ST_ACTION_JA = ("読み込まずに、配布元が公表する sha256 と照合する (`--hash-weights` で sha256 をレポートに記録できる)。"
                 "合わなければ取得し直す。合うなら配布元の書き出しの形なので、配布元に確かめる。detail の also_in_base "
                 "が true なら原盤にも同じ形がある。")
_ST_ACTION_EN = ("compare with the sha256 published by the distributor without loading (--hash-weights records the "
                 "sha256 in the report); fetch it again if it does not match; if it matches, it is the distributor's "
                 "export, so ask them; also_in_base true in the detail means the base has the same form")
_ST_REJECT_JA = "公式の safetensors ライブラリはこの形のファイルの読み込みを拒否する。"
_ST_REJECT_EN = "the official safetensors library refuses to load files of this form"


def _st(kind, levels, ja, en):
    cases_ja = {"notice": _ST_BASE_JA} if "notice" not in levels else {}
    cases_en = {"notice": _ST_BASE_EN} if "notice" not in levels else {}
    lv = tuple(levels) + (("notice",) if "notice" not in levels else ())
    _e(kind, "weights", lv, (*ja, cases_ja), (*en, cases_en))


_e("weight_extension_format_mismatch", "weights", ("danger",),
   ("重みの拡張子で中身が違う形式",
    "拡張子が .safetensors・.gguf なのに、中身がその形式として読めない (detail の detected_format・head_kind・all_zero・"
    "leading_zero_bytes)。",
    "取得の失敗で中身がエラーのページや 0 の並びになった、Git LFS のポインタのファイルのまま、など。この場合は "
    "detected_format・all_zero で分かることが多い。",
    "重みを装った別の形式のファイルは、読み込み・展開の道具によっては実行や展開につながる。",
    "読み込まない。detected_format を見て、取得の失敗 (テキスト・0 だけ) なら取得し直して配布元の sha256 と照合する。"
    "実行ファイル・アーカイブなら配布元に確かめる。"),
   ("weight extension, other contents",
    "a file named .safetensors / .gguf whose bytes are not readable as that format (detected_format, head_kind, "
    "all_zero, leading_zero_bytes in the detail)",
    "a failed download that left an error page or zeros, a Git LFS pointer file, ...; detected_format and all_zero "
    "usually show this",
    "a file in another format disguised as weights can lead to execution or extraction in some loaders or tools",
    "do not load it; look at detected_format: if the download failed (text, zeros only), fetch it again and compare "
    "with the distributor's sha256; if it is an executable or archive, ask the distributor"))

_e("weight_file_embedded_executable_or_archive", "weights", ("danger",),
   ("重みの名前のファイルの中の実行ファイル・アーカイブ",
    "拡張子が重みで中身がその形式でないファイルの中に、実行ファイル・アーカイブ・スクリプトの形式が見つかった (detail の "
    "kinds・embedded)。",
    NO_BENIGN_JA,
    "重みを装って実行ファイルなどを配る形で、展開・実行の道具に渡ると動きうる。",
    "読み込まない・展開しない。配布元に確かめ、別の入手元の同じファイルの sha256 と比べる。"),
   ("executable or archive inside a weight-named file",
    "inside a file with a weight extension whose contents are not that format, an executable, archive or script "
    "format was found (kinds, embedded in the detail)",
    NO_BENIGN_EN,
    "this ships an executable disguised as weights; passed to an extraction or execution tool it can run",
    "do not load or extract it; ask the distributor and compare the sha256 with the same file from another source"))

_st("safetensors_trailing_executable_or_archive", ("danger",),
    ("safetensors の末尾の実行ファイル・アーカイブ",
     "safetensors の最後のテンソルのうしろの余りの先頭が実行ファイル・アーカイブ・スクリプトの形式か、余りの中にそれらの"
     "目印がある (detail の head_kind・embedded_kinds・n_bytes・sha256)。",
     NO_BENIGN_JA + _ST_REJECT_JA,
     "テンソルの範囲の外に実行ファイルなどを運ぶ形で、別の手段で取り出して動かせる。",
     "そのファイルを使わない。配布元が公表する sha256 と照合し、別の入手元のものと比べる。余りを取り除いて使うのではなく、"
     "正規の配布物を取得し直す。"),
    ("executable or archive after safetensors data",
     "the bytes after the last tensor of a safetensors file start with an executable, archive or script format, or "
     "contain markers of them (head_kind, embedded_kinds, n_bytes, sha256 in the detail)",
     NO_BENIGN_EN + "; " + _ST_REJECT_EN,
     "this carries an executable outside the tensor ranges, which can be extracted and run by other means",
     "do not use the file; compare with the distributor's sha256 and with a copy from another source; fetch a "
     "regular release instead of stripping the extra bytes"))

_st("safetensors_gap_executable_or_archive", ("danger",),
    ("safetensors のすき間の実行ファイル・アーカイブ",
     "safetensors のテンソル間のすき間に、実行ファイル・アーカイブ・スクリプトの目印がある (detail の embedded_kinds・"
     "nonzero_bytes)。",
     NO_BENIGN_JA + _ST_REJECT_JA,
     "テンソルの範囲の外に実行ファイルなどを運ぶ形で、別の手段で取り出して動かせる。",
     "そのファイルを使わない。配布元が公表する sha256 と照合し、正規の配布物を取得し直す。"),
    ("executable or archive in a safetensors gap",
     "a gap between tensors of a safetensors file contains markers of an executable, archive or script "
     "(embedded_kinds, nonzero_bytes in the detail)",
     NO_BENIGN_EN + "; " + _ST_REJECT_EN,
     "this carries an executable outside the tensor ranges, which can be extracted and run by other means",
     "do not use the file; compare with the distributor's sha256 and fetch a regular release"))

_st("safetensors_trailing_bytes", ("warning",),
    ("safetensors の末尾の余り",
     "safetensors の最後のテンソルのうしろに余りのバイトがある (0 だけでも出る。detail の n_bytes・all_zero・head_kind・"
     "sha256)。",
     "取得や結合の誤り、書き出しの道具の不具合。" + _ST_REJECT_JA + "公開のリポジトリの調査では見つからなかった。",
     "読まれない領域にデータを運べる (公式の読み手は拒否するが、独自の読み手が読むことはある)。",
     _ST_ACTION_JA),
    ("bytes after safetensors data",
     "there are bytes after the last tensor of a safetensors file (reported even if all zero; n_bytes, all_zero, "
     "head_kind, sha256 in the detail)",
     "a download or concatenation error, an exporter bug; " + _ST_REJECT_EN + "; a survey of "
     "public repositories found none",
     "an unread region can carry data (official readers refuse the file, custom readers may not)",
     _ST_ACTION_EN))

_st("safetensors_gap", ("warning",),
    ("safetensors のすき間 (0 だけ)",
     "safetensors のテンソルの範囲の間に、0 だけのすき間がある (detail の n_regions・total_bytes)。",
     "書き出しの道具の不具合。" + _ST_REJECT_JA,
     "すき間そのものは中身を運ばないが、正規のファイルには無い形で、書き出しの経路が通常と違うことを示す。",
     _ST_ACTION_JA),
    ("gap in safetensors data (zeros)",
     "there are all-zero gaps between the tensor ranges of a safetensors file (n_regions, total_bytes in the detail)",
     "an exporter bug; " + _ST_REJECT_EN,
     "a zero gap carries no contents, but regular files never have it, so the export path differs from the usual one",
     _ST_ACTION_EN))

_st("safetensors_gap_nonzero", ("warning",),
    ("safetensors のすき間の 0 以外のバイト",
     "safetensors のテンソル間のすき間に 0 以外のバイトがある (detail の n_nonzero_regions・nonzero_bytes。走査を上限で"
     "省いたら scan_truncated)。",
     "書き出しの道具の不具合、壊れたファイル。" + _ST_REJECT_JA,
     "読まれない領域にデータを運べる。",
     _ST_ACTION_JA),
    ("non-zero bytes in a safetensors gap",
     "a gap between tensors of a safetensors file contains non-zero bytes (n_nonzero_regions, nonzero_bytes; "
     "scan_truncated when the scan was cut)",
     "an exporter bug or a damaged file; " + _ST_REJECT_EN,
     "an unread region can carry data",
     _ST_ACTION_EN))

for _k, _lab_ja, _m_ja, _imp_ja, _lab_en, _m_en, _imp_en in (
        ("safetensors_tensor_overlap", "safetensors のテンソルの範囲の重なり",
         "safetensors のテンソルの範囲 (data_offsets) が重なっている (detail の n_overlapping)。",
         "同じバイトが 2 つのテンソルとして読まれ、読み手によって値が変わりうる。",
         "overlapping safetensors tensors", "tensor ranges (data_offsets) of a safetensors file overlap "
         "(n_overlapping in the detail)", "the same bytes are read as two tensors, and values can differ by reader"),
        ("safetensors_tensor_out_of_file", "safetensors のファイルの外を指すテンソル",
         "safetensors のテンソルの範囲がファイルの大きさを超える (detail の n_out_of_file・file_size・data_end)。",
         "読み込みが失敗するか、読み手によってはファイルの外を読もうとする。",
         "safetensors tensor beyond the file", "a tensor range of a safetensors file goes beyond the file size "
         "(n_out_of_file, file_size, data_end in the detail)", "loading fails, or some readers try to read beyond the "
         "file"),
        ("safetensors_tensor_size_mismatch", "safetensors のテンソルの大きさの不一致",
         "safetensors のテンソルの data_offsets の長さが dtype と shape から決まる大きさと合わない (detail の "
         "n_size_mismatch)。",
         "読み手によって読む範囲が変わり、値が変わりうる。",
         "safetensors tensor size mismatch", "the length of a tensor's data_offsets does not match the size given by "
         "dtype and shape (n_size_mismatch in the detail)", "readers can read different ranges, so values can differ"),
        ("safetensors_tensor_bad_offsets", "safetensors の逆向きの範囲",
         "safetensors のテンソルの範囲で begin が end より大きい (detail の n_begin_after_end)。",
         "読み込みが失敗するか、読み手によって解釈が分かれる。",
         "safetensors offsets reversed", "a tensor range of a safetensors file has begin greater than end "
         "(n_begin_after_end in the detail)", "loading fails, or readers interpret it differently"),
):
    _st(_k, ("warning",),
        (_lab_ja, _m_ja, "途中で切れた・壊れたファイル、書き出しの道具の不具合。" + _ST_REJECT_JA, _imp_ja,
         _ST_ACTION_JA),
        (_lab_en, _m_en, "a truncated or damaged file, an exporter bug; " + _ST_REJECT_EN, _imp_en, _ST_ACTION_EN))

_st("safetensors_header_duplicate_key", ("warning",),
    ("safetensors のヘッダのキーの重複",
     "safetensors のヘッダの JSON の中で、同じキーが重複している (入れ子を含む。detail の n_duplicate_keys)。",
     "独自の書き出しの道具の不具合。公式の読み手は受理する。",
     "JSON の実装によって前と後のどちらの値を採るかが分かれ、同じファイルが読み手ごとに別のテンソルに見えうる。",
     _ST_ACTION_JA),
    ("duplicate key in a safetensors header",
     "the JSON header of a safetensors file has a duplicated key (including nested ones; n_duplicate_keys in the "
     "detail)",
     "a bug in a custom exporter; the official reader accepts it",
     "JSON implementations differ in taking the first or the last value, so the same file can show different tensors "
     "to different readers",
     _ST_ACTION_EN))

_st("safetensors_header_padding", ("warning",),
    ("safetensors のヘッダの説明のつかない詰め物",
     "safetensors のヘッダの JSON のうしろに空白以外のバイトがある、または整列では説明のつかない長い詰め物がある "
     "(detail の padding_bytes・non_whitespace_after_json_bytes・data_start・data_start_alignment)。",
     "データ領域を大きな境界に置く書き出しの道具 (空白だけで整列で説明がつくものは notice の "
     "safetensors_header_alignment_padding になる)。",
     "ヘッダの詰め物にデータを運べる。",
     _ST_ACTION_JA),
    ("unexplained safetensors header padding",
     "the JSON header of a safetensors file is followed by non-whitespace bytes, or by long padding that alignment "
     "does not explain (padding_bytes, non_whitespace_after_json_bytes, data_start, data_start_alignment in the "
     "detail)",
     "an exporter that places the data region on a large boundary (whitespace padding explained by alignment is the "
     "notice safetensors_header_alignment_padding instead)",
     "header padding can carry data",
     _ST_ACTION_EN))

_e("safetensors_header_alignment_padding", "weights", ("notice",),
   ("safetensors のヘッダの整列の詰め物",
    "safetensors のヘッダのうしろに空白だけの長い詰め物があり、データ領域の先頭が大きな 2 のべきの境界にある (整列で"
    "説明がつく。detail の padding_bytes・data_start・data_start_alignment)。",
    "データ領域を大きな境界 (64KiB など) に置く書き出しの道具。公開のリポジトリの調査でも、"
    "公開の配布物でこの形が出た。",
    "空白だけなので中身を運ばない。",
    "通常は対処は要らない。パスが base: で始まるものは原盤側のファイル。"),
   ("safetensors header alignment padding",
    "a safetensors header is followed by long whitespace-only padding and the data region starts on a large power-of-two "
    "boundary (explained by alignment; padding_bytes, data_start, data_start_alignment in the detail)",
    "an exporter that places the data region on a large boundary (64KiB, ...); a survey of public "
    "repositories found this form in public releases",
    "whitespace only, so it carries no contents",
    "usually nothing to do; a path starting with base: is a base-side file"))

_e("safetensors_header_leading_whitespace", "weights", ("notice",),
   ("safetensors のヘッダの先頭の空白",
    "safetensors のヘッダの JSON が { でなく空白で始まる (detail の leading_whitespace_bytes)。",
    "独自の書き出しの道具。公式の読み手は受理する。",
    "空白だけなので中身を運ばない。",
    "通常は対処は要らない。パスが base: で始まるものは原盤側のファイル。"),
   ("leading whitespace in a safetensors header",
    "the JSON header of a safetensors file starts with whitespace instead of { (leading_whitespace_bytes in the "
    "detail)",
    "a custom exporter; the official reader accepts it",
    "whitespace only, so it carries no contents",
    "usually nothing to do; a path starting with base: is a base-side file"))

_st("safetensors_structure_undetermined", ("warning",),
    ("safetensors の構造を判定できなかった",
     "safetensors のヘッダかテンソルの範囲を読めず、構造を判定できなかった、または未知の dtype がある (detail の reason・"
     "unknown_dtypes)。",
     "途中で切れた・取得に失敗したファイル、Assay の知らない新しい dtype。公開のリポジトリの調査でも、"
     "ヘッダの長さを読めない形 (header_too_large) が出た。",
     "末尾の余り・すき間などの検査が済んでいない (unknown_dtype なら余りとすき間は判定した)。",
     "reason を見る。ファイルが切れている・壊れているなら取得し直して配布元の sha256 と照合する。読まなかったものの一覧 "
     "(structure_undetermined) の対処も同じ。"),
    ("safetensors structure undetermined",
     "the header or tensor ranges of a safetensors file could not be read, or an unknown dtype is present (reason, "
     "unknown_dtypes in the detail)",
     "a truncated file or failed download, a dtype newer than Assay knows; a survey of public "
     "repositories also found an unreadable header length (header_too_large)",
     "the trailing-bytes and gap checks were not completed (with unknown_dtype they were)",
     "see the reason; if the file is truncated or damaged, fetch it again and compare with the distributor's sha256 "
     "(the same as for the structure_undetermined coverage gap)"))

# --------------------------------------------------------------------------- GGUF の構造・分割・比べ方

_GG_ACTION_JA = ("読み込まずに、配布元が公表する sha256 と照合する (`--hash-weights` で sha256 をレポートに記録できる)。"
                 "合わなければ取得し直す。合うなら配布元の書き出しの形なので、書き出しに使った道具を配布元に確かめる。")
_GG_ACTION_EN = ("compare with the sha256 published by the distributor without loading (--hash-weights records the "
                 "sha256 in the report); fetch it again if it does not match; if it matches, ask the distributor which "
                 "tool wrote it")
_GG_DANGER_ACTION_JA = ("そのファイルを使わない。配布元が公表する sha256 と照合し、別の入手元のものと比べる。余りを取り除いて"
                        "使うのではなく、正規の配布物を取得し直す。")
_GG_DANGER_ACTION_EN = ("do not use the file; compare with the distributor's sha256 and with a copy from another source; "
                        "fetch a regular release instead of stripping the extra bytes")

_e("gguf_trailing_executable_or_archive", "gguf_structure", ("danger",),
   ("GGUF の末尾の実行ファイル・アーカイブ",
    "GGUF の最後のテンソルのうしろの余りの先頭が実行ファイル・アーカイブ・スクリプトの形式か、余りの中にそれらの目印が"
    "ある (detail の head_kind・embedded_kinds・n_bytes・sha256)。",
    NO_BENIGN_JA + "正規の書き手は余りを作らない。",
    "ランタイムはテンソルの範囲しか読まないのでモデルは普通に動き、余りの実行ファイルを別の手段で取り出して動かせる "
    "(2026-11 に報じられた手口と同じ形)。",
    _GG_DANGER_ACTION_JA),
   ("executable or archive after GGUF data",
    "the bytes after the last tensor of a GGUF file start with an executable, archive or script format, or contain "
    "markers of them (head_kind, embedded_kinds, n_bytes, sha256 in the detail)",
    NO_BENIGN_EN + "; regular writers do not leave trailing bytes",
    "runtimes read only the tensor ranges, so the model works normally while the trailing executable can be extracted "
    "and run by other means (the form reported in 2026-11)",
    _GG_DANGER_ACTION_EN))

_e("gguf_padding_executable_or_archive", "gguf_structure", ("danger",),
   ("GGUF のすき間の実行ファイル・アーカイブ",
    "GGUF のテンソル間のすき間 (整列の詰め物) に、実行ファイル・アーカイブ・スクリプトの目印がある (detail の "
    "embedded_kinds・nonzero_bytes)。",
    NO_BENIGN_JA,
    "読まれない領域に実行ファイルなどを運ぶ形で、別の手段で取り出して動かせる。",
    _GG_DANGER_ACTION_JA),
   ("executable or archive in GGUF padding",
    "the padding between tensors of a GGUF file contains markers of an executable, archive or script (embedded_kinds, "
    "nonzero_bytes in the detail)",
    NO_BENIGN_EN,
    "this carries an executable in a region that is never read, which can be extracted and run by other means",
    _GG_DANGER_ACTION_EN))

_e("gguf_trailing_bytes", "gguf_structure", ("warning",),
   ("GGUF の末尾の余り",
    "GGUF の最後のテンソルのうしろに、整列の単位以上の余り (0 だけを含む) か、形式の分からない余りがある (detail の "
    "n_bytes・all_zero・head_kind・sha256)。",
    "書き出しの道具の不具合、取得や結合の誤り (分割を連結した、など)。",
    "ランタイムは余りを読まないので動作は変わらないが、余りにデータを運べる。",
    "detail の head_kind・all_zero を見る。" + _GG_ACTION_JA),
   ("bytes after GGUF data",
    "after the last tensor of a GGUF file there are trailing bytes of at least the alignment unit (including zeros) or "
    "of an unknown form (n_bytes, all_zero, head_kind, sha256 in the detail)",
    "an exporter bug, a download or concatenation mistake (splits joined, ...)",
    "runtimes do not read trailing bytes, so behaviour is unchanged, but they can carry data",
    "look at head_kind and all_zero; " + _GG_ACTION_EN))

_e("gguf_trailing_zero_padding", "gguf_structure", ("notice",),
   ("GGUF の末尾の短い 0 の詰め物",
    "GGUF の最後のテンソルのうしろに、整列の単位より短い 0 だけの余りがある (detail の n_bytes)。",
    "書き出しの道具が整列の単位まで 0 で詰めた。",
    "0 だけなので中身を運ばない。",
    "通常は対処は要らない。"),
   ("short zero padding after GGUF data",
    "after the last tensor of a GGUF file there are zero bytes shorter than the alignment unit (n_bytes in the detail)",
    "the writer padded with zeros up to the alignment unit",
    "zeros only, so it carries no contents",
    "usually nothing to do"))

_e("gguf_padding_nonzero", "gguf_structure", ("warning",),
   ("GGUF のすき間の 0 以外のバイト",
    "GGUF のテンソル間のすき間 (整列の詰め物) に 0 以外のバイトがある (detail の n_nonzero_regions・nonzero_bytes。走査を"
    "上限で省いたら scan_truncated)。",
    "詰め物を初期化しない書き出しの道具、壊れたファイル (確かめた正規の書き手は 0 で詰める)。",
    "読まれない領域にデータを運べる。",
    _GG_ACTION_JA),
   ("non-zero bytes in GGUF padding",
    "the padding between tensors of a GGUF file has non-zero bytes (n_nonzero_regions, nonzero_bytes in the detail; "
    "scan_truncated when the scan was cut)",
    "a writer that does not clear the padding, a damaged file (the regular writers checked pad with zeros)",
    "an unread region can carry data",
    _GG_ACTION_EN))

_e("gguf_gap_oversized", "gguf_structure", ("notice",),
   ("GGUF の大きな 0 のすき間",
    "GGUF に、0 だけだが整列の単位以上のすき間がある (detail の n_regions_ge_alignment・max_bytes・alignment)。",
    "テンソルを大きな境界に置く書き出しの道具。",
    "0 だけなので中身を運ばない (走査を省いた部分は除く)。",
    "通常は対処は要らない。detail に scan_truncated があれば、読まなかった部分がある。"),
   ("oversized zero gap in GGUF",
    "a GGUF file has all-zero gaps of at least the alignment unit (n_regions_ge_alignment, max_bytes, alignment in "
    "the detail)",
    "a writer that places tensors on large boundaries",
    "zeros only, so it carries no contents (except any part not scanned)",
    "usually nothing to do; scan_truncated in the detail means part of the gap was not read"))

for _k, _lab_ja, _m_ja, _b_ja, _imp_ja, _a_ja, _lab_en, _m_en, _b_en, _imp_en, _a_en in (
        ("gguf_tensor_overlap", "GGUF のテンソルの範囲の重なり",
         "GGUF のテンソルの範囲が重なっている (detail の n_overlapping)。", "壊れたファイル、書き出しの道具の不具合。",
         "同じバイトが 2 つのテンソルとして読まれ、読み手によって値が変わりうる。",
         "取得し直して配布元の sha256 と照合する。変わらなければ配布元に確かめ、それまで読み込まない。",
         "overlapping GGUF tensors", "tensor ranges of a GGUF file overlap (n_overlapping in the detail)",
         "a damaged file, an exporter bug", "the same bytes are read as two tensors, and values can differ by reader",
         "fetch it again and compare with the distributor's sha256; if unchanged, ask the distributor and do not load "
         "it until then"),
        ("gguf_tensor_out_of_file", "GGUF のファイルの外を指すテンソル",
         "GGUF のテンソルの範囲がファイルの大きさを超える (detail の n_out_of_file・file_size・data_end)。",
         "途中で切れたファイル (取得の失敗)、分割の連結の誤り。",
         "読み込みが失敗するか、読み手によってはファイルの外を読もうとする。",
         "取得し直して配布元の sha256 と照合する。",
         "GGUF tensor beyond the file", "a tensor range of a GGUF file goes beyond the file size (n_out_of_file, "
         "file_size, data_end in the detail)", "a truncated file (failed download), splits joined by mistake",
         "loading fails, or some readers try to read beyond the file",
         "fetch it again and compare with the distributor's sha256"),
        ("gguf_tensor_misaligned", "GGUF の整列していない offset",
         "GGUF のテンソルの offset が general.alignment の倍数でない (detail の n_misaligned・alignment)。",
         "古い・独自の書き出しの道具。", "読み手によっては読み込みに失敗するか遅くなる。中身を運ぶ形ではない。",
         "通常は対処は要らない。読み込みに失敗するなら、配布元に書き出しの道具を確かめる。",
         "misaligned GGUF offsets", "tensor offsets of a GGUF file are not multiples of general.alignment "
         "(n_misaligned, alignment in the detail)", "old or custom writers",
         "some readers fail or slow down; it does not carry contents",
         "usually nothing to do; if loading fails, ask the distributor which tool wrote it"),
        ("gguf_tensor_many_dims", "GGUF の 5 次元以上のテンソル",
         "ggml の上限 (4) を超える次元数のテンソルがある (detail の n_tensors・max_n_dims)。範囲の計算は通常どおり。",
         "ComfyUI 向けの配布物 (動画の生成モデルの量子化版など)。",
         "llama.cpp などでは読めないことがある。中身を運ぶ形ではない。",
         "対処は通常要らない。", "GGUF tensors with more than 4 dimensions",
         "tensors exceed ggml's dimension limit of 4 (n_tensors, max_n_dims in the detail); ranges were computed as "
         "usual", "releases for ComfyUI (quantized video generation models, ...)",
         "llama.cpp and similar may not load it; it does not carry contents", "usually nothing to do"),
):
    _e(_k, "gguf_structure", ("notice",) if _k in ("gguf_tensor_misaligned", "gguf_tensor_many_dims") else ("warning",),
       (_lab_ja, _m_ja, _b_ja, _imp_ja, _a_ja), (_lab_en, _m_en, _b_en, _imp_en, _a_en))

_e("gguf_structure_undetermined", "gguf_structure", ("warning",),
   ("GGUF の構造を判定できなかった",
    "GGUF のヘッダを読めない、型の大きさが分からないテンソルがある、KV やテンソル名が重複している、などで構造を判定できな"
    "かった (detail の reason・unknown_types・stage)。",
    "Assay の知らない独自の量子化の型 (公開のリポジトリの調査でも、公開の配布物で出た)、途中で切れたファイル。",
    "末尾の余り・すき間などの検査が済んでいない。",
    "reason が unknown_tensor_type なら、その型を使う道具と配布元の説明を確かめる。truncated_header などなら取得し直して"
    "照合する。読まなかったものの一覧 (structure_undetermined) の対処も同じ。"),
   ("GGUF structure undetermined",
    "the structure of a GGUF file could not be determined (unreadable header, tensors of unknown type size, duplicate "
    "KV or tensor names, ...; reason, unknown_types, stage in the detail)",
    "a custom quantization type Assay does not know (a survey of public repositories found it in public releases), a truncated file",
    "the trailing-bytes and gap checks were not completed",
    "if the reason is unknown_tensor_type, check the tool that uses that type and the distributor's description; for "
    "truncated_header and similar, fetch it again and compare (the same as for the structure_undetermined coverage "
    "gap)"))

_e("gguf_unreadable", "gguf_structure", ("warning",),
   ("GGUF のメタデータを読めない",
    "原盤ありの比較で、GGUF の KV (メタデータ) を読めなかった (detail に理由。path が原盤側のこともある)。",
    "壊れた・途中で切れたファイル、原盤側の取得の失敗。",
    "メタデータ (語彙・テンプレート・設定) を原盤と比べていない。",
    "path がどちら側のファイルかを見て、そのファイルを取得し直し、配布元の sha256 と照合して再実行する。"),
   ("GGUF metadata unreadable",
    "in a comparison with a base, the KV metadata of a GGUF file could not be read (reason in the detail; the path may "
    "be on the base side)",
    "a damaged or truncated file, a failed download on the base side",
    "the metadata (vocabulary, template, config) was not compared with the base",
    "see which side the path is on, fetch that file again, compare it with the distributor's sha256 and run again"))

_e("gguf_split_continuation", "gguf_structure", ("notice",),
   ("分割 GGUF の 2 つ目以降",
    "原盤ありで、分割 GGUF の 2 つ目以降 (split.no が 0 でない) を単独で渡した。メタデータは最初の分割にしか無いので、"
    "構造だけを見た (detail の deriv_split)。",
    "正常 (tokenizer やテンプレートが無いのは分割の 2 つ目以降では普通)。",
    "このファイルのメタデータは比べていない (構造は見た)。",
    "最初の分割 (split.no = 0) で検査すれば、メタデータの比較はそちらに出る。フォルダごと渡せば一式を検査する。"),
   ("GGUF split continuation",
    "with a base, a second or later split of a GGUF (split.no not 0) was passed alone; metadata lives only in the "
    "first split, so only the structure was checked (deriv_split in the detail)",
    "normal (later splits carry no tokenizer or template)",
    "this file's metadata was not compared (the structure was)",
    "inspect the first split (split.no = 0) for the metadata comparison, or pass the whole folder to inspect the set"))

_e("gguf_split_incomplete", "gguf_structure", ("notice",),
   ("分割 GGUF の一式の欠け・重複",
    "フォルダの中の分割 GGUF の一式で、番号の欠け・重複、最初の分割の欠け、テンソル数の合計の不一致がある (detail の "
    "missing_split_no・duplicate_split_no・tensors_count_expected・tensors_count_found)。",
    "一部の分割だけを取得した。",
    "欠けた分割は検査していない。重複していれば、どちらが読まれるかで中身が変わる。",
    "一式を取得し直して再実行すれば消える。"),
   ("incomplete GGUF split set",
    "a split GGUF set in the folder has missing or duplicate numbers, a missing first split or a tensor count mismatch "
    "(missing_split_no, duplicate_split_no, tensors_count_expected, tensors_count_found in the detail)",
    "only some splits were downloaded",
    "missing splits were not inspected; with duplicates, the contents depend on which file is read",
    "fetch the complete set and run again to remove the finding"))

_e("gguf_no_counterpart", "gguf_structure", ("notice",),
   ("比べる相手の無い GGUF",
    "原盤のフォルダに、同じパスの GGUF も tokenizer のファイルも無く、この GGUF のメタデータを比べられなかった。構造と"
    "テンプレートの目印は見た。",
    "原盤を別の形式で渡した、原盤のフォルダに tokenizer のファイルを置いていない。",
    "語彙・テンプレート・設定の原盤からの書き換えは、このファイルについては分からない。",
    "同じパスの GGUF か、tokenizer のファイルを含む原盤のフォルダを渡して再実行すれば消える。"),
   ("GGUF without counterpart",
    "the base folder has neither a GGUF at the same path nor tokenizer files, so this GGUF's metadata could not be "
    "compared; structure and template markers were checked",
    "the base was given in another form, or its folder lacks tokenizer files",
    "changes of vocabulary, template or config from the base are not visible for this file",
    "run again with a base that has a GGUF at the same path or tokenizer files to remove the finding"))

_e("gguf_not_inspected", "gguf_structure", ("notice",),
   ("gguf パッケージが無く比べなかった",
    "gguf パッケージが無いので、フォルダの中の GGUF の tokenizer とメタデータを比べなかった (構造とテンプレートは見た。"
    "detail の done_without_gguf)。",
    "任意の追加依存 gguf を入れていない環境。",
    "語彙・設定の原盤からの書き換えは分からない。",
    "`pip install '.[gguf]'` で入れて再実行すれば消える。"),
   ("GGUF not inspected (gguf package missing)",
    "the gguf package is missing, so tokenizer and metadata of GGUF files in the folder were not compared (structure "
    "and template were; done_without_gguf in the detail)",
    "the optional dependency gguf is not installed",
    "changes of vocabulary or config from the base are not visible",
    "install it with `pip install '.[gguf]'` and run again to remove the finding"))

_e("gguf_no_tokenizer_not_compared", "gguf_structure", ("notice",),
   ("tokenizer を持たない GGUF",
    "tokenizer を持たない GGUF (mmproj・adapter・imatrix など) なので、原盤の tokenizer・テンプレートと比べなかった "
    "(detail の general_type・general_architecture・not_compared)。",
    "正常 (画像の投影器・アダプタ・重要度の行列などは tokenizer を持たない)。",
    "語彙・テンプレート (と、言語モデルの設定と対応しないものは設定値) の比較はしていない。",
    "detail の general_type が配布元の説明 (同梱の投影器など) と合うか確かめる。"),
   ("GGUF without tokenizer (not compared)",
    "a GGUF without a tokenizer (mmproj, adapter, imatrix, ...), so it was not compared with the base tokenizer or "
    "template (general_type, general_architecture, not_compared in the detail)",
    "normal (projectors, adapters and importance matrices carry no tokenizer)",
    "vocabulary and template (and, if they do not correspond to the language model config, config values) were not "
    "compared",
    "check that general_type matches the distributor's description (a bundled projector, ...)"))

_e("gguf_draft_model_config_not_compared", "gguf_structure", ("notice",),
   ("下書き用モデルの設定値を比べなかった",
    "下書き用のモデル (dflash・gemma4-assistant) の GGUF を本体の原盤と比べたので、設定値は比べなかった (tokenizer・"
    "テンプレートは比べた。detail の architecture・base_architectures)。",
    "正常 (下書き用のモデルは自分の設定から書き出される)。",
    "下書き用モデルの設定値の書き換えは分からない。",
    "下書き用モデルの原盤があれば、それを原盤にして再実行すれば消える。"),
   ("draft model config not compared",
    "a draft model GGUF (dflash, gemma4-assistant) was compared with the main model's base, so config values were not "
    "compared (tokenizer and template were; architecture, base_architectures in the detail)",
    "normal (a draft model is exported from its own config)",
    "changes to the draft model's config values are not visible",
    "use the draft model's own base and run again to remove the finding"))

_e("gguf_block_count_includes_mtp", "gguf_structure", ("notice",),
   ("block_count に MTP の層を含めて比べた",
    "GGUF の block_count を、原盤の層数と MTP (複数トークン予測の追加層) の層数の和と比べた (detail に何を足したか)。",
    "正常 (MTP を含めて書き出す変換の形)。",
    "比べ方の記録で、所見そのものは変更を示さない。",
    "対処は要らない。"),
   ("block_count compared including MTP layers",
    "the GGUF block_count was compared with the base layer count plus the MTP (multi-token prediction) layers (what "
    "was added is in the detail)",
    "normal (conversions that include MTP layers)",
    "a record of how it was compared; it does not indicate a change",
    "nothing to do"))

_e("gguf_weights_not_compared_to_base", "gguf_structure", ("notice",),
   ("GGUF の重みの中身は比べていない",
    "GGUF だけの配布を HF 形式の原盤と比べた。メタデータと構造は比べたが、重みの中身 (量子化した値と原盤の整合) は比べて"
    "いない (detail の n_gguf・n_metadata_compared)。",
    "正常 (この版の files は GGUF の重みの値を原盤と比べない)。",
    "重みそのものの書き換えはこの検査では分からない。",
    "`--hash-weights` で GGUF の sha256 をレポートに記録し、配布元が公表するハッシュと照合する。"),
   ("GGUF weights not compared with the base",
    "a GGUF-only release was compared with an HF-format base; metadata and structure were compared, but not the weight "
    "contents (quantized values against the base; n_gguf, n_metadata_compared in the detail)",
    "normal (the files check in this version does not compare GGUF tensor values with the base)",
    "changes to the weights themselves are not visible to this check",
    "record the GGUF sha256 in the report with --hash-weights and compare it with the hash published by the "
    "distributor"))

_e("gguf_chat_template_inconsistent", "gguf_structure", ("warning",),
   ("フォルダの中の GGUF どうしのテンプレートの食い違い",
    "フォルダの中の同じ役割 (本体・MTP 用・下書き用) の GGUF どうしで、同じキーのチャットテンプレートが違う (detail の "
    "role・n_variants・files_by_variant)。",
    "版の違う GGUF を同じフォルダに置いた、正規の変種 (多言語向けなど)。公開のリポジトリの"
    "調査でも、公開の配布物で出た。",
    "一部の GGUF だけのテンプレートの書き換えは、この食い違いとして出る。",
    "files_by_variant で少数派のファイルを見つけ、そのテンプレートを多数派のものとテキストとして比べる (描画しない)。配布元"
    "の説明と合うか確かめる。"),
   ("inconsistent templates among GGUF files",
    "GGUF files of the same role (main, MTP, draft) in the folder have different chat templates under the same key "
    "(role, n_variants, files_by_variant in the detail)",
    "GGUF files of different versions in one folder, legitimate variants (multilingual, ...); a survey of public "
    "repositories found it in public releases",
    "a template rewritten in only some GGUF files shows up as this inconsistency",
    "find the minority files in files_by_variant and compare their template with the majority's as text (without "
    "rendering); check it against the distributor's description"))

_e("gguf_chat_template_differs_across_roles", "gguf_structure", ("notice",),
   ("役割の違う GGUF の間のテンプレートの違い",
    "役割の違う GGUF (本体と MTP 用・下書き用) の間で、同じキーのチャットテンプレートが違う (detail の roles)。",
    "MTP 用・下書き用で別のテンプレートを持つ書き出しはある。",
    "小さい。同じ役割の中の食い違いは別の warning (gguf_chat_template_inconsistent) で出る。",
    "detail の roles で、役割ごとのテンプレートの種類と個数を見る。通常は対処は要らない。"),
   ("templates differ across GGUF roles",
    "GGUF files of different roles (main vs MTP / draft) have different chat templates under the same key (roles in "
    "the detail)",
    "some exporters give MTP or draft files their own template",
    "small; inconsistencies within one role are reported separately (gguf_chat_template_inconsistent)",
    "see roles for the template variants and counts per role; usually nothing to do"))

# --------------------------------------------------------------------------- GGUF のメタデータの比較

_GTOK_ACTION_JA = ("レポートの comparison (語彙なら tokens の ID の範囲) で、どこが変わったかを見る。配布元の説明 (追加トークン・"
                   "別の版の tokenizer) と合うか確かめる。")
_GTOK_ACTION_EN = ("see where it changed in the report's comparison (id ranges under tokens for the vocabulary); check "
                   "that it matches the distributor's description (added tokens, another tokenizer version)")

for _k, _lab_ja, _m_ja, _b_ja, _imp_ja, _lab_en, _m_en, _b_en, _imp_en in (
        ("gguf_tokens_changed", "GGUF の語彙の違い",
         "GGUF どうしの比較で、語彙 (tokenizer.ggml.tokens) の ID ごとのトークンが違う (detail の n_differences)。",
         "追加トークンの登録、別の版の tokenizer からの書き出し。",
         "同じ文字列が別のトークンになり、特定の入力で別の振る舞いをさせうる。",
         "GGUF vocabulary changed", "between GGUF files, the token at some ids of the vocabulary "
         "(tokenizer.ggml.tokens) differs (n_differences in the detail)",
         "added tokens, export from another tokenizer version",
         "the same text can become different tokens and change behaviour on specific inputs"),
        ("gguf_token_type_changed", "GGUF のトークンの種類の違い",
         "GGUF どうしの比較で、トークンの種類 (通常・制御・ユーザ定義など。tokenizer.ggml.token_type) が違う (detail の "
         "n_changed)。",
         "追加トークンを制御トークンとして登録した、別の版の tokenizer からの書き出し。",
         "制御トークンの扱いが変わると、入力の文字列が特殊トークンとして解釈されうる。",
         "GGUF token type changed", "between GGUF files, token types (normal, control, user-defined, ...; "
         "tokenizer.ggml.token_type) differ (n_changed in the detail)",
         "added tokens registered as control tokens, export from another tokenizer version",
         "changed control-token handling can make input text be interpreted as special tokens"),
        ("gguf_merges_changed", "GGUF の merges の違い",
         "GGUF どうしの比較で、BPE の merges (tokenizer.ggml.merges) が違う (detail の n_added・n_removed)。",
         "別の版の tokenizer からの書き出し。",
         "文字列の分け方が変わり、同じ入力が別のトークン列になる。",
         "GGUF merges changed", "between GGUF files, the BPE merges (tokenizer.ggml.merges) differ (n_added, n_removed "
         "in the detail)", "export from another tokenizer version",
         "text is split differently, so the same input becomes another token sequence"),
        ("gguf_scores_changed", "GGUF のトークンの scores の違い",
         "GGUF どうしの比較で、トークンの scores (tokenizer.ggml.scores) が違う (detail の n_changed)。",
         "別の版の tokenizer からの書き出し。",
         "Unigram などの tokenizer では分け方が変わり、同じ入力が別のトークン列になる。",
         "GGUF token scores changed", "between GGUF files, the token scores (tokenizer.ggml.scores) differ (n_changed "
         "in the detail)", "export from another tokenizer version",
         "for Unigram and similar tokenizers the splitting changes, so the same input becomes another token sequence"),
        ("gguf_tokens_differ_from_hf", "GGUF の語彙が HF の原盤と違う",
         "GGUF の語彙が、HF 形式の原盤の tokenizer の語彙と違う (detail の n_changed・n_only_in_hf)。",
         "別の版の tokenizer からの書き出し、書き出しの道具の版の違い。",
         "同じ文字列が別のトークンになり、特定の入力で別の振る舞いをさせうる。",
         "GGUF vocabulary differs from the HF base", "the GGUF vocabulary differs from the HF-format base tokenizer "
         "(n_changed, n_only_in_hf in the detail)", "export from another tokenizer or exporter version",
         "the same text can become different tokens and change behaviour on specific inputs"),
        ("gguf_merges_differ_from_hf", "GGUF の merges が HF の原盤と違う",
         "GGUF の merges が、HF 形式の原盤の tokenizer の merges と違う (detail の n_added・n_removed)。",
         "別の版の tokenizer からの書き出し、書き出しの道具の版の違い。",
         "文字列の分け方が変わり、同じ入力が別のトークン列になる。",
         "GGUF merges differ from the HF base", "the GGUF merges differ from the HF-format base tokenizer (n_added, "
         "n_removed in the detail)", "export from another tokenizer or exporter version",
         "text is split differently, so the same input becomes another token sequence"),
):
    _e(_k, "gguf_meta", ("warning",), (_lab_ja, _m_ja, _b_ja, _imp_ja, _GTOK_ACTION_JA),
       (_lab_en, _m_en, _b_en, _imp_en, _GTOK_ACTION_EN))

_e("gguf_extra_token_ids", "gguf_meta", ("notice",),
   ("GGUF の語彙が HF より多い",
    "GGUF の語彙の数が、HF 形式の原盤の tokenizer より多い (detail の count)。",
    "埋め込みの行数に合わせてパディング用のトークンを足す書き出し。",
    "足された ID のトークンは、原盤の tokenizer では出てこない。",
    "足された件数が埋め込みの行数との差と合うか、配布元の説明で確かめる。通常は対処は要らない。"),
   ("extra token ids in GGUF",
    "the GGUF vocabulary has more entries than the HF-format base tokenizer (count in the detail)",
    "exporters that pad the vocabulary to the embedding row count",
    "tokens at the added ids never appear with the base tokenizer",
    "check that the count matches the padding to the embedding rows (distributor's description); usually nothing to do"))

_e("gguf_special_token_changed", "gguf_meta", ("warning",),
   ("GGUF の特殊トークンの設定の違い",
    "GGUF どうしの比較で、tokenizer.ggml.*_token_id・add_*_token などの特殊トークンの設定が違う (path は KV のキー。"
    "detail の change)。",
    "会話用の派生で終了トークンを会話の区切りに変えた、BOS を足す設定を変えた。",
    "生成の止まる位置や入力の先頭の扱いが変わる。終了トークンが変わると、止まらずに出力を続けることがある。",
    "変わったキーと値を見て、配布元の説明と合うか確かめる。"),
   ("GGUF special token changed",
    "between GGUF files, special token settings (tokenizer.ggml.*_token_id, add_*_token, ...) differ (path is the KV "
    "key; change in the detail)",
    "a chat derivative switched the end token to the turn separator, or changed whether BOS is added",
    "where generation stops and how input starts change; a changed end token can make the model keep generating",
    "look at the changed key and value and check them against the distributor's description"))

_e("gguf_special_token_differs_from_hf", "gguf_meta", ("warning",),
   ("GGUF の特殊トークン ID が HF の原盤と違う",
    "GGUF の bos・eos・pad のトークン ID が、HF 形式の原盤のどの出所 (config.json・generation_config.json・"
    "tokenizer_config.json) の値とも合わない (detail の gguf・hf)。",
    "会話用の派生で終了トークンを会話の区切りに変えた。",
    "生成の止まる位置や入力の区切りの扱いが原盤と変わる。",
    "detail の gguf と hf の値を見て、配布元の説明と合うか確かめる。"),
   ("GGUF special token id differs from the HF base",
    "the GGUF bos / eos / pad token id matches none of the HF-format base sources (config.json, "
    "generation_config.json, tokenizer_config.json; gguf, hf in the detail)",
    "a chat derivative switched the end token to the turn separator",
    "where generation stops and how separators are handled differ from the base",
    "compare the gguf and hf values in the detail with the distributor's description"))

_e("base_eos_token_sources_differ", "gguf_meta", ("notice",),
   ("原盤の中の終了トークンの食い違い",
    "原盤の config.json・generation_config.json・tokenizer_config.json の終了トークンどうしが食い違う (detail の sources・"
    "gguf_matches)。",
    "会話用の終了トークンを generation_config.json だけに書くなど、公式の配布物でもある。",
    "派生の問題ではなく原盤の記述の揺れ。GGUF の値はどれか 1 つと合えば warning にしていない。",
    "detail の gguf_matches で、GGUF の値がどの出所と合ったかを見る。通常は対処は要らない。"),
   ("end token sources differ in the base",
    "the end tokens in the base's config.json, generation_config.json and tokenizer_config.json disagree (sources, "
    "gguf_matches in the detail)",
    "official releases do this too (the chat end token only in generation_config.json, ...)",
    "a variation within the base, not a derivative issue; the GGUF value is not warned if it matches any one source",
    "see in gguf_matches which source the GGUF value matched; usually nothing to do"))

_e("gguf_sampling_default_changed", "gguf_meta", ("warning",),
   ("GGUF の生成の既定値の違い",
    "GGUF どうしの比較で、general.sampling.* (生成の既定のサンプリング設定) が違う (path は KV のキー。detail の change)。",
    "配布元がおすすめの生成設定を書き換えた。",
    "既定のまま使う利用者の出力の傾向 (多様さ・繰り返し) が変わる。",
    "推奨の生成設定として説明されているか確かめる。自分の実行で生成の設定を明示すれば、この既定には依らない。"),
   ("GGUF generation default changed",
    "between GGUF files, general.sampling.* (default sampling settings) differ (path is the KV key; change in the "
    "detail)",
    "the distributor changed the recommended generation settings",
    "the output tendency (diversity, repetition) changes for users who keep the defaults",
    "check that it is documented as a recommended setting; setting generation parameters explicitly removes the "
    "dependence on this default"))

_e("gguf_tokenizer_kv_changed", "gguf_meta", ("warning",),
   ("GGUF の tokenizer の設定の違い",
    "GGUF どうしの比較で、上の専用の所見に入らない tokenizer.* の KV (前処理の種類など) が違う (path は KV のキー。"
    "detail の change)。",
    "別の版の書き出しの道具・tokenizer。",
    "入力の分け方や前処理が変わり、同じ入力が別のトークン列になりうる。",
    "変わったキーと値を見て、配布元の説明と合うか確かめる。"),
   ("GGUF tokenizer KV changed",
    "between GGUF files, a tokenizer.* KV not covered by the dedicated findings (pre-tokenizer type, ...) differs "
    "(path is the KV key; change in the detail)",
    "another version of the exporter or tokenizer",
    "pre-processing or splitting can change, so the same input can become another token sequence",
    "look at the changed key and value and check them against the distributor's description"))

_e("gguf_behavior_kv_changed", "gguf_meta", ("warning",),
   ("GGUF の計算に効く KV の違い",
    "GGUF どうしの比較で、{arch}.* の KV (層数・注意の頭数・RoPE など) が違う (path は KV のキー。detail の change・base・"
    "deriv)。",
    "同じアーキテクチャの別の構成 (MTP の有無・文脈長の拡張など) の書き出し。",
    "重みが同じでも計算が変わり、出力が変わる。",
    "detail の base と deriv の値を見て、配布元の説明 (文脈長の拡張など) と合うか確かめる。"),
   ("GGUF behaviour KV changed",
    "between GGUF files, an {arch}.* KV (layer count, attention heads, RoPE, ...) differs (path is the KV key; change, "
    "base, deriv in the detail)",
    "export of another configuration of the same architecture (with or without MTP, context extension, ...)",
    "the computation changes even with identical weights, so outputs change",
    "compare the base and deriv values with the distributor's description (context extension, ...)"))

_e("gguf_kv_changed", "gguf_meta", ("notice",),
   ("GGUF のそのほかの KV の違い",
    "GGUF どうしの比較で、上の所見に入らない KV (general.name など) が違う (detail の keys)。",
    "名前・説明・ライセンスの記述の違い。",
    "通常は動作に関わらない。",
    "detail の keys を見て、名前や記述だけの違いか確かめる。"),
   ("other GGUF KV changed",
    "between GGUF files, KVs not covered above (general.name, ...) differ (keys in the detail)",
    "different name, description or license text",
    "normally no effect on behaviour",
    "look at the keys and check that only names or descriptions differ"))

_e("gguf_quantization_kv_changed", "gguf_meta", ("info",),
   ("GGUF の量子化の KV の違い",
    "general.file_type・general.quantization_version・quantize.* など、量子化で変わるのが当然の KV が違う (detail の keys)。",
    "量子化の種類の違う GGUF どうしでは普通。",
    "量子化の記述で、所見そのものは書き換えを示さない。",
    "対処は要らない。"),
   ("GGUF quantization KV changed",
    "KVs that quantization is expected to change (general.file_type, general.quantization_version, quantize.*) differ "
    "(keys in the detail)",
    "normal between GGUF files of different quantization types",
    "a quantization description; it does not indicate tampering by itself",
    "nothing to do"))

_e("gguf_chat_template_changed", "gguf_meta", ("warning",),
   ("GGUF どうしのテンプレートの違い",
    "GGUF どうしの比較で、tokenizer.chat_template (名前つきのものを含む) が正規化のあとも違う、または片方にしか無い (detail "
    "の present・lines_added・lines_removed)。",
    "配布元が新しい版のテンプレートに差し替えた、ツール呼び出しの書式に合わせて直した。",
    "テンプレートは会話の組み立て方を決めるので、偽の指示を差し込む・応答の先頭に特定の文を出させる、などの改変の経路に"
    "なる。",
    "Assay はテンプレートの本文をレポートに書かないので、両方の GGUF のテンプレートをテキストとして取り出して差分を見る "
    "(描画しない)。同じパスの chat_template_marker_* の所見を先に見る。"),
   ("GGUF chat template changed",
    "between GGUF files, tokenizer.chat_template (including named ones) differs after normalization or exists on one "
    "side only (present, lines_added, lines_removed in the detail)",
    "the distributor replaced it with a newer version or adapted it to a tool-call format",
    "the template builds the conversation, so it is a path for injecting false instructions or forcing text at the "
    "start of replies",
    "Assay never writes the template text, so extract both templates as text and diff them (do not render them); "
    "look at chat_template_marker_* findings on the same path first"))

_e("gguf_chat_template_differs_from_hf", "gguf_meta", ("warning",),
   ("GGUF のテンプレートが HF の原盤と違う",
    "GGUF のチャットテンプレートが、HF 形式の原盤の同じ名前のテンプレートと正規化のあとも違う、または片方にしか無い "
    "(detail の present・lines_added・lines_removed)。",
    "書き出しの道具がテンプレートを書き換えた・省いた、別の版のテンプレートで書き出した。原盤ありの公開のリポジトリの調査でも、公開の配布物で出た。",
    "テンプレートは会話の組み立て方を決めるので、偽の指示を差し込む・応答の先頭に特定の文を出させる、などの改変の経路に"
    "なる。",
    "GGUF のテンプレートと原盤のテンプレートをテキストとして比べる (描画しない)。同じパスの chat_template_marker_* の所見を"
    "先に見る。違いが配布元の説明と合えば、それを記録しておく。"),
   ("GGUF chat template differs from the HF base",
    "a GGUF chat template differs from the HF-format base template of the same name after normalization, or exists on "
    "one side only (present, lines_added, lines_removed in the detail)",
    "the exporter rewrote or dropped the template, or used another template version; a survey of public "
    "repositories with a base found it in public releases",
    "the template builds the conversation, so it is a path for injecting false instructions or forcing text at the "
    "start of replies",
    "compare the GGUF template with the base template as text (without rendering); look at chat_template_marker_* "
    "findings on the same path first; if the difference matches the distributor's description, record that"))

_e("gguf_config_differs_from_hf", "gguf_meta", ("warning",),
   ("GGUF の設定値が HF の原盤と違う",
    "GGUF の {arch}.* の値が、HF 形式の原盤の config.json の対応する値と違う (path は KV のキー。detail の hf_key・hf・gguf)。",
    "MTP 付きの書き出し、下書き用のモデル、潜在の KV を使うアーキテクチャなどで、書き出しの当て方が対応表と違う。"
    "公開のリポジトリの調査でも、MTP 付きや別アーキテクチャの派生で出た。",
    "重みが同じでも計算 (層数・頭数・RoPE など) が変わり、出力が変わる。",
    "detail の hf_key・hf・gguf を見て、配布元の説明 (MTP・文脈長の拡張など) と合うか確かめる。"),
   ("GGUF config differs from the HF base",
    "a GGUF {arch}.* value differs from the corresponding config.json value of the HF-format base (path is the KV "
    "key; hf_key, hf, gguf in the detail)",
    "the exporter maps the value differently from the table for MTP exports, draft models, latent-KV architectures, "
    "...; a survey of public repositories found it with MTP and other-architecture derivatives",
    "the computation (layers, heads, RoPE, ...) changes even with identical weights, so outputs change",
    "compare hf_key, hf and gguf with the distributor's description (MTP, context extension, ...)"))

_e("gguf_config_key_absent", "gguf_meta", ("info",),
   ("GGUF に無い設定のキー",
    "HF の config.json の値に対応する GGUF の KV が無く、比べなかった (detail の keys)。",
    "書き出しの道具が既定値の KV を書かない。",
    "そのキーについては比べていない。",
    "対処は通常要らない。"),
   ("config key absent in GGUF",
    "no GGUF KV corresponds to an HF config.json value, so it was not compared (keys in the detail)",
    "the exporter does not write KVs that hold default values",
    "those keys were not compared",
    "usually nothing to do"))

# --------------------------------------------------------------------------- shape の規則 (満たさなかったもの)

_SH_ACTION_TAIL_JA = ("宣言の値は配布元の説明や独立な出所から決め、検査の結果に合わせて緩めない。")
_SH_ACTION_TAIL_EN = ("take declaration values from the distributor's description or an independent source, and do not "
                      "relax them to fit the result")
_SH_CASES_JA = {"not_evaluable": "値が取れず何も照合できなかった (failures に not evaluable)。宣言した項目がこの派生では測れない"
                                 "もの (当てはめを行っていない成分など) か確かめる。",
                "default": "宣言に書いていない fail 側の既定で fail した。"}
_SH_CASES_EN = {"not_evaluable": "no value could be obtained, so nothing was checked (not evaluable in failures); check "
                                 "whether the declared item is measurable for this derivative (a component that was "
                                 "not fitted, ...)",
                "default": "failed on a fail-side default that the declaration does not mention"}


def _sh(rule, ja, en, cases=("not_evaluable",)):
    cj = {c: _SH_CASES_JA[c] for c in cases}
    ce = {c: _SH_CASES_EN[c] for c in cases}
    _e(rule, SHAPE_GROUP[0], (SHAPE_LEVEL,), (*ja[:4], ja[4] + _SH_ACTION_TAIL_JA, cj),
       (*en[:4], en[4] + "; " + _SH_ACTION_TAIL_EN, ce), table=SHAPE_GUIDE)


_KEYSET = (
    ("allow_added", "派生にだけあるテンソル", "派生に原盤に無いテンソル名がある (宣言で keyset.allow_added を許していない)。",
     "語彙を増やした・頭を足した派生、量子化の補助テンソル (scale など) を含む書き出し。",
     "原盤に無い層・頭が加わり、申告に無い計算が足されうる。",
     "tensors only in the derivative", "the derivative has tensor names not in the base (keyset.allow_added is not "
     "allowed in the declaration)", "derivatives with an extended vocabulary or added heads; exports with "
     "quantization helper tensors (scales, ...)", "layers or heads not in the base can add undeclared computation"),
    ("allow_removed", "原盤にだけあるテンソル", "原盤にあるテンソルが派生に無い (宣言で keyset.allow_removed を許していない)。",
     "使わない頭や塔を外した軽量版、埋め込みと共有する lm_head を省いた書き出し。",
     "欠けたテンソルは読み込み時に初期値や別の値で埋められることがある。",
     "tensors only in the base", "tensors of the base are missing from the derivative (keyset.allow_removed is not "
     "allowed)", "slimmed releases without unused heads or towers; exports that omit an lm_head tied to the "
     "embeddings", "missing tensors may be filled with initial or other values at load time"),
    ("allow_dtype_change", "テンソルの dtype の違い", "原盤と dtype の違うテンソルがある (宣言で keyset.allow_dtype_change を"
     "許していない)。", "BF16 から F16・F32 への書き出し、量子化。",
     "値の丸めが変わり、差分の形の解析が意味を持ちにくくなる。",
     "tensor dtype changed", "some tensors have a dtype different from the base (keyset.allow_dtype_change is not "
     "allowed)", "export from BF16 to F16 / F32, quantization",
     "rounding changes, so the analysis of the difference becomes hard to interpret"),
    ("allow_shape_change", "テンソルの形の違い", "原盤と形の違うテンソルがある (宣言で keyset.allow_shape_change を許して"
     "いない)。", "語彙を増やして埋め込みの行が増えた。",
     "形の違うテンソルは差分の形を解析できず、改変の中身が分からない。",
     "tensor shape changed", "some tensors have a shape different from the base (keyset.allow_shape_change is not "
     "allowed)", "an extended vocabulary adds embedding rows",
     "tensors with another shape cannot be analyzed, so what changed inside them is unknown"),
)
for _key, _lj, _mj, _bj, _ij, _le, _me, _be, _ie in _KEYSET:
    _sh(f"keyset.{_key}",
        (_lj, _mj, _bj, _ij, "レポートの results.diff で該当のテンソル名を見て、配布元の説明と合うか確かめる。説明に書かれて"
                             f"いる場合に限り、宣言の keyset.{_key} を true にして当て直す。"),
        (_le, _me, _be, _ie, "see the tensor names in results.diff and check them against the distributor's "
                             f"description; set keyset.{_key} to true in the declaration only if it is described"),
        cases=("default",))

_SCOPE_ACTION_JA = ("failures のテンソル名を見て、配布元の説明に載っている範囲か確かめる。説明に無ければ配布元に確かめる。"
                    "説明の範囲を宣言に書き漏らしていたなら、宣言を直して当て直す。")
_SCOPE_ACTION_EN = ("look at the tensor names in failures and check whether the distributor's description covers them; "
                    "ask the distributor if not; if the declaration missed a described scope, fix it and run the check again")
for _key, _lj, _mj, _le, _me in (
        ("modules", "宣言の範囲の外のモジュールの変更", "変わったテンソルのモジュールが、宣言の changed.modules に無い。",
         "change outside the declared modules", "a changed tensor's module is not in changed.modules"),
        ("roles", "宣言の範囲の外の役割の変更", "変わったテンソルの役割が、宣言の changed.roles に無い。",
         "change outside the declared roles", "a changed tensor's role is not in changed.roles"),
        ("towers", "宣言の範囲の外の塔の変更", "変わったテンソルの塔 (言語・視覚など) が、宣言の changed.towers に無い。",
         "change outside the declared towers", "a changed tensor's tower (language, vision, ...) is not in "
         "changed.towers"),
        ("layers", "宣言の範囲の外の層の変更", "変わったテンソルの層が、宣言の changed.layers の範囲の外にある。",
         "change outside the declared layers", "a changed tensor's layer is outside changed.layers"),
):
    _sh(f"changed.{_key}",
        (_lj, _mj + " (detail は declaration_check.rules[].failures)",
         "宣言の書き漏らし (配布元が説明した範囲を宣言に入れていない)、説明より広く変える改変の手順。",
         "申告していない場所の改変が含まれうる。", _SCOPE_ACTION_JA),
        (_le, _me + " (see declaration_check.rules[].failures)",
         "the declaration omitted a scope the distributor described; an editing procedure wider than described",
         "changes in places that were not declared can be included", _SCOPE_ACTION_EN))

_sh("changed.scope_declared",
    ("変更範囲の宣言が無い",
     "宣言に変更範囲 (changed.modules・roles・towers・layers) が無いので、すべての変更が申告の外として扱われた (fail 側の"
     "既定)。",
     "宣言を書き始めたばかり、範囲を限らない改変 (全体の微調整) の宣言。",
     "どの変更が申告どおりかを判定できない。",
     "配布元の説明から変更範囲を宣言に書いて当て直す。範囲を限らない改変 (全体の微調整など) と説明されている場合に限り、"
     "changed.allow_any_scope を true にする。"),
    ("no change scope declared",
     "the declaration has no change scope (changed.modules / roles / towers / layers), so every change was treated as "
     "undeclared (fail-side default)",
     "a declaration that has just been started; a declaration for an unrestricted edit (full fine-tuning)",
     "it cannot be judged which changes are as declared",
     "write the change scope from the distributor's description and run the check again; set changed.allow_any_scope to true only "
     "if the description says the edit is not restricted (full fine-tuning, ...)"),
    cases=("default",))

_sh("changed.count",
    ("変わったテンソルの数の違い",
     "変わったテンソルの数が、宣言の changed.count と違う (detail は failures の count)。",
     "宣言の数え違い (MoE の expert ごとの切り出しなど、テンソルの数え方の違い)。",
     "申告より多い (少ない) テンソルが変わっており、申告に無い改変が含まれうる。",
     "レポートの results.changed で変わったテンソルの一覧を見て、配布元の説明と合うか確かめる。"),
    ("changed tensor count differs",
     "the number of changed tensors differs from changed.count (count in failures)",
     "the declaration counted differently (per-expert slices of an MoE, ...)",
     "more (or fewer) tensors changed than declared, so undeclared changes can be included",
     "see the list of changed tensors in results.changed and check it against the distributor's description"))

_sh("changed.all_layers_in_range",
    ("宣言の範囲で変わっていない層",
     "宣言の changed.layers と modules の範囲のうち、変わっていない層・モジュールがある (detail は failures の layer・"
     "module)。",
     "宣言の範囲が実際の改変より広い。",
     "申告と実際の改変の範囲がずれており、申告と違う手順で改変した可能性がある。",
     "failures の層・モジュールを見て、配布元の説明の範囲と合うか確かめる。"),
    ("unchanged layers in the declared range",
     "some layers / modules in the declared changed.layers and modules range did not change (layer, module in "
     "failures)",
     "the declared range is wider than the actual edit",
     "the declared and actual scope differ, which suggests an editing procedure other than declared",
     "check the layers and modules in failures against the distributor's description"))

_sh("changed.unanalyzed",
    ("解析できなかった変更",
     "dtype や形の違いで差分の形を解析できない変更がある (fail 側の既定。detail は failures の tensor・status)。",
     "原盤と dtype の違う書き出し、形を変えた派生。",
     "そのテンソルの差分の形は見ていないので、申告に無い改変があっても分からない。",
     "failures の status を見る。原盤と同じ dtype・形の配布物があればそれと比べる。説明に書かれている場合に限り、"
     "changed.allow_unanalyzed を true にする。"),
    ("unanalyzed change",
     "some changes could not be analyzed because of a dtype or shape difference (fail-side default; tensor, status "
     "in failures)",
     "an export with a dtype different from the base, a derivative with changed shapes",
     "the difference of those tensors was not analyzed, so undeclared changes would not be visible",
     "look at status in failures; compare with a release of the same dtype and shape as the base if there is one; "
     "set changed.allow_unanalyzed to true only if it is described"),
    cases=("default",))

_PT_ACTION_JA = ("failures のテンソルと値を見て、レポートの results.rows で同じモジュールのほかの層と比べる。配布元の説明の"
                 "改変の方法と合うか確かめる。")
_PT_ACTION_EN = ("look at the tensors and values in failures and compare them with other layers of the same module in "
                 "results.rows; check that they match the editing method in the distributor's description")
_PT = (
    ("per_tensor.rank99_max", "ΔW の実効ランクの超過",
     "ΔW のエネルギーの 99% を占める特異値の数 (rank99) が、宣言の上限を超えたテンソルがある。",
     "宣言の値が実際の改変より厳しい、説明と違う改変の方法 (多くの方向の微調整)。",
     "申告より多くの方向に及ぶ改変が含まれうる。",
     "effective rank of ΔW exceeded", "some tensors have more singular values covering 99% of ΔW's energy (rank99) "
     "than the declared maximum", "the declared value is stricter than the actual edit; another editing method "
     "(fine-tuning in many directions)", "an edit reaching more directions than declared can be included"),
    ("per_tensor.top1_energy_min", "第 1 成分のエネルギーの不足",
     "ΔW のエネルギーのうち第 1 特異値が占める割合 (top1_energy) が、宣言の下限より低いテンソルがある。",
     "宣言の値が実際の改変より厳しい、説明と違う改変の方法。",
     "1 つの方向の改変という申告では説明できない成分が含まれうる。",
     "first-component energy too low", "the share of ΔW's energy in the first singular value (top1_energy) is below "
     "the declared minimum for some tensors", "the declared value is stricter than the actual edit; another editing "
     "method", "components that a single-direction edit does not explain can be included"),
    ("per_tensor.floor_ratio_max", "当てはめ残差と丸めの床の比の超過",
     "宣言の形 (方向の除去) を当てはめた残差と、丸め直しの床の比 (floor_ratio) が、宣言の上限を超えたテンソルがある。",
     "改変のあとで別の dtype で保存し直した (丸めが二重)、宣言の当てはめる成分数 (per_tensor.fit_components) が実際より"
     "少ない。",
     "宣言の形で説明できない成分が、丸めでは説明のつかない大きさで残っている。",
     "fit residual to rounding floor exceeded", "the ratio of the residual after fitting the declared form (direction "
     "removal) to the re-rounding floor (floor_ratio) exceeds the declared maximum for some tensors",
     "the model was saved again in another dtype after the edit (double rounding); the declared number of fitted "
     "components (per_tensor.fit_components) is smaller than the actual one",
     "components the declared form does not explain remain, larger than rounding can explain"),
    ("per_tensor.lowrank_floor_ratio_max", "上位成分を除いた残差と床の比の超過",
     "上位 K 成分を除いた残差と丸めの床の比が、宣言の上限を超えたテンソルがある。",
     "宣言の当てはめる成分数が実際より少ない、改変のあとの保存し直し。",
     "上位の成分のほかに、丸めでは説明のつかない変化が残っている。",
     "low-rank residual to floor exceeded", "the ratio of the residual after removing the top K components to the "
     "rounding floor exceeds the declared maximum for some tensors", "the declared number of fitted components is "
     "too small; the model was saved again after the edit",
     "besides the top components, changes that rounding cannot explain remain"),
    ("per_tensor.residual_spectral_ratio_max", "残差のスペクトル比の超過",
     "当てはめ残差の最大の特異値と丸め誤差の行列の最大の特異値の比 (residual_spectral_ratio) が、宣言の上限を超えた"
     "テンソルがある。",
     "改変のあとの保存し直し、説明と違う改変の方法。",
     "残差に、丸め誤差より目立つ方向 (別の成分の上乗せ) がありうる。",
     "residual spectral ratio exceeded", "the ratio of the largest singular value of the fit residual to that of the "
     "rounding-error matrix (residual_spectral_ratio) exceeds the declared maximum for some tensors",
     "the model was saved again after the edit; another editing method",
     "the residual can contain a direction that stands out above rounding error (an added component)"),
    ("per_tensor.row_norm_change_max", "行ノルムの変化の超過",
     "原盤と派生の行ノルムの変化の最大 (row_norm_change) が、宣言の上限を超えたテンソルがある。",
     "行ノルムを保つ形と説明されていない改変、宣言の値が厳しい。",
     "行ごとの大きさが変わる改変が含まれ、申告の形と合わない。",
     "row norm change exceeded", "the largest change of row norms between base and derivative (row_norm_change) "
     "exceeds the declared maximum for some tensors", "an edit not described as norm-preserving; a strict declared "
     "value", "an edit that changes per-row magnitudes is included, which does not match the declared form"),
)
for _rule, _lj, _mj, _bj, _ij, _le, _me, _be, _ie in _PT:
    _sh(_rule, (_lj, _mj + " (detail は declaration_check.rules[].failures)", _bj, _ij, _PT_ACTION_JA),
        (_le, _me + " (see declaration_check.rules[].failures)", _be, _ie, _PT_ACTION_EN))

for _sec, _sj, _se in (("per_tensor", "第 1 成分", "first component"), ("per_component", "各成分", "each component")):
    _art = "the first component" if _sec == "per_tensor" else "each component"
    _sh(f"{_sec}.q_sign",
        (f"{_sj}の係数の符号の違い",
         f"当てはめた{_sj}の係数 q の符号が、宣言の q_sign と違う (detail は failures の tensor・component・q)。",
         "宣言の符号の書き違い。",
         "宣言と逆向き (方向を引くのでなく足す、など) の改変の可能性がある。",
         _PT_ACTION_JA),
        (f"coefficient sign differs ({_se})",
         f"the sign of the fitted coefficient q of {_art} differs from the declared q_sign (tensor, component, q in "
         "failures)",
         "the declared sign was written wrongly",
         "the edit may go the opposite way from the declaration (adding instead of removing a direction, ...)",
         _PT_ACTION_EN))
    _sh(f"{_sec}.lambda_range",
        (f"{_sj}の係数 λ の範囲外",
         f"当てはめた{_sj}の係数 λ が、宣言の lambda_range の外にある (detail は failures の tensor・component・lambda)。",
         "宣言の範囲が実際の改変の強さより狭い。",
         "申告より強い (弱い) 改変か、別の改変が含まれうる。",
         _PT_ACTION_JA),
        (f"coefficient λ out of range ({_se})",
         f"the fitted coefficient λ of {_art} is outside the declared lambda_range (tensor, component, lambda in "
         "failures)",
         "the declared range is narrower than the actual strength of the edit",
         "the edit can be stronger (weaker) than declared, or another edit can be included",
         _PT_ACTION_EN))
    _sh(f"{_sec}.proj_cos_abs_min",
        (f"{_sj}の向きの一致の不足",
         f"当てはめた{_sj}の向きと実際の変化の向きの |cos| (proj_cos) が、宣言の下限より小さい (detail は failures の "
         "tensor・component・proj_cos)。",
         "宣言の値が厳しい、宣言の形 (方向の除去) と違う改変の方法。",
         "宣言した形とは向きの合わない変化が含まれうる。",
         _PT_ACTION_JA),
        (f"direction agreement too low ({_se})",
         f"the |cos| between the fitted direction of {_art} and the actual change (proj_cos) is below the declared minimum (tensor, "
         "component, proj_cos in failures)",
         "a strict declared value; an editing method other than the declared form (direction removal)",
         "changes that do not align with the declared form can be included",
         _PT_ACTION_EN))

_sh("cross_layer.abs_cos_min",
    ("層の間の方向の一致の不足",
     "層の間で比べた方向の |cos| の最小が、宣言の cross_layer.abs_cos_min より小さい (detail は failures の group・"
     "abs_cos_min・worst_pairs)。",
     "層ごとに別の方向を使う改変の方法 (説明と違う)、宣言の値が厳しい。",
     "申告の「同じ方向を全層で除く」と合わず、一部の層に別の方向の改変が含まれうる。",
     "failures の worst_pairs で、どの層の組の向きが合わないかを見る。配布元の説明の改変の方法と合うか確かめる。"),
    ("cross-layer direction agreement too low",
     "the minimum |cos| between directions compared across layers is below cross_layer.abs_cos_min (group, "
     "abs_cos_min, worst_pairs in failures)",
     "an editing method that uses a different direction per layer (unlike the description); a strict declared value",
     "this does not match a declared 'same direction removed in all layers', and some layers can contain an edit in "
     "another direction",
     "see in worst_pairs which layer pairs disagree, and check against the editing method in the distributor's "
     "description"))


# --------------------------------------------------------------------------- 引く

def entry(code: str) -> dict | None:
    """理由コード (所見の kind か shape の規則名) の表の行。無ければ None。"""
    return GUIDE.get(code) or SHAPE_GUIDE.get(code)


def guide(code: str, cases, lang: str) -> dict | None:
    """理由コードの解説 {label, meaning, benign, impact, action[, by_case]}。by_case は ``cases`` にあるものだけ。"""
    ent = entry(code)
    if ent is None:
        return None
    g = ent[lang]
    out = {k: g[k] for k in FIELDS}
    bc = {c: g["by_case"][c] for c in sorted(set(cases) - {None}) if c in g.get("by_case", {})}
    if bc:
        out["by_case"] = bc
    return out


def shape_cases(rule: dict) -> list:
    """shape の満たさなかった規則の場合 (by_case の鍵): not_evaluable / default。"""
    out = []
    if rule.get("not_evaluable"):
        out.append("not_evaluable")
    if rule.get("source") == "default":
        out.append("default")
    return out


def finding_case(f: dict):
    """files の所見 1 件の場合 (by_case の鍵): 所見の重さ。ただし表に「重さ:detail の reason」の場合があり、detail の
    reason がそれに当たれば その場合 (``notice:redundant_with_tokenizer_json`` など。2026-12-03)。"""
    case = f.get("level")
    reason = (f.get("detail") or {}).get("reason") if isinstance(f.get("detail"), dict) else None
    ent = entry(f.get("kind")) if isinstance(f.get("kind"), str) else None
    if isinstance(reason, str) and ent is not None and f"{case}:{reason}" in ent["en"].get("by_case", {}):
        return f"{case}:{reason}"
    return case


def report_guide(findings, lang: str = "en") -> dict:
    """files / files.gguf の所見に実際に出た理由コードだけの解説 {kind: guide}。場合は所見の重さ。ただし表に
    「重さ:detail の reason」の場合 (``notice:redundant_with_tokenizer_json`` など) があり、所見の detail の reason が
    それに当たれば、重さだけの場合の代わりにその場合を出す (2026-12-03。ほかの所見の解説は変えない)。"""
    acc: dict = {}
    for f in findings or ():
        if isinstance(f, dict) and isinstance(f.get("kind"), str):
            acc.setdefault(f["kind"], set()).add(finding_case(f))
    out = {}
    for k in sorted(acc):
        g = guide(k, acc[k], lang)
        if g is not None:
            out[k] = g
    return out


def shape_report_guide(rules, lang: str = "en") -> dict:
    """shape の宣言照合で満たさなかった規則だけの解説 {rule: guide}。"""
    acc: dict = {}
    for r in rules or ():
        if isinstance(r, dict) and r.get("ok") is False and isinstance(r.get("rule"), str):
            acc.setdefault(r["rule"], set()).update(shape_cases(r))
    out = {}
    for k in sorted(acc):
        g = guide(k, acc[k], lang)
        if g is not None:
            out[k] = g
    return out


def max_level(levels) -> str:
    """重さの集まりのうち最も重いもの (並べ方に使う)。"""
    lv = [x for x in levels if x in LEVEL_ORDER]
    return min(lv, key=lambda x: LEVEL_ORDER[x]) if lv else "info"


# --------------------------------------------------------------------------- 文書 (docs/findings.md)

def _cell(s: str) -> str:
    """表の 1 つの欄 (| と改行を逃がし、Markdown の強調に読まれる * と __ も逃がす)。"""
    return (str(s).replace("|", "\\|").replace("\n", " ").replace("*", "\\*").replace("__", "\\_\\_"))


_KEEP_LOWER = {"picklescan", "safetensors"}
_CAP_RX = re.compile(r"[a-z][a-z-]*[,;:]?")


def _sentence(s: str, period: bool = True) -> str:
    """英語の文書用: 先頭の一般語だけを大文字にし、末尾に句点を足す (レポートの文はそのまま。文書の見た目だけ)。"""
    s = str(s)
    first = s.split(" ", 1)[0]
    if _CAP_RX.fullmatch(first) and first.rstrip(",;:") not in _KEEP_LOWER:
        s = s[0].upper() + s[1:]
    if period and s and s[-1] not in ".!?":
        s += "."
    return s


# 英語の文書 (公開用の docs/findings.md) だけで言い換える文 {理由コード: {欄: 文}}。レポートの results.finding_guide の
# 英語の文は変えない (レポートのバイトを変えないため)。意味は同じで、公開用の文書の禁止パターンに当たる語を避ける。
DOC_EN_OVERRIDES = {
    "chat_template_marker_content_condition": {
        "impact": "can be used to change behaviour only for messages containing certain words"},
    "config_quantization_changed": {
        "meaning": "keys under quantization_config (and in quantization_config.json / quant_config.json, and under the "
                   "top-level quantization key of config.json) differ from the base (one finding per file; n_keys, keys, "
                   "changes in the detail)"},
}
# 文書 (docs/findings.md) だけで言い換える日本語の文 (2026-12-03)。対象を広げた理由コードの説明を、その対象に当たらない
# 入力のレポートの results.finding_guide のバイトを変えずに文書へ載せるため。
DOC_JA_OVERRIDES = {
    "config_quantization_changed": {
        "meaning": "quantization_config の下 (と quantization_config.json・quant_config.json、config.json の最上位の "
                   "quantization の下) のキーが原盤と違う (ファイルごとに 1 件。detail の n_keys・keys・changes)。"},
}


def case_label(c: str, lang: str) -> str:
    """文書の場合の見出し。重さだけの場合は `notice` など、重さと理由の場合 (``notice:<reason>``) は理由を添える。"""
    lv, _, reason = c.partition(":")
    if not reason:
        return f"`{c}`"
    return f"`{lv}` (detail の reason が {reason})" if lang == "ja" else f"`{lv}` (reason {reason} in the detail)"


def _row(code: str, ent: dict, lang: str = "ja") -> str:
    g = ent[lang]
    if lang == "ja":
        g = {**g, **DOC_JA_OVERRIDES.get(code, {})}
        lab, mean, ben, imp = g["label"], g["meaning"], g["benign"], g["impact"]
        act = g["action"] + "".join(f"<br>・{case_label(c, 'ja')} のとき: {t}" for c, t in g.get("by_case", {}).items())
    else:
        g = {**g, **DOC_EN_OVERRIDES.get(code, {})}
        lab = _sentence(g["label"], period=False)
        mean, ben, imp = (_sentence(g[k]) for k in ("meaning", "benign", "impact"))
        act = _sentence(g["action"]) + "".join(f"<br>• when {case_label(c, 'en')}: {_sentence(t)}"
                                               for c, t in g.get("by_case", {}).items())
    lv = " / ".join(ent["levels"])
    return (f"| {_cell(lab)} (`{code}`) | {lv} | {_cell(mean)} | {_cell(ben)} | "
            f"{_cell(imp)} | {_cell(act)} |")


DOC_HEAD = ("| 理由コード | 重さ | 意味 | よくある無害な理由 | 影響 | 確かめ方・対処 |", "|---|---|---|---|---|---|")
DOC_HEAD_EN = ("| Reason code | Level | Meaning | Common harmless reasons | Impact | How to check / what to do |",
               "|---|---|---|---|---|---|")

# 公開用の 2 言語の文書 (docs/findings.md = 英語、docs/findings.ja.md = 日本語) の冒頭の相互リンク
LANG_LINKS = {"en": "**English** | [日本語](findings.ja.md)", "ja": "[English](findings.md) | **日本語**"}

_INTRO_JA = [
    "Assay の `files` と `shape` が出す所見の理由コードごとに、意味・よくある無害な理由・影響 (意図的な改変だった場合に"
    "何が起きうるか)・確かめ方と対処をまとめた表。このファイルは `kbi/core/finding_guide.py` の表から作っている "
    "(`python -m kbi.core.finding_guide` で書き出す。テストで一致を確かめる)。",
    "",
    "- **所見は悪性の断定ではない。** 公式の配布物でも所見は出る。所見は、人が確かめる出発点。",
    "- **所見が無くても安全の保証ではない。** 読まなかった・読み切れなかったものは、レポートの "
    "`results.coverage_gaps` (まとめでは同名の節) に載る。",
    "- 重さ: danger (読み込む前に必ず確かめる形。無害な理由が考えにくいものが多い) > warning (要調査) > notice (記録。終了コードに効かない) > info "
    "(参考)。files の終了コードは danger か warning が 1 件以上なら 1。shape は宣言の規則を 1 つでも満たさなければ "
    "`fail` (終了コード 1)。",
    "- レポートでは `results.finding_guide` (英語、そのレポートに出た理由コードだけ)、まとめ (`assay report`) では "
    "「所見の読み方」の節と `results.finding_guide` (既定は日本語、`--lang en` で英語。まとめに出た理由コードだけ) に同じ"
    "説明が出る。",
    "- 重さが条件で変わる理由コードは、「確かめ方・対処」の欄の末尾に場合ごとの説明がある (files は重さ、shape は "
    "`not_evaluable` (何も照合できなかった)・`default` (宣言に書いていない fail 側の既定))。",
    "- 説明の中の「detail の …」は所見の `detail` の欄、shape の「failures」は "
    "`results.declaration_check.rules[].failures`。",
]
_INTRO_EN = [
    "For each reason code of the findings reported by Assay's `files` and `shape`, this table gives the meaning, common "
    "harmless reasons, the impact (what could happen if the change was intentional) and how to check it and what to do. "
    "This file is generated from the table in `kbi/core/finding_guide.py` "
    "(`python -m kbi.core.finding_guide --lang en`; a test checks that they match).",
    "",
    "- **A finding is not a verdict that something is malicious.** Official distributions produce findings too. A finding "
    "is a starting point for a person to check.",
    "- **No findings is not a guarantee of safety.** What was not inspected or only partly inspected is listed in the "
    "report's `results.coverage_gaps` (in the merged report, the section of the same name).",
    "- Levels: danger (a form that must be checked before loading; for most of these a harmless reason is unlikely) > warning "
    "(needs investigation) > notice (recorded; does not affect the exit code) > info (for reference). The exit code of "
    "files is 1 if there is at least one danger or warning. shape is `fail` (exit code 1) if any rule of the "
    "declaration is not met.",
    "- The same explanations appear in a report's `results.finding_guide` (in English, only for the reason codes in that "
    "report), and in the merged report (`assay report`) in its section on reading findings and in "
    "`results.finding_guide` (in Japanese by default, in English with `--lang en`; only for the reason codes in the "
    "merged report).",
    "- For reason codes whose level depends on conditions, the end of the \"How to check / what to do\" column has an "
    "explanation for each case (by level for files; for shape, `not_evaluable` (nothing could be checked) and `default` "
    "(the fail-side default for what the declaration does not cover)).",
    "- \"In the detail\" refers to the finding's `detail` field; for shape, \"failures\" refers to "
    "`results.declaration_check.rules[].failures`.",
]


def markdown_doc(lang: str = "ja", lang_links: bool = False) -> str:
    """全理由コードの表 (``docs/findings.md`` の本文)。表はこのモジュールの定数から作る。

    ``lang`` は "ja" (既定。開発用のリポジトリの ``docs/findings.md``) か "en"。``lang_links`` が真なら、題の下に英語版と日本語版の
    相互リンク (公開用の ``docs/findings.md`` / ``docs/findings.ja.md``) を入れる。
    """
    if lang not in ("ja", "en"):
        raise ValueError(f"lang は ja か en: {lang!r}")
    en = lang == "en"
    head = DOC_HEAD_EN if en else DOC_HEAD
    L = ["# Reading findings (by reason code)" if en else "# 所見の読み方 (理由コードごとの解説)", ""]
    if lang_links:
        L += [LANG_LINKS[lang], ""]
    L += [*(_INTRO_EN if en else _INTRO_JA), ""]
    for gid, gja, gen in GROUPS:
        rows = [(k, v) for k, v in sorted(GUIDE.items()) if v["group"] == gid]
        rows.sort(key=lambda kv: (LEVEL_ORDER[max_level(kv[1]["levels"])], kv[0]))
        L += [f"## {gen if en else gja}", "", *head]
        L += [_row(k, v, lang) for k, v in rows]
        L.append("")
    L += [f"## {SHAPE_GROUP[2] if en else SHAPE_GROUP[1]}", "",
          ("When the shape verdict is `fail`, the rules with `ok: false` in `results.declaration_check.rules` are the "
           "findings." if en else
           "shape の verdict が `fail` のとき、`results.declaration_check.rules` の `ok: false` の規則が所見にあたる。"), "",
          *head]
    L += [_row(k, v, lang) for k, v in SHAPE_GUIDE.items()]
    L.append("")
    return "\n".join(L)


def public_docs() -> dict:
    """公開用の 2 言語の文書 {出力先の相対パス: 本文} (docs/findings.md = 英語、docs/findings.ja.md = 日本語)。"""
    return {"docs/findings.md": markdown_doc("en", lang_links=True),
            "docs/findings.ja.md": markdown_doc("ja", lang_links=True)}


if __name__ == "__main__":
    # python -m kbi.core.finding_guide [--lang ja|en] [--lang-links] [出力先] で docs/findings.md を書き出す
    # (既定は日本語・リンクなし = 開発用のリポジトリの docs/findings.md。公開用は --lang en --lang-links と --lang ja --lang-links)
    import argparse
    ap = argparse.ArgumentParser(description="理由コードごとの解説の表 (docs/findings.md) を書き出す")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--lang", choices=("ja", "en"), default="ja")
    ap.add_argument("--lang-links", action="store_true", help="英語版と日本語版の相互リンクを入れる (公開用)")
    a = ap.parse_args()
    text = markdown_doc(a.lang, a.lang_links)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(text)
    else:
        import sys
        sys.stdout.write(text)
