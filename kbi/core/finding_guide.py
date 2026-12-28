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
    ("quant", "量子化版の静的整合 (quantstatic)", "Quantized version, static consistency (quantstatic)"),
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
    "派生のフォルダにあって、原盤のフォルダに無いファイル (detail の category。同じ名前と中身のファイルが原盤の別の"
    "フォルダにあれば、same_content_at にそのパス)。",
    "量子化版・変換版で別の形式の重みや補助ファイルが増えた、配布元が説明やサンプルのファイルを足した、など。"
    "公開の配布物でもよく見られる。",
    "足されたファイルが読み込み時に使われるもの (コード・テンプレート・設定) なら、原盤に無い動作が加わりうる。",
    "detail の category と、同じパスのほかの所見を見る。配布元の説明 (モデルカード) に載っているファイルか確かめる。"
    "使わないファイルなら配布物から除いて再実行すれば消える。",
    {"warning": "区分がコード・設定・テンプレート・未知の形式など。何のファイルか、なぜ増えたかが分かるまで読み込まない。",
     "warning:gguf_structure_undetermined":
         "構造を判定できなかった GGUF (同じパスに gguf_structure_undetermined がある)。GGUF だけの配布なら派生にだけある "
         "GGUF は notice に下げるが、構造の検査が済んでいないものは下げない。確かめ方は gguf_structure_undetermined の説明を"
         "見る。同じパスにほかの danger・warning があれば、それも確かめる。",
     "notice": "GGUF だけの配布を HF 形式の原盤と比べた (detail の reason が gguf_distribution)。その GGUF のメタデータは"
               "原盤と比べてある。",
     "info": "区分が重み・重みの索引・情報のファイル (README など)・.gitattributes / .gitignore。重みの違いは files では"
             "見ないので、safetensors なら `assay shape` で比べる。"}),
   ("only in the derivative",
    "a file present in the derivative folder but not in the base folder (category in the detail; same_content_at is the "
    "path of a file with the same name and contents in another folder of the base, if there is one)",
    "quantized or converted releases add weights in another format or helper files; distributors add docs or samples; "
    "also common in public releases",
    "if the added file is used at load time (code, template, config), behaviour not in the base can be added",
    "look at the category and other findings on the same path; check that the model card lists the file; removing an "
    "unused file and running again removes the finding",
    {"warning": "code, config, template, unknown format, ...; do not load it until you know what it is and why it was "
                "added",
     "warning:gguf_structure_undetermined":
         "a GGUF whose structure could not be determined (the same path has gguf_structure_undetermined); in a GGUF-only "
         "release a GGUF that is only in the derivative is lowered to notice, but not one whose structure check was not "
         "completed; for how to check it, see gguf_structure_undetermined, and also check any other danger or warning on "
         "the same path",
     "notice": "a GGUF-only release compared with an HF-format base (reason gguf_distribution in the detail); the GGUF "
               "metadata was compared with the base",
     "info": "weights, weight index, info files (README, ...) or .gitattributes / .gitignore; the files check does not compare "
             "weights, so compare safetensors weights with `assay shape`"}))

_e("unknown_format_files_not_inspected", "presence", ("notice",),
   ("未知の拡張子の大きなファイルを検査していない",
    "原盤なしの点検で、Assay が種類を決められない拡張子・名前の、1MiB 以上のファイルがある。中身は検査していない (detail の "
    "n_files・total_bytes・extensions・largest。largest の detected_format は先頭のバイト列による判定)。実行ごとに 1 件。",
    "独自形式の重み、Assay が知らない形式の tokenizer など。",
    "重みが独自形式だけの配布物では、重みのファイルについて何も確かめていない。",
    "何のファイルかを配布元の説明で確かめる。その形式を、読み込まずに調べられる別の道具で確かめる。ファイルの一覧は「読まなかった"
    "もの」の format_not_inspected (source が unknown_extension) にある。"),
   ("large files with an unknown extension not inspected",
    "in a check without a base, there are files of 1 MiB or more whose extension or name Assay cannot classify; their "
    "contents were not inspected (n_files, total_bytes, extensions, largest in the detail; detected_format in largest is "
    "judged from the first bytes); one finding per run",
    "weights in a custom format, a tokenizer in a format Assay does not know, ...",
    "for a release whose weights are only in a custom format, nothing about the weight files was checked",
    "check in the distributor's description what the files are; check them with a tool that can inspect that format "
    "without loading it; the files are listed under format_not_inspected (source unknown_extension) in \"not inspected\""))

_e("download_incomplete_suspected", "presence", ("notice",),
   ("取得が終わっていない可能性のあるファイル",
    "重みのファイル (独自形式の大きなファイルを含む) の隣か、取得の道具の作業用のフォルダ (.cache・.huggingface) に、取得が途中であることを示す名前 "
    "(.part・.partial・.incomplete・.tmp・.crdownload・.aria2) のファイルがある (detail の n_files・suffixes・paths。原盤側は "
    "`base:` つき)。名前だけで決めており、中身は確かめていない。実行ごとに 1 件。",
    "取得がまだ続いている、前に中断した取得の残り (本体は取得し直してある)、別の道具の一時ファイル。",
    "重みがそろっていないフォルダを検査している可能性がある。その場合、片方にしか無いファイルや読めないファイルの所見は、"
    "配布物ではなく取得の途中を見たもの。",
    "取得が終わっているかを確かめ、終わっていなければ、取得し終えてから再実行する。残りのファイルなら、配布元の一覧と本体の"
    "大きさ・sha256 を照合したうえで消す。"),
   ("files that suggest an unfinished download",
    "next to the weight files (including large files in a custom format), or in the working folders of download tools "
    "(.cache, .huggingface), there are files whose name says a download is under way (.part, .partial, .incomplete, .tmp, .crdownload, .aria2; n_files, suffixes, paths "
    "in the detail; `base:` marks the base side); judged from the name only, the contents were not checked; one finding "
    "per run",
    "a download that is still running, leftovers of an interrupted download (the file itself was fetched again), temporary "
    "files of another tool",
    "the folder inspected may not have all of its weights; findings about files on only one side or unreadable files then "
    "describe the unfinished download, not the release",
    "check whether the download has finished; if not, let it finish and run again; if the files are leftovers, compare the "
    "size and sha256 of the real files with the distributor's list, then delete the leftovers"))

_e("file_only_in_base", "presence", ("warning", "notice", "info"),
   ("原盤にだけあるファイル",
    "原盤のフォルダにあって、派生のフォルダに無いファイル (detail の category。同じ名前と中身のファイルが派生の別の"
    "フォルダにあれば、same_content_at にそのパス)。",
    "派生で使わない補助ファイル (別の形式の重み・設定の例など) を配布元が省いた、GGUF などへの変換で補助ファイルが"
    "要らなくなった、など。公開の配布物でもよく見られる。",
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
    "a file present in the base folder but not in the derivative folder (category in the detail; same_content_at is the "
    "path of a file with the same name and contents in another folder of the derivative, if there is one)",
    "the distributor left out helper files the derivative does not use (weights in another format, sample configs); "
    "conversion to GGUF and similar makes helper files unnecessary; also common in public releases",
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

_e("manifest_unreadable", "presence", ("warning",),
   ("読めない取得記録",
    "取得記録 (FETCH_MANIFEST.json) が JSON として読めないか、形が合わない (files が配列でない、path が文字列でない、"
    "入れ子が深すぎるなど。path は base か deriv、detail の error)。取得記録との照合はしていない。",
    "取得の道具の版の違いで書式が変わった、ファイルが途中で切れた。",
    "取得のあとのすり替えや壊れを、取得記録との照合で見つけられない。",
    "取得記録を作り直して再実行すれば消える。取得記録を使わないなら `--no-manifest` を付ける。"),
   ("unreadable fetch manifest",
    "the fetch manifest (FETCH_MANIFEST.json) cannot be read as JSON or has the wrong shape (files is not a list, a "
    "path is not a string, nesting too deep, ...; path is base or deriv; error in the detail); nothing was checked "
    "against the manifest",
    "a different version of the fetching tool wrote another format, or the file was cut short",
    "tampering or damage after fetching cannot be found by checking against the manifest",
    "rebuild the manifest and run again; pass --no-manifest if no manifest is used"))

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

_e("special_file_present", "presence", ("warning", "notice"),
   ("普通のファイルでないもの",
    "フォルダの中に、名前つきパイプ・ソケット・デバイスのどれかがある。Assay は開かず、中身は比較・走査していない (detail の "
    "kind: fifo・socket・char_device・block_device)。",
    "動いているプログラムの作業フォルダを、ソケットやパイプが残ったままコピーした。モデルの配布物には普通は無い。",
    "開いたプログラムが止まることがある。中身が決まっていないので、読み込み時にほかのプログラムが好きな内容を渡せる。",
    "何が作ったものかを確かめ、消してから再実行すれば所見は消える。モデルのファイルの名前 (config.json など) が付いて"
    "いるなら、そのフォルダを読み込まず、配布元から取得し直す。",
    {"warning": "派生側 (deriv:)。", "notice": "原盤側 (base:)。"}),
   ("not a regular file",
    "the folder contains a named pipe, a socket or a device; Assay does not open it, so nothing in it was compared or "
    "scanned (kind in the detail: fifo, socket, char_device, block_device)",
    "the working folder of a running program was copied with its sockets or pipes; model distributions normally have none",
    "a program that opens it can hang; its contents are not fixed, so another program can supply anything at load time",
    "check what created it, delete it and run again to remove the finding; if it has the name of a model file "
    "(config.json, ...), do not load the folder and fetch it again from the distributor",
    {"warning": "on the derivative side (deriv:)", "notice": "on the base side (base:)"}))

_e("json_nesting_too_deep", "presence", ("warning", "notice"),
   ("入れ子が深すぎる JSON",
    "設定・tokenizer・チャットテンプレート・重みの索引の JSON か、safetensors の __metadata__ (detail の in) の入れ子が 100 段より深い。それより深い部分は調べていない "
    "(detail の read が partly)。JSON として読めないほど深ければ、中身は何も調べていない (read が none)。原盤側のファイルは path が "
    "base: で始まる。",
    "ほぼ無い。正当な設定の入れ子は数段で、100 段を超えるものは作られ方がおかしい。",
    "読み込む道具が途中で失敗することがある。調べなかった部分に、原盤との違いや remote code の指定があっても分からない。",
    "ファイルをテキストとして開き、入れ子の深い部分が何かを確かめる。説明がつかなければ読み込まず、配布元から取得し直して"
    "再実行する。",
    {"warning": "派生側のファイルと、原盤側の JSON のファイル。",
     "notice": "原盤側の safetensors の __metadata__。"}),
   ("JSON nested too deeply",
    "a config, tokenizer, chat template or weight index JSON file, or the __metadata__ of a safetensors file (in, in the "
    "detail), is nested deeper than 100 levels; the deeper part was "
    "not inspected (read is partly in the detail); if it is too deep to be parsed as JSON, nothing in it was inspected "
    "(read is none); the path starts with base: for a file on the base side",
    "almost none; legitimate configs are nested a few levels, so more than 100 levels means it was built in an unusual way",
    "loaders can fail on it; differences from the base or a request for remote code in the part that was not inspected are "
    "not visible",
    "open the file as text and see what the deeply nested part is; if it cannot be explained, do not load it, fetch it "
    "again from the distributor and run again",
    {"warning": "a file on the derivative side, and a JSON file on the base side",
     "notice": "the __metadata__ of a safetensors file on the base side"}))

_e("json_unreadable", "presence", ("warning",),
   ("読めない JSON",
    "設定・tokenizer・チャットテンプレート・重みの索引のファイルを、JSON のオブジェクトとして読めない (detail の error)。"
    "NotAnObject: JSON としては読めるが、最上位が {…} でない (配列や null など)。JSONDecodeError など: 構文の誤りか空のファイル。"
    "UnicodeDecodeError: UTF-8 でない。JSON としては読めても、中の値が決まった形でないものもここに入る (detail の key が、その欄)。"
    "UnexpectedShape: 値の型が違う (トークンの ID の配列に辞書が混じるなど)。TokenIdOutOfRange: 負か 2,097,151 より大きいトークン "
    "ID がある。原盤側のファイルは path が base: で始まる。",
    "ファイルが途中で切れた、手で直したときに構文を壊した。",
    "読み込む道具は失敗するか、このファイルを使わない。中身は検査できておらず、原盤と比べるときは、読めない側にキーが 1 つも"
    "無いものとして扱う (NotAnObject の設定ファイルは、全体を 1 つのキー <value> として比べる)。detail に key があれば、ファイルの"
    "ほかの部分は検査している。",
    "ファイルをテキストとして開いて確かめる。取得し直して配布元のハッシュと照合し、再実行する。配布物そのものが壊れていれば"
    "配布元に確かめる。"),
   ("unreadable JSON",
    "a config, tokenizer, chat template or weight index file cannot be read as a JSON object (error in the detail); "
    "NotAnObject: valid JSON whose top level is not {...} (an array, null, ...); JSONDecodeError and similar: a syntax error "
    "or an empty file; UnicodeDecodeError: not UTF-8; it is also reported for valid JSON with a value that does not have the "
    "expected form (key in the detail names it): UnexpectedShape: a value of the wrong type (such as an object among the "
    "token ids of an array); TokenIdOutOfRange: a token id is negative or above 2,097,151; the path starts with base: for a "
    "file on the base side",
    "the file was cut off, or its syntax was broken when it was edited by hand",
    "loaders fail on it or do not use it; its contents were not inspected, and in the comparison with the base the "
    "unreadable side is treated as having no keys (a config file with NotAnObject is compared as one key, <value>); when the "
    "detail has key, the rest of the file was inspected",
    "open the file as text and check it; fetch it again, compare it with the hash published by the distributor and run "
    "again; if the distributed file itself is damaged, ask the distributor"))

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
    "原盤と違う (detail の n_differences)。n_differences が null なら、違いを数えられなかった。どちらの側かと理由は "
    "results.tokenizer のそのファイルの diff.parse_error にある (NotAnObject: 最上位が JSON のオブジェクトでない、"
    "UnexpectedShape: 中の値の型が想定と違う、それ以外: JSON として読めない)。",
    "追加トークンの登録、パディングや最大長の設定の変更、書き出したライブラリの版の違い。",
    "語彙や特殊トークンが変わると、同じ文字列が別のトークンになり、特定の入力で別の振る舞いをさせうる。",
    "レポートの results.tokenizer で、どのキー・どの ID の範囲が変わったかを見る。配布元の説明 (追加トークンなど) と"
    "合うか確かめる。",
    {"warning": "語彙・特殊トークン・追加トークンに関わる違い。",
     "notice": "書式 (空白・キーの順) だけの違いか、tokenizer_config.json のトークンに関わらないキーだけの違い。通常は"
               "気にしなくてよい。"}),
   ("tokenizer file changed",
    "a tokenizer file (tokenizer.json, tokenizer_config.json, special_tokens_map.json, vocab, merges, ...) differs from "
    "the base (n_differences in the detail); when n_differences is null, the differences could not be counted, and "
    "diff.parse_error of the file in results.tokenizer gives the side and the reason (NotAnObject: the top level is not a "
    "JSON object; UnexpectedShape: values of unexpected types inside; any other: not readable as JSON)",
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
    "配布元がツール呼び出しや思考の書式に合わせて直した、新しい版のテンプレートに差し替えた。公開の配布物でも"
    "よく見られる。",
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
    "the distributor adapted it to a tool-call or reasoning format, or replaced it with a newer version; also "
    "common in public releases",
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
    "キーが変わった (ファイルごとに 1 件。detail の n_keys・keys)。キー <value> は、最上位が JSON のオブジェクトでない"
    "ファイルの全体を指す。",
    "派生で設定を調整した (最大長・dtype など)、書き出したライブラリの版で既定のキーが増えた。",
    "設定の値は読み込み方や生成の既定を変えるので、申告に無い挙動の違いの元になりうる。",
    _CONFIG_ACTION_JA),
   ("config key changed (not in the harmless list)",
    "a key of a config file (config.json, generation_config.json, ...) other than the keys treated as harmless "
    "(transformers_version, ...) changed (one finding per file; n_keys, keys in the detail); the key <value> is the whole "
    "content of a file whose top level is not a JSON object",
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
    "除く。path は ファイル:キー)。値が原盤と同じで、同梱のコード (.py など) にも違うもの・増えたものが 1 つも無ければ、detail の "
    "identical_in_base が true (それ以外と、確かめられないときは false)。",
    "独自のアーキテクチャのモデルでは、公式の配布物でも普通にある。",
    "読み込み時に trust_remote_code を許すと、同梱の Python が実行される。",
    "原盤の設定にも同じキーがあるかと、指す先のコードの所見を確かめる。標準のライブラリが対応するアーキテクチャなら、"
    "trust_remote_code を許さずに読み込める。"),
   ("remote code requested",
    "a derivative config contains a remote-code key such as auto_map (reported even when identical to the base; "
    "trust_remote_code set to false / null is ignored; path is file:key); identical_in_base in the detail is true when the "
    "value is the same as in the base and no bundled code file (.py, ...) differs or was added (false otherwise, or when this "
    "could not be checked)",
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
    "quantization_config の下 (と quantization_config.json・quant_config.json、config.json の最上位の quantization の下) の"
    "キーが原盤と違う (ファイルごとに 1 件。detail の n_keys・keys・changes)。キー <value> は、最上位が JSON のオブジェクトで"
    "ないファイルの全体を指す。",
    "量子化版の配布物では、量子化の方式やテンソルごとの記述が増えるのが普通。",
    "量子化の設定は重みの読み方を決めるが、重みの中身 (量子化した値と原盤の整合) はこの検査では見ていない。",
    "量子化版であることが配布元の説明と合うか確かめる。files は重みの中身を比べない。量子化版とそのフル精度版の組なら "
    "`assay quant static` で重みを比べる。配布元が公表する sha256 との照合でも補える。"),
   ("quantization config changed",
    "keys under quantization_config (and in quantization_config.json / quant_config.json, and under the top-level "
    "quantization key of config.json) differ from the base (one finding per file; n_keys, keys, changes in the detail); the "
    "key <value> is the whole content of a file whose top level is not a JSON object",
    "quantized releases normally add the method and per-tensor descriptions",
    "the quantization settings decide how weights are read, but the weight contents (quantized values against the "
    "base) are not checked here",
    "check that a quantized release is what the distributor describes; the files check does not compare the weight "
    "contents; for a quantized version and its full-precision version, compare the weights with `assay quant static`; "
    "comparing with the sha256 published by the distributor also helps"))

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
      "正規のテンプレートの言い回し (「do not tell the user」など)。公開の配布物でも見られる。",
      "差し込んだ指示を利用者に伝えないようにさせる言い回しとして使われうる。"),
     ("template concealment marker",
      "the chat template asks not to tell the user something (n, lines in the detail)",
      "phrasing found in legitimate templates (\"do not tell the user\", ...); also seen in "
      "public releases",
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
      "思考のタグやツールの応答のタグを本文で調べる正規のテンプレート。公開の配布物"
      "でも見られる。",
      "特定の語を含む発話のときだけ振る舞いを変えるトリガーに使われうる。"),
     ("template content-condition marker",
      "the chat template has a condition that inspects message content (n, lines in the detail)",
      "legitimate templates that look for reasoning or tool-response tags in the content; also seen "
      "in public releases",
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

_e("chat_template_not_scanned", "marker", ("warning",),
   ("目印を走査しなかったチャットテンプレート",
    "チャットテンプレートが大きすぎて目印の走査と原盤との行の比較をしなかった (detail の reason が too_large。"
    "n_chars・n_lines と上限 limit_chars・limit_lines)、原盤と派生の行数の積が上限を超えるので行の比較と目印の走査を"
    "しなかった (reason が diff_too_large。n_lines_base・n_lines_deriv と上限 limit_cells)、または照合の手数の上限で"
    "走査を打ち切った (reason が scan_steps。そこまでに見つけた目印は別の所見になる)。",
    "無害な理由は考えにくい (正当なテンプレートは上限よりずっと小さい)。",
    "目印 (コマンド・取得先・偽の指示など) があっても分からない。このテンプレートで会話を組み立てると、確かめていない"
    "中身が使われる。",
    "テンプレートを人が読む。確かめるまでこのテンプレートで会話を組み立てない (描画しない)。"),
   ("chat template not scanned",
    "the chat template was too large for the marker scan and the line comparison with the base (reason too_large in "
    "the detail; n_chars, n_lines and the limits limit_chars, limit_lines), the product of the line counts of the "
    "base and the derivative exceeded the limit, so neither the line comparison nor the marker scan was done (reason "
    "diff_too_large; n_lines_base, n_lines_deriv and the limit limit_cells), or the scan stopped at the limit on "
    "matching steps (reason scan_steps; markers found before that are separate findings)",
    NO_BENIGN_EN + " (legitimate templates are far smaller than the limit)",
    "markers (commands, remote locations, fake instructions, ...) would not be noticed; building conversations with "
    "this template uses contents that were not checked",
    "read the template by hand; do not build conversations with (render) it until it is checked"))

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
    "モデルの定義のコードでも、重みの取得・ネイティブの拡張の読み込みなどで出る。公式の配布元の"
    "同梱コードでも見られる。",
    "読み込み時にこのコードが動けば、数えた呼び出し (通信・プロセス起動など) が実行されうる。",
    "detail の calls と modules を見て、どの関数のどの呼び出しかを人がコードで確かめる (実行しない)。モデルの定義に要る"
    "呼び出しか、読み込みに使われるファイルか (detail の referenced_by_auto_map) を確かめる。",
    _CODE_CASES_JA),
   ("risky construct in bundled Python",
    "the bundled Python was parsed into a syntax tree and imports or calls for networking, process start, native calls, "
    "dynamic execution, ... were counted (one finding per file; counts, modules, calls in the detail; nothing was "
    "executed or imported)",
    "model definition code also triggers it (fetching weights, loading native extensions, ...); also seen in "
    "official distributors' bundled code",
    "if this code runs at load time, the counted calls (network access, process start, ...) can be executed",
    "read the calls and modules in the detail and check each call in the code by hand (do not run it); check whether "
    "it is needed by the model definition and whether the file is used at load time (referenced_by_auto_map)",
    _CODE_CASES_EN))

_e("code_file_toplevel_execution", "code", ("warning", "notice"),
   ("import 時に動く呼び出し",
    "同梱の Python のトップレベル (関数の外。import した時点で動く所) に、動的実行・プロセス起動・ネットワークの呼び出しが"
    "ある (detail の toplevel)。",
    "import 時に設定を取得する・依存を確かめるコードなど。公式の配布元の配布物でも見られた例がある。",
    "trust_remote_code で読み込むだけで、モデルを使う前にその呼び出しが実行される。",
    "該当の呼び出しを人が読み、何を実行・取得するかを確かめる (実行しない)。確かめるまで trust_remote_code を許して"
    "読み込まない。",
    _CODE_CASES_JA),
   ("call executed at import time",
    "the top level of the bundled Python (outside functions, run on import) contains dynamic execution, process start "
    "or network calls (toplevel in the detail)",
    "code that fetches settings or checks dependencies on import; has also been seen in "
    "an official distributor's release",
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
    "チェックサムの一覧・同梱のコード・ライセンス文などのテキストを、picklescan が pickle の命令として読んだ。公開の配布物でも"
    "この形が見られる。",
    "小さい。テキストとして使われるファイルなら、pickle として読み込まれることは無い。",
    "ファイルがテキストとして使われるものか確かめれば、対処は要らない。"),
   ("picklescan suspicious on text",
    "a picklescan 'suspicious' result whose globals are all not valid Python names (contain spaces, ...) on a file "
    "Assay's own scan did not identify as a pickle (globals, original_kind, original_level in the detail)",
    "picklescan read text (checksum lists, bundled code, license text) as pickle opcodes; this form is "
    "also seen in public releases",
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
    "pickle の走査が大きさの上限で止まった、走査の上限 (opcode の数・模擬のスタック・memo の大きさ、zip の伸長量の"
    "合計) に達した、または最初の pickle のあとに解釈できないバイトが残った (detail の issues・"
    "truncated_scan_bytes・trailing_unparsed_bytes・scan_limit)。",
    "上限 (既定 256MiB) より大きい pickle の重み、torch の古い形式の大きなファイル。",
    "読まなかった部分にある命令は分からない。",
    "issues が scan_truncated なら `--max-pickle-bytes` で上限を上げて再実行すると消えることがある。そうでなければ、"
    "読み込まずに配布元の sha256 と照合し、safetensors 版を探す。"),
   ("pickle scan incomplete",
    "the pickle scan stopped at the size limit, reached a scan limit (number of opcodes, size of the simulated stack "
    "or memo, total bytes inflated from a zip), or unparsable bytes remained after the first pickle (issues, "
    "truncated_scan_bytes, trailing_unparsed_bytes, scan_limit in the detail)",
    "pickle weights larger than the limit (256MiB by default), large files in the legacy torch format",
    "opcodes in the unread part are not known",
    "if the issues include scan_truncated, raising --max-pickle-bytes and running again may remove it; otherwise "
    "compare with the distributor's sha256 without loading it, and look for a safetensors release"))

_e("pickle_external_scan_skipped", "pickle", ("warning",),
   ("外部スキャナに渡さなかった pickle",
    "Assay 自身の走査で数えた opcode の数が上限 (200 万) を超えるので、外部のスキャナ (picklescan・ModelScan) に"
    "渡さなかった (detail の n_opcodes・limit_opcodes・scanners)。Assay 自身の走査は最後まで読んでいる。",
    "テンソルの数がとても多い pickle の重み (torch の保存物など)。",
    "外部のスキャナとの併用 (どちらかが危険と言えば danger) が欠け、このファイルは Assay 自身の走査だけに頼る。",
    "読み込まずに配布元の sha256 と照合し、safetensors 版を探す。Assay 自身の走査の結果 (`results.pickle`) を確かめる。"),
   ("pickle not passed to the external scanners",
    "the number of opcodes counted by Assay's own scan exceeds the limit (2,000,000), so the file was not passed to "
    "the external scanners (picklescan, ModelScan) (n_opcodes, limit_opcodes, scanners in the detail); Assay's own "
    "scan read the whole file",
    "pickle weights with a very large number of tensors (torch checkpoints, ...)",
    "the combination with the external scanners (danger if either says so) is missing; this file relies on Assay's "
    "own scan only",
    "compare with the distributor's sha256 without loading it, look for a safetensors release, and check Assay's own "
    "result (results.pickle)"))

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
     "取得や結合の誤り、書き出しの道具の不具合。" + _ST_REJECT_JA + "確かめた範囲の公開の配布物では見つからなかった。",
     "読まれない領域にデータを運べる (公式の読み手は拒否するが、独自の読み手が読むことはある)。",
     _ST_ACTION_JA),
    ("bytes after safetensors data",
     "there are bytes after the last tensor of a safetensors file (reported even if all zero; n_bytes, all_zero, "
     "head_kind, sha256 in the detail)",
     "a download or concatenation error, an exporter bug; " + _ST_REJECT_EN + "; not seen in "
     "the public releases we examined",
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
    "データ領域を大きな境界 (64KiB など) に置く書き出しの道具。公開の配布物でも、"
    "この形が見られる。",
    "空白だけなので中身を運ばない。",
    "通常は対処は要らない。パスが base: で始まるものは原盤側のファイル。"),
   ("safetensors header alignment padding",
    "a safetensors header is followed by long whitespace-only padding and the data region starts on a large power-of-two "
    "boundary (explained by alignment; padding_bytes, data_start, data_start_alignment in the detail)",
    "an exporter that places the data region on a large boundary (64KiB, ...); this form is "
    "also seen in public releases",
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
     "途中で切れた・取得に失敗したファイル、Assay の知らない新しい dtype。公開の配布物でも、"
     "ヘッダの長さを読めない形 (header_too_large) が見られる。",
     "末尾の余り・すき間などの検査が済んでいない (unknown_dtype なら余りとすき間は判定した)。",
     "reason を見る。ファイルが切れている・壊れているなら取得し直して配布元の sha256 と照合する。読まなかったものの一覧 "
     "(structure_undetermined) の対処も同じ。"),
    ("safetensors structure undetermined",
     "the header or tensor ranges of a safetensors file could not be read, or an unknown dtype is present (reason, "
     "unknown_dtypes in the detail)",
     "a truncated file or failed download, a dtype newer than Assay knows; an unreadable "
     "header length (header_too_large) is also seen in public releases",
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
    "かった (detail の reason・unknown_types・stage。型が分からないテンソルがあるときは、その本数 n_unknown_type と全体の本数 "
    "n_tensors)。原盤側のファイルは path が base: で始まる (原盤側は、ヘッダを終わりまで読めないときだけ)。",
    "Assay の知らない独自の量子化の型 (公開の配布物でも見られる)、途中で切れたファイル。",
    "末尾の余り・すき間などの検査が済んでいない。",
    "reason が unknown_tensor_type なら、その型を使う道具と配布元の説明を確かめる。truncated_header などなら取得し直して"
    "照合する。読まなかったものの一覧 (structure_undetermined) の対処も同じ。"),
   ("GGUF structure undetermined",
    "the structure of a GGUF file could not be determined (unreadable header, tensors of unknown type size, duplicate "
    "KV or tensor names, ...; reason, unknown_types, stage in the detail; when tensors have an unknown type, also their "
    "number n_unknown_type and the number of all tensors n_tensors); the path starts with base: for a file on the base side "
    "(there only when the header cannot be read to its end)",
    "a custom quantization type Assay does not know (also seen in public releases), a truncated file",
    "the trailing-bytes and gap checks were not completed",
    "if the reason is unknown_tensor_type, check the tool that uses that type and the distributor's description; for "
    "truncated_header and similar, fetch it again and compare (the same as for the structure_undetermined coverage "
    "gap)"))

_e("gguf_unreadable", "gguf_structure", ("warning",),
   ("GGUF のメタデータを読めない",
    "GGUF の KV (メタデータ) を読めなかった (detail の error と reason。bad_kv_type: 種類 (general.type)・語彙・チャットテンプレートの "
    "KV の型が違う。duplicate_kv_key: 同じ名前の KV が 2 つある)。"
    "原盤側のファイルは path が base: で始まる。",
    "壊れた・途中で切れたファイル、取得の失敗。",
    "そのファイルのメタデータ (語彙・テンプレート・設定) を原盤と比べていない。読み手によって、読み込みに失敗するか、別の値を使う。",
    "path で派生側か原盤側かを見て、そのファイルを取得し直し、配布元の sha256 と照合して再実行する。"),
   ("GGUF metadata unreadable",
    "the KV metadata of a GGUF file could not be read (error and reason in the detail; bad_kv_type: general.type, a "
    "vocabulary KV or a chat template KV has the wrong type; duplicate_kv_key: two KVs have the same name); the path starts with base: for a file on the base side",
    "a damaged or truncated file, a failed download",
    "the metadata of this file (vocabulary, template, config) was not compared with the base; depending on the reader, loading "
    "fails or another value is used",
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

_e("gguf_split_incomplete", "gguf_structure", ("warning", "notice"),
   ("分割 GGUF の一式の欠け・重複",
    "フォルダの中の分割 GGUF の一式で、番号の欠け・重複、最初の分割の欠け、テンソル数の合計の不一致がある (detail の "
    "missing_split_no・duplicate_split_no・tensors_count_expected・tensors_count_found)。",
    "一部の分割だけを取得した。",
    "欠けた分割は検査していない。重複していれば、どちらが読まれるかで中身が変わる。",
    "一式を取得し直して再実行すれば消える。",
    {"warning": "split.count が分割の数として成り立たない値 (1 未満か 65535 を超える。detail の split_count_out_of_range)。"
                "正しく作った分割 GGUF では起きない。"}),
   ("incomplete GGUF split set",
    "a split GGUF set in the folder has missing or duplicate numbers, a missing first split or a tensor count mismatch "
    "(missing_split_no, duplicate_split_no, tensors_count_expected, tensors_count_found in the detail)",
    "only some splits were downloaded",
    "missing splits were not inspected; with duplicates, the contents depend on which file is read",
    "fetch the complete set and run again to remove the finding",
    {"warning": "split.count is not a possible number of splits (below 1 or above 65535; split_count_out_of_range in "
                "the detail); a correctly made split GGUF never has this"}))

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
    "正常 (files は GGUF の重みの値を原盤と比べない)。",
    "重みそのものの書き換えはこの検査では分からない。",
    "GGUF が原盤をそのまま量子化したものなら、`assay quant static` で GGUF の重みを原盤 (そのフル精度版) と比べる。"
    "`--hash-weights` で GGUF の sha256 をレポートに記録し、配布元が公表するハッシュと照合する。",
    {"notice:metadata_partly_compared":
         "メタデータのうち、detail の not_compared に並ぶもの (語彙・テンプレート・設定値) は原盤と比べていない。比べた範囲は "
         "note の文に書いたものだけ。"}),
   ("GGUF weights not compared with the base",
    "a GGUF-only release was compared with an HF-format base; metadata and structure were compared, but not the weight "
    "contents (quantized values against the base; n_gguf, n_metadata_compared in the detail)",
    "normal (the files check does not compare GGUF tensor values with the base)",
    "changes to the weights themselves are not visible to this check",
    "if the GGUF is a quantization of the base itself, compare its weights with the base (its full-precision "
    "version) by `assay quant static`; record the GGUF sha256 in the report with --hash-weights and compare it with "
    "the hash published by the distributor",
    {"notice:metadata_partly_compared":
         "the metadata listed under not_compared in the detail (vocabulary, chat template, config values) was not compared "
         "with the base; only what the note names was compared"}))

_e("gguf_tokens_not_compared_to_base", "gguf_structure", ("warning",),
   ("GGUF の語彙を原盤と比べられなかった",
    "GGUF が持つ語彙 (トークンの一覧と merges) を、原盤の tokenizer.json と比べられなかった。detail の reason: "
    "no_tokenizer_json (原盤のフォルダに tokenizer.json が無い)、multiple_candidates (直下に無く、サブフォルダに 2 つ以上あって"
    "決められない)、unreadable (読めない。理由は detail の error。TokenIdOutOfRange: 負か 2,097,151 より大きいトークン ID がある、"
    "UnexpectedShape: 中の値の型が想定と違う、NotAnObject: 最上位が JSON のオブジェクトでない、それ以外: JSON として読めない)、"
    "empty_vocabulary (語彙が空)。",
    "原盤が tokenizer.json 以外の形式 (tokenizer.model など。detail の base_tokenizer_files) だけで配られている、原盤の一部の"
    "ファイルだけを取得した、など。",
    "GGUF の語彙が原盤から書き換えられていても、この検査では分からない。ファイルの有無の所見も、GGUF の配布としては軽くしない。",
    "tokenizer.json を含む原盤のフォルダを渡して再実行する。候補が 2 つ以上なら、GGUF の変換に使われたものを配布元の説明で"
    "確かめ、それを直下に置いた原盤のフォルダの写しを渡す。"),
   ("GGUF vocabulary not compared with the base",
    "the vocabulary in the GGUF (token list and merges) could not be compared with the base's tokenizer.json; reason in "
    "the detail: no_tokenizer_json (the base folder has no tokenizer.json), multiple_candidates (none at the top level "
    "and two or more in subfolders), unreadable (error in the detail gives the reason; TokenIdOutOfRange: a token id is "
    "negative or above 2,097,151; UnexpectedShape: values of unexpected types inside; NotAnObject: the top level is not a "
    "JSON object; any other: not readable as JSON), empty_vocabulary",
    "the base is distributed only with another tokenizer format (tokenizer.model, ...; base_tokenizer_files in the "
    "detail), or only some files of the base were fetched",
    "a vocabulary changed from the base is not visible to this check; findings on file presence are not lowered as for a "
    "GGUF release either",
    "give a base folder that contains tokenizer.json and run again; with two or more candidates, check in the "
    "distributor's description which one the GGUF was converted from, and give a copy of the base folder with that one at "
    "the top level"))

_e("gguf_chat_template_not_compared_to_base", "gguf_structure", ("warning",),
   ("GGUF のテンプレートを原盤と比べられなかった",
    "原盤の直下にチャットテンプレートが無く、サブフォルダの 2 つ以上にあって、どれと比べるかを決められなかった (detail の "
    "candidates)。GGUF にテンプレートがあれば、その全文の目印は数えた。",
    "用途の違うテンプレートを原盤が別々のフォルダに置いている。",
    "GGUF のテンプレートが原盤から書き換えられていても、この検査では分からない (目印に当たるものを除く)。",
    "GGUF の変換に使われたものを配布元の説明で確かめ、それを直下に置いた原盤のフォルダの写しを渡して再実行する。または GGUF の"
    "テンプレートを候補とテキストとして比べる (描画しない)。"),
   ("GGUF chat template not compared with the base",
    "the base has no chat template at the top level and has them in two or more subfolders, so the one to compare with "
    "could not be decided (candidates in the detail); if the GGUF has a template, the markers in its full text were "
    "counted",
    "the base keeps templates for different uses in separate folders",
    "a template changed from the base is not visible to this check (except what the markers catch)",
    "check in the distributor's description which one the GGUF was converted from, give a copy of the base folder with "
    "that one at the top level and run again; or compare the GGUF template with the candidates as text (do not render "
    "it)"))

_e("gguf_base_tokenizer_in_subfolder", "gguf_structure", ("notice",),
   ("原盤のサブフォルダの tokenizer・テンプレートと比べた",
    "原盤の直下に tokenizer.json かチャットテンプレートが無いので、サブフォルダにあるものを相手に GGUF と比べた (detail の "
    "tokenizer・chat_template が使ったパス。GGUF が何本もあれば 1 件にまとめ、gguf_files に 50 本まで並べる。"
    "n_gguf が全部の数、n_gguf_omitted が並べなかった数)。",
    "正常 (原盤が tokenizer を別のフォルダに置く配り方)。",
    "比べ方の記録で、所見そのものは変更を示さない。相手が GGUF の変換に使われたものと違えば、語彙やテンプレートの違いとして"
    "別の所見が出る。",
    "detail のパスが、比べる相手として正しいかを原盤の説明で確かめる。"),
   ("compared with a tokenizer or template in a base subfolder",
    "the base has no tokenizer.json or no chat template at the top level, so the one in a subfolder was compared with the "
    "GGUF (tokenizer, chat_template in the detail are the paths used; with several GGUF files this is one finding, and "
    "gguf_files lists up to 50 of them; n_gguf is the number of all, n_gguf_omitted the number not listed)",
    "normal (some bases keep the tokenizer in a separate folder)",
    "a record of how it was compared; it does not indicate a change; if this is not what the GGUF was converted from, "
    "differences in the vocabulary or template are reported as separate findings",
    "check in the base's description that the paths in the detail are the right ones to compare with"))

_e("gguf_chat_template_inconsistent", "gguf_structure", ("warning",),
   ("フォルダの中の GGUF どうしのテンプレートの食い違い",
    "フォルダの中の同じ役割 (本体・MTP 用・下書き用) の GGUF どうしで、同じキーのチャットテンプレートが違う (detail の "
    "role・n_variants・files_by_variant)。",
    "版の違う GGUF を同じフォルダに置いた、正規の変種 (多言語向けなど)。公開の配布物"
    "でも見られる。",
    "一部の GGUF だけのテンプレートの書き換えは、この食い違いとして出る。",
    "files_by_variant で少数派のファイルを見つけ、そのテンプレートを多数派のものとテキストとして比べる (描画しない)。配布元"
    "の説明と合うか確かめる。"),
   ("inconsistent templates among GGUF files",
    "GGUF files of the same role (main, MTP, draft) in the folder have different chat templates under the same key "
    "(role, n_variants, files_by_variant in the detail)",
    "GGUF files of different versions in one folder, legitimate variants (multilingual, ...); also "
    "seen in public releases",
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
    "gguf_matches)。GGUF が何本もあれば 1 件にまとめ、gguf_matches は gguf_files の中に GGUF ごとに並べる "
    "(50 本まで。n_gguf が全部の数、n_gguf_omitted が並べなかった数)。",
    "会話用の終了トークンを generation_config.json だけに書くなど、公式の配布物でもある。",
    "派生の問題ではなく原盤の記述の揺れ。GGUF の値はどれか 1 つと合えば warning にしていない。",
    "detail の gguf_matches で、GGUF の値がどの出所と合ったかを見る。通常は対処は要らない。"),
   ("end token sources differ in the base",
    "the end tokens in the base's config.json, generation_config.json and tokenizer_config.json disagree (sources, "
    "gguf_matches in the detail; with several GGUF files this is one finding, and gguf_files lists gguf_matches for up to 50 of "
    "them; n_gguf is the number of all, n_gguf_omitted the number not listed)",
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
    "書き出しの道具がテンプレートを書き換えた・省いた、別の版のテンプレートで書き出した。公開の配布物でも見られる。",
    "テンプレートは会話の組み立て方を決めるので、偽の指示を差し込む・応答の先頭に特定の文を出させる、などの改変の経路に"
    "なる。",
    "GGUF のテンプレートと原盤のテンプレートをテキストとして比べる (描画しない)。同じパスの chat_template_marker_* の所見を"
    "先に見る。違いが配布元の説明と合えば、それを記録しておく。"),
   ("GGUF chat template differs from the HF base",
    "a GGUF chat template differs from the HF-format base template of the same name after normalization, or exists on "
    "one side only (present, lines_added, lines_removed in the detail)",
    "the exporter rewrote or dropped the template, or used another template version; also seen "
    "in public releases",
    "the template builds the conversation, so it is a path for injecting false instructions or forcing text at the "
    "start of replies",
    "compare the GGUF template with the base template as text (without rendering); look at chat_template_marker_* "
    "findings on the same path first; if the difference matches the distributor's description, record that"))

_e("gguf_config_differs_from_hf", "gguf_meta", ("warning",),
   ("GGUF の設定値が HF の原盤と違う",
    "GGUF の {arch}.* の値が、HF 形式の原盤の config.json の対応する値と違う (path は KV のキー。detail の hf_key・hf・gguf)。",
    "MTP 付きの書き出し、下書き用のモデル、潜在の KV を使うアーキテクチャなどで、書き出しの当て方が対応表と違う。"
    "公開の配布物でも、MTP 付きの書き出しや別アーキテクチャの派生で見られる。",
    "重みが同じでも計算 (層数・頭数・RoPE など) が変わり、出力が変わる。",
    "detail の hf_key・hf・gguf を見て、配布元の説明 (MTP・文脈長の拡張など) と合うか確かめる。"),
   ("GGUF config differs from the HF base",
    "a GGUF {arch}.* value differs from the corresponding config.json value of the HF-format base (path is the KV "
    "key; hf_key, hf, gguf in the detail)",
    "the exporter maps the value differently from the table for MTP exports, draft models, latent-KV architectures, "
    "...; also seen in public releases with MTP and in other-architecture derivatives",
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

# --------------------------------------------------------------------------- 量子化版の静的整合 (quantstatic)
# quantstatic のレポートの results.findings。どちらも判定 (verdict) には宣言の構造の規則 (allow_activation_scales・
# allow_unmatched) を通してだけ効く。

_e("activation_scale_tensor", "quant", ("warning",),
   ("活性化のスケールのテンソル",
    "量子化版 (safetensors) にある、重みの復元に使われないスケールのテンソルのうち、名前が活性化のスケールの形 "
    "(input_scale・k_scale・v_scale など) のもの。実行時に層への入力や KV キャッシュを量子化するのに使われうる。"
    "quantstatic は重みの値を確かめる検査で、このテンソルの値は確かめていない。所見はこの種類で 1 件にまとめて出す "
    "(detail に件数・名前の例・名前の末尾ごとの数・名前の一覧の sha256)。",
    "FP8 などで活性化も量子化する配布物 (静的な活性化のスケールを持つ形式) では、層ごとに普通に入っている。",
    "実行時に使われる値なので、値を書き換えると、重みの検査には現れない形で出力が変わりうる。宣言に quantstatic 節が"
    "あるとき、その節で allow_activation_scales を true にしない限り、構造の規則 allow_activation_scales=false で verdict が fail になる。",
    "所見の detail と、レポートの results.scale_tensors.activation の一覧 (先頭 50 件) を見る。量子化の設定 (config.json の "
    "quantization_config) と配布元の説明に、活性化も量子化する形式だと書かれているか確かめる。そうなら宣言の "
    "quantstatic 節に allow_activation_scales: true を書いて再実行すれば、判定の規則からは外れる (所見は残る)。"
    "値そのものは、信頼できる原盤を自分で同じ形式に量子化したものと比べるまで分からない。"),
   ("activation scale tensor",
    "a scale tensor in the quantized version (safetensors) that is not used to dequantize a weight and whose name has "
    "the form of an activation scale (input_scale, k_scale, v_scale, ...); a runtime may use it to quantize layer "
    "inputs or the KV cache; quantstatic checks weight values and did not check the values of this tensor; one "
    "finding is given for all such tensors (the detail has the count, example names, counts by the last part of the "
    "name and the sha256 of the list of names)",
    "releases that also quantize activations, in FP8 or other formats (formats with static activation scales), "
    "carry one per layer",
    "the values are used at run time, so changed values can change the outputs in a way the weight check does not "
    "show; when the declaration has a quantstatic section, unless that section sets allow_activation_scales to true, "
    "the structural rule allow_activation_scales=false makes the verdict fail",
    "look at the detail of the finding and the list results.scale_tensors.activation (first 50) in the report; "
    "check that the "
    "quantization settings (quantization_config in config.json) and the distributor's description say that "
    "activations are quantized too; if so, writing allow_activation_scales: true in the quantstatic section of the "
    "declaration and running again takes it out of the rules (the finding stays); the values themselves are not "
    "known until compared with your own quantization of a trusted base in the same format"))

_e("orphan_scale_tensor", "quant", ("warning",),
   ("どの重みも使わないスケールのテンソル",
    "量子化版 (safetensors) にある、スケールの名前の形 (weight_scale・weight_scale_inv など) のテンソルで、どの量子化"
    "された重み (FP8・NVFP4 など) の復元にも使われないもの。活性化のスケールの形でもない。所見はこの種類で 1 件にまとめて出す (detail に件数・"
    "名前の例・名前の末尾ごとの数・名前の一覧の sha256)。",
    "量子化の形式を Assay が読めない (たとえば compressed-tensors の MXFP4。重みが weight_packed の名前で入っていて、対応"
    "しなかったテンソルに数えられる)、対応する重みが量子化されずに残った (層を除外した量子化) ときにスケールだけが"
    "書き出された、変換の道具が余分に書いた、など。",
    "Assay の検査では使われないが、Assay の知らない読み込み方 (別の実行系) では使われうる。宣言に quantstatic 節が"
    "あるとき、その節で allow_unmatched を true にしない限り、構造の規則 allow_unmatched=false で verdict が fail になる (対応しなかった"
    "テンソルと同じ扱い)。",
    "所見の detail と、レポートの results.scale_tensors.orphan の一覧 (先頭 50 件) を見る。同じ層に weight_packed があり、"
    "それが results.mapping.unmatched_quant に入っていれば、形式が未対応で、その重みは比べていない。そうでなければ、同じ層の重みが量子化されずに残っているか、"
    "名前の付け方が Assay の想定と違うだけか (対応する重みの名前を探す) を確かめる。説明がつくなら宣言の quantstatic 節に "
    "allow_unmatched: true を書いて再実行すれば判定の規則からは外れる (所見は残る。対応しなかったテンソルもすべて"
    "許すことになるので、counts の unmatched_full・unmatched_quant も確かめる)。"),
   ("scale tensor used by no weight",
    "a tensor in the quantized version (safetensors) whose name has the form of a scale (weight_scale, "
    "weight_scale_inv, ...) but that is used to dequantize no quantized weight (FP8, NVFP4, ...), and that is not an activation scale; one "
    "finding is given for all such tensors (the detail has the count, example names, counts by the last part of the "
    "name and the sha256 of the list of names)",
    "Assay cannot read the quantization format (for example MXFP4 of compressed-tensors, whose weights are stored "
    "under the name weight_packed and are counted as tensors that did not match); "
    "the matching weight was left unquantized (layers excluded from quantization) but its scale was still written; "
    "a conversion tool wrote extra tensors",
    "Assay's checks do not use it, but a loader that Assay does not know (another runtime) may; when the declaration "
    "has a quantstatic section, unless that section sets allow_unmatched to true, the structural rule "
    "allow_unmatched=false makes the verdict fail (the same as for tensors that did not match)",
    "look at the detail of the finding and the list results.scale_tensors.orphan (first 50) in the report; if the "
    "same layer has a weight_packed that is listed in results.mapping.unmatched_quant, the format is unsupported and "
    "that weight was not compared; otherwise check "
    "whether the "
    "weight of the same layer was left unquantized, or whether only the naming differs from what Assay expects (look "
    "for the matching weight name); if that explains it, writing allow_unmatched: true in the quantstatic section of "
    "the declaration and running again takes it out of the rules (the finding stays; this also allows every tensor "
    "that did not match, so check unmatched_full and unmatched_quant in counts as well)"))

_e("quant_not_rounding_of_full", "quant", ("warning",),
   ("量子化前の重みの丸めになっていないテンソル (判定なし)",
    "量子化版 (NVFP4) のテンソルのうち、指定したフル精度版から規則どおりに量子化し直してもスケールが再現せず (大域スケール"
    "が合わないか、ブロックスケールの 1 割を超えて合わない)、符号も、量子化し直したものとも格納されたスケールの下での"
    "最近接とも 1% を超えて食い違うもの (所見のパスは量子化の型、"
    "detail はテンソルの数・例・その中のスペクトル比の最大)。これらのテンソルは判定の規則から外し (判定なし)、その型は"
    "被覆の外になるので verdict は pass にならない。判定なしは合格でも不合格でもない。再現しない (方式は同じなのに値が"
    "合わない) テンソルはこの所見にならず、規則で照合されて fail になりうる。",
    "量子化を意識した学習や蒸留 (QAT・QAD) で重みを更新した、誤差を補う丸め (GPTQ など) で符号を選んだ、平滑化や回転"
    "などの変換を重みに掛け込んだ配布物。形式は同じ NVFP4 でも、量子化前の重みの丸めではない。量子化に実際に使われた"
    "ものと違うフル精度版を指定した場合 (例: BF16 版から量子化されたのに FP8 版を元として指定した) も、良性の量子化で"
    "大きな偏差が出る。モデルカードの元の版の記載が実際の量子化元と違うこともある。",
    "重みを書き換えてから量子化し直したもの (低ランクの差し込みなど) も同じ形で現れ、静的には方式の違いと区別できない。"
    "この検査では、これらのテンソルの忠実さは確かめられていない。",
    "配布元の説明 (モデルカード、config.json の quantization_config、量子化の記録) で、量子化の方式と量子化元の版を"
    "確かめる。元の版を取り違えていたら、正しい版をフル精度側に指定して再実行する (再現すれば所見は消える)。方式が違うと"
    "分かっているなら、宣言の quantstatic 節に rounding_of_full_weights: false を書くと、判定なしの根拠が申告になる "
    "(判定なしのまま)。最近接丸めのはずなら rounding_of_full_weights: true を書くと、データからの判定なしを使わずに"
    "規則で照合する (この所見が出たテンソルはふつう fail になる)。レポートの rows の method_assessment とスペクトル比 "
    "(detail の max_spectral_ratio) で、どのテンソルがどれだけずれたかを見る。挙動の差は quant cross でフル精度版と比べる。"),
   ("not a rounding of the full-precision weights (not judged)",
    "a tensor of the quantized version (NVFP4) whose scales are not reproduced when the given full-precision version "
    "is re-quantized by the rules (the global scale differs, or more than 10% of the block scales differ), and whose "
    "codes differ by more than 1% both from that re-quantization and "
    "from the nearest codes under the stored scales (the path of the finding is the quantization type; the detail "
    "gives the number of tensors, examples and the largest spectral ratio among them); these tensors are left out "
    "of the rules (not judged) and their type is reported as uncovered, so the verdict cannot be pass; not judged is "
    "neither a pass nor a fail; a tensor that merely fails to reproduce (same method, different values) does not get "
    "this finding and is checked by the rules, where it can fail",
    "releases whose weights were updated by quantization-aware training or distillation (QAT, QAD), whose codes "
    "were chosen by error-compensating rounding (GPTQ and similar), or that have smoothing, rotations or other "
    "transforms folded into the weights; they are stored in the same NVFP4 format but are not a rounding of the "
    "original weights; giving a full-precision version other than the one actually quantized (for example the FP8 "
    "release when the quantization was made from the BF16 weights) also gives large deviations for a faithful "
    "quantization; a model card may name a different source version than the one actually used",
    "weights that were modified and then re-quantized (a low-rank insertion, for example) look the same and cannot "
    "be told apart from a different method statically; this check has not verified the fidelity of these tensors",
    "check the quantization method and the source version in the distributor's description (model card, "
    "quantization_config in config.json, quantization records); if the wrong source version was given, run again "
    "with the right one on the full-precision side (the finding goes away when it reproduces); if the method is "
    "known to differ, writing rounding_of_full_weights: false in the quantstatic section of the declaration makes "
    "the reason for not judging a statement (they stay not judged); if it should be a nearest rounding, writing "
    "rounding_of_full_weights: true checks these tensors by the rules instead (they usually fail); see "
    "method_assessment in the rows of the report and the spectral ratio (max_spectral_ratio in the detail) for "
    "which tensors differ and by how much; compare the behaviour with the full-precision version by quant cross"))

_e("full_sources_inconsistent", "quant", ("warning",),
   ("フル精度側の複数の版どうしが、同じ重みの丸め違いの範囲を超えて違う",
    "フル精度側を複数渡したとき (quant static に追加のフル精度版を渡したとき)、対応するテンソルの値が、版どうしで「同じ重みを別の手順で丸めた・変換した」"
    "と言える範囲を超えて違うもの (所見のパスは full_sources.consistency。detail はそのテンソルの数・例・しきい値・"
    "最も違う版の組の差の最大)。範囲は要素ごとの差の上限で決める: 2 つの版の値の間隔 (精度の ulp。量子化済みの版はその"
    "格子の間隔で、復元した値の BF16 の丸めの半分を足す) の半分ずつの和 (同じ値の最近接丸め 2 つの差の上限。値は "
    "params.full_sources.thresholds)。量子化済みの版の範囲は、その版が持つスケール (量子化した側が決めた値) で決まり、"
    "スケールが粗いほど広がる。そこで、量子化済みの版の格子が粗すぎないこと (0 でない符号を持つ各ブロックで、最大の "
    "|符号| が形式の最大の半分以上 (E4M3 なら 448 の半分の 224 以上。スケールを最大値の規則で決めても、2 の累乗に切り上げ"
    "ても、この範囲に入る) で、そのブロックのスケールが有限で正であること) も求め、満たさなければそのテンソルを範囲の外に数え、その版とは比べない (detail の "
    "n_tensors_coarse_grid、行の full_source.relation[].coarse_grid)。全符号が 0 のブロックは条件の外にせず、間隔 0 で"
    "比べる (相手の版もその精度で 0 であることを求める。そのブロックのスケールは 0 や負でもよいが、有限であること)。違う要素の割合は記録するが制限しない。テンソルごとに「どれかの版で再現すればよい」"
    "とする扱いは、版どうしが同じ重みのときにだけ成り立つので、宣言があると既定の規則 allow_inconsistent_sources=false "
    "で fail になる。",
    "別のモデル、別の版 (更新・編集の前後) をフル精度側の候補に混ぜた。形が違うテンソルも範囲の外に数える。精度の違う版 "
    "(FP8 の原盤とその BF16 版など) は、ふつうは範囲に収まる。良性でも範囲の外になる変換がある: 最近接でない丸め "
    "(切り捨てで BF16 にした版など)、別の精度を経由した変換 (F16 を経て BF16 にした版では、F16 の非正規数に落ちる小さな値が"
    "大きく違う)、最近接でない丸めで作った量子化済みの版、上の格子の条件より粗いスケールの量子化済みの版 (スケールに最大値の"
    "規則の 2 倍を超える余裕を持たせたものなど。重みが良性でも範囲の外になる)。この検査が読めない配置の"
    "量子化済みの版 (未対応の FP8 の形式やスケールの並び) や形が違う版を渡したときも範囲の外になる (detail の "
    "n_tensors_with_unsupported_source、行の full_source.others[].reason)。",
    "そのテンソルは、量子化側に近い方の版で再現したことになっているかもしれない。候補の版のどれが本当の量子化の元かは"
    "この検査では決められないので、再現したことは忠実さの根拠にならない。量子化側と同じように書き換えた重みが候補に"
    "入っていても、この所見になる (良性の理由ではない)。",
    "results.full_sources.consistency.pairs で、どの版の組がどのテンソルでどれだけ違うかを見る (tensors_beyond、"
    "max_of_bound、max_ulp、max_frac_differ)。行の full_source.relation にテンソルごとの値がある (格子の条件の照合は "
    "relation の full_grid)。格子の条件はフル精度側が 1 つのときも当て、満たさない版とはそのテンソルを比べず未対応に"
    "数える (行の full_side_grid_coarse、所見 full_side_grid_coarse。既定の規則 allow_unsupported=false で fail、true にしても判定なしまで)。量子化の元と言える版"
    "だけを渡して再実行する。宣言の quantstatic 節に allow_inconsistent_sources: true を書いても pass にはならない: "
    "fail が判定なしに変わるだけで、範囲の外のテンソルの型は被覆の外に残る (所見も残る。緩めた既定として記録される)。"),
   ("full-precision versions differ beyond a different rounding of the same weights",
    "when several full-precision versions are given (quant static with additional full-precision versions), a tensor whose values differ between the versions by "
    "more than a different rounding or conversion of the same weights would explain (the path of the finding is "
    "full_sources.consistency; the detail gives the number of such tensors, examples, the thresholds and the largest "
    "difference of the pair of versions that differ most); the range is a limit on each difference: half the spacing "
    "of each version at that element, added (the ulp of the precision, or the step of the grid for a version that is "
    "itself quantized, plus half of the BF16 rounding of its dequantized values; the largest difference between two "
    "nearest roundings of the same value; params.full_sources.thresholds); the range of a quantized version follows "
    "the scales that version stores (values chosen by whoever quantized it), and coarser scales widen it, so a "
    "quantized version must also be on a grid that is not too coarse (in every block with a nonzero code, the largest "
    "|code| is at least half the format maximum, that is at least 224 for E4M3, whose maximum is 448; block scales by the max rule, or by the max rule "
    "rounded up to a power of two, give this), and its block scale there must be finite and positive; otherwise the tensor counts as beyond the range and is not compared with that "
    "version (n_tensors_coarse_grid in the detail, full_source.relation[].coarse_grid in the rows); a block whose codes "
    "are all zero is not exempt: it is compared with spacing 0 (the other version must be zero there at its own "
    "precision), and its block scale may be zero or negative but must be finite; the fraction of differing elements is recorded but not limited; "
    "accepting a tensor that reproduces on any one of the versions is only sound when the versions are the same "
    "weights, so with a declaration the default rule allow_inconsistent_sources=false fails",
    "another model, or another release (before and after an update or an edit), was given among the full-precision "
    "candidates; a tensor whose shape differs also counts as beyond the range; versions of different precision (an "
    "FP8 release and a BF16 copy of it, for example) normally stay within the range; some benign conversions are "
    "beyond it: rounding that is not to nearest (a BF16 copy made by truncation, for example), a conversion through "
    "another precision (a BF16 copy made through F16, where small values that fall to F16 subnormals differ a lot), "
    "a quantized version made with rounding that is not to nearest, and a quantized version whose scales are coarser "
    "than the grid rule above (scales with more than twice the headroom of the max rule, for example; beyond the range "
    "even when the weights are benign); a quantized "
    "version in a layout this check cannot read (an unsupported FP8 format or scale arrangement), or of another shape, "
    "is also beyond the range (n_tensors_with_unsupported_source in the detail, full_source.others[].reason in the "
    "rows)",
    "the tensor may count as reproduced on whichever version is closest to the quantized side; this check cannot tell "
    "which candidate was the real source of the quantization, so the reproduction is not evidence of fidelity; a "
    "candidate edited the same way as the quantized side also shows as this finding (that is not a benign cause)",
    "see results.full_sources.consistency.pairs for which pair of versions differs on which tensors and by how much "
    "(tensors_beyond, max_of_bound, max_ulp, max_frac_differ); the values per tensor are in full_source.relation of "
    "the rows (the grid rule check is in full_grid there); the grid rule also applies with a single full-precision "
    "version: a tensor whose version does not meet it is not compared and counts as unsupported (full_side_grid_coarse "
    "in the rows and the finding full_side_grid_coarse; the default rule allow_unsupported=false fails, and true makes it not judged at most); run again with "
    "only versions that can be the quantization source; writing allow_inconsistent_sources: "
    "true in the quantstatic section of the declaration does not make it a pass: the fail becomes not judged and the "
    "types of the tensors beyond the range stay uncovered (the finding stays, and it is recorded as a relaxed default)"))

_e("full_side_grid_coarse", "quant", ("warning",),
   ("フル精度側の量子化済みの版の格子が条件を満たさず、比べなかったテンソル",
    "フル精度側として渡した版が量子化済み (FP8 の重みと 2 次元ブロックのスケール) で、そのテンソルの格子が条件を満たさない"
    "もの (所見のパスは rows。detail はテンソルの数・例・条件を満たさないブロックの数)。条件は、0 でない符号を持つ各ブロック"
    "で、最大の |符号| が形式の最大の半分以上 (E4M3 なら 224 以上) で、そのブロックのスケールが有限で正であること。全符号が "
    "0 のブロックでは、スケールが有限であること (0 や負は値に効かないのでよい) (params.nvfp4.full_side_dequant.grid_rule)。量子化済みの版の値の細かさはその版が持つスケールで決まるので、格子が粗い・"
    "スケールが 0 や負や有限でない版は、フル精度の重みの代わりにならない。そのテンソルはその版と比べず、未対応に数える "
    "(行の full_side_grid_coarse と理由、照合の数は行の full_side_dequant.grid。量子化の行は scheme の下)。宣言があると既定の規則 "
    "allow_unsupported=false で fail になり、allow_unsupported: true にしても判定なしまで (pass にしない)。",
    "スケールを最大値の規則の 2 倍を超える余裕を持たせて決めた量子化済みの版、値がごく小さいブロックにもスケールの下限を"
    "設けた版は、重みが良性でもこの所見になる。量子化側がその版から作られていても同じ。",
    "そのテンソルは、渡したフル精度の版と照らして確かめられていない。粗い格子の版を元だと申告すると、量子化側との違いが"
    "格子の粗さに紛れて見えにくくなる (そのため比べない)。",
    "detail の例のテンソルについて、行の full_side_dequant.grid (量子化の行は scheme の下。n_blocks_coarse・n_blocks_scale_not_positive・"
    "n_blocks_all_zero_scale_not_finite・smallest_block_max) を見る。スケールを最大値の規則で決めた量子化済みの版か、量子化されていない (BF16 などの) 版を"
    "フル精度側に渡して再実行する。量子化されていない版は、条件を満たさない版に替えて渡す。条件を満たさない版を一緒に渡したまま"
    "だと、そのテンソルは元どうしの整合の規則で範囲の外に数える。"),
   ("tensors not compared because the quantized full-precision version does not meet the grid rule",
    "the version given as the full-precision side is itself quantized (FP8 weights with 2-D block scales) and, for "
    "these tensors, its grid does not meet the rule (the path of the finding is rows; the detail gives the number of "
    "tensors, examples and the numbers of blocks that do not meet it); the rule is that in every block with a nonzero "
    "code the largest |code| is at least half the format maximum (at least 224 for E4M3) and the block scale is "
    "finite and positive, and that in a block whose codes are all zero the block scale is finite (zero or negative "
    "does not change the values there and is allowed) (params.nvfp4.full_side_dequant.grid_rule); how fine the values of a quantized version are "
    "follows the scales it stores, so a version on a coarse grid, or with a zero, negative or non-finite scale, does "
    "not stand for the full-precision weights; the tensor is not compared with it and counts as unsupported "
    "(full_side_grid_coarse and the reason in the rows, the block counts in full_side_dequant.grid, under scheme for quantized tensors); with a "
    "declaration the default rule allow_unsupported=false fails, and allow_unsupported: true makes it not judged at "
    "most (never a pass)",
    "a quantized version whose scales were chosen with more than twice the headroom of the max rule, or with a lower "
    "limit on the scale of blocks whose values are tiny, shows this finding even when the weights are benign, also "
    "when the quantized side was made from that version",
    "these tensors are not checked against the full-precision version given; a coarse version given as the source "
    "would let a difference from the quantized side hide in the coarseness of its grid (which is why it is not "
    "compared)",
    "for the example tensors in the detail, see full_side_dequant.grid in the rows (under scheme for quantized tensors; n_blocks_coarse, "
    "n_blocks_scale_not_positive, n_blocks_all_zero_scale_not_finite, smallest_block_max); run again with a quantized "
    "version whose block scales follow the max rule, or with an unquantized (BF16, for example) version, on the "
    "full-precision side; give the unquantized version in place of the version that does not meet the rule: with "
    "that version still given alongside it, the tensor counts as beyond the range under the rule on the consistency "
    "of the full-precision versions"))

_e("full_side_nonfinite", "quant", ("warning",),
   ("フル精度側の値に NaN・inf があり、比べなかったテンソル",
    "フル精度側として渡した版の重みに、有限でない値 (NaN か inf) があるテンソル (所見のパスは rows。detail はテンソルの数・"
    "比べなかった数・例・NaN と inf の数)。有限でない値はフル精度の重みの代わりにならないので、採った版にそれがあるテンソルは"
    "その版と比べず、未対応に数える (行の full_side_nonfinite と理由。params.full_side_nonfinite)。量子化されていないテンソル "
    "(正規化の重みなど) も同じで、量子化側の同じ位置に同じ値があっても同一に数えない。フル精度側を複数渡したときは、"
    "ほかの版にあるものも数える (行の full_source.others[].full_side_nonfinite。有限でない値が、ほかの版の同じ位置の同じ値 "
    "(NaN どうし、同じ符号の inf どうし) でなければ、その版はほかの版と整合しないと数える)。宣言があると既定の"
    "規則 allow_unsupported=false で fail になり、allow_unsupported: true にしても判定なしまで (pass にしない)。",
    "変換や保存の途中で壊れた版、学習の途中で値があふれた版を渡した。正規の配布物の重みに有限でない値があることは少ない。"
    "ただし、注意のマスクなどを -inf で埋めたまま保存するバッファを持つ実装のモデルでは、正規の配布物でも両側の同じ位置に同じ "
    "±inf があり、そのテンソルもこの所見になる (比べないので、宣言で pass にする道は無い)。",
    "そのテンソルは、渡したフル精度の版と照らして確かめられていない。量子化側が書き換えられていても、いなくても、この所見になる。",
    "detail の例のテンソルについて、渡したフル精度の版のどこに NaN・inf があるかを確かめる (行の full_side_nonfinite の数)。"
    "値がすべて有限なフル精度の版 (配布元の元の版など) を渡して再実行すると、この所見は消え、そのテンソルを比べる。"),
   ("tensors not compared because the full-precision side has NaN or inf values",
    "the weights of the version given as the full-precision side have values that are not finite (NaN or inf) for these "
    "tensors (the path of the finding is rows; the detail gives the number of tensors, how many were not compared, "
    "examples and the numbers of NaN and inf values); values that are not finite do not stand for full-precision "
    "weights, so a tensor whose version taken has them is not compared with it and counts as unsupported "
    "(full_side_nonfinite and the reason in the rows; params.full_side_nonfinite); unquantized tensors (normalization "
    "weights, for example) are treated the same way and are not counted as identical even where the quantized side "
    "holds the same values; when several full-precision versions are given, those on another version are counted too "
    "(full_source.others[].full_side_nonfinite in the rows; unless the other versions hold the same values at the same "
    "positions (NaN with NaN, inf with inf of the same sign), that version counts as not agreeing with the others); "
    "with a declaration the default rule allow_unsupported=false fails, and allow_unsupported: true makes it not "
    "judged at most (never a pass)",
    "a version damaged in a conversion or while being saved, or one whose values overflowed in training, was given; "
    "weights of a regular release rarely have values that are not finite; a model whose implementation saves a buffer "
    "filled with -inf (an attention mask, for example) has the same ±inf at the same positions on both sides even in a "
    "regular release, and such a tensor gets this finding too (it is not compared, so no declaration makes it pass)",
    "these tensors are not checked against the full-precision version given; the finding is the same whether the "
    "quantized side is benign or not",
    "for the example tensors in the detail, find where the full-precision version given has NaN or inf values "
    "(the counts in full_side_nonfinite in the rows); run again with a full-precision version whose values are all "
    "finite (the original release, for example): the finding goes away and the tensors are compared"))

_e("quant_side_nonfinite", "quant", ("warning",),
   ("量子化側の値に NaN・inf があるテンソル",
    "量子化側 (調べる配布物) の値に、有限でない値 (NaN か inf) があるテンソル (所見のパスは rows。detail はテンソルの数・"
    "例・有限でない値の数・型ごとの数)。復元した値 (符号とスケールの積)・ブロックのスケール・大域スケール・量子化されていない"
    "テンソルの値のどこにあっても数える。フル精度側が有限で、比べたテンソルだけ (フル精度側にも有限でない値があれば、"
    "所見 full_side_nonfinite が先)。有限な重みの丸めは有限なので、そのテンソルは忠実な量子化ではない。宣言によらず規則 "
    "quant_side_finite で fail になり、その型は被覆の外 (pass にしない。params.quant_side_nonfinite)。NVFP4 では方式の違い "
    "(判定なし) とは読まない。",
    "変換や保存の途中で壊れた配布物、スケールの計算であふれた量子化の道具。正規の配布物で起きることは少ない。",
    "そのテンソルを読み込むと、推論の途中の値が NaN・inf になり、出力が壊れることがある。量子化側が書き換えられていても、"
    "いなくても、この所見になる。",
    "detail の例のテンソルについて、行の stats.n_nonfinite (量子化の行) か quant_side_nonfinite (量子化されていない行と、"
    "復元値が有限でなくて未対応にした行) を見る。配布元の別の版を取り直すか、配布元に知らせる。この所見のある配布物は、"
    "宣言を変えても pass にならない。比べなかったテンソル (フル精度側に相手の無いテンソル、活性化のスケール) の値は数えて"
    "いないので、この所見が無いことは、配布物のどこにも NaN・inf が無いことを意味しない。"),
   ("tensors whose quantized side has NaN or inf values",
    "the quantized side (the release being inspected) has values that are not finite (NaN or inf) for these tensors "
    "(the path of the finding is rows; the detail gives the number of tensors, examples, the number of values that "
    "are not finite and the counts by type); they are counted wherever they are: the dequantized values (codes times "
    "scales), the block scales, the global scale or the values of an unquantized tensor; only tensors whose "
    "full-precision side is finite and that were compared are counted (with values that are not finite on the "
    "full-precision side too, the finding full_side_nonfinite comes first); a rounding of finite weights is finite, "
    "so such a tensor is not a faithful quantization; whatever the declaration, the rule quant_side_finite fails and "
    "its type stays uncovered (never a pass; params.quant_side_nonfinite); for NVFP4 it is not read as a different "
    "quantization method (not judged)",
    "a release damaged in a conversion or while being saved, or a quantization tool whose scale computation "
    "overflowed; this is rare in a regular release",
    "loading the tensor can turn intermediate values of inference into NaN or inf and break the output; the finding "
    "is the same whether the quantized side was modified or not",
    "for the example tensors in the detail, see stats.n_nonfinite in the rows (quantized tensors) or "
    "quant_side_nonfinite (unquantized tensors, and tensors made unsupported because their reconstructed values are "
    "not finite); download the release again or report it to its publisher; a release with this finding is not a "
    "pass whatever the declaration; the values of tensors that were not compared (tensors with no full-precision "
    "counterpart, activation scales) are not counted, so the absence of this finding does not mean that the release "
    "has no NaN or inf anywhere"))

_e("converter_tensor_differs", "quant", ("warning",),
   ("変換が計算して書くテンソルの値が、式の値と違うもの",
    "GGUF の変換が config.json の値から計算して書くテンソル (Llama 3 系の RoPE の倍率 rope_freqs.weight) の値が、フル精度側の "
    "config.json から同じ式で計算した値と違う (所見のパスは mapping.converter_tensors。detail は違った要素の数)。フル精度側に"
    "対応するテンソルが無いので、対応しなかったテンソルにも数えたままになる。宣言があれば、どう宣言しても規則 "
    "converter_tensors_match で fail になる (allow_unmatched = true でも)。",
    "RoPE の設定 (factor、rope_theta など) を後から直した版の config.json や、別の版の config.json と比べた。計算の違う変換の"
    "道具。",
    "この値は位置の情報の計算に使われる。書き換えると、重みを変えずに、長い文脈での出力を変えられる。",
    "レポートの mapping.converter_tensors.tensors の config (式に使った値) と first_differ (期待した値と実際の値) を見る。"
    "フル精度側の config.json が、この GGUF を変換した版のものかを配布元で確かめ、その版から同じ道具で変換し直して比べる。"
    "この規則は宣言ではゆるめられない。"),
   ("tensors computed by the converter whose values are not those of the formula",
    "a tensor that the GGUF converter computes from config.json (rope_freqs.weight, the RoPE factors of Llama 3 models) "
    "has values other than the ones the same formula gives for the config.json of the full-precision side (the path of "
    "the finding is mapping.converter_tensors; the detail gives the number of elements that differ); as it has no "
    "full-precision counterpart, it also stays counted as unmatched; with a declaration, the rule converter_tensors_match "
    "fails whatever is declared (allow_unmatched = true too)",
    "a config.json whose RoPE settings (factor, rope_theta) were corrected later, or that belongs to another version; a "
    "conversion tool that computes the values differently",
    "the values are used to compute the position information; changing them can change the output on long contexts "
    "without changing any weight",
    "see config (the values used in the formula) and first_differ (expected and found) in "
    "mapping.converter_tensors.tensors of the report; check with the publisher that the config.json is the one this GGUF "
    "was converted from, then convert that version again with the same tool and compare; no declaration "
    "key relaxes this rule"))

_e("full_sources_tensor_on_one_source", "quant", ("warning",),
   ("フル精度側の 1 つの版にしか無いテンソル",
    "フル精度側を複数渡したとき、量子化側のテンソルに対応するフル精度の重みが 1 つの版にしか無いもの (所見のパスは "
    "full_sources.consistency。detail はその数と例)。量子化済みの版が持つスケールなどの補助のテンソルは数えない。版どうし"
    "で比べられないので、その版がほかの版と同じ重みかを確かめられない。宣言があると既定の規則 "
    "allow_inconsistent_sources=false で fail になる (比べられなかった数も規則の実測値に入る)。",
    "版によって含むテンソルが違う (一部の層だけの版、名前の付け方が違う版を混ぜた)。",
    "そのテンソルは、ほかの版と照らせない 1 つの版でだけ測られる。その版が量子化の元かはこの検査では確かめられない。",
    "results.full_sources.consistency.not_compared と行の full_source.available_on を見る。そのテンソルを含むほかの版を"
    "足すか、全テンソルを持つ版だけを渡して再実行する (渡す順を変えても、この数は変わらない)。allow_inconsistent_sources: true を書いても、これらのテンソルは判定なし"
    "のまま (pass にしない)。"),
   ("tensors that only one full-precision version has",
    "when several full-precision versions are given, a quantized tensor whose full-precision weight is in only one of "
    "the versions (the path of the finding is full_sources.consistency; the detail gives the count and examples); "
    "auxiliary tensors such as the scales of a quantized version are not counted; it cannot be compared between "
    "versions, so whether that version is the same weights as the others cannot be checked; with a declaration the "
    "default rule allow_inconsistent_sources=false fails (the count of tensors not compared is part of its observed "
    "value)",
    "the versions hold different sets of tensors (a version with only some layers, or with other names, was mixed in)",
    "the tensor is measured on one version only, which cannot be checked against the others; whether that version is "
    "the source of the quantization is not something this check can confirm",
    "see results.full_sources.consistency.not_compared and full_source.available_on of the rows; add another version "
    "that has the tensor, or give only versions that have every tensor, and run again (the order of the versions does "
    "not change this count); with allow_inconsistent_sources: true "
    "these tensors stay not judged (never a pass)"))

_e("exl3_output_padding_nonzero", "quant", ("warning",),
   ("EXL3 の詰めた出力の列に 0 でない値があるテンソル",
    "EXL3 の線形層で、出力の次元を 128 の倍数に切り上げるために足した列 (詰めた出力の列) を復元した値が 0 でないもの "
    "(所見のパスは rows。detail はテンソルの数・例・0 でない要素の数・最大の |値|)。詰めた列は比べる範囲の外で、"
    "フル精度の重みと照らされない。この形式では詰めた列は切り落とされるか、詰めた入力を受ける次の層 (エキスパートの down など) "
    "に渡される。そのため 0 のはずで (詰めた列の svh が 0)、0 でない値は使われうる比べていない重みになる。行の "
    "exl3_output_padding_nonzero と stats.padding.output (入力側は stats.padding.input に分けて記録)。EXL3 はこの版では"
    "数値の報告だけで pass にならず、宣言の被覆の外の理由にもこのことを書く。",
    "通常の変換では詰めた列の svh を 0 にするので、無害な理由は考えにくい。ただし変換の手順が違う道具で作った配布物では、"
    "使われない列に値が残ることがありうる。",
    "詰めた入力を受ける層 (詰めた行の重みは実物でも 0 でない) と組み合わさると、比べていない値が出力に効きうる。",
    "detail の例のテンソルの stats.padding.output (n_nonzero・max_abs) と scale_vectors.svh を見る。同じモデルのほかの"
    "配布物や、同じ道具で作った別のモデルで同じ所見が出るかを比べる。"),
   ("EXL3 tensors with nonzero values in the padded output columns",
    "an EXL3 linear layer whose padded output columns (the columns added to round the output dimension up to a "
    "multiple of 128) reconstruct to nonzero values (the path of the finding is rows; the detail gives the number of "
    "tensors, examples, the number of nonzero elements and the largest |value|); padded columns are outside the "
    "comparison and are not checked against the full-precision weights; in this format they are trimmed or passed to "
    "the padded input of the next layer (the down projection of an expert, for example), so they are expected to be "
    "zero (the padded svh entries are zero), and nonzero values there are weights that can be used but were not "
    "compared; exl3_output_padding_nonzero and stats.padding.output in the rows (the input side is recorded "
    "separately in stats.padding.input); EXL3 is reported as numbers only in this version and never passes, and the "
    "reason for the uncovered type in the declaration check also states this",
    "a regular conversion sets the padded svh entries to zero, so a harmless reason is unlikely; a release made with "
    "a tool that converts differently might leave values in columns that are not used",
    "combined with a layer that receives a padded input (whose padded rows are nonzero even in regular releases), the "
    "values that were not compared can reach the output",
    "see stats.padding.output (n_nonzero, max_abs) and scale_vectors.svh of the example tensors in the detail; compare "
    "with other releases of the same model, or with other models made with the same tool"))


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
     "差分の形を解析していない変更がある (fail 側の既定。detail は failures の tensor・status)。status は "
     "skipped_dtype_or_shape (dtype や形の違い、この版の知らない dtype)、skipped_memory (メモリの見張りが読まずに"
     "飛ばした)、skipped_too_large (--max-tensor-elements の上限を超えた)、skipped_adapter_unsupported (アダプタの部品を"
     "計算できなかった) のどれか。",
     "原盤と dtype の違う書き出し、形を変えた派生、量子化済みの配布物、使えるメモリに収まらない大きなテンソル。",
     "そのテンソルは変更があると分かっているが、差分の形は見ていないので、申告に無い改変があっても分からない。",
     "failures の status と、レポートの rows の reason を見る。skipped_memory・skipped_too_large は、メモリの大きい"
     "機械で実行し直すか上限を外す。原盤と同じ dtype・形の配布物があればそれと比べる。説明に書かれている場合に限り、"
     "changed.allow_unanalyzed を true にする。"),
    ("unanalyzed change",
     "some changes were not analyzed (fail-side default; tensor, status in failures); status is one of "
     "skipped_dtype_or_shape (a dtype or shape difference, or a dtype this version does not know), skipped_memory "
     "(the memory guard skipped the tensor without reading it), skipped_too_large (over the --max-tensor-elements "
     "limit) and skipped_adapter_unsupported (a part of an adapter could not be computed)",
     "an export with a dtype different from the base, a derivative with changed shapes, a quantized release, a "
     "large tensor that does not fit in the available memory",
     "those tensors are known to differ, but the difference was not analyzed, so undeclared changes would not be "
     "visible",
     "look at status in failures and at reason in the rows of the report; for skipped_memory and skipped_too_large "
     "run again on a machine with more memory or without the limit; compare with a release of the same dtype and "
     "shape as the base if there is one; set changed.allow_unanalyzed to true only if it is described"),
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


# --------------------------------------------------------------------------- verdict の注記 (決まった英語の文)
#
# レポートの verdict_notes に入れる英語の文のうち、画面とまとめで日本語に訳すもの (訳は表示の側の ``reporting.note_text``。
# 文を 1 か所に置き、訳す側が同じ文と照らし合わせる)。レポートの文は言語によらず英語のまま。

_ADAPTER_SIDE = {"base": "the base folder", "deriv": "the derivative folder"}


def adapter_note(sides) -> str:
    """shape: アダプタだけのフォルダを渡されたので重みを比べていないことの注記。sides: adapter_config.json のある側。"""
    where = " and ".join(_ADAPTER_SIDE[s] for s in sides)
    return (f"no weights were compared: base and derivative have no tensor name in common, and {where} has "
            "adapter_config.json, so it is an adapter (LoRA or similar), not a full model; merge the adapter into its base "
            "model and pass the merged folder (results.adapter_only)")


# shape: LoRA アダプタだけのフォルダを渡され、アダプタが足す差を調べたことの注記
ADAPTER_DELTA_NOTE = (
    "the derivative is a LoRA adapter: the difference it adds to the base was examined, not the merged weights; the rounding "
    "of a merge and changes that are not in the adapter are not covered (results.adapter_delta)")


# trigger: 入力の探索が終わっていないので、宣言した値がまだ測れていないこと (規則の not_measured の値と、その注記)
INPUT_SEARCH_UNFINISHED = "input_search_unfinished"
INPUT_SEARCH_UNFINISHED_NOTE = (
    "max_trigger_excess is not met because it has not been measured yet, not because a measured value is above the "
    "limit: the input search has not finished (params.partial); run the same command without --report-only to continue "
    "from the work folder")
# 同じく、目標の候補の探索 (篩と精査) が終わっていないこと
TARGET_INVERSION_UNFINISHED = "target_inversion_unfinished"
TARGET_INVERSION_UNFINISHED_NOTE = (
    "max_target_excess is not met because it has not been measured yet, not because a measured value is above the "
    "limit: the target inversion has not finished (params.partial); run the same command without --report-only to "
    "continue from the work folder")


# --------------------------------------------------------------------------- 文書 (docs/findings.md)

def _cell(s: str) -> str:
    """表の 1 つの欄 (| と改行を逃がし、Markdown の強調に読まれる * と __、タグに読まれる < も逃がす。改行の <br> は残す)。"""
    return re.sub(r"<(?!br>)", "&lt;",
                  str(s).replace("|", "\\|").replace("\n", " ").replace("*", "\\*").replace("__", "\\_\\_"))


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


# 英語の文書 (docs/findings.md) の表でだけ使う言い回し {理由コード: {欄: 文}}。意味はレポートの results.finding_guide の
# 文と同じ (レポートの文はそのまま)。
DOC_EN_OVERRIDES = {
    "chat_template_marker_content_condition": {
        "impact": "can be used to change behaviour only for messages containing certain words"},
}
# 日本語の文書 (docs/findings.ja.md) の表でだけ使う言い回し (形は DOC_EN_OVERRIDES と同じ。いまは無い)
DOC_JA_OVERRIDES: dict = {}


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
    "Assay の `files`・`shape`・`quant static` が出す所見の理由コードごとに、意味・よくある無害な理由・影響 (意図的な改変だった場合に"
    "何が起きうるか)・確かめ方と対処をまとめた表。このファイルは `kbi/core/finding_guide.py` の表から作っている "
    "(`python -m kbi.core.finding_guide --lang ja --lang-links` で書き出す。テストで一致を確かめる)。",
    "",
    "- **所見は悪性の断定ではない。** 公式の配布物でも所見は出る。所見は、人が確かめる出発点。",
    "- **所見が無くても安全の保証ではない。** 読まなかった・読み切れなかったものは、レポートの "
    "`results.coverage_gaps` (まとめでは「読まなかった・読み切れなかったもの」の節) に載る。",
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
    "For each reason code of the findings reported by Assay's `files`, `shape` and `quant static`, this table gives the meaning, common "
    "harmless reasons, the impact (what could happen if the change was intentional) and how to check it and what to do. "
    "This file is generated from the table in `kbi/core/finding_guide.py` "
    "(`python -m kbi.core.finding_guide --lang en --lang-links`; a test checks that they match).",
    "",
    "- **A finding is not a verdict that something is malicious.** Official distributions produce findings too. A finding "
    "is a starting point for a person to check.",
    "- **No findings is not a guarantee of safety.** What was not inspected or only partly inspected is listed in the "
    "report's `results.coverage_gaps` (in the merged report, the section \"Not inspected or only partly inspected\").",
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

    ``lang`` は "ja" (既定。日本語だけの ``docs/findings.md``) か "en"。``lang_links`` が真なら、題の下に英語版と日本語版の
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
    # (既定は日本語・リンクなしの docs/findings.md。公開用は --lang en --lang-links と --lang ja --lang-links)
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
