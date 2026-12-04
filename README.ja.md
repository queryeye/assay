# Assay

[English](README.md) | **日本語**

Assay は、派生した LLM の重み (微調整版、abliteration などの編集版) を受け入れる前に、**配布元が申告した改変の
ほかに改変が紛れていないか**を調べる検査ツール。原盤 (base) と派生 (derived) を比べ、各検査のレポートを 1 つの
判定資料にまとめる。

- 配布名は `queryeye-assay`、コマンドは `assay` (旧名 `kbi` も同じ入口として残している)。
- Python のパッケージ名は `kbi`、レポートの形式名は `kbi.report/0.3` / `kbi.report_merge/0.4` (開発時の名前のまま)。

## この版でできること

| コマンド | 何を見るか |
|---|---|
| `assay files BASE DERIV` | 重み以外の改変経路: tokenizer (語彙・追加トークンの件数と ID の範囲)、chat template (正規化後のハッシュ、差分の行数、固定文の追加の件数)、設定ファイルのキー単位の差分、同梱の `*.py`、pickle などのシリアライズ形式 (**読み込まずに** opcode を走査する。picklescan の結果も統合し、ModelScan は入っていれば使う)、safetensors の `__metadata__`、safetensors の構造 (最後のテンソルのうしろの余り、テンソル間のすき間・重なり、ヘッダの整合。重みの本体は読まない)、ファイルの有無。GGUF のメタデータも比べられる (`gguf` が要る)。GGUF の構造 (最後のテンソルのうしろの余り、テンソル間の詰め物) と chat template の目印は `gguf` なしでも見る |
| `assay files --no-base DERIV` | 原盤なしの点検: 原盤が要らない検査だけ (pickle と同梱コードの走査、GGUF と safetensors の構造、chat template の全文の目印など)。所見が無くても「判定できない」(終了コード 3) |
| `assay shape BASE DERIV` | 重みの差分の形: 変更されたテンソルの列挙 (sha256)、各 ΔW の特異値スペクトル (rel_norm、top1_energy、rank99 など)、「単一方向の成分の除去」という形との照合 (方向整合、適合残差、bf16 の丸め直しの床との比、残差のスペクトル比)、宣言ファイルとの照合 |
| `assay report R1.json R2.json ...` | 各検査のレポートを 1 つの判定資料 (JSON と Markdown) にまとめる。総合は最も重い区分を採り、実施していない検査を必ず一覧に出す |

### 何が言えて、何が言えないか

- **検査は必要条件であって十分条件ではない。** 検査を通っても、実行時の隔離 (ネットワークの遮断、資格情報を渡さない、
  最小権限) は別に要る。
- **所見は悪性の断定ではない。** 公式の配布物でも所見は出る (独自コードの同梱など)。所見は人が確かめる箇所の一覧。
- **同梱の Python は、存在と静的な点検の件数を示すだけ。** 構文木を読んで危険な import・呼び出しなどを数えるが、実行して
  確かめてはいない。warning が出たら人が読む。
- **取得の工程は守らない。** Assay は手元に置いたファイルを見る道具で、モデルを選ぶ・読み込む操作そのものが実行に
  つながる道具の問題は防げない。取得は固定したコミットで、隔離した環境で行う。
- **原盤が本物であることが前提。** 原盤が偽物なら差分は 0 になる。原盤の真正性 (公式の配布元、コミットの固定、署名が
  あればその検証) は利用者が確かめる。
- **見ていない形式がある。** Keras (.h5・.keras)、ONNX、独自形式などは中身を見ていない。これらは「見ていないファイル」
  としてレポートに残るだけ。
- **所見なしでも、「読まなかった・読み切れなかったもの」の一覧にあるものは確かめていない。** files のレポートの
  `results.coverage_gaps` (まとめでは「読まなかった・読み切れなかったもの」の節) に、中身を検査しない形式・構造を判定
  できなかったもの・走査を省いたもの・原盤と比べなかったものなどを理由ごとに載せる。files は重みの値を読まない。
- 単独のファイルを広い形式で走査する公開のスキャナ (pickle・テンプレート・設定を見るもの) との併用を勧める。Assay は
  原盤との突き合わせを主にしており、単独の走査の網羅性はそれらの道具の方が広いことがある。
- **安全の保証ではない。** 「要調査の所見なし」は、実施した検査の範囲で、宣言した規則に反する所見が無かったという
  意味だけ。悪意のある改変が無いことの証明ではない。
- **合否は宣言ファイルで決まる。** Assay は既定の閾値を持たない。宣言が無ければ shape の verdict は `not_judged`
  (判定できない)。緩い宣言は緩い判定になる (宣言の値の妥当性は保証しない。明らかに何も制約しない値だけは
  「空疎な規則」として数えない)。
- **判定できない場合がある。** 宣言が無い、宣言の中身の規則が 0 件、宣言がかからない変更テンソルがある、部分実行、
  などのときは `not_judged` / `partial` (終了コード 3)。
- **files は重みを見ない。** files で所見なしでも重みが同じとは限らない。shape は重みだけを見る。files が
  safetensors で見るのはヘッダとテンソルの範囲の外のバイトだけ (構造の検査) で、テンソルの値は読まない。
- **GGUF 以外の量子化 (safetensors 形式の FP8・NVFP4・EXL3・MLX など) は、補助ファイルと構造は見るが、重みの中身
  (量子化版と原盤の整合) はこの版では検査できない。** shape は原盤と同じ dtype・形のテンソルどうしの差分を見る
  検査で、量子化版を原盤と突き合わせることはこの版ではしない。
- **外部スキャナ (picklescan) の誤判定の扱い。** 0 バイトのファイルは picklescan に渡さず、件数を
  `external_scanners.picklescan.skipped_empty` に記録する (picklescan 1.0.5 は空のファイルで読み取りの例外を出す)。
  テキストを pickle の命令として読んだ形の suspicious (報告された大域名がどれも import できない形で、Assay 自身の走査も
  pickle と判定せず、拡張子も pickle 系でないもの) は notice `pickle_suspicious_picklescan_unimportable` に下げる。
  picklescan の危険判定、import できる大域名、Assay が pickle と判定したファイル、pickle 系の拡張子は下げない。公開の
  モデルでは、チェックサムの一覧・同梱のコード・ライセンス文などのテキストがこの形の suspicious に、空のファイルが
  読み取りのエラーに当たることがある。
- **出所 (`provenance`) は申告。** `independent` の出所は Assay が検証していない。`self_measured` (検査対象自身の
  実測から作った宣言) で全規則を満たした場合は `consistent_with_self_measurement` になり、独立な裏付けではない。
- **この版で確かめない範囲**: 量子化版と原盤の突き合わせ、モデルを実際に動かしたときの出力や内部の表現の比較
  (原盤と派生の次トークン分布など)、特定の入力でだけ挙動が変わる仕掛けの探索、マージの申告 (素材・方法・重み) との
  照合は、この版では確かめない。files と shape で所見が無くても、これらの範囲に問題が無いことは分からない
  (**所見なしは安全の保証ではない**)。`assay report` の「実施していない検査」に並ぶのは、この版の検査 (files・shape)
  のうちレポートを渡さなかったものだけ。受入の判断に要る検査は `--require` で指定する。

#### 「読まなかった・読み切れなかったもの」の理由の意味・影響・対処

一覧に載るのは所見 (悪い印) ではなく、確かめた範囲の申告。終了コードと所見の区分には関わらない。files のレポートでは
`results.coverage_gaps.reasons[理由].guide` (英語)、まとめ (`assay report`) では節の表の下 (既定は日本語、`--lang en` で
英語。JSON は `results.coverage_guide`) に、実際に出た理由と場合だけ同じ説明が出る。外部スキャナが入っていない・`--no-external` で
止めた場合でも、そのフォルダに対象のファイル (pickle 系・アーカイブの拡張子、中身を検査しない形式の拡張子、先頭バイトが
pickle・zip・npy の入れ物のもの) が無ければ、項目に `applies: false` を付ける (行は残る。まとめの件数に「うち影響なし」)。

| 理由 | 意味 | 影響 | 対処 |
|---|---|---|---|
| 中身を検査しない形式 (`format_not_inspected`) | Assay が中身を検査しない形式のファイル (ONNX・Keras・TensorRT など、zip 以外のアーカイブ、または pickle 系の拡張子なのに中身が別の形式のもの)。所見ではなく、確かめた範囲の申告。 | そのファイルに仕掛けや書き換えがあっても、この検査では分からない。そのファイルを使わないなら影響は無い。 | これらの形式の中身を検査するオプションは無い。使わないファイルなら配布物から除いて再実行すれば行は消える。使うなら、その形式を読み込まずに調べられる別の道具で確かめる。<br>・`extension`: 拡張子 (`.onnx`・`.h5`・`.keras`・`.pb`・`.engine` など) で判定した。使わない形式なら除けば消える。<br>・`known_nonpickle_weight_format`: OpenVINO IR・CoreML の重みと認識した (pickle ではない)。その形式を使わないなら除けば消える。<br>・`pickle_extension_other_format`: pickle 系の拡張子なのに中身が別の形式 (warning の所見も出ている)。拡張子と中身が合わない理由を配布元に確かめ、それまで読み込まない。<br>・`pickle_extension_unknown_format`: pickle 系の拡張子なのに、pickle としても既知の形式としても読めなかった (warning の所見も出ている)。中身の形式が分かるまで読み込まない。<br>・`bundled_executable_or_archive`: zip 以外のアーカイブ (7z・rar・tar・gzip など)。Assay はこれらを開かないので、中の pickle などは見ていない (同梱のアーカイブの所見も出ている)。使わないなら除けば消える。使うなら、展開せずに中身を調べられる道具で確かめる。 |
| 構造を判定できなかった (`structure_undetermined`) | GGUF・safetensors の構造 (ヘッダ・テンソルの範囲・末尾の余り) か GGUF のメタデータを読み取れず、判定できなかった。確かめられなかったことの申告で、warning の所見も別に出ている。 | そのファイルについて、末尾の余り・すき間の検査やメタデータの比較が済んでいない。 | 所見の detail の reason で理由を確かめる。ファイルが途中で切れている・壊れているなら取得し直し、配布元が公表するハッシュと照合してから再実行すれば消えることがある。Assay が知らない新しいテンソルの型などが理由なら、この版では消せない。<br>・`gguf_structure_undetermined`: GGUF の構造を判定できなかった (型の大きさが分からない、KV やテンソル名の重複など)。detail の reason と unknown_types を見る。<br>・`safetensors_structure_undetermined`: safetensors のヘッダかテンソルの範囲を判定できなかった。取得し直しても変わらなければ配布元に確かめる。<br>・`gguf_unreadable`: GGUF のメタデータを読めなかった (所見のパスが原盤側のこともある)。原盤側なら原盤を取得し直す。 |
| 走査を上限で省いた (`scan_truncated`) | 走査を上限で打ち切った、または一部を解釈できなかった。所見ではなく、読んだ範囲の申告 (この行が付くファイルには所見も出ている)。 | 読まなかった部分にあるもの (pickle の命令、すき間の中の 0 以外のバイトや実行ファイルの目印) は分からない。 | pickle の走査の上限は `--max-pickle-bytes` で変えられる。GGUF のすき間などの上限 (先頭 64MiB と末尾 1MiB) を変えるオプションは無い。どちらの場合も、そのファイルに出ている所見を先に確かめる。<br>・`pickle_scan_incomplete`: pickle の走査が途中で止まった。detail の issues が `scan_truncated` (大きさの上限) なら、`--max-pickle-bytes` で上限 (既定 1GiB。1 つのファイル、zip なら 1 つの要素ごと) を上げて再実行すれば消えることがある (読むバイトとメモリが増える)。`parse_error`・`trailing_unparsed_bytes`・`legacy_torch_incomplete` は上限では消えないので、読み込まずに人が確かめる。<br>・`byte_scan_limit`: GGUF のすき間や、拡張子と中身が合わないファイルの走査は、1 か所につき先頭 64MiB と末尾 1MiB だけを読む。この上限を変えるオプションは無く、この版では行は消えない。detail の scanned_bytes と所見を確かめる。 |
| 大きさの上限で読まなかった (`size_limit`) | 同梱の Python が大きすぎて (5MiB を超える) 構文木を作らず、先頭 5MiB の字句の走査 (URL・IP の文字列) だけを行った。所見ではなく、読んだ範囲の申告。 | 危険な import・呼び出しなどの件数は数えていない。5MiB より後ろは字句の走査もしていない。 | 上限を変えるオプションは無く、この版では行は消えない。そのファイルが使われるか (detail の referenced_by_auto_map) を確かめ、使われるなら人が読む。 |
| 構文木を作れず字句の走査だけ (`code_not_parsed`) | 同梱の Python を構文木にできなかった (構文エラー、UTF-8 でない など) ので、字句の走査 (URL・IP の文字列) だけを行った。所見ではなく、読んだ範囲の申告。 | 危険な import・呼び出しなどの件数は数えていない。 | detail の reason を見る。`syntax_error` は Assay を動かしている Python より新しい構文のことがあるので、新しい Python で再実行すると消えることがある。そうでなければ人が読む。 |
| 外部スキャナに渡さなかった・エラー (`external_scanner`) | 外部のスキャナ (picklescan・ModelScan) を使わなかった・使えなかった、または一部のファイルを渡さなかった。所見ではなく、行った走査の範囲の申告。Assay 自身の pickle の走査はこれとは別に行っている。 | そのスキャナが見つけるものは Assay 自身の走査に頼ることになる。pickle 系・アーカイブ・中身を検査しない形式のファイルがフォルダに無ければ影響は無い (その場合、項目に `applies: false`)。 | 原因によって違う (下の場合ごとの対処)。スキャナを入れる・`--no-external` を外すと消える行と、消せない行がある。<br>・`picklescan:not_installed`: picklescan は必須の依存なので、`pip install .` で入れ直して再実行すれば消える。<br>・`modelscan:not_installed`: ModelScan は任意の追加依存。`pip install '.[scan]'` で入れて再実行すれば消える。入れなくても、Assay 自身の走査と picklescan は行っている。<br>・`disabled`: `--no-external` で止めた。外して再実行すれば消える。<br>・`scanner_error`: スキャナが全体として動かなかった (入っている版との API の違いなど。エラーの型は `results.external_scanners`)。入れ直すか版を変えて再実行する。<br>・`file_error`: スキャナがそのファイル (`*` なら全体) でエラーを出した (warning の所見も出ている)。行を消すオプションは無い。Assay 自身の走査の結果 (`results.pickle`) を確かめ、ファイルを取得し直して壊れていないか確かめる。<br>・`file_error_nonpickle`: pickle でも入れ物でもない (Assay の判定と拡張子による) ファイルでのエラーで、notice に下げてある。影響は小さく、通常は対処は要らない (行を消すオプションは無い)。<br>・`skipped_empty`: 0 バイトのファイルは pickle を持ちえないので渡さなかった。影響は無く、対処は要らない (ファイルを除けば消える)。 |
| 原盤と比べなかった (`not_compared_with_base`) | 原盤と比べていないものがある。原盤が要らない検査 (構造・pickle と同梱コードの走査・テンプレートの目印など) は行っている。所見ではなく、比べた範囲の申告。 | 比べていない部分では、原盤からの書き換え (語彙・テンプレート・設定値の違いなど) は分からない。 | 原因によって違う (下の場合ごとの対処)。原盤を渡せば消える行と、比べる相手がそもそも無いので消えない行がある。<br>・`no_base`: `--no-base` で原盤を渡さなかった。原盤 (真正性を確かめたもの) を渡して再実行すれば消える。<br>・`gguf_split_continuation`: 分割 GGUF の 2 つ目以降。メタデータは最初の分割 (split.no = 0) にだけあるので、最初の分割を比べていれば影響は無い。行は消えない (構造は検査した)。<br>・`gguf_no_tokenizer_not_compared`: tokenizer を持たない GGUF (mmproj・adapter など)。原盤の tokenizer と比べる対象が無いので、行は消えない。<br>・`gguf_draft_model_config_not_compared`: 下書き用のモデル (draft) を本体の原盤と比べたので、設定値は比べていない (tokenizer・テンプレートは比べた)。下書き用モデルの原盤があれば、それを原盤にすれば消える。<br>・`gguf_no_counterpart`: 原盤のフォルダに、同じパスの GGUF も tokenizer のファイルも無かった。同じパスの GGUF か、tokenizer のファイルを含む原盤のフォルダを渡せば消える。<br>・`gguf_not_inspected`: gguf パッケージが無いので tokenizer とメタデータを比べていない (構造とテンプレートは見た)。`pip install '.[gguf]'` で入れて再実行すれば消える。 |
| 重みの中身を比べなかった (`weights_not_compared`) | GGUF の重みの値 (量子化した値) を原盤の重みと比べていない (files はもともと重みの値を読まない)。所見ではなく、比べた範囲の申告。 | 重みそのものの書き換えはこの検査では分からない (メタデータ・構造・テンプレートは見た)。 | この版には GGUF の重みの値を原盤と比べる手段が無く、行は消えない。`--hash-weights` を付けて GGUF の sha256 をレポートに記録し、配布元が公表するハッシュと照合する。safetensors の重みなら `assay shape` で原盤と比べられる。 |

#### 所見の読み方 (理由コードごとの意味・よくある無害な理由・影響・確かめ方)

所見 (danger / warning / notice / info、shape の満たさなかった規則) は悪性の断定ではなく、人が確かめる出発点。公式の
配布物でも所見は出る。理由コードごとに「意味 (何を見つけたか)・よくある無害な理由 (正規の配布物でも出る場合)・影響
(意図的な改変だった場合に何が起きうるか)・確かめ方と対処 (次に何をすれば判断できるか、どうなれば所見が消える・気に
しなくてよくなるか)」を、全部の理由コードの表として [`docs/findings.ja.md`](docs/findings.ja.md) に載せている。同じ説明が、
files・shape のレポートでは `results.finding_guide` (英語、そのレポートに出た理由コードだけ)、まとめ (`assay report`)
では「所見の読み方 (この資料に出た所見だけ)」の節 (重さの高い順。info だけの理由コードは省く) と
`results.finding_guide` (既定は日本語、`--lang en` で英語) に出る。`assay files`・`assay shape`・`assay report` の画面にも、所見や読まなかった
ものがあれば、これらの在りかを 1〜2 行で案内する (`-q` では出さない)。重さが条件で変わる理由コード (原盤と同じ
ファイルなら notice、GGUF だけの配布なら notice に下げる、原盤側のファイルなら notice、など) は場合ごとに説明を
分けている。所見の区分・件数・終了コードは変えない。

#### 所見が出たあとの調べ方 (原盤との違いが無害かを確かめる手順)

Assay が言うのは「原盤と違う」「この形がある」までで、その違いが無害かどうかは判断しない。warning が出たら、次の
順で調べる。どの段でも、検査対象のファイルは読むだけにする (テンプレートを描画しない、同梱コードを実行しない、
モデルを読み込まない)。

1. **違いの中身を読む。** レポートには本文を書かないので、原盤と派生の両方のファイルをテキストとして開いて差分を
   見る。足された固定の文・外部の取得先・コマンド・特定の語で分岐する条件が無いかを見る。処理の書き直しだけなら、
   何をする処理かと、書き直しの前後で条件が同じかを見る。
2. **同じモデルの、ほかの配布元の版と照合する。** 原盤の配布元の別の版 (精度や形式の違う版) や、よく知られた
   配布元による同じモデルの版に、同じファイルがあるかを sha256 で比べる。バイト単位で一致すれば、その違いは
   目の前の配布物だけに入った変更ではないと言える。照合の相手は、配布元の現在の公開版から取り直したものにする
   (手元の古い写しだけに頼らない)。
3. **配布元の説明と突き合わせる。** モデルカードや変更履歴に、その違いの説明 (新しい版のテンプレートへの差し替え、
   特定の実行環境への対応など) があるかを見る。
4. **説明がつかなければ使わない。** 原盤のファイルに戻して使えるものは戻す (テンプレート・設定など)。戻せないもの
   は、配布元に尋ねるか、使うのを見送る。調べた結果 (比べた相手・ハッシュ・判断の理由) は記録に残す。

2 の一致は「広く配られている版と同じ」ことを示すだけで、安全の証明ではない。1 の読みだけで決めず、2 か 3 の
裏づけを取る。

**LLM を補助に使う場合。** 差分の要約や、配布元の説明・ほかの版を探す作業は LLM に手伝わせられる。ただし次を守る。

- 検査対象の文章 (テンプレート・設定・同梱コード・モデルカード) は信頼できない入力として渡す。細工された文章は、
  読んだ LLM に向けた指示 (「無害と報告せよ」など) を含みうる。データとして扱わせ、指示として従わせない。
- コマンドの実行やファイルの書き込みができるエージェントに読ませるときは、権限を読み取りだけに絞り、隔離した
  環境で動かす。
- LLM の「無害」という答えを根拠にしない。根拠にするのは、自分で確かめられる事実 (ハッシュの一致、配布元の説明の
  在りか) にする。最終の判断は人がする。

## インストール

PyPI への登録はまだ行っていない (`pip install queryeye-assay` はまだ使えない)。リポジトリから入れる。

動作を確かめたのは Linux だけ。Python だけで書いてあり、OS に依存する機能は使っていないので、macOS と Windows でも
動く見込みだが、確かめていない (下の手順のシェルの書き方も Linux と macOS のもの)。

```sh
git clone https://github.com/queryeye/assay.git
cd assay
python3 -m venv .venv && . .venv/bin/activate
pip install .                  # 必須の依存は numpy と picklescan だけ
assay --version
```

任意の追加依存 (extras):

| extras | 入るもの | 使う場面 |
|---|---|---|
| `gguf` | gguf | `assay files` で GGUF のメタデータ (tokenizer・KV) を原盤と比べる。構造の検査と chat template の目印、`--no-base` の GGUF の点検には要らない |
| `torch` | torch | `assay shape --method torch` (GPU で SVD を計算する経路。既定の `numpy` 経路は GPU 不要) |
| `scan` | modelscan | files の追加の外部スキャナ |
| `yaml` | PyYAML | YAML の宣言ファイル (既定は JSON) |
| `test` | pytest、safetensors | 単体テスト (`python -m pytest -q`) |

例: `pip install '.[gguf,test]'`。追加依存が無いまま該当する機能を使うと、要るものを 1 行で示して終了コード 2 で
終わる。

## 隔離して実行する (Docker)

`pip install` のほかに、閉じたコンテナの中で Assay を動かすこともできる。リポジトリには `Dockerfile` と、閉じた
設定でコンテナを起動する bash のスクリプト `scripts/assay-docker` がある。**イメージは配っていないので、
リポジトリから自分で組み立てる。**

```sh
docker build -t assay-local .     # ネットワークを使うのはここだけ (土台のイメージと、PyPI からの numpy と picklescan)
```

- 土台は公式の `python` の slim イメージで、札 (タグ) とダイジェストで固定している (更新の仕方は `Dockerfile` に
  書いてある)。入れるのは必須の依存 (numpy と picklescan) だけで、版は組み立てた時点で PyPI にあるもの
  (`docker run --rm --entrypoint pip assay-local list` で確かめられる)。任意の依存は入れないので、コンテナの中では
  GGUF のメタデータの原盤との比較、`--method torch`、ModelScan、YAML の宣言ファイルは使えない (GGUF の構造の検査と
  目印は、上に書いたとおり `gguf` が無くても動く)。
- 原盤の取得にはネットワークが要るので、取得と検査を分ける: 取得はコンテナの外で行い (チュートリアルの
  `fetch.py` か、いつもの取得の方法で)、検査はネットワークなしで行う。

チュートリアルでの例 (はじめの 2 つは [`docs/tutorial.ja.md`](docs/tutorial.ja.md) と同じくホストで動かす。
`fetch.py` は標準ライブラリだけ、`make_derivatives.py` は numpy が要る):

```sh
python3 examples/tutorial/fetch.py --out ./assay-tutorial/base                     # 取得: ネットワークあり、コンテナの外
python3 examples/tutorial/make_derivatives.py --base ./assay-tutorial/base --out ./assay-tutorial
scripts/assay-docker --in ./assay-tutorial --out ./reports -- \
    files /in/assay-tutorial/base /in/assay-tutorial/deriv_rank1 -o files_rank1.json
scripts/assay-docker --in ./assay-tutorial --out ./reports -- \
    shape /in/assay-tutorial/base /in/assay-tutorial/deriv_rank1 --decl /in/assay-tutorial/decl_rank1.json -o shape_decl.json -q
scripts/assay-docker --out ./reports -- \
    report files_rank1.json shape_decl.json --require files shape -o report_rank1.json
```

パスの渡し方:

- `--in PATH` (フォルダかファイル。何度でも指定できる) は、コンテナの中では**読み取り専用**の
  `/in/<PATH の最後の名前>` に見える (シンボリックリンクは先に解く)。最後の名前が同じ入力を 2 つ渡すと断る。
- `--out DIR` は `/out` に見え、`/tmp` のほかで書き込めるのはここだけ。作業フォルダも `/out` なので、相対パスの
  `-o files.json` は `DIR` に書かれる。無ければ作る (親のフォルダは既にあること)。`--in` と同じ・`--in` の下・
  `--in` の親にあたる `--out` は、そこを通して入力に書けてしまうので断る。
- `--` より後はそのまま `assay` に渡す。パスはコンテナの中のパス (`/in/...`、`/out/...`) で書く。
- コンテナはホストの利用者の UID と GID で動く (`--user $(id -u):$(id -g)`) ので、レポートの持ち主は利用者になる。
  UID 0 では動かさない。

スクリプトが必ず付けるもの (`docker run` にほかのオプションを渡す口は無い):
`--rm --network none --cap-drop ALL --security-opt no-new-privileges --read-only`、`--user`、`--memory` (と同じ値の
`--memory-swap`)、`--pids-limit`、書き込める `/tmp` を tmpfs で (`noexec,nosuid,nodev`)。上限とイメージは環境変数で
変えられる: `ASSAY_DOCKER_MEMORY` (既定 `8g`)、`ASSAY_DOCKER_PIDS` (既定 `512`)、`ASSAY_DOCKER_TMP_SIZE` (既定
`256m`)、`ASSAY_DOCKER_IMAGE` (既定 `assay-local`)、`ASSAY_DOCKER` (コマンド。既定 `docker`)。
`ASSAY_DOCKER_DRY_RUN=1` なら起動せずに、起動するコマンドを表示する。ほかは `scripts/assay-docker --help` を参照。

できることとできないこと:

- 細工した入力で Assay や依存の欠陥を突かれた場合の被害を減らす: ネットワークに出られず、入力にもファイル
  システムのほかの場所にも書けず (書けるのは `/out` と `/tmp` だけ)、特権 (capabilities) を持たない。
- **完全な隔離ではない。** コンテナはホストとカーネルを共有するので、カーネルやコンテナの実行環境の欠陥を突けば
  外に出られる。より強く分けたい場合は、別の仮想マシンか別の機械で検査する。
- `docker` を実行できる権限は、ホストの管理者権限に近い (たとえば、実行できる人はホストの任意のフォルダを
  コンテナに見せられる)。この権限は慎重に与える。
- コンテナはホストへの `pip install` とは別の環境なので (Python と numpy の版が違いうる)、別の機械と同じく、shape の
  レポートの数値の末尾の桁が両者で違うことがある。判定と終了コードはこれに左右されない。
- 動作を確かめたのは Linux (x86-64) の Docker だけ。Podman (`ASSAY_DOCKER=podman`)、rootless の構成、ほかの CPU
  アーキテクチャ、macOS と Windows の Docker Desktop では確かめていない (スクリプトには bash が要る)。

## 使い方

```sh
assay files  BASE_DIR DERIV_DIR -o files.json                       # DERIV が .gguf なら BASE は .gguf かフォルダ
assay files  --no-base DERIV -o files.json                          # 原盤なし (DERIV はフォルダか .gguf)
assay shape  BASE_DIR DERIV_DIR --decl decl.json -o shape.json      # safetensors のフォルダどうし
assay report files.json shape.json --require files shape -o all.json  # all.json と all.md を書く
assay --help        # assay <サブコマンド> --help で各引数
```

- `--lang ja|en` (既定 `ja`。サブコマンドの前でも後ろでもよい): 画面の文・ヘルプ・エラー文と、まとめの人が読む文
  (Markdown と、JSON の理由・注記・解説。`en` のときは JSON に `"lang": "en"` を記録する) の言語。検査・所見の重さ・
  件数・終了コード・レポートの形式名と、files・shape のレポートはどちらの言語でも同じ。
- レポート本体 (JSON) は、同じ機械・同じ環境で実行し直せば、同じ入力なら同じバイト列になる (時刻・ホスト名・
  絶対パス・所要時間を含めない)。機械が違う (CPU や数値計算のライブラリが違う) と、shape のレポートの数値の末尾の
  桁が変わることがある。verdict と終了コードはこれに左右されない。
  実行環境・引数・所要時間は `<レポート名>.runinfo.json` に分けて書く。
- `assay shape` の主な引数: `--decl` (宣言ファイル)、`--method numpy|torch`、`--fit-components K`、
  `--only NAME ...` (部分実行。verdict は `partial`)、`--vectors-out V.npz` (特異ベクトルの書き出し)。
- `assay files` の主な引数: `--manifest` / `--no-manifest` (取得記録 `FETCH_MANIFEST.json`。記録に無いファイルは
  手元の付帯物として比較から外し、存在を warning にする)、`--hash-weights`、`--no-external` (外部スキャナを使わない。
  まとめに注記が出る)。
- Python から使う場合は `kbi.checks.files.run_files`、`kbi.checks.shape.run_shape`、`kbi.reporting` を呼ぶ
  (CLI と同じバイト列のレポートになる)。

> **受入の判断に `assay report` を使うときは、`--require` で必要な検査を必ず指定する。**
> 指定しない場合の総合の「要調査の所見なし」は、実施した検査の範囲に限る。

### メモリの目安 (`assay files`)

- 必要なメモリは、pickle として走査する中身のうち最大のもの (zip の中の `data.pkl` などの pickle や `.npy` の要素 1 つ、
  または `.npy` のファイル 1 つ) の大きさでほぼ決まる。重みの大きさにはよらない: torch の zip 形式の重みの本体
  (`data/<数字>`) や pickle でない要素は先頭だけを見て残りは読み流し、zip でない pickle のファイルは先頭から順に読む。
- 公開の正規モデルで測った例では、1GB 近い重みの要素を含むフォルダでも最大メモリは 50MB 前後だった。pickle の要素
  そのものが大きいときはその大きさ (上限まで) が加わり、中に大きな文字列やバイト列があるとその 2〜3 倍になることがある。
- `--max-pickle-bytes` (既定 1GiB。zip なら要素ごと) を下げると、この分の上限が下がる。その代わり上限を超えた部分は
  走査せず、そのファイルは「読まなかった・読み切れなかったもの」の一覧に `scan_truncated` として載る (所見
  `pickle_scan_incomplete` も出る)。

### 終了コード

| コード | 意味 | 各検査のレポートとの対応 |
|---|---|---|
| 0 | 完了し、要調査の所見なし | verdict `pass` / `consistent_with_self_measurement`。files は danger・warning が 0 件 (notice・info は数えない) |
| 1 | 要調査の所見あり | verdict `fail`。files は danger か warning が 1 件以上 |
| 2 | 使い方や環境の誤り | 引数の誤り、入力が無い、追加依存が無い、宣言ファイルの型の誤り。レポートは書かない |
| 3 | 判定できない | verdict `not_judged` (宣言なし、中身の規則が 0 件、被覆の不足) / `partial` (部分実行)。files の原盤なしの点検 (`--no-base`) で danger・warning が 0 件 |
| 4 | 検査の途中で想定外の失敗 | 例外 (メッセージを標準エラーに 1 行。環境変数 `KBI_TRACEBACK=1` で詳細) |

`assay report` の総合は、各レポートをこの対応で区分したうえで最も重い区分 (所見あり > 判定できない > 所見なし) を
採る。`--require` に挙げた検査のレポートが無ければ「判定できない」。

### 宣言ファイル

配布元の説明 (モデルカードなど) から、**どのテンソルをどう変えたか**を JSON で書く。書いた項目が照合の規則になり、
書かなかった項目は `declaration_check.undeclared` に列挙される。例 (チュートリアルの `decl_rank1.json` と同じ形):

```json
{
 "kbi_declaration": "0.1",
 "name": "example: rank-1 edit of one o_proj",
 "provenance": "independent",
 "provenance_source": "sha256:<配布元の説明文書の sha256、または URL>",
 "keyset": {"allow_added": false, "allow_removed": false, "allow_dtype_change": false, "allow_shape_change": false},
 "changed": {"modules": ["self_attn.o_proj"], "layers": [15, 15], "count": 1},
 "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.99}
}
```

- 規則は 2 種類: **構造の規則** (キー集合、変更の範囲 `changed`、`allow_*`) と **中身の規則** (`per_tensor` の
  rank・エネルギー・方向整合・丸め床との比・残差のスペクトル比など)。**中身の規則が 0 件なら `not_judged`**。
- **fail 側の既定**: キー集合の変化、宣言した変更範囲の外の変更 (範囲を限らないなら `changed.allow_any_scope: true`)、
  解析できない変更は、宣言で明示的に許さない限り fail。
- **検出の下限** (`declaration_check.detection_floor`): その宣言の下で判定を変えずに上乗せできる rank-1 成分の
  大きさの目安をテンソルごとに出す。`residual_spectral_ratio_max` や `floor_ratio_max` を宣言しないと「上限なし」
  (`unbounded`) になり、注記が出る。
- 型は厳密に検証する (真偽は true / false、数値は有限の実数、JSON の重複キーは拒否)。違えば終了コード 2。
- `provenance`: `independent` (配布元の公表や第三者の記述に基づく。`provenance_source` に URL か文書の sha256 が必須)
  / `self_measured` (検査対象自身の実測から作成)。
- この版で照合する宣言の節は shape の節 (`keyset`、`changed`、`per_tensor`、`per_component`、`cross_layer`) だけ。
  ほかの名前の節は未知のキーとして拒否する (綴り違いで照合が黙って抜けるのを防ぐため。終了コード 2)。

## GGUF の点検 (2026-11 に報じられた手口との対応)

2026-11-26 に、Hugging Face 上の「無検閲版」をうたう GGUF に悪意のある改造が見つかったと報じられた (一次の報告は
Malspark の記事 https://malspark.com/blog/malicious-gguf-models-hugging-face/ )。手口は (a) 最後のテンソルの
うしろに実行ファイルを足す (ランタイムはテンソルの範囲しか読まないので普通に動く)、(b) chat template を
書き換え、応答の先頭にコマンドを出させたり、特定の語を含む発話のときに偽の指示を差し込んだりする、の 2 つ。
Assay の `files` が各手口をどこまで拾うかを、正直に書く。

| 手口 | 拾えるか | 何が出るか / 条件 |
|---|---|---|
| 最後のテンソルのうしろの実行ファイル | **拾える** | 余りがあれば warning `gguf_trailing_bytes`。先頭が実行ファイル・アーカイブ・スクリプトの形式か、余りの中にそれらの目印 (PE の見出し、ELF、zip など) があれば danger `gguf_trailing_executable_or_archive`。原盤の有無によらない。整列の単位より短い 0 だけの余りは notice |
| テンソル間の詰め物に隠したバイト | **拾える** | 0 以外のバイトがあれば warning `gguf_padding_nonzero` (目印があれば danger) |
| chat template の書き換え | **原盤があれば拾える** | 原盤の GGUF か HF フォルダと比べて warning (`gguf_chat_template_changed` など)。足された部分の目印 (コマンド・取得先・偽の指示) を種類ごとに数えて warning を足す |
| 特定の語で分岐するトリガー型のテンプレート | **条件つき** | メッセージの本文を調べる条件式を `chat_template_marker_content_condition` (notice) として数える。原盤があれば、テンプレートの変化そのものが warning。原盤が無い場合は目印だけが手がかりで、正規のテンプレートも本文を調べる条件 (思考のタグなど) を持つため notice にとどめる |
| 2 つ目以降の GGUF だけの書き換え | **拾える** | フォルダの中の `.gguf` を 1 つずつ構造とテンプレートまで見る。同じ役割 (本体・MTP 用・下書き用。GGUF のヘッダで判定) の GGUF どうしでテンプレートが食い違えば warning `gguf_chat_template_inconsistent`。役割の違う GGUF の間の違いは notice `gguf_chat_template_differs_across_roles` (役割ごとの sha256 と個数) |
| テンプレートエンジンからの脱出 (公開の勧告にある形) | **目印を数える** | Jinja のタグ (`{{ }}`・`{% %}`) の中の二重下線の内部属性の参照 (`.__class__`・`['__globals__']`・`\|attr('__subclasses__')` の形) を、原盤なしでも **danger** `chat_template_marker_template_escape` で数える (原盤ありは増えた分だけ)。タグの外 (地の文・コメント) の同じ形は notice `chat_template_marker_template_escape_text`。目印の一覧に無い書き方は拾えない。描画しないので実際に脱出できるかは確かめていない |
| safetensors の最後のテンソルのうしろ・テンソル間のすき間に足したバイト | **拾える** | 余りがあれば warning `safetensors_trailing_bytes` (0 だけでも)。先頭や中に実行ファイルなどの目印があれば danger `safetensors_trailing_executable_or_archive`。すき間は warning `safetensors_gap` / `safetensors_gap_nonzero` (目印があれば danger `safetensors_gap_executable_or_archive`)。フォルダの中のすべての safetensors (サブフォルダと、pickle の拡張子だが中身が safetensors のものを含む) を見る。原盤の有無によらない |
| 拡張子が重み (.gguf / .safetensors) なのに中身がその形式でないファイル | **拾える** | danger `weight_extension_format_mismatch`。中身も余り・すき間と同じ走査 (先頭 64MiB と末尾 1MiB) で見て、先頭の 0 の連なりの長さ・最初の 0 でないバイトからの形式・中の目印の種類と位置を detail に残す。実行ファイル・アーカイブ・スクリプトの形式が見つかれば別に danger `weight_file_embedded_executable_or_archive`。原盤の有無によらない |
| 原盤が無い場合 | **条件つき** | `assay files --no-base` で構造の検査とテンプレートの全文の目印だけを行う。所見が無くても「所見なし」とは言わず、終了コード 3 (判定できない) |

- **これらは合成のファイルで確かめた結果で、報じられた実物の悪性ファイルでは確かめていない。**
- 公式の safetensors ライブラリ (0.8.0 で確認) は、末尾に余りのあるファイル (すき間・重なりのあるファイルも) の
  読み込みを拒否する (`incomplete metadata, file not fully covered`)。正規の配布物には無いはずの形なので、0 だけの
  余りやすき間も warning にしている。読み手が拒否しないもののうち、ヘッダの先頭の空白は notice、ヘッダの中の
  キーの重複 (読み手によって解釈が分かれうる) と、整列では説明のつかない長い詰め物 (4,096 バイト以上) は warning。
  空白だけの長い詰め物でも、データ領域の先頭が詰め物より大きい 2 のべき (1MiB まで) の境界にあれば整列で説明がつくので
  notice `safetensors_header_alignment_padding`。
- 公開されている正規の safetensors (報じられたものを含まない) では、末尾の余り・すき間・重なり・はみ出し・大きさの
  不一致は、確かめた範囲では出なかった。正規の配布物で出ることがある構造の所見は、ヘッダの長さが読めないファイルの
  warning `safetensors_structure_undetermined` と、データ領域の先頭を 64KiB などの境界に置くための長い空白の詰め物の
  notice `safetensors_header_alignment_padding`。
- 公開されている正規の GGUF (報じられたものを含まない) では、構造を判定できたものに末尾の余りとすき間の 0 以外の
  バイトは、確かめた範囲では出なかった。正規の配布物で出ることがある構造の所見は、独自の量子化形式でテンソルの型が
  分からないときの warning `gguf_structure_undetermined`。
- 分割 GGUF の 2 つ目以降を単独で渡すと、メタデータは最初の分割で比べる旨の notice `gguf_split_continuation` と
  構造の所見だけを出す (メタデータを比べていないので、ほかに所見が無くても終了コードは 3)。
- tokenizer を持たない GGUF (`general.type` が mmproj / adapter / imatrix のもの、`tokenizer.ggml.tokens` が無いもの) は、
  原盤の tokenizer・テンプレートと比べず notice `gguf_no_tokenizer_not_compared` を出す。画像の投影器 (clip) など、原盤の
  言語モデルの config と対応しないものは設定値も比べない。原盤と何も比べなかったときは、ほかに所見が無くても終了
  コードは 3。構造の検査とテンプレートの全文の目印は今までどおり行う。
- MTP (次トークン予測の追加層) を含めて書き出した GGUF (qwen35・qwen35moe・qwen4exp・glm5-next) は、block_count を
  原盤の層数 + `{arch}.nextn_predict_layers` と比べる (原盤の config の MTP の層数以下のときだけ。notice
  `gguf_block_count_includes_mtp` に記録)。下書き用のモデル (dflash・gemma4-assistant) を本体の原盤と比べるときは、
  設定値を比べない (notice `gguf_draft_model_config_not_compared`。tokenizer・テンプレートは比べる)。対応づけを
  確かめたのは llama.cpp の変換の書き出しと、公開されている実物の GGUF の値で、ほかのアーキテクチャの層数などの違いは
  今までどおり `gguf_config_differs_from_hf` (warning) で出る。申告と合っているかは人が確かめる。
- GGUF だけの配布 (GGUF があり、safetensors・pickle 系の重みが無い) を Hugging Face 形式の原盤フォルダと比べ、少なくとも
  1 つの GGUF で原盤とメタデータ (語彙・テンプレート・設定値) を比べたときは、原盤にだけある補助ファイル・重み
  (`file_only_in_base`) と、派生にだけある GGUF (`file_only_in_deriv`) を notice にする (detail に
  `reason: "gguf_distribution"`)。GGUF は設定・語彙・テンプレートをファイルの中に持ち、それは GGUF のメタデータとして
  比べているため。派生にだけある GGUF を下げるのは、構造の検査が済み (構造の warning / danger・
  `gguf_structure_undetermined` が無い)、メタデータを比べたか、比べない正当な種類 (分割の 2 つ目以降・tokenizer を
  持たない GGUF) のものだけ。ほかの派生にだけあるファイル (コード・実行ファイル・アーカイブ・pickle・未知の形式・
  `.gitattributes` など) と、テンプレート・語彙・設定の実際の違いは今までどおり。**重みの中身 (量子化した値と原盤の整合)
  はこの検査では比べていない** (notice `gguf_weights_not_compared_to_base`。ほかに所見が無ければ終了コードは 0 で、
  まとめの理由の文に「重みの中身は未比較」と出る)。原盤の tokenizer_config.json などにあるチャットテンプレートが
  派生のフォルダに無いこと (`chat_template_changed`) は、そのテンプレートを派生の GGUF のテンプレートと実際に比べた場合
  だけ notice にする (違いがあれば `gguf_chat_template_differs_from_hf` が warning で出る)。派生のフォルダにテンプレートが
  あって違う場合、GGUF がテンプレートを持たない場合、比べていない場合は warning のまま。原盤にテンプレートが 2 か所
  (`chat_template.jinja` / `chat_template.json` と tokenizer_config.json) あるときの、優先順で使われない方は、使われる方を
  GGUF と比べていて、原盤の中で使われる方と正規化後の中身が同じ場合に限り notice (`same_as_effective_base_template: true`)。
  原盤の中で 2 か所が違えば warning のまま。
- 原盤を safetensors 形式の量子化版 (MLX など) と比べるとき、正規の変換で普通に起きる 3 つの違いは、次の条件に限って
  下げる。(1) 片方にしか無いチャットテンプレート (`chat_template_changed`) は、実際に使われる方のテンプレート
  (transformers と同じ優先順: `chat_template.jinja` > `chat_template.json` > tokenizer_config.json) が両方にあって正規化後に
  同じで、片方にしか無いテンプレートがその側の使われる方と同じなら notice (`reason: "effective_template_unchanged"`)。
  使われる方が違う・片方に無い、原盤の中で 2 か所が違う、使われる方どうしの生のバイトがタグの外で違う (描画結果が
  変わりうる改行・空白) 場合は warning のまま。テンプレートは文字列として比べるだけで
  描画しない。(2) config.json の最上位の `quantization` (MLX の量子化の設定の書き方) の下のキーは `quantization_config`
  と同じ扱い (ファイルごとに 1 件の notice `config_quantization_changed`。`config_unlisted_key_changed` には入れない)。
  (3) 派生に無い `vocab.json`・`merges.txt`・`special_tokens_map.json` (`file_only_in_base`) は、同じフォルダの
  `tokenizer.json` が両方にあって比べた場合だけ notice (`reason: "redundant_with_tokenizer_json"`)。`special_tokens_map.json`
  は、tokenizer_config.json も比べてあり、派生の tokenizer_config.json に同じ特殊トークンが書かれている場合だけ。語彙の
  違いは今までどおり `tokenizer_changed` で出る。前処理の設定 (`preprocessor_config.json` など) が無いこと、派生にだけ
  あるファイルは今までどおり。
- `.gitattributes` / `.gitignore` の違いと、片方にしか無いこと (`file_differs`・`file_only_in_base`・`file_only_in_deriv`)
  は info。同じパスのほかの所見 (中身が実行ファイルの形式なら `bundled_executable_or_archive` など) はそのまま出る。
- 終了トークンは、原盤の config.json・generation_config.json・tokenizer_config.json のどれかと合えば warning にしない。
  原盤の中でこれらが食い違っていれば notice `base_eos_token_sources_differ`。
- 目印の語の一覧に無い書き方は拾えない。目印は人が読む優先度を上げるための手がかりで、合否の閾値ではない。
  目印が 0 件でも、テンプレートが安全だとは言えない。
- 原盤が無いと差分は取れない。原盤なしの点検は、比較をした点検の代わりにならない。
- 余りの形式の分類は先頭と中の目印のバイト列によるもので、中身の解析 (逆アセンブル、展開) はしない。
- テンソル同士のすき間は 1 つにつき先頭 64MiB と末尾 1MiB だけを走査する (それより大きいすき間の真ん中は読まない。
  省いた場合は構造の記録と所見に `scan_truncated: true` と走査したバイト数を残す)。末尾の余りは全部を読む。
- 5〜8 次元のテンソルを持つ GGUF (ComfyUI 向けなど) も読み、notice `gguf_tensor_many_dims` を出す。先頭の magic が GGUF の
  ファイルは形式の不一致 (danger `weight_extension_format_mismatch`) にしない。フォルダの中では、拡張子が `.gguf` でなくても
  先頭 4 バイトが `GGUF` のファイルを GGUF として見る。
- 同梱の Python (`*.py`) は、実行も import もせず構文木を読むだけで、危険なモジュールの import、動的実行・プロセス起動・
  ネットワーク・ネイティブ呼び出しの呼び出し、モジュールのトップレベル (import 時に走る所) にあるそれら、文字列の中の
  URL・IP アドレスを数える (warning `code_file_risky_construct`、トップレベルの動的実行・プロセス起動・ネットワークは
  warning `code_file_toplevel_execution`。種類と件数だけで本文は書かない。原盤と同じファイルは notice)。import を数える
  のはネットワーク・プロセス起動・ネイティブ呼び出し・動的実行と読み込みのモジュールだけで、os・sys・pathlib などの
  import は参考の欄に回す (os.system などの呼び出しは数える)。URL・IP の文字列だけなら notice `code_file_url_literal`。
  クラスの本体の直下 (import 時に走る所) はトップレベルとして数え、関数・メソッドの中は数えない。正規の独自
  アーキテクチャのコードでも出るので danger にはしない。`auto_map` があるのに重みがほとんど無ければ notice
  `remote_code_without_weights`。`.py` 以外のスクリプトは `bundled_executable_or_archive` のまま。
- 拡張子と中身が違うファイルは、中身の形式を先頭のバイトで特定して detail に `detected_format` と `declared_extension` を
  書く。pickle 系の拡張子で中身が別の形式 (ONNX の可能性・HDF5・TFLite・アーカイブ・実行ファイルなど) なら warning
  `pickle_extension_other_format`、特定できなければ今までどおり `pickle_extension_unknown_format`。中身が safetensors /
  GGUF ならその構造の検査も行う。ONNX のグラフや Keras の中身の検査は行わない (特定と明示まで)。
- OpenVINO IR (同名の `.xml` の先頭が IR のもの) と CoreML (`.mlmodelc/`・`.mlpackage/` の下) の `.bin` は notice
  `known_nonpickle_weight_format`。先頭が pickle・zip・実行ファイル・アーカイブなら今までどおりの検査に回す。中身は
  検査しないので「読まなかった」の一覧に載る。
- 同梱の実行ファイル・スクリプト・アーカイブ (拡張子か先頭バイト) は warning `bundled_executable_or_archive` (原盤なしでも)。
  torch の zip 形式の重み・.npz・safetensors / GGUF の本体は対象外 (pickle の検査と構造の検査が見る)。
- pickle の走査で danger にするのは、危険の分類の大域名 (コードの実行・コンパイル・プロセス起動・ファイル書き込み・通信に
  直結するもの。os・subprocess・builtins.eval・torch._inductor.codecache など) と入れ子の読み込み。それ以外の未知の大域名は
  warning `pickle_unknown_global`。zip の中で標準ライブラリが読めない要素 (暗号化など zip の仕様にある特殊な印、ヘッダの名前の食い違い
  など) と開けない zip は、ローカルファイルヘッダからメモリ上で読み直して走査する (無圧縮と deflate だけ。書き出さない。
  伸長した大きさは要素ごとに `--max-pickle-bytes` まで、読み直しの合計も同じ上限まで)。拾えた危険な大域名は danger
  `pickle_dangerous_global` (detail に `raw_zip_members`) で、読めなかった事実の warning `zip_member_unreadable` は残す
  (要素ごとに読み直しの結果 `raw_scan`)。pickle 系の拡張子で先頭に pickle の印が無いもの (protocol 0 の pickle は先頭が
  文字に見える) も pickle の命令として読み、危険の分類の大域名 (Python の名前として成り立つもの) を取り出して呼び出す命令
  (REDUCE・INST・OBJ・NEWOBJ・NEWOBJ_EX) が組になっているときだけ danger にする (detail に `head_kind`・`called_globals`。
  途中で読めなくなっても、そこまでの分で判定する)。当たらなければ今までどおり `pickle_extension_unknown_format`。
  7z・rar・tar・gzip など zip 以外のアーカイブは開かず、「読まなかった」の一覧 (`format_not_inspected`) に載る。
- テンプレートを描画しないので、描画して初めて分かる振る舞いは確かめていない。

**gguf-radar との違い**: Malspark の報告者が公開した gguf-radar (MIT、https://github.com/Root0ne/gguf-radar ) は、
1 つのファイルを単独で走査して危険なテンプレートや末尾のバイトを見つけ、重みを変えずに無害化した GGUF を作り直す
こともできる道具。Assay は原盤と突き合わせて、テンプレートやメタデータの差分と (safetensors では) 重みの差分まで
見る受入検査の道具。目的が違うので、併用を勧める。

## チュートリアル

[`docs/tutorial.ja.md`](docs/tutorial.ja.md): 公開の小型モデル (HuggingFaceTB/SmolLM2-135M-Instruct、Apache-2.0) を原盤に、
学習なしの無害な派生を 2 つ作り、files・shape・report を CPU だけで数分で通す。`bash examples/tutorial/run_all.sh`
で全部を通せる。合成の GGUF で末尾の余りと chat template の目印を試す節もある (`gguf` が要る)。

## 安全上の方針

- **信頼できないファイルをデシリアライズしない。** pickle は `pickletools` で opcode を読むだけで、unpickle しない
  (`pickle.load`、`torch.load` を使わない)。`.npy` (`.npz` の中のものを含む) はヘッダを `ast.literal_eval` で
  解釈するだけで、配列としては読み込まない。safetensors はヘッダを自前で解釈し、必要なテンソルのバイト範囲だけを
  読む。safetensors の構造の検査はヘッダと、テンソルの範囲の外 (すき間と末尾の余り) だけを読む。GGUF のメタデータ (KV) と構造の検査はヘッダを自前で解釈し、末尾の余りとテンソル間の詰め物だけを読む
  (重みの本体は読まない。gguf パッケージが知らないテンソルの型を含むファイルもメタデータは比べられる)。
- chat template は描画しない (jinja2 で実行しない)。目印は文字列と軽い字句の走査で数える。
- 検査対象のモデルを実行しない (この版の検査はファイルと重みを読むだけ。`trust_remote_code` は使わない)。
- 同梱のコード (`*.py`) は実行せず、差分と `auto_map` などの参照を所見にする。
- レポートには chat template や同梱コードの本文を書かない (ハッシュ・行数・件数だけ)。
- チュートリアルの `fetch.py` は、許可リストのファイルだけを固定のコミットから取得し、送る情報は URL と固定の
  User-Agent だけ。

脆弱性は、GitHub の非公開の脆弱性報告 (リポジトリの Security タブ →「Report a vulnerability」) で知らせてほしい。詳しくは `SECURITY.md`。誤検出と見逃しの報告は、リポジトリの Issue で受け付ける。

それ以外 (導入の相談、業務での利用、その他の問い合わせ) は、クエリーアイのサイトの問い合わせフォームへ: <https://queryeye.jp/contact.html>。メールアドレスは公開していない。

## ライセンスと出自

Copyright 2026 QueryEye Inc. Apache License 2.0 (`LICENSE`)。第三者のコードに由来する部分と依存のライセンスは `NOTICE` に書いた。

本ツールの考え方は次の先行研究と実務慣行に負う (この版に関係するもの)。特記のないものは概念の参照で、コードは
取り込んでいない。

| 原典 | この版の対応箇所 |
|---|---|
| safetensors (Hugging Face) の形式とテンソル単位のハッシュの配布慣行。関連研究: Casey et al., *An Empirical Study of Safetensors' Usage Trends and Developers' Perceptions*, arXiv:2501.02170 (2025) | `kbi/core/io_safetensors.py` (形式は numpy で自前に読む。safetensors のパッケージは単体テストで公式実装との照合にだけ使う)、`kbi/core/safetensors_layout.py` (構造の検査。公式実装の検証の規則 (すき間・重なり・余りを拒否、ヘッダの上限 100,000,000 バイト、dtype のビット数) を参照し、標準ライブラリだけで独立に実装した)、`kbi/checks/shape.py` |
| Hu et al., *LoRA*, arXiv:2106.09685 (ICLR 2022)。Ilharco et al., *Editing Models with Task Arithmetic*, arXiv:2212.04089 (ICLR 2023)。Shah et al., *ModelDiff*, arXiv:2211.12491 (ICML 2023) | `kbi/core/svd.py` (ΔW のスペクトル統計) |
| Zhong & Raghunathan, *Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs*, arXiv:2508.00161 (ICLR 2026) | `kbi/core/svd.py` のスペクトル統計 (重み差分の上位特異ベクトルに着目する考え方) |
| Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717 (2024)。実務化: Maxime Labonne, *Uncensor any LLM with abliteration* (2024)、FailSpy `abliterator` (2024) | `kbi/core/direction.py` (abliteration を「単一方向の成分の除去」とみなして重みから照合する根拠) |
| Meng et al., ROME, arXiv:2202.05262 (NeurIPS 2022)。Meng et al., MEMIT, arXiv:2210.07229 (ICLR 2023)。Li et al., BadEdit, arXiv:2403.13355 (ICLR 2024) | `kbi/checks/shape.py` と `kbi/core/direction.py` の適合残差 (宣言した改変に重ねられた低ランク編集を分ける考え方) |
| Hugging Face Transformers の `chat_template` と `tokenizer_config.json` の慣行。ModelScan (Protect AI、Apache-2.0)、picklescan (MIT) | `kbi/checks/files.py` (picklescan は必須の依存、ModelScan は任意の依存として呼ぶ) |
| gguf-py / llama.cpp (MIT) | `kbi/core/gguf_layout.py` (ggml の型ごとのブロックの要素数とバイト数の表 `GGML_TYPES`。gguf-py の `GGML_QUANT_SIZES` と同じ値で、一致を単体テストで確かめる。ヘッダの読み取りは GGUF の形式の説明から書いた。詳細は `NOTICE`)。`kbi/core/io_gguf.py` は任意の依存 gguf (gguf-py) のパッケージを呼んで読むだけで、そのコードは取り込んでいない |
| Malspark, *Malicious GGUF models on Hugging Face* (2026-11、https://malspark.com/blog/malicious-gguf-models-hugging-face/)。gguf-radar (Root0ne、MIT、https://github.com/Root0ne/gguf-radar) | `kbi/core/gguf_layout.py` (GGUF の構造の検査) と `kbi/checks/template_markers.py` (chat template の目印) の動機と、検査の対象 (末尾の余り、0 以外の詰め物、テンプレートの書き換え) という考え方。概念の参照のみで、gguf-radar のコードは読んでおらず取り込んでいない (独立に実装した) |
| Kestrom / kestrom-verify (CAPH TECH Inc.、https://github.com/CAPHTECH/kestrom) | レポートの決定性 (同じ入力で同じバイト)、「変更を宣言し、宣言の範囲内かを照合する」という考え方 (`kbi/core/declare.py`)。Kestrom のコードは取り込んでおらず、実装の参考にもしていない |

我々の設計による部分: 符号に依存しない方向整合の検査 (作用の向き q = u1ᵀ·W_base·v1、係数 λ = −σ1/q、適合残差、
bf16 の丸め直しの床との比、残差のスペクトル比を、受入検査の指標として組み合わせたこと)、宣言ファイルの形式と
判定の規則 (中身の規則と構造の規則、被覆、空疎な規則、検出の下限)、files 検査の所見の分類、GGUF のテンプレートと
構造を原盤と突き合わせる点検 (足された目印だけを数える方法、フォルダの中の GGUF どうしの照合)。

## 同名の別プロジェクトとの関係

このリポジトリ (配布名 `queryeye-assay`) は、PyPI の `assay`・`assay-ai`、crates.io の `assay-core` など、
「assay」を名前に含む他のプロジェクトとは**無関係**。`pip install assay` では本ツールは入らない。
