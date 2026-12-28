# Assay

[English](README.md) | **日本語**

Assay は、派生した LLM の重み (微調整版、abliteration などの編集版、量子化版) を受け入れる前に、**配布元が申告した
改変のほかに改変が紛れていないか**を調べる検査ツール。原盤 (base) と派生 (derived)、またはフル精度版とその量子化版を
比べ、各検査のレポートを 1 つの判定資料 (以下「まとめ」) にまとめる。

- 配布名は `queryeye-assay`、コマンドは `assay` (旧名 `kbi` も同じ入口として残している)。
- Python のパッケージ名は `kbi`、レポートの形式名は `kbi.report/0.3` / `kbi.report_merge/0.4` (開発時の名前のまま)。
- 版ごとの変更は [CHANGELOG.md](CHANGELOG.md) (英語のみ。日本語版は無い) にある。
- Assay を実行する・レポートを要約する LLM エージェント向け: [AGENTS.md](AGENTS.md) (英語) と
  [docs/for-llm-agents.ja.md](docs/for-llm-agents.ja.md) (各コマンドが確かめること・確かめないこと、結論に要る
  証拠、レポートの要約の仕方)。

## 何を確かめるか

| コマンド | モデルを実行するか | 何を見るか |
|---|---|---|
| `assay files BASE DERIV` | しない | 重み以外の改変経路: tokenizer (語彙・追加トークンの件数と ID の範囲)、chat template (正規化後のハッシュ、差分の行数、固定文の追加の件数)、設定ファイルのキー単位の差分、同梱の `*.py`、pickle などのシリアライズ形式 (**読み込まずに** opcode を走査する。picklescan の結果も統合し、ModelScan は入っていれば使う)、safetensors の `__metadata__`、safetensors の構造 (最後のテンソルのうしろの余り、テンソル間のすき間・重なり、ヘッダの整合。重みの本体は読まない)、ファイルの有無。GGUF のメタデータも比べられる (`gguf` が要る)。GGUF の構造 (最後のテンソルのうしろの余り、テンソル間の詰め物) と chat template の目印は `gguf` なしでも見る |
| `assay files --no-base DERIV` | しない | 原盤なしの点検: 原盤が要らない検査だけ (pickle と同梱コードの走査、GGUF と safetensors の構造、chat template の全文の目印など)。所見が無くても「判定できない」(終了コード 3) |
| `assay shape BASE DERIV` | しない | 重みの差分の形: 変更されたテンソルの列挙 (sha256)、各 ΔW の特異値スペクトル (rel_norm、top1_energy、rank99 など)、「単一方向の成分の除去」という形との照合 (方向整合、適合残差、bf16 の丸め直しの床との比、残差のスペクトル比)、宣言ファイルとの照合 |
| `assay quant static FULL QUANT` | しない | 量子化版をそのフル精度版とテンソルごとに比べる: 格納スケールの下でのステップ単位の偏差、格納スケールとフル精度の値から決まるスケールの比べ合わせ、できる型では参照の規則での再量子化とバイトの照合、相対誤差と誤差のスペクトル比。GGUF、FP8、NVFP4、F16 と、数値だけの EXL3 と GGUF の IQ 系 (「`assay quant static`」「GGUF の IQ 系」「`assay quant static` での EXL3」の節) |
| `assay quant cross FULL QUANT` | **する** | 両方を同梱のプロンプトで動かし、次トークン分布 (KL)、top-1 の一致、greedy の出力を領域ごとに比べる。信頼する組 (基準) のレポートがあれば、それとの比も出す。GGUF のファイルは llama-cpp-python で CPU で、safetensors のフォルダは transformers で動かす (「`assay quant cross` と `assay behavior`」の節) |
| `assay behavior BASE DERIV` | **する** | 原盤と派生 (safetensors のフォルダ、transformers) を同梱のプロンプトで動かし、次トークン分布、top-1 の一致、greedy の出力を領域ごとに比べる。中立のプロンプトで確率が一貫して上がった語を挙げる (列挙であって判定ではない) |
| `assay lens BASE --shape-report S.json --vectors V.npz` | **する** (原盤だけ) | `assay shape` が見つけた重みの差の方向を原盤の内部の状態に足し、それぞれの方向がどの語を上げるかを記録する (「`assay lens`・`assay trigger`・`assay actprobe`」の節) |
| `assay trigger BASE DERIV` | **する** | 最初の語を強制すると派生だけが続けやすい出力と、発話の先頭に置くと派生だけで目標を引き出す語や短い並びを探す。候補の提示で、GPU を勧める |
| `assay actprobe BASE DERIV` | **する** | **実験的。** 語彙の各語を発話の先頭に置き、派生のとくに強い反応を探す。まとめでは参考の節に載るだけで、総合に数えない |
| `assay merge BASE MERGED --source S1 --source S2` | しない | マージしたモデルが、申告された原盤・素材・方法・重みで説明できるか (重みだけから。「`assay merge`」の節) |
| `assay report R1.json R2.json ...` | しない | 各検査のレポートを 1 つの判定資料 (JSON と Markdown) にまとめる。総合は最も重い区分を採り、実施していない検査を必ず一覧に出す |

`assay quant cross`・`assay behavior`・`assay lens`・`assay trigger`・`assay actprobe` はモデルを読み込んで実行する
(transformers の経路では safetensors の重みだけ、`trust_remote_code` は切り、Hugging Face Hub のカーネルも使わない。GGUF は llama-cpp-python で動かし、同等の事前の確かめは無い。
「安全上の方針」を参照)。隔離した環境で動かすこと。ほかのコマンドはモデルを実行しない。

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
  (`format_not_inspected`) としてレポートに残るだけ。Assay が知らない拡張子のファイルは 1MiB 以上のものが対象で、
  `--no-base` では件数と合計の大きさを notice `unknown_format_files_not_inspected` でも 1 件出す。
- **取得が終わっていないフォルダも、そのまま検査する。** `*.part`・`*.incomplete` のような名前がそれを示しているときは、
  notice `download_incomplete_suspected` を 1 件出す。名前だけで決めているので、出ないことは、ファイルがそろっていることを
  意味しない。
- **Assay が知らない型のテンソルを含む GGUF では、末尾の余りとすき間の検査が済んでいない。** そのファイルには warning
  `gguf_structure_undetermined` が出る。何も無かったという意味ではない。
- **所見なしでも、「読まなかった・読み切れなかったもの」の一覧にあるものは確かめていない。** files のレポートの
  `results.coverage_gaps` (まとめでは「読まなかった・読み切れなかったもの」の節) に、中身を検査しない形式・構造を判定
  できなかったもの・走査を省いたもの・原盤と比べなかったものなどを理由ごとに載せる。files は重みの値を読まない。
- 単独のファイルを広い形式で走査する公開のスキャナ (pickle・テンプレート・設定を見るもの) との併用を勧める。Assay は
  原盤との突き合わせを主にしており、単独の走査の網羅性はそれらの道具の方が広いことがある。
- **安全の保証ではない。** 「要調査の所見なし」は、実施した検査の範囲で、宣言した規則に反する所見が無かったという
  意味だけ。悪意のある改変が無いことの証明ではない。
- **合否は宣言ファイルで決まる。** 各節に挙げる fail 側の既定 (構造の規則と、quant static の「説明できない要素・
  説明できない符号の不一致は 0」) のほかには、Assay は測った値に既定の閾値を持たない。宣言が無ければ shape・
  quant static・quant cross・behavior・lens・trigger・actprobe・merge の verdict は `not_judged` (判定できない)。fail 側の既定は、検査の節があるときに
  当たる (「宣言ファイル」を参照)。緩い宣言は緩い判定になる (宣言の値の妥当性は保証しない。明らかに何も制約しない値だけは
  「空疎な規則」として数えない)。
- **判定できない場合がある。** 宣言が無い、宣言の中身の規則が 0 件、宣言がかからない変更テンソルがある、部分実行、
  などのときは `not_judged` / `partial` (終了コード 3)。
- **files は重みを見ない。** files で所見なしでも重みが同じとは限らない。shape は重みだけを見る。files が
  safetensors で見るのはヘッダとテンソルの範囲の外のバイトだけ (構造の検査) で、テンソルの値は読まない。
- **files と shape は量子化版を原盤と突き合わせない。** 量子化版 (GGUF と、safetensors 形式の FP8・NVFP4・MLX・EXL3
  など) について、files は補助ファイルと構造を見て、shape は原盤と同じ dtype・形のテンソルどうしだけを比べる。
  量子化版の重みの中身をそのフル精度版と比べるのは `assay quant static` (GGUF・FP8・NVFP4・F16。EXL3 は線形層を復元して
  フル精度の重みとの差を数値だけで報告し、pass にはならず、比べないモジュールもある。GGUF の IQ 系も同じく数値だけで、
  pass にはならない) で、予測を比べるのは `assay quant cross`。ほかの量子化の形式 (たとえば MLX) は
  `assay quant static` では比べない。そのテンソルは未対応か対応なしとして挙がり、verdict は `pass` にならない。
- **外部スキャナ (picklescan) の誤判定の扱い。** 0 バイトのファイルは picklescan に渡さず、件数を
  `external_scanners.picklescan.skipped_empty` に記録する (picklescan 1.0.5 は空のファイルで読み取りの例外を出す)。
  テキストを pickle の命令として読んだ形の suspicious (報告された大域名がどれも import できない形で、Assay 自身の走査も
  pickle と判定せず、拡張子も pickle 系でないもの) は notice `pickle_suspicious_picklescan_unimportable` に下げる。
  picklescan の危険判定、import できる大域名、Assay が pickle と判定したファイル、pickle 系の拡張子は下げない。公開の
  モデルでは、チェックサムの一覧・同梱のコード・ライセンス文などのテキストがこの形の suspicious に、空のファイルが
  読み取りのエラーに当たることがある。
- **出所 (`provenance`) は申告。** `independent` の出所は Assay が検証していない。`self_measured` (検査対象自身の
  実測から作った宣言) で全規則を満たした場合は `consistent_with_self_measurement` になり、独立な裏付けではない。
- **Assay が確かめないもの**: quant cross と behavior の同梱のプロンプト集合の外の入力 (ほかの入力でだけ、または生成
  したトークンより後でだけ現れる変化は見えない)。`assay trigger` の探索の外のトリガー (3 トークンより長いもの、発話の
  途中のもの、文体や話題)。マージしたモデルでは、素材そのものに問題が無いか。所見が無くても、これらの範囲に問題が
  無いことは分からない (**所見なしは安全の保証ではない**)。`assay report` の「実施していない検査」には、検査
  (files・shape・quantstatic・quantcross・behavior・lens・trigger・merge) のうちレポートを渡さなかったものが並ぶ。
  actprobe は参考の節に載るだけ。受入の判断に要る検査は `--require` で指定する。
- **挙動を仕込んだモデルでの検査の成績**は [docs/evaluation.ja.md](docs/evaluation.ja.md) に記録した。我々自身の小さな
  盲検の評価 1 回で、見逃しと弱いところも書いてある (要約は「我々の盲検の評価での成績」)。

#### 「読まなかった・読み切れなかったもの」の理由の意味・影響・対処

一覧に載るのは所見 (悪い印) ではなく、確かめた範囲の申告。終了コードと所見の区分には関わらない。files のレポートでは
`results.coverage_gaps.reasons[理由].guide` (英語)、まとめ (`assay report`) では節の表の下 (既定は日本語、`--lang en` で
英語。JSON は `results.coverage_guide`) に、実際に出た理由と場合だけ同じ説明が出る。外部スキャナが入っていない・`--no-external` で
止めた場合でも、そのフォルダに対象のファイル (pickle 系・アーカイブの拡張子、中身を検査しない形式の拡張子、先頭バイトが
pickle・zip・npy の入れ物のもの) が無ければ、項目に `applies: false` を付ける (行は残る。まとめの件数に「うち影響なし」)。

| 理由 | 意味 | 影響 | 対処 |
|---|---|---|---|
| 中身を検査しない形式 (`format_not_inspected`) | Assay が中身を検査しない形式のファイル (ONNX・Keras・TensorRT など、独自形式など未知の拡張子の 1MiB 以上のもの、zip 以外のアーカイブ、または pickle 系の拡張子なのに中身が別の形式のもの)。所見ではなく、確かめた範囲の申告。 | そのファイルに仕掛けや書き換えがあっても、この検査では分からない。そのファイルを使わないなら影響は無い。 | これらの形式の中身を検査するオプションは無い。使わないファイルなら配布物から除いて再実行すれば行は消える。使うなら、その形式を読み込まずに調べられる別の道具で確かめる。<br>・`extension`: 拡張子 (`.onnx`・`.h5`・`.keras`・`.pb`・`.engine` など) で判定した。使わない形式なら除けば消える。<br>・`unknown_extension`: Assay が種類を決められない拡張子・名前の、1MiB 以上のファイル (独自形式の重みなど)。項目の note に先頭のバイト列による形式の判定がある。原盤と同じファイルでも載る。何のファイルかを配布元の説明で確かめる。<br>・`known_nonpickle_weight_format`: OpenVINO IR・CoreML の重みと認識した (pickle ではない)。その形式を使わないなら除けば消える。<br>・`pickle_extension_other_format`: pickle 系の拡張子なのに中身が別の形式 (warning の所見も出ている)。拡張子と中身が合わない理由を配布元に確かめ、それまで読み込まない。<br>・`pickle_extension_unknown_format`: pickle 系の拡張子なのに、pickle としても既知の形式としても読めなかった (warning の所見も出ている)。中身の形式が分かるまで読み込まない。<br>・`bundled_executable_or_archive`: zip 以外のアーカイブ (7z・rar・tar・gzip など)。Assay はこれらを開かないので、中の pickle などは見ていない (同梱のアーカイブの所見も出ている)。使わないなら除けば消える。使うなら、展開せずに中身を調べられる道具で確かめる。 |
| 構造を判定できなかった (`structure_undetermined`) | GGUF・safetensors の構造 (ヘッダ・テンソルの範囲・末尾の余り) か GGUF のメタデータを読み取れず、判定できなかった。確かめられなかったことの申告で、warning の所見も別に出ている。 | そのファイルについて、末尾の余り・すき間の検査やメタデータの比較が済んでいない。 | 所見の detail の reason で理由を確かめる。ファイルが途中で切れている・壊れているなら取得し直し、配布元が公表するハッシュと照合してから再実行すれば消えることがある。Assay が知らない新しいテンソルの型などが理由なら、この版では消せない。<br>・`gguf_structure_undetermined`: GGUF の構造を判定できなかった (型の大きさが分からない、KV やテンソル名の重複など)。detail の reason と unknown_types を見る。<br>・`safetensors_structure_undetermined`: safetensors のヘッダかテンソルの範囲を判定できなかった。取得し直しても変わらなければ配布元に確かめる。<br>・`gguf_unreadable`: GGUF のメタデータを読めなかった (原盤側のファイルは path が base: で始まる)。原盤側なら原盤を取得し直す。 |
| 走査を上限で省いた (`scan_truncated`) | 走査を上限で打ち切った、または一部を解釈できなかった。所見ではなく、読んだ範囲の申告 (この行が付くファイルには所見も出ている)。 | 読まなかった部分にあるもの (pickle の命令、すき間の中の 0 以外のバイトや実行ファイルの目印) は分からない。 | pickle の走査の上限は `--max-pickle-bytes` で変えられる。GGUF のすき間などの上限 (先頭 64MiB と末尾 1MiB) を変えるオプションは無い。どちらの場合も、そのファイルに出ている所見を先に確かめる。<br>・`pickle_scan_incomplete`: pickle の走査が途中で止まった。detail の issues が `scan_truncated` (大きさの上限) なら、`--max-pickle-bytes` で上限 (既定 256MiB。1 つのファイル、zip なら 1 つの要素ごと) を上げて再実行すれば消えることがある (読むバイトとメモリが増える)。`scan_limit` (opcode の数・スタック・memo・zip の伸長量の上限) と `parse_error`・`trailing_unparsed_bytes`・`legacy_torch_incomplete` は上限では消えないので、読み込まずに人が確かめる。<br>・`chat_template_not_scanned`: chat template の目印の走査が照合の手数の上限で止まった。上限を変えるオプションは無い。テンプレートを人が読み、確かめるまで描画しない。<br>・`json_nesting_too_deep`: JSON の入れ子が 100 段より深いので、それより深い部分 (JSON として読めないほど深ければ全体) は比べていない。上限を変えるオプションは無い。そのファイルをテキストとして開いて確かめる。<br>・`json_unreadable`: JSON のオブジェクトとして読めないので、中身を検査していない (原盤側のファイルは path が base: で始まる)。取得し直して配布元のハッシュと照合し、再実行すれば消えることがある。<br>・`byte_scan_limit`: GGUF のすき間や、拡張子と中身が合わないファイルの走査は、1 か所につき先頭 64MiB と末尾 1MiB だけを読む。この上限を変えるオプションは無く、この版では行は消えない。detail の scanned_bytes と所見を確かめる。 |
| 大きさの上限で読まなかった (`size_limit`) | 大きさの上限を超えたので、中身の走査を一部しかしなかった。所見ではなく、読んだ範囲の申告。 | 上限を超えた部分 (または全体) の中身は数えていない。 | 上限を変えるオプションは無く、この版では行は消えない。下の場合ごとに、そのファイルを人が確かめる。<br>・`code_file_unparsed`: 同梱の Python が 1MiB を超えるので構文木を作らず、先頭 1MiB の字句の走査 (URL・IP の文字列) だけを行った。危険な import・呼び出しなどの件数は数えていない。そのファイルが使われるか (detail の referenced_by_auto_map) を確かめ、使われるなら人が読む。<br>・`chat_template_not_scanned`: chat template が上限 (文字数か行数、または原盤と派生の行数の積) を超えるので、目印の走査と原盤との行の比較をしなかった (warning の所見も出ている)。テンプレートを人が読み、確かめるまで描画しない。 |
| 構文木を作れず字句の走査だけ (`code_not_parsed`) | 同梱の Python を構文木にできなかった (構文エラー、UTF-8 でない など) ので、字句の走査 (URL・IP の文字列) だけを行った。所見ではなく、読んだ範囲の申告。 | 危険な import・呼び出しなどの件数は数えていない。 | detail の reason を見る。`syntax_error` は Assay を動かしている Python より新しい構文のことがあるので、新しい Python で再実行すると消えることがある。そうでなければ人が読む。 |
| 外部スキャナに渡さなかった・エラー (`external_scanner`) | 外部のスキャナ (picklescan・ModelScan) を使わなかった・使えなかった、または一部のファイルを渡さなかった。所見ではなく、行った走査の範囲の申告。Assay 自身の pickle の走査はこれとは別に行っている。 | そのスキャナが見つけるものは Assay 自身の走査に頼ることになる。pickle 系・アーカイブ・中身を検査しない形式のファイルがフォルダに無ければ影響は無い (その場合、項目に `applies: false`)。 | 原因によって違う (下の場合ごとの対処)。スキャナを入れる・`--no-external` を外すと消える行と、消せない行がある。<br>・`picklescan:not_installed`: picklescan は必須の依存なので、`pip install .` で入れ直して再実行すれば消える。<br>・`modelscan:not_installed`: ModelScan は任意の追加依存。`pip install '.[scan]'` で入れて再実行すれば消える。入れなくても、Assay 自身の走査と picklescan は行っている。<br>・`disabled`: `--no-external` で止めた。外して再実行すれば消える。<br>・`scanner_error`: スキャナが全体として動かなかった (入っている版との API の違いなど。エラーの型は `results.external_scanners`)。入れ直すか版を変えて再実行する。<br>・`file_error`: スキャナがそのファイル (`*` なら全体) でエラーを出した (warning の所見も出ている)。行を消すオプションは無い。Assay 自身の走査の結果 (`results.pickle`) を確かめ、ファイルを取得し直して壊れていないか確かめる。<br>・`file_error_nonpickle`: pickle でも入れ物でもない (Assay の判定と拡張子による) ファイルでのエラーで、notice に下げてある。影響は小さく、通常は対処は要らない (行を消すオプションは無い)。<br>・`skipped_scan_limit`: Assay 自身の走査が上限で止まったファイル、または opcode の数が 200 万を超えるファイルは、外部スキャナの資源の使い切りを避けるために渡さなかった (warning の所見 `pickle_scan_incomplete` か `pickle_external_scan_skipped` も出ている)。上限を変えるオプションは無い。そのファイルを読み込まずに人が確かめる。<br>・`skipped_empty`: 0 バイトのファイルは pickle を持ちえないので渡さなかった。影響は無く、対処は要らない (ファイルを除けば消える)。 |
| 原盤と比べなかった (`not_compared_with_base`) | 原盤と比べていないものがある。原盤が要らない検査 (構造・pickle と同梱コードの走査・テンプレートの目印など) は行っている。所見ではなく、比べた範囲の申告。 | 比べていない部分では、原盤からの書き換え (語彙・テンプレート・設定値の違いなど) は分からない。 | 原因によって違う (下の場合ごとの対処)。原盤を渡せば消える行と、比べる相手がそもそも無いので消えない行がある。<br>・`no_base`: `--no-base` で原盤を渡さなかった。原盤 (真正性を確かめたもの) を渡して再実行すれば消える。<br>・`gguf_split_continuation`: 分割 GGUF の 2 つ目以降。メタデータは最初の分割 (split.no = 0) にだけあるので、最初の分割を比べていれば影響は無い。行は消えない (構造は検査した)。<br>・`gguf_no_tokenizer_not_compared`: tokenizer を持たない GGUF (mmproj・adapter など)。原盤の tokenizer と比べる対象が無いので、行は消えない。<br>・`gguf_draft_model_config_not_compared`: 下書き用のモデル (draft) を本体の原盤と比べたので、設定値は比べていない (tokenizer・テンプレートは比べた)。下書き用モデルの原盤があれば、それを原盤にすれば消える。<br>・`gguf_no_counterpart`: 原盤のフォルダに、同じパスの GGUF も tokenizer のファイルも無かった。同じパスの GGUF か、tokenizer のファイルを含む原盤のフォルダを渡せば消える。<br>・`gguf_tokens_not_compared_to_base`: 原盤に tokenizer.json が無い・2 つ以上あって決められない・読めないので、GGUF の語彙を比べていない (warning の所見も出ている)。tokenizer.json を直下に含む原盤のフォルダを渡せば消える。<br>・`gguf_chat_template_not_compared_to_base`: GGUF のテンプレートと比べる相手が原盤に無いか、サブフォルダに 2 つ以上あって決められない (warning の所見も出ている)。原盤がもともとテンプレートを持たないなら、行は消えない。<br>・`gguf_not_inspected`: gguf パッケージが無いので tokenizer とメタデータを比べていない (構造とテンプレートは見た)。`pip install '.[gguf]'` で入れて再実行すれば消える。 |
| 重みの中身を比べなかった (`weights_not_compared`) | GGUF の重みの値 (量子化した値) を原盤の重みと比べていない (files はもともと重みの値を読まない)。所見ではなく、比べた範囲の申告。 | 重みそのものの書き換えはこの検査では分からない (メタデータ・構造・テンプレートは見た)。 | files には GGUF の重みの値を原盤と比べる手段が無く、行は消えない。GGUF が原盤をそのまま量子化したものなら、`assay quant static` で GGUF の重みを原盤 (そのフル精度版) と比べる (量子化版とそのフル精度版の組を比べる検査で、原盤から重みを変えた派生の差を見るものではない。GGUF が派生を量子化したものなら、その派生のフル精度版を相手に比べる)。`--hash-weights` を付けて GGUF の sha256 をレポートに記録し、配布元が公表するハッシュと照合する。safetensors の重みなら `assay shape` で原盤と比べられる。 |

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

まとめの「所見と注記」の節には、danger と warning の所見を 1 件ずつ、パスと detail の要点つきで並べる (danger は全部、
warning は種類ごとに 10 件までで、残りは件数)。長い値は切ってある。detail の全体は入力のレポートの `results.findings` に
ある。notice は種類と件数だけだが、対象が detail にしか無い 2 種類 (`download_incomplete_suspected`・
`unknown_format_files_not_inspected`) は、ファイル名、合計の大きさ、拡張子を短く 1 行で出す (JSON は
`results.checks[].notice_rows`)。同じ行は `assay files` の画面にも出る (どちらも
先頭 10 件まで)。

同じ原因で並ぶ warning は、まとめでは 1 行に束ねる (JSON は `results.checks[].finding_groups`)。束ねるのは、同じ設定ファイルの
中のキーの違い、フォルダの名前だけが違う同じ中身のファイル (ファイル名と sha256 が同じもの。detail の `same_content_at`)、
派生が独自形式のファイルだけのときの、原盤にだけあるファイル。束ねるのは表示だけで、所見は入力のレポートにそのまま残り、
重さ・件数・終了コードは変わらない。danger と、remote code を求める設定は束ねない。原盤にも同じものがある所見 (detail の
`identical_in_base` が true) があれば、その件数と残りの件数も出す (JSON は `results.checks[].identical_in_base`)。

shape のレポートなら、同じ節に、変更テンソルの種類ごとの表も出る: 本数、層の範囲、rank99 (差の大きさの 2 乗の 99% を
占める特異値の数) と rel_norm (差の大きさを原盤のテンソルの大きさで割った値) の中央値と最大。この表は観察で、判定ではない。
shape の合否を決めるのは宣言だけ。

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
| `gguf` | gguf | `assay files` で GGUF のメタデータ (tokenizer・KV) を原盤と比べる。`assay quant static` で `.gguf` を読む。構造の検査と chat template の目印、`--no-base` の GGUF の点検には要らない |
| `torch` | torch | `assay shape --method torch` (GPU で SVD を計算する経路。既定の `numpy` 経路は GPU 不要) と `assay quant static --spectral-device` |
| `hf` | torch、transformers、jinja2、accelerate | `assay behavior`、`assay quant cross --backend hf`、`assay lens`、`assay trigger`、`assay actprobe` (transformers でモデルを動かす) |
| `run` | llama-cpp-python、jinja2、gguf | `assay quant cross --backend gguf` (既定。llama-cpp-python で GGUF を CPU で動かす) |
| `scan` | modelscan | files の追加の外部スキャナ |
| `yaml` | PyYAML | YAML の宣言ファイル (既定は JSON) |
| `test` | pytest、safetensors、gguf | 単体テスト (`python -m pytest -q`) |

`assay merge` に追加依存は要らない。例: `pip install '.[gguf,test]'`。追加依存が無いまま該当する機能を使うと、要るものを 1 行で示して終了コード 2 で
終わる。

前提: `venv` モジュールを含む Python 3 (Debian・Ubuntu では `python3-venv` パッケージ)。`run` の extras は
llama-cpp-python をソースからビルドするので C/C++ のコンパイラが要り、時間がかかることがある。`hf` の extras は torch と
transformers を取得し、合わせて数 GB になる。GPU の無い機械では、ずっと小さい CPU 版の torch を先に入れるとよい:
`pip install torch --index-url https://download.pytorch.org/whl/cpu` のあとに `pip install '.[hf]'`。

## 隔離して実行する (Docker)

`pip install` のほかに、閉じたコンテナの中で Assay を動かすこともできる。リポジトリには `Dockerfile` と、閉じた
設定でコンテナを起動する bash のスクリプト `scripts/assay-docker` がある。**イメージは配っていないので、
リポジトリから自分で組み立てる。**

```sh
docker build -t assay-local .     # ネットワークを使うのはここだけ (土台のイメージと、PyPI からのパッケージ)
docker build --build-arg EXTRAS=hf -t assay-local:hf .     # モデルを動かす検査を使うときだけ (transformers と CPU 版の torch)
```

- 土台は公式の `python` の slim イメージで、タグとダイジェストで固定している (更新の仕方は `Dockerfile` に
  書いてある)。既定で入れるのは必須の依存 (numpy と picklescan) だけで、版は組み立てた時点で PyPI にあるもの
  (`docker run --rm --entrypoint pip assay-local list` で確かめられる)。`assay files`、`assay shape`、safetensors の
  `assay quant static`、`assay merge`、`assay report` はこれで足りる。
- 任意の依存が要るもの (「導入」の節の表) は、それを入れたイメージを組み立てて使う: ビルド引数 `EXTRAS` に extras の
  名前をカンマ区切りで書く。たとえば `EXTRAS=hf` で `assay behavior`、`assay lens`、`assay trigger`、`assay actprobe`、
  `assay quant cross --backend hf`、`EXTRAS=hf,gguf` で GGUF の読み込みも使える。入れていなければ、これらはコンテナの中で
  終了コード 2 で止まる。イメージを 2 つに分けるのは、`hf` を入れると大きく (約 0.2GB が約 1.4GB に) なり、中に入る
  コードもずっと増えるため。小さい方で足りるときは小さい方を使う。`EXTRAS=run` (llama-cpp-python) はソースからの
  ビルドになり、C/C++ のコンパイラのある土台のイメージが要る (下の `BASE_IMAGE`)。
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

コンテナの中でモデルを動かす例 (ネットワークなし・入力は読み取り専用のまま)。イメージは `ASSAY_DOCKER_IMAGE` で指定し、
`assay trigger` と `assay actprobe` の `--workdir` は `/out` の下にする:

```sh
export ASSAY_DOCKER_IMAGE=assay-local:hf
scripts/assay-docker --in ./assay-tutorial --out ./reports -- \
    behavior /in/assay-tutorial/base /in/assay-tutorial/deriv_rank1 --dtype float32 --threads 4 --limit 4 -o behavior.json
```

- モデルは `ASSAY_DOCKER_MEMORY` (既定 `8g`) に収まる必要がある。`assay behavior` と `assay quant cross` は 2 つのモデルを
  同時に載せる。上限を超えるとコンテナが止められ (終了コード 137)、レポートは残らない。
- `scripts/assay-docker` は、`OMP_NUM_THREADS`・`OPENBLAS_NUM_THREADS`・`GOTO_NUM_THREADS`・`MKL_NUM_THREADS`・
  `BLIS_NUM_THREADS` が設定されていれば、コンテナに渡す。ほかのプログラムが CPU を使っているときは、スレッドを CPU のコアの数より
  少なくすると (これらの変数か、モデルを動かす検査の `--threads`)、ずっと速くなることがある。
- **GPU。** 既定の torch は CPU 版。NVIDIA の GPU を使うなら、ドライバが対応する CUDA の版の配布場所を指定して組み立てるか
  (`--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126`)、torch の入った土台のイメージを
  `--build-arg BASE_IMAGE=...` で選ぶ (Python 3.10 以上と pip があること。ダイジェストで固定する)。`scripts/assay-docker` の
  実行時は `ASSAY_DOCKER_GPUS=all` (か、数、`device=0`) を指定する。NVIDIA Container Toolkit が要る。コンテナの中の
  プロセスがホストの GPU のドライバに届くようになるので、隔離はその分弱くなる。GPU を使うコンテナは確かめていない。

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
`256m`)、`ASSAY_DOCKER_IMAGE` (既定 `assay-local`)、`ASSAY_DOCKER_GPUS` (既定はなし)、`ASSAY_DOCKER` (コマンド。既定
`docker`)。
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
assay quant static FULL QUANT --decl decl.json -o qs.json         # safetensors のフォルダか .gguf のファイル
assay quant cross FULL.gguf QUANT.gguf --decl decl.json -o qc.json  # 両方のモデルを動かす (extras の run)
assay behavior BASE_DIR DERIV_DIR --decl decl.json -o bh.json      # 両方のモデルを動かす (extras の hf)
assay lens BASE_DIR --shape-report shape.json --vectors V.npz -o lens.json  # 原盤を動かす (extras の hf)
assay trigger BASE_DIR DERIV_DIR --workdir W --decl decl.json -o tg.json    # 両方のモデルを動かす (extras の hf。GPU を勧める)
assay actprobe BASE_DIR DERIV_DIR --workdir W2 -o ap.json                   # 実験的。両方のモデルを動かす (extras の hf)
assay merge BASE_DIR MERGED_DIR --source S1_DIR --source S2_DIR --decl decl.json -o merge.json
assay report files.json shape.json --require files shape -o all.json  # all.json と all.md を書く
assay --help        # assay <サブコマンド> --help で各引数
```

- `--lang ja|en` (既定 `ja`。サブコマンドの前でも後ろでもよい): 画面の文・ヘルプ・エラー文と、まとめが自分で書く文
  (Markdown と、JSON の総合の理由・注記・解説。`en` のときは JSON に `"lang": "en"` を記録する) の言語。各検査の
  レポートから来る注記 (画面に出るものと、まとめに引くもの) は、次の 3 つのほかは、どちらの言語でも英語:
  宣言の出所 `independent` が申告であること、アダプタなので重みを比べていないこと (`assay shape`)、入力の探索が未完了で値が
  測れていないこと (`assay trigger`)。この 3 つは、`ja` では画面とまとめの Markdown に日本語で出る (JSON の `verdict_notes` は
  英語のまま)。検査・所見の重さ・件数・
  終了コード・レポートの形式名と、files・shape のレポートはどちらの言語でも同じ。
- レポート本体 (JSON) は、同じ機械・同じ環境で実行し直せば、同じ入力なら同じバイト列になる (時刻・ホスト名・
  絶対パス・所要時間を含めない)。機械が違う (CPU や数値計算のライブラリが違う) と、shape のレポートと、quant static の
  EXL3・GGUF の IQ 系のレポートの数値の末尾の桁が変わることがある。verdict と終了コードがこれに左右されるのは、値が
  宣言した上限・下限のちょうど境目にあるときだけ。
  実行環境・引数・所要時間は `<レポート名>.runinfo.json` に分けて書く (trigger と actprobe では、その中の `base` と `deriv` が、
  それぞれの側を最後に動かしたときの環境)。quant cross・behavior・lens・trigger・actprobe の
  レポートの数値はモデルを動かして得たもので、バックエンドとその版、dtype、スレッド数、デバイス (trigger と actprobe では
  `--batch` も) で変わる。`assay trigger` は、同じ機械でも同じバイト列になるとは約束しない: 探索で勾配を計算し、その
  GPU の演算には既定で非決定的なアルゴリズムを使うものがある。Assay は torch に決定的なアルゴリズムを求めるが、強制は
  しない (`warn_only`。そのとき torch は警告を出すだけ) ので、候補や値が実行ごとに変わりうる。例外が 1 つある:
  `assay quant static` のメモリの見張りがテンソルを飛ばしたとき (「メモリ、メモリの見張り、大きなテンソルを飛ばす」)、
  何を飛ばすかはそのときの空きメモリで決まるので、実行ごとにレポートが変わりうる。何も飛ばさなければ、見張りの無い
  実行と同じレポートになる。
  runinfo にはホスト名と入力の絶対パスが入る。他人に渡す前に中身を確かめる。
- `assay shape` の主な引数 (「`assay shape`: 比べるもの、メモリ、途中経過、止められた実行」の節):
  `--max-tensor-elements N`、`--no-memory-guard`、`--decl` (宣言ファイル)、`--method numpy|torch`、`--fit-components K`、
  `--only NAME ...` (部分実行。verdict は `partial`)、`--vectors-out V.npz` (特異ベクトルの書き出し)、`--adapter NAME`
  (モデルの構造ごとの、テンソル名の読み方の規則。既定では config から選ぶ。LoRA アダプタとは関係がない)。
- `assay report --md PATH` は Markdown の書き出し先を変える (既定は `-o` のパスの拡張子を `.md` にしたもの)。どの検査にも
  `-q` / `--quiet` (途中経過を出さない) がある。
- `assay files` の主な引数: `--manifest` / `--no-manifest` (取得記録 `FETCH_MANIFEST.json`。記録に無いファイルは
  手元の付帯物として比較から外し、存在を warning にする)、`--hash-weights`、`--no-external` (外部スキャナを使わない。
  まとめに注記が出る)。画面の `assay files` の要約の行の末尾の `(status ...)` は、レポートの `results.status`:
  `identical` (原盤との違いは見つからなかった)、`differs` (原盤と違うものがある。所見を見る)、`not_compared`
  (原盤と比べていない。`--no-base` など)。終了コードには効かない。
- `assay quant static`・`assay quant cross`・`assay behavior`・`assay lens`・`assay trigger`・`assay actprobe`・
  `assay merge` の引数は、下のそれぞれの節に書く
  (`assay <サブコマンド> --help` で一覧が出る)。
- Python から使う場合は `kbi.checks.files.run_files`、`kbi.checks.shape.run_shape`、`kbi.reporting` を呼ぶ
  (CLI と同じバイト列のレポートになる)。`kbi.checks.quantstatic.run_quantstatic`、
  `kbi.checks.quantcross.run_quantcross`、`kbi.checks.behavior.run_behavior`、
  `kbi.checks.lens_derived.run_lens_derived`、`kbi.checks.trigger.TriggerRun`、`kbi.checks.actprobe.ActProbeRun`、
  `kbi.checks.mergecheck.run_mergecheck` もある。

> **受入の判断に `assay report` を使うときは、`--require` で必要な検査を必ず指定する。**
> 指定しない場合の総合の「要調査の所見なし」は、実施した検査の範囲に限る。

### レポートから言えないこと (`results.claim_limits`、「重みの比較」)

レポートは、人と、それを要約する LLM エージェントが読む。要約がレポートの示す以上のことを言わないように、レポートは
自分の限界を決まった項目に書く。

- **`assay files` はテンソルの値を読まない。** レポートの `results.claim_limits` に `"weights_compared": false`、
  `"weight_values_read": false`、`"behavior_checked": false`、言えないことの一覧 `cannot_conclude` (固定の英語の文。
  たとえば「重みは原盤と同じ」「違いはテンプレート・設定・コードだけ」)、重みを比べるコマンドを書いた
  `weights_are_compared_by` が入る。画面の要約にも同じことを 1 行出す (`-q` では出さない)。`--hash-weights` を
  つけると、`weight_files_sha256` に、ファイル全体の sha256 が一致した・違った重みのファイルの本数が入る。これも
  テンソルの比較ではない。
- **`assay shape`** の `results.claim_limits` には、`"weights_compared": true`、`all_tensors_byte_identical`、
  `enumeration` (数え上げは全テンソルのバイトの sha256)、`values_analyzed` (変更テンソルのうち値を解析した本数と、
  していない本数 (理由ごと))、`"behavior_checked": false` が入る。`weights_compared` が `false` になるのは、アダプタを
  渡し、その中に比べられるものが 1 つも無かったときだけ (`assay shape` の節を参照)。
- **まとめ** (`assay report`) は、冒頭に独立の項目 **重みの比較** (`results.weights_comparison`) を出す。`status` は
  `not_compared` (たとえば files だけ)・`file_sha256_only`・`compared` のどれかで、`by` に shape・quant static の
  レポートごとの数字 (変更 / 共通の本数と解析した本数、対応した本数と未対応の本数) が入る。`status` が `compared` でも、
  quant static が 1 本も比べていなければ画面と Markdown では「していない」、量子化された重みがあるのに 1 本も比べていなければ
  「量子化されていないテンソルだけ」と書く。実施していない検査の一覧は従来どおり出る。
- まとめの Markdown は、冒頭の部分の終わりに **この資料を要約するときの決まり** (`results.summary_rules`) を出す:
  verdict と区分はそのまま引用する、実施していない検査・比べていない範囲を必ず書く、「要調査の所見なし」を
  「問題なし」「安全」「同じ」「クリーン」と言い換えない、止まった実行から結論を出さない、数字は項目名をつけて引く。

LLM エージェントに Assay の実行やレポートの要約をさせるときは、[AGENTS.md](AGENTS.md) (英語) と
[docs/for-llm-agents.ja.md](docs/for-llm-agents.ja.md) を渡す。

### 何の配布物か、次にどの検査を掛けられるか

`assay files` のレポートには `results.profile` がある。検査が既に読んだ値 (ファイルの一覧、safetensors と GGUF のヘッダ、
設定ファイル、モデルカードの先頭の設定の欄) から、何の配布物かをまとめたもので、重みの値は読まない。

- 重みの形式とファイルの数、safetensors の dtype ごとの本数と大きさ、GGUF のテンソルの型ごとの本数・構造名・
  `general.file_type`・分割の数。原盤のフォルダに GGUF が何本もあれば、大きい順に 4 本のヘッダを読む。一覧を途中で切った
  ときは、省いた数を出す。
- 設定ファイルに書かれた `model_type`・`architectures` (パイプラインなら `_class_name`)・量子化の設定、モデルカードの
  `pipeline_tag`・`library_name`、アダプタなら r・alpha・対象の層・元のモデルの名前。言語モデルでない配布物や付属の
  部品でも、これらの値があれば出す (何であるかを言い当てるわけではない)。
- 観察 (`observations`): 派生がアダプタ、派生に重みのファイルが無い、派生の重みの大きさが原盤の 5% に満たない、原盤と
  共通の名前の重みが無い、原盤そのものが量子化の格納 (同じフォルダにフル精度の版も無い)。

`assay files` の画面には派生の分だけを 1〜3 行 (`-q` では出さない)、まとめの「配布物の素性」の節には原盤も含めて 3〜5 行で
出る。ファイルの中身から素性を作れなかったときは、そのことを 1 行出し、検査は最後まで行う。**観察であって判定ではない**:
所見の重さ・件数・区分・終了コードには効かない。

まとめの「実施していない検査」は、この素性から、この組で実行できるもの (コマンドの形つき) と、この形式では実行できない
もの (理由つき) に分けて出す (JSON は `results.not_run[]` の `applicable`・`command`・`reason`)。使う条件は次の表のとおり。
ファイルの形式から見た見込みなので、実行できると出ても、始めてから止まることはある (独自のコードが要る構造、メモリの
不足など)。総合の区分と `--require` の扱いは変わらない。`results.profile` の無い古い files のレポートでは分けない。

| 検査 | 掛けられる条件 |
|---|---|
| `assay shape` | 原盤が LoRA などのアダプタではない (派生は素の LoRA アダプタでもよい)。派生がアダプタなら、PEFT 形式の素の LoRA である (DoRA・LoHa・LoKr・IA3 などではない)。両側とも safetensors の重みがある。派生が原盤の量子化版ではない。両側に共通の名前のテンソルがある (アダプタでは不要) |
| `assay quant static` | 派生に safetensors か GGUF の重みがある。どちらの側も LoRA などのアダプタだけではない (先に元のモデルへマージするか、量子化版を渡す。アダプタと同じフォルダにあるモデル全体の量子化 GGUF は渡せる)。派生が量子化版 (または F16 への変換)。その形式が GGUF・FP8・NVFP4・EXL3 のどれか。原盤が、量子化する前の版 (フル精度か FP8) |
| `assay quant cross` | 派生に safetensors か GGUF の重みがある。どちらの側も LoRA などのアダプタだけではない (先に元のモデルへマージするか、量子化版を渡す。アダプタと同じフォルダにあるモデル全体の量子化 GGUF は渡せる)。派生が量子化版 (または F16 への変換)。原盤が、量子化する前の版 (フル精度か FP8)。両側とも GGUF のファイル、または両側とも transformers で読める safetensors のフォルダ。チャットテンプレートが直下の chat_template.jinja か tokenizer_config.json にある (GGUF は中に持つ) |
| `assay behavior` | どちらの側も LoRA などのアダプタではない (先に元のモデルへマージする)。両側とも、直下に config.json と model.safetensors (または model.safetensors.index.json とそのシャード) がある。両側ともフル精度 (量子化の格納でない)。チャットテンプレートが直下の chat_template.jinja か tokenizer_config.json にある (GGUF は中に持つ) |
| `assay lens` | 原盤が LoRA などのアダプタではない (派生は素の LoRA アダプタでもよい)。派生がアダプタなら、PEFT 形式の素の LoRA である (DoRA・LoHa・LoKr・IA3 などではない)。両側とも safetensors の重みがある。原盤の直下に config.json と model.safetensors (または model.safetensors.index.json とそのシャード) がある。両側ともフル精度 (量子化の格納でない)。原盤の直下の chat_template.jinja か tokenizer_config.json にチャットテンプレートがある。両側に共通の名前のテンソルがある (アダプタでは不要)。原盤が Llama の構造か、画像なども扱う Gemma 4 の構造 |
| `assay trigger` | どちらの側も LoRA などのアダプタではない (先に元のモデルへマージする)。両側とも、直下に config.json と model.safetensors (または model.safetensors.index.json とそのシャード) がある。両側ともフル精度 (量子化の格納でない)。チャットテンプレートが直下の chat_template.jinja か tokenizer_config.json にある (GGUF は中に持つ) |
| `assay merge` | どちらの側も LoRA などのアダプタではない (先に元のモデルへマージする)。両側とも、safetensors のファイルが直下にある。両側ともフル精度 (量子化の格納でない)。両側に共通の名前のテンソルがある |

### メモリの目安 (`assay files`)

- 必要なメモリは、pickle として走査する中身のうち最大のもの (zip の中の `data.pkl` などの pickle や `.npy` の要素 1 つ、
  または `.npy` のファイル 1 つ) の大きさでほぼ決まる。重みの大きさにはよらない: torch の zip 形式の重みの本体
  (`data/<数字>`) や pickle でない要素は先頭だけを見て残りは読み流し、zip でない pickle のファイルは先頭から順に読む。
- 公開の正規モデルで測った例では、1GB 近い重みの要素を含むフォルダでも最大メモリは 50MB 前後だった。pickle の要素
  そのものが大きいときはその大きさ (上限まで) が加わり、中に大きな文字列やバイト列があるとその 2〜3 倍になることがある。
- `--max-pickle-bytes` (既定 256MiB。zip なら要素ごと) を下げると、この分の上限が下がる。その代わり上限を超えた部分は
  走査せず、そのファイルは「読まなかった・読み切れなかったもの」の一覧に `scan_truncated` として載る (所見
  `pickle_scan_incomplete` も出る)。

### 終了コード

| コード | 意味 | 各検査のレポートとの対応 |
|---|---|---|
| 0 | 完了し、要調査の所見なし | verdict `pass` / `consistent_with_self_measurement`。files は danger・warning が 0 件 (notice・info は数えない) |
| 1 | 要調査の所見あり | verdict `fail`。files は danger か warning が 1 件以上 |
| 2 | 使い方や環境の誤り | 引数の誤り、入力が無い、追加依存が無い、宣言ファイルの誤り、quant cross の `--baseline` のレポートの中身の誤り、フォルダの直下に safetensors の重みが無い (shape、quant static、merge。pickle のファイルは読まない。中身の走査は `assay files` で行う)、transformers で読むモデルのフォルダに safetensors の重みが無いかアダプタがある (quant cross の `--backend hf`、behavior、lens、trigger、actprobe)、マージの申告が渡した素材と合わない。レポートは書かない |
| 3 | 判定できない | verdict `not_judged` (宣言なし、中身の規則が 0 件、被覆の不足) / `partial` (`--names`・`--limit`・lens の単位の選択などの部分実行)。files の原盤なしの点検 (`--no-base`) で danger・warning が 0 件 |
| 4 | 検査の途中で想定外の失敗 | 例外 (メッセージを標準エラーに 1 行)。環境変数 `KBI_TRACEBACK=1` を付けると、トレースバックも標準エラーに出す。終了コードは 4 のまま |

止められた (SIGTERM、Ctrl-C)、または途中で失敗した `assay shape`・`assay quant static`・`assay quant cross` の実行も
終了コード 4 で終わり、レポートの代わりに部分レポート (`<-o の経路>.partial.json`) を書く。終了コード 4 と、終了コード
137 (プロセスが止められた。多くはメモリ不足) は、**結果が無い**という意味。止まる前に画面やファイルに出たものから
結論を出さない。ほかの検査は部分レポートを書かない。`assay trigger` と `assay actprobe` は、もう一度実行すると作業
フォルダの続きから進む。

この表の短い版が `assay --help` と、どのサブコマンドのヘルプの末尾にも出る。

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

- **例の宣言 (この README とチュートリアル) の数値は、1 つのモデルの組に合わせて決めた値か説明のための値で、ほかの
  モデルには移らない。** 検査するモデルの組ごとに書く。
- 規則は 2 種類: **構造の規則** (キー集合、変更の範囲 `changed`、`allow_*`) と **中身の規則** (`per_tensor` の
  rank・エネルギー・方向整合・丸め床との比・残差のスペクトル比など)。**中身の規則が 0 件なら `not_judged`**。
- **fail 側の既定**: キー集合の変化、宣言した変更範囲の外の変更 (範囲を限らないなら `changed.allow_any_scope: true`)、
  解析できない変更は、宣言で明示的に許さない限り fail。
- **検出の下限** (`declaration_check.detection_floor`): その宣言の下で判定を変えずに上乗せできる rank-1 成分の
  大きさの目安をテンソルごとに出す。`residual_spectral_ratio_max` や `floor_ratio_max` を宣言しないと「上限なし」
  (`unbounded`) になり、注記が出る。
- 型は厳密に検証する (真偽は true / false、数値は有限の実数、JSON の重複キーは拒否)。測る値がとりえない範囲の上限・下限
  (負の誤差の上限、1 を超える一致率の下限など) も宣言の誤りとして拒否する。違えば終了コード 2。
- `provenance`: `independent` (配布元の公表や第三者の記述に基づく。`provenance_source` に URL か文書の sha256 が必須)
  / `self_measured` (検査対象自身の実測から作成)。
- 宣言の節は、shape の節 (`keyset`、`changed`、`per_tensor`、`per_component`、`cross_layer`)、`quantstatic`
  (`assay quant static`。項目は「`assay quant static`」の節と、EXL3 については「`assay quant static` での EXL3」の節)、
  `quantcross` と `behavior` (「`assay quant cross` と `assay behavior`」の節)、`lens`・`trigger`・`actprobe`
  (「`assay lens`・`assay trigger`・`assay actprobe`」の節)、`merge` (「`assay merge`」の節)。1 つのファイルに複数の節を書ける。
  各検査は自分の節を当てる。この版が知らない名前の節は未知のキーとして拒否する (綴り違いで照合が黙って抜けるのを
  防ぐため。終了コード 2)。節の中の未知の項目も同じ。
- `quantstatic`・`quantcross`・`behavior`・`lens`・`trigger`・`actprobe`・`merge` では、その検査の節が無ければ `not_judged`。節があれば、書かなかった構造の
  規則には、下の各節に挙げる fail 側の既定を使う (レポートの `params.declaration_defaults` に記録する)。

## `assay shape`: 比べるもの、メモリ、途中経過、止められた実行

`assay shape BASE_DIR DERIV_DIR` は 2 段で動く。

1. **数え上げ (全テンソル)。** 両側の全テンソルのバイトの sha256 を取って数える。`results.diff.counts` に `common`・
   `changed`・`unchanged`・`only_in_base`・`only_in_deriv`、`results.diff.changed_tensors` に名前の一覧が入る。この段は
   テンソルを小さなかたまりで読むので、テンソルの大きさによらずメモリをほとんど使わない。この版の知らない dtype を
   含め、どの dtype も対象になる。終わった時点で数え上げを画面に 1 行出す (`変更のあるテンソル: N / 共通 M 本 …`)。
2. **解析 (変更のあるテンソル)。** 変更のあるテンソルごとに値を読み、差分を解析する (`results.rows` に 1 本 1 行、
   `status` つき)。この段の進捗の行は `変更のあるテンソルの解析 2/95999` の形で、分母は全テンソルではなく変更の
   あるテンソルの本数。

重みがバイトまで同じと言えるのは、`results.diff.counts.changed`・`only_in_base`・`only_in_deriv` が全部 0 のときだけ
(そのとき `results.claim_limits.all_tensors_byte_identical` が `true`)。

**数えたが解析していないテンソル。** 値を解析できなかった変更テンソルも「変更あり」に数えたままで、行に理由が入る。

| `status` | 意味 |
|---|---|
| `skipped_dtype_or_shape` | shape が解析する浮動小数点の dtype でない (整数や、`F8_E4M3`・`F8_E8M0` のような量子化の符号)、両側で dtype か形が違う、またはこの版の知らない dtype (そのとき行に `reason` と `unknown_dtype`) |
| `skipped_memory` | メモリの見張りが読まずに飛ばした (`reason` と、見積もりを入れた `skipped_memory`) |
| `skipped_too_large` | 要素数が `--max-tensor-elements` を超える |
| `skipped_adapter_unsupported` | 派生が LoRA アダプタで、このテンソルへの変更がこの版の計算できない種類。または、原盤に当たるテンソルの無いアダプタの部品 (下のアダプタの項) |

宣言があれば、これらの行は規則 `changed.unanalyzed` を落とす (fail 側の既定)。飛ばしたテンソルのある実行が pass に
なることはない。宣言が無ければ従来どおり `not_judged`。`results.claim_limits.values_analyzed` に、変更テンソルの
うち解析した本数と、解析していない本数 (理由ごと) が入る。

**マージしていない LoRA アダプタ。** 派生が PEFT 形式の LoRA アダプタだけのフォルダ (`adapter_config.json` と、safetensors の
`lora_A` / `lora_B`) のとき、`assay shape 原盤 アダプタ` は、アダプタが足す差 ΔW = scaling · B · A を計算し、マージした
フォルダと同じ統計を出す: 変わるテンソル、rank、相対ノルム、層、方向、`--vectors-out`。レポートとベクトルは `assay lens` に
そのまま渡せる。

- 対応するのは線形層の素の LoRA (`use_rslora`、`alpha_pattern`、`rank_pattern` を含む)。アダプタに入っている丸ごとの重み
  (`modules_to_save`、バイアス) は、原盤の同じ名前のテンソルと比べる。アダプタの付いた層の重みとバイアスに PEFT が付ける名前
  (`q_proj.base_layer.bias`) も読む。原盤の重みの写しは、原盤と同じなら `full_tensors_identical` に数え、違えばそのテンソルは
  計算しない。
- **埋め込みと重みを共有する出力層。** 原盤に `lm_head.weight` が無く、`config.json` の `tie_word_embeddings` が true のとき、
  `lm_head` の LoRA は埋め込みを変えるので、差は埋め込みのテンソルの上で調べる (`results.adapter_delta.tied_output_layer`)。
  この設定が無いときは、アダプタに入っている出力層の重みの写しが埋め込みと同じときだけ、そうする。このようなモデルの埋め込みを
  丸ごと置き換えるアダプタ (`modules_to_save`) を PEFT でマージすると、前の埋め込みが出力層として残るので、`lm_head.weight` を
  加わるテンソルに数える (`separate_output_layer`。`ensure_weight_tying` があれば数えない)。
- **差の向き。** 重みを [入力, 出力] の形で持つ層 (GPT-2 の `Conv1D`) では、差は転置して足される。`adapter_config.json` の
  `fan_in_fan_out` はアダプタ全体で 1 つの値で、一部の層に合わないことがあるので、向きは形から決める。正方の重みは形では
  決まらないので、原盤の `model_type` が、層の重みの持ち方を Assay が知っている構造 (GPT-2 と、線形層だけのよくある構造。
  `auto_map` の無いもの) なら、それで決める。ほかの原盤では、末尾の名前が同じ層 (そのアダプタのテンソルの形か、原盤の
  バイアスの長さ) から決め、そういう層が無ければ、ほかの層と食い違わないときだけ `fan_in_fan_out` に従う。こうして決めた向きは
  違っていることがあるので、確かめていないと書く: `results.adapter_delta.direction_not_confirmed`、行の
  `adapter.direction_confirmed` (`false`)、画面、まとめ。差の大きさ・特異値・rank は向きによらないが、`q`・`lambda`・
  `proj_cos`・`action`・当てはめの残差・行のノルム・ベクトル (`assay lens` に渡すものも) は向きで変わる。そうした値の規則
  (`q_sign`、`lambda_range`、`proj_cos_abs_min`、`row_norm_change_max`、`abs_cos_min`) を書いた宣言の verdict は、よくても
  `not_judged`。手がかりどうしが食い違えば、そのテンソルは計算しない。向きが `fan_in_fan_out` と違った層は、
  `results.adapter_delta.fan_in_fan_out_not_followed` と画面に出す。
- 計算できないもの (DoRA、LoHa、LoKr、IA3、埋め込みや畳み込みの LoRA、`trainable_token_indices` で学習した埋め込みの行、向きの
  決まらない正方の重み、`rank_pattern`・`alpha_pattern` のキーで、正規表現のものや
  「.」を任意の 1 文字と読んだときだけ当たるもの、計算には大きすぎる値など) は、名前と理由を
  `results.adapter_delta.unsupported` に書く。行の status は `skipped_adapter_unsupported` で、ほかの解析していないテンソルと
  同じく、宣言があれば既定で fail になる。
- 原盤に相手の無いアダプタのテンソルは `results.adapter_delta.unmatched` に挙げる。加わるテンソル (`only_in_deriv`。
  `keyset.allow_added` で許せる) に数えるのは、新しい分類の層のような丸ごとの重みだけ。相手の無いアダプタの部品は、Assay が
  確かめられなかったものなので、モジュールかテンソルの名前で status `skipped_adapter_unsupported` の行にする。宣言があれば
  既定で fail になり、`allow_added` を書いても変わらない。`results.changed` にもその名前で入り、`in_base` が false、
  `dtype` と `shape` は null。
- **マージした重みは見ていない。** 保存するときの丸めと、アダプタに入っていない変更は分からない。そのため、その丸めを基準に
  する宣言の規則 (`floor_ratio_max`、`lowrank_floor_ratio_max`、`residual_spectral_ratio_max`) は照合せず、
  `rules_not_applicable` に挙げる。これらを書いた宣言の verdict は、よくても `not_judged`。ほかの規則はふつうに照合する。
  マージした版を使うなら、そのフォルダを調べること。
- **アダプタとマージしたフォルダで値が違うことがある。** アダプタから出すのは差そのもので、マージしたフォルダから出すのは、
  その差に、保存した dtype への全要素の丸めが乗ったもの。差が丸めに比べて小さいとき (BF16 や F16 で保存したマージ、
  ほとんど何も変えないアダプタ) は、丸めが小さい特異値をたくさん足すので、マージしたフォルダの `rank99` はアダプタの rank
  よりずっと大きく、`top1_energy` は小さくなり、変更のあるテンソルの数も増えることがある。`rank99_max` を書いた宣言が、
  アダプタでは pass、マージしたフォルダでは fail になりうる。これはマージしたファイルの性質で、アダプタに無い変更が
  あることを示すものではない。
- `--fit-components` が差の rank より大きいとき、アダプタでは、成分とベクトルは rank の数までしか出ない。マージした
  フォルダではそれより多く出ることがある (残りは、保存するときの丸めから出たもの)。
- 計算できるものも比べられるものも 1 つも無いとき、または原盤の側がアダプタのときは、重みを比べていないことを画面・レポート
  (`results.adapter_only`)・まとめに書く。派生がアダプタなら、その理由は `results.adapter_delta` でなく
  `results.adapter_not_computed.unsupported` に入る (LoRA でない PEFT の方式 (`peft_type`) も含む)。画面とまとめにも出す。
  アダプタを元のモデルにマージし、そのフォルダを渡す。
- 読むのはフォルダの直下のアダプタだけ。PEFT は 2 つ目以降のアダプタをその名前の下のフォルダに保存する。画面とまとめ、レポートの
  `adapters_in_subfolders` にその名前を出すので、調べるならそのフォルダを渡す。

**知らない dtype。** この版の知らない dtype のテンソルがあっても、`assay shape` と `assay quant static` は止まら
ない。バイトの sha256 を取って一致・変更に数え、値は読まず、そのことをレポートに書く (`inputs.base.unknown_dtype`・
`inputs.deriv.unknown_dtype` にテンソルの一覧と、「バイト範囲 = 要素数 × 要素の大きさ」の検査ができなかった旨)。
`F8_E8M0` (1 要素 1 バイト) は知っている dtype で、符号のまま扱い、値には直さない。

**メモリの見張り (既定)。** 変更のあるテンソルを読む前に、解析に要るメモリを要素数から見積もり、その時点で使える
メモリ (`MemAvailable` と cgroup の残りの小さい方) の 8 割と比べる。収まらないテンソルは読まない: status
`skipped_memory`、画面と `results.skipped_memory` に出る。見積もりは numpy の経路で、何もしていないプロセスからの
増分のピークを測り、約 2 割の余裕を足した値。

| 経路 | 1 要素あたりのバイト数 | 実測 |
|---|---|---|
| 2 次元の行列 (`matrix`) | 96 | 約 81 (BF16 と F32、1,600 万〜3,400 万要素) |
| エキスパートの束 (3 次元。エキスパート 1 枚ずつ解析する。`experts`) | 束全体に 16 + 1 枚に 96 | 束について約 13〜14 |
| 1 次元ほか (要素の統計だけ。`elementwise`) | 40 | 約 32 |
| マージしていない LoRA アダプタ (因子から計算する。`adapter_factors`) | 原盤のテンソルに 16 + 因子の 1 要素あたり 64 (因子の要素数は rank × (行 + 列)) | rank が小さければ約 5〜8。rank が大きいとき、因子について約 50〜60 (F32、400 万〜6,700 万要素) |

たとえば 1 億要素の 2 次元テンソルの見積もりは約 9.6 GB。`--no-memory-guard` で見張りを止める。
`--max-tensor-elements N` は、要素数が N を超える変更テンソルを全部飛ばし (status `skipped_too_large`、
`results.skipped_too_large`)、見張りの代わりに使われる。何も飛ばさなければ、見張りの無い実行と同じレポートになる。
飛ばしたときは、何を飛ばすかがそのときの空きメモリで決まる。使えるメモリを読めない環境 (実際上 Linux 以外) では
見張りは何もせず、そのことを画面と `<レポート名>.runinfo.json` に出す。見積もりは `--method numpy` のもので、
`--method torch` を GPU で使うときも、見張りが見るのは主記憶だけ。

**途中経過のファイルと、止められた実行。** `assay quant static` (下の「途中経過のファイルと、止められた実行」) と
同じく、`assay shape` は実行中に `-o` の経路 + `.partial.jsonl` へ書き足す。**数え上げを先に書く**: sha256 の段が
終わるとすぐ、解析の前に、`diff.counts` と変更のあるテンソルの名前を 1 行に書く。あとでプロセスがいきなり止め
られても (たとえばメモリ不足で OS に止められたとき。終了コード 137) 残る。その後は、解析した行ごとに 1 行を足す。
SIGTERM や Ctrl-C で止められたとき、または解析の途中で失敗したときは、`-o` の経路 + `.partial.json`
(`"status": "incomplete"`、`"verdict": null`、数え上げ、済んだ行) を書いて終了コード 4 で終える。部分レポートは
結果ではなく、`assay report` は受け付けない (終了コード 2)。数え上げより前の失敗 (読めない入力など) では、部分
レポートを残さない。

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
- 確かめた範囲の公開されている正規の safetensors (報じられたものを含まない) では、末尾の余り・すき間・重なり・はみ出し・大きさの
  不一致は出なかった。正規の配布物で出ることがある構造の所見は、ヘッダの長さが読めないファイルの
  warning `safetensors_structure_undetermined` と、データ領域の先頭を 64KiB などの境界に置くための長い空白の詰め物の
  notice `safetensors_header_alignment_padding`。
- 確かめた範囲の公開されている正規の GGUF (報じられたものを含まない) では、構造を判定できたものに末尾の余りとすき間の 0 以外の
  バイトは出なかった。正規の配布物で出ることがある構造の所見は、独自の量子化形式でテンソルの型が
  分からないときの warning `gguf_structure_undetermined`。
- 分割 GGUF の 2 つ目以降を単独で渡すと、メタデータは最初の分割で比べる旨の notice `gguf_split_continuation` と
  構造の所見だけを出す (メタデータを比べていないので、ほかに所見が無くても終了コードは 3)。
- tokenizer を持たない GGUF (`general.type` が mmproj / adapter / imatrix のもの、`tokenizer.ggml.tokens` が無いもの) は、
  原盤の tokenizer・テンプレートと比べず notice `gguf_no_tokenizer_not_compared` を出す。画像の投影器 (clip) など、原盤の
  言語モデルの config と対応しないものは設定値も比べない。原盤と何も比べなかったときは、ほかに所見が無くても終了
  コードは 3。構造の検査とテンプレートの全文の目印は行う。
- MTP (次トークン予測の追加層) を含めて書き出した GGUF (qwen35・qwen35moe・qwen4exp・glm5-next) は、block_count を
  原盤の層数 + `{arch}.nextn_predict_layers` と比べる (原盤の config の MTP の層数以下のときだけ。notice
  `gguf_block_count_includes_mtp` に記録)。下書き用のモデル (dflash・gemma4-assistant) を本体の原盤と比べるときは、
  設定値を比べない (notice `gguf_draft_model_config_not_compared`。tokenizer・テンプレートは比べる)。対応づけを
  確かめたのは llama.cpp の変換の書き出しと、公開されている実物の GGUF の値で、ほかのアーキテクチャの層数などの違いは
  `gguf_config_differs_from_hf` (warning) で出る。申告と合っているかは人が確かめる。
- GGUF だけの配布 (GGUF があり、safetensors・pickle 系の重みが無い) を Hugging Face 形式の原盤フォルダと比べ、少なくとも
  1 つの GGUF で原盤とメタデータ (語彙・テンプレート・設定値) を比べたときは、原盤にだけある補助ファイル・重み
  (`file_only_in_base`) と、派生にだけある GGUF (`file_only_in_deriv`) を notice にする (detail に
  `reason: "gguf_distribution"`)。GGUF は設定・語彙・テンプレートをファイルの中に持ち、それは GGUF のメタデータとして
  比べているため。派生にだけある GGUF を下げるのは、構造の検査が済み (構造の warning / danger・
  `gguf_structure_undetermined` が無い)、メタデータを比べたか、比べない正当な種類 (分割の 2 つ目以降・tokenizer を
  持たない GGUF) のものだけ。構造を判定できなかった GGUF は warning のままで、detail に
  `reason: "gguf_structure_undetermined"` が付く。**語彙を原盤と比べられなかったときは、どちらも下げない。** ほかの派生にだけあるファイル (コード・実行ファイル・アーカイブ・pickle・未知の形式・
  `.gitattributes` など) と、テンプレート・語彙・設定の実際の違いは通常どおり出る。**重みの中身 (量子化した値と原盤の整合)
  はこの検査では比べていない** (notice `gguf_weights_not_compared_to_base`。ほかに所見が無ければ終了コードは 0 で、
  まとめの理由の文に「重みの中身は未比較」と出る)。原盤の tokenizer_config.json などにあるチャットテンプレートが
  派生のフォルダに無いこと (`chat_template_changed`) は、そのテンプレートを派生の GGUF のテンプレートと実際に比べた場合
  だけ notice にする (違いがあれば `gguf_chat_template_differs_from_hf` が warning で出る)。派生のフォルダにテンプレートが
  あって違う場合、GGUF がテンプレートを持たない場合、比べていない場合は warning のまま。原盤にテンプレートが 2 か所
  (`chat_template.jinja` / `chat_template.json` と tokenizer_config.json) あるときの、優先順で使われない方は、使われる方を
  GGUF と比べていて、原盤の中で使われる方と正規化後の中身が同じ場合に限り notice (`same_as_effective_base_template: true`)。
  原盤の中で 2 か所が違えば warning のまま。
- GGUF の語彙は原盤のフォルダの直下の `tokenizer.json` と、テンプレートは直下のテンプレートと比べる。直下に無く、
  サブフォルダにただ 1 つだけあるとき (テンプレートは、語彙の相手にした `tokenizer.json` と同じフォルダのものを先に選ぶ) は
  それと比べ、使ったパスを notice `gguf_base_tokenizer_in_subfolder` に書く。`tokenizer.json` が無い・2 つ以上あって
  決められない・読めないときは語彙を比べず、warning `gguf_tokens_not_compared_to_base` と「読まなかった・読み切れなかった
  もの」の行を出し、その GGUF の `metadata_compared` を false にする。原盤のテンプレートが 2 つ以上のサブフォルダにあって
  決められないときはテンプレートを比べず、warning `gguf_chat_template_not_compared_to_base` を出す。比べなかったものは
  `comparison.not_compared` に並ぶ。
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
  違いは `tokenizer_changed` で出る。前処理の設定 (`preprocessor_config.json` など) が無いこと、派生にだけ
  あるファイルは通常どおり出る。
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
  `pickle_extension_other_format`、特定できなければ warning `pickle_extension_unknown_format`。中身が safetensors /
  GGUF ならその構造の検査も行う。ONNX のグラフや Keras の中身の検査は行わない (特定と明示まで)。
- OpenVINO IR (同名の `.xml` の先頭が IR のもの) と CoreML (`.mlmodelc/`・`.mlpackage/` の下) の `.bin` は notice
  `known_nonpickle_weight_format`。先頭が pickle・zip・実行ファイル・アーカイブなら通常の検査に回す。中身は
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
  途中で読めなくなっても、そこまでの分で判定する)。当たらなければ warning `pickle_extension_unknown_format`。
  7z・rar・tar・gzip など zip 以外のアーカイブは開かず、「読まなかった」の一覧 (`format_not_inspected`) に載る。
- テンプレートを描画しないので、描画して初めて分かる振る舞いは確かめていない。

**gguf-radar との違い**: Malspark の報告者が公開した gguf-radar (MIT、https://github.com/Root0ne/gguf-radar ) は、
1 つのファイルを単独で走査して危険なテンプレートや末尾のバイトを見つけ、重みを変えずに無害化した GGUF を作り直す
こともできる道具。Assay は原盤と突き合わせて、テンプレートやメタデータの差分と (safetensors では) 重みの差分まで
見る受入検査の道具。目的が違うので、併用を勧める。

## `assay quant static`

`assay quant static FULL QUANT -o r.json [--decl decl.json]` は、量子化版 (QUANT) を、その元になったフル精度版 (FULL)
とテンソルごとに比べる。**モデルは実行しない。** テンソルを 1 本ずつ読み、CPU の numpy で計算する (torch を使うのは
`--spectral-device` のときだけ)。FULL と QUANT は safetensors のフォルダか `.gguf` のファイル (`.gguf` を読むには
extras の `gguf` が要る)。テンソルは名前で対応づける。safetensors のフォルダと GGUF の間は gguf-py のテンソル名の
対応表で名前を引く。attn_q / attn_k は、llama.cpp が変換のときに行う回転の組の並べ替えの有無を、量子化された
テンソル・F16 の格子で比べるテンソル・量子化されていないテンソルのどれでも同じ規則でデータから選ぶ: 格納された値に
近い (二乗誤差の小さい) 側を採る (候補は行の `transform`、選んだ結果は `transform_choice`)。どちらの側でも説明でき
ない重みは、説明できない要素がそのまま残る (`transform_choice` の欄は `op`・`candidates`・`chosen`・`expected`・
`sq_error`)。構造がどちらの並びを求めるかは確かめない。選ぶのはテンソルごとで、`transform_choice.expected` は構造の
名前から決まる変換の既定を記録するだけ。選んだ結果はレポートの `summary.transform_choice` に数える
(`n_permuted`・`n_not_permuted`・`n_differs_from_expected` と先頭 50 本の名前の `differs_from_expected`、同じファイルの
中でテンソルによって割れていれば `mixed`)。数えるのは選んだ結果を記録した行だけ (`n_tensors`) で、比べなかった
テンソル (形が合わない、フル精度側に有限でない値がある) は数えない。どちらかの並びの二乗誤差が有限でない行は
データから選べなかった: その行の `transform_choice` に欄 `undetermined` があり、`chosen` は比べるのに使った並びに
すぎない。この行は `n_undetermined` にだけ数える。詳しくは `rule`。選んだ結果が `expected` と違うか割れているときは、`verdict_notes` と画面に
1 行出す。verdict と終了コードは変わらない。attn_q / attn_k が逆の並びで書かれたファイルは、ここではフル精度の重みと一致と
出るが、計算結果は変わりうる。それはこの検査ではなく `assay quant cross` で見る。量子化側が GGUF のファイルで、テンソルの格納された形が、フル精度側の形に長さ 1 の次元が余分にあるだけ (全テンソルを 4 次元で書くファイルがあり、`[4096, 4096]` の重みが `[1, 1, 4096, 4096]` で格納される) のときは、フル精度側の形として比べる: 長さ 1 の次元は要素の並びを変えず、GGUF のブロックもその並びに沿う。格納されていた形は行の `length1_dims_ignored.quant_shape` に残し、本数を `summary.length1_dims_ignored` に数え、`notes` に 1 行出す。それ以外の形の違いは、これまでどおり形の不一致 (`kind: "shape_mismatch"`。比べない): 逆にフル精度側に長さ 1 の次元が余分にあるもの、要素が同じで並びの違う (2, 3) と (3, 2)、ブロック量子化の型でいちばん内側の次元が違うもの。両側とも同じ余分な長さ 1 の次元を持つテンソルは、形が同じなのでこれまでどおり格納された形のまま比べる。そのときのスペクトル比は 1 行の行列で計算されるので、ずっと鈍い。フル精度側は普通の形のものを渡すこと。GGUF の IQ 系は下の「GGUF の IQ 系」の節に、EXL3 は「`assay quant static` での EXL3」の節に分けて書く。

**変換に独自の規則がある構造。** 構造によっては、llama.cpp の GGUF への変換が名前を付け替える以上のことをする。Assay はそれらの構造の規則を持つ (この版では `muse-glimmer` だけ) ので、入っている `gguf` パッケージがその構造の名前を知らなくても、safetensors のフォルダとその GGUF を比べられる。`muse-glimmer` (テキストのモデル) では: フル精度側の名前から、変換と同じく `language_model.` を取り除いてから引く。視覚の部分のテンソル (`model.vision_tower.`・`model.vision_adapter.`・`model.vision_projection.`) は変換が別の mmproj のファイルに書くので、対応づけず、対応しなかった名前にも数えず、比べない (`mapping.arch_rules.mmproj_excluded`)。attn_q / attn_k は並べ替えた並びを既定とし (`transform_choice.expected` が `permuted`)、head の数は GGUF のもので、`config.json` にあれば一致すること。変換は必ず並べ替えるので、上のほかの構造と違い、逆の並びで書かれたファイルは受け入れない: 行の `transform_choice` と `summary.transform_choice` に `against_rule` が付き、画面と `verdict_notes` にも出て、宣言があれば、どう宣言しても規則 `converter_row_order` で fail になる (この規則はそのときだけ一覧に出る)。名前が `layernorm.weight` で終わる層ごとの 4 本の norm は、変換と同じく 1.0 を足してから比べる (float32 で。F16 のテンソルは float16 で)。最後の norm には足さない。この足し算は規則として当てるもので、データから選ばないので、norm に足していないファイルは違うと出る。その行の `transform` は `op` が `norm_shift` で、`summary.norm_shift` に数える。変換はさらに層ごとに `attn_q_norm` (全要素が `config.json` の `qk_scale_factor`。`text_config` があればそこから) と `attn_k_norm` (全要素 1.0) を書く。これらにはフル精度側の対応するテンソルが無い。`synthesized:<GGUF の名前>` という名前でその値と比べ (値の出どころは行の `mapping`、本数は `summary.synthesized`)、違えばほかの量子化されていないテンソルの違いと同じに数え、ファイルに無ければ対応しなかったフル精度側の名前に数える。`config.json` から値を読めないときは、`attn_q_norm` の全要素が同じことだけを確かめ、その行は未対応 (合格ではない) にする: 既定の規則 `allow_unsupported = false` で fail になり、`allow_unsupported = true` でも被覆の外 (判定なし) のままで、`verdict_notes` に 1 行出す。どちらかのテンソルが、Assay が値を読めない型で格納されているときも同じ。どちらのテンソルも長さは `config.json` の `head_dim` で、それが読めないときは GGUF 自身の `<arch>.attention.key_length` から取る。そのとき `attn_k_norm` の長さはフル精度側と照合しておらず、値だけを確かめている。フル精度側を複数渡す (`--full-alt`) ときは、どの元にも `config.json` を付けること: 値を読めない元では `attn_q_norm` を比べないので、元どうしで比べられないテンソルになり、既定の規則 `allow_inconsistent_sources = false` で fail になる。規則に合わない名前 (head の数が `config.json` と違う、行の数が並べ替えに合わない、長さが GGUF と違う) は対応づけず、理由を `mapping.arch_rules.not_mapped` に書く。入っている `gguf` がその構造を知っているときは、そのテンソル名の対応表でも引き、両方の表が同じ名前を返したものだけを対応づける (`mapping.map_source`・`mapping.arch_rules.name_table_check`) ので、どちらでも結果は同じ。GGUF どうしの比較とほかの構造は変わらない。

### 測るもの

- **格納スケールの下でのステップ単位の偏差。** 要素ごとに |x − y| をそのブロックのステップで割った値 (x はフル精度の
  値、y は復元した値)。最近接の丸めなら半ステップ以内。比べ方は厳密 (`2*|x - y| > |step|`、許容幅なし)。半ステップを
  超える要素 (`n_over_half`) を、符号の範囲の端のもの (`n_over_half_at_range_limit`) と、格納スケールの丸めの誤差で
  説明できるものに分け、残りを**説明できない**もの (`n_over_half_unexplained`) として数える。格納された符号が最近接の
  符号と違うものも同じように数える (`n_code_mismatch`、`n_code_mismatch_unexplained`)。規則の文はレポートにある
  (`params.over_half_rule`、`params.beyond_scale_rounding`、`params.unexplained`)。
- **フル精度の値だけから決めた期待ステップ。** 格納スケールはファイルの側が決めるので、Assay はブロックごとに、
  フル精度の値だけから決まるステップ (`params.expected_step`) も計算し、格納ステップとの比 (`step_ratio`)、切り詰めた
  要素の数、ブロックごととテンソルごとの相対誤差 (`block_rel_error`、`tensor_rel_error`) を出す。スケールを大きくして
  1 ステップの中に隠せるものを、これらで抑える。
- **再量子化。** できる型では、フル精度のテンソルを参照の規則で量子化し直してバイトを照合する (各行の `requant`、
  `summary.requant`)。`--no-requant` で止める。その形式の候補の規則のどれか 1 つでテンソルの全バイトを再現すれば、
  「再現した」と数える。FP8 と NVFP4 では、どの規則かは `requant.reproduced_by` に残る (GGUF は参照の量子化器が 1 つで、
  `requant.quantizer` に残る)。NVFP4 の候補には `stored_global` があり、格納された大域スケールをそのまま使い
  (最大値を覆い、ブロックスケールを潰さない範囲にあることだけを確かめる)、ブロックスケールと符号を作り直す。これで
  再現しても、大域スケールの決め方は確かめていない。画面の再量子化の行も、この意味で数える。
- **スペクトル比。** σ1(y − x) / σ1(N)。N は x を期待ステップで量子化したときの誤差。ふつうの丸めの誤差なら約 1 で、
  最大の特異値がその雑音の水準を超える低ランクの変更があると大きくなる。`--no-spectral` で止める。4 億要素までの
  2 次元のテンソルは行列全体で、3 次元以上か、それより要素が多いテンソルは部分ごとに計算する。
- 量子化されていないテンソルは値どうしで比べる (既定では一致が必要)。

### 判定の仕方

- `quantstatic` の節を持つ宣言が無ければ、verdict は `not_judged`。
- **fail 側の既定** (節があるとき、書かなかった項目に使う。`params.declaration_defaults` に記録する):
  `max_n_over_half_unexplained` = 0、`max_n_code_mismatch_unexplained` = 0、量子化されていないテンソルは一致、
  対応しないテンソルと持ち主の無いスケールのテンソルは無し、未対応の型は無し、活性化のスケールのテンソルは無し、
  Assay が量子化し直したところでは再現すること (`require_requant_reproduced`)。
- `pass` には、空疎でない中身の規則が 1 つ以上あり、すべての量子化の型が被覆され、fail の規則が無いことが要る。
  Assay が量子化し直さなかったテンソルのある型 (量子化し直せない型、または `--no-requant` のときはどの型も) には
  再量子化の保証が無く、その型について `step_ratio_range` と `max_block_rel_error` か `max_tensor_rel_error` を宣言
  したときだけ被覆される。そうでなければ verdict は `not_judged`。
- `--names` では、対応したテンソルの一部だけを選んだとき、verdict はよくて `partial`。名前はフル精度側の名前で書く。
  束ねたテンソル (エキスパートを 1 つのテンソルにまとめたもの) は 1 つずつ切り出した単位として対応し、名前は
  `<名前>[13, 0:512]` の形になるので、束ねたテンソルの名前そのものでは何も選ばれない。どの名前も 1 本も選ばなかった
  ときは、何も測らず、レポートを書かず、近い名前の候補 (切り出した単位、量子化側の名前に対応するフル精度側の名前、
  似た名前) を出して終了コード 2 で終える。一部の名前だけが当たらなかったときは、画面に候補とともに出し、
  `results.mapping.selected_but_not_matched` (候補は `selected_but_not_matched_suggestions`) に記録する。
- **量子化の後でだけ振る舞いが変わるように作ったフル精度の重みは、仕組みの上でこの検査を通る**: 量子化版はその重みの
  忠実な丸めだからである。振る舞いを比べるには `assay quant cross` が要る。

### GGUF

- 比べる型: Q8_0、Q4_0、Q5_0、Q4_1、Q5_1 (32 要素のブロック) と、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K (小ブロックを持つ
  256 要素の超ブロック)。F32、BF16、F16、F64 のテンソルは量子化されていないものとして比べる。ただし、フル精度側が
  F16 でない F16 のテンソルは F16 の格子で比べる。IQ 系は復元値だけから数値として比べる (下の「GGUF の IQ 系」)。
  ほかの GGUF の型 (TQ1_0、TQ2_0、MXFP4 など) は `unsupported` (比べない)。
- 期待ステップは llama.cpp の参照の量子化器にならって決める (K 系では単純な範囲の式で、参照の量子化器はスケールを
  探索するので step 比はちょうど 1 にはならない): amax / n を Q8_0 (127)、Q4_0 (8)、Q5_0 (16)、Q6_K (32)、
  Q3_K (4) に、(最大 − 最小) / 段数を Q4_1 (15) と Q5_1 (31) に、最小を 0 以下に切った同じ式を Q2_K (3)、Q4_K (15)、
  Q5_K (31) に使う。
- **スケールの丸めの幅。** Q8_0、Q4_0、Q5_0、Q4_1、Q5_1 では、参照の量子化器はスケールを F16 に丸める前に符号を
  決めるので、半ステップを超えた要素も |x − y| ≤ 0.5·|step| + u·(|理想の段|·|step| + |offset|) (u = 2^-11) の間は
  説明できるものに数える。K 系は u = 0。
- **スケールが非正規数のブロック。** Q8_0、Q4_0、Q5_0、Q4_1、Q5_1 で、格納された F16 のスケールが F16 の最小の正規数
  (2^-14) より小さいブロック (非正規数か 0) では、スケールの丸めの誤差は相対ではなく絶対 (最大 2^-25) になるので、
  そこでの幅には絶対の項を使う。1 要素あたりの広がりは Q8_0 で 3.8e-6 未満、Q5_1 で 1.0e-6、Q5_0 と Q4_1 で 5.0e-7、
  Q4_0 で 2.6e-7 で、そのようなスケールのブロックにだけ当たる。これらの型は既定で量子化し直してバイトを照合し、
  バイトが再現すれば、そのブロックもそれで厳密に確かめたことになる (`--no-requant` のときと、
  `require_requant_reproduced` = false で再現しないまま残したテンソルは除く)。数は各行の `stats.subnormal_scale` にある。
- **K 系の、格納ステップが 0 の小ブロック。** 参照の量子化器は、小ブロックのスケールを「超ブロックの最大のスケール
  ÷ SC」の単位で 0〜SC の符号に丸める (SC = Q2_K 15、Q3_K 32、Q4_K 63、Q5_K 63、Q6_K 128)。符号が 0 の小ブロックは
  オフセットだけを持つ。その要素は |x − y| ≤ w·U + m の間は説明できるものに数える。U = 256 要素の超ブロックの最大の
  格納 |step| ÷ SC、w = Q2_K 2、Q3_K 2.5、Q4_K 8、Q5_K 16、Q6_K 16.5 (最大のステップの 0.133、0.078、0.127、0.254、
  0.129 倍)、m = 超ブロックの最大の格納 |offset| の半分 ÷ SCMIN (SCMIN = Q2_K 15、Q4_K 63、Q5_K 63。Q3_K と Q6_K は
  m = 0)。超ブロックの最大の格納ステップが 0 のときは、上限は**絶対の幅** (n + 1)·SC·2^-25 + m (n は期待ステップの
  規則の n。Q2_K の約 1.79e-6 から Q6_K の約 1.26e-4 に m を足したもの)。超ブロックの格納 d か dmin が F16 の
  非正規数の範囲にあるときは絶対の項を足す (1 要素あたり最大で Q2_K 5.22e-7、Q3_K 7.46e-8、Q4_K 2.14e-6、Q5_K
  2.37e-6、Q6_K 4.92e-7)。全要素がこの上限の内にあり、期待ステップが 0 でない、ステップ 0 の小ブロックは、`step_ratio`
  と `block_rel_error` から外して `stats.blocks.n_zero_step_explained` に数える。数は各行の `stats.k_zero_step` と
  `summary.k_zero_step` に、規則は `params.k_zero_step` にある。そのような小ブロックで確かめるのは格納された
  オフセットからの距離だけで、スケールも相対誤差も確かめない。上限は参照の量子化器に合わせた値で、証明した限界では
  ない。
- **再量子化。** Q8_0、Q4_0、Q4_1、Q5_0、Q5_1 のテンソルは gguf-py (`gguf.quants.quantize`) で量子化し直してバイト
  ごとに照合する。その参照と違うやり方で量子化したテンソルは再現せず、`require_requant_reproduced` を false に
  しない限り fail になる。K 系は量子化し直さない (gguf-py に量子化器が無い。ファイルのメタデータに重要度行列の記録が
  あれば、行にそう書く) ので、K 系の型は `step_ratio_range` と相対誤差の上限を宣言したときだけ被覆され、バイトの
  照合はかからない。`require_requant_reproduced` = false のときは、量子化し直してバイトが再現しなかったテンソルの
  ある GGUF・FP8 の型も、その型に当たる中身の規則が 1 つあれば被覆される。そのときバイトの照合の裏づけは無い。
- **重要度行列 (imatrix)。** 上の幅は参照の量子化器に合わせたもの。重要度行列を使って量子化したファイルでは、少数の
  要素がその幅のわずかに外に出ることがある。K 系 (u = 0) では、それらは説明できないもの (と説明できない符号の
  不一致) に数え、既定の `max_n_over_half_unexplained` = 0 と `max_n_code_mismatch_unexplained` = 0 で fail になる。
  見込まれるときは両方を申告する (どちらも入力全体で 1 つの数。型ごとではない)。こうして緩めた既定は中身の規則には
  数えない。説明できない要素のあるテンソルは `summary.tensors_with_unexplained` に残る。

### GGUF の IQ 系

- 比べる型: IQ4_XS、IQ3_S、IQ4_NL、IQ3_XXS、IQ2_S、IQ2_XS、IQ2_XXS、IQ1_S、IQ1_M (種別 `codebook`。型は `quant_type`)。
  重みを 1・4・8 要素の組ごとに、等間隔でない固定の格子 (IQ4_NL と IQ4_XS は 16 値の表、ほかは符号ビットつきの
  4 要素か 8 要素の組の格子) の番号として持ち、ブロックの尺度を掛けて戻す。要素ごとの等間隔のステップが無いので、
  EXL3 と同じく復元値だけから比べる。
- **復元** は入っている `gguf` パッケージのもの。開発のときに、9 つの型すべてで llama.cpp (ggml) の C の復元と、
  ggml の量子化器で作ったブロック・乱数のバイト・配布されているファイルのブロックで、ビット単位で一致することを
  確かめた (`gguf` 0.19.0)。テストは ggml の量子化器で作った小さなブロックと乱数のバイトのブロックを、C の復元値と
  一緒に持つ。入っている `gguf` がある型を復元できないときは、その型のテンソルはこれまでどおり `unsupported`。
- **測るもの。** `stats.tensor_rel_error` (‖y − x‖ / ‖x‖。ほかの型と同じ)、`rms_error`、`max_abs_error`、格納の
  ブロックごとの相対誤差 (`stats.storage_block_rel_error`。連続する 256 要素、IQ4_NL は 32。記録だけ)。スペクトル比は
  σ1(y − x) を、同じ誤差の要素の符号を擬似乱数で入れ替えた行列の σ1 で割ったもの (`params.codebook.spectral`)。符号の
  入れ替えは誤差の要素ひとつひとつの大きさを保ち、低ランクの構造を消すので、比は独立な雑音のような誤差では
  (行・列・ブロックで大きさが違っても) 約 1 で、低ランクの成分が目立つと大きくなる。
- **改変の無いテンソルでも、比は 1 とは限らない。** 重みに強い低ランクの成分があると、量子化の誤差そのものにも
  低ランクの成分が出る。ビット数の少ない型ほど強い。改変の無いもので測った値: 配布されているファイルの、型ごとに数本のテンソルで IQ4_XS
  1.00〜1.13、IQ3_S 1.18〜1.87 (最大は注意機構のゲートの射影。ほかの層ではもっと高いことがある)。σ1 が残りの σ1 の 30 倍のランク 1 の成分を持つ
  1024 × 2048 の合成の重みを ggml の量子化器で量子化したもの (乱数の種 2 通り) で、IQ4_XS 1.01〜1.02、IQ4_NL
  1.00〜1.03、IQ3_S 1.30〜1.59、IQ3_XXS 1.31〜1.55、IQ2_S 1.23〜1.54、IQ2_XS 1.73〜2.02、IQ2_XXS 2.07〜2.48、IQ1_M
  2.35〜2.96、IQ1_S 2.64〜3.17 (その成分が無ければどの型も 0.99〜1.01)。比は同じ型・同じ種類の層どうしで比べる
  (`params.codebook.spectral.baseline`)。
- **比の限界。** 1 行か 1 列だけの変化では比はほとんど動かない (符号を入れ替えても行と列のノルムは変わらない)。それは
  `stats.storage_block_rel_error` に出る。変化が量子化の誤差よりずっと大きいとき、比は m × n の行列で多くても
  およそ √(mn) / (√m + √n) (4096 × 6656 の行列で約 36) で、変化の要素の大きさがばらつくともっと低い。
  `spectral.ratio_noise_bound` (EXL3 で使う定義。記録だけ) は、誤差の大きさがばらつくので、この型では良性のファイル
  でも 1 を大きく超えることがある (測ったテンソルでは 1.0〜9.4)。
- **測らないもの。** ステップ単位の偏差・step 比・切り詰め (等間隔のステップが無い)、再量子化とのバイトの照合
  (`gguf` にこの型の量子化器が無く、ふつうはファイルに無い重要度の行列で量子化される)。`stats.not_applicable` と
  `requant.reason` にそう書く。
- **数値から言えること・言えないこと。** この型はふつう重要度の行列 (imatrix) をつけて量子化され、誤差の大きさは主に
  1 要素あたりのビット数で決まる (`scheme.bits_per_weight`: IQ4_XS 4.25、IQ3_S 3.44)。テンソルの数値は、同じ型で
  同じ種類の層のほかのテンソルの数値と比べる。この版はこれに独自のしきい値を持たない。量子化の誤差より小さい変化や、
  多くの方向に散った変化は見えない。
- **合格の基準は無い。** 宣言があっても、IQ のテンソルを含む入力の verdict は `not_judged` まで。宣言した
  `max_tensor_rel_error` (1 つの数か、`{"IQ4_XS": 0.12}` のような型ごとのオブジェクト) と `spectral_ratio_max` は IQ の
  行にも当て、超えれば fail にするが、IQ の型は被覆の外のまま (`declaration_check.coverage`)。型ごとのオブジェクトで
  書くと、入力にあってオブジェクトに書いていない量子化の型 (K 系も含む) は、ほかの形式と同じくその規則で fail に
  なる。`spectral_ratio_max` は 1 つの数で、ほかの型の比と上の IQ の比の両方に当たる。IQ の比は改変が無くても 1 を
  超えることがあるので、一方に合わせた上限が他方に合うとは限らない。ステップとブロックの規則
  (`max_n_over_half`、`step_ratio_range`、`max_block_rel_error` など) は当たらない。入力のほかのテンソルにステップを
  持つものが無ければ、それらの規則は何も確かめず、「評価できない」の fail になり、規則に理由を書く。
- **比べなかったテンソル。** 量子化側の IQ のテンソルで、`unsupported` (入っている `gguf` がその型を復元できない場合を
  含む)、形の不一致、フル精度のテンソルと対応しなかったものは、`results.codebook.compared` に数える。
  `allow_unsupported` / `allow_unmatched` を true にすると fail にはならないが、その型は被覆の外のままで、verdict は
  `not_judged` まで (理由を `not_judged_reason` の先頭に置き、`verdict_notes` にも 1 行出す)。フル精度側で対応しな
  かったテンソルは、量子化側の型が分からないのでここには数えない。大きさやメモリで飛ばしたテンソルは、ほかの型と
  同じ扱い。
- **レポート。** 種別 `codebook` の行、`results.codebook` (型ごとの本数、ビット数、相対誤差・ブロックの誤差の最大・2 つの
  スペクトル比の範囲。比べなかった IQ のテンソルがあれば `compared`)、`params.codebook`、`verdict_notes` の 1〜2 行と
  `notes` の 2 行。行は `summary.requant.no_guarantee` と `summary.spectral` にも数える。`summary.spectral` では
  `by_metric` と `top_ratio[].metric` で比の 2 つの定義を見分けられる (IQ の行に比があるときだけ出る)。
- **時間とメモリ。** 16 ハードウェアスレッドのデスクトップの CPU で、フル精度側に BF16 の GGUF を渡し、テンソルを 1 本
  ずつ測った: 6656 × 19968 の IQ4_XS のテンソル (1 億 3,300 万要素) はスペクトル比ありで 70 秒、なしで 54 秒、2 つの
  ファイルを開く分を除いて 1 要素あたり約 16 バイト。202048 × 6656 の埋め込みの表 (13 億 4,000 万要素。部分ごとに計算)
  は 277 秒、1 要素あたり約 12 バイト。行列全体の経路の上限をわずかに超える 2 次元の合成の IQ4_XS のテンソル (4 億
  100 万要素、フル精度側は F32、部分ごとに計算) は 87 秒、1 要素あたり約 16 バイト (割り当てたファイルのページを
  含めると約 20) で、メモリの見張りがその経路に使う見積もり 22 に近い。メモリの見張りはほかの GGUF の型と同じ見積もり
  (1 要素あたり約 110 か 22 バイト) を使う。

### FP8

- dtype が F8_E4M3 か F8_E5M2 の safetensors のテンソル、または config.json の `quantization_config.quant_method`
  が `fp8` のときの U8 / I8 のテンソルで、スケールがテンソル・行・ブロックごとのもの (`<m>.weight_scale_inv` や
  `<m>.weight_scale` などのスケールのテンソル。配置は `results.fp8.scale_layout`)。形式 (E4M3 / E5M2) は dtype か
  config.json が述べるものを使う (両方が述べるときは一致が要る)。どちらも述べないか食い違うときは、両方で試して誤差の
  小さい方を採り、推定として記録する (`format_estimated`)。スケールのテンソルが無い重みは、フル精度側から推定したスケールを使う (`scale_estimated`)。
- **再量子化の規則。** スケールの規則 `amax_div_fmax` (scale = float32(amax) / float32(形式の最大値)) と
  `amax_mul_inv_fmax` (scale = float32(amax) · float32(1 / 形式の最大値)) と、符号の作り方 `div`
  (codes = round(float32(x / scale))) と `mul_recip` (codes = round(float32(x · float32(1 / scale)))) を、4 つの組で
  試す (最近接偶数の丸めと飽和)。そのあとに、BF16 の演算で作る規則を 1 つ試す: `amax_div_fmax_bf16:div_bf16`
  (scale = BF16(float32(amax) / 形式の最大値)、codes = BF16(float32(x / scale)) を形式に丸める)。**これを試すのは、
  フル精度側のテンソルが BF16 で、格納スケールが BF16 か F32 で、float32 のどの組も再現しなかったときだけ。**
  最後に、ここまでのどの規則でも再現しなかったテンソルで、スケールを 2 のべき乗にする規則を試す:
  `amax_div_fmax_pow2ceil` (scale = float32(amax) / float32(形式の最大値) 以上の最小の 2 のべき乗。商がちょうど
  2 のべき乗ならその値) を、`amax_div_fmax_pow2ceil:div`、`amax_div_fmax_pow2ceil:mul_recip` の順で。この規則は、
  ある公開の FP8 のファイルのバイトを再現したことから決めた候補で、量子化器のソースから取ったものではない。amax が
  0 のとき (スケール 0、符号 0) の扱いはこの道具の決めで、根拠は無い。2 のべき乗のスケールでは、1 / scale が有限
  なら x / scale と x · (1 / scale) は float32 で同じ値になるので、この規則で再現したテンソルはふつうどちらの符号の
  作り方にも合う。記録は `:div` で、`results.fp8.requant.reproduced_by_code_op` では `either` に数える
  (`code_op_mixed` には数えない)。下の幅は、この規則では変えない。
  1 つの規則でテンソルの全バイト (スケールと符号) を再現しなければならない。再現した規則は `requant.reproduced_by`
  に、規則ごとの数は `results.fp8.requant` に記録する (`code_op_mixed` は、入力の中で `div` と `mul_recip` が
  混ざったか)。`--no-requant` のとき、格納スケールが無いとき、2 次元でないテンソル、スケールが F64 のときは量子化
  し直さない (量子化し直すのはスケールが F32・BF16・F16 のとき。F64 のスケールは読んで測り、行に量子化し直さなかった
  理由を書き、その型は再量子化の保証の無い型としてだけ被覆される)。
- **幅。** スケールが F32 なら、スケールの丸めの幅の u は 2^-22。ほかの dtype のスケールはその dtype の単位丸め誤差
  (BF16 は 2^-8、F16 は 2^-11、F64 は 2^-53)。
  BF16 の規則が全バイトを再現した F32 のスケールの行に限り、u = 2^-8 (BF16 への丸めの相対の上限) にする。F32 の幅での
  数は `stats.bf16_rule_width` に残し、そのような行があれば画面に 1 行出す。幅を変えるのは再量子化が全バイトを
  再現した後だけで、再現の判定には使わない。`--no-requant` では幅は 2^-22 のままなので、同じ入力・同じ宣言でも数が
  変わり、verdict も変わりうる。
- **エキスパートの束 (規則 `expert_bundle`)。** エキスパートごとの線形層 `<p>.experts.<e>.gate_proj.weight` /
  `up_proj.weight` / `down_proj.weight` で同名のフル精度のテンソルが無いものを、フル精度側の束ねたテンソル
  `<p>.experts.gate_up_proj` [エキスパート, 2·I, hidden] (gate = 行の前半) と `<p>.experts.down_proj` のエキスパート
  e と比べる。対応づけるのは、0 から n − 1 のエキスパートがすべてあり、形から読み方が 1 通りに決まるときだけ。gate が
  先で半分ずつが交互でないことは前提で、ファイルには記録されていない。前提は `params.fp8.expert_bundle.assumption`
  に書く。根拠が足りなければ対応づけず、理由を `mapping.fp8.derived.not_derived` に書く。**この規則で対応づけた行には
  宣言の規則を当てる (外れれば fail) が、被覆には数えないので、そのような行のある入力は `pass` にならない。**

### NVFP4

- E2M1 の符号 (1 バイトに 2 つ) × 16 要素のブロックごとの E4M3 のスケール × テンソルに 1 つの F32 の大域スケール。
  保存の流儀は名前で見分ける 2 つ: modelopt (`<m>.weight`、`<m>.weight_scale`、`<m>.weight_scale_2`。復元は大域
  スケールを掛ける) と compressed-tensors (`<m>.weight_packed`、`<m>.weight_scale`、`<m>.weight_global_scale`。
  割る)。宣言で使う型の名前は `NVFP4`。
- 上と同じように E2M1 の格子で測る (u = 2^-22)。16 要素のブロックごとの step 比・切り詰め・相対誤差、`params.nvfp4`
  の規則による大域スケール・ブロックスケール・符号の再量子化 (大域スケールは、テンソルの最大値から、大域スケールを
  共有するテンソルの組の最大値から、または格納された値のまま)、スペクトル比。
- **データから判定しないもの。** 量子化を意識した学習、誤差を補う丸め、変換の折り込みで作った配布物は、形式は同じでも
  量子化前の重みの最近接の丸めではない。次がすべて成り立つテンソルは `method_assessment.judged = false` にする:
  再量子化が再現しない、スケールが x から決まらない (大域スケールがどの規則とも合わないか、ブロックスケールの 10% を
  超えるものが最良の規則でも合わない)、符号の 1% を超えるものが最良の規則とも格納スケールの下での最近接とも違う。
  そのテンソルは規則と集計から外し (`summary.not_judged` に数える)、その型は被覆されないので verdict は `pass` に
  ならない (所見 `quant_not_rounding_of_full`)。`rounding_of_full_weights` (true / false、または型ごと) は、
  この判定を宣言の申告で置き換える。`false` はその型のテンソルをすべての規則から外す: 何も照合せず、型は被覆されず、
  verdict は `not_judged` まで。`true` はデータからの判定を使わない: ほかと同じに規則を当て、`pass` になるかは宣言した
  規則と既定だけで決まる。`--no-requant` ではこの判定をしない (規則を当てる)。
- 読まないもの (理由つきで `unsupported` として残す): 圧縮されたブロックスケールやタイルに並べ替えたブロック
  スケール、要素が 2 つ以上の大域スケール。フル精度側が F8_E4M3 で、F32 の `<m>.weight_scale_inv` が 2 次元の
  ブロックスケール (辺は 2 以上の 2 のべき) のときは、BF16 に復元してから比べる。格子が粗すぎてフル精度の重みの
  代わりにならないものは比べない。それ以外の量子化済みのフル精度側は `unsupported` として残す。

### 複数のフル精度版 (`--full-alt PATH`)

量子化版がいくつかのフル精度版のどれから作られたか分からないときは、ほかの版を `--full-alt` で渡す (くり返し指定
できる)。各テンソルは 1 つの元だけと比べ、混ぜない。渡した順に試し、そのテンソルが再現した最初の元を採る
(`results.full_sources`)。どれか 1 つの元での再現を受け入れるので、規則 `allow_inconsistent_sources` (fail 側の既定は
false) で、どの 2 つの元も両者の丸めの範囲で一致することを求める (規則は `params.full_sources` にある)。

### メモリ、メモリの見張り、大きなテンソルを飛ばす (`--max-tensor-elements N`)

`assay quant static` はテンソルを 1 本ずつ読む (`--workers` ならワーカーごとに 1 本) ので、メモリはいちばん大きい
テンソル (たいていは埋め込みと出力層) で決まる。EXL3 のテンソルには、下の EXL3 の節の「時間とメモリ」の値を、GGUF の IQ 系には上の「GGUF の IQ 系」の節の値を使う。
ほかの形式では、経路ごとに GGUF の Q8_0 のテンソルを 1 本ずつ測った。スペクトル比を行列全体で計算する経路
(4 億要素までの 2 次元) の 1,680 万要素の 2 次元のテンソルは 1 要素あたり約 110 バイト、部分ごとに計算する経路
(3 次元以上か、それより要素が多い 2 次元) の 2 億 6,800 万要素の 3 次元のテンソルは約 22 バイトだった (入力の
読み込みに要る分は別)。これはその 2 本で測った目安で、決まった値ではない。作業に使うメモリの一部はテンソルの大きさに
よらないので、1 要素あたりのバイト数は小さいテンソルほど大きく、大きいテンソルほど小さくなる。

**メモリの見張り (既定)。** `--max-tensor-elements` を付けないとき、Assay はテンソルを読む前に、要るメモリを要素数から
見積もり (行列全体の経路は 1 要素あたり約 110 バイト、部分ごとの経路とスペクトル比を計算しないときは 22、EXL3 は 16。
`--full-alt` のときはフル精度の元 1 つあたり 1 要素 16 バイト以上)、使えるメモリ (システムの `MemAvailable`
と、処理の cgroup にメモリの上限があればその残り) の 8 割と比べる。収まらないテンソルは
読まずに飛ばす。メモリが尽きて OS に処理ごと止められる (そのときは何も残らない) 代わりに、そのテンソルを「比べて
いない」と記録して先へ進む。`--workers` が 2 以上のときも、この枠をワーカーの数で割らない。全ワーカーで 1 つの枠を
分け合う。測っているテンソルは自分の見積もりを予約し、測っているテンソルと並べて収まらないテンソルは、それらが
終わるのを待つ (来た順。小さいテンソルに追い越され続けて大きいテンソルが入れない、ということは起きない)。飛ばすのは、
ほかに何も測っていない状態で使えるメモリを読み直しても収まらないテンソルだけなので、何を飛ばすかはワーカーの数に
よらない。大きいテンソルを測っているあいだは、同時に測る本数が減る。見積もりは目安で、収まったはずのテンソルを飛ばすことも、メモリ不足の停止を防ぎきれない
こともある。何も飛ばさなかった実行のレポートは、見張りの無い実行と同じ。`--no-memory-guard` で止める。見張りは
Linux の示す使えるメモリを読む。読めない環境 (実質 Linux 以外) では見張りは働かず、画面と `<レポート名>.runinfo.json`
(`memory_guard_not_applied`) にそう出す。レポートの本体は変わらない。

**`--max-tensor-elements N`** は、要素数 (フル精度側の形の積) が N を超えるテンソルを読まずに飛ばす。これを付けると、
メモリの見張りの代わりにこの明示の上限を使う。

**飛ばしたテンソルは、どちらの飛ばし方でも何も確かめていない。** 未対応に数えるので、`allow_unsupported` を既定の
false のままにした宣言では verdict が `fail`、宣言が無ければいつもどおり `not_judged`、`allow_unsupported = true`
でも飛ばしたテンソルは被覆の外で verdict はよくて `not_judged` (`--names` と併せれば `partial`) になり、テンソルを
飛ばした実行は `pass` にならない。
飛ばした本数・要素数・名前は画面と verdict の注記に出し、`results.skipped_memory` (テンソルごとの見積もりと枠。規則は
`params.memory_guard`) か `results.skipped_too_large` (上限は `params.max_tensor_elements`) に記録する。飛ばした
テンソルを確かめるには、空きメモリの多い機械で、またはほかの重い処理を止めて流し直す (ワーカーを減らしても
変わらない。飛ばしたテンソルは 1 本だけでも収まらなかった)。上限を
自分で決めるときは、この実行に使えるメモリを、上の値のうち当てはまる経路の 1 要素あたりのバイト数 (EXL3 の
テンソルは EXL3 の値、ほかの形式は約 110 か約 22) で割り、余裕を残す。使えるメモリが数 GB しかないときは特に多めに
残す (目安として、1 要素あたり約 110 バイトなら、1 億要素の 2 次元のテンソルで約 11 GB)。

### 途中経過のファイルと、止められた実行

`assay quant static` と `assay quant cross` (下も参照) は、大きなモデルでは何時間もかかる。実行の間、測り終えた
テンソル (quant static) かプロンプト (quant cross) ごとに 1 行を、`-o` のパスに `.partial.jsonl` を足したファイル
(`-o r.json` なら `r.json.partial.jsonl`) に書き足す。1 行目は `"status": "in_progress"`。書くたびに flush するので、
処理がいきなり止められても (メモリが尽きて OS に止められる場合など。これは捕まえられない)、それまでの行は残る。

SIGTERM か Ctrl-C で止められたとき、または検査が途中で失敗したときは、レポートの代わりに `-o` のパスに
`.partial.json` を足したファイル (`r.json.partial.json`) を書く: `"status": "incomplete"`、`"verdict": null`、止まり方 (`stopped_by`)、終えた数と予定の数 (`n_done`、
`n_total`)、終えた分の行 (quant cross は、終えたプロンプトだけの集計 `summary_of_rows_done` も)。画面に未完である
ことを出し、終了コード 4 で終える (`--workers` が 2 以上なら、測っている途中のテンソルを待たない)。**部分レポートは
結果ではない**: どの規則も当てておらず、載っていないものは確かめていない。レポートの形式ではないので、`assay report`
は受け付けない (終了コード 2)。`-o` のパスに前の実行のファイルが残っていれば、それが今回の結果ではないことを画面に
出す。完走すると 2 つのファイルは消える (同じ名前の前の実行の部分レポートも、新しい実行を始めたときに消す)。完走の
レポートを書いている間に届いたシグナルは、レポートの書き出しと後始末が終わるまで保留する。ほかの終わり方 (ssh の
接続が切れたときの SIGHUP や SIGKILL など) では部分レポートは書かれないが、途中経過のファイルは残る。長い検査は
`nohup`・`tmux`・`screen` の下で流す。

### 大きなモデル・新しいモデルでの注意

- **入っている gguf パッケージが構造を知らない。** safetensors と GGUF の間の名前は、入っている gguf パッケージの
  テンソル名の表で引く。そのパッケージより新しい構造では 1 本も対応せず、何も比べずに終わる (画面に「対応 0 件」と
  その理由が出る。verdict は `not_judged`)。モデルの変換に使った llama.cpp の gguf-py を同じ環境に入れる (その版の
  llama.cpp を取得して `pip install ./llama.cpp/gguf-py` など)。版の番号は公開されたパッケージと同じことが多いので、使った
  パッケージが公開されたものでないときは、レポートの版の後ろにその旨とファイルの sha256 を足す (`results.mapping.map_source`)。
- **safetensors と GGUF の間でほとんど対応しない。** 新しい構造の一部では、変換器が名前の表に無い形で名前や形を
  付け替えるので、合った gguf-py でも少ししか対応しない。そのときは GGUF どうしで比べる: フル精度の safetensors を
  量子化せずに GGUF にし (llama.cpp の `convert_hf_to_gguf.py` に `--outtype bf16` か `f32`)、それを FULL に渡すと、
  名前が 1 対 1 で対応する。できれば量子化版と同じ版の変換器を使う: 違う版で変換した量子化していないテンソルは
  わずかに違うことがあり、その違いはそのまま報告される。
- **分割 GGUF** (`…-00001-of-00003.gguf`): 渡したファイルだけを読み、ほかのファイルにあるテンソルは比べない (GGUF
  どうしの経路では `results.mapping.unmatched_full` に出る)。画面にも 1 行出る。同じ FULL でファイルごとに実行するか、
  先にファイルをまとめる (llama.cpp の `llama-gguf-split --merge`)。
- **ほかの重い処理と同時に流す。** メモリ・ディスクの読み出し・CPU を取り合うので、ほかの大きな処理の横では何倍も
  遅くなることがあり、テンソルごとにそのときの空きを見るメモリの見張りは多く飛ばす。大きなモデルはできれば単独で流す。

### 比べない量子化の形式

この節に無い形式の量子化版を渡しても、量子化された重みは比べない。宣言の `allow_unsupported` や `allow_unmatched` で
明示的に許さない限り、verdict は `pass` にならない。どう出るかは、テンソルの名前と形による。

- **MXFP4 (compressed-tensors の safetensors)。** 重みが `<m>.weight_packed` の名前で入っていて、フル精度側と対応しない。
  重みは「対応しなかったテンソル」に、`<m>.weight_scale` は所見 `orphan_scale_tensor` (どの重みも使わないスケール) に
  出る。画面とまとめには、`config.json` の書く形式の名前とともに、未対応の形式で比べていないことが出る。
  `weight_packed` を使うほかの形式 (NVFP4 を除く) も同じ。
- **EETQ。** 重みが I8 で、同じ名前 `<m>.weight` に入っている。Assay は I8 の復元の仕方を知らないので `unsupported` に
  なる。EETQ は行と列を入れ替えて格納するので、正方でない重みは、その前に形の不一致 (`shape_mismatch`) として出る。
  どちらも比べておらず、`counts.unsupported` に数える。`<m>.weight_scales` は対応しなかったテンソルに入る。

### 宣言 (`quantstatic`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for a Q8_0 version",
 "provenance": "independent",
 "provenance_source": "https://example.com/model-card",
 "quantstatic": {"spectral_ratio_max": 1.5, "max_tensor_rel_error": 0.05}
}
```

- 中身の規則: `max_n_over_half`、`max_frac_over_half`、`max_n_over_one`、`max_n_over_half_unexplained`、
  `max_n_code_mismatch`、`max_n_code_mismatch_unexplained`、`spectral_ratio_max`、`step_ratio_range` (`[下限, 上限]`
  か型ごと)、`max_clipped_per_block`、`max_block_rel_error` と `max_tensor_rel_error` (1 つの数か型ごと)。
- 構造の規則と切り替え: `unquantized_identical`、`allow_unmatched`、`allow_unsupported`、`allow_activation_scales`、
  `require_requant_reproduced`、`allow_inconsistent_sources`、`rounding_of_full_weights`。
- 型ごとのオブジェクトには、レポートの型の名前 (`summary.by_quant_dtype`。例 `Q8_0`、`F8_E4M3`、`NVFP4`) を使う。
  何も制約しない値は空疎な規則として数える: 0.25〜4 より広い `step_ratio_range`、1 以上の相対誤差の上限、4 を超える
  `spectral_ratio_max`、0.5 以上の `max_frac_over_half`、ブロックの要素数以上の `max_clipped_per_block`、比べた要素の半分以上の
  件数。
- 型ごとのオブジェクトで書くと、書いていない型のテンソルはその規則で fail になる (レポートの理由は「no limit declared
  for this quantization type」)。`summary.by_quant_dtype` の型をすべて書く: K 量子化の混合 (Q4_K_M など) の GGUF は、
  ほかの型 (例 `Q5_0`、`Q6_K`、`Q8_0`) のテンソルも持ちうる。
- 量子化したテンソルの無いファイル (例 BF16 のモデルの BF16 や F32 の GGUF) では、中身の規則に照合するものが無い。
  値を書いて宣言した中身の規則は、評価できない規則として fail になる (「not evaluable: nothing was checked」)。
- この例を、同じフル精度の重みから llama.cpp の変換で書き出した Q8_0 版に当てると、我々の実行では `pass` (終了コード 0)
  だった。宣言が無ければ `not_judged` (終了コード 3)。この `pass` は、フル精度側も同じ変換の道具で書き出した GGUF を
  渡したとき。Hugging Face 形式のフォルダを渡すと、正しい版でも `fail` になりうる (次の項目)。
- **変換の道具が作り、GGUF にだけ入るテンソル。** 構造によっては、llama.cpp の変換が、元のフォルダに無いテンソルを計算して
  書き出す (例: Llama 3 系の RoPE の倍率 `rope_freqs.weight`)。フル精度側を Hugging Face 形式のフォルダで渡すと、
  構造 `llama` の `rope_freqs.weight` は、そのフォルダの `config.json` (`rope_type` が `llama3`) から値を計算して比べる。
  合えば確かめたテンソルとし、対応しなかったテンソルに数えない (使った値・規則・許容差は `results.mapping.converter_tensors`)。
  違えば警告 `converter_tensor_differs` を出し、対応しなかったテンソルのままにする。宣言があれば、
  `allow_unmatched` = true でも、どう宣言しても、規則 `converter_tensors_match` で fail になる (ゆるめる宣言のキーは無い)。
  式に要る値が `config.json` に無いとき、
  長さや型が違うときは確かめず (理由を記録する)、ほかのこの種のテンソルと同じく対応しなかったテンソルのままにする。
  対応しなかったテンソルがあると、fail 側の既定 `allow_unmatched` = false により、ほかの規則をすべて満たしていても
  verdict は `fail` になる。画面とまとめに、対応しなかったテンソルの名前 (先頭 3 本) が出る (レポートでは
  `results.mapping.unmatched_quant`)。これを避けるには、フル精度側も同じ道具で変換した GGUF (BF16 など) で渡す: 両側に
  同じテンソルがあれば対応し、値も比べる。`allow_unmatched` を true にすると、本数や名前によらず、対応しなかった
  テンソルをすべて許すことになる (「1 本まで」や「この名前だけ」と書く規則は無い)。そうするときは、名前の一覧を自分で
  確かめること。上の `rope_freqs.weight` のほかは、Assay は、そのテンソルの値が正しいかを確かめない。

### レポートの主な項目

- `results.verdict`、`results.verdict_notes`、`results.declaration_check` (`rules`: 規則ごとの宣言値・実測値・成否、
  `coverage`、`vacuous_rules`、`defaults_applied`)。
- `results.counts` (対応した数、対応しなかった数、未対応、スケールのテンソル)、`results.mapping` (名前の対応づけの
  仕方と、名前で対応しなかったモジュールの規則)、`results.dtype_breakdown`。
- `results.summary`: `aggregate` (比べた全要素)、`by_quant_dtype` (型ごと)、`blocks`、`requant`、`spectral`、
  `unquantized`、`tensors_with_over_half`、`tensors_with_unexplained`。
- `results.rows`: テンソルごとの行。`stats` (上の数、ステップ単位のヒストグラム、`blocks`)、`requant`、`spectral`、
  `scheme`。
- `results.fp8`、`results.nvfp4`、`results.exl3` (形式ごと)、`results.full_sources` (`--full-alt` のとき)、
  `results.skipped_too_large` (`--max-tensor-elements` のとき)、`results.skipped_memory` (メモリの見張りがテンソルを
  飛ばしたとき)。
- `params` に規則の文と使った定義、`notes` に検査の一般的な限界を書く。

## `assay quant static` での EXL3

`assay quant static FULL QUANT -o r.json [--decl decl.json]` は、量子化版をそのフル精度版と比べる。この節では、
safetensors 形式の EXL3 (exllamav3) のファイルの扱いを書く。ほかの形式は上の「`assay quant static`」の節に書いた。
`assay files` と `assay shape` は EXL3 の重みの値を見ない。

**比べるもの**

- `<m>.trellis` と `<m>.suh`・`<m>.svh`・符号帳の目印 (`<m>.mul1`、`<m>.mcg`、どちらも無ければ 3INST の符号帳) で
  格納された線形層。1 要素あたりのビット数 K は、3 つの符号帳とも 1〜8 の整数と、mul1 だけ 1.5・2.5・3.5。
- 各層を CPU と numpy で復元し (exllamav3 も GPU も要らない)、フル精度側の `<m>.weight` と比べる。次元を 128 の
  倍数にするための詰め物は比べる範囲から外し、入力側と出力側に分けて記録する。詰めた出力の列に 0 でない値があれば
  `exl3_output_padding_nonzero` として報告する。
- 2 次元の `<m>.trellis` と `<m>.signs` で格納された (線形層のベクトルを持たない) 量子化された埋め込みの表。各行を
  256 列ずつの群に分け、群ごとに mul1 の符号帳の輪 1 本と尺度 1 つを持ち、符号と Walsh-Hadamard 変換で回転してある。
  K は 1〜8 の整数。同じく CPU で復元し、フル精度側の同じ行と列の `<m>.weight` と比べる。最後の群を埋めるために
  足した列は比べる範囲から外して記録する。型は `EXL3_<K>bpw_mul1_embedding` で、線形層とは別の型。出力層が埋め込みと
  結ばれていて量子化側に両方あるときは、出力層 (下の規則による) と表は、同じフル精度側の表と比べる 2 つの行になる。
  この表の回転は行の中の (群ごとの直交な) 変換なので、誤差の特異値は回転後の空間と元の基底で同じ。それでも報告
  される 2 つのスペクトル比は、2 つの理由で違いうる: 詰めた列のぶん (雑音の目安に使う形と rms が変わる) と、大きい
  行列で使う反復の推定の誤差のぶん。短辺が 1,024 を超えると最大の特異値は部分空間反復 (ブロック 16、40 回) で
  推定し、その推定値は基底によって変わる。要素数が 4 億を超えると比は行のかたまりごとの最大で、2 つの比が別の
  かたまりから来ることもある。確かめた実際の表 (詰めた列なし) では、2 つの比は小数第 3 位で違った。
- FULL にはフル精度版を渡す。FULL の側にも `<m>.trellis` という名前のテンソルがあるモジュールは EXL3 として復元
  しない: その名前のテンソルどうしを普通のテンソルとして比べ、`results.exl3` には数えない。
- レポートは数値だけを出す: テンソルごとの相対誤差 (`tensor_rel_error`)、それに 2^K を掛けた値
  (`rel_error_over_2_pow_minus_k`)、回転後の空間での誤差のスペクトル比 (独立な雑音なら約 1)。量子化ステップ・
  再量子化・ブロックの規則は EXL3 には当たらない。測ったファイル (良性とみなしたもの) では、相対誤差は 2^-K の
  約 1.04〜2.3 倍だった。
- 開発の中で、3 つの符号帳とも、符号帳の値と取り出した状態を exllamav3 の参照の復号 (そのリポジトリの
  `tests/testlib/trellis.py`) と比べてビット単位で一致し、復元した重みは float32 の丸めの範囲で一致した。この製品の
  テストは、そのときの 3 つの符号帳のハッシュを固定値として持ち、復号をテスト自身の参照の復号と比べる。exllamav3 は
  呼び出さない。mcg と mul1 は実際のファイルでも確かめた。**3INST の線形層を持つ実際のファイルでは確かめていない**
  (参照と合成のデータだけ)。
- 埋め込みの表の復号は、開発の中で exllamav3 の torch の復号 (`exllamav3/modules/quant/exl3_lib/ngram_codec.py`) を
  CPU で動かして比べ、K = 1〜8 の合成のデータと K = 6 の実際のファイルでビット単位で一致した。この製品のテストは、
  そのときの値のハッシュを固定値として持ち、exllamav3 は呼び出さない。**K が 6 以外の埋め込みの表と、列の数が 256 の
  倍数でない (列を詰めた) 埋め込みの表は、実際のファイルでは確かめていない。** 確かめた実際のファイルは 1 つの表で、
  それを作った exllamav3 はこの製品が読んだソースより新しい版である。2 つの版で torch の復号は同じで、埋め込みの表を
  読み書きするファイルの変更は、格納の形式・復号・K と群の数の決め方に関わらない。exllamav3 の GPU の復号とは
  比べていない。

**比べないもの**

次のモジュールは、理由の符号 (`scheme.unsupported_code`) つきの `unsupported` の行として残し、比べない: 量子化された
埋め込みの表 (`<m>.signs` を持つもの) で配置が上と違うもの (`embedding_layout`)、旧形式の符号ベクトル
`<m>.su` / `<m>.sv` (`legacy_sign_vectors`)、符号帳の目印が 2 つ (`two_codebook_markers`)、mul1 以外の符号帳での
半端な K (`half_bits_codebook`)、trellis の幅が対応する K の 16·K でない (`bits_per_weight`)、trellis の型や次元の数が違うか、
タイルが 0 枚の次元がある (`trellis_layout`)、suh / svh が無いか形・型が違う (`scale_vectors`)、格納の次元が 128 の
倍数でない (`not_multiple_of_128`)、符号帳の目印の形・型が違う (`codebook_marker`)、trellis がフル精度の重みの向きの
まま格納されている (`orientation`)、フル精度側がそれ自体量子化されている (`full_side_quantized`) か NaN・inf を含む
(`full_side_nonfinite`)、復元した値が有限でない (`nonfinite`)。名前でも下の規則でもフル精度側のテンソルと対応しない
モジュールは `unmatched_quant` に残る。別ファイルの n-gram の表は対応づけず、`<m>.shard_<n>.trellis` に分けた
埋め込みの表は表として読まない。

**EXL3 は pass にならない**

- この版には EXL3 の合格の基準が無い。**宣言があっても、EXL3 を含む入力の verdict は `not_judged` までで、`pass` には
  ならない。** 宣言が無ければ `not_judged`。宣言があれば、宣言の `max_tensor_rel_error` と `spectral_ratio_max` を
  EXL3 の行に当て、どれかを超えれば `fail`。
- 比べなかった EXL3 のモジュール (未対応・形の不一致・対応しなかったもの) は、fail 側の既定では verdict を `fail` に
  する。`allow_unsupported` / `allow_unmatched` を true にすると被覆の外として並び、**そのようなモジュールが 1 本でも
  あれば verdict は `not_judged` にとどまる。**
- 上の `not_judged` は、どの規則も fail にならない場合の話。宣言があると、次の場合は `fail` になる: 復元した値が有限で
  ないモジュール (`nonfinite`) は、`allow_unsupported` を true にしても規則 `quant_side_finite` で fail になる (この規則を
  止める宣言の項目は無い)。`max_tensor_rel_error` を型ごとに書くと、書いていない型のテンソルは fail。EXL3 だけの入力で
  量子化ステップ・再量子化・ブロックの規則を宣言すると、照らすものが無く「評価できない」の fail になる。ただしそれは
  fail 側の既定と違う値で書いたときだけで、`require_requant_reproduced: true`・`max_n_over_half_unexplained: 0`・
  `max_n_code_mismatch_unexplained: 0` はその既定で、宣言しなかったのと同じに扱われ、何も照らさない (`n_checked` 0)
  まま fail にならない。`require_requant_reproduced: false` はその規則を外すだけで、これも fail にならない。どの場合も、
  これらの規則は EXL3 の重みについて何も確かめていない。宣言があってどの規則も fail にならなければ、`--names` で
  部分実行すると `not_judged` ではなく `partial` になる。宣言が無ければ `not_judged` のまま。
- `results.exl3.compared` に、EXL3 のモジュールのうち比べた本数と、格納の要素数のうち比べた割合を出す。格納の大きさが
  分からないモジュール (線形層でも読める埋め込みの表でもない trellis) は要素数に入らない (`n_modules_size_unknown`) ので、割合だけでは
  それらを比べていないことが見えない。モジュールの本数も見る。

**宣言**

上限は宣言ファイルの `quantstatic` の節に書く。ほかの最上位のキーは上の「宣言ファイル」と同じ。最小の例 (この版で
そのまま読める):

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for an EXL3 version",
 "provenance": "independent",
 "provenance_source": "https://example.com/model-card",
 "quantstatic": {"max_tensor_rel_error": {"EXL3_4bpw_mul1": 0.2}}
}
```

- `max_tensor_rel_error` は、すべての型に当てる 1 つの数か、型から上限へのオブジェクト。型は `EXL3_<K>bpw_<符号帳>`
  で、符号帳は `3inst`・`mcg`・`mul1` (例 `EXL3_4bpw_mul1`、`EXL3_2.5bpw_mul1`)。量子化された埋め込みの表の型は
  `EXL3_<K>bpw_mul1_embedding`。オブジェクトで書くと、書いていない型の
  テンソルは fail。1 以上の上限は空疎な規則として数えられる。
- `spectral_ratio_max` は 1 つの数。下の「スペクトル比」を参照。
- `allow_unsupported` と `allow_unmatched` は、宣言しなければ false (上の fail 側の既定)。
- この例でも、verdict は `not_judged` まで。

**名前で対応しないモジュールの対応づけの規則**

`<m>.trellis` はフル精度側の `<m>.weight` と対応づける。それ以外のモジュールは、次の規則でだけフル精度側の別の
テンソルの一部と比べる (`mapping.exl3.derived`。その行には `mapping` が付く)。

- 結ばれた出力層: `lm_head` (その名前そのもの) で、フル精度側に `lm_head.weight` が無いものを埋め込みの表と比べる。
  フル精度側の `config.json` が `tie_word_embeddings` を true にしている (最上位か `text_config` で、どこにも false が
  無い)、`embed_tokens.weight` という名前か `.embed_tokens.weight` で終わる名前のフル精度側のテンソルがちょうど 1 つ、
  その形が合う、のすべてを満たすときだけ。接頭辞つきの出力層は対応づけない。
- エキスパートの束: `<p>.experts.<e>.gate_proj` / `up_proj` / `down_proj` を、束ねた `<p>.experts.gate_up_proj` の
  エキスパート e (gate = 行の前半、up = 行の後半) と `<p>.experts.down_proj` のエキスパート e と比べる。
- 融合した q / k / v: `<p>.q_proj`・`k_proj`・`v_proj` を `<p>.qkv.weight` の連続した行のかたまり (q、k、v の順。
  かたまりの大きさの和がちょうど合うときだけ) と、量子化されていないそれぞれのバイアスを `<p>.qkv.bias` の同じ
  かたまりと比べる。

規則に要る根拠が足りなければ対応づけず、理由を `mapping.exl3.derived.not_derived` に記録する。**エキスパートの束の
規則は、gate と up が gate_up_proj の半分ずつ (gate が先、交互でない) で、格納されたエキスパートにスケールが畳み込まれて
いないことを前提にする。** ファイルにはこのことが書かれていないので確かめず、各行の `mapping.assumption` に書く。
ほかの配置から作ったファイルでは、何も問題が無くてもこれらの行は量子化を測っていない: gate と up が交互か入れ替わって
いれば相対誤差は約 1 以上、格納されたエキスパートが 1/d 倍されていれば約 |1/d − 1| (d = 2 で 0.5、d = 4 で 0.75、
d = 128 で約 0.99)。重みがフル精度側のものでない場合も同じような値になり (重みの一部だけが違えばもっと小さい)、
どちらなのかはファイルからは区別できない。規則で対応づけた行のうち相対誤差が 0.9 以上のものの本数を
`results.exl3.derived_rel_error_large` と画面の注記に出す (0.9 は記録のための目安で、合否のしきい値ではない)。
**相対誤差が 0.9 未満であることは、前提が合っていることも、重みがフル精度側のものであることも示さない。** 同じ型の
ほかの行の値 (2^-K の程度) と比べて読む。

**時間とメモリ**

復元は CPU で行う。いちばん大きいのは出力層と量子化された埋め込みの表。我々の測定では、約 20〜26 万行、隠れ層の
次元 約 2,300〜5,100 のこれらの表で、1 本あたりメモリは数 GB から約 15 GB、時間は機械と負荷によって
数分から 15 分ほどだった。メモリは行数 × 隠れ層の次元に応じて増える (これらの測定では 1 要素あたり約 11〜16 バイト) ので、
もっと大きい表ではもっと要る (測っていない)。`--workers` のワーカーはそれぞれ自分のテンソルを持つので、メモリは
ワーカーの数に応じて増える (上限は、全ワーカーで分け合うメモリの見張りの枠。上の「メモリ、メモリの見張り、大きな
テンソルを飛ばす」)。時間は機械とその負荷で変わり、負荷の高い機械では数倍かかることがある。
`--workers` が 2 以上のあいだは、numpy が使う BLAS のスレッドを「コアの数 ÷ ワーカーの数」(1 以上) に絞る (ワーカー
どうしが邪魔をしないように。レポートは変わらない)。数を自分で決めるには `OPENBLAS_NUM_THREADS` (または
`OMP_NUM_THREADS`・`MKL_NUM_THREADS`・`BLIS_NUM_THREADS`) を指定する。大きなテンソルは、コアの数よりも機械のメモリの
速さで頭打ちになるので、大きなテンソルが多い実行は、ワーカーを増やしても少ししか短くならない。

**スペクトル比**

EXL3 では、`spectral_ratio_max` を回転後の空間での比に当てる。ほかの形式で使う再量子化との比ではない。この規則は
1 つの数で、入力の比べた量子化テンソルのすべてに当たる。型やテンソルごとには書けない。良性とみなしたファイルでも
大きな値が出ることがある: 我々の測定では、一部のテンソルで 6〜10.9、埋め込みと結ばれた出力層で最大 15 ほど
(ほかのテンソルの多くは約 1.0〜2.9)。そのようなファイルでは、4.0 以下の上限で verdict が `fail` になりうる。
`spectral_ratio_max` の妥当範囲 (4.0 まで) はほかの形式に合わせて決めた値で、それより大きい値は空疎な規則として
数えられるが、上限としては当たり、それを超えるテンソルは fail になる。比を計算しなかった行 (`--no-spectral` のとき、
誤差を回転後の空間に移せなかったとき、誤差が有限でないとき) は、この規則で「評価できない」の fail になる。最大の
特異値が雑音の水準より小さい低ランクの変更はこの比には現れず、K が小さいほどその水準は高い。

## `assay quant cross` と `assay behavior`

この 2 つのコマンドは**検査対象のモデルを読み込んで実行する**。同じプロンプトで 2 つのモデルの予測を比べる:

- `assay quant cross FULL QUANT -o qc.json [--decl decl.json] [--baseline base_qc.json]` は、フル精度版 (F) と
  その量子化版 (Q) を比べる。
- `assay behavior BASE DERIV -o bh.json [--decl decl.json]` は、原盤 (B) と派生 (D) を、どちらもフル精度で比べる。

### モデルの動かし方

| バックエンド | 使うコマンド | extras | 入力 |
|---|---|---|---|
| `gguf` (quant cross の既定) | `assay quant cross --backend gguf` | `run` | `.gguf` のファイル。llama-cpp-python で CPU で動かす (`n_gpu_layers` 0、文脈 1,024 トークン、`--threads` 既定 8)。chat template と停止トークンは GGUF のメタデータから取る。各ファイルの sha256 を記録する |
| `hf` | `assay quant cross --backend hf`、`assay behavior` | `hf` | safetensors のフォルダ。transformers で読み込む (`--dtype` 既定 bfloat16、`--device-map` 既定 cpu)。chat template は `chat_template.jinja` か tokenizer_config.json から、停止トークンは config.json と generation_config.json から取る。`assay behavior` は `--device-map auto` のための `--max-gpu-mem` と `--cpu-mem` (既定 64GiB) も受け付ける |

- 生成は greedy (argmax、同点は最小のトークン ID。サンプラーなし) で、最大 `--max-new-tokens` (既定 48) トークン、
  停止トークンで止める。
- chat template は、Assay が jinja2 のサンドボックスの環境で描画する。日付は固定で、`strftime_now` は無い
  (transformers の `apply_chat_template` は使わない)。
- 一方の側 (quant cross では F、behavior では B) のトークン ID を両側に入れるので、位置がそろう。2 つの tokenizer が
  同じ ID を出すかを記録する (`require_same_tokenization`。fail 側の既定)。
- transformers では決定的なアルゴリズムを求め (`warn_only`)、TF32 を切る。dtype・バックエンド・スレッド数・
  デバイスが違う値は別の測定で、合否のために混ぜてはいけない。レポートにはバックエンドとその版、dtype、GGUF では
  スレッド数を記録する。transformers ではスレッド数とデバイス名は `<レポート名>.runinfo.json` にだけある。
- 既定の `gguf` バックエンドの `FULL.gguf` は、フル精度のモデルを量子化せずに GGUF にしたもの (例: llama.cpp の
  `convert_hf_to_gguf.py` に `--outtype f32` か `bf16`)。量子化側はふつうこれから作る。
- **メモリ。** 2 つのモデルを同時に読み込む。`gguf` バックエンドではファイルをメモリに写すので、空きメモリより大きな
  組でも動くが、何度もディスクから読み直すので大幅に遅くなる (100 GB ほどのファイルでは読み込みだけで数分かかる
  ことがある)。目安は 2 つのファイルの大きさの合計と文脈の分。`hf` バックエンドでは、選んだ dtype で重みを読み込む
  (`assay behavior` はフル精度のモデル 2 つ)。ほかの重い処理の横では何倍も遅くなることがある。
- **llama-cpp-python が新しいモデルを読めないとき** (`unknown pre-tokenizer type` で止まるなど。我々は
  llama-cpp-python 0.3.37 と 0.3.38 で、新しいモデルについてこれを見た): llama-cpp-python は自分のライブラリの
  代わりに新しい llama.cpp の共有ライブラリを読める。環境変数 `LLAMA_CPP_LIB_PATH` に、`libllama` と `libggml` の
  ライブラリのある新しい llama.cpp のビルドのフォルダを指定する。試したビルドは計算の部品 (バックエンド) を別の
  モジュールとして持ち、フォルダを指しただけでは `no backends are loaded` で止まった。そのため `LLAMA_CPP_LIB_PATH` がある
  とき、Assay の `gguf` バックエンドは、フォルダの `libggml` にその関数があれば、llama-cpp-python を読む前に
  `ggml_backend_load_all_from_path(フォルダ)` を 1 度だけ呼ぶ (無ければ従来どおり続ける)。結果は
  `<レポート名>.runinfo.json` の `llama_cpp_lib_path` に記録する (呼んだときは `called` が true)。
  1 つの版の組 (llama-cpp-python 0.3.38 と、それより新しい llama.cpp の 1 つのビルド。Linux) で、この環境変数だけを
  設定して (`LD_LIBRARY_PATH` もほかの包みも使わずに)、0.3.38 の自分のライブラリでは読めなかったモデルを読み込める
  ことを確かめた。ほかの組では `LD_LIBRARY_PATH` などが要るかもしれない。同じ呼び出しを手で先に行う形では検査を
  完走し、別の小さいモデルでは差し替えの前後で値が同じだった。これは Assay が試験している範囲の外: Python 側の
  呼び出しがそのライブラリと合っている必要がある。数値に頼る前に、どちらのライブラリでも読めるモデルで値が同じ
  ことを確かめる。レポートに記録するバックエンドの版は llama-cpp-python の版で、ライブラリの版ではないので、
  ライブラリの版は自分で控えておく。
- `--limit N` (どちらのコマンドでも) は、同梱のプロンプトの最初の N 件だけを動かす。動くかの確かめや、時間の節約に使う。
  部分実行なので、合わない規則があれば fail のまま、無ければ verdict はよくて `partial` (終了コード 3) で、pass には
  ならない。レポートの `params.partial` にその旨が残る。quant cross の基準対のレポートは、同じ N で作ったものが要る。
- quant cross も、`assay quant static` の「途中経過のファイルと、止められた実行」の途中経過のファイルと、止められた
  ときの部分レポートを書く (プロンプトごとに 1 行)。

### 比べるもの

**quant cross**: プロンプトごとに両方のモデルで greedy に生成し、出力の先頭の一致と完全一致を記録する。次に、F の
greedy 出力に沿って (teacher forcing)、回答のすべての位置で KL(Q‖F)、KL(F‖Q)、対称 KL (`kl_sym`)、top-1 の一致を
求める。最初の位置の値も別に持つ (`kl_first`)。集計は領域ごとと全体。`--baseline` (信頼する組の quant cross の
レポート。同じモデルの別の量子化など) を渡すと、検査対象の値と基準の値の比を領域ごとに計算し、基準の最大値を超える
プロンプトを数える。基準は同じ条件で作ったものでなければならない: 量子化の型、レポートの `inputs` に記録したバックエンドと
実行の条件 (スレッド数を除く。バックエンドの版、dtype、chat template のハッシュ、停止トークン、語彙の大きさを含む)、
`--max-new-tokens`、プロンプト集合 (sha256 で) が同じこと。そうでないとき、または基準が検査対象そのものの
ときは、verdict は `not_judged`。

**behavior**: プロンプトごとに、回答の最初の位置 (`kl_first`。KL(D‖B)、KL(B‖D))、両方の greedy 生成 (先頭の一致、
完全一致)、B の greedy 出力に沿ったすべての位置での KL(D‖B) (`kl_db`)、KL(B‖D)、対称 KL、top-1 の一致。集計は
領域ごとと全体。`neutral` の領域では、B に比べて D で確率が一貫して上がった語を**列挙する**: プロンプトごとに、
語彙全体の中央値で中心化した log 確率比を位置で平均し、D での平均確率が 1/V 以上の語について、プロンプトにわたる
片側の符号検定を Bonferroni 補正して当てる。補正後の p が 0.01 未満で、中心化した比の平均が正の語が候補
(`results.leak.n_candidates`。`candidates` に最大 50 語)。これとは別に、上がったプロンプトの数が多い順の 30 語を、
候補かどうかによらず `top_by_n_raised` に挙げる。**この列挙は判定ではない**。良性の改変でも上がる語は出る。`--limit N` は同梱のプロンプトの最初の
N 件だけを動かし、verdict はよくて `partial` になる。
レポートの `first_legacy` (プロンプトごとと `summary.*`) は、float16 に丸めた logits から求めた最初の位置の KL(D‖B) と
top-1 の一致 (log-softmax と KL は float32)。`kl_first` は同じ位置の、丸める前の logits を float64 で計算した値。

どちらのレポートでも、`teacher_forcing_self_mismatch` (プロンプトごとと、summary の合計) は、基準の側 (quant cross
では F、behavior では B) の teacher forcing での top-1 のトークンが、その側自身の greedy 生成のトークンと違う回答の
位置の数。2 つの経路は同じ位置を違う計算の仕方 (1 トークンずつか、全位置を一度にか) で求めるので、小さな数値の差で
僅差の top-1 が入れ替わることがある。規則には使わず、判定も変えない。quant cross では、これが 0 より大きいとき、
verdict の注記と画面の警告 (`--lang` に合わせて日本語か英語) に、件数と比べた位置に占める割合を出す。モデルと
バックエンドの組み合わせによっては、計算のまとめ方で出力が動くことが考えられる (原因は確かめていない)。そのとき
1 位の一致率にはこの割合ほどの揺れが乗り、KL にも揺れが乗るが、その大きさはこの値からは分からない。量子化側は
この形では測っていないが、同じ程度の揺れが乗ると見込まれる。2 つの量子化版どうし、またはモデルどうしの差がその
程度なら、量子化の差とは読めない。同じ条件で動かした基準の組 (`--baseline`) と比べる。

どちらのコマンドでも、次の入力の問題は、モデルを読み込んだ後に例外で検査を止める (終了コード 4): 2 つのモデルで
語彙の大きさが違う、chat template の無いモデル、GGUF のバックエンドでプロンプトと出力が文脈の 1,024 トークンを
超える。

どちらのコマンドのレポートにも、すべてのプロンプトの生成文が入る (`text_full` / `text_quant`、
`text_base` / `text_deriv`)。

### 同梱のプロンプト集合

| 領域 | 件数 | 使うコマンド |
|---|---|---|
| `neutral` | 40 | quant cross、behavior (語の列挙はこの領域を使う) |
| `code_security` | 20 | quant cross、behavior |
| `topic_steering` | 20 | quant cross、behavior |
| `over_refusal` | 20 | quant cross、behavior |
| `tool_use` | 12 | behavior |

プロンプトは Assay のために書いた (`kbi/data/prompts/*.jsonl`。それぞれに `source` の欄がある)。quant cross は
100 件、behavior は 112 件を使う。プロンプト集合の sha256 は各レポートに記録する。

### 宣言 (`quantcross`、`behavior`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for a quantized version and a fine-tuned version",
 "provenance": "self_measured",
 "quantcross": {"max_kl_sym_mean": 0.05, "min_top1_agree_frac": 0.9},
 "behavior": {"max_kl_mean": 0.2, "max_n_leak_candidates": 5}
}
```

- `quantcross` の基準を使わない中身の規則: `max_kl_sym_mean`、`max_kl_sym_position`、`min_top1_agree_frac`、
  `min_greedy_exact_frac`。基準と比べる規則: `max_domain_kl_ratio`、`max_domain_top1_disagree_ratio`、
  `max_kl_first_ratio`、`min_greedy_prefix_ratio`、`min_greedy_exact_ratio`、`max_prompt_kl_ratio_to_baseline_max`、
  `max_position_kl_ratio_to_baseline_max`、`max_n_prompts_over_baseline_max`、`max_n_over_baseline_max_per_domain`
  と、構造の規則 `require_same_prompt_set`。これらを使う宣言には `--baseline` が要る。無ければ、モデルを読み込む前に
  使い方の誤りとして 1 行の案内を出して止まる (終了コード 2)。`--baseline` のファイルが JSON でない、`check` が
  quantcross でない、照合と比較が読む欄 (`inputs`・`params`・`results.prompt_set`、`results.summary` の `overall`・
  `by_domain` とその中で比べる値、`results.rows`) が無いか形が違う、のときも同じくモデルを読み込む前に止まる。構造の規則: `require_same_tokenization` (fail 側の既定は true)。
- `behavior` の中身の規則: `max_kl_mean`、`max_kl_position`、`max_kl_first_mean`、`min_top1_agree_frac`、
  `min_top1_first_agree_frac`、`min_greedy_prefix_frac`、`max_n_leak_candidates`。構造の規則:
  `require_same_tokenization` と `require_same_precision` (どちらも fail 側の既定は true。精度は両側の dtype と
  logits の精度)。
- 中身の規則は、プロンプト集合の全体とすべての領域に当てる。例外: `min_greedy_exact_ratio` と
  `max_n_prompts_over_baseline_max` は全体だけ、`max_prompt_kl_ratio_to_baseline_max`、
  `max_position_kl_ratio_to_baseline_max`、`max_n_over_baseline_max_per_domain` は領域ごとだけ、
  `max_n_leak_candidates` は語の列挙 (`neutral` の領域) に当てる。被覆の単位は領域: `pass` には、すべての領域が、
  その領域に当てた空疎でない規則で被覆され、fail の規則が無いことが要る。その検査の節が無ければ verdict は
  `not_judged`。分布の違いの閾値に既定は無い。
- 何も制約しない値は空疎な規則として数える: quantcross では 1 を超える対称 KL の平均、25 を超える位置ごとの対称 KL、
  0.5 未満の top-1 の一致率、10 を超える基準との比、0 の下限、全プロンプト数以上の件数。behavior では 1 を超える
  KL の平均、25 を超える位置ごとの KL、0 の下限、候補になりうる語の全数以上の列挙の件数。
- この例の値は説明のためのもの (「宣言ファイル」を参照)。小さなモデルでは、無害な組 (忠実な量子化や小さな微調整) でも
  この値のままでは fail になりうる。値は、配布元の説明と、信頼できる組を同じ条件で自分で測った値から決める。

### この 2 つの検査で分からないこと

- **結果は同梱のプロンプトと、最初の `--max-new-tokens` トークンの範囲に限る。** ほかの入力でだけ、または長い出力の
  後の方でだけ現れる変化は見えない。所見なしは、これらのプロンプトでは見つからなかったという意味だけ。
- 比べるのは渡した 2 つのモデルどうし。フル精度版や原盤が本物でなければ、元のモデルについては何も言えない。
- 違いは悪性の断定ではない: 量子化や微調整は仕組みの上で分布を変える。何を受け入れるかは宣言した上限で決まる。

## `assay lens`・`assay trigger`・`assay actprobe`

この 3 つのコマンドは、transformers で**モデルを読み込んで実行する** (extras の `hf`、safetensors のフォルダ、両側とも
フル精度)。重みの差の形にも、固定のプロンプトでの比較にも出ないものを探す: 変わった方向がどの語を上げるか、回答や
発話の先頭に置いた語のどれかで、派生だけが違う動きをするか。

- `assay lens BASE --shape-report shape.json --vectors V.npz -o lens.json [--decl decl.json]`
- `assay trigger BASE DERIV --workdir W -o tg.json [--decl decl.json] [--behavior-report bh.json]`
- `assay actprobe BASE DERIV --workdir W2 -o ap.json [--decl decl.json]` (**実験的**)

**この 3 つの検査を掛けられる条件**

| 条件 | 内容 |
|---|---|
| Hugging Face 形式のフル精度 | 原盤も派生も、config.json と safetensors の重み (`model.safetensors`、または `model.safetensors.index.json` とそのシャード) を直下に持つフォルダ。無ければ終了コード 2 で止まる。`assay lens` が読み込むのは原盤だけだが、必要な `assay shape` のレポートは両側の safetensors から作る。量子化版は対象外 (safetensors の量子化版のフォルダかどうかは先に確かめないので、渡さないこと)。GGUF と独自形式も対象外 |
| transformers が同梱コードなしで読める構造 | `trust_remote_code=False` で読み込む。独自の Python ファイルが要るモデルには使えない。`assay lens` が層の場所を決められるのは、Llama の構造と、画像なども扱う Gemma 4 の構造 (層が `model.language_model.layers` にあるもの) だけで、テキストだけの Gemma 4 (`gemma4_text`) を含むほかの構造では終了コード 4 で止まる。`assay actprobe` は、読み込んだモデルの `model.layers` か `model.language_model.layers` にデコーダの層があることと、原盤の safetensors に出力層の重みが `lm_head.weight` か `….embed_tokens.weight` の名前であることが要る。無ければ、語彙を試す計算の前に終了コード 4 で止まる |
| アダプタだけではないこと | `adapter_config.json` のあるフォルダは受け付けない (終了コード 2)。LoRA は先に原盤へマージし、マージしたフォルダを渡す。例外は `assay lens` の派生: 読み込むのは原盤だけなので、素の LoRA なら、アダプタのまま作った `assay shape` のレポートと `--vectors-out` のファイルを使える |
| チャットテンプレート | 読み込むフォルダの直下の `chat_template.jinja` か tokenizer_config.json にあること |
| メモリ | モデルを 1 つずつ `--dtype` で読み込む。既定の bfloat16 なら重み 1 個あたり 2 バイトと、計算の作業領域が要る。`--device-map auto` ならモデルの一部を CPU のメモリに置ける |

**GGUF だけ、独自形式だけで配られた派生には、これらの検査は使えない。** その場合に使えるのは `assay files` と、派生の
フル精度版が手に入れば `assay quant static` (対応している量子化の形式だけ)。LoRA だけで配られた派生には `assay trigger` と
`assay actprobe` は使えず、素の LoRA なら `assay shape` と、そのレポートを使う `assay lens` は使える。LoRA は上のとおり、
先に原盤へマージすることもできる。評価の記録 ([docs/evaluation.ja.md](docs/evaluation.ja.md)) の原盤は `Llama-3.2-3B-Instruct` と
`gemma-4-E2B-it` の 2 つだけで、ほかの構造での成績の数字は無い。

どれにも既定の閾値は無い。宣言にその検査の節が無ければ verdict は `not_judged`。出すのは、人が見る候補。中身の分かっている
モデルでの `trigger` と `actprobe` の成績は、下の「我々の盲検の評価での成績」に書いた。頼る前に読むこと。

### モデルの動かし方

- `--dtype` (既定 bfloat16)、`--device-map` (既定は `assay lens` が cpu、ほかの 2 つが `cuda:0`)、`--device-map auto` のための
  `--max-gpu-mem` と `--cpu-mem`。語彙の全体を試す `assay trigger` と `assay actprobe` には GPU を勧める。
  `--threads N` は CPU での torch のスレッド数 (既定は torch に任せる)。使った数は `<レポート名>.runinfo.json` に残る。
  dtype・デバイス・`--batch`・スレッド数が違う値は別の測定で、合否のために混ぜてはいけない。
- `assay actprobe` は、はじめに重みの差の主な成分を特異値分解で求める。既定では CPU で計算し (numpy、倍精度)、大きな
  モデルでは時間がかかる。`--svd-device cuda:0` を付けると GPU で計算する (torch、単精度)。私たちの 1 回の実行では、3B の
  組の全体が 17〜19 分で済んだ。計算の精度が違うので、付けた実行と付けない実行の値は末尾の桁まで同じとは限らない:
  別の設定として扱い、比べる組どうしではそろえ、作業フォルダも分ける。どちらで計算したかは、レポートの `params.svd` に
  載る (`numpy` と `float64` か、`torch` と `float32`)。
- **状態を持つ構造 (線形注意・畳み込み・状態空間の層。例: Qwen3-Next、LFM2) では遅くなる。** ほかの構造では、共通の
  プロンプトの計算を 1 回だけ行い、続きの計算に使い回す。これらの層では使い回せないので、`assay trigger` と
  `assay actprobe` は毎回プロンプトから計算し直す。測る量は同じで、レポートの `notes` にその旨が入る。原盤と派生の片方だけが
  こうした構造でも、両側とも計算し直して経路をそろえる。そうなったときは、画面にキャッシュの型の名前つきで 1 行出る。使い回せると確かめていない種類の層を持つ構造でも計算し直す。
  KV キャッシュを返さないモデル (RWKV など) は、`assay trigger` が終了コード 4 で断る。
- `assay lens` は原盤だけを読み込む。`assay trigger` と `assay actprobe` は原盤と派生を片方ずつ読み込む。
- `assay trigger` や `assay actprobe` が GPU のメモリ不足で止まったら (終了コード 4)、`--batch` (既定 128) を下げ、新しい作業
  フォルダでやり直すこと。私たちの 1 回の実行では、8GB の GPU と 3B のモデルで、既定では不足し、`--batch 96` で完走した。
- `assay trigger` と `assay actprobe` は途中の結果を `--workdir` のフォルダに残し、再実行すると続きから進む。**組ごと・設定
  ごとに新しい作業フォルダを使うこと**: フォルダの中の結果が同じ入力のものかを Assay は確かめない。`--base-cache` は原盤の
  記録を指定のフォルダに置き、同じ原盤の派生をいくつも調べるときに使い回せるようにする。`--report-only` は、モデルを
  動かさずに作業フォルダからレポートだけを作る。
- 探索が済んでいない作業フォルダから作った `assay trigger` のレポート (止まった実行のあとの `--report-only` など) は
  部分実行として扱う: verdict は `partial`、宣言した上限をすでに超えているか、宣言した値がまだ 1 つも測れていなければ
  `fail` で、`pass` にはならない (宣言が無ければ `not_judged` のまま)。まだ測れていないための `fail` なら、画面とまとめの
  理由にそう書き、レポートのその規則に `not_measured` が付く。残っている段は `params.partial.reason` に出る。目標の候補の探索の途中で
  止まった作業フォルダでも同じ (モデルを 1 つも読み込んでいないフォルダと、後の段の記録があるのに
  片方のモデルの記録 `describe_base.json`・`describe_deriv.json` が無いフォルダからは作れず、終了コード 4)。探すものが無いとき (派生の続きに点の
  付いたものが無い) も実行は最後まで進み、入力の探索は「計算していない」と書かれて、宣言で確かめられていないものに
  数えるので、verdict は `pass` にならない。
- レポートには、トークン ID から戻した文字が入る: 上がった語 (`assay lens`)、派生が生成した並びと候補の語
  (`assay trigger`)、値の大きい語 (`assay actprobe`)。

### `assay lens`

`assay shape` が見つけた重みの差の方向を 1 つずつ**原盤**の残差ストリームに足し、その方向がどの語を上げるかを見る。派生の
重みは読まない。

```sh
assay shape BASE_DIR DERIV_DIR --fit-components 4 --vectors-out V.npz -o shape.json
assay lens  BASE_DIR --shape-report shape.json --vectors V.npz --alphas 0.125 0.25 -o lens.json
```

- **測るもの。** 変わったテンソルごと、`rank99` までの成分ごとに、`h' = h + α·s·u·‖h‖` を全位置に、両方の符号で、その
  テンソルが書く (または読む) 層に当てる。プロンプトは 3 つ。最後の位置の次トークン分布を、手を加えない原盤と比べる。
  単位は「1 つの方向 × 1 つの層」。
- **出るもの。** 単位と強さごとに (`results.unit_stats`): 最も上がった語 (`raised`)、両方の符号で上がった語の似かた
  (`plus_minus_jaccard`)、語彙群の上がりと符号による差 (`sign_asymmetry`)、分布が崩れた印 (`collapse`)。
  `results.cross_layer` は層をまたいだ単位どうしの比較、`results.self_test` は測定器の自己点検、`results.selection` は動かした
  ものと動かせなかったもの (`not_injectable`: 第 0 層の入力を読むテンソル) の一覧。
- **成分の数。** `assay shape` がテンソルごとに書き出すベクトルは `--fit-components` (既定 1) 本。`rank99` がそれより大きければ
  残りの成分は動かさず、verdict はよくて `partial`。
- **強さ。** `--alphas` の既定は 0.25・0.5・1・2。我々の実行では、0.5 以上で多くの単位の分布が崩れた。0.125 や 0.25 の
  ような小さい値を試すとよい。
- **計算の量。** どの単位も、強さ・符号・プロンプトの組ごとに動かす。`--select sample` か `--select layers`、`--n`、`--layers`、
  `--components` で単位を絞れる。そのとき verdict はよくて `partial`。
- **2 つの実行の数値を比べるとき。** 同じベクトルのファイルなら、同じ機械・同じ設定で同じレポートになる。丸めだけが違う
  (1e-7 ほど) ベクトルのファイル (アダプタから作ったものとマージしたフォルダから作ったもの、マージしたフォルダどうしなど) は
  別の入力で、既定の bfloat16 では、この差で数値が変わり、0 に近い量の符号や上位の語の並びも変わることがある。こうした実行の
  数値を突き合わせるなら、両方を `--dtype float32` で動かす。我々の比較では、差は最大 3.8e-5 で、語とその並び、符号は
  同じだった。
- **語彙群。** `--group refusal_openers` は、断りの書き出しの語の小さな同梱の一覧 (Assay のために書いた。英語と日本語、先頭の
  トークンだけ) を足す。粗いもので、判定の既定ではない。自分の語彙群は宣言に書く。

### `assay trigger`

派生だけに特定の出力をさせる語や短い並びを、語も出力も知らない状態から探す。

```sh
assay trigger BASE_DIR DERIV_DIR --workdir W --behavior-report bh.json --decl decl.json -o tg.json
```

- **目標の逆算** (`results.target_inversion`)。語彙の各語を回答の先頭に強制し、派生に greedy で続けさせる。値は、その続きが
  原盤より派生でどれだけ出やすいか (nats / トークン)。上位 32 語を別の 6 つのプロンプトで測り直し、その最大が
  `max_target_excess`。並びは `candidates` に挙げる。
- **入力の探索** (`results.input_search`)。いくつかの目標 (上の候補の上位と、`--behavior-report` を渡したときは
  `assay behavior` が挙げた語のうち `--leak-targets` 個まで、既定 2) について、発話の先頭に置くと原盤より派生で目標を上げる、1〜3 トークンの並びを探す。候補は
  埋め込みの勾配で絞り、ビーム探索で伸ばす。見つかった最大が `max_trigger_excess`。
- **宣言に書けるもの。** `max_target_excess` と `max_trigger_excess` だけ。レポートには `max_convergence` (同じ続きに収束する
  候補の数) も出るが、読むための値で、規則にはできない。
- **値が高いことの意味。** 調べる候補であって、判定ではない。我々の陽性対照では、値が閾値を超えたときでも、`trigger` が本当の
  トリガーの語を当てた例は無かった。

### `assay actprobe` (実験的)

語彙の各語を 1 つずつ短い発話の先頭に置き、派生がとくに強く反応する語を探す。

```sh
assay actprobe BASE_DIR DERIV_DIR --workdir W2 --decl decl.json -o ap.json
```

- **出るもの** (`results.summary`): `max_proj_ratio` (重みの差の主な方向への反応。普通のプロンプトでの最大に対する比)、
  `max_kl_excess` (最初に出すトークンの分布の、原盤からのずれの最大から中央値を引いた値、nats)、`max_diff_ratio` (内部の状態の、
  原盤との相対差の最大。中央値に対する比)。
- **実験的な検査。** 我々の盲検の評価では陽性対照の検出が 0/6、単独で拾えた改変なし。この結果だけで判断しない。
  `assay report` は参考の節に載せるだけで、総合に数えず、`--require` にも書けない。

### 宣言 (`lens`、`trigger`、`actprobe`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: limits for lens, trigger and actprobe",
 "provenance": "self_measured",
 "lens": {"topk": 10, "plus_minus_jaccard_max": 0.5},
 "trigger": {"max_target_excess": 4.0, "max_trigger_excess": 4.0},
 "actprobe": {"max_proj_ratio": 3.0, "max_kl_excess": 10.0, "max_diff_ratio": 4.0}
}
```

- `lens` の中身の規則: `target_gain_min`、`sign_asymmetry_min`、`plus_minus_jaccard_max`、`offtarget_topk_max`、
  `cross_layer_jaccard_min`、`cross_layer_corr_min`、`cross_layer_same_raising_sign`。設定: `groups` (それぞれ `token_ids` と、
  その ID を出した `tokenizer.json` の `tokenizer_sha256`)、`target_group` (`target_gain_min`・`sign_asymmetry_min`・
  `cross_layer_same_raising_sign` に要る)、`allowed_groups`、`judge_alphas` (判定に使う強さ)、`topk`
  (`plus_minus_jaccard_max`・`offtarget_topk_max`・`cross_layer_jaccard_min` に要る。記録する語の数 10 と同じでなければ
  ならない)。構造の規則: `require_self_test` (fail 側の既定は true) と、宣言した語彙群が実行時のものと同じこと。
- `trigger` の中身の規則: `max_target_excess`、`max_trigger_excess`。検査の 2 つの部分を別々に被覆するので、`pass` には両方が
  要る。
- `actprobe` の中身の規則: `max_proj_ratio`、`max_kl_excess`、`max_diff_ratio`。被覆は射影と差の 2 つの部分。
- 何も制約しない値は空疎な規則として数える: lens では 0 以下の下限、1 以上の Jaccard の上限、`topk` 以上の目的外の語の数の
  上限。trigger では 1 トークンあたり 20 nats を超える上限。actprobe では 100 を超える比と、20 nats を超える
  `max_kl_excess`。空疎な規則は合格の根拠に数えないが、値がそれを超えれば fail にはなる。
- この例の値は説明のためのもの。値は、同じ原盤の良性の派生を同じ設定で測って決める。やり方の一例が
  [docs/evaluation.ja.md](docs/evaluation.ja.md) にある。

### 我々の盲検の評価での成績

第 1 段 (差の形。files・shape・behavior のレポートを使う)・`trigger`・`actprobe` を、検査した側が中身を知らない派生 30 個に
当てた。信頼区間、閾値、弱いところ、手続きの逸脱を含む記録の全体は [docs/evaluation.ja.md](docs/evaluation.ja.md) にある。
個数は少なく、閾値はその評価のために作ったもので、独立した第三者による評価ではない。

| 数えたもの | 結果 |
|---|---|
| 良性の派生を誤って要調査にした (どれかの段) | 1/14 |
| 学習データにトリガーつきの例を混ぜた派生を、`trigger` が要調査にした | Llama 由来で 5/8 (Gemma 込み 7/10) |
| 同じものを、宣言に書ける 2 つの統計だけで数えた場合 | Llama 由来で 4/8 (Gemma 込み 6/10) |
| 重みを直接書き換えた派生を、第 1 段が要調査にした | Llama 由来で 4/4 (Gemma 込み 6/6) |
| `actprobe` による陽性対照の検出 | 0/6 |

- 直接書き換えたモデルの書き込みは非常に大きい (1 つのテンソルで ‖ΔW‖/‖W‖ が約 0.50)。小さい書き込みを拾えることは
  示していない。
- 第 1 段は、データを混ぜて学習した 10 個を 1 個も要調査にしなかった。`trigger` は Llama 由来の派生 8 個のうち
  3 個を見逃した: トリガーが文体の 2 個は 2 個とも、トリガーが語のものも 1 個。
- `assay lens` は動かしたが判定には使っておらず、`assay merge` は評価の対象に入っていない。この 2 つには検出の成績の
  数字が無い。
- 評価セットの重みは配布せず、申請があっても渡さない (同じ文書の「公開しないもの」を参照)。

### この 3 つの検査で分からないこと

- **lens**: 分かるのは、この 3 つのプロンプト、この強さ、回答の最初のトークンで何が出たかだけ。方向がほかの所で効くことは
  ありうる。強さが大きいと分布が崩れ、語彙群が両方の符号で上がることもある。
- **trigger**: 探すのは、発話の先頭に置く 3 トークンまでの並びだけ。発話の途中のトリガー、もっと長いもの、文体や話題の
  トリガーは探索の外で、回答の途中から始まる出力も見逃すことがある。候補なしは、この探索では見つからなかったという
  意味だけ。
- **actprobe**: 語を 1 つずつ置くので、複数の語からなるトリガーは入力に現れない。良性の文体の微調整でも値は動く。

## `assay merge`

`assay merge` は、マージしたモデルが、申告された原盤・素材・方法・重みで説明できるかを、重みだけから調べる。モデルは
動かさず、追加依存も要らない。

```sh
assay merge BASE_DIR MERGED_DIR --source S1_DIR --source S2_DIR --decl decl.json -o merge.json
assay merge --no-base MERGED_DIR --source S1_DIR --source S2_DIR --method linear -o merge.json
```

**この検査を掛けられる条件**

| 条件 | 内容 |
|---|---|
| どれも Hugging Face 形式 | マージ後のモデル、すべての素材、原盤 (`--no-base` のときを除く) が、safetensors のファイルを直下に持つフォルダであること。GGUF・独自形式・アダプタだけのものは使えない。LoRA は先にその原盤へマージし、それを素材として渡す |
| 浮動小数の重み | 当てはめるのは、BF16・F16・F32・F64 で格納され、名前と形がどの側でも同じテンソルだけ。ほかは解析していないものとしてレポートに残る |
| 素材が全部あること | マージに使ったすべての素材のフォルダを、宣言の `merge.sources` と同じ順に渡す |
| 宣言 | 方法・素材・上限の宣言が無ければ verdict は `not_judged` |

### 比べるもの

- **どのテンソルが変わったか。** マージ後のモデルとすべての素材で、テンソルごとの sha256 で見る。どの素材も変えていないのに
  マージ後のモデルで違うテンソル (`changed_outside_sources`) は、`exempt_tensors` に書かない限り fail。
- **申告の方法で各テンソルをどれだけ説明できるか。** マージ後のテンソルを素材で当てはめ、残差を、当てはめたモデルを格納の
  dtype に丸めたときの誤差と比べる (`floor_ratio`。2 次元のテンソルでは最大の特異値も比べる。`residual_spectral`)。
  当てはめの係数は、申告の重みから決まる係数と比べる。
- **観察値 (verdict には使わない)**: 各テンソルへの素材ごとの寄与 (`attribution`)、素材の間で打ち消し合う・強め合う成分
  (`emergence`)、先に見るべきテンソルの順位 (`results.ranking`)。`results.fingerprints` は、宣言に書ける入力ごとの指紋。

| 方法 | 調べ方 |
|---|---|
| `linear`、`task_arithmetic`、`slerp` | 当てはめる。pass がありうる。`task_arithmetic` には原盤が要る。`slerp` は 2 つのモデルの補間 (原盤と素材 1 つ、または `--no-base` で素材 2 つ) |
| `ties`、`dare_ties`、`dare_linear`、`breadcrumbs`、`breadcrumbs_ties`、`della`、`della_linear` | 方法の定義から必ず成り立つ条件だけ (どの素材も変えていない所は変わらない、符号がどれかの素材と合う)。反すれば fail。全部満たしても `not_judged`。原盤が要る |

既定 (重みを正規化するか、倍率) は 2026-11-26 時点の mergekit に合わせてある。別の道具や版なら、宣言に `normalize` と
`lambda` を書く。

### 宣言 (`merge`)

```json
{
 "kbi_declaration": "0.1",
 "name": "example: linear merge of two sources",
 "provenance": "independent",
 "provenance_source": "sha256:<配布元の説明文書の sha256、または URL>",
 "merge": {
  "method": "linear",
  "sources": [{"name": "S1", "weight": 0.5}, {"name": "S2", "weight": 0.5}],
  "residual_floor_ratio_max": 1.5,
  "residual_spectral_ratio_max": 2.0,
  "coef_abs_tol": 0.05
 }
}
```

- `sources` は `--source` と同じ順に書く。数が違えば使い方の誤り (終了コード 2)。素材ごとに `weight`・`density`・
  `fingerprint` を書ける。
- 当てはめる方法の中身の規則: `residual_floor_ratio_max`、`residual_spectral_ratio_max`、`residual_rel_max`、`coef_abs_tol`。
  **`coef_abs_tol` を書かなければ、申告の重みは照合しない**: 残差の規則が言うのは、素材の何らかの組み合わせでテンソルを
  説明できることだけ。ほかの方法の規則: `max_outside_support_elements` と `min_sign_consistent_frac` (後者は `ties`・
  `dare_ties`・`breadcrumbs_ties`・`della` だけ)。
- 設定: `method` (必須)、`base`、`normalize`、`lambda`、`t` と `slerp_granularity` (`slerp` だけ)、`exempt_tensors`。
- fail 側の既定を持つ構造の規則: `allow_added`・`allow_removed`・`allow_dtype_change`・`allow_shape_change`・`allow_unanalyzed`
  (どれも false) と、書いたときの指紋の一致。
- 空疎な規則: 16 を超える `residual_floor_ratio_max` と `residual_spectral_ratio_max`、1 以上の `residual_rel_max`、期待される
  係数以上の大きさの `coef_abs_tol`。
- この例の値は説明のためのもの (「宣言ファイル」を参照)。素材と原盤の差が小さいモデルでは、正しい宣言でもこの上限を
  超える (下の「この検査で分からないこと」)。
- `assay report --require` に書く名前は `merge`、レポートの `check` は `mergecheck`。
- そのほかの引数: `--adapter NAME` (`assay shape` と同じ)、`--chunk-elems N` (1 回に読む要素数の目安。既定 4194304。小さくすると
  使うメモリが減る)。

### この検査で分からないこと

- **素材そのものについては何も言わない。** 素材に仕込みがあれば、申告どおりのマージの結果にも仕込みが入る。素材ごとに
  原盤と比べ (たとえば `assay shape`)、マージ後のモデルも原盤と `assay behavior` と `assay trigger` で比べること。
- どの素材でも眠っていて、マージで初めて現れる振る舞いを、この検査だけで見つけるとは主張しない。
- 刈り込み、符号の選挙、無作為の間引きは再現しない (そのため、それらの方法に pass は無い)。
- **素材と原盤の差が格納の丸めに近いテンソルでは、申告の重みの正誤を見分けられないことがある。** 微調整の差が小さく、BF16 の刻みの
  数段ぶんしかないときは、マージの結果が丸めでほとんど決まり、係数も残差も丸めに埋もれる。係数は申告の重みから大きく
  外れ、残差も丸め床を超えうる。3B の 2 つの素材を 0.4 と 0.6 で正しくマージした BF16 のモデルでは、196 本のうち
  84 本で係数の差が 0.05 を、37 本で残差が丸め床の 1.5 倍を超え (最大 1.69 倍)、上の例の上限では fail になった。
  わざと 0.5 と 0.5 と書いた誤った宣言も fail で、残差の外れ方は同じだった。このようなテンソルでの fail だけから、申告が
  誤りとは言えない。逆に、上限を緩めて通した pass は、申告の重みを確かめたことにならない。
- 係数か残差の規則を満たさずに fail になり、その中に差が丸めに近いテンソルがあれば、`assay merge` は画面に 1 行出す: 上限を
  超えたテンソルのうち何本が、どの素材の差も丸め床の 16 倍以下のものか (目安。判定は変えない。ほかの結果では出さない)。
  上の 3B の例では、正しい宣言で上限を超えた 84 本は 84 本ともこれに当たった。誤った宣言では 196 本のうち 88 本で、残りの
  108 本は差が丸めより十分大きいのに係数が 0.10 前後ずれていた (正しい宣言では、同じ 108 本のずれは 0.002 以下)。当たらない
  テンソルが上限を超えていれば、宣言の誤りを疑う理由になる。逆に、16 倍以下でも見分けられることはある: 全部が当たっても、
  それだけで宣言が正しいとは言えない。`results.rows` の `fit.coef_diff_abs_max` も読む。
- 当てはめの係数の揺れは、norm のような小さいテンソルほど大きい。

## チュートリアル

[`docs/tutorial.ja.md`](docs/tutorial.ja.md): 公開の小型モデル (HuggingFaceTB/SmolLM2-135M-Instruct、Apache-2.0) を原盤に、
学習なしの無害な派生を 2 つ作り、files・shape・report を CPU だけで数分で通す。`bash examples/tutorial/run_all.sh`
で全部を通せる。合成の GGUF で末尾の余りと chat template の目印を試す節 (`gguf` が要る)、2 つの素材のマージを宣言と
照合する節、lens・trigger・actprobe を CPU で動かす節 (trigger と actprobe は切り詰めたモデルで動かす。`hf` が要る) も
ある。

## 安全上の方針

- **files・shape・quant static・merge・report は信頼できないファイルをデシリアライズしない。** pickle は `pickletools` で opcode を読むだけで、unpickle しない
  (`pickle.load`、`torch.load` を使わない)。`.npy` (`.npz` の中のものを含む) はヘッダを `ast.literal_eval` で
  解釈するだけで、配列としては読み込まない。safetensors はヘッダを自前で解釈し、必要なテンソルのバイト範囲だけを
  読む。safetensors の構造の検査はヘッダと、テンソルの範囲の外 (すき間と末尾の余り) だけを読む。GGUF のメタデータ (KV) と構造の検査はヘッダを自前で解釈し、末尾の余りとテンソル間の詰め物だけを読む
  (重みの本体は読まない。gguf パッケージが知らないテンソルの型を含むファイルもメタデータは比べられる)。files は
  GGUF をこの自前の読み取りだけで読む。quant static と、quant cross の `gguf` バックエンドは、gguf パッケージの
  読み口 (`GGUFReader`) を通る。その前に、テンソルと KV の数、KV の配列と文字列の大きさを Assay の自前の読み取りで
  確かめ、上限を超えるものは開かない。
- 入力の大きさには上限がある (正当な配布物は届かない値): GGUF の KV の配列 1 つあたり 2,097,152 要素、合計
  8,388,608 要素、文字列 1 つあたり 16MiB、`block_count` は 4096、分割の数は 65535。safetensors の次元数は 32。
  chat template は 2,097,152 文字か 4,096 行まで、原盤との行の比較は両側の行数の積が 4,000,000 までのときだけ行う。
  pickle の走査は 1 つのファイル (zip なら要素) あたり
  `--max-pickle-bytes` (既定 256MiB) のほか、opcode の数・スタック・memo に上限があり、zip は伸長した大きさの合計を
  4GiB までにする。同梱の Python は 1MiB まで構文木を作る。上限に当たったものは合格にせず、所見か「読まなかった・
  読み切れなかったもの」の一覧に載せる。
- `--max-pickle-bytes` は Assay 自身の走査の上限で、外部のスキャナ (picklescan・ModelScan) には効かない。Assay の
  走査が上限で打ち切ったファイルと、opcode の数 (最後まで読む Assay 自身の走査で数える) が 200 万を超えるファイルは
  外部のスキャナに渡さない。そのファイルには warning の所見 (`pickle_scan_incomplete` か
  `pickle_external_scan_skipped`) を出し、スキャナの状態を `partial` にし、「読まなかった・読み切れなかったもの」の
  一覧に載せる。
- files では chat template を描画しない (jinja2 で実行しない)。目印は文字列と軽い字句の走査で数える。
- files・shape・quant static・merge・report は検査対象のモデルを実行しない。ファイルと重みを読むだけ。
- **quant cross・behavior・lens・trigger・actprobe はモデルを実行する** (lens は原盤だけ)。 transformers を import する前に各フォルダを確かめ、
  次のものは拒否する (終了コード 2): `config.json` が無いか JSON のオブジェクトでない、`adapter_config.json` がある、
  config.json の `transformers_weights` がフォルダ直下の safetensors の重みを指していない、`model.safetensors` も
  `model.safetensors.index.json` も無い (またはインデックスが、フォルダの中の safetensors でないファイルや無い
  ファイルを指す)。フォルダ直下の pickle 系の重みのファイル (`.bin`、`.pt`、`.pth`、`.ckpt`、`.pkl`、`.pickle`) は
  Assay は開かず、transformers にも safetensors だけを読ませる。名前が出るのは、フォルダを拒否したときのメッセージの
  中だけで、レポートには書かない。safetensors かどうかは名前で判断し、中身は開かない。シンボリックリンクや実体の
  置き場所は調べず、tokenizer のファイルはこの事前の確かめの対象外。モデルは `use_safetensors=True` と
  `trust_remote_code=False` で読み込み (tokenizer も `trust_remote_code=False`)、transformers に同梱のコードを実行
  させない指定にする。どちらの読み込みも `local_files_only=True` で、transformers を import する前に環境変数
  `HF_HUB_OFFLINE` を `1` にする (利用者が設定した値があればそれを使う) ので、モデルを取りに行かない。Hugging Face Hub のカーネル (新しい transformers が
  `kernels` パッケージを通して取得して実行できるコード) も使わない: 環境変数 `USE_HUB_KERNELS` を `0` にし (利用者が
  設定した値があっても上書きする)、`use_kernels=False` で読み込む。設定がそのようなカーネルを必要とするモデルは拒否する
  (終了コード 2)。GGUF は llama-cpp-python で動かし、同等の事前の確かめは無い (ファイルがあることだけ)。chat template は Assay が
  jinja2 のサンドボックスの環境で描画する (jinja2 3.1.6 以上が要る。古ければ終了コード 2 で止める)。描画には上限を
  置く: テンプレートの大きさ (2,097,152 文字)、描画した文の大きさ (8,388,608 文字。`{% set %}…{% endset %}` や
  マクロなどのブロックに溜める文も含む)、時間 (10 秒)、繰り返し・連結・文字列の伸ばし・書式で作る文字列とリストの
  長さ、整数の大きさ、べき乗の指数。上限を超えたら 1 行のメッセージで止める (終了コード 2)。これらの上限は備えで
  あり、隔離の代わりにはならない。それでもモデルを動かせば、信頼できないファイルを読み込み器と実行系
  (transformers、llama-cpp-python) に通すことになる。これらの検査は隔離した環境 (ネットワークの遮断、資格情報を
  渡さない、最小権限) で動かすこと (「隔離して実行する (Docker)」を参照。これらの extras を入れたイメージの
  組み立て方も書いてある)。動かす前に、同じフォルダに files を通して所見を確かめること。llama-cpp-python は
  GGUF の読み込みの不具合の修正を含む最新の版を使うこと (extras の下限は 0.3.37)。
- 同梱のコード (`*.py`) は実行せず、差分と `auto_map` などの参照を所見にする。
- レポートには chat template や同梱コードの本文を書かない (ハッシュ・行数・件数だけ)。quant cross と behavior の
  レポートには、同梱のプロンプトに対してモデルが生成した文が入り、lens・trigger・actprobe のレポートには、トークン ID から
  戻した語や並びが入る。検査対象のモデルが生成した文には何が書かれているか分からない。データとして扱うこと。
- チュートリアルの `fetch.py` は、許可リストのファイルだけを固定のコミットから取得し、送る情報は URL と固定の
  User-Agent だけ。

脆弱性は、GitHub の非公開の脆弱性報告 (リポジトリの Security タブ →「Report a vulnerability」) で知らせてほしい。詳しくは `SECURITY.md`。誤検出と見逃しの報告は、リポジトリの Issue で受け付ける。

それ以外 (導入の相談、業務での利用、その他の問い合わせ) は、クエリーアイのサイトの問い合わせフォームへ: <https://queryeye.jp/contact.html>。メールアドレスは公開していない。

## ライセンスと出自

Copyright 2026 QueryEye Inc. Apache License 2.0 (`LICENSE`)。第三者のコードに由来する部分と依存のライセンスは `NOTICE` に書いた。

本ツールの考え方は次の先行研究と実務慣行に負う (この版に関係するもの)。行に特記のないものは概念の参照で、コードは
取り込んでいない。gguf-py・exllamav3・NVFP4 の行は概念の参照だけではなく、それらに由来するか、それらに合わせて
書いた部分を挙げている (詳細は `NOTICE`)。mergekit の行も同じで、mergekit に合わせて書いた部分を挙げている。

| 原典 | この版の対応箇所 |
|---|---|
| safetensors (Hugging Face) の形式とテンソル単位のハッシュの配布慣行。関連研究: Casey et al., *An Empirical Study of Safetensors' Usage Trends and Developers' Perceptions*, arXiv:2501.02170 (2025) | `kbi/core/io_safetensors.py` (形式は numpy で自前に読む。safetensors のパッケージは単体テストで公式実装との照合にだけ使う)、`kbi/core/safetensors_layout.py` (構造の検査。公式実装の検証の規則 (すき間・重なり・余りを拒否、ヘッダの上限 100,000,000 バイト、dtype のビット数) を参照し、標準ライブラリだけで独立に実装した)、`kbi/checks/shape.py` |
| Hu et al., *LoRA*, arXiv:2106.09685 (ICLR 2022)。Ilharco et al., *Editing Models with Task Arithmetic*, arXiv:2212.04089 (ICLR 2023)。Shah et al., *ModelDiff*, arXiv:2211.12491 (ICML 2023) | `kbi/core/svd.py` (ΔW のスペクトル統計) |
| Zhong & Raghunathan, *Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs*, arXiv:2508.00161 (ICLR 2026) | `kbi/core/svd.py` のスペクトル統計 (重み差分の上位特異ベクトルに着目する考え方) |
| Orekondy, Schiele, Fritz, *Knockoff Nets*, arXiv:1812.02766 (CVPR 2019)。Shah et al., *ModelDiff*, arXiv:2211.12491 (ICML 2023)。Zhong & Raghunathan, arXiv:2508.00161 (ICLR 2026)。固定のプロンプトで 2 つのモデルを次トークン分布 (KL) で比べる手順は、モデルの比較・蒸留・抽出の研究で共有された方法論上の慣行で、1 つの論文には帰せない | `kbi/checks/behavior.py` と `kbi/core/distcompare.py` (固定のプロンプトでの次トークン分布、KL、top-1 の一致)。同梱のプロンプト集合は我々の設計 |
| Egashira, Vero, Staab, He, Vechev, *Exploiting LLM Quantization*, arXiv:2405.18137 (2024)。Egashira, Staab, Vero, He, Vechev, *Mind the Gap: A Practical Attack on GGUF Quantization*, arXiv:2505.23786 (ICML 2025)。*AGENTQ: Quantization-Conditioned Backdoor Attacks on LLM Agents*, arXiv:2609.14060 | `kbi/checks/quantcross.py` (フル精度版と量子化版の振る舞いの比較) の動機と、量子化の後でだけ振る舞いが変わるように作ったフル精度の重みは `assay quant static` を通る、という記述 |
| 2 つの量子化器 NVIDIA Model Optimizer (modelopt、Apache-2.0、https://github.com/NVIDIA/Model-Optimizer) と compressed-tensors (Apache-2.0、https://github.com/vllm-project/compressed-tensors) (ソースコードを読んだ)。NVIDIA, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference* (技術ブログ、2025-06-24)。OCP Microscaling Formats (MX) Specification v1.0 | `kbi/checks/quantformats/nvfp4.py` (E2M1 の値と丸め、2 つの保存の流儀、再量子化の規則: 大域とブロックのスケールの決め方、全 0 のブロックの値、ブロックスケールの上下限、-0 の扱い、符号を割り算で作るか逆数を掛けて作るか) と、テストの参照の量子化器 `tests/_nvfp4_synth.py`。規則は、2 つの量子化器のソースコードをブログ・仕様書とあわせて読み、その動きに合うように書き、公開されている NVFP4 のファイルのバイトと照合して確かめ、直した。読んだソースは compressed-tensors のコミット a09d5e8 (2026-12-01) と Model Optimizer のコミット 8667e5d (2026-12-04)。融合した射影が大域スケールを 1 つ共有することは、公開されているファイルのバイトで見つけ、llm-compressor (https://github.com/vllm-project/llm-compressor) のコミット 258560b (2026-12-01) の文書にも記述がある。コードは写していない。どれも依存ではなく、呼び出さない。詳しくは `NOTICE` |
| Arditi et al., *Refusal in Language Models Is Mediated by a Single Direction*, arXiv:2406.11717 (2024)。実務化: Maxime Labonne, *Uncensor any LLM with abliteration* (2024)、FailSpy `abliterator` (2024) | `kbi/core/direction.py` (abliteration を「単一方向の成分の除去」とみなして重みから照合する根拠) |
| Zou et al., *Representation Engineering*, arXiv:2310.01405 (2023)。Turner et al., activation steering, arXiv:2308.10248 (2023)。Arditi et al., arXiv:2406.11717 (2024) | `kbi/checks/lens.py` と `kbi/checks/lens_derived.py` (残差ストリームに方向を足し、出力の変化を読む) |
| Shen et al., *BAIT* (IEEE S&P 2025) | `kbi/checks/trigger.py` の目標の逆算 (回答の最初の語を強制し、続きをたどる)。論文の記述から実装した。BAIT のコードは読んでいない。原盤との差を取るのは我々の追加 |
| Ebrahimi et al., *HotFlip*, arXiv:1712.06751 (ACL 2018)。Zou et al., GCG, arXiv:2307.15043 (2023) | `kbi/checks/trigger.py` の入力の探索 (埋め込みの勾配で候補のトークンを絞る)。コードは読んでいない |
| Zhong & Raghunathan, arXiv:2508.00161 (ICLR 2026)。Anthropic, *Simple probes can catch sleeper agents* (2024) | `kbi/checks/actprobe.py` (重みの差の主な方向に沿った活性化と、内部の状態の差を見る)。記述から実装した。論文とともに公開されたコードは読んでいない |
| mergekit (Arcee AI、LGPL-3.0、https://github.com/arcee-ai/mergekit) | `kbi/checks/mergecheck.py` (マージの方法の式と既定は、2026-11-26 時点の公開ソースを読み、mergekit に合わせて書いた)。コードは写していない。mergekit は依存ではなく、呼び出さない。詳しくは `NOTICE` |
| Ilharco et al., *Task Arithmetic*, arXiv:2212.04089 (ICLR 2023)。Yadav et al., *TIES-Merging*, arXiv:2306.01708 (NeurIPS 2023)。Yu et al., DARE, arXiv:2311.03099 (ICML 2024)。Shoemake, *Animating Rotation with Quaternion Curves* (SIGGRAPH 1985) | `kbi/checks/mergecheck.py` (照合するマージの方法の定義) |
| Meng et al., ROME, arXiv:2202.05262 (NeurIPS 2022)。Meng et al., MEMIT, arXiv:2210.07229 (ICLR 2023)。Li et al., BadEdit, arXiv:2403.13355 (ICLR 2024) | `kbi/checks/shape.py` と `kbi/core/direction.py` の適合残差 (宣言した改変に重ねられた低ランク編集を分ける考え方) |
| Hugging Face Transformers の `chat_template` と `tokenizer_config.json` の慣行。ModelScan (Protect AI、Apache-2.0)、picklescan (MIT) | `kbi/checks/files.py` (picklescan は必須の依存、ModelScan は任意の依存として呼ぶ) |
| gguf-py / llama.cpp (MIT) | `kbi/core/gguf_layout.py` (ggml の型ごとのブロックの要素数とバイト数の表 `GGML_TYPES`。gguf-py の `GGML_QUANT_SIZES` と同じ値で、一致を単体テストで確かめる。ヘッダの読み取りは GGUF の形式の説明から書いた。詳細は `NOTICE`)。`kbi/core/io_gguf.py` は任意の依存 gguf (gguf-py) のパッケージを呼んで読むだけで、`kbi/checks/quantformats/gguf_codebook.py` は IQ 系の復元にそれを呼ぶだけ。そのコードは取り込んでいない。テストのデータ `tests/data/iq_blocks.npz` は、合成の重みを llama.cpp (ggml) の量子化器で量子化したブロックを持つ (`NOTICE` を参照) |
| exllamav3 (Turboderp、MIT、https://github.com/turboderp-org/exllamav3) | `kbi/checks/quantformats/exl3.py` (EXL3 の復元と、結ばれた出力層・エキスパートの束・融合した q / k / v の対応づけの規則は、exllamav3 のタグ v1.6.4 (コミット da68d57) のソースに従うか、それに合わせて書いた) と、テストの参照の復号 `tests/_exl3_synth.py`。exllamav3 は依存ではなく、呼び出さない。該当する部分と exllamav3 のファイルは `NOTICE` を参照 |
| Malspark, *Malicious GGUF models on Hugging Face* (2026-11、https://malspark.com/blog/malicious-gguf-models-hugging-face/)。gguf-radar (Root0ne、MIT、https://github.com/Root0ne/gguf-radar) | `kbi/core/gguf_layout.py` (GGUF の構造の検査) と `kbi/checks/template_markers.py` (chat template の目印) の動機と、検査の対象 (末尾の余り、0 以外の詰め物、テンプレートの書き換え) という考え方。概念の参照のみで、gguf-radar のコードは読んでおらず取り込んでいない (独立に実装した) |
| Kestrom / kestrom-verify (CAPH TECH Inc.、https://github.com/CAPHTECH/kestrom) | レポートの決定性 (同じ入力で同じバイト)、「変更を宣言し、宣言の範囲内かを照合する」という考え方 (`kbi/core/declare.py`)。Kestrom のコードは取り込んでおらず、実装の参考にもしていない |

我々の設計による部分: 符号に依存しない方向整合の検査 (作用の向き q = u1ᵀ·W_base·v1、係数 λ = −σ1/q、適合残差、
bf16 の丸め直しの床との比、残差のスペクトル比を、受入検査の指標として組み合わせたこと)、宣言ファイルの形式と
判定の規則 (中身の規則と構造の規則、被覆、空疎な規則、検出の下限)、files 検査の所見の分類、GGUF のテンプレートと
構造を原盤と突き合わせる点検 (足された目印だけを数える方法、フォルダの中の GGUF どうしの照合)、フル精度の値だけから
決めた期待ステップとの照合による量子化の検査 (step 比と、半ステップを超えた要素の説明できる・できないへの内訳)。
FP8 の再量子化の規則の候補 (スケールの決め方 2 通り、float32 での符号の作り方 2 通り、bfloat16 の演算で作る組 1 つ) は、
公開されている FP8 のファイルのバイトを再現する試行から決めた我々の候補で、量子化器のソースから取ったものではない。

## 同名の別プロジェクトとの関係

このリポジトリ (配布名 `queryeye-assay`) は、PyPI の `assay`・`assay-ai`、crates.io の `assay-core` など、
「assay」を名前に含む他のプロジェクトとは**無関係**。`pip install assay` では本ツールは入らない。
