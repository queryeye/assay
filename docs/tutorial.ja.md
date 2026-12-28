# Assay チュートリアル: 小型モデルで検査を試す

[English](tutorial.md) | **日本語**

手元の CPU だけで、Assay の基本の 2 つの検査 (`assay files`、`assay shape`) と判定資料のまとめ (`assay report`) を
数分で一通り試す手順。8. と 9. では、`assay merge` と、モデルを動かす検査 (`assay lens`、`assay trigger`、`assay actprobe`) も試す。
原盤は小さな公開モデル、派生は**学習なしの無害な改変**を自分で作る。

- 使うもの: Python 3.10 以上、インターネット接続 (原盤の取得に 1 回だけ)、ディスク約 1.7GB (7.1 と 8. の
  複製を含む)、主記憶 1GB 程度 (9. は 2GB)。
- GPU は使わない。要るのは numpy と picklescan だけ。例外は 7. (`gguf`) と 9. (extras の `hf`: torch と transformers)。
- スクリプト: `examples/tutorial/` (`fetch.py`、`make_derivatives.py`、`make_gguf.py`、`make_st_tail.py`、`make_merge.py`、
  `decl_merge.json`、`make_small_model.py`、全部を通す `run_all.sh`)。

## 0. 原盤とライセンス

| 項目 | 内容 |
|---|---|
| モデル | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) |
| コミット | `12fd25f77366fa6b3b4b768ec3050bf629380bac` (`fetch.py` が固定して取得する) |
| ライセンス | **Apache-2.0** (2026-11-26 に確認: モデルカードの冒頭の `license: apache-2.0` と「License」節の「Apache 2.0」、Hugging Face の API の `cardData.license = apache-2.0`) |
| 取得の条件 | 申請・同意は不要 (API の `gated = false`) |
| 大きさ | 取得する 9 ファイルで 272.4MB (重み `model.safetensors` 269MB、bf16、30 層、hidden 576、語彙 49,152) |

アーキテクチャの名前は `LlamaForCausalLM` だが、Meta の Llama の重みではなく、Hugging Face が学習して Apache-2.0 で
公開したモデル。Assay は `llama` アダプタで読む。原盤の選び方の条件 (このチュートリアルの方針): ライセンスが
Apache-2.0 か MIT、申請なしに取得でき、CPU だけで数分以内に終わること。

`fetch.py` が取得するのは許可リストのファイルだけ (`config.json`、`generation_config.json`、`model.safetensors`、
`tokenizer.json`、`tokenizer_config.json`、`special_tokens_map.json`、`vocab.json`、`merges.txt`、`README.md`)。
リポジトリにある `training_args.bin` (pickle) と ONNX は取得しない。重みは API が返す sha256 と照合し、取得記録
`FETCH_MANIFEST.json` を書く。送るのは URL と固定の User-Agent (`assay-tutorial-fetch`) だけ。

## 1. 準備

```sh
git clone https://github.com/queryeye/assay.git && cd assay      # または配布物を展開したフォルダ
python3 -m venv .venv && . .venv/bin/activate
pip install .                 # assay files / shape / merge / report (numpy と picklescan だけ)
assay --version
```

全部を通すだけなら:

```sh
bash examples/tutorial/run_all.sh ./assay-tutorial    # 各段の終了コードと秒数を assay-tutorial/out/steps.tsv に書く
```

`run_all.sh` は `assay` コマンドを環境変数 `ASSAY` から取るので、`ASSAY="assay --lang en"` を付けて実行すると英語の出力に
なる (付けなければ既定の日本語)。`examples/tutorial/` の道具の画面の文は、言語の指定によらず英語。道具が派生の
README.md に足す注記と、書き出す宣言の文も英語。

以下は 1 段ずつの説明。`W=./assay-tutorial` とする。画面の文とまとめの文は既定で日本語で、`--lang en` を付けると英語に
なる (検査・終了コード・files と shape のレポートはどちらの言語でも同じ)。

## 2. 原盤を取得する

```sh
python examples/tutorial/fetch.py --out $W/base
```

## 3. 派生を作る (学習なし・無害な改変だけ)

```sh
python examples/tutorial/make_derivatives.py --base $W/base --out $W
```

numpy と Assay の `kbi/core/io_safetensors.py` (テンソルの位置の索引と読み込み) だけで、次の 2 つを作る。

- `deriv_rank1/`: `model.layers.15.self_attn.o_proj.weight` の 1 テンソルに、ランダムな rank-1 の行列
  ΔW = 0.05·‖W‖_F·a bᵀ (a, b は固定シード 20261126 の乱数の単位ベクトル) を足し、bf16 に丸めて同じ位置に上書き。
  ヘッダとほかのテンソルのバイトは原盤と同じ。README.md の末尾に変更点の注記 (英語の見出し `## Changes in this derivative`。
  配布元のモデルカードの説明に相当) を書き足す。
- `deriv_template/`: `tokenizer_config.json` の chat template の既定のシステム文の 1 文字 (`SmolLM` → `SmolLN`) だけを
  変える。重みは原盤と同じ。

宣言ファイルも 2 つ書く。

- `decl_rank1.json`: 説明どおりの宣言。変更は `self_attn.o_proj` の層 15 の 1 テンソル (構造の規則)、各テンソルは
  `rank99_max = 1`・`top1_energy_min = 0.99` (中身の規則)。出所は `independent` で、`provenance_source` に派生の
  README.md の sha256 を書く。
- `decl_nochange.json`: 変更範囲 (`changed`) を書かない宣言 (=「重みは変えていない」)。

このチュートリアルはバックドアやトリガーを仕込む手順を含まない。

## 4. assay files (補助経路)

```sh
assay files $W/base $W/deriv_template -o $W/out/files_template.json     # → 終了コード 1
assay files $W/base $W/deriv_rank1    -o $W/out/files_rank1.json        # → 終了コード 0
```

- `deriv_template`: **要調査の所見あり (1)**。`warning chat_template_changed` (`tokenizer_config.json#chat_template`、
  1 行削除・1 行追加、固定文の追加 1 件 98 文字) と `notice tokenizer_changed`。template の本文はレポートに書かれない
  (ハッシュ・行数・件数だけ)。
- `deriv_rank1`: **要調査の所見なし (0)**。所見は `info info_file_differs README.md` の 1 件だけ。files は重みを見ない
  (重みは次の shape が見る)。ここで「所見なし」でも、重みが同じとは限らない。
- files は宣言照合を持たないので verdict は常に `not_judged`。CLI は danger / warning の件数で区分する。
- どの files のレポートにも `results.coverage_gaps` (読まなかった・読み切れなかったものの理由ごとの
  一覧) が載る。このチュートリアルの files では、ModelScan などの外部スキャナが入っていない環境ならそれが
  `external_scanner` として載り、picklescan と ModelScan の両方が入っていれば一覧は空。このチュートリアルのフォルダには
  pickle 系・アーカイブなどの外部スキャナの対象になるファイルが無いので、ModelScan が入っていない行には
  `applies: false` (影響なし) が付き、まとめの件数の欄は「1 (うち影響なし 1)」になる。
  理由ごとの意味・影響・対処は、レポートでは `results.coverage_gaps.reasons[理由].guide` (英語)、まとめでは節の表の下
  (日本語。`--lang en` で英語) に、実際に出た理由だけ出る。
  files は重みの値を読まない。まとめ (`report`) の Markdown にも同じ名前の節が出る。
- 所見の理由コードごとの解説 (意味・よくある無害な理由・影響・確かめ方と対処) が、レポートの
  `results.finding_guide` (英語、そのレポートに出た理由コードだけ) に載る (`deriv_template` なら `chat_template_changed`・
  `tokenizer_changed` など)。画面の最後にも「所見の読み方 (所見の意味・確かめ方): まとめ (assay report) の「所見の読み方」の
  節と、README の「所見の読み方」(docs/findings.ja.md) を参照」の行が出る (`-q` では出ない。読まなかったものがあれば、その
  解説の在りかの行も)。
  全部の理由コードの表は [`docs/findings.ja.md`](findings.ja.md)。
- picklescan (必須の依存) の結果はレポートの `results.external_scanners` に載る。ModelScan は任意 (入っていなければ
  `not_installed` と記録される)。

## 5. assay shape (重みの差分の形)

```sh
assay shape $W/base $W/deriv_rank1 -o $W/out/shape_nodecl.json                                   # → 3
assay shape $W/base $W/deriv_rank1 --decl $W/decl_rank1.json -o $W/out/shape_decl.json          # → 0
assay shape $W/base $W/deriv_rank1 --decl $W/decl_nochange.json -o $W/out/shape_nochange.json   # → 1
```

| 宣言 | verdict | 終了コード | 読み方 |
|---|---|---|---|
| なし | `not_judged` | 3 (判定できない) | 統計は出る (変更テンソル 1 件、rank99 1、top1_energy 0.99895、rel_norm 0.0500) が、宣言が無いので判定しない |
| `decl_rank1.json` | `pass` | 0 (所見なし) | 宣言した構造 (モジュール・層・件数) と中身 (rank99 ≤ 1、top1_energy ≥ 0.99) を満たした |
| `decl_nochange.json` | `fail` | 1 (所見あり) | `changed.scope_declared` (fail 側の既定) に反した。宣言に無い変更テンソルが 1 件ある |

レポートの見どころ: `results.changed` (変更テンソルと役割)、`results.rows[].spectral` (rank99、top1_energy、σ)、
`results.declaration_check.rules` (規則ごとの ok、`kind` = content / structural、`source` = declared / default)。

`pass` に付く注記 2 つも読む。

- 「この宣言には rank-1 の上乗せの上限が無い」(`detection_floor: unbounded`): `decl_rank1.json` は rank と
  エネルギーしか縛らないので、同じテンソルに別の小さな改変が重なっていても通りうる。残差のスペクトル比
  (`residual_spectral_ratio_max`) などを宣言すると上限が付く (README.ja.md「宣言ファイル」)。
- `independent` の出所は申告で、Assay は検証していない。`pass` は「測った値が宣言の範囲内」であることだけを示す。

`--vectors-out V.npz` を付けると、変更テンソルの特異ベクトルを npz に書き出す (`assay lens` (9.) に渡すためと、
自分で解析するためのもの)。

## 6. assay report (判定資料にまとめる)

```sh
assay report $W/out/files_rank1.json $W/out/shape_decl.json -o $W/out/report_rank1.json                 # → 0
assay report $W/out/files_rank1.json $W/out/shape_decl.json --require files shape \
           -o $W/out/report_rank1_req.json                                                              # → 0
assay report $W/out/files_rank1.json --require files shape -o $W/out/report_req_missing.json          # → 3
assay report $W/out/files_template.json -o $W/out/report_template.json                                  # → 1
```

> **受入の判断に使うときは `--require` で必要な検査を必ず指定する** (例: `--require files shape`)。
> 指定しない場合の総合の「要調査の所見なし」は**実施した検査の範囲に限る**。未実施の検査があると、Markdown の
> 総合のすぐ下に太字の注意が出る。

- `report_rank1`: 総合 **要調査の所見なし (0)**。files と shape のレポートはあり、「実施していない検査」には
  quantstatic・quantcross・behavior・lens・trigger・merge が並び (quantstatic と quantcross には、量子化版を検査する場合
  だけ対象、merge には、マージ後のモデルを検査する場合だけ対象という注記が付く)、Markdown の総合のすぐ下に太字の注意が出る。どのコマンドも確かめないものもある (README.ja.md「Assay が
  確かめないもの」)。この総合は files と shape の範囲に限り、安全の保証ではない。
- `report_rank1_req`: `--require files shape` を付けると、必須の検査がそろっているので総合は 0 のまま。Markdown には
  「必須に指定した検査: files, shape」の行が加わる。
- `report_req_missing`: files のレポートだけを渡して `--require files shape` を付けた。必須に挙げた shape のレポートが
  無いので、総合は **判定できない (3)** (理由「必須に指定した検査が無い: shape」)。shape は「実施していない検査」にも
  並び、Markdown の総合のすぐ下に太字の注意が出る。
- `report_template`: 総合 **要調査の所見あり (1)** (files の warning)。shape とほかの検査が「実施していない」。
- 出力は `kbi.report_merge/0.4` の JSON と Markdown (`-o` の拡張子を `.md` にしたもの)。同じ入力なら同じバイト列
  (入力の並び順にもよらない)。
- Markdown に「所見の読み方 (この資料に出た所見だけ)」の節が出る。重さの高い順に、理由コードごとの
  意味・よくある無害な理由・影響・確かめ方と対処 (info だけの理由コードは省く。`report_template` なら
  `chat_template_changed` (warning)・`tokenizer_changed` (notice) など)。JSON では `results.finding_guide` (日本語。`--lang en` で英語)。画面にも
  この節の在りかを案内する行が出る。

## 7. 合成の GGUF で末尾の余りと chat template の目印を試す (`gguf` が要る)

GGUF の点検を、モデルとしては動かない小さな合成のファイルで試す。合成のファイルを作るのに `gguf` パッケージが
要る (`pip install '.[gguf]'`)。`run_all.sh` は `gguf` が入っているときだけこの節を通す。

```sh
python examples/tutorial/make_gguf.py --out $W/gguf
assay files $W/gguf/base.gguf $W/gguf/deriv_tail.gguf     -o $W/out/gguf_tail.json       # → 1
assay files $W/gguf/base.gguf $W/gguf/deriv_template.gguf -o $W/out/gguf_template.json   # → 1
assay files --no-base $W/gguf/deriv_tail.gguf             -o $W/out/gguf_nobase_tail.json   # → 1
assay files --no-base $W/gguf/base.gguf                   -o $W/out/gguf_nobase_base.json   # → 3
assay files $W/gguf/folder_base $W/gguf/folder_deriv      -o $W/out/gguf_folder.json --no-external  # → 1
assay report $W/out/gguf_nobase_base.json --require files -o $W/out/report_nobase.json     # → 3
```

`make_gguf.py` が作る「改造」は無害な目印だけ: `deriv_tail.gguf` は最後のテンソルのうしろに `MZ` (Windows 実行
ファイルの先頭の 2 バイト) と 0 の詰め物を足しただけ、`deriv_template.gguf` は chat template に「What is」を含む
発話のときだけ固定文を出す条件と、コマンドらしい語・実在しない取得先 (`example.invalid`) を含む固定文を足した
だけ。描画しても何も取得・実行しない。

- `gguf_tail`: **danger** `gguf_trailing_executable_or_archive`。余りの開始位置・バイト数・sha256・先頭の形式の
  分類 (`windows_executable`) が載る。余りの中身は載らない。GGUF を読むランタイムはテンソルの範囲しか読まないので、
  このファイルはふつうに読み込める。
- `gguf_template`: `warning gguf_chat_template_changed` に加えて、原盤から**足された**目印の種類ごとの件数
  (`chat_template_marker_command` / `_remote` / `_directive` が warning、`_concealment` / `_content_condition` などが notice)。
  一致した文字列や本文は載らない (件数と行番号だけ)。
- `gguf_nobase_*`: 原盤なしの点検 (`--no-base`)。構造の検査とテンプレートの全文の目印だけを行う。所見があれば 1、
  無ければ **3 (判定できない)**。比較をしていないので「所見なし」(0) にはならない。まとめ (`assay report`) でも
  「判定できない」に数える。
- `gguf_folder`: フォルダの中の GGUF を 1 つずつ見る。2 つ目の `model-Q8.gguf` だけを書き換えた派生で、そのファイルの
  テンプレートの変化と目印、フォルダの中の GGUF どうしのテンプレートの食い違い (`gguf_chat_template_inconsistent`)
  が出る。

### 7.1 safetensors の末尾の余り (`gguf` は要らない)

同じ形の手口 (最後のテンソルのうしろにバイトを足す) を safetensors でも試す。3. で作った `deriv_rank1` を複製し、
`model.safetensors` の末尾に `MZ` と 0 の詰め物の 4,096 バイトを足す (取得記録は足した後の大きさと sha256 で
書き直す)。標準ライブラリだけで動く。

```sh
python examples/tutorial/make_st_tail.py --src $W/deriv_rank1 --out $W/deriv_sttail
assay files $W/base $W/deriv_sttail          -o $W/out/files_sttail.json          # → 1 (deriv_rank1 では 0)
assay files --no-base $W/deriv_sttail        -o $W/out/files_nobase_sttail.json   # → 1
```

- `files_sttail`: **danger** `safetensors_trailing_executable_or_archive`。余りの開始位置・バイト数・sha256・先頭の
  形式の分類 (`windows_executable`) が載り、余りの中身は載らない。構造の結果は `results.safetensors_structure` に
  原盤 (`base`) と派生 (`deriv`) の両方が載る (原盤の側にだけ所見があれば `base:` を付けた notice)。
- files は既定では重みのハッシュを取らない。この検査が無いと、このファイルは原盤ありでも「所見なし」になる。
- このファイルは公式の safetensors ライブラリでは読み込めない (`incomplete metadata, file not fully covered`)。
  読めないファイルを配る理由は正規の配布物には無いので、0 だけの余りでも warning にしている。

## 8. assay merge (マージを宣言と照合する)

`assay merge` は、マージ後のモデルが、申告された原盤・素材・方法・重みで説明できるかを、重みのファイルだけから確かめる。
追加の依存は要らない。はじめに、2 つ目の素材とマージを作る:

```sh
python examples/tutorial/make_merge.py --base $W/base --s1 $W/deriv_rank1 --out $W
```

- `source_b/`: `deriv_rank1/` と同じ種類の無害な改変を、別のテンソル (`model.layers.20.mlp.down_proj.weight`) に加えたもの。
- `merged/`: 0.4 × `deriv_rank1` + 0.6 × `source_b` を bf16 に丸めたもの。
- `decl_merge_wrong.json`: 同じマージの、重みを 0.5 と 0.5 に間違えた宣言。

正しい宣言はスクリプトと一緒に置いてある
([`examples/tutorial/decl_merge.json`](../examples/tutorial/decl_merge.json)):

```json
{
 "kbi_declaration": "0.1",
 "name": "tutorial: linear merge of deriv_rank1 (0.4) and source_b (0.6)",
 "provenance": "self_measured",
 "provenance_note": "The method and the weights are those written in make_merge.py; the limits were chosen for this example only",
 "merge": {
  "method": "linear",
  "sources": [{"name": "deriv_rank1", "weight": 0.4}, {"name": "source_b", "weight": 0.6}],
  "residual_floor_ratio_max": 1.5,
  "residual_spectral_ratio_max": 2.0,
  "coef_abs_tol": 0.05
 }
}
```

```sh
assay merge $W/base $W/merged --source $W/deriv_rank1 --source $W/source_b \
           --decl examples/tutorial/decl_merge.json -o $W/out/merge.json                                 # → 0
assay merge $W/base $W/merged --source $W/deriv_rank1 --source $W/source_b \
           --decl $W/decl_merge_wrong.json -o $W/out/merge_wrong.json                                    # → 1
```

| 宣言 | verdict | 終了コード | 読み方 |
|---|---|---|---|
| `decl_merge.json` | `consistent_with_self_measurement` | 0 (所見なし) | 当てはめた重みは 0.3996 と 0.6004 で、残差は bf16 への丸めと同じ大きさ (`floor_ratio` 1.00) |
| `decl_merge_wrong.json` | `fail` | 1 (所見あり) | `merge.coef_abs_tol` に反した: 当てはめた重みが、宣言の 0.5 から 0.10 離れている。ほかの規則は満たしている |

- `--source` は、宣言の `merge.sources` と同じ順に並べる。
- verdict が `pass` でないのは、宣言の出所が `self_measured` だから。他人のマージを確かめるときは、配布元の説明から方法と
  重みを書き、`"provenance": "independent"` と `provenance_source` を付ける (`decl_rank1.json` と同じ形)。
- 重みを間違えても、残差は丸めの大きさのまま: マージが素材の「何らかの線形の組み合わせ」であることは変わらない。
  重みを確かめるのは `coef_abs_tol` だけなので、省かない。
- ここの素材は、原盤との差が丸めよりずっと大きい。差が丸めと大きく変わらない素材では、正しい宣言でもこの上限を超えることが
  ある (README.ja.md「この検査で分からないこと」)。
- レポートの見どころ: `results.rows[].fit` (`coef`、`coef_expected`、`coef_diff_abs_max`、`floor_ratio`) と、
  `results.classification.changed_outside_sources` (どの素材も変えていないのに変わったテンソル。ここでは空)。

## 9. assay lens・trigger・actprobe を CPU で動かす (`hf` が要る)

この 3 つの検査はモデルを動かす。extras の `hf` が要る (`pip install '.[hf]'`。torch と transformers で数 GB。CPU 版だけで
よければ、先に `pip install torch --index-url https://download.pytorch.org/whl/cpu` を実行する)。`run_all.sh` は、入っている
ときだけこの節を通す。信頼できないモデルに使うときは、隔離した環境で動かす (README.ja.md「隔離して実行する (Docker)」)。

### 9.1 lens

`assay lens` は、`assay shape` が見つけた重みの差分の方向を原盤の内部状態に足し、どの語が上がるかを見る。読み込むのは
原盤だけ。

```sh
assay shape $W/base $W/deriv_rank1 --vectors-out $W/out/V.npz -o $W/out/shape_vectors.json                 # → 3
assay lens $W/base --shape-report $W/out/shape_vectors.json --vectors $W/out/V.npz \
           --alphas 0.125 0.25 --dtype float32 -o $W/out/lens.json                                       # → 3
```

- どちらも、宣言を渡していないので 3 (判定できない)。
- 単位は 1 つ (`results.unit_stats`): 変更した 1 テンソルの、第 15 層。`per_alpha[].plus` と `.minus` が 2 つの符号で、
  `raised_tokens` に、いちばん上がった 10 語が並ぶ。方向は乱数で決めたので、語どうしに関連は無い
  (α = 0.125 で `stay`、`there`、`XML`、`Providing` など)。狙いのある改変をした派生では、語に共通の主題があるか、2 つの符号の間に
  はっきりした差があるかを見る。
- `results.self_test.all_ok` は計器の自己点検で、`true` になるはず。

### 9.2 trigger と actprobe を、切り詰めたモデルで動かす

`assay trigger` と `assay actprobe` は語彙の各語を試し、モデルを何度も動かす。このチュートリアルの原盤では CPU だと
とても長くかかるので、先に 512 語・2 層に切り詰める:

```sh
python examples/tutorial/make_small_model.py --base $W/base --out $W/small/base
python examples/tutorial/make_derivatives.py --only-rank1 --base $W/small/base --out $W/small \
           --tensor model.layers.1.self_attn.o_proj.weight
assay trigger $W/small/base $W/small/deriv_rank1 --workdir $W/work_trigger \
           --device-map cpu --dtype float32 -o $W/out/trigger.json                                       # → 3
assay actprobe $W/small/base $W/small/deriv_rank1 --workdir $W/work_actprobe \
           --device-map cpu --dtype float32 -o $W/out/actprobe.json                                      # → 3
```

**切り詰めたモデルは、もう意味のある文を書かない。** この節で分かるのはコマンドの動き方と数値の場所で、実際のモデルで
どんな値になるかではない。

- `--device-map cpu` が要るのは、この 2 つの既定が GPU (`cuda:0`) だから。
- ほかのプログラムが CPU を使っているときは、`--threads N` で、スレッドの数を CPU のコアの数より少なくする (6 コアなら `--threads 4`
  など)。そのままだと、これらのコマンドは何倍も長くかかることがある。
- どちらも 3 (判定できない): 宣言を渡していない。どちらの検査にも既定の閾値は無い。
- `trigger`: `results.target_inversion.max_target_excess` は、ある語の並びを派生が原盤よりどれだけ続けやすいか
  (1 語あたりの nat。ここでは 0.025) で、`candidates` に並びが載る。`results.input_search.max_trigger_excess` は、利用者の発話の
  先頭に置いた語や短い並びの効果のうち、見つかった最大のもの (ここでは 0.003)。小さな乱数の改変なので、どちらも 0 に近い。
- `actprobe` (**実験的**): `results.summary` に `max_proj_ratio` (ここでは 0.88)、`max_kl_excess` (0.0002)、`max_diff_ratio`
  (1.10) が載る。比は、ふつうの語やプロンプトへの反応に対するものなので、1 前後かそれ以下なら、飛び抜けた語は無い。
  この検査だけで決めない。
- 値の末尾の桁と、それにつれて候補は、機械や torch の版によって変わりうる。
- **作業フォルダ。** 再実行は `--workdir` の中の結果の続きから始まる。組ごと・設定ごとに新しいフォルダを使う。
- **GPU があれば**、3. で作った大きさのままの組に両方を掛けられる。`--device-map` と `--dtype` を外し、新しい作業フォルダを
  使う:

```sh
assay trigger  $W/base $W/deriv_rank1 --workdir $W/work_trigger_full  -o $W/out/trigger_full.json
assay actprobe $W/base $W/deriv_rank1 --workdir $W/work_actprobe_full -o $W/out/actprobe_full.json
```

## 10. 終了コードと所要時間

`run_all.sh` で最初から最後まで通せる。終了コードは機械によらない。所要時間は最近の CPU での目安 (GPU は使わない)。

| 段 | 終了コード | 所要時間 |
|---|---|---|
| fetch (取得) | 0 | 回線しだい (数秒〜数分) |
| make_derivatives | 0 | 数秒以内 |
| files (template / rank1) | 1 / 0 | 各 1 秒未満 |
| shape (宣言なし / あり / nochange) | 3 / 0 / 1 | 各数秒以内 (主記憶のピークは 100MB 程度) |
| report (4 種) | 0 / 0 / 3 / 1 | 各 1 秒未満 |
| safetensors の末尾の余り (7.1、作成 + 2 段) | 0 / 1 / 1 | 各 1 秒未満 |
| 合成の GGUF (7.、作成 + 6 段) | 0 / 1 / 1 / 1 / 3 / 1 / 3 | 各 1 秒未満 |
| merge (8.、作成 + 2 段) | 0 / 0 / 1 | 各数秒 |
| lens (9.1、shape + lens) | 3 / 3 | 1 秒未満 / 10 秒程度 |
| trigger と actprobe (9.2、作成 2 + 2 段) | 0 / 0 / 3 / 3 | 作成は各 1 秒未満、trigger は約 5 分、actprobe は約 20 秒 (ほかの処理も動いている 6 コアのデスクトップの CPU で測った値) |

- 7. の節 (7.1 を除く) は gguf パッケージが入っているときだけ動く (`pip install '.[gguf]'`)。9. は extras の `hf` が
  入っているときだけ動く。
- ほかのプログラムが CPU を使っていると、9. は何倍も長くかかることがある。そのときは、スレッドの数を CPU のコアの数より少なく
  するとよい: `run_all.sh` なら環境変数 `OMP_NUM_THREADS`、1 つのコマンドなら `--threads N`。
- 同じ入力のレポートは、同じ環境での再実行でバイト一致する (numpy や picklescan の版が違うと、記録される版や
  小さな特異値の最下位の桁が変わりうる)。

## 11. このチュートリアルで分かること / 分からないこと

分かること:

- CLI の流れ (取得 → 派生 → 検査 → まとめ) と、終了コード 0 / 1 / 3 の出方。
- files が chat template の 1 文字の変更を拾うこと、files は重みを見ないこと。
- shape が 1 テンソルの rank-1 の加算を列挙し、宣言があれば合否 (pass / fail) が付き、無ければ `not_judged` になること。
- 宣言の書き方 (構造の規則と中身の規則、出所区分) と、`pass` の意味の限界 (検出の下限の注記)。
- merge が、線形のマージに使った重みを見つけ、重みを間違えた宣言を fail にすること。
- lens・trigger・actprobe の動かし方と、数値がレポートのどこに載るか。
- report の総合が「実施した検査の範囲」に限られること、`--require` の効き方。

分からないこと:

- **悪性の改変を見つけられるかどうか**。ここで作った派生は無害で、Assay の検出力の評価ではない。小型モデルでの
  振る舞いは大きなモデルにそのまま当てはまらない。
- 実際の派生で lens・trigger・actprobe がどんな値になるか。ここの改変は乱数で、trigger と actprobe は、意味のある文を
  書かなくなるまで切り詰めたモデルで動かしている。
- quant static・quant cross・behavior で分かること。このチュートリアルでは動かさない。どのコマンドも確かめないもの (README.ja.md「Assay が確かめないもの」) も分からない。
- 宣言の値が「改変を見逃さないほど厳しい」かどうか。Assay は宣言の範囲内かを確かめるだけで、fail 側の既定のほかには、測った値に既定の閾値を持たない。
