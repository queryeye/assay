"""信頼できない入力を読むときの資源の上限 (1 か所にまとめる)。

どれも、正当な配布物 (大きなモデルのテンソルの本数、重みの次元数、GGUF の語彙の配列、chat template の大きさ) では
十分な余裕をもって届かない値にしてある。上限を超えた入力は「合格」に倒さず、所見 (warning 以上)・
``coverage_gaps``・形式の誤りのどれかとして記録する (黙って飛ばさない)。

使う側は ``limits.NAME`` を呼び出しのたびに引く (単体テストで値を小さく差し替えられるように)。
"""
from __future__ import annotations

# --------------------------------------------------------------------------- GGUF

# ``<arch>.block_count`` (層の数) として受け付ける最大値。gguf パッケージの名前の対応表は層の数に比例して作られる
# ので、これを超える値では対応づけをしない (quant static の ``mapping.note``)。正当なモデルの層の数はこれよりずっと少ない
MAX_GGUF_BLOCK_COUNT = 4096
# ``split.count`` (分割の数) として受け付ける最大値 (llama.cpp の分割の番号は uint16)
MAX_GGUF_SPLIT_COUNT = 65535
# KV の配列 1 つの要素数の上限。いちばん長い正当な配列は語彙の配列 (tokens・scores・token_type・merges) で、要素数は
# 語彙の大きさか、その数倍 (merges) なので、それを上回る余裕をとる
MAX_GGUF_KV_ARRAY_ELEMENTS = 1 << 21
# 1 つの GGUF の KV の配列の要素数の合計の上限 (語彙の配列を全部足しても上回る余裕)
MAX_GGUF_KV_TOTAL_ELEMENTS = 1 << 23
# 値として読む KV の文字列 1 つの上限 (バイト)。いちばん長い正当な文字列は chat template で、これよりずっと小さい
MAX_GGUF_KV_STRING_BYTES = 16 << 20

# --------------------------------------------------------------------------- JSON

# 設定・tokenizer などの JSON の入れ子の深さの上限。正当な設定の入れ子は 1 桁で、これより深い部分は読まない
MAX_JSON_DEPTH = 100
# tokenizer.json のトークンの ID の最大値。GGUF の語彙と比べるときに、ID の最大値の長さの列を作るので、小さなファイルの
# 大きな ID 1 つでメモリを使い切らないように (GGUF の側の語彙の配列の上限 MAX_GGUF_KV_ARRAY_ELEMENTS と同じ大きさまで)
MAX_TOKENIZER_ID = (1 << 21) - 1

# --------------------------------------------------------------------------- safetensors

# safetensors のヘッダで受け付けるテンソルの次元数の上限 (正当な重みの次元数は 1 桁)
MAX_SAFETENSORS_NDIM = 32

# --------------------------------------------------------------------------- chat template

# 字句の走査 (files) と描画 (quant cross・behavior) をする chat template の大きさの上限 (文字数)
MAX_CHAT_TEMPLATE_CHARS = 2 << 20
# 字句の走査と原盤との行の比較をする chat template の行数の上限 (正当なテンプレートはこれよりずっと短い)
MAX_CHAT_TEMPLATE_LINES = 4096
# 原盤と派生の chat template の行の比較 (差分の計算は両側の行数の積に比例する時間がかかる) をする、両側の行数の積の
# 上限。超えたら行の比較と目印の走査をせず、走査しなかったことを記録する
MAX_TEMPLATE_DIFF_CELLS = 4_000_000
# 目印の走査のうち、本文を調べる条件式の照合の手数の上限 (超えたら走査を打ち切り、打ち切ったことを記録する)
MAX_TEMPLATE_SCAN_STEPS = 20_000_000
# 描画した結果 (トークン化の前のプロンプト) の大きさの上限 (文字数)
MAX_RENDERED_CHARS = 8 << 20
# 1 回の描画にかけてよい時間 (秒)
MAX_RENDER_SECONDS = 10.0
# 描画の中の文字列・リストの繰り返しと連結で作ってよい大きさの上限 (要素数か文字数)
MAX_RENDER_SEQUENCE = 8 << 20
# 描画の中のべき乗の指数の上限 (整数の巨大なべき乗で CPU を使い切らないように)
MAX_RENDER_POW_EXPONENT = 4096
# 描画の中の整数の掛け算・べき乗・足し算で作ってよい整数の大きさの上限 (ビット数。計算する前に見積もる)
MAX_RENDER_INT_BITS = 1 << 16

# --------------------------------------------------------------------------- pickle・zip・npy・コード

# --max-pickle-bytes の既定値 (pickle 1 個・zip のメンバ 1 個を走査のために読む上限)
DEFAULT_MAX_PICKLE_BYTES = 256 << 20
# pickle の opcode 走査の上限: opcode の数、模擬のスタックの要素数、memo の要素数
MAX_PICKLE_OPS = 1 << 25
MAX_PICKLE_STACK = 1 << 22
MAX_PICKLE_MEMO = 1 << 22
# 1 つの zip で、走査のために伸長する (無圧縮でないメンバの) バイト数の合計の上限
MAX_ZIP_INFLATED_BYTES = 4 << 30
# 外部の pickle スキャナに渡す pickle の opcode の数の上限 (Assay 自身の走査で数えた数。超えたものは渡さず、
# coverage_gaps に載せる)。外部スキャナは opcode 1 つあたり Assay より多くのメモリを使うため
MAX_EXTERNAL_SCAN_PICKLE_OPS = 2_000_000
# .npy のヘッダの長さの上限 (numpy が書くヘッダは数百バイト)
MAX_NPY_HEADER_BYTES = 64 << 10
# 構文木を作る同梱の .py の大きさの上限 (これより大きいものは先頭だけ字句の走査をする)
MAX_CODE_PARSE_BYTES = 1 << 20

# --------------------------------------------------------------------------- 画面と Markdown

# 画面に出す、入力に由来する文字列 1 つの長さの上限 (文字数)
SCREEN_MAX_CHARS = 512
# 画面に出す例外の文 1 つの長さの上限 (文字数。文の中に入力の名前が並ぶことがある)
SCREEN_ERROR_MAX_CHARS = 4096
# まとめの Markdown に出す、入力に由来する値 1 つの長さの上限 (文字数)
MARKDOWN_MAX_CHARS = 512
