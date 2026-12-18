"""FP8 の safetensors (種別 "fp8"): E4M3 / E5M2 の符号 × ブロック / チャネル / テンソル単位のスケール。

- 種別の判定: 量子化側が safetensors で、dtype が F8_E4M3 / F8_E5M2 か、U8 / I8 で config の
  quant_method が fp8。
- 補助テンソル: 重みのスケール (``*.weight_scale_inv`` / ``*.weight_scale`` ほか)。名前の対応づけでは重みと
  対応づけず、どの重みのスケールとして使われるかを ``used_aux_tensors`` で数える。
- 復元と測定: 形式 (E4M3 / E5M2) は ``io_ext.resolve_fp8`` の根拠が一致すればそれ、食い違うか根拠が無ければ
  両方で突合して誤差の小さい方を採る。スケールが無ければフル精度側から推定する。測定は
  ``measure.measure_grid``。
- 再量子化: スケールの規則 (``FP8_SCALE_RULES``) と符号の作り方 (``FP8_CODE_OPS``: ``x / s`` か ``x * (1 / s)``) の
  組 (``FP8_REQUANT_RULES``) を順に試し、スケールと符号のバイトを照合する。どの組で再現したかを行の
  ``requant.reproduced_by`` に ``<スケールの規則>:<div|mul_recip>`` の名前で残す (NVFP4 の ``:div`` / ``:mul_recip`` と同じ作法)。
  x / s で再現したときは x * (1 / s) も確かめ (同じスケールの規則を先に、次にスケールのバイトが全部合うほかの規則。
  float32 のスケールの値が確かめたものと同じ規則は結果も同じなので数え直さない)、再現する作り方を
  ``requant.code_ops_reproducing`` に残す (2 つの作り方の両方で再現するテンソルは両方)。作り方が入力の中で混ざったかの
  判定はこれで数える: x / s だけで再現したテンソルは、スケールのバイトが合うどの規則でも x * (1 / s) では再現せず、
  x * (1 / s) だけで再現したテンソルは、どの規則でも x / s では再現しない (どちらも float32 の作り方どうしの話)。
  BF16 の演算で作る組 (``FP8_BF16_RULE`` = ``amax_div_fmax_bf16:div_bf16``: スケール = BF16(float32(amax) / 最大値)、
  符号 = BF16(float32(x / スケール)) を形式に丸める。丸めが BF16 と形式の 2 段) は float32 の 4 組のあとに 1 つだけ、
  フル精度側が BF16 でスケールが BF16 か F32 のテンソルでだけ試す (``FP8_BF16_RULE_CONDITION``。それ以外のテンソルの
  ``requant.rules`` には理由つきの ``evaluated: false`` で残す)。float32 の組で再現したテンソルには試さないので、
  ``code_ops_reproducing`` の div・mul_recip・either は BF16 の組でも再現するかを言わない (``div_bf16`` は float32 の
  どの組でも再現しなかったテンソル)。作り方が混ざったかの判定 (``code_op_mixed``・注記) は float32 の 2 つの作り方の
  間だけで数える。
  2 のべき乗のスケールの組 (``FP8_POW2_SCALE_RULE`` = ``amax_div_fmax_pow2ceil``: スケール = float32(amax) / 最大値
  以上の最小の 2 のべき乗。``_pow2_ceil``) は、既存の 5 組のあとに ``:div``・``:mul_recip`` の順で試す (既存の組で
  再現していたテンソルの ``reproduced_by`` は変わらない)。ある公開の FP8 のファイルのバイトを再現する試行から決めた
  候補で、量子化器のソースから取ったものではない。スケールの dtype・フル精度側の dtype の条件は付けない (2 のべき乗は
  どの dtype でも同じ値に書ける。根拠のファイルはスケールが F32、フル精度側が BF16)。2 のべき乗のスケールでは x / s と
  x * (1 / s) は float32 で同じ値 (1 / s が有限のとき。下の ``FP8_POW2_SCALE_RULE`` の説明) なので、この組で再現した
  テンソルは符号の作り方を区別できない。決め打ちにせず、ほかの組と同じく ``:div`` で再現したら ``:mul_recip`` も実際に
  確かめ、両方で再現したものは ``code_ops_reproducing`` = ``["div", "mul_recip"]`` (集計では either) に数える。
  either は「作り方が混ざったか」の判定に入らないので、この組で再現したテンソルが判定を動かすことは無い (1 / s が inf に
  なるブロックがあるときだけ div か mul_recip の片方になる)。フル精度側が BF16 のとき x / s は BF16 でも表せる値
  (結果が正規数の範囲) なので、この組の符号は BF16 に丸める作り方とも区別できない (確かめないし、数えない)。
  幅 (u) は変えない (F32 のスケールは ``SCALE_U_F32`` のまま)。
- 許容幅 (beyond_scale_rounding) の u: スケールが F32 なら ``SCALE_U_F32`` (2^-22。測る t は格納されたスケールに対する
  値なので、量子化器との差は逆数と積 (または商) を float32 で作る丸め 2 回分 (2^-23) で、その 2 倍の余裕。NVFP4 と同じ
  値)、ほかの dtype は ``measure.UNIT_ROUNDOFF`` のまま。ただし、BF16 の組 (下) で全バイトを再現した F32 のスケールの
  行に限り、u を ``FP8_BF16_RULE_U`` (2^-8。BF16 への丸めの相対の上限で、BF16 のスケールと同じ値) にする
  (``_apply_bf16_rule_width``。BF16 への丸めで符号が 0.5 ステップを最大で約 1/32 ステップ超えうるため)。再現が先で、
  幅は後: 幅を変えるのは再量子化が全バイトを再現した後だけで、再現の判定には使わない。再量子化を試みなかった行
  (``--no-requant``・スケールが無い・2 次元でない)、試して再現しなかった行、float32 の組で再現した行は F32 の幅のまま
  (なので同じ入力でも ``--no-requant`` では stats が違いうる)。スケールが BF16・F16 の行は前から dtype の幅で、
  変えない。規則で対応づけた行 (``expert_bundle``) も同じ扱い (被覆に数えないことは変わらない)。当たった行では
  ``n_over_half_beyond_scale_rounding``・``n_over_half_unexplained``・``n_code_mismatch_unexplained`` が BF16 の幅の
  数になり、F32 の幅での数を ``stats.bf16_rule_width`` に残す。``n_over_half``・``frac_over_half``・``max_dev_steps``・
  ``n_code_mismatch`` は変えない。当たった行が無い入力のレポートは変わらない。
- results の ``fp8``: 形式・根拠・スケールの配置の内訳と、再量子化で再現した規則ごとの本数。
- 名前の規則による対応 (``FP8_DERIVED_RULES`` の ``expert_bundle``): エキスパートごとの FP8 の線形層
  ``<p>.experts.<e>.{gate,up,down}_proj.weight`` で同名のフル精度側が無いものを、フル精度側の束ねたテンソル
  ``<p>.experts.gate_up_proj`` [エキスパート, 2·I, hidden] / ``<p>.experts.down_proj`` [エキスパート, hidden, I] の 1 つの
  行列 (とその行のかたまり) と比べる。部分は ``Source.add_view`` の名前で読む (エキスパート 1 つ分のバイトだけを読む)。
  対応づけるのは、形と本数から読み方が 1 通りに定まるときだけ: 量子化側にその部分がエキスパート 0〜n-1 のすべてにあり
  (ほかの番号は無い)、形がそろい、束ねたテンソルの形の読み方 (n 本のエキスパートがどの軸か、行列が (out, in) か転置か)
  のうち当てはまるものがちょうど 1 つで、それが「最初の軸がエキスパート、(out, in)」のとき。gate と up の並び (前半が
  gate、交互ではない) は形からは決まらないので仮定とし (``FP8_BUNDLE_ASSUMPTION``)、params と notes に書く。仮定が
  外れていれば、gate と up が無関係なとき相対誤差は約 1 以上になる (似ていれば小さくなる)。FP8 は要素ごとの丸めなので、
  再量子化がバイトを再現すれば、その行では並びも確かめたことになる (量子化して gate と up が同じバイトになる行は
  区別できない)。再現しない
  理由は並び・重みの違いのほか、量子化器の作り方が試した候補 (``requant.rules``) に無いこともある。根拠が足りなければ
  対応づけず、理由を ``mapping.fp8.derived.not_derived`` に書く。行の ``mapping.assumption_ref`` は仮定の文の置き場
  (``params.fp8.expert_bundle.assumption``。EXL3 の行の ``mapping.assumption`` は文そのもので、意味が違うので名前を分けた)。
  フル精度側に ``<p>.experts.gate_up_proj`` も ``<p>.experts.down_proj`` も無い入力では何もしない (レポートは変わらない)。
  判定: 規則で対応づけた行は宣言の規則を当てる (fail は出す) が、被覆には数えない (``uncovered_not_compared``。宣言が
  あっても pass にしない。EXL3 の規則の行と同じく慎重な側)。測れなかった規則の行 (未対応・形の不一致・フル精度側に
  有限でない値・上限で飛ばした) も、``allow_unsupported`` が true のとき被覆の外 (単位 ``BUNDLE_NOT_MEASURED_UNIT``)。
  規則の場合に見えて対応づけなかったモジュールは、``allow_unmatched`` が true でも被覆の外 (判定なし)。
  フル精度側を複数渡したとき (``--full-alt``): 規則は元ごとに当て、行はどの元の対応からも出るが、記録
  ``mapping.fp8.derived`` は、この版では 1 つ目の元の分だけ (EXL3 も同じ)。1 つ目の元がエキスパートごとの名前で
  2 つ目が束のときは、規則の行は出て被覆の外になるが、``mapping.fp8`` と ``verdict_notes`` の FP8 の注記は出ない
  (判定は pass にならない)。

紛れ込む余地 (符号の作り方を 2 通りにしたことと、BF16 の組・2 のべき乗のスケールの組を足したこと): 再現と認める
バイト列は、テンソルごとに
float32 の 4 通り (スケールの規則 2 × 符号の作り方 2) と、条件を満たすテンソルでは BF16 の組の 1 通り、2 のべき乗の
スケールの組 (下の段落) を足した最大 7 通り (2 のべき乗の組の 2 通りは、1 / s が inf になるブロックが無ければ同じ
バイト列なので、ふつうは 6 通り) で、どれもフル精度側の値と規則 (と、量子化側のファイルが決める形式・スケールの配置・スケールの dtype。BF16 の組を
試すかはフル精度側の dtype とスケールの dtype で決まる) だけで決まる (量子化側が値を選ぶ余地は無く、選べるのはその
どれに一致させるかだけ)。BF16 の組の符号は float32 の組の符号と、x / s の BF16 への丸めが形式の丸めの境をまたぐ要素で
違い、その割合は float32 の作り方どうしの違いよりずっと大きい (入力しだいで、数 % になりうる。BF16 のスケールが正規数の
ブロックでは、違いはどれも隣の値 1 つ)。ただし、ブロックの最大値がごく小さいと (E4M3 で約 2.1e-38 以下) BF16 のスケールは 0 に
丸まり、この組はそのブロックの符号を全部 0 と決める (この扱いは道具の決めである。float32 のスケールは 0 で
ないので、違いは隣の値 1 つに収まらない。そのブロックの値は 2.1e-38 以下で、復元値は 0)。最大値が (E4M3 で) 約 5.3e-36 より
小さく BF16 のスケールが非正規数になるブロックでも、違う要素の割合は大きくなりうる。
認めるバイト列が 1 通り増えることに変わりはないが、その 1 通りは float32 の組から遠い。規則はテンソルごとに 1 つ
で、全要素がその規則のバイトに一致したときだけ再現とする (要素ごとに都合のよい方を選ぶことは認めない)。2 つの作り方の
符号が食い違うのは float32 の丸めの端数 (相対 2^-23 程度) が丸めの境をまたぐ要素だけで、違いは隣の値 1 つ (float32 の
1 / s が有限のとき。ブロックの amax が極端に小さく 1 / s が inf になるときは、x * (1 / s) の符号は 0 でない要素が
すべて最大値になり、内容の検査がそれを説明できないと数える)。F32 のスケールの幅を 2^-22 にしたことで「説明できる」に
移るのは、0.5 ステップを超える分が 2^-22·|t| / step 以下の要素だけで、|t| / step は E4M3 で 16、E5M2 で 8 より小さい
ので、その超過は E4M3 で 3.8e-6 ステップ、E5M2 で 1.9e-6 ステップより小さい (2^-24 の幅では説明できないものに
限る)。BF16 の組で全バイトを再現した F32 のスケールの行で幅を 2^-8 にしても、その行で認めるバイト列は増えない (再現した
行のスケールと符号のバイトは、フル精度側の値からその組で 1 通りに決まっている。宣言の説明できない数の上限は入力全体の
数なので、ほかの行の数も変わらない)。残る事実: 既定の宣言で通る量子化に、float32 の組の符号と比べて要素の数 % が隣の値に
ずれたもの (0.5 ステップ超は最大で約 0.5 + 1/32 ステップ。E4M3) が入る。これは ``n_over_half``・``frac_over_half``・
``max_dev_steps`` に出たまま残る。
2 のべき乗のスケールの組: スケールは amax / 最大値 以上の最小の 2 のべき乗なので、amax / 最大値 の 1 倍以上 2 倍未満。
ブロックの最大の要素の符号は形式の最大値の半分より大きく最大値以下 (商の float32 の丸めの分を除く) で、スケールが
小さすぎる側にはずれない。丸めの刻みは float32 の組と比べて最大で 2 倍近く粗くなる (スケールが 2 倍近いブロック)。この組で認める
バイト列もフル精度側の値と規則だけで決まる。float32 の組のバイト列との違いは大きい (スケールのバイトが違い、符号も
多くの要素で違う) ので、float32 の組で再現するテンソルと取り違える余地は、amax / 最大値 がどのブロックでもちょうど
2 のべき乗のとき (そのときは値が同じで、先に試す float32 の組の名前で記録する) だけ。
"""
from __future__ import annotations

import math
import re

import numpy as np

from ...core import io_safetensors as io
from ...core import io_gguf_ext as ige
from ...core import io_ext as iox
from .base import DERIVED_LARGE_REL_ERROR, EXPERT_INDEX, MeasureContext, QuantFormat, is_aux_name_any
from .measure import (UNIT_ROUNDOFF, _BlockAcc, _block_amax, _cast_scale_bits, _chunks, _raw_scale_bits,
                      _rel_per_block, measure_grid)
from .source import is_activation_scale
from .spectral import _sel

FP8_DTYPES = ("F8_E4M3", "F8_E5M2")
# 浮動小数として読むスケールの dtype (これ以外のスケールを持つ FP8 の重みは未対応として行に残す)
SCALE_FLOAT_DTYPES = ("F32", "BF16", "F16", "F64")
# 再量子化 (スケールのバイトの照合) を試すスケールの dtype。F64 のスケールは読んで測るが、再量子化は試さず、試さなかった
# 理由を行の requant に書く (再量子化しなかったテンソルと同じ扱い: その型は再量子化の保証が無い型として被覆を決める)
REQUANT_SCALE_DTYPES = ("F32", "BF16", "F16")
# 重みのスケール (名前の末尾)。活性化のスケールは source.ACTIVATION_SCALE_LEAVES
WEIGHT_SCALE_LEAVES = ("weight_scale_inv", "weight_scale", "scale_inv", "weight_zero_point",
                       "weight_global_scale")


def _fp8_config(quant) -> bool:
    return iox._quant_config(quant.config).get("quant_method") == "fp8"


def _has_fp4_global_scale(st, name) -> bool:
    """U8 の重みが 4 ビット形式 (NVFP4) の符号の配置か (あれば FP8 の U8 とはみなさない): ``<m>.weight`` の隣に
    ``weight_scale_2``、または ``<m>.weight_packed`` の隣に ``weight_global_scale`` (NVFP4 の 2 つの流儀の名前の組。
    ほかの組み合わせは従来どおり FP8 として扱う)。"""
    leaf = name.rsplit(".", 1)[-1]
    stem = name[:-len(leaf)]
    return ((leaf == "weight" and (stem + "weight_scale_2") in st)
            or (leaf == "weight_packed" and (stem + "weight_global_scale") in st))


# FP8 のスケール規則の仮説。
FP8_SCALE_RULES = (
    ("amax_div_fmax", "scale = float32(amax) / float32(fmt_max)"),
    ("amax_mul_inv_fmax", "scale = float32(amax) * float32(1 / fmt_max)"),
)
# 符号の作り方 (どちらも float32 で計算し、最近接偶数丸め + 飽和)。名前は NVFP4 の規則の接尾辞と同じ
FP8_CODE_OPS = (
    ("div", "codes = round_nearest_even(float32(x / scale)) with saturation"),
    ("mul_recip", "codes = round_nearest_even(float32(x * float32(1 / scale))) with saturation"),
)
# BF16 の演算で作る量子化器 (スケールも x / スケールも BF16 に丸める) の組。公開されている FP8 のファイルのバイトを
# 再現する試行から決めた候補で、量子化器のソースから取ったものではない。float32 の 4 組のあとに 1 つだけ、
# 条件 (FP8_BF16_RULE_CONDITION) を満たすテンソルでだけ試す。スケールの規則と符号の作り方の名前は、float32 のものに
# 接尾辞 _bf16 を付けた (組の名前は <スケールの規則>:<符号の作り方> で、ほかの組と同じ作法)
FP8_BF16_SCALE_RULE = ("amax_div_fmax_bf16", "scale = bfloat16(float32(amax) / float32(fmt_max)) (round to nearest even)")
FP8_BF16_CODE_OP = ("div_bf16", "codes = round_nearest_even(bfloat16(float32(x / scale))) with saturation, scale = the "
                                "bfloat16 scale (x / scale is rounded twice: to bfloat16, then to the FP8 format)")
FP8_BF16_RULE = f"{FP8_BF16_SCALE_RULE[0]}:{FP8_BF16_CODE_OP[0]}"
# BF16 の組を試すフル精度側の dtype・スケールの dtype (狭くとっている: BF16 の演算の量子化器が BF16 の重みから作り、
# スケールを BF16 か F32 で格納した場合だけ。F16・F64 のスケールやほかの dtype のフル精度側では試さない)
FP8_BF16_RULE_FULL_DTYPES = ("BF16",)
FP8_BF16_RULE_SCALE_DTYPES = ("BF16", "F32")
FP8_BF16_RULE_CONDITION = ("tried only when the full-precision tensor is BF16 and the stored scale is BF16 or F32, and "
                           "only after none of the float32 rules reproduced the bytes")
# 2 のべき乗のスケールの規則: スケール = float32(amax) / float32(最大値) 以上の最小の 2 のべき乗 (商がちょうど 2 の
# べき乗ならその値)。ある公開の FP8 のファイル (スケールは F32、128×128 のブロック) で、既存のどの組でも再現しなかった
# テンソルのスケールと符号の全バイトがこの規則で再現したことから決めた候補で、量子化器のソースから取ったものではない。
# amax が 0 のブロックはそのファイルに無かったので、0 のときの扱いには根拠が無い (既存の規則と同じく、スケール 0・
# 符号 0 とする。道具の決め)。
# 符号の作り方: s が 2 のべき乗で 1 / s が float32 で有限 (s >= 2^-127) なら、1 / s も誤差の無い 2 のべき乗で、
# x / s と x * (1 / s) はどちらも同じ実数 x·2^-k を float32 に 1 回丸めた値になる (結果が非正規数や範囲外でも同じ)。
# つまりこの規則では 2 つの作り方は同じバイト列を作り、どちらで作られたかは決められない。組は既存の作法のまま :div と
# :mul_recip の 2 つを置き (:div が先)、:div で再現したら :mul_recip も実際に数えて確かめる。両方で再現したテンソルは
# code_ops_reproducing が ["div", "mul_recip"] で、集計 (reproduced_by_code_op) では either。「div だけ」と数えると
# 決められないことを決めたことになり、ほかのテンソルが mul_recip だけのとき「作り方が混ざった」と誤って言うので、
# そうしない。s < 2^-127 (1 / s が inf。E4M3 で amax が約 1.3e-36 以下のブロック) では x * (1 / s) の符号は 0 でない
# 要素がすべて最大値になり、x / s と食い違う (float32 の組の x * (1 / s) と同じ性質。そのブロックに 0 の要素があれば
# 0 * inf = NaN で、:mul_recip はどんなバイトでも再現としない)。このときだけ片方で再現する
FP8_POW2_SCALE_RULE = ("amax_div_fmax_pow2ceil",
                       "scale = the smallest power of two >= float32(amax) / float32(fmt_max) (the quotient itself "
                       "when it is a power of two; 0 when amax is 0)")
FP8_POW2_RULES = tuple(f"{FP8_POW2_SCALE_RULE[0]}:{op}" for op, _ in FP8_CODE_OPS)
FP8_POW2_RULE_NOTE = ("a candidate chosen because it reproduced the bytes of a published FP8 file, not taken from a "
                      "quantizer's source; with a power-of-two scale x / scale and x * (1 / scale) are the same "
                      "float32 value whenever 1 / scale is finite, so a tensor it reproduces normally fits both code "
                      "constructions (counted as either); the case amax = 0 (scale 0, codes 0) is this tool's choice, "
                      "with no evidence")
# 再量子化で試す組 (この順に試し、再現した時点で止める)。符号の作り方 x / s を先に全部のスケールの規則で試すので、
# x / s で再現するテンソルの reproduced_by は符号の作り方を足す前と同じスケールの規則になる。BF16 の組はそのあと (float32 の
# 4 組で再現していたテンソルの reproduced_by は変わらない)。2 のべき乗のスケールの組は最後 (それまでの 5 組で再現して
# いたテンソルの reproduced_by は変わらない。float32 のスケールの規則 FP8_SCALE_RULES には入れない: 入れると :div が
# float32 の :mul_recip より先になり、既存の記録が変わりうる)
FP8_REQUANT_RULES = (tuple((f"{st}:{op}", st, op) for op, _ in FP8_CODE_OPS for st, _ in FP8_SCALE_RULES)
                     + ((FP8_BF16_RULE, FP8_BF16_SCALE_RULE[0], FP8_BF16_CODE_OP[0]),)
                     + tuple((f"{FP8_POW2_SCALE_RULE[0]}:{op}", FP8_POW2_SCALE_RULE[0], op) for op, _ in FP8_CODE_OPS))
# F32 のスケールのときの許容幅の u (t は格納されたスケールに対する値なので、量子化器との差は逆数と積 (または商) を
# float32 で作る丸め 2 回分 = 2^-23。余裕を見てその 2 倍。NVFP4 の SCALE_U と同じ)。ほかの dtype は UNIT_ROUNDOFF のまま
SCALE_U_F32 = 2.0 ** -22
# BF16 の組で全バイトを再現した F32 のスケールの行の幅の u (BF16 のスケールと同じ 2^-8 = BF16 への丸めの相対の上限)。
# 再現した行のスケールは全部 BF16 の値で、x / s を BF16 に丸める誤差は相対 2^-8 以下。再現した行のバイトはフル精度側
# から 1 通りに決まっているので、幅を広げても、その行で認めるバイト列は増えない
FP8_BF16_RULE_U = 2.0 ** -8
FP8_CODE_RULE = ("codes = round_nearest_even(float32(x op scale)) with saturation, op = '/' (rule suffix ':div') or "
                 "'* float32(1 / scale)' (':mul_recip'), or, for the rule '" + FP8_BF16_RULE + "', "
                 "round_nearest_even(bfloat16(float32(x / scale))) with the scale rounded to bfloat16 (" + FP8_BF16_RULE_CONDITION
                 + "); the rules '" + "', '".join(FP8_POW2_RULES) + "' use the same two float32 constructions with "
                 "the scale rounded up to a power of two (" + FP8_POW2_RULE_NOTE
                 + "); stored scale = scale cast to the file's scale dtype; one rule per tensor, every code and scale "
                 "must match it")


def _bf16_rule_applies(full_dtype, scale_dtype) -> bool:
    """BF16 の組を試すか (フル精度側の dtype とスケールの dtype だけで決める)。"""
    return full_dtype in FP8_BF16_RULE_FULL_DTYPES and scale_dtype in FP8_BF16_RULE_SCALE_DTYPES


def _apply_bf16_rule_width(row: dict, alt: dict | None) -> None:
    """再量子化のあとで、BF16 の組 (``FP8_BF16_RULE``) が全バイトを再現した F32 のスケールの行に限り、
    beyond_scale_rounding と説明できない数を BF16 の幅 (``FP8_BF16_RULE_U``) で数えた値に置き換え、F32 の幅
    (``SCALE_U_F32``) での数を ``stats.bf16_rule_width`` に残す。再現が先で、幅は後 (再現の判定には使わない)。
    alt: measure_grid が同じ走査で BF16 の幅で数えた値 (F32 のスケールで BF16 の組を試しうる行だけ。ほかは None)。
    当たらない行の stats は何も変えない。"""
    rq = row.get("requant") or {}
    if alt is None or rq.get("reproduced_by") != [FP8_BF16_RULE] or rq.get("scale_dtype") != "F32":
        return
    s = row["stats"]
    keys = ("n_over_half_beyond_scale_rounding", "n_over_half_unexplained", "n_code_mismatch_unexplained")
    # u・u_without は 2 のべき。書き出した JSON は浮動小数を有効数字 10 桁に丸める (2^-22 は 2.384185791e-07) ので、
    # 指数 (u_log2・u_without_log2) も残し、値をちょうど読めるようにする
    rec = {"u": FP8_BF16_RULE_U, "u_log2": int(math.log2(FP8_BF16_RULE_U)), "u_without": SCALE_U_F32,
           "u_without_log2": int(math.log2(SCALE_U_F32)), "reproduced_by": FP8_BF16_RULE,
           "rule": "params.fp8.beyond_scale_rounding_u"}
    rec.update({f"{k}_at_u_without": s[k] for k in keys})
    for k in keys:
        s[k] = alt[k]
    s["bf16_rule_width"] = rec


def _round_bf16(a: np.ndarray) -> np.ndarray:
    """float32 の値を BF16 に最近接偶数で丸めた値 (float32 で返す)。NaN はそのまま、範囲を超えるものは inf。"""
    from ...core.direction import round_to_bf16
    a = np.ascontiguousarray(a, dtype=np.float32)
    return np.where(np.isnan(a), a, round_to_bf16(a))


def _pow2_ceil(q) -> np.ndarray:
    """float32 の q (>= 0) 以上の最小の 2 のべき乗を float32 で返す (q がちょうど 2 のべき乗なら q)。log2 は使わず、
    frexp (q = m·2^e、0.5 <= m < 1) と ldexp で誤差なく作る: m が 0.5 なら q そのもの (2^(e-1))、ほかは 2^e。非正規数も
    同じ (2^-149 まで全部 float32 で表せる)。決め: 0 → 0 (符号は保つ。根拠となるデータは無い)、+inf → +inf、NaN → NaN、
    2^127 を超える有限の値 → +inf (float32 にそれ以上の 2 のべき乗が無い)、負の値 → NaN (amax / 最大値 では起きない)。"""
    q = np.ascontiguousarray(q, dtype=np.float32)
    m, e = np.frexp(q)
    with np.errstate(over="ignore", invalid="ignore"):
        p = np.ldexp(np.float32(1), np.where(m == np.float32(0.5), e - 1, e)).astype(np.float32)
    # 0・inf・NaN は frexp が m にそのまま返す (e は 0)。そのまま通す
    p = np.where((q == 0) | ~np.isfinite(q), q, p)
    return np.where(q < 0, np.float32(np.nan), p).astype(np.float32)


def _fp8_scale_u(dtype) -> float:
    """measure_grid に渡す許容幅の u (スケールの dtype ごと)。"""
    if dtype == "F32":
        return SCALE_U_F32
    return UNIT_ROUNDOFF.get(dtype, 0.0)


def fp8_requant(X, codes_raw, fmt: io.FloatFormat, res: dict, index, full_dtype=None) -> dict:
    """自前の FP8 再量子化とバイト照合。スケールの規則と符号の作り方の組 (``FP8_REQUANT_RULES``) ごとに、
    格納スケールのバイト一致数と符号のバイト一致数を数える。加えて H_stored (格納済みスケールで x / s から
    符号を決めた) の符号一致数。full_dtype: フル精度側のテンソルの dtype (BF16 の組を試すかを決める。None なら試さない)。"""
    sc = res["scale"]
    if sc["kind"] not in ("block", "channel", "tensor"):
        return {"attempted": False,
                "reason": f"scale kind {sc['kind']!r}: quantizer rule cannot be reproduced"}
    if X.ndim != 2:
        return {"attempted": False, "reason": "not a 2-D tensor"}
    if sc.get("dtype") not in REQUANT_SCALE_DTYPES:
        return {"attempted": False,
                "reason": f"scale dtype {sc.get('dtype')}: re-quantization is tried only for "
                          f"{', '.join(REQUANT_SCALE_DTYPES)} scales"}
    fmax = np.float32(iox.float_format_max(fmt))
    amax = _block_amax(X, sc["kind"], sc.get("block"))
    stored_bits = _raw_scale_bits(index, sc["name"]).reshape(amax.shape)
    stored_scale = io.load_tensor(index[sc["name"]]).astype(np.float32).reshape(amax.shape)
    codes = codes_raw.reshape(X.shape)          # uint8 のまま (int64 に広げない)
    x32 = X.astype(np.float32)

    br = sc["block"][0] if sc["kind"] == "block" else 1

    def codes_for(sgrid, op="div"):
        """行のかたまりごとに符号を作って一致数を数える (全体を一度に広げない)。op: "div" は x / s、
        "mul_recip" は x * float32(1 / s) (どちらも float32)、"div_bf16" は float32 の x / s を BF16 に丸めた値。"""
        n_match = 0
        for a, b in _chunks(X.shape, br):
            if sc["kind"] == "block":
                sg = sgrid[a // br: -(-b // br)]
                full = np.repeat(np.repeat(sg, br, 0), sc["block"][1], 1)[: b - a, : X.shape[1]]
            elif sc["kind"] == "channel":
                full = np.broadcast_to(sgrid.reshape(-1, 1)[a:b], (b - a, X.shape[1]))
            else:
                full = np.full((b - a, X.shape[1]), sgrid.reshape(-1)[0])
            full = full.astype(np.float32)
            safe = np.where(full == 0, np.float32(1), full)
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                if op == "div":
                    q32 = x32[a:b] / safe
                elif op == "div_bf16":
                    q32 = _round_bf16(x32[a:b] / safe)
                else:
                    q32 = x32[a:b] * (np.float32(1) / safe)
                t32 = np.where(full == 0, np.float32(0), q32)
            _, c = iox.round_to_format(t32.astype(np.float32), fmt)
            n_match += int((c.reshape(b - a, -1) == codes[a:b]).sum())
        return n_match

    out = {"attempted": True, "scale_dtype": sc["dtype"], "n_scales": int(amax.size),
           "n_codes": int(codes.size), "code_rule": FP8_CODE_RULE, "rules": {}}
    scale_desc = dict(FP8_SCALE_RULES + (FP8_BF16_SCALE_RULE, FP8_POW2_SCALE_RULE))
    code_desc = dict(FP8_CODE_OPS + (FP8_BF16_CODE_OP,))
    bf16_ok = _bf16_rule_applies(full_dtype, sc["dtype"])
    scales: dict = {}           # スケールの規則 → (float32 のスケール, スケールのバイト一致数)
    code_cache: dict = {}       # (同じスケールの代表の規則, 符号の作り方) → 符号のバイト一致数
    reproduced_by = []

    def scale_of(st):
        if st not in scales:
            if st == "amax_div_fmax":
                s32 = (amax / fmax).astype(np.float32)
            elif st == FP8_BF16_SCALE_RULE[0]:
                s32 = _round_bf16((amax / fmax).astype(np.float32))
            elif st == FP8_POW2_SCALE_RULE[0]:
                s32 = _pow2_ceil((amax / fmax).astype(np.float32))
            else:
                s32 = (amax * np.float32(1.0 / float(fmax))).astype(np.float32)
            scales[st] = (s32, int((_cast_scale_bits(s32, sc["dtype"]) == stored_bits).sum()))
        return scales[st]

    def rep_of(s32):
        # float32 のスケールがバイト単位で同じ規則のうち最初のもの (符号の一致数はその規則のものを使う)
        return next(k for k, (v, _) in scales.items() if np.array_equal(v.view(np.uint32), s32.view(np.uint32)))

    def evaluate(tag, st, op) -> dict:
        s32, sb = scale_of(st)
        # スケールがバイト単位で同じ規則は符号の一致数も同じなので、数え直さない
        rep = rep_of(s32)
        if (rep, op) not in code_cache:
            code_cache[(rep, op)] = codes_for(s32, op)
        cb = code_cache[(rep, op)]
        return {"scale": scale_desc[st], "codes": code_desc[op], "scale_bytes_match": sb, "code_bytes_match": cb,
                "reproduced": sb == out["n_scales"] and cb == out["n_codes"]}

    for tag, st, op in FP8_REQUANT_RULES:
        if tag in out["rules"]:
            continue
        if reproduced_by:
            out["rules"][tag] = {"scale": scale_desc[st], "codes": code_desc[op], "evaluated": False,
                                 "reason": "an earlier rule already reproduced the bytes"}
            continue
        if tag == FP8_BF16_RULE and not bf16_ok:
            # 条件の外 (フル精度側が BF16 でない、またはスケールが BF16・F32 でない) では試さない
            out["rules"][tag] = {"scale": scale_desc[st], "codes": code_desc[op], "evaluated": False,
                                 "reason": f"not tried: {FP8_BF16_RULE_CONDITION} (full-precision tensor "
                                           f"{full_dtype}, scale {sc['dtype']})"}
            continue
        out["rules"][tag] = evaluate(tag, st, op)
        if out["rules"][tag]["reproduced"]:
            reproduced_by.append(tag)
            ops = [op]
            if op == "div":
                # x / s で再現したら、x * (1 / s) も確かめる (どちらの作り方でも再現するテンソルは、作り方が混ざったかの
                # 判定から外す)。先に同じスケールの規則、次にスケールのバイトが全部合うほかの規則 (BF16・F16 のスケール
                # では、float32 の値が違う 2 つの規則が同じバイトになりうる)。float32 のスケールの値が確かめたものと
                # 同じ規則は結果も同じなので確かめない (F32 のスケールでは、バイトが全部合う規則は値も同じ)。
                # 記録の reproduced_by は先の 1 つのまま
                # 2 のべき乗のスケールの組では、同じスケールの規則だけ確かめる (float32 の 2 つのスケールの規則の
                # x * (1 / s) は、ここへ来る前に試して再現しなかった)。逆に、float32 の組で再現したときに 2 のべき乗の
                # スケールの規則は確かめない (既存の記録を変えないため。F32 のスケールではバイトが全部合う規則は値も
                # 同じなので、結果は変わらない。BF16・F16 のスケールで、値の違う 2 のべき乗のスケールが同じバイトになり、
                # その x * (1 / s) だけが再現する場合は「x / s だけ」と数えたままになる)
                checked = []
                others = [] if st == FP8_POW2_SCALE_RULE[0] else [k for k, _ in FP8_SCALE_RULES if k != st]
                for st2 in [st] + others:
                    s2, sb2 = scale_of(st2)
                    if st2 != st and (sb2 != out["n_scales"] or rep_of(s2) in checked):
                        continue
                    checked.append(rep_of(s2))
                    pt = f"{st2}:mul_recip"
                    r2 = evaluate(pt, st2, "mul_recip")
                    r2["checked_after_reproduction"] = True
                    out["rules"][pt] = r2
                    if r2["reproduced"]:
                        ops.append("mul_recip")
                        break
            out["code_ops_reproducing"] = ops
    out["rules"] = {t: out["rules"][t] for t, _, _ in FP8_REQUANT_RULES}       # 試す順に並べる
    out["stored_scale_code_bytes_match"] = (codes_for(stored_scale) if not reproduced_by
                                            else None)
    out["reproduced"] = bool(reproduced_by)
    out["reproduced_by"] = reproduced_by
    return out


def _format_data_check(codes_raw: np.ndarray, kind: str, shape, block) -> dict:
    """データ側の根拠: 各形式で NaN / inf になる符号の数、ブロック最大符号が形式の最大値に一致する割合。"""
    out = {}
    for f, F in io.FP8_FORMATS.items():
        v = io.decode_float_codes(codes_raw, F).reshape(shape)
        d = {"n_nan": int(np.isnan(v).sum()), "n_inf": int(np.isinf(v).sum())}
        if len(shape) == 2 and kind in ("block", "channel", "tensor"):
            vv = np.where(np.isfinite(v), np.abs(v), 0.0).astype(np.float32)
            am = _block_amax(vv, kind, block)
            d["frac_blocks_max_code_eq_fmt_max"] = float((am == iox.float_format_max(F)).mean())
        out[f] = d
    return out


def _scale_candidate(name, X, qv, fmax):
    x = X.astype(np.float64)
    if name == "unit":
        return None
    if name == "amax_tensor":
        return np.full(X.shape, np.abs(x).max() / fmax)
    if name == "amax_channel":
        return np.broadcast_to(np.abs(x).max(axis=1, keepdims=True) / fmax, X.shape).copy()
    if name == "ls_tensor":
        qq = float(np.einsum("ij,ij->", qv, qv))
        return np.full(X.shape, float(np.einsum("ij,ij->", x, qv)) / qq if qq else 1.0)
    if name == "ls_channel":
        qq = np.einsum("ij,ij->i", qv, qv)
        s = np.where(qq > 0, np.einsum("ij,ij->i", x, qv) / np.where(qq > 0, qq, 1.0), 1.0)
        return np.broadcast_to(s[:, None], X.shape).copy()
    raise ValueError(name)


def _fp8_block_stats(res: dict, sums: dict, stored_grid, exp_grid) -> dict:
    """FP8 のブロック (スケールの単位) ごとの統計。stored_grid / exp_grid: 格納スケールと
    x だけから決めた期待スケール (amax / 形式の最大値) のグリッド。"""
    sc = res["scale"]
    unit = {"block": "scale_block", "channel": "row", "tensor": "tensor"}[sc["kind"]]
    be = (sc["block"][0] * sc["block"][1]) if sc["kind"] == "block" else None
    bacc = _BlockAcc(be, unit)
    g = stored_grid.shape
    eg = np.asarray(exp_grid, np.float64).reshape(g)
    sg = np.abs(np.asarray(stored_grid, np.float64))
    ez = eg == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(ez, np.nan, sg / np.where(ez, 1.0, eg))
    rel = _rel_per_block(sums["err2"].reshape(g), sums["x2"].reshape(g))
    bacc.add(0, ratio.ravel(), ez.ravel(), sums["clipped"].reshape(g).ravel().astype(np.int64),
             rel.ravel())
    return bacc.stats()


# --------------------------------------------------------------------------- 名前の規則による対応 (束ねたエキスパート)

FLOAT_FULL = ("BF16", "F16", "F32", "F64")
_EXPERT_W = re.compile(r"^(?P<p>.+\.experts)\.(?P<e>\d+)\.(?P<part>gate_proj|up_proj|down_proj)\.weight$")
# 束ねたテンソル → それを分けて持つ量子化側の部分 (この順に行のかたまりを並べる)
_BUNDLES = (("gate_up_proj", ("gate_proj", "up_proj")), ("down_proj", ("down_proj",)))
_NOT_DERIVED_EXAMPLES = 20
# 束の規則が仮定する並び (形からは決まらない部分)。params.fp8.expert_bundle.assumption と notes に書く
FP8_BUNDLE_ASSUMPTION = (
    "gate and up are the two halves of the expert matrix of gate_up_proj (gate first, not interleaved) and no scale "
    "is folded into the stored experts; the shapes do not tell this order, so it is assumed, not derived; on files "
    "made from another layout these rows do not measure the quantization: gate and up interleaved or swapped give a "
    "relative error of about 1 or more when gate and up are unrelated (smaller values when they are alike), and "
    "stored experts scaled by 1/d give about |1/d - 1| (0.5 for d = 2); "
    "weights that are not those of the full-precision side show the same kind of values (smaller ones when only a "
    "part of them differs); the files do not tell which; as FP8 rounds element by element, a re-quantization that "
    "reproduces every scale and code byte of such a row (requant.reproduced) shows that the assumed rows of the "
    "full-precision tensor are the ones that were quantized for that row (rows that quantize to the same bytes as the "
    "other half cannot be told apart)")
# 規則で対応づけた行の相対誤差が大きいときの読み方 (画面の注記と results.fp8 に書く)
FP8_DERIVED_LARGE_REL_ERROR_MEANING = (
    "a relative error well above that of the other FP8 rows of the same type on such a row means either that the "
    "layout the rule assumes does not hold for these files or that the weights are not those of the full-precision "
    "side; the files do not tell which; a layout in another order (gate and up interleaved or swapped) gives about 1 "
    "or more when gate and up are unrelated and less when they are alike, and stored weights scaled by 1/d give about |1/d - 1| (0.5 for d = 2), and weights that differ only in "
    f"a part give smaller values, so a relative error below {DERIVED_LARGE_REL_ERROR:g} shows neither that the "
    "layout holds nor that the weights are those of the full-precision side; a row whose re-quantization does not "
    "reproduce the bytes may come from either of these or from a quantizer that makes the scales or the codes in a "
    "way not among the ones tried (requant.rules), and the files do not tell which")
FP8_DERIVED_RULES = {
    "expert_bundle": (
        "FP8 tensors <p>.experts.<e>.gate_proj.weight / up_proj.weight / down_proj.weight (one linear layer per "
        "expert, stored (out, in); e = 0 or a decimal number of ASCII digits without leading zeros, at most 9 digits) "
        "with no full-precision tensor of the same name are compared with expert e of the stacked full-precision "
        "tensors <p>.experts.gate_up_proj [experts, 2 * I, hidden] and <p>.experts.down_proj [experts, hidden, I]: "
        "gate = rows 0 to I - 1 and up = rows I to 2 * I - 1 of the expert matrix of gate_up_proj, down = the whole "
        "expert matrix of down_proj; only when the shapes and counts allow one reading: the quantized side has the "
        "parts of the stacked tensor (gate_proj and up_proj, or down_proj) for every expert 0 to n - 1 and no other "
        "expert number, all of one shape (I, hidden) / (hidden, I), with the same I and hidden in gate_proj, up_proj "
        "and down_proj when both stacked tensors are matched, and of the readings of the stacked tensor's shape "
        "(which axis has the n experts, and whether each expert matrix is (out, in) or transposed) exactly one fits, "
        "namely the experts on the first axis with (out, in) matrices; assumption (the shapes do not tell it, and the "
        "mapping does not check it): " + FP8_BUNDLE_ASSUMPTION),
}
FP8_DERIVED_RULE = (
    "FP8 tensors not matched by name are compared with a part of another full-precision tensor only by the rules "
    "below (by_rule, rules), and only when the full-precision side has <p>.experts.gate_up_proj or "
    "<p>.experts.down_proj for their prefix <p>; each such row carries mapping (rule, full_tensor, expert, rows = the "
    "range of rows of the expert matrix for gate and up, and assumption_ref = where the assumed layout is written), "
    "and "
    "its tensor name is <full_tensor>[<expert>, <rows>] or <full_tensor>[<expert>]; a stacked full-precision tensor "
    "leaves unmatched_full only when every part of it is matched; tensors that look like a case of the rule but lack "
    "its evidence stay not matched, with the reason in not_derived; the rows matched by a rule have the declared "
    "rules applied (and fail when they fail) but do not count as covered, so the verdict is not pass while there are "
    "such rows")
FP8_NOT_DERIVED = {
    "expert_index": "the expert number in the name is not 0 or a decimal number of ASCII digits without leading zeros "
                    "of at most 9 digits, so it is not read as an expert index",
    "bundle_not_found": "the full-precision side has a stacked tensor under <p>.experts. but not the one for this "
                        "part (<p>.experts.gate_up_proj for gate_proj / up_proj, <p>.experts.down_proj for "
                        "down_proj); detail lists the full-precision tensors under <p>.experts.",
    "full_dtype": "the stacked full-precision tensor is not a 3-dimensional floating-point tensor (BF16, F16, F32, "
                  "F64)",
    "expert_count": "the quantized side does not have this part for every expert 0 to n - 1 and no other (missing "
                    "or extra expert numbers, or gate_proj and up_proj for different experts), so which expert of "
                    "the stacked tensor each one is cannot be told from the counts",
    "part_shape": "the quantized tensors of this part are not all of one 2-dimensional shape, gate_proj and up_proj "
                  "differ, or I and hidden differ between gate_proj / up_proj and down_proj",
    "bundle_shape": "no reading of the stacked tensor's shape fits n experts with expert matrices of the shape the "
                    "quantized parts give (I, hidden: [n, 2 * I, hidden] for gate_up_proj, [n, hidden, I] for "
                    "down_proj, on any axis, as stored or transposed)",
    "layout_ambiguous": "more than one reading of the stacked tensor's shape fits (the n experts on more than one "
                        "axis, or the expert matrix square enough that (out, in) and its transpose both fit), so the "
                        "layout is not determined by the shapes",
    "layout_not_supported": "the only reading of the stacked tensor's shape that fits has the experts on another "
                            "axis or the expert matrices transposed; this version reads only experts on the first "
                            "axis with (out, in) matrices",
    "name_taken": "the name of the part is already a full-precision tensor name",
}


def _readings(shape, n: int, out_: int, in_: int) -> list:
    """3 次元の形 shape を「n 本のエキスパートの (out_, in_) の行列」と読む読み方 ((エキスパートの軸, "out_in" か
    "in_out")) のうち当てはまるもの。"""
    found = []
    for ax in range(3):
        if shape[ax] != n:
            continue
        rest = tuple(int(shape[i]) for i in range(3) if i != ax)
        for orient, want in (("out_in", (out_, in_)), ("in_out", (in_, out_))):
            if rest == want and (ax, orient) not in found:
                found.append((ax, orient))
    return found


class _FP8Derive:
    """``FP8.derived_pairs`` の 1 回分 (対応・使ったフル精度側の名前・行の記録・対応づけなかった理由)。"""

    def __init__(self, full):
        self.full = full
        self.pairs: list = []
        self.used: set = set()
        self.recs: dict = {}
        self.by_rule: dict = {}
        self.examples: list = []
        self.not_derived: dict = {}

    def reject(self, code: str, name: str, detail: str | None = None):
        d = self.not_derived.setdefault(code, {"n": 0, "reason": FP8_NOT_DERIVED[code], "examples": []})
        d["n"] += 1
        if len(d["examples"]) < _NOT_DERIVED_EXAMPLES:
            d["examples"].append({"tensor": name, **({"detail": detail} if detail else {})})

    def add(self, qname: str, vname: str, base: str, rec: dict, index: int, rows) -> bool:
        try:
            self.full.add_view(vname, base, index, rows)
        except ValueError:
            taken = self.full.st.tensors.get(vname) is not None or vname in (self.full.views or {})
            self.reject("name_taken" if taken else "full_dtype", qname,
                        f"{base} is {self.full.dtype(base)}{list(self.full.shape(base))}")
            return False
        self.pairs.append((vname, qname, None))
        self.recs[(vname, qname)] = {"rule": "expert_bundle", "full_tensor": base, **rec}
        self.by_rule["expert_bundle"] = self.by_rule.get("expert_bundle", 0) + 1
        if len(self.examples) < _NOT_DERIVED_EXAMPLES:
            self.examples.append({"quant": qname, "full": vname})
        return True


def _under(fnames, full, p: str) -> str:
    xs = sorted(n for n in fnames if n.startswith(p + "."))
    return ("full-precision tensors under " + p + ".: "
            + (", ".join(f"{n[len(p) + 1:]} {full.dtype(n)}{list(full.shape(n))}" for n in xs[:8])
               + (f" and {len(xs) - 8} more" if len(xs) > 8 else "") if xs else "none"))


def _uniform_shape(quant, names) -> tuple | None:
    """names の量子化側の形がすべて同じ 2 次元ならその形 (そうでなければ None)。"""
    shapes = {tuple(int(v) for v in quant.shape(n)) for n in names}
    if len(shapes) != 1:
        return None
    s = next(iter(shapes))
    return s if len(s) == 2 else None


def _derive_fp8_experts(d: _FP8Derive, full, quant, un_q) -> None:
    fnames = set(full.names())
    groups: dict = {}
    for n in sorted(un_q):
        g = _EXPERT_W.match(n)
        if not g or not FORMAT.detect(full, None, quant, n):
            continue
        p = g["p"]
        if f"{p}.gate_up_proj" not in fnames and f"{p}.down_proj" not in fnames:
            continue                          # 束ねたテンソルが無ければこの規則の場合ではない (理由も書かない)
        groups.setdefault(p, []).append((g["e"], g["part"], n))
    for p, items in sorted(groups.items()):
        by_part: dict = {"gate_proj": {}, "up_proj": {}, "down_proj": {}}
        for es, part, n in items:
            if not EXPERT_INDEX.fullmatch(es):
                d.reject("expert_index", n, f"expert number of {len(es)} character(s)")
            else:
                by_part[part][int(es)] = n
        # 部分ごとの形 (I, hidden の読み): gate / up は (I, hidden)、down は (hidden, I)
        gu_names = list(by_part["gate_proj"].values()) + list(by_part["up_proj"].values())
        dn_names = list(by_part["down_proj"].values())
        gu_shape = _uniform_shape(quant, gu_names) if gu_names else None
        dn_shape = _uniform_shape(quant, dn_names) if dn_names else None
        cross_ok = not (gu_shape and dn_shape) or gu_shape == (dn_shape[1], dn_shape[0])
        for leaf, parts in _BUNDLES:
            mods = [(e, pt, by_part[pt][e]) for pt in parts for e in sorted(by_part[pt])]
            if not mods:
                continue
            names = [m for _e, _pt, m in mods]
            base = f"{p}.{leaf}"

            def rej(code, detail=None, names=names):
                for m in names:
                    d.reject(code, m, detail)
            if base not in fnames:
                rej("bundle_not_found", _under(fnames, full, p))
                continue
            fs, dt = tuple(int(v) for v in full.shape(base)), full.dtype(base)
            if dt not in FLOAT_FULL or len(fs) != 3:
                rej("full_dtype", f"{base} is {dt}{list(fs)}")
                continue
            sets = [set(by_part[pt]) for pt in parts]
            n_e = max(len(s) for s in sets)
            if any(s != set(range(n_e)) for s in sets):
                rej("expert_count", "; ".join(
                    f"{pt}: {len(s)} expert(s)" + (f", numbers {min(s)} to {max(s)}" if s else "")
                    for pt, s in zip(parts, sets)) + f"; {base} is {list(fs)}")
                continue
            shp = gu_shape if leaf == "gate_up_proj" else dn_shape
            if shp is None or not cross_ok:
                rej("part_shape", ", ".join(sorted({f"{list(quant.shape(m))}" for m in names}))
                    + ("" if cross_ok else f"; gate_proj / up_proj {list(gu_shape)}, down_proj {list(dn_shape)}"))
                continue
            mo, mi = (2 * shp[0], shp[1]) if leaf == "gate_up_proj" else shp
            rd = _readings(fs, n_e, mo, mi)
            det = (f"{base} is {list(fs)}; {n_e} expert(s) of ({mo}, {mi}) (out, in); readings that fit: "
                   + (", ".join(f"experts on axis {ax}, {o}" for ax, o in rd) if rd else "none"))
            if not rd:
                rej("bundle_shape", det)
                continue
            if len(rd) > 1:
                rej("layout_ambiguous", det)
                continue
            if rd[0] != (0, "out_in"):
                rej("layout_not_supported", det)
                continue
            ok = True
            for e, pt, m in mods:
                if pt == "down_proj":
                    rows, vname = None, f"{base}[{e}]"
                else:
                    i_ = shp[0]
                    rows = (0, i_) if pt == "gate_proj" else (i_, 2 * i_)
                    vname = f"{base}[{e}, {rows[0]}:{rows[1]}]"
                # 行には仮定の文そのものではなく、その置き場を書く (キーの名前は EXL3 の mapping.assumption = 文そのもの
                # と分ける)
                rec = {"expert": e, **({"rows": list(rows)} if rows else {}),
                       "assumption_ref": "params.fp8.expert_bundle.assumption"}
                ok = d.add(m, vname, base, rec, e, rows) and ok
            if ok:                            # 束のすべての部分を対応づけたときだけ、対応しなかった名前から外す
                d.used.add(base)


def _fp8_derived_summary(full, quant) -> dict | None:
    c = full.__dict__.get("_fp8_derived")
    if not c or c["quant"] is not quant:
        return None
    return c["summary"]


def _bundle_rows(rows) -> list:
    """名前の規則 (expert_bundle) で対応づけた FP8 の対の行 (測れたかどうか・行の種別によらない。未対応・形の不一致・
    フル精度側に有限でない値・上限で飛ばした行も含む)。EXL3 の同じ名前の規則の行 (mapping.assumption) は含まない。"""
    return [r for r in rows or () if (r.get("mapping") or {}).get("rule") == "expert_bundle"
            and "assumption_ref" in r["mapping"] and r.get("quant_dtype") in FP8_DTYPES + ("U8", "I8")]


def _is_measured(r: dict) -> bool:
    return r.get("kind") == "fp8" and "stats" in r


def _bundle_measured(rows) -> list:
    return [r for r in _bundle_rows(rows) if _is_measured(r)]


def _bundle_not_measured(rows) -> list:
    """規則で対応づけたが FP8 として測れなかった行 (未対応・形の不一致・有限でない値・上限で飛ばした、など)。"""
    return [r for r in _bundle_rows(rows) if not _is_measured(r)]


def _bundle_summary(rows) -> dict | None:
    """results.fp8.expert_bundle (規則で対応づけた行があるときだけ)。"""
    br = _bundle_rows(rows)
    if not br:
        return None
    meas = [r for r in br if _is_measured(r)]
    rq = [r["requant"] for r in meas if (r.get("requant") or {}).get("attempted")]
    rel = sorted(r["stats"].get("tensor_rel_error") for r in meas if r["stats"].get("tensor_rel_error") is not None)
    large = sorted((r for r in meas if (r["stats"].get("tensor_rel_error") or 0.0) >= DERIVED_LARGE_REL_ERROR),
                   key=lambda r: r["tensor"])
    out = {"n_rows": len(br), "n_measured": len(meas),
           "requant": {"n_attempted": len(rq), "n_reproduced": sum(1 for x in rq if x.get("reproduced"))},
           "tensor_rel_error": {"min": rel[0] if rel else None, "max": rel[-1] if rel else None},
           "rule": "rows matched by the rule expert_bundle of mapping.fp8.derived (the stacked full-precision tensor "
                   "read per expert); n_measured = measured as FP8; requant counts their re-quantization; they have "
                   "the declared rules applied but are not counted as covered (params.fp8.expert_bundle.judgement)"}
    if large:
        out["derived_rel_error_large"] = {
            "n_tensors": len(large), "rel_error_at_least": DERIVED_LARGE_REL_ERROR,
            "examples": [r["tensor"] for r in large][:20],
            "rule": ("rows matched by expert_bundle whose tensor_rel_error is at least rel_error_at_least; this "
                     "bound is a mark for the record, not a pass or fail threshold, and the verdict does not use "
                     "it; " + FP8_DERIVED_LARGE_REL_ERROR_MEANING)}
    return out


def _qtype_of(r: dict) -> str:
    return r.get("quant_type") or r.get("quant_dtype")


BUNDLE_UNIT = "{} (matched by expert_bundle)"       # 規則で対応づけて測った行の被覆の単位 (型ごと)
BUNDLE_NOT_MEASURED_UNIT = "{} (matched by expert_bundle, not measured)"   # 規則で対応づけて測れなかった行 (型ごと)
NOT_DERIVED_UNIT = "FP8 experts not matched (expert_bundle)"
FP8_BUNDLE_JUDGEMENT = (
    "rows matched by expert_bundle are measured, re-quantized and checked against the declared rules like other FP8 "
    "rows, and fail when a rule fails, but they are not counted as covered: their unit '<type> (matched by "
    "expert_bundle)' stays in declaration_check.coverage.uncovered, so the verdict is at most not_judged while there "
    "are such rows (the layout of the stacked tensor is partly assumed); a matched row that could not be measured "
    "(unsupported, shape mismatch, values that are not finite on the full-precision side, or skipped by "
    "max_tensor_elements) counts as unsupported and fails allow_unsupported = false, and with allow_unsupported = true "
    "its unit '<type> (matched by expert_bundle, not measured)' stays uncovered, so it is not a pass either; FP8 tensors that look like a case of the "
    "rule but were not matched (mapping.fp8.derived.not_derived) stay uncovered even with allow_unmatched = true")


class FP8(QuantFormat):
    kind = "fp8"
    has_scale = True
    results_key = "fp8"

    def detect(self, full, fn, quant, qn) -> bool:
        if quant.kind != "safetensors":
            return False
        dt = quant.dtype(qn)
        if dt in FP8_DTYPES:
            return True
        return dt in ("U8", "I8") and _fp8_config(quant) and not _has_fp4_global_scale(quant.st, qn)

    def is_aux_name(self, name: str, quant=None) -> bool:
        leaf = name.rsplit(".", 1)[-1]
        return leaf in WEIGHT_SCALE_LEAVES or leaf.endswith("_scale_inv")

    def used_aux_tensors(self, quant) -> set:
        """FP8 の重みの復元に使われるスケール用テンソル (ヘッダだけを見る)。"""
        st = quant.st
        fp8_cfg = _fp8_config(quant)
        used = set()
        for n in st.names():
            if is_aux_name_any(n, is_activation_scale):
                continue
            dt = st[n].dtype
            if dt in FP8_DTYPES or (dt in ("U8", "I8") and fp8_cfg
                                    and not _has_fp4_global_scale(st, n)):
                sn, _ = iox.find_scale_tensor(st, n)
                if sn is not None:
                    used.add(sn)
        return used

    def measure(self, ctx: MeasureContext):
        quant, qn, tr, X, row = ctx.quant, ctx.qn, ctx.tr, ctx.X, ctx.row
        want, pieces, requant = ctx.want, ctx.pieces, ctx.requant
        mk, align = None, 1
        if tr is not None:
            X = ige.apply_transform(X, tr)
        st = quant.st
        res = iox.resolve_fp8(st, qn, quant.config)
        codes_raw = io.load_raw(st[qn])
        sc = res["scale"]
        data_check = _format_data_check(codes_raw, sc["kind"], X.shape, sc.get("block"))
        cand_fmts = [res["format"]] if res["format"] else ["e4m3", "e5m2"]
        scale_full = None
        scale_u = 0.0
        stored_grid = None
        if (sc["kind"] in ("block", "channel", "tensor")
                and sc.get("dtype") not in SCALE_FLOAT_DTYPES):
            # 整数の型のスケール (MXFP8 の E8M0 の指数など) は読まない (値の意味が浮動小数のスケールと違う)
            row.update({"kind": "unsupported",
                        "reason": f"scale dtype {sc.get('dtype')} is not a floating-point scale "
                                  f"(e.g. E8M0 exponents of MXFP8); not supported",
                        "scheme": res})
            return None
        if sc["kind"] in ("block", "channel", "tensor"):
            s = io.load_tensor(st[sc["name"]])
            stored_grid = s
            scale_full = iox.expand_scale(s, sc["kind"], X.shape, sc.get("block"))
            scale_u = _fp8_scale_u(sc["dtype"])
        elif sc["kind"] != "absent":
            row.update({"kind": "unsupported", "reason": f"unrecognized scale layout {sc}",
                        "scheme": res})
            return None
        per_fmt = {}
        alt_by = {}
        mk_by = {}
        best = None
        C = np.asarray(codes_raw).reshape(X.shape) if pieces else None
        # BF16 の組で再現しうる F32 のスケールの行だけ、BF16 の幅でも同じ走査で数えておく (使うのは再量子化で BF16 の組が
        # 全バイトを再現したときだけ。_apply_bf16_rule_width)
        alt_u = (FP8_BF16_RULE_U if requant and sc.get("dtype") == "F32"
                 and _bf16_rule_applies(row.get("full_dtype"), "F32") else None)
        for f in cand_fmts:
            F = io.FP8_FORMATS[f]
            if sc["kind"] == "absent":
                qv = io.decode_float_codes(codes_raw, F).reshape(X.shape)
                fmax = iox.float_format_max(F)
                names = ["unit"] + (["amax_tensor", "amax_channel", "ls_tensor", "ls_channel"]
                                    if X.ndim == 2 else ["amax_tensor"])
                cres = {}
                bestc = None
                for cn in names:
                    sfull = _scale_candidate(cn, X, np.where(np.isfinite(qv), qv, 0.0), fmax)
                    cst, _, _, _ = measure_grid(X, codes_raw, sfull, F, 0.0, False)
                    cres[cn] = {"n_over_half": cst["n_over_half"],
                                "frac_over_half": cst["frac_over_half"],
                                "mean_dev_steps": cst["mean_dev_steps"],
                                "rms_abs_error": cst["rms_abs_error"]}
                    key = (cst["n_over_half"], cst["rms_abs_error"] or 0.0)
                    if bestc is None or key < bestc[0]:
                        bestc = (key, cn, sfull)
                stats, D, N, NI = measure_grid(X, codes_raw, bestc[2], F, 0.0, want)
                stats["scale_estimated"] = True
                stats["scale_estimate"] = bestc[1]
                stats["scale_candidates"] = cres
                stats["blocks"] = None
                stats["blocks_note"] = ("no scale tensor in file (scale estimated from x); "
                                        "step ratio not evaluable")
                if pieces:
                    mk_by[f] = (lambda e, a, b, X=X, C=C, S=bestc[2], F=F: measure_grid(
                        _sel(X, e, a, b), _sel(C, e, a, b), _sel(S, e, a, b), F, 0.0,
                        True)[1:])
            elif X.ndim != 2:
                stats, D, N, NI = measure_grid(X, codes_raw, scale_full, F, scale_u, want)
                stats["blocks"] = None
                stats["blocks_note"] = "not a 2-D tensor; block statistics not computed"
                stats["scale_estimated"] = False
                if pieces:
                    mk_by[f] = (lambda e, a, b, X=X, C=C, S=scale_full, F=F: measure_grid(
                        _sel(X, e, a, b), _sel(C, e, a, b), _sel(S, e, a, b), F, scale_u,
                        True)[1:])
            else:
                fmax = float(iox.float_format_max(F))
                exp_grid = _block_amax(X, sc["kind"], sc.get("block")).astype(np.float64) / fmax
                blk = {"kind": sc["kind"], "block": sc.get("block")}
                stats, D, N, NI = measure_grid(X, codes_raw, scale_full, F, scale_u, want,
                                               blocks=blk, exp_scale=exp_grid, alt_scale_u=alt_u)
                alt_by[f] = stats.pop("_alt_u", None)
                sums = stats.pop("_block_sums")
                stats["blocks"] = _fp8_block_stats(res, sums, np.asarray(stored_grid).reshape(
                    sums["err2"].shape), exp_grid.reshape(sums["err2"].shape))
                stats["scale_estimated"] = False
                if pieces:
                    br = sc["block"][0] if sc["kind"] == "block" else 1
                    align = br

                    def mkf(e, a, b, X=X, C=C, S=scale_full, F=F, eg=exp_grid, br=br,
                            kind=sc["kind"], blk=blk):
                        if kind == "block":
                            egs = eg[a // br: -(-b // br)]
                        elif kind == "channel":
                            egs = eg[a:b]
                        else:
                            egs = eg
                        return measure_grid(X[a:b], C[a:b], S[a:b], F, scale_u, True,
                                            blocks=blk, exp_scale=egs)[1:]
                    mk_by[f] = mkf
            per_fmt[f] = stats
            key = stats["rms_abs_error"] if stats["rms_abs_error"] is not None else math.inf
            if best is None or key < best[0]:
                best = (key, f, D, N, NI)
            else:
                del D, N, NI
        _, fbest, D, N, NI = best
        mk = mk_by.get(fbest)
        row["scheme"] = {**res, "format_used": fbest,
                         "format_estimated": res["format"] is None,
                         "format_data_check": data_check}
        if res["format"] is None:
            row["scheme"]["format_by_interpretation"] = {
                f: {"rms_abs_error": per_fmt[f]["rms_abs_error"],
                    "n_over_half": per_fmt[f]["n_over_half"]} for f in per_fmt}
        row["stats"] = per_fmt[fbest]
        if requant:
            if sc["kind"] == "absent":
                row["requant"] = {"attempted": False,
                                  "reason": "no scale tensor in file; quantizer rule unknown"}
            else:
                row["requant"] = fp8_requant(X, codes_raw, io.FP8_FORMATS[fbest], res, st,
                                             full_dtype=row.get("full_dtype"))
                _apply_bf16_rule_width(row, alt_by.get(fbest))
        else:
            row["requant"] = {"attempted": False, "reason": "requant disabled (requant=False)"}
        if not pieces:
            del scale_full
        return X, D, N, NI, mk, align

    def results_summary(self, rows: list):
        fp8_rows = [r for r in rows if r.get("kind") == "fp8"]
        fp8 = None
        if fp8_rows:
            fmt_c: dict = {}
            stat_c: dict = {}
            sk: dict = {}
            ev: dict = {}
            for r in fp8_rows:
                s = r["scheme"]
                fmt_c[s["format_used"]] = fmt_c.get(s["format_used"], 0) + 1
                stat_c[s["format_status"]] = stat_c.get(s["format_status"], 0) + 1
                k = s["scale"]["kind"] + (f":{s['scale'].get('block')}" if s["scale"].get("block") else "")
                k += f":{s['scale'].get('dtype')}" if s["scale"].get("dtype") else ""
                sk[k] = sk.get(k, 0) + 1
                for e in s["format_evidence"]:
                    key = f"{e['source']}={e['value']}->{e['format']}"
                    ev[key] = ev.get(key, 0) + 1
            fp8 = {"n_tensors": len(fp8_rows), "format_used": dict(sorted(fmt_c.items())),
                   "format_status": dict(sorted(stat_c.items())),
                   "format_evidence": dict(sorted(ev.items())),
                   "scale_layout": dict(sorted(sk.items())),
                   "n_format_estimated": sum(1 for r in fp8_rows if r["scheme"]["format_estimated"]),
                   "n_scale_estimated": sum(1 for r in fp8_rows if r["stats"].get("scale_estimated")),
                   "requant": _requant_summary(fp8_rows)}
        bs = _bundle_summary(rows)
        if bs is not None:                      # 規則で対応づけた行があるときだけ (無い入力は変わらない)
            fp8 = {**(fp8 or {}), "expert_bundle": bs}
        return fp8

    def derived_pairs(self, full, quant, un_f, un_q):
        """同名で対応しなかったエキスパートごとの FP8 の線形層を、``FP8_DERIVED_RULES`` の規則でフル精度側の束ねた
        テンソルの一部に対応づける。部分は ``Source.add_view`` の名前で読む。規則の場合に見えて根拠が足りないものは
        対応づけず、理由を記録する (``mapping_info`` の ``derived.not_derived``)。同じ読み口の組で 2 度呼ばれたら 1 度目の
        結果を返す。規則の場合が無い入力では None (何も足さず、何も記録しない)。"""
        if getattr(full, "kind", None) != "safetensors" or getattr(quant, "kind", None) != "safetensors":
            return None
        c = full.__dict__.get("_fp8_derived")
        if c and c["quant"] is quant:
            return c["out"]
        d = _FP8Derive(full)
        _derive_fp8_experts(d, full, quant, un_q)
        if not d.pairs and not d.not_derived:
            return None
        if d.recs:
            full.derived = {**(full.derived or {}), **d.recs}
        summary = {"n_pairs": len(d.pairs), "by_rule": dict(sorted(d.by_rule.items())), "rule": FP8_DERIVED_RULE,
                   "rules": dict(FP8_DERIVED_RULES)}
        if d.examples:
            summary["examples"] = d.examples
        if d.not_derived:
            summary["not_derived"] = dict(sorted(d.not_derived.items()))
        out = (d.pairs, d.used) if d.pairs else None
        full._fp8_derived = {"quant": quant, "out": out, "summary": summary}
        return out

    def mapping_info(self, full, quant, un_f, un_q) -> dict:
        der = _fp8_derived_summary(full, quant)
        return {"fp8": {"derived": der}} if der is not None else {}

    def uncovered_not_compared(self, results: dict, allowed: set) -> tuple:
        """規則 (expert_bundle) で対応づけて測った行の単位 (型ごと) は、宣言の規則がかかっても被覆の外 (pass にしない)。
        規則の場合に見えて対応づけなかったものは、allow_unmatched が true のとき被覆の外 (false なら allow_unmatched の
        規則で fail になるので足さない)。該当の無い入力では ({}, None)。"""
        units: dict = {}
        meas = _bundle_measured(results.get("rows"))
        nmeas = _bundle_not_measured(results.get("rows"))
        by_t: dict = {}
        for r in meas:
            by_t[_qtype_of(r)] = by_t.get(_qtype_of(r), 0) + 1
        for t, n in sorted(by_t.items()):
            units[BUNDLE_UNIT.format(t)] = (
                f"{n} FP8 tensor(s) of type {t} were matched to a part of a stacked full-precision tensor by the rule "
                "expert_bundle (mapping.fp8.derived), whose layout is partly assumed (params.fp8.expert_bundle); the "
                "declared rules are applied to them, but they are not counted as covered, which is not a pass")
        # 規則で対応づけて測れなかった行も、allow_* の値によらず被覆の外 (allow_unsupported = true で pass にしない)
        by_n: dict = {}
        for r in nmeas:
            by_n[_qtype_of(r)] = by_n.get(_qtype_of(r), 0) + 1
        for t, n in sorted(by_n.items()):
            units[BUNDLE_NOT_MEASURED_UNIT.format(t)] = (
                f"{n} FP8 tensor(s) of type {t} were matched to a part of a stacked full-precision tensor by the rule "
                "expert_bundle (mapping.fp8.derived) but could not be measured (unsupported, shape mismatch, values "
                "that are not finite on the full-precision side, or skipped; results.rows[].kind and reason); they "
                "count as unsupported, and with allow_unsupported = true they are not judged, which is not a pass")
        der = (((results.get("mapping") or {}).get("fp8") or {}).get("derived") or {})
        n_nd = sum(v.get("n", 0) for v in (der.get("not_derived") or {}).values())
        if n_nd and "allow_unmatched" in allowed:
            units[NOT_DERIVED_UNIT] = (
                f"{n_nd} FP8 tensor(s) look like a case of the rule expert_bundle but were not matched "
                "(mapping.fp8.derived.not_derived), and allow_unmatched = true takes them out of the fail rule; they "
                "are not judged, which is not a pass")
        if not units:
            return {}, None
        parts = []
        if meas:
            parts.append(f"{len(meas)} FP8 tensor(s) were matched by the rule expert_bundle (mapping.fp8.derived) "
                         "and are not counted as covered")
        if nmeas:
            parts.append(f"{len(nmeas)} FP8 tensor(s) matched by the rule expert_bundle were not measured "
                         "(results.rows[].kind and reason) and are not counted as covered")
        if NOT_DERIVED_UNIT in units:
            parts.append(f"{n_nd} FP8 tensor(s) that look like a case of that rule were not matched and "
                         "allow_unmatched = true makes them not judged")
        lead = ("; ".join(parts) + "; not judged is not a pass, and they stay uncovered whatever rules are declared "
                "(declaration_check.coverage.uncovered)")
        return units, lead

    def verdict_notes(self, results: dict) -> list:
        """規則で対応づけた行・対応づけなかったものがあるときの注記 (1 行。無い入力では何も足さない)。"""
        bvn = _bf16_rule_verdict_notes(results.get("rows"))
        der = (((results.get("mapping") or {}).get("fp8") or {}).get("derived") or {})
        if not der:
            return bvn
        out = []
        bs = (results.get(self.results_key) or {}).get("expert_bundle")
        if der.get("n_pairs"):
            txt = (f"{der['n_pairs']} tensor(s) were matched to a part of a stacked full-precision tensor by the rule "
                   "expert_bundle (mapping.fp8.derived)")
            if bs:
                n_nm = bs["n_rows"] - bs["n_measured"]
                txt += (f"; {bs['n_measured']} measured" + (f", {n_nm} not measured" if n_nm else "")
                        + f", {bs['requant']['n_reproduced']} of "
                        f"{bs['requant']['n_attempted']} re-quantized reproduced the bytes")
                large = bs.get("derived_rel_error_large")
                if large:
                    txt += (f"; {large['n_tensors']} of them have a relative error of {large['rel_error_at_least']:g} "
                            "or more (results.fp8.expert_bundle.derived_rel_error_large; a mark for the record, not a "
                            "pass or fail threshold)")
            # 相対誤差の読み方は、測れた行があるときだけ (測れた行が 0 本なら読む相対誤差が無い)
            meaning = ("; " + FP8_DERIVED_LARGE_REL_ERROR_MEANING) if bs and bs["n_measured"] else ""
            out.append(txt + "; they are not counted as covered, so the verdict is not pass" + meaning
                       + " (results.rows[].mapping)")
        nd = der.get("not_derived") or {}
        if nd:
            out.append(f"{sum(v['n'] for v in nd.values())} FP8 tensor(s) that look like a case of expert_bundle were "
                       "not matched (" + ", ".join(f"{k}: {v['n']}" for k, v in nd.items())
                       + "; mapping.fp8.derived.not_derived)")
        return ["FP8: " + ". ".join(out)] + bvn

    def params_extra_for(self, rows, full, quant) -> dict:
        out = self.params_extra(rows)
        der = _fp8_derived_summary(full, quant)
        if der is None and not _bundle_rows(rows):
            return out                          # 規則の場合が無い入力は従来のまま
        fp = dict(out.get("fp8") or {})
        fp["expert_bundle"] = {"rule": FP8_DERIVED_RULES["expert_bundle"], "assumption": FP8_BUNDLE_ASSUMPTION,
                               "judgement": FP8_BUNDLE_JUDGEMENT,
                               "rel_error_large": {"at_least": DERIVED_LARGE_REL_ERROR,
                                                   "meaning": FP8_DERIVED_LARGE_REL_ERROR_MEANING}}
        return {**out, "fp8": fp}

    def notes_for(self, rows, full, quant) -> list:
        out = self.notes(rows)
        if _fp8_derived_summary(full, quant) is None and not _bundle_rows(rows):
            return out
        return out + [
            "FP8: per-expert FP8 tensors whose full-precision weights are stacked in one tensor are matched only by "
            "the rule expert_bundle (params.fp8.expert_bundle; mapping.fp8.derived), when the shapes and counts allow "
            "a single reading; the order of gate and up in gate_up_proj is assumed (gate first, not interleaved), "
            "not derived, and a re-quantization that reproduces the bytes of such a row confirms it for that row (unless "
            "gate and up quantize to the same bytes)",
            "FP8: " + FP8_BUNDLE_JUDGEMENT]

    def params_expected_step(self, rows=None) -> dict:
        return {"fp8": "scale = amax(block) / format max (same block layout as the stored scale)"}

    def params_extra(self, rows=None) -> dict:
        if not _fp8_rows(rows):
            return {}
        sdesc = dict(FP8_SCALE_RULES + (FP8_BF16_SCALE_RULE, FP8_POW2_SCALE_RULE))
        cdesc = dict(FP8_CODE_OPS + (FP8_BF16_CODE_OP,))
        return {"fp8": {
            "requant_rules": {tag: f"{sdesc[st]}; {cdesc[op]}"
                              + (f"; {FP8_BF16_RULE_CONDITION}" if tag == FP8_BF16_RULE else "")
                              + (f"; {FP8_POW2_RULE_NOTE}" if tag in FP8_POW2_RULES else "")
                              for tag, st, op in FP8_REQUANT_RULES},
            "requant_order": "the rules are tried in this order: " + ", ".join(t for t, _, _ in FP8_REQUANT_RULES)
                             + " (x / scale under every float32 scale rule first; the keys of requant_rules and of "
                             "requant.rules may be listed in another order, e.g. sorted by name in a written report) and "
                             "the first one that reproduces every scale and code byte of the tensor is recorded in "
                             "reproduced_by; when that rule uses x / scale, x * (1 / scale) is also evaluated "
                             "(checked_after_reproduction) with the same scale rule and then with any other scale rule "
                             "whose scale bytes all match and whose float32 scale differs (stopping at the first "
                             "that reproduces), and "
                             "requant.code_ops_reproducing lists the code constructions that reproduce; the rule "
                             + FP8_BF16_RULE + " is " + FP8_BF16_RULE_CONDITION + ", so it is not evaluated on a "
                             "tensor that a float32 rule reproduces; the last rules, " + " and ".join(FP8_POW2_RULES)
                             + ", are tried after all the others on any tensor (" + FP8_POW2_RULE_NOTE + "), and when "
                             "the first of them reproduces, the second is evaluated too (checked_after_reproduction) "
                             "but no other scale rule is; when one of the first four rules reproduces, the "
                             "power-of-two scale rule is not among the scale rules evaluated with x * (1 / scale)",
            "requant_rule_conditions": {FP8_BF16_RULE: {
                "full_dtype": list(FP8_BF16_RULE_FULL_DTYPES), "scale_dtype": list(FP8_BF16_RULE_SCALE_DTYPES),
                "after": "none of the float32 rules reproduced the bytes"}},
            "code_rule": FP8_CODE_RULE,
            "beyond_scale_rounding_u": _beyond_u_params(rows),
        }}

    def notes(self, rows) -> list:
        out = []
        bw = _bf16_width_rows(rows)
        if bw:                                  # BF16 の幅が当たった行があるときだけ (無い入力は変わらない)
            n_kept = sum(r["stats"]["bf16_rule_width"]["n_over_half_unexplained_at_u_without"] for r in bw)
            out.append(f"FP8: {len(bw)} tensor(s) with F32 scales had every scale and code byte reproduced only by the "
                       f"rule {FP8_BF16_RULE}; for them alone over-half elements and code mismatches are counted "
                       "with u = 2^-8 (the bfloat16 rounding) instead of 2^-22 (params.fp8.beyond_scale_rounding_u), "
                       "because a reproduced tensor's bytes are fixed by the full-precision values; the "
                       f"{n_kept} over-half element(s) that the F32 width does not explain stay counted in "
                       "results.rows[].stats.bf16_rule_width, and n_over_half, frac_over_half and max_dev_steps are not "
                       "changed")
        if not _code_op_mixed(_reproduced_ops(_fp8_rows(rows))):
            return out
        return out + ["FP8: in this input some tensors were reproduced only with codes made as x / scale and others only "
                "as x * (1 / scale), in float32, under every scale rule whose bytes match the stored scales "
                "(results.fp8.requant.reproduced_by_code_op; tensors whose codes fit both are counted as either; "
                "the rule " + FP8_BF16_RULE + " is tried only on tensors that no float32 rule reproduces, so these "
                "counts do not say whether it would also reproduce them); "
                "one quantizer normally uses one of them, so a mix may mean that the tensors "
                "come from different quantization runs or tools; the verdict is not changed"]


def _fp8_rows(rows) -> list:
    return [r for r in rows or () if r.get("kind") == "fp8"]


def _bf16_rule_rows(rows) -> list:
    """BF16 の組 (``FP8_BF16_RULE``) で再現した FP8 の行 (スケールの dtype によらない。規則の行も含む)。"""
    return [r for r in _fp8_rows(rows) if (r.get("requant") or {}).get("reproduced_by") == [FP8_BF16_RULE]]


def _bf16_width_rows(rows) -> list:
    """BF16 の組で再現した F32 のスケールの行で、幅を BF16 の幅にした行 (stats.bf16_rule_width がある行)。"""
    return [r for r in _fp8_rows(rows) if "bf16_rule_width" in (r.get("stats") or {})]


def _beyond_u_params(rows) -> dict:
    """params.fp8.beyond_scale_rounding_u。規則はいつも同じ文で書き、末尾だけ、この入力に幅を当てた行があるかで分ける。"""
    tail = ("this input has such tensors (results.rows[].stats.bf16_rule_width)" if _bf16_width_rows(rows) else
            "this input has no such tensors, so its F32 scales are all counted with u = 2^-22")
    return {"F32": SCALE_U_F32, "F32_reproduced_by_bf16_rule": FP8_BF16_RULE_U,
            "note": "F32 scales: u = 2^-22 (the quantizer forms the scale, its reciprocal and x / scale or "
                    "x * (1 / scale) in float32); other scale dtypes: the unit roundoff of the scale dtype "
                    "(params.beyond_scale_rounding); F32 scales of a tensor whose every scale and code byte was "
                    "reproduced by the rule " + FP8_BF16_RULE + " (and by no float32 rule): u = 2^-8 "
                    "(F32_reproduced_by_bf16_rule), as for bfloat16 scales, because that rule rounds the scale and "
                    "x / scale to bfloat16, which can put a code up to about 1/32 of a step beyond half a step; "
                    "the width is applied only after the bytes are reproduced, so it admits no other bytes for those "
                    "tensors (they are fixed by the full-precision values), and it is not applied to tensors that "
                    "were not re-quantized (so a run without re-quantization keeps u = 2^-22), were not reproduced, "
                    "or were reproduced by a float32 rule; on the tensors counted with u = 2^-8, "
                    "n_over_half_beyond_scale_rounding, n_over_half_unexplained and n_code_mismatch_unexplained are "
                    "the counts with u = 2^-8 (results.rows[].stats.bf16_rule_width keeps the counts with "
                    "u = 2^-22), while n_over_half, frac_over_half, max_dev_steps and n_code_mismatch are not "
                    "changed; " + tail}


def _bf16_rule_verdict_notes(rows) -> list:
    """BF16 の組で再現した行があるときの verdict の注記 (1 行。無い入力では何も足さない)。"""
    br = _bf16_rule_rows(rows)
    if not br:
        return []
    k = len(_bf16_width_rows(rows))
    txt = (f"FP8: {len(br)} tensor(s) were reproduced only by the rule {FP8_BF16_RULE}, which rounds the scale and "
           "x / scale to bfloat16, and by no float32 rule (results.fp8.requant.reproduced_by); such codes can differ "
           "from x / scale rounded to nearest in float32 by one neighbouring value in a few % of the elements (in "
           "blocks whose bfloat16 scale is a normal number)")
    if k:
        has = "1 of them has an F32 scale and is" if k == 1 else f"{k} of them have F32 scales and are"
        txt += (f"; {has} counted with the bfloat16 width u = 2^-8 "
                "(results.rows[].stats.bf16_rule_width)")
    return [txt]


def _reproduced_ops(fp8_rows) -> dict:
    """再現した行の符号の作り方ごとの本数: div (float32 の x / s だけで再現)、mul_recip (float32 の x * (1 / s) だけで
    再現)、either (float32 のどちらの作り方でも再現。スケールのバイトが合う規則の中で、x / s で再現した規則と x * (1 / s)
    で再現した規則は違ってもよい)、div_bf16 (BF16 の組で再現。float32 の 4 組のどれでも再現しなかったテンソルにだけ
    試すので「float32 の作り方では再現しない」と同じ)。float32 の組で再現したテンソルに BF16 の組は試さないので、div・
    mul_recip・either の本数は BF16 の組でも再現するかを言わない。2 のべき乗のスケールの組 (``FP8_POW2_RULES``) で再現した
    テンソルは、2 つの作り方が同じ値になるので、ふつう either に入る (実際に両方を数えた結果。1 / s が inf のブロックが
    あるときだけ div か mul_recip)。"""
    out: dict = {}
    for r in fp8_rows:
        ops = (r.get("requant") or {}).get("code_ops_reproducing")
        if ops:
            k = ops[0] if len(ops) == 1 else "either"
            out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items()))


def _code_op_mixed(ops: dict) -> bool:
    # float32 の 2 つの作り方の間だけで数える (div_bf16 は数えない。_reproduced_ops の説明)
    return bool(ops.get("div")) and bool(ops.get("mul_recip"))


def _requant_summary(fp8_rows) -> dict:
    """results.fp8.requant: 再量子化を試みた本数・再現した本数と、再現した規則ごと・符号の作り方ごとの本数。"""
    rq = [r["requant"] for r in fp8_rows if (r.get("requant") or {}).get("attempted")]
    by: dict = {}
    for x in rq:
        for t in x.get("reproduced_by") or ():
            by[t] = by.get(t, 0) + 1
    return {"n_attempted": len(rq), "n_reproduced": sum(1 for x in rq if x.get("reproduced")),
            "reproduced_by": dict(sorted(by.items())),
            "reproduced_by_code_op": _reproduced_ops(fp8_rows),
            "code_op_mixed": _code_op_mixed(_reproduced_ops(fp8_rows))}


FORMAT = FP8()
