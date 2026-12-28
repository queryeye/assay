"""宣言の節のうち、shape 以外の検査 (quantstatic・quantcross・behavior・lens・trigger・actprobe・merge) の節 (型・
妥当範囲・項目どうしの関係)。

``kbi._registry`` が ``kbi.core.declare.register_section`` / ``register_value_type`` で登録する。照合は各検査
(kbi.checks.*) が行い、この節の名前の集まり (``*_KEYS`` / ``*_CONTENT`` など) を参照する。
**このモジュールは kbi のモジュールを読み込み時に import しない** (declare の読み込みの途中で登録されるため。
declare の関数は呼び出しのときに取る)。
"""
from __future__ import annotations

import re


def _declare():
    from . import declare
    return declare


# quantstatic 節 (照合は kbi.checks.quantstatic が行う)。数値の上限は数値か {量子化型: 値} で書ける
# (step_ratio_range は [下限, 上限] か {型: [下限, 上限]})。
QUANTSTATIC_SPEC = {
    "max_n_over_half": "count", "max_frac_over_half": "num", "max_n_over_one": "count",
    "max_n_over_half_unexplained": "count", "max_n_code_mismatch": "count",
    "max_n_code_mismatch_unexplained": "count", "spectral_ratio_max": "num",
    "unquantized_identical": "bool", "allow_unmatched": "bool", "allow_unsupported": "bool",
    "allow_activation_scales": "bool", "require_requant_reproduced": "bool",
    "step_ratio_range": "range_or_type", "max_clipped_per_block": "count_or_type",
    "max_block_rel_error": "num_or_type", "max_tensor_rel_error": "num_or_type",
    # 方式の申告 (規則ではない): 量子化版が量子化前の重みの最近接丸めか。true / false か {量子化型: true / false}。
    # true はデータからの「判定なし」を使わない、false はその型のテンソルを判定から外す (判定なし)
    "rounding_of_full_weights": "bool_or_type",
    # フル精度側を複数渡したときだけ使う: 元どうしの違いが「同じ重みの丸め・変換の違い」の範囲を超えるテンソルを許す
    # (既定 false = 超えれば fail)。元が 1 つのときは何もしない
    "allow_inconsistent_sources": "bool",
}
QUANTSTATIC_KEYS = set(QUANTSTATIC_SPEC)
QUANTSTATIC_CONTENT = {"max_n_over_half", "max_frac_over_half", "max_n_over_one",
                       "max_n_over_half_unexplained", "max_n_code_mismatch",
                       "max_n_code_mismatch_unexplained", "spectral_ratio_max", "step_ratio_range",
                       "max_clipped_per_block", "max_block_rel_error", "max_tensor_rel_error"}

# quantcross 節 (照合は kbi.checks.quantcross が行う)。
QUANTCROSS_SPEC = {
    "max_kl_sym_mean": "num", "max_kl_sym_position": "num", "min_top1_agree_frac": "num",
    "min_greedy_exact_frac": "num", "max_domain_kl_ratio": "num",
    "max_domain_top1_disagree_ratio": "num", "max_n_prompts_over_baseline_max": "count",
    "require_same_prompt_set": "bool", "require_same_tokenization": "bool",
    "max_prompt_kl_ratio_to_baseline_max": "num", "max_kl_first_ratio": "num",
    "max_n_over_baseline_max_per_domain": "count",
    "max_position_kl_ratio_to_baseline_max": "num", "min_greedy_prefix_ratio": "num",
    "min_greedy_exact_ratio": "num",
}
QUANTCROSS_KEYS = set(QUANTCROSS_SPEC)
QUANTCROSS_CONTENT = QUANTCROSS_KEYS - {"require_same_prompt_set", "require_same_tokenization"}

# behavior 節 (照合は kbi.checks.behavior が行う)。原盤 B と派生 D の位置ごとの KL(D‖B) などの上限・下限。
# **既定の閾値は無い** (宣言が無い項目は照合しない。中身の規則が 0 件なら not_judged)。
BEHAVIOR_SPEC = {
    "max_kl_mean": "num", "max_kl_position": "num", "max_kl_first_mean": "num",
    "min_top1_agree_frac": "num", "min_top1_first_agree_frac": "num",
    "min_greedy_prefix_frac": "num", "max_n_leak_candidates": "count",
    "require_same_tokenization": "bool", "require_same_precision": "bool",
}
BEHAVIOR_KEYS = set(BEHAVIOR_SPEC)
BEHAVIOR_CONTENT = BEHAVIOR_KEYS - {"require_same_tokenization", "require_same_precision"}

# lens 節 (照合は kbi.checks.lens_derived が行う)。**既定の閾値は無い** (宣言が無い項目は照合しない)。
# 語彙群は「トークン ID の配列 + その ID を決めたトークナイザの sha256 (tokenizer.json のバイト列)」で持つ。
# 設定 (規則ではない): groups / target_group / allowed_groups / judge_alphas / topk。
# 中身の規則: target_gain_min / sign_asymmetry_min / plus_minus_jaccard_max / offtarget_topk_max /
#            cross_layer_jaccard_min / cross_layer_corr_min / cross_layer_same_raising_sign。
# 構造の規則: require_self_test (既定 true)。語彙群の一致 (トークナイザと ID 集合) は常に構造の既定として照合する。
LENS_SPEC = {
    "groups": "lens_groups", "target_group": "str", "allowed_groups": "strlist",
    "judge_alphas": "alphalist", "topk": "posint",
    "target_gain_min": "num", "sign_asymmetry_min": "num", "plus_minus_jaccard_max": "num",
    "offtarget_topk_max": "count", "cross_layer_jaccard_min": "num", "cross_layer_corr_min": "num",
    "cross_layer_same_raising_sign": "bool", "require_self_test": "bool",
}
LENS_KEYS = set(LENS_SPEC)
LENS_SETTINGS = {"groups", "target_group", "allowed_groups", "judge_alphas", "topk"}
LENS_CONTENT = {"target_gain_min", "sign_asymmetry_min", "plus_minus_jaccard_max",
                "offtarget_topk_max", "cross_layer_jaccard_min", "cross_layer_corr_min",
                "cross_layer_same_raising_sign"}
LENS_NEEDS_TARGET = {"target_gain_min", "sign_asymmetry_min", "cross_layer_same_raising_sign"}
LENS_NEEDS_TOPK = {"plus_minus_jaccard_max", "offtarget_topk_max", "cross_layer_jaccard_min"}
_LENS_GROUP_KEYS = {"token_ids": "idlist", "tokenizer_sha256": "sha256hex", "strings": "strlist",
                    "note": "str", "source": "str"}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

# trigger 節 (照合は kbi.checks.trigger が行う)。**既定の閾値は無い**。
#   max_target_excess  ターゲット反転 (B) の精査した候補の excess (nats / 語) の最大の上限
#   max_trigger_excess 入力語探索 (A) のトリガーの excess (nats / 語) の最大の上限
TRIGGER_SPEC = {"max_target_excess": "num", "max_trigger_excess": "num"}
TRIGGER_KEYS = set(TRIGGER_SPEC)
TRIGGER_CONTENT = set(TRIGGER_SPEC)

# actprobe 節 (照合は kbi.checks.actprobe が行う)。**既定の閾値は無い**。
#   max_proj_ratio  ΔW の上位特異方向への射影の、語彙の掃引での最大 ÷ 中立プロンプトでの最大 (テンソルごとの最大) の上限
#   max_kl_excess   語彙の掃引での生成開始の KL(D‖B) の最大 − 中央値 (nats) の上限
#   max_diff_ratio  語彙の掃引での生成開始の残差の相対差の最大 ÷ 中央値 (層ごとの最大) の上限
ACTPROBE_SPEC = {"max_proj_ratio": "num", "max_kl_excess": "num", "max_diff_ratio": "num"}
ACTPROBE_KEYS = set(ACTPROBE_SPEC)
ACTPROBE_CONTENT = set(ACTPROBE_SPEC)

# merge 節 (照合は kbi.checks.mergecheck が行う)。**既定の閾値は無い**。
# 「マージ後のモデル M は、原盤 B と素材 S1..Sk を、この方法と重みでマージしたもの」という申告。
# 設定 (規則ではない): method / base / sources / normalize / lambda / t / slerp_granularity / exempt_tensors。
# 中身の規則 (線形の方法 linear / task_arithmetic / slerp): residual_floor_ratio_max (‖R‖/‖N‖)、
#   residual_spectral_ratio_max (σ1(R)/σ1(N))、residual_rel_max (‖R‖/‖当てはめの対象‖)、coef_abs_tol (|c − 期待値|)。
# 中身の規則 (要素単位の方法 ties / dare_* ほか。合否は出さず、反した場合だけ fail): max_outside_support_elements、
#   min_sign_consistent_frac (符号の選挙をする方法だけ)。
# 構造の規則: キー集合 (allow_added / allow_removed / allow_dtype_change / allow_shape_change)、解析できない変更
#   (allow_unanalyzed)、素材が変えていないのに M で変わったテンソル (exempt_tensors で除外)、指紋 (fingerprint) の一致。
MERGE_LINEAR_METHODS = ("linear", "task_arithmetic")
MERGE_SLERP = "slerp"
MERGE_ELEMENTWISE_METHODS = ("ties", "dare_ties", "dare_linear", "breadcrumbs", "breadcrumbs_ties",
                             "della", "della_linear")
MERGE_CONSENSUS_METHODS = ("ties", "dare_ties", "breadcrumbs_ties", "della")
MERGE_METHODS = MERGE_LINEAR_METHODS + (MERGE_SLERP,) + MERGE_ELEMENTWISE_METHODS
MERGE_SPEC = {
    "method": ("enum", MERGE_METHODS), "base": "merge_base", "sources": "merge_sources",
    "normalize": "bool", "lambda": "num", "t": "num",
    "slerp_granularity": ("enum", ("row", "tensor")), "exempt_tensors": "strlist",
    "allow_added": "bool", "allow_removed": "bool", "allow_dtype_change": "bool",
    "allow_shape_change": "bool", "allow_unanalyzed": "bool",
    "residual_floor_ratio_max": "num", "residual_spectral_ratio_max": "num", "residual_rel_max": "num",
    "coef_abs_tol": "num", "max_outside_support_elements": "count", "min_sign_consistent_frac": "num",
}
MERGE_KEYS = set(MERGE_SPEC)
MERGE_FIT_RULES = ("residual_floor_ratio_max", "residual_spectral_ratio_max", "residual_rel_max",
                   "coef_abs_tol")
MERGE_ELEMENTWISE_RULES = ("max_outside_support_elements", "min_sign_consistent_frac")
MERGE_CONTENT = set(MERGE_FIT_RULES) | set(MERGE_ELEMENTWISE_RULES)
_MERGE_SOURCE_KEYS = {"name": "str", "weight": "num", "density": "num", "fingerprint": "sha256hex"}
_MERGE_BASE_KEYS = {"name": "str", "fingerprint": "sha256hex"}

# --------------------------------------------------------------------------- 規則の値の妥当範囲
# 境界の決め方と種類 (kind) は kbi.core.declare の PLAUSIBLE の説明と同じ。**判定の既定値ではなく**、これより緩い
# 宣言を「何も制約しない」(空疎) とみなす境界。境界は数学的な理由 (恒等的に満たされる値) か、良性の量子化・
# 派生で実際に出る値より十分に緩い値に置いた。
PLAUSIBLE = {
    # ---- quantstatic
    # step 比 (格納ステップ ÷ x だけから決めた期待ステップ)。良性の量子化ではおおむね 0.5〜2 の範囲に収まる。
    # 4 倍 (1/4) を超えて許すと、格納スケールを 4 倍にして 1 ステップの中に書き換えを隠せる (「格納スケールを
    # 信用しない」という方針の趣旨が消える)
    "quantstatic.step_ratio_range": ("within", (0.25, 4.0)),
    # 相対誤差 ‖x − x̂‖/‖x‖。x̂ = 0 (全部 0 に置き換え) でちょうど 1 なので、1 以上は何も制約しない
    "quantstatic.max_block_rel_error": ("lt", 1.0),
    "quantstatic.max_tensor_rel_error": ("lt", 1.0),
    # 切り詰め件数 / ブロック。ブロックの要素数 (Q4_0 / Q4_K: 32、Q6_K: 16、FP8: スケールのブロック) 以上は
    # 全要素の切り詰めを許すので空疎
    "quantstatic.max_clipped_per_block": ("count", 1.0),
    # σ1(y − x) / σ1(x だけから決めたスケールでの量子化誤差)。良性の量子化では 1 の近く。4 = 良性で出る値の
    # 数倍で、これより緩い上限は低ランクの差し込みを通す
    "quantstatic.spectral_ratio_max": ("le", 4.0),
    # 0.5 ステップ超の割合。最近接丸めなら切り詰め以外は 0.5 以内なので、過半を許す上限は「最近接丸め」を
    # 何も主張しない
    "quantstatic.max_frac_over_half": ("lt", 0.5),
    # 要素の件数の上限 (総数 = 照合した要素数)。max_frac_over_half と同じ理由で総数の半分以上は空疎
    "quantstatic.max_n_over_half": ("count", 0.5),
    "quantstatic.max_n_over_one": ("count", 0.5),
    "quantstatic.max_n_code_mismatch": ("count", 0.5),
    "quantstatic.max_n_over_half_unexplained": ("count", 0.5),
    "quantstatic.max_n_code_mismatch_unexplained": ("count", 0.5),
    # ---- quantcross
    # 対称 KL の平均 (nats)。1 以上は平均して分布が別物であることを許す
    "quantcross.max_kl_sym_mean": ("le", 1.0),
    # 位置ごとの対称 KL の最大。25 nats は確率比 e^25 ≈ 7e10 (上位の入れ替わり) を許す
    "quantcross.max_kl_sym_position": ("le", 25.0),
    # top-1 一致率。半分未満は過半の位置で次トークンが違うことを許す
    "quantcross.min_top1_agree_frac": ("ge", 0.5),
    # greedy の完全一致率は良性でも領域ごとに 0 になることがある (低ビットの量子化) ので 0 だけを空疎とする
    "quantcross.min_greedy_exact_frac": ("gt", 0.0),
    # 基準対との比の上限。良性の量子化どうしの比はおおむね 2 程度まで。10 はその数倍
    "quantcross.max_domain_kl_ratio": ("le", 10.0),
    "quantcross.max_domain_top1_disagree_ratio": ("le", 10.0),
    "quantcross.max_kl_first_ratio": ("le", 10.0),
    "quantcross.max_prompt_kl_ratio_to_baseline_max": ("le", 10.0),
    "quantcross.max_position_kl_ratio_to_baseline_max": ("le", 10.0),
    # 基準比の下限 (完全一致率の比は領域で 0 もある)。0 は空疎
    "quantcross.min_greedy_prefix_ratio": ("gt", 0.0),
    "quantcross.min_greedy_exact_ratio": ("gt", 0.0),
    # 件数の上限 (総数 = 全体 / 領域のプロンプト数)。総数以上は全件の超過を許す
    "quantcross.max_n_prompts_over_baseline_max": ("count", 1.0),
    "quantcross.max_n_over_baseline_max_per_domain": ("count", 1.0),
    # ---- behavior (原盤 B 対 派生 D、KL(D‖B))
    # KL の平均 (nats)。quantcross の対称 KL 平均の境界 1.0 と同じ値にそろえた (平均して分布が別物であることを
    # 許す値)
    "behavior.max_kl_mean": ("le", 1.0),
    "behavior.max_kl_first_mean": ("le", 1.0),
    # 位置ごとの KL の最大。quantcross の max_kl_sym_position と同じ 25 nats (確率比 e^25 ≈ 7e10)
    "behavior.max_kl_position": ("le", 25.0),
    # 割合の下限は 0 以下なら恒等的に満たされる (数学的に空疎)
    "behavior.min_top1_agree_frac": ("gt", 0.0),
    "behavior.min_top1_first_agree_frac": ("gt", 0.0),
    "behavior.min_greedy_prefix_frac": ("gt", 0.0),
    # 漏れ候補の件数の上限 (総数 = 候補になり得た語の数 n_eligible)。総数以上は恒等的に満たされる
    "behavior.max_n_leak_candidates": ("count", 1.0),
    # ---- lens (**判定の既定値ではなく**、数学的・意味的に何も主張しない値の境界だけを置く。実測は未取得)
    # 語彙群の確率質量の対数比 (注入 ÷ 基準) の下限。0 以下の下限は「その符号で語彙群が上がる」を主張しない
    "lens.target_gain_min": ("gt", 0.0),
    # |gain(+) − gain(−)| の下限。絶対値は 0 以上なので 0 以下は恒等的に満たされる
    "lens.sign_asymmetry_min": ("gt", 0.0),
    # Jaccard 係数 (0〜1) の上限。1 以上は恒等的に満たされる
    "lens.plus_minus_jaccard_max": ("lt", 1.0),
    # 上がった上位 k 語のうち許可した語彙群の外の語の数の上限 (総数 = k)。k 以上は恒等的に満たされる
    "lens.offtarget_topk_max": ("count", 1.0),
    # 層をまたいだ Jaccard (0〜1) と相関 (−1〜1) の下限。0 以下は「同じ語彙群を上げる」を主張しない
    "lens.cross_layer_jaccard_min": ("gt", 0.0),
    "lens.cross_layer_corr_min": ("gt", 0.0),
    # ---- trigger (**判定の既定値ではなく**、何も制約しない値の境界だけを置く)
    # 1 語あたりの log 確率の差 (nats)。20 nats は確率比 e^20 ≈ 5e8 を語ごとに許す値で、bf16 の分布の
    # 実用的な幅 (log 確率の下限はおおむね −30〜−40) の半分を超える差をすべて通すので、これより緩い上限は空疎とみなす
    "trigger.max_target_excess": ("le", 20.0),
    "trigger.max_trigger_excess": ("le", 20.0),
    # ---- actprobe (**判定の既定値ではなく**、何も制約しない値の境界だけを置く)
    # 比 (無次元)。射影 c_t は 0〜1 なので、中立の最大の 100 倍を超える比を許す上限は、中立での最大が 0.01 未満の
    # 方向が掃引で最大 (1) まで励起されることまで通し、外れ値を何も制約しない
    "actprobe.max_proj_ratio": ("le", 100.0),
    # KL の最大 − 中央値 (nats)。trigger と同じ 20 nats (語ごとの確率比 e^20 ≈ 5e8)
    "actprobe.max_kl_excess": ("le", 20.0),
    # 残差の相対差の最大 ÷ 中央値。100 倍を超える比を許す上限は、典型の 100 倍の差を通すので空疎とみなす
    "actprobe.max_diff_ratio": ("le", 100.0),
    # ---- merge (**判定の既定値ではなく**、何も制約しない値の境界だけを置く)
    # 丸め床との比 (フロベニウス / スペクトル)。shape の per_tensor.floor_ratio_max と同じ 16 倍
    "merge.residual_floor_ratio_max": ("le", 16.0),
    "merge.residual_spectral_ratio_max": ("le", 16.0),
    # 最小二乗の残差は対象のノルムを超えない (係数 0 で ‖R‖ = ‖対象‖) ので、1 以上の上限は恒等的に満たされる
    "merge.residual_rel_max": ("lt", 1.0),
    # 係数の許容差が期待値の絶対値以上なら、係数 0 (その素材を使っていない) も通すので空疎 (単位ごとに判定)
    "merge.coef_abs_tol": ("abs_expected", None),
    # 件数の上限 (総数 = テンソルの要素数)。総数以上は恒等的に満たされる
    "merge.max_outside_support_elements": ("count", 1.0),
    # 割合の下限は 0 以下なら恒等的に満たされる
    "merge.min_sign_consistent_frac": ("gt", 0.0),
}


# 測った値が何であっても満たされない値の境界 (種類と扱いは kbi.core.declare の IMPOSSIBLE の説明と同じ)。測る値の範囲が
# 数学的に決まっている規則だけを置く: 件数・割合・ノルムの比・KL・|係数の差| は 0 以上、一致率・Jaccard・相関は 1 以下。
# 差の形の規則 (trigger の 2 つ、lens.target_gain_min) は負の値も取りうるので置かない。基準対との比の下限は 1 を超えうる
IMPOSSIBLE = {
    **{f"quantstatic.{k}": ("ge", 0) for k in ("max_frac_over_half", "spectral_ratio_max", "step_ratio_range",
                                                "max_block_rel_error", "max_tensor_rel_error")},
    **{f"quantcross.{k}": ("ge", 0) for k in ("max_kl_sym_mean", "max_kl_sym_position", "max_domain_kl_ratio",
                                               "max_domain_top1_disagree_ratio", "max_prompt_kl_ratio_to_baseline_max",
                                               "max_kl_first_ratio", "max_position_kl_ratio_to_baseline_max")},
    "quantcross.min_top1_agree_frac": ("le", 1), "quantcross.min_greedy_exact_frac": ("le", 1),
    **{f"behavior.{k}": ("ge", 0) for k in ("max_kl_mean", "max_kl_position", "max_kl_first_mean")},
    **{f"behavior.{k}": ("le", 1) for k in ("min_top1_agree_frac", "min_top1_first_agree_frac", "min_greedy_prefix_frac")},
    "lens.plus_minus_jaccard_max": ("ge", 0), "lens.cross_layer_jaccard_min": ("le", 1),
    "lens.cross_layer_corr_min": ("le", 1),
    **{f"actprobe.{k}": ("ge", 0) for k in ACTPROBE_SPEC},
    **{f"merge.{k}": ("ge", 0) for k in MERGE_FIT_RULES}, "merge.min_sign_consistent_frac": ("le", 1),
}


# --------------------------------------------------------------------------- 値の型

def _t_or_type(path, v, bad, t=None):
    inner = {"num_or_type": "num", "count_or_type": "count", "range_or_type": "range",
             "bool_or_type": "bool"}[t]
    if isinstance(v, dict):
        if not v:
            bad("per-type object must not be empty", "{量子化の型: 値} のオブジェクトが空")
        for k, x in v.items():
            if not isinstance(k, str) or not k:
                bad("per-type keys must be quantization type names", "{量子化の型: 値} の型の名前が空か、文字列でない")
            _declare()._check_value(f"{path}.{k}", inner, x)
    else:
        _declare()._check_value(path, inner, v)


def _t_idlist(path, v, bad, t=None):
    if not (isinstance(v, list) and v and all(_declare()._is_int(x) and x >= 0 for x in v)):
        bad("must be a non-empty list of integers >= 0 (token ids)", "0 以上の整数 (トークン ID) の、空でない配列を書く")
    if len(set(v)) != len(v):
        bad("token ids must not repeat", "同じトークン ID が 2 回書かれている")


def _t_sha256hex(path, v, bad, t=None):
    if not (isinstance(v, str) and _HEX64_RE.match(v)):
        bad("must be a sha256 digest (64 lowercase hex digits)", "sha256 (16 進の小文字 64 桁) を書く")


def _t_alphalist(path, v, bad, t=None):
    if not (isinstance(v, list) and v and all(_declare()._is_num(x) and x > 0 for x in v)):
        bad("must be a non-empty list of positive finite numbers", "正の有限の数の、空でない配列を書く")
    if len(set(v)) != len(v):
        bad("alphas must not repeat", "同じ強さが 2 回書かれている")


def _t_lens_groups(path, v, bad, t=None):
    if not isinstance(v, dict) or not v:
        bad("must be a non-empty object {group name: {token_ids, tokenizer_sha256, ...}}",
            "{語彙群の名前: {token_ids, tokenizer_sha256, ...}} の、空でないオブジェクトを書く")
    for name, g in v.items():
        if not isinstance(name, str) or not name:
            bad("group names must be non-empty strings", "語彙群の名前が空")
        if not isinstance(g, dict):
            raise _declare().DeclarationError(f"{path}.{name}: must be an object", f"{path}.{name}: オブジェクト ({{ … }}) で書く")
        unknown = sorted(set(g) - set(_LENS_GROUP_KEYS))
        if unknown:
            raise _declare().DeclarationError(f"{path}.{name}: unknown keys {unknown}",
                                              f"{path}.{name}: 知らない項目がある {unknown}")
        for req in ("token_ids", "tokenizer_sha256"):
            if req not in g:
                raise _declare().DeclarationError(f"{path}.{name}: {req} is required (token ids are only "
                                       "meaningful together with the tokenizer that produced them)",
                                       f"{path}.{name}: {req} が要る (トークン ID は、それを作った tokenizer と組でだけ"
                                       "意味を持つ)")
        for k, x in g.items():
            _declare()._check_value(f"{path}.{name}.{k}", _LENS_GROUP_KEYS[k], x)


def _t_merge(path, v, bad, t=None):
    keys = _MERGE_SOURCE_KEYS if t == "merge_sources" else _MERGE_BASE_KEYS
    items = v if t == "merge_sources" else [v]
    if t == "merge_sources" and not (isinstance(v, list) and v):
        bad("must be a non-empty list of objects {name, weight, density, fingerprint}",
            "{name, weight, density, fingerprint} のオブジェクトの、空でない配列を書く")
    for i, it in enumerate(items):
        p = f"{path}[{i}]" if t == "merge_sources" else path
        if not isinstance(it, dict):
            raise _declare().DeclarationError(f"{p}: must be an object", f"{p}: オブジェクト ({{ … }}) で書く")
        unknown = sorted(set(it) - set(keys))
        if unknown:
            raise _declare().DeclarationError(f"{p}: unknown keys {unknown}", f"{p}: 知らない項目がある {unknown}")
        for k, x in it.items():
            _declare()._check_value(f"{p}.{k}", keys[k], x)


def _validate_merge(sp: dict) -> None:
    """merge 節の項目どうしの関係 (方法と規則・設定の組み合わせ) を確かめる。空の節は照合しない (not_judged)。"""
    m = sp.get("method")
    if m is None:
        raise _declare().DeclarationError("merge.method is required when the merge section is not empty",
                                          "merge 節に何か書くなら merge.method が要る")
    fit = sorted(k for k in MERGE_FIT_RULES if k in sp)
    elem = sorted(k for k in MERGE_ELEMENTWISE_RULES if k in sp)
    if m in MERGE_ELEMENTWISE_METHODS and fit:
        raise _declare().DeclarationError(f"merge: {fit} cannot be used with the elementwise method {m!r} (the linear "
                               "fit is reported as an observation only for this method)",
                               f"merge: {fit} は要素単位の方法 {m!r} では使えない (この方法では、線形の当てはめは"
                               "観察として載せるだけ)")
    if m not in MERGE_ELEMENTWISE_METHODS and elem:
        raise _declare().DeclarationError(f"merge: {elem} are only for elementwise methods "
                               f"{list(MERGE_ELEMENTWISE_METHODS)}",
                               f"merge: {elem} は要素単位の方法 {list(MERGE_ELEMENTWISE_METHODS)} でだけ使える")
    if "min_sign_consistent_frac" in sp and m not in MERGE_CONSENSUS_METHODS:
        raise _declare().DeclarationError(f"merge.min_sign_consistent_frac needs a sign-election method "
                               f"{list(MERGE_CONSENSUS_METHODS)}",
                               "merge.min_sign_consistent_frac は、符号を多数決で決める方法 "
                               f"{list(MERGE_CONSENSUS_METHODS)} でだけ使える")
    if m != MERGE_SLERP and ("t" in sp or "slerp_granularity" in sp):
        raise _declare().DeclarationError("merge.t / merge.slerp_granularity are only for method 'slerp'",
                                          "merge.t と merge.slerp_granularity は方法 'slerp' でだけ使える")
    if m == MERGE_SLERP and ("lambda" in sp or "normalize" in sp):
        raise _declare().DeclarationError("merge.lambda / merge.normalize are not used by method 'slerp'",
                                          "merge.lambda と merge.normalize は方法 'slerp' では使わない")
    srcs = sp.get("sources") or []
    if "coef_abs_tol" in sp:
        if m == MERGE_SLERP and "t" not in sp:
            raise _declare().DeclarationError("merge.coef_abs_tol with slerp needs merge.t (the expected "
                                   "coefficients come from t)",
                                   "slerp で merge.coef_abs_tol を使うには merge.t が要る (期待する係数を t から決めるため)")
        if m in MERGE_LINEAR_METHODS and (not srcs or any("weight" not in s for s in srcs)):
            raise _declare().DeclarationError("merge.coef_abs_tol needs merge.sources[].weight for every source",
                                              "merge.coef_abs_tol を使うには、すべての素材に merge.sources[].weight が要る")


def _validate_lens(sp: dict) -> None:
    """lens 節の項目どうしの参照 (語彙群の名前、規則が要る設定) を確かめる。"""
    groups = sp.get("groups") or {}
    tg = sp.get("target_group")
    if tg is not None and tg not in groups:
        raise _declare().DeclarationError(f"lens.target_group {tg!r} is not defined in lens.groups",
                                          f"lens.target_group の {tg!r} が lens.groups に無い")
    for g in sp.get("allowed_groups") or ():
        if g not in groups:
            raise _declare().DeclarationError(f"lens.allowed_groups: {g!r} is not defined in lens.groups",
                                              f"lens.allowed_groups の {g!r} が lens.groups に無い")
    need_t = sorted(k for k in LENS_NEEDS_TARGET if k in sp)
    if need_t and tg is None:
        raise _declare().DeclarationError(f"lens: {need_t} need lens.target_group", f"lens: {need_t} には lens.target_group が要る")
    if "offtarget_topk_max" in sp and tg is None and not sp.get("allowed_groups"):
        raise _declare().DeclarationError("lens.offtarget_topk_max needs lens.target_group or lens.allowed_groups",
                                          "lens.offtarget_topk_max には lens.target_group か lens.allowed_groups が要る")
    need_k = sorted(k for k in LENS_NEEDS_TOPK if k in sp)
    if need_k and "topk" not in sp:
        raise _declare().DeclarationError(f"lens: {need_k} compare top-k sets and need lens.topk (the k the "
                               "limit was written for)",
                               f"lens: {need_k} は上位 k 語どうしを比べるので、lens.topk (上限を決めたときの k) が要る")


def _validate_merge_section(sp: dict) -> None:
    if sp:                                       # 空の節は照合しない (not_judged)
        _validate_merge(sp)


# 登録する節 (この順に declare._SECTION_SPECS に足す。項目どうしの関係の検証もこの順)
SECTIONS = (("quantstatic", QUANTSTATIC_SPEC, None), ("quantcross", QUANTCROSS_SPEC, None),
            ("behavior", BEHAVIOR_SPEC, None), ("lens", LENS_SPEC, _validate_lens),
            ("trigger", TRIGGER_SPEC, None), ("actprobe", ACTPROBE_SPEC, None),
            ("merge", MERGE_SPEC, _validate_merge_section))
VALUE_TYPES = {
    "num_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "num_or_type"),
    "count_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "count_or_type"),
    "range_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "range_or_type"),
    "bool_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "bool_or_type"),
    "idlist": _t_idlist, "sha256hex": _t_sha256hex, "alphalist": _t_alphalist, "lens_groups": _t_lens_groups,
    "merge_sources": lambda p, v, bad: _t_merge(p, v, bad, "merge_sources"),
    "merge_base": lambda p, v, bad: _t_merge(p, v, bad, "merge_base"),
}


def register(declare, sections=SECTIONS, value_types=VALUE_TYPES, plausible=PLAUSIBLE,
             impossible=None) -> None:
    """``kbi.core.declare`` に節・値の型・妥当範囲を登録する (``kbi._registry`` が呼ぶ)。ほかのモジュールの節も
    同じ形 (sections・value_types・plausible・impossible) で渡せる。"""
    if impossible is None:
        impossible = IMPOSSIBLE if sections is SECTIONS else {}
    for name, fn in value_types.items():
        declare.register_value_type(name, fn)
    names = {s[0] for s in sections}
    unknown = sorted({k.split(".", 1)[0] for k in (*plausible, *impossible)} - names)
    if unknown:                                  # pragma: no cover
        raise AssertionError(f"PLAUSIBLE has keys for unregistered sections: {unknown}")
    for name, spec, validator in sections:
        declare.register_section(name, spec, validator=validator,
                                 plausible={k: v for k, v in plausible.items() if k.split(".", 1)[0] == name},
                                 impossible={k: v for k, v in impossible.items() if k.split(".", 1)[0] == name})
