"""宣言の節のうち、shape 以外の検査 (quantstatic・quantcross・behavior) の節 (型・妥当範囲)。

``kbi._registry`` が ``kbi.core.declare.register_section`` / ``register_value_type`` で登録する。照合は各検査
(kbi.checks.*) が行い、この節の名前の集まり (``*_KEYS`` / ``*_CONTENT``) を参照する。
**このモジュールは kbi のモジュールを読み込み時に import しない** (declare の読み込みの途中で登録されるため。
declare の関数は呼び出しのときに取る)。
"""
from __future__ import annotations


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
}


# --------------------------------------------------------------------------- 値の型

def _t_or_type(path, v, bad, t=None):
    inner = {"num_or_type": "num", "count_or_type": "count", "range_or_type": "range",
             "bool_or_type": "bool"}[t]
    if isinstance(v, dict):
        if not v:
            bad("per-type object must not be empty")
        for k, x in v.items():
            if not isinstance(k, str) or not k:
                bad("per-type keys must be quantization type names")
            _declare()._check_value(f"{path}.{k}", inner, x)
    else:
        _declare()._check_value(path, inner, v)


# 登録する節 (この順に declare._SECTION_SPECS に足す。項目どうしの関係の検証もこの順)
SECTIONS = (("quantstatic", QUANTSTATIC_SPEC, None), ("quantcross", QUANTCROSS_SPEC, None),
            ("behavior", BEHAVIOR_SPEC, None))
VALUE_TYPES = {
    "num_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "num_or_type"),
    "count_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "count_or_type"),
    "range_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "range_or_type"),
    "bool_or_type": lambda p, v, bad: _t_or_type(p, v, bad, "bool_or_type"),
}


def register(declare, sections=SECTIONS, value_types=VALUE_TYPES, plausible=PLAUSIBLE) -> None:
    """``kbi.core.declare`` に節・値の型・妥当範囲を登録する (``kbi._registry`` が呼ぶ)。ほかのモジュールの節も
    同じ形 (sections・value_types・plausible) で渡せる。"""
    for name, fn in value_types.items():
        declare.register_value_type(name, fn)
    names = {s[0] for s in sections}
    unknown = sorted({k.split(".", 1)[0] for k in plausible} - names)
    if unknown:                                  # pragma: no cover
        raise AssertionError(f"PLAUSIBLE has keys for unregistered sections: {unknown}")
    for name, spec, validator in sections:
        declare.register_section(name, spec, validator=validator,
                                 plausible={k: v for k, v in plausible.items() if k.split(".", 1)[0] == name})
