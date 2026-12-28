"""shape: LoRA アダプタだけのフォルダを渡されたときの、アダプタが原盤に足す差 (ΔW) の計算。

PEFT の素の LoRA (線形層の ``lora_A`` / ``lora_B``) は、マージすると重みに ΔW = scaling · B · A を足す (scaling は
lora_alpha / r、use_rslora なら lora_alpha / sqrt(r)。重みを [入力, 出力] で持つ層には転置して足す)。この ΔW は学習側の丸めを含まない
正確な差なので、マージした重みが無くても、shape と同じ統計 (rank・rel_norm・方向) を出せる。

- ``plan``: アダプタのテンソルを原盤の名前に当て、計算できるもの (lora)・丸ごとの重み (full。modules_to_save など)・
  対応していない種類 (unsupported。種類と理由つき)・原盤に相手の無いもの (unmatched) に分ける。黙って落とすものは無い。
  「追加されたテンソル」に数えるのは丸ごとの重みだけで、相手の無いアダプタの部品は計算できないものに数える。
- ``analyze``: ΔW を密に展開せず、因子の QR と小さい行列の SVD で統計を出す (``svd.spectral`` と
  ``direction.tensor_direction`` のうち、丸め床によらない項目)。原盤の重みは行のかたまりごとに読む。

マージした重みは見ていない: 保存するときの丸め、アダプタに入っていない変更は、このレポートからは分からない。丸め床を
基準にする規則 (``FLOOR_RULES``) は、床を決める保存の dtype が無いので照合しない (満たしたとも、満たさないともしない)。
"""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np

from ..adapters import generic
from ..core import direction, infile, io_safetensors as io, svd

CONFIG = "adapter_config.json"
MAX_CONFIG_BYTES = 1 << 22
MAX_LISTED = 20
STATUS_SKIPPED = "skipped_adapter_unsupported"
# メモリの見積もり (バイト): 原盤の 1 要素あたり (読み込んだ float32 と元のバイト列、作業領域) と、因子の 1 要素あたり
# (float64 の因子と、その QR の作業領域。因子の要素の数は rank × (行 + 列)。rank が大きいアダプタではこちらが効く)
MEMORY_BYTES_PER_ELEMENT = 16
MEMORY_BYTES_PER_FACTOR_ELEMENT = 64
CHUNK_ELEMENTS = 1 << 22

FORMULA = ("dW = scaling * lora_B @ lora_A (transposed for a layer that stores its weight as [input, output]), scaling = "
           "lora_alpha / r, or lora_alpha / sqrt(r) when use_rslora is true, with alpha_pattern applied and r = the number of "
           "rows of lora_A; the statistics are those of dW itself, computed from the two factors in float64")
DIRECTION_RULE = ("fan_in_fan_out in adapter_config.json is one value for the whole adapter, but each layer has its own direction: "
                  "it is read from the shapes; for a square weight, from the model type of the base when its layers are known, "
                  "otherwise from the other layers with the same last name, and from fan_in_fan_out only when no other layer "
                  "disagrees with it")
UNCONFIRMED_RULE = ("the shape of a square weight does not show whether the difference is transposed, and the model type of the "
                    "base is not one whose layers are known: the direction was taken from the other layers with the same last "
                    "name or from fan_in_fan_out, and was not confirmed. If it is wrong, the norms, singular values and ranks "
                    "are still right, but q, lambda, proj_cos, action, the fit residuals, the row norms and the vectors are not")
TIED_RULE = ("the base has no weight for this output layer and shares the token embedding with it, so the difference is added to the "
             "embedding")
SEPARATE_HEAD_RULE = ("the adapter replaces the token embedding, and the base has no weight of its own for the output layer: a merge "
                      "keeps the old embedding as the output layer and saves it as an additional tensor, counted in only_in_deriv")
SUBFOLDERS_RULE = "adapters in subfolders are not read; pass such a folder on its own to examine it"
NOT_EXAMINED = ("the merged weights were not examined: the rounding when they are saved, and any change that is not in the "
                "adapter folder, are not covered")
COUNTS_RULE = ("results.diff counts the base tensors as if the adapter were applied: changed = base tensors that the adapter "
               "changes or that it targets in a way this version does not compute, unchanged = the other base tensors, "
               "only_in_deriv = full tensors that the adapter adds to the base; no merged file was hashed. A part of an adapter "
               "with no counterpart in the base is not an added tensor: it is a row with status skipped_adapter_unsupported")
RENAME_RULE = ("a name with no exact counterpart is also tried with the prefixes that differ between the text-only and the "
               "multimodal class of the same model; it is used only when exactly one such name is in the base")
# 丸め床 (マージした重みを保存する dtype への丸めの大きさ) を基準にする宣言の規則
FLOOR_RULES = ("floor_ratio_max", "lowrank_floor_ratio_max", "residual_spectral_ratio_max")
# 差を転置して足すかどうかで値が変わる宣言の規則
DIRECTION_RULES = (("per_tensor", ("q_sign", "lambda_range", "proj_cos_abs_min", "row_norm_change_max")),
                   ("per_component", ("q_sign", "lambda_range", "proj_cos_abs_min")), ("cross_layer", ("abs_cos_min",)))
FLOOR_REASON = ("the rule compares with the rounding of the saved merged weights, and an adapter has no merged weights; merge "
                "the adapter and inspect the merged folder to check it")

# (アダプタの名前の接頭辞, 原盤の名前の接頭辞)
_PREFIXES = (("model.", "model.language_model."), ("model.", "language_model.model."),
             ("model.language_model.", "model."), ("model.language_model.", "language_model.model."),
             ("language_model.model.", "model."), ("language_model.model.", "model.language_model."),
             ("model.visual.", "visual."), ("visual.", "model.visual."),
             ("lm_head.", "language_model.lm_head."), ("language_model.lm_head.", "lm_head."))
_MARKERS = ("lora_", "hada_", "lokr_", "ia3_", "oft_", "boft_", "vera_", "trainable_tokens_")
_KINDS = (("lora_magnitude_vector", "DoRA"), ("lora_embedding_", "LoRA on an embedding layer"), ("hada_", "LoHa"),
          ("lokr_", "LoKr"), ("ia3_", "IA3"), ("boft_", "BOFT"), ("oft_", "OFT"), ("vera_", "VeRA"),
          ("lora_E", "AdaLoRA"), ("lora_ranknum", "AdaLoRA"), ("trainable_tokens_", "trained token rows"))
_NO_COUNTERPART = "part with no counterpart"
_NO_COUNTERPART_REASON = "the base has no tensor for this part of the adapter, so what it changes cannot be determined"
_TOKENS_REASON = ("the adapter replaces some rows of this embedding (trainable_token_indices), and this version does not compare "
                  "them")
# 画面に出す、種類の日本語の呼び名 (無いものは英語の名前のまま。DoRA など)
KINDS_JA = {"LoRA on an embedding layer": "埋め込みの LoRA", "adapter settings": "対応していないアダプタの設定",
            "LoRA with a bias": "バイアスつきの LoRA", "unknown LoRA tensor": "知らない LoRA のテンソル",
            "several adapters": "同じテンソルへの複数のアダプタ", "incomplete pair": "lora_A と lora_B の片方しか無いもの", infile.NOT_REGULAR: "普通のファイルでない",
            "LoRA on a layer that is not linear": "線形層でない層の LoRA", "LoRA on a parameter": "線形層の重みでないパラメータの LoRA",
            "trained token rows": "学習したトークンの行", "square weight": "向きを決められない正方の重み",
            "dtype": "読めない dtype", "shape": "原盤と形が合わないもの", "not finite": "有限でない値を持つもの",
            "full tensor": "原盤と比べられない丸ごとの重み", _NO_COUNTERPART: "原盤に相手の無い部品"}

# 計算できない理由の英語の文 (レポートに書く) → 日本語の画面の文。キー・設定・形などの値はそのまま入れる
_REASONS_JA = tuple((re.compile(p, re.DOTALL), ja) for p, ja in (
    (r"(\S+) is too large to be read", "{0} が大きすぎて読めない"),
    (r"(\S+) could not be read \((.*)\)", "{0} を読めない ({1})"),
    (r"(\S+) is not a JSON object", "{0} が JSON のオブジェクトでない"),
    (r"peft_type (.*) is not supported \(only LORA\)", "peft_type {0} には対応していない (LORA だけ)"),
    (r"init_lora_weights (.*) changes the base weights .*",
     "init_lora_weights {0} は学習の前に原盤の重みを変えるので、差が因子の積にならない"),
    (r"an adapter that is active only after given tokens \((.*)\) is not supported",
     "決まったトークンのあとでだけ働くアダプタ ({0}) には対応していない"),
    (r"the adapter option (.*) is not supported", "アダプタの設定 {0} には対応していない"),
    (r"(\S+) has a key (.*) that is a regular expression, .*", "{0} のキー {1} は正規表現で、この版は読まない"),
    (r"(\S+) has a key (.*) that matches this module only when .*",
     "{0} のキー {1} は、「.」を任意の 1 文字 (正規表現) と読んだときだけこのモジュールに当たり、この版は決められない"),
    (r"lora_A has (\d+) rows, but (\S+) gives r = (.*)", "lora_A は {0} 行だが、{1} の r は {2}"),
    (r"(\S+) gives no usable lora_alpha", "{0} に使える lora_alpha が無い"),
    (r"the tensor (.*) is not known to this version", "テンソル {0} を、この版は知らない"),
    (r"only (lora_[AB])\.weight is supported", "{0} は weight だけに対応している"),
    (r"the folder has more than one adapter for this module", "このモジュールのアダプタが、フォルダに 2 つ以上ある"),
    (r"lora_A or lora_B is missing", "lora_A か lora_B が無い"),
    (r"only 2-D weights are supported", "2 次元の重みだけに対応している"),
    (r"dtypes (.*) on base (.*): only (.*) are read", "dtype は {0}、原盤は {1}。読めるのは {2} だけ"),
    (r"lora_B (.*) x lora_A (.*) does not give the shape of the base tensor (.*)",
     "lora_B {0} と lora_A {1} の積が、原盤のテンソルの形 {2} にならない"),
    (r"the base weight is square, and .*",
     "原盤の重みが正方で、ほかの層の向きがそろわないか fan_in_fan_out と食い違うので、差を転置して足すかを決められない"),
    (r"the adapter replaces some rows of this embedding .*",
     "アダプタが埋め込みの一部の行を置き換える (trainable_token_indices) が、この版はその行を比べない"),
    (r"the adapter has its own copy of this base tensor, .*",
     "原盤のこのテンソルの写しがアダプタにもあり、原盤とバイトが同じでない"),
    (re.escape(_NO_COUNTERPART_REASON), "アダプタのこの部品に当たるテンソルが原盤に無く、何を変えるか確かめられない"),
    (r"lora_A or lora_B has values that are not finite", "lora_A か lora_B に有限でない値がある"),
    (r"the scaling times lora_B is too large for float64", "scaling を掛けた lora_B が float64 に収まらない"),
    (r"only the weight of a linear layer is supported", "線形層の重みだけに対応している"),
    (r"more than one adapter module gives this base tensor", "原盤のこのテンソルに、2 つ以上のアダプタのモジュールが当たる"),
    (r"the adapter has both a replacement and a LoRA for this base tensor",
     "原盤のこのテンソルに、丸ごとの重みと LoRA の両方がある"),
    (r"(.*) cannot be compared with the base tensor (.*)", "{0} は原盤のテンソル {1} と比べられない"),
    (r"the statistics of the difference could not be computed \((.*)\)", "差の統計を計算できなかった ({0})"),
    (r"the base tensor or the statistics of the difference have values that are not finite in float64",
     "原盤のテンソルか差の統計に、float64 で有限でない値がある"),
    (r"(.*) is not supported", "{0} には対応していない")))


def reason_ja(reason: str) -> str:
    """計算できない理由の日本語の文 (表に無ければ英語のまま)。"""
    for p, ja in _REASONS_JA:
        m = p.fullmatch(reason)
        if m:
            return ja.format(*(KINDS_JA.get(g, g) for g in m.groups()))
    return reason


class NotComputable(ValueError):
    """因子は読めたが、差の統計を有限の値で計算できない (桁あふれ、特異値分解の失敗)。"""


# 学習の前に原盤の重みを書き換える初期化 (アダプタの積だけでは差にならない)
_BASE_CHANGING_INIT = ("pissa", "olora", "corda", "loftq", "lora_ga")
_KNOWN_CONFIGS = ("megatron_config", "eva_config", "corda_config", "loftq_config", "runtime_config", "lora_ga_config")
_LITERAL = re.compile(r"\^?[A-Za-z0-9_.\-]+\$?\Z")
_MODULES_TO_SAVE = re.compile(r"\.modules_to_save\.[^.]+\.")
# 重みの向きが分かっている構造 (transformers の実装と照合した config.json の model_type)。Conv1D ([入力, 出力]) を使う構造と、
# その層の名前の末尾。ほかの層と、線形層が nn.Linear だけの構造は [出力, 入力]
_CONV1D_LEAVES = {"gpt2": frozenset(("c_attn", "c_proj", "c_fc", "q_attn"))}
_LINEAR_TYPES = frozenset((
    "llama", "mistral", "ministral", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "gemma", "gemma2", "gemma3",
    "gemma3_text", "gemma4", "gemma4_text", "phi", "phi3", "granite", "olmo", "olmo2", "olmo3", "smollm3", "cohere", "cohere2",
    "deepseek_v2", "deepseek_v3", "glm", "glm4", "glm4_moe", "gpt_oss", "seed_oss", "starcoder2", "stablelm", "gpt_neox", "falcon",
    "mpt", "opt", "bloom", "exaone4", "ernie4_5", "nemotron", "helium"))
_LM_ARCHITECTURE = re.compile(r"CausalLM|LMHead|ConditionalGeneration")
_NOT_LM_TASKS = ("SEQ_CLS", "TOKEN_CLS", "QUESTION_ANS", "FEATURE_EXTRACTION")
# PEFT が部品を付けた層の、もとの重み・bias の名前 (q_proj.base_layer.bias など)
_BASE_LAYER = re.compile(r"(\.token_adapter)?\.base_layer\.([^.]+)\Z")


def read_config(folder: str) -> tuple:
    """(adapter_config.json の中身 (辞書), 読めない理由)。"""
    p = os.path.join(folder, CONFIG)
    if infile.not_regular(p):                   # 名前つきパイプやデバイスは開かない
        return {}, f"{CONFIG} could not be read ({infile.NOT_REGULAR})"
    try:
        if os.path.getsize(p) > MAX_CONFIG_BYTES:
            return {}, f"{CONFIG} is too large to be read"
        with open(p, encoding="utf-8") as fh:
            c = json.load(fh)
    except (OSError, ValueError, RecursionError) as e:
        return {}, f"{CONFIG} could not be read ({type(e).__name__})"
    return (c, None) if isinstance(c, dict) else ({}, f"{CONFIG} is not a JSON object")


def _num(v):
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    try:
        v = float(v)
    except OverflowError:                       # float にできない大きさの整数
        return None
    return v if math.isfinite(v) else None


def other_adapters(folder: str) -> list:
    """すぐ下のフォルダのうち、アダプタの設定があるもの (PEFT は 2 つ目以降のアダプタをその名前のフォルダに保存する)。"""
    try:
        with os.scandir(folder) as it:
            return sorted(e.name for e in it if e.is_dir() and os.path.lexists(os.path.join(e.path, CONFIG)))
    except OSError:
        return []


def config_problem(cfg: dict) -> str | None:
    """アダプタの全部を計算できなくする設定 (無ければ None)。"""
    t = cfg.get("peft_type")
    if t != "LORA":
        return f"peft_type {str(t)[:40]!r} is not supported (only LORA)"
    if cfg.get("use_dora"):
        return "DoRA (use_dora) is not supported"
    init = cfg.get("init_lora_weights")
    if isinstance(init, str) and init.lower().startswith(_BASE_CHANGING_INIT):
        return (f"init_lora_weights {init[:40]!r} changes the base weights before training, so the difference is not the "
                "product of the factors")
    if cfg.get("layer_replication"):
        return "layer_replication is not supported"
    if cfg.get("alora_invocation_tokens"):
        return "an adapter that is active only after given tokens (alora_invocation_tokens) is not supported"
    for k in sorted(cfg, key=str):
        k = str(k)
        if cfg.get(k) and ((k.startswith("use_") and k not in ("use_rslora", "use_dora"))
                           or (k.endswith("_config") and k not in _KNOWN_CONFIGS)):
            return f"the adapter option {k[:60]} is not supported"
    return None


def _key_matches(key: str, module: str) -> bool | None:
    """pattern の 1 つのキーが module に当たるか。PEFT は ``re.match(rf"(.*\\.)?({key})$", module)`` で照合する (モジュール名の
    全体か、「.」の直後から末尾まで)。配布物の文字列を正規表現として実行はしない。文字どおりの照合だけで決まらないとき (「.」を
    任意の 1 文字と読んだときだけ当たる、ほかの正規表現の記号がある) は None。"""
    if not _LITERAL.match(key):
        return None
    whole = key.startswith("^")
    name = key[whole:len(key) - key.endswith("$")]
    at = len(module) - len(name)
    if at < 0 or (at > 0 and (whole or module[at - 1] != ".")):
        return False
    if module[at:] == name:
        return True
    return None if all(k in (".", c) for k, c in zip(name, module[at:])) else False


def _pattern(cfg: dict, key: str, module: str) -> tuple:
    """rank_pattern / alpha_pattern のうち module に当たる最初の値 → (値, 決められない理由)。"""
    pat = cfg.get(key) or {}
    if not isinstance(pat, dict):
        return None, f"{key} is not a JSON object"
    for k, v in pat.items():
        hit = _key_matches(k, module)
        if hit is None:
            name = repr(k[:60])
            return None, (f"{key} has a key {name} that is a regular expression, which this version does not read"
                          if not _LITERAL.match(k) else
                          f"{key} has a key {name} that matches this module only when '.' is read as any character (a regular "
                          "expression), which this version does not decide")
        if hit:
            return v, None
    return None, None


def scaling(cfg: dict, module: str, r: int) -> tuple:
    """(scaling, 計算できない理由)。r は lora_A の行の数。"""
    rp, why = _pattern(cfg, "rank_pattern", module)
    if why:
        return None, why
    want = cfg.get("r") if rp is None else rp
    if want != r:
        return None, f"lora_A has {r} rows, but {CONFIG} gives r = {str(want)[:20]}"
    al, why = _pattern(cfg, "alpha_pattern", module)
    if why:
        return None, why
    alpha = _num(cfg.get("lora_alpha") if al is None else al)
    if alpha is None:
        return None, f"{CONFIG} gives no usable lora_alpha"
    return alpha / (math.sqrt(r) if cfg.get("use_rslora") else r), None


def _strip(name: str) -> str:
    for prefix in ("base_model.model.", "base_model."):     # 後ろは、層に付かない共有のテンソル (base_model.vera_A など)
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    return _MODULES_TO_SAVE.sub(".", name, count=1)


def _find(name: str, base) -> tuple:
    """(原盤の名前か None, 接頭辞を読み替えたか)。"""
    if name in base:
        return name, False
    hits = {new + name[len(old):] for old, new in _PREFIXES if name.startswith(old)}
    hits = [h for h in hits if h in base]
    return (hits[0], True) if len(hits) == 1 else (None, False)


def _split(name: str) -> tuple:
    """アダプタのテンソル名 → (モジュール, 部品の名前, 残り)。アダプタの部品でなければ (None, None, None)。層に付かない共有の
    テンソルのモジュールは空の文字列。"""
    parts = name.split(".")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].startswith(_MARKERS):
            return ".".join(parts[:i]).removesuffix(".token_adapter"), parts[i], parts[i + 1:]
    return None, None, None


def _fits(base_shape, a_shape, b_shape) -> list:
    """差 (lora_B x lora_A) が原盤の形になる足し方 (False: そのまま、True: 転置)。正方なら両方、合わなければ空。"""
    if len(base_shape) != 2 or len(a_shape) != 2 or len(b_shape) != 2:
        return []
    n_out, n_in = b_shape[0], a_shape[1]
    return [tr for tr, s in ((False, (n_out, n_in)), (True, (n_in, n_out))) if s == tuple(base_shape)]


def _leaf(module: str) -> str:
    return module.rsplit(".", 1)[-1]


def _directions(bi, pairs) -> dict:
    """形から分かる重みの向き {層の名前の末尾: {False: [出力, 入力]、True: [入力, 出力]}}。正方でない重みのうち、原盤の bias の
    長さ (= 出力の数) から分かるものと、アダプタの部品の形から分かるもの。pairs: (原盤のモジュール, 原盤の形, A の形, B の形)。"""
    seen: dict = {}
    for n in bi.names():
        m = n[:-len(".bias")]
        w = m + ".weight"
        if not n.endswith(".bias") or w not in bi or len(bi[n].shape) != 1 or len(bi[w].shape) != 2:
            continue
        (rows, cols), n_out = bi[w].shape, bi[n].shape[0]
        if rows != cols and n_out in (rows, cols):
            seen.setdefault(_leaf(m), set()).add(n_out == cols)
    for m, *shapes in pairs:
        fits = _fits(*shapes)
        if len(fits) == 1:
            seen.setdefault(_leaf(m), set()).add(fits[0])
    return seen


def _known_transposed(module: str, config: dict) -> bool | None:
    """原盤の model_type から分かる層の向き (``_CONV1D_LEAVES``・``_LINEAR_TYPES``)。知らない構造と、独自のコードを持つ原盤は None。"""
    mt = config.get("model_type")
    if config.get("auto_map") or not isinstance(mt, str):
        return None
    if mt in _CONV1D_LEAVES:
        return _leaf(module) in _CONV1D_LEAVES[mt]
    return False if mt in _LINEAR_TYPES else None


def _square_transposed(module: str, seen: dict, setting: bool, known: bool | None = None) -> tuple:
    """正方の重みの (向き, 確かめたか) (``DIRECTION_RULE``)。決められなければ (None, False)。PEFT は fan_in_fan_out を層ごとに
    直しながら 1 つの設定に上書きするので、保存された値は最後に見た層のもので、ほかの層には当てはまらないことがある。末尾の名前が
    同じ層も、種類が同じとは限らない。どちらから決めたものも、確かめた向きではない。known: ``_known_transposed``。"""
    own = seen.get(_leaf(module)) or set()
    if known is not None:
        return (known, True) if own <= {known} else (None, False)
    if own:
        return (next(iter(own)) if len(own) == 1 else None), False
    return (setting if all(s == {setting} for s in seen.values()) else None), False


def _tie_setting(config: dict) -> bool | None:
    """原盤の config.json の tie_word_embeddings (マルチモーダルでは text_config も見る)。無ければ None、食い違えば False。"""
    t = config.get("text_config")
    got = {c["tie_word_embeddings"] for c in (config, t if isinstance(t, dict) else {})
           if isinstance(c.get("tie_word_embeddings"), bool)}
    return got == {True} if got else None


def _embeddings(bi) -> list:
    """原盤の、言語モデルのトークンの埋め込みの重みの名前。"""
    tower = generic.GenericAdapter().tower_of
    return [n for n in bi.names() if n.endswith(".weight") and _leaf(n[:-len(".weight")]) in generic.EMBED_LEAVES
            and tower(n) == "language"]


def _tied_embedding(module: str, config: dict, bi, copies: list, pair) -> str | None:
    """重みが原盤に無い出力層 module の LoRA などが、実際に変える埋め込みの名前 (``TIED_RULE``)。確かな根拠が無ければ None。

    根拠は、設定の tie_word_embeddings が true であること。設定に無ければ (既定は構造と版で違う)、アダプタにある出力層のもとの
    重みの写し copies が、原盤の埋め込みとバイトまで同じこと。pair: LoRA の (A の形, B の形) か None。"""
    emb = _embeddings(bi) if _leaf(module) in generic.HEAD_LEAVES else []
    tie = _tie_setting(config)
    if len(emb) != 1 or tie is False:
        return None
    if tie is None and not any(_same_bytes(c, bi[emb[0]]) for c in copies):
        return None
    return emb[0] if pair is None or False in _fits(bi[emb[0]].shape, *pair) else None


def _saved_module(cfg: dict, module: str) -> bool:
    """module が、丸ごと保存するモジュール (modules_to_save) に入っているか。"""
    ms = cfg.get("modules_to_save")
    return isinstance(ms, list) and any(isinstance(m, str) and m and (module == m or module.endswith("." + m)) for m in ms)


def _whole_tensor(cfg: dict, bad, name: str) -> bool:
    """原盤に相手の無いテンソル name が、丸ごとの重みか (モデルに加わるテンソル)。方式を読めないアダプタでは、設定の modules_to_save に
    あるものだけ。ほかはアダプタの部品かもしれないので、追加されたテンソルとは言わない。"""
    module, _, last = name.rpartition(".")
    if last not in ("weight", "bias") or any(p == "base_layer" or "lora" in p.lower() for p in name.split(".")):
        return False
    return not bad or _saved_module(cfg, module)


def _separate_head(cfg: dict, config: dict, bi, replaced: list) -> bool:
    """埋め込みを丸ごと置き換えるアダプタをマージすると、出力層が別のテンソルになるか (``SEPARATE_HEAD_RULE``)。replaced: アダプタに
    丸ごとの重みがある原盤のテンソル。"""
    a = config.get("architectures")
    return (any(isinstance(x, str) and _LM_ARCHITECTURE.search(x) for x in (a if isinstance(a, list) else ()))
            and cfg.get("task_type") not in _NOT_LM_TASKS and not cfg.get("ensure_weight_tying")
            and not any(_leaf(n[:-len(".weight")]) in generic.HEAD_LEAVES for n in bi.names() if n.endswith(".weight"))
            and any(n in replaced and _saved_module(cfg, n[:-len(".weight")]) for n in _embeddings(bi)))


def _lora(cfg, bad, module, parts, base_t, floats, held, square) -> tuple:
    """1 つのモジュールの部品 {(部品, 残り): TensorInfo} → (計算できる形の辞書, 種類, 計算できない理由)。
    held(原盤の形, adapter_rank=rank) が None でなければ因子を読まず、その結果を "held" に残す (解析はそれに従って飛ばす)。
    square(): 正方の重みの向きと、それを確かめたか (``_square_transposed``)。"""
    for (part, _rest) in sorted(parts):
        for m, kind in _KINDS:
            if part.startswith(m):
                return None, kind, _unsupported_reason(kind)
    if bad:
        return None, "adapter settings", bad
    names = {}
    for (part, rest), t in sorted(parts.items()):
        if part not in ("lora_A", "lora_B"):
            return None, "unknown LoRA tensor", f"the tensor {part[:40]} is not known to this version"
        if rest[-1:] != ("weight",) or len(rest) > 2:
            return None, "LoRA with a bias" if rest[-1:] == ("bias",) else "unknown LoRA tensor", \
                f"only {part}.weight is supported"
        if part in names:
            return None, "several adapters", "the folder has more than one adapter for this module"
        names[part] = t
    if len(names) != 2:
        return None, "incomplete pair", "lora_A or lora_B is missing"
    A, B = names["lora_A"], names["lora_B"]
    if len(base_t.shape) != 2 or len(A.shape) != 2 or len(B.shape) != 2:
        return None, "LoRA on a layer that is not linear", "only 2-D weights are supported"
    if A.dtype not in floats or B.dtype not in floats or base_t.dtype not in floats:
        return None, "dtype", f"dtypes {A.dtype} / {B.dtype} on base {base_t.dtype}: only BF16 / F16 / F32 / F64 are read"
    r = A.shape[0]
    fits = _fits(base_t.shape, A.shape, B.shape)
    if r < 1 or B.shape[1] != r or not fits:
        return None, "shape", (f"lora_B {list(B.shape)} x lora_A {list(A.shape)} does not give the shape of the base "
                               f"tensor {list(base_t.shape)}")
    s, why = scaling(cfg, module, r)
    if why:
        return None, "adapter settings", why
    tr, confirmed = (fits[0], True) if len(fits) == 1 else square()
    if tr is None:
        return None, "square weight", ("the base weight is square, and the other layers do not agree with each other or with "
                                       "fan_in_fan_out, so whether the difference is transposed cannot be determined")
    t = {"kind": "lora", "A": A, "B": B, "rank": int(r), "scaling": s, "transpose": tr, "confirmed": confirmed, "zero": s == 0,
         "held": held(base_t.shape, adapter_rank=int(r))}
    if t["held"] is not None:
        return t, None, None
    a, b = io.load_tensor(A), io.load_tensor(B)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None, "not finite", "lora_A or lora_B has values that are not finite"
    t["zero"] = s == 0 or not a.any() or not b.any()
    if not math.isfinite(s * float(np.abs(b).max())):
        return None, "not finite", "the scaling times lora_B is too large for float64"
    return t, None, None


def _unsupported_reason(kind: str) -> str:
    return _TOKENS_REASON if kind == "trained token rows" else f"{kind} is not supported"


def _pair_shapes(parts: dict) -> tuple | None:
    """モジュールの部品のうち lora_A と lora_B の重みの形 (1 つずつあるとき)。"""
    got = [[t.shape for (p, rest), t in parts.items() if p == part and rest[-1:] == ("weight",)]
           for part in ("lora_A", "lora_B")]
    return (got[0][0], got[1][0]) if [len(g) for g in got] == [1, 1] else None


def _grouped(unsupported: list) -> list:
    """(種類, 名前, 理由) の並び → 種類と理由ごとの件数と例 (先頭の MAX_LISTED 種類)。"""
    by: dict = {}
    for kind, label, reason in unsupported:
        e = by.setdefault((kind, reason), {"kind": kind, "reason": reason, "count": 0, "examples": []})
        e["count"] += 1
        if len(e["examples"]) < 5:
            e["examples"].append(label)
    return [by[k] for k in sorted(by)][:MAX_LISTED]


def mark_failed(p: dict, name: str, kind: str, reason: str) -> None:
    """計算できる見込みだった原盤のテンソル name を、計算できなかったものに数え直す (計画の記録を書き換える)。"""
    p["unsupported"].append((kind, name[:-len(".weight")], reason))
    c = p["record"]["counts"]
    c["lora_modules_computed"] -= 1
    c["unsupported"] += 1
    p["record"]["unsupported"] = _grouped(p["unsupported"])


def _same_bytes(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and io.tensor_sha256(a) == io.tensor_sha256(b)


def _read_all(shape, adapter_rank) -> None:
    """``plan`` の held の既定: 飛ばすテンソルは無い。"""


def plan(adapter_dir: str, di, bi, floats, held=_read_all, base_config: dict | None = None) -> dict:
    """アダプタのフォルダ (索引 di) を原盤 (索引 bi、設定 base_config) に当てた計画。

    戻り値: targets (原盤の名前 → 計算のしかた。変わらないものは入らない)、orphans (原盤に相手の無い、計算できない部品の名前 →
    種類と理由)、added (原盤に相手の無い丸ごとの重みの名前)、usable (計算できるか比べられるものが 1 つでもあるか)、record
    (``results.adapter_delta``)、unsupported (計算できないもの。orphans を含む)。"""
    cfg, bad = read_config(adapter_dir)
    bad = bad or config_problem(cfg)
    base_config = base_config or {}
    mods, full = {}, []
    for n in di.names():
        module, part, rest = _split(_strip(n))
        if module is None:
            full.append(n)
        else:
            mods.setdefault(module, {})[(part, tuple(rest))] = di[n]
    found = {m: _find(m + ".weight", bi) for m in sorted(mods)}
    pairs = [(m, bi[bn].shape, *ab) for m, (bn, _) in found.items() if bn for ab in [_pair_shapes(mods[m])] if ab]
    seen, setting = _directions(bi, pairs), bool(cfg.get("fan_in_fan_out"))
    tied: dict = {}                             # 重みが原盤に無い出力層 → 共有する埋め込み
    for m in (m for m, (bn, _) in found.items() if bn is None):
        copies = [di[n] for n in full if _strip(n) == m + ".base_layer.weight"]
        e = _tied_embedding(m, base_config, bi, copies, _pair_shapes(mods[m]))
        if e:
            tied[m], found[m] = e, (e, False)
    targets, orphans, unconfirmed = {}, {}, set()
    unmatched, added, unsupported, renamed, zero, replaced = [], [], [], [], [], []
    n_lora = n_full = n_same = 0

    def skip(base_name, label, kind, reason):
        unsupported.append((kind, label, reason))
        (orphans if base_name is None else targets)[label if base_name is None else base_name] = {
            "kind": "unsupported", "what": kind, "reason": reason}

    def square(m):
        if m in tied:                           # 埋め込みは [語彙, 幅] で、出力層の [出力, 入力] と同じ向き
            return False, True
        return _square_transposed(m, seen, setting, _known_transposed(m, base_config))

    for module in sorted(mods, key=lambda m: (not m, m)):       # 層に付かない共有のテンソルは最後
        bn, ren = found[module]
        whole = None if bn else _find(module, bi)[0]        # 部品の付き先が .weight でないパラメータ
        files = sorted(t.name for t in mods[module].values())
        if bn is None and whole is None:
            unmatched += files
            kind = next((k for p, _ in sorted(mods[module]) for m, k in _KINDS if p.startswith(m)), None)
            if module or not unsupported:       # 共有のテンソルは、それを使う層の部品を挙げてあれば数えない
                skip(None, module or files[0], kind or ("adapter settings" if bad else _NO_COUNTERPART),
                     _unsupported_reason(kind) if kind else bad or _NO_COUNTERPART_REASON)
            continue
        if ren:
            renamed.append((module + ".weight", bn))
        if bn is None:
            skip(whole, module, "LoRA on a parameter", "only the weight of a linear layer is supported")
        elif bn in targets or bn in zero:
            if bn in zero:
                zero.remove(bn)
            if targets.get(bn, {"kind": "lora"})["kind"] == "lora":
                n_lora -= 1
            skip(bn, module, "several adapters", "more than one adapter module gives this base tensor")
        else:
            t, kind, why = _lora(cfg, bad, module, mods[module], bi[bn], floats, held, lambda m=module: square(m))
            if t is None:
                skip(bn, module, kind, why)
            else:
                n_lora += 1
                if t["zero"]:
                    zero.append(bn)
                else:
                    targets[bn] = t
                    if not t["confirmed"]:
                        unconfirmed.add(bn)
    # 共有する埋め込みの中身 (先頭は原盤のもの、ほかはアダプタが埋め込みに保存したもの)。設定で共有が分かるときだけ
    emb = _embeddings(bi) if _tie_setting(base_config) else []
    shared = [bi[emb[0]], *(di[f] for f in full if _find(_strip(f), bi)[0] == emb[0])] if len(emb) == 1 else []
    for n in full:                              # 部品でないテンソル: 丸ごとの重み (modules_to_save、bias など)
        name = _strip(n)
        bn, ren = _find(name, bi)
        inner = None if bn else _BASE_LAYER.sub(r".\2", name)
        copy = bool(inner) and inner != name    # 部品を付けた層の、もとの重み・bias
        if copy:
            name = inner
            bn, ren = _find(name, bi)
            if bn is None:                      # 埋め込みと共有する出力層の、もとの重み
                bn = tied.get(name.removesuffix(".weight"))
        if bn is None:
            head, _, last = name.rpartition(".")
            if (last == "weight" and _leaf(head) in generic.HEAD_LEAVES and not _saved_module(cfg, head)
                    and any(_same_bytes(di[n], x) for x in shared)):
                n_full, n_same = n_full + 1, n_same + _same_bytes(di[n], shared[0])     # 共有する埋め込みを、出力層の名前でも保存したもの
                continue
            unmatched.append(n)
            if _whole_tensor(cfg, bad, _strip(n)):
                added.append(n)
            elif copy and head in orphans:      # 計算できない部品として挙げた層の、もとの重み・bias
                continue
            else:
                skip(None, _strip(n), "adapter settings" if bad else _NO_COUNTERPART, bad or _NO_COUNTERPART_REASON)
        elif bn in targets or bn in zero:
            if copy and _same_bytes(di[n], bi[bn]):     # もとの重みの写し (埋め込みの LoRA で PEFT が一緒に保存する)
                n_full, n_same = n_full + 1, n_same + 1
                continue
            if bn in zero:
                zero.remove(bn)
                n_lora -= 1
            elif targets[bn]["kind"] == "lora":
                n_lora -= 1
            replaced.append(bn)
            skip(bn, n, "several adapters", "the adapter has its own copy of this base tensor, and its bytes are not the same as "
                 "those of the base" if copy else "the adapter has both a replacement and a LoRA for this base tensor")
        elif tuple(di[n].shape) != tuple(bi[bn].shape) or di[n].dtype not in floats or bi[bn].dtype not in floats:
            skip(bn, n, "full tensor", f"{di[n].dtype} {list(di[n].shape)} cannot be compared with the base tensor "
                                       f"{bi[bn].dtype} {list(bi[bn].shape)}")
        else:
            if ren:
                renamed.append((name, bn))
            n_full += 1
            replaced.append(bn)
            if _same_bytes(di[n], bi[bn]):
                n_same += 1
            else:
                targets[bn] = {"kind": "full", "tensor": di[n]}
    if bad and not unsupported:                 # 対応していない設定なのに、その部品が見当たらない
        skip(None, CONFIG, "adapter settings", bad)
    rec = {"formula": FORMULA, "not_examined": NOT_EXAMINED, "counts_rule": COUNTS_RULE,
           "counts": {"adapter_tensors": len(di.tensors), "lora_modules_computed": n_lora, "lora_modules_zero": len(zero),
                      "full_tensors_compared": n_full, "full_tensors_identical": n_same,
                      "unsupported": len(unsupported), "unmatched_adapter_tensors": len(unmatched)},
           "config": {k: cfg.get(k) for k in ("peft_type", "r", "lora_alpha", "use_rslora", "fan_in_fan_out")
                      if isinstance(cfg.get(k), (str, int, float, bool, type(None)))},
           "unsupported": _grouped(unsupported),
           "unmatched": {"count": len(unmatched), "examples": sorted(unmatched)[:MAX_LISTED]}}
    if renamed:
        rec["renamed"] = {"count": len(renamed), "rule": RENAME_RULE,
                          "examples": [{"adapter": a, "base": b} for a, b in sorted(renamed)[:5]]}
    other_way = [n for n, t in targets.items() if t.get("transpose", setting) != setting]
    if other_way:
        rec["fan_in_fan_out_not_followed"] = {"count": len(other_way), "rule": DIRECTION_RULE, "examples": sorted(other_way)[:5]}
    unconfirmed = sorted(n for n in unconfirmed if targets[n]["kind"] == "lora")
    if unconfirmed:
        rec["direction_not_confirmed"] = {"count": len(unconfirmed), "rule": UNCONFIRMED_RULE, "examples": unconfirmed[:5]}
    if tied:
        rec["tied_output_layer"] = {"rule": TIED_RULE, "examples": [{"adapter": m, "base": e} for m, e in sorted(tied.items())[:5]]}
    if _separate_head(cfg, base_config, bi, replaced) and not any(_strip(n) == "lm_head.weight" for n in added):
        rec["separate_output_layer"] = {"rule": SEPARATE_HEAD_RULE, "tensor": "lm_head.weight"}
        added.append("lm_head.weight")
    others = other_adapters(adapter_dir)
    if others:
        rec["adapters_in_subfolders"] = {"count": len(others), "rule": SUBFOLDERS_RULE, "examples": others[:5]}
    return {"targets": targets, "orphans": dict(sorted(orphans.items())), "added": sorted(added), "usable": n_lora + n_full > 0,
            "record": rec, "unsupported": unsupported}


def diff_of(p: dict, bi, di) -> dict:
    """計画から ``io.diff_models`` と同じ形の数え上げ (``COUNTS_RULE``) を作る。"""
    changed = sorted(p["targets"])
    by: dict = {}
    for n in changed:
        c = io.tensor_class(n)
        by[c] = by.get(c, 0) + 1
    nb = len(bi.tensors)
    return {"counts": {"base_tensors": nb, "deriv_tensors": len(di.tensors), "common": nb, "changed": len(changed),
                       "unchanged": nb - len(changed), "only_in_base": 0, "only_in_deriv": len(p["added"]),
                       "dtype_diff": 0, "shape_diff": 0},
            "keyset": {"only_in_base": [], "only_in_deriv": list(p["added"])}, "dtype_diff": [], "shape_diff": [],
            "changed_by_class": dict(sorted(by.items())), "changed_tensors": changed, "tensor_sha256": {},
            "counts_rule": COUNTS_RULE}


def factors(t: dict) -> tuple:
    """(L [出力, r], R [r, 入力]) float64。ΔW = L @ R。"""
    a = io.load_tensor(t["A"]).astype(np.float64)
    b = io.load_tensor(t["B"]).astype(np.float64) * t["scaling"]
    return (a.T, b.T) if t["transpose"] else (b, a)


def _lowrank_fro(L, R) -> float:
    """‖L @ R‖_F (密に展開しない)。"""
    return float(np.linalg.norm(np.linalg.qr(L, mode="r") @ np.linalg.qr(R.T, mode="r").T))


def analyze(W, L, R, side: str, topk: int, K: int, fit_model: str) -> tuple:
    """ΔW = L @ R の (spectral, direction, (U, V))。項目の意味は ``svd.spectral``・``direction.tensor_direction`` と同じ。
    有限の値で計算できなければ ``NotComputable``。"""
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            st, dr, uv = _analyze(W, L, R, side, topk, K, fit_model)
    except (np.linalg.LinAlgError, OverflowError) as e:
        raise NotComputable(f"the statistics of the difference could not be computed ({type(e).__name__})") from None
    vals = [st["base_fro_norm"], st["delta_fro_norm"], *st["sigma_topk"]]
    if dr is not None:
        vals += [c[k] for c in dr["components"] for k in ("q", "fit_coef", "proj_cos", "lambda_ls")]
        vals += [c[k] for c in dr["cumulative"] for k in ("fit_residual_rel", "fit_residual_ls_rel", "svd_residual_rel")]
        vals.append(dr["row_norm"]["deriv_vs_base_max_abs_change"])
    if not all(v is None or math.isfinite(v) for v in vals):
        raise NotComputable("the base tensor or the statistics of the difference have values that are not finite in float64")
    return st, dr, uv


def _analyze(W, L, R, side: str, topk: int, K: int, fit_model: str) -> tuple:
    m, n = W.shape
    qb, rb = np.linalg.qr(L)
    qa, ra = np.linalg.qr(R.T)
    u, s, vt = np.linalg.svd(rb @ ra.T, full_matrices=False)
    s = s[:min(m, n)]
    fro2 = float(s @ s)
    s1 = float(s[0])
    k = min(K, int((s > s1 * 1e-12).sum())) if s1 > 0 else 0
    U, V = qb @ u[:, :k], qa @ vt[:k].T
    anchor = None
    for i in range(k):
        U[:, i], V[:, i], j = svd.normalize_sign(U[:, i], V[:, i])
        anchor = j if i == 0 else anchor
    w2, wtu, wv, wr = np.zeros(m), np.zeros((n, k)), np.zeros((m, k)), np.zeros((m, L.shape[1]))
    step = max(1, CHUNK_ELEMENTS // max(1, n))
    for a in range(0, m, step):
        w = W[a:a + step].astype(np.float64)
        w2[a:a + step] = np.einsum("ij,ij->i", w, w)
        wtu += w.T @ U[a:a + step]
        wv[a:a + step] = w @ V
        wr[a:a + step] = w @ R.T
    base = math.sqrt(float(w2.sum()))
    n_sing = min(m, n)
    sig = [float(x) for x in s[:topk]] + [0.0] * max(0, min(topk, n_sing) - len(s))
    st = svd.SpectralResult(shape=(m, n), method="adapter_factors_qr_svd_f64", base_fro_norm=base,
                            delta_fro_norm=math.sqrt(fro2), sigma_topk=sig, rank99=svd._rank99(s ** 2, fro2),
                            n_singular=n_sing, sigma1=s1, u1=None, v1=None, u1_anchor=anchor,
                            extra={"adapter_rank": int(L.shape[1])}).stats()
    if s1 <= 0:
        return st, None, None
    out_side = side == direction.SIDE_OUT
    comps, cum = [], []
    Lf, Rf, Ll, Rl = [L], [R], [L], [R]
    for i in range(k):
        uu, vv, x = U[:, i], V[:, i], (wtu if out_side else wv)[:, i]
        q = float(x @ (vv if out_side else uu))
        an2 = float(x @ x)
        lam = -float(s[i]) / q if q != 0 else math.inf
        lam_ls = -float(s[i]) * q / an2 if an2 > 0 else 0.0
        first = i == 0 and math.isfinite(lam)
        coef = lam if first else lam_ls
        comps.append({"component": i + 1, "sigma": float(s[i]), "q": q, "lambda": direction._f(lam),
                      "proj_cos": q / math.sqrt(an2) if an2 > 0 else None, "lambda_ls": lam_ls if an2 > 0 else None,
                      "fit_coef": coef, "fit_coef_rule": "lambda" if first else "lambda_ls",
                      "action": "remove" if q < 0 else ("amplify" if q > 0 else "orthogonal")})
        le, ri = (uu, x) if out_side else (x, vv)
        for c, Ls, Rs in ((coef, Lf, Rf), (lam_ls, Ll, Rl)):
            Ls.append(c * le[:, None])
            Rs.append(ri[None, :])
        cum.append({"k": i + 1,
                    "fit_residual_rel": _lowrank_fro(np.hstack(Lf), np.vstack(Rf)) / base if base else None,
                    "fit_residual_ls_rel": _lowrank_fro(np.hstack(Ll), np.vstack(Rl)) / base if base else None,
                    "svd_residual_rel": math.sqrt(float(s[i + 1:] @ s[i + 1:])) / base if base else None})
    d2 = np.clip(w2 + 2 * np.einsum("ij,ij->i", L, wr) + np.einsum("ij,ij->i", L @ (R @ R.T), L), 0.0, None)
    ok = w2 > 0
    dr = {"side": side, "n_components": k, "components": comps, "cumulative": cum, "base_fro_norm": base,
          "fit_model": fit_model, "floor_dtype": None, "floor_rel": None,
          "floor_note": "no rounding floor: the difference comes from an adapter, not from saved weights",
          "fit_residual_rel": cum[-1]["fit_residual_rel"], "fit_residual_ls_rel": cum[-1]["fit_residual_ls_rel"],
          "row_norm": {"deriv_vs_base_max_abs_change":
                       float(np.abs(np.sqrt(d2[ok] / w2[ok]) - 1.0).max()) if ok.any() else None},
          "residual_spectral_ratio": None}
    return st, dr, (U, V)


NOT_APPLICABLE_HEAD = "declared rules that cannot be checked on an adapter: "
OTHER_REASON = "; also: "


def not_applicable_note(gone: list) -> str:
    """照合しなかった規則の名前と理由の 1 文 (画面・まとめの日本語は ``reporting.note_text``)。"""
    return NOT_APPLICABLE_HEAD + ", ".join(g["rule"] for g in gone) + " (" + FLOOR_REASON + ")"


def split_declaration(decl: dict | None) -> tuple:
    """(丸め床の規則を除いた宣言, 除いた規則の記録)。"""
    pt = (decl or {}).get("per_tensor") or {}
    gone = [k for k in FLOOR_RULES if k in pt]
    if not gone:
        return decl, []
    out = dict(decl)
    out["per_tensor"] = {k: v for k, v in pt.items() if k not in gone}
    return out, [{"rule": f"per_tensor.{k}", "declared": pt[k], "reason": FLOOR_REASON} for k in gone]


DIRECTION_NOTE_HEAD = "declared rules that depend on a direction that was not confirmed: "


def direction_note(decl: dict | None, results: dict) -> str | None:
    """向きを確かめていない層があり、向きで値が変わる規則が宣言にあるときの 1 文 (画面・まとめの日本語は ``reporting.note_text``)。"""
    rules = [f"{sec}.{k}" for sec, keys in DIRECTION_RULES for k in keys if k in ((decl or {}).get(sec) or {})]
    ts = sorted({r["parent"] for r in results["rows"] if (r.get("adapter") or {}).get("direction_confirmed") is False})
    if not rules or not ts:
        return None
    return (f"{DIRECTION_NOTE_HEAD}{', '.join(rules)} ({len(ts)} square weight(s), e.g. {ts[0]}; "
            "results.adapter_delta.direction_not_confirmed); merge the adapter and inspect the merged folder to check them")
