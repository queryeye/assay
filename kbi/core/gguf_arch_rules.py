"""GGUF の構造ごとの変換規則 (quant static で、safetensors のフル精度側を GGUF の量子化側と対応づけるときに使う)。

gguf パッケージの TensorNameMap は HF 名 → GGUF 名の表だけを持ち、変換スクリプト (llama.cpp の conversion/*.py) が
構造ごとに当てる変換 (名前の接頭辞の除去、norm の重みに足す値、変換が合成して書くテンソル) は持たない。ここにはその
規則を、構造の名前 (GGUF の general.architecture) をキーにした表 (``ARCH_RULES``) で持つ。表に無い構造は従来どおり
(gguf の TensorNameMap と、llama の attn_q / attn_k の並べ替えの候補) で、この表は使わない。

1 つの構造の規則 (``ArchRule``):

- ``name_replace``: HF 名の中の文字列の置き換え (変換スクリプトが名前の表を引く前に当てるもの)。
- ``mmproj_prefixes``: 変換スクリプトがテキストの GGUF に書かず、別のファイル (mmproj) に書くテンソルの名前の接頭辞。
  テキストの GGUF とは対応づけず、対応しなかった名前にも数えない (数と例を記録に残す)。
- ``names`` / ``block_names``: 名前の表 (置き換えの後の HF 名の幹 → GGUF 名の幹。``block_names`` は
  ``model.layers.{bid}.`` の後ろ → ``blk.{bid}.`` の後ろ)。gguf パッケージがこの構造を知らない版でも名前を引けるように
  持つ。知っている版では gguf の TensorNameMap でも引き、両方が同じ名前を返したものだけを対応づける。
- ``qk_permute``: attn_q / attn_k の行の並べ替え (``io_gguf_ext.llama_permute`` と同じ並べ替え) を変換が当てるか。
  当てる構造では、並べ替えあり / なしを実データで選ぶ従来の作法の expected を「あり」にする。
- ``norm_shift``: (名前の末尾, 足す値)。HF 名がこの末尾で終わるテンソルに、変換はこの値を足して書く。データから
  選ばず、規則として必ず当てる (``NORM_SHIFT_RULE``)。
- ``synthesized``: 変換が合成して書くテンソル (フル精度側に対応するテンソルが無い)。層ごとに、HF 名
  ``model.layers.{bid}.<synth_on>`` があるときに書かれる。値は全要素が同じで、config.json のキーの値か定数
  (``SYNTHESIZED_RULE``)。

これとは別に、変換が config.json の値から計算して書くテンソル ``rope_freqs.weight`` (Llama 3 系の RoPE の倍率) を、式で
計算した値と照合する (``check_rope_freqs``。構造は ``ROPE_FREQS_ARCHS``)。名前の対応づけは従来どおりのまま。

``ARCH_RULES`` にこの版で持つのは muse-glimmer だけ。出所: llama.cpp の conversion/muse_glimmer.py (``MuseGlimmerModel`` の
``norm_shift`` / ``modify_tensors`` / ``_unpermute_for_rope``)、conversion/base.py (``ModelBase.filter_tensors`` の
``language_model.`` の除去、``TextModel`` の hparams への text_config の取り込み、``prepare_tensors`` の F32 への変換)、
gguf-py の constants.py (``MODEL_ARCH.MUSE_GLIMMER`` のテンソルの一覧) と tensor_mapping.py。2026-12-21 に master
(6b9ba4f) で読んだ。llama.cpp: MIT License, Copyright (c) 2023-2026 The ggml authors。gguf-py: MIT License,
Copyright (c) 2023 Georgi Gerganov (どちらもその版の LICENSE の表記。NOTICE の 9)。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# 規則で決まった変換として norm に値を足したことの説明 (行の transform と results.summary.norm_shift)
NORM_SHIFT_RULE = (
    "for an architecture whose GGUF converter adds a constant to some norm weights (mapping.arch_rules.norm_shift), "
    "that constant is added to the full-precision values before they are compared, in the arithmetic of the converter "
    "(the full-precision value converted to float32, or kept in float16 for an F16 tensor, plus the constant in that "
    "type, then stored as float32); it is applied by the architecture's conversion rule, not chosen from the data, so "
    "a quantized file whose norms lack the constant is reported as different, not matched the other way")

# 変換が合成して書くテンソルの確かめ方 (行の mapping と params.gguf_arch_rules)
SYNTHESIZED_RULE = (
    "a tensor that the GGUF converter of the architecture writes without a full-precision counterpart "
    "(mapping.arch_rules.synthesized) is compared with the value the conversion rule gives: every element equal to "
    "a constant of the rule, or to a value read from the full-precision side's config.json (taken from text_config "
    "when present, as the converter does), in float32, with the length the rule gives (head_dim of config.json, "
    "which must agree with <arch>.attention.key_length of the GGUF when both are present); a difference counts like "
    "any other difference of an unquantized tensor; when the config.json value cannot be read, only that all elements "
    "are equal is checked: such a row is unsupported with the reason (not a pass) if they are, and different if they "
    "are not; a synthesized tensor that the quantized file lacks is counted as an unmatched full-precision name "
    "(synthesized:<GGUF name>); in results.summary.synthesized, n_identical and n_differ count the tensors compared "
    "as unquantized values, n_value_not_read those checked only for equal elements, and n_other the rest (stored in a "
    "quantized type and measured like any other quantized tensor, a shape mismatch, or skipped); when the length "
    "comes from the GGUF's key_length because config.json gives no usable head_dim, the length of attn_k_norm is "
    "taken from the file itself and only its values are checked against the rule")

# mmproj に行くテンソル (テキストの GGUF とは対応づけない) の扱い (mapping.arch_rules.mmproj_excluded.rule)
MMPROJ_RULE = (
    "the converter of the architecture writes these tensors (the vision tower and its projector) to a separate "
    "multimodal projector file (mmproj), not to the text GGUF; they are not matched with the text GGUF, are not "
    "counted as unmatched and were not compared; compare the mmproj file separately")

# 合成されたテンソルの行の mapping.rule
SYNTH_MAPPING_RULE = "synthesized by the converter (no full-precision tensor)"

# 合成されたテンソルのフル精度側の名前の接頭辞 (フル精度側のフォルダには無い名前。GGUF の名前を後ろに付ける)
SYNTH_PREFIX = "synthesized:"


@dataclass(frozen=True)
class ArchRule:
    arch: str
    source: str
    name_replace: tuple = ()                     # (古い, 新しい)
    mmproj_prefixes: tuple = ()
    names: dict = field(default_factory=dict)
    block_names: dict = field(default_factory=dict)
    qk_permute: bool = False
    qk_heads_config: tuple = ("num_attention_heads", "num_key_value_heads")
    norm_shift: tuple | None = None              # (HF 名の末尾, 足す値)
    synth_on: str | None = None             # この HF 名 (model.layers.{bid}. の後ろ) があれば合成する
    synthesized: tuple = ()                      # (GGUF 名の幹 (blk.{bid}. の後ろ), ("const", 値) か ("config", キー))
    synth_length_config: str = "head_dim"


ARCH_RULES = {
    "muse-glimmer": ArchRule(
        arch="muse-glimmer",
        source="llama.cpp conversion/muse_glimmer.py MuseGlimmerModel (MIT License)",
        name_replace=("language_model.", ""),
        mmproj_prefixes=("model.vision_tower.", "model.vision_adapter.", "model.vision_projection."),
        names={"model.embed_tokens": "token_embd", "lm_head": "output", "model.norm": "output_norm"},
        block_names={
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "post_attention_norm",
            "pre_feedforward_layernorm": "ffn_norm",
            "post_feedforward_layernorm": "post_ffw_norm",
            "self_attn.q_proj": "attn_q",
            "self_attn.k_proj": "attn_k",
            "self_attn.v_proj": "attn_v",
            "self_attn.o_proj": "attn_output",
            "self_attn.gate_proj": "attn_gate",
            "mlp.gate_proj": "ffn_gate",
            "mlp.up_proj": "ffn_up",
            "mlp.down_proj": "ffn_down",
        },
        qk_permute=True,
        norm_shift=("layernorm.weight", 1.0),
        synth_on="self_attn.q_proj.weight",
        synthesized=(("attn_q_norm.weight", ("config", "qk_scale_factor")),
                     ("attn_k_norm.weight", ("const", 1.0))),
    ),
}

TRY_SUFFIXES = (".weight", ".bias")


def rule_for(arch) -> ArchRule | None:
    return ARCH_RULES.get(arch) if isinstance(arch, str) else None


def strip_name(rule: ArchRule, name: str) -> str:
    """変換スクリプトが名前の表を引く前の置き換え (``ModelBase.filter_tensors`` と同じく、名前の中のどこでも置き換える)。"""
    if rule.name_replace:
        return name.replace(rule.name_replace[0], rule.name_replace[1])
    return name


def is_mmproj(rule: ArchRule, name: str) -> bool:
    return any(name.startswith(p) for p in rule.mmproj_prefixes)


def name_table(rule: ArchRule, n_blocks: int) -> dict:
    """置き換えの後の HF 名の幹 → GGUF 名の幹。"""
    t = dict(rule.names)
    for bid in range(int(n_blocks)):
        for k, v in rule.block_names.items():
            t[f"model.layers.{bid}.{k}"] = f"blk.{bid}.{v}"
    return t


def lookup(table: dict, key: str):
    """gguf の ``TensorNameMap.get_name(key, try_suffixes=(".weight", ".bias"))`` と同じ引き方。"""
    v = table.get(key)
    if v is not None:
        return v
    for s in TRY_SUFFIXES:
        if key.endswith(s):
            v = table.get(key[:-len(s)])
            if v is not None:
                return v + s
    return None


def text_config(cfg) -> tuple:
    """変換スクリプトが読む hparams (config.json の text_config を最上位に重ねたもの) と、text_config があったか。"""
    if not isinstance(cfg, dict):
        return None, False
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        return {**cfg, **tc}, True
    return cfg, False


def config_key_path(cfg, key: str) -> str:
    tc = cfg.get("text_config") if isinstance(cfg, dict) else None
    return f"text_config.{key}" if isinstance(tc, dict) and key in tc else key


def config_int(h, key: str):
    """hparams の正の整数 (真偽値は除く)。無い・合わないなら None。"""
    v = (h or {}).get(key)
    if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
        return None
    return v


def config_float(h, key: str):
    """hparams の有限の数 (真偽値は除く)。無い・合わないなら None。"""
    v = (h or {}).get(key)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        f = float(v)
    except (OverflowError, ValueError):
        return None
    return f if math.isfinite(f) else None


def shown_value(v, limit: int = 64) -> str:
    """理由の文に書く config.json の値。長い値は途中で切ったと分かる形 (先頭 + "..." + 元の長さ) にする。"""
    s = repr(v)
    return s if len(s) <= limit else f"{s[:limit]}... ({len(s)} characters)"


def config_why_not(cfg, h, key: str, what: str) -> str:
    """config.json の値 key が使えない理由の文 (``config_int`` / ``config_float`` が None を返したとき)。cfg: config.json
    の中身 (読めなければ None)、h: ``text_config`` の結果、what: 求める値の説明 (例 "a positive integer")。"""
    if cfg is None:
        return "config.json is missing or could not be read"
    if h is None:
        return f"config.json is not a JSON object ({type(cfg).__name__})"
    if key not in h:
        return f"config.json has no {key} (at the top level or in text_config)"
    return f"config.json {config_key_path(cfg, key)} = {shown_value(h[key])} is not {what}"


def norm_shift_for(rule: ArchRule, stripped_name: str):
    """この HF 名に変換が足す値 (無ければ None)。"""
    if rule.norm_shift and stripped_name.endswith(rule.norm_shift[0]):
        return float(rule.norm_shift[1])
    return None


def describe(rule: ArchRule) -> dict:
    """mapping.arch_rules に書く規則の説明 (入力によらない部分)。"""
    d = {"arch": rule.arch, "source": rule.source}
    if rule.name_replace:
        d["name_replace"] = {"old": rule.name_replace[0], "new": rule.name_replace[1],
                             "rule": "replaced anywhere in the full-precision name before the name table is looked up"}
    return d


# --------------------------------------------------------------------------- 変換が計算して書く RoPE の倍率

ROPE_FREQS = "rope_freqs.weight"
ROPE_FREQS_ARCHS = ("llama",)               # この式で照合する GGUF の general.architecture

# mapping.converter_tensors.rule
ROPE_FREQS_RULE = (
    "rope_freqs.weight is a tensor that the GGUF converter computes from config.json (rope_type llama3) and that has no "
    "full-precision counterpart; for architecture llama it is compared with the values the formula gives: with f(i) = "
    "rope_theta^(-2i/d), d = head_dim (hidden_size / num_attention_heads when absent), r = "
    "original_max_position_embeddings * f(i) / (2 pi) and s = (r - low_freq_factor) / (high_freq_factor - "
    "low_freq_factor), the value is 1 where r > high_freq_factor, factor where r < low_freq_factor, and "
    "1 / ((1 - s) / factor + s) between them, in float32; the tensor is confirmed, and not counted as unmatched, only when "
    "it is F32, has the length ceil(d / 2) and every element agrees: exactly outside the band between the two limits, and "
    "within the tolerance inside it; the config.json values are read from the full-precision folder (text_config on top "
    "when present, rope_parameters before rope_scaling), and when one of them is missing or cannot be used the tensor is "
    "not checked and stays unmatched")
ROPE_FREQS_TOLERANCE_RULE = (
    "relative tolerance of an element inside the band: 2^-24 * (8 + v * r * (ln(rope_theta) * 2i/d + 8) / (high_freq_factor "
    "- low_freq_factor)), v = the value of the formula; it bounds how far the rounding of the float32 power and of the few "
    "operations after it, which differ between math libraries, is carried into the value; elements within a relative 1e-5 of either limit count as inside the band (the formula is continuous there)")
_U32 = 2.0 ** -24
_BAND_EDGE = 1e-5


def rope_freqs_params(cfg) -> tuple:
    """config.json から倍率の式に使う値 → ({"rope_theta", "factor", "low_freq_factor", "high_freq_factor",
    "original_max_position_embeddings", "dim"}, None)。そろわなければ (None, 理由)。変換スクリプトの既定値では補わない。"""
    h, _ = text_config(cfg)
    if h is None:
        return None, config_why_not(cfg, h, "", "")
    key = "rope_parameters" if "rope_parameters" in h else "rope_scaling"
    rp = h.get(key)
    if isinstance(rp, dict) and isinstance(rp.get("full_attention"), dict):
        rp, key = rp["full_attention"], key + ".full_attention"
    if not isinstance(rp, dict):
        return None, "config.json has no rope_parameters or rope_scaling object"
    typ = rp.get("rope_type", rp.get("type"))
    if not isinstance(typ, str) or typ.lower() != "llama3":
        return None, f"config.json {key} does not say rope_type llama3"
    out = {}
    for k in ("rope_theta", "factor", "low_freq_factor", "high_freq_factor", "original_max_position_embeddings"):
        src = h if k not in rp and k in ("rope_theta", "original_max_position_embeddings") else rp
        v = config_float(src, k)
        if v is None or v <= 0:
            return None, f"config.json gives no usable {k} (a positive number) for the rope factors"
        out[k] = v
    if out["high_freq_factor"] <= out["low_freq_factor"]:
        return None, "config.json high_freq_factor is not above low_freq_factor"
    if h.get("head_dim") is not None:
        dim = config_int(h, "head_dim")
    else:
        a, b = config_int(h, "hidden_size"), config_int(h, "num_attention_heads")
        dim = a // b if a and b else None
    if not dim:
        return None, "config.json gives no usable head_dim (or hidden_size and num_attention_heads)"
    out["dim"] = dim
    return out, None


def rope_freqs_expected(p: dict) -> tuple:
    """``rope_freqs_params`` の値 → (倍率 float32 [ceil(dim/2)], 要素ごとの相対の許容差 float64。帯の外は 0)。"""
    f32 = np.float32
    lo, hi = p["low_freq_factor"], p["high_freq_factor"]
    e = np.arange(0, p["dim"], 2, dtype=f32) / f32(p["dim"])
    with np.errstate(all="ignore"):
        theta, factor, old = f32(p["rope_theta"]), f32(p["factor"]), f32(p["original_max_position_embeddings"])
        wave = f32(2 * math.pi) / (f32(1) / theta ** e)
        r = old / wave
        s = (r - f32(lo)) / f32(hi - lo)
        mid = f32(1) / ((f32(1) - s) / factor + s)
        w_lo, w_hi = p["original_max_position_embeddings"] / lo, p["original_max_position_embeddings"] / hi
        v = np.where(wave < w_hi, f32(1), np.where(wave > w_lo, factor, mid)).astype(f32)
        w = wave.astype(np.float64)
        band = (w >= w_hi * (1 - _BAND_EDGE)) & (w <= w_lo * (1 + _BAND_EDGE))
        tol = _U32 * (8 + np.abs(v.astype(np.float64)) * r.astype(np.float64)
                      * (abs(math.log(p["rope_theta"])) * e.astype(np.float64) + 8) / (hi - lo))
    return v, np.where(band, tol, 0.0)


def check_rope_freqs(arch, qtype, shape, load, cfg) -> dict | None:
    """GGUF の ``rope_freqs.weight`` を式の値と照合した記録 (対象の構造でなければ None)。load: 値を返す関数 (形と型が
    合うときだけ呼ぶ)。status: ``confirmed`` / ``differs`` / ``not_checked`` (reason つき)。"""
    if arch not in ROPE_FREQS_ARCHS:
        return None
    rec = {"tensor": ROPE_FREQS}
    p, why = rope_freqs_params(cfg)
    if p is None:
        return {**rec, "status": "not_checked", "reason": why}
    n = (p["dim"] + 1) // 2
    if qtype != "F32" or tuple(shape) != (n,):
        return {**rec, "status": "not_checked", "config": p,
                "reason": f"the tensor is {qtype} {[int(x) for x in shape]}, not F32 [{n}] as the formula gives"}
    want, tol = rope_freqs_expected(p)
    if not np.isfinite(want).all():
        return {**rec, "status": "not_checked", "config": p,
                "reason": "the formula gives values that are not finite for these config.json values"}
    got = np.asarray(load(), dtype=np.float32)
    w, g = want.astype(np.float64), got.astype(np.float64)
    with np.errstate(all="ignore"):
        rel = np.abs(g - w) / np.abs(w)
        ok = (got == want) | (rel <= tol)       # NaN はどちらも偽
    rec.update(status="confirmed" if ok.all() else "differs", config=p, n_elements=n,
               n_exact=int(np.count_nonzero(got == want)), n_differ=int(np.count_nonzero(~ok)),
               max_tolerance=float(tol.max()))
    if ok.all():
        rec["max_rel_diff"] = float(rel.max())
    else:
        rec["first_differ"] = [{"index": int(i), "expected": float(w[i]),
                                "found": float(g[i]) if np.isfinite(g[i]) else str(g[i])}
                               for i in np.nonzero(~ok)[0][:5]]
    return rec
