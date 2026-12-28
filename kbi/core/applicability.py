"""検査ごとの「掛けられる条件」の表と、配布物の素性 (``core.profile``) からの当てはめ。

まとめの「実施していない検査」を、この組で実行できるものと、この形式では実行できないものに分けるのに使う。README の表 (日英) も
``table_rows`` から作る (条件をここだけに書き、食い違わないようにする)。

当てはめは、ファイルの一覧とヘッダと設定ファイルから決めた**見込み**で、検査が始まる前の確かめの代わりではない。所見・区分・終了コード
には効かない。"""
from __future__ import annotations

from .. import adapters

QUANT_STATIC_FAMILIES = ("exl3", "fp8", "gguf", "nvfp4")       # quant static が読む量子化の形式

SIDES = {"base": ("the base", "原盤"), "deriv": ("the derivative", "派生")}


def _hf(x: dict) -> bool:
    """transformers で読むフォルダの形 (直下の config.json と model.safetensors か索引)。"""
    return x["loadable"]["config"] and x["loadable"]["safetensors_entry"]


def _st(x: dict) -> bool:
    return "safetensors" in x["formats"]


def _only_gguf(x: dict) -> bool:
    return "gguf" in x["formats"] and not _st(x)


def _quantized(x: dict) -> bool:
    """safetensors を読む検査から見て量子化の格納か (safetensors があれば、同じフォルダの GGUF は数えない)。"""
    return x["safetensors_quantized"] if _st(x) else x["quantized"]


def _as_gguf(s: dict, side: str) -> bool:
    """量子化の検査に渡すのが GGUF のファイルか (GGUF だけか、派生の safetensors がフル精度で量子化版は GGUF の方)。原盤に
    フル精度の safetensors があれば、同じフォルダの GGUF ではなくフォルダを渡す。"""
    x = s[side]
    return _only_gguf(x) or (side == "deriv" and "gguf" in x["formats"] and x["quantized"]
                             and not x["safetensors_quantized"])


def _whole_model(s: dict, side: str) -> bool:
    """量子化の検査に渡せるモデル全体があるか。アダプタだけの側は False。アダプタと、モデル全体の量子化版の GGUF が同じフォルダに
    ある派生は、GGUF の方を渡せるので True。"""
    x = s[side]
    g = x.get("gguf")
    if x["loadable"]["adapter_config"]:
        return side == "deriv" and bool(g and g["n_model_quantized"]) and _as_gguf(s, side)
    return not (_only_gguf(x) and g and g["general_types"]["values"] == ["adapter"])


def _full_base(x: dict) -> bool:
    """原盤に、量子化する前の版 (フル精度か FP8) があるか。"""
    fam = set(x["families"]) - ({"gguf"} if _st(x) else set())
    return not x["quantized"] or x["full_precision"] or fam == {"fp8"}


def _bad_sides(s: dict, ok) -> list:
    """条件 ok を満たさない側の名前。"""
    return [k for k in ("base", "deriv") if not ok(s[k])]


def _float16_only(s: dict) -> bool:
    """派生が F16 への変換か (派生の重みの大半が F16 で、原盤はそうでない)。"""
    b, d = (s[k]["dtypes"]["rows"][:1] for k in ("base", "deriv"))
    return bool(b and d) and d[0][0] == "F16" and b[0][0] in ("BF16", "F32", "F64")


def _lens_structure(x: dict) -> bool:
    """lens が層の場所を決められる構造か (``adapters.detect`` の判定と、言葉だけの Gemma 4 の除外)。"""
    m = x["model"][0] if x["model"] and x["model"][0]["path"] == "config.json" else None
    if m is None:
        return False
    a = adapters.detect(config={"architectures": m["classes"], "model_type": m["model_type"] or ""})
    text_only = m["model_type"] == "gemma4_text" or any(c.startswith("Gemma4ForCausalLM") for c in m["classes"])
    return bool(a.layer_path) and not text_only


# 条件: コード → (満たすか (素性 → 満たさない側の一覧か真偽), 条件の文 (英, 日), 満たさないときの理由 (英, 日))。
# 満たさない側の一覧を返すものは、理由の文の {side} にその名前が入る
def _sides_or_none(ok):
    return lambda s: _bad_sides(s, ok)


CONDITIONS = {
    "safetensors": (_sides_or_none(_st),
                    ("both sides have safetensors weights", "両側とも safetensors の重みがある"),
                    ("no safetensors weights in {side}", "{side}に safetensors の重みが無い")),
    "safetensors_top": (_sides_or_none(lambda x: x["loadable"]["safetensors_at_top"]),
                        ("both sides have safetensors files directly in the folder",
                         "両側とも、safetensors のファイルが直下にある"),
                        ("no safetensors file directly in the folder of {side}",
                         "{side}の直下に safetensors のファイルが無い")),
    "hf_folder": (_sides_or_none(_hf),
                  ("both sides have config.json and model.safetensors (or model.safetensors.index.json with its shards) "
                   "directly in the folder",
                   "両側とも、直下に config.json と model.safetensors (または model.safetensors.index.json とそのシャード) がある"),
                  ("not a folder with config.json and model.safetensors (or its index) directly in it: {side}",
                   "{side}が、直下に config.json と model.safetensors (か索引) を持つフォルダではない")),
    # lens が読み込むのは原盤だけ (派生は、先に作る shape のレポートの条件だけを満たせばよい)
    "hf_folder_base": (lambda s: [] if _hf(s["base"]) else ["base"],
                       ("the base has config.json and model.safetensors (or model.safetensors.index.json with its shards) "
                        "directly in the folder",
                        "原盤の直下に config.json と model.safetensors (または model.safetensors.index.json とそのシャード) がある"),
                       ("not a folder with config.json and model.safetensors (or its index) directly in it: {side}",
                        "{side}が、直下に config.json と model.safetensors (か索引) を持つフォルダではない")),
    "merged": (_sides_or_none(lambda x: not x["loadable"]["adapter_config"]),
               ("neither side is an adapter such as a LoRA (merge it into its base model first)",
                "どちらの側も LoRA などのアダプタではない (先に元のモデルへマージする)"),
               ("an adapter, not a whole model (merge it into its base model and pass the merged folder): {side}",
                "{side}がアダプタ。元のモデルにマージしたフォルダを渡す")),
    # shape と lens: 派生がアダプタだけのフォルダなら、shape はアダプタが足す差を調べ、lens はその差を使う (原盤の名前との対応は
    # shape が確かめる)
    "merged_or_lora": (lambda s: [k for k in ("base",) if s[k]["loadable"]["adapter_config"]],
                       ("the base is not an adapter such as a LoRA (the derivative can be a plain LoRA adapter)",
                        "原盤が LoRA などのアダプタではない (派生は素の LoRA アダプタでもよい)"),
                       ("an adapter, not a whole model (merge it into its base model and pass the merged folder): {side}",
                        "{side}がアダプタ。元のモデルにマージしたフォルダを渡す")),
    # 設定とテンソルの名前の判定は shape と同じ (``profile._plain_lora``)。種類を読み取れないアダプタも満たさない側にする
    "plain_lora": (lambda s: not s["deriv"]["loadable"]["adapter_config"] or bool(
        (s["deriv"].get("adapter") or {}).get("plain_lora")),
        ("if the derivative is an adapter, it is a plain LoRA in PEFT format (not DoRA, LoHa, LoKr, IA3, ...)",
         "派生がアダプタなら、PEFT 形式の素の LoRA である (DoRA・LoHa・LoKr・IA3 などではない)"),
        ("this kind of adapter is not supported, or its kind could not be read (only a plain LoRA is); the check can be run on "
         "the folder merged into the base model",
         "この種類のアダプタは未対応か、種類を読み取れない (対応するのは素の LoRA だけ)。元のモデルにマージしたフォルダなら実行できる")),
    "same_names_or_lora": (lambda s: s["n_common_weight_names"] != 0 or s["deriv"]["loadable"]["adapter_config"],
                           ("the two sides have tensor names in common (not needed for an adapter)",
                            "両側に共通の名前のテンソルがある (アダプタでは不要)"),
                           ("the two sides have no tensor name in common", "両側に共通の名前のテンソルが無い")),
    "full_precision": (_sides_or_none(lambda x: not _quantized(x)),
                       ("both sides are full precision (not stored quantized)", "両側ともフル精度 (量子化の格納でない)"),
                       ("stored quantized: {side}", "{side}が量子化の格納")),
    "same_storage": (lambda s: not _quantized(s["deriv"]) or _quantized(s["base"]),
                     ("the derivative is not a quantized version of the base", "派生が原盤の量子化版ではない"),
                     ("the derivative is stored quantized, and shape compares only tensors of the same dtype and shape",
                      "派生が量子化の格納。shape が比べるのは、dtype と形が同じテンソルどうしだけ")),
    "same_names": (lambda s: s["n_common_weight_names"] != 0,
                   ("the two sides have tensor names in common", "両側に共通の名前のテンソルがある"),
                   ("the two sides have no tensor name in common", "両側に共通の名前のテンソルが無い")),
    "readable_weights": (lambda s: bool({"safetensors", "gguf"} & set(s["deriv"]["formats"])),
                         ("the derivative has safetensors or GGUF weights", "派生に safetensors か GGUF の重みがある"),
                         ("no safetensors or GGUF weights in the derivative", "派生に safetensors の重みも GGUF も無い")),
    "quantized": (lambda s: s["deriv"]["quantized"] or _float16_only(s),
                  ("the derivative is a quantized version (or a conversion to F16)", "派生が量子化版 (または F16 への変換)"),
                  ("the config and the tensor types of the derivative do not show a quantized version",
                   "派生の設定とテンソルの型に、量子化版の印が無い")),
    "known_quantization": (lambda s: not s["deriv"]["quantized"] or bool(
        set(s["deriv"]["families"]) & set(QUANT_STATIC_FAMILIES)),
        ("its format is GGUF, FP8, NVFP4 or EXL3", "その形式が GGUF・FP8・NVFP4・EXL3 のどれか"),
        ("the quantization format of the derivative is not one that quant static compares",
         "派生の量子化の形式は、quant static が比べる形式ではない")),
    # アダプタの重みの型だけを見て「量子化版 (F16 への変換)」としないように、量子化の検査の最初に確かめる
    "whole_model": (lambda s: [k for k in ("base", "deriv") if not _whole_model(s, k)],
                    ("neither side is only an adapter such as a LoRA (merge it into its base model first, or pass a quantized "
                     "version; a quantized GGUF of the whole model next to the adapter can be passed)",
                     "どちらの側も LoRA などのアダプタだけではない (先に元のモデルへマージするか、量子化版を渡す。アダプタと同じフォルダに"
                     "あるモデル全体の量子化 GGUF は渡せる)"),
                    ("only an adapter, not a whole model (pass the folder merged into its base model, or a quantized version of "
                     "it): {side}",
                     "{side}がアダプタだけ。元のモデルにマージしたフォルダか、その量子化版が要る")),
    "full_base": (lambda s: _full_base(s["base"]),
                  ("the base is the version before quantization (full precision, or FP8)",
                   "原盤が、量子化する前の版 (フル精度か FP8)"),
                  ("the base itself is stored quantized", "原盤そのものが量子化の格納")),
    "same_runner": (lambda s: all(_as_gguf(s, k) for k in ("base", "deriv")) or not (
        _as_gguf(s, "base") or _as_gguf(s, "deriv")) and not _bad_sides(s, _hf),
        ("both sides are GGUF files, or both are safetensors folders that transformers can load",
         "両側とも GGUF のファイル、または両側とも transformers で読める safetensors のフォルダ"),
        ("the two sides are not both GGUF files or both safetensors folders that transformers can load (a full-precision "
         "GGUF made from the base can be compared with a GGUF)",
         "両側が、どちらも GGUF のファイルか、どちらも transformers で読める safetensors のフォルダ、になっていない "
         "(原盤から作ったフル精度の GGUF があれば、GGUF どうしで比べられる)")),
    "chat_template": (_sides_or_none(lambda x: x["loadable"]["chat_template"] or _only_gguf(x)),
                      ("a chat template in chat_template.jinja or tokenizer_config.json directly in the folder (a GGUF "
                       "carries its own)",
                       "チャットテンプレートが直下の chat_template.jinja か tokenizer_config.json にある (GGUF は中に持つ)"),
                      ("no chat template directly in the folder of {side}", "{side}の直下にチャットテンプレートが無い")),
    "chat_template_base": (lambda s: s["base"]["loadable"]["chat_template"],
                           ("the base has a chat template in chat_template.jinja or tokenizer_config.json directly in the "
                            "folder", "原盤の直下の chat_template.jinja か tokenizer_config.json にチャットテンプレートがある"),
                           ("no chat template directly in the folder of the base", "原盤の直下にチャットテンプレートが無い")),
    "lens_structure": (lambda s: _lens_structure(s["base"]),
                       ("the base has the Llama structure or the multimodal Gemma 4 structure",
                        "原盤が Llama の構造か、画像なども扱う Gemma 4 の構造"),
                       ("the structure of the base is not one lens knows (Llama, multimodal Gemma 4)",
                        "原盤が、lens の知る構造 (Llama、画像なども扱う Gemma 4) ではない")),
}

# 実行できる検査に添える注意: コード → (当てはまるか, 文 (英, 日))
NOTES = {
    "remote_code": (lambda s: any(s[k]["loadable"]["auto_map"] for k in ("base", "deriv")),
                    ("config.json has auto_map: the check stops if transformers cannot load the model without its bundled code",
                     "config.json に auto_map がある。同梱のコードなしで transformers が読めないモデルなら、検査は止まる")),
    "after_shape": (lambda s: True, ("run shape with --vectors-out first", "先に shape を --vectors-out つきで実行する")),
    "full_version": (lambda s: True,
                     ("FULL has to be the version this was quantized from; if the derivative was also modified, use its own "
                      "full-precision version", "FULL は量子化する前の版。派生が改変もしているなら、その派生のフル精度版を渡す")),
    "merged_only": (lambda s: True, ("applies only when the derivative is a merge; pass every source",
                                     "派生がマージしたモデルのときだけ。素材を全部渡す")),
}

_LOADS_MODEL = ("merged", "hf_folder", "full_precision")
# 検査 (まとめの単位の名前) → 条件・注意・コマンドの形。条件は、理由に出す順
CHECKS = {
    "shape": {"conditions": ("merged_or_lora", "plain_lora", "safetensors", "same_storage", "same_names_or_lora"), "notes": (),
              "command": "assay shape BASE DERIV --decl decl.json -o shape.json"},
    "quantstatic": {"conditions": ("readable_weights", "whole_model", "quantized", "known_quantization", "full_base"),
                    "notes": ("full_version",),
                    "command": "assay quant static FULL QUANT --decl decl.json -o qs.json"},
    "quantcross": {"conditions": ("readable_weights", "whole_model", "quantized", "full_base", "same_runner",
                                  "chat_template"),
                   "notes": ("full_version", "remote_code"),
                   "command": "assay quant cross FULL QUANT --decl decl.json -o qc.json"},
    "behavior": {"conditions": (*_LOADS_MODEL, "chat_template"), "notes": ("remote_code",),
                 "command": "assay behavior BASE DERIV --decl decl.json -o bh.json"},
    "lens": {"conditions": ("merged_or_lora", "plain_lora", "safetensors", "hf_folder_base", "full_precision",
                            "chat_template_base", "same_names_or_lora", "lens_structure"),
             "notes": ("after_shape", "remote_code"),
             "command": "assay lens BASE --shape-report shape.json --vectors V.npz --decl decl.json -o lens.json"},
    "trigger": {"conditions": (*_LOADS_MODEL, "chat_template"), "notes": ("remote_code",),
                "command": "assay trigger BASE DERIV --workdir W --decl decl.json -o tg.json"},
    "merge": {"conditions": ("merged", "safetensors_top", "full_precision", "same_names"), "notes": ("merged_only",),
              "command": "assay merge BASE DERIV --source S1 --source S2 --decl decl.json -o merge.json"},
}
NO_BASE = ("there is no base (--no-base); this check compares two sides",
           "原盤が無い (--no-base)。この検査は 2 つを比べる")


def _pick(pair, lang: str) -> str:
    return pair[0 if lang == "en" else 1]


def _reason(code: str, s: dict, lang: str) -> str | None:
    """条件を満たさない理由の文 (満たしていれば None)。"""
    test, _need, why = CONDITIONS[code]
    r = test(s)
    if isinstance(r, list):
        names = [_pick(SIDES[k], lang) for k in r]
        return _pick(why, lang).format(side=(" and " if lang == "en" else "と").join(names)) if names else None
    return None if r else _pick(why, lang)


def _command(name: str, s: dict) -> str:
    """コマンドの形。GGUF を渡す側は ``.gguf`` を付け、quant cross は入力に合う動かし方にする。"""
    cmd = CHECKS[name]["command"]
    if name in ("quantstatic", "quantcross"):
        for side, word in (("base", " FULL "), ("deriv", " QUANT ")):
            if _as_gguf(s, side):
                cmd = cmd.replace(word, word[:-1] + ".gguf ")
    if name == "quantcross" and not _as_gguf(s, "deriv"):
        cmd = cmd.replace(" cross ", " cross --backend hf ")
    return cmd


def evaluate(summary: dict, lang: str) -> dict:
    """素性 (``profile.summarize`` の戻り値) から、検査ごとに実行できる見込みかを決める。

    {検査: {"applicable": True, "command", "notes": [文]}} か {検査: {"applicable": False, "reason": 文}}。理由は、表の順で最初に
    満たさなかった条件のもの 1 つだけ (形式が違えば、残りの条件も続けて満たさないので)。"""
    out = {}
    for name, c in CHECKS.items():
        why = _pick(NO_BASE, lang) if summary["base"] is None else next(
            (t for t in (_reason(x, summary, lang) for x in c["conditions"]) if t), None)
        if why:
            out[name] = {"applicable": False, "reason": why}
        else:
            out[name] = {"applicable": True, "command": _command(name, summary),
                         "notes": [_pick(t, lang) for test, t in (NOTES[n] for n in c["notes"]) if test(summary)]}
    return out


def table_rows(lang: str) -> list:
    """README の表の行 (検査、条件)。"""
    names = {"quantstatic": "quant static", "quantcross": "quant cross"}
    sep = "; " if lang == "en" else "。"
    return [f"| `assay {names.get(k, k)}` | {sep.join(_pick(CONDITIONS[x][1], lang) for x in c['conditions'])} |"
            for k, c in CHECKS.items()]
