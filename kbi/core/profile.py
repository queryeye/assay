"""配布物の素性: 「これは何の配布物か」を、検査が既に読んだ値 (ファイルの一覧、safetensors と GGUF のヘッダ、設定ファイル) から
まとめる。重みの値は読まない。設定ファイルとヘッダの値は配布物の中身なので、型も大きさも信用しない (使えない値は無いものとする)。

- ``side``・``compare``・``build``: files のレポートの ``results.profile`` を作る。
- ``summarize``: レポートの ``results.profile`` を、まとめと画面に使う決まった形にする。レポートは外から渡されるので、型の
  違う欄は無いものとして扱う (例外を出さない)。
- ``lines``・``screen_lines``: 決まった形を人が読む行にする (日本語・英語)。

どれも観察で、所見の重さ・区分・終了コードには効かない。"""
from __future__ import annotations

import math
import os
import re

NOTE = ("what kind of distribution this is, put together from file names, safetensors / GGUF headers and config files; weight "
        "values are not read. These are observations: they change no level, count or result")

# general.file_type の値の名前 (llama.cpp の LlamaFileType)。表に無い値は番号だけを出す
GGUF_FILE_TYPES = {
    0: "ALL_F32", 1: "MOSTLY_F16", 2: "MOSTLY_Q4_0", 3: "MOSTLY_Q4_1", 7: "MOSTLY_Q8_0", 8: "MOSTLY_Q5_0",
    9: "MOSTLY_Q5_1", 10: "MOSTLY_Q2_K", 11: "MOSTLY_Q3_K_S", 12: "MOSTLY_Q3_K_M", 13: "MOSTLY_Q3_K_L",
    14: "MOSTLY_Q4_K_S", 15: "MOSTLY_Q4_K_M", 16: "MOSTLY_Q5_K_S", 17: "MOSTLY_Q5_K_M", 18: "MOSTLY_Q6_K",
    19: "MOSTLY_IQ2_XXS", 20: "MOSTLY_IQ2_XS", 21: "MOSTLY_Q2_K_S", 22: "MOSTLY_IQ3_XS", 23: "MOSTLY_IQ3_XXS",
    24: "MOSTLY_IQ1_S", 25: "MOSTLY_IQ4_NL", 26: "MOSTLY_IQ3_S", 27: "MOSTLY_IQ3_M", 28: "MOSTLY_IQ2_S",
    29: "MOSTLY_IQ2_M", 30: "MOSTLY_IQ4_XS", 31: "MOSTLY_IQ1_M", 32: "MOSTLY_BF16", 36: "MOSTLY_TQ1_0",
    37: "MOSTLY_TQ2_0", 38: "MOSTLY_MXFP4_MOE", 39: "MOSTLY_NVFP4", 40: "MOSTLY_Q1_0"}
GGUF_FLOAT_FILE_TYPES = (0, 1, 32)

FLOAT_TYPES = frozenset(("F64", "F32", "F16", "BF16"))
# 量子化の目印にしない型 (整数だけでは、量子化の符号か、表やマスクかを決められない)
OTHER_TYPES = frozenset(("I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL", "C64"))
PLAIN_TYPES = FLOAT_TYPES | OTHER_TYPES
FP8_DTYPES = ("F8_E4M3", "F8_E5M2")

SMALL_RATIO = 0.05                 # 派生の重みの大きさが原盤のこの割合に満たなければ「極端に小さい」と書く
OTHER_MIN_BYTES = 1 << 20          # 種類の分からないファイルを、重みかもしれないものとして数える大きさの下限
NOT_WEIGHT_EXT = frozenset((".json", ".jsonl", ".model"))      # 大きくても重みでないもの (索引・語彙・評価の記録など)
MAX_ITEMS = 20                     # レポートに並べる項目 (対象層・設定ファイル・拡張子など) の数
MAX_GGUF_FILES = 50
MAX_TYPES = 50                     # レポートに並べるテンソルの型の数
_STR_MAX = 200

# 観察のコード (results.profile.observations)
OBSERVATIONS = ("adapter", "deriv_has_no_weights", "deriv_much_smaller", "no_common_weight_names", "base_stored_quantized")

_CONTAINERS = {"weights": "safetensors", "gguf": "gguf", "pickle": "pickle"}


# --------------------------------------------------------------------------- レポートの欄を作る

def _val(v):
    """設定ファイルの値のうち、レポートに写すもの (数・真偽・短く切った文字列)。ほか (桁違いに大きい整数、NaN・無限大を含む) は
    None。文字列の、UTF-8 で書けない文字は ``\\udXXX`` の表記にする。"""
    if isinstance(v, str):
        v = (v if len(v) <= _STR_MAX else v[:_STR_MAX] + "...")
        return v.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(v, int):                      # 真偽を含む
        return v if abs(v) < 1 << 63 else None
    return v if isinstance(v, float) and math.isfinite(v) else None


def _file_type(v) -> int | None:
    """``general.file_type`` の値 (整数でなければ None)。"""
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _some(**kw) -> dict:
    return {k: v for k, v in kw.items() if v is not None and v != [] and v != {}}


def _strs(v) -> list:
    """文字列の並び (1 つの文字列も並びにする)。"""
    return [_val(x) for x in ([v] if isinstance(v, str) else v if isinstance(v, list) else []) if isinstance(x, str)]


def _formats(files: dict) -> dict:
    """重みの入れ物ごとのファイルの数と大きさ。``other`` は、種類の分からない ``OTHER_MIN_BYTES`` 以上のファイル。"""
    out: dict = {}
    ext: dict = {}
    for rel, v in files.items():
        k = _CONTAINERS.get(v["category"])
        if k is None:
            x = os.path.splitext(rel)[1].lower()
            if v["category"] != "other" or v["size"] < OTHER_MIN_BYTES or x in NOT_WEIGHT_EXT:
                continue
            k = "other"
            e = ext.setdefault(x or "(none)", [0, 0])
            e[0] += 1
            e[1] += v["size"]
        f = out.setdefault(k, {"n_files": 0, "bytes": 0})
        f["n_files"] += 1
        f["bytes"] += v["size"]
    if ext:
        top = sorted(ext.items(), key=lambda kv: (-kv[1][1], kv[0]))[:MAX_ITEMS]
        out["other"].update(n_extensions=len(ext), extensions={k: {"n": n, "bytes": b} for k, (n, b) in top})
    return out


_CARD_LINE = re.compile(r"^(pipeline_tag|library_name)\s*:\s*([^#\n]+)", re.M)


def card(path: str) -> dict:
    """モデルカード (README.md) の先頭の設定の欄 (``---`` で囲んだ部分) に書かれた、用途と道具の名前。先頭の 64KiB だけを読む。"""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            t = fh.read(1 << 16)
    except OSError:
        return {}
    if not t.startswith("---"):
        return {}
    head = t[3:].split("\n---", 1)[0]
    return {k: _val(v.strip().strip("'\"")) for k, v in _CARD_LINE.findall(head) if v.strip()}


def _models(files: dict, read_json) -> list:
    """モデルの種類を書いた設定ファイル (直下が先) の、モデルの種類とクラスの名前。"""
    out = []
    names = [k for k in files if k.rsplit("/", 1)[-1] in ("config.json", "model_index.json")]
    for k in sorted(names, key=lambda k: (k.count("/"), k))[:MAX_ITEMS]:
        j = read_json(k)
        if not isinstance(j, dict):
            continue
        e = _some(model_type=_val(j.get("model_type")) or None, architectures=_strs(j.get("architectures"))[:MAX_ITEMS],
                  class_name=_val(j.get("_class_name")))
        if e:
            out.append({"path": k, **e})
    return out


def _plain_lora(cfg: dict, names) -> bool:
    """``assay shape`` が差を計算できる素の LoRA か。設定は shape と同じ判定 (``shape_adapter.config_problem``) に掛け、テンソルの
    名前には、対応する部品 (lora_A と lora_B) だけの組が 1 つ以上あるかを見る。種類を読み取れなければ (判定が例外になる値を含む)
    False。"""
    from ..checks import shape_adapter as sad               # アダプタがあるときだけ読み込む
    mods: dict = {}
    try:
        if sad.config_problem(cfg):
            return False
        for n in names:
            module, part, _rest = sad._split(n)
            if module is not None:
                mods.setdefault(module, set()).add(part)
    except Exception:                                       # 設定の値は配布物の中身で、型も深さも決まっていない
        return False
    return any(parts == {"lora_A", "lora_B"} for parts in mods.values())


def _adapter(files: dict, read_json, names) -> dict | None:
    """アダプタ (adapter_config.json。直下が先) の種類・階数・対象層・元のモデルの名前。"""
    ks = sorted((k for k in files if k.rsplit("/", 1)[-1] == "adapter_config.json"), key=lambda k: (k.count("/"), k))
    if not ks:
        return None
    j = read_json(ks[0])
    j = j if isinstance(j, dict) else {}
    tm = j.get("target_modules")
    out = _some(peft_type=_val(j.get("peft_type")), r=_val(j.get("r")), lora_alpha=_val(j.get("lora_alpha")),
                target_modules=sorted(_strs(tm))[:MAX_ITEMS],
                n_target_modules=len(tm) if isinstance(tm, list) else None,
                base_model=_val(j.get("base_model_name_or_path")))
    return {"path": ks[0], "n_configs": len(ks), "plain_lora": _plain_lora(j, names), **out}


def _declared_quantization(files: dict, read_json) -> list:
    """設定ファイルが述べる量子化の形式 [{source, method, format, bits}]。"""
    out = []

    def add(source, q):
        if not isinstance(q, dict) or not q:
            return
        groups = q.get("config_groups")
        fmts = {g["format"] for g in (groups.values() if isinstance(groups, dict) else ())
                if isinstance(g, dict) and isinstance(g.get("format"), str)}
        fmt = q.get("format") if isinstance(q.get("format"), str) else None
        fmts.discard(fmt)
        out.append({"source": source, **_some(
            method=_val(q.get("quant_method")), algorithm=_val(q.get("quant_algo")), format=_val(fmt),
            group_formats=sorted(_val(f) for f in fmts)[:MAX_ITEMS], bits=_val(q.get("bits")))})

    c = read_json("config.json") if "config.json" in files else None
    if isinstance(c, dict):
        add("config.json:quantization_config", c.get("quantization_config"))
        tc = c.get("text_config")
        if isinstance(tc, dict):
            add("config.json:text_config.quantization_config", tc.get("quantization_config"))
        add("config.json:quantization", c.get("quantization"))
    for k in ("quantization_config.json", "quant_config.json", "hf_quant_config.json"):
        if k in files:
            j = read_json(k)
            j = j if isinstance(j, dict) else {}
            add(k, j.get("quantization") if isinstance(j.get("quantization"), dict) else j)
    return out


def _families(declared: list, tally: dict, gguf: list) -> list:
    """量子化の形式の系統。テンソルの名前と dtype で決まるもの (exl3・nvfp4・fp8・gguf) と、設定に書かれた名前。"""
    names, dtypes = tally.get("names") or set(), tally.get("dtypes") or {}
    out = set()
    if any(_gguf_quantized(e) for e in gguf):
        out.add("gguf")
    said = " ".join(str(d.get(k)) for d in declared for k in ("method", "algorithm", "format", "group_formats")).lower()
    if any(n.endswith(".trellis") for n in names):
        out.add("exl3")
    if any(n.endswith(".weight_scale_2") for n in names) or (
            any(n.endswith(".weight_packed") for n in names) and any(n.endswith(".weight_global_scale") for n in names)):
        out.add("nvfp4")
    elif any(d in dtypes for d in FP8_DTYPES) or (("U8" in dtypes or "I8" in dtypes)
                                                  and any(d.get("method") == "fp8" for d in declared)):
        out.add("fp8")
    if "mxfp4" in said:
        out.add("mxfp4")
    if any(d["source"] == "config.json:quantization" for d in declared) and not out:
        out.add("mlx")
    return sorted(out)


def _gguf_quantized(e: dict) -> bool | None:
    """GGUF 1 本が量子化の格納か。テンソルの型で決め、テンソルが無ければ ``general.file_type`` で決める (どちらも無ければ None)。"""
    if e["types"]:
        return any(t not in PLAIN_TYPES for t in e["types"])
    ft = _file_type(e.get("file_type"))
    return None if ft is None else ft not in GGUF_FLOAT_FILE_TYPES


def _gguf(gguf: list, n_files: int) -> dict:
    """GGUF のファイルごとの構造名・file_type・テンソルの型と、全部のファイルを足した型ごとの本数・大きさ。n_files: GGUF の
    ファイルの数 (ヘッダを読まなかったもの・読めなかったものを含む)。"""
    total: dict = {}
    ents = []
    for e in gguf:
        for t, (n, b) in e["types"].items():
            x = total.setdefault(t, [0, 0])
            x[0] += n
            x[1] = None if b is None or x[1] is None else x[1] + b
        ft = _file_type(e.get("file_type"))
        ents.append({"path": e["path"], "n_tensors": e["n_tensors"], **_some(
            architecture=_val(e.get("architecture")), general_type=_val(e.get("general_type")), role=e.get("role"),
            file_type=_val(ft), file_type_name=GGUF_FILE_TYPES.get(ft),
            split_count=_val((e.get("split") or {}).get("count")))})
    q = [_gguf_quantized(e) for e in gguf if e.get("role") == "model"]
    return {"n_read": len(ents), "n_not_read": max(0, n_files - len(ents)),
            "n_model_quantized": q.count(True), "n_model_full_precision": q.count(False),
            "n_tensors": sum(e["n_tensors"] for e in ents), **_types(total, "types"),
            "files": ents[:MAX_GGUF_FILES], "n_files_omitted": max(0, len(ents) - MAX_GGUF_FILES)}


def _types(d: dict, key: str) -> dict:
    """{key: {型: {n, bytes}}} (大きさの分からない型と、桁違いに大きいものは bytes を null にする)。型が ``MAX_TYPES`` より多ければ
    本数の多い順に載せ、残りの種類の数を ``n_<key>_omitted`` に書く。"""
    top = sorted(d.items(), key=lambda kv: (-kv[1][0], kv[0]))[:MAX_TYPES]
    return {key: {_val(t): {"n": n, "bytes": b if b is None else _val(b)} for t, (n, b) in sorted(top)},
            **({f"n_{key}_omitted": len(d) - MAX_TYPES} if len(d) > MAX_TYPES else {})}


def gguf_entry(path: str, lay: dict, role: str) -> dict:
    """``gguf_layout.read_layout`` の結果から、素性に使う値だけを取る。role: ``files.gguf_role`` の役割 (model・adapter・mmproj など)。"""
    types: dict = {}
    for _name, t, _off, nb in lay["tensors"]:
        x = types.setdefault(t, [0, 0])
        x[0] += 1
        x[1] = None if nb is None or x[1] is None else x[1] + nb
    return {"path": path, "architecture": lay.get("architecture"), "file_type": lay.get("file_type"),
            "general_type": (lay.get("role_kv") or {}).get("general.type"), "n_tensors": lay["n_tensors"],
            "types": types, "split": lay.get("split"), "role": role}


def side(files: dict, tally: dict, gguf: list, read_json, has_template: bool, card_: dict | None = None) -> dict:
    """片側の素性。files: {相対パス: {size, category}}、tally: safetensors のヘッダの集計 (``safetensors_layout.inspect``)、
    gguf: ``gguf_entry`` の並び、read_json: 相対パスから設定ファイルを読む関数 (読めなければ None)、has_template:
    直下にチャットテンプレートがあるか、card_: ``card`` の戻り値。"""
    fm = _formats(files)
    dt = tally.get("dtypes") or {}
    declared = _declared_quantization(files, read_json)
    fam = _families(declared, tally, gguf)
    low = [d for d in dt if d not in PLAIN_TYPES]
    by = (["config"] if declared else []) + (["tensor_types"] if low or fam else [])
    cfg = read_json("config.json") if "config.json" in files else None
    st_quantized = bool(dt) and bool(declared or low or set(fam) - {"gguf"})
    gg = _gguf(gguf, fm.get("gguf", {}).get("n_files", 0)) if gguf else None
    out = {"formats": fm, "weight_bytes": sum(v["bytes"] for v in fm.values()),
           "categories": {c: sum(1 for v in files.values() if v["category"] == c)
                          for c in sorted({v["category"] for v in files.values()})},
           "quantization": {"stored_quantized": bool(by), "by": by, "families": fam, "declared": declared,
                            # 同じフォルダに量子化の GGUF があっても、safetensors がフル精度なら false
                            "safetensors_quantized": st_quantized,
                            # フル精度の重みもあるか (量子化版とフル精度版の GGUF が並ぶフォルダなど)
                            "has_full_precision": bool(dt) and not st_quantized or bool(
                                gg and gg["n_model_full_precision"])},
           # ほかの検査に渡せる形か (フォルダの直下にあるもの)
           "loadable": {"config": "config.json" in files,
                        "safetensors_entry": any(k in files for k in ("model.safetensors",
                                                                      "model.safetensors.index.json")),
                        "safetensors_at_top": any("/" not in k and v["category"] == "weights" for k, v in files.items()),
                        "adapter_config": "adapter_config.json" in files, "chat_template": bool(has_template),
                        "auto_map": isinstance(cfg, dict) and bool(cfg.get("auto_map"))}}
    if dt:
        out["safetensors"] = {"n_tensors": sum(n for n, _ in dt.values()), **_types(dt, "dtypes")}
    if gg:
        out["gguf"] = gg
    out.update(_some(model=_models(files, read_json), adapter=_adapter(files, read_json, tally.get("names") or ()), card=card_))
    return out


def build(deriv: dict, base: dict | None, deriv_names: set, base_names: set) -> dict:
    """``results.profile``: 両側の素性と、見比べて分かる観察 (``OBSERVATIONS``)。"""
    obs = []
    out = {"note": NOTE, "deriv": deriv, "base": base}
    adapter = deriv["loadable"]["adapter_config"]
    if adapter and not (deriv.get("gguf") or {}).get("n_model_quantized"):      # モデル全体の GGUF が同じフォルダにあれば言わない
        obs.append("adapter")
    if not deriv["weight_bytes"]:
        obs.append("deriv_has_no_weights")
    if base is not None:
        cmp_ = {}
        if base["weight_bytes"]:
            cmp_["weight_bytes_ratio"] = deriv["weight_bytes"] / base["weight_bytes"]
            if deriv["weight_bytes"] and not adapter and cmp_["weight_bytes_ratio"] < SMALL_RATIO:
                obs.append("deriv_much_smaller")
        if deriv_names and base_names:
            cmp_["n_common_weight_names"] = len(deriv_names & base_names)
            if not adapter and not cmp_["n_common_weight_names"]:
                obs.append("no_common_weight_names")
        if base["quantization"]["stored_quantized"] and not base["quantization"]["has_full_precision"]:
            obs.append("base_stored_quantized")
        out["comparison"] = cmp_
    out["observations"] = obs
    return out


# --------------------------------------------------------------------------- レポートを読む (外から渡されたレポート)

def _d(v) -> dict:
    return v if isinstance(v, dict) else {}


def _l(v) -> list:
    return v if isinstance(v, list) else []


def _n(v) -> int:
    """0 以上の整数 (型が違う・負・桁違いに大きいものは 0)。"""
    return v if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 1 << 63 else 0


def _s(v) -> str | None:
    """短い文字列か数 (文字列にする)。ほかは None。"""
    if isinstance(v, bool) or not isinstance(v, (str, int, float)):
        return None
    try:
        v = str(v)
    except ValueError:                      # 桁数の上限を超える整数
        return None
    return (v if len(v) <= 80 else v[:77] + "...") or None


def _ss(v, n: int = 5) -> list:
    return [x for x in map(_s, _l(v)[:n]) if x]


def _count_rows(d, omitted=0, n: int = 5) -> dict:
    """{名前: {n, bytes}} を、大きい順の [[名前, 本数, バイト数 (分からなければ None)]] と残りの数にする。omitted: レポートに載って
    いない種類の数。"""
    rows = [[_s(k), _n(v.get("n")), _n(v.get("bytes")) if v.get("bytes") is not None else None]
            for k, v in _d(d).items() if isinstance(v, dict) and _s(k)]
    rows.sort(key=lambda r: (-(r[2] or 0), -r[1], r[0]))
    return {"rows": rows[:n], "n_more": max(0, len(rows) - n) + _n(omitted)}


def _side(p) -> dict | None:
    if not isinstance(p, dict):
        return None
    fm, q, ld, gg = _d(p.get("formats")), _d(p.get("quantization")), _d(p.get("loadable")), _d(p.get("gguf"))
    ad, cd = p.get("adapter"), _d(p.get("card"))
    files = [_d(e) for e in _l(gg.get("files"))]
    fs, st = _d(fm.get("other")), _d(p.get("safetensors"))
    n_ext, decl, models = len(_d(fs.get("extensions"))), _l(q.get("declared")), _l(p.get("model"))
    out = {
        "formats": {k: [_n(_d(fm[k]).get("n_files")), _n(_d(fm[k]).get("bytes"))]
                    for k in ("safetensors", "gguf", "pickle", "other") if isinstance(fm.get(k), dict)},
        "extensions": _count_rows(fs.get("extensions"), max(0, _n(fs.get("n_extensions")) - n_ext), n=3),
        "dtypes": _count_rows(st.get("dtypes"), st.get("n_dtypes_omitted")),
        "n_tensors": _n(st.get("n_tensors")),
        "quantized": q.get("stored_quantized") is True,
        "safetensors_quantized": q.get("safetensors_quantized") is True, "families": _ss(q.get("families")),
        "full_precision": q.get("has_full_precision") is True,
        "declared": [{k: v for k, v in (("source", _s(x.get("source"))), ("method", _s(x.get("method"))),
                                        ("algorithm", _s(x.get("algorithm"))), ("bits", _s(x.get("bits"))),
                                        ("format", ", ".join([y for y in [_s(x.get("format"))] if y]
                                                             + _ss(x.get("group_formats"))
                                                             + ["..."] * (len(_l(x.get("group_formats"))) > 5))))
                      if v} for x in map(_d, decl[:3])],
        "n_declared_more": max(0, len(decl) - 3),
        "model": [{"path": _s(x.get("path")), "model_type": _s(x.get("model_type")),
                   "classes": _ss(x.get("architectures"), 3) or _ss([x.get("class_name")]),
                   "n_classes_more": max(0, len(_l(x.get("architectures"))) - 3)}
                  for x in map(_d, models[:3])],
        "n_model_more": max(0, len(models) - 3),
        "card": {k: _s(cd.get(k)) for k in ("pipeline_tag", "library_name") if _s(cd.get(k))},
        "loadable": {k: ld.get(k) is True for k in ("config", "safetensors_entry", "safetensors_at_top",
                                                    "adapter_config", "chat_template", "auto_map")}}
    if gg:
        def distinct(f):
            vs = sorted({v for v in map(f, files) if v})
            return {"values": vs[:5], "n_more": max(0, len(vs) - 5)}
        out["gguf"] = {"n_tensors": _n(gg.get("n_tensors")),
                       "types": _count_rows(gg.get("types"), gg.get("n_types_omitted")),
                       "n_read": _n(gg.get("n_read")), "n_not_read": _n(gg.get("n_not_read")),
                       "n_files_omitted": _n(gg.get("n_files_omitted")),
                       "n_model_quantized": _n(gg.get("n_model_quantized")),
                       "architectures": distinct(lambda e: _s(e.get("architecture"))),
                       "general_types": distinct(lambda e: _s(e.get("general_type"))),
                       "file_types": distinct(lambda e: _s(e.get("file_type_name")) or _s(e.get("file_type"))),
                       "n_split": sum(1 for e in files if _n(e.get("split_count")))}
    if isinstance(ad, dict):
        out["adapter"] = {"peft_type": _s(ad.get("peft_type")), "r": _s(ad.get("r")), "lora_alpha": _s(ad.get("lora_alpha")),
                          "target_modules": _ss(ad.get("target_modules"), 8),
                          "n_target_modules": _n(ad.get("n_target_modules")), "base_model": _s(ad.get("base_model")),
                          "path": _s(ad.get("path")), "plain_lora": ad.get("plain_lora") is True}
    return out


def summarize(p) -> dict | None:
    """レポートの ``results.profile`` を、まとめと画面に使う決まった形にする。素性が無ければ None。"""
    if not isinstance(p, dict):
        return None
    dv = _side(p.get("deriv"))
    if dv is None:
        return None
    c = _d(p.get("comparison"))
    r = c.get("weight_bytes_ratio")
    nc = c.get("n_common_weight_names")
    obs = [x for x in _l(p.get("observations")) if isinstance(x, str)]
    return {"deriv": dv, "base": _side(p.get("base")), "observations": [o for o in OBSERVATIONS if o in obs],
            "weight_bytes_ratio": float(r) if isinstance(r, (int, float)) and not isinstance(r, bool)
            and 0 <= r < 1e18 else None,
            "n_common_weight_names": _n(nc) if isinstance(nc, int) and not isinstance(nc, bool) else None}


def map_strings(x, f):
    """``summarize`` の戻り値の文字列の値を f に通した写し (Markdown に入れる前に記法を無効にするため)。"""
    if isinstance(x, dict):
        return {k: map_strings(v, f) for k, v in x.items()}
    if isinstance(x, list):
        return [map_strings(v, f) for v in x]
    return f(x) if isinstance(x, str) else x


# --------------------------------------------------------------------------- 人が読む行

def size_text(n) -> str:
    """バイト数の短い表記 (1000 ごと。4.2 MB など)。"""
    x = float(n)
    for u in ("B", "kB", "MB", "GB"):
        if x < 1000:
            break
        x /= 1000
    else:
        u = "TB"
    return f"{x:.0f} {u}" if u == "B" else f"{x:.1f} {u}"


def _rows_text(c: dict, en: bool) -> str:
    out = []
    for name, n, b in c["rows"]:
        size = f", {size_text(b)}" if en and b is not None else f"、{size_text(b)}" if b is not None else ""
        out.append(f"{name} ({n:,}{'' if en else ' 本'}{size})")
    if c["n_more"]:
        out.append(_more_kinds(c["n_more"], en))
    return (", " if en else "、").join(out)


def _more_kinds(n: int, en: bool) -> str:
    return (f"{n:,} more kind" + ("" if n == 1 else "s")) if en else f"ほか {n:,} 種"


def _and_more(n: int, en: bool) -> str:
    return "" if not n else f" and {n:,} more" if en else f" ほか {n:,}"


def _tensors_text(n: int, en: bool) -> str:
    return (f": {n:,} tensor" + ("" if n == 1 else "s") + ", ") if en else f": テンソル {n:,} 本、"


def _files_text(n: int, en: bool) -> str:
    return (f"{n:,} file" + ("" if n == 1 else "s")) if en else f"{n:,} ファイル"


def _contents(s: dict, en: bool) -> str:
    """重みの入れ物と、その中の型。"""
    sep, out = "; " if en else "。", []
    names = {"safetensors": "safetensors", "gguf": "GGUF", "pickle": "pickle", "other": "other formats" if en else "ほかの形式"}
    for k, (n, b) in s["formats"].items():
        t = f"{names[k]} {_files_text(n, en)} ({size_text(b)})"
        if k == "safetensors" and s["dtypes"]["rows"]:
            t += _tensors_text(s["n_tensors"], en)
            t += _rows_text(s["dtypes"], en)
        elif k == "gguf" and s.get("gguf"):
            g = s["gguf"]
            t += (", split" if en else "、分割") if g["n_split"] else ""
            if g["n_not_read"]:
                t += (f" (headers read: {g['n_read']:,} of {g['n_read'] + g['n_not_read']:,})" if en else
                      f" (ヘッダを読んだのは {g['n_read'] + g['n_not_read']:,} ファイルのうち {g['n_read']:,})")
            if g["types"]["rows"]:
                t += _tensors_text(g["n_tensors"], en)
                t += _rows_text(g["types"], en)
        elif k == "other" and s["extensions"]["rows"]:
            t += ": " + _rows_text(s["extensions"], en).replace(" 本", " 個")
        out.append(t)
    return sep.join(out) or ("no weight files" if en else "重みのファイルなし")


def _kind(s: dict, en: bool, card_: bool = True) -> str:
    """モデルの種類・アダプタの設定・量子化の設定 (設定ファイルに書かれた値)。card_: モデルカードの値も出すか。"""
    sep, comma, out = ("; ", ", ", []) if en else ("。", "、", [])
    for m in s["model"]:
        vs = [x for x in [m["model_type"]] if x] + m["classes"]
        if vs:
            out.append(f"{m['path']}: {comma.join(vs)}{_and_more(m['n_classes_more'], en)}")
    if s["n_model_more"]:
        out.append(f"{s['n_model_more']:,} more config file" + ("" if s["n_model_more"] == 1 else "s") if en else
                   f"ほか設定ファイル {s['n_model_more']:,} 個")
    if card_ and s["card"]:
        out.append(("model card: " if en else "モデルカード: ") + comma.join(f"{k} {v}" for k, v in s["card"].items()))
    g = s.get("gguf")
    if g and (g["architectures"]["values"] or g["file_types"]["values"]):
        vs = [f"{lab} {' / '.join(v['values'] + ([_more_kinds(v['n_more'], en)] if v['n_more'] else []))}" for lab, v in (
            ("architecture" if en else "構造名", g["architectures"]), ("general.type", g["general_types"]),
            ("general.file_type", g["file_types"])) if v["values"]]
        if g["n_files_omitted"]:
            vs.append(f"{g['n_files_omitted']:,} more files not listed" if en else
                      f"ほか {g['n_files_omitted']:,} ファイルは一覧に載せていない")
        out.append("GGUF: " + comma.join(vs))
    a = s.get("adapter")
    if a:
        vs = [f"{k} {v}" for k, v in (("r", a["r"]), ("alpha", a["lora_alpha"])) if v]
        if a["target_modules"]:
            vs.append(("target layers " if en else "対象の層 ") + " / ".join(a["target_modules"])
                      + _and_more(max(a["n_target_modules"] - len(a["target_modules"]), 0), en))
        if a["base_model"]:
            vs.append(("made for " if en else "元のモデル ") + a["base_model"])
        out.append((f"adapter ({a['peft_type'] or 'type not stated'})" if en else
                    f"アダプタ ({a['peft_type'] or '種類の記載なし'})") + (": " + comma.join(vs) if vs else ""))
    if s["quantized"]:
        vs = []
        for q in s["declared"]:
            v = [f"{k} {q[k]}" for k in ("method", "algorithm", "format", "bits") if q.get(k)]
            if v:
                vs.append(comma.join(v))
        fam = " / ".join(s["families"])
        t = ("stored quantized" if en else "量子化の格納") + (f" ({fam})" if fam else "")
        out.append(t + (": " + " / ".join(dict.fromkeys(vs)) if vs else "") + _and_more(s["n_declared_more"], en))
    return sep.join(out)


def _observation(o: str, s: dict, en: bool) -> str:
    r = s["weight_bytes_ratio"]
    pct = f"{100 * r:.2g}%" if r is not None else "?"
    return {
        "adapter": ("the derivative is an adapter (adapter_config.json), not a whole model",
                    "派生はアダプタ (adapter_config.json がある) で、モデル全体ではない"),
        "deriv_has_no_weights": ("the derivative has no weight files that Assay recognises",
                                 "派生に、Assay が重みと分かるファイルが無い"),
        "deriv_much_smaller": (f"the derivative's weight files are only {pct} of the size of the base's: it may be a companion "
                               "part (a draft model, a projector, ...) or a different model",
                               f"派生の重みの大きさは原盤の {pct} しかない。付属の部品 (下書き用のモデル、投影器など) か、別のモデルかもしれない"),
        "no_common_weight_names": ("the base and the derivative have no weight name in common: it may be a different kind of "
                                   "model, a companion part, or a conversion that renames the tensors",
                                   "原盤と派生に共通の名前の重みが無い。別の種類のモデル、付属の部品、名前を付け替える変換かもしれない"),
        "base_stored_quantized": ("the base itself is stored quantized, so it is not a full-precision version",
                                  "原盤そのものが量子化の格納で、フル精度版ではない"),
    }[o][0 if en else 1]


def lines(s: dict, lang: str) -> list:
    """素性の行 (派生の中身・派生の種類・原盤・観察。3〜5 行)。s は ``summarize`` の戻り値。"""
    en = lang == "en"
    out = []
    for key, lab in (("deriv", "Derivative" if en else "派生"), ("base", "Base" if en else "原盤")):
        x = s[key]
        if x is None:
            continue
        kind = _kind(x, en, key == "deriv")
        if key == "deriv":
            out.append(f"{lab}: {_contents(x, en)}")
            out += [f"{lab}{' type' if en else 'の種類'}: {kind}"] if kind else []
        else:
            out.append(f"{lab}: {_contents(x, en)}" + (("; " if en else "。") + kind if kind else ""))
    if s["observations"]:
        out.append(("Observations (not a judgement): " if en else "観察 (判定ではない): ")
                   + ("; " if en else "。").join(_observation(o, s, en) for o in s["observations"]))
    return out


def error_line(p, lang: str) -> str | None:
    """素性を作れなかったレポート (``results.profile`` に ``error`` がある) の 1 行。ほかは None。"""
    e = _s(_d(p).get("error"))
    if not e:
        return None
    return (f"What is being inspected: could not be determined ({e}); the findings are not affected" if lang == "en" else
            f"配布物の素性: 作れなかった ({e})。所見には影響しない")


def screen_lines(s: dict, lang: str) -> list:
    """files の画面に出す行 (派生の中身と種類、観察だけ)。"""
    base = "Base: " if lang == "en" else "原盤: "
    return [x for x in lines(s, lang) if not x.startswith(base)]
