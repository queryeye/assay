"""共通出力スキーマ。

すべての検査レポートは次の最上位キーを持つ:

```
{
  "schema": "kbi.report/0.3",
  "kbi_version": "0.1.0.dev0",
  "check": "shape.diff" | "shape.spectral" | "shape" | "files" | "files.gguf" | ...,   # KNOWN_CHECKS (register_check で増える)
  "inputs": {"base": {...ShardIndex.describe()}, "deriv": {...}},
  "params": {...},           # 検査の設定 (topk、method、対象テンソルなど)
  "results": {...},          # 検査ごとの本体
  "determinism": {"float_sig_digits": 10, "excluded": [...]},
  "notes": [str, ...]        # 判定ではなく、読み手への注記 (定義の違い、未実施項目など)
}
```

時刻・ホスト・所要時間・絶対パス・デバイス名は本体に入れない (determinism.write_report の runinfo へ)。
``make_report`` は本体の絶対パス (キー path / root / declaration_path など) を基底名に、デバイス名
(device / device_map) を ``device_class`` (cpu / cuda) に置き換え、元の値を ``rep["_runinfo"]`` に移す
(``determinism.dumps`` は ``_runinfo`` を書かず、``write_report`` が ``<name>.runinfo.json`` に書く)。
判定 (合否) は ``results.verdict`` ("pass" / "fail" / "not_judged" / "consistent_with_self_measurement" /
"partial")。宣言照合 (declare.py) の結果で、宣言が無ければ "not_judged"。

版の変更点は README の「レポートの版」を参照 (0.2 → 0.3: 中身の規則と構造の規則の区別、被覆、
partial、宣言の型検証、本体からパスとデバイス名を除去ほか。0.1 → 0.2: verdict に consistent_with_self_measurement を追加、
declaration_check に provenance_class / undeclared / defaults_applied / not_judged_reason ほか)。0.3 追補で検査の種類を
足した (既存の検査のレポートは変わらないので版は 0.3 のまま)。
0.3 追補 (2026-11-28): files / files.gguf に原盤なしの点検 (``results.mode = "deriv_only"``、``status =
"not_compared"``)、GGUF の構造の検査 (``structure``)、chat template の目印 (``markers``) を追加した (キーを足しただけ)。
0.3 追補 (2026-11-29): files に safetensors の構造の検査 (``results.safetensors_structure``。safetensors を含む
フォルダだけ) と所見 ``safetensors_*`` を追加した (キーを足しただけ。safetensors の無いフォルダのレポートは変わらない)。
0.3 追補 (2026-11-29 後半): files / files.gguf に ``results.coverage_gaps`` (読まなかった・読み切れなかったものの理由ごとの
一覧。すべての files のレポートに出る)、files に ``results.code[].static`` (同梱の Python の静的な点検) と、GGUF の配布の
記録 ``results.gguf_distribution`` (当てはまるときだけ) を追加した (キーを足しただけ。既存の欄の意味は変えない)。
0.3 追補 (2026-11-29 夜): ``results.coverage_gaps.reasons[理由]`` に任意の欄 ``guide`` ({meaning, impact, action} の文と、
出どころごとの対処 ``by_source``。``coverage_guide``) を、外部スキャナの未導入・``--no-external`` の項目に、対象の
ファイルが無いときだけ ``applies: false`` を足した (キーを足しただけ。版は 0.3 のまま。すべての files のレポートの
バイトが変わる)。
0.3 追補 (2026-11-29 夜、所見の解説): files / files.gguf / shape の ``results`` に任意の欄 ``finding_guide``
({理由コード: {label, meaning, benign, impact, action[, by_case]}}。``finding_guide``。英語。そのレポートに実際に出た
理由コードだけ。files は所見の kind、shape は宣言照合で満たさなかった規則の名前。by_case は場合 (files は重さ、shape は
not_evaluable / default) ごとの文で、出た場合だけ) を足した (キーを足しただけ。版は 0.3 のまま。所見・区分・終了コードは
変えない。すべての files と shape のレポートのバイトが変わる)。
0.3 追補 (2026-12-03): files の所見 ``chat_template_changed`` / ``file_only_in_base`` の detail に任意の reason
(``effective_template_unchanged`` / ``redundant_with_tokenizer_json``) と ``original_level`` ほか、``finding_guide`` の
``by_case`` に「重さ:reason」の場合を足した (当てはまる入力だけ。ほかのレポートのバイトは変わらない)。

依存を増やさないため jsonschema パッケージは使わず、``validate_report`` で最小限の形を確かめる。
``REPORT_JSON_SCHEMA`` は文書と外部ツール用の JSON Schema (draft 2020-12)。

検査の種類 (``KNOWN_CHECKS``) と、その results の必須キー (``REPORT_JSON_SCHEMA["$defs"]["<check>.results"]``) は
``register_check`` で登録する。このモジュールが登録するのは shape 系と files 系だけで、ほかの検査は拡張モジュール
(``kbi.extend``) が登録する。
"""
from __future__ import annotations

import os
import sys

from . import determinism
from .. import __version__, extend as _extend

SCHEMA_ID = "kbi.report/0.3"
PREVIOUS_SCHEMA_IDS = ("kbi.report/0.1", "kbi.report/0.2")
RUNINFO_KEY = "_runinfo"

KNOWN_CHECKS = ("shape.diff", "shape.spectral", "shape", "files", "files.gguf")      # register_check で増える
VERDICT_ENUM = ["pass", "fail", "not_judged", "consistent_with_self_measurement", "partial"]

EXCLUDED_FROM_BODY = ["timestamps", "hostname", "elapsed_time", "pid"]

# results.coverage_gaps の形 (guide は任意の欄。2026-11-29 夜)
_COVERAGE_GAPS_SCHEMA = {
    "type": "object", "required": ["note", "reasons"],
    "properties": {"reasons": {"type": "object", "additionalProperties": {
        "type": "object", "required": ["n", "items", "n_omitted"],
        "properties": {"guide": {"type": "object", "required": ["meaning", "impact", "action"],
                                 "properties": {"by_source": {"type": "object",
                                                              "additionalProperties": {"type": "string"}}}}}}}},
}

# results.finding_guide の形 (任意の欄。2026-11-29 夜)
FINDING_GUIDE_FIELDS = ("label", "meaning", "benign", "impact", "action")
_FINDING_GUIDE_SCHEMA = {
    "type": "object", "additionalProperties": {
        "type": "object", "required": list(FINDING_GUIDE_FIELDS),
        "properties": {"by_case": {"type": "object", "additionalProperties": {"type": "string"}}}},
}

REPORT_JSON_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://kbi.invalid/schema/report-0.3.json",
    "type": "object",
    "required": ["schema", "kbi_version", "check", "inputs", "params", "results",
                 "determinism", "notes"],
    "properties": {
        "schema": {"const": SCHEMA_ID},
        "kbi_version": {"type": "string"},
        "check": {"type": "string"},
        "inputs": {"type": "object"},
        "params": {"type": "object"},
        "results": {"type": "object"},
        "determinism": {
            "type": "object",
            "required": ["float_sig_digits", "excluded"],
            "properties": {"float_sig_digits": {"type": "integer"},
                           "excluded": {"type": "array", "items": {"type": "string"}}},
        },
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "additionalProperties": False,
    "$defs": {
        "shape.diff.results": {
            "type": "object",
            "required": ["counts", "keyset", "dtype_diff", "shape_diff",
                         "changed_by_class", "changed_tensors"],
        },
        "shape.results": {
            "type": "object",
            "required": ["diff", "adapter", "changed", "rows", "cross_layer",
                         "summary_by_module", "flags", "declaration_check", "verdict"],
            "properties": {"verdict": {"enum": VERDICT_ENUM}, "finding_guide": _FINDING_GUIDE_SCHEMA},
        },
        "files.results": {
            "type": "object",
            "required": ["status", "verdict", "counts", "findings", "presence", "tokenizer",
                         "chat_template", "config", "code", "pickle", "external_scanners",
                         "safetensors_meta", "info_files", "manifest"],
            "properties": {"verdict": {"enum": ["not_judged"]},
                           "status": {"enum": ["identical", "differs", "not_compared"]},
                           "coverage_gaps": _COVERAGE_GAPS_SCHEMA,
                           "finding_guide": _FINDING_GUIDE_SCHEMA},
        },
        "files.gguf.results": {
            "type": "object",
            "required": ["status", "verdict", "counts", "findings", "base", "deriv",
                         "comparison"],
            "properties": {"verdict": {"enum": ["not_judged"]},
                           "status": {"enum": ["identical", "differs", "not_compared"]},
                           "coverage_gaps": _COVERAGE_GAPS_SCHEMA,
                           "finding_guide": _FINDING_GUIDE_SCHEMA},
        },
        "shape.spectral.results": {
            "type": "object",
            "required": ["definitions", "rows"],
            "properties": {"rows": {"type": "array", "items": {
                "type": "object",
                "required": ["tensor", "shape", "method", "rel_norm", "sigma_topk",
                             "sigma2_over_sigma1", "top1_energy", "rank99"]}}},
        },
    },
}

# spectral レポートに必ず載せる定義文 (svd.py の定義と同じ)
SPECTRAL_DEFINITIONS = {
    "rel_norm": "||dW||_F / ||W_base||_F",
    "top1_energy": "sigma1^2 / ||dW||_F^2 (full-spectrum denominator; same as GPU_RANK.json top1_energy_frac)",
    "top1_over_topk": "sigma1^2 / sum_{i<=k} sigma_i^2 (top-k denominator; NOT the same as top1_energy)",
    "rank99": "smallest r with sum_{i<=r} sigma_i^2 >= 0.99 ||dW||_F^2",
    "dW": "W_deriv(float32) - W_base(float32)",
    "u1_sign": "u1/v1 flipped together so that the largest-|.| component of u1 is positive; record only, not used for judgement",
}


class ReportSchemaError(ValueError):
    pass


def register_check(check: str, results_schema: dict | None = None) -> None:
    """検査の種類 ``check`` を ``KNOWN_CHECKS`` の末尾に足す。``results_schema`` ({"type": "object", "required": [...],
    "properties": {...}}) があれば ``validate_report`` が results の必須キーと verdict / status の値を確かめる。"""
    global KNOWN_CHECKS
    if check in KNOWN_CHECKS:
        raise ValueError(f"check {check!r} is already registered")
    KNOWN_CHECKS = KNOWN_CHECKS + (check,)
    if results_schema is not None:
        REPORT_JSON_SCHEMA["$defs"][f"{check}.results"] = results_schema


def make_report(check: str, inputs: dict, params: dict, results: dict,
                notes: list | None = None, runinfo: dict | None = None) -> dict:
    """レポートを組み立てる。本体の絶対パスとデバイス名は runinfo 側へ移す (move_host_dependent)。"""
    rep = {
        "schema": SCHEMA_ID,
        "kbi_version": __version__,
        "check": check,
        "inputs": inputs,
        "params": params,
        "results": results,
        "determinism": {"float_sig_digits": determinism.FLOAT_SIG_DIGITS,
                        "excluded": list(EXCLUDED_FROM_BODY)},
        "notes": list(notes or []),
    }
    move_host_dependent(rep, runinfo)
    validate_report(rep)
    return rep


# 本体から外して runinfo に移すもの
PATH_KEYS = {"path", "root", "model_path", "declaration_path", "baseline_path"}
DROP_KEYS = {"declaration_path", "baseline_path"}       # 本体には基底名も残さない (同一性は sha256 で持つ)
DEVICE_KEYS = {"device", "device_map"}
_SKIP_SUBTREES = {"safetensors_metadata", "metadata", RUNINFO_KEY}   # ファイル由来の値はそのまま


def _device_class(v: str) -> str:
    """"cuda:0" → "cuda"、"cpu (numpy)" → "cpu" (デバイスの番号・名前は runinfo へ)。"""
    s = str(v).strip().lower()
    for c in ("cuda", "cpu", "mps", "xpu", "hip"):
        if s.startswith(c):
            return c
    return "other"


def move_host_dependent(rep: dict, extra: dict | None = None) -> dict:
    """本体の絶対パス・デバイス名を基底名 / device_class に置き換え、元の値を rep["_runinfo"] に記録する。

    旧版のレポート (rejudge / apply_declaration で読み直したもの) にも使える。返り値は _runinfo。"""
    ri = rep.setdefault(RUNINFO_KEY, {})
    if extra:
        ri.update(extra)
    paths = ri.setdefault("paths", {})
    devices = ri.setdefault("devices", {})

    def walk(obj, ptr):
        if isinstance(obj, dict):
            for k in list(obj.keys()):
                v = obj[k]
                p = f"{ptr}/{k}"
                if k in _SKIP_SUBTREES:
                    continue
                if k in PATH_KEYS and isinstance(v, str) and (os.path.isabs(v) or k in DROP_KEYS):
                    paths[p] = v
                    if k in DROP_KEYS:
                        del obj[k]
                    else:
                        obj[k] = os.path.basename(v.rstrip("/")) or v
                elif k in DEVICE_KEYS and isinstance(v, str):
                    devices[p] = v
                    del obj[k]
                    obj.setdefault("device_class", _device_class(v))
                elif k == "method" and isinstance(v, str) and "@" in v:
                    base, _, dev = v.partition("@")
                    devices[p] = v
                    obj[k] = base + "@" + _device_class(dev)
                else:
                    walk(v, p)
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{ptr}[{i}]")
    for key in ("inputs", "params", "results"):
        if key in rep:
            walk(rep[key], "/" + key)
    if not paths:
        ri.pop("paths")
    if not devices:
        ri.pop("devices")
    return ri


def validate_report(rep: dict) -> None:
    req = REPORT_JSON_SCHEMA["required"]
    missing = [k for k in req if k not in rep]
    if missing:
        raise ReportSchemaError(f"missing keys: {missing}")
    extra = sorted(set(rep) - set(REPORT_JSON_SCHEMA["properties"]) - {RUNINFO_KEY})
    if extra:
        raise ReportSchemaError(f"unexpected top-level keys: {extra}")
    if rep["schema"] != SCHEMA_ID:
        raise ReportSchemaError(f"schema must be {SCHEMA_ID!r}")
    for k in ("inputs", "params", "results", "determinism"):
        if not isinstance(rep[k], dict):
            raise ReportSchemaError(f"{k} must be an object")
    if not isinstance(rep["notes"], list) or not all(isinstance(x, str) for x in rep["notes"]):
        raise ReportSchemaError("notes must be a list of strings")
    sub = REPORT_JSON_SCHEMA["$defs"].get(f"{rep['check']}.results")
    if sub:
        miss = [k for k in sub["required"] if k not in rep["results"]]
        if miss:
            raise ReportSchemaError(f"{rep['check']} results missing: {miss}")
        for key in ("verdict", "status"):
            enum = sub.get("properties", {}).get(key, {}).get("enum")
            if enum and rep["results"][key] not in enum:
                raise ReportSchemaError(f"{key} must be one of {enum}")
        cg = rep["results"].get("coverage_gaps")
        if cg is not None and (not isinstance(cg, dict) or not isinstance(cg.get("reasons"), dict)
                               or not isinstance(cg.get("note"), str)):
            raise ReportSchemaError("coverage_gaps must be an object with 'note' and 'reasons'")
        for r, v in ((cg or {}).get("reasons") or {}).items():
            g = v.get("guide") if isinstance(v, dict) else None
            if g is not None and (not isinstance(g, dict)
                                  or not all(isinstance(g.get(k), str) for k in ("meaning", "impact", "action"))
                                  or not isinstance(g.get("by_source", {}), dict)):
                raise ReportSchemaError(f"coverage_gaps.reasons.{r}.guide must have string meaning/impact/action")
        fg = rep["results"].get("finding_guide")
        if fg is not None:
            if not isinstance(fg, dict):
                raise ReportSchemaError("finding_guide must be an object")
            for code, g in fg.items():
                if (not isinstance(g, dict) or not all(isinstance(g.get(k), str) for k in FINDING_GUIDE_FIELDS)
                        or not isinstance(g.get("by_case", {}), dict)
                        or not all(isinstance(v, str) for v in g.get("by_case", {}).values())):
                    raise ReportSchemaError(f"finding_guide.{code} must have string {'/'.join(FINDING_GUIDE_FIELDS)}")
        if rep["check"] == "shape.spectral":
            rreq = sub["properties"]["rows"]["items"]["required"]
            for i, row in enumerate(rep["results"]["rows"]):
                m = [k for k in rreq if k not in row]
                if m:
                    raise ReportSchemaError(f"rows[{i}] missing: {m}")
    _forbid_volatile({k: v for k, v in rep.items() if k != RUNINFO_KEY}, "")


_VOLATILE_KEYS = {"elapsed_s", "elapsed", "hostname", "host", "timestamp", "time",
                  "written_at", "started_at", "finished_at", "pid"}


def _forbid_volatile(obj, path):
    """本体に時刻・ホスト・所要時間のキーが紛れ込んでいないかを確かめる。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "safetensors_metadata":
                continue                  # ファイル由来の値はそのまま記録する (キー名は検査対象外)
            if k in _VOLATILE_KEYS:
                raise ReportSchemaError(f"volatile key {path}/{k} must go to runinfo, not the body")
            _forbid_volatile(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _forbid_volatile(v, f"{path}[{i}]")


# --------------------------------------------------------------------------- builders

def diff_report(base_index, deriv_index, diff: dict, workers: int | None = None,
                notes: list | None = None) -> dict:
    """io_safetensors.diff_models の結果を shape.diff レポートにする。"""
    params = {"hash": "sha256 per tensor (raw bytes)",
              "tensor_class_rule": "name.split('.')[-2]"}
    return make_report("shape.diff",
                       {"base": base_index.describe(), "deriv": deriv_index.describe()},
                       params, diff, notes)


def spectral_report(base_index, deriv_index, rows: list, params: dict,
                    notes: list | None = None) -> dict:
    """rows: [{"tensor": name, **SpectralResult.stats()}...] (テンソル名でソートして載せる)。"""
    rows = sorted(rows, key=lambda r: r["tensor"])
    return make_report("shape.spectral",
                       {"base": base_index.describe(), "deriv": deriv_index.describe()},
                       params, {"definitions": dict(SPECTRAL_DEFINITIONS), "rows": rows},
                       notes)


_extend(sys.modules[__name__])
