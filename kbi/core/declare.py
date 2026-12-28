"""宣言ファイルの読み込みと、shape 検査の実測との照合。判定 (verdict) の共通経路。

宣言は「この派生はこういう改変だけをしているはず」という主張を機械的に照合できる形で書いたもの。
照合結果が各検査の合否になる。宣言が無い場合は ``verdict = "not_judged"``。宣言の節は検査ごとにあり、このモジュールは
shape の節 (``SHAPE_SPEC``) とその照合 (``check``) を持つ。ほかの検査の節は ``register_section`` で足し、照合はその検査が
行う (``finalize`` などの共通部分を使う)。

形式は JSON (拡張子 .json)。PyYAML が入っていれば YAML (.yaml / .yml) も読む (kbi の依存には入れない)。
JSON の重複キー、NaN / Infinity は拒否する。

```json
{
  "kbi_declaration": "0.1",
  "name": "...",
  "provenance": "self_measured",          # 宣言の数値の出所区分 (下記)。無ければ未記載扱い
  "provenance_source": "https://... または sha256:<64 桁>",   # provenance = independent では必須
  "provenance_note": "数値の出所の説明 (自由記述)",
  "notes": ["値の根拠など (自由記述の配列)"],
  "keyset":  {"allow_added": false, "allow_removed": false,
              "allow_dtype_change": false, "allow_shape_change": false},
  "changed": {"modules": ["self_attn.o_proj", "mlp.down_proj"],   # アダプタのモジュール名
              "roles": ["residual_write"],
              "towers": ["language"],
              "layers": [5, 59],                                    # 両端を含む
              "all_layers_in_range": true,                          # 範囲内の全層・全モジュールが変更されている
              "count": 110,
              "allow_any_scope": false,          # true で「変更範囲を限定しない」を明示的に許可
              "allow_unanalyzed": false},        # true で dtype / 形の違いで解析できない変更を許可
  "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.99,
                 "fit_components": 1,                    # 当てはめる成分数 K (省略時 1。rank99 からは決めない)
                 "q_sign": "negative", "lambda_range": [1.45, 1.55],
                 "proj_cos_abs_min": 0.99, "floor_ratio_max": 1.5,      # q / λ / proj_cos は第 1 成分
                 "floor_model": "projection",            # または "projection_rownorm" (行ノルム保存型)
                 "row_norm_change_max": 0.001,           # 派生と原盤の行ノルムの差の上限 (保存型の宣言用)
                 "lowrank_floor_ratio_max": 3.0,         # 上位 K 成分で表せない分 ÷ 丸め床 (除去モデルを仮定しない)
                 "residual_spectral_ratio_max": 1.5},    # σ1(残差) ÷ σ1(丸め誤差行列)。floor_model のモデルで計算
  "per_component": {"q_sign": "negative", "proj_cos_abs_min": 0.9},   # 解析した全成分に適用
  "cross_layer": {"abs_cos_min": 0.9999}                              # 残差側 u1 の全ペア (全次元)
}
```

判定の規則 (kbi.report/0.3):

- 規則は 2 種類。**中身の規則** (``kind = "content"``): 検査対象の中身を測って制約するもの (テンソルごとの
  数値、スペクトル比、符号の一致など)。**構造・安全網の規則** (``kind = "structural"``): キー集合、変更範囲、
  ``allow_*``、``require_*`` など。
- **fail 側の既定** (``source = "default"``): 宣言で明示的に許可しない限り適用する規則。既定と同じ値を
  宣言に書いた場合 (既定の言い直し) も ``source = "default"`` (``restated = true``)。
- 宣言した中身の規則 (``kind = "content"`` かつ ``source = "declared"``) が 0 件なら ``not_judged``
  (fail する規則があれば fail が優先)。``allow_*`` と既定の言い直しは数えない。
- 値が組み込みの妥当範囲 (``PLAUSIBLE``) の外にある中身の規則は空疎 (``vacuous_rules``)、fail 側の既定より
  緩い値の宣言は緩和 (``relaxed_defaults``)。どちらも照合はするが、中身の規則にも被覆にも数えない。
- 宣言した規則が評価できなかった (値が None、n_checked が 0、スペクトル未計算など) 場合は、その規則は fail。
- 被覆 (coverage): 判定の単位 (shape は変更テンソル。単位は検査ごとに決める) ごとに、宣言した
  中身の規則がかかっているかを ``declaration_check.coverage`` に出す。かかっていない単位があれば
  ``not_judged`` (理由つき)。
- 部分実行 (``only=`` などで対象を絞った実行) で fail が無ければ ``verdict = "partial"``。
- ``provenance`` (出所区分): ``independent`` = 配布元の公表や第三者の記述に基づく (``provenance_source`` に
  URL か文書の sha256 が必須) / ``self_measured`` = 検査対象自身の実測から作成。``self_measured`` または
  未記載で全規則を満たした場合の verdict は ``consistent_with_self_measurement``。``independent`` で ``pass``
  の場合も、出所は申告であり kbi は検証していないことを ``verdict_notes`` に出す。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys

from .. import extend as _extend

DECL_VERSION = "0.1"
MAX_LISTED = 20
PROVENANCE_CLASSES = ("independent", "self_measured")
VERDICT_SELF = "consistent_with_self_measurement"
VERDICT_PARTIAL = "partial"
VERDICTS = ("pass", "fail", "not_judged", VERDICT_SELF, VERDICT_PARTIAL)
CONTENT, STRUCTURAL = "content", "structural"
PROVENANCE_DISCLAIMER = ("provenance 'independent' is self-declared by the declaration author; kbi did "
                         "not verify the source or that the values come from it")

# --------------------------------------------------------------------------- 型の定義
# "bool" / "num" (有限の実数、bool は不可) / "int" (整数、bool は不可) / "count" (0 以上の整数) /
# "range" ([lo, hi]、lo <= hi の有限の実数) / "intrange" (整数の範囲) / "strlist" (文字列の配列) /
# ("enum", (...))。ほかの型は register_value_type で足す

_TOP_TYPES = {"kbi_declaration": "str", "name": "str", "provenance": ("enum", PROVENANCE_CLASSES),
              "provenance_note": "str", "provenance_source": "str", "notes": "strlist",
              "description": "str"}

SHAPE_SPEC = {
    "keyset": {"allow_added": "bool", "allow_removed": "bool", "allow_dtype_change": "bool",
               "allow_shape_change": "bool"},
    "changed": {"modules": "strlist", "roles": "strlist", "towers": "strlist",
                "layers": "intrange", "all_layers_in_range": "bool", "count": "count",
                "allow_any_scope": "bool", "allow_unanalyzed": "bool"},
    "per_tensor": {"rank99_max": "num", "top1_energy_min": "num", "fit_components": "posint",
                   "q_sign": ("enum", ("negative", "positive")), "lambda_range": "range",
                   "proj_cos_abs_min": "num", "floor_ratio_max": "num",
                   "floor_model": ("enum", ("projection", "projection_rownorm")),
                   "row_norm_change_max": "num", "lowrank_floor_ratio_max": "num",
                   "residual_spectral_ratio_max": "num"},
    "per_component": {"q_sign": ("enum", ("negative", "positive")), "lambda_range": "range",
                      "proj_cos_abs_min": "num"},
    "cross_layer": {"abs_cos_min": "num"},
}
SHAPE_SECTIONS = {k: set(v) for k, v in SHAPE_SPEC.items()}

# 宣言の節 → {項目: 型}。このモジュールが持つのは shape の節だけで、ほかの検査の節は register_section で足す
_SECTION_SPECS = dict(SHAPE_SPEC)
_SECTION_VALIDATORS: list = []          # [(節, 関数)]。節の項目どうしの関係を確かめる (登録順に呼ぶ)
_VALUE_TYPES: dict = {}                 # 登録した値の型 → 関数 (path, 値, bad)。bad(説明) で DeclarationError

# 判定の規則にならない (設定の) 項目。undeclared の一覧には出さない
_SHAPE_SETTINGS = {"per_tensor.fit_components", "per_tensor.floor_model",
                   "changed.allow_any_scope", "changed.allow_unanalyzed"}
_SHAPE_CONTENT_SECTIONS = ("per_tensor", "per_component", "cross_layer")
# shape の fail 側の既定 (宣言で true にすると外れる = 緩和)
SHAPE_DEFAULTS = {"keyset.allow_added": False, "keyset.allow_removed": False,
                  "keyset.allow_dtype_change": False, "keyset.allow_shape_change": False,
                  "changed.allow_any_scope": False, "changed.allow_unanalyzed": False}

_SOURCE_RE = re.compile(r"^(https?://\S+|(sha256:)?[0-9a-fA-F]{64})$")

# --------------------------------------------------------------------------- 規則の値の妥当範囲
# 中身の規則の値がこの範囲の外 (より緩い側) にあれば「空疎な規則」(vacuous) とみなし、中身の規則にも被覆にも
# 数えない (照合はそのまま行い、fail すれば fail)。境界は「それより緩ければ何も制約していないとみなす値」で、
# 良性の改変の値が十分に内側に入るように決めた。
# 表はこのモジュールでは shape の規則だけを持ち、ほかの検査の規則の境界は ``register_section`` の ``plausible``
# で足す。
#
# 種類 (kind):
#   "le"     上限。値 > 境界 なら空疎            "lt"    上限。値 >= 境界 なら空疎
#   "ge"     下限。値 < 境界 なら空疎            "gt"    下限。値 <= 境界 なら空疎
#   "within" 範囲 [lo, hi]。境界 [L, H] の内側 (L <= lo かつ hi <= H) でなければ空疎
#   "count"  件数の上限。値 >= 境界 × 総数 なら空疎 (総数は単位ごとに検査側が渡す)
#   "top1"   top1_energy の下限。値 <= max(境界, 1 / 特異値の数) なら空疎
#   "norm"   行ノルムの変化の上限。値 >= ‖ΔW‖_F なら空疎 (|‖w'_i‖ − ‖w_i‖| <= ‖Δw_i‖ <= ‖ΔW‖_F なので
#            その値以上は恒等的に満たされる)
#   "abs_expected" 許容差の上限。値 >= 期待値の絶対値 (検査側が単位ごとに渡す) なら空疎
PLAUSIBLE = {
    # ---- shape (per_component.* は per_tensor.* と同じ境界)
    # rank99 <= 特異値の数 (min(行, 列)) なので、それ以上の上限は恒等的に満たされる
    "per_tensor.rank99_max": ("count", 1.0),
    # top1_energy >= 1 / 特異値の数 は恒等的に成り立つ。さらに 0.1 以下は「第 1 成分が ΔW の 1 割未満」を
    # 許し、10 成分以上に分散した変更を通すので空疎とみなす。
    "per_tensor.top1_energy_min": ("top1", 0.1),
    # 除去の係数 λ。|λ| > 16 は方向成分を 15 倍以上にする操作で、除去・操舵の宣言として意味を持たない。
    "per_tensor.lambda_range": ("within", (-16.0, 16.0)),
    "per_component.lambda_range": ("within", (-16.0, 16.0)),
    # |cos|。0.5 未満 (60° より開いた角) は「同じ方向」を主張しない (d >= 2048 の無作為な 2 ベクトルの |cos| は
    # 約 0.02)。
    "per_tensor.proj_cos_abs_min": ("ge", 0.5),
    "per_component.proj_cos_abs_min": ("ge", 0.5),
    "cross_layer.abs_cos_min": ("ge", 0.5),
    # 丸め床 (bf16 の再丸め誤差) との比。16 倍を超える残差は「宣言した改変 + 丸め」で説明していない。
    # 良性の実測はどれも 16 を十分に下回る
    "per_tensor.floor_ratio_max": ("le", 16.0),
    "per_tensor.lowrank_floor_ratio_max": ("le", 16.0),
    "per_tensor.residual_spectral_ratio_max": ("le", 16.0),
    # 行ノルムの変化の上限は ‖ΔW‖_F 以上で恒等的に満たされる (上の "norm")。
    "per_tensor.row_norm_change_max": ("norm", None),
}


# 規則の値がこの範囲の外なら、測った値が何であっても満たされない (上限が、測る値の取りうる最小より小さい・下限が最大より
# 大きい)。書き間違いなので宣言の誤りにする (``validate``)。緩すぎる側の値 (上の PLAUSIBLE) は、これまでどおり空疎な規則と
# して数える。("ge", b): b 以上 (上限の規則。[下限, 上限] なら上限の方)、("le", b): b 以下 (下限の規則)
IMPOSSIBLE = {
    "per_tensor.rank99_max": ("ge", 0), "per_tensor.top1_energy_min": ("le", 1),
    "per_tensor.proj_cos_abs_min": ("le", 1), "per_component.proj_cos_abs_min": ("le", 1),
    "cross_layer.abs_cos_min": ("le", 1), "per_tensor.floor_ratio_max": ("ge", 0),
    "per_tensor.lowrank_floor_ratio_max": ("ge", 0), "per_tensor.residual_spectral_ratio_max": ("ge", 0),
    "per_tensor.row_norm_change_max": ("ge", 0),
}


def plausible_range_text(key: str) -> str | None:
    """妥当範囲の説明 (レポート用の短い文字列)。"""
    ent = PLAUSIBLE.get(key)
    if ent is None:
        return None
    kind, b = ent
    if kind == "within":
        return f"within [{b[0]}, {b[1]}]"
    return {"le": f"<= {b}", "lt": f"< {b}", "ge": f">= {b}", "gt": f"> {b}",
            "count": f"< {b} x total", "top1": f"> max({b}, 1/n_singular)",
            "norm": "< ||dW||_F", "abs_expected": "< min |expected coefficient|"}[kind]


def vacuous_reason(key: str, value, total=None) -> str | None:
    """規則 ``key`` (``節.項目``) の値が妥当範囲の外なら理由を返す (範囲内、または表に無い規則は None)。

    total: "count" では単位の総数 (要素数・特異値の数・プロンプト数など)、"top1" では特異値の数、
    "norm" では ‖ΔW‖_F。総数が分からない (None) ときは空疎と判定しない。"""
    ent = PLAUSIBLE.get(key)
    if ent is None or value is None or isinstance(value, bool):
        return None
    kind, b = ent
    bad = False
    if kind == "within":
        lo, hi = value
        bad = lo < b[0] or hi > b[1]
    elif kind == "le":
        bad = value > b
    elif kind == "lt":
        bad = value >= b
    elif kind == "ge":
        bad = value < b
    elif kind == "gt":
        bad = value <= b
    elif kind == "count":
        if total is None or total <= 0:
            return None
        bad = value >= b * total
    elif kind == "top1":
        floor = b if not total else max(b, 1.0 / total)
        bad = value <= floor
    elif kind in ("norm", "abs_expected"):
        if total is None:
            return None
        bad = value >= total
    if not bad:
        return None
    t = (f" (total {total:.6g})" if total is not None and kind in ("count", "top1", "norm", "abs_expected")
         else "")
    return (f"{key} = {value} is outside the plausible range ({plausible_range_text(key)}){t}; "
            "a limit this loose constrains nothing")


def flag_vacuous(r: dict, reasons: dict) -> dict:
    """規則 r に空疎の印をつける。reasons: {単位: 理由} (値が妥当範囲の外だった単位)。
    規則がどの単位も被覆していなければ規則全体が空疎 (``vacuous``)、一部なら ``vacuous_units``。"""
    if not reasons:
        return r
    units = sorted(reasons)
    if not r.get("covers"):
        r["vacuous"] = True
        r["vacuous_reason"] = reasons[units[0]]
    else:
        r["vacuous_units"] = units[:MAX_LISTED]
        r["n_vacuous_units"] = len(units)
        r["vacuous_reason"] = reasons[units[0]]
    return r


def relaxed_defaults(spec: dict, defaults: dict) -> list:
    """fail 側の既定より緩い値を宣言した項目の一覧。真偽の既定は厳しい側なので違う値が緩和、数値の既定は
    上限 (max_*) なので大きい値が緩和。"""
    out = []
    for k in sorted(defaults):
        if k not in spec:
            continue
        dv, v = defaults[k], spec[k]
        looser = (v != dv) if isinstance(dv, bool) else (v > dv)
        if looser:
            out.append({"rule": k, "default": dv, "declared": v})
    return out


def counts_as_content(r: dict) -> bool:
    """宣言した中身の規則として数えるか (空疎な規則と既定の緩和は数えない)。"""
    return (r.get("kind") == CONTENT and r.get("source", "declared") == "declared"
            and not r.get("vacuous") and not r.get("relaxed"))


class DeclarationError(ValueError):
    """宣言の誤り (CLI の終了コード 2)。文は英語の 1 行で、``ja`` に同じ内容の日本語の 1 行を持つ (CLI の既定の言語の
    画面で使う。無ければ英語のまま出る)。"""

    def __init__(self, msg: str, ja: str | None = None):
        super().__init__(msg)
        self.ja = ja


# --------------------------------------------------------------------------- 読み込み

def _no_dup_pairs(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise DeclarationError(f"duplicate key in declaration: {k!r}", f"同じ項目が 2 回書かれている: {k!r}")
        out[k] = v
    return out


NESTED_TOO_DEEP = "declaration is nested too deeply to be read (a declaration needs only a few levels)"
NESTED_TOO_DEEP_JA = "入れ子が深すぎて読めない (宣言に要る入れ子は数段だけ)"
# JSON の構文の誤りの言い換え (標準ライブラリの文 → 日本語。無ければ元の文のまま出す)
JSON_ERRORS_JA = {
    "Expecting value": "値があるはずの所に値が無い",
    "Expecting property name enclosed in double quotes": "項目の名前が、二重引用符で囲まれた形で書かれていない",
    "Expecting ':' delimiter": "項目の名前の後に ':' が無い",
    "Expecting ',' delimiter": "区切りの ',' が無い",
    "Illegal trailing comma before end of object": "'}' の前に余分な ',' がある",
    "Illegal trailing comma before end of array": "']' の前に余分な ',' がある",
    "Extra data": "JSON の終わりの後に余分な文字がある",
    "Unterminated string starting at": "文字列が閉じられていない",
    "Invalid control character at": "文字列の中に、そのままでは書けない制御文字がある",
    "Invalid \\escape": "'\\' の後の文字が正しくない",
    "Invalid \\uXXXX escape": "\\uXXXX の書き方が正しくない",
}


def _reject_constant(name):
    raise DeclarationError(f"non-finite number {name} is not allowed in a declaration",
                           f"有限でない数 {name} は宣言に書けない")


def loads_json(text: str) -> dict:
    """JSON の宣言を読む (重複キーと NaN / Infinity を拒否)。"""
    try:
        return json.loads(text, object_pairs_hook=_no_dup_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as e:
        why = JSON_ERRORS_JA.get(e.msg.removesuffix(": "), e.msg)
        raise DeclarationError(f"declaration is not valid JSON: {e}",
                               f"JSON として読めない: {why} ({e.lineno} 行目の {e.colno} 文字目)") from e
    except RecursionError as e:                 # 深い入れ子 (実行全体を止めずに理由つきで拒否する)
        raise DeclarationError(NESTED_TOO_DEEP, NESTED_TOO_DEEP_JA) from e


def _yaml_load(fh):
    try:
        import yaml
    except ImportError as e:
        raise DeclarationError("YAML の宣言には PyYAML が必要 (JSON なら不要。pip install '.[yaml]')") from e

    class _Loader(yaml.SafeLoader):
        pass

    def mapping(loader, node, deep=False):
        keys = set()
        for kn, _ in node.value:
            k = loader.construct_object(kn, deep=deep)
            if k in keys:
                raise DeclarationError(f"duplicate key in declaration: {k!r}", f"同じ項目が 2 回書かれている: {k!r}")
            keys.add(k)
        return loader.construct_mapping(node, deep=deep)
    _Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, mapping)
    try:
        return yaml.load(fh, Loader=_Loader)       # noqa: S506 (SafeLoader の派生)
    except RecursionError as e:                 # 深い入れ子 (JSON と同じく理由つきで拒否する)
        raise DeclarationError(NESTED_TOO_DEEP, NESTED_TOO_DEEP_JA) from e
    except (DeclarationError, UnicodeDecodeError):   # 理由は決まっている (後の方は呼び出し側が場所つきで言う)
        raise
    except (yaml.YAMLError, TypeError, ValueError, LookupError, AttributeError) as e:   # 構文の誤りと、値にできない書き方
        mark = getattr(e, "problem_mark", None)     # 構文の誤りの場所 (1 から数える)
        en, ja = (f" (line {mark.line + 1}, column {mark.column + 1})", f" ({mark.line + 1} 行 {mark.column + 1} 文字目)") \
            if mark is not None else ("", "")
        why = "" if isinstance(e, yaml.YAMLError) else ": " + " ".join(str(e).split())[:120]   # 値の誤りは理由も (例: 月の範囲)
        raise DeclarationError(f"the declaration cannot be read as YAML ({type(e).__name__}{why}){en}",
                               f"宣言を YAML として読めない ({type(e).__name__}{why}){ja}") from e


def load(path: str) -> dict:
    ext = os.path.splitext(path)[1].lower()
    with open(path, "r", encoding="utf-8") as fh:
        if ext in (".yaml", ".yml"):
            d = _yaml_load(fh)
        else:
            d = loads_json(fh.read())
    validate(d)
    return d


def digest(decl: dict | None) -> str | None:
    """宣言の正規化 JSON の sha256 (レポートに載せる宣言の同一性。パスは載せない)。"""
    if decl is None:
        return None
    s = json.dumps(decl, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- 型検証

def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _type_ja(v) -> str:
    """値の JSON での型の名前 (日本語の文の中で使う)。"""
    if v is None:
        return " null"
    return next((n for t, n in ((bool, "真偽値"), ((int, float), "数"), (str, "文字列"), (list, "配列"), (dict, "オブジェクト"))
                 if isinstance(v, t)), f" {type(v).__name__}")


def _check_bounds(path: str, bounds: tuple, v) -> None:
    """規則の値が、測る値の取りうる範囲から見て成り立ちえない側にあるか (``IMPOSSIBLE`` の表)。{型: 値} の形は値ごとに、
    [下限, 上限] は上限を見る。"""
    kind, b = bounds
    for p, x in ([(f"{path}.{k}", y) for k, y in v.items()] if isinstance(v, dict) else [(path, v)]):
        top = x[1] if isinstance(x, list) else x
        if kind == "ge" and top < b:
            raise DeclarationError(f"{p}: must be >= {b} (the measured value is never below {b}, so this limit can never be "
                                   f"met) (got {x!r})",
                                   f"{p}: {b} 以上の数を書く (測る値は {b} を下回らないので、この上限は決して満たされない) "
                                   f"(書かれているのは {x!r})")
        if kind == "le" and top > b:
            raise DeclarationError(f"{p}: must be <= {b} (the measured value is never above {b}, so this limit can never be "
                                   f"met) (got {x!r})",
                                   f"{p}: {b} 以下の数を書く (測る値は {b} を超えないので、この下限は決して満たされない) "
                                   f"(書かれているのは {x!r})")


def _check_value(path: str, t, v) -> None:
    def bad(what, ja=None):
        raise DeclarationError(f"{path}: {what} (got {type(v).__name__}: {v!r})"[:300],
                               f"{path}: {ja} (書かれているのは{_type_ja(v)}: {v!r})"[:300] if ja else None)
    if isinstance(t, tuple) and t[0] == "enum":
        if not isinstance(v, str) or v not in t[1]:
            bad(f"must be one of {list(t[1])}", f"{list(t[1])} のどれかを書く")
        return
    if t == "str":
        if not isinstance(v, str):
            bad("must be a string", "文字列を書く")
    elif t == "bool":
        if not isinstance(v, bool):
            bad("must be true or false (a JSON boolean)", "true か false (引用符なし) を書く")
    elif t == "num":
        if not _is_num(v):
            bad("must be a finite real number", "有限の数を書く")
    elif t == "count":
        if not _is_int(v) or v < 0:
            bad("must be an integer >= 0", "0 以上の整数を書く")
    elif t == "posint":
        if not _is_int(v) or v < 1:
            bad("must be an integer >= 1", "1 以上の整数を書く")
    elif t in ("range", "intrange"):
        ok = (isinstance(v, list) and len(v) == 2
              and all((_is_int(x) if t == "intrange" else _is_num(x)) for x in v))
        if not ok:
            bad("must be a 2-element list [lo, hi] of " + ("integers" if t == "intrange"
                                                           else "finite real numbers"),
                f"[下限, 上限] の 2 要素の配列 ({'整数' if t == 'intrange' else '有限の数'}) を書く")
        if v[0] > v[1]:
            bad("range must satisfy lo <= hi", "[下限, 上限] は 下限 <= 上限 の順に書く")
    elif t == "strlist":
        if not (isinstance(v, list) and all(isinstance(x, str) for x in v)):
            bad("must be a list of strings", "文字列の配列を書く")
    elif t in _VALUE_TYPES:                     # 登録した型 (register_value_type)
        _VALUE_TYPES[t](path, v, bad)
    else:                                       # pragma: no cover
        raise AssertionError(t)


def validate(d: dict) -> None:
    if not isinstance(d, dict):
        raise DeclarationError("declaration must be an object", "宣言の全体は JSON のオブジェクト ({ … }) で書く")
    if d.get("kbi_declaration") != DECL_VERSION:
        raise DeclarationError(f"kbi_declaration must be the string {DECL_VERSION!r}",
                               f"kbi_declaration には文字列 {DECL_VERSION!r} を書く")
    unknown = sorted(set(d) - set(_TOP_TYPES) - set(_SECTION_SPECS))
    if unknown:
        raise DeclarationError(f"unknown keys: {unknown}", f"知らない項目がある: {unknown}")   # 綴り違いで照合が黙って抜けるのを防ぐ
    if isinstance(d.get("per_tensor"), dict) and "components_max" in d["per_tensor"]:
        raise DeclarationError("per_tensor.components_max は廃止 (K を rank99 から決めなくなったため)。"
                               "当てはめる成分数は per_tensor.fit_components で宣言する")
    for k, t in _TOP_TYPES.items():
        if k in d:
            if k == "provenance" and (not isinstance(d[k], str) or d[k] not in PROVENANCE_CLASSES):
                raise DeclarationError(f"provenance must be one of {list(PROVENANCE_CLASSES)} "
                                       "(free text goes to provenance_note)",
                                       f"provenance には {list(PROVENANCE_CLASSES)} のどれかを書く (自由な説明は "
                                       "provenance_note に書く)")
            _check_value(k, t, d[k])
    if d.get("provenance") == "independent":
        src = d.get("provenance_source")
        if not isinstance(src, str) or not src.strip():
            raise DeclarationError("provenance 'independent' requires provenance_source "
                                   "(a URL or the sha256 of the source document)",
                                   "provenance が 'independent' なら provenance_source (出所の URL か、文書の sha256) が要る")
        if not _SOURCE_RE.match(src.strip()):
            raise DeclarationError("provenance_source must be an http(s) URL or a sha256 hex digest "
                                   "('sha256:<64 hex>' or 64 hex digits)",
                                   "provenance_source には http(s) の URL か、sha256 ('sha256:<16 進 64 桁>' か 16 進 "
                                   "64 桁) を書く")
    elif "provenance_source" in d and not d["provenance_source"].strip():
        raise DeclarationError("provenance_source must not be empty", "provenance_source が空")
    for sec, spec in _SECTION_SPECS.items():
        if sec not in d:
            continue
        if not isinstance(d[sec], dict):
            raise DeclarationError(f"{sec} must be an object", f"{sec} はオブジェクト ({{ … }}) で書く")
        bad = sorted(set(d[sec]) - set(spec))
        if bad:
            raise DeclarationError(f"unknown keys in {sec}: {bad}", f"{sec} に知らない項目がある: {bad}")
        for k, v in d[sec].items():
            _check_value(f"{sec}.{k}", spec[k], v)
            if f"{sec}.{k}" in IMPOSSIBLE:
                _check_bounds(f"{sec}.{k}", IMPOSSIBLE[f"{sec}.{k}"], v)
    for sec, fn in _SECTION_VALIDATORS:        # 項目どうしの関係 (登録順。節の型を確かめたあと)
        if sec in d:
            fn(d[sec])


# --------------------------------------------------------------------------- 節と型の登録

def register_value_type(name: str, fn) -> None:
    """宣言の値の型 ``name`` を足す。``fn(path, value, bad)`` は値を確かめ、誤りなら ``bad(英語の説明, 日本語の説明)``
    (DeclarationError を送出する) か DeclarationError を送出する。"""
    if name in _VALUE_TYPES:
        raise ValueError(f"value type {name!r} is already registered")
    _VALUE_TYPES[name] = fn


def register_section(name: str, spec: dict, validator=None, plausible: dict | None = None,
                     impossible: dict | None = None) -> None:
    """宣言の節 ``name`` ({項目: 型}) を足す (検査ごとの節。照合は検査側が行う)。

    validator: 節の項目どうしの関係を確かめる関数 (節の値を受け取り、誤りなら DeclarationError)。型の検証のあと、
    登録順に呼ぶ。plausible: その節の中身の規則の値の妥当範囲 ({"節.項目": (種類, 境界)}。``PLAUSIBLE`` に足す)。
    impossible: 成り立ちえない値の境界 (同じ形。``IMPOSSIBLE`` に足す)。"""
    if name in _SECTION_SPECS or name in _TOP_TYPES:
        raise ValueError(f"declaration section {name!r} is already registered")
    _SECTION_SPECS[name] = spec
    if validator is not None:
        _SECTION_VALIDATORS.append((name, validator))
    for k, v in (plausible or {}).items():
        if k in PLAUSIBLE:
            raise ValueError(f"plausible range {k!r} is already registered")
        PLAUSIBLE[k] = v
    IMPOSSIBLE.update(impossible or {})


# --------------------------------------------------------------------------- 判定の共通部分

def provenance_class(decl: dict | None) -> str:
    p = (decl or {}).get("provenance")
    return p if p in PROVENANCE_CLASSES else "unspecified"


def mark_not_evaluable(rules: list) -> None:
    """宣言した (既定でない) 中身の規則のうち、何も照合できなかったもの (n_checked = 0) を fail にする。
    構造の規則 (変更範囲など) は対象が 0 件なら空に成り立つだけなので対象外。"""
    for r in rules:
        if r.get("source", "declared") != "declared" or r.get("kind") != CONTENT:
            continue
        if r.get("n_checked") == 0 and r.get("ok"):
            r["ok"] = False
            r["not_evaluable"] = True
            r.setdefault("failures", [])
            r["failures"] = [{"reason": "not evaluable: nothing was checked (n_checked = 0)"}] \
                + list(r["failures"])
            r["n_failed"] = r.get("n_failed", 0) + 1


def _vacuous_list(rules: list) -> list:
    out = []
    for r in rules:
        if not (r.get("vacuous") or r.get("vacuous_units")):
            continue
        e = {"rule": r["rule"], "declared": r.get("declared"), "reason": r.get("vacuous_reason")}
        if r.get("scope") is not None:
            e["scope"] = r["scope"]
        if r.get("vacuous"):
            e["whole_rule"] = True
        else:
            e["whole_rule"] = False
            e["units"] = list(r.get("vacuous_units") or [])
            e["n_units"] = r.get("n_vacuous_units", len(e["units"]))
        out.append(e)
    return sorted(out, key=lambda e: (e["rule"], str(e.get("scope"))))


def finalize(decl: dict, rules: list, undeclared: list, extra: dict | None = None,
             coverage: dict | None = None, partial: dict | None = None,
             notes: list | None = None, relaxed: list | None = None) -> tuple:
    """規則の一覧から verdict と declaration_check の付帯情報を作る (各検査で共通)。

    rules の各要素は ``ok``、``source`` ("declared" / "default")、``kind`` ("content" / "structural")、
    ``n_checked`` を持つ。coverage: {"unit", "items": {単位: [規則名]}, "uncovered": {単位: 理由}}。
    partial: 部分実行なら {"reason": ...}。notes: verdict の注記 (文字列)。relaxed: 既定を緩めた宣言の一覧
    (``relaxed_defaults`` の戻り値)。空疎な規則 (``vacuous``) と緩和 (``relaxed``) は中身の規則に数えない。
    """
    mark_not_evaluable(rules)
    content_decl = [r for r in rules if counts_as_content(r)]
    n_struct = sum(1 for r in rules if r.get("kind") == STRUCTURAL)
    n_def = sum(1 for r in rules if r.get("source") == "default")
    prov = provenance_class(decl)
    reason = None
    vnotes = list(notes or [])
    vac = _vacuous_list(rules)
    rel = list(relaxed or [])
    if vac:
        names = sorted({e["rule"] + (f"@{e['scope']}" if e.get("scope") else "") for e in vac})
        vnotes.append(f"{len(vac)} declared rule(s) have a value outside the built-in plausible range "
                      "and were not counted as content rules or coverage (vacuous_rules): "
                      + ", ".join(names[:10]) + (" ..." if len(names) > 10 else ""))
    if rel:
        vnotes.append(f"{len(rel)} fail-side default(s) were relaxed by the declaration and are not "
                      "counted as content rules (relaxed_defaults): "
                      + ", ".join(f"{e['rule']} {e['default']} -> {e['declared']}" for e in rel))
    uncovered = (coverage or {}).get("uncovered") or {}
    if any(not r["ok"] for r in rules):
        verdict = "fail"
    elif not content_decl:
        verdict = "not_judged"
        reason = ("no content rule was declared (structural / safety-net rules, allow_* and "
                  "restated defaults do not count); only fail-side defaults were applied and they "
                  "were satisfied")
        if vac or rel:
            reason += (f"; {len(vac)} vacuous rule(s) and {len(rel)} relaxed default(s) were not "
                       "counted")
    elif partial:
        verdict = VERDICT_PARTIAL
        reason = "partial run: " + str(partial.get("reason"))
    elif uncovered:
        verdict = "not_judged"
        items = sorted(uncovered)
        unit = (coverage or {}).get("unit", "unit")
        if unit == "quantization type" and any("tensors" in u for u in items):
            unit = "quantization type(s) or tensor group"     # 型の名前ではない単位 ("unquantized tensors" など) が入る
        reason = (f"{len(items)} {unit}(s) are not covered by any "
                  f"declared content rule: " + ", ".join(items[:10])
                  + (" ..." if len(items) > 10 else ""))
    elif prov == "independent":
        verdict = "pass"
    else:
        verdict = VERDICT_SELF
    if verdict == VERDICT_SELF:
        vnotes.append("all rules satisfied, but the declaration is "
                      + ("self_measured" if prov == "self_measured" else "of unspecified provenance")
                      + "; this only shows consistency with a measurement of the inspected model "
                        "itself, not independent agreement")
    if prov == "independent":
        vnotes.append(PROVENANCE_DISCLAIMER + f" (provenance_source: {decl.get('provenance_source')})")
    info = {"declared": True, "provenance_class": prov,
            "provenance_source": (decl or {}).get("provenance_source"),
            "provenance_verified": False,
            "declaration_sha256": digest(decl),
            "n_rules_declared": len(content_decl),
            "n_rules_content_declared": len(content_decl),
            "n_rules_structural": n_struct,
            "n_rules_default": n_def,
            "defaults_applied": sorted({r["rule"] for r in rules if r.get("source") == "default"}),
            "restated_defaults": sorted({r["rule"] for r in rules if r.get("restated")}),
            "vacuous_rules": vac, "relaxed_defaults": rel,
            "undeclared": sorted(undeclared), "not_judged_reason": reason,
            "partial": partial, "verdict_notes": vnotes}
    if coverage is not None:
        info["coverage"] = coverage
    if verdict == VERDICT_SELF:
        info["verdict_note"] = vnotes[-1] if prov != "independent" else None
    if extra:
        info.update(extra)
    return verdict, info


def no_declaration(note: str | None = None) -> dict:
    d = {"declared": False, "rules": [], "provenance_class": None, "undeclared": [],
         "not_judged_reason": note or "no declaration", "verdict_notes": []}
    return d


def coverage_from(units: list, rules: list, unit: str, extra_uncovered: dict | None = None) -> dict:
    """単位 (テンソル名・量子化型・領域) ごとに、それを評価した宣言済みの中身の規則を集める。
    各規則は ``covers`` (評価した単位のリスト) を持つ。"""
    items = {u: [] for u in units}
    for r in rules:
        if not counts_as_content(r):              # 空疎な規則と既定の緩和は被覆に数えない
            continue
        for u in r.get("covers") or ():
            if u in items and r["rule"] not in items[u]:
                items[u].append(r["rule"])
    uncovered = {u: "no declared content rule evaluated it" for u, rs in items.items() if not rs}
    for u, why in (extra_uncovered or {}).items():
        uncovered[u] = why
    return {"unit": unit, "n_units": len(items),
            "items": {u: sorted(rs) for u, rs in sorted(items.items())},
            "uncovered": dict(sorted(uncovered.items()))}


def strip_covers(rules: list) -> None:
    """規則の ``covers`` (被覆の計算用) をレポートでは件数に置き換える。"""
    for r in rules:
        if "covers" in r:
            r["n_covered_units"] = len(r.pop("covers"))


# --------------------------------------------------------------------------- shape の照合

# shape の行の status のうち「解析できなかった変更」(changed.unanalyzed に数える)
UNANALYZED_STATUSES = ("skipped_dtype_or_shape", "skipped_memory", "skipped_too_large", "skipped_adapter_unsupported")

def _rule(name, checked, failures, declared, source="declared", kind=CONTENT, covers=None,
          restated=False, vacuous=None):
    r = {"rule": name, "declared": declared, "ok": not failures, "n_checked": checked,
         "n_failed": len(failures), "failures": failures[:MAX_LISTED], "source": source,
         "kind": kind}
    if restated:
        r["restated"] = True
    if covers is not None:
        r["covers"] = sorted(set(covers))
    if vacuous:
        flag_vacuous(r, vacuous)
    return r


def _comp_checks(prefix, rows, spec, comps_of):
    out = []
    # 値が妥当範囲の外なら、どのテンソルも被覆しない (空疎な規則)。q_sign は向きの主張なので常に妥当
    vac_of = {k: vacuous_reason(f"{prefix}.{k}", spec[k]) for k in ("lambda_range", "proj_cos_abs_min")
              if k in spec}
    if "q_sign" in spec:
        want = spec["q_sign"]
        fails, n, cov = [], 0, set()
        for r in rows:
            for c in comps_of(r):
                n += 1
                q = c.get("q")
                ok = q is not None and ((q < 0) if want == "negative" else (q > 0))
                if q is not None:
                    cov.add(r["parent"])
                if not ok:
                    fails.append({"tensor": r["tensor"], "component": c.get("component"), "q": q})
        out.append(_rule(f"{prefix}.q_sign", n, fails, want, covers=cov))
    if "lambda_range" in spec:
        lo, hi = spec["lambda_range"]
        fails, n, cov = [], 0, set()
        for r in rows:
            for c in comps_of(r):
                n += 1
                lam = c.get("lambda")
                if lam is not None and not vac_of["lambda_range"]:
                    cov.add(r["parent"])
                if lam is None or not (lo <= lam <= hi):
                    fails.append({"tensor": r["tensor"], "component": c.get("component"),
                                  "lambda": lam})
        vac = {r["parent"]: vac_of["lambda_range"] for r in rows} if vac_of["lambda_range"] else None
        out.append(_rule(f"{prefix}.lambda_range", n, fails, [lo, hi], covers=cov, vacuous=vac))
    if "proj_cos_abs_min" in spec:
        th = spec["proj_cos_abs_min"]
        fails, n, cov = [], 0, set()
        for r in rows:
            for c in comps_of(r):
                n += 1
                pc = c.get("proj_cos")
                if pc is not None and not vac_of["proj_cos_abs_min"]:
                    cov.add(r["parent"])
                if pc is None or abs(pc) < th:
                    fails.append({"tensor": r["tensor"], "component": c.get("component"),
                                  "proj_cos": pc})
        vac = ({r["parent"]: vac_of["proj_cos_abs_min"] for r in rows}
               if vac_of["proj_cos_abs_min"] else None)
        out.append(_rule(f"{prefix}.proj_cos_abs_min", n, fails, th, covers=cov, vacuous=vac))
    return out


def _shape_undeclared(decl: dict) -> list:
    out = []
    for sec, keys in SHAPE_SECTIONS.items():
        for k in sorted(keys):
            item = f"{sec}.{k}"
            if item in _SHAPE_SETTINGS:
                continue
            if k not in (decl.get(sec) or {}):
                out.append(item)
    return out


def unique_pairs_checked(groups: list) -> int:
    """層間の軸の照合で調べたペアの数 (重複なし)。"all_residual_side" のグループは全ベクトルの全ペアを
    含むので、あればその合計、無ければモジュールごとのグループの合計。"""
    allg = [g for g in groups if g.get("group") == "all_residual_side"]
    src = allg if allg else groups
    return int(sum(g.get("n_pairs", 0) for g in src))


def detection_floor(decl: dict, rows: list) -> dict:
    """宣言の下で判定を変えずに上乗せできる rank-1 成分の大きさの目安 (テンソルごと)。

    - ``per_tensor.residual_spectral_ratio_max`` (r): 残差と直交する rank-1 成分は σ1(残差) を
      max(σ1(R), σ_E) にするだけなので、σ_E ≤ r · σ1(N) まで判定は変わらない (N = 丸め誤差行列)。
    - ``per_tensor.floor_ratio_max`` (f): 当てはめ残差 (フロベニウス) と直交する rank-1 成分は
      ‖R + E‖² = ‖R‖² + σ_E² なので σ_E ≤ ‖W‖·sqrt((f·floor_rel)² − fit_residual_rel²) まで通る。
    - どちらも宣言されていなければ ``unbounded`` (上限なし)。``lowrank_floor_ratio_max`` は上乗せが上位 K 成分に
      吸収されうるので、``row_norm_change_max`` / ``top1_energy_min`` / ``rank99_max`` は rank-1 の大きさを
      直接は抑えないので、ここでは上限に換算しない。
    値は ``sigma_rel_w`` (σ_E ÷ ‖W_base‖_F) と ``sigma_over_noise`` (σ_E ÷ σ1(N)) で出す。"""
    pt = decl.get("per_tensor") or {}
    rs_max = pt.get("residual_spectral_ratio_max")
    fr_max = pt.get("floor_ratio_max")
    rownorm = pt.get("floor_model", "projection") == "projection_rownorm"
    per, n_unb, worst = [], 0, None
    for r in rows:
        if r.get("status") != "analyzed" or not r.get("direction"):
            continue
        d = r["direction"]
        w = d.get("base_fro_norm")
        bounds = {}
        rsp = d.get("residual_spectral") or {}
        ns1 = (rsp.get("noise_sigma_top") or [None])[0]
        if rs_max is not None and ns1 and w:
            bounds["residual_spectral_ratio_max"] = rs_max * ns1 / w
        if fr_max is not None and w:
            if rownorm:
                rn = d.get("row_norm") or {}
                fl, fit = rn.get("floor_rel_rownorm"), rn.get("fit_residual_rownorm_rel")
            else:
                fl, fit = d.get("floor_rel"), d.get("fit_residual_rel")
            if fl is not None and fit is not None:
                bounds["floor_ratio_max"] = math.sqrt(max((fr_max * fl) ** 2 - fit ** 2, 0.0))
        if bounds:
            rule = min(bounds, key=lambda k: (bounds[k], k))
            v = bounds[rule]
            ent = {"tensor": r["tensor"], "status": "bounded", "binding_rule": rule,
                   "sigma_rel_w": v, "sigma_over_noise": (v * w / ns1) if ns1 else None,
                   "by_rule": bounds}
            if worst is None or v > worst[0]:
                worst = (v, r["tensor"])
        else:
            n_unb += 1
            ent = {"tensor": r["tensor"], "status": "unbounded", "binding_rule": None,
                   "sigma_rel_w": None, "sigma_over_noise": None, "by_rule": {}}
        per.append(ent)
    status = ("unbounded" if n_unb else "bounded") if per else "no_analyzed_tensor"
    return {"status": status,
            "label": "no rule bounds a rank-1 overlay" if status == "unbounded" else None,
            "n_tensors": len(per), "n_unbounded": n_unb,
            "max_sigma_rel_w": worst[0] if worst else None,
            "max_sigma_rel_w_tensor": worst[1] if worst else None,
            "rules_used": [k for k, v in (("residual_spectral_ratio_max", rs_max),
                                          ("floor_ratio_max", fr_max)) if v is not None],
            "definition": "largest sigma of a rank-1 component orthogonal to the residual that can "
                          "be added without changing the verdict, from residual_spectral_ratio_max "
                          "(r * sigma1(N)) and floor_ratio_max (Frobenius); relative to ||W_base||_F",
            "per_tensor": per}


def check(decl: dict | None, results: dict, partial: dict | None = None) -> dict:
    """shape 検査の results (diff / rows / cross_layer) を宣言と照合する。"""
    if not decl:
        return {"verdict": "not_judged", "declaration": None, "rules": [],
                "note": "no declaration; statistics only, no verdict",
                **no_declaration()}
    validate(decl)
    diff = results["diff"]
    rows = results["rows"]                       # 解析単位 (エキスパートごとの切り出しを含む)
    changed = results["changed"]                 # 変更テンソル (名前ごとに 1 件、役割つき)
    rules = []

    # キー集合: 宣言が無い項目は「許可しない」(fail 側の既定)。false の明示は既定の言い直し
    ks = decl.get("keyset") or {}
    c = diff["counts"]
    for key, cnt, label in (("allow_added", c["only_in_deriv"], "only_in_deriv"),
                            ("allow_removed", c["only_in_base"], "only_in_base"),
                            ("allow_dtype_change", c["dtype_diff"], "dtype_diff"),
                            ("allow_shape_change", c["shape_diff"], "shape_diff")):
        allowed = ks.get(key, False) is True
        fails = [] if allowed or cnt == 0 else [{"count": cnt, "kind": label}]
        rules.append(_rule(f"keyset.{key}", 1, fails, allowed,
                           "declared" if allowed else "default", STRUCTURAL,
                           restated=(key in ks and not allowed)))

    ch = decl.get("changed") or {}
    for key, field in (("modules", "module"), ("roles", "role"), ("towers", "tower")):
        if key in ch:
            allow = set(ch[key])
            fails = [{"tensor": t["tensor"], field: t["role"][field]}
                     for t in changed if t["role"][field] not in allow]
            rules.append(_rule(f"changed.{key}", len(changed), fails, sorted(allow),
                               kind=STRUCTURAL))
    if "layers" in ch:
        lo, hi = ch["layers"]
        fails = [{"tensor": t["tensor"], "layer": t["role"]["layer"]} for t in changed
                 if t["role"]["layer"] is None or not (lo <= t["role"]["layer"] <= hi)]
        rules.append(_rule("changed.layers", len(changed), fails, [lo, hi], kind=STRUCTURAL))
    # 変更範囲を何も宣言していなければ、すべての変更が「宣言した範囲の外」(明示の allow_any_scope で許可)
    if not any(k in ch for k in ("modules", "roles", "towers", "layers")):
        allowed = ch.get("allow_any_scope", False) is True
        fails = [] if allowed else [{"tensor": t["tensor"]} for t in changed]
        rules.append(_rule("changed.scope_declared", len(changed), fails,
                           "allow_any_scope" if allowed else "no scope declared",
                           "declared" if allowed else "default", STRUCTURAL,
                           restated=("allow_any_scope" in ch and not allowed)))
    if "count" in ch:
        n = len(changed)
        rules.append(_rule("changed.count", 1,
                           [] if n == ch["count"] else [{"count": n}], ch["count"],
                           kind=STRUCTURAL))
    if ch.get("all_layers_in_range") is True and "layers" in ch and "modules" in ch:
        lo, hi = ch["layers"]
        have = {(t["role"]["layer"], t["role"]["module"]) for t in changed}
        missing = [{"layer": L, "module": m} for L in range(lo, hi + 1)
                   for m in sorted(ch["modules"]) if (L, m) not in have]
        rules.append(_rule("changed.all_layers_in_range",
                           (hi - lo + 1) * len(ch["modules"]), missing, True, kind=STRUCTURAL))
    # 解析できなかった変更は既定で fail: dtype / 形の違い (未対応 dtype・知らない dtype を含む)、メモリの見張りか
    # 上限 (max_tensor_elements) で読まずに飛ばしたもの (UNANALYZED_STATUSES)
    skipped = [{"tensor": r["tensor"], "status": r.get("status")} for r in rows
               if r.get("status") in UNANALYZED_STATUSES]
    allowed = ch.get("allow_unanalyzed", False) is True
    rules.append(_rule("changed.unanalyzed", len(rows), [] if allowed else skipped,
                       allowed, "declared" if allowed else "default", STRUCTURAL,
                       restated=("allow_unanalyzed" in ch and not allowed)))

    pt = decl.get("per_tensor")
    if pt is not None:
        def unit_total(key, r):
            """妥当範囲の判定に使う単位ごとの総数 (rank99 / top1: 特異値の数、行ノルム: ‖ΔW‖_F)。"""
            s = r.get("spectral") or {}
            if key in ("rank99_max", "top1_energy_min"):
                return s.get("n_singular")
            if key == "row_norm_change_max":
                return s.get("delta_fro_norm")
            return None

        def num_rule(key, getter, cmp, label):
            if key not in pt:
                return
            fails, cov, vac = [], set(), {}
            for r in rows:
                v = getter(r)
                why = vacuous_reason(f"per_tensor.{key}", pt[key], unit_total(key, r))
                if why:
                    vac[r["parent"]] = why            # このテンソルには何も制約しない → 被覆に数えない
                elif v is not None:
                    cov.add(r["parent"])
                if v is None or not cmp(v, pt[key]):
                    fails.append({"tensor": r["tensor"], label: v})
            rules.append(_rule(f"per_tensor.{key}", len(rows), fails, pt[key], covers=cov,
                               vacuous=vac))

        sp = lambda r: r.get("spectral") or {}          # noqa: E731
        dr = lambda r: r.get("direction") or {}         # noqa: E731
        num_rule("rank99_max", lambda r: sp(r).get("rank99"), lambda v, t: v <= t, "rank99")
        num_rule("top1_energy_min", lambda r: sp(r).get("top1_energy"), lambda v, t: v >= t,
                 "top1_energy")
        if pt.get("floor_model", "projection") == "projection_rownorm":
            num_rule("floor_ratio_max",
                     lambda r: (dr(r).get("row_norm") or {}).get("floor_ratio_rownorm"),
                     lambda v, t: v <= t, "floor_ratio_rownorm")
        else:
            num_rule("floor_ratio_max", lambda r: dr(r).get("floor_ratio"), lambda v, t: v <= t,
                     "floor_ratio")

        def lowrank_ratio(r):
            d = dr(r)
            if not d.get("cumulative") or not d.get("floor_rel"):
                return None
            return d["cumulative"][-1]["svd_residual_rel"] / d["floor_rel"]

        num_rule("lowrank_floor_ratio_max", lowrank_ratio, lambda v, t: v <= t,
                 "lowrank_floor_ratio")
        num_rule("residual_spectral_ratio_max", lambda r: dr(r).get("residual_spectral_ratio"),
                 lambda v, t: v <= t, "residual_spectral_ratio")
        num_rule("row_norm_change_max",
                 lambda r: (dr(r).get("row_norm") or {}).get("deriv_vs_base_max_abs_change"),
                 lambda v, t: v <= t, "row_norm_change")
        rules += _comp_checks("per_tensor", rows, pt, lambda r: dr(r).get("components", [])[:1]
                              or [{}])

    pc = decl.get("per_component")
    if pc is not None:
        rules += _comp_checks("per_component", rows, pc,
                              lambda r: (r.get("direction") or {}).get("components", []) or [{}])

    cl = decl.get("cross_layer")
    if cl is not None and "abs_cos_min" in cl:
        th = cl["abs_cos_min"]
        why = vacuous_reason("cross_layer.abs_cos_min", th)
        fails, cov, vac = [], set(), {}
        parent_of = {r["tensor"]: r["parent"] for r in rows}
        for g in results["cross_layer"]["groups"]:
            if g.get("n_pairs", 0):
                for p in g.get("members") or ():
                    if why:
                        vac[parent_of.get(p, p)] = why
                    else:
                        cov.add(parent_of.get(p, p))
            if g.get("n_pairs", 0) and g["abs_cos_min"] < th:
                below = (g.get("n_pairs_below_threshold")
                         if g.get("threshold") == th else None)   # shape.py は宣言の閾値で数える
                fails.append({"group": g["group"], "abs_cos_min": g["abs_cos_min"],
                              "n_pairs_below": below, "worst_pairs": g["worst_pairs"][:3]})
        rules.append(_rule("cross_layer.abs_cos_min",
                           unique_pairs_checked(results["cross_layer"]["groups"]), fails, th,
                           covers=cov, vacuous=vac))

    units = sorted({t["tensor"] for t in changed})
    cov = coverage_from(units, rules, "changed tensor")
    strip_covers(rules)
    df = detection_floor(decl, rows)
    notes = []
    if df["n_unbounded"]:
        notes.append(f"this declaration has no bound on a rank-1 overlay for {df['n_unbounded']} of "
                     f"{df['n_tensors']} analyzed tensor(s) (detection_floor: unbounded; neither "
                     "residual_spectral_ratio_max nor floor_ratio_max gives a bound for them)")
    flat = {f"{sec}.{k}": v for sec in ("keyset", "changed") for k, v in (decl.get(sec) or {}).items()}
    verdict, info = finalize(decl, rules, _shape_undeclared(decl), coverage=cov, partial=partial,
                             notes=notes, relaxed=relaxed_defaults(flat, SHAPE_DEFAULTS))
    info["detection_floor"] = df
    return {"verdict": verdict,
            "declaration": {"name": decl.get("name"), "provenance": decl.get("provenance"),
                            "provenance_source": decl.get("provenance_source"),
                            "provenance_note": decl.get("provenance_note")},
            "rules": rules, **info}


_extend(sys.modules[__name__])
