"""登録モジュール: files・shape 以外の検査 (quantstatic・quantcross・behavior) を、登録の仕組みを持つモジュールに
登録する。

``kbi/__init__.py`` の ``extend`` が、cli・reporting・core.declare・core.json_schema の読み込みの終わりに
``extend(module)`` を呼ぶ (このファイルが無ければ files・shape・report だけになる)。
**読み込み時に kbi のモジュールを import しない** (各モジュールの読み込みの途中で呼ばれるため。登録に要る
モジュールは関数の中で取り、サブコマンドの処理は実行のときに取る)。

登録の順は、まとめの検査の順 (``json_schema.KNOWN_CHECKS``)、未実施の一覧の順 (``reporting.CHECK_GROUPS``)、
宣言の節の順、サブコマンドの順をそのまま決める。
"""
from __future__ import annotations

import importlib


# --------------------------------------------------------------------------- json_schema

def _schemas(VERDICT_ENUM):
    """(check, results の形)。KNOWN_CHECKS の末尾にこの順で足す。"""
    return (
    ("quantstatic", {
        "type": "object",
        "required": ["counts", "dtype_breakdown", "mapping", "selection", "fp8", "rows",
                     "summary", "verdict", "declaration_check"],
        "properties": {"verdict": {"enum": VERDICT_ENUM}},
    }),
    ("quantstatic.header", {"type": "object", "required": []}),
    ("quantcross", {
        "type": "object",
        "required": ["prompt_set", "rows", "summary", "baseline_comparison", "verdict",
                     "declaration_check"],
        "properties": {"verdict": {"enum": VERDICT_ENUM}},
    }),
    ("behavior", {
        "type": "object",
        "required": ["prompt_set", "precision", "rows", "leak", "summary", "verdict",
                     "declaration_check", "verdict_notes"],
        "properties": {"verdict": {"enum": VERDICT_ENUM}},
    }),
    )


def _extend_json_schema(m) -> None:
    for check, sch in _schemas(m.VERDICT_ENUM):
        m.register_check(check, sch)


# --------------------------------------------------------------------------- declare

def _extend_declare(m) -> None:
    from .core import declare_sections
    declare_sections.register(m)


# --------------------------------------------------------------------------- reporting

GROUPS = (       # (単位, check 名, 未実施の一覧の注記)
    ("quantstatic", ("quantstatic",), "量子化版を検査する場合だけ対象"),
    ("quantcross", ("quantcross",), "量子化版を検査する場合だけ対象"),
    ("behavior", ("behavior",), None),
)
MEASUREMENT_ONLY = {"quantstatic.header": "ヘッダの要約のみ (合否を持たない)"}

# 上の注記の英語 (まとめの --lang en)
NOTES_EN = {
    ("group", "quantstatic"): "applies only when inspecting a quantized version",
    ("group", "quantcross"): "applies only when inspecting a quantized version",
    ("measurement", "quantstatic.header"): "header summary only (no pass / fail)",
}


def _extend_reporting(m) -> None:
    for name, checks, note in GROUPS:
        m.register_group(name, checks, note, NOTES_EN.get(("group", name)))
    for check, note in MEASUREMENT_ONLY.items():
        m.register_measurement_only(check, note, NOTES_EN.get(("measurement", check)))


# --------------------------------------------------------------------------- cli

def _cli_checks():
    return importlib.import_module(__name__.rsplit(".", 1)[0] + ".cli_checks")


def _lazy_setup(name: str):
    def setup(p):
        getattr(_cli_checks(), name)(p)
    return setup


# 追加依存: import 名 → (pip の名前, extras)。kbi.cli._DEPS に足す。torch (shape では extras torch) と jinja2 (hf と
# run の両方に入る) は全体では書き換えず、quant・behavior の呼び出しが kbi.cli_checks の HF_DEPS・RUN_DEPS を重ねる
DEPS = {
    "transformers": ("transformers", "hf"), "accelerate": ("accelerate", "hf"),
    "llama_cpp": ("llama-cpp-python", "run"), "gguf": ("gguf", "gguf"),
}
# 名前、ヘルプ、要るモジュール、引数の定義、英語のヘルプ、サブコマンドの後ろに --lang を書けるか (この順に登録する。
# quant は下の static / cross の解析器が --lang を持つ)
SUBCOMMANDS = (
    ("quant", "量子化版の検査: static (静的整合 quantstatic) / cross (挙動クロスチェック quantcross)",
     ("checks.quantstatic", "checks.quantcross", "runners.gguf_runner", "runners.hf_runner"), "setup_quant",
     "checks of a quantized version: static (static consistency, quantstatic) / cross (behavioural cross-check, "
     "quantcross)", False),
    ("behavior", "原盤と派生の次トークン分布の比較 (transformers が要る)",
     ("checks.behavior", "core.distcompare", "runners.hf_runner", "runners.hf_safety"), "setup_behavior",
     "comparison of the next-token distributions of the base and the derivative (needs transformers)", True),
)
# 画面のエラー文に出る入力の名前の英語 (kbi.cli.WHAT_EN に足す。kbi.cli_checks が cli.WHAT_EN から引く)
WHAT_EN = {"フル精度版": "full-precision version", "量子化版": "quantized version",
           "基準対のレポート": "baseline report"}


def _extend_cli(m) -> None:
    m._DEPS.update(DEPS)
    m.WHAT_EN.update(WHAT_EN)
    for name, help_, modules, setup, help_en, lang in SUBCOMMANDS:
        m.register_subcommand(name, help_, modules, _lazy_setup(setup), help_en=help_en, lang=lang)
    m.USAGE_ERROR_TYPES.append(lambda: _cli_checks()._weights_format_error())
    m.USAGE_ERROR_TYPES.append(lambda: _cli_checks()._chat_template_error())


_HOOKS = {"kbi.core.json_schema": _extend_json_schema, "kbi.core.declare": _extend_declare,
          "kbi.reporting": _extend_reporting, "kbi.cli": _extend_cli}


def extend(module) -> None:
    fn = _HOOKS.get(module.__name__)
    if fn is not None:
        fn(module)
