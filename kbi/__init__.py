"""kbi — knowledge-base inspector (派生 LLM 重みの悪性改変検査)。"""

__version__ = "0.2.0"

# 登録モジュールの名前 (この順に呼ぶ)。このパッケージのフォルダにこの名前のモジュールのファイルがあれば、登録の仕組みを
# 持つモジュール (cli・reporting・core.declare・core.json_schema) が読み込みの終わりに ``extend`` を呼び、各登録モジュールの
# ``extend(module)`` に自分を渡す (検査の単位・宣言の節・レポートのスキーマ・サブコマンドを足すため)。ファイルの無い
# 登録モジュールは飛ばす (この配布物に含まれる検査だけが登録される)。
#   _registry:   files・shape のほかに、この配布物に含める検査
#   _extensions: 任意の拡張 (無くてよい)
REGISTRY_MODULES = ("_registry", "_extensions")


def _present(name: str) -> bool:
    """登録モジュール ``name`` のファイルがこのパッケージのフォルダにあるか (import はしない。パッケージの外の同名の
    モジュールは使わない)。"""
    import os
    return any(os.path.isfile(os.path.join(d, name + ".py")) for d in __path__)


def extend(module) -> None:
    """登録の仕組みを持つモジュールが、自分の定義を終えたあとに呼ぶ。登録モジュールが無ければ何もしない。"""
    import importlib
    for name in REGISTRY_MODULES:
        if _present(name):
            importlib.import_module(f"{__name__}.{name}").extend(module)
