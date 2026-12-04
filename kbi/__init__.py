"""kbi — knowledge-base inspector (派生 LLM 重みの悪性改変検査)。"""

__version__ = "0.1.0.dev0"

# 拡張モジュールの名前。このパッケージのフォルダにこの名前のモジュールのファイルがあれば、登録の仕組みを持つモジュール
# (cli・reporting・core.declare・core.json_schema) が読み込みの終わりに ``extend`` を呼び、拡張モジュールの
# ``extend(module)`` に自分を渡す (検査の単位・宣言の節・レポートのスキーマ・サブコマンドを足すため)。無ければ
# 何もしない (この配布物に含まれる検査だけが登録される)。
EXTENSION_MODULE = "_extensions"


def _has_extension() -> bool:
    """拡張モジュールのファイルがこのパッケージのフォルダにあるか (import はしない。パッケージの外の同名の
    モジュールは使わない)。"""
    import os
    return any(os.path.isfile(os.path.join(d, EXTENSION_MODULE + ".py")) for d in __path__)


def extend(module) -> None:
    """登録の仕組みを持つモジュールが、自分の定義を終えたあとに呼ぶ。拡張モジュールが無ければ何もしない。"""
    if not _has_extension():
        return
    import importlib
    importlib.import_module(f"{__name__}.{EXTENSION_MODULE}").extend(module)
