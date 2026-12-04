import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def pytest_addoption(parser):
    parser.addoption("--run-realmodel", action="store_true", default=False,
                     help="実モデルを読む再現テスト (realmodel の印) を実行する")


def pytest_collection_modifyitems(config, items):
    run_real = config.getoption("--run-realmodel") or os.environ.get("KBI_RUN_REALMODEL") == "1"
    skip_real = pytest.mark.skip(reason="実モデルの再現テスト (--run-realmodel で有効化)")
    for item in items:
        if "realmodel" in item.keywords and not run_real:
            item.add_marker(skip_real)
