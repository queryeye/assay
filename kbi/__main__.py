"""``python -m kbi`` (``kbi`` コマンドと同じ)。"""
import sys

from .cli import main

sys.exit(main())
