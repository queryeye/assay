"""チュートリアル用: 派生のフォルダを複製し、safetensors の最後のテンソルのうしろに無害な 4,096 バイトを足す。

    python examples/tutorial/make_st_tail.py --src work/deriv_rank1 --out work/deriv_sttail

足すのは Windows 実行ファイルの先頭の 2 バイト (``MZ``) と 0 の詰め物だけ (実行できる中身は無い)。複製先の
``FETCH_MANIFEST.json`` は、足した後のファイルの大きさと sha256 で書き直す (配布元が記録ごと作り直した、という想定)。
標準ライブラリだけを使う。同じ入力なら同じバイト列になる。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys

TAIL = b"MZ" + b"\x00" * 4094


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="複製元の派生のフォルダ (make_derivatives.py の deriv_rank1)")
    ap.add_argument("--out", required=True, help="書き出すフォルダ (あれば作り直す)")
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    names = sorted(fn for fn in os.listdir(a.src)
                   if fn != "FETCH_MANIFEST.json" and os.path.isfile(os.path.join(a.src, fn))
                   and not os.path.islink(os.path.join(a.src, fn)))
    for fn in names:
        shutil.copyfile(os.path.join(a.src, fn), os.path.join(a.out, fn))
    target = os.path.join(a.out, "model.safetensors")
    with open(target, "ab") as fh:
        fh.write(TAIL)
    files = [{"path": fn, "size": os.path.getsize(os.path.join(a.out, fn)),
              "sha256": sha256_file(os.path.join(a.out, fn))} for fn in names]
    with open(os.path.join(a.out, "FETCH_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump({"repo": "local/deriv_sttail", "revision": "local",
                   "fetched_by": "examples/tutorial/make_st_tail.py", "files": files},
                  fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    print(f"{target} の末尾に {len(TAIL)} バイトを足した")
    return 0


if __name__ == "__main__":
    sys.exit(main())
