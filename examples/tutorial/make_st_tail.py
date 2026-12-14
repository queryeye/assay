"""Tutorial helper: copy a derivative folder and append 4,096 harmless bytes after the last tensor of the safetensors file.

    python examples/tutorial/make_st_tail.py --src work/deriv_rank1 --out work/deriv_sttail

The appended bytes are only the first 2 bytes of a Windows executable (``MZ``) and zero padding (there is nothing that
can run). The copy's ``FETCH_MANIFEST.json`` is rewritten with the size and sha256 of the files after the addition
(assuming the distributor regenerated the manifest as well). Uses only the standard library. The same input gives
the same bytes.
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
    ap.add_argument("--src", required=True, help="derivative folder to copy (deriv_rank1 from make_derivatives.py)")
    ap.add_argument("--out", required=True, help="output folder (recreated if it exists)")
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
    print(f"appended {len(TAIL)} bytes to the end of {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
