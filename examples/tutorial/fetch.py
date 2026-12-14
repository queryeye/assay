"""Fetch the base (a small model) for the tutorial from Hugging Face (uses only the Python standard library).

By default this fetches HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0, no application needed) **at a pinned commit**.
Only the files on the allowlist below are fetched (safetensors weights, JSON configs, tokenizer, model card).
Pickle files such as ``training_args.bin`` and ONNX files are not fetched.

    python examples/tutorial/fetch.py --out work/base

- The weights (LFS files) are checked against the sha256 returned by the Hugging Face API; on a mismatch it stops.
- It writes the fetch manifest ``FETCH_MANIFEST.json`` (repo, revision, size and sha256 of each file). assay files
  uses it as "the list of fetched files".
- Only the URL and a fixed User-Agent (``assay-tutorial-fetch``) are sent. No token or user information is sent.
- Fetched files are **only written as data**; they are never loaded or run.
- IPv4 addresses are tried first (on connections where IPv6 routing does not work, trying IPv6 first can add a long
  wait to every connection). IPv6 addresses stay in the candidates, so it also works in IPv6-only environments.
  To keep the OS order, use ``--ip-order system``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import sys
import time
import urllib.parse
import urllib.request

DEFAULT_REPO = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"     # 2026-11-26 に確認した main のコミット
ALLOWED = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json",
           "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt",
           "README.md")
UA = "assay-tutorial-fetch"
ENDPOINT = "https://huggingface.co"


def _prefer_ipv4() -> None:
    """Sort name resolution results so that IPv4 comes first (no candidate is dropped; IPv6 is used if there is no IPv4)."""
    orig = socket.getaddrinfo

    def getaddrinfo(*args, **kw):
        return sorted(orig(*args, **kw), key=lambda ai: ai[0] != socket.AF_INET)

    socket.getaddrinfo = getaddrinfo


def _get(url: str, timeout: float = 60.0):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    return urllib.request.urlopen(req, timeout=timeout)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _download(url: str, dst: str) -> None:
    tmp = dst + ".part"
    with _get(url, timeout=300.0) as r, open(tmp, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)
    os.replace(tmp, dst)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder (created if missing)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face repository (default: %(default)s)")
    ap.add_argument("--revision", default=DEFAULT_REVISION, help="commit ID (default: the pinned commit)")
    ap.add_argument("--ip-order", choices=("ipv4-first", "system"), default="ipv4-first",
                    help="order in which addresses are tried (default: IPv4 first; system keeps the OS order)")
    a = ap.parse_args(argv)
    if a.ip_order == "ipv4-first":
        _prefer_ipv4()
    t0 = time.monotonic()
    os.makedirs(a.out, exist_ok=True)
    repo_q = urllib.parse.quote(a.repo, safe="/")
    with _get(f"{ENDPOINT}/api/models/{repo_q}/revision/{a.revision}?blobs=true") as r:
        info = json.load(r)
    lic = (info.get("cardData") or {}).get("license")
    if info.get("gated"):
        print(f"{a.repo} is a gated model (access must be requested). It cannot be used for the tutorial.", file=sys.stderr)
        return 2
    sib = {s["rfilename"]: s for s in info.get("siblings", [])}
    files = []
    for name in ALLOWED:
        if name not in sib:
            continue
        dst = os.path.join(a.out, name)
        url = f"{ENDPOINT}/{repo_q}/resolve/{a.revision}/{urllib.parse.quote(name)}"
        lfs = sib[name].get("lfs") or {}
        if not (os.path.exists(dst) and lfs.get("sha256") and _sha256(dst) == lfs["sha256"]):
            print(f"fetching: {name}", file=sys.stderr, flush=True)
            _download(url, dst)
        sha = _sha256(dst)
        if lfs.get("sha256") and sha != lfs["sha256"]:
            print(f"{name}: sha256 does not match the value from the API ({sha} != {lfs['sha256']})", file=sys.stderr)
            return 1
        files.append({"path": name, "size": os.path.getsize(dst), "sha256": sha})
    if not any(f["path"].endswith(".safetensors") for f in files):
        print("no safetensors weights were fetched", file=sys.stderr)
        return 1
    man = {"repo": a.repo, "revision": a.revision, "license_in_model_card": lic,
           "fetched_by": "examples/tutorial/fetch.py", "files": files}
    with open(os.path.join(a.out, "FETCH_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    total = sum(f["size"] for f in files)
    print(f"done: {len(files)} files, {total / 1e6:.1f} MB, license in the model card: {lic}, "
          f"{time.monotonic() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
