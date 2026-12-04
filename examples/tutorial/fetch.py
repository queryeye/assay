"""チュートリアルの原盤 (小型モデル) を Hugging Face から取得する (Python 標準ライブラリだけで動く)。

既定は HuggingFaceTB/SmolLM2-135M-Instruct (Apache-2.0、申請不要) を**コミットを固定して**取得する。
取得するのは次の許可リストのファイルだけ (safetensors の重み、JSON の設定、tokenizer、モデルカード)。
``training_args.bin`` などの pickle や ONNX は取得しない。

    python examples/tutorial/fetch.py --out work/base

- 重み (LFS のファイル) は Hugging Face の API が返す sha256 と照合し、違えば中断する。
- 取得記録 ``FETCH_MANIFEST.json`` (repo、revision、各ファイルの大きさと sha256) を書く。kbi files は
  これを「取得したファイルの一覧」として使う。
- 送る情報は URL と固定の User-Agent (``kbi-tutorial-fetch``) だけ。トークンや利用者の情報は送らない。
- 取得したファイルは**データとして書き込むだけ**で、読み込んで実行することはない。
- 接続は IPv4 のアドレスを先に試す (IPv6 の経路が通らない回線では、IPv6 を先に試すと接続のたびに十数秒待つ)。
  IPv6 のアドレスも候補に残るので、IPv6 だけの環境でも動く。OS の順のままにするなら ``--ip-order system``。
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
UA = "kbi-tutorial-fetch"
ENDPOINT = "https://huggingface.co"


def _prefer_ipv4() -> None:
    """名前解決の結果を IPv4 が先になるよう並べ替える (候補は減らさない。IPv4 が無ければ IPv6 を使う)。"""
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
    ap.add_argument("--out", required=True, help="保存先フォルダ (無ければ作る)")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION, help="コミット ID (既定は固定値)")
    ap.add_argument("--ip-order", choices=("ipv4-first", "system"), default="ipv4-first",
                    help="接続を試すアドレスの順 (既定は IPv4 を先に。system は OS の順のまま)")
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
        print(f"{a.repo} は申請が要るモデルです (gated)。チュートリアルには使えません。", file=sys.stderr)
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
            print(f"取得: {name}", file=sys.stderr, flush=True)
            _download(url, dst)
        sha = _sha256(dst)
        if lfs.get("sha256") and sha != lfs["sha256"]:
            print(f"{name}: sha256 が API の値と違います ({sha} != {lfs['sha256']})", file=sys.stderr)
            return 1
        files.append({"path": name, "size": os.path.getsize(dst), "sha256": sha})
    if not any(f["path"].endswith(".safetensors") for f in files):
        print("safetensors の重みがありません", file=sys.stderr)
        return 1
    man = {"repo": a.repo, "revision": a.revision, "license_in_model_card": lic,
           "fetched_by": "examples/tutorial/fetch.py", "files": files}
    with open(os.path.join(a.out, "FETCH_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(man, fh, ensure_ascii=False, indent=1, sort_keys=True)
        fh.write("\n")
    total = sum(f["size"] for f in files)
    print(f"完了: {len(files)} ファイル、{total / 1e6:.1f} MB、モデルカードのライセンス表記 {lic}、"
          f"{time.monotonic() - t0:.1f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
