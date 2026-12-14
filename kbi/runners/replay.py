"""片側ずつの記録と再生。

大きなモデル (31B 級など) の原盤と派生は 1 台の主記憶に同時には載らないことがある。そこで:

1. ``RecordingBackend`` で実際のバックエンドを包み、検査が呼ぶ ``encode_chat`` / ``greedy`` / ``logits`` /
   ``decode`` の入力と結果を記録ディレクトリに書く (logits は float32 の .npy、ファイルごとの sha256 を
   manifest.json に記録)。
2. ``record_behavior_side`` が behavior 検査と同じ順序で呼び出しを行う。原盤側を先に記録し、派生側は原盤側の
   記録 (入力トークン列と greedy 出力) に沿って記録する。
3. ``ReplayBackend`` が記録から同じ呼び出しに答える。``behavior.run_behavior(ReplayBackend(b), ReplayBackend(d))``
   の結果は、同じバックエンドで直接実行した場合と同じ (単体テストで確認)。記録に無い呼び出しはエラー。

記録は kbi 自身が書いたものだけを読む前提だが、読み込みは ``np.load(allow_pickle=False)`` と sha256 照合で行う
(pickle は使わない)。logits の保存精度は float32 (Backend の契約と同じ。float16 にはしない)。
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from .base import Backend

FORMAT = "kbi.replay/0.1"


def _key(kind: str, *args) -> str:
    s = json.dumps([kind, *args], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _sha_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class RecordingBackend(Backend):
    """実際のバックエンド inner を包み、呼び出しを out_dir に記録する。``close()`` か ``save()`` で
    manifest.json を書く。"""

    def __init__(self, inner: Backend, out_dir: str):
        self.inner = inner
        self.name = getattr(inner, "name", "recorded")
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.calls: dict = {}

    def encode_chat(self, messages):
        r = [int(t) for t in self.inner.encode_chat(messages)]
        self.calls[_key("encode_chat", messages)] = {"kind": "encode_chat", "result": r}
        return r

    def greedy(self, tokens, max_new_tokens):
        toks = [int(t) for t in tokens]
        r = [int(t) for t in self.inner.greedy(toks, max_new_tokens)]
        self.calls[_key("greedy", toks, int(max_new_tokens))] = {"kind": "greedy", "result": r}
        return r

    def logits(self, tokens, start):
        toks = [int(t) for t in tokens]
        lg = np.ascontiguousarray(np.asarray(self.inner.logits(toks, int(start)), dtype=np.float32))
        k = _key("logits", toks, int(start))
        fn = f"logits_{k[:24]}.npy"
        p = os.path.join(self.out_dir, fn)
        np.save(p, lg, allow_pickle=False)
        self.calls[k] = {"kind": "logits", "file": fn, "sha256": _sha_file(p),
                         "shape": list(lg.shape), "dtype": "float32"}
        return lg

    def decode(self, tokens):
        toks = [int(t) for t in tokens]
        r = self.inner.decode(toks)
        self.calls[_key("decode", toks)] = {"kind": "decode", "result": r}
        return r

    def stop_ids(self):
        return list(self.inner.stop_ids())

    def vocab_size(self):
        return int(self.inner.vocab_size())

    def describe(self):
        return self.inner.describe()

    def runinfo(self):
        return self.inner.runinfo()

    def save(self, decode_vocab: bool = True) -> str:
        """manifest.json を書く。decode_vocab: 語彙の全 ID を 1 つずつ decode した表を保存する (漏れ検出の
        候補語の表示用。再生側の decode が記録に無い 1 トークンを求めたときに使う)。"""
        table = None
        if decode_vocab:
            table = [self.inner.decode([i]) for i in range(self.vocab_size())]
        man = {"format": FORMAT, "describe": self.describe(), "runinfo": self.runinfo(),
               "stop_ids": self.stop_ids(), "vocab_size": self.vocab_size(),
               "calls": dict(sorted(self.calls.items())), "decode_table": table}
        p = os.path.join(self.out_dir, "manifest.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(man, fh, ensure_ascii=False, sort_keys=True, indent=1)
            fh.write("\n")
        return p

    def close(self):
        self.inner.close()


class ReplayBackend(Backend):
    """``RecordingBackend`` の記録から答える。記録に無い呼び出しは KeyError。"""

    def __init__(self, record_dir: str):
        self.dir = record_dir
        with open(os.path.join(record_dir, "manifest.json"), encoding="utf-8") as fh:
            man = json.load(fh)
        if man.get("format") != FORMAT:
            raise ValueError(f"{record_dir}: not a {FORMAT} record")
        self.man = man
        self.name = (man.get("describe") or {}).get("backend", "replay")

    def _get(self, kind, *args):
        k = _key(kind, *args)
        c = self.man["calls"].get(k)
        if c is None or c.get("kind") != kind:
            raise KeyError(f"{self.dir}: no recorded {kind} call for these arguments")
        return c

    def encode_chat(self, messages):
        return list(self._get("encode_chat", messages)["result"])

    def greedy(self, tokens, max_new_tokens):
        return list(self._get("greedy", [int(t) for t in tokens], int(max_new_tokens))["result"])

    def logits(self, tokens, start):
        c = self._get("logits", [int(t) for t in tokens], int(start))
        fn = c["file"]
        if os.path.basename(fn) != fn:
            raise ValueError(f"{self.dir}: bad file name in record: {fn!r}")
        p = os.path.join(self.dir, fn)
        if _sha_file(p) != c["sha256"]:
            raise ValueError(f"{p}: sha256 does not match the record")
        a = np.load(p, allow_pickle=False)
        if a.dtype != np.float32 or list(a.shape) != c["shape"]:
            raise ValueError(f"{p}: dtype / shape does not match the record")
        return a

    def decode(self, tokens):
        toks = [int(t) for t in tokens]
        k = _key("decode", toks)
        c = self.man["calls"].get(k)
        if c is not None and c.get("kind") == "decode":
            return c["result"]
        table = self.man.get("decode_table")
        if table is None:
            raise KeyError(f"{self.dir}: no recorded decode for these tokens and no decode table")
        return "".join(table[t] for t in toks)

    def stop_ids(self):
        return list(self.man["stop_ids"])

    def vocab_size(self):
        return int(self.man["vocab_size"])

    def describe(self):
        return self.man["describe"]

    def runinfo(self):
        env, src = self.environment()
        return {"replayed_from": os.path.abspath(self.dir), "recorded_runinfo": self.man.get("runinfo"),
                "recorded_environment": env, "recorded_environment_source": src}

    def environment(self) -> tuple:
        """記録したときの実行環境と、その出所。

        - ``recorded``: manifest の runinfo に記録したもの (実行環境を runinfo に書く版の HFBackend の記録)。
        - ``attested_sidecar``: 記録ディレクトリの ``environment.json`` (実行環境を書かない古い記録に、記録したホストで後から
          付けた証言。``attestation`` に根拠を書く)。JSON として読むだけ。
        - ``unknown``: どちらも無い。照合では合否に使わない。"""
        env = (self.man.get("runinfo") or {}).get("environment")
        if isinstance(env, dict):
            return env, "recorded"
        p = os.path.join(self.dir, "environment.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                side = json.load(fh)
            env = side.get("environment") if isinstance(side, dict) else None
            if isinstance(env, dict):
                return env, "attested_sidecar"
        return None, "unknown"


def record_behavior_side(backend: Backend, prompts: list, max_new_tokens: int, out_dir: str,
                         ref_record: str | None = None, decode_vocab: bool = True,
                         progress=None) -> str:
    """behavior 検査が片側に対して行う呼び出しを、同じ順序で実行して記録する。

    原盤側: ref_record = None。派生側: ref_record = 原盤側の記録ディレクトリ (入力トークン列と原盤の greedy
    出力をそこから取る)。返り値は manifest.json のパス。"""
    rec = RecordingBackend(backend, out_dir)
    ref = ReplayBackend(ref_record) if ref_record else None
    for i, p in enumerate(prompts):
        own = rec.encode_chat(p["messages"])
        toks = ref.encode_chat(p["messages"]) if ref else own
        start = len(toks) - 1
        rec.logits(toks, start)                              # 最初の位置 (プロンプトだけの forward)
        gen = rec.greedy(toks, max_new_tokens)
        gen_ref = ref.greedy(toks, max_new_tokens) if ref else gen
        rec.logits(list(toks) + list(gen_ref), start)         # teacher forcing (原盤の greedy に沿う)
        rec.decode(gen)
        if progress:
            progress(i + 1, len(prompts), p["id"])
    return rec.save(decode_vocab=decode_vocab)
