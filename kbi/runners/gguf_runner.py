"""GGUF バックエンド: llama-cpp-python (任意依存。CPU ビルドで足りる)。

- ``logits_all=True`` で全位置の logits を取り、``Llama.scores`` (n_ctx × n_vocab、float32) から読む。
- greedy は ``reset`` → ``eval(prompt)`` → argmax → ``eval([tok])`` の繰り返し (KV キャッシュあり)。
  サンプラーは使わない (乱数・温度・繰り返し罰則が入らない)。
- teacher forcing の logits は ``reset`` → ``eval(全トークン)`` の一括実行。greedy の途中の logits とは
  計算の分け方が違うので最下位ビットが揺れうる (quantcross は自己整合の不一致数を記録する)。
- スレッド数を固定する (``n_threads`` = ``n_threads_batch``)。値はレポートの inputs に載せる。CPU の
  行列積はスレッドの分け方で和の順序が変わりうるので、スレッド数を変えた結果は別物として扱う。
- chat template・BOS・停止トークンは GGUF のメタデータから読み、描画は ``base.render_chat``。
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from .base import Backend, error_with_en, render_chat, template_sha256, DEFAULT_DATE_STRING

STOP_KEYS = ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id",
             "tokenizer.ggml.eom_token_id")


def file_sha256(path: str, bufsize: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# LLAMA_CPP_LIB_PATH (llama-cpp-python が自分のライブラリの代わりに読む共有ライブラリのフォルダ) のための下準備の結果。
# None = まだ試していない。試したら {"lib_path", "called", "detail"} (runinfo にだけ載せる。レポートには入れない)
_LIB_PATH_PREP: dict | None = None
_GGML_NAMES = ("libggml.so", "libggml.dylib", "ggml.dll")


def prepare_lib_path_backends() -> dict | None:
    """環境変数 ``LLAMA_CPP_LIB_PATH`` があるときだけ、llama_cpp を読む前に、そのフォルダの libggml の
    ``ggml_backend_load_all_from_path(フォルダ)`` を 1 度だけ呼ぶ (計算の部品を別のモジュールとして持つビルドは、
    これを呼ばないと「no backends are loaded」で止まることがある)。関数・ライブラリが無い、呼べないときは黙って
    続ける (振る舞いは変えない)。環境変数が無ければ何もしない (None)。"""
    global _LIB_PATH_PREP
    d = os.environ.get("LLAMA_CPP_LIB_PATH")
    if not d:
        return None
    if _LIB_PATH_PREP is not None:
        return _LIB_PATH_PREP
    info = {"lib_path": d, "called": False, "detail": None}
    try:
        import ctypes
        lib = next((os.path.join(d, n) for n in _GGML_NAMES if os.path.isfile(os.path.join(d, n))), None)
        if lib is None:
            info["detail"] = "no libggml in LLAMA_CPP_LIB_PATH"
        else:
            g = ctypes.CDLL(lib)
            f = getattr(g, "ggml_backend_load_all_from_path", None)
            if f is None:
                info["detail"] = "libggml has no ggml_backend_load_all_from_path"
            else:
                f.argtypes = [ctypes.c_char_p]
                f.restype = None
                f(os.fsencode(d))
                info["called"] = True
    except Exception as e:                      # noqa: BLE001 - 下準備の失敗では止めない
        info["detail"] = f"{type(e).__name__}: {e}"
    _LIB_PATH_PREP = info
    return info


class LlamaCppBackend(Backend):
    name = "llama-cpp-python"

    def __init__(self, path: str, n_threads: int = 8, n_ctx: int = 1024, n_batch: int = 512,
                 seed: int = 0, extra_stop_ids=(), date_string: str = DEFAULT_DATE_STRING,
                 hash_file: bool = True):
        prepare_lib_path_backends()             # LLAMA_CPP_LIB_PATH があるときだけ (無ければ何もしない)
        import llama_cpp
        from ..core.io_gguf import GGUFIndex
        self._llama_cpp = llama_cpp
        self.path = os.path.abspath(path)
        self.n_threads, self.n_ctx, self.n_batch, self.seed = n_threads, n_ctx, n_batch, seed
        self.date_string = date_string
        self.index = GGUFIndex.open(self.path)
        self.template = self.index.field("tokenizer.chat_template")
        toks = self.index.field("tokenizer.ggml.tokens") or []
        bos_id = self.index.field("tokenizer.ggml.bos_token_id")
        eos_id = self.index.field("tokenizer.ggml.eos_token_id")
        self.bos_token = toks[bos_id] if bos_id is not None and bos_id < len(toks) else ""
        self.eos_token = toks[eos_id] if eos_id is not None and eos_id < len(toks) else ""
        stops = {int(self.index.field(k)) for k in STOP_KEYS if self.index.field(k) is not None}
        stops |= {int(x) for x in extra_stop_ids}
        self._stop = sorted(stops)
        self.sha256 = file_sha256(self.path) if hash_file else None
        self.llm = llama_cpp.Llama(model_path=self.path, n_gpu_layers=0, n_ctx=n_ctx,
                                   n_batch=n_batch, n_ubatch=n_batch, n_threads=n_threads,
                                   n_threads_batch=n_threads, logits_all=True, seed=seed,
                                   verbose=False)
        self._nv = int(self.llm.n_vocab())

    # ---- Backend
    def encode_chat(self, messages: list) -> list:
        if not self.template:
            raise error_with_en(ValueError, f"{self.path}: GGUF に tokenizer.chat_template が無い",
                                f"{self.path}: the GGUF has no tokenizer.chat_template")
        text = render_chat(self.template, messages, self.bos_token, self.eos_token,
                           date_string=self.date_string)
        return [int(t) for t in self.llm.tokenize(text.encode("utf-8"), add_bos=False,
                                                  special=True)]

    def _check_len(self, n):
        if n > self.n_ctx:
            raise ValueError(f"sequence of {n} tokens exceeds n_ctx={self.n_ctx}")

    def greedy(self, tokens: list, max_new_tokens: int) -> list:
        self._check_len(len(tokens) + max_new_tokens)
        llm = self.llm
        llm.reset()
        llm.eval(list(tokens))
        out = []
        stop = set(self._stop)
        for _ in range(max_new_tokens):
            row = llm.scores[llm.n_tokens - 1]
            t = int(np.argmax(row))
            out.append(t)
            if t in stop:
                break
            llm.eval([t])
        return out

    def logits(self, tokens: list, start: int) -> np.ndarray:
        self._check_len(len(tokens))
        llm = self.llm
        llm.reset()
        llm.eval(list(tokens))
        return np.array(llm.scores[start:len(tokens)], dtype=np.float32, copy=True)

    def stop_ids(self) -> list:
        return list(self._stop)

    def vocab_size(self) -> int:
        return self._nv

    def decode(self, tokens: list) -> str:
        return self.llm.detokenize(list(tokens)).decode("utf-8", errors="replace")

    def describe(self) -> dict:
        d = self.index.describe()
        ft = d["metadata"].get("general.file_type")
        try:
            import gguf
            ft_name = gguf.LlamaFileType(int(ft)).name if ft is not None else None
        except Exception:
            ft_name = None
        return {"backend": self.name, "backend_version": self._llama_cpp.__version__,
                "model": {**d, "sha256": self.sha256},
                "quant_type": {"file_type": ft, "file_type_name": ft_name,
                               "tensor_types": d["tensor_types"]},
                "device": "cpu", "n_threads": self.n_threads, "n_ctx": self.n_ctx,
                "n_batch": self.n_batch, "seed": self.seed, "logits_all": True,
                "logits_dtype": "float32 (llama.cpp output buffer)",
                "chat_template_sha256": template_sha256(self.template),
                "stop_ids": self._stop, "vocab_size": self._nv}

    def runinfo(self) -> dict:
        try:
            si = self._llama_cpp.llama_print_system_info().decode()
        except Exception:
            si = None
        out = {"llama_cpp_system_info": si}
        if _LIB_PATH_PREP is not None:          # LLAMA_CPP_LIB_PATH を使った実行だけ
            out["llama_cpp_lib_path"] = dict(_LIB_PATH_PREP)
        return out

    def close(self) -> None:
        try:
            self.llm.close()
        except Exception:
            pass
