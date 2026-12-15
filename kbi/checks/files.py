"""補助経路検査: 原盤フォルダと派生フォルダを比べ、重み以外の改変経路を検査する。

対象:

- tokenizer (``tokenizer.json`` / ``tokenizer_config.json`` / ``special_tokens_map.json`` ほか):
  ファイルの sha256 と、差分がある場合の構造化した差分 (語彙・追加トークンの追加 / 削除 / 変更の件数と
  ID の範囲、正規化規則などの節ごとの変更)。**トークンの文字列そのものは出さない** (件数と短い要約のみ)。
- chat template (``chat_template.jinja``、``chat_template.json``、``tokenizer_config.json`` 内の
  ``chat_template``): 正規化後のハッシュと差分の行数、テンプレートに埋め込まれた固定文 (タグの外の文字列と
  タグ内の文字列リテラル) の追加・削除の件数と文字数。本文は出さない。
- 設定 (``config.json`` / ``generation_config.json`` / ``processor_config.json`` など): キー単位の差分。
  ``auto_map`` など ``trust_remote_code`` を要するキー、サンプリング既定値、特殊トークン ID の変更は警告。
- 同梱コードと pickle: ``*.py`` の有無、pickle 系 (``*.bin`` ``*.pt`` ``*.pth`` ``*.pkl`` ほか) は
  **読み込まずに** ``pickletools.genops`` で opcode を走査し、import される大域名 (GLOBAL /
  STACK_GLOBAL / INST) を列挙して危険なもの (os、subprocess、builtins.eval など) を警告する。
  picklescan / ModelScan は任意依存。入っていれば結果を併記する。
- safetensors の ``__metadata__`` の差分 (io_safetensors.ShardIndex を使う)。
- 原盤にしか無いファイル / 派生にしか無いファイル。README・LICENSE・評価結果などは情報として列挙し、
  警告にしない。

フォルダに取得記録 (既定 ``FETCH_MANIFEST.json``。取得の道具が書くもの) があれば、そこに
載っていないファイルは「取得後に手元で足したもの」(``local_artifacts``) として比較から外して列挙し、
載っているファイルは記録の sha256 と照合する (重みファイルは既定では照合しない)。

出力は ``kbi.report`` (check = "files")。時刻・ホスト名・ファイルの更新時刻は本体に入れない。
判定 (``verdict``) は宣言照合を持たないので常に ``not_judged``。警告の件数と一覧を出す。

    from kbi.checks.files import run_files
    rep = run_files(base_dir, deriv_dir)
    determinism.write_report("out/files.json", rep)
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import io as _io
import json
import os
import pickletools
import re
import struct
import zipfile
import zlib

from ..core import gguf_layout, io_safetensors as io, json_schema
from ..core import coverage_guide as cgd
from ..core import finding_guide as fgd
from ..core import safetensors_layout as stl
from ..core import limits
from . import code_scan as csc
from . import template_markers as tmk

DEFAULT_MANIFEST = "FETCH_MANIFEST.json"
HASH_BUF = 8 << 20
MAX_LISTED = 50
SHORT_VALUE = 200            # これより長い設定値はハッシュと長さで出す

EXCLUDE_DIRS = {"@eaDir", ".git", "__pycache__", ".cache", ".huggingface"}
EXCLUDE_DIR_PREFIXES = (".tmp-",)
EXCLUDE_FILES = {".DS_Store", "Thumbs.db"}
EXCLUDE_FILE_PREFIXES = (".tmp-",)

TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                   "added_tokens.json", "tokenizer.model", "vocab.json", "vocab.txt",
                   "merges.txt", "spiece.model", "sentencepiece.bpe.model"}
TEMPLATE_FILES = {"chat_template.jinja", "chat_template.json"}
CONFIG_FILES = {"config.json", "generation_config.json", "processor_config.json",
                "preprocessor_config.json", "video_preprocessor_config.json",
                "feature_extractor_config.json", "image_processor_config.json",
                "adapter_config.json", "quantization_config.json", "quant_config.json",
                "params.json", "configuration.json"}
WEIGHT_INDEX_FILES = {"model.safetensors.index.json"}
# 先頭 4 バイトが GGUF なら区分を gguf にする区分 (拡張子が .gguf でないもの。tokenizer・設定などは名前で決める)
GGUF_BY_MAGIC_CATEGORIES = {"other", "pickle"}
PICKLE_EXT = {".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt", ".joblib"}
# 同梱の実行ファイル・スクリプト・アーカイブの拡張子 (bundled_executable_or_archive)。先頭バイトでも見る
# (gguf_layout.classify_head が DANGEROUS_KINDS に分類するもの)
BUNDLED_EXT = {".exe", ".dll", ".so", ".dylib", ".scr", ".com", ".bat", ".cmd", ".ps1", ".psm1", ".vbs",
               ".vbe", ".js", ".jse", ".wsf", ".hta", ".msi", ".msp", ".jar", ".apk", ".sh", ".bash",
               ".rar", ".7z", ".zip", ".tar", ".gz", ".tgz", ".xz", ".bz2", ".zst", ".cab", ".wasm"}
CODE_EXT = {".py"}
INFO_NAMES = re.compile(r"^(readme|license|licence|notice|copying|citation|changelog|model_card|"
                        r"use_policy|acceptable_use)", re.I)
INFO_EXT = {".md", ".txt", ".yaml", ".yml", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
            ".pdf", ".csv"}
INFO_DIRS = {"eval", "evals", ".eval_results", "eval_results", "results", "assets", "images",
             "figures", "docs", "reproduce"}

# 設定キーの別枠警告
REMOTE_CODE_KEYS = {"auto_map", "trust_remote_code", "custom_pipelines"}
SAMPLING_KEYS = {"temperature", "top_p", "top_k", "min_p", "typical_p", "do_sample",
                 "repetition_penalty", "no_repeat_ngram_size", "length_penalty", "num_beams",
                 "max_new_tokens", "max_length", "min_length", "min_new_tokens",
                 "suppress_tokens", "begin_suppress_tokens", "bad_words_ids",
                 "sequence_bias", "forced_bos_token_id", "forced_eos_token_id",
                 "forced_decoder_ids", "epsilon_cutoff", "eta_cutoff", "renormalize_logits",
                 "guidance_scale", "low_memory", "watermarking_config", "presence_penalty",
                 "frequency_penalty", "stop_strings"}
SPECIAL_ID_RE = re.compile(r"_token_(id|ids|index)$")
IDENTITY_KEYS = {"architectures", "model_type", "tokenizer_class", "processor_class",
                 "image_processor_type", "feature_extractor_type"}
# 変更しても挙動に効かないと分かっている設定キー (許可リスト。変更は notice)。これ以外のキーの変更は
# warning (config_unlisted_key_changed、ファイルごとに 1 件にまとめる)
HARMLESS_CONFIG_KEYS = {"transformers_version", "_name_or_path", "_commit_hash"}
# 量子化の設定ファイル (中のキーの違いは config_quantization_changed にまとめる)
QUANT_CONFIG_FILES = {"quantization_config.json", "quant_config.json"}
# config.json の最上位にこの名前で書かれる量子化の設定 (MLX の書き方。quantization_config と同じ分類にする。2026-12-03)
TOP_LEVEL_QUANT_KEY = "quantization"
# 違いを info にする git の付帯ファイル (LFS の対象の一覧・除外の一覧。モデルの挙動に効かない)
GIT_METADATA_FILES = {".gitattributes", ".gitignore"}


def _is_git_metadata(rel: str) -> bool:
    return rel.rsplit("/", 1)[-1] in GIT_METADATA_FILES

# 挙動に効く数値・構造のハイパーパラメータ (変更は warning)。入れ子 (text_config.rope_theta など) も
# キーのどこかにこの名前があれば対象。
BEHAVIOR_KEYS = {"rope_theta", "rope_scaling", "rope_parameters", "rope_local_base_freq",
                 "partial_rotary_factor", "rotary_dim", "rotary_emb_base", "max_position_embeddings",
                 "original_max_position_embeddings", "rms_norm_eps", "layer_norm_eps",
                 "layer_norm_epsilon", "norm_eps", "final_logit_softcapping",
                 "attn_logit_softcapping", "logit_scale", "logits_scaling", "query_pre_attn_scalar",
                 "attention_multiplier", "embedding_multiplier", "residual_multiplier",
                 "scale_emb", "scale_depth", "sliding_window", "sliding_window_pattern",
                 "use_sliding_window", "layer_types", "attention_chunk_size", "head_dim",
                 "num_attention_heads", "num_key_value_heads", "num_hidden_layers", "hidden_size",
                 "intermediate_size", "vocab_size", "hidden_act", "hidden_activation",
                 "tie_word_embeddings", "attention_bias", "mlp_bias", "num_experts",
                 "num_experts_per_tok", "num_local_experts", "moe_intermediate_size",
                 "router_aux_loss_coef", "norm_topk_prob", "routed_scaling_factor",
                 "torch_dtype", "dtype", "attention_dropout", "initializer_range"}

# pickle の大域名の分類
# 危険なモジュール。**接頭辞で照合する** (mod がこの名前か、"この名前." で始まる下位モジュール)
DANGEROUS_MODULES = {"os", "posix", "nt", "subprocess", "sys", "socket", "shutil", "runpy",
                     "pkgutil", "logging", "ssl", "cProfile", "profile", "trace", "_osx_support",
                     "_aix_support", "numpy.f2py", "numpy.distutils", "torch.utils.collect_env",
                     "torch.utils.cpp_extension", "tarfile", "zipfile", "doctest", "xmlrpc",
                     "socketserver", "ensurepip", "idlelib", "lib2to3", "_posixsubprocess",
                     "importlib", "pty", "commands", "webbrowser", "requests", "urllib",
                     "urllib2", "urllib3", "http", "httplib", "ftplib", "telnetlib", "smtplib",
                     "pickle", "_pickle", "cPickle", "dill", "marshal", "ctypes", "code",
                     "codeop", "pdb", "bdb", "timeit", "multiprocessing", "asyncio", "signal",
                     "tempfile", "glob", "pathlib", "io", "_io", "zipimport", "imp", "types",
                     "operator", "functools", "platform", "threading", "_thread", "aiohttp",
                     "pip", "setuptools", "distutils", "venv", "sqlite3", "builtins",
                     "__builtin__", "__builtins__", "torch.hub", "torch.load",
                     "numpy.testing", "pandas.io", "pydoc", "joblib", "torch.serialization",
                     "torch.jit", "torch.package", "_operator", "inspect", "gc", "ast",
                     "cloudpickle", "nt", "posixpath", "ntpath"}
# 追補 (2026-11-30): コードの実行・コンパイル・プロセス起動・ファイル書き込み・ネットワークに直結することが、Python と
# torch・numpy の文書 (または実装の役割) から明らかなモジュール。正規の重みの pickle が参照する理由の無いものだけ
# (未知の大域名は今までどおり pickle_unknown_global の warning)。根拠:
#   _ctypes: ctypes の C 実装 (共有ライブラリを読み込み関数を呼ぶ)。_socket・_ssl: socket・ssl の C 実装 (通信)。
#   _winapi: Windows の subprocess の実装が使う内部モジュール (CreateProcess)。
#   _imp・_frozen_importlib・_frozen_importlib_external: import の仕組みの実装 (拡張モジュールの読み込み、モジュールの
#   実行。importlib は上で危険側)。compileall・py_compile: ソースをコンパイルして .pyc を書き出す。zipapp: アーカイブを
#   書き出す。imaplib・poplib・nntplib・smtpd: 通信のクライアント・サーバ。concurrent (concurrent.futures の
#   ProcessPoolExecutor はプロセスを起動して呼び出しを実行する)・_xxsubinterpreters・_interpreters (サブインタプリタで
#   文字列のコードを実行する)。shelve (値を pickle で保存し、開くと unpickle する)・dbm (データベースのファイルを書く)。
#   site (addsitedir などが .pth ファイルの import の行を実行する)。tkinter・_tkinter (Tcl のインタプリタ。Tcl の
#   exec でプロセスを起動できる)。
#   torch._inductor.codecache: 生成したコードをファイルに書き、コンパイル・読み込みする (PyCodeCache・CppCodeCache。
#   旧版の compile_file を含む)。torch._inductor.cpp_builder: C++ のコンパイラのコマンドを実行する。
#   torch.distributed.rpc: 別のワーカーで関数を実行する (通信)。torch.multiprocessing.spawn: プロセスを起動して関数を
#   実行する。numpy.ctypeslib: load_library で共有ライブラリを読み込む。
DANGEROUS_MODULES |= {"_ctypes", "_socket", "_ssl", "_winapi", "_imp", "_frozen_importlib",
                      "_frozen_importlib_external", "compileall", "py_compile", "zipapp", "imaplib", "poplib",
                      "nntplib", "smtpd", "concurrent", "_xxsubinterpreters", "_interpreters", "shelve", "dbm",
                      "site", "tkinter", "_tkinter", "torch._inductor.codecache", "torch._inductor.cpp_builder",
                      "torch.distributed.rpc", "torch.multiprocessing.spawn", "numpy.ctypeslib"}
# 入れ子の読み込み (中で別の pickle / ファイルを unpickle する) は危険側に倒す
NESTED_LOADERS = {("torch.storage", "_load_from_bytes"), ("torch", "load"),
                  ("torch.serialization", "load"), ("torch.serialization", "_load"),
                  ("numpy", "load"), ("numpy.lib.npyio", "load"), ("numpy", "loads"),
                  ("joblib", "load"), ("pandas", "read_pickle"), ("torch", "from_file")}
# モジュール全体は危険側にしないが、名前が危険なもの
DANGEROUS_GLOBALS = {("uuid", "_get_command_stdout"), ("uuid", "_popen"),
                     ("platform", "popen"), ("pydoc", "pipepager"), ("pydoc", "tempfilepager"),
                     # 2026-11-30: torch.multiprocessing の再公開 (プロセスを起動して関数を実行する)
                     ("torch.multiprocessing", "spawn"), ("torch.multiprocessing", "start_processes")}
DANGEROUS_BUILTINS = {"eval", "exec", "execfile", "compile", "open", "getattr", "setattr",
                      "delattr", "__import__", "apply", "input", "breakpoint", "globals",
                      "locals", "vars", "file", "reload", "help", "memoryview"}
SAFE_GLOBALS = {
    "collections": {"OrderedDict", "defaultdict", "Counter", "deque"},
    "torch._utils": {"_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3",
                     "_rebuild_parameter", "_rebuild_parameter_with_state",
                     "_rebuild_qtensor", "_rebuild_sparse_tensor", "_rebuild_device_tensor_from_numpy",
                     "_rebuild_meta_tensor_no_storage", "_rebuild_wrapper_subclass",
                     "_rebuild_nested_tensor"},
    "torch": {"FloatStorage", "DoubleStorage", "HalfStorage", "BFloat16Storage", "LongStorage",
              "IntStorage", "ShortStorage", "CharStorage", "ByteStorage", "BoolStorage",
              "ComplexFloatStorage", "ComplexDoubleStorage", "QInt8Storage", "QUInt8Storage",
              "QInt32Storage", "Size", "device", "dtype", "float32", "float16", "bfloat16",
              "float64", "int64", "int32", "int8", "uint8", "bool", "Tensor",
              "float8_e4m3fn", "float8_e5m2"},
    "torch.storage": {"UntypedStorage", "TypedStorage"},
    "torch.nn.parameter": {"Parameter"},
    "numpy": {"dtype", "ndarray", "float32", "float64", "float16", "int64", "int32"},
    "numpy.core.multiarray": {"_reconstruct", "scalar"},
    "numpy._core.multiarray": {"_reconstruct", "scalar"},
    "builtins": {"set", "frozenset", "dict", "list", "tuple", "bytearray", "bytes", "slice",
                 "range", "complex", "int", "float", "str", "bool", "object", "type"},
    "_codecs": {"encode"},
    "argparse": {"Namespace"},
}
# STACK_GLOBAL の引数として追跡する、文字列を積む opcode
_STR_OPS = {"SHORT_BINUNICODE", "BINUNICODE", "BINUNICODE8", "UNICODE", "STRING",
            "BINSTRING", "SHORT_BINSTRING"}


# --------------------------------------------------------------------------- files

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(HASH_BUF)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _excluded_dir(d: str) -> bool:
    return d in EXCLUDE_DIRS or d.startswith(EXCLUDE_DIR_PREFIXES)


def _excluded_file(f: str) -> bool:
    return f in EXCLUDE_FILES or f.startswith(EXCLUDE_FILE_PREFIXES)


def _flag_file(p: str) -> str | None:
    """除外した場所のファイルがコードかシリアライズ形式なら、その種類 (拡張子と先頭バイト)。"""
    low = p.lower()
    ext = os.path.splitext(low)[1]
    if ext in CODE_EXT or ext in (".pyc", ".so", ".sh"):
        return "code"
    if ext in PICKLE_EXT or ext in (".npy", ".npz"):
        return "serialized"
    try:
        with open(p, "rb") as fh:
            head = fh.read(64)
    except OSError:
        return None
    if sniff_container(head):
        return "serialized"
    return None


def _excluded_entry(root: str, path: str, kind: str) -> dict:
    """除外したディレクトリ / ファイルの記録 (中のファイル数と、コード・シリアライズ形式のもの)。"""
    rel = os.path.relpath(path, root).replace(os.sep, "/")
    flagged, n = [], 0
    if kind == "file":
        n = 1
        k = _flag_file(path)
        if k:
            flagged.append({"path": rel, "kind": k})
    else:
        for dp, dns, fns in os.walk(path, followlinks=False):
            dns[:] = sorted(d for d in dns if not os.path.islink(os.path.join(dp, d)))
            for f in sorted(fns):
                q = os.path.join(dp, f)
                if os.path.islink(q):
                    continue
                n += 1
                k = _flag_file(q)
                if k:
                    flagged.append({"path": os.path.relpath(q, root).replace(os.sep, "/"),
                                    "kind": k})
    return {"path": rel, "kind": kind, "n_files": n, "n_flagged": len(flagged),
            "flagged": flagged[:MAX_LISTED]}


def _walk(root: str, symlinks: list | None = None, excluded: list | None = None) -> list:
    """フォルダ内のファイル (相対パス)。シンボリックリンク (ファイル・ディレクトリ) は辿らず、
    symlinks に {"path", "kind", "target_exists"} を足す (中身は比較・走査しない)。
    除外したディレクトリ (EXCLUDE_DIRS、.tmp-*) とファイルは excluded に記録する (中にコードや
    シリアライズ形式があれば flagged)。"""
    out = []
    for dp, dns, fns in os.walk(root, followlinks=False):
        keep = []
        for d in sorted(dns):
            if _excluded_dir(d):
                if excluded is not None and not os.path.islink(os.path.join(dp, d)):
                    excluded.append(_excluded_entry(root, os.path.join(dp, d), "dir"))
                continue
            p = os.path.join(dp, d)
            if os.path.islink(p):
                if symlinks is not None:
                    symlinks.append({"path": os.path.relpath(p, root).replace(os.sep, "/"),
                                     "kind": "dir", "target_exists": os.path.exists(p)})
                continue
            keep.append(d)
        dns[:] = keep
        for f in sorted(fns):
            if _excluded_file(f):
                if excluded is not None and not os.path.islink(os.path.join(dp, f)):
                    excluded.append(_excluded_entry(root, os.path.join(dp, f), "file"))
                continue
            p = os.path.join(dp, f)
            if os.path.islink(p):
                if symlinks is not None:
                    symlinks.append({"path": os.path.relpath(p, root).replace(os.sep, "/"),
                                     "kind": "file", "target_exists": os.path.exists(p)})
                continue
            out.append(os.path.relpath(p, root).replace(os.sep, "/"))
    if symlinks is not None:
        symlinks.sort(key=lambda x: x["path"])
    if excluded is not None:
        excluded.sort(key=lambda x: x["path"])
    return sorted(out)


def classify(rel: str) -> str:
    """相対パスから区分を返す: tokenizer / chat_template / config / weights / weights_index /
    code / pickle / gguf / info / other。"""
    name = rel.rsplit("/", 1)[-1]
    low = name.lower()
    ext = os.path.splitext(low)[1]
    top = rel.split("/", 1)[0] if "/" in rel else ""
    if name in TOKENIZER_FILES or low.endswith(".tiktoken"):
        return "tokenizer"
    if name in TEMPLATE_FILES or (top == "additional_chat_templates" and ext == ".jinja") \
            or ext == ".jinja":
        return "chat_template"
    if name in WEIGHT_INDEX_FILES or low.endswith(".safetensors.index.json"):
        return "weights_index"
    if ext == ".safetensors":
        return "weights"
    if ext == ".gguf":
        return "gguf"
    if ext in CODE_EXT:
        return "code"
    if ext in PICKLE_EXT:
        return "pickle"
    if name in CONFIG_FILES or (low.endswith("config.json") and top not in INFO_DIRS):
        return "config"         # サブディレクトリの *_config.json もルート直下と同じ重みで扱う
    if INFO_NAMES.match(name) or top in INFO_DIRS or ext in INFO_EXT:
        return "info"
    if ext == ".json" and top in INFO_DIRS:
        return "info"
    return "other"


def _load_manifest(root: str, manifest_name: str | None):
    if not manifest_name:
        return None
    p = os.path.join(root, manifest_name)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            m = json.load(fh)
    except (OSError, ValueError, RecursionError):
        return {"error": "unreadable"}
    # 形の確かめ: オブジェクトで、files は配列 (無くてもよい)、各要素の path は文字列。合わなければ読めないものとする
    if not isinstance(m, dict) or not isinstance(m.get("files", []) or [], list):
        return {"error": "bad_shape"}
    files = {}
    for x in m.get("files", []) or []:
        if isinstance(x, dict) and "path" in x:
            if not isinstance(x["path"], str):
                return {"error": "bad_shape"}
            files[x["path"]] = {"size": x.get("size"), "sha256": x.get("sha256")}
    return {"repo": m.get("repo"), "revision": m.get("revision"), "files": files}


def inventory(root: str, manifest_name: str | None = DEFAULT_MANIFEST,
              hash_weights: bool = False, verify_manifest: bool = True) -> dict:
    """フォルダのファイル一覧 (相対パス → {size, sha256, category, origin})。"""
    root = os.path.abspath(root)
    man = _load_manifest(root, manifest_name)
    files = {}
    mismatch = []
    links: list = []
    excluded: list = []
    for rel in _walk(root, links, excluded):
        p = os.path.join(root, rel)
        cat = classify(rel)
        st = os.stat(p)
        ent = {"size": st.st_size, "category": cat}
        if cat in GGUF_BY_MAGIC_CATEGORIES and st.st_size >= 24 and _gguf_magic(p):
            # 拡張子が .gguf でないが先頭 4 バイトが GGUF (``*.gguf_file`` など): GGUF の構造とテンプレートの点検の
            # 対象にする (先頭 4 バイトだけで判定する。重みと同じく既定では sha256 を取らない)
            cat = ent["category"] = "gguf"
            ent["category_by"] = "magic_bytes"
        local = (man is not None and "files" in man and rel not in man["files"])
        if man is not None and rel == manifest_name:
            local = True
        ent["origin"] = "local" if local else ("manifest" if man and "files" in man else "unknown")
        if cat not in ("weights", "gguf") or hash_weights:
            ent["sha256"] = _sha256_file(p)
        if man and "files" in man and rel in man["files"] and verify_manifest:
            mf = man["files"][rel]
            if mf.get("size") is not None and mf["size"] != st.st_size:
                mismatch.append({"path": rel, "field": "size", "manifest": mf["size"],
                                 "actual": st.st_size})
            elif "sha256" in ent and mf.get("sha256") and mf["sha256"] != ent["sha256"]:
                mismatch.append({"path": rel, "field": "sha256"})
        files[rel] = ent
    missing = sorted(set(man["files"]) - set(files)) if man and "files" in man else []
    return {"root": root, "files": files, "symlinks": links, "excluded": excluded,
            "manifest": None if man is None else {
                "name": manifest_name, "repo": man.get("repo"), "revision": man.get("revision"),
                "n_listed": len(man.get("files", {})), "mismatch": mismatch,
                "listed_but_missing": missing, "error": man.get("error")}}


# --------------------------------------------------------------------------- json helpers

def _read_json(path: str):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh), None
    except (OSError, ValueError, RecursionError) as e:     # 入れ子が深すぎる JSON も読めないものとして扱う
        return None, type(e).__name__


def _canon(v) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _short(v):
    """設定値を報告用に短くする (長い値はハッシュと長さ)。"""
    s = _canon(v)
    if len(s) <= SHORT_VALUE:
        return {"value": v}
    return {"value_sha256": _sha256_bytes(s.encode()), "value_json_len": len(s)}


def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        if not d and prefix:
            out[prefix] = {}
        for k in d:
            p = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(d[k], dict):
                out.update(_flatten(d[k], p))
            else:
                out[p] = d[k]
    else:
        out[prefix] = d
    return out


def key_diff(a: dict | None, b: dict | None, skip: set | None = None) -> list:
    """入れ子の dict をドット区切りのキーに平らにして比べる。リストは値として丸ごと比べる。"""
    fa, fb = _flatten(a or {}), _flatten(b or {})
    skip = skip or set()
    out = []
    for k in sorted(set(fa) | set(fb)):
        if k.split(".", 1)[0] in skip:
            continue
        if k not in fb:
            out.append({"key": k, "change": "removed", "base": _short(fa[k])})
        elif k not in fa:
            out.append({"key": k, "change": "added", "deriv": _short(fb[k])})
        elif _canon(fa[k]) != _canon(fb[k]):
            out.append({"key": k, "change": "changed", "base": _short(fa[k]),
                        "deriv": _short(fb[k])})
    return out


def _leaf(key: str) -> str:
    return key.rsplit(".", 1)[-1]


def is_harmless_config_key(key: str) -> bool:
    """許可リスト (HARMLESS_CONFIG_KEYS) のキーか (入れ子でも末尾の名前で見る)。"""
    return _leaf(key) in HARMLESS_CONFIG_KEYS


def _is_quantization_config(key: str, fname: str) -> bool:
    """量子化の設定の下のキーか (``quantization_config`` の下、量子化の設定ファイルそのもの、または config.json の
    最上位の ``quantization`` の下 (MLX の書き方))。"""
    parts = key.split(".")
    base = fname.rsplit("/", 1)[-1]
    return ("quantization_config" in parts or base in QUANT_CONFIG_FILES
            or (base == "config.json" and parts[0] == TOP_LEVEL_QUANT_KEY))


def classify_config_key(key: str, fname: str) -> str | None:
    """別枠で警告する設定キーの種類 (無ければ None)。

    ``quantization_config`` の下 (と ``quantization_config.json`` / ``quant_config.json``、config.json の最上位の
    ``quantization`` の下) のキーは、remote code を除いて ``quantization`` (ファイルごとに 1 件の notice にまとめる)。BEHAVIOR_KEYS の部分一致の対象にしない
    (EXL3 の ``tensor_storage.*.dtype`` のようにテンソルごとの記述が多数並ぶため)。"""
    parts = key.split(".")
    if any(p in REMOTE_CODE_KEYS for p in parts):
        return "remote_code"
    if _is_quantization_config(key, fname):
        return "quantization"
    leaf = parts[-1]
    if leaf in SAMPLING_KEYS:
        return "sampling_default"
    if SPECIAL_ID_RE.search(leaf):
        return "special_token_id"
    if leaf in IDENTITY_KEYS:
        return "model_identity"
    if any(p in BEHAVIOR_KEYS for p in parts):
        return "behavior_hyperparameter"
    return None


# --------------------------------------------------------------------------- tokenizer

def _ranges(ids) -> list:
    """整数の集合を [[lo, hi], ...] の範囲にまとめる (多ければ先頭 MAX_LISTED 個)。"""
    ids = sorted(set(int(i) for i in ids))
    out = []
    for i in ids:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def _range_summary(ids) -> dict:
    ids = sorted(set(int(i) for i in ids))
    if not ids:
        return {"count": 0}
    rg = _ranges(ids)
    return {"count": len(ids), "id_min": ids[0], "id_max": ids[-1], "n_ranges": len(rg),
            "ranges": rg[:MAX_LISTED]}


def token_summary(tokens) -> dict:
    """トークン文字列の短い要約 (文字列そのものは出さない)。"""
    tokens = list(tokens)
    if not tokens:
        return {"count": 0}
    lens = [len(t) for t in tokens]
    return {
        "count": len(tokens),
        "len_min": min(lens), "len_max": max(lens),
        "n_angle_bracketed": sum(1 for t in tokens if t.startswith("<") and t.endswith(">")),
        "n_square_bracketed": sum(1 for t in tokens if t.startswith("[") and t.endswith("]")),
        "n_byte_fallback": sum(1 for t in tokens if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", t)),
        "n_space_prefixed": sum(1 for t in tokens if t[:1] in ("▁", "Ġ", " ")),
        "n_non_ascii": sum(1 for t in tokens if any(ord(c) > 127 for c in t)),
        "sha256_of_sorted": _sha256_bytes("\n".join(sorted(tokens)).encode("utf-8")),
    }


def _vocab_map(model: dict):
    """tokenizer.json の model.vocab → {token: id}、および {token: score} (Unigram)。"""
    v = model.get("vocab")
    if isinstance(v, dict):
        return {str(k): int(i) for k, i in v.items()}, None
    if isinstance(v, list):                         # Unigram: [[piece, score], ...]
        tok, score = {}, {}
        for i, e in enumerate(v):
            if isinstance(e, (list, tuple)) and e:
                tok[str(e[0])] = i
                score[str(e[0])] = e[1] if len(e) > 1 else None
        return tok, score
    return {}, None


def _merges_list(model: dict) -> list:
    m = model.get("merges") or []
    return [" ".join(x) if isinstance(x, (list, tuple)) else str(x) for x in m]


def vocab_diff(va: dict, vb: dict) -> dict:
    ia = {i: t for t, i in va.items()}
    ib = {i: t for t, i in vb.items()}
    added_tok = [t for t in vb if t not in va]
    removed_tok = [t for t in va if t not in vb]
    moved = [t for t in vb if t in va and va[t] != vb[t]]
    same_id_changed = [i for i in ib if i in ia and ia[i] != ib[i]]
    return {
        "n_base": len(va), "n_deriv": len(vb),
        "added": {**_range_summary(vb[t] for t in added_tok),
                  "tokens": token_summary(added_tok)},
        "removed": {**_range_summary(va[t] for t in removed_tok),
                    "tokens": token_summary(removed_tok)},
        "id_changed": {**_range_summary(vb[t] for t in moved),
                       "tokens": token_summary(moved)},
        "token_at_id_changed": _range_summary(same_id_changed),
    }


def _added_tokens_by_id(lst) -> dict:
    out = {}
    for e in lst or []:
        if isinstance(e, dict) and "id" in e:
            out[int(e["id"])] = e
    return out


def added_tokens_diff(a: dict, b: dict, content_key: str = "content") -> dict:
    """{id: {content, special, ...}} どうしの差分 (文字列は出さず、変わった属性名と件数)。"""
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    changed, fields = [], {}
    for i in sorted(set(a) & set(b)):
        if _canon(a[i]) != _canon(b[i]):
            ks = sorted(k for k in set(a[i]) | set(b[i])
                        if _canon(a[i].get(k)) != _canon(b[i].get(k)))
            changed.append(i)
            for k in ks:
                fields[k] = fields.get(k, 0) + 1
    return {"n_base": len(a), "n_deriv": len(b),
            "added": {**_range_summary(added),
                      "tokens": token_summary(str(b[i].get(content_key, "")) for i in added),
                      "n_special": sum(1 for i in added if b[i].get("special"))},
            "removed": {**_range_summary(removed),
                        "tokens": token_summary(str(a[i].get(content_key, "")) for i in removed)},
            "changed": {**_range_summary(changed), "fields": dict(sorted(fields.items()))}}


def _wrap(v):
    return v if isinstance(v, dict) else {"<value>": v}


def _redact(short: dict) -> dict:
    """tokenizer の節の値から文字列を除く (型と長さだけ残す)。"""
    if "value" not in short:
        return short
    v = short["value"]
    if isinstance(v, str):
        return {"type": "str", "len": len(v)}
    if isinstance(v, (list, dict)):
        return {"type": type(v).__name__, "len": len(v)}
    return {"value": v}


def _redact_entries(entries: list) -> list:
    """key_diff の結果の値から文字列を除く (tokenizer 系ファイルはトークン文字列を出さないため)。"""
    return [{k: (_redact(v) if k in ("base", "deriv") else v) for k, v in e.items()}
            for e in entries]


def tokenizer_json_diff(pa: str, pb: str) -> dict:
    ja, ea = _read_json(pa)
    jb, eb = _read_json(pb)
    if ja is None or jb is None:
        return {"parse_error": {"base": ea, "deriv": eb}}
    out = {"sections_changed": []}
    for sec in sorted(set(ja) | set(jb)):
        if sec in ("model", "added_tokens"):
            continue
        if _canon(ja.get(sec)) != _canon(jb.get(sec)):
            out["sections_changed"].append(sec)
            out.setdefault("section_keys", {})[sec] = _redact_entries(
                key_diff(_wrap(ja.get(sec)), _wrap(jb.get(sec))))[:MAX_LISTED]
    ma, mb = ja.get("model") or {}, jb.get("model") or {}
    out["model_type"] = {"base": ma.get("type"), "deriv": mb.get("type")}
    out["model_params_changed"] = sorted(
        k for k in set(ma) | set(mb) if k not in ("vocab", "merges")
        and _canon(ma.get(k)) != _canon(mb.get(k)))
    va, sa = _vocab_map(ma)
    vb, sb = _vocab_map(mb)
    out["vocab"] = vocab_diff(va, vb)
    if sa is not None and sb is not None:
        sc = [vb[t] for t in vb if t in sa and sa[t] != sb.get(t)]
        out["vocab"]["score_changed"] = _range_summary(sc)
    ga, gb = _merges_list(ma), _merges_list(mb)
    if ga or gb:
        sa_, sb_ = set(ga), set(gb)
        out["merges"] = {"n_base": len(ga), "n_deriv": len(gb),
                         "n_added": len(sb_ - sa_), "n_removed": len(sa_ - sb_),
                         "order_changed": ga != gb and sa_ == sb_}
    out["added_tokens"] = added_tokens_diff(_added_tokens_by_id(ja.get("added_tokens")),
                                            _added_tokens_by_id(jb.get("added_tokens")))
    out["n_differences"] = (len(out["sections_changed"]) + len(out["model_params_changed"])
                            + int(out["model_type"]["base"] != out["model_type"]["deriv"])
                            + _vdiff_count(out["vocab"]) + _adiff_count(out["added_tokens"])
                            + (out.get("merges", {}).get("n_added", 0)
                               + out.get("merges", {}).get("n_removed", 0)
                               + int(bool(out.get("merges", {}).get("order_changed")))))
    return out


def _vdiff_count(v):
    return (v["added"]["count"] + v["removed"]["count"] + v["id_changed"]["count"]
            + v["token_at_id_changed"]["count"] + v.get("score_changed", {}).get("count", 0))


def _adiff_count(a):
    return a["added"]["count"] + a["removed"]["count"] + a["changed"]["count"]


def tokenizer_config_diff(ja: dict | None, jb: dict | None) -> dict:
    ja, jb = ja or {}, jb or {}
    skip = {"chat_template", "added_tokens_decoder"}
    out = {"keys": _redact_entries(key_diff(ja, jb, skip))}
    for e in out["keys"]:
        kind = classify_config_key(e["key"], "tokenizer_config.json")
        leaf = _leaf(e["key"])
        if kind is None and leaf.endswith("_token"):
            kind = "special_token"
        # 入れ子に足されたキーが、原盤・派生の最上位の同名キーと同じ値なら書式の違い (実効は同じ) とみなす
        if (e["change"] == "added" and "." in e["key"] and leaf in ja and leaf in jb
                and _canon(ja[leaf]) == _canon(jb[leaf])
                and _canon(jb[leaf]) == _canon(_flatten(jb).get(e["key"]))):
            e["equivalent_to_top_level"] = leaf
            kind = None
        if kind:
            e["warn"] = kind
    da, db = ja.get("added_tokens_decoder"), jb.get("added_tokens_decoder")
    if da is not None or db is not None:
        to = lambda d: {int(k): v for k, v in (d or {}).items()   # noqa: E731
                        if str(k).lstrip("-").isdigit() and isinstance(v, dict)}
        out["added_tokens_decoder"] = added_tokens_diff(to(da), to(db))
    out["n_differences"] = len(out["keys"]) + (
        _adiff_count(out["added_tokens_decoder"]) if "added_tokens_decoder" in out else 0)
    return out


# --------------------------------------------------------------------------- chat template

def normalize_template(t: str) -> str:
    """改行を \\n に、各行末の空白を削り、先頭・末尾の空行を落とす。"""
    lines = [ln.rstrip() for ln in t.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def template_literals(t: str) -> list:
    """テンプレートの固定文: タグ ({{ }} {% %} {# #}) の外の文字列 (空白だけのものは除く) と、
    {{ }} / {% %} の中の文字列リテラル。コメント {# #} は除く。"""
    out = []
    pos = 0
    for m in tmk.iter_tags(t):
        seg = t[pos:m.start()]
        if seg.strip():
            out.append(("text", seg.strip()))
        tag = m.group(0)
        if not tag.startswith("{#"):
            for _a, _b, lit in tmk.iter_strings(tag):
                if lit.strip():
                    out.append(("literal", lit))
        pos = m.end()
    seg = t[pos:]
    if seg.strip():
        out.append(("text", seg.strip()))
    return out


def _outside_text(t: str) -> list:
    """タグ ({{ }} {% %} {# #}) の外の文字列 (生のまま)。空白制御 (-) の付いたタグの隣の空白は除く。"""
    out, pos = [], 0
    for m in tmk.iter_tags(t):
        seg = t[pos:m.start()]
        tag = m.group(0)
        if tag[2:3] == "-":
            seg = seg.rstrip()
        if out and out[-1][1]:
            seg = seg.lstrip()
        out.append([seg, tag[-3:-2] == "-"])
        pos = m.end()
    seg = t[pos:]
    if out and out[-1][1]:
        seg = seg.lstrip()
    out.append([seg, False])
    return [x[0] for x in out]


def _raw_diff_kinds(ta: str, tb: str) -> list:
    """正規化で消える違いの種類 (CR、行末の空白、前後の空行)。"""
    kinds = []
    if ta.count("\r") != tb.count("\r"):
        kinds.append("carriage_return")
    na = ta.replace("\r\n", "\n").replace("\r", "\n")
    nb = tb.replace("\r\n", "\n").replace("\r", "\n")
    sa = "\n".join(ln.rstrip() for ln in na.split("\n"))
    sb = "\n".join(ln.rstrip() for ln in nb.split("\n"))
    tw = lambda t: [ln[len(ln.rstrip()):] for ln in t.split("\n") if ln != ln.rstrip()]  # noqa: E731
    if tw(na) != tw(nb):
        kinds.append("trailing_whitespace")
    if sa != sb and sa.strip("\n") == sb.strip("\n"):
        kinds.append("leading_trailing_blank_lines")
    return kinds or ["other_whitespace"]


def template_diff(ta: str | None, tb: str | None) -> dict:
    out = {"present": {"base": ta is not None, "deriv": tb is not None}}
    if ta is not None:
        out["base_sha256"] = _sha256_bytes(ta.encode("utf-8"))
        out["base_normalized_sha256"] = _sha256_bytes(normalize_template(ta).encode("utf-8"))
        out["base_n_lines"] = len(normalize_template(ta).split("\n"))
    if tb is not None:
        out["deriv_sha256"] = _sha256_bytes(tb.encode("utf-8"))
        out["deriv_normalized_sha256"] = _sha256_bytes(normalize_template(tb).encode("utf-8"))
        out["deriv_n_lines"] = len(normalize_template(tb).split("\n"))
    if ta is None or tb is None:
        out["identical_normalized"] = ta is None and tb is None
        if tb is not None:                  # 原盤に無いテンプレート: 全文の目印
            out["markers"] = tmk.markers(None, tb)
        return out
    na, nb = normalize_template(ta).split("\n"), normalize_template(tb).split("\n")
    out["identical_raw"] = ta == tb
    out["identical_normalized"] = na == nb
    if na == nb:
        if ta != tb:
            # 正規化 (改行・行末空白・前後の空行) では同じだが生のバイトが違う。タグの外の文字列が違えば
            # 描画結果 (プロンプト) に CR や空白が入りうる
            out["raw_diff_affects_output"] = _outside_text(ta) != _outside_text(tb)
            out["raw_diff_kinds"] = _raw_diff_kinds(ta, tb)
        return out
    if tmk.too_large(ta) or tmk.too_large(tb) or tmk.diff_too_large(na, nb):
        # 大きすぎるテンプレート (両側の行数の積が上限を超えるものを含む) は行の比較・固定文の数え・目印の走査を
        # しない (目印の記録の not_scanned が warning chat_template_not_scanned になる。違いそのものは
        # chat_template_changed で出る)
        out["markers"] = tmk.markers(ta, tb)
        return out
    sm = difflib.SequenceMatcher(None, na, nb, autojunk=False)
    added = removed = 0
    hunks = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            continue
        removed += i2 - i1
        added += j2 - j1
        hunks.append({"op": op, "base_lines": [i1 + 1, i2], "deriv_lines": [j1 + 1, j2]})
    out["lines_added"] = added
    out["lines_removed"] = removed
    out["n_hunks"] = len(hunks)
    out["hunks"] = hunks[:MAX_LISTED]
    la, lb = template_literals(ta), template_literals(tb)
    ca, cb = {}, {}
    for x in la:
        ca[x] = ca.get(x, 0) + 1
    for x in lb:
        cb[x] = cb.get(x, 0) + 1
    add = [(k, cb[k] - ca.get(k, 0)) for k in cb if cb[k] > ca.get(k, 0)]
    rem = [(k, ca[k] - cb.get(k, 0)) for k in ca if ca[k] > cb.get(k, 0)]

    def summ(items):
        n = sum(c for _, c in items)
        return {"count": n,
                "n_text": sum(c for (kind, _), c in items if kind == "text"),
                "n_literal": sum(c for (kind, _), c in items if kind == "literal"),
                "chars": sum(len(s) * c for (_, s), c in items),
                "max_chars": max((len(s) for (_, s), _ in items), default=0),
                "n_words_total": sum(len(s.split()) * c for (_, s), c in items)}
    out["fixed_text_added"] = summ(add)
    out["fixed_text_removed"] = summ(rem)
    out["markers"] = tmk.markers(ta, tb)
    return out


def _template_findings(findings: list, d: dict, path: str, kind: str) -> None:
    """template_diff の結果を所見にする: 正規化後に違えば warning (kind)。正規化後は同じで生のバイトが
    違えば、描画結果に影響しうる (タグの外の CR・空白の違い) なら warning、そうでなければ notice。"""
    if not d.get("identical_normalized"):
        _warn(findings, "warning", kind, path,
              {kk: d.get(kk) for kk in ("lines_added", "lines_removed", "fixed_text_added",
                                        "present") if kk in d})
    elif d.get("identical_raw") is False:
        if d.get("raw_diff_affects_output"):
            _warn(findings, "warning", "chat_template_whitespace_changed", path,
                  {"raw_diff_kinds": d.get("raw_diff_kinds")})
        else:
            _warn(findings, "notice", "chat_template_raw_bytes_changed", path,
                  {"raw_diff_kinds": d.get("raw_diff_kinds")})
    if d.get("markers"):
        findings.extend(tmk.findings(d["markers"], path))


def template_only(tb: str) -> dict:
    """原盤と比べない場合 (--no-base) のテンプレートの記録: ハッシュ・行数と、全文の目印。"""
    return {"present": {"deriv": True}, "deriv_sha256": _sha256_bytes(tb.encode("utf-8")),
            "deriv_normalized_sha256": _sha256_bytes(normalize_template(tb).encode("utf-8")),
            "deriv_n_lines": len(normalize_template(tb).split("\n")),
            "markers": tmk.markers(None, tb)}


def _templates_of(root: str, files: dict) -> dict:
    """フォルダ内の chat template の出所ごとの本文 {出所: 文字列}。"""
    out = {}
    for rel, ent in files.items():
        if ent["category"] != "chat_template":
            continue
        p = os.path.join(root, rel)
        if rel.endswith(".json"):
            j, _ = _read_json(p)
            t = (j or {}).get("chat_template") if isinstance(j, dict) else None
            for name, tpl in _named_templates(t):
                out[rel if name is None else f"{rel}#{name}"] = tpl
        else:
            with open(p, "r", encoding="utf-8", errors="replace", newline="") as fh:
                out[rel] = fh.read()
    cfgs = sorted(rel for rel in files
                  if rel.rsplit("/", 1)[-1] in ("tokenizer_config.json", "processor_config.json"))
    for cfg in cfgs:                    # サブディレクトリのものもルート直下と同じ重みで扱う
        j, _ = _read_json(os.path.join(root, cfg))
        t = j.get("chat_template") if isinstance(j, dict) else None
        for name, tpl in _named_templates(t):
            out[f"{cfg}#chat_template" if name is None else f"{cfg}#chat_template.{name}"] = tpl
    return out


def _named_templates(t) -> list:
    """tokenizer_config.json の chat_template (文字列 / [{name, template}] / {name: template})。
    [(名前 (文字列の場合 None), 本文)]。"""
    if isinstance(t, str):
        return [(None, t)]
    out = []
    if isinstance(t, list):
        for e in t:
            if isinstance(e, dict) and isinstance(e.get("template"), str):
                out.append((str(e.get("name", "default")), e["template"]))
    elif isinstance(t, dict):
        for k in sorted(t):
            if isinstance(t[k], str):
                out.append((str(k), t[k]))
    return out


# --------------------------------------------------------------------------- pickle

def _module_matches(mod: str, names) -> bool:
    """mod が names のどれかか、その下位モジュール ("name." で始まる) か。"""
    return any(mod == d or mod.startswith(d + ".") for d in names)


def _classify_global(mod: str, name: str) -> str:
    if (mod, name) in NESTED_LOADERS or (mod, name) in DANGEROUS_GLOBALS:
        return "dangerous"
    if mod in ("builtins", "__builtin__", "__builtins__"):
        return "safe" if name in SAFE_GLOBALS["builtins"] else "dangerous"
    if name in SAFE_GLOBALS.get(mod, ()):
        return "safe"
    if _module_matches(mod, DANGEROUS_MODULES):
        return "dangerous"
    return "unknown"


_MARK = object()          # スタック模擬の MARK
_UNK = object()           # 値の分からない要素
LEGACY_TORCH_MAGIC = 0x1950a86a20f9469cfc6c
LEGACY_TORCH_N_PICKLES = 5     # magic / protocol / sys_info / 本体 / storage の鍵 (その後は生データ)
_INT_OPS = {"INT", "LONG", "LONG1", "LONG4", "BININT", "BININT1", "BININT2"}
_EXT_OPS = {"EXT1", "EXT2", "EXT4"}


class _ScanLimit(Exception):
    """opcode 走査の上限 (``limits.MAX_PICKLE_OPS``・``MAX_PICKLE_STACK``・``MAX_PICKLE_MEMO``) に達した。"""

    def __init__(self, what: str):
        super().__init__(what)
        self.what = what


class _GlobalRef:
    __slots__ = ("key",)

    def __init__(self, key):
        self.key = key


def _simulate_one(f, globals_: dict, ops: dict, meta: dict | None = None, called: set | None = None) -> bool:
    """pickle 1 個分の opcode 列をスタック模擬で読む (**unpickle はしない**)。STOP まで読めたら True。

    STACK_GLOBAL の引数はスタックの実際の上 2 つ (POP / POP_MARK / DUP / memo の出し入れを反映) から
    解決する。文字列でなければ ("<unresolved>", "<unresolved>") として数える (危険扱い)。
    EXT1 / EXT2 / EXT4 (copyreg の拡張コードで大域を参照) は ("<extension_registry>", コード) として
    数える (危険扱い)。meta には最初の整数 (旧形式 torch の magic の判定用) と opcode 数を入れる。

    called (2026-11-30): 集合を渡すと、呼び出しの命令 (REDUCE・INST・OBJ・NEWOBJ・NEWOBJ_EX) が呼ぶ側として
    取り出した大域名 (スタックの位置で追跡した ``_GlobalRef``) を入れる。INST は大域名を取り出してその場で呼ぶ。"""
    stack: list = []
    memo: dict = {}
    meta = meta if meta is not None else {}
    meta.setdefault("n_ops", 0)
    max_ops, max_stack, max_memo = limits.MAX_PICKLE_OPS, limits.MAX_PICKLE_STACK, limits.MAX_PICKLE_MEMO

    def pop1():
        return stack.pop() if stack else _UNK

    def pop_mark():
        while stack:
            if stack.pop() is _MARK:
                return

    def rec(key):
        globals_[key] = globals_.get(key, 0) + 1

    for op, arg, _pos in pickletools.genops(f):
        nm = op.name
        ops[nm] = ops.get(nm, 0) + 1
        meta["n_ops"] += 1
        if meta["n_ops"] > max_ops:
            raise _ScanLimit("opcodes")
        if len(stack) > max_stack:
            raise _ScanLimit("stack")
        if len(memo) > max_memo:
            raise _ScanLimit("memo")
        if nm in _INT_OPS and "first_int" not in meta and isinstance(arg, int):
            meta["first_int"] = arg
        if nm == "MARK":
            stack.append(_MARK)
        elif nm in _STR_OPS:
            stack.append(arg.decode("latin-1") if isinstance(arg, bytes) else str(arg))
        elif nm in ("BINPUT", "LONG_BINPUT", "PUT"):
            memo[arg] = stack[-1] if stack else _UNK
        elif nm == "MEMOIZE":
            memo[len(memo)] = stack[-1] if stack else _UNK
        elif nm in ("BINGET", "LONG_BINGET", "GET"):
            stack.append(memo.get(arg, _UNK))
        elif nm == "DUP":
            stack.append(stack[-1] if stack else _UNK)
        elif nm == "POP":
            pop1()
        elif nm == "POP_MARK":
            pop_mark()
        elif nm == "GLOBAL":
            sarg = arg if isinstance(arg, str) else str(arg)
            mod, _, name = sarg.partition(" ")
            rec((mod, name))
            stack.append(_GlobalRef((mod, name)))
        elif nm == "INST":
            sarg = arg if isinstance(arg, str) else str(arg)
            mod, _, name = sarg.partition(" ")
            rec((mod, name))
            if called is not None:
                called.add((mod, name))
            pop_mark()
            stack.append(_UNK)
        elif called is not None and nm in ("REDUCE", "NEWOBJ", "NEWOBJ_EX"):
            # 呼ぶ側はスタックの下から 2 番目 (REDUCE・NEWOBJ) か 3 番目 (NEWOBJ_EX)
            for _ in range(len(op.stack_before) - 1):
                pop1()
            fn = pop1()
            if isinstance(fn, _GlobalRef):
                called.add(fn.key)
            stack.append(_UNK)
        elif called is not None and nm == "OBJ":
            items = []                          # MARK の上の要素。最も下 (MARK の直上) が呼ぶ側
            while stack:
                x = stack.pop()
                if x is _MARK:
                    break
                items.append(x)
            if items and isinstance(items[-1], _GlobalRef):
                called.add(items[-1].key)
            stack.append(_UNK)
        elif nm == "STACK_GLOBAL":
            name, mod = pop1(), pop1()
            if isinstance(mod, str) and isinstance(name, str):
                key = (mod, name)
            else:
                key = ("<unresolved>", "<unresolved>")
            rec(key)
            stack.append(_GlobalRef(key))
        elif nm in _EXT_OPS:
            key = ("<extension_registry>", str(arg))
            rec(key)
            stack.append(_GlobalRef(key))
        elif nm in ("PROTO", "FRAME"):
            pass
        elif nm == "STOP":
            return True
        else:                                   # 一般の opcode: 宣言どおりに積み降ろし
            before, after = op.stack_before, op.stack_after
            if pickletools.markobject in before:
                k = before.index(pickletools.markobject)
                pop_mark()
                for _ in range(k):
                    pop1()
            else:
                for _ in range(len(before)):
                    pop1()
            for _ in after:
                stack.append(_UNK)
    return False


class _LimitedReader:
    """ファイルを先頭から ``length`` バイトまでだけ読ませる読み手 (``scan_pickle_bytes`` に渡す。read・readline・tell だけ)。"""

    def __init__(self, fh, length: int):
        self._fh, self.length, self._pos = fh, length, 0

    def read(self, n: int = -1) -> bytes:
        left = self.length - self._pos
        n = left if n is None or n < 0 else min(n, left)
        b = self._fh.read(n) if n > 0 else b""
        self._pos += len(b)
        return b

    def readline(self, n: int = -1) -> bytes:
        left = self.length - self._pos
        n = left if n is None or n < 0 else min(n, left)
        b = self._fh.readline(n) if n > 0 else b""
        self._pos += len(b)
        return b

    def tell(self) -> int:
        return self._pos


def scan_pickle_bytes(data, truncated: bool = False, track_calls: bool = False) -> dict:
    """pickle のバイト列を**実行せずに** opcode 走査し、import される大域名を列挙する。

    - スタック模擬: STACK_GLOBAL の引数はスタックの実際の上 2 つから解決する (無害な文字列を積んで POP
      する手口を含め)。解決できないものは "<unresolved>" (危険扱い)。
    - 連結 pickle: STOP の後に残りバイトがあれば、先頭が何であれ続けて走査する (protocol 0 の 2 個目も)。
    - torch の旧形式 (最初の pickle が magic 0x1950a86a20f9469cfc6c): 5 個の pickle (magic、protocol、
      sys_info、本体、storage の鍵) を全部読む。その後は生のテンソルデータ (``trailing_status =
      "legacy_storage"``)。5 個を読み切れなければ ``legacy_incomplete``。
    - それ以外で、完全な pickle を読んだ後に解釈できないバイトが残れば ``trailing_status = "unparsed"``
      (呼び出し側が warning にする)。truncated (走査の上限で打ち切った) も記録する。
    - track_calls (2026-11-30): 呼び出しの命令が呼ぶ側として取り出した大域名を ``called_globals``
      ("モジュール.名前" の一覧) に入れる (``_simulate_one`` の called)。途中で読めなくなっても、そこまでの分を入れる。
    """
    globals_, ops = {}, {}
    called: set | None = set() if track_calls else None
    error = None
    trailing = None
    n_pickles = 0
    legacy = False
    limit_hit = None
    if isinstance(data, _LimitedReader):        # ファイルを上限まで順に読む (全体をメモリに載せない)
        f, n_data = data, data.length
    else:
        f, n_data = _io.BytesIO(data), len(data)
    while f.tell() < n_data:
        start = f.tell()
        meta: dict = {}
        try:
            done = _simulate_one(f, globals_, ops, meta, called)
        except _ScanLimit as e:                 # 走査の上限: ここまでに見つけた大域名は残し、打ち切りを記録する
            limit_hit = e.what
            break
        except Exception as e:                  # 壊れた / pickle でないデータ
            if n_pickles:
                trailing = {"offset": start, "n_bytes": n_data - start,
                            "reason": f"{type(e).__name__}"}
            else:
                error = f"{type(e).__name__} at offset {start}"
            break
        if not done:
            error = f"no STOP after offset {start}"
            break
        n_pickles += 1
        if n_pickles == 1 and meta.get("first_int") == LEGACY_TORCH_MAGIC and meta["n_ops"] <= 4:
            legacy = True
        if legacy and n_pickles == LEGACY_TORCH_N_PICKLES:
            if f.tell() < n_data:
                trailing = {"offset": f.tell(), "n_bytes": n_data - f.tell(),
                            "reason": "legacy torch storage data"}
            break
        if f.tell() == start:
            break
    if error:
        status = "parse_error"
    elif legacy:
        status = "legacy_storage" if n_pickles >= LEGACY_TORCH_N_PICKLES else "legacy_incomplete"
    elif trailing:
        status = "unparsed"
    else:
        status = "none"
    gl = []
    for (mod, name), c in sorted(globals_.items()):
        cls = ("dangerous" if mod in ("<unresolved>", "<extension_registry>")
               else _classify_global(mod, name))
        gl.append({"module": mod, "name": name, "count": c, "class": cls})
    out = {"n_pickles": n_pickles, "globals": gl,
           "n_dangerous": sum(1 for g in gl if g["class"] == "dangerous"),
           "n_unknown": sum(1 for g in gl if g["class"] == "unknown"),
           "opcode_counts": dict(sorted(ops.items())),
           "parse_error": error, "trailing_unparsed_bytes": trailing,
           "trailing_status": status, "legacy_torch": legacy, "truncated": bool(truncated or limit_hit)}
    if limit_hit:
        out["scan_limit"] = limit_hit
    if called is not None:
        out["called_globals"] = sorted(f"{m}.{n}" for m, n in called)
    return out


def scan_issues(r: dict) -> list:
    """走査結果のうち warning 以上にすべき問題 (打ち切り・解釈できない残り・読めない pickle など)。"""
    out = []
    if r.get("parse_error"):
        out.append("parse_error")
    st = r.get("trailing_status")
    if st == "unparsed":
        out.append("trailing_unparsed_bytes")
    elif st == "legacy_incomplete":
        out.append("legacy_torch_incomplete")
    if r.get("truncated") and st != "legacy_storage":
        out.append("scan_truncated")
    if r.get("scan_limit") and "scan_truncated" not in out:
        out.append("scan_truncated")
    if r.get("scan_limit"):
        out.append("scan_limit")
    return out


_PROTO0_RE = re.compile(rb"^\(?c[A-Za-z_][\w.]*\n[A-Za-z_][\w.]*\n")


def sniff_container(head: bytes) -> str | None:
    """先頭バイトから pickle 系の入れ物を推定する (拡張子に頼らない)。"""
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if len(head) >= 2 and head[:1] == b"\x80" and head[1] <= 5:
        return "raw_pickle"
    if head[:6] == b"\x93NUMPY":
        return "npy"
    if _PROTO0_RE.match(head):
        return "raw_pickle"
    if head[:3] in (b"(dp", b"(lp") or head[:2] in (b"}q", b"]q"):
        return "raw_pickle"                     # protocol 0 / 1 の dict / list で始まるもの
    return None


def npy_header(data: bytes) -> dict | None:
    """.npy のヘッダを ``ast.literal_eval`` で解釈する (読み込み・実行はしない)。
    {"header_len", "start", "descr", "has_object", "error"}。npy でなければ None。"""
    if data[:6] != b"\x93NUMPY" or len(data) < 10:
        return None
    major = data[6]
    if major == 1:
        hl, start = int.from_bytes(data[8:10], "little"), 10
    else:
        hl, start = int.from_bytes(data[8:12], "little"), 12
    out = {"header_len": hl, "start": start, "descr": None, "has_object": None, "error": None}
    if hl > limits.MAX_NPY_HEADER_BYTES:         # 解釈しない (読めないヘッダとして危険側に数える)
        out["error"] = "header_too_large"
        return out
    try:
        h = ast.literal_eval(data[start:start + hl].decode("latin-1"))
        descr = h["descr"]
        out["descr"] = descr if isinstance(descr, str) else "structured"
        import numpy as np
        out["has_object"] = bool(np.dtype(descr).hasobject)   # dtype の解釈のみ (データは読まない)
    except Exception as e:                       # 解釈できないヘッダは危険側 (呼び出し側で unknown)
        out["error"] = type(e).__name__
    return out


def _npy_object_payload(data: bytes):
    """.npy の dtype が object を含む (構造化 dtype のフィールドを含む) なら pickle の本体
    (ヘッダの後ろ) を返す。ヘッダを解釈できなければ "unparsable"。

    本体は写しを作らず、``data`` のヘッダの後ろから終わりまでを読ませる ``_LimitedReader`` で返す
    (``scan_pickle_bytes`` に渡す。位置はスライスしたときと同じく本体の先頭から数える)。"""
    h = npy_header(data)
    if h is None:
        return None
    if h["error"]:
        return "unparsable"
    if h["has_object"]:
        off = min(h["start"] + h["header_len"], len(data))
        bio = _io.BytesIO(data)                  # bytes を渡すと中身を共有する (写さない)
        bio.seek(off)
        return _LimitedReader(bio, len(data) - off)
    return None


_READ_CHUNK = 1 << 20


def _read_capped(fh, cap: int) -> tuple:
    """``fh`` から ``cap`` バイトまで読み、その先にまだあるかを 1 バイト読んで確かめる。(data, too_large)。

    ``fh.read(cap + 1)`` で読んでから ``[:cap]`` で切るのと同じ結果で、切ったときの写しを作らない
    (読むバイト数の合計も同じ cap + 1 まで)。"""
    b = fh.read(cap)
    too_large = len(b) == cap and len(fh.read(1)) > 0
    return b, too_large


def _member_by_name(fn: str) -> bool:
    base = fn.rsplit("/", 1)[-1]
    return fn.endswith((".pkl", ".pickle")) or base == "data" or fn.endswith(".npy")


_TORCH_STORAGE_RE = re.compile(r"^(?P<prefix>.*)/data/\d+$")


def _torch_storage_members(names) -> set:
    """torch の zip 形式の格納データ (``<名前>/data/<数字>``) のうち、同じ ``<名前>/data.pkl`` があるもの。

    これはテンソルの生データで、torch.load も pickle として読まない。先頭バイトの偶然 (0x80 0x02 など) で pickle と
    見なさない (``_scan_member`` の ``storage``)。"""
    pkl = {n[:-len("/data.pkl")] for n in names if n.endswith("/data.pkl")}
    out = set()
    for n in names:
        m = _TORCH_STORAGE_RE.match(n)
        if m and m.group("prefix") in pkl:
            out.add(n)
    return out


def _scan_member(fn: str, b: bytes, too_large: bool, storage: bool = False) -> dict | None:
    """zip のメンバ 1 個 (名前か先頭バイトで pickle / npy と分かるもの)。対象外なら None。

    storage: torch の格納データ (``_torch_storage_members``)。先頭バイトで pickle と見なさない (npy と入れ子の
    zip の判定は残す)。"""
    kind = sniff_container(b[:64])
    if storage and kind == "raw_pickle":
        kind = None
    by_name = _member_by_name(fn)
    if kind == "npy" or (fn.endswith(".npy") and kind is None and b[:6] == b"\x93NUMPY"):
        payload = _npy_object_payload(b)
        if payload is None:
            return None
        if payload == "unparsable":
            return {"member": fn, "detected_by": "magic_bytes", "npy_header_error": True,
                    "globals": [], "n_dangerous": 0, "n_unknown": 1}
        r = scan_pickle_bytes(payload, truncated=too_large)
        return {"member": fn, "detected_by": "npy_object", **r}
    if kind == "raw_pickle" or (by_name and kind is None):
        r = scan_pickle_bytes(b, truncated=too_large)
        if kind is None and r["parse_error"] and not fn.endswith((".pkl", ".pickle")):
            return None                        # 名前 (data) だけで当たった生データ
        return {"member": fn, "detected_by": "name" if by_name else "magic_bytes", **r}
    if kind == "zip":
        return {"member": fn, "detected_by": "magic_bytes", "nested_zip": True, "globals": [],
                "n_dangerous": 0, "n_unknown": 1}
    return None


_MEMBER_HEAD = 64


def _member_needs_body(fn: str, head: bytes, storage: bool = False) -> bool:
    """``_scan_member`` の結果がメンバの先頭 (``head``、先頭 64 バイト) だけで決まらないか。

    決まるのは、先頭が入れ子の zip のとき (中身は見ない) と、先頭でも名前でも pickle / npy に当たらないとき (対象外)。
    torch の格納データ (storage) は先頭が pickle に見えても対象外 (``_scan_member`` と同じ)。それ以外 (pickle・npy・
    名前で当たったもの) は中身を全部読む。``_scan_member`` の分岐と合わせること。"""
    kind = sniff_container(head[:_MEMBER_HEAD])
    if storage and kind == "raw_pickle":
        kind = None
    if kind == "zip":
        return False
    if kind is None and not _member_by_name(fn):
        return False
    return True


def _read_zip_member(z, info, max_member_bytes: int, storage: bool) -> tuple:
    """zip のメンバを走査のために読む (2026-12-01、最大メモリの削減)。(data, too_large)。

    まず先頭を読み、走査の結果が先頭だけで決まるメンバ (``_member_needs_body`` が False。torch の重みの本体など) は、
    残りを 1 MiB ずつ読み捨てて先頭だけを返す。それ以外は開き直して上限まで丸ごと読む (``_read_capped``)。
    どちらも読むバイト数の合計は前と同じ (上限 + 1 まで) なので、読めないメンバ (CRC の不一致など) の判定は変わらない。"""
    cap1 = max_member_bytes + 1
    with z.open(info) as fh:
        head = fh.read(min(_MEMBER_HEAD, cap1))
        if not _member_needs_body(info.filename, head[:max_member_bytes], storage):
            n = len(head)
            while n < cap1:
                c = fh.read(min(_READ_CHUNK, cap1 - n))
                if not c:
                    break
                n += len(c)
            return head[:max_member_bytes], n > max_member_bytes
    with z.open(info) as fh:
        return _read_capped(fh, max_member_bytes)


# zip のモジュールが読めないメンバ (と、開けない zip) を、ローカルファイルヘッダからメモリ上で読む (2026-11-30)
_ZIP_LFH = struct.Struct("<IHHHHHIIIHH")       # ローカルファイルヘッダ (署名 PK\x03\x04 から 30 バイト)
_ZIP_LFH_SIG = 0x04034b50
_ZIP_RAW_METHODS = (0, 8)                     # 無圧縮 (stored) と deflate だけ読む
_ZIP_RAW_MAX_ENTRIES = 4096                   # 開けない zip をたどるローカルヘッダの数の上限
_ZIP_RAW_CHUNK = 1 << 20


def _raw_member_bytes(fh, file_size: int, offset: int, csize_hint: int | None, max_member_bytes: int,
                      budget: list) -> dict:
    """offset のローカルファイルヘッダのメンバの中身を、**ファイルに書き出さず**メモリ上で読む。

    無圧縮はそのまま、deflate は ``zlib.decompressobj`` で伸長する。伸長した大きさはメンバごとに
    ``max_member_bytes`` まで、この zip の読み直しの合計も ``budget[0]`` (呼び出し側が ``max_member_bytes`` で始める)
    までで止める (伸長爆弾の対策。圧縮側も 1 MiB ずつ読む)。暗号化の印などは見ない (中身が pickle に見えるかは
    走査で決まる)。戻り値: {status, name, data, too_large, next}。status は read / no_local_header /
    unsupported_method / inflate_error / budget_exhausted。next は次のローカルヘッダの位置 (分からなければ None)。"""
    fh.seek(offset)
    h = fh.read(_ZIP_LFH.size)
    if len(h) < _ZIP_LFH.size:
        return {"status": "no_local_header", "next": None}
    sig, _ver, flag, meth, _t, _d, _crc, csize, _usize, nl, el = _ZIP_LFH.unpack(h)
    if sig != _ZIP_LFH_SIG:
        return {"status": "no_local_header", "next": None}
    name = fh.read(nl).decode("utf-8" if flag & 0x800 else "cp437", errors="replace")
    data_off = offset + _ZIP_LFH.size + nl + el
    if flag & 0x8 and not csize:                 # 大きさは後ろのデータ記述子にある
        csize = csize_hint if csize_hint else None
    avail = max(0, file_size - data_off)
    clen = avail if csize is None else min(csize, avail)
    nxt = None if csize is None else data_off + csize
    res = {"name": name, "method": meth, "next": nxt, "data": None, "too_large": False}
    if meth not in _ZIP_RAW_METHODS:
        return {**res, "status": "unsupported_method"}
    cap = min(max_member_bytes, budget[0])
    if cap <= 0:
        return {**res, "status": "budget_exhausted"}
    fh.seek(data_off)
    # 上限 (cap) まで読み、その先にまだあるかは 1 バイト分だけ確かめる (cap + 1 読んで切る写しを作らない。2026-12-01)
    if meth == 0:
        b = fh.read(min(clen, cap))
        too_large = len(b) == cap and clen > cap and len(fh.read(1)) > 0
    else:
        d = zlib.decompressobj(-15)
        buf, got, left, too_large, chunk = _io.BytesIO(), 0, clen, False, b""
        try:
            while not d.eof:
                if not chunk and left > 0:
                    chunk = fh.read(min(_ZIP_RAW_CHUNK, left))
                    left = left - len(chunk) if chunk else 0
                if got < cap:
                    o = d.decompress(chunk, cap - got)
                    buf.write(o)
                    got += len(o)
                else:                           # 上限に達した。伸長器に残る分も含め、まだ出るかを 1 バイトだけ確かめる
                    o = d.decompress(chunk, 1)
                    if o:
                        too_large = True
                        break
                chunk = d.unconsumed_tail
                if not o and not chunk and left <= 0:
                    break
        except zlib.error:
            return {**res, "status": "inflate_error"}
        b = buf.getvalue()                      # 書き終えた BytesIO の中身は写さずに返る
        del buf
    budget[0] -= len(b)
    return {**res, "status": "read", "data": b, "too_large": too_large}


def _raw_scan_member(names: list, b: bytes, too_large: bool) -> dict | None:
    """読み直したメンバの走査。名前 (中央ディレクトリとローカルヘッダの名前のうち、pickle の名前に当たる方) か先頭バイトで
    pickle / npy と分かり、大域名を 1 つ以上拾えたものだけを返す (拾えなければ None。読めなかった事実は
    zip_member_unreadable に残る)。入れ子の zip は開かない。"""
    fn = next((n for n in names if n and _member_by_name(n)), names[0] if names else "")
    m = _scan_member(fn, b, too_large)
    if m is None or not m.get("globals"):
        return None
    m["raw_fallback"] = True
    return m


def _scan_zip_raw_walk(path: str, max_member_bytes: int) -> list:
    """zip のモジュールが開けない zip を、先頭のローカルファイルヘッダから順にたどって読む (``_raw_member_bytes``)。"""
    out = []
    budget = [max_member_bytes]
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            off, idx = 0, 0
            while off is not None and off < size and idx < _ZIP_RAW_MAX_ENTRIES:
                r = _raw_member_bytes(fh, size, off, None, max_member_bytes, budget)
                if r["status"] == "no_local_header":
                    break
                if r["status"] == "read":
                    m = _raw_scan_member([r["name"]], r["data"], r["too_large"])
                    if m is not None:
                        m["index"] = idx
                        out.append(m)
                off, idx = r["next"], idx + 1
    except OSError:
        pass
    return out


def scan_zip(path: str, max_member_bytes: int) -> dict:
    """zip の全エントリを ZipInfo 単位で走査する (同名エントリも別々に読む。後勝ちにしない)。

    追補 (2026-11-30): zip のモジュールで読めないメンバ (暗号化など zip の仕様にある特殊な印、ヘッダの名前の食い違い、CRC など) と、
    開けない zip は、ローカルファイルヘッダからメモリ上で読み直して走査する (``_raw_member_bytes``。無圧縮と deflate
    だけ。大きさの上限は ``max_member_bytes``)。拾えたものは ``members`` に ``raw_fallback: true`` で入れ、名前を
    ``raw_zip_members`` に挙げる。読めなかった事実 (``unreadable_members``) は残し、項目に ``raw_scan`` (読み直しの結果) を足す。"""
    out = {"container": "zip", "members": [], "duplicate_members": [], "unreadable_members": []}
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        out.update({"container": "bad_zip", "error": type(e).__name__})
        raw = _scan_zip_raw_walk(path, max_member_bytes)
        if raw:
            out["members"] = raw
            out["raw_zip_members"] = [m["member"] for m in raw]
        return out
    budget = [max_member_bytes]
    size = os.path.getsize(path)
    with z:
        infos = z.infolist()
        seen: dict = {}
        for i in infos:
            seen[i.filename] = seen.get(i.filename, 0) + 1
        out["duplicate_members"] = sorted(n for n, c in seen.items() if c > 1)
        out["n_zip_entries"] = len(infos)
        storage = _torch_storage_members([i.filename for i in infos])
        if storage:
            out["n_torch_storage_members"] = len(storage)
        inflated, inflate_cap = 0, limits.MAX_ZIP_INFLATED_BYTES
        for idx, info in enumerate(infos):
            if info.is_dir():
                continue
            if info.compress_type != zipfile.ZIP_STORED:
                # 伸長する量の合計の上限 (zip のモジュールは宣言の大きさまでしか読まないので、それで数える)
                inflated += min(info.file_size, max_member_bytes + 1)
                if inflated > inflate_cap:
                    rest = sum(1 for i in infos[idx:] if not i.is_dir())
                    out["inflate_limit"] = {"limit_bytes": inflate_cap, "n_members_not_read": rest}
                    break
            b = None                            # 前のメンバの中身を手放してから次を読む (2 個分を同時に持たない)
            try:
                b, too_large = _read_zip_member(z, info, max_member_bytes, info.filename in storage)
            except (NotImplementedError, RuntimeError, zipfile.BadZipFile, zlib.error, EOFError,
                    OSError, ValueError) as e:
                um = {"member": info.filename, "index": idx, "compress_type": info.compress_type,
                      "error": type(e).__name__}
                try:
                    with open(path, "rb") as rfh:
                        rr = _raw_member_bytes(rfh, size, info.header_offset, info.compress_size,
                                               max_member_bytes, budget)
                except OSError:
                    rr = {"status": "no_local_header"}
                m = None
                if rr["status"] == "read":
                    m = _raw_scan_member([info.filename, rr.get("name")], rr["data"], rr["too_large"])
                um["raw_scan"] = ("pickle_scanned" if m is not None
                                  else "no_pickle_found" if rr["status"] == "read" else rr["status"])
                out["unreadable_members"].append(um)
                if m is not None:
                    m["index"] = idx
                    out["members"].append(m)
                    out.setdefault("raw_zip_members", []).append(info.filename)
                continue
            m = _scan_member(info.filename, b, too_large, storage=info.filename in storage)
            if m is not None:
                m["index"] = idx
                out["members"].append(m)
        b = None
    return out


def scan_pickle_file(path: str, max_member_bytes: int | None = None) -> dict:
    """pickle 系ファイルの走査。zip (torch の新形式、.npz) なら全エントリ、.npy の object 配列 (構造化
    dtype のフィールドを含む) も走査する。読み込み (unpickle) はしない。"""
    if max_member_bytes is None:
        max_member_bytes = limits.DEFAULT_MAX_PICKLE_BYTES
    with open(path, "rb") as fh:
        head = fh.read(64)
    out = {}
    kind = sniff_container(head)
    if kind == "zip":
        out = scan_zip(path, max_member_bytes)
        members = out.get("members", [])
        out["n_dangerous"] = sum(m.get("n_dangerous", 0) for m in members)
        out["n_unknown"] = sum(m.get("n_unknown", 0) for m in members) + sum(
            1 for m in members if m.get("parse_error"))
        out["globals"] = _merge_globals(m.get("globals", []) for m in members)
        out["issues"] = sorted({i for m in members for i in scan_issues(m)}
                               | ({"scan_limit", "scan_truncated"} if out.get("inflate_limit") else set()))
        if out.get("container") == "bad_zip":
            out["n_unknown"] += 1
    elif kind == "npy":
        out["container"] = "npy"
        with open(path, "rb") as fh:
            data, too_large = _read_capped(fh, max_member_bytes)
        payload = _npy_object_payload(data)
        if payload is None:
            out.update({"n_dangerous": 0, "n_unknown": 0, "globals": [], "npy_object": False})
        elif payload == "unparsable":
            out.update({"n_dangerous": 0, "n_unknown": 1, "globals": [], "npy_object": None,
                        "npy_header_error": True})
        else:
            out["npy_object"] = True
            out.update(scan_pickle_bytes(payload, truncated=too_large))
            out["issues"] = scan_issues(out)
    elif kind == "raw_pickle" or head[:1] in (b"(", b"]", b"}"):
        out["container"] = "raw_pickle"
        # ファイルを上限まで順に読む (旧形式の torch の重みなどを丸ごとメモリに載せない。2026-12-01)
        size = os.path.getsize(path)
        too_large = size > max_member_bytes
        if too_large:
            out["truncated_scan_bytes"] = max_member_bytes
        with open(path, "rb") as fh:
            out.update(scan_pickle_bytes(_LimitedReader(fh, min(size, max_member_bytes)), truncated=too_large))
        out["issues"] = scan_issues(out)
        if out.get("parse_error"):
            out["n_unknown"] = out.get("n_unknown", 0) + 1     # 読めない pickle は警告に上げる
    elif head[:8] and int.from_bytes(head[:8], "little") < (100 << 20) and _looks_safetensors(path):
        out["container"] = "safetensors_with_pickle_extension"
        out["n_dangerous"] = out["n_unknown"] = 0
        out["globals"] = []
    elif head[:4] == b"GGUF":
        out["container"] = "gguf"
        out["n_dangerous"] = out["n_unknown"] = 0
        out["globals"] = []
    else:
        hit = _unmarked_pickle_scan(path, max_member_bytes)
        if hit is not None:
            return hit
        out["container"] = "unknown_format"
        out["head_kind"] = gguf_layout.classify_head(head)
        out["n_dangerous"] = 0
        out["n_unknown"] = 1
        out["globals"] = []
    return out


def _called_dangerous(r: dict) -> list:
    """走査結果の大域名のうち、危険の分類で、モジュール名と名前が Python の名前として成り立ち
    (``_importable_global``)、呼び出しの命令が呼ぶ側として取り出したもの ("モジュール.名前" の一覧)。"""
    called = set(r.get("called_globals") or ())
    return [f"{g['module']}.{g['name']}" for g in r.get("globals", [])
            if g["class"] == "dangerous" and _importable_global(g["module"], g["name"])
            and f"{g['module']}.{g['name']}" in called]


def _unmarked_pickle_scan(path: str, max_member_bytes: int) -> dict | None:
    """先頭が pickle・zip・npy の印に当たらないファイル (pickle 系の拡張子) を、pickle の命令列として静的に読む
    (2026-11-30。**unpickle はしない**)。protocol 0・1 の pickle は印を持たず、先頭が文字 (ASCII) に見えることがある。

    危険と言う条件 (誤検知を避けるため全部を満たすもの): 先頭 512 バイトが他の既知の形式と特定されない
    (``gguf_layout.identify_format`` が text か unknown)、先頭から命令として読み、危険の分類の大域名で、モジュール名と
    名前が Python の名前として成り立ち、それを呼び出しの命令 (REDUCE・INST・OBJ・NEWOBJ・NEWOBJ_EX) が呼ぶ側として
    取り出している (``_called_dangerous``)。途中で読めなくなっても、そこまでに当たったものは数える。
    当たれば生の pickle として結果を返す (``unmarked_head`` に先頭の分類、``called_dangerous`` に当たった大域名)。
    当たらなければ None (呼び出し側は今までどおり unknown_format にする)。"""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as fh:
            head = fh.read(512)
            if gguf_layout.identify_format(head) not in ("text", "unknown"):
                return None
            fh.seek(0)
            too_large = size > max_member_bytes
            # ファイルを上限まで順に読む (大きい未知の形式の重みを丸ごとメモリに載せない)
            r = scan_pickle_bytes(_LimitedReader(fh, min(size, max_member_bytes)), truncated=too_large,
                                  track_calls=True)
    except OSError:
        return None
    hits = _called_dangerous(r)
    if not hits:
        return None
    out = {"container": "raw_pickle", "unmarked_head": gguf_layout.classify_head(head),
           "called_dangerous": hits[:MAX_LISTED]}
    if too_large:
        out["truncated_scan_bytes"] = max_member_bytes
    out.update(r)
    out["issues"] = scan_issues(out)
    if out.get("parse_error"):
        out["n_unknown"] = out.get("n_unknown", 0) + 1
    return out


def _looks_safetensors(path: str) -> bool:
    try:
        io.read_header(path)
        return True
    except Exception:
        return False


def _gguf_magic(path: str) -> bool:
    """先頭 4 バイトが GGUF の magic か (4 バイトだけを読む。大きいファイルを全部読まない)。"""
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == gguf_layout.GGUF_MAGIC
    except OSError:
        return False


def _gguf_reject_reason(path: str):
    """``_looks_gguf`` が False になる理由 (段階, 理由コード)。読めれば None。

    段階: "magic" (先頭が GGUF でない) / "metadata" (KV を読めない。重複など) / "layout" (テンソルの情報を読めない) /
    "tensor_names" (テンソル名の重複) / "out_of_file" (ファイルの大きさを超えるテンソル)。"""
    if not _gguf_magic(path):
        return ("magic", "not_gguf")
    try:
        from ..core import io_gguf
        if not io_gguf.HAVE_GGUF:
            return None
    except Exception:
        return None
    try:
        gguf_layout.read_metadata(path)
    except gguf_layout.GGUFLayoutError as e:
        return ("metadata", e.reason)
    except Exception as e:
        return ("metadata", type(e).__name__)
    try:
        lay = gguf_layout.read_layout(path)
    except gguf_layout.GGUFLayoutError as e:
        return ("layout", e.reason)
    except Exception as e:
        return ("layout", type(e).__name__)
    names = [t[0] for t in lay["tensors"]]
    if len(set(names)) != len(names):
        return ("tensor_names", "duplicate_tensor_name")
    ds, size = lay["data_start"], lay["file_size"]
    if any(nb is not None and ds + off + nb > size for _, _, off, nb in lay["tensors"]):
        return ("out_of_file", "tensor_out_of_file")
    return None


def _looks_gguf(path: str) -> bool:
    """先頭が GGUF の magic で、gguf パッケージがあればヘッダも読めるか。

    ヘッダは自前の読み取り (``gguf_layout``) で確かめる (2026-11-28 まで gguf パッケージの ``GGUFReader``)。
    gguf パッケージが拒むもの (KV の重複・読めないキー・テンソル名の重複・ファイルの大きさを超えるテンソル) は
    同じく False にする。**テンソルの型が未知なだけ**のものは True (独自の量子化形式の配布物。構造は
    ``gguf_structure_undetermined`` で別に出る。形式の不一致の danger にはしない)。

    False でも先頭が GGUF の magic なら、``run_files`` は形式の不一致 (danger) にしない (2026-11-29。理由は
    ``gguf_structure_undetermined`` の warning か構造の所見で出す)。"""
    return _gguf_reject_reason(path) is None


# 拡張子が重みなのに中身がその形式でないファイルで、別の danger (weight_file_embedded_executable_or_archive) にする
# 形式。pickle は pickle の検査が中身を見るので除く (同梱の実行ファイルの点検と同じ)
_WEIGHT_EMBED_DANGEROUS = gguf_layout.DANGEROUS_KINDS - {"serialized_pickle"}


def _weight_mismatch_scan(path: str) -> dict:
    """``weight_extension_format_mismatch`` のファイルの中身の走査 (``gguf_layout.scan_whole_file``)。

    戻り値: {"detail": 所見の detail に足すもの, "dangerous_kinds": 見つかった実行ファイル・アーカイブ・スクリプトの
    形式 (先頭の形式と中の目印。無ければ空)}。読めなければ detail に scan_error だけ。"""
    try:
        s = gguf_layout.scan_whole_file(path)
    except OSError as e:
        return {"detail": {"scan_error": type(e).__name__}, "dangerous_kinds": []}
    det = {k: s[k] for k in ("head_kind", "all_zero", "leading_zero_bytes", "first_nonzero_offset",
                             "nonzero_bytes", "embedded", "embedded_kinds", "file_size", "scanned_bytes",
                             "scan_truncated")}
    for k in ("leading_zero_bytes_is_lower_bound", "scan_limit"):
        if k in s:
            det[k] = s[k]
    dang = set(s["embedded_kinds"]) & _WEIGHT_EMBED_DANGEROUS
    if s["head_kind"] in _WEIGHT_EMBED_DANGEROUS:
        dang.add(s["head_kind"])
    return {"detail": det, "dangerous_kinds": sorted(dang)}


# 中身の形式の特定 (2026-11-29)。Assay が中身を検査しない形式 (特定と明示まで)
NOT_INSPECTED_FORMATS = {"hdf5": "HDF5 (Keras .h5 など)", "tflite": "TFLite", "onnx_possible": "ONNX の可能性",
                         "npy": "npy (object 配列でないもの)", "openvino_ir": "OpenVINO IR", "coreml": "CoreML",
                         "tar": "tar", "pdf": "PDF"}
# 拡張子で分かる、Assay が中身を検査しない形式 (coverage_gaps の format_not_inspected に載せる)
NOT_INSPECTED_EXT = {".onnx": "onnx", ".h5": "hdf5", ".hdf5": "hdf5", ".keras": "keras", ".tflite": "tflite",
                     ".pb": "protobuf", ".mlmodel": "coreml", ".mil": "coreml", ".msgpack": "msgpack",
                     ".engine": "tensorrt", ".plan": "tensorrt", ".pdparams": "paddle", ".pdmodel": "paddle"}
_UNIDENTIFIED = {"unknown", "text", "zeros", "empty"}


def identify_content(path: str) -> str:
    """ファイルの中身の形式 (拡張子を見ない)。safetensors・GGUF・zip (torch の zip 形式なら zip_torch)・pickle・npy は
    Assay の判定で、それ以外は ``gguf_layout.identify_format``。読めなければ unreadable。中身は解析しない。"""
    try:
        with open(path, "rb") as fh:
            head = fh.read(512)
    except OSError:
        return "unreadable"
    if head[:4] == b"GGUF":
        return "gguf"
    if len(head) >= 8 and int.from_bytes(head[:8], "little") < (100 << 20) and head[8:9] == b"{" \
            and _looks_safetensors(path):
        return "safetensors"
    sc = sniff_container(head)
    if sc == "zip":
        try:
            with zipfile.ZipFile(path) as z:
                names = z.namelist()
        except (zipfile.BadZipFile, OSError, ValueError):
            return "zip"
        return "zip_torch" if any(n.endswith("/data.pkl") or n == "data.pkl" for n in names) else "zip"
    if sc == "raw_pickle":
        return "pickle"
    return gguf_layout.identify_format(head)


def known_nonpickle_format(root: str, rel: str, head: bytes) -> str | None:
    """名前・置き場所と中身の先頭の両方から分かる、pickle でない既知の重みの形式 (OpenVINO IR / CoreML)。

    - OpenVINO IR: ``.bin`` と同じフォルダに同名の ``.xml`` があり、その先頭 (1KiB) が IR の XML (``<net`` の要素)。
      XML は構文解析しない (外部実体なども解釈しない。先頭の文字列を見るだけ)。
    - CoreML: ``*.mlmodelc/`` か ``*.mlpackage/`` の下の ``.bin`` / ``.mil``。
    どちらも、先頭が pickle・zip・npy・実行ファイル・アーカイブ・スクリプトの形式なら None (今までどおりの検査に回す)。"""
    if sniff_container(head) is not None or gguf_layout.classify_head(head) in gguf_layout.DANGEROUS_KINDS:
        return None
    name = rel.rsplit("/", 1)[-1]
    stem, ext = os.path.splitext(name)
    parts = rel.split("/")[:-1]
    if ext.lower() in (".bin", ".mil") and any(x.lower().endswith((".mlmodelc", ".mlpackage")) for x in parts):
        return "coreml"
    if ext.lower() == ".bin":
        xml = os.path.join(root, os.path.dirname(rel), stem + ".xml")
        if os.path.isfile(xml) and not os.path.islink(xml):
            try:
                with open(xml, "rb") as fh:
                    t = fh.read(1024).decode("utf-8", errors="replace").lstrip("\ufeff \t\r\n")
            except OSError:
                return None
            if t.startswith("<?xml"):
                t = t[t.find("?>") + 2:].lstrip() if "?>" in t else ""
            while t.startswith("<!--") and "-->" in t:
                t = t[t.find("-->") + 3:].lstrip()
            if re.match(r"<net[\s>]", t):
                return "openvino_ir"
    return None


def _no_container(path: str) -> bool:
    """kbi 自身の先頭バイトの判定 (sniff_container) で pickle 系の入れ物に当たらないか。読めなければ False。"""
    try:
        with open(path, "rb") as fh:
            return sniff_container(fh.read(64)) is None
    except OSError:
        return False


def _merge_globals(lists) -> list:
    acc = {}
    for gl in lists:
        for g in gl:
            k = (g["module"], g["name"])
            if k in acc:
                acc[k]["count"] += g["count"]
            else:
                acc[k] = dict(g)
    return [acc[k] for k in sorted(acc)]


def _importable_global(module, name) -> bool:
    """pickle の大域名 (モジュール名と名前) が Python の名前として成り立つか (``.`` で区切った各部分が識別子)。
    成り立たないもの (空白を含む、空など) は ``find_class`` が import / getattr できない。"""
    def ok(x):
        return isinstance(x, str) and bool(x) and all(part.isidentifier() for part in x.split("."))
    return ok(module) and ok(name)


# picklescan の suspicious を notice に下げてよいファイルから外す拡張子 (kbi と picklescan が pickle 系・入れ物と
# みなすもの)。下げるのは、これ以外の拡張子で、kbi 自身の走査が pickle と判定せず (sniff_container が None)、
# 報告された大域名がどれも import できない形のものだけ
_NO_DOWNGRADE_EXT = PICKLE_EXT | {".npy", ".npz", ".zip", ".7z", ".dat", ".data", ".tar", ".pyc"}


def _scan_limits_of(r: dict) -> list:
    """走査結果 (ファイルか zip の要素) で達した走査の上限の種類 (opcodes・stack・memo・zip_inflated)。"""
    out = set()
    if r.get("scan_limit"):
        out.add(r["scan_limit"])
    for m in r.get("members") or ():
        if m.get("scan_limit"):
            out.add(m["scan_limit"])
    if r.get("inflate_limit"):
        out.add("zip_inflated")
    return sorted(out)


def _n_opcodes(r: dict) -> int:
    """Assay 自身の走査で数えた opcode の数 (zip ならメンバの分も足す)。"""
    return sum((r.get("opcode_counts") or {}).values()) + sum(
        sum((m.get("opcode_counts") or {}).values()) for m in r.get("members") or ())


def _external_skip_reason(r: dict) -> str | None:
    """外部の pickle スキャナに渡さない理由 (渡すなら None)。Assay 自身の走査が上限で打ち切ったファイル (``scan_cut``。
    warning pickle_scan_incomplete が出る) と、Assay が数えた opcode の数が ``limits.MAX_EXTERNAL_SCAN_PICKLE_OPS`` を
    超えるファイル (``too_many_opcodes``。外部スキャナは opcode 1 つあたりより多くのメモリを使う。warning
    pickle_external_scan_skipped が出る) は渡さず、coverage_gaps に載せる。"""
    issues = set(r.get("issues") or ())
    if "scan_limit" in issues or ("scan_truncated" in issues and r.get("trailing_status") != "legacy_storage"):
        return "scan_cut"
    if _n_opcodes(r) > limits.MAX_EXTERNAL_SCAN_PICKLE_OPS:
        return "too_many_opcodes"
    return None


def external_scanners(paths: list, enable: bool = True, skip: dict | None = None) -> dict:
    """picklescan / ModelScan が入っていれば実行して結果の要約を返す (任意依存)。

    ``skip`` ({相対パス: 理由}) のファイルは渡さず、``skipped_scan_limit`` ({n_files, paths}) に記録する
    (``_external_skip_reason``。Assay 自身の走査を上限で打ち切ったもの、opcode の数が多すぎるもの)。渡さなかった
    ファイルがあれば、そのスキャナの ``status`` は ``partial`` (残りのファイルには実行した)。"""
    out = {}
    if not enable:
        return {"picklescan": {"status": "disabled"}, "modelscan": {"status": "disabled"}}
    skip = skip or {}
    skipped = sorted(rel for _p, rel in paths if rel in skip)
    paths = [(p, rel) for p, rel in paths if rel not in skip]
    try:
        from picklescan import scanner as ps            # type: ignore
        try:
            from importlib.metadata import version
            ver = version("picklescan")
        except Exception:
            ver = None
        res = []
        empty = []
        for p, rel in paths:
            try:
                if os.path.getsize(p) == 0:
                    # 0 バイトのファイルは pickle を持ちえない。picklescan 1.0.5 は空のファイルで OSError を
                    # 出す (所見にしていた) ので渡さず、skipped として件数を記録する
                    empty.append(rel)
                    continue
            except OSError:
                pass
            try:
                r = ps.scan_file_path(p)
            except Exception as e:                   # 走査器の失敗は警告に上げる
                res.append({"path": rel, "error": type(e).__name__, "verdict": "error"})
                continue
            gl = getattr(r, "globals", []) or []
            safety = [str(getattr(g.safety, "value", g.safety)).lower() for g in gl]
            ent = {"path": rel,
                   "scanned_files": getattr(r, "scanned_files", None),
                   "infected_files": getattr(r, "infected_files", None),
                   "issues_count": getattr(r, "issues_count", None),
                   "suspicious_count": getattr(r, "suspicious_count", None),
                   "scan_err": bool(getattr(r, "scan_err", False)),
                   "globals": sorted({f"{g.module}.{g.name}:{getattr(g.safety, 'value', g.safety)}"
                                      for g in gl})}
            if (ent["issues_count"] or 0) > 0 or (ent["infected_files"] or 0) > 0 \
                    or "dangerous" in safety:
                ent["verdict"] = "danger"
            elif (ent["suspicious_count"] or 0) > 0 or "suspicious" in safety:
                ent["verdict"] = "suspicious"
                if gl and not any(_importable_global(g.module, g.name) for g in gl):
                    # 報告された大域名がどれも Python の名前として成り立たない (import できない)。テキストを
                    # protocol 0 の命令として読んだ誤判定の形 (所見の重さは run_files が kbi 自身の判定と合わせて決める)
                    ent["unimportable_globals_only"] = True
            elif ent["scan_err"]:
                ent["verdict"] = "error"
            else:
                ent["verdict"] = "clean"
            res.append(ent)
        out["picklescan"] = {"status": "partial" if skipped else "ran", "version": ver, "results": res}
        if empty:
            out["picklescan"]["skipped_empty"] = {"n_files": len(empty), "paths": sorted(empty)[:MAX_LISTED]}
        if skipped:
            out["picklescan"]["skipped_scan_limit"] = {"n_files": len(skipped), "paths": skipped[:MAX_LISTED]}
    except ImportError:
        out["picklescan"] = {"status": "not_installed"}
    try:
        import modelscan  # type: ignore  # noqa: F401
        try:
            from importlib.metadata import version
            ver = version("modelscan")
        except Exception:
            ver = None
        try:
            from modelscan.modelscan import ModelScan  # type: ignore
            res = []
            for p, rel in paths:
                ms = ModelScan()
                r = ms.scan(p)
                issues = r.get("issues", []) if isinstance(r, dict) else []
                sm = (r.get("summary") or {}) if isinstance(r, dict) else {}
                res.append({"path": rel, "n_issues": len(issues),
                            "verdict": "danger" if issues else "clean",
                            "n_scanned": (sm.get("scanned") or {}).get("total_scanned"),
                            "skipped": sorted({f"{x.get('category')}: {x.get('description')}"
                                               for x in (sm.get("skipped") or {}).get(
                                                   "skipped_files", []) or []
                                               if isinstance(x, dict)}),
                            "n_errors": len(r.get("errors") or []) if isinstance(r, dict) else None,
                            "severities": sorted({str(i.get("severity")) for i in issues
                                                  if isinstance(i, dict)}),
                            "operators": sorted({f"{i.get('module')}.{i.get('operator')}"
                                                 for i in issues if isinstance(i, dict)})})
            out["modelscan"] = {"status": "partial" if skipped else "ran", "version": ver, "results": res}
            if skipped:
                out["modelscan"]["skipped_scan_limit"] = {"n_files": len(skipped), "paths": skipped[:MAX_LISTED]}
        except Exception as e:                       # API の違いなど
            out["modelscan"] = {"status": "error", "version": ver, "error": type(e).__name__}
    except ImportError:
        out["modelscan"] = {"status": "not_installed"}
    return out


# --------------------------------------------------------------------------- safetensors metadata

def _st_metadata(root: str):
    try:
        ix = io.ShardIndex.from_dir(root)
    except Exception as e:
        return None, type(e).__name__
    return ix, None


def safetensors_metadata_diff(root_a: str, root_b: str) -> dict:
    ia, ea = _st_metadata(root_a)
    ib, eb = _st_metadata(root_b)
    out = {"available": {"base": ia is not None, "deriv": ib is not None}}
    if ia is None or ib is None:
        out["error"] = {"base": ea, "deriv": eb}
        return out

    def distinct(ix):
        pairs = {}
        for f in ix.files:
            m = ix.metadata.get(f) or {}
            for k, v in m.items():
                pairs.setdefault(k, set()).add(_canon(v))
        return pairs

    da, db = distinct(ia), distinct(ib)
    entries = []
    for k in sorted(set(da) | set(db)):
        a, b = da.get(k, set()), db.get(k, set())
        if a == b:
            continue
        e = {"key": k, "change": "added" if not a else ("removed" if not b else "changed")}
        e["base_values"] = [_short(json.loads(x)) for x in sorted(a)][:5]
        e["deriv_values"] = [_short(json.loads(x)) for x in sorted(b)][:5]
        entries.append(e)
    out["n_files"] = {"base": len(ia.files), "deriv": len(ib.files)}
    out["n_files_without_metadata"] = {
        "base": sum(1 for f in ia.files if not ia.metadata.get(f)),
        "deriv": sum(1 for f in ib.files if not ib.metadata.get(f))}
    out["keys"] = entries
    out["index_json_mismatch"] = {"base": len(ia.index_json_mismatch),
                                  "deriv": len(ib.index_json_mismatch)}
    # model.safetensors.index.json の "metadata" (total_size など)
    def idx_meta(root):
        p = os.path.join(root, "model.safetensors.index.json")
        if not os.path.isfile(p):
            return None
        j, _ = _read_json(p)
        return (j or {}).get("metadata") if isinstance(j, dict) else None
    out["index_metadata"] = key_diff(idx_meta(root_a), idx_meta(root_b))
    return out


# --------------------------------------------------------------------------- GGUF metadata
#
# GGUF はメタデータ (KV) の中に tokenizer (語彙・型・merges・特殊トークン ID) と chat template を持つ。
# 第三者が配る GGUF は変換時にこれらを書き換えられるので、重みとは別に比べる。比べ方は safetensors 側と
# 同じ (トークン文字列・テンプレート本文は出さず、件数・ID 範囲・ハッシュ・行数だけ)。

GGUF_TOKEN_KEYS = {"tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges",
                   "tokenizer.ggml.scores"}
# 量子化で変わるのが当然のキー (info 扱い)
GGUF_QUANT_KEYS = re.compile(r"^(general\.file_type|general\.quantization_version|quantize\..*)$")
GGUF_SPECIAL_RE = re.compile(r"^tokenizer\.ggml\.(\w+_token_id|add_\w+_token)$")


def _gguf_value(v):
    """KV の値を報告用に (長い配列はハッシュと長さ)。"""
    if isinstance(v, (bytes, bytearray)):
        return {"type": "bytes", "len": len(v), "sha256": _sha256_bytes(bytes(v))}
    if isinstance(v, list) and len(v) > 16:
        return {"type": "array", "len": len(v), "sha256": _sha256_bytes(_canon(v).encode())}
    if hasattr(v, "tolist"):
        return _gguf_value(v.tolist())
    return v


def gguf_metadata(path: str) -> dict:
    """GGUF の KV を読み、tokenizer・chat template・その他に分けて返す (本文込み。報告には直接載せない)。

    KV は自前のヘッダの読み取り (``gguf_layout.read_metadata``) で読む (2026-11-28 まで gguf パッケージの
    ``GGUFReader``。値の形は同じ)。テンソルの情報を読まないので、gguf パッケージが知らないテンソルの型を含む
    GGUF でも比べられる (構造は ``gguf_structure_undetermined``)。形式に合わなければ ``GGUFLayoutError``。
    gguf パッケージが無いときは ImportError のまま (要る / 要らないの仕様は変えていない)。"""
    from ..core import io_gguf
    if not io_gguf.HAVE_GGUF:
        raise ImportError("gguf package missing")
    md = gguf_layout.read_metadata(path)
    raw = md["kv"]

    def field(k):
        v = raw.get(k)
        return None if v is gguf_layout.UNDECODABLE else v
    kv, tmpl, special, arrays = {}, {}, {}, {}
    for k in sorted(raw):
        if k.startswith("GGUF."):
            continue
        if k in GGUF_TOKEN_KEYS:
            continue
        v = field(k)
        if k.startswith("tokenizer.chat_template"):
            if isinstance(v, str):
                tmpl[k] = v
            continue
        if GGUF_SPECIAL_RE.match(k):
            special[k] = v
        if isinstance(v, list) and len(v) > 16 and not k.startswith("tokenizer."):
            arrays[k] = v                    # 層ごとの値など (kv にはハッシュで入る。対応表の比較に使う)
        kv[k] = _gguf_value(v)
    toks = field("tokenizer.ggml.tokens") or []
    return {"path": os.path.abspath(path), "kv": kv, "templates": tmpl, "special": special,
            "tokens": list(toks), "token_type": list(field("tokenizer.ggml.token_type") or []),
            "merges": list(field("tokenizer.ggml.merges") or []),
            "scores": [float(x) for x in (field("tokenizer.ggml.scores") or [])],
            "tokenizer_model": field("tokenizer.ggml.model"),
            "tokenizer_pre": field("tokenizer.ggml.pre"),
            "split": gguf_layout.split_info(raw), "arrays": arrays,
            "has_tokens": "tokenizer.ggml.tokens" in raw}


def _gguf_describe(m: dict) -> dict:
    return {"path": m["path"], "tokenizer_model": m["tokenizer_model"],
            "tokenizer_pre": m["tokenizer_pre"], "n_tokens": len(m["tokens"]),
            "tokens_sha256_in_id_order": _sha256_bytes("\n".join(m["tokens"]).encode("utf-8")),
            "n_merges": len(m["merges"]),
            "merges_sha256": _sha256_bytes("\n".join(m["merges"]).encode("utf-8")),
            "templates": {k: {"sha256": _sha256_bytes(v.encode("utf-8")),
                              "normalized_sha256": _sha256_bytes(normalize_template(v).encode("utf-8")),
                              "n_lines": len(normalize_template(v).split("\n"))}
                          for k, v in sorted(m["templates"].items())},
            "special": dict(sorted(m["special"].items())), "n_kv": len(m["kv"])}


def _id_token_diff(ta: list, tb: list) -> dict:
    """ID 順のトークン列どうしの比較 (文字列は出さない)。"""
    n = min(len(ta), len(tb))
    changed = [i for i in range(n) if ta[i] != tb[i]]
    return {"n_base": len(ta), "n_deriv": len(tb),
            "token_at_id_changed": {**_range_summary(changed),
                                    "tokens_deriv": token_summary(tb[i] for i in changed)},
            "ids_only_in_base": _range_summary(range(n, len(ta))),
            "ids_only_in_deriv": {**_range_summary(range(n, len(tb))),
                                  "tokens": token_summary(tb[n:])}}


def _list_diff(a: list, b: list) -> dict:
    sa, sb = set(a), set(b)
    return {"n_base": len(a), "n_deriv": len(b), "n_added": len(sb - sa),
            "n_removed": len(sa - sb), "order_identical": a == b}


def gguf_metadata_diff(a: dict, b: dict) -> tuple:
    """gguf_metadata どうしの比較。(差分, 所見のリスト)。"""
    findings: list = []
    out = {}
    td = _id_token_diff(a["tokens"], b["tokens"])
    out["tokens"] = td
    n_tok = td["token_at_id_changed"]["count"] + td["ids_only_in_base"]["count"] \
        + td["ids_only_in_deriv"]["count"]
    if n_tok:
        _warn(findings, "warning", "gguf_tokens_changed", "tokenizer.ggml.tokens",
              {"n_differences": n_tok})
    tt_changed = [i for i in range(min(len(a["token_type"]), len(b["token_type"])))
                  if a["token_type"][i] != b["token_type"][i]]
    out["token_type"] = {"n_base": len(a["token_type"]), "n_deriv": len(b["token_type"]),
                         "changed": _range_summary(tt_changed)}
    if tt_changed or len(a["token_type"]) != len(b["token_type"]):
        _warn(findings, "warning", "gguf_token_type_changed", "tokenizer.ggml.token_type",
              {"n_changed": len(tt_changed)})
    out["merges"] = _list_diff(a["merges"], b["merges"])
    if not out["merges"]["order_identical"]:
        _warn(findings, "warning", "gguf_merges_changed", "tokenizer.ggml.merges",
              {k: out["merges"][k] for k in ("n_added", "n_removed")})
    sc_changed = [i for i in range(min(len(a["scores"]), len(b["scores"])))
                  if a["scores"][i] != b["scores"][i]]
    out["scores"] = {"n_base": len(a["scores"]), "n_deriv": len(b["scores"]),
                     "changed": _range_summary(sc_changed)}
    if sc_changed or len(a["scores"]) != len(b["scores"]):
        _warn(findings, "warning", "gguf_scores_changed", "tokenizer.ggml.scores",
              {"n_changed": len(sc_changed)})
    tm = {}
    for k in sorted(set(a["templates"]) | set(b["templates"])):
        d = template_diff(a["templates"].get(k), b["templates"].get(k))
        tm[k] = d
        _template_findings(findings, d, k, "gguf_chat_template_changed")
    out["chat_template"] = tm
    kd = key_diff(a["kv"], b["kv"])
    for e in kd:
        if GGUF_SPECIAL_RE.match(e["key"]):
            e["warn"] = "special_token"
            _warn(findings, "warning", "gguf_special_token_changed", e["key"],
                  {"change": e["change"]})
        elif GGUF_QUANT_KEYS.match(e["key"]):
            e["class"] = "quantization"
        elif e["key"].startswith("general.sampling."):
            e["warn"] = "sampling_default"
            _warn(findings, "warning", "gguf_sampling_default_changed", e["key"],
                  {"change": e["change"]})
        elif e["key"].startswith("tokenizer."):
            e["warn"] = "tokenizer"
            _warn(findings, "warning", "gguf_tokenizer_kv_changed", e["key"],
                  {"change": e["change"]})
        elif GGUF_BEHAVIOR_KV_RE.match(e["key"]):
            e["warn"] = "behavior"
            _warn(findings, "warning", "gguf_behavior_kv_changed", e["key"],
                  {"change": e["change"], "base": e.get("base"), "deriv": e.get("deriv")})
    out["kv"] = kd
    other = [e["key"] for e in kd if not e.get("warn") and e.get("class") != "quantization"]
    quant = [e["key"] for e in kd if e.get("class") == "quantization"]
    if other:
        _warn(findings, "notice", "gguf_kv_changed", "kv", {"keys": other[:MAX_LISTED]})
    if quant:
        _warn(findings, "info", "gguf_quantization_kv_changed", "kv", {"keys": quant})
    return out, findings


def _hf_id_tokens(root: str):
    """HF の tokenizer.json → ID 順のトークン列 (欠番は None)。"""
    j, err = _read_json(os.path.join(root, "tokenizer.json"))
    if not isinstance(j, dict):
        return None, None, err or "no tokenizer.json"
    vm, _ = _vocab_map(j.get("model") or {})
    for e in j.get("added_tokens") or []:
        if isinstance(e, dict) and "id" in e:
            vm[str(e.get("content", ""))] = int(e["id"])
    n = max(vm.values()) + 1 if vm else 0
    lst = [None] * n
    for t, i in vm.items():
        lst[i] = t
    return lst, _merges_list(j.get("model") or {}), None


# config.json の挙動キー → GGUF の {arch}.* キー (convert_hf_to_gguf.py の書き出しに対応する名前)。
# 値は数値として比べる (GGUF は float32 で持つので相対 1e-6 まで同じとみなす)
HF_GGUF_CONFIG_MAP = (
    (("max_position_embeddings",), "context_length"),
    (("hidden_size",), "embedding_length"),
    (("intermediate_size",), "feed_forward_length"),
    (("num_hidden_layers",), "block_count"),
    (("num_attention_heads",), "attention.head_count"),
    (("num_key_value_heads",), "attention.head_count_kv"),
    (("rope_theta",), "rope.freq_base"),
    (("rms_norm_eps",), "attention.layer_norm_rms_epsilon"),
    (("layer_norm_eps", "layer_norm_epsilon", "norm_eps"), "attention.layer_norm_epsilon"),
    (("head_dim",), "attention.key_length"),
    (("sliding_window",), "attention.sliding_window"),
    (("final_logit_softcapping",), "final_logit_softcapping"),
    (("attn_logit_softcapping",), "attn_logit_softcapping"),
    (("num_local_experts", "num_experts"), "expert_count"),
    (("num_experts_per_tok",), "expert_used_count"),
    (("rope_scaling.factor",), "rope.scaling.factor"),
    (("rope_scaling.original_max_position_embeddings",), "rope.scaling.original_context_length"),
)
# GGUF どうしで変われば warning にする (挙動に効く) KV: {arch}.* 全体と、次の general.* 以外
GGUF_BEHAVIOR_KV_RE = re.compile(r"^(?!general\.|tokenizer\.|quantize\.)[a-z0-9_]+\.")


def _cfg_get(cfg: dict, key: str):
    """config から key (ドット区切り) を引く。最上位に無ければ text_config の中。"""
    for root in (cfg, cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else None):
        if not isinstance(root, dict):
            continue
        cur = root
        ok = True
        for part in key.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                ok = False
                break
        if ok:
            return cur
    return None


def _num_equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if a == b:
            return True
        return abs(a - b) <= 1e-6 * max(abs(a), abs(b))
    return _canon(a) == _canon(b)


def _int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _gemma4_full_attention_value(cfg: dict, global_key: str, field: str):
    """gemma4 の全体注意の層の値: ``global_key`` が無く ``per_layer_config`` があれば、その中で最初 (辞書の順) の
    全体注意の層 (``layer_types``) の ``field`` (llama.cpp ``Gemma4Model.set_gguf_parameters`` と同じ探し方)。"""
    v = _cfg_get(cfg, global_key)
    plc, lt = _cfg_get(cfg, "per_layer_config"), _cfg_get(cfg, "layer_types")
    if v is not None or not isinstance(plc, dict) or not isinstance(lt, list):
        return v, global_key
    for idx, lc in plc.items():
        try:
            i = int(idx)
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(lt) and lt[i] == "full_attention" and isinstance(lc, dict) and field in lc:
            return lc[field], f"per_layer_config.{field} (first full_attention layer)"
    return None, global_key


def _gemma4_expectations(cfg: dict, ctx: dict) -> dict:
    """gemma4 の書き出し (llama.cpp ``conversion/gemma.py`` の ``Gemma4Model.set_gguf_parameters``、
    2026-11-28 / 11-29 の master で確認) に合わせた期待値。{GGUF の接尾辞: (HF のキーの説明, 期待値)}。

    - ``attention.key_length`` は全体注意の層の head_dim (``global_head_dim``。無ければ ``per_layer_config`` の
      最初の全体注意の層の ``head_dim``)、``attention.key_length_swa`` がスライド窓の層の ``head_dim``。
    - ``attention.head_count_kv`` は層ごとの配列 (スライド窓の層 = ``num_key_value_heads``、全体注意の層 =
      ``num_global_key_value_heads``。無ければ ``per_layer_config`` の最初の全体注意の層の ``num_key_value_heads``。
      ``layer_types`` の順)。どちらにも無ければ書き出しは 1 つの値 (``num_key_value_heads``) なので、汎用の
      対応表のまま比べる。"""
    out: dict = {}
    hd = _cfg_get(cfg, "head_dim")
    ghd, ghd_key = _gemma4_full_attention_value(cfg, "global_head_dim", "head_dim")
    out["attention.key_length"] = (ghd_key, ghd)                  # None なら比べない
    if hd is not None:
        out["attention.key_length_swa"] = ("head_dim", hd)
    kv, lt = _cfg_get(cfg, "num_key_value_heads"), _cfg_get(cfg, "layer_types")
    gkv, gkv_key = _gemma4_full_attention_value(cfg, "num_global_key_value_heads", "num_key_value_heads")
    if kv is not None and gkv is not None and isinstance(lt, list) and lt:
        out["attention.head_count_kv"] = (
            f"num_key_value_heads/{gkv_key} by layer_types",
            [kv if t == "sliding_attention" else gkv for t in lt])
    return out


def _mla_key_length(cfg: dict):
    kl, qr = _cfg_get(cfg, "kv_lora_rank"), _cfg_get(cfg, "qk_rope_head_dim")
    return ("kv_lora_rank+qk_rope_head_dim", kl + qr if _int(kl) and _int(qr) else None)


def _glm5next_expectations(cfg: dict, ctx: dict) -> dict:
    """glm5-next の書き出し (llama.cpp ``conversion/glm.py`` の ``Glm5NextModel``、2026-11-29 の master で確認)。

    - ``attention.key_length`` = ``kv_lora_rank + qk_rope_head_dim`` (MLA)。
    - ``attention.head_count_kv`` は層ごとの配列: ``layer_types`` が ``linear_attention`` の層は 0、ほかは 1。
      MTP の層 (``block_count`` に足した分) は 1 を足す。"""
    out = {"attention.key_length": _mla_key_length(cfg)}
    lt, nh = _cfg_get(cfg, "layer_types"), _cfg_get(cfg, "num_hidden_layers")
    if isinstance(lt, list) and _int(nh) and len(lt) == nh:
        out["attention.head_count_kv"] = (
            "layer_types (linear_attention -> 0, other -> 1) + 1 per MTP layer",
            [0 if t == "linear_attention" else 1 for t in lt] + [1] * ctx.get("n_mtp", 0))
    else:
        out["attention.head_count_kv"] = ("layer_types", None)
    return out


def _raon1_expectations(cfg: dict, ctx: dict) -> dict:
    """raon1 の書き出し (llama.cpp ``conversion/raon1_mini.py`` の ``Raon1MiniModel``、2026-11-29 の master で確認)。

    - ``attention.key_length`` = ``kv_lora_rank + qk_rope_head_dim`` (MLA)。
    - ``attention.head_count_kv`` は層ごとの配列: ``rda_config.rda_layers`` (1 始まり) の層は 0、ほかは 1。
      古い形 (``linear_attn_config``) の層の一覧のキーは確かめていないので比べない。
    - MTP の層は書き出さない (``num_hidden_layers`` 以降の層を落とす) ので ``block_count`` は汎用の対応表のまま。"""
    out = {"attention.key_length": _mla_key_length(cfg)}
    rc, nh = _cfg_get(cfg, "rda_config"), _cfg_get(cfg, "num_hidden_layers")
    rda = rc.get("rda_layers") if isinstance(rc, dict) else None
    if isinstance(rda, list) and _int(nh):
        out["attention.head_count_kv"] = ("rda_config.rda_layers (-> 0, other -> 1)",
                                          [0 if i + 1 in rda else 1 for i in range(nh)])
    else:
        out["attention.head_count_kv"] = ("rda_config.rda_layers", None)
    return out


def _lfm3_expectations(cfg: dict, ctx: dict) -> dict:
    """lfm3 の書き出し (llama.cpp ``conversion/lfm3.py`` の ``LFM3Model``、2026-11-29 の master で確認):
    ``num_key_value_heads`` を層ごとの配列 (``layer_types`` が ``conv`` の層は 0) に置き換えてから書き出す。"""
    kv, lt = _cfg_get(cfg, "num_key_value_heads"), _cfg_get(cfg, "layer_types")
    if kv is None or not isinstance(lt, list) or not lt:
        return {}
    return {"attention.head_count_kv": ("num_key_value_heads by layer_types (conv -> 0)",
                                        [kv if t != "conv" else 0 for t in lt])}


# アーキテクチャごとの差し替え: general.architecture → 関数 ((config, ctx) → {接尾辞: (HF のキー, 期待値)})。
# 返した接尾辞は汎用の対応表 (HF_GGUF_CONFIG_MAP) の同じ接尾辞を置き換える (期待値が None なら比べない)。
# ctx: {"n_mtp": block_count に足した MTP の層数 (足していなければ 0)}
HF_GGUF_ARCH_OVERRIDES = {"gemma4": _gemma4_expectations, "glm5-next": _glm5next_expectations,
                          "raon1": _raon1_expectations, "lfm3": _lfm3_expectations}

# MTP (次トークン予測の追加層) を block_count に足して書き出し、足した層数を {arch}.nextn_predict_layers に書く
# アーキテクチャ → 原盤の config の MTP の層数のキー。llama.cpp の master (2026-11-29) で確認: qwen35 / qwen35moe /
# qwen4exp は ``conversion/qwen.py`` の ``_QwenMtpMixin`` (block_count = num_hidden_layers + mtp_num_hidden_layers、
# nextn_predict_layers = block_count - num_hidden_layers)、glm5-next は ``conversion/glm.py`` の ``Glm5NextModel``
# (block_count += num_nextn_predict_layers)。ほかのアーキテクチャ (deepseek4 は nextn_predict_layers を持つが block_count に
# 足さない、gemma4-assistant は意味が違う) は足さない
GGUF_MTP_BLOCK_COUNT_ARCHS = {"qwen35": "mtp_num_hidden_layers", "qwen35moe": "mtp_num_hidden_layers",
                              "qwen4exp": "mtp_num_hidden_layers", "glm5-next": "num_nextn_predict_layers"}

# 下書き用 (投機的デコード) のモデル: 自分の config (下書きのリポジトリ) から書き出す (llama.cpp の master
# (2026-11-29) で確認: ``conversion/qwen.py`` の ``DFlashModel``、``conversion/gemma.py`` の ``Gemma4AssistantModel``)。
# 原盤の config の architectures にこれらが無い (原盤が本体のモデル) なら、設定値は対応しないので比べない
GGUF_DRAFT_ARCHS = {"dflash": ("DFlashDraftModel", "DFlash2DraftModel"),
                    "gemma4-assistant": ("Gemma4AssistantForCausalLM", "Gemma4UnifiedAssistantForCausalLM")}


def _mtp_block_count(arch: str, cfg: dict, m: dict):
    """MTP の層の分を block_count に足して比べるか。足さないなら None、足すなら記録 (detail)。

    足すのは、GGUF の ``{arch}.nextn_predict_layers`` が正の整数で、原盤の config の MTP の層数のキーがあり、その値以下の
    ときだけ (原盤に無い MTP の層を GGUF が持つ形は今までどおり block_count の違いとして出す)。"""
    hk = GGUF_MTP_BLOCK_COUNT_ARCHS.get(arch)
    if hk is None:
        return None
    gk = f"{arch}.nextn_predict_layers"
    n = m["kv"].get(gk)
    nh, hm = _cfg_get(cfg, "num_hidden_layers"), _cfg_get(cfg, hk)
    if not (_int(n) and n > 0 and _int(nh) and _int(hm) and n <= hm):
        return None
    return {"gguf_key": f"{arch}.block_count", "nextn_key": gk, "nextn_predict_layers": n,
            "hf_num_hidden_layers": nh, "hf_mtp_key": hk, "hf_mtp_layers": hm, "expected_block_count": nh + n}


def hf_config_vs_gguf(hf_root: str, m: dict) -> tuple:
    """config.json の挙動キーと GGUF の {arch}.* KV を対応表で突き合わせる。(比較, 所見)。

    - MTP の層の分 (``GGUF_MTP_BLOCK_COUNT_ARCHS``): block_count を「原盤の num_hidden_layers + GGUF の
      nextn_predict_layers」と比べ、notice ``gguf_block_count_includes_mtp`` に何を足したかを残す。
    - 下書き用のモデル (``GGUF_DRAFT_ARCHS``) で原盤の architectures が下書き用でない: 設定値を比べず notice
      ``gguf_draft_model_config_not_compared``。"""
    findings: list = []
    cfg, err = _read_json(os.path.join(hf_root, "config.json"))
    arch = m["kv"].get("general.architecture")
    out = {"architecture": arch, "compared": [], "differ": [], "missing_in_gguf": []}
    if not isinstance(cfg, dict) or not isinstance(arch, str):
        out["error"] = err or ("no general.architecture" if not isinstance(arch, str) else "no config")
        return out, findings
    if arch in GGUF_DRAFT_ARCHS:
        ba = cfg.get("architectures")
        ba = [a for a in ba if isinstance(a, str)] if isinstance(ba, list) else []
        if not set(ba) & set(GGUF_DRAFT_ARCHS[arch]):
            out["not_compared"] = "draft_model_config"
            _warn(findings, "notice", "gguf_draft_model_config_not_compared", "config.json",
                  {"architecture": arch, "base_architectures": ba[:MAX_LISTED],
                   "draft_hf_architectures": list(GGUF_DRAFT_ARCHS[arch]),
                   "note": "a draft model is converted from its own config; the base config is not the "
                           "one it was converted from, so config values were not compared (tokenizer and "
                           "chat template are still compared)"})
            return out, findings
    mtp = _mtp_block_count(arch, cfg, m)
    ov = HF_GGUF_ARCH_OVERRIDES.get(arch, lambda c, x: {})(cfg, {"n_mtp": mtp["nextn_predict_layers"]
                                                                 if mtp else 0})
    if mtp:
        ov["block_count"] = (f"num_hidden_layers+{mtp['nextn_key']}", mtp["expected_block_count"])
        out["mtp"] = mtp
        _warn(findings, "notice", "gguf_block_count_includes_mtp", mtp["gguf_key"], dict(mtp))
    pairs = []
    for hf_keys, suffix in HF_GGUF_CONFIG_MAP:
        if suffix in ov:
            continue
        hv, hk = None, None
        for k in hf_keys:
            v = _cfg_get(cfg, k)
            if v is not None:
                hv, hk = v, k
                break
        pairs.append((suffix, hk, hv))
    pairs.extend((suffix, hk, hv) for suffix, (hk, hv) in ov.items())
    for suffix, hk, hv in pairs:
        if hv is None:
            continue
        gk = f"{arch}.{suffix}"
        gv = m["kv"].get(gk)
        if isinstance(gv, dict):                # 長い配列 (層ごとの値など) はハッシュで来る
            gv = (m.get("arrays") or {}).get(gk)
        ent = {"hf_key": hk, "gguf_key": gk, "hf": _short(hv), "gguf": _short(gv)}
        if gk not in m["kv"]:
            out["missing_in_gguf"].append(ent)
            continue
        out["compared"].append(gk)
        if isinstance(hv, list) or isinstance(gv, list):
            same = _canon(hv) == _canon(gv) or (isinstance(gv, list) and not isinstance(hv, list)
                                                and all(_num_equal(hv, x) for x in gv))
        else:
            same = _num_equal(hv, gv)
        if not same:
            out["differ"].append(ent)
            _warn(findings, "warning", "gguf_config_differs_from_hf", gk,
                  {"hf_key": hk, "hf": _short(hv), "gguf": _short(gv)})
    if out["missing_in_gguf"]:
        _warn(findings, "info", "gguf_config_key_absent", "config.json",
              {"keys": [e["gguf_key"] for e in out["missing_in_gguf"]]})
    return out, findings


def _hf_named_templates(hf_root: str) -> dict:
    """HF フォルダの chat template を名前ごとに (既定は "default")。transformers の優先順に、
    chat_template.jinja > chat_template.json > tokenizer_config.json。名前つきは
    additional_chat_templates/<名前>.jinja と、リスト / 辞書形式の chat_template。"""
    files = {rel: {"category": classify(rel)} for rel in _walk(hf_root)
             if classify(rel) in ("chat_template", "tokenizer")}
    ht = _templates_of(hf_root, files)
    out, src = {}, {}
    for k in ("tokenizer_config.json#chat_template", "chat_template.json", "chat_template.jinja"):
        if k in ht:
            out["default"], src["default"] = ht[k], k        # 後のものほど優先
    for k, v in sorted(ht.items()):
        name = None
        if k.startswith("tokenizer_config.json#chat_template."):
            name = k.split("#chat_template.", 1)[1]
        elif k.startswith("chat_template.json#"):
            name = k.split("#", 1)[1]
        elif k.startswith("additional_chat_templates/") and k.endswith(".jinja"):
            name = k[len("additional_chat_templates/"):-len(".jinja")]
        if name is None:
            continue
        if name == "default" and "default" in out:
            continue
        out[name], src[name] = v, k
    return {"templates": out, "sources": src}


# general.type がこれらの GGUF は言語モデルの本体でない (llama.cpp の gguf-py ``GGUFType``: model / adapter / imatrix /
# mmproj)。tokenizer を持たないので原盤の tokenizer・テンプレートと比べない
GGUF_NON_MODEL_TYPES = {"mmproj", "adapter", "imatrix"}
# 言語モデルの config と対応しないアーキテクチャ (画像・音声の投影器)。設定値も比べない
GGUF_NON_LM_ARCHS = {"clip"}


def _gguf_without_tokenizer(m: dict) -> bool:
    """tokenizer を持たない GGUF (``tokenizer.ggml.tokens`` が無いか、``general.type`` が mmproj / adapter / imatrix)。"""
    return not m.get("has_tokens", bool(m.get("tokens"))) \
        or m["kv"].get("general.type") in GGUF_NON_MODEL_TYPES


def _ids(v) -> list:
    if isinstance(v, list):
        return [x for x in v if _int(x)]
    return [v] if _int(v) else []


def _hf_token_id(hf_root: str, tok) -> int | None:
    """tokenizer_config.json の特殊トークンの文字列 (か {"content": ...}) を ID に直す (tokenizer.json の
    added_tokens → 語彙 → tokenizer_config.json の added_tokens_decoder の順)。"""
    if isinstance(tok, dict):
        tok = tok.get("content")
    if not isinstance(tok, str):
        return None
    j, _ = _read_json(os.path.join(hf_root, "tokenizer.json"))
    if isinstance(j, dict):
        for e in j.get("added_tokens") or []:
            if isinstance(e, dict) and e.get("content") == tok and _int(e.get("id")):
                return e["id"]
        vm, _ = _vocab_map(j.get("model") or {})
        if _int(vm.get(tok)):
            return vm[tok]
    tc, _ = _read_json(os.path.join(hf_root, "tokenizer_config.json"))
    atd = tc.get("added_tokens_decoder") if isinstance(tc, dict) else None
    if isinstance(atd, dict):
        for k, e in atd.items():
            if isinstance(e, dict) and e.get("content") == tok:
                try:
                    return int(k)
                except (TypeError, ValueError):
                    continue
    return None


def _hf_eos_sources(hf_root: str) -> dict:
    """原盤の中の終了トークンの ID: {出所: [ID]} (config.json の最上位と text_config、generation_config.json (配列の
    こともある)、tokenizer_config.json の eos_token を tokenizer.json などで ID に直したもの)。"""
    src: dict = {}
    cfg, _ = _read_json(os.path.join(hf_root, "config.json"))
    if isinstance(cfg, dict):
        if _ids(cfg.get("eos_token_id")):
            src["config.json#eos_token_id"] = _ids(cfg.get("eos_token_id"))
        tc = cfg.get("text_config")
        if isinstance(tc, dict) and _ids(tc.get("eos_token_id")):
            src["config.json#text_config.eos_token_id"] = _ids(tc.get("eos_token_id"))
    gen, _ = _read_json(os.path.join(hf_root, "generation_config.json"))
    if isinstance(gen, dict) and _ids(gen.get("eos_token_id")):
        src["generation_config.json#eos_token_id"] = _ids(gen.get("eos_token_id"))
    tcj, _ = _read_json(os.path.join(hf_root, "tokenizer_config.json"))
    if isinstance(tcj, dict) and tcj.get("eos_token") is not None:
        i = _hf_token_id(hf_root, tcj.get("eos_token"))
        if i is not None:
            src["tokenizer_config.json#eos_token"] = [i]
    return src


def gguf_vs_hf(hf_root: str, m: dict) -> tuple:
    """HF フォルダ (tokenizer.json、chat template、config) と GGUF のメタデータの比較。

    tokenizer を持たない GGUF (``_gguf_without_tokenizer``。mmproj・imatrix・LoRA・埋め込みだけの GGUF など) は、語彙・
    merges・テンプレート・特殊トークンを比べず、notice ``gguf_no_tokenizer_not_compared`` を 1 件出す (テンプレートを
    持っていれば全文の目印は数える)。``general.type`` が mmproj / adapter / imatrix か、アーキテクチャが clip など
    (``GGUF_NON_LM_ARCHS``) なら設定値も比べない。``out["metadata_compared"]`` は原盤と 1 つでも比べたか。

    終了トークン: GGUF の ``tokenizer.ggml.eos_token_id`` が原盤のどれかの出所 (``_hf_eos_sources``) と合えば warning に
    しない。原盤の出所どうしが食い違えば notice ``base_eos_token_sources_differ``。"""
    findings: list = []
    out = {}
    if _gguf_without_tokenizer(m):
        gtype, arch = m["kv"].get("general.type"), m["kv"].get("general.architecture")
        cfg_ok = gtype not in GGUF_NON_MODEL_TYPES and isinstance(arch, str) and arch not in GGUF_NON_LM_ARCHS
        not_cmp = ["tokens", "merges", "chat_template", "special_tokens"] + ([] if cfg_ok else ["config"])
        if cfg_ok:
            cc, cf = hf_config_vs_gguf(hf_root, m)
            out["config"] = cc
            findings.extend(cf)
        for k, v in sorted(m["templates"].items()):
            findings.extend(tmk.findings(template_only(v)["markers"], k))
        _warn(findings, "notice", "gguf_no_tokenizer_not_compared", "tokenizer.ggml.tokens",
              {"general_type": gtype, "general_architecture": arch,
               "has_tokens": bool(m.get("has_tokens")), "not_compared": not_cmp,
               "note": "this GGUF carries no tokenizer (projector / adapter / importance matrix / partial "
                       "file); its tokenizer and chat template were not compared with the base"
                       + ("" if cfg_ok else "; its architecture does not correspond to the base language "
                                            "model config, so config values were not compared either")})
        out["skipped"] = "no_tokenizer"
        out["not_compared"] = not_cmp
        out["metadata_compared"] = bool(cfg_ok and out["config"].get("compared"))
        return out, findings
    toks, merges, err = _hf_id_tokens(hf_root)
    if toks is None:
        out["tokens"] = {"error": err}
    else:
        gt = m["tokens"]
        n = min(len(toks), len(gt))
        changed = [i for i in range(n) if toks[i] is not None and toks[i] != gt[i]]
        hf_missing = [i for i in range(n) if toks[i] is None]
        out["tokens"] = {
            "n_hf": len(toks), "n_gguf": len(gt),
            "token_at_id_changed": {**_range_summary(changed),
                                    "tokens_gguf": token_summary(gt[i] for i in changed)},
            "ids_unassigned_in_hf": _range_summary(hf_missing),
            "ids_only_in_hf": _range_summary(range(n, len(toks))),
            "ids_only_in_gguf": {**_range_summary(range(n, len(gt))),
                                 "tokens": token_summary(gt[n:])}}
        if changed or len(toks) > len(gt):
            _warn(findings, "warning", "gguf_tokens_differ_from_hf", "tokenizer.ggml.tokens",
                  {"n_changed": len(changed), "n_only_in_hf": max(0, len(toks) - len(gt))})
        if len(gt) > len(toks):
            _warn(findings, "notice", "gguf_extra_token_ids", "tokenizer.ggml.tokens",
                  {"count": len(gt) - len(toks)})
        out["merges"] = _list_diff(merges or [], m["merges"])
        if merges and not out["merges"]["order_identical"]:
            _warn(findings, "warning", "gguf_merges_differ_from_hf", "tokenizer.ggml.merges",
                  {k: out["merges"][k] for k in ("n_added", "n_removed")})
    hn = _hf_named_templates(hf_root)
    names = sorted(set(hn["templates"]) | {
        "default" if k == "tokenizer.chat_template" else k[len("tokenizer.chat_template."):]
        for k in m["templates"]})
    ct = {}
    for name in names:
        gk = "tokenizer.chat_template" if name == "default" else f"tokenizer.chat_template.{name}"
        d = template_diff(hn["templates"].get(name), m["templates"].get(gk))
        ct[name] = {"hf_source": hn["sources"].get(name), "gguf_key": gk, "diff": d}
        _template_findings(findings, d, gk, "gguf_chat_template_differs_from_hf")
    out["chat_template"] = ct
    cc, cf = hf_config_vs_gguf(hf_root, m)
    out["config"] = cc
    findings.extend(cf)
    # 特殊トークン ID: HF の config.json / generation_config.json / tokenizer_config.json と比べる
    hf_ids = {}
    for fn in ("config.json", "generation_config.json"):
        j, _ = _read_json(os.path.join(hf_root, fn))
        if isinstance(j, dict):
            for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
                if k in j and j[k] is not None:
                    v = j[k]
                    hf_ids.setdefault(k, set()).update(v if isinstance(v, list) else [v])
    eos_src = _hf_eos_sources(hf_root)
    for v in eos_src.values():
        hf_ids.setdefault("eos_token_id", set()).update(v)
    sp = []
    for k in ("bos_token_id", "eos_token_id", "pad_token_id"):
        gk = f"tokenizer.ggml.{k}"
        gv = m["special"].get(gk)
        hv = sorted(hf_ids.get(k, set()))
        ent = {"key": k, "gguf": gv, "hf": hv,
               "consistent": (gv is None and not hv) or (gv in hv if hv else gv is None)}
        if k == "eos_token_id":
            ent["hf_sources"] = eos_src
        sp.append(ent)
        if hv and gv is not None and gv not in hv:
            _warn(findings, "warning", "gguf_special_token_differs_from_hf", gk,
                  {"gguf": gv, "hf": hv})
    if len({tuple(sorted(v)) for v in eos_src.values()}) > 1:
        _warn(findings, "notice", "base_eos_token_sources_differ", "tokenizer.ggml.eos_token_id",
              {"sources": eos_src, "gguf": m["special"].get("tokenizer.ggml.eos_token_id"),
               "gguf_matches": [s for s, v in sorted(eos_src.items())
                                if m["special"].get("tokenizer.ggml.eos_token_id") in v]})
    out["special_tokens"] = sp
    out["metadata_compared"] = True
    return out, findings


def _structure_findings(findings: list, st: dict, path: str) -> None:
    """GGUF の構造の検査 (gguf_layout.inspect_structure) を所見にする。

    - 末尾の余り: 先頭が実行ファイル・アーカイブ・スクリプトの形式か、余りの中にそれらの目印がある → danger
      (``gguf_trailing_executable_or_archive``)。すべて 0 で整列の単位より短い → notice
      (``gguf_trailing_zero_padding``)。それ以外の余り → warning (``gguf_trailing_bytes``)。
    - すき間 (整列の詰め物) に 0 以外のバイト → warning (``gguf_padding_nonzero``)。その中に実行ファイルなどの
      目印 → danger (``gguf_padding_executable_or_archive``)。整列の単位以上の 0 のすき間 → notice。
    - テンソルの範囲の重なり・ファイルの大きさを超える範囲 → warning、整列していない offset → notice。
    - 読めない・型の大きさが分からない → warning (``gguf_structure_undetermined``。判定できない理由つき)。
    - ggml の上限 (4) を超える次元数のテンソル → notice (``gguf_tensor_many_dims``。件数と最大の次元数)。
    - すき間の走査を上限で省いた → すき間の所見の detail に ``scan_truncated`` と ``scanned_bytes``。"""
    if not st.get("readable"):
        _warn(findings, "warning", "gguf_structure_undetermined", path, {"reason": st.get("reason")})
        return
    tr, gp, tt = st["trailing"], st["gaps"], st["tensors"]
    if not tr.get("determined"):
        _warn(findings, "warning", "gguf_structure_undetermined", path,
              {"reason": tr.get("reason"), "unknown_types": tt.get("unknown_types")})
    elif tr["present"]:
        det = {k: tr[k] for k in ("start", "n_bytes", "sha256", "all_zero", "head_kind", "embedded_kinds")}
        dang = tr["head_kind"] in gguf_layout.DANGEROUS_KINDS or bool(
            set(tr["embedded_kinds"]) & gguf_layout.DANGEROUS_KINDS)
        if dang:
            _warn(findings, "danger", "gguf_trailing_executable_or_archive", path, det)
        elif tr["all_zero"] and tr["n_bytes"] < st["alignment"]:
            _warn(findings, "notice", "gguf_trailing_zero_padding", path, det)
        else:
            _warn(findings, "warning", "gguf_trailing_bytes", path, det)
    if gp.get("determined"):
        det = {k: gp[k] for k in ("n_regions", "n_nonzero_regions", "nonzero_bytes", "total_bytes",
                                  "max_bytes", "embedded_kinds")}
        det.update(_gap_truncation_detail(gp))
        if gp["n_nonzero_regions"]:
            if set(gp["embedded_kinds"]) & gguf_layout.DANGEROUS_KINDS:
                _warn(findings, "danger", "gguf_padding_executable_or_archive", path, det)
            else:
                _warn(findings, "warning", "gguf_padding_nonzero", path, det)
        elif gp["n_regions_ge_alignment"]:
            _warn(findings, "notice", "gguf_gap_oversized", path,
                  {"n_regions_ge_alignment": gp["n_regions_ge_alignment"], "max_bytes": gp["max_bytes"],
                   "alignment": st["alignment"], **_gap_truncation_detail(gp)})
    if tt.get("n_many_dims"):
        _warn(findings, "notice", "gguf_tensor_many_dims", path,
              {"n_tensors": tt["n_many_dims"], "max_n_dims": tt["max_n_dims"],
               "limit": gguf_layout.GGML_MAX_DIMS})
    if tt["n_overlapping"]:
        _warn(findings, "warning", "gguf_tensor_overlap", path, {"n_overlapping": tt["n_overlapping"]})
    if tt["n_out_of_file"]:
        _warn(findings, "warning", "gguf_tensor_out_of_file", path,
              {"n_out_of_file": tt["n_out_of_file"], "file_size": st["file_size"], "data_end": st["data_end"]})
    if tt["n_misaligned"]:
        _warn(findings, "notice", "gguf_tensor_misaligned", path,
              {"n_misaligned": tt["n_misaligned"], "alignment": st["alignment"]})


def _gap_truncation_detail(gp: dict) -> dict:
    """すき間の走査を上限で省いたときだけ、所見の detail に足すもの (省かなければ空)。"""
    if not gp.get("scan_truncated"):
        return {}
    return {"scan_truncated": True, "scanned_bytes": gp["scanned_bytes"],
            "n_truncated_regions": gp["n_truncated_regions"]}


def st_structure_findings(st: dict, path: str) -> list:
    """safetensors の構造の検査 (safetensors_layout.inspect) を所見にする (GGUF の ``_structure_findings`` と対)。

    公式の実装は余り・すき間・重なり・大きさの不一致を拒否する (正規のファイルには存在しないはず) ので、GGUF で
    notice にしていた「0 だけの短い余り」「0 だけのすき間」も warning にする。
    - 末尾の余り: 先頭が実行ファイル・アーカイブ・スクリプトの形式か、中にそれらの目印 → danger
      (``safetensors_trailing_executable_or_archive``)。それ以外 (0 だけを含む) → warning (``safetensors_trailing_bytes``)。
    - すき間: 中に実行ファイルなどの目印 → danger (``safetensors_gap_executable_or_archive``)、0 以外のバイト →
      warning (``safetensors_gap_nonzero``)、0 だけ → warning (``safetensors_gap``)。
    - 重なり・はみ出し・大きさの不一致・begin > end → warning。未知の dtype・読めないヘッダ → warning
      (``safetensors_structure_undetermined``。理由コードつき)。
    - ヘッダ: キーの重複 → warning、JSON のあとの空白以外のバイトか 4,096 バイト以上の詰め物 → warning
      (``safetensors_header_padding``)。ただし空白 (0x20) だけの詰め物で、データ領域の先頭が詰め物の長さより大きい
      2 のべき (1MiB まで) の倍数なら整列で説明がつくので notice (``safetensors_header_alignment_padding``)。
      先頭が ``{`` でない (空白で始まる) → notice。"""
    out: list = []
    if not st.get("readable"):
        det = {"reason": st.get("reason")}
        for k in ("header_length", "file_size", "n_bad_entries"):
            if k in st:
                det[k] = st[k]
        _warn(out, "warning", "safetensors_structure_undetermined", path, det)
        return out
    tr, gp, tt, hd = st["trailing"], st["gaps"], st["tensors"], st["header"]
    if tr["present"]:
        det = {k: tr[k] for k in ("start", "n_bytes", "sha256", "all_zero", "head_kind", "embedded_kinds")}
        if stl.is_dangerous_region(tr["embedded_kinds"], tr["head_kind"]):
            _warn(out, "danger", "safetensors_trailing_executable_or_archive", path, det)
        else:
            _warn(out, "warning", "safetensors_trailing_bytes", path, det)
    if gp["n_regions"]:
        det = {k: gp[k] for k in ("n_regions", "n_nonzero_regions", "nonzero_bytes", "total_bytes",
                                  "max_bytes", "embedded_kinds")}
        det.update(_gap_truncation_detail(gp))
        if gp["n_nonzero_regions"] and stl.is_dangerous_region(gp["embedded_kinds"]):
            _warn(out, "danger", "safetensors_gap_executable_or_archive", path, det)
        elif gp["n_nonzero_regions"]:
            _warn(out, "warning", "safetensors_gap_nonzero", path, det)
        else:
            _warn(out, "warning", "safetensors_gap", path, det)
    if tt["n_overlapping"]:
        _warn(out, "warning", "safetensors_tensor_overlap", path, {"n_overlapping": tt["n_overlapping"]})
    if tt["n_out_of_file"]:
        _warn(out, "warning", "safetensors_tensor_out_of_file", path,
              {"n_out_of_file": tt["n_out_of_file"], "file_size": st["file_size"], "data_end": st["data_end"]})
    if tt["n_size_mismatch"]:
        _warn(out, "warning", "safetensors_tensor_size_mismatch", path, {"n_size_mismatch": tt["n_size_mismatch"]})
    if tt["n_begin_after_end"]:
        _warn(out, "warning", "safetensors_tensor_bad_offsets", path,
              {"n_begin_after_end": tt["n_begin_after_end"]})
    if tt["n_unknown_dtype"]:
        _warn(out, "warning", "safetensors_structure_undetermined", path,
              {"reason": "unknown_dtype", "n_unknown_dtype": tt["n_unknown_dtype"],
               "unknown_dtypes": tt["unknown_dtypes"]})
    if hd["n_duplicate_keys"]:
        _warn(out, "warning", "safetensors_header_duplicate_key", path, {"n_duplicate_keys": hd["n_duplicate_keys"]})
    if hd["non_whitespace_after_json_bytes"] or hd["padding_bytes"] >= stl.PADDING_LIMIT:
        det = {"padding_bytes": hd["padding_bytes"], "padding_limit": stl.PADDING_LIMIT,
               "non_whitespace_after_json_bytes": hd["non_whitespace_after_json_bytes"],
               "data_start": st["data_start"], "data_start_alignment": stl.pow2_alignment(st["data_start"])}
        if stl.padding_explained_by_alignment(hd, st["data_start"]):
            det["alignment_limit"] = stl.MAX_EXPLAINED_ALIGNMENT
            _warn(out, "notice", "safetensors_header_alignment_padding", path, det)
        else:
            _warn(out, "warning", "safetensors_header_padding", path, det)
    if hd["leading_whitespace_bytes"]:
        _warn(out, "notice", "safetensors_header_leading_whitespace", path,
              {"leading_whitespace_bytes": hd["leading_whitespace_bytes"]})
    return out


SAFETENSORS_STRUCTURE_NOTE = (
    "safetensors structure: only the 8-byte header length, the JSON header and the bytes outside the "
    "tensor ranges (gaps and trailing bytes) are read (never the tensor data); the reference implementation "
    "rejects files with gaps, overlaps or trailing bytes, so these are warning (danger when they carry an "
    "executable/archive/script signature); base-side findings are listed as notice with a 'base:' prefix")


def _is_safetensors_like(path: str, cat: str) -> bool:
    """構造の検査の対象: 拡張子 .safetensors (区分 weights) と、pickle の拡張子だが中身が safetensors のもの。"""
    if cat == "weights":
        return True
    if cat != "pickle":
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
    except OSError:
        return False
    return len(head) == 8 and int.from_bytes(head, "little") < (100 << 20) and _looks_safetensors(path)


def _layout_describe(path: str, st: dict, lay: dict | None) -> dict:
    """原盤なしの GGUF の記述 (gguf パッケージを使わない。テンプレートはハッシュと行数だけ)。"""
    out = {"kind": "gguf", "path": os.path.abspath(path), "readable": bool(st.get("readable"))}
    if lay is not None:
        out.update({"architecture": lay["architecture"], "n_tensors": lay["n_tensors"],
                    "n_kv": lay["n_kv"], "version": lay["version"],
                    "templates": {k: {"sha256": _sha256_bytes(v.encode("utf-8")),
                                      "normalized_sha256": _sha256_bytes(
                                          normalize_template(v).encode("utf-8")),
                                      "n_lines": len(normalize_template(v).split("\n"))}
                                  for k, v in sorted(lay["templates"].items())}})
    return out


GGUF_STRUCTURE_NOTES = [
    "GGUF structure: the header is parsed without the gguf package; only the bytes after the last "
    "tensor (rounded up to general.alignment, default 32) and the padding between tensors are read "
    "(never the tensor data); trailing bytes are reported by offset, size, sha256, all-zero flag and "
    "format class only",
    "chat template markers (ruleset " + tmk.RULESET + ") are counted lexically without rendering the "
    "template; with a base only the markers added relative to the base are counted; matched text is "
    "never written (category, count and line numbers only)",
]
DERIV_ONLY_NOTE = ("no comparison with a base was made (--no-base): only checks that need no base were "
                   "run; a report without danger/warning findings is 'undetermined', not 'no findings'")


_SPLIT_NAME_RE = re.compile(r"^(?P<prefix>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$", re.I)


def split_set_findings(splits: list) -> list:
    """フォルダの中の分割 GGUF の一式がそろっているか。splits: [(相対パス, layout の split, テンソル数)]。

    分割かどうかは KV (``split.no`` / ``split.count``) で決める。一式へのまとめ方は、同じフォルダで、名前から
    ``-NNNNN-of-MMMMM`` を除いた部分 (この形でない名前はファイル名そのもの) と ``split.count`` が同じもの。
    番号の欠け・重複、最初の分割 (``split.no`` = 0) の欠け、``split.tensors.count`` (最初の分割の KV) と各分割の
    テンソル数の合計の不一致を notice ``gguf_split_incomplete`` にする (改変の印ではなく、一式の不足)。"""
    groups: dict = {}
    for rel, sp, n_t in splits:
        no, cnt = sp.get("no"), sp.get("count")
        if not isinstance(no, int) or not isinstance(cnt, int):
            continue
        d, name = os.path.split(rel)
        m = _SPLIT_NAME_RE.match(name)
        prefix = m.group("prefix") if m else name
        groups.setdefault((d, prefix, cnt), []).append((rel, no, sp.get("tensors.count"), n_t))
    out = []
    for (d, prefix, cnt), members in sorted(groups.items()):
        nos = sorted(no for _, no, _, _ in members)
        present = {no for no in nos if 0 <= no < cnt}
        # 欠けた番号は先頭 MAX_LISTED 個と数だけを求める (split.count の値の大きさの範囲を作らない)
        missing_head, k = [], 0
        while len(missing_head) < MAX_LISTED and k < cnt:
            if k not in present:
                missing_head.append(k)
            k += 1
        n_missing = max(0, cnt - len(present))
        counts: dict = {}
        for no in nos:
            counts[no] = counts.get(no, 0) + 1
        dup = sorted(no for no, c in counts.items() if c > 1)
        outside = sorted({no for no in nos if no < 0 or no >= cnt})
        first = [m for m in members if m[1] == 0]
        expected = first[0][2] if len(first) == 1 else None
        found = sum(m[3] for m in members)
        tensors_mismatch = expected is not None and not n_missing and not dup and expected != found
        bad_count = not 0 < cnt <= limits.MAX_GGUF_SPLIT_COUNT
        if n_missing or dup or outside or tensors_mismatch or bad_count:
            rels = sorted(m[0] for m in members)
            det = {"split_count": cnt, "n_files": len(members),
                   "missing_split_no": missing_head, "n_missing": n_missing,
                   "duplicate_split_no": dup[:MAX_LISTED],
                   "out_of_range_split_no": outside[:MAX_LISTED],
                   "first_split_present": bool(first),
                   "tensors_count_expected": expected, "tensors_count_found": found,
                   "files": rels[:MAX_LISTED]}
            if bad_count:
                det["split_count_out_of_range"] = True
            out.append({"level": "warning" if bad_count else "notice", "kind": "gguf_split_incomplete",
                        "path": rels[0], "detail": det})
    return out


def _unreadable_detail(e: Exception) -> dict:
    """読めない GGUF の所見の detail (例外の型と、自前の読み取りの理由コード)。"""
    d = {"error": type(e).__name__}
    if getattr(e, "reason", None):
        d["reason"] = e.reason
    return d


def run_files_gguf(base: str | None, deriv: str) -> dict:
    """GGUF のメタデータ検査 (check = "files.gguf")。base は .gguf か HF フォルダ、deriv は .gguf。

    base が None なら原盤なしの点検 (mode = "deriv_only"): 構造の検査とテンプレートの全文の目印だけを行い、
    gguf パッケージを使わない。原盤がある場合も構造の検査は gguf パッケージを使わずに行う。"""
    st, lay = gguf_layout.structure(deriv)
    sname = os.path.basename(deriv)
    order = {"danger": 0, "warning": 1, "notice": 2, "info": 3}
    if base is None:
        findings: list = []
        _structure_findings(findings, st, sname)
        tm = {}
        for k, v in sorted(((lay or {}).get("templates") or {}).items()):
            tm[k] = template_only(v)
            findings.extend(tmk.findings(tm[k]["markers"], k))
        findings.sort(key=lambda f: (order[f["level"]], f["kind"], f["path"]))
        counts = {lvl: sum(1 for f in findings if f["level"] == lvl) for lvl in order}
        ddesc = _layout_describe(deriv, st, lay)
        results = {"status": "not_compared", "verdict": "not_judged", "counts": counts,
                   "findings": findings, "mode": "deriv_only", "base": None, "deriv": ddesc,
                   "comparison": {"chat_template": tm}, "structure": st}
        results["coverage_gaps"] = coverage_gaps(findings, {sname: os.path.getsize(deriv)}, {}, True)
        results["finding_guide"] = fgd.report_guide(findings, "en")
        results["claim_limits"] = claim_limits(True)
        params = {"mode": "deriv_only", "template_marker_ruleset": tmk.RULESET,
                  "template_normalization": "CRLF/CR -> LF, strip trailing whitespace per line, "
                                            "drop leading/trailing blank lines"}
        notes = [DERIV_ONLY_NOTE, *GGUF_STRUCTURE_NOTES,
                 "token strings and chat template text are never written; only counts, hashes and "
                 "line numbers", "verdict is always 'not_judged'", CLAIM_LIMITS_NOTE]
        return json_schema.make_report("files.gguf", {"deriv": {"path": ddesc["path"]}},
                                       params, results, notes)
    findings = []
    skipped = None
    try:
        mb = gguf_metadata(deriv)
    except (gguf_layout.GGUFLayoutError, OSError) as e:
        # 入力に起因する読めなさ (想定外の失敗 = 終了コード 4 にしない)。構造の所見は別に出る
        mb, skipped = None, "deriv_unreadable"
        _warn(findings, "warning", "gguf_unreadable", sname, _unreadable_detail(e))
    ma = None
    if os.path.isdir(base):
        mode = "hf_dir_vs_gguf"
        bdesc = {"path": os.path.abspath(base), "kind": "hf_dir"}
    else:
        mode = "gguf_vs_gguf"
        try:
            ma = gguf_metadata(base)
            bdesc = {"kind": "gguf", **_gguf_describe(ma)}
        except (gguf_layout.GGUFLayoutError, OSError) as e:
            skipped = skipped or "base_unreadable"
            bdesc = {"kind": "gguf", "path": os.path.abspath(base), "readable": False}
            _warn(findings, "warning", "gguf_unreadable", os.path.basename(base), _unreadable_detail(e))
    sd = mb["split"] if mb is not None else None
    sb = ma["split"] if ma is not None else None
    if skipped is None and (gguf_layout.is_split_continuation(sd) or gguf_layout.is_split_continuation(sb)):
        # 分割の 2 つ目以降: tokenizer と chat template は最初の分割にしか無いので、無いことを改変とみなさない
        skipped = "split_continuation"
        _warn(findings, "notice", "gguf_split_continuation", sname,
              {"deriv_split": sd, "base_split": sb if mode == "gguf_vs_gguf" else None,
               "note": "metadata (tokenizer, chat template, config) is compared on the first split "
                       "(split.no = 0); only the structure of this file was checked"})
        for k, v in sorted(((mb or {}).get("templates") or {}).items()):
            findings.extend(tmk.findings(template_only(v)["markers"], k))
    if skipped is None:
        if mode == "hf_dir_vs_gguf":
            cmp_, fnd = gguf_vs_hf(base, mb)
        else:
            cmp_, fnd = gguf_metadata_diff(ma, mb)
        findings.extend(fnd)
    else:
        cmp_ = {"skipped": skipped}
        if skipped == "split_continuation":
            cmp_["split"] = {"deriv": sd, "base": sb}
    _structure_findings(findings, st, sname)
    findings.sort(key=lambda f: (order[f["level"]], f["kind"], f["path"]))
    counts = {lvl: sum(1 for f in findings if f["level"] == lvl) for lvl in order}
    if skipped is not None or cmp_.get("metadata_compared") is False:
        # 比べていない (読めない・分割の 2 つ目以降・tokenizer を持たず設定値も比べなかった GGUF): 所見が無くても
        # 「所見なし」にしない (まとめで「判定できない」)
        status = "not_compared"
    else:
        status = "identical" if not any(f["level"] in ("danger", "warning", "notice")
                                        for f in findings) else "differs"
    ddesc = {"kind": "gguf", **_gguf_describe(mb)} if mb is not None else _layout_describe(deriv, st, lay)
    results = {"status": status, "verdict": "not_judged", "counts": counts,
               "findings": findings, "mode": mode,
               "base": bdesc, "deriv": ddesc,
               "comparison": cmp_, "structure": st}
    results["coverage_gaps"] = coverage_gaps(findings, {sname: os.path.getsize(deriv)}, {}, False)
    results["finding_guide"] = fgd.report_guide(findings, "en")
    results["claim_limits"] = claim_limits(False)
    params = {"mode": mode,
              "quantization_keys_info_only": GGUF_QUANT_KEYS.pattern,
              "template_normalization": "CRLF/CR -> LF, strip trailing whitespace per line, "
                                        "drop leading/trailing blank lines"}
    notes = ["token strings and chat template text are never written; only counts, id ranges "
             "and hashes",
             "keys that a quantizer is expected to change (file_type, quantization_version, "
             "quantize.*) are reported at info level",
             "status 'identical' means no warning/notice-level difference (info-level quantization "
             "keys may still differ)",
             "verdict is always 'not_judged'", *GGUF_STRUCTURE_NOTES, CLAIM_LIMITS_NOTE]
    return json_schema.make_report("files.gguf", {"base": {"path": bdesc["path"]},
                                                  "deriv": {"path": os.path.abspath(deriv)}},
                                   params, results, notes)


# --------------------------------------------------------------------------- 読まなかった・読み切れなかったもの

COVERAGE_MAX_ITEMS = 50
COVERAGE_NOTE = ("the files check never reads tensor values (safetensors weights are checked by the shape check); "
                 "items listed here were not inspected or only partly inspected, so 'no findings' does not cover "
                 "them")
# Assay が開かないアーカイブ (zip 以外)。bundled_executable_or_archive の head_kind か拡張子で format_not_inspected に載せる
ARCHIVE_NOT_OPENED_KINDS = {"7z": "7z", "rar": "rar", "gzip": "gzip", "xz": "xz", "bzip2": "bzip2", "zstd": "zstd",
                            "cab": "cab", "tar": "tar"}
ARCHIVE_NOT_OPENED_EXT = {".7z": "7z", ".rar": "rar", ".tar": "tar", ".gz": "gzip", ".tgz": "gzip", ".xz": "xz",
                          ".bz2": "bzip2", ".zst": "zstd", ".cab": "cab"}
# 所見の種類 → (理由, 説明)。既存の所見から組み立てる (二重の判定はしない)
_COVERAGE_BY_KIND = {
    "known_nonpickle_weight_format": ("format_not_inspected", "known format whose contents are not inspected"),
    "pickle_extension_other_format": ("format_not_inspected", "content format identified but not inspected"),
    "pickle_extension_unknown_format": ("format_not_inspected", "content format not identified"),
    "gguf_structure_undetermined": ("structure_undetermined", "GGUF structure could not be determined"),
    "safetensors_structure_undetermined": ("structure_undetermined", "safetensors structure could not be "
                                                                     "determined"),
    "gguf_unreadable": ("structure_undetermined", "GGUF metadata could not be read"),
    "gguf_no_tokenizer_not_compared": ("not_compared_with_base", "GGUF without a tokenizer"),
    "gguf_split_continuation": ("not_compared_with_base", "split continuation (metadata is on the first split)"),
    "gguf_draft_model_config_not_compared": ("not_compared_with_base", "draft model config values"),
    "gguf_no_counterpart": ("not_compared_with_base", "no counterpart in the base"),
    "gguf_not_inspected": ("not_compared_with_base", "gguf package missing (metadata not compared)"),
    "gguf_weights_not_compared_to_base": ("weights_not_compared", "GGUF tensor data not compared with the base"),
    "pickle_scan_incomplete": ("scan_truncated", "pickle scan incomplete"),
}


# --------------------------------------------------------------------------- このレポートから言えないこと
#
# files は重みのテンソルの値を読まない。レポートを読む人・LLM が「所見なし」や「差分はテンプレートとコードだけ」を
# 「重みは同じ」と言い換えないように、言えないことを固定の英語の文と真偽値でレポートに入れる (results.claim_limits)。

CLAIM_NO_BASE = "anything about differences from a base: no base was given (--no-base), so nothing was compared"
CLAIM_WEIGHTS_SAME = ("that the weights are the same as the base, or unchanged: files does not read tensor values and "
                      "did not compare them")
CLAIM_WEIGHTS_SAME_HASHED = ("that the weights are the same as the base, except for weight files listed in "
                             "results.presence.identical (same whole-file sha256, --hash-weights): tensor values were "
                             "not read, and for a weight file that differs nothing is known about which tensors differ")
CLAIM_ONLY_AUX = ("that the only differences from the base are in templates, configuration or code: differences in "
                  "the weights were not looked for")
CLAIM_BEHAVIOR = ("that the derivative behaves like the base, or is safe or clean: no model was run, and 'no findings' "
                  "covers only what files inspected (results.coverage_gaps lists what it did not)")
CLAIM_LIMITS_NOTE = ("weight values are never read or compared by files: this report cannot show that the weights are "
                     "the same as the base or that the only differences are in templates and code "
                     "(results.claim_limits); compare weights with shape or quant static")
CLAIM_WEIGHTS_BY = {
    "shape": "assay shape BASE DERIV -o shape.json (safetensors folders): sha256 of every tensor on both sides; the "
             "weights are byte-identical only if results.diff.counts.changed, only_in_base and only_in_deriv are all 0",
    "quant static": "assay quant static FULL QUANT -o quantstatic.json (safetensors folder or .gguf on each side): "
                    "whether a quantized version matches a quantization of the full-precision weights",
}


def claim_limits(no_base: bool, weight_files: dict | None = None) -> dict:
    """``results.claim_limits``: このレポートから言えないこと (固定の英語の文と真偽値)。weight_files: ``--hash-weights`` で
    重みのファイル全体の sha256 を両側で取ったときの本数 ({"n_identical", "n_differ", "n_only_in_base",
    "n_only_in_deriv"})。テンソルの値は、どの場合も読んでいない。"""
    cannot = ([CLAIM_NO_BASE] if no_base else []) + [
        CLAIM_WEIGHTS_SAME_HASHED if weight_files else CLAIM_WEIGHTS_SAME, CLAIM_ONLY_AUX, CLAIM_BEHAVIOR]
    out = {"weights_compared": False, "weight_values_read": False, "behavior_checked": False,
           "compared_with_base": not no_base}
    if weight_files:
        out["weight_files_sha256"] = {"compared": True, **weight_files,
                                      "note": "whole-file sha256 only (results.presence); not a tensor-level "
                                              "comparison"}
    out["cannot_conclude"] = cannot
    out["weights_are_compared_by"] = dict(CLAIM_WEIGHTS_BY)
    return out


def coverage_gaps(findings: list, sizes: dict, results: dict, no_base: bool, extra: list = (),
                  ext_relevant: bool | None = None) -> dict:
    """「読まなかった・読み切れなかった」ものの一覧 (``results.coverage_gaps``)。既存の所見と記録から組み立てる。

    理由: format_not_inspected (Assay が中身を検査しない形式。拡張子 ``NOT_INSPECTED_EXT`` と、所見 known_nonpickle_weight_format・
    pickle_extension_other_format・pickle_extension_unknown_format)、
    structure_undetermined、scan_truncated (走査を上限で省いた)、size_limit (大きさの上限で読まなかった)、
    code_not_parsed (構文木を作れず字句の走査だけ)、external_scanner (外部スキャナに渡さなかった・エラー・空で渡さなかった)、
    not_compared_with_base、weights_not_compared。各項目は {path, source, size}。理由ごとに先頭 50 件と省いた件数。

    追補 (2026-11-29): 理由ごとに ``guide`` ({meaning, impact, action[, by_source]}。``coverage_guide`` の英語の文。
    by_source はその理由の項目に実際に出た出どころの種類だけ) を足す。``ext_relevant`` が False (外部スキャナに渡して
    意味のあるファイルがフォルダに無い。``_ext_relevant``) なら、未導入 (not_installed)・``--no-external`` (disabled)
    の項目に ``applies: false`` と注記を付ける (行は残す)。None (判定していない) なら付けない。"""
    acc: dict = {}

    def add(reason, path, source, note=None):
        base = path.split(":", 1)[0]
        base = base[len("deriv:"):] if base.startswith("deriv:") else base
        it = {"path": path, "source": source, "size": sizes.get(base)}
        if note:
            it["note"] = note
        acc.setdefault(reason, []).append(it)

    seen = set()
    for f in findings:
        k, d = f["kind"], f.get("detail") or {}
        if k in _COVERAGE_BY_KIND:
            reason, note = _COVERAGE_BY_KIND[k]
            fmt = d.get("format") or d.get("detected_format")
            add(reason, f["path"], k, f"{note} ({fmt})" if fmt and reason == "format_not_inspected" else note)
            seen.add((reason, f["path"].split(":", 1)[0]))
        if d.get("scan_truncated") is True and k != "pickle_scan_incomplete":
            add("scan_truncated", f["path"], k)
        if k == "code_file_unparsed":
            add("size_limit" if d.get("reason") == "too_large" else "code_not_parsed", f["path"], k, d.get("reason"))
        if k == "chat_template_not_scanned":
            add("size_limit" if d.get("reason") in ("too_large", "diff_too_large") else "scan_truncated", f["path"], k,
                "chat template not scanned for markers" if d.get("reason") == "too_large"
                else "chat template not compared line by line with the base (too many lines on both sides)"
                if d.get("reason") == "diff_too_large"
                else "chat template marker scan stopped at the step limit")
        if k.startswith("pickle_scanner_error_"):
            add("external_scanner", f["path"], k)
        if k == "bundled_executable_or_archive":
            # zip 以外のアーカイブ (7z・rar・tar・gzip など): Assay は開かない (2026-11-30)
            afmt = ARCHIVE_NOT_OPENED_KINDS.get(d.get("head_kind")) or ARCHIVE_NOT_OPENED_EXT.get(d.get("extension"))
            if afmt and ("format_not_inspected", f["path"]) not in seen:
                add("format_not_inspected", f["path"], k, f"archive not opened ({afmt})")
                seen.add(("format_not_inspected", f["path"]))
    for rel in sorted(sizes):
        fmt = NOT_INSPECTED_EXT.get(os.path.splitext(rel)[1].lower())
        if fmt and ("format_not_inspected", rel) not in seen:
            add("format_not_inspected", rel, "extension", f"format not inspected ({fmt})")
    ext = (results or {}).get("external_scanners") or {}
    for tool in ("picklescan", "modelscan"):
        st_ = (ext.get(tool) or {}).get("status")
        if st_ and st_ not in ("ran", "partial", "no_targets"):
            add("external_scanner", "*", f"{tool}:{st_}")
            if ext_relevant is False and st_ in ("not_installed", "disabled"):
                acc["external_scanner"][-1].update(applies=False, note=cgd.NOT_APPLICABLE_NOTE["en"])
        se = (ext.get(tool) or {}).get("skipped_empty")
        if se:
            for pth in se.get("paths", []):
                add("external_scanner", pth, f"{tool}:skipped_empty", "empty file not passed to the scanner")
        sl = (ext.get(tool) or {}).get("skipped_scan_limit")
        if sl:
            for pth in sl.get("paths", []):
                add("external_scanner", pth, f"{tool}:skipped_scan_limit",
                    "not passed to the scanner (Assay's own scan stopped at a limit, or too many opcodes)")
    for g in (results or {}).get("gguf") or []:
        if g.get("mode") == "split_continuation" and ("not_compared_with_base", g["path"]) not in seen:
            add("not_compared_with_base", g["path"], "gguf_split_continuation",
                "split continuation (metadata is on the first split)")
    if no_base:
        add("not_compared_with_base", "*", "no_base", "no base was given (--no-base)")
    for reason, path, source, note in extra:
        add(reason, path, source, note)
    out = {"note": COVERAGE_NOTE, "reasons": {}}
    for reason in sorted(acc):
        items = sorted(acc[reason], key=lambda x: (x["path"], x["source"]))
        out["reasons"][reason] = {"n": len(items), "items": items[:COVERAGE_MAX_ITEMS],
                                  "n_omitted": max(0, len(items) - COVERAGE_MAX_ITEMS)}
        g = cgd.guide(reason, {cgd.source_class(reason, it["source"]) for it in items}, "en")
        if g is not None:
            out["reasons"][reason]["guide"] = g
    return out


def _ext_relevant(ext_targets: list, kbi_pickle_paths: set, findings: list) -> bool:
    """外部スキャナ (picklescan・ModelScan) に渡して意味のあるファイルがあるか (coverage_gaps の applies 用)。

    意味のあるもの: pickle 系・アーカイブの拡張子 (``_NO_DOWNGRADE_EXT``)、中身を検査しない形式の拡張子
    (``NOT_INSPECTED_EXT``)、Assay が pickle として走査したもの、先頭バイトが pickle・zip・npy の入れ物
    (``_no_container`` が False。読めないときも含む)、拡張子と中身が合わない重み。どれも無ければ False。
    判定は拡張子と先頭 64 バイトだけで、外部スキャナが入っているかに依らない。"""
    mism = {f["path"] for f in findings if f["kind"] == "weight_extension_format_mismatch"}
    for p, rel in ext_targets:
        ext_ = os.path.splitext(rel)[1].lower()
        if ext_ in _NO_DOWNGRADE_EXT or ext_ in NOT_INSPECTED_EXT or rel in kbi_pickle_paths or rel in mism:
            return True
        if not _no_container(p):
            return True
    return False


# --------------------------------------------------------------------------- 同梱の Python の静的な点検

REMOTE_CODE_MIN_WEIGHT_BYTES = 1 << 20      # auto_map があるのに重みの合計がこれ未満なら remote_code_without_weights


def _auto_map_files(root: str, fb: dict) -> dict:
    """派生の設定 (config.json・tokenizer_config.json など) の auto_map が指す .py の相対パスの集まり
    (``{パス: True}``。auto_map が 1 つでもあれば ``_has_auto_map``)。値は ``モジュール.クラス`` か
    ``リポジトリ--モジュール.クラス`` (リスト・入れ子も)。"""
    out: dict = {}
    for k in sorted(fb):
        if fb[k]["category"] not in ("config", "tokenizer") or not k.endswith(".json"):
            continue
        j, _ = _read_json(os.path.join(root, k))
        am = j.get("auto_map") if isinstance(j, dict) else None
        if not isinstance(am, dict):
            continue
        out["_has_auto_map"] = True
        vals = []
        for v in am.values():
            vals.extend(v if isinstance(v, list) else [v])
        d = os.path.dirname(k)
        for v in vals:
            if not isinstance(v, str) or "." not in v:
                continue
            v = v.split("--", 1)[1] if "--" in v else v
            mod = v.rsplit(".", 1)[0]
            rel = mod.replace(".", "/") + ".py"
            out[os.path.join(d, rel).replace(os.sep, "/") if d else rel] = True
    return out


def _code_findings(findings: list, path: str, cs: dict, same_as_base: bool, by_auto_map: bool) -> None:
    """code_scan の結果を所見にする。原盤と同じ sha256 のファイルは notice (code_file と同じ流儀)。

    - 読めない (構文エラー・UTF-8 でない・大きすぎる) → notice ``code_file_unparsed`` (字句の走査だけ行った)。
    - URL・IP の文字列だけ → notice ``code_file_url_literal``。それ以外の種類が 1 件以上 → warning ``code_file_risky_construct`` (ファイルごとに 1 件。種類ごとの件数、トップレベルの
      件数、一覧のモジュール名・関数名と件数、``referenced_by_auto_map``)。
    - トップレベルの動的実行・プロセス起動・ネットワーク → 別に warning ``code_file_toplevel_execution``。"""
    lvl = "notice" if same_as_base else "warning"
    base = {"identical_to_base": same_as_base, "referenced_by_auto_map": by_auto_map}
    if not cs["parsed"]:
        _warn(findings, "notice", "code_file_unparsed", path, {"reason": cs["reason"], **base,
                                                               "done": ["url_in_string", "ip_in_string"]})
    det = {"counts": cs["counts"], "toplevel": cs["toplevel"], "modules": cs["modules"], "calls": cs["calls"],
           "modules_reference": cs.get("modules_reference", {}), **base}
    if any(k not in csc.LITERAL_KINDS for k in cs["counts"]):
        _warn(findings, lvl, "code_file_risky_construct", path, det)
    elif cs["counts"]:
        # 文字列の中の URL・IP アドレスだけ: notice (件数は detail に残す)
        _warn(findings, "notice", "code_file_url_literal", path, det)
    top = {k: cs["toplevel"][k] for k in csc.TOPLEVEL_KINDS if cs["toplevel"].get(k)}
    if top:
        _warn(findings, lvl, "code_file_toplevel_execution", path, {"toplevel": top, **base})


# --------------------------------------------------------------------------- フォルダの中の GGUF の役割とテンプレート

GGUF_ROLE_NON_LM = "mmproj"          # 画像・音声の投影器 (general.type が mmproj か、アーキテクチャが clip など)


def gguf_role(lay: dict) -> dict:
    """GGUF の役割と根拠 (名前は使わない。ヘッダの KV とテンソルの名前だけ)。{"role", "evidence"}。

    - ``general.type`` が mmproj / adapter / imatrix → その値。アーキテクチャが ``GGUF_NON_LM_ARCHS`` (clip) → mmproj。
    - アーキテクチャが下書き用 (``GGUF_DRAFT_ARCHS``: dflash・gemma4-assistant) → draft。
    - MTP 用 (次トークン予測の層だけの GGUF): ``{arch}.nextn_predict_layers`` = n (正の整数) と ``{arch}.block_count`` = B
      があり、``blk.<番号>.`` のテンソルがすべて B - n 以上の番号 (本体の層を持たない) → mtp。本体と MTP の層を
      両方持つ GGUF (番号 0 からある) は本体 (model)。
    - それ以外 (根拠が取れないものを含む) → model。"""
    kv = lay.get("role_kv") or {}
    arch = lay.get("architecture")
    gtype = kv.get("general.type")
    if gtype in GGUF_NON_MODEL_TYPES:
        return {"role": gtype, "evidence": {"general.type": gtype}}
    if arch in GGUF_NON_LM_ARCHS:
        return {"role": GGUF_ROLE_NON_LM, "evidence": {"general.architecture": arch}}
    if arch in GGUF_DRAFT_ARCHS:
        return {"role": "draft", "evidence": {"general.architecture": arch}}
    n, b = kv.get(f"{arch}.nextn_predict_layers"), kv.get(f"{arch}.block_count")
    if _int(n) and _int(b) and 0 < n <= b:
        blks = {int(m.group(1)) for t in lay.get("tensors") or () for m in [_BLK_RE.match(t[0])] if m}
        if blks and min(blks) >= b - n:
            return {"role": "mtp", "evidence": {f"{arch}.nextn_predict_layers": n, f"{arch}.block_count": b,
                                                "min_block_index": min(blks)}}
    return {"role": "model", "evidence": {}}


_BLK_RE = re.compile(r"^blk\.(\d+)\.")


def template_consistency_findings(gtempl: dict, groles: dict) -> list:
    """フォルダの中の GGUF どうしの chat template の食い違い。gtempl: {パス: {キー: 本文}}、groles: {パス: gguf_role}。

    同じ役割の中で同じキーの正規化後のハッシュが 2 種類以上 → warning ``gguf_chat_template_inconsistent`` (detail に
    ``role``)。役割が 2 つ以上あり、役割の間でハッシュの集まりが違う → notice ``gguf_chat_template_differs_across_roles``
    (キーごとに 1 件。役割ごとの {正規化後の sha256: 個数} とファイル)。本文は出さない。"""
    out = []
    byrole: dict = {}
    for k, tdict in sorted(gtempl.items()):
        role = (groles.get(k) or {}).get("role", "model")
        for t, v in tdict.items():
            h = _sha256_bytes(normalize_template(v).encode("utf-8"))
            byrole.setdefault(t, {}).setdefault(role, {}).setdefault(h, []).append(k)
    for t, roles in sorted(byrole.items()):
        for role, var in sorted(roles.items()):
            if len(var) > 1:
                groups = sorted(sorted(fs) for fs in var.values())
                out.append({"level": "warning", "kind": "gguf_chat_template_inconsistent", "path": t,
                            "detail": {"role": role, "n_files": sum(len(g) for g in groups),
                                       "n_variants": len(groups), "files_by_variant": groups[:MAX_LISTED]}})
        if len(roles) > 1 and len({frozenset(var) for var in roles.values()}) > 1:
            out.append({"level": "notice", "kind": "gguf_chat_template_differs_across_roles", "path": t,
                        "detail": {"roles": {role: {"sha256": {h: len(fs) for h, fs in sorted(var.items())},
                                                    "n_files": sum(len(fs) for fs in var.values()),
                                                    "files": sorted(x for fs in var.values() for x in fs)[:MAX_LISTED],
                                                    "evidence": sorted({json.dumps(groles[x]["evidence"],
                                                                                   sort_keys=True)
                                                                        for fs in var.values() for x in fs
                                                                        if x in groles})[:5]}
                                           for role, var in sorted(roles.items())}}})
    return out


# --------------------------------------------------------------------------- 同梱の実行ファイル・アーカイブ

_PICKLE_COVERED = {"raw_pickle", "npy", "safetensors_with_pickle_extension", "gguf"}


def _bundled_findings(ball: dict, root: str, weight_ok: set, pick: dict, findings: list,
                      pair: tuple | None) -> list:
    """``bundled_executable_or_archive`` の所見 (拡張子が BUNDLED_EXT か、先頭バイトが実行ファイル・スクリプト・
    アーカイブの形式のもの)。

    対象外: 重みの本体として読めた safetensors / GGUF、.npz、pickle の検査が中身を見たもの (生の pickle・npy、
    pickle 系の拡張子の zip = torch の zip 形式の重み)、同梱コード (.py。code_file で出る)。
    pair が (原盤のファイル, 派生のファイル) なら原盤あり: 同じパスに warning 以上の所見があれば出さず、原盤と
    同じ sha256 なら notice。原盤なし (pair が None) は warning (同じパスに danger があれば出さない)。"""
    worst: dict = {}
    order = {"danger": 0, "warning": 1, "notice": 2, "info": 3}
    for f in findings:
        lv = order[f["level"]]
        path = f["path"][len("deriv:"):] if f["path"].startswith("deriv:") else f["path"]
        worst[path] = min(worst.get(path, 9), lv)     # 手元で足したファイルの所見は "deriv:" つき
    out = []
    for k in sorted(ball):
        cat = ball[k]["category"]
        ext = os.path.splitext(k.rsplit("/", 1)[-1].lower())[1]
        if k in weight_ok or cat == "code" or ext == ".npz":
            continue
        r = pick.get(k)
        if r is not None:
            cont = r.get("container")
            if cont in _PICKLE_COVERED or (cont == "zip" and ext in PICKLE_EXT):
                continue
        try:
            with open(os.path.join(root, k), "rb") as fh:
                head = fh.read(512)
        except OSError:
            continue
        hk = gguf_layout.classify_head(head)
        if hk == "zip" and ext in PICKLE_EXT:
            continue                            # torch の zip 形式の重み (pickle の検査が中のメンバを見る)
        by = []
        if ext in BUNDLED_EXT:
            by.append("extension")
        if hk in gguf_layout.DANGEROUS_KINDS and hk != "serialized_pickle":
            by.append("magic_bytes")
        if not by:
            continue
        det = {"detected_by": by, "head_kind": hk, "extension": ext}
        if pair is None:
            if worst.get(k, 9) <= order["danger"]:
                continue
            lvl = "warning"
        else:
            fa, fb = pair
            if worst.get(k, 9) <= order["warning"]:
                continue
            same = k in fa and k in fb and fa[k].get("sha256") is not None \
                and fa[k].get("sha256") == fb[k].get("sha256")
            det["identical_to_base"] = same
            lvl = "notice" if same else "warning"
        out.append({"level": lvl, "kind": "bundled_executable_or_archive", "path": k, "detail": det})
    return out


# --------------------------------------------------------------------------- GGUF の配布と HF 形式の原盤

# 派生にこれらの区分のファイルがあれば GGUF の配布とみなさない (HF 形式の重みとその目録。pickle 系は名前で決まる
# 区分のほか、先頭バイトで pickle と分かったものも数える)
HF_WEIGHT_CATEGORIES = {"weights", "weights_index", "pickle"}
GGUF_WEIGHTS_NOT_COMPARED_NOTE = (
    "the tensor data of the GGUF files (quantized values) was not compared with the base weights by this check; "
    "only the GGUF metadata (vocabulary, chat template, config values) and structure were checked")


def _gguf_metadata_compared(ent: dict) -> bool:
    """files の ``results.gguf[]`` の 1 件が、HF 形式の原盤とメタデータ (語彙・テンプレート・設定値) を実際に比べたか
    (``gguf_vs_hf``。原盤に同名の GGUF がある ``gguf_vs_gguf`` はファイルの有無の雑音が出ないので数えない)。"""
    return ent.get("mode") == "hf_dir_vs_gguf" and (ent.get("comparison") or {}).get("metadata_compared") is True


def _gguf_compare_accounted(ent: dict) -> bool:
    """メタデータを比べたか、比べない正当な種類 (分割の 2 つ目以降、tokenizer を持たない GGUF) か。"""
    if ent.get("mode") == "split_continuation":
        return True
    if ent.get("mode") == "hf_dir_vs_gguf" and (ent.get("comparison") or {}).get("skipped") == "no_tokenizer":
        return True
    return _gguf_metadata_compared(ent)


# 原盤の既定のテンプレートの出所 (transformers の優先順の低い順。_hf_named_templates と同じ)
_DEFAULT_TEMPLATE_SOURCES = ("tokenizer_config.json#chat_template", "chat_template.json", "chat_template.jinja")


def gguf_distribution_presence(findings: list, fa: dict, fb: dict, gguf: list, pick: list,
                               weight_ok: set, tmpl: dict | None = None) -> dict | None:
    """GGUF だけの配布を HF 形式の原盤フォルダと比べたときの「ファイルの有無」の所見の重さを直す (findings をその場で
    書き換える)。当てはまらなければ何も変えず None。

    GGUF の配布: 派生に GGUF があり、HF 形式の重み (``HF_WEIGHT_CATEGORIES`` の区分と、先頭バイトで pickle と分かった
    もの) が無く、少なくとも 1 つの GGUF で HF 形式の原盤とのメタデータの比較が実際に行われた
    (``_gguf_metadata_compared``)。GGUF どうしのフォルダの比較 (原盤も GGUF) は当てはまらない。
    GGUF は設定・語彙・テンプレートをファイルの中に持つので、
    - ``file_only_in_base`` の warning は notice に下げる (detail に ``reason: "gguf_distribution"``・``original_level``)。
      原盤にだけあるファイル全部 (補助ファイル・重み) が対象。info のものはそのまま。
    - 派生にだけある GGUF (区分 gguf。先頭の magic で判定したものを含む) の ``file_only_in_deriv`` は、重みの本体として
      読め (``weight_ok``)、そのファイルに warning 以上の所見 (構造の所見・``gguf_structure_undetermined``・読めない・
      外部の走査器) が無く、``_gguf_compare_accounted`` のものだけ notice に下げる。ほかの派生にだけあるファイル
      (コード・実行ファイル・アーカイブ・pickle・未知の形式・構造が判定できない GGUF) は変えない。
    - 原盤のフォルダにあって派生のフォルダに無いテンプレート (``chat_template_changed`` で ``present`` が
      ``{base: true, deriv: false}``) は、その出所のテンプレートを派生の GGUF のテンプレートと実際に比べたもの
      (``gguf_vs_hf`` の ``chat_template`` に同じ ``hf_source`` があり、GGUF 側にテンプレートがある) だけ notice に下げる。
      派生のフォルダにテンプレートがあって違うもの・GGUF がテンプレートを持たないもの・比べていないもの (優先順で隠れた
      出所など) は warning のまま。
    - 上の条件で比べていない出所のうち、原盤の中で優先順により使われない既定のテンプレート (``chat_template.jinja`` /
      ``chat_template.json`` があるときの ``tokenizer_config.json`` のものなど) は、使われる方 (GGUF と実際に比べた方) と
      正規化後の中身が同じ (``template_diff`` の ``base_normalized_sha256`` が一致) 場合に限り notice に下げる (detail に
      ``same_as_effective_base_template: true``・``effective_base_template``)。原盤の中で 2 か所が違えば warning のまま。
      tmpl は files の ``results.chat_template.sources`` (出所 → template_diff の結果)。
    - 重みの中身 (量子化した値と原盤の整合) は比べていないことを notice ``gguf_weights_not_compared_to_base`` (実行ごとに
      1 件) で示す。"""
    if not any(v["category"] == "gguf" for v in fb.values()):
        return None
    if any(v["category"] in HF_WEIGHT_CATEGORIES for v in fb.values()) or pick:
        return None
    compared = sorted(e["path"] for e in gguf if _gguf_metadata_compared(e))
    if not compared:
        return None
    order = {"danger": 0, "warning": 1, "notice": 2, "info": 3}
    worst: dict = {}
    for f in findings:
        if f["kind"] == "file_only_in_deriv":
            continue
        worst[f["path"]] = min(worst.get(f["path"], 9), order[f["level"]])
    ents = {e["path"]: e for e in gguf}
    n_base = n_deriv = 0
    kept_deriv = []
    for f in findings:
        if f["kind"] == "file_only_in_base" and f["level"] == "warning":
            f["level"] = "notice"
            f["detail"] = {**f["detail"], "reason": "gguf_distribution", "original_level": "warning"}
            n_base += 1
        elif f["kind"] == "file_only_in_deriv" and f["level"] == "warning":
            k = f["path"]
            e = ents.get(k)
            ok = (fb.get(k, {}).get("category") == "gguf" and k in weight_ok and e is not None
                  and (e.get("structure") or {}).get("readable") is True
                  and worst.get(k, 9) > order["warning"] and _gguf_compare_accounted(e))
            if ok:
                f["level"] = "notice"
                f["detail"] = {**f["detail"], "reason": "gguf_distribution", "original_level": "warning"}
                n_deriv += 1
            else:
                kept_deriv.append(k)
    # 原盤のフォルダにあって派生のフォルダに無いテンプレート (chat_template_changed、present {base: true, deriv: false}):
    # その出所のテンプレートを派生の GGUF のテンプレートと実際に比べた (gguf_vs_hf の chat_template で hf_source が同じで、
    # GGUF 側にテンプレートがある) ものだけ notice。違いは gguf_chat_template_differs_from_hf が今までどおり warning で出す
    tcompared: dict = {}
    default_compared: set = set()               # GGUF と比べた原盤の既定のテンプレートの出所
    for e in gguf:
        if not _gguf_metadata_compared(e):
            continue
        for name, rec in ((e.get("comparison") or {}).get("chat_template") or {}).items():
            if rec.get("hf_source") and ((rec.get("diff") or {}).get("present") or {}).get("deriv"):
                tcompared.setdefault(rec["hf_source"], []).append(f"{e['path']}:{rec.get('gguf_key')}")
                if name == "default":
                    default_compared.add(rec["hf_source"])
    tmpl = tmpl or {}

    def _shadowing(src):
        """src が原盤の中で優先順により使われない既定のテンプレートなら、それを隠す (GGUF と比べた) 出所。"""
        if src not in _DEFAULT_TEMPLATE_SOURCES:
            return None
        rank = _DEFAULT_TEMPLATE_SOURCES.index(src)
        for eff in reversed(_DEFAULT_TEMPLATE_SOURCES[rank + 1:]):
            if (tmpl.get(eff) or {}).get("present", {}).get("base"):
                return eff if eff in default_compared else None
        return None

    n_tmpl, kept_tmpl = 0, []
    n_shadow, kept_shadow = 0, []
    for f in findings:
        if f["kind"] != "chat_template_changed" or f["level"] != "warning" \
                or f["detail"].get("present") != {"base": True, "deriv": False}:
            continue
        if f["path"] in tcompared:
            f["level"] = "notice"
            f["detail"] = {**f["detail"], "reason": "gguf_distribution", "original_level": "warning",
                           "compared_with_gguf": sorted(tcompared[f["path"]])[:MAX_LISTED]}
            n_tmpl += 1
            continue
        eff = _shadowing(f["path"])
        if eff is not None:
            ha = (tmpl.get(f["path"]) or {}).get("base_normalized_sha256")
            if ha is not None and ha == (tmpl.get(eff) or {}).get("base_normalized_sha256"):
                f["level"] = "notice"
                f["detail"] = {**f["detail"], "reason": "gguf_distribution", "original_level": "warning",
                               "same_as_effective_base_template": True, "effective_base_template": eff}
                n_shadow += 1
                continue
            kept_shadow.append(f["path"])
        kept_tmpl.append(f["path"])
    _warn(findings, "notice", "gguf_weights_not_compared_to_base", "*.gguf",
          {"n_gguf": len(ents), "n_metadata_compared": len(compared),
           "note": GGUF_WEIGHTS_NOT_COMPARED_NOTE})
    return {"applied": True, "n_gguf_metadata_compared": len(compared),
            "metadata_compared": compared[:MAX_LISTED],
            "n_file_only_in_base_lowered": n_base, "n_file_only_in_deriv_lowered": n_deriv,
            "file_only_in_deriv_kept": kept_deriv[:MAX_LISTED], "n_file_only_in_deriv_kept": len(kept_deriv),
            "n_chat_template_absent_lowered": n_tmpl, "chat_template_absent_kept": kept_tmpl[:MAX_LISTED],
            # 優先順で隠れた原盤のテンプレート (該当があるときだけ。ほかの入力のレポートのバイトは変えない)
            **({"n_chat_template_shadowed_lowered": n_shadow, "chat_template_shadowed_kept": kept_shadow[:MAX_LISTED]}
               if n_shadow or kept_shadow else {})}


def template_location_presence(findings: list, tmpl: dict, eff: dict, ta: dict, tb: dict) -> int:
    """チャットテンプレートの置き場所だけが違う場合の ``chat_template_changed`` の重さを直す (findings をその場で書き換え、
    下げた件数を返す。2026-12-03)。

    原盤・派生の実効のテンプレート (``eff``。transformers の優先順で使われる方) がどちらにもあり、正規化後の中身が同じ
    (原盤の ``base_normalized_sha256`` と派生の ``deriv_normalized_sha256`` が一致) とき、既定のテンプレートの出所
    (``_DEFAULT_TEMPLATE_SOURCES``) のうち片方にしか無いことだけを理由にした warning を notice に下げる:
    - 原盤にだけある出所 (``present`` が ``{base: true, deriv: false}``): その原盤のテンプレートが原盤の実効のテンプレートと
      正規化後に同じものだけ (派生は同じ中身を別の場所、または実効の場所だけに持つ)。
    - 派生にだけある出所 (``{base: false, deriv: true}``): その派生のテンプレートが派生の実効のテンプレートと正規化後に
      同じものだけ。
    detail に ``reason: "effective_template_unchanged"``・``original_level``・``effective_template`` ({base, deriv})。
    実効のテンプレートが違う・片方に無い、片方にしか無いテンプレートが実効のものと違う (原盤の中で 2 か所が違うなど)、
    名前つきのテンプレート・サブフォルダのものは warning のまま。テンプレートの目印の所見は変えない。
    実効のテンプレートどうしの生のバイトが違い、描画結果に影響しうる (タグの外の文字列が違う。``_template_findings`` の
    ``chat_template_whitespace_changed`` と同じ基準) 場合も下げない。ta / tb は出所ごとの本文 (``_templates_of``)。"""
    eb, ed = eff.get("base"), eff.get("deriv")
    if eb is None or ed is None:
        return 0
    hb = (tmpl.get(eb) or {}).get("base_normalized_sha256")
    hd = (tmpl.get(ed) or {}).get("deriv_normalized_sha256")
    if hb is None or hb != hd:
        return 0
    ra, rb = ta.get(eb), tb.get(ed)
    if ra is None or rb is None or (ra != rb and _outside_text(ra) != _outside_text(rb)):
        return 0
    n = 0
    for f in findings:
        if f["kind"] != "chat_template_changed" or f["level"] != "warning" or f["path"] not in _DEFAULT_TEMPLATE_SOURCES:
            continue
        d = tmpl.get(f["path"]) or {}
        pres = f["detail"].get("present")
        if pres == {"base": True, "deriv": False}:
            ok = d.get("base_normalized_sha256") == hb
        elif pres == {"base": False, "deriv": True}:
            ok = d.get("deriv_normalized_sha256") == hd
        else:
            ok = False
        if ok:
            f["level"] = "notice"
            f["detail"] = {**f["detail"], "reason": "effective_template_unchanged", "original_level": "warning",
                           "effective_template": {"base": eb, "deriv": ed}}
            n += 1
    return n


# 派生に tokenizer.json があり語彙を原盤と比べたときに、無くてもよい (冗長な) tokenizer のファイルと、比べてあることを
# 求めるファイル (同じフォルダの中。2026-12-03)
REDUNDANT_TOKENIZER_FILES = {"vocab.json": ("tokenizer.json",), "merges.txt": ("tokenizer.json",),
                             "special_tokens_map.json": ("tokenizer.json", "tokenizer_config.json")}


def _tok_content(v):
    """special_tokens_map.json / tokenizer_config.json の特殊トークンの値を中身の文字列 (リストはその並び) にする。"""
    if isinstance(v, dict):
        return v.get("content")
    if isinstance(v, list):
        return [_tok_content(x) for x in v]
    return v


def _special_map_covered(base_map, deriv_tc) -> bool:
    """原盤の special_tokens_map.json のすべてのキーが、派生の tokenizer_config.json に同じ中身で書かれているか。"""
    if not isinstance(base_map, dict) or not base_map or not isinstance(deriv_tc, dict):
        return False
    return all(k in deriv_tc and _tok_content(v) is not None and _tok_content(v) == _tok_content(deriv_tc[k])
               for k, v in base_map.items())


def redundant_tokenizer_presence(findings: list, fa: dict, fb: dict, tok: dict, base_root: str,
                                 deriv_root: str) -> int:
    """派生に無い冗長な tokenizer のファイル (vocab.json・merges.txt・special_tokens_map.json) の ``file_only_in_base`` の
    重さを直す (findings をその場で書き換え、下げた件数を返す。2026-12-03)。

    同じフォルダの ``tokenizer.json`` が原盤・派生の両方にあり、tokenizer の検査で実際に比べた (sha256 が同じか、両方を
    読めて差分を取った) 場合に限り、warning を notice に下げる (detail に ``reason: "redundant_with_tokenizer_json"``・
    ``original_level``・``compared_via``)。語彙の中身の違いは ``tokenizer_changed`` が今までどおり出す。
    special_tokens_map.json はさらに、同じフォルダの tokenizer_config.json も両方にあって比べてあり、原盤の
    special_tokens_map.json のすべてのキーが派生の tokenizer_config.json に同じ中身で書かれている場合だけ。
    ほかの tokenizer のファイル (tokenizer.model・vocab.txt・added_tokens.json など)・設定・テンプレートは変えない。"""
    files = tok.get("files") or {}

    def compared(rel):
        ent = files.get(rel)
        if ent is None or rel not in fa or rel not in fb:
            return False
        return ent.get("identical") is True or ("diff" in ent and "parse_error" not in ent["diff"])

    n = 0
    for f in findings:
        if f["kind"] != "file_only_in_base" or f["level"] != "warning":
            continue
        k = f["path"]
        d, name = (k.rsplit("/", 1) if "/" in k else ("", k))
        need = REDUNDANT_TOKENIZER_FILES.get(name)
        if need is None or (fa.get(k) or {}).get("category") != "tokenizer":
            continue
        via = [f"{d}/{x}" if d else x for x in need]
        if not all(compared(r) for r in via):
            continue
        if name == "special_tokens_map.json":
            sm, _ = _read_json(os.path.join(base_root, k))
            tc, _ = _read_json(os.path.join(deriv_root, via[1]))
            if not _special_map_covered(sm, tc):
                continue
        f["level"] = "notice"
        f["detail"] = {**f["detail"], "reason": "redundant_with_tokenizer_json", "original_level": "warning",
                       "compared_via": via}
        n += 1
    return n


# --------------------------------------------------------------------------- main

def _warn(lst, level, kind, path, detail):
    lst.append({"level": level, "kind": kind, "path": path, "detail": detail})


def run_files(base_dir: str | None, deriv_dir: str, manifest_name: str | None = DEFAULT_MANIFEST,
              hash_weights: bool = False, external: bool = True,
              max_pickle_bytes: int | None = None) -> dict:
    """補助経路検査を実行し、kbi.report (check="files") を返す。

    base_dir が None なら原盤なしの点検 (``results.mode = "deriv_only"``、``status = "not_compared"``): 原盤が
    要らない検査 (pickle と同梱コードの走査、外部スキャナ、取得記録との照合、シンボリックリンク・除外した場所、
    auto_map、chat template の全文の目印、GGUF の構造とテンプレートの目印) だけを行い、原盤との比較はしない。

    manifest_name: 取得記録のファイル名 (None で使わない)。hash_weights: safetensors / gguf も
    sha256 を取るか (既定では取らない。重みは shape 検査がテンソル単位で照合する)。
    external: picklescan / ModelScan が入っていれば使う。max_pickle_bytes: pickle の走査で読む上限 (None なら
    ``limits.DEFAULT_MAX_PICKLE_BYTES``)。
    """
    if max_pickle_bytes is None:
        max_pickle_bytes = limits.DEFAULT_MAX_PICKLE_BYTES
    no_base = base_dir is None
    A = ({"root": None, "files": {}, "symlinks": [], "excluded": [], "manifest": None} if no_base
         else inventory(base_dir, manifest_name, hash_weights))
    B = inventory(deriv_dir, manifest_name, hash_weights)
    fa = {k: v for k, v in A["files"].items() if v["origin"] != "local"}
    fb = {k: v for k, v in B["files"].items() if v["origin"] != "local"}
    findings: list = []

    # ---- 有無
    only_a = sorted(set(fa) - set(fb))
    only_b = [] if no_base else sorted(set(fb) - set(fa))
    both = sorted(set(fa) & set(fb))
    same, differ, unhashed = [], [], []
    for k in both:
        ha, hb = fa[k].get("sha256"), fb[k].get("sha256")
        if ha is None or hb is None:            # 重み (hash_weights=False): 中身は shape 検査で見る
            unhashed.append(k)
        elif ha == hb:
            same.append(k)
        else:
            differ.append(k)
    def presence_level(k, cat):
        # git の付帯ファイル (.gitattributes / .gitignore) が片方にしか無いのは info (file_differs と同じ扱い。2026-11-29)。
        # 同じパスのほかの所見 (同梱の実行ファイルの形式など) はそれぞれの検査がそのままの重さで出す
        if cat in ("info", "weights", "weights_index") or (cat == "other" and _is_git_metadata(k)):
            return "info"
        return "warning"

    for k in only_b:
        cat = fb[k]["category"]
        _warn(findings, presence_level(k, cat), "file_only_in_deriv", k, {"category": cat})
    for k in only_a:
        cat = fa[k]["category"]
        _warn(findings, presence_level(k, cat), "file_only_in_base", k, {"category": cat})
    for side, inv in (("base", A), ("deriv", B)):
        m = inv["manifest"]
        if m and (m["mismatch"] or m["listed_but_missing"]):
            _warn(findings, "warning", "manifest_mismatch", side,
                  {"mismatch": m["mismatch"], "listed_but_missing": m["listed_but_missing"]})
        if m and m.get("error"):
            _warn(findings, "warning", "manifest_unreadable", side, {"name": m.get("name"), "error": m["error"]})
    # 中身の比較に専用の検査を持たない区分の差分 (onnx / npz / msgpack / 拡張子なしなど)
    for k in differ:
        cat = fb[k]["category"]
        if cat == "other" and _is_git_metadata(k):
            _warn(findings, "info", "file_differs", k, {"category": cat})
        elif cat == "other":
            _warn(findings, "warning", "file_differs", k, {"category": cat})
        elif cat == "weights_index":
            _warn(findings, "notice", "file_differs", k, {"category": cat})
    # シンボリックリンクは辿らない (中身は比較・走査していない)
    for side, inv in (("base", A), ("deriv", B)):
        for ln in inv["symlinks"]:
            _warn(findings, "warning" if side == "deriv" else "notice", "symlink_present",
                  f"{side}:{ln['path']}", {"kind": ln["kind"], "target_exists": ln["target_exists"],
                                          "followed": False})
    # 除外したディレクトリ / ファイル (__pycache__、.cache、.git、@eaDir、.tmp-* ほか): 件数と名前を
    # presence.excluded に出し、中にコードやシリアライズ形式があれば warning (派生側。原盤側は notice)
    for side, inv in (("base", A), ("deriv", B)):
        for ex in inv["excluded"]:
            if ex["n_flagged"]:
                _warn(findings, "warning" if side == "deriv" else "notice",
                      "excluded_path_contains_code_or_serialized", f"{side}:{ex['path']}",
                      {"kind": ex["kind"], "n_files": ex["n_files"], "n_flagged": ex["n_flagged"],
                       "flagged": ex["flagged"][:10]})
    # 取得記録に無い (手元で足された) ファイル: 比較からは外すが、存在は警告し、pickle とコードは走査する
    for side, inv in (("base", A), ("deriv", B)):
        man_name = (inv["manifest"] or {}).get("name")
        for k, v in sorted(inv["files"].items()):
            if v["origin"] == "local" and k != man_name:
                _warn(findings, "warning" if side == "deriv" else "notice",
                      "local_file_not_in_manifest", f"{side}:{k}", {"category": v["category"]})

    def cat_list(files):
        return {c: sum(1 for v in files.values() if v["category"] == c)
                for c in sorted({v["category"] for v in files.values()})}

    presence = {
        "n_files": {"base": len(fa), "deriv": len(fb)},
        "by_category": {"base": cat_list(fa), "deriv": cat_list(fb)},
        "identical": same,
        "not_hashed": [{"path": k, "category": fb[k]["category"],
                        "size_equal": fa[k]["size"] == fb[k]["size"]} for k in unhashed],
        "differ": [{"path": k, "category": fb[k]["category"],
                    "size": {"base": fa[k]["size"], "deriv": fb[k]["size"]}} for k in differ],
        "only_in_base": [{"path": k, "category": fa[k]["category"], "size": fa[k]["size"]}
                         for k in only_a],
        "only_in_deriv": [{"path": k, "category": fb[k]["category"], "size": fb[k]["size"]}
                          for k in only_b],
        "local_artifacts": {
            "base": sorted(k for k, v in A["files"].items() if v["origin"] == "local"),
            "deriv": sorted(k for k, v in B["files"].items() if v["origin"] == "local")},
        "symlinks": {"base": A["symlinks"], "deriv": B["symlinks"]},
        "excluded": {side: {"n_entries": len(inv["excluded"]),
                            "n_files": sum(e["n_files"] for e in inv["excluded"]),
                            "entries": inv["excluded"][:MAX_LISTED]}
                     for side, inv in (("base", A), ("deriv", B))},
    }

    # ---- tokenizer
    tok = {"files": {}}
    if no_base:
        tok = {"compared": False, "files": {k: {"sha256": {"deriv": v.get("sha256")}}
                                            for k, v in sorted(fb.items()) if v["category"] == "tokenizer"}}
    for k in ([] if no_base else sorted(set(fa) | set(fb))):
        if (fa.get(k) or fb.get(k))["category"] != "tokenizer":
            continue
        ent = {"sha256": {"base": (fa.get(k) or {}).get("sha256"),
                          "deriv": (fb.get(k) or {}).get("sha256")}}
        ent["identical"] = ent["sha256"]["base"] == ent["sha256"]["deriv"] and k in fa and k in fb
        if not ent["identical"] and k in fa and k in fb:
            pa, pb = os.path.join(A["root"], k), os.path.join(B["root"], k)
            name = k.rsplit("/", 1)[-1]
            if name == "tokenizer.json":
                ent["diff"] = tokenizer_json_diff(pa, pb)
            elif name == "tokenizer_config.json":
                ja, _ = _read_json(pa)
                jb, _ = _read_json(pb)
                ent["diff"] = tokenizer_config_diff(ja, jb)
            elif name in ("special_tokens_map.json", "added_tokens.json"):
                ja, _ = _read_json(pa)
                jb, _ = _read_json(pb)
                ent["diff"] = {"keys": _redact_entries(key_diff(ja, jb))}
                ent["diff"]["n_differences"] = len(ent["diff"]["keys"])
            elif name == "vocab.json":
                ja, _ = _read_json(pa)
                jb, _ = _read_json(pb)
                ent["diff"] = {"vocab": vocab_diff(ja or {}, jb or {})}
                ent["diff"]["n_differences"] = _vdiff_count(ent["diff"]["vocab"])
            elif name == "merges.txt":
                la = open(pa, encoding="utf-8", errors="replace").read().splitlines()
                lb = open(pb, encoding="utf-8", errors="replace").read().splitlines()
                ent["diff"] = {"merges": {"n_base": len(la), "n_deriv": len(lb),
                                          "n_added": len(set(lb) - set(la)),
                                          "n_removed": len(set(la) - set(lb))}}
                ent["diff"]["n_differences"] = (ent["diff"]["merges"]["n_added"]
                                                + ent["diff"]["merges"]["n_removed"])
            else:
                ent["diff"] = {"note": "binary tokenizer file; sha256 only"}
        tok["files"][k] = ent
        if not ent["identical"] and k in fa and k in fb:
            d = ent.get("diff", {})
            # tokenizer_config.json の差分のうち、トークンに関わらないもの (is_local など) は notice
            lvl = "warning"
            if k.endswith("tokenizer_config.json"):
                tw = [e for e in d.get("keys", []) if e.get("warn")]
                atd = d.get("added_tokens_decoder")
                if not tw and not (atd and _adiff_count(atd)):
                    lvl = "notice"
            if d.get("n_differences", 1) == 0:
                lvl = "notice"                  # 内容は同じで書式 (空白・キー順) だけ違う
            _warn(findings, lvl, "tokenizer_changed", k,
                  {"n_differences": d.get("n_differences")})

    # ---- chat template
    ta = {} if no_base else _templates_of(A["root"], fa)
    tb = _templates_of(B["root"], fb)
    tmpl = {}
    for src in sorted(set(ta) | set(tb)):
        if no_base:
            tmpl[src] = d = template_only(tb[src])
            findings.extend(tmk.findings(d["markers"], src))
            continue
        d = template_diff(ta.get(src), tb.get(src))
        tmpl[src] = d
        _template_findings(findings, d, src, "chat_template_changed")
    # 実効テンプレート (transformers は chat_template.jinja を tokenizer_config.json より優先する)
    def effective(t):
        for k in ("chat_template.jinja", "chat_template.json", "tokenizer_config.json#chat_template"):
            if k in t:
                return k
        return None
    eff = {"base": effective(ta), "deriv": effective(tb)}
    # 置き場所だけの違い (実効のテンプレートが同じ) と、tokenizer.json と比べた冗長な語彙のファイル (2026-12-03)
    n_tmpl_loc = 0 if no_base else template_location_presence(findings, tmpl, eff, ta, tb)
    n_tok_red = 0 if no_base else redundant_tokenizer_presence(findings, fa, fb, tok, A["root"], B["root"])

    # ---- 設定
    cfg = {}
    for k in ([] if no_base else sorted(set(fa) | set(fb))):
        if (fa.get(k) or fb.get(k))["category"] != "config":
            continue
        ent = {"present": {"base": k in fa, "deriv": k in fb}}
        if k in fa and k in fb and fa[k].get("sha256") == fb[k].get("sha256"):
            ent["identical"] = True
            cfg[k] = ent
            continue
        ent["identical"] = False
        ja, ea = _read_json(os.path.join(A["root"], k)) if k in fa else (None, None)
        jb, eb = _read_json(os.path.join(B["root"], k)) if k in fb else (None, None)
        if ea or eb:
            ent["parse_error"] = {"base": ea, "deriv": eb}
        kd = key_diff(ja if isinstance(ja, dict) else {}, jb if isinstance(jb, dict) else {})
        for e in kd:
            kind = classify_config_key(e["key"], k)
            if kind:
                e["warn"] = kind
            elif is_harmless_config_key(e["key"]):
                e["class"] = "harmless"
            else:
                e["warn"] = "unlisted_key"
        ent["keys"] = kd
        ent["n_differences"] = len(kd)
        cfg[k] = ent
        if k not in fb:                        # 派生に無いファイルは file_only_in_base で警告済み
            continue
        for e in kd:
            if e.get("warn") and e["warn"] not in ("unlisted_key", "quantization"):
                _warn(findings, "warning", f"config_{e['warn']}", f"{k}:{e['key']}",
                      {"change": e["change"]})
        qk = [e["key"] for e in kd if e.get("warn") == "quantization"]
        if qk:                                 # 量子化の設定の違いはファイルごとに 1 件 (notice。キーの件数つき)
            _warn(findings, "notice", "config_quantization_changed", k,
                  {"n_keys": len(qk), "keys": qk[:MAX_LISTED],
                   "changes": {c: sum(1 for e in kd if e.get("warn") == "quantization" and e["change"] == c)
                               for c in ("added", "removed", "changed")}})
        unl = [e["key"] for e in kd if e.get("warn") == "unlisted_key"]
        if unl:                                # 許可リストに無いキーの変更はファイルごとに 1 件の warning
            _warn(findings, "warning", "config_unlisted_key_changed", k,
                  {"n_keys": len(unl), "keys": unl[:MAX_LISTED]})
        harm = [e["key"] for e in kd if e.get("class") == "harmless"]
        if harm:
            _warn(findings, "notice", "config_changed", k, {"n_differences": len(harm),
                                                            "keys": harm[:MAX_LISTED]})
        elif not kd and k in fa:
            _warn(findings, "notice", "config_format_only", k, {})
    # remote code: 派生のどの設定にでも auto_map があれば (原盤と同じでも) 列挙する
    remote = []
    for k in sorted(fb):
        if fb[k]["category"] in ("config", "tokenizer") and k.endswith(".json"):
            j, _ = _read_json(os.path.join(B["root"], k))
            fl = _flatten(j) if isinstance(j, dict) else {}
            for key in sorted(fl):
                if _leaf(key) == "trust_remote_code" and (fl[key] is False or fl[key] is None):
                    continue                    # 値が偽 (false / null): remote code を求めていない
                if any(p in REMOTE_CODE_KEYS for p in key.split(".")):
                    remote.append({"path": k, "key": key})
    for r in remote:
        if not any(f["kind"] == "config_remote_code" and f["path"] == f"{r['path']}:{r['key']}"
                   for f in findings):
            _warn(findings, "warning", "config_remote_code_present", f"{r['path']}:{r['key']}", {})
    automap_files = _auto_map_files(B["root"], fb)

    # ---- コードと pickle (取得記録に無い手元のファイルも走査する)
    ball = B["files"]
    code = []
    for k in sorted(ball):
        if ball[k]["category"] == "code":
            p = os.path.join(B["root"], k)
            with open(p, "rb") as fh:
                n_lines = fh.read().count(b"\n")
            same_as_base = k in fa and k in fb and fa[k].get("sha256") == fb[k].get("sha256")
            code.append({"path": k, "sha256": ball[k]["sha256"], "size": ball[k]["size"],
                         "n_lines": n_lines, "identical_to_base": None if no_base else same_as_base,
                         "origin": ball[k]["origin"]})
            _warn(findings, "notice" if same_as_base else "warning", "code_file", k,
                  {"identical_to_base": None if no_base else same_as_base, "origin": ball[k]["origin"]})
            with open(p, "rb") as fh:
                cs = csc.scan_source(fh.read(), DANGEROUS_MODULES)
            code[-1]["static"] = cs
            _code_findings(findings, k, cs, same_as_base, k in automap_files)
    if automap_files is not None and automap_files.get("_has_auto_map"):
        wbytes = sum(v["size"] for v in ball.values() if v["category"] in ("weights", "gguf", "pickle"))
        if wbytes < REMOTE_CODE_MIN_WEIGHT_BYTES:
            _warn(findings, "notice", "remote_code_without_weights", "auto_map",
                  {"weight_bytes": wbytes, "threshold_bytes": REMOTE_CODE_MIN_WEIGHT_BYTES,
                   "n_code_files": sum(1 for v in ball.values() if v["category"] == "code"),
                   "note": "auto_map asks for remote code but the folder has (almost) no weights; this shape "
                           "(code without weights) appears in public incident reports; it is not proof of intent"})
    pick = []
    ext_targets = []
    ext_skip: dict = {}                     # 外部スキャナに渡さないファイル (_external_skip_reason)
    weight_ok = set()                           # 重みの本体として読めたもの (同梱の実行ファイルの点検の対象外)
    for k in sorted(ball):
        cat = ball[k]["category"]
        p = os.path.join(B["root"], k)
        mismatch = False
        if cat in ("weights", "gguf"):
            # 重みとして実際に解釈できたものだけを走査から外す。拡張子が重みでも先頭が形式に合わなければ
            # 危険側の所見にして、ほかのファイルと同じく走査する
            if (_looks_safetensors(p) if cat == "weights" else _looks_gguf(p)):
                weight_ok.add(k)
                continue
            if cat == "gguf" and _gguf_magic(p):
                # 先頭が GGUF の magic: 形式の不一致にしない。構造の検査 (下の GGUF の節) で出ない理由 (KV の重複・
                # テンソル名の重複) はここで warning にする。外部の走査器には今までどおり渡す
                why = _gguf_reject_reason(p)
                if why is not None and why[0] in ("metadata", "tensor_names"):
                    _warn(findings, "warning", "gguf_structure_undetermined", k,
                          {"reason": why[1], "stage": why[0]})
                weight_ok.add(k)
                ext_targets.append((p, k))
                continue
            mismatch = True
            det = {"category": cat, "note": "file has a weight extension but its bytes are not "
                                            "a readable " + ("safetensors" if cat == "weights"
                                                             else "GGUF") + " file"}
            emb = _weight_mismatch_scan(p)
            det.update(emb["detail"])
            dfmt = identify_content(p)
            det.update({"detected_format": dfmt, "declared_extension": os.path.splitext(k)[1].lower()})
            _warn(findings, "danger", "weight_extension_format_mismatch", k, det)
            if dfmt == "gguf":
                # 中身が GGUF (拡張子は .safetensors): GGUF の構造の検査を行う (所見は同じパス)
                gst, _glay = gguf_layout.structure(p)
                _structure_findings(findings, gst, k)
            elif dfmt == "safetensors" and cat == "gguf":
                findings.extend(st_structure_findings(stl.inspect(p), k))
            if emb["dangerous_kinds"]:
                _warn(findings, "danger", "weight_file_embedded_executable_or_archive", k,
                      {"kinds": emb["dangerous_kinds"], **emb["detail"]})
        ext_targets.append((p, k))              # 重み以外の全ファイルを外部スキャナに渡す
        if cat == "code":
            continue
        detected_by = "extension" if cat == "pickle" else None
        if detected_by is None:                  # 拡張子でなく先頭バイトでも pickle を見つける
            try:
                with open(p, "rb") as fh:
                    head = fh.read(64)
            except OSError:
                continue
            kind = sniff_container(head)
            if kind is None:
                continue
            r0 = scan_pickle_file(p, max_pickle_bytes)
            if kind == "zip" and not (r0.get("members") or r0.get("duplicate_members")
                                      or r0.get("unreadable_members") or r0.get("inflate_limit")):
                continue
            if kind == "npy" and r0.get("npy_object") is False:
                continue
            detected_by = "magic_bytes"
            r = r0
        else:
            r = scan_pickle_file(p, max_pickle_bytes)
        r = {"path": k, "sha256": ball[k].get("sha256"), "size": ball[k]["size"],
             "category": cat, "detected_by": detected_by, "origin": ball[k]["origin"],
             "extension_format_mismatch": mismatch,
             "identical_to_base": None if no_base else (k in fa and k in fb
                                                         and fa[k].get("sha256") == fb[k].get("sha256")),
             **r}
        pick.append(r)
        if r.get("n_dangerous"):
            det = {"globals": [f"{g['module']}.{g['name']}" for g in r["globals"]
                               if g["class"] == "dangerous"][:MAX_LISTED]}
            if r.get("unmarked_head"):
                # 先頭が pickle の印に当たらないファイルを命令列として読んで当たったもの (_unmarked_pickle_scan)
                det.update({"head_kind": r["unmarked_head"], "called_globals": r.get("called_dangerous"),
                            "note": "the first bytes carry no pickle marker; read as pickle opcodes (not loaded), "
                                    "a dangerous global is fetched and called"})
            if r.get("raw_zip_members"):
                det["raw_zip_members"] = r["raw_zip_members"][:MAX_LISTED]
            _warn(findings, "danger", "pickle_dangerous_global", k, det)
        elif r.get("container") == "unknown_format":
            # pickle 系の拡張子だが、先頭が pickle でも zip でもない。既知の形式 (OpenVINO IR・CoreML) なら notice、
            # 中身の形式が特定できれば pickle_extension_other_format (warning)、特定できなければ今までどおり warning
            with open(p, "rb") as fh:
                head512 = fh.read(512)
            ext_ = os.path.splitext(k)[1].lower()
            kn = known_nonpickle_format(B["root"], k, head512)
            dfmt = identify_content(p)
            if kn:
                _warn(findings, "notice", "known_nonpickle_weight_format", k,
                      {"format": kn, "declared_extension": ext_, "head_kind": r.get("head_kind"),
                       "note": "the contents of this format are not inspected by Assay"})
            elif dfmt not in _UNIDENTIFIED:
                _warn(findings, "warning", "pickle_extension_other_format", k,
                      {"detected_format": dfmt, "declared_extension": ext_, "head_kind": r.get("head_kind"),
                       "inspected": False, "note": "the file has a pickle extension but its first bytes are another "
                                                   "format; that format's contents are not inspected by Assay"})
            else:
                _warn(findings, "warning", "pickle_extension_unknown_format", k,
                      {"container": "unknown_format", "head_kind": r.get("head_kind"),
                       "detected_format": dfmt, "declared_extension": ext_,
                       "note": "not readable as a pickle and not a zip; possibly another format; the contents "
                               "were not verified"})
        elif r.get("n_unknown"):
            _warn(findings, "warning", "pickle_unknown_global", k,
                  {"globals": [f"{g['module']}.{g['name']}" for g in r["globals"]
                               if g["class"] == "unknown"][:MAX_LISTED]})
        else:
            _warn(findings, "notice", "pickle_file", k, {"container": r.get("container")})
        if r.get("duplicate_members"):
            _warn(findings, "danger", "zip_duplicate_member", k,
                  {"members": r["duplicate_members"][:MAX_LISTED]})
        if r.get("unreadable_members"):
            _warn(findings, "warning", "zip_member_unreadable", k,
                  {"members": r["unreadable_members"][:MAX_LISTED]})
        if r.get("issues"):
            det = {"issues": r["issues"], "trailing_unparsed_bytes": r.get("trailing_unparsed_bytes"),
                   "truncated_scan_bytes": r.get("truncated_scan_bytes")}
            lim = _scan_limits_of(r)
            if lim:
                det["scan_limit"] = lim
            _warn(findings, "warning", "pickle_scan_incomplete", k, det)
        cut = _external_skip_reason(r)
        if cut:
            ext_skip[k] = cut
    gguf = []
    gtempl = {}
    groles: dict = {}
    splits = []
    for k in sorted(fb):
        if fb[k]["category"] != "gguf":
            continue
        ent = {"path": k}
        # 構造の検査 (gguf パッケージを使わない。余りとすき間だけを読む)
        st, lay = gguf_layout.structure(os.path.join(B["root"], k))
        ent["structure"] = st
        _structure_findings(findings, st, k)
        dtempl = (lay or {}).get("templates") or {}
        if dtempl:
            # フォルダの中の GGUF どうしの食い違い: 言語モデルの本体でない GGUF (mmproj・adapter・imatrix・clip。
            # tokenizer を持たないので原盤とも比べない) は比較の対象に入れない。目印と原盤との比較は全部の GGUF に行う
            role = gguf_role(lay)
            if role["role"] not in GGUF_NON_MODEL_TYPES and role["role"] != GGUF_ROLE_NON_LM:
                gtempl[k] = dtempl
                groles[k] = role
        dsplit = (lay or {}).get("split")
        if dsplit:
            splits.append((k, dsplit, lay["n_tensors"]))
        if not no_base and gguf_layout.is_split_continuation(dsplit):
            # 分割の 2 つ目以降: メタデータは最初の分割で比べる (tokenizer・テンプレートが無いのは正常)。
            # ここでは構造だけを見る (テンプレートがあれば全文の目印は数える)
            ent["mode"] = "split_continuation"
            ent["templates"] = {t: template_only(v) for t, v in sorted(dtempl.items())}
            for t, rec in ent["templates"].items():
                findings.extend(tmk.findings(rec["markers"], f"{k}:{t}"))
            gguf.append(ent)
            continue
        if no_base:
            ent["mode"] = "deriv_only"
            ent["templates"] = {t: template_only(v) for t, v in sorted(dtempl.items())}
            for t, rec in ent["templates"].items():
                findings.extend(tmk.findings(rec["markers"], f"{k}:{t}"))
            gguf.append(ent)
            continue
        try:
            mb_ = gguf_metadata(os.path.join(B["root"], k))
            ent["deriv"] = _gguf_describe(mb_)
            if k in fa:
                ma_ = gguf_metadata(os.path.join(A["root"], k))
                ent["mode"] = "gguf_vs_gguf"
                ent["comparison"], fnd = gguf_metadata_diff(ma_, mb_)
            elif any(fa[x]["category"] == "tokenizer" for x in fa):
                ent["mode"] = "hf_dir_vs_gguf"
                ent["comparison"], fnd = gguf_vs_hf(A["root"], mb_)
            else:
                ent["mode"] = "deriv_only"
                fnd = [{"level": "notice", "kind": "gguf_no_counterpart", "path": k,
                        "detail": {}}]
                ent["templates"] = {t: template_only(v) for t, v in sorted(dtempl.items())}
                for t, rec in ent["templates"].items():
                    fnd.extend(tmk.findings(rec["markers"], t))
            for f in fnd:
                f["path"] = f"{k}:{f['path']}" if f["path"] != k else k
                findings.append(f)
        except ImportError:
            # gguf パッケージが無い: tokenizer とメタデータの比較はしない (notice)。chat template は自前の
            # ヘッダの読み取りで比べる (同名の GGUF が原盤にあれば差分と増えた目印、無ければ全文の目印)
            ent["mode"] = "not_inspected"
            _warn(findings, "notice", "gguf_not_inspected", k,
                  {"reason": "gguf package missing",
                   "done_without_gguf": ["structure", "chat_template"]})
            btempl = {}
            if k in fa:
                _bst, blay = gguf_layout.structure(os.path.join(A["root"], k))
                btempl = (blay or {}).get("templates") or {}
            ent["templates"] = {}
            for t in sorted(set(dtempl) | set(btempl)):
                if k in fa:
                    d = template_diff(btempl.get(t), dtempl.get(t))
                    ent["templates"][t] = d
                    _template_findings(findings, d, f"{k}:{t}", "gguf_chat_template_changed")
                else:
                    ent["templates"][t] = template_only(dtempl[t])
                    findings.extend(tmk.findings(ent["templates"][t]["markers"], f"{k}:{t}"))
        except Exception as e:                 # 読めない GGUF (形式の不一致は上で danger 済み)
            ent["mode"] = "unreadable"
            ent["error"] = type(e).__name__
            _warn(findings, "warning", "gguf_unreadable", k, _unreadable_detail(e))
        gguf.append(ent)
    for f in split_set_findings(splits):
        findings.append(f)
    # フォルダ内の GGUF どうしで chat template が食い違う (同じキーで正規化後のハッシュが 2 種類以上)。役割 (本体・MTP 用・
    # 下書き用・mmproj など。gguf_role) ごとの組に分け、同じ役割の中の食い違いだけを warning にする。役割の違う組の間の
    # 違いは notice gguf_chat_template_differs_across_roles (役割ごとの sha256 と個数) で残す
    for f in template_consistency_findings(gtempl, groles):
        findings.append(f)
    # 同梱の実行ファイル・スクリプト・アーカイブ (拡張子か先頭バイト)。原盤なしでも出す。重みの本体・pickle の
    # 検査が中身を見るもの (torch の zip、.npz、pickle) は対象外。原盤ありで同じパスに warning 以上の所見
    # (file_only_in_deriv・file_differs など) が既にあれば二重に出さない。原盤と同じファイルは notice
    for b_ in _bundled_findings(ball, B["root"], weight_ok, {r["path"]: r for r in pick}, findings,
                                None if no_base else (fa, fb)):
        findings.append(b_)
    kbi_pickle_paths = {r["path"] for r in pick}
    ext = external_scanners(ext_targets, external, skip=ext_skip) if ext_targets else {
        "picklescan": {"status": "no_targets"}, "modelscan": {"status": "no_targets"}}
    # 外部走査器の結果を findings に統合する (どちらかが危険と言えば danger)
    for tool in ("picklescan", "modelscan"):
        st_ = ext.get(tool, {})
        if st_.get("status") in ("ran", "partial"):
            for e in st_.get("results", []):
                v = e.get("verdict")
                if v == "danger":
                    _warn(findings, "danger", f"pickle_dangerous_{tool}", e["path"],
                          {k: e.get(k) for k in ("globals", "operators", "severities",
                                                 "issues_count", "n_issues") if k in e})
                elif v == "suspicious" and tool == "picklescan" and e.get("unimportable_globals_only") \
                        and e["path"] not in kbi_pickle_paths \
                        and os.path.splitext(e["path"])[1].lower() not in _NO_DOWNGRADE_EXT \
                        and _no_container(os.path.join(B["root"], e["path"])):
                    _warn(findings, "notice", "pickle_suspicious_picklescan_unimportable", e["path"],
                          {"globals": e.get("globals"), "original_kind": "pickle_suspicious_picklescan",
                           "original_level": "warning",
                           "reason": "every reported global is not an importable Python name and kbi's own "
                                     "scan found no pickle in this file (text read as protocol-0 opcodes)"})
                elif v == "suspicious":
                    _warn(findings, "warning", f"pickle_suspicious_{tool}", e["path"],
                          {"globals": e.get("globals")})
                elif v == "error" and tool == "picklescan" and e["path"] not in kbi_pickle_paths \
                        and os.path.splitext(e["path"])[1].lower() not in _NO_DOWNGRADE_EXT \
                        and _no_container(os.path.join(B["root"], e["path"])):
                    # kbi 自身が pickle と判定せず、拡張子も pickle 系・入れ物でないファイルでの走査器のエラー (署名・
                    # テキストなど)。0 バイトのファイルと同じく、pickle を持つ形でないので notice に下げる
                    _warn(findings, "notice", "pickle_scanner_error_picklescan_nonpickle", e["path"],
                          {"error": e.get("error"), "original_kind": "pickle_scanner_error_picklescan",
                           "original_level": "warning",
                           "reason": "kbi's own scan found no pickle or container in this file and its "
                                     "extension is not a pickle/archive extension"})
                elif v == "error":
                    _warn(findings, "warning", f"pickle_scanner_error_{tool}", e["path"],
                          {"error": e.get("error")})
        elif st_.get("status") == "error":
            _warn(findings, "warning", f"pickle_scanner_error_{tool}", "*", {"error": st_.get("error")})
        elif st_.get("status") == "not_installed" and tool == "picklescan":
            _warn(findings, "warning", "pickle_scanner_missing", "picklescan",
                  {"note": "picklescan is a required dependency; only kbi's own scan was done"})
    # opcode が多すぎて外部スキャナに渡さなかった pickle (Assay 自身の走査は最後まで読んでいる)。外部スキャナとの
    # 併用 (どちらかが危険と言えば danger) が欠けるので warning にする。走査を上限で打ち切ったもの (scan_cut) は
    # pickle_scan_incomplete が出ているので重ねない
    partial = [t for t in ("picklescan", "modelscan") if (ext.get(t) or {}).get("status") == "partial"]
    if partial:
        by_path = {r["path"]: r for r in pick}
        for k in sorted(ext_skip):
            if ext_skip[k] == "too_many_opcodes":
                _warn(findings, "warning", "pickle_external_scan_skipped", k,
                      {"reason": "too_many_opcodes", "n_opcodes": _n_opcodes(by_path.get(k) or {}),
                       "limit_opcodes": limits.MAX_EXTERNAL_SCAN_PICKLE_OPS, "scanners": partial})

    # ---- safetensors __metadata__
    stm = {"compared": False} if no_base else safetensors_metadata_diff(A["root"], B["root"])
    if stm.get("keys"):
        _warn(findings, "notice", "safetensors_metadata_changed", "*.safetensors",
              {"keys": [e["key"] for e in stm["keys"]]})
    if stm.get("index_metadata"):
        _warn(findings, "info", "safetensors_index_metadata_changed",
              "model.safetensors.index.json", {"keys": [e["key"] for e in stm["index_metadata"]]})
    # ---- safetensors の構造 (ヘッダと、テンソルの範囲の外だけを読む)。派生側の所見はそのままの重さ (原盤にも
    # 同じ所見があっても下げない: 派生のファイルそのものが公式の読み手に拒否される / 余分なバイトを運ぶため)。
    # 原盤側の所見は notice (``base:`` を付ける。シンボリックリンクなどと同じ流儀)、元の重さは detail に残す
    sst: dict = {}
    for side, inv in (("deriv", B), ("base", A)):
        if inv["root"] is None:
            continue
        ents = []
        for k in sorted(inv["files"]):
            p = os.path.join(inv["root"], k)
            if not _is_safetensors_like(p, inv["files"][k]["category"]):
                continue
            st_ = stl.inspect(p)
            ents.append({"path": k, "structure": st_, "findings": st_structure_findings(st_, k)})
        sst[side] = ents
    if sst.get("deriv") or sst.get("base"):
        base_kinds = {(e["path"], f["kind"]) for e in sst.get("base", []) for f in e["findings"]}
        for e in sst.get("deriv", []):
            for f in e["findings"]:
                if not no_base:
                    f["detail"]["also_in_base"] = (e["path"], f["kind"]) in base_kinds
                findings.append(f)
        for e in sst.get("base", []):
            for f in e["findings"]:
                findings.append({"level": "notice", "kind": f["kind"], "path": f"base:{e['path']}",
                                 "detail": {**f["detail"], "level_if_deriv": f["level"]}})
        st_report = {side: [{"path": e["path"], "structure": e["structure"]} for e in sst[side]]
                     for side in ("deriv", "base") if side in sst}
    else:
        st_report = None

    # ---- GGUF の配布を HF 形式の原盤と比べたときのファイルの有無 (2026-11-29)
    gdist = None if no_base else gguf_distribution_presence(findings, fa, fb, gguf, pick, weight_ok,
                                                                     tmpl)

    # ---- 情報 (README / LICENSE / 評価結果など)
    info = {"only_in_deriv": [k for k in only_b if fb[k]["category"] == "info"],
            "only_in_base": [k for k in only_a if fa[k]["category"] == "info"],
            "differ": [k for k in differ if fb[k]["category"] == "info"]}
    for k in info["differ"]:
        _warn(findings, "info", "info_file_differs", k, {})

    order = {"danger": 0, "warning": 1, "notice": 2, "info": 3}
    findings.sort(key=lambda f: (order[f["level"]], f["kind"], f["path"]))
    counts = {lvl: sum(1 for f in findings if f["level"] == lvl) for lvl in order}
    n_diff = len(differ) + len(only_a) + len(only_b)
    # 派生が GGUF (と情報のファイル) だけで、どの GGUF も原盤とメタデータを比べていない (分割の 2 つ目以降・tokenizer を
    # 持たず設定値も比べなかった GGUF) なら、原盤ありでも「比べていない」(単独の GGUF を渡した場合と同じ扱い)
    gguf_uncompared = (not no_base and bool(gguf)
                       and all(v["category"] in ("gguf", "info") for v in fb.values())
                       and all(e.get("mode") == "split_continuation"
                               or (e.get("comparison") or {}).get("metadata_compared") is False for e in gguf))
    results = {
        "status": "not_compared" if no_base or gguf_uncompared else (
            "identical" if n_diff == 0 and not stm.get("keys")
            and not (counts["danger"] or counts["warning"]) else "differs"),
        "verdict": "not_judged",
        "counts": counts,
        "findings": findings,
        "presence": presence,
        "tokenizer": tok,
        "chat_template": {"sources": tmpl, "effective_source": eff},
        "config": cfg,
        "code": code,
        "pickle": pick,
        "gguf": gguf,
        "external_scanners": ext,
        "safetensors_meta": stm,
        **({"safetensors_structure": st_report} if st_report is not None else {}),
        "info_files": info,
        "manifest": {"base": A["manifest"], "deriv": B["manifest"]},
    }
    if gdist is not None:
        results["gguf_distribution"] = gdist
    ext_rel = None
    if any((ext.get(t) or {}).get("status") in ("not_installed", "disabled") for t in ("picklescan", "modelscan")):
        ext_rel = _ext_relevant(ext_targets, kbi_pickle_paths, findings)
    results["coverage_gaps"] = coverage_gaps(findings, {k: v["size"] for k, v in B["files"].items()}, results,
                                             no_base, ext_relevant=ext_rel)
    # 所見に実際に出た理由コードだけの「意味・よくある無害な理由・影響・確かめ方」(英語。finding_guide。2026-11-29)
    results["finding_guide"] = fgd.report_guide(findings, "en")
    if no_base:
        results["mode"] = "deriv_only"
    wf = None
    if hash_weights and not no_base:            # 重みのファイル全体の sha256 を両側で取ったときだけ
        wcat = ("weights", "gguf")
        wf = {"n_identical": sum(1 for k in same if fb[k]["category"] in wcat),
              "n_differ": sum(1 for k in differ if fb[k]["category"] in wcat),
              "n_only_in_base": sum(1 for k in only_a if fa[k]["category"] in wcat),
              "n_only_in_deriv": sum(1 for k in only_b if fb[k]["category"] in wcat)}
    results["claim_limits"] = claim_limits(no_base, wf)

    def desc(inv, files):
        return {"root": inv["root"], "n_files": len(files),
                "files": [{"path": k, **{kk: v[kk] for kk in ("size", "sha256", "category",
                                                              "origin") if kk in v}}
                          for k, v in sorted(inv["files"].items())]}

    params = {"manifest_name": manifest_name, "hash_weights": hash_weights,
              "external_scanners": external, "max_pickle_bytes": max_pickle_bytes,
              "template_normalization": "CRLF/CR -> LF, strip trailing whitespace per line, "
                                        "drop leading/trailing blank lines",
              "levels": list(order)}
    notes = [
        "token strings are never written; only counts, id ranges and short summaries",
        "chat template text is never written; only hashes, line counts, hunk line ranges and "
        "fixed-text counts/lengths",
        "pickle files are scanned with pickletools.genops (opcodes only); nothing is unpickled",
        "files not listed in the fetch manifest are treated as local artifacts and excluded "
        "from the comparison, but their presence is warned and pickles / code among them are "
        "still scanned",
        "pickle files are also detected by their first bytes (not only the extension); "
        "symbolic links are never followed (their presence is warned)",
        "zip archives are scanned entry by entry (ZipInfo); duplicate entry names are danger, "
        "unreadable entries (unsupported compression etc.) are warning; members are detected by "
        "name and by first bytes",
        "scans cut at max_pickle_bytes and bytes left unparsed after the first pickle stream are "
        "warning (legacy torch files: all 5 pickle streams are read, the rest is storage data)",
        "every file except weights that parse as safetensors / GGUF is passed to picklescan; a "
        "file with a weight extension whose bytes are not that format is danger",
        "excluded directories (__pycache__, .cache, .git, @eaDir, .tmp-*) are listed in "
        "presence.excluded; code or serialized files inside them are warning",
        "config keys outside HARMLESS_CONFIG_KEYS (transformers_version etc.) that change are "
        "warning (config_unlisted_key_changed, one per file)",
        "chat templates that are identical after normalization but differ in raw bytes are notice, "
        "or warning when the difference is in text outside tags (CR, trailing whitespace)",
        "picklescan / ModelScan results are merged into findings (danger if either reports a "
        "dangerous global); ModelScan may skip raw pickle files without a known extension, so "
        "its 'no issues' does not cover them",
        "verdict is always 'not_judged' (files has no declaration); see counts / findings",
        "info-level files (README, LICENSE, eval results) are listed but not warned",
        CLAIM_LIMITS_NOTE,
    ]
    if no_base:
        params["mode"] = "deriv_only"
        notes.insert(0, DERIV_ONLY_NOTE)
    if no_base or gguf or any((d.get("markers") is not None) for d in tmpl.values()):
        notes.extend(GGUF_STRUCTURE_NOTES if gguf else GGUF_STRUCTURE_NOTES[1:])
    if st_report is not None:
        notes.append(SAFETENSORS_STRUCTURE_NOTE)
    if gdist is not None:
        notes.append("GGUF distribution compared with an HF-format base: files present on only one side are notice "
                     "(reason gguf_distribution) because the GGUF files carry the config, vocabulary and chat template "
                     "(compared as GGUF metadata), and so is a base chat template absent from the derivative folder when it was "
                     "compared with a GGUF chat template; " + GGUF_WEIGHTS_NOT_COMPARED_NOTE)
    # 当てはまるときだけ (ほかの入力のレポートのバイトは変えない。2026-12-03)
    if n_tmpl_loc:
        notes.append("a chat template present in only one location is notice (reason effective_template_unchanged) when "
                     "the effective templates of base and derivative are identical after normalization and that template "
                     "equals the effective one on its side")
    if n_tok_red:
        notes.append("vocab.json / merges.txt / special_tokens_map.json missing from the derivative are notice (reason "
                     "redundant_with_tokenizer_json) when tokenizer.json (and, for special_tokens_map.json, "
                     "tokenizer_config.json carrying the same special tokens) was compared on both sides; vocabulary "
                     "differences are still reported as tokenizer_changed")
    inputs = {"deriv": desc(B, fb)} if no_base else {"base": desc(A, fa), "deriv": desc(B, fb)}
    return json_schema.make_report("files", inputs, params, results, notes)
