"""transformers でモデルを読む前の、自前の事前確認。

transformers の ``from_pretrained`` は、指定しなければフォルダに safetensors が無いときに pickle 形式の重み
(``pytorch_model.bin`` など) を ``torch.load`` で読み、``config.json`` の ``transformers_weights`` が名指す
ファイル (``adapter_model.bin`` を含む) を読み、フォルダに ``adapter_config.json`` があれば PEFT のアダプタを
重ねて読む (transformers 5.23.0 の ``modeling_utils.py`` と ``integrations/peft.py`` を読んで確認)。kbi は
検査対象の pickle をデシリアライズしないので、transformers を呼ぶ前にここで次を確かめ、合わなければ理由を
1 行で ``WeightsFormatError`` にして止める (CLI では終了コード 2)。

- フォルダと ``config.json`` (JSON のオブジェクト) がある。
- ``config.json`` に ``transformers_weights`` があれば、フォルダ直下の ``*.safetensors`` か
  ``*.safetensors.index.json`` の実在するファイルを名指していること。
- ``adapter_config.json`` が無い (アダプタは統合した重みにしてから渡す)。
- transformers が ``use_safetensors=True`` で選ぶのと同じ順に ``model.safetensors`` か
  ``model.safetensors.index.json`` があり、索引ならその全シャードがフォルダ直下に実在する。

同じフォルダに pickle 形式の重みがあっても読まない (``ignored_pickle_like`` に名前だけ残す)。ファイルの中身は
``config.json``・索引の JSON 以外は開かない (存在と名前だけを見る)。読み込みの引数は ``MODEL_LOAD_KW`` /
``TOKENIZER_LOAD_KW`` (``use_safetensors=True``、``trust_remote_code=False``、``local_files_only=True`` など) を使い、
transformers を import する前に ``set_offline_env`` で ``HF_HUB_OFFLINE=1`` を既定にする (ネットワークに出ない)。

Hub のカーネル (``kernels`` パッケージが Hugging Face Hub から取得して実行する、コンパイル済みのコードや Python) は
使わない。transformers 5.25 以降は ``kernels`` が必須の依存で、``use_kernels`` を指定しなければ有効として扱い、GPU に
読み込むと Hub のカーネルを探す。取得したコードを実行しないという方針に反するので、次のどれでも切る。

- 環境変数 ``USE_HUB_KERNELS=0``: transformers を import する前に、利用者の値があっても**上書きする**
  (transformers 5.24 以前は import のときに、5.25 以降は使うたびに読む)。
- 読み込みの引数 ``use_kernels=False`` (対応する範囲の下限の 5.23 でも受け取る引数で、そこでは既定値と同じ)。
- ``block_hub_kernels``: 上の 2 つを見ずに ``get_kernel`` を呼ぶ経路 (``config.json`` の ``attn_implementation`` が Hub の
  リポジトリや FlashAttention を指すとき、EETQ や GPU での MXFP4 の量子化版) を、理由を出して止める。
"""
from __future__ import annotations

import contextlib
import importlib
import inspect
import json
import os
import re
import sys

from ..core import determinism, infile

SAFE_WEIGHTS_NAME = "model.safetensors"
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
ADAPTER_CONFIG_NAME = "adapter_config.json"

# from_pretrained に必ず渡す引数 (モデル / tokenizer・config)。local_files_only: 手元のフォルダだけを読み、取りに行かない。
# use_kernels: Hub のカーネルに差し替えない (モデルだけの引数)
MODEL_LOAD_KW = {"use_safetensors": True, "trust_remote_code": False, "local_files_only": True, "use_kernels": False}
TOKENIZER_LOAD_KW = {"trust_remote_code": False, "local_files_only": True}
# transformers を import する前に設定する環境変数 (利用者が自分で設定していれば、その値を使う)
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1"}
# 同じく import の前に設定するが、利用者の値があっても上書きする (Hub のカーネルのコードを実行しない)
NO_HUB_KERNELS_ENV = {"USE_HUB_KERNELS": "0"}


def set_offline_env() -> None:
    """transformers (と huggingface_hub) を import する前に呼ぶ: ネットワークに出ない設定を既定にし、Hub のカーネルを
    必ず切る。"""
    for k, v in OFFLINE_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.update(NO_HUB_KERNELS_ENV)


class WeightsFormatError(ValueError):
    """transformers で読む前の事前確認に通らない (CLI の終了コード 2。メッセージは日本語の 1 行。``en`` に同じ内容の
    英語の 1 行を持つ (CLI の --lang en で使う))。"""

    def __init__(self, msg: str, en: str | None = None):
        super().__init__(msg)
        self.en = en


class ModelNotSupportedError(RuntimeError):
    """この検査・このモデルの組では動かせない (同梱コードが要る、層や出力の重みを見つけられないなど)。入力の形の誤りでは
    ないので、CLI の終了コードは 4。メッセージは日本語の 1 行で、``en`` に同じ内容の英語の 1 行を持つ。"""

    def __init__(self, msg: str, en: str | None = None):
        super().__init__(msg)
        self.en = en


# 対になっていないサロゲートが原因の失敗の文 (Python の UnicodeEncodeError、tokenizers の JSON の読み取り、値の表示)
_SURROGATE_ERROR = re.compile(r"surrogate|hex escape|\\ud[89a-f]|[\ud800-\udfff]", re.I)


def _bad_text_files(path: str, undecodable: bool) -> list:
    """フォルダの直下の JSON のうち、対になっていないサロゲートを含むものの名前。undecodable なら、設定・tokenizer・チャットテンプレートの
    ファイルのうち、UTF-8 として読めないもの。"""
    out = []
    for n in sorted(os.listdir(path)):
        p = os.path.join(path, n)
        if not n.endswith((".json", ".jinja", ".txt") if undecodable else ".json") or not os.path.isfile(p):
            continue
        try:
            with open(p, encoding="utf-8") as fh:
                text = fh.read()
            if not undecodable and determinism.has_lone_surrogate(json.dumps(json.loads(text), ensure_ascii=False)):
                out.append(n)
        except UnicodeDecodeError:
            if undecodable:
                out.append(n)
        except (OSError, ValueError, RecursionError):
            continue
    return out


@contextlib.contextmanager
def explain_load_failure(path: str):
    """transformers の読み込みを包み、次の失敗だけを言い換える (ほかの失敗はそのまま)。

    - 同梱コードが要る: ``ModelNotSupportedError`` (transformers の文は ``trust_remote_code=True`` を勧めるが、Assay は同梱
      コードを実行しない)。
    - フォルダの JSON に UTF-8 で表せない文字 (対になっていないサロゲート) があるか、ファイルが UTF-8 でない:
      ``WeightsFormatError``。"""
    try:
        yield
    except (WeightsFormatError, ModelNotSupportedError):
        raise
    except Exception as e:                      # noqa: BLE001 - tokenizers は Exception そのものを上げる
        if not (isinstance(e, ValueError) and "trust_remote_code" in str(e)):
            name = type(e).__name__
            if isinstance(e, UnicodeDecodeError):
                files = _bad_text_files(path, True)
                ja, en = "が UTF-8 でないので、transformers が読めない", "not valid UTF-8, so transformers cannot load it"
            else:                               # tokenizers が JSON を読めないときの例外の型は Exception そのもの
                files = _bad_text_files(path, False) if type(e) is Exception or _SURROGATE_ERROR.search(str(e)) else []
                ja = "に UTF-8 で表せない文字 (対になっていないサロゲート、\\ud800 など) があり、transformers が読めない"
                en = ("a character that UTF-8 cannot hold (an unpaired surrogate such as \\ud800), so transformers cannot "
                      "load it")
            if not files:
                raise
            raise WeightsFormatError(f"{path}: {', '.join(files)} {ja} ({name})",
                                     f"{path}: {', '.join(files)}: {en} ({name})") from e
        raise ModelNotSupportedError(
            f"{path}: このモデルを読むには、フォルダに同梱されたコードの実行が要る (入っている transformers は、この構造を"
            "自分では知らない)。Assay は同梱コードを実行しないので、モデルを動かす検査はこのモデルに掛けられない",
            f"{path}: loading this model needs the code bundled in the folder to be run (the installed transformers does "
            "not have this structure itself). Assay does not run bundled code, so the checks that run a model cannot be "
            "used on this model") from e


def _refuse_hub_kernel(kernel_name=None, *args, **kwargs):
    raise WeightsFormatError(
        f"このモデルは Hugging Face Hub のカーネル ({kernel_name}) を必要とする設定になっている。Assay は Hub から取得した"
        "コードを実行しないので、このモデルは動かせない (config.json の attn_implementation と quantization_config を確かめる)",
        en=f"this model is configured to need a kernel from the Hugging Face Hub ({kernel_name}). Assay does not run code "
           "fetched from the Hub, so it cannot run this model (check attn_implementation and quantization_config in "
           "config.json)")


def block_hub_kernels() -> None:
    """transformers を import した後、モデルを読む前に呼ぶ: Hub のカーネルを直接取り出す入口 (``get_kernel``) を、
    ``WeightsFormatError`` を上げる関数に差し替える。環境変数と ``use_kernels=False`` はこの入口を止めない。
    差し替えは今のプロセスの中だけで、戻さない。"""
    try:
        hub = importlib.import_module("transformers.integrations.hub_kernels")
    except ImportError:
        return
    # kernels が入っていれば、hub_kernels の import で読み込まれている
    for mod in (hub, sys.modules.get("kernels")):
        if hasattr(mod, "get_kernel"):
            mod.get_kernel = _refuse_hub_kernel


def cache_kwarg(model) -> str:
    """KV キャッシュを渡す引数の名前。新しい transformers では ``cache`` で、前の名前 ``past_key_values`` は受け取るが廃止を
    予告する (5.40 で取り除く)。forward に ``cache`` があればそれ、無ければ ``past_key_values``。どちらでも渡す中身は同じ。"""
    try:
        names = inspect.signature(type(model).forward).parameters
    except (AttributeError, TypeError, ValueError):
        names = ()
    return "cache" if "cache" in names else "past_key_values"


def output_cache(out):
    """forward の出力から KV キャッシュを取り出す (出力のクラスが ``cache`` の欄を持てばそれ、無ければ
    ``past_key_values``)。"""
    if "cache" in getattr(type(out), "__dataclass_fields__", {}) and out.cache is not None:
        return out.cache                                   # 欄があっても空なら、従来の欄を見る
    return getattr(out, "past_key_values", None)           # どちらの欄も無い出力 (独自の状態を返す構造) もある


def require_cache(out, model):
    """``output_cache`` と同じ。無ければ ``ModelNotSupportedError`` (続きを 1 トークンだけ渡すと、前の文脈の無い計算になる)。"""
    c = output_cache(out)
    if c is None:
        name = type(model).__name__
        raise ModelNotSupportedError(
            f"{name}: この構造のモデルは KV キャッシュを返さないので、この検査は掛けられない",
            f"{name}: models of this structure do not return a KV cache, so this check cannot be used on them")
    return c


# 1 行分のキャッシュを候補の数に広げると、持っている状態が全部広がると確かめた型 (transformers での置き場と名前)。
# 照合は名前でなく、入っている transformers がその名前で公開しているクラスそのものと行う (名前が変わっても、前の名前が
# 別名として残っていれば当たる。同じ名前の別のクラスには当たらない)
_CACHE_UTILS = "transformers.cache_utils"
COPYABLE_CACHES = ((_CACHE_UTILS, "DynamicCache"), ("transformers.models.minimax.modeling_minimax", "MiniMaxCache"))
COPYABLE_LAYERS = tuple((_CACHE_UTILS, n) for n in (
    "DynamicLayer", "DynamicSlidingWindowLayer", "DynamicCompressedLayer", "DynamicSlidingWindowCompressedLayer",
    "DummyLayer"))


def _known_classes(places) -> tuple:
    """(モジュール, 名前) の並び → 今のプロセスにあるクラス。読み込まれていないモジュールは飛ばす (そのモジュールの
    クラスの物は、まだ作られていない)。"""
    got = (getattr(sys.modules.get(m), n, None) for m, n in places)
    return tuple(c for c in got if isinstance(c, type))


def unknown_cache_types(cache) -> list:
    """KV キャッシュとその層のうち、上の一覧に無い型の名前 (重複なし、出た順)。空なら ``cache_is_copyable`` が真。
    キャッシュそのものが知らない型なら、層は見ない。"""
    if not any(type(cache) is c for c in _known_classes(COPYABLE_CACHES)):
        return [type(cache).__name__]
    known = _known_classes(COPYABLE_LAYERS)
    return list(dict.fromkeys(type(ly).__name__ for ly in cache.layers if not any(type(ly) is c for c in known)))


def cache_is_copyable(cache) -> bool:
    """1 行分の KV キャッシュを ``batch_repeat_interleave`` で候補の数に広げてよいか。キャッシュとその層が全部、上の一覧に
    ある型そのものであるときだけ True。知らない型は、広げる手段があっても False (畳み込み・再帰の状態を持つ層には、注意機構の
    分だけを広げて状態を広げないものがある)。"""
    return not unknown_cache_types(cache)


def _is_plain_name(name) -> bool:
    return (isinstance(name, str) and name not in ("", ".", "..") and "/" not in name
            and "\\" not in name and os.path.basename(name) == name)


# 設定・tokenizer・チャットテンプレートのファイルの名前の末尾。どの名前を読むかは tokenizer の種類で違う (vocab.json・merges.txt・
# tokenizer.model・*.tiktoken・special_tokens_map.json など) ので、末尾で見る。重みは別に確かめる
_READ_SUFFIXES = (".json", ".jinja", ".txt", ".model", ".tiktoken", ".spm", ".codes", ".vocab", ".tokenizer")
_TEMPLATES_DIR = "additional_chat_templates"


def _not_regular_files(p: str, names: list) -> list:
    """transformers が開きうるファイルのうち、普通のファイルでないもの (フォルダからの相対パス)。"""
    d = os.path.join(p, _TEMPLATES_DIR)
    sub = [f"{_TEMPLATES_DIR}/{n}" for n in sorted(os.listdir(d))] if os.path.isdir(d) else []
    return [n for n in names + sub if n.lower().endswith(_READ_SUFFIXES) and infile.not_regular(os.path.join(p, n))]


def check_model_dir(path: str) -> dict:
    """transformers で読んでよいフォルダかを、transformers を import せずに確かめる。

    戻り値: ``{"weights": 読む入口のファイル名, "safetensors_files": [読むシャードの名前],
    "ignored_pickle_like": [読まない pickle 形式らしいファイルの名前]}``。通らなければ ``WeightsFormatError``。"""
    p = os.path.abspath(path)
    if not os.path.isdir(p):
        raise WeightsFormatError(f"モデルのフォルダが無い: {path}", f"model folder not found: {path}")
    names = sorted(os.listdir(p))
    pickle_like = infile.pickle_like(p)
    note = f" (pickle 形式らしい {', '.join(pickle_like)} は読まない)" if pickle_like else ""
    note_en = f" (pickle-like {', '.join(pickle_like)} are not read)" if pickle_like else ""
    odd = _not_regular_files(p, names)
    if odd:                                     # 名前つきパイプなどは、開くと書き手が現れるまで止まる
        raise WeightsFormatError(f"{path}: {', '.join(odd)} が普通のファイルでない (名前つきパイプ・ソケット・デバイス) ので読まない",
                                 f"{path}: {', '.join(odd)}: not a regular file (named pipe, socket or device), so it is "
                                 "not read")
    cfg_path = os.path.join(p, "config.json")
    if not os.path.isfile(cfg_path):
        raise WeightsFormatError(f"{path}: config.json が無い{note}", f"{path}: config.json not found{note_en}")
    try:
        with open(cfg_path, encoding="utf-8") as fh:
            cfg = json.load(fh)
    except (UnicodeDecodeError, ValueError, RecursionError) as e:
        raise WeightsFormatError(f"{path}: config.json を JSON として読めない ({type(e).__name__})",
                                 f"{path}: config.json cannot be read as JSON ({type(e).__name__})") from None
    if not isinstance(cfg, dict):
        raise WeightsFormatError(f"{path}: config.json が JSON のオブジェクトではない",
                                 f"{path}: config.json is not a JSON object")
    if os.path.exists(os.path.join(p, ADAPTER_CONFIG_NAME)):
        raise WeightsFormatError(f"{path}: {ADAPTER_CONFIG_NAME} があるフォルダは読まない (transformers が "
                                 f"アダプタを重ねて読むため。統合した safetensors の重みにしてから渡す){note}",
                                 f"{path}: a folder with {ADAPTER_CONFIG_NAME} is not read (transformers would "
                                 f"load the adapter on top; merge it into safetensors weights first){note_en}")
    tw = cfg.get("transformers_weights")
    if tw is not None:
        ok = (_is_plain_name(tw) and (tw.endswith(".safetensors") or tw.endswith(".safetensors.index.json"))
              and os.path.isfile(os.path.join(p, tw)))
        if not ok:
            raise WeightsFormatError(f"{path}: config.json の transformers_weights がフォルダ直下の safetensors の"
                                     f"重みを名指していない ({tw!r})。safetensors 以外の重みは読まない{note}",
                                     f"{path}: transformers_weights in config.json does not name safetensors "
                                     f"weights directly in the folder ({tw!r}); weights other than safetensors are "
                                     f"not read{note_en}")
        entry = tw
    elif os.path.isfile(os.path.join(p, SAFE_WEIGHTS_NAME)):
        entry = SAFE_WEIGHTS_NAME
    elif os.path.isfile(os.path.join(p, SAFE_WEIGHTS_INDEX_NAME)):
        entry = SAFE_WEIGHTS_INDEX_NAME
    else:
        raise WeightsFormatError(f"{path}: safetensors の重み ({SAFE_WEIGHTS_NAME} か {SAFE_WEIGHTS_INDEX_NAME}) "
                                 f"が無い。kbi は safetensors 以外の重みを読まない{note}",
                                 f"{path}: no safetensors weights ({SAFE_WEIGHTS_NAME} or {SAFE_WEIGHTS_INDEX_NAME}); "
                                 f"kbi does not read weights other than safetensors{note_en}")
    if entry.endswith(".index.json"):
        try:
            with open(os.path.join(p, entry), encoding="utf-8") as fh:
                wm = json.load(fh).get("weight_map")
        except (UnicodeDecodeError, ValueError, AttributeError, RecursionError) as e:
            raise WeightsFormatError(f"{path}: {entry} を読めない ({type(e).__name__})",
                                     f"{path}: cannot read {entry} ({type(e).__name__})") from None
        if not isinstance(wm, dict) or not wm:
            raise WeightsFormatError(f"{path}: {entry} に weight_map が無い", f"{path}: {entry} has no weight_map")
        bad = sorted({repr(v) for v in wm.values() if not isinstance(v, str)})
        if bad:
            raise WeightsFormatError(f"{path}: {entry} の weight_map にファイル名でない値がある ({', '.join(bad[:3])})",
                                     f"{path}: the weight_map of {entry} has values that are not file names "
                                     f"({', '.join(bad[:3])})")
        shards = sorted({v for v in wm.values()})
        bad = [s for s in shards if not (_is_plain_name(s) and s.endswith(".safetensors"))]
        if bad:
            raise WeightsFormatError(f"{path}: {entry} がフォルダ直下の safetensors でないファイルを名指す "
                                     f"({', '.join(map(str, bad[:3]))})",
                                     f"{path}: {entry} names files that are not safetensors directly in the folder "
                                     f"({', '.join(map(str, bad[:3]))})")
        missing = [s for s in shards if not os.path.isfile(os.path.join(p, s))]
        if missing:
            raise WeightsFormatError(f"{path}: {entry} のシャードが無い ({', '.join(missing[:3])}"
                                     + (f" ほか {len(missing) - 3} 個" if len(missing) > 3 else "") + ")",
                                     f"{path}: shards of {entry} not found ({', '.join(missing[:3])}"
                                     + (f" and {len(missing) - 3} more" if len(missing) > 3 else "") + ")")
    else:
        shards = [entry]
    return {"weights": entry, "safetensors_files": list(shards), "ignored_pickle_like": pickle_like}
