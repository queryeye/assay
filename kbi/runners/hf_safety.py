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
``TOKENIZER_LOAD_KW`` (``use_safetensors=True``、``trust_remote_code=False``、``local_files_only=True``) を使い、
transformers を import する前に ``set_offline_env`` で ``HF_HUB_OFFLINE=1`` を既定にする (ネットワークに出ない)。
"""
from __future__ import annotations

import json
import os

SAFE_WEIGHTS_NAME = "model.safetensors"
SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
ADAPTER_CONFIG_NAME = "adapter_config.json"
# 名前だけで pickle 形式 (かその可能性がある) とみなす拡張子。中身は開かない
PICKLE_LIKE_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")

# from_pretrained に必ず渡す引数 (モデル / tokenizer・config)。local_files_only: 手元のフォルダだけを読み、取りに行かない
MODEL_LOAD_KW = {"use_safetensors": True, "trust_remote_code": False, "local_files_only": True}
TOKENIZER_LOAD_KW = {"trust_remote_code": False, "local_files_only": True}
# transformers を import する前に設定する環境変数 (利用者が自分で設定していれば、その値を使う)
OFFLINE_ENV = {"HF_HUB_OFFLINE": "1"}


def set_offline_env() -> None:
    """transformers (と huggingface_hub) を import する前に呼ぶ: ネットワークに出ない設定を既定にする。"""
    for k, v in OFFLINE_ENV.items():
        os.environ.setdefault(k, v)


class WeightsFormatError(ValueError):
    """transformers で読む前の事前確認に通らない (CLI の終了コード 2。メッセージは日本語の 1 行。``en`` に同じ内容の
    英語の 1 行を持つ (CLI の --lang en で使う))。"""

    def __init__(self, msg: str, en: str | None = None):
        super().__init__(msg)
        self.en = en


def _is_plain_name(name) -> bool:
    return (isinstance(name, str) and name not in ("", ".", "..") and "/" not in name
            and "\\" not in name and os.path.basename(name) == name)


def check_model_dir(path: str) -> dict:
    """transformers で読んでよいフォルダかを、transformers を import せずに確かめる。

    戻り値: ``{"weights": 読む入口のファイル名, "safetensors_files": [読むシャードの名前],
    "ignored_pickle_like": [読まない pickle 形式らしいファイルの名前]}``。通らなければ ``WeightsFormatError``。"""
    p = os.path.abspath(path)
    if not os.path.isdir(p):
        raise WeightsFormatError(f"モデルのフォルダが無い: {path}", f"model folder not found: {path}")
    names = sorted(os.listdir(p))
    pickle_like = [n for n in names if n.lower().endswith(PICKLE_LIKE_SUFFIXES)
                   and os.path.isfile(os.path.join(p, n))]
    note = f" (pickle 形式らしい {', '.join(pickle_like)} は読まない)" if pickle_like else ""
    note_en = f" (pickle-like {', '.join(pickle_like)} are not read)" if pickle_like else ""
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
