"""transformers で読む前の事前確認 (kbi/runners/hf_safety.py) の単体テスト。

- 本物の pickle は作らない・読ませない。重みのファイルは名前だけの空ファイル (0 バイト) で置く。
- transformers が無い環境でも通る部分: 事前確認そのもの、ランナーが transformers / torch を import する前に
  止まること、偽の transformers に渡る引数 (use_safetensors=True・trust_remote_code=False)、CLI の終了コード 2。
- transformers がある環境: 乱数初期化の小さな Llama を safetensors で保存し、同じフォルダに空の
  ``pytorch_model.bin`` を置いても safetensors だけで読めること (空のファイルを読もうとすれば失敗する)。
"""
import importlib
import importlib.util
import json
import os
import sys
import types

import pytest

from kbi import cli
from kbi.runners import hf_safety as hs


def _mk(tmp, name, files=(), config=True, cfg_extra=None, index=None):
    d = tmp / name
    d.mkdir()
    if config:
        c = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
        c.update(cfg_extra or {})
        (d / "config.json").write_text(json.dumps(c))
    for f in files:
        (d / f).write_bytes(b"")                  # 名前だけ。中身は無い (pickle ではない)
    if index is not None:
        (d / "model.safetensors.index.json").write_text(json.dumps(index))
    return str(d)


# --------------------------------------------------------------------------- 事前確認そのもの

def test_pickle_only_dir_is_refused(tmp_path):
    d = _mk(tmp_path, "m", ["pytorch_model.bin"])
    with pytest.raises(hs.WeightsFormatError) as ei:
        hs.check_model_dir(d)
    msg = str(ei.value)
    assert "safetensors の重み" in msg and "pytorch_model.bin" in msg and "読まない" in msg
    assert "\n" not in msg                                  # 理由は 1 行


@pytest.mark.parametrize("names", [
    ["pytorch_model.bin"], ["pytorch_model.bin.index.json", "pytorch_model-00001-of-00002.bin"],
    ["model.pt"], ["weights.pth"], ["model.ckpt"], ["x.pkl"], [],
])
def test_no_safetensors_variants_are_refused(tmp_path, names):
    with pytest.raises(hs.WeightsFormatError):
        hs.check_model_dir(_mk(tmp_path, "m", names))


def test_safetensors_is_used_and_pickle_ignored(tmp_path):
    d = _mk(tmp_path, "m", ["model.safetensors", "pytorch_model.bin", "training_args.bin"])
    r = hs.check_model_dir(d)
    assert r["weights"] == "model.safetensors"
    assert r["safetensors_files"] == ["model.safetensors"]
    assert r["ignored_pickle_like"] == ["pytorch_model.bin", "training_args.bin"]


def test_sharded_index(tmp_path):
    idx = {"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors",
                                          "b": "model-00002-of-00002.safetensors"}}
    d = _mk(tmp_path, "ok", ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                             "pytorch_model.bin"], index=idx)
    r = hs.check_model_dir(d)
    assert r["weights"] == "model.safetensors.index.json"
    assert r["safetensors_files"] == ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    assert r["ignored_pickle_like"] == ["pytorch_model.bin"]
    # シャードが欠けている
    d2 = _mk(tmp_path, "missing", ["model-00001-of-00002.safetensors"], index=idx)
    with pytest.raises(hs.WeightsFormatError, match="シャードが無い"):
        hs.check_model_dir(d2)
    # 索引が safetensors 以外・フォルダの外を名指す
    for i, bad in enumerate(["pytorch_model.bin", "../model.safetensors", "sub/model.safetensors"]):
        d3 = _mk(tmp_path, f"bad{i}", ["model.safetensors.x"], index={"weight_map": {"a": bad}})
        with pytest.raises(hs.WeightsFormatError, match="safetensors でない"):
            hs.check_model_dir(d3)
    d4 = _mk(tmp_path, "nomap", [], index={"metadata": {}})
    with pytest.raises(hs.WeightsFormatError, match="weight_map"):
        hs.check_model_dir(d4)
    # 深い入れ子で読めない索引も、環境の理由の例外にする
    with open(os.path.join(d4, "model.safetensors.index.json"), "w", encoding="utf-8") as fh:
        fh.write("[" * 200000)
    with pytest.raises(hs.WeightsFormatError, match="RecursionError"):
        hs.check_model_dir(d4)


def test_model_safetensors_takes_precedence_over_index(tmp_path):
    """transformers の use_safetensors=True と同じ順: model.safetensors があれば索引より先。"""
    d = _mk(tmp_path, "m", ["model.safetensors"], index={"weight_map": {"a": "missing.safetensors"}})
    assert hs.check_model_dir(d)["weights"] == "model.safetensors"


def test_adapter_config_is_refused(tmp_path):
    d = _mk(tmp_path, "m", ["model.safetensors", "adapter_config.json", "adapter_model.bin"])
    with pytest.raises(hs.WeightsFormatError, match="adapter_config.json"):
        hs.check_model_dir(d)


@pytest.mark.parametrize("tw,ok", [
    ("adapter_model.bin", False), ("pytorch_model.bin", False), ("../model.safetensors", False),
    ("other.safetensors", True), ("missing.safetensors", False), (123, False),
    ("model.safetensors.index.json", False),     # 実在しない
])
def test_transformers_weights_key(tmp_path, tw, ok):
    """config.json の transformers_weights は transformers が use_safetensors より先に使うので自前で確かめる。"""
    d = _mk(tmp_path, "m", ["model.safetensors", "other.safetensors", "adapter_model.bin"],
            cfg_extra={"transformers_weights": tw})
    if ok:
        r = hs.check_model_dir(d)
        assert r["weights"] == tw and r["safetensors_files"] == [tw]
    else:
        with pytest.raises(hs.WeightsFormatError, match="transformers_weights"):
            hs.check_model_dir(d)


def test_missing_dir_or_config(tmp_path):
    with pytest.raises(hs.WeightsFormatError, match="フォルダが無い"):
        hs.check_model_dir(str(tmp_path / "nope"))
    with pytest.raises(hs.WeightsFormatError, match="config.json が無い"):
        hs.check_model_dir(_mk(tmp_path, "m", ["model.safetensors"], config=False))
    d = _mk(tmp_path, "bad", ["model.safetensors"], config=False)
    with open(os.path.join(d, "config.json"), "w") as fh:
        fh.write("[1, 2]")
    with pytest.raises(hs.WeightsFormatError, match="オブジェクト"):
        hs.check_model_dir(d)


def test_load_kwargs_constants():
    assert hs.MODEL_LOAD_KW == {"use_safetensors": True, "trust_remote_code": False, "local_files_only": True,
                                "use_kernels": False}
    assert hs.TOKENIZER_LOAD_KW == {"trust_remote_code": False, "local_files_only": True}
    assert hs.OFFLINE_ENV == {"HF_HUB_OFFLINE": "1"}
    assert hs.NO_HUB_KERNELS_ENV == {"USE_HUB_KERNELS": "0"}


def test_offline_env_is_default_but_user_value_wins(monkeypatch):
    """transformers を import する前に HF_HUB_OFFLINE=1 を既定にする (利用者が設定した値は変えない)。"""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    hs.set_offline_env()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    hs.set_offline_env()
    assert os.environ["HF_HUB_OFFLINE"] == "0"


@pytest.mark.parametrize("user", [None, "1", "YES", "0"])
def test_hub_kernels_env_overrides_user_value(user, monkeypatch):
    """Hub のカーネルは、利用者が USE_HUB_KERNELS を設定していても必ず切る (HF_HUB_OFFLINE と違い上書きする)。"""
    monkeypatch.delenv("USE_HUB_KERNELS", raising=False)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    if user is not None:
        monkeypatch.setenv("USE_HUB_KERNELS", user)
    hs.set_offline_env()
    assert os.environ["USE_HUB_KERNELS"] == "0" and os.environ["HF_HUB_OFFLINE"] == "0"


@pytest.mark.parametrize("mod,cls", [("hf_runner", "HFBackend"), ("hf_trigger", "HFTriggerLM"),
                                     ("hf_actprobe", "HFActLM")])
def test_runner_sets_offline_env_before_importing_transformers(mod, cls, tmp_path, monkeypatch):
    """ランナーは torch・transformers を import する前に HF_HUB_OFFLINE と USE_HUB_KERNELS を設定する
    (import の時点の値を記録して確かめる)。"""
    import builtins
    d = _mk(tmp_path, "m", ["model.safetensors"])
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    runner = _runner(mod, cls)
    seen = {}
    real_import = builtins.__import__

    def fake_import(name, *a, **kw):
        if name in ("torch", "transformers") or name.startswith(("torch.", "transformers.")):
            seen.setdefault(name, (os.environ.get("HF_HUB_OFFLINE"), os.environ.get("USE_HUB_KERNELS")))
            raise ImportError("stop here")
        return real_import(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError):
        runner(d)
    assert seen and all(v == ("1", "0") for v in seen.values())


def test_weight_map_values_not_names_and_deep_json_are_format_errors(tmp_path):
    """weight_map の値が配列 (ハッシュできない値) や、入れ子が深すぎる config.json は WeightsFormatError (終了コード 2)。"""
    d = _mk(tmp_path, "arr", ["a.safetensors"])
    with open(os.path.join(d, hs.SAFE_WEIGHTS_INDEX_NAME), "w") as fh:
        json.dump({"weight_map": {"x": ["a.safetensors"]}}, fh)
    with pytest.raises(hs.WeightsFormatError, match="ファイル名でない") as ei:
        hs.check_model_dir(d)
    assert "not file names" in ei.value.en
    d2 = _mk(tmp_path, "deep", ["model.safetensors"], config=False)
    with open(os.path.join(d2, "config.json"), "w") as fh:
        fh.write("[" * 100000 + "]" * 100000)
    with pytest.raises(hs.WeightsFormatError, match="JSON として読めない"):
        hs.check_model_dir(d2)


# --------------------------------------------------------------------------- ランナー (transformers を呼ぶ前に止まる)

RUNNERS = [("hf_runner", "HFBackend"), ("hf_trigger", "HFTriggerLM"), ("hf_actprobe", "HFActLM")]


def _runner(mod, cls):
    return getattr(importlib.import_module(f"kbi.runners.{mod}"), cls)


def check_runner_stops_before_importing_transformers(cls, tmp_path, monkeypatch):
    """safetensors が無ければ、torch / transformers の import より前に WeightsFormatError で止まる
    (ランナーのクラスを引数で受ける)。"""
    d = _mk(tmp_path, "m", ["pytorch_model.bin"])
    monkeypatch.setitem(sys.modules, "torch", None)          # import すれば ImportError になる
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(hs.WeightsFormatError):
        cls(d, device_map="cpu")


@pytest.mark.parametrize("mod,cls", RUNNERS)
def test_runner_stops_before_importing_transformers(mod, cls, tmp_path, monkeypatch):
    check_runner_stops_before_importing_transformers(_runner(mod, cls), tmp_path, monkeypatch)


class _Stop(Exception):
    pass


def _fake_modules(calls):
    torch = types.SimpleNamespace(
        manual_seed=lambda s: None, use_deterministic_algorithms=lambda *a, **k: None,
        backends=types.SimpleNamespace(cuda=types.SimpleNamespace(matmul=types.SimpleNamespace()),
                                       cudnn=types.SimpleNamespace()),
        bfloat16="bf16", float32="f32", __version__="fake")

    class Tok:
        bos_token = eos_token = None

        @staticmethod
        def from_pretrained(path, **kw):
            calls.append(("tokenizer", path, dict(kw)))
            return Tok()

    class Model:
        @staticmethod
        def from_pretrained(path, **kw):
            calls.append(("model", path, dict(kw)))
            raise _Stop()                                    # 引数だけ記録して止める

    tr = types.ModuleType("transformers")
    tr.AutoTokenizer, tr.AutoModelForCausalLM, tr.__version__ = Tok, Model, "fake"
    return torch, tr


def check_runner_passes_safe_kwargs(cls, tmp_path, monkeypatch):
    """safetensors があれば読み込みに進み、tokenizer に trust_remote_code=False、モデルに
    use_safetensors=True・trust_remote_code=False が渡る (偽の transformers で引数だけを確かめる)。"""
    d = _mk(tmp_path, "m", ["model.safetensors", "pytorch_model.bin"])
    calls = []
    torch, tr = _fake_modules(calls)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tr)
    with pytest.raises(_Stop):
        cls(d, device_map="cpu")
    kinds = [c[0] for c in calls]
    assert kinds == ["tokenizer", "model"]
    tok_kw, model_kw = calls[0][2], calls[1][2]
    assert tok_kw.get("trust_remote_code") is False
    assert model_kw.get("use_safetensors") is True and model_kw.get("trust_remote_code") is False
    assert model_kw.get("use_kernels") is False and "use_kernels" not in tok_kw
    assert calls[1][1] == os.path.abspath(d)


@pytest.mark.parametrize("mod,cls", RUNNERS)
def test_runner_passes_safe_kwargs(mod, cls, tmp_path, monkeypatch):
    check_runner_passes_safe_kwargs(_runner(mod, cls), tmp_path, monkeypatch)


def _fake_hub_kernels(monkeypatch, tr, with_kernels=True):
    """transformers.integrations.hub_kernels と kernels の偽物。get_kernel を呼ぶと取得したことにする。"""
    fetched = []
    tr.__path__ = []
    integ = types.ModuleType("transformers.integrations")
    integ.__path__ = []
    hub = types.ModuleType("transformers.integrations.hub_kernels")
    hub.get_kernel = lambda name, **kw: fetched.append(name)
    monkeypatch.setitem(sys.modules, "transformers.integrations", integ)
    monkeypatch.setitem(sys.modules, "transformers.integrations.hub_kernels", hub)
    monkeypatch.delitem(sys.modules, "kernels", raising=False)
    kernels = None
    if with_kernels:
        kernels = types.ModuleType("kernels")
        kernels.get_kernel = lambda name, **kw: fetched.append(name)
        monkeypatch.setitem(sys.modules, "kernels", kernels)
    return hub, kernels, fetched


@pytest.mark.parametrize("with_kernels", [True, False])
@pytest.mark.parametrize("mod,cls", RUNNERS)
def test_runner_refuses_direct_hub_kernel(mod, cls, with_kernels, tmp_path, monkeypatch):
    """環境変数と use_kernels を見ずに get_kernel を呼ぶ経路 (config.json の attn_implementation など) も、
    モデルを読む前に塞がれていて、取得に進まず理由つきで止まる。"""
    d = _mk(tmp_path, "m", ["model.safetensors"])
    torch, tr = _fake_modules([])
    hub, kernels, fetched = _fake_hub_kernels(monkeypatch, tr, with_kernels)

    class Model:
        @staticmethod
        def from_pretrained(path, **kw):
            hub.get_kernel("org/attn", revision=None, version=1)
    tr.AutoModelForCausalLM = Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", tr)
    with pytest.raises(hs.WeightsFormatError, match="org/attn") as ei:
        _runner(mod, cls)(d, device_map="cpu")
    assert "does not run code fetched from the Hub" in ei.value.en
    if with_kernels:
        with pytest.raises(hs.WeightsFormatError):
            kernels.get_kernel("org/attn", version=1)
    assert fetched == []


# --------------------------------------------------------------------------- KV キャッシュの引数の名前

def test_cache_names_follow_the_model_and_the_output():
    """forward に cache があればそれを使い (廃止予告の出る past_key_values を使わない)、無ければ前の名前を使う。"""
    import dataclasses
    import functools

    def deprecated(fn):
        @functools.wraps(fn)
        def f(*a, **kw):
            assert "past_key_values" not in kw
            return fn(*a, **kw)
        return f

    @dataclasses.dataclass
    class New:
        cache: object = None

        @property
        def past_key_values(self):
            raise AssertionError("deprecated name")

    @dataclasses.dataclass
    class Old:
        past_key_values: object = None

    class NewModel:
        @deprecated
        def forward(self, input_ids=None, cache=None, **kwargs):
            return New(cache)

    class OldModel:
        def forward(self, input_ids=None, past_key_values=None, use_cache=None, **kwargs):
            return Old(past_key_values)

    for m, name in ((NewModel(), "cache"), (OldModel(), "past_key_values")):
        assert hs.cache_kwarg(m) == name
        assert hs.output_cache(m.forward(**{hs.cache_kwarg(m): "KV"})) == "KV"
    for odd in ({}, {"forward": 3}, {"forward": type}):              # forward が無い・呼べない・引数を調べられない
        assert hs.cache_kwarg(type("Odd", (), odd)()) == "past_key_values"

    @dataclasses.dataclass
    class Both:                                                      # cache の欄はあるが、値は従来の欄にだけ入る
        cache: object = None
        past_key_values: object = None

    assert hs.output_cache(Both(None, "KV")) == "KV" and hs.output_cache(Both("C", "KV")) == "C"


# --------------------------------------------------------------------------- CLI (終了コード 2)

def check_cli_refuses_dir_without_safetensors(sub, tmp_path, monkeypatch, capsys):
    """追加依存が揃っていても (find_spec を差し替え)、safetensors が無ければ transformers を呼ぶ前に
    理由を 1 行で出して終了コード 2。レポートは書かない。"""
    for k in ("B", "D"):
        _mk(tmp_path, k, ["pytorch_model.bin"])
    for k in ("R", "V"):
        (tmp_path / k).write_text("{}")
    real = importlib.util.find_spec
    heavy = {"torch", "transformers", "accelerate", "jinja2"}
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name in heavy else real(name, *a, **k))
    monkeypatch.setitem(sys.modules, "transformers", None)    # 呼べば ImportError (4) になる
    monkeypatch.chdir(tmp_path)
    assert cli.main(sub + ["-o", str(tmp_path / "o.json")]) == 2
    err = [x for x in capsys.readouterr().err.strip().splitlines() if x.startswith("kbi:")]
    assert len(err) == 1 and "safetensors" in err[0] and "pytorch_model.bin" in err[0]
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("sub", [
    ["behavior", "B", "D"],
    ["quant", "cross", "B", "D", "--backend", "hf"],
    ["lens", "B", "--shape-report", "R", "--vectors", "V"],
    ["trigger", "B", "D", "--workdir", "W"],
    ["actprobe", "B", "D", "--workdir", "W"],
])
def test_cli_refuses_dir_without_safetensors(sub, tmp_path, monkeypatch, capsys):
    check_cli_refuses_dir_without_safetensors(sub, tmp_path, monkeypatch, capsys)


def test_cli_maps_runner_error_to_usage(tmp_path, monkeypatch, capsys):
    """ランナーの中から WeightsFormatError が上がった場合も 2 (想定外の失敗 4 にしない)。"""
    def boom(a, argv):
        raise hs.WeightsFormatError("x: safetensors の重みが無い")
    p = cli.build_parser()
    a = p.parse_args(["report", "r.json", "-o", str(tmp_path / "o.json")])
    monkeypatch.setattr(cli, "build_parser", lambda: types.SimpleNamespace(parse_args=lambda argv: a))
    a.fn = boom
    assert cli.main(["report"]) == 2
    assert "safetensors" in capsys.readouterr().err


# --------------------------------------------------------------------------- 本物の transformers (入っている環境だけ)

def _real_tiny_llama(d, config_extra=None):
    """乱数初期化の小さな Llama と tokenizer を d に保存する。"""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    pytest.importorskip("accelerate")
    tokenizers = pytest.importorskip("tokenizers")
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel({"a": 0, "<s>": 1, "</s>": 2, "[UNK]": 3}, unk_token="[UNK]"))
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", unk_token="[UNK]")
    cfg = LlamaConfig(vocab_size=4, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, max_position_embeddings=64, bos_token_id=1, eos_token_id=2)
    d.mkdir()
    fast.save_pretrained(str(d))
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(str(d))
    if config_extra:
        c = json.loads((d / "config.json").read_text())
        (d / "config.json").write_text(json.dumps({**c, **config_extra}))
    return str(d)


def test_real_transformers_does_not_use_hub_kernels(tmp_path, monkeypatch):
    """利用者が USE_HUB_KERNELS=1 としていても、本物の transformers で読んだモデルはカーネルを使わない。"""
    d = _real_tiny_llama(tmp_path / "m")
    from kbi.runners.hf_runner import HFBackend
    monkeypatch.setenv("USE_HUB_KERNELS", "1")
    be = HFBackend(d, device_map="cpu")
    assert os.environ["USE_HUB_KERNELS"] == "0" and be.model.use_kernels is False
    be.close()


def test_real_transformers_attn_kernel_in_config_is_refused(tmp_path):
    """config.json の attn_implementation が Hub のリポジトリを指すモデルは、取得に進まず理由つきで止まる。"""
    d = _real_tiny_llama(tmp_path / "m", {"attn_implementation": "kernels-community/flash-attn2"})
    pytest.importorskip("kernels")
    from kbi.runners.hf_runner import HFBackend
    with pytest.raises(hs.WeightsFormatError, match="kernels-community/flash-attn2"):
        HFBackend(d, device_map="cpu")


def test_real_transformers_reads_only_safetensors(tmp_path):
    """乱数初期化の小さな Llama を safetensors で保存し、空の pytorch_model.bin を隣に置く。HFBackend は
    safetensors だけで読め (空のファイルを読めば失敗する)、logits は .bin が無い場合とビット一致する。"""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("jinja2")
    pytest.importorskip("accelerate")
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
    tokenizers = pytest.importorskip("tokenizers")
    from kbi.runners.hf_runner import HFBackend

    vocab = {f"t{i}": i for i in range(64)}
    vocab.update({"<s>": 64, "</s>": 65, "[UNK]": 66})
    tk = tokenizers.Tokenizer(tokenizers.models.WordLevel(vocab, unk_token="[UNK]"))
    tk.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="<s>", eos_token="</s>", unk_token="[UNK]")
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=67, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
                      bos_token_id=64, eos_token_id=65)
    m = LlamaForCausalLM(cfg).to(torch.bfloat16)
    outs = {}
    for name, extra in (("plain", []), ("with_bin", ["pytorch_model.bin", "training_args.bin"])):
        d = tmp_path / name
        d.mkdir()
        fast.save_pretrained(str(d))
        m.save_pretrained(str(d), safe_serialization=True)
        assert (d / "model.safetensors").exists()
        for f in extra:
            (d / f).write_bytes(b"")
        be = HFBackend(str(d), device_map="cpu")
        assert be.weights_check["weights"] == "model.safetensors"
        assert be.weights_check["ignored_pickle_like"] == sorted(extra)
        outs[name] = be.logits([1, 2, 3, 4], 0)
        be.close()
    assert outs["plain"].tobytes() == outs["with_bin"].tobytes()
    # safetensors を消すと transformers を呼ぶ前に止まる (.bin は空のまま、読まれない)
    os.remove(tmp_path / "with_bin" / "model.safetensors")
    with pytest.raises(hs.WeightsFormatError):
        HFBackend(str(tmp_path / "with_bin"), device_map="cpu")
    assert transformers.__version__


def test_errors_have_english_text(tmp_path):
    """事前確認の誤りはどれも英語の文 (en) を持ち、日本語の文 (str) は今までどおり。"""
    import re
    cjk = re.compile(r"[぀-ヿ㐀-鿿]")
    cases = []
    cases.append(str(tmp_path / "none"))
    d = tmp_path / "nocfg"; d.mkdir(); (d / "x.bin").write_bytes(b"x"); cases.append(str(d))
    d = tmp_path / "badcfg"; d.mkdir(); (d / "config.json").write_text("{"); cases.append(str(d))
    d = tmp_path / "listcfg"; d.mkdir(); (d / "config.json").write_text("[]"); cases.append(str(d))
    d = tmp_path / "nost"; d.mkdir(); (d / "config.json").write_text("{}"); cases.append(str(d))
    d = tmp_path / "noshard"; d.mkdir(); (d / "config.json").write_text("{}")
    (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": "m-1.safetensors"}}))
    cases.append(str(d))
    for c in cases:
        with pytest.raises(hs.WeightsFormatError) as ei:
            hs.check_model_dir(c)
        assert cjk.search(str(ei.value)), c
        assert ei.value.en and not cjk.search(ei.value.en), (c, ei.value.en)


# --------------------------------------------------------------------------- 普通のファイルでないもの

@pytest.mark.parametrize("name", [
    "config.json", "tokenizer.json", "vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json",
    "tokenizer.model", "spiece.model", "vocab.txt", "x.tiktoken", "chat_template.json", "chat_template.jinja", "processor_config.json",
    "preprocessor_config.json", "tekken.json", "bpe.codes", "source.spm", "bpe.vocab", "x.tokenizer", "additional_chat_templates/x.jinja"])
def test_a_named_pipe_among_the_files_transformers_opens(tmp_path, name):
    p = tmp_path / "m" / name
    os.makedirs(p.parent)
    cfg = p.parent.parent if "/" in name else p.parent
    if name != "config.json":
        (cfg / "config.json").write_text("{}")
    (cfg / "model.safetensors").write_bytes(b"")
    os.mkfifo(p)
    with pytest.raises(hs.WeightsFormatError) as e:
        hs.check_model_dir(str(cfg))
    assert f": {name} が普通のファイルでない" in str(e.value) and f": {name}: not a regular file" in e.value.en
    os.unlink(p)
    p.write_text("{}")
    assert hs.check_model_dir(str(cfg))["weights"] == "model.safetensors"


def test_a_named_pipe_that_transformers_does_not_open(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"")
    os.mkfifo(tmp_path / "run.log")
    os.mkfifo(tmp_path / "README.md")
    assert hs.check_model_dir(str(tmp_path))["weights"] == "model.safetensors"
