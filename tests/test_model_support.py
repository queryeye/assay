"""モデルを動かす検査が、動かせない構造を断ること・キャッシュを使い回せない構造でも同じ値を出すこと。

lens・trigger・actprobe の、構造に関わる入口を小さな模型で確かめる (transformers は要らない)。"""
import json
import sys
import types

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from kbi import cli, cli_checks
from kbi.runners import hf_safety as H


# --------------------------------------------------------------------------- キャッシュを使い回せるか

CU, MM = "transformers.cache_utils", "transformers.models.minimax.modeling_minimax"


@pytest.fixture(autouse=True)
def cache_modules(monkeypatch, request):
    """transformers のキャッシュの型の置き場の代わり (実物を使う試験を除く)。"""
    if request.node.name == "test_known_types_expand_every_state":
        return
    for m, names in ((CU, ["DynamicCache", *KNOWN, "LinearAttentionLayer"]), (MM, ["MiniMaxCache"])):
        mod = types.ModuleType(m)
        for n in names:
            setattr(mod, n, type(n, (), {"batch_repeat_interleave": lambda self, n: None}))
        monkeypatch.setitem(sys.modules, m, mod)


def _of(name, **attrs):
    """transformers の型の物 (置き場に無い名前なら、その名前の別のクラスの物)。"""
    cls = next((getattr(sys.modules[m], name) for m in (CU, MM) if hasattr(sys.modules[m], name)), None)
    x = (cls or type(name, (), {}))()
    vars(x).update(attrs)
    return x


KNOWN = ["DynamicLayer", "DynamicSlidingWindowLayer", "DynamicCompressedLayer", "DynamicSlidingWindowCompressedLayer",
         "DummyLayer"]


@pytest.mark.parametrize("layers,ok", [
    ([], True), (KNOWN, True), (["DynamicLayer", "LinearAttentionLayer"], False),
    (["LinearAttentionAndFullAttentionLayer", "DynamicLayer"], False), (["DynamicLayer", "SomeNewLayer"], False)])
def test_cache_is_copyable_only_for_known_types(layers, ok):
    ls = [_of(n) for n in layers]
    for c in ("DynamicCache", "MiniMaxCache"):
        assert H.cache_is_copyable(_of(c, layers=ls)) is ok
    assert H.cache_is_copyable(_of("SomeNewCache", layers=ls)) is False
    assert H.cache_is_copyable(None) is False


def test_known_types_are_the_classes_themselves(monkeypatch):
    """照合は名前でなくクラスそのもの: 同じ名前の別のクラスには当たらず、名前が変わっても別名が残っていれば当たる。"""
    same_name = type("DynamicLayer", (), {})()
    assert H.unknown_cache_types(_of("DynamicCache", layers=[same_name])) == ["DynamicLayer"]
    assert H.unknown_cache_types(type("DynamicCache", (), {"layers": []})()) == ["DynamicCache"]
    renamed = type("RenamedLayer", (), {})
    monkeypatch.setattr(sys.modules[CU], "DynamicLayer", renamed)
    assert H.cache_is_copyable(_of("DynamicCache", layers=[renamed()]))
    # 置き場のモジュールが読み込まれていなければ、どの型も知らない
    c = _of("DynamicCache", layers=[])
    monkeypatch.delitem(sys.modules, CU)
    assert H.unknown_cache_types(c) == ["DynamicCache"] and not H.cache_is_copyable(c)


def test_unknown_cache_types_are_named_once_in_order():
    ls = [_of(n) for n in ("NewB", "DynamicLayer", "NewA", "NewB")]
    ls.append(ls[0])
    assert H.unknown_cache_types(_of("DynamicCache", layers=ls)) == ["NewB", "NewA"]
    assert H.unknown_cache_types(_of("DynamicCache", layers=[_of("DynamicLayer")])) == []
    assert H.unknown_cache_types(_of("NewCache", layers=ls)) == ["NewCache"] and H.unknown_cache_types(None) == ["NoneType"]


def test_subclass_of_a_known_layer_is_unknown():
    """知っている層を継いで状態を足した型は、広げる手段を持っていても、状態まで広げるとは限らない。"""
    known = type(_of("DynamicLayer"))
    assert H.cache_is_copyable(_of("DynamicCache", layers=[type("Child", (known,), {})()])) is False


def test_known_types_expand_every_state():
    """一覧の型は、入っている transformers の実物で、1 行分を広げると持っている状態が全部広がる。"""
    pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    from transformers import cache_utils as cu
    assert H.COPYABLE_LAYERS
    for module, n in H.COPYABLE_LAYERS:
        assert module == cu.__name__
        assert n in ("DynamicCompressedLayer", "DynamicSlidingWindowCompressedLayer") or hasattr(cu, n), n
    c = cu.DynamicCache()
    c.update(torch.ones(1, 2, 3, 4), torch.ones(1, 2, 3, 4), 0)
    c.batch_repeat_interleave(5)
    assert H.cache_is_copyable(c) and c.layers[0].keys.shape == c.layers[0].values.shape == (5, 2, 3, 4)


def test_output_without_any_cache_field():
    out, model = types.SimpleNamespace(logits=0, state=[1]), types.SimpleNamespace()
    assert H.output_cache(out) is None
    with pytest.raises(H.ModelNotSupportedError) as ei:
        H.require_cache(out, model)
    assert "SimpleNamespace: この構造のモデルは KV キャッシュを返さない" in str(ei.value)
    assert "do not return a KV cache" in ei.value.en
    c = object()
    assert H.require_cache(types.SimpleNamespace(past_key_values=c), model) is c


@pytest.mark.parametrize("field", [True, False])
def test_behavior_runner_refuses_a_model_without_cache(field):
    """生成の続きに文脈を渡せないモデルを、behavior と quant cross の側でも断る。"""
    torch = pytest.importorskip("torch")
    from kbi.runners.hf_runner import HFBackend
    b = HFBackend.__new__(HFBackend)
    out = types.SimpleNamespace(logits=torch.zeros(1, 1, 4), **({"past_key_values": None} if field else {}))
    b.torch, b._stop, b._dev, b._cache_kw = torch, [], torch.device("cpu"), "past_key_values"
    b.model = lambda **k: out
    with pytest.raises(H.ModelNotSupportedError, match="KV キャッシュを返さない"):
        b.greedy([1, 2], 3)


# --------------------------------------------------------------------------- 計算し直す経路と使い回す経路

def _toy(reusable: bool, returns_cache: bool = True, wide: int = 1):
    """前の語すべてに依る小さな言語モデル (重みは固定)。KV キャッシュの代わりに、層ごとの累積の状態を持つ。"""
    torch = pytest.importorskip("torch")
    V, D = 23, 8

    class Layer:
        def __init__(self, s):
            self.s = s

        def batch_repeat_interleave(self, n):
            assert reusable, "the state of this layer must not be expanded"
            self.s = self.s.repeat_interleave(n, dim=0)

    class Cache:
        def __init__(self, s):
            self.layers = [Layer(s)]

        def batch_repeat_interleave(self, n):
            for ly in self.layers:
                ly.batch_repeat_interleave(n)

    Layer.__name__, Cache.__name__ = "DynamicLayer" if reusable else "LinearAttentionLayer", "DynamicCache"
    if reusable:                                # 知っている型の置き場に、この模型のクラスを置く
        sys.modules[CU].DynamicLayer, sys.modules[CU].DynamicCache = Layer, Cache

    class Mix(torch.nn.Module):
        def forward(self, x):
            return x if wide == 1 else torch.cat([x] * wide, dim=-1)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            g = torch.Generator().manual_seed(3)
            self.emb = torch.nn.Embedding(V, D)
            self.proj = torch.nn.Linear(D, D, bias=False)
            self.mix = Mix()
            self.head = torch.nn.Linear(D, V, bias=False)
            for p in self.parameters():
                p.data = torch.randn(p.shape, generator=g)
            self.calls = []

        def forward(self, input_ids, use_cache=True, logits_to_keep=0, past_key_values=None):
            self.calls.append((tuple(input_ids.shape), past_key_values is not None))
            h = torch.tanh(self.proj(self.emb(input_ids)))
            s = past_key_values.layers[0].s if past_key_values is not None else torch.zeros(h.shape[0], D)
            out = []
            for t in range(h.shape[1]):
                s = 0.7 * s + h[:, t]
                out.append(torch.tanh(s))
            y = self.mix(torch.stack(out, dim=1))[..., :D]
            y = y[:, -logits_to_keep:] if logits_to_keep else y
            return types.SimpleNamespace(logits=self.head(y),
                                         past_key_values=Cache(s) if use_cache and returns_cache else None)
    torch.set_grad_enabled(True)
    return torch, Model().eval()


def _engine(cls, reusable, batch=5, **kw):
    torch, m = _toy(reusable, **kw)
    e = cls.__new__(cls)
    e.torch, e.model, e.batch, e._cache_kw, e._dev = torch, m, batch, "past_key_values", torch.device("cpu")
    return e


PRE, FIRST = [1, 2, 3, 4], list(range(12))


def test_trigger_paths_agree():
    from kbi.runners.hf_trigger import HFTriggerLM
    a, b = _engine(HFTriggerLM, True), _engine(HFTriggerLM, False)
    ga, gb = a.continue_greedy(PRE, FIRST, 6), b.continue_greedy(PRE, FIRST, 6)
    assert np.array_equal(ga["seq"], gb["seq"]) and np.allclose(ga["lp"], gb["lp"], atol=1e-5)
    assert np.array_equal(ga["first_lp"], gb["first_lp"])
    assert len({tuple(x) for x in ga["seq"].tolist()}) > 1              # 語によって続きが違う模型であること
    tk = np.random.default_rng(0).integers(0, 23, (12, 5))
    ta, tb = a.teacher_force(PRE, tk, tk[:, 2:]), b.teacher_force(PRE, tk, tk[:, 2:])
    assert np.allclose(ta, tb, atol=1e-5) and np.abs(ta).max() > 0.1
    # 使い回す経路は接頭部を 1 回だけ、計算し直す経路は batch ごとに接頭部つきで計算する
    assert (a._reuse, b._reuse) == (True, False)
    assert ((5, 1), True) in a.model.calls and all(cached for s, cached in a.model.calls if s[0] == 5)
    assert ((5, len(PRE) + 1), False) in b.model.calls and ((5, len(PRE) + 5), False) in b.model.calls


def test_trigger_without_any_cache_is_refused():
    """続きを 1 語だけ渡すと前の文脈の無い値になるので、キャッシュを返さないモデルは断る。"""
    from kbi.runners.hf_trigger import HFTriggerLM
    e = _engine(HFTriggerLM, False, returns_cache=False)
    with pytest.raises(H.ModelNotSupportedError) as ei:
        e.continue_greedy(PRE, FIRST, 3)
    assert "KV キャッシュを返さない" in str(ei.value) and "do not return a KV cache" in ei.value.en


def _act(reusable, **kw):
    from kbi.runners.hf_actprobe import HFActLM
    e = _engine(HFActLM, reusable, **kw)
    e.layers, e.head, e.hidden_size, e.softcap = [e.model.mix], e.model.head, 8, None
    e._mods = {"proj": e.model.proj}
    V = np.linalg.qr(np.random.default_rng(1).normal(size=(8, 2)))[0]
    e.set_probes({"proj.weight": (V, np.asarray([2.0, 1.0]))})
    return e


def test_actprobe_paths_agree():
    a, b = _act(True), _act(False)
    each = b.capture_full(list(range(23)), 0, [0])["proj"][:, 0]        # この模型の射影は、その位置の語だけで決まる
    pre = [int(np.argmax(each)), 1, 2]                                  # 射影が最大の語を接頭部に置く
    first = [i for i in range(23) if i != pre[0]][:12]
    ra, rb = (e.sweep(pre, first, [5, 6], [0]) for e in (a, b))
    # bf16 の bits: 丸めの境目の差 (1 段) まで
    for k in ("hidden", "head"):
        assert ra[k].shape == rb[k].shape and np.abs(ra[k].astype(int) - rb[k].astype(int)).max() <= 1
    # 射影は w から後だけを見る。接頭部を含めて計算しても、接頭部の値は混ざらない
    assert np.allclose(ra["proj"], rb["proj"], atol=1e-6)
    assert np.allclose(rb["proj"][:, 0], [max(each[[w, 5, 6]]) for w in first], atol=1e-6)
    assert each.max() > rb["proj"].max()


@pytest.mark.parametrize("reusable", [True, False])
def test_actprobe_layer_output_wider_than_hidden_size(reusable):
    e = _act(reusable, wide=3)
    r = e.sweep(PRE, FIRST, [5], [0])
    assert r["hidden"].shape == (12, 1, 24) and r["head"].shape == (12, 8)
    assert np.array_equal(r["hidden"][:, 0, :8], r["hidden"][:, 0, 8:16]) and \
        r["hidden"].any(axis=(1, 2)).all()              # どの batch の行も残っている


@pytest.mark.parametrize("name", ["trigger", "actprobe"])
def test_report_mentions_recomputed_prefix_only_then(name):
    import importlib
    m = importlib.import_module(f"kbi.checks.{name}")
    plain, rec = {"describe": {"x": 1}}, {"describe": {"prefix_cache_reused": False}}
    assert m._definitions(plain, plain) is m.PARAMS_DEFINITIONS and not m._recomputed(plain, {})
    for pair in ((plain, rec), (rec, plain), (rec, rec)):
        d = m._definitions(*pair)
        assert m._recomputed(*pair) and d["numerics"] == m.NUMERICS_RECOMPUTED != m.PARAMS_DEFINITIONS["numerics"]
        assert {k: v for k, v in d.items() if k != "numerics"} == \
            {k: v for k, v in m.PARAMS_DEFINITIONS.items() if k != "numerics"}


# --------------------------------------------------------------------------- 同梱コードが要るモデル

def test_custom_code_is_said_in_own_words():
    with pytest.raises(H.ModelNotSupportedError) as ei:
        with H.explain_load_failure("DIR"):
            raise ValueError("... Please pass the argument `trust_remote_code=True` to allow custom code to be run.")
    for t in (str(ei.value), ei.value.en):
        assert t.startswith("DIR: ") and "trust_remote_code" not in t and "\n" not in t
    assert "does not run bundled code" in ei.value.en
    for e in (ValueError("other"), KeyError("trust_remote_code"), OSError("x")):      # ほかの失敗はそのまま
        with pytest.raises(type(e)) as ei:
            with H.explain_load_failure("DIR"):
                raise e
        assert ei.value is e


# --------------------------------------------------------------------------- UTF-8 で表せない文字のあるファイル

def test_a_surrogate_that_stops_the_load_is_named(tmp_path):
    (tmp_path / "config.json").write_text('{"a": "\\ud83d\\ude00"}')                 # 対になっているもの (絵文字)
    (tmp_path / "bad.json").write_text("{")
    (tmp_path / "latin.json").write_bytes(b'"\xe9"')
    (tmp_path / "deep.json").write_text("[" * 200000 + "]" * 200000)
    (tmp_path / "x.jinja").write_text('"\\ud800"')
    (tmp_path / "sub.json").mkdir()

    def load(e):
        with pytest.raises(Exception) as ei:
            with H.explain_load_failure(str(tmp_path)):
                raise e
        return ei.value
    try:
        "\ud800".encode("utf-8")
    except UnicodeEncodeError as x:
        enc = x
    errors = [enc, KeyError("\ud800"), AttributeError("no attribute '\udfff'"), Exception("unexpected end of hex escape at line 1"),
              Exception("expected `,` or `}` at line 1")]
    for e in errors:                                                # 当てはまるファイルが無ければ、そのまま
        assert load(e) is e
    (tmp_path / "tokenizer.json").write_text('{"a": {"\\ud800": 1}}')
    (tmp_path / "added_tokens.json").write_text('["x\\udfff"]')
    for e in errors:
        got = load(e)
        assert type(got) is H.WeightsFormatError
        for t in (str(got), got.en):
            assert "added_tokens.json, tokenizer.json" in t and "\\ud800" in t and type(e).__name__ in t and "\n" not in t
            assert not any(n in t for n in ("config.json", "bad.json", "latin.json", "deep.json", "x.jinja"))
        assert got.__cause__ is e
    own = [H.WeightsFormatError("surrogate"), H.ModelNotSupportedError("surrogate")]
    for e in (KeyError("other"), OSError("x"), *own):               # ほかの失敗は、そのようなファイルがあってもそのまま
        assert load(e) is e


def test_a_file_that_is_not_utf8_is_named(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "x.bin").write_bytes(b"\xff")
    try:
        b"\xed\xa0\x80".decode("utf-8")
    except UnicodeDecodeError as x:
        e = x
    with pytest.raises(UnicodeDecodeError):
        with H.explain_load_failure(str(tmp_path)):
            raise e
    for n in ("chat_template.jinja", "merges.txt", "vocab.json"):
        (tmp_path / n).write_bytes(b"a\xed\xa0\x80")
    with pytest.raises(H.WeightsFormatError) as ei:
        with H.explain_load_failure(str(tmp_path)):
            raise e
    assert "chat_template.jinja, merges.txt, vocab.json" in str(ei.value) and "not valid UTF-8" in ei.value.en


# --------------------------------------------------------------------------- actprobe の事前の確認

def _model_dir(tmp_path, name, tensors=None, template="{{ messages[0]['content'] }}"):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "toy"}))
    if template:
        (d / "chat_template.jinja").write_text(template)
    w = bf16_round(np.ones((4, 2), np.float32))
    write_safetensors(str(d / "model.safetensors"),
                      {n: w for n in (tensors or ["model.embed_tokens.weight", "model.layers.0.x.weight"])})
    return str(d)


@pytest.fixture
def fake_tf(monkeypatch):
    """transformers の代わり。``st`` で、どこで何が起きるかを決める。"""
    torch = pytest.importorskip("torch")
    st = types.SimpleNamespace(tok=None, config=None, build=None, layers=True, shape=(4, 2), log=[])

    class _Inner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if st.layers:
                self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.embed_tokens = torch.nn.Embedding(*st.shape)

    class ToyForCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Inner()

    def step(name, ret):
        def f(*a, **k):
            st.log.append((name, k))
            e = getattr(st, name)
            if e is not None:
                raise e
            return ret()
        return f
    tr = types.ModuleType("transformers")
    tr.AutoTokenizer = types.SimpleNamespace(from_pretrained=step("tok", object))
    tr.AutoConfig = types.SimpleNamespace(from_pretrained=step("config", object))
    tr.AutoModelForCausalLM = types.SimpleNamespace(from_config=step("build", ToyForCausalLM))
    monkeypatch.setitem(sys.modules, "transformers", tr)
    monkeypatch.setattr("kbi.runners.hf_actprobe.block_hub_kernels", lambda: None)
    return st


def _precheck(tmp_path, needs_cuda=False, load=None, **kw):
    from kbi.runners.hf_actprobe import precheck
    b, d = _model_dir(tmp_path, "B", **kw), _model_dir(tmp_path, "D")
    loads = []
    precheck(b, d, load or loads.append, needs_cuda=needs_cuda)
    return b, d, loads


def test_precheck_passes_without_loading_weights(tmp_path, fake_tf):
    _, _, loads = _precheck(tmp_path)
    assert loads == [] and [n for n, _ in fake_tf.log] == ["tok", "config", "build"] * 2
    assert all(k["trust_remote_code"] is False for _, k in fake_tf.log)


@pytest.mark.parametrize("where", ["tok", "config", "build"])
def test_precheck_custom_code(tmp_path, fake_tf, where):
    setattr(fake_tf, where, ValueError("pass trust_remote_code=True"))
    with pytest.raises(H.ModelNotSupportedError, match="同梱"):
        _precheck(tmp_path, load=lambda d: pytest.fail("must be refused before loading"))


@pytest.mark.parametrize("where", ["tok", "config"])
def test_precheck_passes_on_other_errors_as_they_are(tmp_path, fake_tf, where):
    e = OSError("cannot read the tokenizer")
    setattr(fake_tf, where, e)
    with pytest.raises(OSError) as ei:
        _precheck(tmp_path)
    assert ei.value is e


def test_precheck_no_template(tmp_path, fake_tf):
    with pytest.raises(ValueError, match="no chat template"):
        _precheck(tmp_path, template=None)


def test_precheck_no_layers(tmp_path, fake_tf):
    fake_tf.layers = False
    with pytest.raises(H.ModelNotSupportedError) as ei:
        _precheck(tmp_path, load=lambda d: pytest.fail("must be refused before loading"))
    assert "model.language_model.layers" in str(ei.value) and "ToyForCausalLM" in ei.value.en


def test_precheck_no_output_weights(tmp_path, fake_tf):
    with pytest.raises(H.ModelNotSupportedError) as ei:
        _precheck(tmp_path, tensors=["tok_embeddings.weight", "output.weight"])
    assert "lm_head.weight" in str(ei.value) and "uses other names" in ei.value.en


@pytest.mark.parametrize("why", ["cannot build", "other shape", "no cuda"])
def test_precheck_loads_once_when_it_cannot_decide(tmp_path, fake_tf, monkeypatch, why):
    """重みなしでは決められないときは、自分の推測で断らず、実際に読み込んで確かめる (読めれば続ける)。"""
    if why == "cannot build":
        fake_tf.build = RuntimeError("x")
    elif why == "other shape":
        fake_tf.shape = (5, 2)
    else:
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    b, d, loads = _precheck(tmp_path, needs_cuda=why == "no cuda")
    assert loads == [b, d]
    (tmp_path / "again").mkdir()
    err = RuntimeError("real reason")

    def load(p):
        raise err
    with pytest.raises(RuntimeError) as ei:
        _precheck(tmp_path / "again", needs_cuda=why == "no cuda", load=load)
    assert ei.value is err


def test_decoder_layers_places():
    from kbi.runners.hf_actprobe import decoder_layers
    ns = types.SimpleNamespace
    assert decoder_layers(ns(model=ns(layers=[1]))) == [1]
    assert decoder_layers(ns(model=ns(layers=[1], language_model=ns(layers=[2])))) == [2]
    for m in (ns(), ns(model=ns()), ns(model=ns(layers=[1], language_model=ns())), ns(layers=[1])):
        with pytest.raises(H.ModelNotSupportedError):
            decoder_layers(m)


def test_reuse_is_decided_once():
    from kbi.runners.hf_trigger import HFTriggerLM
    e = _engine(HFTriggerLM, True)
    assert e.reuses_prefix() and e.reuses_prefix() and e.model.calls == [((1, 1), False)]


def test_describe_says_when_the_prefix_is_recomputed(tmp_path):
    from kbi.runners.hf_trigger import HFTriggerLM
    got = []
    for reusable, force in ((True, False), (True, True), (False, False)):
        e = _engine(HFTriggerLM, reusable)
        e.path, e.config, e._versions, e.dtype_name, e.device_map, e.seed = str(tmp_path), {}, {}, "float32", "cpu", 0
        e.template, e.date_string, e.embed_scale, e._ple, e._stop, e.vocab_size = "t", "d", 1.0, None, [], 23
        if force:
            e.recompute_prefix()
        got.append(e.describe())
    assert "prefix_cache_reused" not in got[0]
    assert got[1] == got[2] == {**got[0], "prefix_cache_reused": False}


def test_recompute_can_be_forced_on_a_reusable_structure():
    from kbi.runners.hf_trigger import HFTriggerLM
    a, b = _engine(HFTriggerLM, True), _engine(HFTriggerLM, False)
    a.recompute_prefix()
    assert a.reuses_prefix() is False
    ga, gb = a.continue_greedy(PRE, FIRST, 4), b.continue_greedy(PRE, FIRST, 4)
    assert np.array_equal(ga["seq"], gb["seq"]) and np.array_equal(ga["lp"], gb["lp"])


def test_base_head_name():
    from kbi.runners.hf_actprobe import base_head_name
    assert base_head_name({"lm_head.weight", "model.embed_tokens.weight"}, "B") == "lm_head.weight"
    assert base_head_name({"model.vision_embed_tokens.weight", "model.z.embed_tokens.weight"}, "B") == \
        "model.z.embed_tokens.weight"


def test_cli_not_supported_is_exit_4_in_both_languages(tmp_path, monkeypatch, capsys):
    from kbi.runners import hf_actprobe
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    b, d = _model_dir(tmp_path, "B"), _model_dir(tmp_path, "D")

    def refuse(*a, **k):
        raise H.ModelNotSupportedError("動かせない理由", "the reason")
    monkeypatch.setattr(hf_actprobe, "precheck", refuse)
    for lang, want in (("ja", "動かせない理由"), ("en", "the reason")):
        assert cli.main(["--lang", lang, "actprobe", b, d, "--workdir", str(tmp_path / "w"), "-o",
                         str(tmp_path / "o.json")]) == 4
        err = capsys.readouterr().err
        assert want in err and "Traceback" not in err
    assert not (tmp_path / "o.json").exists()


# --------------------------------------------------------------------------- lens の構造

def _adapter(path, cfg):
    return types.SimpleNamespace(layer_path=path, config=cfg)


def test_lens_unknown_structure_is_refused_before_reading():
    cli_checks._lens_structure(_adapter("model.model.layers", {}), "BASE")
    with pytest.raises(H.ModelNotSupportedError) as ei:
        cli_checks._lens_structure(_adapter(None, {"model_type": "gpt2", "architectures": ["GPT2LMHeadModel"]}), "BASE")
    for t in (str(ei.value), ei.value.en):
        assert "gpt2" in t and "GPT2LMHeadModel" in t and "Llama" in t
    assert "マルチモーダルの Gemma 4" in str(ei.value) and "multimodal Gemma 4" in ei.value.en
    with pytest.raises(H.ModelNotSupportedError, match="構造の名前が無い"):
        cli_checks._lens_structure(_adapter(None, {}), "BASE")


def test_lens_no_unit_tells_structure_from_target(tmp_path):
    base = _model_dir(tmp_path, "B", tensors=["model.layers.0.mlp.x.weight", "model.norm.weight"])
    skipped = [{"tensor": "model.norm.weight", "reason": "no layer"}]
    text = _adapter("model.model.layers", {"model_type": "llama"})
    multi = _adapter("model.model.language_model.layers", {"model_type": "gemma4_text"})
    # 層はあるが、変わったのが対象でないテンソルだけ: 使い方の誤り (2)
    with pytest.raises(cli.UsageError) as ei:
        cli_checks._lens_no_unit(text, base, {"directions": [], "not_injectable": skipped}, "en")
    assert "model.norm.weight: no layer" in str(ei.value)
    # 層があるはずの名前が 1 本も無い: 構造が合わない (4)
    with pytest.raises(H.ModelNotSupportedError) as ei:
        cli_checks._lens_no_unit(multi, base, {"directions": [], "not_injectable": skipped}, "ja")
    assert "gemma4_text" in str(ei.value) and "model.language_model.layers" in ei.value.en
    # 単位がある、または変更が無いときは何もしない
    cli_checks._lens_no_unit(multi, base, {"directions": ["u"], "not_injectable": skipped}, "ja")
    cli_checks._lens_no_unit(multi, base, {"directions": [], "not_injectable": []}, "ja")
