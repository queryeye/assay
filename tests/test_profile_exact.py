"""配布物の素性の中身の単体テスト: いろいろな形式の混ざった 1 つの例で、レポートの欄と、日本語・英語の行を丸ごと比べる。"""
import json

import pytest

from kbi.core import applicability as A
from kbi.core import profile as P

MB = 1 << 20
GGUF = [{'architecture': 'llama',
  'file_type': 15,
  'general_type': 'model',
  'n_tensors': 5,
  'path': 'q/a.gguf',
  'role': 'model',
  'split': {'count': 2, 'no': 0},
  'types': {'F32': [2, 8], 'Q4_K': [3, 300]}},
 {'architecture': 'clip',
  'file_type': 1,
  'general_type': 'mmproj',
  'n_tensors': 2,
  'path': 'b.gguf',
  'role': 'mmproj',
  'split': None,
  'types': {'F16': [1, 2], 'type_99': [1, None]}},
 {'architecture': None,
  'file_type': 0,
  'general_type': None,
  'n_tensors': 0,
  'path': 'c.gguf',
  'role': 'model',
  'split': None,
  'types': {}},
 {'architecture': 'llama',
  'file_type': 99,
  'general_type': None,
  'n_tensors': 0,
  'path': 'd.gguf',
  'role': 'model',
  'split': None,
  'types': {}},
 {'architecture': None,
  'file_type': None,
  'general_type': None,
  'n_tensors': 0,
  'path': 'e.gguf',
  'role': 'model',
  'split': None,
  'types': {}}]
SIZES = {'a/b/config.json': 2,
 'b.gguf': 20,
 'b/adapter_config.json': 6,
 'big.json': 9 * MB,
 'big.jsonl': 9 * MB,
 'big.model': 9 * MB,
 'c.gguf': 5,
 'config.json': 1,
 'd.gguf': 5,
 'e.gguf': 5,
 'f.gguf': 5,
 'hf_quant_config.json': 5,
 'model.safetensors': 1000,
 'model_index.json': 3,
 'noext': 3 * MB,
 'p/w.bin': 70,
 'q/a.gguf': 10,
 'quant_config.json': 4,
 'quantization_config.json': 5,
 'small.odd': MB - 1,
 'sub/x.safetensors': 500,
 'vae/config.json': 2,
 'x.weird': MB,
 'y/y.WEIRD': 2 * MB,
 'z/adapter_config.json': 6}
KINDS = {"safetensors": "weights", "bin": "pickle", "gguf": "gguf", "json": "config"}
FILES = {k: {"size": n, "category": "other" if k == "big.json" else KINDS.get(k.rsplit(".", 1)[-1], "other")} for k, n in SIZES.items()}
CONFIGS = {'a/b/config.json': {'other': 1},
 'b/adapter_config.json': {'base_model_name_or_path': 'org/base',
                           'lora_alpha': 16.5,
                           'peft_type': 'LORA',
                           'r': 8,
                           'target_modules': ['v', 'q']},
 'config.json': {'architectures': ['LlamaForCausalLM', 'X'],
                 'auto_map': {'a': 'b'},
                 'model_type': 'llama',
                 'quantization': {'bits': 2.5},
                 'quantization_config': {'bits': 4,
                                         'config_groups': {'g0': {'format': 'pack-b'},
                                                           'g1': {'format': 'pack-a'},
                                                           'g2': {'format': 'mixed'},
                                                           'g3': {}},
                                         'format': 'mixed',
                                         'quant_method': 'compressed-tensors'},
                 'text_config': {'quantization_config': {'quant_algo': 'X4'}}},
 'hf_quant_config.json': {'quant_method': 'mxfp4'},
 'model_index.json': {'_class_name': 'Pipe'},
 'quant_config.json': {'quantization': {'quant_algo': 'NVFP4'}},
 'quantization_config.json': {'quant_method': 'q', 'quantization': 'no'},
 'vae/config.json': {'_class_name': 'AutoencoderKL'},
 'z/adapter_config.json': {'r': 1}}
TALLY = {"names": {"m.lora_A.weight", "m.lora_B.weight", "k.trellis"}, "dtypes": {"BF16": [2, 900], "U8": [3, 600]}}
SIDE = {'adapter': {'base_model': 'org/base',
             'lora_alpha': 16.5,
             'n_configs': 2,
             'n_target_modules': 2,
             'path': 'b/adapter_config.json',
             'peft_type': 'LORA',
             'plain_lora': True,
             'r': 8,
             'target_modules': ['q', 'v']},
 'card': {'library_name': 'lib', 'pipeline_tag': 'text-generation'},
 'categories': {'config': 9, 'gguf': 6, 'other': 7, 'pickle': 1, 'weights': 2},
 'formats': {'gguf': {'bytes': 50, 'n_files': 6},
             'other': {'bytes': 6291456,
                       'extensions': {'(none)': {'bytes': 3145728, 'n': 1}, '.weird': {'bytes': 3145728, 'n': 2}},
                       'n_extensions': 2,
                       'n_files': 3},
             'pickle': {'bytes': 70, 'n_files': 1},
             'safetensors': {'bytes': 1500, 'n_files': 2}},
 'gguf': {'files': [{'architecture': 'llama',
                     'file_type': 15,
                     'file_type_name': 'MOSTLY_Q4_K_M',
                     'general_type': 'model',
                     'n_tensors': 5,
                     'path': 'q/a.gguf',
                     'role': 'model',
                     'split_count': 2},
                    {'architecture': 'clip',
                     'file_type': 1,
                     'file_type_name': 'MOSTLY_F16',
                     'general_type': 'mmproj',
                     'n_tensors': 2,
                     'path': 'b.gguf',
                     'role': 'mmproj'},
                    {'file_type': 0, 'file_type_name': 'ALL_F32', 'n_tensors': 0, 'path': 'c.gguf', 'role': 'model'},
                    {'architecture': 'llama', 'file_type': 99, 'n_tensors': 0, 'path': 'd.gguf', 'role': 'model'},
                    {'n_tensors': 0, 'path': 'e.gguf', 'role': 'model'}],
          'n_files_omitted': 0,
          'n_model_full_precision': 1,
          'n_model_quantized': 2,
          'n_not_read': 1,
          'n_read': 5,
          'n_tensors': 7,
          'types': {'F16': {'bytes': 2, 'n': 1},
                    'F32': {'bytes': 8, 'n': 2},
                    'Q4_K': {'bytes': 300, 'n': 3},
                    'type_99': {'bytes': None, 'n': 1}}},
 'loadable': {'adapter_config': False,
              'auto_map': True,
              'chat_template': True,
              'config': True,
              'safetensors_at_top': True,
              'safetensors_entry': True},
 'model': [{'architectures': ['LlamaForCausalLM', 'X'], 'model_type': 'llama', 'path': 'config.json'},
           {'class_name': 'Pipe', 'path': 'model_index.json'}, {'class_name': 'AutoencoderKL', 'path': 'vae/config.json'}],
 'quantization': {'by': ['config', 'tensor_types'],
                  'declared': [{'bits': 4,
                                'format': 'mixed',
                                'group_formats': ['pack-a', 'pack-b'],
                                'method': 'compressed-tensors',
                                'source': 'config.json:quantization_config'},
                               {'algorithm': 'X4', 'source': 'config.json:text_config.quantization_config'},
                               {'bits': 2.5, 'source': 'config.json:quantization'},
                               {'method': 'q', 'source': 'quantization_config.json'},
                               {'algorithm': 'NVFP4', 'source': 'quant_config.json'},
                               {'method': 'mxfp4', 'source': 'hf_quant_config.json'}],
                  'families': ['exl3', 'gguf', 'mxfp4'],
                  'has_full_precision': True,
                  'safetensors_quantized': True,
                  'stored_quantized': True},
 'safetensors': {'dtypes': {'BF16': {'bytes': 900, 'n': 2}, 'U8': {'bytes': 600, 'n': 3}}, 'n_tensors': 5},
 'weight_bytes': 6293076}
LINES = {'en': ['Derivative: safetensors 2 files (1.5 kB): 5 tensors, BF16 (2, 900 B), U8 (3, 600 B); GGUF 6 files (50 B), split '
        '(headers read: 5 of 6): 7 tensors, Q4_K (3, 300 B), F32 (2, 8 B), F16 (1, 2 B), type_99 (1); pickle 1 file (70 B); '
        'other formats 3 files (6.3 MB): .weird (2, 3.1 MB), (none) (1, 3.1 MB)',
        'Derivative type: config.json: llama, LlamaForCausalLM, X; model_index.json: Pipe; vae/config.json: AutoencoderKL; model '
        'card: pipeline_tag text-generation, library_name lib; GGUF: architecture clip / llama, general.type mmproj / model, '
        'general.file_type 99 / ALL_F32 / MOSTLY_F16 / MOSTLY_Q4_K_M; adapter (LORA): r 8, alpha 16.5, target layers q / v, made '
        'for org/base; stored quantized (exl3 / gguf / mxfp4): method compressed-tensors, format mixed, pack-a, pack-b, bits 4 / '
        'algorithm X4 / bits 2.5 and 3 more',
        'Base: safetensors 1 file (1.0 GB): 1 tensor, F32 (1, 1.0 GB)',
        "Observations (not a judgement): the derivative's weight files are only 0.63% of the size of the base's: it may be a "
        'companion part (a draft model, a projector, ...) or a different model; the base and the derivative have no weight name '
        'in common: it may be a different kind of model, a companion part, or a conversion that renames the tensors'],
 'ja': ['派生: safetensors 2 ファイル (1.5 kB): テンソル 5 本、BF16 (2 本、900 B)、U8 (3 本、600 B)。GGUF 6 ファイル (50 B)、分割 (ヘッダを読んだのは 6 ファイルのうち '
        '5): テンソル 7 本、Q4_K (3 本、300 B)、F32 (2 本、8 B)、F16 (1 本、2 B)、type_99 (1 本)。pickle 1 ファイル (70 B)。ほかの形式 3 ファイル (6.3 MB): '
        '.weird (2 個、3.1 MB)、(none) (1 個、3.1 MB)',
        '派生の種類: config.json: llama、LlamaForCausalLM、X。model_index.json: Pipe。vae/config.json: AutoencoderKL。モデルカード: pipeline_tag '
        'text-generation、library_name lib。GGUF: 構造名 clip / llama、general.type mmproj / model、general.file_type 99 / ALL_F32 / '
        'MOSTLY_F16 / MOSTLY_Q4_K_M。アダプタ (LORA): r 8、alpha 16.5、対象の層 q / v、元のモデル org/base。量子化の格納 (exl3 / gguf / mxfp4): method '
        'compressed-tensors、format mixed, pack-a, pack-b、bits 4 / algorithm X4 / bits 2.5 ほか 3',
        '原盤: safetensors 1 ファイル (1.0 GB): テンソル 1 本、F32 (1 本、1.0 GB)',
        '観察 (判定ではない): 派生の重みの大きさは原盤の 0.63% しかない。付属の部品 (下書き用のモデル、投影器など) '
        'か、別のモデルかもしれない。原盤と派生に共通の名前の重みが無い。別の種類のモデル、付属の部品、名前を付け替える変換かもしれない']}


def _side(files=None, tally=None, gguf=(), configs=None, template=False, card=None):
    files = {k: v if isinstance(v, dict) else {"size": 1, "category": v} for k, v in (files or {}).items()}
    return P.side(files, tally or {}, list(gguf), (configs or {}).get, template, card)


def test_every_field_and_line():
    s = P.side(FILES, TALLY, GGUF, CONFIGS.get, True, {"pipeline_tag": "text-generation", "library_name": "lib"})
    assert s == SIDE
    base = P.side({"model.safetensors": {"size": 10 ** 9, "category": "weights"}}, {"names": {"z"}, "dtypes": {"F32": [1, 10 ** 9]}},
                  [], {}.get, False)
    p = P.build(s, base, TALLY["names"], {"z"})
    assert p["comparison"] == {"weight_bytes_ratio": SIDE["weight_bytes"] / 10 ** 9, "n_common_weight_names": 0}
    assert p["observations"] == ["deriv_much_smaller", "no_common_weight_names"]
    got = P.summarize(json.loads(json.dumps(p)))
    for lang in ("ja", "en"):
        assert P.lines(got, lang) == LINES[lang]
        assert P.screen_lines(got, lang) == [LINES[lang][i] for i in (0, 1, 3)]


def test_limits():
    assert (P.MAX_ITEMS, P.MAX_GGUF_FILES, P.MAX_TYPES, P._STR_MAX, P.SMALL_RATIO) == (20, 50, 50, 200, 0.05)


def test_card(tmp_path):
    def card(text):
        (tmp_path / "README.md").write_bytes(text if isinstance(text, bytes) else text.encode())
        return P.card(str(tmp_path / "README.md"))
    head = "---\npipeline_tag: 'text-generation' # x\nlibrary_name : \"lib\"\nother: 1\n"
    assert card(head + "---\nlibrary_name: later\n") == {"pipeline_tag": "text-generation", "library_name": "lib"}
    assert card("---\nlibrary_name:  \n---\n") == {} == card("title\nlibrary_name: x\n---\n") == P.card(str(tmp_path / "gone"))
    assert card("----\nlibrary_name: x\n---\n") == {"library_name": "x"}
    assert card(b"---\nlibrary_name: \xff\n---\n") == {"library_name": "\ufffd"}
    pad = "---\n#" + "x" * 60000 + "\n"
    assert card(pad + "library_name: x\n") == {"library_name": "x"} and card(pad + "#" * 6000 + "\nlibrary_name: x\n") == {}


def test_order_of_files_and_extensions(monkeypatch):
    c = {"b/config.json": {"model_type": "b"}, "a/x/config.json": {"model_type": "ax"}, "a/config.json": {"model_type": "a"}}
    assert [m["path"] for m in _side(dict.fromkeys(c, "config"), configs=c)["model"]] == ["a/config.json", "b/config.json", "a/x/config.json"]
    c = dict.fromkeys(("b/adapter_config.json", "a/x/adapter_config.json", "a/adapter_config.json"), {"peft_type": "LOHA"})
    ad = _side(dict.fromkeys(c, "config"), configs=c)["adapter"]
    assert ad == {"path": "a/adapter_config.json", "n_configs": 3, "plain_lora": False, "peft_type": "LOHA"}
    c = dict.fromkeys(("a/x/adapter_config.json", "b/adapter_config.json"), {"peft_type": "LOHA"})
    assert _side(dict.fromkeys(c, "config"), configs=c)["adapter"]["path"] == "b/adapter_config.json"
    n = P.MAX_ITEMS + 2
    files = {f"f.e{i:02}": {"size": MB + (i if i < 5 else 0), "category": "other"} for i in reversed(range(n))}
    o = _side({**files, "g.e21": {"size": MB, "category": "other"}})["formats"]["other"]
    # 大きい順 (同じ大きさは名前の順)。落ちるのは最後の 2 つ
    assert o["n_extensions"] == n and set(o["extensions"]) == {f".e{i:02}" for i in (0, 1, 2, 3, 4, 21, *range(5, 19))}
    ext = P.summarize(P.build(_side({**files, "g.e21": {"size": MB, "category": "other"}}), None, set(), set()))["deriv"]["extensions"]
    assert [r[0] for r in ext["rows"]] == [".e21", ".e04", ".e03"] and ext["n_more"] == n - 3
    from kbi.checks import shape_adapter

    def boom(*a):
        raise ValueError
    monkeypatch.setattr(shape_adapter, "config_problem", boom)
    assert P._plain_lora({}, ()) is False


def test_types_are_cut_in_a_fixed_order():
    n = P.MAX_TYPES
    d = {f"T{i:02}": [1, 1] for i in reversed(range(n))}
    assert set(P._types(d, "x")) == {"x"} and len(P._types(d, "x")["x"]) == n
    got = P._types({**d, "T99": [1, 1], "T98": [2, None]}, "x")
    assert got["n_x_omitted"] == 2 and set(got["x"]) == {"T98", *(f"T{i:02}" for i in range(n - 1))}
    assert got["x"]["T98"] == {"n": 2, "bytes": None}


def test_gguf_entry():
    lay = {"tensors": [("a", "F16", 0, 2), ("b", "F16", 2, 3), ("c", "x", 0, None), ("d", "x", 0, 1), ("e", "y", 0, 1), ("f", "y", 0, None)],
           "n_tensors": 6, "architecture": "llama", "file_type": 1, "role_kv": {"general.type": "model"}, "split": {"count": 2}}
    assert P.gguf_entry("p", lay, "model") == {
        "path": "p", "architecture": "llama", "file_type": 1, "general_type": "model", "n_tensors": 6, "split": {"count": 2},
        "types": {"F16": [2, 5], "x": [2, None], "y": [2, None]}, "role": "model"}
    g = P._gguf([P.gguf_entry("p", lay, "model"), P.gguf_entry("q", lay, "mtp")], 1)
    assert g["types"]["F16"] == {"n": 4, "bytes": 10} and g["types"]["x"] == {"n": 4, "bytes": None} and g["n_not_read"] == 0


def test_fields_that_do_not_apply_are_absent():
    s = _side({"m.gguf": "gguf"})
    assert set(s) == {"formats", "weight_bytes", "categories", "quantization", "loadable"}
    p = P.build(s, None, set(), set())
    assert p == {"note": P.NOTE, "deriv": s, "base": None, "observations": []} and "gguf" not in P.summarize(p)["deriv"]


def test_values_read_back_from_a_report():
    big = 1 << 63
    assert [P._n(v) for v in (0, 1, big - 1, big, -1, True, 1.0, "1")] == [0, 1, big - 1, 0, 0, 0, 0, 0]
    assert P._s("x" * 80) == "x" * 80 and P._s("x" * 81) == "x" * 77 + "..." and P._s(True) is P._s("") is P._s([1]) is None
    rows = P._count_rows({"b": {"n": 1, "bytes": 5}, "a": {"n": 1, "bytes": 5}, "c": {"n": 2, "bytes": 5}, "d": {"n": 9, "bytes": None},
                          "e": {"n": 1, "bytes": 0}, "f": {"n": 1, "bytes": 1}}, 2)
    assert rows == {"rows": [["c", 2, 5], ["a", 1, 5], ["b", 1, 5], ["f", 1, 1], ["d", 9, None]], "n_more": 3}


def _lines(d, b=None, lang="en"):
    return P.lines(P.summarize(P.build(d, b, set(), set())), lang)


def _gent(**kw):
    return {"path": "m.gguf", "types": {}, "file_type": None, "n_tensors": 0, "architecture": None, "general_type": None, "split": None,
            "role": "model", **kw}


@pytest.mark.parametrize("d,en,ja", [
    (_side({"a.txt": "info"}), ["Derivative: no weight files"], ["派生: 重みのファイルなし"]),
    (_side({"m.gguf": "gguf"}), ["Derivative: GGUF 1 file (1 B)"], ["派生: GGUF 1 ファイル (1 B)"]),
    (_side({"m.gguf": "gguf"}, gguf=[_gent()]), ["Derivative: GGUF 1 file (1 B)"], ["派生: GGUF 1 ファイル (1 B)"]),
    (_side({"m.gguf": "gguf"}, gguf=[_gent(architecture="x")]), ["Derivative: GGUF 1 file (1 B)", "Derivative type: GGUF: architecture x"],
     ["派生: GGUF 1 ファイル (1 B)", "派生の種類: GGUF: 構造名 x"]),
    (_side({"m.gguf": "gguf"}, gguf=[_gent(file_type=1, general_type="model")]),
     ["Derivative: GGUF 1 file (1 B)", "Derivative type: GGUF: general.type model, general.file_type MOSTLY_F16"],
     ["派生: GGUF 1 ファイル (1 B)", "派生の種類: GGUF: general.type model、general.file_type MOSTLY_F16"]),
    (_side({"w.safetensors": "weights"}, {"dtypes": {"F4": [1, 1]}}),
     ["Derivative: safetensors 1 file (1 B): 1 tensor, F4 (1, 1 B)", "Derivative type: stored quantized"],
     ["派生: safetensors 1 ファイル (1 B): テンソル 1 本、F4 (1 本、1 B)", "派生の種類: 量子化の格納"]),
    (_side({"w.bin": "pickle", "config.json": "config"}, configs={"config.json": {"quantization_config": {"x": 1}}}),
     ["Derivative: pickle 1 file (1 B)", "Derivative type: stored quantized"], ["派生: pickle 1 ファイル (1 B)", "派生の種類: 量子化の格納"]),
    (_side({"w.bin": "pickle", "adapter_config.json": "config"}, configs={"adapter_config.json": {"peft_type": "IA3"}}),
     ["Derivative: pickle 1 file (1 B)", "Derivative type: adapter (IA3)",
      "Observations (not a judgement): the derivative is an adapter (adapter_config.json), not a whole model"],
     ["派生: pickle 1 ファイル (1 B)", "派生の種類: アダプタ (IA3)",
      "観察 (判定ではない): 派生はアダプタ (adapter_config.json がある) で、モデル全体ではない"])])
def test_lines_without_optional_parts(d, en, ja):
    got = _lines(d), _lines(d, lang="ja")
    if not d["weight_bytes"]:
        assert "no weight files that Assay" in got[0].pop() and "重みと分かるファイルが無い" in got[1].pop()
    assert got == (en, ja)


def test_the_base_line():
    d = _side({"w.bin": "pickle"})
    b = _side({"w.bin": "pickle", "config.json": "config"}, configs={"config.json": {"model_type": "t"}}, card={"library_name": "x"})
    assert _lines(d, b)[1] == "Base: pickle 1 file (1 B); config.json: t"            # モデルカードは派生だけ
    assert _lines(d, b, "ja")[1] == "原盤: pickle 1 ファイル (1 B)。config.json: t" and _lines(d, d)[1] == "Base: pickle 1 file (1 B)"


def test_summary_of_the_settings():
    c = {"adapter_config.json": {"peft_type": "LORA", "r": 2}, "config.json": {"quantization_config": {"bits": 4, "config_groups": {
        str(i): {"format": f"g{i}"} for i in range(5)}}}}
    p = P.build(_side(dict.fromkeys(c, "config"), configs=c), None, set(), set())
    s = P.summarize(p)["deriv"]
    assert s["declared"] == [{"source": "config.json:quantization_config", "bits": "4", "format": "g0, g1, g2, g3, g4"}]
    assert s["adapter"] == {"peft_type": "LORA", "r": "2", "lora_alpha": None, "target_modules": [], "n_target_modules": 0,
                            "base_model": None, "path": "adapter_config.json", "plain_lora": False}
    assert (s["n_declared_more"], s["n_model_more"]) == (0, 0)

    def cmp_(**kw):
        x = P.summarize({**p, "comparison": kw})
        return x["n_common_weight_names"], x["weight_bytes_ratio"]
    assert cmp_() == cmp_(n_common_weight_names="1", weight_bytes_ratio="1") == cmp_(
        n_common_weight_names=True, weight_bytes_ratio=True) == cmp_(weight_bytes_ratio=-1) == cmp_(weight_bytes_ratio=1e18) == (None, None)
    assert cmp_(n_common_weight_names=0, weight_bytes_ratio=0) == (0, 0.0) and cmp_(n_common_weight_names=3, weight_bytes_ratio=2) == (3, 2.0)
    g = _side({"m.gguf": "gguf"}, gguf=[_gent(types={f"T{i:02}": [1, 1] for i in range(P.MAX_TYPES + 4)})])
    assert P.summarize(P.build(g, None, set(), set()))["deriv"]["gguf"]["types"]["n_more"] == P.MAX_TYPES + 4 - 5


def test_values():
    assert [P._val(v) for v in (True, 3, 1.5, "a", None, [1], float("inf"))] == [True, 3, 1.5, "a", None, None, None]
    n = P._STR_MAX
    assert P._val("x" * n) == "x" * n and P._val("x" * (n + 1)) == "x" * n + "..." and P._val("\ud800") == "\\ud800"
    big = 1 << 63
    assert P._val(big - 1) == big - 1 and P._val(1 - big) == 1 - big and P._val(big) is P._val(-big) is None
    assert [P._file_type(v) for v in (1, True, 1.0, "1", None)] == [1, None, None, None, None]
    assert P._strs("a") == ["a"] and P._strs(["a", 1, "b"]) == ["a", "b"] and P._strs({"a": 1}) == []
    assert P.size_text(999) == "999 B" and P.size_text(1000) == "1.0 kB" and P.size_text(10 ** 15) == "1000.0 TB"


@pytest.mark.parametrize("types,ft,want", [
    ({"F16": [1, 1]}, 15, False), ({"F64": [1, 1], "I32": [1, 1]}, 2, False), ({"F16": [1, 1], "Q8_0": [1, 1]}, 1, True),
    ({}, 0, False), ({}, 1, False), ({}, 32, False), ({}, 2, True), ({}, 33, True), ({}, True, None), ({}, None, None)])
def test_gguf_quantized(types, ft, want):
    assert P._gguf_quantized({"types": types, "file_type": ft}) is want


@pytest.mark.parametrize("dtypes,names,config,fam,by", [
    *(({d: [1, 1]}, (), {}, [], []) for d in (
        "F64", "F32", "F16", "BF16", "I64", "I32", "I16", "I8", "U64", "U32", "U16", "U8", "BOOL", "C64")),
    ({"F8_E4M3": [1, 1]}, (), {}, ["fp8"], ["tensor_types"]), ({"F8_E5M2": [1, 1]}, (), {}, ["fp8"], ["tensor_types"]),
    ({"F4": [1, 1]}, (), {}, [], ["tensor_types"]), ({"F16": [1, 1]}, ("a.trellis",), {}, ["exl3"], ["tensor_types"]),
    ({"U8": [1, 1]}, ("a.weight_scale_2",), {}, ["nvfp4"], ["tensor_types"]),
    ({"U8": [1, 1]}, ("a.weight_packed", "a.weight_global_scale"), {}, ["nvfp4"], ["tensor_types"]),
    ({"U8": [1, 1]}, ("a.weight_packed",), {}, [], []), ({"U8": [1, 1]}, ("a.weight_global_scale",), {}, [], []),
    ({"U8": [1, 1]}, (), {"quantization_config": {"quant_method": "fp8"}}, ["fp8"], ["config", "tensor_types"]),
    ({"I8": [1, 1]}, (), {"quantization_config": {"quant_method": "fp8"}}, ["fp8"], ["config", "tensor_types"]),
    ({"F16": [1, 1]}, (), {"quantization_config": {"quant_method": "fp8"}}, [], ["config"]),
    ({"F16": [1, 1]}, (), {"quantization_config": {"quant_algo": "MXFP4"}}, ["mxfp4"], ["config", "tensor_types"]),
    ({"F16": [1, 1]}, (), {"quantization_config": {"format": "mxfp4-x"}}, ["mxfp4"], ["config", "tensor_types"]),
    ({"U32": [1, 1]}, (), {"quantization": {"bits": 4}}, ["mlx"], ["config", "tensor_types"]),
    ({"U32": [1, 1]}, (), {"quantization": {}, "quantization_config": []}, [], [])])
def test_families(dtypes, names, config, fam, by):
    q = _side({"model.safetensors": "weights", "config.json": "config"}, {"dtypes": dtypes, "names": set(names)},
              configs={"config.json": config})["quantization"]
    assert (q["families"], q["by"]) == (fam, by)
    assert q["stored_quantized"] is q["safetensors_quantized"] is bool(by) is not q["has_full_precision"]


def test_loadable():
    def ld(*files, **kw):
        return {k for k, v in _side({f: "weights" if f.endswith(".safetensors") else "config" for f in files}, **kw)["loadable"].items() if v}
    assert ld("a/model.safetensors", "a/config.json", "a/adapter_config.json") == set()
    assert ld("model.safetensors") == {"safetensors_entry", "safetensors_at_top"} and ld("x.safetensors") == {"safetensors_at_top"}
    assert ld("model.safetensors.index.json", template=True) == {"safetensors_entry", "chat_template"}
    assert ld("config.json", "adapter_config.json") == {"config", "adapter_config"}
    assert ld("config.json", configs={"config.json": {"auto_map": {"a": 1}}}) == {"config", "auto_map"}


def test_observations():
    def side(n, kind="weights", names=("a",), dtype="F32", **files):
        return _side({"m": {"size": n, "category": kind}, **files}, {"dtypes": {dtype: [1, n]}, "names": set(names)})

    def obs(d, b, dn=("a",), bn=("a",)):
        return P.build(d, b, set(dn), set(bn))["observations"]
    full = side(1000)
    assert obs(side(50), full) == [] and obs(side(49), full) == ["deriv_much_smaller"] and obs(full, side(0)) == []
    assert obs(side(0, "info"), full) == ["deriv_has_no_weights"] and obs(full, None) == []
    assert obs(full, full, ("b",)) == ["no_common_weight_names"] and obs(full, full, ()) == obs(full, full, (), ()) == []
    ad = side(1, **{"adapter_config.json": {"size": 1, "category": "config"}})
    assert obs(ad, full, ("b",)) == ["adapter"] and obs(full, side(1000, dtype="F4")) == ["base_stored_quantized"]
    assert set(P.OBSERVATIONS) == {"adapter", "deriv_has_no_weights", "deriv_much_smaller", "no_common_weight_names", "base_stored_quantized"}


def test_cut_lists_say_how_many_are_left_out():
    c = {f"{i}/config.json": {"model_type": f"t{i}"} for i in range(1, 5)}
    c["config.json"] = {"architectures": list("abcde"), "quantization_config": {"format": "f", "config_groups": {
        str(i): {"format": f"g{i}"} for i in range(6)}}}
    s = P.summarize(P.build(_side(dict.fromkeys(c, "config"), configs=c), None, set(), set()))
    en, ja = (P.lines(s, lang)[1] for lang in ("en", "ja"))
    assert "config.json: a, b, c and 2 more; 1/config.json: t1; 2/config.json: t2; 2 more config files; " in en
    assert "config.json: a、b、c ほか 2。1/config.json: t1。2/config.json: t2。ほか設定ファイル 2 個。" in ja
    assert "format f, g0, g1, g2, g3, g4, ..." in en and "..." in ja
    del c["4/config.json"]
    s = P.summarize(P.build(_side(dict.fromkeys(c, "config"), configs=c), None, set(), set()))
    assert "; 1 more config file; " in P.lines(s, "en")[1]
    many = {f"{i:02}/config.json": {"model_type": "t"} for i in range(P.MAX_ITEMS + 1)}
    assert len(_side(dict.fromkeys(many, "config"), configs=many)["model"]) == P.MAX_ITEMS
    tm = {"adapter_config.json": {"target_modules": [f"m{i:02}" for i in range(10)]}}
    s = P.summarize(P.build(_side(dict.fromkeys(tm, "config"), configs=tm), None, set(), set()))
    assert P.lines(s, "en")[1] == "Derivative type: adapter (type not stated): target layers " + " / ".join(
        f"m{i:02}" for i in range(8)) + " and 2 more"
    tm["adapter_config.json"]["target_modules"] = "all-linear"
    assert "n_target_modules" not in _side(dict.fromkeys(tm, "config"), configs=tm)["adapter"]


# --------------------------------------------------------------------------- 検査ごとの条件

def _pair(**change):
    """どの検査も掛けられる組 (派生は量子化版ではない)。change: (側, 欄) か組全体の欄 → 値。"""
    side = P._side(_side({"config.json": "config", "model.safetensors": "weights"}, {"dtypes": {"BF16": [2, 8]}, "names": {"a"}},
                         configs={"config.json": {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}}, template=True))
    s = {"base": json.loads(json.dumps(side)), "deriv": side, "n_common_weight_names": 1, "observations": [], "weight_bytes_ratio": 1.0}
    for k, v in change.items():
        where, _, key = k.partition("_")
        if where not in ("base", "deriv"):
            s[k] = v
        elif key in s[where]["loadable"]:
            s[where]["loadable"][key] = v
        else:
            s[where][key] = v
    return s


def _can(s):
    return {k for k, v in A.evaluate(s, "en").items() if v["applicable"]}


ALL = {"shape", "behavior", "lens", "trigger", "merge"}
QUANT = {"deriv_quantized": True, "deriv_safetensors_quantized": True, "deriv_families": ["nvfp4"], "deriv_full_precision": False}
ADAPTER = {"deriv_adapter_config": True, "deriv_adapter": {"plain_lora": True}, "deriv_safetensors_entry": False,
           "deriv_config": False, "n_common_weight_names": 0}
ONLY_GGUF = {"formats": {"gguf": [1, 1]}, "quantized": True, "safetensors_quantized": False, "families": ["gguf"], "full_precision": False,
             "gguf": {"general_types": {"values": ["model"], "n_more": 0}, "n_model_quantized": 1}}


def _gg(side, **kw):
    return {f"{side}_{k}": v for k, v in {**ONLY_GGUF, **kw}.items()}


@pytest.mark.parametrize("change,want", [
    ({}, ALL),
    ({"n_common_weight_names": 0}, {"behavior", "trigger"}), ({"n_common_weight_names": None}, ALL),
    ({"deriv_config": False}, {"shape", "lens", "merge"}), ({"base_config": False}, {"shape", "merge"}),
    ({"deriv_safetensors_entry": False}, {"shape", "lens", "merge"}), ({"deriv_safetensors_at_top": False}, ALL - {"merge"}),
    ({"base_chat_template": False}, {"shape", "merge"}), ({"deriv_chat_template": False}, {"shape", "lens", "merge"}),
    ({"base_model": []}, ALL - {"lens"}), ({"base_model": [{"path": "x/config.json", "model_type": "llama", "classes": []}]}, ALL - {"lens"}),
    ({"base_model": [{"path": "config.json", "model_type": None, "classes": ["LlamaForCausalLM"]}]}, ALL),
    ({"base_model": [{"path": "config.json", "model_type": "gemma4_text", "classes": []}]}, ALL - {"lens"}),
    ({"base_model": [{"path": "config.json", "model_type": "gemma4", "classes": ["Gemma4ForCausalLM"]}]}, ALL - {"lens"}),
    ({"base_model": [{"path": "config.json", "model_type": "gemma4", "classes": ["Gemma4ForConditionalGeneration"]}]}, ALL),
    ({"base_model": [{"path": "config.json", "model_type": "gemma4", "classes": ["X", "Gemma4ForCausalLM"]}]}, ALL - {"lens"}),
    ({"base_model": [{"path": "config.json", "model_type": "llama", "classes": []}]}, ALL),
    ({"base_adapter_config": True}, set()), (ADAPTER, {"shape", "lens"}),
    ({**ADAPTER, "deriv_adapter": {"plain_lora": False}}, set()), ({**ADAPTER, "deriv_adapter": None}, set()),
    (QUANT, {"quantstatic", "quantcross"}), ({**QUANT, "deriv_families": ["mxfp4"]}, {"quantcross"}),
    ({**QUANT, "base_adapter_config": True}, set()), ({**QUANT, "deriv_config": False}, {"quantstatic"}),
    ({**QUANT, "base_quantized": True, "base_safetensors_quantized": True, "base_full_precision": False}, {"shape"}),
    ({**QUANT, "base_quantized": True, "base_safetensors_quantized": True, "base_full_precision": False, "base_families": ["fp8", "gguf"]},
     {"shape", "quantstatic", "quantcross"}),
    ({"deriv_dtypes": {"rows": [["F16", 1, 1]], "n_more": 0}}, ALL | {"quantstatic", "quantcross"}),
    ({"deriv_dtypes": {"rows": [["F16", 1, 1]], "n_more": 0}, "base_dtypes": {"rows": [["F16", 1, 1]], "n_more": 0}}, ALL),
    ({**ADAPTER, "deriv_dtypes": {"rows": [["F16", 1, 1]], "n_more": 0}}, {"shape", "lens"}),
    ({"deriv_dtypes": {"rows": [["F16", 1, 1], ["BF16", 1, 1]], "n_more": 0}, "base_dtypes": {"rows": [["F32", 1, 1]], "n_more": 0}},
     ALL | {"quantstatic", "quantcross"}),
    ({"deriv_dtypes": {"rows": [["F16", 1, 1]], "n_more": 0}, "base_dtypes": {"rows": [["F64", 1, 1]], "n_more": 0}},
     ALL | {"quantstatic", "quantcross"}),
    ({"deriv_dtypes": {"rows": [["BF16", 1, 1], ["F16", 1, 1]], "n_more": 0}}, ALL),
    ({**QUANT, "deriv_families": ["fp8"]}, {"quantstatic", "quantcross"}), ({**QUANT, "deriv_families": ["exl3"]}, {"quantstatic", "quantcross"}),
    (_gg("deriv"), {"quantstatic"}), ({**_gg("deriv"), **_gg("base")}, set()),
    ({**_gg("deriv"), **_gg("base", full_precision=True)}, {"quantstatic", "quantcross"}),
    ({**QUANT, **_gg("base", full_precision=True)}, {"quantstatic"}),
    (_gg("deriv", gguf={"general_types": {"values": ["adapter"], "n_more": 0}, "n_model_quantized": 0}), set()),
    ({"deriv_formats": {"pickle": [1, 1]}, "deriv_safetensors_entry": False, "deriv_safetensors_at_top": False}, set())])
def test_conditions(change, want):
    s = _pair(**change)
    assert _can(s) == want
    ja, en = A.evaluate(s, "ja"), A.evaluate(s, "en")
    assert {k for k, v in ja.items() if v["applicable"]} == want and set(ja) == set(A.CHECKS)
    for k in A.CHECKS:
        assert ("reason" in ja[k]) is ("reason" in en[k]) is (k not in want) and ("command" in en[k]) is (k in want)


def test_reasons_name_the_sides_and_commands():
    ev = A.evaluate(_pair(base_safetensors_at_top=False, deriv_safetensors_at_top=False), "en")
    assert ev["merge"] == {"applicable": False, "reason": "no safetensors file directly in the folder of the base and the derivative"}
    assert A.evaluate(_pair(deriv_safetensors_at_top=False), "ja")["merge"]["reason"] == "派生の直下に safetensors のファイルが無い"
    ev = A.evaluate(_pair(**QUANT, deriv_auto_map=True), "en")
    assert ev["quantcross"]["command"] == "assay quant cross --backend hf FULL QUANT --decl decl.json -o qc.json"
    assert ev["quantstatic"] == {"applicable": True, "command": "assay quant static FULL QUANT --decl decl.json -o qs.json",
                                 "notes": [A.NOTES["full_version"][1][0]]}
    assert ev["quantcross"]["notes"] == [A.NOTES[k][1][0] for k in ("full_version", "remote_code")]
    ev = A.evaluate(_pair(**_gg("deriv"), **_gg("base", full_precision=True)), "ja")
    assert ev["quantcross"]["command"] == "assay quant cross FULL.gguf QUANT.gguf --decl decl.json -o qc.json"
    assert ev["quantcross"]["notes"] == [A.NOTES["full_version"][1][1]]
    ev = A.evaluate(_pair(base_safetensors_at_top=False, deriv_safetensors_at_top=False), "ja")
    assert ev["merge"]["reason"] == "原盤と派生の直下に safetensors のファイルが無い"
    notes = {"shape": [], "quantstatic": ["full_version"], "quantcross": ["full_version", "remote_code"], "behavior": ["remote_code"],
             "lens": ["after_shape", "remote_code"], "trigger": ["remote_code"], "merge": ["merged_only"]}
    f16 = {"deriv_dtypes": {"rows": [["F16", 1, 1]], "n_more": 0}}
    ev = A.evaluate(_pair(**f16, base_auto_map=True), "en")
    assert {k: v["notes"] for k, v in ev.items()} == {k: [A.NOTES[n][1][0] for n in ns] for k, ns in notes.items()}
    s = dict(_pair(), base=None)
    assert all(v == {"applicable": False, "reason": A.NO_BASE[0]} for v in A.evaluate(s, "en").values())
