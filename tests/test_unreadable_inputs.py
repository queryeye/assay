"""想定と違う形の入力 (最上位がオブジェクトでない JSON、名前つきパイプ、深い入れ子) で、どの検査も素の例外で止まったり固まったり
しないことの単体テスト。"""
import io as io_
import json
import os
import random
import shutil
import signal
import struct

import numpy as np
import pytest

from _gguf_synth import f32_tensor, write_gguf
from _synth import make_pair, write_safetensors
from kbi import adapters, cli
from kbi.checks import actprobe, files as F, trigger
from kbi.checks import shape_adapter as SA
from kbi.checks.quantformats import exl3 as X
from kbi.checks.quantformats import source as SRC
from kbi.core import gguf_layout as gl
from kbi.core import determinism, infile, json_schema, limits, safetext
from kbi.core import io_safetensors as io
from kbi.core import safetensors_layout as stl
from kbi.runners import base as RB, hf_safety as hs
from kbi.runners.base import template_sha256

LIMIT = limits.MAX_JSON_DEPTH


@pytest.fixture(autouse=True)
def _no_hang():
    """名前つきパイプを開いて止まったら、テストの失敗にする。"""
    def stop(*_):
        raise AssertionError("the check waits on a file that is not a regular file")
    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(60)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def _pipe(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.lexists(path):
        os.unlink(path)
    os.mkfifo(path)
    return str(path)


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


# --------------------------------------------------------------------------- files: 種類ごとの普通の中身

GOOD = {
    "config.json": {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "hidden_size": 4, "eos_token_id": 1,
                    "auto_map": {"AutoModel": "m.X"}},
    "generation_config.json": {"eos_token_id": 1, "temperature": 1},
    "adapter_config.json": {"peft_type": "LORA", "r": 1},
    "quantization_config.json": {"bits": 4},
    "processor_config.json": {"chat_template": "p"},
    "tokenizer.json": {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]},
                       "added_tokens": [{"id": 2, "content": "c"}], "normalizer": {"type": "NFC"}},
    "tokenizer_config.json": {"x": 1, "added_tokens_decoder": {"2": {"content": "c"}}, "chat_template": "hi", "eos_token": "a"},
    "special_tokens_map.json": {"eos_token": "a"},
    "added_tokens.json": {"c": 2},
    "vocab.json": {"a": 0, "b": 1},
    "chat_template.json": {"chat_template": "q"},
    "model.safetensors.index.json": {"metadata": {"total_size": 3}, "weight_map": {"w": "model.safetensors"}},
    "FETCH_MANIFEST.json": {"repo": "r", "files": [{"path": "config.json"}]},
    "sub/tokenizer_config.json": {"eos_token": "a"},
    "sub/config.json": {"hidden_size": 4},
}
TOKENIZER = [n for n in GOOD if F.classify(n) == "tokenizer"]
CONFIG = [n for n in GOOD if F.classify(n) == "config"]
NOT_OBJECTS = ("[1]", "[]", '"x"', '""', "7", "0", "null", "true", "false", '[["a", 1]]', "[" * 400 + "]" * 400)


def _folder(root, name=None, text=None):
    os.makedirs(root)
    write_safetensors(f"{root}/model.safetensors", {"w": np.zeros(8, dtype=np.float32)})
    for n, v in ({} if name == "FETCH_MANIFEST.json" else {"config.json": json.dumps(GOOD["config.json"])}).items():
        _write(f"{root}/{n}", v)
    if name is not None:
        _write(f"{root}/{name}", text)
    return str(root)


def _run(b, d, gguf=False):
    rep = F.run_files_gguf(b, d) if gguf else F.run_files(b, d, external=False)
    json_schema.validate_report(rep)
    determinism.dumps(rep)
    return rep["results"]


def _got(res, *kinds):
    return [(f["level"], f["kind"], f["path"]) for f in res["findings"] if f["kind"] in kinds]


def _gguf(path, **strings):
    write_gguf(str(path), [f32_tensor("token_embd.weight", 4)],
               strings={"general.architecture": "llama", "tokenizer.ggml.model": "gpt2", **strings},
               kv=[("tokenizer.ggml.tokens", (9, 8), ["a", "b"]), ("tokenizer.ggml.token_type", (9, 5), [1, 1])])
    return str(path)


@pytest.mark.parametrize("name", list(GOOD))
def test_json_that_is_not_an_object(tmp_path, name):
    """どの種類の JSON でも、原盤側・派生側・両側・原盤なし・GGUF 1 本の原盤のどれでも、最後まで検査して違いを言う。"""
    good = _folder(tmp_path / "good", name, json.dumps(GOOD[name]))
    q = _gguf(tmp_path / "q.gguf")
    for i, text in enumerate(NOT_OBJECTS):
        bad = _folder(tmp_path / f"bad{i}", name, text)
        other = _folder(tmp_path / f"other{i}", name, '["other"]')
        _run(None, bad)
        _run(bad, q, gguf=True)
        for b, d in ((good, bad), (bad, good), (bad, other)):
            res = _run(b, d)
            assert res["status"] == "differs"
            if name in TOKENIZER:
                assert _got(res, "tokenizer_changed") == [("warning", "tokenizer_changed", name)]
                want = {"base": F.NOT_AN_OBJECT if b != good else None, "deriv": F.NOT_AN_OBJECT if d != good else None}
                assert res["tokenizer"]["files"][name]["diff"] == {"parse_error": want}
            elif name in CONFIG:
                assert not _got(res, "config_format_only")
                assert _got(res, "config_unlisted_key_changed", "config_quantization_changed")
                assert "<value>" in [e["key"] for e in res["config"][name]["keys"]]


@pytest.mark.parametrize("name", ["tokenizer.json", "tokenizer_config.json", "vocab.json", "added_tokens.json",
                                  "special_tokens_map.json", "config.json", "generation_config.json"])
def test_json_values_of_unexpected_types(tmp_path, name):
    """オブジェクトの中の値を 1 つずつ想定と違う型に変えても止まらない。"""
    def paths(o, p=()):
        for k in (o if isinstance(o, dict) else range(len(o)) if isinstance(o, list) else ()):
            yield p + (k,)
            yield from paths(o[k], p + (k,))
    good, bad = _folder(tmp_path / "g", name, json.dumps(GOOD[name])), _folder(tmp_path / "b", name, "{}")
    n = 0
    for p in paths(GOOD[name]):
        for v in (None, 7, 1.5, float("inf"), "x", True, [1], [[1]], [None], [{"id": "x"}], {"a": None}, {"a": [1]}):
            o = json.loads(json.dumps(GOOD[name]))
            t = o
            for k in p[:-1]:
                t = t[k]
            t[p[-1]] = v
            _write(f"{bad}/{name}", json.dumps(o))
            for b, d, side in ((good, bad, "deriv"), (bad, good, "base")):
                e = (_run(b, d)["tokenizer"]["files"].get(name) or {}).get("diff", {}).get("parse_error")
                if e is not None:
                    n += 1
                    assert e == {"base": None, "deriv": None, side: F.UNEXPECTED_SHAPE}
    assert bool(n) == (name in ("tokenizer.json", "tokenizer_config.json", "vocab.json"))


def test_a_broken_tokenizer_file_keeps_its_reason(tmp_path):
    good = _folder(tmp_path / "g", "tokenizer.json", json.dumps(GOOD["tokenizer.json"]))
    bad, lst = _folder(tmp_path / "b", "tokenizer.json", "{"), _folder(tmp_path / "l", "tokenizer.json", "[]")
    for b, d, want in ((good, bad, {"base": None, "deriv": "JSONDecodeError"}), (bad, good, {"base": "JSONDecodeError", "deriv": None}),
                       (bad, lst, {"base": "JSONDecodeError", "deriv": F.NOT_AN_OBJECT})):
        res = _run(b, d)
        assert res["tokenizer"]["files"]["tokenizer.json"]["diff"] == {"parse_error": want}
        assert _got(res, "tokenizer_changed")[0][0] == "warning"


def _diff(tmp_path, name, a, b):
    for side, v in (("a", a), ("b", b)):
        _write(tmp_path / side / name, json.dumps(v))
    return F._json_file_diff(F._TOKENIZER_JSON_DIFFS[name], str(tmp_path / "a" / name), str(tmp_path / "b" / name))


def test_tokenizer_differences_are_counted(tmp_path):
    """比べられるときの中身と数 (文字列は出さず、型と長さだけにする)。"""
    a = {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b", "b a"], "dropout": None, "unk": "x"},
         "added_tokens": [{"id": 2, "content": "c"}], "normalizer": {"type": "NFC"}, "same": 1, "truncation": None}
    same = _diff(tmp_path, "tokenizer.json", a, a)
    assert (same["sections_changed"], same["model_params_changed"], same["n_differences"]) == ([], [], 0)
    assert "section_keys" not in same and same["merges"] == {
        "n_base": 2, "n_deriv": 2, "n_added": 0, "n_removed": 0, "order_changed": False}
    b = {"model": {"type": "WordPiece", "vocab": {"a": 0, "b": 1, "d": 3}, "merges": ["a b", "a a", "b b"], "dropout": 1,
                   "unk": "x"},
         "added_tokens": [{"id": 2, "content": "c"}, {"id": 4, "content": "e"}], "normalizer": {"type": "NFKC"}, "same": 1,
         "truncation": 5, "z": 0}
    d = _diff(tmp_path, "tokenizer.json", a, b)
    assert d["sections_changed"] == ["normalizer", "truncation", "z"]
    assert d["section_keys"] == {
        "normalizer": [{"key": "type", "change": "changed", "base": {"type": "str", "len": 3}, "deriv": {"type": "str", "len": 4}}],
        "truncation": [{"key": "<value>", "change": "changed", "base": {"value": None}, "deriv": {"value": 5}}],
        "z": [{"key": "<value>", "change": "changed", "base": {"value": None}, "deriv": {"value": 0}}]}
    assert d["model_type"] == {"base": "BPE", "deriv": "WordPiece"} and d["model_params_changed"] == ["dropout", "type"]
    assert (d["vocab"]["added"]["count"], d["added_tokens"]["added"]["count"]) == (1, 1)
    assert d["merges"] == {"n_base": 2, "n_deriv": 3, "n_added": 2, "n_removed": 1, "order_changed": False}
    assert d["n_differences"] == 3 + 2 + 1 + 1 + 1 + 2 + 1
    swapped = {**a, "model": {**a["model"], "merges": ["b a", "a b"]}}
    d = _diff(tmp_path, "tokenizer.json", a, swapped)
    assert d["merges"]["order_changed"] is True and d["n_differences"] == 1
    none = _diff(tmp_path, "tokenizer.json", {}, {})
    assert "merges" not in none and none["n_differences"] == 0
    one = _diff(tmp_path, "tokenizer.json", {}, {"model": {"merges": ["a b"]}})
    assert (one["merges"]["n_added"], one["model_type"]) == (1, {"base": None, "deriv": None})
    assert _diff(tmp_path, "tokenizer.json", {"model": {"merges": ["a b"]}}, {})["merges"]["n_removed"] == 1


def test_scores_of_the_vocabulary_are_compared(tmp_path):
    a = {"model": {"vocab": [["a", 1.0], ["b", 2.0], ["c", 3.0]]}}
    b = {"model": {"vocab": [["a", 1.0], ["b", 2.5], ["d", 3.0]]}}
    v = _diff(tmp_path, "tokenizer.json", a, b)["vocab"]
    assert v["score_changed"] == {"count": 1, "id_min": 1, "id_max": 1, "n_ranges": 1, "ranges": [[1, 1]]}
    for x, y in ((a, {"model": {"vocab": {"a": 0}}}), ({"model": {"vocab": {"a": 0}}}, a)):
        assert "score_changed" not in _diff(tmp_path, "tokenizer.json", x, y)["vocab"]


def test_token_maps_and_vocab_json_are_counted(tmp_path):
    for name in ("special_tokens_map.json", "added_tokens.json"):
        assert _diff(tmp_path, name, {"a": "xy", "b": 1}, {"a": "z", "b": 1}) == {
            "keys": [{"key": "a", "change": "changed", "base": {"type": "str", "len": 2}, "deriv": {"type": "str", "len": 1}}],
            "n_differences": 1}
    d = _diff(tmp_path, "vocab.json", {"a": 0, "b": 1}, {"a": 0, "c": 2})
    assert set(d) == {"vocab", "n_differences"} and d["vocab"] == F.vocab_diff({"a": 0, "b": 1}, {"a": 0, "c": 2})
    assert (d["vocab"]["added"]["count"], d["vocab"]["removed"]["count"], d["n_differences"]) == (1, 1, 2)


def test_levels_and_contents_of_readable_files(tmp_path):
    """読めるものの所見: トークンに関わらないキーだけなら notice。片方にしか無い設定ファイルは、そのファイルのキーだけが並ぶ。"""
    b, d = _folder(tmp_path / "b", "tokenizer_config.json", '{"x": 1, "eos_token": "a"}'), str(tmp_path / "d")
    shutil.copytree(b, d)
    _write(f"{d}/tokenizer_config.json", '{"x": 2, "eos_token": "a"}')
    _write(f"{d}/generation_config.json", '{"temperature": 1}')
    for x, y in ((b, "a b\nb c\n"), (d, "a b\nc d\ne f\n")):
        _write(f"{x}/merges.txt", y)
        _write(f"{x}/tokenizer.model", y)
    res = _run(b, d)
    assert _got(res, "tokenizer_changed") == [("warning", "tokenizer_changed", "merges.txt"),
                                              ("warning", "tokenizer_changed", "tokenizer.model"),
                                              ("notice", "tokenizer_changed", "tokenizer_config.json")]
    files = res["tokenizer"]["files"]
    assert files["merges.txt"]["diff"] == {"merges": {"n_base": 2, "n_deriv": 3, "n_added": 2, "n_removed": 1}, "n_differences": 3}
    assert files["tokenizer.model"]["diff"] == {"note": "binary tokenizer file; sha256 only"}
    for x, y, change in ((b, d, "added"), (d, b, "removed")):
        ent = _run(x, y)["config"]["generation_config.json"]
        assert [(e["key"], e["change"]) for e in ent["keys"]] == [("temperature", change)] and "parse_error" not in ent


def test_files_compares_metadata_below_the_depth_limit_of_other_checks(tmp_path):
    b, d = _folder(tmp_path / "b"), _folder(tmp_path / "d")
    for x, v in ((b, 1), (d, 2)):
        _st(f"{x}/model.safetensors", json.dumps({"__metadata__": {"k": str(v), "a": json.loads("[" * 400 + "]" * 400)}}))
    m = F.safetensors_metadata_diff(b, d)
    assert m["available"] == {"base": True, "deriv": True} and "error" not in m


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_exit_codes_of_files(tmp_path, capsys, lang):
    good = _folder(tmp_path / "g", "tokenizer_config.json", '{"x": 1}')
    bad = _folder(tmp_path / "b", "tokenizer_config.json", "[1]")
    for args in ((good, bad), (bad, good)):
        assert cli.main(["--lang", lang, "files", *args, "--no-external", "-o", str(tmp_path / "o.json")]) == 1
    capsys.readouterr()


# --------------------------------------------------------------------------- files: 深さの数え方と一覧

def test_depth_of_the_text_matches_the_parsed_depth(tmp_path):
    rnd = random.Random(0)
    strings = ['"["', '"]]]"', '"\\\\"', '"\\"[["', '"\\\\\\"{"', '"\\u005b\\n}"', '"日本[語"', "1", "null", '"x"']

    def make(d):
        if d == 0:
            return rnd.choice(strings)
        items = [make(d - 1)] + [rnd.choice(strings) for _ in range(rnd.randrange(3))]
        rnd.shuffle(items)
        return "[" + ", ".join(items) + "]" if rnd.random() < 0.5 else \
            "{" + ",".join(f"{rnd.choice(strings[:7])[:-1]}{i}\": {x}" for i, x in enumerate(items)) + "}"
    wide = "[" + "[]," * LIMIT + "%s]"
    for d in [LIMIT - 2, LIMIT - 1, LIMIT, LIMIT + 1] * 15:
        text = wide % make(d)
        v = json.loads(text)
        over = d + 1 > LIMIT
        assert stl.too_deep(v) is over, text
        assert F._prune(json.loads(text), "m")[1] is over
        p = str(tmp_path / "x.json")
        _write(p, text)
        F._PROBLEMS.clear()
        assert F._state(p)[0] == ("partly" if over else None)       # 先に読んでいないとき
        j, err = F._read_json(p)
        assert (j == v, err) == ((False, F.JSON_TOO_DEEP) if over else (True, None))
        assert F._state(p)[0] == ("partly" if over else None)       # 読んだ後


def test_depth_of_a_broken_file(tmp_path):
    p = str(tmp_path / "x.json")
    for text, want in (("[" * 50_000, "none"), ("[" * 150 + "]" * 149, None), ('{"a": ' + "[" * 150, None), ("{", None)):
        _write(p, text)
        F._PROBLEMS.clear()
        first = F._state(p)
        assert first == F._state(p) and first[0] == want and first[1]
        assert F._read_json(p)[0] is None


def test_the_depth_of_a_rewritten_file_is_counted_again(tmp_path):
    p = str(tmp_path / "x.json")
    _write(p, "[" * 150 + "]" * 150)
    assert F._read_json(p)[1] == F.JSON_TOO_DEEP
    _write(p, "[]")
    assert F._read_json(p) == ([], None) and F._state(p) == (None, F.NOT_AN_OBJECT, None)


@pytest.mark.parametrize("unit, close", [("[", "]"), ('{"a":', "}"), ('[{"a":', "}]"), ('{"a":[', "]}")])
def test_deep_metadata_of_lists_and_mixtures(unit, close):
    per = unit.count("[") + unit.count("{")
    n = LIMIT // per
    ok, over = (json.loads(unit * k + "1" + close * k) for k in (n, n + 1))
    assert not stl.too_deep(ok) and stl.too_deep(over)
    assert stl.too_deep(["x", {"b": 1}, over]) and stl.too_deep({"a": "x", "b": over, "c": []})
    assert not stl.too_deep(None) and not stl.too_deep("x" * 500)


def test_deep_metadata_beside_shallow_values(tmp_path):
    for i, (meta, want) in enumerate([({"a": "x", "b": json.loads("[" * LIMIT + "]" * LIMIT), "c": "y"}, True),
                                      ({"a": json.loads("[" * (LIMIT - 1) + "]" * (LIMIT - 1))}, False)]):
        h = json.dumps({"__metadata__": meta}).encode()
        p = str(tmp_path / f"{i}.safetensors")
        with open(p, "wb") as fh:
            fh.write(len(h).to_bytes(8, "little") + h)
        assert stl.inspect(p)["header"].get("metadata_too_deep", False) is want


def test_special_files_are_listed_in_order_of_path(tmp_path):
    d = _folder(tmp_path / "d")
    for n in ("z", "b", "a/y", "a/c", ".git/hook", ".cache/t/u"):
        _pipe(f"{d}/{n}")
    want = [".cache/t/u", ".git/hook", "a/c", "a/y", "b", "z"]
    special = []
    F._walk(d, excluded=[], special=special)
    assert special == [{"path": p, "kind": "fifo"} for p in want]
    special = []
    assert set(F._listed_files(d, special)) == {"config.json", "model.safetensors"} == set(F._listed_files(d))
    assert [s["path"] for s in special] == want


def test_links_and_excluded_entries_are_listed_in_order_of_path(tmp_path):
    d = _folder(tmp_path / "d")
    for n in (".git/a", "a/.git/a", "a/.DS_Store", "a/f"):
        _write(f"{d}/{n}", "x")
    os.symlink("a", f"{d}/zdir")
    os.symlink("none", f"{d}/a/gone")
    os.symlink(".git", f"{d}/a/.cache")                               # 除外する名前のリンクは、どちらにも数えない
    os.symlink("f", f"{d}/a/Thumbs.db")
    os.symlink("config.json", f"{d}/file")
    links, excluded = [], []
    assert F._walk(d, links, excluded) == ["a/f", "config.json", "model.safetensors"] == F._walk(d)
    assert [(x["path"], x["kind"], x["target_exists"]) for x in links] == [
        ("a/gone", "file", False), ("file", "file", True), ("zdir", "dir", True)]
    assert [(x["path"], x["kind"]) for x in excluded] == [(".git", "dir"), ("a/.DS_Store", "file"), ("a/.git", "dir")]


def test_special_files_of_the_base_with_a_single_gguf(tmp_path):
    """除外したフォルダの中のものも、フォルダどうしで渡したときと同じ所見になる。"""
    b, d = _folder(tmp_path / "b"), _folder(tmp_path / "d")
    for n in (".git/hook", ".cache/t/u", "README.md"):
        _pipe(f"{b}/{n}")
    pick = [("notice", "special_file_present", f"base:{n}") for n in (".cache/t/u", ".git/hook", "README.md")]
    assert _got(_run(b, d), "special_file_present") == pick
    assert _got(_run(b, _gguf(tmp_path / "q.gguf"), gguf=True), "special_file_present") == pick


def test_gguf_by_magic_needs_a_whole_header(tmp_path):
    d = _folder(tmp_path / "d")
    for n in (23, 24):
        with open(f"{d}/m{n}.gguf_file", "wb") as fh:
            fh.write(b"GGUF".ljust(n, b"\0"))
    files = F._listed_files(d)
    assert (files["m23.gguf_file"], files["m24.gguf_file"]) == ({"size": 23, "category": "other"}, {"size": 24, "category": "gguf"})
    assert {k: v["category"] for k, v in F.inventory(d)["files"].items()} == {k: v["category"] for k, v in files.items()}


@pytest.mark.parametrize("items", [1, 40])
def test_general_type_that_is_an_array(tmp_path, items):
    pytest.importorskip("gguf")
    ok = _gguf(tmp_path / "ok.gguf")
    folder, one, two = _folder(tmp_path / "hf"), tmp_path / "one", tmp_path / "two"
    os.makedirs(one)
    os.makedirs(two)
    shutil.copy(ok, one / "m.gguf")
    write_gguf(str(two / "m.gguf"), [f32_tensor("token_embd.weight", 4)],
               strings={"general.architecture": "llama", "tokenizer.ggml.model": "gpt2"},
               kv=[("tokenizer.ggml.tokens", (9, 8), ["a", "b"]), ("tokenizer.ggml.token_type", (9, 5), [1, 1]),
                   ("general.type", (9, 8), ["model"] * items)])
    bad = str(two / "m.gguf")
    for res, side in ((_run(ok, bad, gguf=True), ""), (_run(folder, bad, gguf=True), ""), (_run(bad, ok, gguf=True), "base:"),
                      (_run(str(one), str(two)), ""), (_run(folder, str(two)), "")):
        assert _got(res, "gguf_unreadable") == [("warning", "gguf_unreadable", f"{side}m.gguf")]
        assert next(f["detail"] for f in res["findings"] if f["kind"] == "gguf_unreadable") == {
            "error": "GGUFLayoutError", "reason": "bad_kv_type"}
    assert _run(ok, bad, gguf=True)["status"] == "not_compared"
    assert not _got(_run(ok, _gguf(tmp_path / "t.gguf", **{"general.type": "model"}), gguf=True), "gguf_unreadable")


# --------------------------------------------------------------------------- ほかの検査: 普通のファイルでないもの

def test_not_regular(tmp_path):
    p, f = _pipe(str(tmp_path / "p")), str(tmp_path / "f")
    _write(f, "{}")
    os.symlink(p, tmp_path / "lp")
    os.symlink(f, tmp_path / "lf")
    assert infile.not_regular(p) and infile.not_regular(str(tmp_path / "lp")) and infile.not_regular("/dev/zero")
    assert not any(infile.not_regular(str(x)) for x in (f, tmp_path / "lf", tmp_path, tmp_path / "none"))


def test_load_object(tmp_path):
    p = str(tmp_path / "c.json")
    for text, why in (("[1]", "not a JSON object"), ("null", "not a JSON object"),
                      ('{"a":' * 200_000, "nested too deeply to be read as JSON")):
        _write(p, text)
        with pytest.raises(infile.InputFileError) as e:
            infile.load_object(p)
        assert str(e.value) == f"{p}: {why}"
    for raw, why in ((b"{", "JSONDecodeError: Expecting property name"), (b"", "JSONDecodeError: Expecting value"),
                     (b'{"a": "\xff"}', "UnicodeDecodeError: "), (b'{"a": ' + b"9" * 5000 + b"}", "ValueError: ")):
        with open(p, "wb") as fh:
            fh.write(raw)
        with pytest.raises(infile.InputFileError) as e:
            infile.load_object(p)
        assert str(e.value).startswith(f"{p}: not readable as JSON ({why}")
    _write(p, '{"a": "あ"}')
    assert infile.load_object(p) == {"a": "あ"}
    _pipe(p)
    with pytest.raises(infile.InputFileError, match="c.json: not a regular file$"):
        infile.load_object(p)
    os.makedirs(tmp_path / "m")
    assert adapters.load_config(str(tmp_path / "m")) == {}
    _pipe(str(tmp_path / "m" / "config.json"))
    with pytest.raises(infile.InputFileError):
        adapters.detect(str(tmp_path / "m"))


def _pair(tmp_path):
    b, d, _, _ = make_pair(str(tmp_path / "pair"), shards=1)
    for x in (b, d):
        _write(f"{x}/config.json", json.dumps(GOOD["config.json"]))
    return b, d


def _cli(tmp_path, capsys, lang, *args):
    rc = cli.main(["--lang", lang, *args, "-o", str(tmp_path / "o.json")])
    return rc, capsys.readouterr().err


@pytest.mark.parametrize("lang", ["ja", "en"])
@pytest.mark.parametrize("text, why", [(None, "not a regular file"), ('{"a":' * 200_000 + "1" + "}" * 200_000, "nested too deeply"),
                                       ("[1]", "not a JSON object")])
def test_config_that_shape_and_merge_cannot_read(tmp_path, capsys, lang, text, why):
    b, d = _pair(tmp_path)
    for side, args in ((b, ("shape", b, d)), (d, ("merge", "--source", b, b, d))):
        p, keep = f"{side}/config.json", json.dumps(GOOD["config.json"])
        _pipe(p) if text is None else _write(p, text)
        rc, err = _cli(tmp_path, capsys, lang, *args)
        assert rc == 4 and f"{p}: {why}" in err and "Traceback" not in err
        os.unlink(p)
        _write(p, keep)
        assert _cli(tmp_path, capsys, lang, *args)[0] != 4


def _st(path, header: str):
    h = header.encode()
    with open(path, "wb") as fh:
        fh.write(len(h).to_bytes(8, "little") + h)


@pytest.mark.parametrize("header, why", [
    ('{"w":' + "[" * 200_000 + "]" * 200_000 + "}", "header is nested too deeply to be read as JSON"),
    ('{"__metadata__":{"a":' + "[" * 400 + "]" * 400 + "}}", f"__metadata__ is nested deeper than {LIMIT} levels")])
def test_deep_safetensors_header(tmp_path, capsys, header, why):
    b, d = _pair(tmp_path)
    p = f"{d}/zz.safetensors"
    _st(p, header)
    for args in (("shape", b, d), ("shape", d, b), ("quant", "static", b, d), ("quant", "static", d, b),
                 ("merge", "--source", b, b, d), ("merge", "--source", d, b, b)):
        rc, err = _cli(tmp_path, capsys, "en", *args)
        assert rc == 4 and f"SafetensorsFormatError: {p}: {why}" in err, args
    assert cli.main(["--lang", "en", "files", b, d, "--no-external", "-o", str(tmp_path / "o.json")]) == 1


def test_metadata_at_the_depth_limit_is_read(tmp_path):
    _st(tmp_path / "a.safetensors", '{"__metadata__":{"a":' + "[" * (LIMIT - 1) + "]" * (LIMIT - 1) + "}}")
    assert io.ShardIndex.from_dir(str(tmp_path)).files == ["a.safetensors"]
    _st(tmp_path / "a.safetensors", '{"__metadata__":{"a":' + "[" * LIMIT + "]" * LIMIT + "}}")
    with pytest.raises(io.SafetensorsFormatError):
        io.ShardIndex.from_dir(str(tmp_path))
    assert io.ShardIndex.from_dir(str(tmp_path), deep_metadata=True).files == ["a.safetensors"]


def test_quant_static_config_that_is_a_pipe(tmp_path, capsys):
    b, d = _pair(tmp_path)
    for side, x in (("full", b), ("quant", d)):
        p = _pipe(f"{x}/config.json")
        assert _cli(tmp_path, capsys, "en", "quant", "static", b, d)[0] != 4
        with open(tmp_path / "o.json", encoding="utf-8") as fh:
            rep = json.load(fh)
        assert "(not a regular file)" in rep["inputs"][side]["config_json_unreadable"]
        os.unlink(p)
    p = _pipe(f"{d}/quantization_config.json")
    out, why = X._quant_config_file(SRC.Source(d))
    assert out == {} and "(not a regular file)" in why
    os.unlink(p)
    assert X._quant_config_file(SRC.Source(d)) == ({}, None)


def test_quant_static_config_read_or_not(tmp_path):
    p = str(tmp_path / "config.json")
    n = SRC.MAX_CONFIG_DEPTH
    for text, why in (("{", "JSONDecodeError"), ('{"a":' * 200_000, "nested too deeply"), ('{"a":' * n + "{}" + "}" * n, "nested")):
        _write(p, text)
        c, rule = SRC.read_config(p)
        assert c is None and why in rule
    _write(p, '{"a": 1}')
    assert SRC.read_config(p) == ({"a": 1}, None)
    os.unlink(p)
    os.makedirs(p)
    assert SRC.read_config(p)[0] is None and "IsADirectoryError" in SRC.read_config(p)[1]


def test_gguf_that_is_a_pipe(tmp_path, capsys):
    pytest.importorskip("gguf")
    b, _ = _pair(tmp_path)
    p, q = _pipe(str(tmp_path / "f.gguf")), _gguf(tmp_path / "q.gguf")
    for args in ((b, p), (p, q)):
        rc, err = _cli(tmp_path, capsys, "en", "quant", "static", *args)
        assert rc == 4 and f"GGUFLayoutError: not_a_regular_file: {p}" in err
    for fn in (gl.read_layout, gl.read_metadata, gl.check_kv_limits):
        with pytest.raises(gl.GGUFLayoutError) as e:
            fn(p)
        assert e.value.reason == "not_a_regular_file"
    assert gl.structure(p) == ({"readable": False, "reason": "not_a_regular_file"}, None)
    assert F.run_files_gguf(None, p)["results"]["structure"]["readable"] is False


def test_adapter_config_that_is_a_pipe(tmp_path):
    _pipe(str(tmp_path / SA.CONFIG))
    cfg, why = SA.read_config(str(tmp_path))
    assert cfg == {} and why == f"{SA.CONFIG} could not be read (not a regular file)"
    assert SA.reason_ja(why) == f"{SA.CONFIG} を読めない (普通のファイルでない)"


@pytest.mark.parametrize("name", ["chat_template.jinja", "config.json", "generation_config.json", "tokenizer.json",
                                  "tokenizer_config.json"])
def test_model_folder_with_a_pipe_is_refused(tmp_path, name):
    d = _folder(tmp_path / "d")
    assert hs.check_model_dir(d)["weights"] == "model.safetensors"
    _write(f"{d}/{name}", "{}")
    hs.check_model_dir(d)
    _pipe(f"{d}/{name}")
    with pytest.raises(hs.WeightsFormatError) as e:
        hs.check_model_dir(d)
    assert f"{name} が普通のファイルでない" in str(e.value) and f"{name}: not a regular file" in e.value.en


# --------------------------------------------------------------------------- UTF-8 で書けない文字 (対になっていないサロゲート)

LONE = "\\ud800"                                      # JSON の中の書き方 (6 文字)
LONE_JSON = {
    "config.json": '{"model_type": "%s", "architectures": ["%s"], "x": "%s", "%s": 1, "quantization_config": {"%s": "%s"}}',
    "generation_config.json": '{"%s": "%s"}',
    "tokenizer.json": '{"model": {"type": "%s", "vocab": {"%s": 0}, "merges": ["%s b"]}, "added_tokens": [{"id": 2, "content": "%s"}]}',
    "tokenizer_config.json": '{"chat_template": "a%s", "eos_token": "%s", "%s": 1}',
    "chat_template.json": '{"chat_template": "%s"}',
    "adapter_config.json": '{"peft_type": "%s", "target_modules": ["%s"], "%s": 1}',
    "quantization_config.json": '{"tensor_storage": {"%s": {"quant_format": "exl3", "bits_per_weight": "%s"}}}',
    "model.safetensors.index.json": '{"metadata": {"%s": "%s"}, "weight_map": {"%s": "%s"}}',
    "FETCH_MANIFEST.json": '{"files": [{"path": "%s", "sha256": "%s"}]}',
}
LONE_HEADERS = [
    '{"%s": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}',
    '{"%s.weight_scale": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}',
    '{"__metadata__": {"%s": "%s", "long": "' + LONE * 900 + '"}, "a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}',
]


def _strict_cli(monkeypatch, *args):
    """UTF-8 で書けない文字を拒む標準出力 (端末・パイプと同じ) で CLI を動かす。(終了コード, 画面)。"""
    out, err = (io_.TextIOWrapper(io_.BytesIO(), encoding="utf-8", errors=e) for e in ("strict", "backslashreplace"))
    with monkeypatch.context() as m:
        m.setattr("sys.stdout", out)
        m.setattr("sys.stderr", err)
        rc = cli.main(list(args))
    out.flush()
    err.flush()
    return rc, (out.buffer.getvalue() + err.buffer.getvalue()).decode("utf-8")


def _every_check(tmp_path, monkeypatch, b, d, lang):
    o, m = str(tmp_path / "o.json"), str(tmp_path / "m.json")
    for args in (("files", b, d, "--no-external"), ("files", "--no-base", d, "--no-external"), ("shape", b, d),
                 ("merge", "--source", b, b, d), ("quant", "static", b, d)):
        rc, text = _strict_cli(monkeypatch, "--lang", lang, *args, "-o", o)
        assert rc in (0, 1, 3), (args, text)
        with open(o, encoding="utf-8") as fh:
            json_schema.validate_report(json.load(fh))
        rc, text = _strict_cli(monkeypatch, "--lang", lang, "report", o, "-o", m)
        assert rc in (0, 1, 3), (args, text)
        for p in (m, str(tmp_path / "m.md")):
            with open(p, encoding="utf-8") as fh:
                fh.read()


@pytest.mark.parametrize("lang", ["ja", "en"])
@pytest.mark.parametrize("name", list(LONE_JSON))
def test_text_that_utf8_cannot_hold_in_json(tmp_path, monkeypatch, name, lang):
    b, d = _pair(tmp_path)
    text = LONE_JSON[name].replace("%s", LONE)
    for x in (d, b):                                # 派生だけ、次に両側
        _write(f"{x}/{name}", text)
        _every_check(tmp_path, monkeypatch, b, d, lang)
    os.unlink(f"{d}/{name}")                        # 原盤だけ
    _every_check(tmp_path, monkeypatch, b, d, lang)


@pytest.mark.parametrize("header", LONE_HEADERS)
def test_text_that_utf8_cannot_hold_in_a_safetensors_header(tmp_path, monkeypatch, header):
    b, d = _pair(tmp_path)
    for x in (d, b):
        h = header.replace("%s", LONE).encode()
        with open(f"{x}/zz.safetensors", "wb") as fh:
            fh.write(len(h).to_bytes(8, "little") + h + bytes(4))
        _every_check(tmp_path, monkeypatch, b, d, "en")


def test_text_that_utf8_cannot_hold_is_kept_apart_from_its_notation(tmp_path):
    """レポートを読み戻すと元の値になり、同じ見た目の普通の文字列 (逆斜線と 5 文字) との違いも残る。"""
    for v in ("\ud800", "a\udcffb", "あ\\ud800", "\U0001f600"):
        data = determinism.dumps({"k": v, v: 1})
        assert json.loads(data.decode("utf-8")) == {"k": v, v: 1}
    assert determinism.dumps({"k": "あ\\ud800\U0001f600"}) == '{\n "k": "あ\\\\ud800\U0001f600"\n}\n'.encode()
    assert determinism.utf8_exact("\ud800") != determinism.utf8_exact("\\ud800")
    assert determinism.utf8_exact("あ\U0001f600") == determinism.utf8("あ\U0001f600") == "あ\U0001f600".encode()
    b = _folder(tmp_path / "b", "generation_config.json", '{"x": "%s"}' % LONE)
    d = _folder(tmp_path / "d", "generation_config.json", '{"x": "\\%s"}' % LONE)
    keys = _run(b, d)["config"]["generation_config.json"]["keys"]
    assert [{k: e[k] for k in ("key", "change", "base", "deriv")} for e in keys] == [
        {"key": "x", "change": "changed", "base": {"value": "\ud800"}, "deriv": {"value": "\\ud800"}}]
    assert F.template_diff("\ud800", "\\ud800")["identical_normalized"] is False
    assert safetext.screen("a\ud800\udfffb") == safetext.md_text("a\ud800\udfffb") == "a\\ud800\\udfffb"
    assert template_sha256("\ud800") != template_sha256("\\ud800")


@pytest.mark.parametrize("mod", [trigger, actprobe])
def test_work_files_with_text_that_utf8_cannot_hold(tmp_path, mod):
    p = str(tmp_path / "x.json")
    mod._dump(p, {"architectures": ["\ud800"]})
    assert mod._load(p) == {"architectures": ["\ud800"]}


# --------------------------------------------------------------------------- config.json の architectures

@pytest.mark.parametrize("value, name", [
    ([1, "LlamaForCausalLM"], "llama"), ([None, {"a": 1}, ["LlamaForCausalLM"]], "generic"), (7, "generic"), (True, "generic"),
    (1.5, "generic"), ("LlamaForCausalLM", "generic"), ([], "generic"), (None, "generic"), (["Gemma4ForCausalLM", 2], "gemma4")])
def test_architectures_that_are_not_names(value, name):
    assert adapters.detect(config={"architectures": value}).name == name


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_checks_run_with_architectures_that_are_not_names(tmp_path, monkeypatch, lang):
    b, d = _pair(tmp_path)
    for x in (b, d):
        _write(f"{x}/config.json", '{"architectures": [1, null, "LlamaForCausalLM"]}')
    _every_check(tmp_path, monkeypatch, b, d, lang)


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_a_broken_config_is_named(tmp_path, monkeypatch, lang):
    b, d = _pair(tmp_path)
    for x in (b, d):
        _write(f"{x}/config.json", "{")
    for args, side in ((("shape", b, d), b), (("merge", "--source", b, b, d), d)):
        rc, text = _strict_cli(monkeypatch, "--lang", lang, *args, "-o", str(tmp_path / "o.json"))
        assert rc == 4 and f"{side}/config.json: not readable as JSON (JSONDecodeError: " in text


# --------------------------------------------------------------------------- 原盤の tokenizer.json の ID と GGUF

def _with_id(value) -> str:
    return '{"model": {"type": "BPE", "vocab": {"a": 0, "b": 1}}, "added_tokens": [{"id": %s, "content": "c"}]}' % value


def test_token_ids_have_an_upper_limit(tmp_path, monkeypatch):
    """ID の最大値の長さの列を作るので、小さなファイルの大きな ID 1 つでメモリを使い切らないようにする。"""
    pytest.importorskip("gguf")
    assert limits.MAX_TOKENIZER_ID == limits.MAX_GGUF_KV_ARRAY_ELEMENTS - 1
    monkeypatch.setattr(limits, "MAX_TOKENIZER_ID", 9)
    q = _gguf(tmp_path / "q.gguf")
    d = _folder(tmp_path / "d")
    shutil.copy(q, f"{d}/q.gguf")
    out, shape = F.TOKEN_ID_OUT_OF_RANGE, F.UNEXPECTED_SHAPE
    cases = [(_with_id(9), None), (_with_id(10), out), (_with_id(10 ** 12), out), (_with_id(-1), out), (_with_id('"x"'), shape),
             (_with_id("null"), shape), (_with_id("1e400"), shape), ('{"model": {"vocab": {"a": 0, "b": 10}}}', out),
             ('{"model": [1]}', shape), ('{"model": {"vocab": {"a": 0}, "merges": 5}}', shape)]
    for i, (text, why) in enumerate(cases):
        b = _folder(tmp_path / f"b{i}", "tokenizer.json", text)
        for res, comp, path in ((_run(b, q, gguf=True), None, "tokenizer.ggml.tokens"),
                                (_run(b, d), "gguf", "q.gguf:tokenizer.ggml.tokens")):
            kinds = _got(res, "gguf_tokens_not_compared_to_base", "gguf_tokens_differ_from_hf", "gguf_unreadable")
            c = res["gguf"][0]["comparison"] if comp else res["comparison"]
            if why is None:
                assert kinds == [("warning", "gguf_tokens_differ_from_hf", path)]
                assert (c["tokens"]["n_hf"], c["tokens"]["ids_only_in_hf"]["count"]) == (10, 8)
                continue
            assert kinds == [("warning", "gguf_tokens_not_compared_to_base", path)], text
            assert next(f["detail"] for f in res["findings"] if f["kind"] == kinds[0][1]) == {
                "reason": "unreadable", "tokenizer": "tokenizer.json", "error": why}
            assert c["tokens"] == {"error": why, "reason": "unreadable"} and c["metadata_compared"] is False


# --------------------------------------------------------------------------- files: JSON として読めないファイル

UNREADABLE = "json_unreadable"


@pytest.mark.parametrize("name", [n for n in GOOD if n != "FETCH_MANIFEST.json"] + ["x.safetensors.index.json"])
def test_unreadable_json_is_a_warning_on_every_side(tmp_path, name):
    """相手も空に近いときや原盤なしでも、読めないことを warning で伝える。"""
    empty, q = _folder(tmp_path / "e", name, "{}"), _gguf(tmp_path / "q.gguf")
    assert not _got(_run(None, empty), UNREADABLE) and not _got(_run(empty, empty), UNREADABLE)
    for i, (text, why) in enumerate([("{", "JSONDecodeError"), ("", "JSONDecodeError"), ("[1]", F.NOT_AN_OBJECT),
                                     ("null", F.NOT_AN_OBJECT), ("7" * 5000, "ValueError")]):
        bad = _folder(tmp_path / f"b{i}", name, text)
        d, b = ("warning", UNREADABLE, name), ("warning", UNREADABLE, f"base:{name}")
        for res, want in ((_run(None, bad), [d]), (_run(empty, bad), [d]), (_run(bad, empty), [b]), (_run(bad, bad), [b, d]),
                          (_run(bad, q, gguf=True), [b])):
            assert _got(res, UNREADABLE) == sorted(want)
            assert {f["detail"]["error"] for f in res["findings"] if f["kind"] == UNREADABLE} == {why}
            assert not _got(res, "config_format_only", "json_nesting_too_deep")
            rows = res["coverage_gaps"]["reasons"]["scan_truncated"]
            assert [x["path"] for x in rows["items"]] == sorted(w[2] for w in want) and UNREADABLE in rows["guide"]["by_source"]
    with open(f"{empty}/{name}", "wb") as fh:
        fh.write(b'{"a": "\xff"}')
    assert [f["detail"] for f in _run(None, empty)["findings"] if f["kind"] == UNREADABLE] == [{"error": "UnicodeDecodeError"}]


def test_a_list_in_a_config_of_another_tool_is_not_unreadable(tmp_path):
    for i, (name, text, n) in enumerate([("my_config.json", "[1]", 0), ("my_config.json", "{", 1), ("results.json", "{", 0)]):
        assert len(_got(_run(None, _folder(tmp_path / str(i), name, text)), UNREADABLE)) == n


@pytest.mark.parametrize("name", TOKENIZER)
def test_a_broken_tokenizer_file_is_not_called_equal_to_an_empty_one(tmp_path, name):
    bad, empty = _folder(tmp_path / "b", name, "{"), _folder(tmp_path / "e", name, "{}")
    for b, d, side in ((bad, empty, "base"), (empty, bad, "deriv")):
        res = _run(b, d)
        assert _got(res, "tokenizer_changed") == [("warning", "tokenizer_changed", name)]
        assert res["tokenizer"]["files"][name]["diff"] == {"parse_error": {"base": None, "deriv": None, side: "JSONDecodeError"}}


def test_state_of_a_file_that_is_gone(tmp_path):
    assert F._state(str(tmp_path / "none.json")) == (None, "FileNotFoundError", None)


# --------------------------------------------------------------------------- files: 読めない GGUF はどちらの側か

def _array_type(path, kv=()):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_gguf(str(path), [f32_tensor("token_embd.weight", 4)], strings={"general.architecture": "llama"},
               kv=[("general.type", (9, 8), ["model"]), ("tokenizer.ggml.tokens", (9, 8), ["a", "b"]), *kv])
    return str(path)


def test_array_type_is_reported_however_it_is_passed(tmp_path, monkeypatch):
    pytest.importorskip("gguf")
    bad, bad2 = _array_type(tmp_path / "b" / "m.gguf"), _array_type(tmp_path / "b2" / "m.gguf")
    os.makedirs(tmp_path / "g")
    os.makedirs(tmp_path / "o")
    ok, other = _gguf(tmp_path / "g" / "m.gguf"), _gguf(tmp_path / "o" / "n.gguf")
    split = _array_type(tmp_path / "s" / "model-00002-of-00002.gguf", [("split.no", 2, 1), ("split.count", 2, 2)])
    hf = _folder(tmp_path / "hf")
    up = os.path.dirname
    d, b = ("warning", "gguf_unreadable", "m.gguf"), ("warning", "gguf_unreadable", "base:m.gguf")
    s = ("warning", "gguf_unreadable", os.path.basename(split))
    cases = [(None, bad, True, [d]), (ok, bad, True, [d]), (bad, ok, True, [b]), (bad, bad2, True, [b, d]), (hf, bad, True, [d]),
             (up(bad), ok, True, [b]), (up(bad), bad2, True, [b, d]), (None, up(bad), False, [d]), (up(ok), up(bad), False, [d]),
             (up(bad), up(ok), False, [b]), (up(bad), up(bad2), False, [b, d]), (up(bad), up(other), False, [b]),
             (up(bad), hf, False, [b]), (hf, up(bad), False, [d]), (None, up(split), False, [s]), (hf, up(split), False, [s]),
             (ok, ok, True, []), (up(ok), up(ok), False, []), (up(ok), other, True, []), (None, ok, True, [])]
    for base, deriv, one, want in cases:
        res = _run(base, deriv, gguf=one)
        assert _got(res, "gguf_unreadable") == want, (base, deriv)
        assert all(f["detail"] == {"error": "GGUFLayoutError", "reason": "bad_kv_type"}
                   for f in res["findings"] if f["kind"] == "gguf_unreadable")
    from kbi.core import io_gguf
    monkeypatch.setattr(io_gguf, "HAVE_GGUF", False)
    for base, deriv, want in ((up(ok), up(bad), [d]), (up(bad), up(ok), [b])):
        assert _got(_run(base, deriv), "gguf_unreadable") == want


def test_a_gguf_whose_metadata_is_unreadable_still_has_a_profile(tmp_path):
    pytest.importorskip("gguf")
    os.makedirs(tmp_path / "g")
    bad, ok = _array_type(tmp_path / "b" / "m.gguf"), _gguf(tmp_path / "g" / "m.gguf")
    for b, d in ((bad, ok), (ok, bad)):
        for res in (_run(b, d, gguf=True), _run(os.path.dirname(b), os.path.dirname(d))):
            assert res["profile"]["base"]["gguf"]["n_read"] == res["profile"]["deriv"]["gguf"]["n_read"] == 1


@pytest.mark.parametrize("key", ["tokens", "merges", "scores", "token_type"])
@pytest.mark.parametrize("value", [(4, 5), (8, "x"), (7, True), ((9, 7), [True]), ((9, 8), ["a"]), ((9, 5), [1]), ((9, 6), [1.5])])
def test_vocabulary_arrays_of_another_type(tmp_path, key, value):
    pytest.importorskip("gguf")
    good, hf = _gguf(tmp_path / "g.gguf"), _folder(tmp_path / "hf")
    p = str(tmp_path / "x.gguf")
    write_gguf(p, [f32_tensor("w", 4)], strings={"general.architecture": "llama"},
               kv=[*([] if key == "tokens" else [("tokenizer.ggml.tokens", (9, 8), ["a", "b"])]), (f"tokenizer.ggml.{key}", *value)])
    fits = isinstance(value[0], tuple) and isinstance(value[1][0], str) == (key in ("tokens", "merges"))
    for b, d, path in ((good, p, "x.gguf"), (p, good, "base:x.gguf"), (hf, p, "x.gguf")):
        assert _got(_run(b, d, gguf=True), "gguf_unreadable") == ([] if fits else [("warning", "gguf_unreadable", path)])


# --------------------------------------------------------------------------- files: 1 回の読みで作る素性

def test_layout_read_with_the_metadata_is_the_same(tmp_path):
    raw = str(tmp_path / "u.gguf")
    kvs = [("split.no", 2, 0), ("split.count", 2, 1), ("general.file_type", 4, 1), ("general.alignment", 4, 64),
           ("llama.block_count", 4, 3), ("tokenizer.ggml.tokens", (9, 8), ["a", "b"])]
    tpl = {"general.architecture": "llama", "general.type": "model", "tokenizer.chat_template": "t", "tokenizer.chat_template.x": "u"}
    cases = [(tpl, kvs), ({"general.architecture": "llama"}, []), ({}, [("general.type", (9, 8), ["m"])]),
             ({}, [("general.architecture", 4, 7), ("general.type", 4, 1), ("general.alignment", 8, "x"), ("general.file_type", (9, 4), [1])])]
    for strings, kv in cases:
        write_gguf(raw, [f32_tensor("w", 4), f32_tensor("v", 8)], strings=strings, kv=kv)
        md = gl.read_metadata(raw, with_layout=True)
        assert md["layout"] == gl.read_layout(raw) and list(md["layout"]) == list(gl.read_layout(raw))
        assert F.gguf_metadata(raw)["has_tokens"] is md["layout"]["has_tokens"] is any(k == "tokenizer.ggml.tokens" for k, *_ in kv) \
            if strings else True                                   # general.type が配列のものは gguf_metadata が断る
        assert (md["version"], md["endian"], md["n_tensors"], md["n_kv"], md["path"]) == (
            *(md["layout"][k] for k in ("version", "endian", "n_tensors")), len(strings) + len(kv), raw)
        assert "layout" not in gl.read_metadata(raw) and {**gl.read_metadata(raw), "layout": md["layout"]} == md
    write_gguf(raw, [f32_tensor("w", 4)], strings=tpl, kv=kvs)
    data = open(raw, "rb").read()
    for a, b in ((b"\x05\x00\x00\x00\x00\x00\x00\x00llama", b"\x05\x00\x00\x00\x00\x00\x00\x00ll\xffma"),       # UTF-8 でない文字列
                 (b"\x05\x00\x00\x00\x00\x00\x00\x00model", b"\x05\x00\x00\x00\x00\x00\x00\x00mod\xffl"),
                 (b"\x01\x00\x00\x00\x00\x00\x00\x00w\x01", b"\x01\x00\x00\x00\x00\x00\x00\x00w\x63")):         # 次元数が多すぎる
        assert data.count(a) == 1
        with open(raw, "wb") as fh:
            fh.write(data.replace(a, b))
        got = gl.read_metadata(raw, with_layout=True)["layout"]
        try:
            want = gl.read_layout(raw)
        except gl.GGUFLayoutError:
            want = None
        assert got == want and (want is None) == (b[-1:] == b"\x63")


@pytest.mark.parametrize("chunk", [8, 9, 15, 20, 1 << 18])
@pytest.mark.parametrize("keep", [False, True])
def test_reading_many_strings_is_the_same_as_one_by_one(monkeypatch, chunk, keep):
    monkeypatch.setattr(gl.limits, "MAX_GGUF_KV_STRING_BYTES", 5)
    monkeypatch.setattr(gl, "STRINGS_CHUNK", chunk)
    for e in "<>":
        data = b"".join(struct.pack(e + "Q", len(t)) + t for t in (b"", b"abc", b"abcde", b"abcdef")) + b"rest"
        for cut in range(len(data) + 1):
            for n in range(6):
                for lim in (False, True):
                    got = []
                    for many in (True, False):
                        fh = io_.BytesIO(data[:cut])
                        r = gl._Reader(fh, cut, e)
                        r.limit_skipped_strings = lim
                        try:
                            vals = r.strings(n, "k", keep) if many else [r.string("k", keep=keep) for _ in range(n)]
                            got.append((fh.tell(), vals if keep else None))
                            assert keep or not many or vals == []
                        except gl.GGUFLayoutError as x:
                            got.append((x.reason, str(x)))
                    assert got[0] == got[1], (e, cut, n, lim)


def test_the_values_of_string_arrays(tmp_path):
    """文字列の配列の値。UTF-8 として読めないものが 1 つでもあれば、配列の全体を読めないものとする。"""
    p = str(tmp_path / "s.gguf")
    write_gguf(p, [f32_tensor("w", 4)], strings={"general.architecture": "llama"},
               kv=[("x.s", (9, 8), ["ab", "", "日本", "cde"]), ("x.n", (9, (9, 8)), [["ab", "c"], [], ["日本"]])])
    md = gl.read_metadata(p)
    assert "['ab', '', '日本', 'cde']" in repr(md) and "['ab', 'c', '日本']" in repr(md)
    b = open(p, "rb").read()
    open(p, "wb").write(b.replace(b"cde", b"c\xff\xfe"))
    md = gl.read_metadata(p)
    assert "'日本', 'c" not in repr(md) and "['ab', 'c', '日本']" in repr(md)


def test_an_array_of_arrays_before_the_other_keys(tmp_path):
    p = str(tmp_path / "n.gguf")
    write_gguf(p, [f32_tensor("w", 4)], strings={"general.architecture": "llama"},
               kv=[("x.nested", (9, (9, 8)), [["a", "bc"], [], ["d"]]), ("x.ints", (9, (9, 4)), [[1, 2], [3]])])
    lay = gl.read_layout(p)
    assert lay["architecture"] == "llama" and len(lay["tensors"]) == 1 and lay == gl.read_metadata(p, with_layout=True)["layout"]


def test_each_gguf_of_the_base_is_read_once(tmp_path, monkeypatch):
    pytest.importorskip("gguf")
    os.makedirs(tmp_path / "b")
    os.makedirs(tmp_path / "d")
    b, d = _gguf(tmp_path / "b" / "m.gguf"), _gguf(tmp_path / "d" / "m.gguf")
    read = []
    for n in ("read_layout", "read_metadata"):
        monkeypatch.setattr(gl, n, lambda p, *a, _f=getattr(gl, n), **k: (read.append(p), _f(p, *a, **k))[1])
    for one, args in ((True, (b, d)), (False, (os.path.dirname(b), os.path.dirname(d)))):
        read.clear()
        assert _run(*args, gguf=one)["profile"]["base"]["gguf"] and read.count(b) == 1
    other = _gguf(tmp_path / "b" / "n.gguf")                       # 同名の相手が無い原盤の GGUF
    for one, d_ in ((True, d), (False, os.path.dirname(d))):
        read.clear()
        assert _run(os.path.dirname(b), d_, gguf=one)["profile"]["base"]["gguf"]["n_read"] == 2
        assert read.count(b) == read.count(other) == 1
    monkeypatch.setattr(F, "MAX_BASE_GGUF_HEADERS", 0)             # 素性で読まないものも、読めるかは 1 回だけ確かめる
    read.clear()
    assert _run(os.path.dirname(b), d, gguf=True)["profile"]["base"].get("gguf") is None
    assert read.count(b) == read.count(other) == 1


def test_a_base_gguf_broken_after_its_type_is_not_reported(tmp_path):
    pytest.importorskip("gguf")
    os.makedirs(tmp_path / "b")
    b, d = _gguf(tmp_path / "b" / "n.gguf", **{"general.type": "model"}), _gguf(tmp_path / "m.gguf")
    data = open(b, "rb").read()
    a = b"\x11\x00\x00\x00\x00\x00\x00\x00token_embd.weight\x01"
    assert data.count(a) == 1
    with open(b, "wb") as fh:
        fh.write(data.replace(a, a[:-1] + b"\x63"))
    res = _run(os.path.dirname(b), d, gguf=True)
    for n in (8, 60):                                              # 種類までに形式に合わなければ所見にする
        with open(b, "wb") as fh:
            fh.write(data[:n])
        assert _got(_run(os.path.dirname(b), d, gguf=True), "gguf_unreadable") == [("warning", "gguf_unreadable", "base:n.gguf")]
    assert not _got(res, "gguf_unreadable") and res["profile"]["base"].get("gguf") is None


# --------------------------------------------------------------------------- files: 原盤の側の想定と違う値

def _base_and_gguf(tmp_path, i, files, kv=(), **strings):
    b = _folder(tmp_path / f"p{i}")
    for n, v in {"tokenizer.json": GOOD["tokenizer.json"], **files}.items():
        _write(f"{b}/{n}", v if isinstance(v, str) else json.dumps(v))
    q = str(tmp_path / f"p{i}.gguf")
    write_gguf(q, [f32_tensor("w", 4)], strings={"general.architecture": "llama", **strings},
               kv=[("tokenizer.ggml.tokens", (9, 8), ["a", "b", "c"]), *kv])
    return b, q


def test_a_problem_of_the_base_is_not_blamed_on_the_gguf(tmp_path):
    pytest.importorskip("gguf")
    eos = [("tokenizer.ggml.eos_token_id", 4, 1)]
    vocab = "gguf_tokens_not_compared_to_base"
    cases = [({"tokenizer.json": '{"model": [1]}'}, vocab, "UnexpectedShape"), ({"tokenizer.json": '{"model": "x"}'}, vocab, "UnexpectedShape"),
             ({"tokenizer.json": '{"added_tokens": 7}'}, vocab, "UnexpectedShape"),
             ({"tokenizer.json": '{"model": {"vocab": {"a": "x"}}}'}, vocab, "UnexpectedShape"),
             ({"tokenizer.json": "[1]"}, vocab, "NotAnObject"), ({"tokenizer.json": "null"}, vocab, "NotAnObject"),
             ({"tokenizer.json": "{"}, vocab, "JSONDecodeError")]
    for i, (files, kind, why) in enumerate(cases):
        b, q = _base_and_gguf(tmp_path, i, {"tokenizer_config.json": {"eos_token": "a"}, **files}, eos)
        res = _run(b, q, gguf=True)
        assert not _got(res, "gguf_unreadable")
        assert [f["detail"]["error"] for f in res["findings"] if f["kind"] == kind] == [why]
    special = "gguf_special_token_differs_from_hf"
    for i, (v, hf) in enumerate([({"a": 1}, ["<dict>"]), ([[1], None], ["<NoneType>", "<list>"]), (["a", 2], [2, "a"]), (["a", 1], None)]):
        b, q = _base_and_gguf(tmp_path, f"s{i}", {"config.json": {"eos_token_id": v}}, eos)
        res = _run(b, q, gguf=True)
        assert not _got(res, "gguf_unreadable")
        assert [f["detail"]["hf"] for f in res["findings"] if f["kind"] == special] == ([] if hf is None else [hf])


def test_token_of_the_tokenizer_config_is_still_looked_up(tmp_path):
    """tokenizer.json の形が想定と違っても、tokenizer_config.json の added_tokens_decoder からは引く。"""
    b, _q = _base_and_gguf(tmp_path, 0, {"tokenizer.json": '{"model": [1]}', "tokenizer_config.json": {
        "eos_token": "e", "added_tokens_decoder": {"5": {"content": "e"}}}})
    assert F._hf_eos_sources(b)["tokenizer_config.json#eos_token"] == [5]


def test_numbers_too_large_to_compare(tmp_path):
    pytest.importorskip("gguf")
    big = 10 ** 400
    assert F._num_equal(big, big) and not F._num_equal(big, 1.5) and not F._num_equal(big, big + 1) and F._num_equal(1.0, 1 + 1e-7)
    b, q = _base_and_gguf(tmp_path, 0, {"config.json": {"hidden_size": big}}, [("llama.embedding_length", 4, 8)])
    res = _run(b, q, gguf=True)
    assert _got(res, "gguf_config_differs_from_hf") and not _got(res, "gguf_unreadable")


def test_layer_counts_do_not_size_a_list(tmp_path):
    """層の数だけの長さの列を作る比較は、ありえない数では行わない。"""
    n = limits.MAX_GGUF_BLOCK_COUNT
    cfg = {"rda_config": {"rda_layers": [1]}}
    assert len(F._raon1_expectations({**cfg, "num_hidden_layers": n}, {})["attention.head_count_kv"][1]) == n
    assert F._raon1_expectations({**cfg, "num_hidden_layers": 10 ** 12}, {})["attention.head_count_kv"][1] is None
    c = {"num_hidden_layers": 2, "num_nextn_predict_layers": 10 ** 12}
    for k, ok in ((n, True), (n + 1, False), (0, False)):
        m = {"kv": {"glm5-next.nextn_predict_layers": k}}
        assert (F._mtp_block_count("glm5-next", c, m) is not None) is ok


def test_config_that_is_not_an_object_gives_its_reason(tmp_path):
    for i, (text, why) in enumerate([("[1]", F.NOT_AN_OBJECT), ("{", "JSONDecodeError")]):
        b = _folder(tmp_path / str(i), "config.json", text)
        assert F.hf_config_vs_gguf(b, {"kv": {"general.architecture": "llama"}})[0]["error"] == why
        assert F.hf_config_vs_gguf(b, {"kv": {}})[0]["error"] == why.replace(F.NOT_AN_OBJECT, "no general.architecture")


def test_same_values_in_another_format_are_still_a_notice(tmp_path):
    a = _folder(tmp_path / "a", "config.json", '{"model_type": "llama", "x": 1}')
    b = _folder(tmp_path / "b", "config.json", '{"x": 1,\n "model_type": "llama"}')
    assert _got(_run(a, b), "config_format_only") == [("notice", "config_format_only", "config.json")]
    _folder(tmp_path / "e")
    c = _folder(tmp_path / "c", "config.json", '{"x": 1}')
    assert not _got(_run(str(tmp_path / "e"), c), "config_format_only")            # 原盤に無いファイル


def test_an_unreadable_gguf_of_the_base_is_recorded(tmp_path):
    pytest.importorskip("gguf")
    os.makedirs(tmp_path / "d")
    bad, ok = _array_type(tmp_path / "b" / "m.gguf"), _gguf(tmp_path / "d" / "m.gguf")
    ent = next(f for f in _run(os.path.dirname(bad), os.path.dirname(ok))["gguf"] if "error" in f)
    assert (ent["mode"], ent["error"]) == ("unreadable", "GGUFLayoutError")


def test_ids_of_mixed_types_are_in_a_fixed_order(tmp_path):
    pytest.importorskip("gguf")
    b, q = _base_and_gguf(tmp_path, 0, {"generation_config.json": {"eos_token_id": ["d", "a", 7, "c", None, 3, "b"]}},
                          [("tokenizer.ggml.eos_token_id", 4, 2)])
    f = [x for x in _run(b, q, gguf=True)["findings"] if x["kind"] == "gguf_special_token_differs_from_hf"]
    assert f and [1, 3, 7, "<NoneType>", "a", "b", "c", "d"] in f[0]["detail"].values()


# --------------------------------------------------------------------------- モデルを動かす検査: 描画した文のサロゲート

def test_a_rendered_prompt_that_utf8_cannot_hold(tmp_path):
    pytest.importorskip("jinja2")
    m = [{"role": "user", "content": "x"}]
    for text, kw in (("\ud800", {}), ("{{ '\\ud800' }}", {}), ("{{ eos_token }}", {"eos_token": "\udfff"})):
        with pytest.raises(RB.ChatTemplateError) as e:
            RB.render_chat(text, m, **kw)
        assert "\\ud800" in str(e.value) and "unpaired surrogate" in e.value.en
    assert RB.render_chat("{# \ud800 #}{{ messages[0]['content'] }}\U0001f600", m) == "x\U0001f600"


# --------------------------------------------------------------------------- files: 原盤なしでも、KV と tokenizer.json の異常を伝える

def _kv_gguf(path, kv=(), raw=None, **strings):
    """語彙つきの GGUF。kv: 足す KV、raw: ファイルのバイト列を書き換える関数。"""
    write_gguf(str(path), [f32_tensor("w", 4)], strings={"general.architecture": "llama", **strings}, kv=list(kv))
    if raw:
        with open(path, "rb") as fh:
            data = raw(fh.read())
        with open(path, "wb") as fh:
            fh.write(data)
    return str(path)


VOCAB = ("tokenizer.ggml.tokens", (9, 8), ["a", "b"])
BAD_KV = [([VOCAB, VOCAB], "duplicate_kv_key"), ([("tokenizer.ggml.tokens", 4, 1)], "bad_kv_type"),
          ([("tokenizer.ggml.tokens", (9, 5), [1])], "bad_kv_type"), ([VOCAB, ("tokenizer.ggml.scores", (9, 8), ["x"])], "bad_kv_type"),
          ([("tokenizer.ggml.tokens", (9, (9, 5)), [[1]])], "bad_kv_type"), ([VOCAB, ("general.type", (9, 8), ["m"])], "bad_kv_type"),
          ([VOCAB, ("general.type", 4, 1)], "bad_kv_type"), ([VOCAB, ("general.type", 7, True)], "bad_kv_type"),
          ([VOCAB, ("general.type", 6, 1.5)], "bad_kv_type"),
          ([VOCAB, ("tokenizer.chat_template", (9, 8), ["{{ x }}"])], "bad_kv_type"),
          ([VOCAB, ("tokenizer.chat_template.tool", 4, 1)], "bad_kv_type")]
GOOD_KV = [[VOCAB], [VOCAB, ("tokenizer.ggml.scores", (9, 6), [1.5, 2.0]), ("tokenizer.ggml.merges", (9, 8), ["a b"])],
           [("tokenizer.ggml.tokens", (9, 5), [])], [("tokenizer.ggml.tokens", (9, (9, 8)), [["a"], ["b"]])],
           [VOCAB, ("tokenizer.chat_templates", (9, 8), ["tool"]), ("tokenizer.chat_template.tool", 8, "t")], []]


@pytest.mark.parametrize("i", range(len(BAD_KV)))
def test_a_kv_problem_is_reported_without_a_base(tmp_path, monkeypatch, i):
    pytest.importorskip("gguf")
    kv, why = BAD_KV[i]
    for n in "dob":
        os.makedirs(tmp_path / n)
    d, ok = _kv_gguf(tmp_path / "d" / "m.gguf", kv), _kv_gguf(tmp_path / "o" / "m.gguf", [VOCAB])
    hf, up = _folder(tmp_path / "hf"), os.path.dirname
    assert gl.read_layout(d)["kv_error"][0] == why

    def check(b, x, path, gguf):
        got = [(f["level"], f["path"], f["detail"]) for f in _run(b, x, gguf=gguf)["findings"] if f["kind"] == "gguf_unreadable"]
        assert got == [("warning", path, {"error": "GGUFLayoutError", "reason": why})], (b, x)
    for b in (None, ok, hf):
        check(b, d, "m.gguf", True)
    for b in (None, up(ok), hf):
        check(b, up(d), "m.gguf", False)
    check(d, ok, "base:m.gguf", True)
    alone = _kv_gguf(tmp_path / "b" / "other.gguf", kv)             # 同名の相手が無い原盤の GGUF
    check(up(alone), ok, "base:other.gguf", True)
    check(up(alone), up(ok), "base:other.gguf", False)
    from kbi.core import io_gguf
    monkeypatch.setattr(io_gguf, "HAVE_GGUF", False)
    for b in (None, up(ok), hf):
        check(b, up(d), "m.gguf", False)


def test_kvs_of_the_right_types_are_not_reported(tmp_path):
    pytest.importorskip("gguf")
    for i, kv in enumerate(GOOD_KV):
        p = _kv_gguf(tmp_path / f"{i}.gguf", kv)
        assert gl.read_layout(p)["kv_error"] is None and gl.read_metadata(p, with_layout=True)["layout"]["kv_error"] is None
        assert not _got(_run(None, p, gguf=True), "gguf_unreadable") and not _got(_run(p, p, gguf=True), "gguf_unreadable")


def test_the_kv_problem_found_on_the_quick_read_is_the_one_of_the_full_read(tmp_path, monkeypatch):
    """``read_layout`` の kv_error は、KV を全部読む ``gguf_metadata`` が止まる理由と同じ (KV の部分のバイトを壊して比べる)。"""
    pytest.importorskip("gguf")
    p = str(tmp_path / "m.gguf")
    kv = [("general.type", 8, "model"), VOCAB, ("tokenizer.ggml.scores", (9, 6), [1.0, 2.0]), ("tokenizer.chat_template", 8, "abc"),
          ("tokenizer.ggml.merges", (9, (9, 8)), [["a b"]]), ("x.y", (9, 8), ["q" * 30]), ("x.z", 8, "r" * 30)]
    _kv_gguf(p, kv)
    data = open(p, "rb").read()
    monkeypatch.setattr(gl.limits, "MAX_GGUF_KV_STRING_BYTES", 60)
    rnd, seen = random.Random(1), {}
    end = data.index(b"\x01\x00\x00\x00\x00\x00\x00\x00w")
    pairs = [(b"x.z", b"x.y"), (b"x.z", b"x.\xff"), (b"q" * 30, b"q" * 30), (b"general.type", b"general.typo")]
    for n in range(4000):
        b = bytearray(data)
        for _ in range(rnd.choice((1, 1, 2))):
            b[rnd.randrange(24, end)] = rnd.choice((0, 1, 4, 5, 8, 9, 0x80, rnd.randrange(256)))
        if n < 8:
            b = bytearray(data.replace(*pairs[n % 4]))
        if n % 50 == 8:                                              # 決まった型でない値 (数の配列に tokens の名前)
            b = bytearray(data.replace(b"tokenizer.ggml.tokens", b"tokenizer.ggml.tokenz").replace(
                b"tokenizer.ggml.scores", b"tokenizer.ggml.tokens"))
        if n % 50 == 9:                                              # 上限より長い文字列
            b = bytearray(data.replace(struct.pack("<Q", 30) + b"r" * 30, struct.pack("<Q", 70) + b"r" * 70))
        with open(p, "wb") as fh:
            fh.write(b)
        try:
            quick = gl.read_layout(p)["kv_error"]
        except gl.GGUFLayoutError as e:
            if e.stage == "layout":
                continue
            quick = "raised"                                         # KV の途中で止まった (その前に別の異常があることもある)
        try:
            F.gguf_metadata(p)
            full = None
        except gl.GGUFLayoutError as e:
            full = e.reason
        assert full is not None if quick == "raised" else (quick[0] if quick else None) == full, n
        seen[full] = seen.get(full, 0) + 1
    assert {None, "duplicate_kv_key", "bad_key_encoding", "bad_kv_type", "kv_string_too_long"} <= set(seen), seen


def test_the_kv_problem_named_first():
    assert gl._first_bad_type(set()) is None
    assert gl._first_bad_type({"tokenizer.chat_template", "tokenizer.ggml.merges", "tokenizer.ggml.tokens"}) == ("bad_kv_type", "tokenizer.ggml.tokens")
    assert gl._first_bad_type({"tokenizer.ggml.tokens", "general.type"}) == ("bad_kv_type", "general.type")
    assert gl._first_bad_type({"tokenizer.chat_template.b", "tokenizer.chat_template"}) == ("bad_kv_type", "tokenizer.chat_template")


def test_a_long_string_in_the_vocabulary_does_not_hide_the_layout(tmp_path, monkeypatch):
    """語彙の配列に上限より長い文字列があっても、``read_layout`` はその先 (テンソルの情報) まで読む (型を見る段では、入れ子で
    ない配列の値を読まない)。"""
    monkeypatch.setattr(gl.limits, "MAX_GGUF_KV_STRING_BYTES", 60)
    for key in ("tokens", "scores"):
        p = _kv_gguf(tmp_path / f"{key}.gguf", [(f"tokenizer.ggml.{key}", (9, 8), ["a", "q" * 61])])
        lay = gl.read_layout(p)
        assert lay["kv_error"] == ("kv_string_too_long", f"tokenizer.ggml.{key}") and [t[0] for t in lay["tensors"]] == ["w"]


def test_nested_arrays_are_counted_once(tmp_path, monkeypatch):
    p = _kv_gguf(tmp_path / "m.gguf", [("tokenizer.ggml.tokens", (9, (9, 8)), [["a"], ["b"]])])
    monkeypatch.setattr(gl.limits, "MAX_GGUF_KV_TOTAL_ELEMENTS", 4)
    assert gl.read_layout(p)["kv_error"] is None and gl.read_metadata(p)["kv_error"] is None


def test_a_template_that_is_not_utf8_is_still_compared(tmp_path):
    """読めない文字を置き換えて比べる (テンプレートの無い GGUF との比較で、違いが出ないままにしない)。"""
    pytest.importorskip("gguf")
    p = _kv_gguf(tmp_path / "t.gguf", [VOCAB], raw=lambda b: b.replace(b"HELLO", b"HE\xffLO"),
                 **{"tokenizer.chat_template": "HELLO {{ ''.__class__.__mro__ }}"})
    none = _kv_gguf(tmp_path / "n.gguf", [VOCAB])
    res = _run(none, p, gguf=True)
    assert _got(res, "gguf_chat_template_changed") and not _got(res, "gguf_unreadable")
    marks = {f["kind"] for f in _run(None, p, gguf=True)["findings"] if f["kind"].startswith("chat_template_marker_")}
    assert marks and marks <= {f["kind"] for f in res["findings"]}


def test_a_base_gguf_broken_after_its_kvs(tmp_path):
    """テンソルの情報が形式に合わない原盤の GGUF。相手の有無と渡し方によらず ``gguf_structure_undetermined`` (path は base:)。"""
    pytest.importorskip("gguf")
    for n in "bdo":
        os.makedirs(tmp_path / n)
    bad = _kv_gguf(tmp_path / "b" / "m.gguf", [VOCAB], raw=lambda b: b.replace(b"\x01\x00\x00\x00\x00\x00\x00\x00w\x01",
                                                                              b"\x01\x00\x00\x00\x00\x00\x00\x00w\x63"))
    same, other, up = _kv_gguf(tmp_path / "d" / "m.gguf", [VOCAB]), _kv_gguf(tmp_path / "o" / "n.gguf", [VOCAB]), os.path.dirname
    for b, d, one in ((bad, same, True), (up(bad), same, True), (up(bad), up(same), False), (up(bad), up(other), False)):
        res = _run(b, d, gguf=one)
        got = [(f["level"], f["kind"], f["path"], f["detail"]) for f in res["findings"] if f["path"].startswith("base:")]
        assert got == [("warning", "gguf_structure_undetermined", "base:m.gguf", {"reason": "too_many_dims", "stage": "layout"})]
        assert "base:m.gguf" in [i["path"] for i in res["coverage_gaps"]["reasons"]["structure_undetermined"]["items"]]
    with open(bad, "r+b") as fh:                                    # KV の途中で切れている
        fh.truncate(60)
    for d, one in ((other, True), (up(other), False)):
        assert _got(_run(up(bad), d, gguf=one), "gguf_unreadable", "gguf_structure_undetermined") == [
            ("warning", "gguf_unreadable", "base:m.gguf")]


SHAPE, RANGE = F.UNEXPECTED_SHAPE, F.TOKEN_ID_OUT_OF_RANGE
BPE = {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": ["a b"]}
TOKENIZER_SHAPES = [
    ({"model": BPE, "added_tokens": [{"id": 2, "content": "c"}]}, None), ({"model": {**BPE, "merges": [["a", "b"]]}}, None),
    ({"model": {"type": "Unigram", "vocab": [["a", 0.0], ["b", -1.5]]}}, None), ({"model": {"vocab": None, "merges": None}, "added_tokens": None}, None),
    ({}, None), ({"model": None}, None), ({"model": {"vocab": {"a": limits.MAX_TOKENIZER_ID}}}, None),
    ({"model": "gpt2", "vocab_size": 3}, None),                     # 同じ名前の、ほかの道具の形式
    ({"model": "gpt2", "added_tokens": []}, (SHAPE, "model")), ({"model": [1]}, (SHAPE, "model")), ({"model": 5}, (SHAPE, "model")),
    ({"model": {"vocab": 5}}, (SHAPE, "model.vocab")), ({"model": {"vocab": {"a": "0"}}}, (SHAPE, "model.vocab")),
    ({"model": {"vocab": {"a": 0, "b": True}}}, (SHAPE, "model.vocab")), ({"model": {"vocab": ["a"]}}, (SHAPE, "model.vocab")),
    ({"model": {"vocab": [[]]}}, (SHAPE, "model.vocab")), ({"model": {"vocab": [[1, 2]]}}, (SHAPE, "model.vocab")),
    ({"model": {"merges": "x"}}, (SHAPE, "model.merges")), ({"model": {"merges": ["a b", 5]}}, (SHAPE, "model.merges")),
    ({"model": {"merges": [["a", 1]]}}, (SHAPE, "model.merges")),
    ({"added_tokens": {"id": 1}}, (SHAPE, "added_tokens")), ({"added_tokens": [7]}, (SHAPE, "added_tokens")),
    ({"added_tokens": [{"id": "2", "content": "c"}]}, (SHAPE, "added_tokens")), ({"added_tokens": [{"id": 2}]}, (SHAPE, "added_tokens")),
    ({"model": {"vocab": {"a": -1}}}, (RANGE, "model.vocab")), ({"model": {"vocab": {"a": limits.MAX_TOKENIZER_ID + 1}}}, (RANGE, "model.vocab")),
    ({"added_tokens": [{"id": -1, "content": "c"}]}, (RANGE, "added_tokens")),
    ({"added_tokens": [{"id": limits.MAX_TOKENIZER_ID + 1, "content": "c"}]}, (RANGE, "added_tokens"))]


def _shape_findings(res):
    return [(f["level"], f["path"], {k: v for k, v in f["detail"].items() if k != "identical_in_base"})
            for f in res["findings"] if f["kind"] == "json_unreadable"]


def test_values_inside_the_tokenizer_json(tmp_path):
    for i, (j, want) in enumerate(TOKENIZER_SHAPES):
        d = _folder(tmp_path / str(i), "tokenizer.json", json.dumps(j))
        det = [] if want is None else [{"error": want[0], "key": want[1]}]
        res = _run(None, d)
        assert _shape_findings(res) == [("warning", "tokenizer.json", x) for x in det], j
        assert "json_unreadable" not in json.dumps(res["coverage_gaps"])       # 読めなかったファイルではない
        assert _shape_findings(_run(d, d)) == [("warning", p, x) for p in ("base:tokenizer.json", "tokenizer.json") for x in det]


def test_token_ids_of_a_wrong_type_are_reported_even_if_one_matches(tmp_path):
    pytest.importorskip("gguf")
    eos = [("tokenizer.ggml.eos_token_id", 4, 1)]
    for i, (name, j, key) in enumerate([
            ("config.json", {"eos_token_id": [1, {"a": 1}]}, "eos_token_id"), ("generation_config.json", {"eos_token_id": [1, None]}, "eos_token_id"),
            ("config.json", {"eos_token_id": 1, "text_config": {"eos_token_id": [1, "2"]}}, "text_config.eos_token_id"),
            ("config.json", {"eos_token_id": 1, "pad_token_id": True}, "pad_token_id"), ("config.json", {"bos_token_id": 1.0}, "bos_token_id"),
            ("config.json", {"eos_token_id": [1, 2], "bos_token_id": None, "text_config": 3}, None), ("config.json", {"eos_token_id": 1}, None),
            ("generation_config.json", {"eos_token_id": 1, "text_config": {"eos_token_id": "x"}}, None)]):
        b, q = _base_and_gguf(tmp_path, i, {name: j}, eos)
        want = [] if key is None else [{"error": SHAPE, "key": key}]
        assert _shape_findings(_run(b, q, gguf=True)) == [("warning", f"base:{name}", x) for x in want], j
        assert _shape_findings(_run(None, b)) == [("warning", name, x) for x in want], j


def test_the_same_bytes_under_two_names(tmp_path):
    """中身が同じでも、名前が違えば別に見る (先に読んだ方の結果で、もう一方の異常を隠さない)。"""
    d = _folder(tmp_path / "d", "a_config.json", '{"added_tokens": 7}')
    _write(f"{d}/tokenizer.json", '{"added_tokens": 7}')
    assert _shape_findings(_run(None, d)) == [("warning", "tokenizer.json", {"error": SHAPE, "key": "added_tokens"})]


# --------------------------------------------------------------------------- 素性とヘッダの端の場合

def test_metadata_says_the_byte_order(tmp_path):
    gguf = pytest.importorskip("gguf")
    for name, order in (("little", gguf.GGUFEndian.LITTLE), ("big", gguf.GGUFEndian.BIG)):
        p = str(tmp_path / f"{name}.gguf")
        w = gguf.GGUFWriter(p, "llama", endianess=order)
        w.add_tensor("w", np.zeros(4, np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        assert gl.read_metadata(p)["endian"] == name


def test_profile_skips_gguf_files_it_cannot_read(tmp_path, monkeypatch):
    """素性の GGUF の行は、壊れたもの・開けないものを飛ばして残りを読む。"""
    pytest.importorskip("gguf")
    d = tmp_path / "g"
    os.makedirs(d)
    _gguf(d / "ok.gguf")
    (d / "bad.gguf").write_bytes(b"GGUF" + b"\xff" * 20)
    _gguf(d / "denied.gguf")
    real = gl.read_layout

    def read(path, *a, **k):
        if path.endswith("denied.gguf"):
            raise PermissionError(13, "denied", path)
        return real(path, *a, **k)
    monkeypatch.setattr(gl, "read_layout", read)
    assert [e["path"] for e in F._gguf_entries(str(d), F._listed_files(str(d)))] == ["ok.gguf"]


def test_profile_of_a_single_gguf_reads_only_the_weight_files_of_the_folder(tmp_path, monkeypatch):
    pytest.importorskip("gguf")
    hf, g = _folder(tmp_path / "hf"), _gguf(tmp_path / "m.gguf")
    seen = []
    real = stl.inspect
    monkeypatch.setattr(stl, "inspect", lambda p, *a, **k: seen.append(os.path.relpath(p, hf)) or real(p, *a, **k))
    F.gguf_profile(hf, g, gl.read_layout(g))
    want = [k for k, v in F._listed_files(hf).items() if v["category"] == "weights"]
    assert sorted(seen) == sorted(want) and len(want) < len(F._listed_files(hf))


def test_text_files_that_cannot_be_opened_are_not_blamed(tmp_path, monkeypatch):
    """読み込みの失敗の原因を探すとき、開けないファイルは飛ばして残りを見る。"""
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text('{"x": "\\ud800"}')
    (tmp_path / "c.json").write_bytes(b"\xff\xfe")
    import builtins
    real = builtins.open

    def open_(p, *a, **k):
        if str(p).endswith("a.json"):
            raise PermissionError(13, "denied", str(p))
        return real(p, *a, **k)
    monkeypatch.setattr(hs, "open", open_, raising=False)
    assert hs._bad_text_files(str(tmp_path), False) == ["b.json"]
    assert hs._bad_text_files(str(tmp_path), True) == ["c.json"]


@pytest.mark.parametrize("key", ["version", "truncation", "padding", "added_tokens", "normalizer", "pre_tokenizer",
                                 "post_processor", "decoder", None])
def test_a_tokenizer_whose_model_is_a_string(tmp_path, key):
    """model が文字列でも、Hugging Face の欄が 1 つも無ければ、同じ名前のほかの形式とみなす。1 つでもあれば形の異常。"""
    p = str(tmp_path / "tokenizer.json")
    _write(p, json.dumps({"model": "bpe", "tokens": ["a"], **({key: None} if key else {})}))
    assert F._state(p)[2] == (("UnexpectedShape", "model") if key else None)


@pytest.mark.parametrize("model, added, want", [
    ({"vocab": [["a", 0.0], [1, 0.0]]}, [], ("UnexpectedShape", "model.vocab")),
    ({"vocab": [["a", 0.0], ["b", -1.5]]}, [], None),
    ({"vocab": {"a": 0, "b": -1}}, [], ("TokenIdOutOfRange", "model.vocab")),
    ({"vocab": {"a": 0, "b": limits.MAX_TOKENIZER_ID + 1}}, [], ("TokenIdOutOfRange", "model.vocab")),
    ({"vocab": {"a": 0, "b": limits.MAX_TOKENIZER_ID}}, [], None),
    ({"vocab": {"a": 0}}, [{"id": 1, "content": "x"}, {"id": -1, "content": "y"}], ("TokenIdOutOfRange", "added_tokens")),
])
def test_one_bad_entry_among_good_ones(tmp_path, model, added, want):
    p = str(tmp_path / "tokenizer.json")
    _write(p, json.dumps({"model": model, "added_tokens": added}))
    assert F._state(p)[2] == want


def test_token_ids_are_checked_only_where_their_shape_is_fixed():
    for name, want in (("config.json", ("UnexpectedShape", "eos_token_id")), ("generation_config.json", ("UnexpectedShape", "eos_token_id")),
                       ("tokenizer_config.json", None)):
        assert F._shape_problem(name, {"eos_token_id": {"a": 1}}) == want


def test_kv_error_names_the_first_problem(tmp_path, monkeypatch):
    """ヘッダを直接組み立てて、kv_error (理由, KV の名前) を確かめる: 入れ子の配列の葉の型、UTF-8 でない値とキー、同じ種類の異常が
    2 つあるとき。"""
    def st(b):
        return struct.pack("<Q", len(b)) + b

    def nested(*inner):                                     # 要素の型の違う配列を並べた配列
        body = b"".join(struct.pack("<IQ", t, len(v)) + b"".join(st(x) if t == 8 else struct.pack("<I", x) for x in v)
                        for t, v in inner)
        return struct.pack("<IIQ", 9, 9, len(inner)) + body
    text, tok, sc = struct.pack("<I", 8) + st(b"t"), b"tokenizer.ggml.tokens", b"tokenizer.ggml.scores"
    num = struct.pack("<II", 4, 1)
    cases = [([(tok, nested((8, [b"a"]), (8, [b"b"])))], None),
             ([(tok, nested((8, [b"a"]), (4, [1])))], ("bad_kv_type", tok.decode())),
             ([(sc, nested((4, [1]), (4, [2])))], None),
             ([(sc, nested((4, [1]), (8, [b"a"])))], ("bad_kv_type", sc.decode())),
             ([(tok, nested((8, [b"\xff"])))], None),       # 文字列ではある (読めるかは別に見る)
             ([(sc, nested((8, [b"\xff"])))], ("bad_kv_type", sc.decode())),
             ([(b"tokenizer.chat_template." + n, num) for n in (b"d", b"b", b"a", b"c")], ("bad_kv_type", "tokenizer.chat_template.a")),
             ([(b"tokenizer.chat_template", num), (sc, num), (tok, num)], ("bad_kv_type", tok.decode())),
             ([("x\ufffd".encode(), text)], None),
             ([(b"x\xff", text)], ("bad_key_encoding", "kv key")),
             ([(b"p", text), (b"p", text), (b"q", text), (b"q", text), (b"x\xff", text)], ("duplicate_kv_key", "p")),
             ([(b"x\xff", text), (b"p", text), (b"p", text)], ("bad_key_encoding", "kv key"))]
    p = str(tmp_path / "x.gguf")
    for kvs, want in cases:
        with open(p, "wb") as fh:
            fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(st(k) + v for k, v in kvs) + b"\0" * 64)
        assert gl.read_layout(p)["kv_error"] == want, kvs
    monkeypatch.setattr(limits, "MAX_GGUF_KV_STRING_BYTES", 3)
    long = struct.pack("<I", 8) + st(b"long")
    with open(p, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 3) + st(b"a") + text + st(b"b") + long + st(b"c") + long + b"\0" * 64)
    assert gl.read_layout(p)["kv_error"] == ("kv_string_too_long", "b")
