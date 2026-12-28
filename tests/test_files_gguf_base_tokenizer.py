"""GGUF の語彙・チャットテンプレートと比べる原盤側のファイルの選び方と、比べられなかったときの報告の単体テスト。

- 直下の tokenizer.json・テンプレートを使う。直下に無くサブフォルダにただ 1 つなら、それと比べて使ったパスを書く。
- 無い・2 つ以上あって決められない・読めない・空のときは、比べたことにしない (warning、「読まなかったもの」の行、
  ``metadata_compared`` は false、``file_only_in_base`` などを下げない、重みの notice の文も比べたものだけを言う)。

合成の語彙と小さな F32 のテンソルだけを使う。
"""
import json
import os
import shutil

import pytest

from _gguf_synth import STRING, TEMPLATE, f32_tensor, write_gguf
from test_files_gguf_distribution import TOKENS, WNC, _f, _hf_base, _lm, _lvl, _warn_kinds, needs_gguf
from kbi import cli
from kbi.checks import files as F
from kbi.core import json_schema

pytestmark = needs_gguf

TNC = "gguf_tokens_not_compared_to_base"
CNC = "gguf_chat_template_not_compared_to_base"
SUB = "gguf_base_tokenizer_in_subfolder"
OTHER = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
TOK_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")


def _run(base, d):
    rep = F.run_files(str(base), str(d), external=False, manifest_name=None)
    json_schema.validate_report(rep)
    return rep


def _deriv(tmp_path, template=TEMPLATE, tokens=TOKENS):
    d = tmp_path / "d"
    d.mkdir()
    _lm(d / "m.gguf", template=template, tokens=tokens)
    return d


def _base(tmp_path, subs=(), template=TEMPLATE, keep=False):
    """subs: tokenizer のファイルを移す先のサブフォルダ。keep なら直下にも残す。"""
    b = tmp_path / "b"
    _hf_base(str(b), template=template)
    for s in subs:
        (b / s).mkdir(parents=True)
        for n in TOK_FILES:
            shutil.copy(b / n, b / s / n)
    if not keep:
        for n in TOK_FILES:
            os.remove(b / n)
    return b


def _cmp(rep):
    return rep["results"]["gguf"][0]["comparison"]


def _rows(rep, source):
    r = rep["results"]["coverage_gaps"]["reasons"].get("not_compared_with_base") or {}
    return [it for it in r.get("items", []) if it["source"] == source]


def _exit(tmp_path, base, d):
    return cli.main(["files", str(base), str(d), "--no-external", "-o", str(tmp_path / "r.json"), "-q"])


# --------------------------------------------------------------------------- 直下にある (今までどおり)

def test_top_level_tokenizer_adds_nothing(tmp_path):
    b, d = tmp_path / "b", _deriv(tmp_path)
    _hf_base(str(b), template=TEMPLATE)
    rep = _run(b, d)
    c = _cmp(rep)
    assert c["metadata_compared"] is True and c["tokens"]["token_at_id_changed"]["count"] == 0
    assert "not_compared" not in c and not {TNC, CNC, SUB} & {f["kind"] for f in _f(rep)}
    note = _f(rep, WNC)[0]["detail"]
    assert "metadata (vocabulary, chat template, config values) and structure were checked" in note["note"]
    assert "not_compared" not in note and "reason" not in note
    assert rep["results"]["gguf_distribution"]["applied"] is True
    assert not _warn_kinds(rep) and _exit(tmp_path, b, d) == 0


def test_top_level_wins_over_subfolders(tmp_path):
    b, d = _base(tmp_path, ["x", "y"], keep=True), _deriv(tmp_path)
    (b / "x" / "tokenizer.json").write_text("{broken")
    rep = _run(b, d)
    assert _cmp(rep)["metadata_compared"] is True and not {TNC, CNC, SUB} & {f["kind"] for f in _f(rep)}


# --------------------------------------------------------------------------- サブフォルダにただ 1 つ

def test_single_subfolder_is_compared_and_named(tmp_path):
    b, d = _base(tmp_path, ["compat"]), _deriv(tmp_path)
    rep = _run(b, d)
    c = _cmp(rep)
    assert c["metadata_compared"] is True and c["tokens"]["token_at_id_changed"]["count"] == 0 and "not_compared" not in c
    s = _f(rep, SUB)
    assert len(s) == 1 and s[0]["level"] == "notice"
    assert s[0]["detail"]["tokenizer"] == "compat/tokenizer.json"
    assert "compat/tokenizer_config.json" in json.dumps(s[0]["detail"]["chat_template"])
    assert _lvl(rep, "file_only_in_base", "compat/tokenizer.json") == "notice"
    assert not _warn_kinds(rep) and _exit(tmp_path, b, d) == 0


def test_single_subfolder_real_differences_are_reported(tmp_path):
    b = _base(tmp_path, ["compat"])
    d = _deriv(tmp_path, template=OTHER, tokens=["<s>", "</s>", "b", "a", "ab"])
    rep = _run(b, d)
    assert _cmp(rep)["tokens"]["token_at_id_changed"]["count"] == 2
    assert "gguf_chat_template_differs_from_hf" in _warn_kinds(rep)
    assert any(f["path"].endswith(":tokenizer.ggml.tokens") for f in _f(rep) if f["level"] == "warning")
    assert _exit(tmp_path, b, d) == 1


# --------------------------------------------------------------------------- 比べられない

def _assert_not_compared(rep, reason):
    c = _cmp(rep)
    t = _f(rep, TNC)
    assert len(t) == 1 and t[0]["level"] == "warning" and t[0]["detail"]["reason"] == reason
    assert t[0]["path"] == "m.gguf:tokenizer.ggml.tokens"
    assert c["metadata_compared"] is False and "tokens" in c["not_compared"] and c["tokens"]["reason"] == reason
    assert len(_rows(rep, TNC)) == 1
    assert _lvl(rep, "file_only_in_base", "README.md") in ("warning", "info")
    lowered = [f for f in _f(rep) if f["kind"].startswith("file_only_in_")
               and f["detail"].get("reason") == "gguf_distribution"]
    assert lowered == []
    assert _lvl(rep, "file_only_in_deriv", "m.gguf") == "warning"
    dist = rep["results"]["gguf_distribution"]
    assert dist["applied"] is False and dist["reason"] == "vocabulary_not_compared"
    n = _f(rep, WNC)[0]["detail"]
    assert "vocabulary" in n["note"].split("not compared with the base:")[1]
    assert "vocabulary" not in n["note"].split("not compared with the base:")[0]
    assert n["reason"] == "metadata_partly_compared"
    return t[0]["detail"]


def test_two_subfolders_are_not_compared(tmp_path):
    b, d = _base(tmp_path, ["x", "y"]), _deriv(tmp_path)
    rep = _run(b, d)
    det = _assert_not_compared(rep, "multiple_candidates")
    assert det["candidates"] == ["x/tokenizer.json", "y/tokenizer.json"] and det["n_candidates"] == 2
    ct = _f(rep, CNC)
    assert len(ct) == 1 and ct[0]["level"] == "warning" and len(_rows(rep, CNC)) == 1
    assert "chat_template" in _cmp(rep)["not_compared"] and not _f(rep, SUB)
    assert not _f(rep, "gguf_chat_template_differs_from_hf")
    assert _exit(tmp_path, b, d) == 1


def test_no_tokenizer_json_is_not_compared(tmp_path):
    b, d = tmp_path / "b", _deriv(tmp_path)
    _hf_base(str(b), template=TEMPLATE)
    os.remove(b / "tokenizer.json")
    det = _assert_not_compared(_run(b, d), "no_tokenizer_json")
    assert "tokenizer_config.json" in det["base_tokenizer_files"]


@pytest.mark.parametrize("text, reason", [("{broken", "unreadable"),
                                          (json.dumps({"model": {"type": "BPE", "vocab": {}, "merges": []}}),
                                           "empty_vocabulary")])
def test_unusable_tokenizer_json_is_not_compared(tmp_path, text, reason):
    b, d = tmp_path / "b", _deriv(tmp_path)
    _hf_base(str(b), template=TEMPLATE)
    (b / "tokenizer.json").write_text(text)
    assert _assert_not_compared(_run(b, d), reason)["tokenizer"] == "tokenizer.json"


def test_base_without_any_tokenizer_file(tmp_path):
    b, d = _base(tmp_path), _deriv(tmp_path)
    rep = _run(b, d)
    assert len(_f(rep, TNC)) == 1 and len(_rows(rep, TNC)) == 1
    assert not [f for f in _f(rep) if f["detail"].get("reason") == "gguf_distribution"]
    assert _exit(tmp_path, b, d) == 1


def test_single_gguf_file_against_folder(tmp_path):
    b, d = _base(tmp_path, ["x", "y"]), _deriv(tmp_path)
    rep = F.run_files_gguf(str(b), str(d / "m.gguf"))
    json_schema.validate_report(rep)
    assert [f["level"] for f in _f(rep, TNC)] == ["warning"] and len(_rows(rep, TNC)) == 1


# --------------------------------------------------------------------------- テンプレートだけ

def test_template_ambiguous_but_vocabulary_compared(tmp_path):
    b, d = tmp_path / "b", _deriv(tmp_path)
    _hf_base(str(b))                                     # 直下の語彙はあり、テンプレートは無い
    for s in ("x", "y"):
        (b / s).mkdir()
        (b / s / "chat_template.jinja").write_text(TEMPLATE)
    rep = _run(b, d)
    c = _cmp(rep)
    assert c["metadata_compared"] is True and c["not_compared"] == ["chat_template"]
    assert len(_f(rep, CNC)) == 1 and not _f(rep, TNC)
    # テンプレートのファイルは下げず、ほかは下げる
    assert _lvl(rep, "file_only_in_base", "x/chat_template.jinja") == "warning"
    assert _lvl(rep, "file_only_in_base", "tokenizer.json") == "notice"
    note = _f(rep, WNC)[0]["detail"]["note"]
    assert "metadata (vocabulary, config values)" in note and note.endswith("not compared with the base: chat template")


def test_template_next_to_the_used_tokenizer_comes_first(tmp_path):
    b, d = _base(tmp_path, ["compat"]), _deriv(tmp_path)
    (b / "extra").mkdir()
    (b / "extra" / "chat_template.jinja").write_text(OTHER)
    rep = _run(b, d)
    assert not _f(rep, CNC) and not _f(rep, "gguf_chat_template_differs_from_hf")
    assert "compat/" in json.dumps(_f(rep, SUB)[0]["detail"]["chat_template"])


def test_base_without_template_gets_a_row(tmp_path):
    b, d = tmp_path / "b", _deriv(tmp_path)
    _hf_base(str(b))
    rep = _run(b, d)
    assert _cmp(rep)["metadata_compared"] is True and _cmp(rep)["not_compared"] == ["chat_template"]
    assert len(_rows(rep, CNC)) == 1 and not _f(rep, CNC)
    assert "gguf_chat_template_differs_from_hf" in _warn_kinds(rep)


def test_config_only_comparison_does_not_lower(tmp_path):
    """tokenizer を持たない言語モデルの GGUF だけのとき (設定値は比べた) は、有無の所見を下げない。"""
    b, d = tmp_path / "b", tmp_path / "d"
    _hf_base(str(b))
    d.mkdir()
    write_gguf(str(d / "m.gguf"), [f32_tensor("blk.0.w", 8)], strings={"general.architecture": "llama"},
               kv=[("general.name", STRING, "m"), ("llama.block_count", 4, 1)])
    rep = _run(b, d)
    assert _f(rep, "gguf_no_tokenizer_not_compared") and not _f(rep, TNC)
    assert _lvl(rep, "file_only_in_base", "tokenizer.json") == "warning"
