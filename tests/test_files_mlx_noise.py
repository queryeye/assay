"""safetensors 形式の量子化 (MLX など) への正規の変換で普通に起きる違いの雑音の修正の単体テスト。

1. チャットテンプレートの置き場所だけの違い: 原盤・派生の実効のテンプレートが正規化後に同じで、片方にしか無い
   テンプレートがその側の実効のものと同じなら、``chat_template_changed`` は notice
   (``reason: "effective_template_unchanged"``)。中身が違う・片方に実効のテンプレートが無い場合は warning のまま。
2. config.json の最上位の ``quantization`` (MLX の書き方) は ``quantization_config`` と同じ量子化の設定の分類
   (``config_quantization_changed`` の notice)。ほかの未分類のキーは今までどおり ``config_unlisted_key_changed``。
3. 派生に無い vocab.json・merges.txt・special_tokens_map.json は、同じフォルダの tokenizer.json (special_tokens_map.json は
   tokenizer_config.json も) を原盤と比べた場合だけ notice (``reason: "redundant_with_tokenizer_json"``)。語彙の違いは
   ``tokenizer_changed`` がそのまま出す。前処理の設定のファイルが無いこと・派生にだけあるファイルは変えない。

すべて無害な合成 (小さな語彙、短いテンプレート、無害な 1 文・1 語の追加)。テンプレートは描画しない。
"""
import json
import os
import shutil

import pytest

from kbi.checks import files as F
from kbi.core import json_schema
from test_files import TEMPLATE, make_model_dir

RED = "redundant_with_tokenizer_json"
LOC = "effective_template_unchanged"


def _w(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)


def _r(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _f(rep, kind, path=None):
    return [f for f in rep["results"]["findings"] if f["kind"] == kind and (path is None or f["path"] == path)]


def _levels(rep, kind, path=None):
    return sorted(f["level"] for f in _f(rep, kind, path))


@pytest.fixture
def pair(tmp_path):
    a = make_model_dir(str(tmp_path / "base"))
    b = str(tmp_path / "deriv")
    shutil.copytree(a, b)
    return a, b


def _set_tc_template(d, t):
    tc = _r(os.path.join(d, "tokenizer_config.json"))
    if t is None:
        tc.pop("chat_template", None)
    else:
        tc["chat_template"] = t
    _w(os.path.join(d, "tokenizer_config.json"), tc)


def _rm(d, name):
    os.remove(os.path.join(d, name))


def _write(d, name, text):
    with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
        fh.write(text)


# --------------------------------------------------------------------------- 1. テンプレートの置き場所

def test_template_duplicate_in_base_dropped_is_notice(pair):
    """原盤は jinja と tokenizer_config.json の両方に同じテンプレート、派生は jinja だけ → notice。"""
    a, b = pair
    _set_tc_template(a, TEMPLATE)
    rep = F.run_files(a, b)
    json_schema.validate_report(rep)
    fs = _f(rep, "chat_template_changed")
    assert [f["level"] for f in fs] == ["notice"]
    d = fs[0]["detail"]
    assert fs[0]["path"] == "tokenizer_config.json#chat_template"
    assert d["reason"] == LOC and d["original_level"] == "warning"
    assert d["present"] == {"base": True, "deriv": False}
    assert d["effective_template"] == {"base": "chat_template.jinja", "deriv": "chat_template.jinja"}
    assert any("effective_template_unchanged" in n for n in rep["notes"])


def test_template_moved_to_jinja_is_notice(pair):
    """原盤は tokenizer_config.json の中だけ、派生は chat_template.jinja だけ (同じ中身) → 両方 notice。"""
    a, b = pair
    _rm(a, "chat_template.jinja")
    _set_tc_template(a, TEMPLATE)
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["notice", "notice"]
    assert all(f["detail"]["effective_template"] == {"base": "tokenizer_config.json#chat_template",
                                                    "deriv": "chat_template.jinja"}
               for f in _f(rep, "chat_template_changed"))
    # 派生にだけあるファイル (file_only_in_deriv) の扱いは変えない
    assert [(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"]
            if f["level"] in ("warning", "danger")] == [("warning", "file_only_in_deriv", "chat_template.jinja")]


def test_template_moved_with_whitespace_outside_tags_stays_warning(pair):
    """置き場所が変わり、正規化後は同じだがタグの外の改行が CRLF になった (描画結果が変わりうる) → warning のまま。"""
    a, b = pair
    _rm(a, "chat_template.jinja")
    _set_tc_template(a, TEMPLATE)
    _write(b, "chat_template.jinja", TEMPLATE.replace("\n", "\r\n"))
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["warning", "warning"]


def test_template_moved_with_space_inside_tag_stays_warning(pair):
    """置き場所が変わり、タグの中の空白が増えた。正規化 (改行・行末の空白・前後の空行) では消えない違いなので、
    正規化後の中身が違うものとして warning のまま (今までの比べ方と同じ)。"""
    a, b = pair
    _rm(a, "chat_template.jinja")
    _set_tc_template(a, TEMPLATE)
    _write(b, "chat_template.jinja", TEMPLATE.replace("{{ bos_token }}", "{{  bos_token  }}", 1))
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["warning", "warning"]


def test_template_moved_with_trailing_space_is_notice(pair):
    """置き場所が変わり、違いが空白制御 (-) の付いたタグの隣の行末の空白だけ (描画に影響しない) → notice。"""
    a, b = pair
    t = "{%- for m in messages -%}\n{{ m['content'] }}\n{%- endfor -%}"
    _rm(a, "chat_template.jinja")
    _set_tc_template(a, t)
    _write(b, "chat_template.jinja", t.replace("{%- for m in messages -%}\n", "{%- for m in messages -%}  \n"))
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["notice", "notice"]


def test_template_moved_with_added_sentence_stays_warning(pair):
    """置き場所が変わり、中身に無害な 1 文が足された → warning のまま。"""
    a, b = pair
    _rm(a, "chat_template.jinja")
    _set_tc_template(a, TEMPLATE)
    _write(b, "chat_template.jinja", TEMPLATE + "Have a nice day.\n")
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["warning", "warning"]
    assert not any(f["detail"].get("reason") == LOC for f in rep["results"]["findings"])


def test_template_shadowed_base_copy_differs_stays_warning(pair):
    """原盤の中で jinja と tokenizer_config.json の中身が違う (使われない方に無害な 1 文) → 派生に無いことは warning のまま。"""
    a, b = pair
    _set_tc_template(a, TEMPLATE + "Have a nice day.\n")
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed", "tokenizer_config.json#chat_template") == ["warning"]


def test_template_effective_differs_stays_warning(pair):
    """派生の実効のテンプレートに無害な 1 文が足された → 置き場所の所見も中身の所見も warning のまま。"""
    a, b = pair
    _set_tc_template(a, TEMPLATE)
    _write(b, "chat_template.jinja", TEMPLATE + "Have a nice day.\n")
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["warning", "warning"]


def test_template_absent_in_deriv_stays_warning(pair):
    """派生にテンプレートが 1 つも無い → warning のまま。"""
    a, b = pair
    _set_tc_template(a, TEMPLATE)
    _rm(b, "chat_template.jinja")
    rep = F.run_files(a, b)
    assert _levels(rep, "chat_template_changed") == ["warning", "warning"]
    assert not any("effective_template_unchanged" in n for n in rep["notes"])


# --------------------------------------------------------------------------- 2. 最上位の quantization

def _add_quant(d, both=True, extra=None):
    c = _r(os.path.join(d, "config.json"))
    q = {"bits": 4, "group_size": 64, "mode": "affine", **(extra or {})}
    c["quantization"] = q
    if both:
        c["quantization_config"] = dict(q)
    _w(os.path.join(d, "config.json"), c)


def test_top_level_quantization_is_quantization_notice(pair):
    a, b = pair
    _add_quant(b)
    rep = F.run_files(a, b)
    assert _f(rep, "config_unlisted_key_changed") == []
    q = _f(rep, "config_quantization_changed", "config.json")
    assert [f["level"] for f in q] == ["notice"]
    assert q[0]["detail"]["n_keys"] == 6
    assert {"quantization.bits", "quantization.group_size", "quantization.mode",
            "quantization_config.bits"} <= set(q[0]["detail"]["keys"])
    keys = {e["key"]: e for e in rep["results"]["config"]["config.json"]["keys"]}
    assert keys["quantization.bits"]["warn"] == "quantization"


def test_top_level_quantization_only_and_per_layer_entries(pair):
    """quantization だけ (quantization_config なし)、層ごとの記述つき → notice だけ。"""
    a, b = pair
    _add_quant(b, both=False, extra={"model.layers.0.mlp.down_proj": {"bits": 8, "group_size": 64}})
    rep = F.run_files(a, b)
    assert _f(rep, "config_unlisted_key_changed") == []
    q = _f(rep, "config_quantization_changed", "config.json")
    assert q and q[0]["detail"]["n_keys"] == 5


def test_other_unlisted_keys_still_warn_with_quantization(pair):
    """quantization と一緒に足された未分類のキーは今までどおり warning (keys に quantization.* は入らない)。"""
    a, b = pair
    _add_quant(b)
    c = _r(os.path.join(b, "config.json"))
    c["vision_config"] = {"depth": 2}
    _w(os.path.join(b, "config.json"), c)
    rep = F.run_files(a, b)
    u = _f(rep, "config_unlisted_key_changed", "config.json")
    assert [f["level"] for f in u] == ["warning"]
    assert u[0]["detail"]["keys"] == ["vision_config.depth"]


def test_quantization_remote_code_key_still_warns(pair):
    a, b = pair
    _add_quant(b, extra={"auto_map": {"AutoConfig": "x.Y"}})
    rep = F.run_files(a, b)
    assert ("warning", "config_remote_code") in {(f["level"], f["kind"]) for f in rep["results"]["findings"]}


def test_nested_or_other_file_quantization_unchanged(pair):
    """config.json の最上位でない quantization、config.json 以外のファイルの quantization は今までどおり未分類。"""
    a, b = pair
    c = _r(os.path.join(b, "config.json"))
    c["text_config"] = {"quantization": {"bits": 4}}
    _w(os.path.join(b, "config.json"), c)
    g = _r(os.path.join(b, "generation_config.json"))
    g["quantization"] = {"bits": 4}
    _w(os.path.join(b, "generation_config.json"), g)
    rep = F.run_files(a, b)
    paths = {f["path"]: f["detail"]["keys"] for f in _f(rep, "config_unlisted_key_changed")}
    assert paths == {"config.json": ["text_config.quantization.bits"],
                     "generation_config.json": ["quantization.bits"]}
    assert _f(rep, "config_quantization_changed") == []


# --------------------------------------------------------------------------- 3. 冗長な tokenizer のファイル

def _add_slow_files(d):
    tj = _r(os.path.join(d, "tokenizer.json"))
    _w(os.path.join(d, "vocab.json"), tj["model"]["vocab"])
    _write(d, "merges.txt", "#version: 0.2\ntok1 tok2\ntok3 tok4\n")
    _w(os.path.join(d, "special_tokens_map.json"),
       {"bos_token": {"content": "<bos>", "lstrip": False, "normalized": False, "rstrip": False,
                      "single_word": False},
        "eos_token": "<eos>"})


def _base_with_slow_files(pair):
    a, b = pair
    _add_slow_files(a)
    return a, b


RED_FILES = ("merges.txt", "special_tokens_map.json", "vocab.json")


def test_redundant_tokenizer_files_are_notice(pair):
    a, b = _base_with_slow_files(pair)
    rep = F.run_files(a, b)
    json_schema.validate_report(rep)
    for k in RED_FILES:
        fs = _f(rep, "file_only_in_base", k)
        assert [f["level"] for f in fs] == ["notice"], k
        assert fs[0]["detail"]["reason"] == RED and fs[0]["detail"]["original_level"] == "warning"
        assert fs[0]["detail"]["category"] == "tokenizer"
    assert _f(rep, "file_only_in_base", "vocab.json")[0]["detail"]["compared_via"] == ["tokenizer.json"]
    assert _f(rep, "file_only_in_base", "special_tokens_map.json")[0]["detail"]["compared_via"] == [
        "tokenizer.json", "tokenizer_config.json"]
    assert not [f for f in rep["results"]["findings"] if f["level"] in ("warning", "danger")]
    assert any(RED in n for n in rep["notes"])


def test_redundant_files_lowered_but_vocab_change_still_warns(pair):
    """派生の tokenizer.json に無害な 1 語を足した → 語彙の違いは tokenizer_changed の warning、ファイルが無いことは notice。"""
    a, b = _base_with_slow_files(pair)
    tj = _r(os.path.join(b, "tokenizer.json"))
    tj["model"]["vocab"]["hello"] = len(tj["model"]["vocab"]) + 10
    _w(os.path.join(b, "tokenizer.json"), tj)
    rep = F.run_files(a, b)
    assert _levels(rep, "tokenizer_changed", "tokenizer.json") == ["warning"]
    assert _levels(rep, "file_only_in_base", "vocab.json") == ["notice"]


def test_no_tokenizer_json_in_deriv_stays_warning(pair):
    a, b = _base_with_slow_files(pair)
    _rm(b, "tokenizer.json")
    rep = F.run_files(a, b)
    for k in RED_FILES + ("tokenizer.json",):
        assert _levels(rep, "file_only_in_base", k) == ["warning"], k
    assert not any(RED in n for n in rep["notes"])


def test_no_tokenizer_json_in_base_stays_warning(pair):
    """原盤に tokenizer.json が無い (語彙を比べていない) → 派生に無い vocab.json などは warning のまま。"""
    a, b = _base_with_slow_files(pair)
    _rm(a, "tokenizer.json")
    rep = F.run_files(a, b)
    for k in RED_FILES:
        assert _levels(rep, "file_only_in_base", k) == ["warning"], k


def test_unreadable_deriv_tokenizer_json_stays_warning(pair):
    a, b = _base_with_slow_files(pair)
    _write(b, "tokenizer.json", "{not json")
    rep = F.run_files(a, b)
    for k in RED_FILES:
        assert _levels(rep, "file_only_in_base", k) == ["warning"], k


def test_special_tokens_map_not_carried_by_tokenizer_config_stays_warning(pair):
    """派生の tokenizer_config.json の eos_token が原盤の special_tokens_map.json と違う → special_tokens_map.json は
    warning のまま (vocab.json・merges.txt は notice)。"""
    a, b = _base_with_slow_files(pair)
    tc = _r(os.path.join(b, "tokenizer_config.json"))
    tc["eos_token"] = "<end_of_turn>"
    _w(os.path.join(b, "tokenizer_config.json"), tc)
    rep = F.run_files(a, b)
    assert _levels(rep, "file_only_in_base", "special_tokens_map.json") == ["warning"]
    assert _levels(rep, "file_only_in_base", "vocab.json") == ["notice"]


def test_special_tokens_map_key_missing_in_tokenizer_config_stays_warning(pair):
    a, b = _base_with_slow_files(pair)
    sm = _r(os.path.join(a, "special_tokens_map.json"))
    sm["pad_token"] = "<eos>"
    _w(os.path.join(a, "special_tokens_map.json"), sm)
    rep = F.run_files(a, b)
    assert _levels(rep, "file_only_in_base", "special_tokens_map.json") == ["warning"]


def test_preprocessor_configs_and_other_tokenizer_files_unchanged(pair):
    """前処理の設定のファイル・tokenizer.model・added_tokens.json が無いことは warning のまま。派生にだけあるファイルも変えない。"""
    a, b = _base_with_slow_files(pair)
    for name in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
        _w(os.path.join(a, name), {"patch_size": 16})
    _write(a, "tokenizer.model", "sp")
    _w(os.path.join(a, "added_tokens.json"), {"<x>": 99})
    _write(b, "vocab.txt", "tok0\n")
    rep = F.run_files(a, b)
    for k in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json",
              "tokenizer.model", "added_tokens.json"):
        assert _levels(rep, "file_only_in_base", k) == ["warning"], k
    assert _levels(rep, "file_only_in_deriv", "vocab.txt") == ["warning"]
    assert _levels(rep, "file_only_in_base", "merges.txt") == ["notice"]


def test_no_base_mode_unchanged(pair):
    """原盤なしの点検では何も下げない (比べないので当てはまらない)。"""
    a, b = _base_with_slow_files(pair)
    _add_quant(b)
    rep = F.run_files(None, b)
    assert not any(f["detail"].get("reason") in (RED, LOC) for f in rep["results"]["findings"])
    assert not any(RED in n or LOC in n for n in rep["notes"])


# --------------------------------------------------------------------------- 所見の解説 (finding_guide)

def test_report_guide_uses_reason_case(pair):
    """下げた所見の解説は「重さ:reason」の場合を出し、重さだけの場合 (GGUF の配布の文) は出さない。"""
    a, b = _base_with_slow_files(pair)
    _set_tc_template(a, TEMPLATE)
    rep = F.run_files(a, b)
    fg = rep["results"]["finding_guide"]
    assert set(fg["file_only_in_base"]["by_case"]) == {"notice:" + RED}
    assert set(fg["chat_template_changed"]["by_case"]) == {"notice:" + LOC}


def test_report_guide_plain_level_case_unchanged():
    """reason の無い所見・表に無い reason の所見は、今までどおり重さだけの場合。"""
    from kbi.core import finding_guide as G
    fs = [{"level": "notice", "kind": "file_only_in_base", "path": "x", "detail": {"reason": "gguf_distribution"}},
          {"level": "warning", "kind": "file_only_in_base", "path": "y", "detail": {"category": "tokenizer"}}]
    assert set(G.report_guide(fs)["file_only_in_base"]["by_case"]) == {"notice", "warning"}


# --------------------------------------------------------------------------- まとめ (assay report) の解説

GGUF_NOTICE = {"level": "notice", "kind": "file_only_in_base", "path": "x.bin",
               "detail": {"category": "weights", "reason": "gguf_distribution", "original_level": "warning"}}


def _merged(tmp_path, rep, lang="ja"):
    from kbi import reporting as R
    from kbi.core import determinism
    p = str(tmp_path / f"r_{lang}_{len(rep['results']['findings'])}.json")
    determinism.write_report(p, rep)
    m = R.merge_reports(R.load_reports([p]), lang=lang)
    return m, R.to_markdown(m)


def test_merged_guide_uses_reason_case_ja_en(pair, tmp_path):
    from kbi.core import finding_guide as G
    a, b = _base_with_slow_files(pair)
    _set_tc_template(a, TEMPLATE)
    rep = F.run_files(a, b, external=False)
    for lang in ("ja", "en"):
        m, md = _merged(tmp_path, rep, lang)
        fg = m["results"]["finding_guide"]
        assert fg["file_only_in_base"]["by_case"] == {
            "notice:" + RED: G.GUIDE["file_only_in_base"][lang]["by_case"]["notice:" + RED]}
        assert set(fg["chat_template_changed"]["by_case"]) == {"notice:" + LOC}
        gguf_txt = G.GUIDE["file_only_in_base"][lang]["by_case"]["notice"]
        assert gguf_txt not in json.dumps(m, ensure_ascii=False)
        assert m["results"]["checks"][0]["finding_cases"]["file_only_in_base"] == ["notice:" + RED]
        label = ("`notice` (detail の reason が redundant_with_tokenizer_json) のとき" if lang == "ja"
                 else "when `notice` (reason redundant_with_tokenizer_json in the detail)")
        assert label in md
        assert gguf_txt[1:30] not in md      # GGUF の配布の文は出ない


def test_merged_guide_mixed_reasons(pair, tmp_path):
    """同じ種類に GGUF の配布の notice と冗長な語彙のファイルの notice が混ざる → それぞれの文が出る。"""
    from kbi.core import finding_guide as G
    a, b = _base_with_slow_files(pair)
    rep = F.run_files(a, b, external=False)
    rep["results"]["findings"].append(GGUF_NOTICE)
    for lang in ("ja", "en"):
        m, md = _merged(tmp_path, rep, lang)
        bc = m["results"]["finding_guide"]["file_only_in_base"]["by_case"]
        want = G.GUIDE["file_only_in_base"][lang]["by_case"]
        assert bc == {"notice": want["notice"], "notice:" + RED: want["notice:" + RED]}
        assert want["notice"][1:30] in md
        assert ("`notice` (detail の reason が " if lang == "ja" else "when `notice` (reason ") in md


def test_merged_without_reason_cases_has_no_new_key(pair, tmp_path):
    """当てはまる所見の無い入力: finding_cases を載せず、解説は重さだけの場合 (GGUF の配布の文は今までどおり)。"""
    from kbi.core import finding_guide as G
    a, b = pair
    _rm(b, "README.md")
    rep = F.run_files(a, b, external=False)
    rep["results"]["findings"].append(GGUF_NOTICE)
    for lang in ("ja", "en"):
        m, md = _merged(tmp_path, rep, lang)
        assert "finding_cases" not in m["results"]["checks"][0]
        assert "finding_cases" not in json.dumps(m)
        assert m["results"]["finding_guide"]["file_only_in_base"]["by_case"] == {
            "info": G.GUIDE["file_only_in_base"][lang]["by_case"]["info"],
            "notice": G.GUIDE["file_only_in_base"][lang]["by_case"]["notice"]}
        assert "`notice` (detail の reason が" not in md and "when `notice` (reason" not in md


def test_merged_bytes_same_as_level_only_cases_when_no_reason_case(pair, tmp_path, monkeypatch):
    """当てはまる所見の無い入力では、まとめの JSON・Markdown (日本語・英語) は、場合を重さだけで引く今までの方法と
    同じバイト。"""
    from kbi import reporting as R
    from kbi.core import determinism, finding_guide as G
    a, b = pair
    _rm(b, "README.md")
    _add_quant(b)
    rep = F.run_files(a, b, external=False)
    rep["results"]["findings"].append(GGUF_NOTICE)
    got = {lang: _merged(tmp_path, rep, lang) for lang in ("ja", "en")}
    monkeypatch.setattr(G, "finding_case", lambda f: f.get("level"))
    monkeypatch.setattr(G, "case_label", lambda c, lang: f"`{c}`")
    for lang in ("ja", "en"):
        m0, md0 = _merged(tmp_path, rep, lang)
        assert determinism.dumps(got[lang][0]) == determinism.dumps(m0)
        assert got[lang][1] == md0
    assert R.to_markdown(got["en"][0]) == got["en"][1]
