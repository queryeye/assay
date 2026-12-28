"""宣言の誤りの文 (日本語と英語) と、測る値がとりえない範囲の値の拒否。"""
import ast
import inspect
import json
import os
import re

import pytest

import kbi
from kbi import cli
from kbi.core import declare as D
from kbi.core import declare_sections as DS

JA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
TOP = {"kbi_declaration": "0.1"}
SHA = "a" * 64


def _err(tmp_path, capsys, text, lang, name="d.json"):
    """CLI で宣言を読ませたときの画面 (終了コードは 2)。"""
    p = tmp_path / name
    p.write_bytes(text if isinstance(text, bytes) else text.encode("utf-8"))
    (tmp_path / "B").mkdir(exist_ok=True)
    rc = cli.main(["--lang", lang, "shape", str(tmp_path / "B"), str(tmp_path / "B"), "--decl", str(p),
                   "-o", str(tmp_path / "o.json")])
    assert rc == 2 and not (tmp_path / "o.json").exists()
    return capsys.readouterr().err


# 誤りの種類ごとに 1 つ: (宣言の本文か dict, 英語の画面に出る文の一部, 日本語の画面に出る文の一部)
CASES = {
    "unknown top": ({**TOP, "quantstatik": {}}, "unknown keys: ['quantstatik']", "知らない項目がある: ['quantstatik']"),
    "unknown in section": ({**TOP, "behavior": {"max_kl": 1}}, "unknown keys in behavior: ['max_kl']",
                           "behavior に知らない項目がある: ['max_kl']"),
    "type": ({**TOP, "behavior": {"max_kl_mean": "0.2"}}, "must be a finite real number (got str: '0.2')",
             "有限の数を書く (書かれているのは文字列: '0.2')"),
    "bool": ({**TOP, "quantstatic": {"allow_unmatched": 1}}, "must be true or false", "true か false"),
    "null": ({**TOP, "name": None}, "must be a string (got NoneType: None)", "文字列を書く (書かれているのは null: None)"),
    "section type": ({**TOP, "lens": []}, "lens must be an object", "lens はオブジェクト"),
    "not an object": ("[1]", "declaration must be an object", "宣言の全体は JSON のオブジェクト"),
    "version": ({"kbi_declaration": "9"}, "must be the string '0.1'", "文字列 '0.1' を書く"),
    "range order": ({**TOP, "quantstatic": {"step_ratio_range": [2, 1]}}, "lo <= hi", "下限 <= 上限 の順"),
    "impossible": ({**TOP, "quantstatic": {"max_tensor_rel_error": -0.1}}, "must be >= 0", "0 以上の数を書く"),
    "duplicate": ('{"kbi_declaration": "0.1", "name": "a", "name": "b"}', "duplicate key in declaration: 'name'",
                  "同じ項目が 2 回書かれている: 'name'"),
    "syntax": ('{"kbi_declaration": "0.1",\n "name" "a"}', "declaration is not valid JSON: Expecting ':' delimiter",
               "項目の名前の後に ':' が無い (2 行目の 9 文字目)"),
    "empty": ("", "not valid JSON", "値があるはずの所に値が無い"),
    "nan": ('{"kbi_declaration": "0.1", "behavior": {"max_kl_mean": NaN}}', "non-finite number NaN", "有限でない数 NaN"),
    "deep": ("[" * 200000, "nested too deeply", "入れ子が深すぎて読めない"),
    "utf-8": (b'{"name": "\xff"}', "'utf-8' codec can't decode", "UTF-8 の文字として読めない (11 バイト目)"),
    "provenance": ({**TOP, "provenance": "me"}, "provenance must be one of", "のどれかを書く"),
    "no source": ({**TOP, "provenance": "independent"}, "requires provenance_source", "provenance_source"),
    "bad source": ({**TOP, "provenance": "independent", "provenance_source": "a card"}, "must be an http(s) URL",
                   "http(s) の URL"),
    "merge pair": ({**TOP, "merge": {"method": "slerp", "coef_abs_tol": 0.1}}, "needs merge.t", "merge.t が要る"),
    "lens group": ({**TOP, "lens": {"target_group": "g"}}, "is not defined in lens.groups", "lens.groups に無い"),
}


@pytest.mark.parametrize("name", CASES)
def test_each_kind_of_error_in_both_languages(tmp_path, capsys, name):
    d, en, ja = CASES[name]
    text = d if isinstance(d, (str, bytes)) else json.dumps(d)
    e = _err(tmp_path, capsys, text, "en")
    assert en in e and not JA.search(e.replace(str(tmp_path), ""))
    j = _err(tmp_path, capsys, text, "ja")
    assert ja in j and j.startswith("kbi: 宣言ファイル")
    if en not in ("must be the string '0.1'",):
        assert en not in j


YAML_CASES = {
    "syntax": ('name: "a', "cannot be read as YAML (ScannerError) (line 1, column 9)", "YAML として読めない (ScannerError) (1 行 9 文字目)"),
    "structure": ("a: 1\n b: 2\n", "cannot be read as YAML (ScannerError) (line 2, column 3)", "(2 行 3 文字目)"),
    "flow": ("a: [1, 2\nb: 3\n", "cannot be read as YAML (ParserError)", "YAML として読めない (ParserError)"),
    "unknown tag": ("a: !!python/object:os.x {}\n", "cannot be read as YAML (ConstructorError)", "(ConstructorError)"),
    "two documents": ("a: 1\n---\nb: 2\n", "cannot be read as YAML (ComposerError)", "(ComposerError)"),
    "list as a key": ("? [a]\n: 1\n", "cannot be read as YAML (TypeError: ", "YAML として読めない (TypeError: "),
    "not a bool": ("a: !!bool x\n", "cannot be read as YAML (KeyError: ", "YAML として読めない (KeyError: "),
    "bad timestamp": ("name: !!timestamp x\n", "cannot be read as YAML (AttributeError: ", "YAML として読めない (AttributeError: "),
    "bad date": ("name: 2026-13-45\n", "cannot be read as YAML (ValueError: month must be in 1..12)",
                 "YAML として読めない (ValueError: month must be in 1..12)"),
    "control": (b"name: \x01\n", "cannot be read as YAML (ReaderError)", "YAML として読めない (ReaderError)"),
    "utf-8": (b"name: \xff\n", "'utf-8' codec can't decode", "UTF-8 の文字として読めない (7 バイト目)"),
    "duplicate": ("name: a\nname: b\n", "duplicate key in declaration: 'name'", "同じ項目が 2 回書かれている: 'name'"),
}


@pytest.mark.parametrize("name", YAML_CASES)
def test_yaml_errors_are_usage_errors_in_both_languages(tmp_path, capsys, name):
    """YAML の構文の誤りも、JSON と同じく宣言の誤り (終了コード 2)。"""
    pytest.importorskip("yaml")
    text, en, ja = YAML_CASES[name]
    e = _err(tmp_path, capsys, text, "en", "d.yaml")
    assert en in e and not JA.search(e.replace(str(tmp_path), "")) and "Traceback" not in e
    assert ja in _err(tmp_path, capsys, text, "ja", "d.yaml")


def test_error_without_translation_is_shown_in_english(tmp_path, capsys, monkeypatch):
    def validate(d):
        raise D.DeclarationError("some new error")
    monkeypatch.setattr(D, "validate", validate)
    assert "宣言ファイルの誤り: some new error" in _err(tmp_path, capsys, "{}", "ja")
    # 値の型の検査が、英語の文だけを渡したとき
    monkeypatch.undo()
    monkeypatch.setitem(D._VALUE_TYPES, "sha256hex", lambda p, v, bad: bad("new rule"))
    d = {**TOP, "merge": {"method": "linear", "base": {"fingerprint": SHA}}}
    assert "new rule (got str" in _err(tmp_path, capsys, json.dumps(d), "ja")


def _raises_without_ja(src: str) -> list:
    """``DeclarationError(…)`` と ``bad(…)`` の呼び出しのうち、日本語の文 (2 つ目の引数) の無いもの [(行, 文)]。
    1 つ目の文がもともと日本語のものは除く。"""
    out = []
    for n in ast.walk(ast.parse(src)):
        if not isinstance(n, ast.Call):
            continue
        f = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
        if f not in ("DeclarationError", "bad"):
            continue
        first = ast.unparse(n.args[0]) if n.args else ""
        if len(n.args) + len(n.keywords) < 2 and not JA.search(first):
            out.append((n.lineno, first))
    return out


def test_every_declaration_error_has_japanese():
    """宣言の誤りを足すときは、日本語の文も書く (書き忘れをここで見つける)。"""
    root, n = os.path.dirname(inspect.getfile(kbi)), 0
    for d, _, files in os.walk(root):
        for f in sorted(files):
            if f.endswith(".py"):
                with open(os.path.join(d, f), encoding="utf-8") as fh:
                    src = fh.read()
                if "DeclarationError(" in src:
                    n += 1
                    assert _raises_without_ja(src) == [], f
    assert n >= 2
    assert _raises_without_ja("raise DeclarationError('x')\nbad('y')\nbad('y', 'や')") == [(1, "'x'"), (2, "'y'")]


# --------------------------------------------------------------------------- とりえない範囲

SPECS = {**D._SECTION_SPECS}


def _wrap(key, v):
    """1 つの規則だけの宣言 (merge は方法も要る)。"""
    sec, k = key.split(".")
    extra = {}
    if sec == "merge":
        extra = {"method": "ties"} if k in DS.MERGE_ELEMENTWISE_RULES else \
            {"method": "linear", "sources": [{"weight": 1.0}]}
    if sec == "lens" and k in DS.LENS_NEEDS_TOPK:
        extra = {"topk": 10}
    return {**TOP, sec: {**extra, k: v}}


@pytest.mark.parametrize("key", sorted(D.IMPOSSIBLE))
def test_limits_that_can_never_be_met_are_errors(key):
    kind, b = D.IMPOSSIBLE[key]
    t = SPECS[key.split(".")[0]][key.split(".")[1]]
    count = t in ("count", "count_or_type", "posint")
    ranged = "range" in str(t)
    edge, out = (b, b - (1 if count else 1e-6)) if kind == "ge" else (b, b + 1e-6)

    def val(x):
        return [x - 1, x] if ranged else x
    D.validate(_wrap(key, val(edge)))                    # 境界ちょうどは受け取る
    with pytest.raises(D.DeclarationError) as ei:
        D.validate(_wrap(key, val(out)))
    assert key in str(ei.value) and key in ei.value.ja and JA.search(ei.value.ja)
    if str(t).endswith("_or_type"):
        D.validate(_wrap(key, {"Q8_0": val(edge), "Q6_K": val(edge)}))
        with pytest.raises(D.DeclarationError, match=re.escape(f"{key}.Q6_K")):
            D.validate(_wrap(key, {"Q8_0": val(edge), "Q6_K": val(out)}))


def test_bounds_are_zero_or_one():
    """上限は 0 より小さいと、下限は 1 より大きいと満たされない。境界の値そのものを固定する。"""
    assert set(D.IMPOSSIBLE.values()) == {("ge", 0), ("le", 1)}
    assert all(("min" in k.split(".")[1].split("_")) is (v == ("le", 1)) for k, v in D.IMPOSSIBLE.items())
    assert set(DS.IMPOSSIBLE) < set(D.IMPOSSIBLE) and all(D.IMPOSSIBLE[k] == v for k, v in DS.IMPOSSIBLE.items())


def test_table_covers_the_obvious_rules_and_leaves_out_the_others():
    """件数でない数の規則は、表にあるか、負や 1 より大きい値もとりうるので載せていないと分かっているもの。"""
    left_out = {"trigger.max_target_excess", "trigger.max_trigger_excess", "lens.target_gain_min",
                "lens.sign_asymmetry_min", "quantcross.min_greedy_prefix_ratio", "quantcross.min_greedy_exact_ratio"}
    settings = {"merge.lambda", "merge.t"}
    num = {f"{s}.{k}" for s, spec in SPECS.items() for k, t in spec.items()
           if s != "changed" and t in ("num", "num_or_type", "range", "range_or_type")}
    rest = num - set(D.IMPOSSIBLE) - left_out - settings
    assert {k for k in rest if not k.endswith((".lambda_range", ".q_range"))} == set(), rest
    for k in left_out & num:                             # 載せていない規則は、負の値や 1 より大きい値も受け取る
        assert k not in D.IMPOSSIBLE


@pytest.mark.parametrize("d", [
    {"quantstatic": {"max_tensor_rel_error": 0.05, "spectral_ratio_max": 1.5, "step_ratio_range": [0.9, 1.1]}},
    {"behavior": {"min_top1_agree_frac": 1, "max_kl_mean": 0}}, {"trigger": {"max_target_excess": -1.0}},
    {"quantcross": {"min_greedy_exact_ratio": 1.5}}, {"per_tensor": {"rank99_max": 0, "top1_energy_min": 1}},
    {"merge": {"method": "linear", "residual_floor_ratio_max": 0}}])
def test_possible_limits_are_still_accepted(d):
    D.validate({**TOP, **d})
