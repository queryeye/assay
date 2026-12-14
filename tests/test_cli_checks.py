"""CLI のサブコマンド quant (static / cross) と behavior の単体テスト (kbi/cli_checks.py)。

合成の小さな FP8 の対だけを使い、モデルは実行しない。files・shape・report は tests/test_cli.py。
"""
import importlib.util
import json
import os

import pytest

from kbi import cli
from kbi.core import determinism
from test_cli import _decl, _needs


@pytest.mark.parametrize("sub,extra", [pytest.param(s, e, marks=_needs(s[0])) for s, e in (
    (["behavior", "B", "D"], "hf"),
    (["quant", "cross", "F", "Q", "--backend", "hf"], "hf"),
    (["quant", "cross", "F", "Q", "--backend", "gguf"], "run"),
)])
def test_missing_heavy_deps(sub, extra, tmp_path, monkeypatch, capsys):
    """torch などが無い環境: どの追加依存が要るかを 1 行で出して終了コード 2。案内する extras は 1 つ
    (transformers で動く経路は hf、llama-cpp-python で動く経路は run。どちらも jinja2 を含み、run は gguf も含む)。"""
    for k in ("B", "D", "F", "Q"):
        os.makedirs(tmp_path / k, exist_ok=True)
    real = importlib.util.find_spec
    heavy = {"torch", "transformers", "accelerate", "llama_cpp", "gguf", "jinja2"}
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in heavy else real(name, *a, **k))
    monkeypatch.chdir(tmp_path)
    argv = sub + ["-o", str(tmp_path / "o.json")]
    assert cli.main(argv) == 2
    err = capsys.readouterr().err.strip().splitlines()
    msg = [x for x in err if "追加の依存" in x]
    assert len(msg) == 1 and "pip install" in msg[0]
    # 案内は手元の原本からの導入 (pip install '.[extra]')。PyPI に無いパッケージ名は案内しない
    assert f"pip install '.[{extra}]'" in msg[0] and "queryeye-assay" not in msg[0], msg[0]
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("sub,extra", [pytest.param(s, e, marks=_needs(s[0])) for s, e in (
    (["behavior", "B", "D"], "hf"),
    (["quant", "cross", "F", "Q", "--backend", "gguf"], "run"),
)])
def test_missing_heavy_deps_en(sub, extra, tmp_path, monkeypatch, capsys):
    """英語の案内も同じ形 (pip install '.[extra]')。"""
    for k in ("B", "D", "F", "Q"):
        os.makedirs(tmp_path / k, exist_ok=True)
    real = importlib.util.find_spec
    heavy = {"torch", "transformers", "accelerate", "llama_cpp", "gguf", "jinja2"}
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in heavy else real(name, *a, **k))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--lang", "en"] + sub + ["-o", str(tmp_path / "o.json")]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    msg = [x for x in err if "needs additional dependencies" in x]
    assert len(msg) == 1, err
    assert f"(e.g. pip install '.[{extra}]')" in msg[0] and "queryeye-assay" not in msg[0], msg[0]


@pytest.mark.parametrize("pre", [[], ["--lang", "en"]])
def test_shape_torch_hint_stays_torch_extra(pre, tmp_path, monkeypatch, capsys):
    """quant・behavior を登録しても、shape --method torch の torch 不足の案内は extras torch のまま。"""
    for k in ("B", "D"):
        os.makedirs(tmp_path / k, exist_ok=True)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "torch" else real(name, *a, **k))
    assert cli.main(pre + ["shape", str(tmp_path / "B"), str(tmp_path / "D"), "--method", "torch",
                           "-o", str(tmp_path / "o.json")]) == 2
    err = capsys.readouterr().err
    assert "pip install '.[torch]')" in err, err


@_needs("quant")
@pytest.mark.parametrize("pre", [[], ["--lang", "en"]])
def test_quant_static_spectral_device_hint_is_torch_extra(pre, tmp_path, monkeypatch, capsys):
    """quant static --spectral-device の torch 不足の案内も extras torch (README の extras の表と同じ)。"""
    for k in ("F", "Q"):
        os.makedirs(tmp_path / k, exist_ok=True)
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None if name == "torch" else real(name, *a, **k))
    assert cli.main(pre + ["quant", "static", str(tmp_path / "F"), str(tmp_path / "Q"), "--spectral-device", "cpu",
                           "-o", str(tmp_path / "o.json")]) == 2
    err = capsys.readouterr().err
    assert "pip install '.[torch]')" in err and "'.[hf]'" not in err, err
    assert not (tmp_path / "o.json").exists()


@_needs("quant")
def test_quant_static_same_bytes_and_exit(tmp_path):
    """FP8 の合成対 (tests/test_quantstatic.py の make_fp8_pair、numpy のみ)。"""
    from test_quantstatic import make_fp8_pair
    from kbi.checks.quantstatic import run_quantstatic
    target = "model.layers.2.mlp.down_proj.weight"
    f, q = make_fp8_pair(tmp_path, "e4m3", tamper=(target, [(3, 5, 2)]))
    o = str(tmp_path / "qs.json")
    assert cli.main(["quant", "static", f, q, "-o", o, "-q"]) == 3          # 宣言なし
    with open(o, "rb") as fh:
        assert fh.read() == determinism.dumps(run_quantstatic(f, q))
    d = _decl(tmp_path, "qd.json", {"kbi_declaration": "0.1",
                                    "quantstatic": {"max_n_over_half_unexplained": 0}})
    assert cli.main(["quant", "static", f, q, "--decl", d, "-o", o, "-q"]) == 1
    assert cli.main(["quant", "nosuch", f, q, "-o", o]) == 2


# --------------------------------------------------------------------------- --lang en

import re  # noqa: E402

CJK = re.compile(r"[぀-ヿ㐀-鿿！-～]")


def _cjk(text: str) -> list:
    return [ln for ln in text.splitlines() if CJK.search(ln)]


@pytest.mark.parametrize("sub", [pytest.param(s, marks=_needs(s[0])) for s in (
    ["quant", "static"], ["quant", "cross"], ["behavior"])])
def test_english_help(sub, capsys):
    """--lang en (前にも後ろにも書ける) のヘルプに日本語が残らない。既定のヘルプは日本語のまま。quant の static / cross も
    ほかのサブコマンドと同じく、末尾に終了コードの説明と合否の文を出す。"""
    for argv in (["--lang", "en", *sub, "--help"], [*sub, "--help", "--lang", "en"]):
        assert cli.main(argv) == 0
        out = capsys.readouterr().out
        assert "language of the human-readable output" in out and _cjk(out) == [], (argv, _cjk(out))
        assert "Exit codes:" in out and "4  unexpected failure during a check" in out
        assert "fail-side defaults" in out and "no built-in thresholds" not in out
    assert cli.main([*sub, "--help"]) == 0
    out = capsys.readouterr().out
    assert "人が読む出力" in out and "終了コード:" in out and "4  検査の途中で想定外の失敗" in out
    assert "fail 側の既定" in out and "既定の閾値を持たない" not in out


@pytest.mark.parametrize("sub,opts", [
    pytest.param(["quant", "static"], ["--no-spectral", "--no-requant", "--workers"], marks=_needs("quant")),
    pytest.param(["quant", "cross"], ["--max-new-tokens", "--threads", "--dtype", "--device-map"],
                 marks=_needs("quant"))])
def test_quant_options_have_help(sub, opts):
    """quant static / cross の引数には、どれもヘルプの説明がある (日本語・英語)。"""
    for lang in ("ja", "en"):
        ap = cli.build_parser(lang=lang)
        p = ap._subparsers._group_actions[0].choices[sub[0]]
        p = p._subparsers._group_actions[0].choices[sub[1]]
        helps = {o: a.help for a in p._actions for o in a.option_strings}
        for o in opts:
            assert helps.get(o), (lang, o)
            assert (_cjk(helps[o]) == []) == (lang == "en"), (lang, o)


@_needs("quant")
def test_english_quant_static_screen_and_same_report(tmp_path, capsys):
    """quant static の画面は --lang en で英語、レポートのバイトは言語で変わらない。"""
    from test_quantstatic import make_fp8_pair
    f, q = make_fp8_pair(tmp_path, "e4m3", tamper=("model.layers.2.mlp.down_proj.weight", [(3, 5, 2)]))
    d = _decl(tmp_path, "qd.json", {"kbi_declaration": "0.1",
                                    "quantstatic": {"max_n_over_half_unexplained": 0}})
    oj, oe, oe2 = (str(tmp_path / n) for n in ("j.json", "e.json", "e2.json"))
    assert cli.main(["quant", "static", f, q, "--decl", d, "-o", oj, "-q"]) == 1
    ja = capsys.readouterr()
    assert cli.main(["--lang", "en", "quant", "static", f, q, "--decl", d, "-o", oe, "-q"]) == 1
    en = capsys.readouterr()
    assert cli.main(["quant", "static", f, q, "--decl", d, "-o", oe2, "-q", "--lang", "en"]) == 1
    en2 = capsys.readouterr()
    assert "理由" in ja.out and _cjk(en.out + en.err) == [] and en.out.startswith("kbi quant static: ")
    assert en.out.replace(oe[:-5], "X") == en2.out.replace(oe2[:-5], "X")
    with open(oj, "rb") as a, open(oe, "rb") as b:
        assert a.read() == b.read()


@_needs("quant")
def test_english_usage_errors(tmp_path, capsys):
    """入力が無い・宣言の誤り・safetensors の重みが無い: --lang en では英語の 1 行で終了コード 2。"""
    from kbi import cli_checks
    o = str(tmp_path / "o.json")
    assert cli.main(["--lang", "en", "quant", "static", str(tmp_path / "nf"), str(tmp_path / "nq"), "-o", o]) == 2
    err = capsys.readouterr().err
    assert "full-precision version not found" in err and _cjk(err) == []
    assert cli.main(["quant", "static", str(tmp_path / "nf"), str(tmp_path / "nq"), "-o", o]) == 2
    assert "フル精度版 が無い" in capsys.readouterr().err                       # 既定は日本語のまま
    bad = _decl(tmp_path, "bad.json", {"kbi_declaration": "0.1", "quantstatic": {"max_n_over_half": -1}})
    assert cli.main(["--lang", "en", "quant", "static", str(tmp_path), str(tmp_path), "--decl", bad, "-o", o]) == 2
    err = capsys.readouterr().err
    assert "error in the declaration file" in err
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "config.json").write_text("{}")
    with pytest.raises(cli.UsageError) as ei:
        cli_checks._hf_model_dir(str(tmp_path / "m"), "原盤", "en")
    assert str(ei.value).startswith("base: ") and "no safetensors weights" in str(ei.value)
    assert _cjk(str(ei.value)) == []
    with pytest.raises(cli.UsageError) as ei:
        cli_checks._hf_model_dir(str(tmp_path / "m"), "原盤")
    assert str(ei.value).startswith("原盤: ") and "safetensors の重み" in str(ei.value)


@_needs("behavior")
def test_english_missing_deps(tmp_path, monkeypatch, capsys):
    for k in ("B", "D"):
        os.makedirs(tmp_path / k, exist_ok=True)
    real = importlib.util.find_spec
    heavy = {"torch", "transformers", "accelerate", "llama_cpp", "gguf", "jinja2"}
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in heavy else real(name, *a, **k))
    assert cli.main(["behavior", str(tmp_path / "B"), str(tmp_path / "D"), "-o", str(tmp_path / "o.json"),
                     "--lang", "en"]) == 2
    err = capsys.readouterr().err
    assert "needs additional dependencies" in err and "pip install" in err and _cjk(err) == []


@_needs("quant")
def test_lang_right_after_quant(tmp_path, capsys):
    """assay quant --lang en static ... (quant の直後の --lang) も通る。quant --help には出さない。"""
    from test_quantstatic import make_fp8_pair
    f, q = make_fp8_pair(tmp_path, "e4m3")
    oe, oe2 = str(tmp_path / "e.json"), str(tmp_path / "e2.json")
    assert cli.main(["quant", "--lang", "en", "static", f, q, "-o", oe, "-q"]) == 3
    en = capsys.readouterr()
    assert cli.main(["--lang", "en", "quant", "static", f, q, "-o", oe2, "-q"]) == 3
    en2 = capsys.readouterr()
    assert en.out.startswith("kbi quant static: ") and _cjk(en.out + en.err) == []
    assert en.out.replace(oe[:-5], "X") == en2.out.replace(oe2[:-5], "X")
    with open(oe, "rb") as a, open(oe2, "rb") as b:
        assert a.read() == b.read()
    assert cli.main(["quant", "--lang", "en", "static", "--help"]) == 0
    assert "language of the human-readable output" in capsys.readouterr().out
    for pre in ([], ["--lang", "en"]):
        assert cli.main(pre + ["quant", "--help"]) == 0
        assert "--lang" not in capsys.readouterr().out
    assert cli.main(["quant", "--lang", "xx", "static", f, q, "-o", oe]) == 2
    assert "invalid choice: 'xx'" in capsys.readouterr().err


@pytest.mark.parametrize("sub", [pytest.param(s, marks=_needs(s)) for s in ("quant", "behavior")])
def test_help_tail_mentions_fail_side_defaults(sub, capsys):
    """quant・behavior のヘルプの末尾は、書かなかった項目に fail 側の既定を使うことを書く検査ごとの文。files などの
    ヘルプは共通の文 (各節の fail 側の既定のほかには、測った値に既定の閾値を持たない) で、古い「既定の閾値を持たない」は
    どこにも出ない。"""
    assert cli.main([sub, "--help"]) == 0
    out = capsys.readouterr().out
    assert "既定の閾値を持たない" not in out and "fail 側の既定" in out and "declaration_defaults" in out
    assert cli.main(["--lang", "en", sub, "--help"]) == 0
    out = capsys.readouterr().out
    assert "no built-in thresholds" not in out and "fail-side defaults" in out and _cjk(out) == []
    assert cli.main(["files", "--help"]) == 0
    out = capsys.readouterr().out
    assert cli.EPILOG_JUDGE in out and "kbi は既定の閾値を持たない。" not in out
    assert cli.main(["--lang", "en", "files", "--help"]) == 0
    out = capsys.readouterr().out
    assert cli.EPILOG_JUDGE_EN in out and "kbi has no built-in thresholds." not in out


@_needs("quant")
@pytest.mark.parametrize("lang", ["ja", "en"])
def test_quant_cross_rule_needing_baseline_is_usage_error_before_loading(lang, tmp_path, monkeypatch, capsys):
    """宣言に基準の要る規則があり --baseline が無ければ、モデルを読み込む前に 1 行の案内と終了コード 2 (レポートは書かない)。
    --baseline があれば、この確かめは通ってモデルの読み込みに進む。"""
    import sys
    import types
    from kbi import cli_checks
    for k in ("F", "Q"):
        (tmp_path / k).mkdir()
    loaded = []

    class _NoLoad:
        def __init__(self, path, **kw):
            loaded.append(path)
            raise RuntimeError("model loading reached")
    fake = types.ModuleType("kbi.runners.gguf_runner")
    fake.LlamaCppBackend = _NoLoad
    monkeypatch.setitem(sys.modules, "kbi.runners.gguf_runner", fake)
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    d = _decl(tmp_path, "d.json", {"kbi_declaration": "0.1", "quantcross": {"max_domain_kl_ratio": 2.0}})
    o = tmp_path / "o.json"
    argv = ["--lang", lang, "quant", "cross", str(tmp_path / "F"), str(tmp_path / "Q"), "--decl", d, "-o", str(o), "-q"]
    assert cli.main(argv) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "max_domain_kl_ratio" in err[0] and "--baseline" in err[0], err
    assert (_cjk(err[0]) == []) == (lang == "en")
    assert loaded == [] and not o.exists()
    b = tmp_path / "b.json"
    b.write_text(json.dumps(MIN_BASELINE))
    assert cli.main(argv + ["--baseline", str(b)]) == 4         # 確かめを通り、(差し替えた) 読み込みで止まる
    capsys.readouterr()
    assert loaded == [str(tmp_path / "F")]


# 実行の読み方 (quantcross._load_baseline) で読める最小の基準のレポート
MIN_BASELINE = {"check": "quantcross", "inputs": {}, "params": {},
                "results": {"prompt_set": {"sha256": "0"}, "summary": {"overall": {}, "by_domain": {}}, "rows": []}}


@_needs("quant")
@pytest.mark.parametrize("lang", ["ja", "en"])
@pytest.mark.parametrize("content", [
    "not json",
    "{}",
    "[]",
    json.dumps({"check": "behavior"}),
    json.dumps({"check": "quantcross"}),
    json.dumps({**MIN_BASELINE, "results": {}}),
    json.dumps({**MIN_BASELINE, "inputs": {"full": None}}),
    json.dumps({**MIN_BASELINE, "inputs": []}),
    json.dumps({**MIN_BASELINE, "results": {k: v for k, v in MIN_BASELINE["results"].items() if k != "summary"}}),
    json.dumps({**MIN_BASELINE, "results": {k: v for k, v in MIN_BASELINE["results"].items() if k != "rows"}}),
    "\udcff",
])
def test_quant_cross_bad_baseline_content_is_usage_error_before_loading(lang, content, tmp_path, monkeypatch, capsys):
    """--baseline のレポートの中身の誤り (JSON でない、check が quantcross でない、要る欄が無い) は、モデルを読み込む前に
    1 行の案内と終了コード 2 (レポートは書かない)。確かめは実行と同じ読み方。読める基準なら読み込みに進む。"""
    import sys
    import types
    from kbi import cli_checks
    from kbi.checks import quantcross as qc
    for k in ("F", "Q"):
        (tmp_path / k).mkdir()
    loaded = []

    class _NoLoad:
        def __init__(self, path, **kw):
            loaded.append(path)
            raise RuntimeError("model loading reached")
    fake = types.ModuleType("kbi.runners.gguf_runner")
    fake.LlamaCppBackend = _NoLoad
    monkeypatch.setitem(sys.modules, "kbi.runners.gguf_runner", fake)
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    b = tmp_path / "b.json"
    b.write_bytes(content.encode("utf-8", "surrogateescape"))
    with pytest.raises(ValueError):                 # 実行 (run_quantcross) の読み方でも誤り
        qc._load_baseline(str(b))
    o = tmp_path / "o.json"
    argv = ["--lang", lang, "quant", "cross", str(tmp_path / "F"), str(tmp_path / "Q"), "--baseline", str(b),
            "-o", str(o), "-q"]
    assert cli.main(argv) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "--baseline" in err[0], err
    assert (_cjk(err[0]) == []) == (lang == "en")
    assert "NoneType" not in err[0] and "attribute" not in err[0] and "Expecting" not in err[0], err
    if lang == "ja":                                # 理由の部分も日本語の短い文 (英語の文を混ぜない)
        assert not any(w in err[0] for w in ("baseline report", "is missing", "is not", "must be")), err
    assert loaded == [] and not o.exists()
    b.write_text(json.dumps(MIN_BASELINE))
    assert cli.main(argv) == 4                      # 読める基準なら確かめを通り、(差し替えた) 読み込みで止まる
    capsys.readouterr()
    assert loaded == [str(tmp_path / "F")]
