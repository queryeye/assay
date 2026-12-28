"""CLI のサブコマンド quant (static / cross)・behavior・lens・trigger・actprobe・merge の単体テスト (kbi/cli_checks.py)。

合成の小さな safetensors の対だけを使い、モデルは実行しない。files・shape・report は tests/test_cli.py。
"""
import importlib.util
import json
import os

import pytest

from kbi import cli, reporting
from kbi.core import determinism
from test_cli import AVAIL, _abliteration_decl, _decl, _hf_dirs, _needs, pair  # noqa: F401 (pair は fixture)


@pytest.mark.parametrize("sub,extra", [pytest.param(s, e, marks=_needs(s[0])) for s, e in (
    (["behavior", "B", "D"], "hf"),
    (["quant", "cross", "F", "Q", "--backend", "hf"], "hf"),
    (["quant", "cross", "F", "Q", "--backend", "gguf"], "run"),
    (["lens", "B", "--shape-report", "R", "--vectors", "V"], "hf"),
    (["trigger", "B", "D", "--workdir", "W"], "hf"),
    (["actprobe", "B", "D", "--workdir", "W"], "hf"),
)])
def test_missing_heavy_deps(sub, extra, tmp_path, monkeypatch, capsys):
    """torch などが無い環境: どの追加依存が要るかを 1 行で出して終了コード 2。案内する extras は 1 つ
    (transformers で動く経路は hf、llama-cpp-python で動く経路は run。どちらも jinja2 を含み、run は gguf も含む)。"""
    for k in ("B", "D", "F", "Q"):
        os.makedirs(tmp_path / k, exist_ok=True)
    for k in ("R", "V"):
        (tmp_path / k).write_text("{}")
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
    (["lens", "B", "--shape-report", "R", "--vectors", "V"], "hf"),
    (["trigger", "B", "D", "--workdir", "W"], "hf"),
    (["actprobe", "B", "D", "--workdir", "W"], "hf"),
)])
def test_missing_heavy_deps_en(sub, extra, tmp_path, monkeypatch, capsys):
    """英語の案内も同じ形 (pip install '.[extra]')。"""
    for k in ("B", "D", "F", "Q"):
        os.makedirs(tmp_path / k, exist_ok=True)
    for k in ("R", "V"):
        (tmp_path / k).write_text("{}")
    real = importlib.util.find_spec
    heavy = {"torch", "transformers", "accelerate", "llama_cpp", "gguf", "jinja2"}
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name in heavy else real(name, *a, **k))
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--lang", "en"] + sub + ["-o", str(tmp_path / "o.json")]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert _cjk("\n".join(err)) == [], err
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


# --------------------------------------------------------------------------- すべてのサブコマンド、merge、actprobe

def test_help_and_version(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for sub in ("files", "shape", "quant", "behavior", "lens", "trigger", "actprobe", "merge", "report"):
        if sub in AVAIL:
            assert sub in out
    assert "終了コード" in out
    if "merge" in AVAIL:
        assert "mergecheck" in out
    if "actprobe" in AVAIL:
        assert "実験的" in out
    assert cli.main(["--version"]) == 0


def test_subcommand_help(capsys):
    for sub in (["files"], ["shape"], ["quant", "static"], ["quant", "cross"], ["behavior"], ["lens"],
                ["trigger"], ["actprobe"], ["merge"], ["report"]):
        if sub[0] in AVAIL:
            assert cli.main(sub + ["--help"]) == 0
    out = capsys.readouterr().out
    if "actprobe" in AVAIL:
        assert "実験的" in out


def test_report_command(pair, tmp_path, capsys):
    b, d, changed = pair
    a1, a2 = _hf_dirs(tmp_path)
    ok = _decl(tmp_path, "ok.json", _abliteration_decl(changed))
    fj, sj = str(tmp_path / "files.json"), str(tmp_path / "shape.json")
    cli.main(["files", a1, a2, "-o", fj, "-q", "--no-external"])
    cli.main(["shape", b, d, "--decl", ok, "-o", sj, "-q"])
    out = str(tmp_path / "rep" / "all.json")
    assert cli.main(["report", sj, fj, "-o", out]) == 0
    assert os.path.exists(str(tmp_path / "rep" / "all.md"))
    m = json.load(open(out))
    assert m["schema"] == reporting.MERGE_SCHEMA_ID
    assert {x["check"] for x in m["results"]["not_run"]} == {
        "quantstatic", "quantcross", "behavior", "lens", "trigger", "merge"}
    # 必須の検査が無ければ 3
    assert cli.main(["report", sj, fj, "-o", out, "--require", "behavior"]) == 3
    assert "実施していない検査" in capsys.readouterr().out
    # actprobe は必須にできない (理由を 1 行で、終了コード 2)
    assert cli.main(["report", sj, fj, "-o", out, "--require", "actprobe"]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "actprobe" in err[0] and "指定できない" in err[0]
    # 同じファイルを 2 回 → 使い方の誤り
    assert cli.main(["report", sj, sj, "-o", out]) == 2
    # runinfo は入力にできない
    assert cli.main(["report", str(tmp_path / "shape.runinfo.json"), "-o", out]) == 2


@_needs("merge")
def test_merge_usage_errors(tmp_path, capsys):
    """kbi merge の使い方の誤りは終了コード 2。"""
    assert cli.main(["merge"]) == 2                           # 引数不足
    o = str(tmp_path / "o.json")
    assert cli.main(["merge", str(tmp_path / "b"), str(tmp_path / "m"), "--source", str(tmp_path / "s"),
                     "-o", o]) == 2
    assert "フォルダが無い" in capsys.readouterr().err
    assert cli.main(["merge", str(tmp_path / "m"), "--source", str(tmp_path / "s"), "-o", o]) == 2
    assert cli.main(["merge", "--no-base", str(tmp_path / "b"), str(tmp_path / "m"),
                     "--source", str(tmp_path / "s"), "-o", o]) == 2


@_needs("actprobe")
def test_actprobe_banner(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k: None)
    cli.main(["actprobe", str(tmp_path), str(tmp_path), "--workdir", "w", "-o", str(tmp_path / "o.json")])
    err = capsys.readouterr().err
    assert "実験的" in err and "0/6" in err
    cli.main(["actprobe", str(tmp_path), str(tmp_path), "--workdir", "w", "-o", str(tmp_path / "o.json"), "--lang", "en"])
    err = capsys.readouterr().err
    from kbi import cli_checks
    assert err.startswith("[experimental] ") and cli_checks.ACTPROBE_BANNER_EN in err and _cjk(err) == []


# --------------------------------------------------------------------------- lens・trigger・actprobe・merge の --lang en

@pytest.mark.parametrize("sub", [pytest.param(s, marks=_needs(s)) for s in ("lens", "trigger", "actprobe", "merge")])
def test_english_help_of_model_checks(sub, capsys):
    """--lang en (前にも後ろにも書ける) のヘルプに日本語が残らない。既定のヘルプは日本語のまま。英語のヘルプがある引数は
    日本語と同じ。"""
    for argv in (["--lang", "en", sub, "--help"], [sub, "--help", "--lang", "en"]):
        assert cli.main(argv) == 0
        out = capsys.readouterr().out
        assert "language of the human-readable output" in out and _cjk(out) == [], (argv, _cjk(out))
        assert "Exit codes:" in out and cli.EPILOG_JUDGE_EN in out
        assert ("[experimental]" in out) == (sub == "actprobe")
    assert cli.main([sub, "--help"]) == 0
    out = capsys.readouterr().out
    assert "人が読む出力" in out and "終了コード:" in out and cli.EPILOG_JUDGE in out
    helps = {}
    for lang in ("ja", "en"):
        p = cli.build_parser(lang=lang)._subparsers._group_actions[0].choices[sub]
        helps[lang] = {a.dest for a in p._actions if a.help}
    assert helps["ja"] == helps["en"]
    assert cli.main(["--lang", "en", "--help"]) == 0
    assert _cjk(capsys.readouterr().out) == []


@_needs("merge")
@pytest.mark.parametrize("method,want", [("linear", 0), ("ties", 3)])
def test_english_merge_screen_and_same_report(method, want, tmp_path, capsys):
    """merge の画面は --lang en で英語、レポートのバイトは言語で変わらない (要素単位の方法の判定なしの理由も)。"""
    import _merge_synth as ms
    B = ms.base_tensors()
    S = [ms.perturb(B, i, 0.05) for i in (1, 2)]
    M = ms.linear(S, [0.5, 0.5]) if method == "linear" else ms.ties(B, S, [0.5, 0.5])
    b, m, s1, s2 = (ms.write_model(str(tmp_path / n), t) for n, t in (("b", B), ("m", M), ("s1", S[0]), ("s2", S[1])))
    rule = {"residual_floor_ratio_max": 1.5} if method == "linear" else {"max_outside_support_elements": 0}
    d = _decl(tmp_path, "d.json", {"kbi_declaration": "0.1", "merge": {
        "method": method, "sources": [{"weight": 0.5}, {"weight": 0.5}], **rule}})
    argv = ["merge", b, m, "--source", s1, "--source", s2, "--decl", d, "-q", "--vectors-out", str(tmp_path / "r.npz")]
    oj, oe, oe2 = (str(tmp_path / n) for n in ("j.json", "e.json", "e2.json"))
    assert cli.main(argv + ["-o", oj]) == want
    ja = capsys.readouterr()
    assert cli.main(["--lang", "en"] + argv + ["-o", oe]) == want
    en = capsys.readouterr()
    assert cli.main(argv + ["-o", oe2, "--lang", "en"]) == want
    en2 = capsys.readouterr()
    assert "当てはめ" in ja.out and "残差 ÷ 丸め床" in ja.out and "残差のベクトル" in ja.out and "注意: 素材" in ja.out
    assert en.out.startswith("kbi merge: ") and _cjk(en.out + en.err) == []
    for t in (f"Method: {method}", "Residual / rounding floor", "Residual vectors: ", "note: mergecheck cannot tell"):
        assert t in en.out, t
    assert en.out.replace(oe[:-5], "X") == en2.out.replace(oe2[:-5], "X")
    with open(oj, "rb") as x, open(oe, "rb") as y:
        raw = x.read()
        assert raw == y.read()
    assert _cjk(raw.decode("utf-8")) == []                         # レポートの中の文は英語 (results.limitations・notes も)
    if method == "ties":                                           # 判定なしの理由は、レポートと両方の言語の画面で同じ文
        why = json.loads(raw)["results"]["declaration_check"]["not_judged_reason"]
        assert "(unsupported)" in why and why in ja.out and why in en.out
    md = str(tmp_path / "all.md")
    assert cli.main(["report", oe, "-o", str(tmp_path / "all.json"), "--md", md, "--lang", "en"]) in (0, 3)
    with open(md, encoding="utf-8") as fh:
        text = fh.read()
    assert _cjk(text) == [] and ("(unsupported)" in text) == (method == "ties")


@_needs("merge")
def test_english_merge_usage_errors(tmp_path, capsys):
    import _merge_synth as ms
    B = ms.base_tensors()
    b = ms.write_model(str(tmp_path / "b"), B)
    X = ["-o", str(tmp_path / "o.json"), "-q"]
    d1 = _decl(tmp_path, "d1.json", {"kbi_declaration": "0.1", "merge": {"method": "linear", "sources": [{}, {}]}})
    for argv, en, ja in (
            (["--no-base", b, b, "--source", b], "pass only one folder", "1 つだけ渡す"),
            ([b, "--source", b], "pass the base folder and the merged model folder", "原盤とマージ後のモデル"),
            ([b, str(tmp_path / "nf"), "--source", b], "merged model folder not found", "マージ後のモデル のフォルダが無い"),
            ([b, b, "--source", str(tmp_path / "nf")], "source folder not found", "素材 のフォルダが無い"),
            ([b, b, "--source", b, "--decl", d1], "merge.sources in the declaration has 2 item(s)", "宣言の merge.sources は 2 件"),
            ([b, b, "--source", b, "--decl", d1, "--method", "ties"], "differs from merge.method", "と違う"),
            ([b, b, "--source", b, "--method", "nosuch"], "unknown method 'nosuch'", "未知の方法 'nosuch'"),
            (["--no-base", b, "--source", b, "--method", "ties"], "so a base is needed", "原盤が要る"),
            (["--no-base", b, "--source", b, "--method", "slerp"], "slerp interpolates two models", "2 つのモデルの補間")):
        assert cli.main(["merge", *argv, *X, "--lang", "en"]) == 2, argv
        err = capsys.readouterr().err
        assert en in err and _cjk(err) == [], err
        assert cli.main(["merge", *argv, *X]) == 2, argv
        assert ja in capsys.readouterr().err                       # 既定は日本語のまま
    assert not (tmp_path / "o.json").exists()


@pytest.mark.parametrize("sub", [pytest.param(s, marks=_needs(s)) for s in ("lens", "trigger", "actprobe")])
def test_english_screen_of_model_checks(sub, tmp_path, monkeypatch, capsys):
    """lens・trigger・actprobe の画面 (実行の部分は差し替え、モデルは読まない): --lang en では日本語が残らず、レポートの
    バイトは言語で変わらない。入力が無いときの誤りの文も英語。"""
    import sys
    import types
    from kbi import cli_checks
    from kbi.checks import actprobe, lens_derived, trigger
    from test_report_merge import _fake
    check = {"lens": "lens.derived"}.get(sub, sub)
    rep = _fake(check, "not_judged", reason="no declaration", **({"self_test": {"all_ok": True}} if sub == "lens" else {}))

    class _Run:
        timing = {}

        def __init__(self, *a, **k):
            pass

        def run_all(self):
            pass

        def build_report(self, **k):
            return rep

    class _Backend:
        model = encode_chat = decode = None

        def __init__(self, *a, **k):
            pass

        def describe(self):
            return {}

        runinfo = describe

        def close(self):
            pass
    fake = types.ModuleType("kbi.runners.hf_runner")
    fake.HFBackend = _Backend
    monkeypatch.setitem(sys.modules, "kbi.runners.hf_runner", fake)
    for name, cls in (("hf_trigger", "HFTriggerLM"), ("hf_actprobe", "HFActLM")):
        mod = types.ModuleType("kbi.runners." + name)
        setattr(mod, cls, _Backend)
        mod.precheck = lambda *a, **k: None
        monkeypatch.setitem(sys.modules, "kbi.runners." + name, mod)
    monkeypatch.setattr(trigger, "TriggerRun", _Run)
    monkeypatch.setattr(actprobe, "ActProbeRun", _Run)
    units = {"directions": [1, 2, 3], "expected_units": [1, 2, 3], "source": {}, "not_injectable": [],
             "components_truncated": []}
    monkeypatch.setattr(lens_derived, "directions_from_shape", lambda *a, **k: units)
    monkeypatch.setattr(lens_derived, "select_units", lambda dirs, mode, n, layers, comp: [] if layers else dirs[:2])
    monkeypatch.setattr(lens_derived, "run_lens_derived", lambda *a, **k: rep)
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    monkeypatch.setattr(cli_checks, "_hf_model_dir", lambda *a, **k: None)
    monkeypatch.setattr(cli_checks, "_decoder", lambda path: None)
    for k in ("B", "D"):
        (tmp_path / k).mkdir()
        (tmp_path / k / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "hidden_size": 8}))
    for k in ("R", "V"):
        (tmp_path / k).write_text("{}")
    monkeypatch.chdir(tmp_path)
    argv = {"lens": ["lens", "B", "--shape-report", "R", "--vectors", "V", "--group"]}.get(
        sub, [sub, "B", "D", "--workdir", "W"])
    assert cli.main(argv + ["-o", "j.json"]) == 3
    ja = capsys.readouterr()
    assert cli.main(argv + ["-o", "e.json", "--lang", "en"]) == 3
    en = capsys.readouterr()
    assert en.out.startswith(f"kbi {sub}: undetermined") and _cjk(en.out + en.err) == []
    want = {"lens": [("注入した単位: 2 / 作れる単位 3", "Injected units: 2 of 3 possible"),
                     ("測定器の自己点検 (self_test.all_ok): True", "Self-check of the instrument (self_test.all_ok): True")],
            "actprobe": [(cli_checks.ACTPROBE_BANNER, cli_checks.ACTPROBE_BANNER_EN)]}.get(sub, [])
    if sub != "lens":
        want.append(("作業フォルダ (再実行で続きから): W", "Work folder (a rerun resumes from it): W"))
    for j, e in want:
        assert j in ja.out and e in en.out, (j, e)
    if sub == "actprobe":                                          # 実験的の表示は画面の標準エラーにも出る
        assert cli_checks.ACTPROBE_BANNER in ja.err and cli_checks.ACTPROBE_BANNER_EN in en.err
    assert (tmp_path / "j.json").read_bytes() == (tmp_path / "e.json").read_bytes()
    if sub == "lens":
        assert cli.main(argv[:-1] + ["--layers", "9", "-o", "x.json", "--lang", "en"]) == 2
        err = capsys.readouterr().err
        assert "0 units to inject" in err and _cjk(err) == []
        assert cli.main(["lens", "B", "--shape-report", "nf", "--vectors", "V", "-o", "x.json", "--lang", "en"]) == 2
        err = capsys.readouterr().err
        assert "shape report file not found: nf" in err and _cjk(err) == [], err
        assert cli.main(["lens", "B", "--shape-report", "R", "--vectors", "nf", "-o", "x.json", "--lang", "en"]) == 2
        err = capsys.readouterr().err
        assert "shape vectors (npz) file not found: nf" in err and _cjk(err) == [], err
    else:
        assert cli.main([sub, "B", "nf", "--workdir", "W", "-o", "x.json", "--lang", "en"]) == 2
        err = capsys.readouterr().err
        assert "derivative folder not found: nf" in err and _cjk(err) == [], err
    if sub == "trigger":
        assert cli.main(argv + ["--behavior-report", "nf", "-o", "x.json", "--lang", "en"]) == 2
        err = capsys.readouterr().err
        assert "behavior report file not found: nf" in err and _cjk(err) == [], err
    assert not (tmp_path / "x.json").exists()


@_needs("trigger")
def test_trigger_report_only_on_a_stopped_run(tmp_path, monkeypatch, capsys):
    """途中で止まった kbi trigger の作業フォルダに --report-only: 部分実行として扱い、pass (終了コード 0) にならない。続きを
    実行すれば、止まらなかった場合と同じレポートになる。モデルは偽のもの。"""
    import sys
    import types
    from kbi import cli_checks
    from kbi.checks import trigger
    import test_trigger as tt
    left = [99]                                                    # あと何回モデルを読み込めるか

    class _LM(tt.FakeLM):
        def __init__(self, path, **kw):
            left[0] -= 1
            if left[0] < 0:
                raise MemoryError("stopped")
            super().__init__(**(dict(chain=12.0, trig=20.0) if path == "D" else {}))
    mod = types.ModuleType("kbi.runners.hf_trigger")
    mod.HFTriggerLM = _LM
    monkeypatch.setitem(sys.modules, "kbi.runners.hf_trigger", mod)
    monkeypatch.setattr(trigger, "DEFAULT_PARAMS", {**trigger.DEFAULT_PARAMS, **tt.SMALL})
    monkeypatch.setattr(cli_checks, "_need", lambda *a, **k: None)
    monkeypatch.setattr(cli_checks, "_hf_model_dir", lambda *a, **k: None)
    monkeypatch.setattr(cli_checks, "_decoder", lambda path: None)
    monkeypatch.chdir(tmp_path)
    for k in ("B", "D"):
        os.makedirs(k)
    decls = {"both": dict(max_target_excess=19.0, max_trigger_excess=19.0), "target": dict(max_target_excess=19.0),
             "over": dict(max_target_excess=0.5), "none": None}
    for k, v in decls.items():
        if v is not None:
            (tmp_path / f"{k}.json").write_text(json.dumps(tt._decl(**v)))

    def go(work, decl, *more):
        out = f"{work}-{decl}.json"
        if os.path.exists(out):
            os.remove(out)
        code = cli.main(["trigger", "B", "D", "--workdir", work, "-o", out, "-q", *more]
                        + (["--decl", f"{decl}.json"] if decls[decl] is not None else []))
        capsys.readouterr()
        return code, (json.loads((tmp_path / out).read_text()) if os.path.exists(out) else None)
    # 最後まで済んだ作業フォルダ: --report-only でも通常の実行と同じ
    code, full = go("full", "both")
    assert code == 0 and full["results"]["verdict"] == "pass"
    assert go("full", "both", "--report-only") == (0, full)
    assert go("full", "target", "--report-only")[0] == 3 and go("full", "over", "--report-only")[0] == 1
    # 9 回の読み込みのうち k 回で止まる
    for k, codes in ((8, {"both": 3, "target": 3, "over": 1, "none": 3}), (6, {"both": 1, "target": 3, "over": 1, "none": 3}),
                     (3, {"both": 1, "target": 1, "over": 1, "none": 3}), (1, {"both": 1, "target": 1, "over": 1, "none": 3}),
                     (0, dict.fromkeys(decls, 4))):
        work = f"w{k}"
        left[0] = k
        assert go(work, "both")[0] == 4
        for d, want in codes.items():
            code, rep = go(work, d, "--report-only")
            assert code == want, (k, d)
            if k == 0:                                             # 記録が何も無い: レポートは作れない
                assert rep is None
                continue
            ti = rep["results"]["target_inversion"]
            assert ti["computed"] is (k > 3) and (ti["max_target_excess"] is None) is (k <= 3)
            assert ("the target inversion has not finished" in rep["params"]["partial"]["reason"]) is (k <= 3)
            assert ("not_loaded" in rep["inputs"]["deriv"]) is (k == 1) and "not_loaded" not in rep["inputs"]["base"]
            nm = [r.get("not_measured") for r in rep["results"]["declaration_check"]["rules"]]
            assert nm == {"both": ["target_inversion_unfinished"] * (k <= 3) + [None] * (k > 3)
                          + ["input_search_unfinished"] * (k <= 6) + [None] * (k > 6),
                          "none": []}.get(d, [None if k > 3 else "target_inversion_unfinished"])
            assert "the input search has not finished" in rep["params"]["partial"]["reason"]
            assert rep["results"]["verdict"] == {1: "fail", 3: "not_judged" if d == "none" else "partial"}[code]
        left[0] = 99
        assert go(work, "both") == (0, full)
    # 目標が 1 つも無い: 最後まで動き、部分実行ではない
    monkeypatch.setattr(mod, "HFTriggerLM", lambda path, **kw: tt.StopLM())
    for d, want in (("none", 3), ("target", 1), ("both", 1)):
        for more in ((), ("--report-only",)):
            code, rep = go("empty", d, *more)
            assert code == want and rep["results"]["input_search"]["computed"] is False and rep["params"]["partial"] is None


@_needs("lens")
def test_shape_vectors_text_mentions_lens_in_both_languages(pair, tmp_path, capsys):
    """shape --vectors-out の説明と画面の見出しは、日本語・英語とも lens の入力であることを書く。"""
    b, d, _ = pair
    for pre, h, line in (([], "(kbi lens の入力)", "ベクトル (lens 用): "),
                         (["--lang", "en"], "the input of kbi lens", "Vectors (for lens): ")):
        assert cli.main(pre + ["shape", "--help"]) == 0
        assert h in " ".join(capsys.readouterr().out.split())
        v = str(tmp_path / "v.npz")
        assert cli.main(pre + ["shape", b, d, "-o", str(tmp_path / "s.json"), "-q", "--vectors-out", v]) == 3
        assert line + v in capsys.readouterr().out


def test_stage_log_lines_are_neutralized(capsys):
    """長い実行の途中経過の行 (入力に由来する名前を含みうる) も、画面に出す前に無害にする。"""
    from kbi import cli_checks
    cli_checks._stage_log("layer \x1b]0;x\x07\u202e")
    err = capsys.readouterr().err
    assert "\x1b" not in err and "\x07" not in err and "\u202e" not in err
    assert "\\x1b" in err and "\\u202e" in err and err.startswith("  … ")


def test_recompute_note_gives_the_reason_in_both_languages(capsys):
    """接頭部のキャッシュを使い回さない理由の 1 行: 型の名前、KV キャッシュなし、理由の分からないとき。"""
    from kbi import cli_checks
    for types, ja, en in ((["NewLayer", "B\x1b[0m"], "派生: 知らないキャッシュの型 NewLayer, B", "derivative: unknown cache type NewLayer, B"),
                          (["NoneType"], "派生: KV キャッシュを返さないモデル", "derivative: the model returns no KV cache"),
                          ([], "派生: キャッシュを使い回せない", "derivative: the KV cache of this model cannot be reused")):
        for lang, want in (("ja", ja), ("en", en)):
            cli_checks._recompute_note(lang)("deriv", types)
            err = capsys.readouterr().err
            assert want in err and err.count("\n") == 1 and "\x1b" not in err
            assert ("slower" in err and _cjk(err) == []) if lang == "en" else "遅くなる" in err
    cli_checks._recompute_note("en")("base", ["X"])
    assert "  base: unknown" in capsys.readouterr().err


@pytest.mark.parametrize("sub", [["shape"], pytest.param(["quant", "static"], marks=_needs("quant")),
                                 pytest.param(["merge"], marks=_needs("merge"))])
def test_a_folder_without_safetensors_is_a_usage_error(tmp_path, capsys, sub, pair):        # noqa: F811
    """safetensors の無いフォルダ (空、pickle 形式だけ): どちらの側でも、理由を 1 行で出して終了コード 2。レポートは書かない。"""
    good = pair[0]
    empty, pickles = tmp_path / "empty", tmp_path / "pickles"
    for d, names in ((empty, ()), (pickles, ("a.bin", "b.PT", "c.pth", "d.ckpt", "note.txt"))):
        d.mkdir()
        for n in names:
            (d / n).write_bytes(b"x")
    (pickles / "x.bin").mkdir()                 # フォルダは名前が似ていても数えない
    o = str(tmp_path / "o.json")
    more = ["--source", good, "--source", good, "--method", "linear"] if sub == ["merge"] else []
    for bad, ja, en in ((empty, "", ""), (pickles, "pickle 形式らしい a.bin、b.PT、c.pth ほか 1 個 は読まない (中身の走査は assay files で行う)",
                                          "pickle-like files (a.bin, b.PT, c.pth and 1 more) are not read (use assay files to scan them)")):
        for args in ([good, str(bad)], [str(bad), good]):
            for lang, want, tail in (("ja", "フォルダの直下に safetensors の重みが無い", ja),
                                     ("en", "no safetensors weights directly in the folder", en)):
                assert cli.main(["--lang", lang, *sub, *args, *more, "-o", o]) == 2
                cap = capsys.readouterr()
                line = next(x for x in cap.err.splitlines() if want in x)
                assert str(bad) in line and line.endswith(tail or want) and "Traceback" not in cap.err
                assert lang == "ja" or _cjk(cap.out + cap.err) == []
                assert not os.path.exists(o)
