"""CLI (kbi/cli.py) の単体テスト。合成の小さな safetensors の対だけを使い、モデルは実行しない。

- 終了コード (0 / 1 / 2 / 3) と、レポートが Python API の出力とバイト一致すること。
- 追加依存が無いときに 1 行で知らせて 2 で終わること (find_spec を差し替えて確かめる)。
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys

import pytest

from _synth import make_pair
from kbi import cli, reporting
from kbi.checks import files as F
from kbi.checks import shape as S
from kbi.core import determinism

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# この配布物で登録されるサブコマンド (tests/test_cli_subcommands.py で確認)。含まれないサブコマンドのテストは skip する。
AVAIL = set(cli.available_subcommands())


def _needs(*subs):
    return pytest.mark.skipif(not set(subs) <= AVAIL,
                              reason="subcommands not in this distribution: " + ", ".join(sorted(set(subs) - AVAIL)))
TEMPLATE = "{% for m in messages %}<|{{ m['role'] }}|>{{ m['content'] }}\n{% endfor %}"


def _decl(tmp, name, d):
    p = os.path.join(str(tmp), name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(d, fh)
    return p


def _abliteration_decl(changed):
    layers = sorted({int(n.split(".")[2]) for n in changed})
    return {"kbi_declaration": "0.1", "provenance": "self_measured",
            "changed": {"modules": ["self_attn.o_proj", "mlp.down_proj"],
                        "layers": [layers[0], layers[-1]], "count": len(changed)},
            "per_tensor": {"rank99_max": 1, "top1_energy_min": 0.9}}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    t = tmp_path_factory.mktemp("clipair")
    b, d, changed, _ = make_pair(t)
    return b, d, changed


def _hf_dirs(tmp, change_template=False):
    out = []
    for side in ("a", "b"):
        p = os.path.join(str(tmp), "files_" + side)
        os.makedirs(p, exist_ok=True)
        t = TEMPLATE
        if change_template and side == "b":
            t = t.replace("<|", "<!", 1)
        with open(os.path.join(p, "tokenizer_config.json"), "w", encoding="utf-8") as fh:
            json.dump({"chat_template": t, "bos_token": "<s>"}, fh)
        with open(os.path.join(p, "config.json"), "w", encoding="utf-8") as fh:
            json.dump({"architectures": ["LlamaForCausalLM"], "hidden_size": 8}, fh)
        out.append(p)
    return out


# --------------------------------------------------------------------------- ヘルプと使い方の誤り

def test_help_and_version(capsys):
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    for sub in AVAIL:
        assert sub in out
    assert "終了コード" in out
    assert "未実装" not in out
    assert cli.main(["--version"]) == 0


def test_subcommand_help(capsys):
    for sub in ("files", "shape", "report"):
        assert cli.main([sub, "--help"]) == 0
    out = capsys.readouterr().out
    assert "--require" in out and "--vectors-out" in out


def test_missing_torch_for_shape_method_torch(pair, tmp_path, monkeypatch, capsys):
    """shape --method torch で torch が無い: 要る追加依存を 1 行で出して終了コード 2 (レポートは書かない)。"""
    b, d, _ = pair
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name == "torch" else real(name, *a, **k))
    assert cli.main(["shape", b, d, "--method", "torch", "-o", str(tmp_path / "o.json"), "-q"]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    msg = [x for x in err if "追加の依存" in x]
    assert len(msg) == 1 and "pip install" in msg[0] and "torch" in msg[0]
    assert not (tmp_path / "o.json").exists()


def test_usage_errors(tmp_path, capsys):
    assert cli.main([]) == 2                                  # サブコマンドなし
    assert cli.main(["shape"]) == 2                           # 引数不足
    assert cli.main(["nosuch"]) == 2
    assert cli.main(["shape", str(tmp_path / "x"), str(tmp_path / "y"), "-o", str(tmp_path / "o.json")]) == 2
    err = capsys.readouterr().err
    assert "フォルダが無い" in err


def test_bad_declaration_is_usage_error(pair, tmp_path, capsys):
    b, d, _ = pair
    bad = _decl(tmp_path, "bad.json", {"kbi_declaration": "0.1", "per_tensor": {"rank99_max": "one"}})
    assert cli.main(["shape", b, d, "--decl", bad, "-o", str(tmp_path / "o.json"), "-q"]) == 2
    assert "宣言" in capsys.readouterr().err


def test_light_commands_do_not_import_heavy_modules(pair, tmp_path):
    """kbi files / kbi shape (numpy) は torch・transformers・llama_cpp・gguf を import しない。"""
    b, d, _ = pair
    a1, a2 = _hf_dirs(tmp_path)
    code = (
        "import sys, kbi.cli as c\n"
        f"r1 = c.main(['files', {a1!r}, {a2!r}, '-o', {str(tmp_path / 'f.json')!r}, '--no-external'])\n"
        f"r2 = c.main(['shape', {b!r}, {d!r}, '-o', {str(tmp_path / 's.json')!r}, '-q'])\n"
        "bad = sorted(m for m in ('torch', 'transformers', 'llama_cpp', 'gguf', 'accelerate') if m in sys.modules)\n"
        "print(r1, r2, bad)\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": ROOT})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "0 3 []"


# --------------------------------------------------------------------------- files

def test_files_exit_codes_and_bytes(tmp_path):
    a1, a2 = _hf_dirs(tmp_path)
    o = str(tmp_path / "same.json")
    assert cli.main(["files", a1, a2, "-o", o, "-q", "--no-external"]) == 0
    with open(o, "rb") as fh:
        got = fh.read()
    assert got == determinism.dumps(F.run_files(a1, a2, external=False))
    assert os.path.exists(str(tmp_path / "same.runinfo.json"))
    shutil.rmtree(str(tmp_path / "files_a"))
    shutil.rmtree(str(tmp_path / "files_b"))
    a1, a2 = _hf_dirs(tmp_path, change_template=True)
    o2 = str(tmp_path / "tmpl.json")
    assert cli.main(["files", a1, a2, "-o", o2, "-q", "--no-external"]) == 1
    rep = json.load(open(o2))
    assert any(f["kind"] == "chat_template_changed" for f in rep["results"]["findings"])


# --------------------------------------------------------------------------- shape

def test_shape_exit_codes(pair, tmp_path):
    b, d, changed = pair
    o = str(tmp_path / "nodecl.json")
    assert cli.main(["shape", b, d, "-o", o, "-q"]) == 3                       # 宣言なし → not_judged
    assert json.load(open(o))["results"]["verdict"] == "not_judged"
    ok = _decl(tmp_path, "ok.json", _abliteration_decl(changed))
    o = str(tmp_path / "ok.json.out")
    assert cli.main(["shape", b, d, "--decl", ok, "-o", o, "-q"]) == 0
    assert json.load(open(o))["results"]["verdict"] == "consistent_with_self_measurement"
    nochange = _decl(tmp_path, "none.json", {"kbi_declaration": "0.1", "provenance": "self_measured"})
    o = str(tmp_path / "none.out")
    assert cli.main(["shape", b, d, "--decl", nochange, "-o", o, "-q"]) == 1    # 範囲の宣言なし → fail
    assert json.load(open(o))["results"]["verdict"] == "fail"
    o = str(tmp_path / "only.out")
    assert cli.main(["shape", b, d, "--decl", ok, "--only", changed[0], "-o", o, "-q"]) == 3   # partial
    assert json.load(open(o))["results"]["verdict"] == "partial"


def test_shape_same_bytes_as_api(pair, tmp_path):
    b, d, changed = pair
    ok = _decl(tmp_path, "ok.json", _abliteration_decl(changed))
    o = str(tmp_path / "s.json")
    vec = str(tmp_path / "v.npz")
    assert cli.main(["shape", b, d, "--decl", ok, "-o", o, "-q", "--vectors-out", vec]) == 0
    with open(o, "rb") as fh:
        got = fh.read()
    assert got == determinism.dumps(S.run_shape(b, d, declaration=ok))
    assert os.path.exists(vec)


# --------------------------------------------------------------------------- report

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
    # 実施していない検査は、登録した検査の単位のうち files・shape 以外 (登録した検査が files・shape だけなら空)
    assert {x["check"] for x in m["results"]["not_run"]} == set(reporting.CHECK_GROUPS) - {"files", "shape"}
    # 必須の検査が無ければ 3
    assert cli.main(["report", sj, "-o", out, "--require", "files", "shape"]) == 3
    assert "実施していない検査" in capsys.readouterr().out
    # 未知の検査名は使い方の誤り (理由を 1 行で、終了コード 2)
    assert cli.main(["report", sj, fj, "-o", out, "--require", "nosuch"]) == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "nosuch" in err[0] and "未知の検査名" in err[0]
    # 同じファイルを 2 回 → 使い方の誤り
    assert cli.main(["report", sj, sj, "-o", out]) == 2
    # runinfo は入力にできない
    assert cli.main(["report", str(tmp_path / "shape.runinfo.json"), "-o", out]) == 2


def test_traceback_env_keeps_exit_code_4(monkeypatch, capsys):
    """想定外の失敗は終了コード 4。環境変数 KBI_TRACEBACK=1 ではトレースバックも標準エラーに出し、終了コードは 4 のまま。"""
    def boom(a, argv):
        raise RuntimeError("boom")
    real = cli.build_parser

    def patched(*a, **k):
        ap = real(*a, **k)
        ap._subparsers._group_actions[0].choices["report"].set_defaults(fn=boom)
        return ap
    monkeypatch.setattr(cli, "build_parser", patched)
    argv = ["report", "r.json", "-o", "o.json"]
    monkeypatch.delenv("KBI_TRACEBACK", raising=False)
    assert cli.main(argv) == 4
    err = capsys.readouterr().err
    assert "RuntimeError: boom" in err and "Traceback" not in err
    monkeypatch.setenv("KBI_TRACEBACK", "1")
    assert cli.main(argv) == 4
    err = capsys.readouterr().err
    assert "Traceback (most recent call last)" in err and err.rstrip().endswith("RuntimeError: boom")
