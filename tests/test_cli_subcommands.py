"""CLI のサブコマンドの出し分け (kbi/cli.py の SUBCOMMAND_MODULES / available_subcommands) の単体テスト。

検査モジュールのファイルが配布物に無いサブコマンドは登録しない (使えないサブコマンドを見せない)。
files・shape・report はこのパッケージ自身が登録し、report は常に最後に並ぶ。モデルは実行しない。
"""
import os
import re
import shutil
import subprocess
import sys

from kbi import cli, reporting

CORE_SUBS = ("files", "shape", "report")
PKG = os.path.dirname(os.path.abspath(cli.__file__))
# files / shape / report だけを含む配布物に入るファイル (パッケージからの相対パス)
CORE_FILES = ("__init__.py", "__main__.py", "cli.py", "reporting.py",
                 "adapters/__init__.py", "adapters/gemma4.py", "adapters/generic.py", "adapters/llama.py",
                 "checks/__init__.py", "checks/code_scan.py", "checks/files.py", "checks/shape.py", "checks/shape_adapter.py",
                 "checks/template_markers.py",
                 "core/__init__.py", "core/applicability.py", "core/profile.py", "core/coverage_guide.py", "core/declare.py",
                 "core/determinism.py", "core/direction.py",
                 "core/finding_guide.py",
                 "core/gguf_layout.py", "core/infile.py", "core/io_gguf.py", "core/io_safetensors.py", "core/json_schema.py",
                 "core/limits.py", "core/safetensors_layout.py", "core/safetext.py", "core/svd.py")
_KEEP = {"checks.files", "checks.shape", "reporting"}
_LINE = re.compile(r"^    (\S+)(?: {2,}|$)")


def _listed(help_text: str) -> set:
    """--help の「サブコマンド」の一覧に出た名前 (4 字下げの行の先頭の語。折り返しの行は数えない)。"""
    names, inside = set(), False
    for line in help_text.splitlines():
        if line.startswith("positional arguments"):
            inside = True
            continue
        if inside and line and not line.startswith(" "):
            break
        m = _LINE.match(line) if inside else None
        if m and m.group(1) != "<サブコマンド>":
            names.add(m.group(1))
    return names


def test_table_has_core_subcommands():
    assert set(CORE_SUBS) <= set(cli.SUBCOMMAND_HELP)
    assert tuple(cli.SUBCOMMAND_HELP)[:2] == ("files", "shape") and tuple(cli.SUBCOMMAND_HELP)[-1] == "report"
    assert set(cli.SUBCOMMAND_MODULES) == set(cli.SUBCOMMAND_HELP) == set(cli.SUBCOMMAND_SETUP)
    assert all(cli.SUBCOMMAND_MODULES[s] for s in cli.SUBCOMMAND_HELP)


def test_files_shape_report_need_only_their_modules():
    """files / shape / report はほかの検査のモジュールを要しない (この 3 つだけの配布物の前提)。"""
    assert cli.SUBCOMMAND_MODULES["files"] == ("checks.files",)
    assert cli.SUBCOMMAND_MODULES["shape"] == ("checks.shape",)
    assert cli.SUBCOMMAND_MODULES["report"] == ("reporting",)


def test_registered_subcommands_are_listed(capsys):
    assert cli.main(["--help"]) == 0
    assert _listed(capsys.readouterr().out) == set(cli.available_subcommands())
    assert set(CORE_SUBS) <= set(cli.available_subcommands())


def test_available_follows_module_files_core(monkeypatch):
    monkeypatch.setattr(cli, "_module_file_exists", lambda rel: rel in _KEEP)
    assert cli.available_subcommands() == CORE_SUBS


def test_only_core_modules_registers_three(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "_module_file_exists", lambda rel: rel in _KEEP)
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert _listed(out) == set(CORE_SUBS)
    assert "終了コード" in out
    for sub in CORE_SUBS:
        assert cli.main([sub, "--help"]) == 0
    capsys.readouterr()
    assert cli.main(["nosuch", "B", "D", "-o", str(tmp_path / "o.json")]) == 2
    assert "invalid choice" in capsys.readouterr().err
    assert not (tmp_path / "o.json").exists()


def test_explicit_available_argument(capsys):
    ap = cli.build_parser(available=("report",))
    ap.print_help()
    assert _listed(capsys.readouterr().out) == {"report"}


def test_unexpected_error_is_4(monkeypatch, tmp_path, capsys):
    """想定外の失敗は終了コード 4 (メッセージに例外の型と内容)。"""
    monkeypatch.setattr(cli, "_module_file_exists", lambda rel: rel in _KEEP)

    def boom(paths):
        raise RuntimeError("synthetic")
    monkeypatch.setattr(reporting, "load_reports", boom)
    assert cli.main(["report", str(tmp_path / "a.json"), "-o", str(tmp_path / "o.json")]) == 4
    assert "RuntimeError: synthetic" in capsys.readouterr().err


def test_files_shape_report_layout_in_subprocess(tmp_path):
    """files / shape / report のファイルだけを別の場所に複製したパッケージで、--help に 3 つだけが出て、
    ほかのサブコマンドは終了コード 2、files / report は動く (import の失敗が無く、複製の外の kbi を読まない)。"""
    dst = tmp_path / "site" / "kbi"
    for rel in CORE_FILES:
        os.makedirs(os.path.dirname(dst / rel), exist_ok=True)
        shutil.copyfile(os.path.join(PKG, rel), dst / rel)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(tmp_path / "site")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    def run(*args):
        return subprocess.run([sys.executable, "-m", "kbi", *args], cwd=str(tmp_path), env=env,
                              capture_output=True, text=True)
    r = run("--help")
    assert r.returncode == 0, r.stderr
    assert _listed(r.stdout) == set(CORE_SUBS)
    r = run("nosuch", "B", "D", "-o", "o.json")
    assert r.returncode == 2 and "invalid choice" in r.stderr
    code = ("import os, sys, kbi, kbi.cli as c; print(kbi.__file__); print(','.join(c.available_subcommands())); "
            "d = os.path.dirname(kbi.__file__); "
            "print(sorted(m for m, v in list(sys.modules.items()) if m.startswith('kbi') "
            "and not str(getattr(v, '__file__', '') or '').startswith(d)))")
    r = subprocess.run([sys.executable, "-c", code], cwd=str(tmp_path), env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = r.stdout.strip().splitlines()
    assert lines[0].startswith(str(dst))
    assert lines[1] == ",".join(CORE_SUBS) and lines[2] == "[]"
    os.makedirs(tmp_path / "a")
    os.makedirs(tmp_path / "b")
    r = run("files", "a", "b", "-o", "f.json", "-q", "--no-external")
    assert r.returncode == 0, r.stderr
    r = run("report", "f.json", "-o", "m.json")
    assert r.returncode == 0, r.stderr
