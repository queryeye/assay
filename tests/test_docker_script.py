"""scripts/assay-docker (閉じた設定でコンテナを起動するスクリプト) の確認。

既定のテストは docker を呼ばない: ``ASSAY_DOCKER_DRY_RUN=1`` で、起動するはずのコマンドを 1 行に 1 引数で
出させ、必ず付けるオプションが落ちていないこと・入力が読み取り専用で渡ること・指定の誤りで閉じた設定が
外れないことを確かめる。

実際にコンテナを起動する確認は ``ASSAY_DOCKER_TEST=1`` (と ``ASSAY_DOCKER_IMAGE``。既定 assay-local) を
付けたときだけ走る (既定では skip)。イメージは先に ``docker build -t assay-local .`` で組み立てておく。

スクリプトは公開側では ``scripts/assay-docker``、開発用のリポジトリでは ``public/scripts/assay-docker`` にある。
"""
import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _script():
    for p in (os.path.join(ROOT, "scripts", "assay-docker"), os.path.join(ROOT, "public", "scripts", "assay-docker")):
        if os.path.exists(p):
            return p
    return None


SCRIPT = _script()
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(SCRIPT is None or BASH is None or os.name != "posix",
                                reason="scripts/assay-docker か bash が無い (POSIX の環境だけで確かめる)")

REQUIRED = ["--rm", "--network", "none", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--read-only"]


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if not k.startswith("ASSAY_DOCKER")}
    env["ASSAY_DOCKER_DRY_RUN"] = "1"
    env["ASSAY_DOCKER"] = "docker-not-called"
    env.update(kw)
    return env


def _run(args, **kw):
    return subprocess.run([BASH, SCRIPT] + list(args), env=_env(**kw), capture_output=True, text=True)


def _dirs(tmp_path):
    a = tmp_path / "base"
    b = tmp_path / "deriv"
    o = tmp_path / "reports"
    a.mkdir()
    b.mkdir()
    return a, b, o


def _contains_seq(xs, seq):
    return any(xs[i:i + len(seq)] == seq for i in range(len(xs) - len(seq) + 1))


def test_required_options_and_mounts(tmp_path):
    a, b, o = _dirs(tmp_path)
    r = _run(["--in", str(a), "--in", str(b), "--out", str(o), "--",
              "files", "/in/base", "/in/deriv", "-o", "files.json"])
    assert r.returncode == 0, r.stderr
    argv = r.stdout.splitlines()
    assert argv[:2] == ["docker-not-called", "run"]
    image_at = argv.index("assay-local")
    opts, rest = argv[:image_at], argv[image_at + 1:]
    assert rest == ["files", "/in/base", "/in/deriv", "-o", "files.json"]
    for x in REQUIRED:
        assert x in opts
    assert _contains_seq(opts, ["--network", "none"])
    assert _contains_seq(opts, ["--cap-drop", "ALL"])
    assert _contains_seq(opts, ["--security-opt", "no-new-privileges"])
    assert _contains_seq(opts, ["--user", f"{os.getuid()}:{os.getgid()}"])
    assert _contains_seq(opts, ["--memory", "8g"])
    assert _contains_seq(opts, ["--memory-swap", "8g"])
    assert _contains_seq(opts, ["--pids-limit", "512"])
    assert any(x.startswith("/tmp:rw,noexec,nosuid,nodev,size=") for x in opts)
    mounts = [opts[i + 1] for i, x in enumerate(opts) if x == "--mount"]
    real = os.path.realpath
    assert f"type=bind,source={real(a)},target=/in/base,readonly" in mounts
    assert f"type=bind,source={real(b)},target=/in/deriv,readonly" in mounts
    assert f"type=bind,source={real(o)},target=/out" in mounts
    assert len(mounts) == 3
    # 入力の束ね方はすべて読み取り専用 (出力先だけが書き込み可)
    assert all(m.endswith(",readonly") for m in mounts if ",target=/in/" in m)
    assert o.is_dir()     # 出力先は無ければ作る
    # docker の任意のオプションを受け付ける口が無い (-v・--network・--privileged などは assay の引数として後ろへ行く)
    assert "-v" not in opts and "--privileged" not in opts and "--volume" not in opts


def test_limits_from_env(tmp_path):
    a, _, o = _dirs(tmp_path)
    r = _run(["--in", str(a), "--out", str(o), "--version"],
             ASSAY_DOCKER_MEMORY="2g", ASSAY_DOCKER_PIDS="64", ASSAY_DOCKER_TMP_SIZE="32m",
             ASSAY_DOCKER_IMAGE="assay-local:dev")
    assert r.returncode == 0, r.stderr
    argv = r.stdout.splitlines()
    assert _contains_seq(argv, ["--memory", "2g"]) and _contains_seq(argv, ["--pids-limit", "64"])
    assert "/tmp:rw,noexec,nosuid,nodev,size=32m" in argv
    assert argv[-2:] == ["assay-local:dev", "--version"]


@pytest.mark.parametrize("env", [
    {"ASSAY_DOCKER_MEMORY": "0"}, {"ASSAY_DOCKER_MEMORY": "-1"}, {"ASSAY_DOCKER_MEMORY": "8g --privileged"},
    {"ASSAY_DOCKER_PIDS": "-1"}, {"ASSAY_DOCKER_PIDS": "0"}, {"ASSAY_DOCKER_TMP_SIZE": "1g,exec"},
    {"ASSAY_DOCKER_USER": "0:0"}, {"ASSAY_DOCKER_USER": "000:1000"}, {"ASSAY_DOCKER_USER": "root"},
    {"ASSAY_DOCKER_USER": "1000"}, {"ASSAY_DOCKER_IMAGE": "--privileged"},
])
def test_bad_env_is_rejected(tmp_path, env):
    a, _, o = _dirs(tmp_path)
    r = _run(["--in", str(a), "--out", str(o), "--version"], **env)
    assert r.returncode == 2
    assert r.stdout == ""


def test_out_overlapping_in_is_rejected(tmp_path):
    a, _, _ = _dirs(tmp_path)
    (a / "sub").mkdir()
    for out in (a, a / "sub", tmp_path):           # 同じ・入力の下・入力の親
        r = _run(["--in", str(a), "--out", str(out), "--version"])
        assert r.returncode == 2, out
        assert "overlaps" in r.stderr
    # まだ無い出力先が入力の下にあるときは、作る前に止める (入力のフォルダに何も作らない)
    r = _run(["--in", str(a), "--out", str(a / "new_out"), "--version"])
    assert r.returncode == 2 and "overlaps" in r.stderr
    assert sorted(os.listdir(a)) == ["sub"]
    # 親のフォルダが無い出力先は作らない
    r = _run(["--in", str(a), "--out", str(tmp_path / "no" / "such"), "--version"])
    assert r.returncode == 2 and not (tmp_path / "no").exists()


def test_out_overlap_through_symlink_is_rejected(tmp_path):
    a, _, _ = _dirs(tmp_path)
    link = tmp_path / "link_to_base"
    link.symlink_to(a)
    r = _run(["--in", str(a), "--out", str(link), "--version"])
    assert r.returncode == 2 and "overlaps" in r.stderr


def test_input_name_rules(tmp_path):
    a, _, o = _dirs(tmp_path)
    other = tmp_path / "x"
    other.mkdir()
    (other / "base").mkdir()
    r = _run(["--in", str(a), "--in", str(other / "base"), "--out", str(o), "--version"])
    assert r.returncode == 2 and "same last name" in r.stderr
    r = _run(["--in", str(tmp_path / "missing"), "--version"])
    assert r.returncode == 2
    comma = tmp_path / "a,b"
    comma.mkdir()
    r = _run(["--in", str(comma), "--version"])
    assert r.returncode == 2


def test_input_file_is_mounted_by_name(tmp_path):
    f = tmp_path / "model.gguf"
    f.write_bytes(b"")
    o = tmp_path / "reports"
    r = _run(["--in", str(f), "--out", str(o), "files", "--no-base", "/in/model.gguf", "-o", "g.json"])
    assert r.returncode == 0, r.stderr
    assert f"type=bind,source={os.path.realpath(f)},target=/in/model.gguf,readonly" in r.stdout.splitlines()


def test_without_out_nothing_is_writable(tmp_path):
    a, _, _ = _dirs(tmp_path)
    r = _run(["--in", str(a), "--version"])
    assert r.returncode == 0, r.stderr
    mounts = [x for x in r.stdout.splitlines() if x.startswith("type=bind")]
    assert mounts == [f"type=bind,source={os.path.realpath(a)},target=/in/base,readonly"]


# --- 実際にコンテナを起動する確認 (既定では skip) ---

DOCKER_TEST = os.environ.get("ASSAY_DOCKER_TEST") == "1"
needs_docker = pytest.mark.skipif(not DOCKER_TEST or shutil.which(os.environ.get("ASSAY_DOCKER", "docker")) is None,
                                  reason="コンテナを起動する確認 (ASSAY_DOCKER_TEST=1 で有効化。イメージは先に組み立てる)")


def _live(args):
    env = {k: v for k, v in os.environ.items() if k != "ASSAY_DOCKER_DRY_RUN"}
    return subprocess.run([BASH, SCRIPT] + list(args), env=env, capture_output=True, text=True, timeout=600)


@needs_docker
def test_live_files_and_shape(tmp_path):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _synth import make_pair    # noqa: E402  (合成の safetensors の組)

    src = tmp_path / "synth"
    a, b, _, _ = make_pair(src)
    o = tmp_path / "reports"
    r = _live(["--in", str(a), "--in", str(b), "--out", str(o), "--",
               "files", "/in/base", "/in/deriv", "-o", "files.json", "--no-external"])
    assert r.returncode in (0, 1), r.stderr
    rep = json.loads((o / "files.json").read_bytes())
    assert rep
    st = os.stat(o / "files.json")
    assert (st.st_uid, st.st_gid) == (os.getuid(), os.getgid())
    r = _live(["--in", str(a), "--in", str(b), "--out", str(o), "--",
               "shape", "/in/base", "/in/deriv", "-o", "shape.json", "-q"])
    assert r.returncode in (0, 1, 3), r.stderr
    assert (o / "shape.json").exists()


@needs_docker
def test_live_isolation(tmp_path):
    a, _, o = _dirs(tmp_path)
    (a / "keep.txt").write_text("x")
    probe = ("import os, socket\n"
             "r = {'uid': os.getuid()}\n"
             "for name, path in (('in', '/in/base/new.txt'), ('root', '/new.txt'), ('usr', '/usr/new.txt')):\n"
             "    try:\n"
             "        open(path, 'w').close(); r[name] = 'writable'\n"
             "    except OSError as e:\n"
             "        r[name] = type(e).__name__\n"
             "try:\n"
             "    socket.create_connection(('1.1.1.1', 443), timeout=3); r['net'] = 'connected'\n"
             "except OSError as e:\n"
             "    r['net'] = type(e).__name__\n"
             "open('/out/probe.txt', 'w').write(repr(r))\n"
             "print(r)\n")
    script = tmp_path / "probe_src"
    script.mkdir()
    (script / "probe.py").write_text(probe)
    env = dict(os.environ)
    cmd = [BASH, SCRIPT, "--in", str(a), "--in", str(script), "--out", str(o), "--"]
    # ENTRYPOINT は assay なので、probe はイメージの python で走らせる (スクリプトの固定のオプションはそのまま)
    eng = os.environ.get("ASSAY_DOCKER", "docker")
    dry = subprocess.run(cmd + ["--version"], env=dict(env, ASSAY_DOCKER_DRY_RUN="1"),
                         capture_output=True, text=True, check=True).stdout.splitlines()
    img = os.environ.get("ASSAY_DOCKER_IMAGE", "assay-local")
    at = dry.index(img)
    live = [eng] + dry[1:at] + ["--entrypoint", "python", img, "/in/probe_src/probe.py"]
    r = subprocess.run(live, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "'uid': %d" % os.getuid() in r.stdout
    assert "'in': 'writable'" not in r.stdout
    assert "'root': 'writable'" not in r.stdout
    assert "'usr': 'writable'" not in r.stdout
    assert "'net': 'connected'" not in r.stdout
    assert sorted(os.listdir(a)) == ["keep.txt"]
