"""検査を止める・固めるための入力 (入れ子の深い JSON、名前つきパイプ・ソケット・デバイスへのリンク) の単体テスト。

どれも所見を出して最後まで終わること、読めた部分の検査は続くこと、普通の入力では何も増えないことを確かめる。
"""
import json
import os
import shutil
import signal
import socket

import numpy as np
import pytest

from _gguf_synth import f32_tensor, write_gguf
from _synth import write_safetensors
from kbi import cli
from kbi.checks import files as F
from kbi.core import io_safetensors as io
from kbi.core import json_schema, limits
from kbi.core import safetensors_layout as stl

CONFIG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}


@pytest.fixture(autouse=True)
def _no_hang():
    """名前つきパイプを開いて止まったら、テストの失敗にする。"""
    def stop(*_):
        raise AssertionError("the check waits on a file that is not a regular file")
    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(30)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, old)


def _nest(n, inner="1"):
    return '{"a":' * n + inner + "}" * n


def _folder(root, **files):
    os.makedirs(root)
    write_safetensors(f"{root}/model.safetensors", {"model.layers.0.w": np.zeros(8, dtype=np.float32)})
    for k, v in {"config.json": json.dumps(CONFIG), "tokenizer_config.json": '{"x": 1}', **files}.items():
        with open(f"{root}/{k}", "w") as fh:
            fh.write(v)
    return str(root)


def _run(b, d):
    rep = F.run_files(b, d, external=False)
    json_schema.validate_report(rep)
    return rep["results"]


def _got(res, *kinds):
    return [(f["level"], f["kind"], f["path"], f["detail"]) for f in res["findings"] if f["kind"] in kinds]


DEEP, SPECIAL = "json_nesting_too_deep", "special_file_present"
PARTLY, NONE = ({"max_depth": 100, "read": x} for x in ("partly", "none"))


# --------------------------------------------------------------------------- 入れ子の深い JSON

@pytest.mark.parametrize("name", ["config.json", "adapter_config.json", "tokenizer_config.json", "tokenizer.json",
                                  "special_tokens_map.json", "chat_template.json", "model.safetensors.index.json"])
@pytest.mark.parametrize("depth, detail", [(400, PARTLY), (200_000, NONE)])
def test_deep_json_is_reported_on_both_sides(tmp_path, name, depth, detail):
    plain, deep = _folder(tmp_path / "p"), _folder(tmp_path / "x", **{name: _nest(depth)})
    assert _got(_run(plain, deep), DEEP) == [("warning", DEEP, name, detail)]
    assert _got(_run(None, deep), DEEP) == [("warning", DEEP, name, detail)]
    assert _got(_run(deep, plain), DEEP) == [("warning", DEEP, f"base:{name}", detail)]
    assert len(_got(_run(deep, deep), DEEP)) == 2
    rows = _run(None, deep)["coverage_gaps"]["reasons"]["scan_truncated"]
    assert [(x["path"], x["source"]) for x in rows["items"]] == [(name, DEEP)] and DEEP in rows["guide"]["by_source"]


def test_the_part_above_the_limit_is_still_checked(tmp_path):
    cfg = json.dumps({**CONFIG, "rope_theta": 2, "auto_map": {"AutoModel": "m.X"}})
    b = _folder(tmp_path / "b")
    d = _folder(tmp_path / "d", **{"config.json": cfg[:-1] + ',"z":' + _nest(3000) + "}"})
    kinds = {f["kind"] for f in _run(b, d)["findings"]}
    assert {"config_remote_code", "config_unlisted_key_changed", DEEP} <= kinds
    assert _got(_run(None, d), "config_remote_code_present")


def test_two_deep_files_are_not_called_equal(tmp_path):
    """読まなかった部分だけが違う 2 つを「書式だけの違い」と言わない。"""
    for i, n in enumerate((400, 200_000)):
        b = _folder(tmp_path / f"b{i}", **{"config.json": _nest(n, "1")})
        d = _folder(tmp_path / f"d{i}", **{"config.json": _nest(n, "2")})
        res = _run(b, d)
        assert not _got(res, "config_format_only") and len(_got(res, DEEP)) == 2
        assert bool(_got(res, "config_unlisted_key_changed")) == (n == 400)


def test_depth_limit(tmp_path):
    n = limits.MAX_JSON_DEPTH
    for i, (text, over) in enumerate([(_nest(n), False), (_nest(n + 1), True), ("[" * n + "]" * n, False),
                                      ("[" * (n + 1) + "]" * (n + 1), True), ('{"a":[' + "[]," * 500 + "[]]}", False)]):
        d = _folder(tmp_path / str(i), **{"config.json": text})
        v, err = F._read_json(f"{d}/config.json")
        assert (err == F.JSON_TOO_DEEP) is over and v is not None
        assert (v == json.loads(text)) is not over
        assert bool(_got(_run(None, d), DEEP)) is over
    assert F._prune(7, "m") == (7, False)


def test_other_json_files_are_not_parsed(tmp_path):
    d = _folder(tmp_path / "d", **{"results.json": _nest(400), "note.jinja": "{" * 400})
    assert not _got(_run(None, d), DEEP)


def test_deep_safetensors_metadata(tmp_path):
    def st(root, meta):
        d = _folder(root)
        h = ('{"__metadata__":' + meta + "}").encode()
        with open(f"{d}/model.safetensors", "wb") as fh:
            fh.write(len(h).to_bytes(8, "little") + h)
        return d
    plain, deep = st(tmp_path / "p", '{"format":"pt"}'), st(tmp_path / "x", '{"a":' + _nest(3000) + "}")
    det = {**PARTLY, "in": "__metadata__"}
    assert _got(_run(None, deep), DEEP) == [("warning", DEEP, "model.safetensors", det)]
    assert _got(_run(plain, deep), DEEP) == [("warning", DEEP, "model.safetensors", {**det, "also_in_base": False})]
    assert _got(_run(deep, plain), DEEP) == [("notice", DEEP, "base:model.safetensors", {**det, "level_if_deriv": "warning"})]
    assert "metadata_too_deep" not in stl.inspect(f"{plain}/model.safetensors")["header"]
    n = limits.MAX_JSON_DEPTH
    assert [stl.too_deep(json.loads(_nest(k))) for k in (1, n, n + 1, n + 2)] == [False, False, True, True]


# --------------------------------------------------------------------------- 普通のファイルでないもの

NAMES = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "README.md", "model.safetensors",
         "model.safetensors.index.json", "a.gguf", "b.pkl", "c.py", "x.bin", "FETCH_MANIFEST.json", ".git/hook", ".cache/t/u",
         "sub/config.json")


def _pipe(d, name):
    p = os.path.join(d, name)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        os.unlink(p)
    os.mkfifo(p)


@pytest.mark.parametrize("name", NAMES)
def test_a_named_pipe_is_reported_and_not_opened(tmp_path, name):
    plain, x = _folder(tmp_path / "p"), _folder(tmp_path / "x")
    _pipe(x, name)
    det = {"kind": "fifo", "opened": False}
    assert _got(_run(plain, x), SPECIAL) == [("warning", SPECIAL, f"deriv:{name}", det)]
    assert _got(_run(None, x), SPECIAL) == [("warning", SPECIAL, f"deriv:{name}", det)]
    assert _got(_run(x, plain), SPECIAL) == [("notice", SPECIAL, f"base:{name}", det)]


def test_a_socket_is_reported(tmp_path, monkeypatch):
    d = _folder(tmp_path / "d")
    monkeypatch.chdir(d)                                    # ソケットのパスには長さの上限がある
    with socket.socket(socket.AF_UNIX) as s:
        s.bind("s.sock")
        assert _got(_run(None, d), SPECIAL) == [("warning", SPECIAL, "deriv:s.sock", {"kind": "socket", "opened": False})]


def test_kinds_of_special_files(tmp_path):
    assert F._special_type("/dev/null") == "char_device"
    assert F._special_type(str(tmp_path)) is None
    os.symlink("/dev/zero", tmp_path / "l")
    assert F._special_type(str(tmp_path / "l")) is None     # リンクは symlink_present の側で扱う


def test_links_to_devices_are_not_opened(tmp_path):
    plain, x = _folder(tmp_path / "p"), _folder(tmp_path / "x")
    names = ("config.json", "tokenizer.json", "model.safetensors", "model.safetensors.index.json")
    for n in names:
        if os.path.exists(f"{x}/{n}"):
            os.unlink(f"{x}/{n}")
        os.symlink("/dev/zero", f"{x}/{n}")
    for b, d in ((plain, x), (x, plain), (None, x)):
        assert len(_got(_run(b, d), "symlink_present")) == len(names)
    assert F._read_json(f"{x}/config.json") == (None, "NotRegularFile")
    assert F._read_json(x) == (None, "IsADirectoryError") and F._read_json(f"{x}/none") == (None, "FileNotFoundError")


def test_safetensors_index_refuses_special_files(tmp_path):
    d = _folder(tmp_path / "d")
    _pipe(d, "model.safetensors.index.json")
    assert io.ShardIndex.from_dir(d).index_json_mismatch == [
        {"problem": "index_json_unreadable", "detail": "not a regular file"}]
    _pipe(d, "model.safetensors")
    with pytest.raises(io.SafetensorsFormatError, match="not a regular file"):
        io.ShardIndex.from_dir(d)


# --------------------------------------------------------------------------- GGUF 1 本で渡したとき、画面と終了コード

def _gguf(path):
    write_gguf(str(path), [f32_tensor("token_embd.weight", 4)],
               strings={"general.architecture": "llama", "tokenizer.ggml.model": "gpt2"},
               kv=[("tokenizer.ggml.tokens", (9, 8), ["a", "b"]), ("tokenizer.ggml.token_type", (9, 5), [1, 1])])
    return str(path)


def test_single_gguf(tmp_path):
    pytest.importorskip("gguf")
    g = _gguf(tmp_path / "q.gguf")
    b = _folder(tmp_path / "b", **{"config.json": _nest(400), "generation_config.json": _nest(200_000)})
    for n in ("tokenizer.json", "README.md", "sub/x.gguf"):
        _pipe(b, n)
    res = F.run_files_gguf(b, g)["results"]
    assert {(p, d["read"]) for _, _, p, d in _got(res, DEEP)} == {("base:config.json", "partly"),
                                                                  ("base:generation_config.json", "none")}
    assert {(lv, p) for lv, _, p, _ in _got(res, SPECIAL)} == {("notice", "base:tokenizer.json"), ("notice", "base:README.md"),
                                                               ("notice", "base:sub/x.gguf")}
    _pipe(str(tmp_path), "f.gguf")
    res = F.run_files_gguf(str(tmp_path / "f.gguf"), g)["results"]
    assert _got(res, "gguf_unreadable") == [("warning", "gguf_unreadable", "base:f.gguf",
                                             {"error": "GGUFLayoutError", "reason": "not_a_regular_file"})]
    assert res["status"] == "not_compared" and "error" not in res["profile"]


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_exit_codes(tmp_path, capsys, lang):
    b, d = _folder(tmp_path / "b"), _folder(tmp_path / "d", **{"config.json": _nest(3000)})
    f = _folder(tmp_path / "f")
    _pipe(f, "README.md")
    out = str(tmp_path / "o.json")
    for args in ((b, d), ("--no-base", d), (d, b), (b, f), ("--no-base", f)):
        assert cli.main(["--lang", lang, "files", *args, "--no-external", "-o", out]) == 1, args
    assert cli.main(["--lang", lang, "files", f, b, "--no-external", "-o", out]) == 0       # 原盤側だけなら notice
    capsys.readouterr()


def test_plain_folders_get_nothing_new(tmp_path):
    b = _folder(tmp_path / "b")
    shutil.copytree(b, tmp_path / "d")
    res = _run(b, str(tmp_path / "d"))
    assert not _got(res, DEEP, SPECIAL) and "special" not in json.dumps(res["presence"])
    assert res["status"] == "identical"
