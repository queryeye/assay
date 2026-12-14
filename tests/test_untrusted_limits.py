"""信頼できない入力に対する道具の堅さ: 資源の上限、chat template の描画の上限、画面と Markdown の無害化、依存の版。

上限の確認は、``kbi.core.limits`` の値を小さく差し替えて (monkeypatch) 行い、大きなファイルや重い入力は作らない。
入力は手で組んだ無害な小さなバイト列だけ (pickle は標準の ``pickle.dumps`` で作った数のリスト。どこでも読み込まない)。
"""
import json
import os
import pickle
import struct
import sys
import threading
import zipfile

import numpy as np
import pytest

from kbi import cli, reporting
from kbi.checks import code_scan as C
from kbi.checks import files as F
from kbi.checks import template_markers as T
from kbi.core import determinism, gguf_layout as GL, io_safetensors as io, json_schema, limits
from kbi.core import safetensors_layout as STL
from kbi.core.safetext import md_text, md_value, screen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gguf_synth import ARRAY, STRING, f32_tensor, write_gguf  # noqa: E402
from _synth import write_safetensors  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESC, RLO, CSI_C1 = "\x1b", "\u202e", "\x9b"


def _run(d, **kw):
    kw.setdefault("manifest_name", None)
    kw.setdefault("external", False)
    rep = F.run_files(None, str(d), **kw)
    json_schema.validate_report(rep)
    return rep


def _kinds(rep, path=None):
    return {(f["level"], f["kind"]) for f in rep["results"]["findings"] if path is None or f["path"] == path}


def _detail(rep, kind):
    return [f["detail"] for f in rep["results"]["findings"] if f["kind"] == kind]


# --------------------------------------------------------------------------- 上限の値そのもの

def test_limits_leave_room_for_legitimate_releases():
    """正当な配布物 (層の数は数百、語彙 25 万語、数百 KB のテンプレート、次元数 4 前後) が届かない値であること。"""
    assert limits.MAX_GGUF_BLOCK_COUNT >= 1024
    assert limits.MAX_GGUF_KV_ARRAY_ELEMENTS >= 8 * 262144
    assert limits.MAX_GGUF_KV_TOTAL_ELEMENTS >= 4 * limits.MAX_GGUF_KV_ARRAY_ELEMENTS
    assert limits.MAX_CHAT_TEMPLATE_CHARS >= 1 << 20
    assert limits.MAX_SAFETENSORS_NDIM >= 8
    assert limits.MAX_CODE_PARSE_BYTES == 1 << 20 and C.MAX_BYTES == limits.MAX_CODE_PARSE_BYTES
    assert limits.DEFAULT_MAX_PICKLE_BYTES == 256 << 20


def test_cli_default_max_pickle_bytes():
    a = cli.build_parser().parse_args(["files", "A", "B", "-o", "o.json"])
    assert a.max_pickle_bytes == limits.DEFAULT_MAX_PICKLE_BYTES


# --------------------------------------------------------------------------- 依存の版 (pyproject)

def check_dependency_floors(p):
    """pyproject.toml の依存の下限 (と transformers の上限)。"""
    tomllib = pytest.importorskip("tomllib")
    with open(p, "rb") as fh:
        proj = tomllib.load(fh)["project"]
    deps = proj["dependencies"]
    extras = proj["optional-dependencies"]
    assert "picklescan>=1.0" in deps, p
    assert "jinja2>=3.1.6" in extras["hf"] and "jinja2>=3.1.6" in extras["run"], p
    assert "llama-cpp-python>=0.3.37" in extras["run"], p
    assert "transformers>=5.23,<5.40" in extras["hf"], p


def test_dependency_floors_in_pyproject():
    p = os.path.join(ROOT, "pyproject.toml")
    if not os.path.exists(p):
        pytest.skip("pyproject.toml is not at the repository root")
    check_dependency_floors(p)


def test_picklescan_api_used_by_files():
    """files が使う picklescan の呼び方 (scan_file_path(path) と結果の属性) が入っている版にあること。"""
    ps = pytest.importorskip("picklescan.scanner")
    import inspect
    assert list(inspect.signature(ps.scan_file_path).parameters)[0] == "path"
    r = ps.ScanResult([])
    for a in ("globals", "scanned_files", "infected_files", "issues_count", "suspicious_count", "scan_err"):
        assert hasattr(r, a), a


# --------------------------------------------------------------------------- chat template の描画

base = pytest.importorskip("kbi.runners.base")
MSGS = [{"role": "user", "content": "hi"}]


def _plain_render(template, messages):
    """上限を置かない描画 (比べる相手)。"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def tojson(x, indent=None, ensure_ascii=False, separators=None, sort_keys=False):
        return json.dumps(x, indent=indent, ensure_ascii=ensure_ascii, separators=separators, sort_keys=sort_keys)
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    return env.from_string(template).render(messages=messages, bos_token="<s>", eos_token="</s>",
                                            add_generation_prompt=True, date_string=base.DEFAULT_DATE_STRING)


def test_render_with_limits_is_identical_to_plain_render():
    t = ("{{ bos_token }}{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = ns.n + 1 %}"
         "<|{{ m['role'] }}|>{{ m['content'] | trim }}{{ '\\n' * 2 }}{% endfor %}"
         "{{ ns.n }}{{ messages | tojson }}{{ '%s-%d' | format('x', 7) }}{{ 'ab'.center(6) }}"
         "{{ 'a,b' .split(',') | join('+') }}{{ (2 ** 10) }}{{ [1, 2] + [3] }}{{ 'x' ~ 'y' }}"
         "{% if add_generation_prompt %}<|assistant|>{% endif %}")
    assert base.render_chat(t, MSGS, "<s>", "</s>") == _plain_render(t, MSGS)


@pytest.mark.parametrize("tpl", [
    "{{ x | default('d') }}",
    "{% if enable_thinking | default(true) %}T{% else %}F{% endif %}",
    "{{ x | length }}",
    "{{ x | tojson }}",
    "{{ x | default([]) | length }}{{ x | string }}{{ x | lower }}",
    "{% set t = tools | default(none) %}{% if t %}T{% endif %}{{ (x | default({})).items() | list }}",
    "{{ x.y | default('n') }}",
])
def test_filters_on_undefined_variables_render_as_without_limits(tpl):
    """未定義の変数にフィルタをかける式も、上限を置かない描画と同じ結果 (同じ例外の型) になる。"""
    def run(f):
        try:
            return ("ok", f())
        except Exception as e:                  # noqa: BLE001
            return (type(e).__name__, str(e))
    assert run(lambda: base.render_chat(tpl, MSGS, "<s>", "</s>")) == run(lambda: _plain_render(tpl, MSGS))


def test_old_jinja2_is_refused_with_exit_2(monkeypatch, tmp_path):
    import importlib.metadata as md
    real = md.version
    monkeypatch.setattr(md, "version", lambda name: "3.1.5" if name == "jinja2" else real(name))
    with pytest.raises(base.ChatTemplateError) as ei:
        base.render_chat("{{ 1 }}", MSGS)
    assert "3.1.6" in str(ei.value) and "3.1.6" in ei.value.en
    assert base.ChatTemplateError in cli._usage_error_types()
    monkeypatch.setattr(md, "version", lambda name: "3.1.6" if name == "jinja2" else real(name))
    assert base.render_chat("{{ 1 }}", MSGS) == "1"


def test_jinja2_version_comes_from_the_package_record(monkeypatch):
    """版はパッケージの記録から取る (モジュールの ``__version__`` が無くても同じ)。"""
    import importlib.metadata as md
    import jinja2
    monkeypatch.delattr(jinja2, "__version__", raising=False)
    assert base._jinja2_version(jinja2) == md.version("jinja2")
    assert base.render_chat("{{ 1 }}", MSGS) == "1"


def test_template_size_limit(monkeypatch):
    monkeypatch.setattr(limits, "MAX_CHAT_TEMPLATE_CHARS", 10)
    with pytest.raises(base.ChatTemplateError, match="大きすぎる"):
        base.render_chat("{{ 'abcdefghij' }}", MSGS)


def test_rendered_size_limit(monkeypatch):
    monkeypatch.setattr(limits, "MAX_RENDERED_CHARS", 20)
    with pytest.raises(base.ChatTemplateError) as ei:
        base.render_chat("{% for i in range(30) %}ab{% endfor %}", MSGS)
    assert "rendered text exceeds" in ei.value.en


@pytest.mark.parametrize("tpl", [
    "{{ 'ab' * 40 }}",
    "{{ 'x'.center(100) }}",
    "{{ 'x' | center(100) }}",
    "{{ [1] * 100 }}",
    "{% set ns = namespace(s='abcd') %}{% for i in range(8) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}",
    "{{ 'abc' | replace('', 'zzzzzzzzzzzzzzzzzzzz') }}",
    "{{ '{:>200}'.format(1) }}" .replace("200", "123456789"),
    "{{ 2 ** 5000 }}",
    "{% set a = 'abcdefghij' %}{% set a = a ~ a ~ a %}{% set a = a ~ a %}{{ a | length }}",
    "{{ '%060d' % 1 }}",
    "{{ '%*d' % (100, 1) }}",
    "{{ '{:{}}'.format(1, 100) }}",
    "{{ '%(a)s' % {'a': 'x' * 40} ~ 'y' * 20 }}",
])
def test_sequence_and_power_limits(monkeypatch, tpl):
    monkeypatch.setattr(limits, "MAX_RENDER_SEQUENCE", 50)
    with pytest.raises(base.ChatTemplateError, match="描画を止めた"):
        base.render_chat(tpl, MSGS)


@pytest.mark.parametrize("tpl", [
    "{{ (7 ** 40) ** 40 }}",
    "{% set a = 7 ** 30 %}{{ a * a * a * a * a }}",
    "{% set ns = namespace(n=3) %}{% for i in range(20) %}{% set ns.n = ns.n * ns.n %}{% endfor %}",
])
def test_integer_size_limit(monkeypatch, tpl):
    monkeypatch.setattr(limits, "MAX_RENDER_INT_BITS", 256)
    with pytest.raises(base.ChatTemplateError) as ei:
        base.render_chat(tpl, MSGS)
    assert "256" in str(ei.value) and "bits" in ei.value.en
    assert base.render_chat("{{ 7 ** 40 }}", MSGS) == str(7 ** 40)


@pytest.mark.parametrize("tpl", [
    "{% set b %}{% for i in range(30) %}ab{% endfor %}{% endset %}{{ b | length }}",
    "{% macro m() %}{% for i in range(30) %}ab{% endfor %}{% endmacro %}{{ m() | length }}",
    "{% filter upper %}{% for i in range(30) %}ab{% endfor %}{% endfilter %}",
])
def test_block_output_counts_toward_the_rendered_size(monkeypatch, tpl):
    """ブロックに溜める出力 (set ブロック・マクロ・filter ブロック) も描画の結果の大きさに数える。"""
    monkeypatch.setattr(limits, "MAX_RENDERED_CHARS", 20)
    with pytest.raises(base.ChatTemplateError) as ei:
        base.render_chat(tpl, MSGS)
    assert "rendered text exceeds" in ei.value.en


def test_blocks_and_concatenation_render_as_without_limits():
    t = ("{% set b %}{{ messages[0]['content'] }}-{{ 'a' ~ 1 ~ none }}{% endset %}{{ b }}"
         "{% macro m(x) %}<{{ x }}>{% endmacro %}{{ m('q') }}{% filter upper %}abc{% endfilter %}"
         "{{ '%05d|%s' % (3, 'z') }}{{ '%(k)s' % {'k': 'v'} }}{{ 2 ** 70 * 3 }}{{ 10 % 3 }}")
    assert base.render_chat(t, MSGS, "<s>", "</s>") == _plain_render(t, MSGS)


GEN_TPL = ("{% for m in messages %}<|{{ m['role'] }}|>"
           "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|end|>{% endgeneration %}"
           "{% else %}{{ m['content'] }}<|end|>{% endif %}{% endfor %}"
           "{% if add_generation_prompt %}<|assistant|>{% endif %}")


def test_generation_tag_renders_its_body_unchanged():
    """``{% generation %}`` … ``{% endgeneration %}`` (学習用の印) は素通しにする: タグを除いたテンプレートと同じ結果。"""
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "x"}]
    plain = GEN_TPL.replace("{% generation %}", "").replace("{% endgeneration %}", "")
    assert base.render_chat(GEN_TPL, msgs, "<s>", "</s>") == _plain_render(plain, msgs)
    assert "<|assistant|>yo<|end|>" in base.render_chat(GEN_TPL, msgs)
    # 中で set した変数は外に漏らさない (transformers の扱いと同じ)。入れ子にもできる
    t = "{% set a = 1 %}{% generation %}{% set a = 2 %}{{ a }}{% generation %}[{{ a }}]{% endgeneration %}{% endgeneration %}{{ a }}"
    assert base.render_chat(t, MSGS) == "2[2]1"


def test_generation_tag_keeps_the_render_limits(monkeypatch):
    """タグの中でも描画の上限 (結果の大きさ・繰り返し・サンドボックス) は同じに掛かる。"""
    monkeypatch.setattr(limits, "MAX_RENDERED_CHARS", 20)
    with pytest.raises(base.ChatTemplateError) as ei:
        base.render_chat("{% generation %}{% for i in range(30) %}ab{% endfor %}{% endgeneration %}", MSGS)
    assert "rendered text exceeds" in ei.value.en
    monkeypatch.undo()
    monkeypatch.setattr(limits, "MAX_RENDER_SEQUENCE", 50)
    with pytest.raises(base.ChatTemplateError, match="描画を止めた"):
        base.render_chat("{% generation %}{{ 'ab' * 40 }}{% endgeneration %}", MSGS)
    monkeypatch.undo()
    from jinja2.exceptions import SecurityError
    with pytest.raises(SecurityError):
        base.render_chat("{% generation %}{{ ''.__class__.__mro__ }}{% endgeneration %}", MSGS)
    # 閉じていないタグは、これまでどおり構文の誤りで止める (黙って描画しない)
    from jinja2.exceptions import TemplateSyntaxError
    with pytest.raises(TemplateSyntaxError):
        base.render_chat("{% generation %}abc", MSGS)


def test_timeout_while_starting_the_watcher_is_a_one_line_error(monkeypatch):
    """見張りを立てている途中に時間切れの例外が届いても、render_chat の外へは 1 行の文 (ChatTemplateError) で出る。"""
    def start(self):
        raise base._RenderTimeout()
    monkeypatch.setattr(base._Deadline, "start", start)
    with pytest.raises(base.ChatTemplateError, match="時間の上限"):
        base.render_chat("{{ 1 }}", MSGS)


def test_time_limit_main_thread_and_other_thread(monkeypatch):
    monkeypatch.setattr(limits, "MAX_RENDER_SECONDS", 0.2)
    slow = "{% for i in range(100000) %}{% for j in range(100000) %}{% endfor %}{% endfor %}"
    with pytest.raises(base.ChatTemplateError, match="時間の上限"):
        base.render_chat(slow, MSGS)
    got = []

    def run():
        try:
            base.render_chat(slow, MSGS)
        except base.ChatTemplateError as e:
            got.append(e.en)
    th = threading.Thread(target=run)
    th.start()
    th.join(20)
    assert not th.is_alive() and got and "longer than the limit" in got[0]
    # 時間切れの後も、次の描画は普通に動く (投げ込んだ例外が残らない)
    assert base.render_chat("{{ 1 + 1 }}", MSGS) == "2"


def test_time_limit_without_async_exception(monkeypatch):
    """スレッドに例外を投げ込めない処理系でも、描画の途中の確かめで止まる。"""
    monkeypatch.setattr(base, "_SET_ASYNC_EXC", None)
    monkeypatch.setattr(limits, "MAX_RENDER_SECONDS", 0.2)
    with pytest.raises(base.ChatTemplateError, match="時間の上限"):
        base.render_chat("{% for i in range(100000) %}{% for j in range(100000) %}{{ '' }}{% endfor %}{% endfor %}",
                         MSGS)


# --------------------------------------------------------------------------- 画面と Markdown の無害化

def test_screen_neutralizes_control_and_bidi():
    s = screen("a" + ESC + "[2J" + CSI_C1 + RLO + "\u2066b\n\t\x7f")
    assert ESC not in s and RLO not in s and CSI_C1 not in s and "\u2066" not in s and "\n" not in s
    assert "\\x1b[2J" in s and "\\x9b" in s and "\\u202e" in s and "\\u2066" in s and "\\x0a" in s
    assert screen("x" * 600).startswith("x" * limits.SCREEN_MAX_CHARS) and "(+88 chars)" in screen("x" * 600)
    assert screen("model-00001-of-00002.safetensors") == "model-00001-of-00002.safetensors"
    assert screen("日本語の名前 (テンソル)") == "日本語の名前 (テンソル)"


def test_progress_and_error_lines_are_neutralized(monkeypatch, tmp_path, capsys):
    cli._progress(False)("tensor", "w" + ESC + "]0;x\x07" + RLO)
    err = capsys.readouterr().err
    assert ESC not in err and "\x07" not in err and RLO not in err and "\\x1b" in err

    def boom(paths, lang=None):
        raise RuntimeError("bad " + ESC + "[1A name" + RLO)
    monkeypatch.setattr(reporting, "load_reports", boom)
    monkeypatch.setattr(cli, "_module_file_exists", lambda rel: rel in {"checks.files", "checks.shape", "reporting"})
    assert cli.main(["report", str(tmp_path / "a.json"), "-o", str(tmp_path / "o.json")]) == 4
    err = capsys.readouterr().err
    assert ESC not in err and RLO not in err and "\\x1b[1A" in err


def test_summary_lines_are_neutralized(capsys, tmp_path):
    rep = {"check": "files" + ESC, "results": {"counts": {"danger": 0, "warning": 0}, "verdict": "not_judged",
                                               "verdict_notes": ["note " + RLO]}}
    cli._summary("files", str(tmp_path / "o.json"), rep)
    out = capsys.readouterr().out
    assert ESC not in out and RLO not in out and "\\x1b" in out and "\\u202e" in out


def test_md_value_and_md_text():
    v = md_value("<img src=x>[t](u)" + ESC + RLO + "*b*`c`|_x_ !")
    for raw in ("<img", "[t](u)", ESC, RLO, "*b*", "`c`"):
        assert raw not in v, raw
    assert "&lt;img src=x&gt;" in v and "\\[t\\]\\(u\\)" in v and "\\\\x1b" in v and "\\\\u202e" in v and "\\|" in v and "\\_x\\_" in v
    # 英数字に挟まれた _ と、普通のファイル名はそのまま
    assert md_value("model-00001-of-00002.safetensors") == "model-00001-of-00002.safetensors"
    assert md_value("tokenizer_config.json") == "tokenizer_config.json"
    assert md_value("a" * 600).endswith("\\(+88 chars\\)")
    # 組み立てた文: HTML の始まりとリンクの記法、制御文字だけを直す
    assert md_text("kl <= 0.1 (x) [a] a|b\nc") == "kl <= 0.1 (x) [a] a\\|b c"
    t = md_text("name <img src=x> ![i](u) [l](u) " + ESC)
    assert "<img" not in t and ESC not in t and "&lt;img" in t
    assert t.count("](u)") == t.count("\\](u)") == 2           # リンクの記法は ] の前の逆斜線で崩す


def test_markdown_merge_does_not_carry_raw_names(tmp_path):
    """入力に由来する名前 (被覆の代表・対象の名前) は、まとめの Markdown に HTML・リンク・制御文字のまま入らない。"""
    d = tmp_path / ("deriv" + ESC)
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    bad = "<img src=x>[t](u)" + ESC + RLO + ".onnx"
    (d / bad).write_bytes(b"\x08\x07")
    rep = _run(d)
    paths = [x["path"] for r in rep["results"]["coverage_gaps"]["reasons"].values() for x in r["items"]]
    assert bad in paths                                  # JSON の中身は変えない
    out = tmp_path / "files.json"
    determinism.write_report(str(out), rep)
    for lang in ("ja", "en"):
        merged = reporting.merge_reports(reporting.load_reports([str(out)], lang), lang=lang)
        md = reporting.to_markdown(merged)
        assert ESC not in md and RLO not in md and "<img" not in md and "[t](u)" not in md, lang
        assert "&lt;img src=x&gt;\\[t\\]\\(u\\)\\\\x1b\\\\u202e.onnx" in md, lang


# --------------------------------------------------------------------------- GGUF: block_count、split.count、KV の配列

def _gguf_index(path):
    pytest.importorskip("gguf")
    from kbi.core import io_gguf
    return io_gguf.GGUFIndex(path)


def test_block_count_out_of_range_builds_no_name_table(tmp_path, monkeypatch):
    ige = pytest.importorskip("kbi.core.io_gguf_ext")
    p = str(tmp_path / "m.gguf")
    write_gguf(p, [f32_tensor("token_embd.weight", 4)], strings={"general.architecture": "llama"},
               u32={"llama.block_count": 3})
    g = _gguf_index(p)
    monkeypatch.setattr(limits, "MAX_GGUF_BLOCK_COUNT", 2)

    def no_table(*a, **k):
        raise AssertionError("表を作らない")
    monkeypatch.setattr(ige.gguf, "get_tensor_name_map", no_table)
    out, unmatched, info = ige.hf_to_gguf_map(g, ["model.embed_tokens.weight"])
    assert out == {} and unmatched == ["model.embed_tokens.weight"]
    assert info == {"arch": "llama", "note": ige.MAP_NOTE_BLOCK_COUNT, "block_count": 3, "limit": 2}
    from kbi import cli_checks
    rep = {"results": {"counts": {"matched": 0}, "mapping": info}}
    lines = cli_checks.quant_static_lines(rep, "en")
    assert any("llama.block_count of this GGUF (3)" in ln and "from 1 to 2" in ln for ln in lines)


def test_split_count_is_not_expanded(monkeypatch):
    monkeypatch.setattr(limits, "MAX_GGUF_SPLIT_COUNT", 4)
    fs = F.split_set_findings([("model-00001-of-00005.gguf", {"no": 0, "count": 5}, 1)])
    assert len(fs) == 1 and fs[0]["level"] == "warning"
    d = fs[0]["detail"]
    assert d["split_count_out_of_range"] is True and d["n_missing"] == 4 and d["missing_split_no"] == [1, 2, 3, 4]
    # 範囲の中なら notice (欠けの数え方は範囲の外の場合と同じ)
    monkeypatch.setattr(limits, "MAX_GGUF_SPLIT_COUNT", 65535)
    fs = F.split_set_findings([("model-00001-of-00003.gguf", {"no": 0, "count": 3}, 1),
                               ("model-00003-of-00003.gguf", {"no": 2, "count": 3}, 1)])
    assert fs[0]["level"] == "notice" and "split_count_out_of_range" not in fs[0]["detail"]
    assert fs[0]["detail"]["missing_split_no"] == [1] and fs[0]["detail"]["n_missing"] == 1


def _gguf_with_array(path, n):
    write_gguf(path, [f32_tensor("a.weight", 2)], strings={"general.architecture": "llama"},
               kv=[("tokenizer.ggml.token_type", (ARRAY, 5), list(range(n)))])


def test_kv_array_limits(tmp_path, monkeypatch):
    p = str(tmp_path / "a.gguf")
    _gguf_with_array(p, 6)
    assert GL.read_metadata(p)["kv"]["tokenizer.ggml.token_type"] == list(range(6))
    monkeypatch.setattr(limits, "MAX_GGUF_KV_ARRAY_ELEMENTS", 5)
    for fn in (GL.read_metadata, GL.read_layout, GL.check_kv_limits):
        with pytest.raises(GL.GGUFLayoutError) as ei:
            fn(p)
        assert ei.value.reason == "kv_array_too_long"
    monkeypatch.setattr(limits, "MAX_GGUF_KV_ARRAY_ELEMENTS", 100)
    monkeypatch.setattr(limits, "MAX_GGUF_KV_TOTAL_ELEMENTS", 5)
    with pytest.raises(GL.GGUFLayoutError) as ei:
        GL.read_metadata(p)
    assert ei.value.reason == "kv_arrays_too_large"


def test_kv_string_limit(tmp_path, monkeypatch):
    p = str(tmp_path / "s.gguf")
    write_gguf(p, [f32_tensor("a.weight", 2)], strings={"general.architecture": "llama",
                                                         "tokenizer.chat_template": "x" * 40})
    monkeypatch.setattr(limits, "MAX_GGUF_KV_STRING_BYTES", 16)
    with pytest.raises(GL.GGUFLayoutError) as ei:
        GL.read_metadata(p)
    assert ei.value.reason == "kv_string_too_long"
    # files では GGUF を読めないものとして warning 以上の所見になる (合格に倒れない)
    d = tmp_path / "d"
    d.mkdir()
    os.replace(p, d / "s.gguf")
    rep = _run(d)
    assert any(lv in ("warning", "danger") for lv, _k in _kinds(rep, "s.gguf"))


def test_gguf_index_checks_limits_before_the_gguf_package(tmp_path, monkeypatch):
    pytest.importorskip("gguf")
    from kbi.core import io_gguf
    p = str(tmp_path / "a.gguf")
    _gguf_with_array(p, 6)
    monkeypatch.setattr(limits, "MAX_GGUF_KV_ARRAY_ELEMENTS", 5)

    def no_reader(*a, **k):
        raise AssertionError("gguf パッケージで開かない")
    monkeypatch.setattr(io_gguf.gguf, "GGUFReader", no_reader)
    with pytest.raises(GL.GGUFLayoutError):
        io_gguf.GGUFIndex(p)
    # 上限に当たらない形式の誤り (途中で切れている) はここでは投げない (gguf パッケージの扱いに任せる)
    q = str(tmp_path / "cut.gguf")
    with open(p, "rb") as fh:
        head = fh.read(40)
    with open(q, "wb") as fh:
        fh.write(head)
    assert GL.check_kv_limits(q) is None


# --------------------------------------------------------------------------- safetensors

def _st_raw(path, header: dict, data: bytes):
    h = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(h)) + h + data)


def test_safetensors_ndim_limit_and_product_cutoff(tmp_path, monkeypatch):
    p = str(tmp_path / "a.safetensors")
    _st_raw(p, {"t": {"dtype": "U8", "shape": [1, 1, 2, 2], "data_offsets": [0, 4]}}, b"\x00" * 4)
    assert STL.inspect(p)["readable"] is True
    monkeypatch.setattr(limits, "MAX_SAFETENSORS_NDIM", 3)
    r = STL.inspect(p)
    assert r["readable"] is False and r["reason"] == "bad_tensor_entry"
    monkeypatch.setattr(limits, "MAX_SAFETENSORS_NDIM", 32)
    # 要素数の積が範囲のバイト数を大きく超える形: 大きさの不一致に数える (積は途中で打ち切る)
    q = str(tmp_path / "b.safetensors")
    _st_raw(q, {"t": {"dtype": "U8", "shape": [1 << 40] * 30, "data_offsets": [0, 4]}}, b"\x00" * 4)
    r = STL.inspect(q)
    assert r["readable"] is True and r["tensors"]["n_size_mismatch"] == 1
    z = str(tmp_path / "z.safetensors")
    _st_raw(z, {"t": {"dtype": "U8", "shape": [1 << 40, 0], "data_offsets": [0, 0]}}, b"")
    assert STL.inspect(z)["tensors"]["n_size_mismatch"] == 0


def test_overlapping_tensors_are_a_format_error(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    _st_raw(str(d / "model.safetensors"),
            {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
             "b": {"dtype": "U8", "shape": [4], "data_offsets": [2, 6]}}, b"\x00" * 6)
    with pytest.raises(io.SafetensorsFormatError, match="overlap"):
        io.ShardIndex.from_dir(str(d))
    e = tmp_path / "ok"
    e.mkdir()
    _st_raw(str(e / "model.safetensors"),
            {"a": {"dtype": "U8", "shape": [4], "data_offsets": [0, 4]},
             "z": {"dtype": "U8", "shape": [0], "data_offsets": [4, 4]},
             "b": {"dtype": "U8", "shape": [2], "data_offsets": [4, 6]}}, b"\x00" * 6)
    assert sorted(io.ShardIndex.from_dir(str(e)).tensors) == ["a", "b", "z"]


@pytest.mark.parametrize("raw", [json.dumps({"weight_map": ["a"]}).encode(), b"\xff\xfe{}",
                                 b"[" * 100000 + b"]" * 100000])
def test_index_json_bad_shapes_are_recorded(tmp_path, raw):
    d = tmp_path / "m"
    d.mkdir()
    write_safetensors(str(d / "model.safetensors"), {"w": np.zeros((2,), np.float32)}, dtypes={"w": "F32"})
    (d / "model.safetensors.index.json").write_bytes(raw)
    ix = io.ShardIndex.from_dir(str(d))
    assert ix.index_json_mismatch[0]["problem"] == "index_json_unreadable"


# --------------------------------------------------------------------------- chat template の走査

def test_tag_scan_matches_the_regular_expressions():
    samples = ["{{ a }}{% if x %}{# c #}{{", "{{ '}}' }} {% '%}' %} {{ \"a\\\"}}\" }}", "{{ {{ }} }}",
               "{% if 'x' in message['content'] %}y{% endif %}{{ z if 'q' == content else w }}",
               "''\"\"'\\''\"\\\"\"{{'", "{#{{#}}", "{{%}}%}"]
    for t in samples:
        assert [(m.start(), m.end()) for m in T.iter_tags(t)] == [(m.start(), m.end()) for m in T._TAG_RE.finditer(t)]
        assert [(m.start(), m.end()) for m in T.iter_tags(t, comments=False)] == \
            [(m.start(), m.end()) for m in T._EXPR_TAG_RE.finditer(t)]
        want = [(m.start(), m.end(), m.group(1) if m.group(1) is not None else m.group(2))
                for m in T._STR_RE.finditer(t)]
        assert T.iter_strings(t) == want


def test_template_too_large_is_not_scanned(monkeypatch):
    t = "{% if 'x' in message['content'] %}curl http://example.invalid{% endif %}"
    assert T.markers(None, t)["n_total"] >= 1 and "not_scanned" not in T.markers(None, t)
    monkeypatch.setattr(limits, "MAX_CHAT_TEMPLATE_CHARS", 20)
    m = T.markers(None, t)
    assert m["not_scanned"]["reason"] == "too_large" and m["categories"] == {}
    fs = T.findings(m, "chat_template.jinja")
    assert [(f["level"], f["kind"]) for f in fs] == [("warning", "chat_template_not_scanned")]
    # 原盤との比較: 行の比較と固定文の数えをせず、違いそのものは出す
    d = F.template_diff("{{ a }}", t)
    assert d["identical_normalized"] is False and "lines_added" not in d and d["markers"]["not_scanned"]
    monkeypatch.setattr(limits, "MAX_CHAT_TEMPLATE_CHARS", 1 << 20)
    monkeypatch.setattr(limits, "MAX_CHAT_TEMPLATE_LINES", 2)
    assert T.markers(None, "a\nb\nc")["not_scanned"]["reason"] == "too_large"


def test_template_line_comparison_limit(monkeypatch):
    """原盤と派生の行数の積が上限を超えるときは行の比較 (difflib) をせず、warning と coverage にする。"""
    import difflib
    ta = "\n".join(f"line {i}" for i in range(6))
    tb = ta + "\n{% if 'x' in message['content'] %}curl http://example.invalid{% endif %}"
    assert "not_scanned" not in T.markers(ta, tb) and F.template_diff(ta, tb)["lines_added"] == 1
    monkeypatch.setattr(limits, "MAX_TEMPLATE_DIFF_CELLS", 40)

    def no_diff(*a, **k):
        raise AssertionError("行の比較をしない")
    monkeypatch.setattr(difflib, "SequenceMatcher", no_diff)
    m = T.markers(ta, tb)
    assert m["not_scanned"] == {"reason": "diff_too_large", "n_lines_base": 6, "n_lines_deriv": 7, "limit_cells": 40}
    assert [(f["level"], f["kind"]) for f in T.findings(m, "p")] == [("warning", "chat_template_not_scanned")]
    d = F.template_diff(ta, tb)
    assert d["identical_normalized"] is False and "lines_added" not in d
    assert d["markers"]["not_scanned"]["reason"] == "diff_too_large"
    # 原盤と同じテンプレートは比較の前に同じと分かる (所見は出ない)
    assert F.template_diff(ta, ta)["identical_normalized"] is True


def test_template_line_comparison_limit_in_files(tmp_path, monkeypatch):
    """原盤と違うテンプレートで行の比較を省いても、所見なしにならない (warning と size_limit の行)。"""
    base_d, deriv_d = tmp_path / "b", tmp_path / "d"
    for d, extra in ((base_d, ""), (deriv_d, "\nextra line")):
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"architectures": ["X"]}))
        (d / "chat_template.jinja").write_text("\n".join(f"{{{{ m{i} }}}}" for i in range(5)) + extra)
    monkeypatch.setattr(limits, "MAX_TEMPLATE_DIFF_CELLS", 10)
    rep = F.run_files(str(base_d), str(deriv_d), manifest_name=None, external=False)
    json_schema.validate_report(rep)
    kinds = _kinds(rep, "chat_template.jinja")
    assert ("warning", "chat_template_not_scanned") in kinds and ("warning", "chat_template_changed") in kinds
    items = rep["results"]["coverage_gaps"]["reasons"]["size_limit"]["items"]
    assert [(x["path"], x["source"]) for x in items] == [("chat_template.jinja", "chat_template_not_scanned")]
    assert "line by line" in items[0]["note"]


def test_template_line_limit_value():
    assert limits.MAX_CHAT_TEMPLATE_LINES == 4096 and limits.MAX_TEMPLATE_DIFF_CELLS <= 4_000_000


def test_template_scan_step_limit(monkeypatch):
    t = "".join("{% if 'k' in message['content'] %}a{% endif %}" for _ in range(5))
    full = T.markers(None, t)
    assert "not_scanned" not in full and full["categories"]["content_condition"]["n"] == 5
    monkeypatch.setattr(limits, "MAX_TEMPLATE_SCAN_STEPS", 3)
    m = T.markers(None, t)
    assert m["not_scanned"]["reason"] == "scan_steps" and m["categories"]["content_condition"]["n"] < 5
    assert ("warning", "chat_template_not_scanned") in {(f["level"], f["kind"]) for f in T.findings(m, "p")}


def test_large_template_in_files_goes_to_coverage(tmp_path, monkeypatch):
    d = tmp_path / "d"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    (d / "chat_template.jinja").write_text("{% for m in messages %}{{ m['content'] }}{% endfor %}")
    assert ("warning", "chat_template_not_scanned") not in _kinds(_run(d))
    monkeypatch.setattr(limits, "MAX_CHAT_TEMPLATE_CHARS", 10)
    rep = _run(d)
    assert ("warning", "chat_template_not_scanned") in _kinds(rep, "chat_template.jinja")
    items = rep["results"]["coverage_gaps"]["reasons"]["size_limit"]["items"]
    assert [(x["path"], x["source"]) for x in items] == [("chat_template.jinja", "chat_template_not_scanned")]
    assert rep["results"]["coverage_gaps"]["reasons"]["size_limit"]["guide"]["by_source"]
    assert rep["results"]["counts"]["warning"] >= 1


# --------------------------------------------------------------------------- pickle・zip・npy・コード

LIST_P2 = pickle.dumps(list(range(20)), protocol=2)


@pytest.mark.parametrize("name,value,what", [("MAX_PICKLE_OPS", 5, "opcodes"), ("MAX_PICKLE_STACK", 3, "stack"),
                                             ("MAX_PICKLE_MEMO", 0, "memo")])
def test_opcode_scan_limits(monkeypatch, name, value, what):
    r = F.scan_pickle_bytes(LIST_P2)
    assert "scan_limit" not in r and r["truncated"] is False and F.scan_issues(r) == []
    monkeypatch.setattr(limits, name, value)
    r = F.scan_pickle_bytes(pickle.dumps([[i] for i in range(10)], protocol=2))
    assert r["scan_limit"] == what and r["truncated"] is True
    assert set(F.scan_issues(r)) >= {"scan_limit", "scan_truncated"}


def test_scan_limit_becomes_warning_and_skips_external_scanner(tmp_path, monkeypatch):
    d = tmp_path / "d"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    (d / "extra.pkl").write_bytes(LIST_P2)
    calls = []
    ps = pytest.importorskip("picklescan.scanner")
    real = ps.scan_file_path

    def spy(path, *a, **k):
        calls.append(os.path.basename(path))
        return real(path, *a, **k)
    monkeypatch.setattr(ps, "scan_file_path", spy)
    rep = _run(d, external=True)
    assert "extra.pkl" in calls and "skipped_scan_limit" not in rep["results"]["external_scanners"]["picklescan"]
    calls.clear()
    monkeypatch.setattr(limits, "MAX_PICKLE_OPS", 5)
    rep = _run(d, external=True)
    assert "extra.pkl" not in calls
    det = _detail(rep, "pickle_scan_incomplete")[0]
    assert "scan_limit" in det["issues"] and det["scan_limit"] == ["opcodes"]
    assert rep["results"]["external_scanners"]["picklescan"]["skipped_scan_limit"] == {"n_files": 1,
                                                                                       "paths": ["extra.pkl"]}
    items = rep["results"]["coverage_gaps"]["reasons"]["external_scanner"]["items"]
    assert ("extra.pkl", "picklescan:skipped_scan_limit") in {(x["path"], x["source"]) for x in items}
    # opcode の数が外部スキャナに渡す上限を超えるもの (Assay 自身の走査は最後まで読んだ)
    monkeypatch.setattr(limits, "MAX_PICKLE_OPS", 1 << 25)
    monkeypatch.setattr(limits, "MAX_EXTERNAL_SCAN_PICKLE_OPS", 5)
    calls.clear()
    rep = _run(d, external=True)
    assert "extra.pkl" not in calls and not _detail(rep, "pickle_scan_incomplete")
    ps_rec = rep["results"]["external_scanners"]["picklescan"]
    assert ps_rec["skipped_scan_limit"]["paths"] == ["extra.pkl"] and ps_rec["status"] == "partial"
    # 外部スキャナに渡さなかったことは warning の所見になる (所見なしにならない)
    det = _detail(rep, "pickle_external_scan_skipped")
    assert det and det[0]["reason"] == "too_many_opcodes" and det[0]["limit_opcodes"] == 5
    assert det[0]["n_opcodes"] > 5 and "picklescan" in det[0]["scanners"]
    assert ("warning", "pickle_external_scan_skipped") in _kinds(rep, "extra.pkl")
    assert "pickle_external_scan_skipped" in rep["results"]["finding_guide"]
    items = rep["results"]["coverage_gaps"]["reasons"]["external_scanner"]["items"]
    srcs = {(x["path"], x["source"]) for x in items}
    assert ("extra.pkl", "picklescan:skipped_scan_limit") in srcs and ("*", "picklescan:partial") not in srcs
    o = str(tmp_path / "o.json")
    assert cli.main(["files", "--no-base", str(d), "-o", o, "-q", "--no-manifest"]) == 1
    # --no-external なら外部スキャナは使わないので、この所見は出ない
    assert not _detail(_run(d, external=False), "pickle_external_scan_skipped")
    monkeypatch.setattr(limits, "MAX_EXTERNAL_SCAN_PICKLE_OPS", 2_000_000)
    assert cli.main(["files", "--no-base", str(d), "-o", o, "-q", "--no-manifest"]) == 3    # 所見なし (原盤なし)


def test_zip_inflate_limit(tmp_path, monkeypatch):
    p = tmp_path / "w.pt"
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("archive/data.pkl", LIST_P2)
        z.writestr("archive/extra.pkl", LIST_P2)
    r = F.scan_pickle_file(str(p))
    assert "inflate_limit" not in r and len(r["members"]) == 2 and r["issues"] == []
    monkeypatch.setattr(limits, "MAX_ZIP_INFLATED_BYTES", len(LIST_P2) + 1)
    r = F.scan_pickle_file(str(p))
    assert r["inflate_limit"]["n_members_not_read"] == 1 and len(r["members"]) == 1
    assert {"scan_limit", "scan_truncated"} <= set(r["issues"])


def test_npy_header_limit(monkeypatch):
    import io as _io
    buf = _io.BytesIO()
    np.save(buf, np.zeros(3, np.float32))
    data = buf.getvalue()
    assert F.npy_header(data)["error"] is None
    monkeypatch.setattr(limits, "MAX_NPY_HEADER_BYTES", 16)
    assert F.npy_header(data)["error"] == "header_too_large"
    assert F._npy_object_payload(data) == "unparsable"


def test_code_parse_limit(monkeypatch):
    monkeypatch.setattr(C, "MAX_BYTES", 32)
    r = C.scan_source(b"import os\n" * 10, ())
    assert r["parsed"] is False and r["reason"] == "too_large"


# --------------------------------------------------------------------------- 取得記録と JSON の形

@pytest.mark.parametrize("raw", [b"[1, 2]", json.dumps({"files": {"a": 1}}).encode(),
                                 json.dumps({"files": [{"path": ["a"]}]}).encode(), b"not json",
                                 b"[" * 100000 + b"]" * 100000])
def test_bad_manifest_is_a_finding(tmp_path, raw):
    d = tmp_path / "d"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": ["X"]}))
    (d / "FETCH_MANIFEST.json").write_bytes(raw)
    rep = _run(d, manifest_name="FETCH_MANIFEST.json")
    assert ("warning", "manifest_unreadable") in _kinds(rep, "deriv")
    assert rep["results"]["manifest"]["deriv"]["error"] in ("unreadable", "bad_shape")


def test_deep_json_config_is_a_parse_error(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
    (a / "generation_config.json").write_text(json.dumps({"x": 1}))
    (b / "generation_config.json").write_text("[" * 100000 + "]" * 100000)
    rep = F.run_files(str(a), str(b), manifest_name=None, external=False)
    json_schema.validate_report(rep)
    ent = rep["results"]["config"]["generation_config.json"]
    assert ent["parse_error"]["deriv"] == "RecursionError"


# --------------------------------------------------------------------------- FP8 のブロック長

def test_fp8_block_size_zero_is_unrecognized(tmp_path):
    ie = pytest.importorskip("kbi.core.io_ext")
    d = tmp_path / "m"
    d.mkdir()
    write_safetensors(str(d / "model.safetensors"),
                      {"l.weight": np.zeros((4, 4), np.uint8), "l.weight_scale_inv": np.ones((2, 2), np.float32)},
                      dtypes={"l.weight": "F8_E4M3", "l.weight_scale_inv": "F32"})
    ix = io.ShardIndex.from_dir(str(d))
    ok = ie.resolve_fp8(ix, "l.weight", {"quantization_config": {"weight_block_size": [2, 2]}})
    assert ok["scale"]["kind"] == "block"
    for wbs in ([0, 2], [2, 0], ["x", 2], [-1, 2]):
        r = ie.resolve_fp8(ix, "l.weight", {"quantization_config": {"weight_block_size": wbs}})
        assert r["scale"]["kind"] == "unrecognized", wbs


def test_markdown_keeps_the_whole_folder_mark():
    """被覆の行の代表のうち Assay が作る印 (``*`` はフォルダ全体、``*.gguf`` などは拡張子ごと) は Markdown でもそのまま
    (正当な入力のまとめの文は変わらない)。ほかの ``*`` を含む名前はエスケープする。"""
    assert reporting._md_example("*") == "*"
    assert reporting._md_example("*.gguf") == "*.gguf"
    assert reporting._md_example("*.safetensors") == "*.safetensors"
    assert reporting._md_example("*.bin*") == "\\*.bin\\*"
    assert reporting._md_example("a*.bin") == "a\\*.bin"
    assert reporting._md_example("*a_b*") == "\\*a_b\\*"


def test_check_kv_limits_also_limits_strings(tmp_path, monkeypatch):
    """gguf パッケージで開く前の確かめも、KV の文字列の長さの上限を見る。"""
    p = str(tmp_path / "s.gguf")
    write_gguf(p, [f32_tensor("a.weight", 2)], strings={"general.architecture": "llama",
                                                         "tokenizer.chat_template": "x" * 40})
    assert GL.check_kv_limits(p) is None
    monkeypatch.setattr(limits, "MAX_GGUF_KV_STRING_BYTES", 16)
    with pytest.raises(GL.GGUFLayoutError) as ei:
        GL.check_kv_limits(p)
    assert ei.value.reason == "kv_string_too_long"


def test_limit_errors_get_a_one_line_explanation():
    """quant static / shape が上限や重なりで読むのを止めたときの文に、理由コードの言い換えの 1 行が付く (日英)。"""
    from kbi.core.io_safetensors import SafetensorsFormatError
    for reason in ("too_many_tensors", "too_many_kv", "kv_array_too_long", "kv_arrays_too_large",
                   "kv_string_too_long"):
        e = GL.GGUFLayoutError(reason, "x.arr")
        ja, en = cli._exception_hint(e, "ja"), cli._exception_hint(e, "en")
        assert ja and "読むのを止めた" in ja and en and "stopped reading" in en, reason
    e = SafetensorsFormatError("m.safetensors: byte ranges of 'a' and 'b' overlap")
    assert "重なって" in cli._exception_hint(e, "ja") and "overlapping" in cli._exception_hint(e, "en")
    assert cli._exception_hint(GL.GGUFLayoutError("truncated_header", "x"), "en") is None


def test_limit_error_hint_is_printed_with_exit_4(monkeypatch, tmp_path, capsys):
    def boom(a, argv):
        raise GL.GGUFLayoutError("kv_array_too_long", "x.arr")
    monkeypatch.setattr(reporting, "load_reports", lambda *a, **k: boom(None, None))
    monkeypatch.setattr(cli, "_module_file_exists", lambda rel: rel in {"checks.files", "checks.shape", "reporting"})
    assert cli.main(["report", str(tmp_path / "a.json"), "-o", str(tmp_path / "o.json")]) == 4
    err = capsys.readouterr().err
    assert "kv_array_too_long" in err and "読むのを止めた" in err


def test_usage_error_text_is_neutralized(monkeypatch, tmp_path, capsys):
    """終了 2 になる例外 (検査の前の入力の確かめ) の文も、画面に出す前に無害にする。"""
    def boom(paths, lang=None):
        raise base.ChatTemplateError("bad " + ESC + "[2J name" + RLO, "bad " + ESC + "[2J name" + RLO)
    monkeypatch.setattr(reporting, "load_reports", boom)
    monkeypatch.setattr(cli, "_module_file_exists",
                        lambda rel: rel in {"checks.files", "checks.shape", "reporting", "runners.base"})
    for lang in ("ja", "en"):
        assert cli.main(["report", str(tmp_path / "a.json"), "-o", str(tmp_path / "o.json"), "--lang", lang]) == 2
        err = capsys.readouterr().err
        assert ESC not in err and RLO not in err and "\\x1b[2J" in err and "\\u202e" in err, lang


@pytest.mark.parametrize("ch", ["\u200e", "\u200f", "\u061c", "\u2028", "\u2029", "\ufeff"])
def test_screen_neutralizes_more_invisible_controls(ch):
    s = screen("a" + ch + "b")
    assert ch not in s and f"\\u{ord(ch):04x}" in s
    assert ch not in md_value("a" + ch + "b") and ch not in md_text("a" + ch + "b")


def test_md_value_keeps_underscores_inside_words():
    for name in ("Qwen__Qwen4-35B-A3B", "q_proj", "model.layers.0.self_attn.q_proj.weight", "a___b",
                 "tokenizer_config.json"):
        assert md_value(name) == name, name
    assert md_value("_x") == "\\_x" and md_value("x_") == "x\\_" and md_value("a_ b") == "a\\_ b"
    assert md_value("__init__") == "\\_\\_init\\_\\_" and md_value("a_-b") == "a\\_-b"


def test_split_incomplete_notice_has_no_case_text():
    """gguf_split_incomplete の notice (番号の欠けなど) のレポートの解説には場合の文を付けない (warning の場合だけ)。"""
    from kbi.core import finding_guide as fgd
    fs = F.split_set_findings([("model-00001-of-00003.gguf", {"no": 0, "count": 3}, 1)])
    assert fs[0]["level"] == "notice"
    assert "by_case" not in fgd.report_guide(fs, "en")["gguf_split_incomplete"]
    w = [{"level": "warning", "kind": "gguf_split_incomplete", "path": "x", "detail": {}}]
    assert "by_case" in fgd.report_guide(w, "en")["gguf_split_incomplete"]


@pytest.mark.parametrize("tpl", [
    "{{ 'cutoff 20231201, today %s' % 'x' }}",
    "{{ 'id 123456789: {}'.format(messages[0].role) }}",
    "{{ 'tel 0312345678 %s' | format('x') }}",
    "{{ '%(a)s 1234567890' % {'a': 'x'} }}",
    "{{ '{} at 20240101120000'.format('x') }}",
])
def test_digits_in_the_plain_text_of_a_format_string_are_not_a_size(tpl):
    """書式の地の文にある長い数字 (日付や番号) は幅・精度ではないので、描画は止まらず、素の描画と同じ文字列になる。"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    plain = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(tpl).render(messages=MSGS)
    assert base.render_chat(tpl, MSGS) == plain


@pytest.mark.parametrize("tpl", [
    "{{ '%0123456789d' % 1 }}",
    "{{ '%.123456789f' % 1.0 }}",
    "{{ '%(a)0123456789d' % {'a': 1} }}",
    "{{ '{:>123456789}'.format(1) }}",
    "{{ '%0123456789d' | format(1) }}",
])
def test_huge_width_or_precision_in_a_conversion_is_stopped(tpl):
    with pytest.raises(base.ChatTemplateError, match="描画を止めた"):
        base.render_chat(tpl, MSGS)


def test_codegen_hooks_are_checked_before_rendering(monkeypatch):
    """連結とブロックの出力の上限は、コード生成器の差し替えが実際に呼ばれるときだけ効く。呼ばれることを確かめ、
    呼ばれない jinja2 では描画を始めない。"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    assert base._codegen_hooks_work(ImmutableSandboxedEnvironment) is True
    monkeypatch.setattr(base, "_CODEGEN_HOOKS_OK", set())
    monkeypatch.setattr(base, "_limited_codegen", lambda b: b)     # 差し替えが効かない jinja2 の代わり
    with pytest.raises(base.ChatTemplateError, match="jinja2"):
        base.render_chat("{{ 'a' ~ 'b' }}", MSGS)
    assert not base._CODEGEN_HOOKS_OK                               # 通らなかった結果は覚えない


@pytest.mark.parametrize("tpl", [
    """{{ '{"id": 123456789, "n": "%s"}' % 'x' }}""",
    """{{ '{"ts": 1700000000, "n": "%s"}' | format('x') }}""",
    """{{ '{{"id": 123456789}} {}'.format('x') }}""",
    "{{ '100%% 12345678 %s' % 'x' }}",
    "{{ 'done 100%%20231201 %s' % 'x' }}",
    "{{ '%d%%.12345678' % 5 }}",
    "{{ '100%12345678 {}'.format('x') }}",
    "{{ '{0[a:12345678]}'.format({'a:12345678': 'v'}) }}",
    "{{ '%000000000005d|%5.2f' % (1, 2.5) }}",
    "{{ '{:>10}|{:08.3f}|{!r:5}'.format(1, 2.5, 'a') }}",
    "{{ '{:>{}} {}'.format('name', 10, 1234567) }}",
    "{{ '{:0{}d}'.format(1234567, 9) }}",
    "{{ '{0:>{1}}'.format(1234567, 5) }}",
    "{{ '{:{}}|{:{}}|{:{}}|{:{}}'.format('a', 10, 'b', 10, 'c', 10, 'd', 10) }}",
    "{{ '{0:{1}} {2:{3}} {4:{5}} {6:{7}}'.format('a', 5, 'b', 5, 'c', 5, 'd', 5) }}",
    "{{ '{:.{}f} {}'.format(3.14159, 2, 1700000) }}",
    "{{ '{:{}} {} {} {} {} {} {} {}'.format('a', 5, 1, 2, 3, 4, 5, 6, 7) }}",
])
def test_format_text_that_only_looks_like_a_size_renders_as_plain(tpl):
    """地の文の JSON や ``%%``・``{{`` のエスケープ、項目の名前の中の数字は幅・精度ではない。素の描画と同じ文字列になる。"""
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    plain = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(tpl).render(messages=MSGS)
    assert base.render_chat(tpl, MSGS) == plain


@pytest.mark.parametrize("fmt,args,style", [
    ("%0123456789d", (1,), "percent"),
    ("%.123456789f", (1.0,), "percent"),
    ("%(a)0123456789d", (1,), "percent"),
    ("%(a(b)c)12345678d", (1,), "percent"),
    ("%-#12345678.3x", (1,), "percent"),
    ("{:>123456789}", (1,), "brace"),
    ("{0:12345678}", (1,), "brace"),
    ("{a!r:12345678}", (1,), "brace"),
    ("{:5.12345678}", (1,), "brace"),
    ("{0[}]:12345678}", ({"}": 1},), "brace"),
    ("{:12345678{}}", (1, ""), "brace"),
    ("{:{}12345678}", (1, ""), "brace"),
    ("{:1234{}5678}", (1, ""), "brace"),
    ("{:1234{}}", (1, 5678), "brace"),
    ("{:{}}", (1, "12345678"), "brace"),
    ("{a:{w}}", ({"a": 1, "w": 123456789},), "brace"),
    ("{:{}{}}", (1, 1234, 5678), "brace"),
    ("{:{}}", (1, ">12345678"), "brace"),
    ("{:{}}", (1.0, 12345678.0), "brace"),
    ("{0:{1[0]}}", (1, [12345678]), "brace"),
    ("{0:9999999}" * 10, (1,), "brace"),
    ("%(a)9999999d" * 10, ({"a": 1},), "percent"),
    ("%9999999d%.9999999f", (1, 1.0), "percent"),
])
def test_huge_width_is_stopped_before_the_string_is_built(fmt, args, style):
    """幅・精度が巨大な書式は、文字列を作る前の確認で止まる (描画せずに確認だけを呼ぶ)。"""
    with pytest.raises(base.ChatTemplateError, match="描画を止めた"):
        base._check_format_args(fmt, args, style)


@pytest.mark.parametrize("fmt,style", [
    ("{" + ":12345678 " * 30000, "brace"),
    ("{" + ":" * 300000, "brace"),
    ("{" + '"k": 1, ' * 40000, "percent"),
    ("{" + '"k": 1, ' * 40000, "brace"),
    ("%(" * 150000, "percent"),
    ("%" + "0" * 300000, "percent"),
    ("%(" + "(" * 150000 + ")" * 150000, "percent"),
    ("{:" + "{" * 1000, "brace"),
    ("%d" * 100000, "percent"),
    ("%%" * 150000, "percent"),
    ("%(a)5d" * 50000, "percent"),
    ("%1." * 100000, "percent"),
    ("{:5}" * 60000, "brace"),
    ("{:{}}" * 60000, "brace"),
    ("}{" * 150000, "brace"),
])
def test_format_check_time_is_linear_in_the_format_length(fmt, style):
    """書式の確認は文字数に比例する時間で終わる (数十万文字でも一瞬。描画の時間の上限が効かない区間を作らない)。"""
    import time
    t0 = time.perf_counter()
    try:
        base._check_format_args(fmt, (), style)
    except base.ChatTemplateError:
        pass
    assert time.perf_counter() - t0 < 1.0
