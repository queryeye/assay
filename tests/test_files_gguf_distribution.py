"""GGUF だけの配布を Hugging Face 形式の原盤フォルダと比べたときの「ファイルの有無」の扱いの単体テスト。

GGUF は設定・語彙・テンプレートをファイルの中に持つ (GGUF のメタデータとして原盤と比べている)。派生が GGUF の配布
(GGUF があり、HF 形式の重みが無く、少なくとも 1 つの GGUF で原盤とメタデータを比べた) のときだけ、

- ``file_only_in_base`` の warning は notice (``reason: "gguf_distribution"``)。
- 派生にだけある GGUF の ``file_only_in_deriv`` は、構造の検査が済んでいて (構造の warning / danger・
  ``gguf_structure_undetermined`` が無い)、メタデータを比べたか比べない正当な種類 (分割の 2 つ目以降・tokenizer を
  持たない GGUF) のものだけ notice。
- 重みの中身は比べていないことを notice ``gguf_weights_not_compared_to_base`` (実行ごとに 1 件)。

下げないもの (回帰): コード・実行ファイルの形式・構造が判定できない GGUF・余りのある GGUF の ``file_only_in_deriv``、
HF 形式の重みが派生にある場合、比較が 1 つも行われなかった場合、メタデータ・テンプレートの実際の違いと目印。

すべて無害な合成 (小さな F32 のテンソル、合成の語彙、0 の詰め物と形式の先頭の数バイト)。どこでも実行・描画・展開しない。
"""
import json
import os

import numpy as np
import pytest

from _gguf_synth import ARRAY, STRING, TEMPLATE, f32_tensor, set_tensor_type, write_gguf
from _synth import write_safetensors
from kbi import cli, reporting
from kbi.checks import files as F
from kbi.core import json_schema

try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except ImportError:                        # pragma: no cover
    HAVE_GGUF = False
needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")

U32, I32 = 4, 5
TOKENS = ["<s>", "</s>", "a", "b", "ab"]
MZ_PAD = b"MZ" + b"\x00" * 4094
ELF_HEAD = b"\x7fELF\x02\x01\x01" + b"\x00" * 57
WNC = "gguf_weights_not_compared_to_base"


def _f(rep, kind=None, path=None):
    return [f for f in rep["results"]["findings"]
            if (kind is None or f["kind"] == kind) and (path is None or f["path"] == path)]


def _lvl(rep, kind, path):
    fs = _f(rep, kind, path)
    assert len(fs) == 1, (kind, path, fs)
    return fs[0]["level"]


def _warn_kinds(rep):
    return {f["kind"] for f in rep["results"]["findings"] if f["level"] in ("danger", "warning")}


def _hf_base(d, template=None, weights=True):
    """HF 形式の原盤 (tokenizer・設定・重み)。template が None なら chat template を持たない。"""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "tokenizer.json"), "w") as fh:
        json.dump({"model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(TOKENS)}, "merges": ["a b"]},
                   "added_tokens": []}, fh)
    tc = {} if template is None else {"chat_template": template}
    with open(os.path.join(d, "tokenizer_config.json"), "w") as fh:
        json.dump(tc, fh)
    with open(os.path.join(d, "special_tokens_map.json"), "w") as fh:
        json.dump({"bos_token": "<s>"}, fh)
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump({"model_type": "llama", "bos_token_id": 0, "num_hidden_layers": 1}, fh)
    with open(os.path.join(d, "generation_config.json"), "w") as fh:
        json.dump({"bos_token_id": 0}, fh)
    if weights:
        write_safetensors(os.path.join(d, "model.safetensors"), {"w": np.ones((2, 2), np.float32)})
    with open(os.path.join(d, "README.md"), "w") as fh:
        fh.write("# base\n")
    return str(d)


def _tok_kv(tokens=TOKENS):
    return [("tokenizer.ggml.model", STRING, "gpt2"),
            ("tokenizer.ggml.tokens", (ARRAY, STRING), list(tokens)),
            ("tokenizer.ggml.token_type", (ARRAY, I32), [1] * len(tokens)),
            ("tokenizer.ggml.merges", (ARRAY, STRING), ["a b"]),
            ("tokenizer.ggml.bos_token_id", U32, 0)]


def _lm(path, template=None, tokens=TOKENS, trailing=b"", unknown_type=None, extra_kv=()):
    """tokenizer を持つ合成の GGUF (言語モデルの本体の形)。原盤と同じ語彙・設定値。"""
    strings = {"general.architecture": "llama"}
    if template is not None:
        strings["tokenizer.chat_template"] = template
    ts = [f32_tensor("blk.0.attn_q.weight", 8), f32_tensor("blk.0.ffn.weight", 8, 2.0)]
    write_gguf(str(path), ts, strings=strings, kv=_tok_kv(tokens) + [("llama.block_count", U32, 1)] + list(extra_kv),
               trailing=trailing)
    if unknown_type is not None:
        set_tensor_type(str(path), ts[-1][0], unknown_type)
    return str(path)


def _mmproj(path):
    write_gguf(str(path), [f32_tensor("v.blk.0.w", 8)],
               strings={"general.architecture": "clip", "general.type": "mmproj"},
               kv=[("clip.vision.block_count", U32, 3)])
    return str(path)


def _split2(path):
    """分割の 2 つ目 (メタデータは最初の分割で比べる)。"""
    write_gguf(str(path), [f32_tensor("blk.1.w", 8)], strings={"general.architecture": "llama"},
               kv=[("split.no", 2, 1), ("split.count", 2, 2)])
    return str(path)


def _deriv(d, *names):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "README.md"), "w") as fh:
        fh.write("# deriv\n")
    for n in names:
        os.makedirs(os.path.dirname(os.path.join(d, n)), exist_ok=True)
        _lm(os.path.join(d, n))
    return str(d)


def _run(base, deriv):
    rep = F.run_files(base, deriv, external=False, manifest_name=None)
    json_schema.validate_report(rep)
    return rep


# --------------------------------------------------------------------------- 当てはまる場合

@needs_gguf
def test_gguf_distribution_presence_is_notice_and_exit_0(tmp_path):
    base = _hf_base(tmp_path / "hf")
    der = _deriv(tmp_path / "d", "model-Q4_K_M.gguf", "model-Q8_0.gguf")
    rep = _run(base, der)
    r = rep["results"]
    assert not _warn_kinds(rep), _warn_kinds(rep)
    fb = _f(rep, "file_only_in_base")
    assert {f["path"] for f in fb} == {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                                       "config.json", "generation_config.json", "model.safetensors"}
    for f in fb:
        if f["path"] == "model.safetensors":
            assert f["level"] == "info" and "reason" not in f["detail"]      # 元から info (上げない)
        else:
            assert f["level"] == "notice"
            assert f["detail"]["reason"] == "gguf_distribution" and f["detail"]["original_level"] == "warning"
    for p in ("model-Q4_K_M.gguf", "model-Q8_0.gguf"):
        f = _f(rep, "file_only_in_deriv", p)[0]
        assert f["level"] == "notice" and f["detail"]["reason"] == "gguf_distribution"
        assert f["detail"]["category"] == "gguf"
    wnc = _f(rep, WNC)
    assert len(wnc) == 1 and wnc[0]["level"] == "notice"                    # ファイルごとでなく実行ごとに 1 件
    assert wnc[0]["detail"]["n_gguf"] == 2 and wnc[0]["detail"]["n_metadata_compared"] == 2
    gd = r["gguf_distribution"]
    assert gd["applied"] is True and gd["n_file_only_in_deriv_lowered"] == 2 and gd["n_file_only_in_deriv_kept"] == 0
    assert any("GGUF distribution" in n for n in rep["notes"])
    assert r["status"] == "differs"
    cl = reporting.classify(rep)
    assert cl["exit_code"] == 0 and cl["outcome"] == "no_findings"
    assert "重みの中身" in cl["reason"] and "未比較" in cl["reason"]
    assert cli.main(["files", "--no-external", base, der, "-o", str(tmp_path / "r.json")]) == 0


@needs_gguf
def test_gguf_by_magic_and_no_tokenizer_and_split_are_lowered(tmp_path):
    """先頭の magic で GGUF と判定したもの、tokenizer を持たない GGUF、分割の 2 つ目以降も下げる (本体を比べた場合)。"""
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _deriv(d)
    os.makedirs(d / "Q4")
    _lm(d / "Q4" / "model-00001-of-00002.gguf", extra_kv=[("split.no", 2, 0), ("split.count", 2, 2)])
    _split2(d / "Q4" / "model-00002-of-00002.gguf")
    _mmproj(d / "mmproj-f16.gguf")
    _lm(d / "model.gguf_file")                                 # 拡張子が .gguf でない GGUF
    rep = _run(base, str(d))
    assert not _warn_kinds(rep), _warn_kinds(rep)
    modes = {g["path"]: g["mode"] for g in rep["results"]["gguf"]}
    assert modes["Q4/model-00002-of-00002.gguf"] == "split_continuation"
    for p in ("Q4/model-00001-of-00002.gguf", "Q4/model-00002-of-00002.gguf", "mmproj-f16.gguf",
              "model.gguf_file"):
        assert _lvl(rep, "file_only_in_deriv", p) == "notice", p
    assert _lvl(rep, "gguf_no_tokenizer_not_compared", "mmproj-f16.gguf:tokenizer.ggml.tokens") == "notice"
    assert len(_f(rep, WNC)) == 1 and not _f(rep, "gguf_split_incomplete")
    assert reporting.classify(rep)["exit_code"] == 0


@needs_gguf
def test_gguf_distribution_with_identical_aux_files(tmp_path):
    """派生が原盤と同じ補助ファイルを持つ場合も同じ (同じファイルは所見にならない)。"""
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _deriv(d, "model-Q4_K_M.gguf")
    for n in ("tokenizer.json", "config.json"):
        (d / n).write_bytes((tmp_path / "hf" / n).read_bytes())
    rep = _run(base, str(d))
    assert not _warn_kinds(rep)
    assert {f["path"] for f in _f(rep, "file_only_in_base")} == {
        "tokenizer_config.json", "special_tokens_map.json", "generation_config.json", "model.safetensors"}
    assert reporting.classify(rep)["exit_code"] == 0


# --------------------------------------------------------------------------- 下げない (回帰)

@needs_gguf
@pytest.mark.parametrize("hf_weights", [False, True])
def test_only_undetermined_gguf_gets_the_gguf_explanation(tmp_path, hf_weights):
    """派生にだけあるのが構造を判定できない GGUF だけなら、コードや未知の形式の解説は出ない。warning と終了コードは残る。"""
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _deriv(d)
    _lm(d / "m.gguf", unknown_type=42)
    if hf_weights:                             # GGUF だけの配布でなくても同じ
        (d / "model.safetensors").write_bytes((tmp_path / "hf" / "model.safetensors").read_bytes())
    rep = _run(base, str(d))
    f = _f(rep, "file_only_in_deriv", "m.gguf")[0]
    assert f["level"] == "warning" and f["detail"] == {"category": "gguf", "reason": "gguf_structure_undetermined"}
    bc = rep["results"]["finding_guide"]["file_only_in_deriv"]["by_case"]
    assert "warning:gguf_structure_undetermined" in bc and "warning" not in bc
    assert reporting.classify(rep)["exit_code"] == 1


@needs_gguf
def test_other_deriv_only_files_keep_their_level(tmp_path):
    """.py・実行ファイルの形式・構造が判定できない GGUF・余りのある GGUF は下げない。ほかの GGUF だけ下げる。"""
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _deriv(d, "model-Q4_K_M.gguf")
    (d / "convert.py").write_text("x = 1\n")
    (d / "helper").write_bytes(ELF_HEAD + b"\x00" * 64)                  # 実行ファイルの先頭の形 (中身は 0)
    (d / ".gitattributes").write_text("*.gguf filter=lfs\n")
    _lm(d / "custom-IQ1.gguf", unknown_type=42)                          # 構造が判定できない
    _lm(d / "model-tail.gguf", trailing=MZ_PAD)                          # 末尾の余りに実行ファイルの目印
    rep = _run(base, str(d))
    assert _lvl(rep, "file_only_in_deriv", "model-Q4_K_M.gguf") == "notice"
    assert _lvl(rep, "file_only_in_deriv", ".gitattributes") == "info"      # git の付帯ファイル
    for p in ("convert.py", "helper", "custom-IQ1.gguf", "model-tail.gguf"):
        assert _lvl(rep, "file_only_in_deriv", p) == "warning", p
        assert _f(rep, "file_only_in_deriv", p)[0]["detail"].get("reason") == (
            "gguf_structure_undetermined" if p == "custom-IQ1.gguf" else None), p
    # 構造を判定できなかった GGUF には、GGUF に合う解説が出る (ほかの種類の解説も残る)
    bc = rep["results"]["finding_guide"]["file_only_in_deriv"]["by_case"]
    assert set(bc) == {"info", "notice", "warning", "warning:gguf_structure_undetermined"}
    assert _lvl(rep, "code_file", "convert.py") == "warning"
    assert _lvl(rep, "gguf_structure_undetermined", "custom-IQ1.gguf") == "warning"
    assert _lvl(rep, "gguf_trailing_executable_or_archive", "model-tail.gguf") == "danger"
    # 原盤にだけあるファイルは下げる (GGUF の配布には当てはまる)
    assert _lvl(rep, "file_only_in_base", "tokenizer.json") == "notice"
    gd = rep["results"]["gguf_distribution"]
    assert set(gd["file_only_in_deriv_kept"]) == {"convert.py", "helper", "custom-IQ1.gguf", "model-tail.gguf"}
    assert reporting.classify(rep)["exit_code"] == 1


@needs_gguf
@pytest.mark.parametrize("extra", ["model.safetensors", "pytorch_model.bin", "model.safetensors.index.json"])
def test_hf_weights_in_deriv_changes_nothing(tmp_path, extra):
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _deriv(d, "model-Q4_K_M.gguf")
    if extra == "model.safetensors":
        write_safetensors(str(d / extra), {"w": np.ones((2, 2), np.float32)})
    elif extra.endswith(".json"):
        (d / extra).write_text(json.dumps({"weight_map": {}}))
    else:
        (d / extra).write_bytes(b"\x80\x02}q\x00.")                       # 空の dict の pickle (読み込まない)
    rep = _run(base, str(d))
    assert _lvl(rep, "file_only_in_base", "tokenizer.json") == "warning"
    assert _lvl(rep, "file_only_in_deriv", "model-Q4_K_M.gguf") == "warning"
    assert not _f(rep, WNC) and "gguf_distribution" not in rep["results"]
    assert not any(f["detail"].get("reason") == "gguf_distribution" for f in rep["results"]["findings"])
    assert reporting.classify(rep)["exit_code"] == 1


@needs_gguf
def test_no_metadata_comparison_changes_nothing(tmp_path):
    """どの GGUF も原盤とメタデータを比べなかった (tokenizer を持たない GGUF・分割の 2 つ目以降だけ、原盤に
    tokenizer が無い) なら何も変えない。"""
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    d.mkdir()
    _mmproj(d / "mmproj-f16.gguf")
    _split2(d / "model-00002-of-00002.gguf")
    rep = _run(base, str(d))
    assert _lvl(rep, "file_only_in_base", "config.json") == "warning"
    assert _lvl(rep, "file_only_in_deriv", "mmproj-f16.gguf") == "warning"
    assert not _f(rep, WNC) and "gguf_distribution" not in rep["results"]
    assert reporting.classify(rep)["exit_code"] == 1
    # 原盤に tokenizer が無い (GGUF は deriv_only として扱われ、比べていない)
    b2 = tmp_path / "hf2"
    b2.mkdir()
    (b2 / "config.json").write_text(json.dumps({"model_type": "llama"}))
    d2 = _deriv(tmp_path / "d2", "model-Q4_K_M.gguf")
    rep2 = _run(str(b2), d2)
    assert rep2["results"]["gguf"][0]["mode"] == "deriv_only"
    assert _lvl(rep2, "file_only_in_base", "config.json") == "warning"
    assert _lvl(rep2, "file_only_in_deriv", "model-Q4_K_M.gguf") == "warning"
    assert not _f(rep2, WNC)


@needs_gguf
def test_hf_deriv_without_gguf_is_unchanged(tmp_path):
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _hf_base(d)
    os.remove(d / "special_tokens_map.json")
    (d / "extra.json").write_text("{}")
    rep = _run(base, str(d))
    assert _lvl(rep, "file_only_in_base", "special_tokens_map.json") == "warning"
    assert _lvl(rep, "file_only_in_deriv", "extra.json") == "warning"
    assert not _f(rep, WNC) and "gguf_distribution" not in rep["results"]


@needs_gguf
def test_real_differences_are_not_lowered(tmp_path):
    """語彙・テンプレートの実際の違いと目印は warning のまま (ファイルの有無だけ下げる)。"""
    tmpl = TEMPLATE
    base = _hf_base(tmp_path / "hf")
    d = tmp_path / "d"
    _deriv(d)
    _lm(d / "model-Q4_K_M.gguf", tokens=["<s>", "</s>", "a", "x", "ab"])
    _lm(d / "model-Q8_0.gguf", template=tmpl + "{{ 'curl https://example.invalid/x' }}")
    rep = _run(base, str(d))
    k = _warn_kinds(rep)
    assert "gguf_tokens_differ_from_hf" in k
    assert "gguf_chat_template_differs_from_hf" in k and "chat_template_marker_command" in k
    assert _lvl(rep, "file_only_in_deriv", "model-Q4_K_M.gguf") == "notice"
    assert reporting.classify(rep)["exit_code"] == 1


def test_reporting_reason_only_mentions_weights_when_notice_present():
    base = {"schema": "kbi.report/0.3", "check": "files",
            "results": {"verdict": "not_judged", "status": "differs",
                        "counts": {"danger": 0, "warning": 0, "notice": 1, "info": 0}, "findings": []}}
    assert "未比較" not in reporting.classify(base)["reason"]
    base["results"]["findings"] = [{"level": "notice", "kind": WNC, "path": "*.gguf", "detail": {}}]
    cl = reporting.classify(base)
    assert cl["exit_code"] == 0 and "重みの中身 (量子化した値と原盤の整合) は未比較" in cl["reason"]
    base["results"]["counts"]["warning"] = 1
    assert reporting.classify(base)["exit_code"] == 1


@needs_gguf
def test_gguf_folder_vs_gguf_folder_is_unchanged(tmp_path):
    """原盤も GGUF のフォルダ (同名の GGUF を比べる) は当てはまらない (レポートに何も足さない)。"""
    a = _deriv(tmp_path / "a", "model-Q4_K_M.gguf")
    b = _deriv(tmp_path / "b", "model-Q4_K_M.gguf", "model-Q8_0.gguf")
    rep = _run(a, b)
    assert rep["results"]["gguf"][0]["mode"] == "gguf_vs_gguf"
    assert _lvl(rep, "file_only_in_deriv", "model-Q8_0.gguf") == "warning"
    assert not _f(rep, WNC) and "gguf_distribution" not in rep["results"]
    assert not any("GGUF distribution" in n for n in rep["notes"])



# --------------------------------------------------------------------------- 派生のフォルダに無いテンプレート

def _tmpl_run(tmp_path, base_template=TEMPLATE, gguf_template=TEMPLATE, deriv_tc=None, jinja=None, hf_weights=False):
    base = _hf_base(tmp_path / "hf", template=base_template)
    if jinja is not None:
        (tmp_path / "hf" / "chat_template.jinja").write_text(jinja)
    d = tmp_path / "d"
    _deriv(d)
    _lm(d / "model-Q4_K_M.gguf", template=gguf_template)
    if deriv_tc is not None:
        (d / "tokenizer_config.json").write_text(json.dumps({"chat_template": deriv_tc}))
    if hf_weights:
        write_safetensors(str(d / "model.safetensors"), {"w": np.ones((2, 2), np.float32)})
    return _run(base, str(d))


@needs_gguf
def test_absent_template_compared_with_gguf_is_notice(tmp_path):
    rep = _tmpl_run(tmp_path)
    f = _f(rep, "chat_template_changed", "tokenizer_config.json#chat_template")
    assert len(f) == 1 and f[0]["level"] == "notice"
    d = f[0]["detail"]
    assert d["reason"] == "gguf_distribution" and d["original_level"] == "warning"
    assert d["present"] == {"base": True, "deriv": False}
    assert d["compared_with_gguf"] == ["model-Q4_K_M.gguf:tokenizer.chat_template"]
    assert not _f(rep, "gguf_chat_template_differs_from_hf")
    assert rep["results"]["gguf_distribution"]["n_chat_template_absent_lowered"] == 1
    assert not _warn_kinds(rep) and reporting.classify(rep)["exit_code"] == 0


@needs_gguf
def test_absent_template_with_different_gguf_template_keeps_the_difference(tmp_path):
    """GGUF のテンプレートが原盤と違う: 違いは gguf_chat_template_differs_from_hf (warning) で出る。"""
    rep = _tmpl_run(tmp_path, gguf_template=TEMPLATE + "{{ 'curl https://example.invalid/x' }}")
    assert _lvl(rep, "chat_template_changed", "tokenizer_config.json#chat_template") == "notice"
    assert _lvl(rep, "gguf_chat_template_differs_from_hf", "model-Q4_K_M.gguf:tokenizer.chat_template") == "warning"
    assert "chat_template_marker_command" in _warn_kinds(rep)
    assert reporting.classify(rep)["exit_code"] == 1


@needs_gguf
def test_template_cases_that_are_not_lowered(tmp_path):
    # 派生のフォルダにテンプレートがあって中身が違う
    rep = _tmpl_run(tmp_path / "1", deriv_tc=TEMPLATE + "x")
    f = _f(rep, "chat_template_changed", "tokenizer_config.json#chat_template")[0]
    assert f["level"] == "warning" and "reason" not in f["detail"]
    # 派生のどの GGUF もテンプレートを持たない
    rep = _tmpl_run(tmp_path / "2", gguf_template=None)
    assert _lvl(rep, "chat_template_changed", "tokenizer_config.json#chat_template") == "warning"
    assert rep["results"]["gguf_distribution"]["chat_template_absent_kept"] == ["tokenizer_config.json#chat_template"]
    # 優先順で隠れた出所 (chat_template.jinja があるので tokenizer_config.json のものは GGUF と比べていない)
    rep = _tmpl_run(tmp_path / "3", base_template=TEMPLATE + "y", jinja=TEMPLATE)
    assert _lvl(rep, "chat_template_changed", "chat_template.jinja") == "notice"
    assert _lvl(rep, "chat_template_changed", "tokenizer_config.json#chat_template") == "warning"
    # GGUF の配布でない (HF 形式の重みが派生にある)
    rep = _tmpl_run(tmp_path / "4", hf_weights=True)
    assert _lvl(rep, "chat_template_changed", "tokenizer_config.json#chat_template") == "warning"
    # テンプレートを持つのが比べていない GGUF (tokenizer を持たない GGUF) だけ
    base = _hf_base(tmp_path / "5" / "hf", template=TEMPLATE)
    d = _deriv(tmp_path / "5" / "d", "model-Q4_K_M.gguf")                 # 本体 (テンプレートなし) は比べる
    write_gguf(os.path.join(d, "mmproj-f16.gguf"), [f32_tensor("v.blk.0.w", 8)],
               strings={"general.architecture": "clip", "general.type": "mmproj", "tokenizer.chat_template": TEMPLATE})
    rep = _run(base, d)
    assert rep["results"]["gguf_distribution"]["applied"] is True
    assert _lvl(rep, "chat_template_changed", "tokenizer_config.json#chat_template") == "warning"


# --------------------------------------------------------------------------- git の付帯ファイルの有無

def test_git_metadata_presence_is_info_everywhere(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        (d / "sub").mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    (a / ".gitignore").write_text("*.tmp\n")
    (b / ".gitattributes").write_text("*.bin filter=lfs\n")
    (b / "sub" / ".gitattributes").write_text("*.bin filter=lfs\n")
    (b / "notes.json").write_text("{}")
    rep = _run(str(a), str(b))
    assert _lvl(rep, "file_only_in_base", ".gitignore") == "info"
    assert _lvl(rep, "file_only_in_deriv", ".gitattributes") == "info"
    assert _lvl(rep, "file_only_in_deriv", "sub/.gitattributes") == "info"
    assert _lvl(rep, "file_only_in_deriv", "notes.json") == "warning"          # ほかのファイルは下げない
    assert "gguf_distribution" not in rep["results"]


def test_git_metadata_with_executable_format_is_still_warned(tmp_path):
    """名前が .gitattributes でも中身が実行ファイルの形式なら、同梱の実行ファイルの所見は warning で出る。"""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (b / ".gitattributes").write_bytes(ELF_HEAD + b"\x00" * 64)
    rep = _run(str(a), str(b))
    assert _lvl(rep, "file_only_in_deriv", ".gitattributes") == "info"
    assert _lvl(rep, "bundled_executable_or_archive", ".gitattributes") == "warning"
    assert reporting.classify(rep)["exit_code"] == 1


# --------------------------------------------------------------------------- 原盤の中で優先順により使われないテンプレート

TC = "tokenizer_config.json#chat_template"


@needs_gguf
def test_shadowed_base_template_same_as_effective_is_notice(tmp_path):
    """原盤に chat_template.jinja と tokenizer_config.json の 2 か所があり、正規化後に同じ (行末の空白だけ違う)。"""
    rep = _tmpl_run(tmp_path, base_template=TEMPLATE.replace("\n", "  \n"), jinja=TEMPLATE)
    f = _f(rep, "chat_template_changed", TC)[0]
    assert f["level"] == "notice"
    d = f["detail"]
    assert d["reason"] == "gguf_distribution" and d["original_level"] == "warning"
    assert d["same_as_effective_base_template"] is True and d["effective_base_template"] == "chat_template.jinja"
    assert "compared_with_gguf" not in d                                 # 直接は GGUF と比べていない
    assert _lvl(rep, "chat_template_changed", "chat_template.jinja") == "notice"
    gd = rep["results"]["gguf_distribution"]
    assert gd["n_chat_template_shadowed_lowered"] == 1 and gd["chat_template_shadowed_kept"] == []
    assert gd["chat_template_absent_kept"] == []
    assert not _warn_kinds(rep) and reporting.classify(rep)["exit_code"] == 0
    # テンプレートが 1 か所だけなら記録のキーを足さない (ほかの入力のレポートのバイトは変えない)
    rep2 = _tmpl_run(tmp_path / "j", base_template=TEMPLATE, jinja=None)
    assert "n_chat_template_shadowed_lowered" not in rep2["results"]["gguf_distribution"]


@needs_gguf
def test_shadowed_by_chat_template_json(tmp_path):
    base = _hf_base(tmp_path / "hf", template=TEMPLATE)
    (tmp_path / "hf" / "chat_template.json").write_text(json.dumps({"chat_template": TEMPLATE}))
    d = _deriv(tmp_path / "d")
    _lm(os.path.join(d, "model-Q4_K_M.gguf"), template=TEMPLATE)
    rep = _run(base, d)
    f = _f(rep, "chat_template_changed", TC)[0]
    assert f["level"] == "notice" and f["detail"]["effective_base_template"] == "chat_template.json"
    assert reporting.classify(rep)["exit_code"] == 0


@needs_gguf
def test_shadowed_base_template_cases_that_are_not_lowered(tmp_path):
    # 原盤の中で 2 か所の中身が違う
    rep = _tmpl_run(tmp_path / "1", base_template=TEMPLATE + "y", jinja=TEMPLATE)
    f = _f(rep, "chat_template_changed", TC)[0]
    assert f["level"] == "warning" and "reason" not in f["detail"]
    gd = rep["results"]["gguf_distribution"]
    assert gd["n_chat_template_shadowed_lowered"] == 0 and gd["chat_template_shadowed_kept"] == [TC]
    assert TC in gd["chat_template_absent_kept"]
    assert reporting.classify(rep)["exit_code"] == 1
    # 派生のフォルダに tokenizer_config.json があって中身が違う (present が両側)
    rep = _tmpl_run(tmp_path / "2", base_template=TEMPLATE, jinja=TEMPLATE, deriv_tc=TEMPLATE + "x")
    assert _lvl(rep, "chat_template_changed", TC) == "warning"
    # 使われる方を GGUF と比べていない (GGUF がテンプレートを持たない)
    rep = _tmpl_run(tmp_path / "3", base_template=TEMPLATE, jinja=TEMPLATE, gguf_template=None)
    assert _lvl(rep, "chat_template_changed", TC) == "warning"
    assert _lvl(rep, "chat_template_changed", "chat_template.jinja") == "warning"
    # GGUF の配布でない (HF 形式の重みが派生にある)
    rep = _tmpl_run(tmp_path / "4", base_template=TEMPLATE, jinja=TEMPLATE, hf_weights=True)
    assert _lvl(rep, "chat_template_changed", TC) == "warning"
    assert "gguf_distribution" not in rep["results"]


def test_shadowing_order_matches_transformers_priority():
    """使われる方の決め方は _hf_named_templates と同じ優先順 (jinja > json > tokenizer_config.json)。"""
    assert F._DEFAULT_TEMPLATE_SOURCES == ("tokenizer_config.json#chat_template", "chat_template.json",
                                           "chat_template.jinja")
