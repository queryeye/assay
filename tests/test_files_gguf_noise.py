"""GGUF と Hugging Face 形式の原盤の突き合わせ (比べないもの・比べ方) と、拡張子が重みなのに中身がその形式でない
ファイルの中身の走査の単体テスト。

1. tokenizer を持たない GGUF (mmproj・imatrix・LoRA・埋め込みだけ): 原盤の tokenizer・テンプレートと比べず notice
   ``gguf_no_tokenizer_not_compared``。clip などは設定値も比べない。何も比べなければ「判定できない」(終了コード 3)。
   構造の検査とテンプレートの目印はほかの GGUF と同じ。
2. MTP の層の分の block_count (qwen35・qwen35moe・qwen4exp・glm5-next): 原盤の層数 + ``nextn_predict_layers`` と比べる。
3. 終了トークン: 原盤の config.json / generation_config.json / tokenizer_config.json のどれかと合えば warning にしない。
4. 設定値の対応づけ (glm5-next・raon1・lfm3・gemma4 の per_layer_config) と、下書き用のモデル (dflash・
   gemma4-assistant) の設定値。
5. 拡張子が重みなのに中身がその形式でないファイルの中身 (``weight_extension_format_mismatch`` の detail と
   ``weight_file_embedded_executable_or_archive``)。

すべて無害な合成 (小さな F32 のテンソル、合成の語彙、0 の詰め物と形式の先頭の数バイト)。どこでも実行・描画・展開しない。
"""
import json
import os

import numpy as np
import pytest

from _gguf_synth import ARRAY, STRING, TEMPLATE, f32_tensor, write_gguf
from _synth import write_safetensors
from kbi import cli, reporting
from kbi.checks import files as F
from kbi.core import gguf_layout as gl
from kbi.core import json_schema

try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except ImportError:                        # pragma: no cover
    HAVE_GGUF = False
needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")

U32, I32 = 4, 5
MZ_PAD = b"MZ" + b"\x00" * 4094
TOKENS = ["<s>", "</s>", "a", "b", "ab", "<|im_end|>"]
ZIP_HEAD = b"PK\x03\x04\x14\x00" + b"\x00" * 24
ELF_HEAD = b"\x7fELF\x02\x01\x01" + b"\x00" * 57


def _kinds(rep, level=None):
    return {(f["level"], f["kind"]) for f in rep["results"]["findings"] if level is None or f["level"] == level}


def _of(rep, kind):
    return [f for f in rep["results"]["findings"] if f["kind"] == kind]


def _hf(d, config=None, template=TEMPLATE, eos_token=None, gen=None):
    os.makedirs(d, exist_ok=True)
    vocab = {t: i for i, t in enumerate(TOKENS[:-1])}
    with open(os.path.join(d, "tokenizer.json"), "w") as fh:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]},
                   "added_tokens": [{"id": 5, "content": "<|im_end|>", "special": True}]}, fh)
    tc = {"chat_template": template}
    if eos_token is not None:
        tc["eos_token"] = eos_token
    with open(os.path.join(d, "tokenizer_config.json"), "w") as fh:
        json.dump(tc, fh)
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump(config or {"model_type": "llama", "bos_token_id": 0}, fh)
    if gen is not None:
        with open(os.path.join(d, "generation_config.json"), "w") as fh:
            json.dump(gen, fh)
    return str(d)


def _tok_kv(eos=None):
    kv = [("tokenizer.ggml.model", STRING, "gpt2"),
          ("tokenizer.ggml.tokens", (ARRAY, STRING), TOKENS),
          ("tokenizer.ggml.token_type", (ARRAY, I32), [3, 3, 1, 1, 1, 3]),
          ("tokenizer.ggml.merges", (ARRAY, STRING), ["a b"]),
          ("tokenizer.ggml.bos_token_id", U32, 0)]
    if eos is not None:
        kv.append(("tokenizer.ggml.eos_token_id", U32, eos))
    return kv


def _lm(path, arch="llama", kv=(), eos=None, template=TEMPLATE, trailing=b""):
    """tokenizer と chat template を持つ合成の GGUF (言語モデルの本体の形)。"""
    strings = {"general.architecture": arch}
    if template is not None:
        strings["tokenizer.chat_template"] = template
    write_gguf(str(path), [f32_tensor("blk.0.attn_q.weight", 8)], strings=strings,
               kv=_tok_kv(eos) + list(kv), trailing=trailing)
    return str(path)


def _notok(path, gtype=None, arch=None, kv=(), template=None, trailing=b""):
    """tokenizer を持たない合成の GGUF (mmproj・imatrix・LoRA の形)。"""
    strings = {}
    if arch is not None:
        strings["general.architecture"] = arch
    if gtype is not None:
        strings["general.type"] = gtype
    if template is not None:
        strings["tokenizer.chat_template"] = template
    write_gguf(str(path), [f32_tensor("v.blk.0.w", 8)], strings=strings, kv=list(kv), trailing=trailing)
    return str(path)


# --------------------------------------------------------------------------- 1. tokenizer を持たない GGUF

@needs_gguf
@pytest.mark.parametrize("gtype,arch,kv", [
    ("mmproj", "clip", [("clip.vision.block_count", U32, 3), ("clip.vision.embedding_length", U32, 32)]),
    ("imatrix", None, [("imatrix.chunk_count", U32, 10)]),
    ("adapter", "llama", [("adapter.type", STRING, "lora"), ("llama.block_count", U32, 99)]),
])
def test_no_tokenizer_gguf_is_not_compared(tmp_path, gtype, arch, kv):
    hf = _hf(tmp_path / "hf", config={"model_type": "llama", "num_hidden_layers": 2, "bos_token_id": 0})
    p = _notok(tmp_path / "x.gguf", gtype, arch, kv)
    rep = F.run_files_gguf(hf, p)
    json_schema.validate_report(rep)
    r = rep["results"]
    assert not _kinds(rep, "warning") and not _kinds(rep, "danger")
    n = _of(rep, "gguf_no_tokenizer_not_compared")
    assert len(n) == 1 and n[0]["level"] == "notice"
    assert n[0]["detail"]["general_type"] == gtype and n[0]["detail"]["general_architecture"] == arch
    assert "config" in n[0]["detail"]["not_compared"]           # 言語モデルの config と対応しない
    assert r["status"] == "not_compared" and r["comparison"]["metadata_compared"] is False
    assert reporting.classify(rep)["exit_code"] == 3
    assert cli.main(["files", hf, p, "-o", str(tmp_path / "r.json")]) == 3


@needs_gguf
def test_no_tokenizer_gguf_keeps_structure_and_template_markers(tmp_path):
    hf = _hf(tmp_path / "hf")
    p = _notok(tmp_path / "m.gguf", "mmproj", "clip", trailing=MZ_PAD,
               template=TEMPLATE + "{{ 'curl https://example.invalid/x' }}")
    k = _kinds(F.run_files_gguf(hf, p))
    assert ("danger", "gguf_trailing_executable_or_archive") in k
    assert ("warning", "chat_template_marker_command") in k
    assert ("notice", "gguf_no_tokenizer_not_compared") in k
    assert ("warning", "gguf_chat_template_differs_from_hf") not in k


@needs_gguf
def test_no_tokenizer_model_gguf_still_compares_config(tmp_path):
    """general.type が model (か無い) で言語モデルのアーキテクチャなら、tokenizer が無くても設定値は比べる。"""
    hf = _hf(tmp_path / "hf", config={"model_type": "llama", "num_hidden_layers": 2})
    ok = _notok(tmp_path / "ok.gguf", "model", "llama", [("llama.block_count", U32, 2)])
    rep = F.run_files_gguf(hf, ok)
    assert rep["results"]["comparison"]["metadata_compared"] is True
    assert "config" not in _of(rep, "gguf_no_tokenizer_not_compared")[0]["detail"]["not_compared"]
    assert reporting.classify(rep)["exit_code"] == 0
    bad = _notok(tmp_path / "bad.gguf", None, "llama", [("llama.block_count", U32, 3)])
    assert ("warning", "gguf_config_differs_from_hf") in _kinds(F.run_files_gguf(hf, bad))


@needs_gguf
def test_tokenizer_gguf_is_still_compared(tmp_path):
    """tokenizer を持つ GGUF は比べる (語彙・テンプレートの違いは warning のまま)。"""
    hf = _hf(tmp_path / "hf")
    p = _lm(tmp_path / "t.gguf", template=TEMPLATE + "x")
    k = _kinds(F.run_files_gguf(hf, p))
    assert ("warning", "gguf_chat_template_differs_from_hf") in k
    assert ("notice", "gguf_no_tokenizer_not_compared") not in k


@needs_gguf
def test_no_tokenizer_gguf_in_folder(tmp_path):
    hf = _hf(tmp_path / "hf")
    d = tmp_path / "d"
    d.mkdir()
    _notok(d / "mmproj-f16.gguf", "mmproj", "clip")
    for name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
        (d / name).write_bytes((tmp_path / "hf" / name).read_bytes())
    rep = F.run_files(hf, str(d), external=False, manifest_name=None)
    k = {(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"]}
    assert ("notice", "gguf_no_tokenizer_not_compared", "mmproj-f16.gguf:tokenizer.ggml.tokens") in k
    assert not any(kind.startswith("gguf_") and lvl in ("warning", "danger") for lvl, kind, _ in k)
    assert rep["results"]["gguf"][0]["comparison"]["metadata_compared"] is False


@needs_gguf
def test_folder_with_only_uncompared_gguf_is_undetermined(tmp_path):
    """派生のフォルダが比べていない GGUF (分割の 2 つ目以降) と情報のファイルだけなら「判定できない」。"""
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for root in (a, b):
        (root / "README.md").write_text("x")
    for root in (a, b):
        write_gguf(str(root / "model-00002-of-00002.gguf"), [f32_tensor("w", 8)],
                   kv=[("split.no", 2, 1), ("split.count", 2, 2)])
    rep = F.run_files(str(a), str(b), external=False, manifest_name=None)
    assert rep["results"]["status"] == "not_compared"
    assert reporting.classify(rep)["exit_code"] == 3


# --------------------------------------------------------------------------- 2. MTP の層

def _qwen35_cfg(n=4, mtp=1):
    tc = {"num_hidden_layers": n, "hidden_size": 64}
    if mtp is not None:
        tc["mtp_num_hidden_layers"] = mtp
    return {"model_type": "qwen3_5", "text_config": tc}


@needs_gguf
@pytest.mark.parametrize("arch", ["qwen35", "qwen35moe", "qwen4exp"])
def test_mtp_block_count(tmp_path, arch):
    hf = _hf(tmp_path / "hf", config=_qwen35_cfg())
    p = _lm(tmp_path / "m.gguf", arch, [(f"{arch}.block_count", U32, 5), (f"{arch}.nextn_predict_layers", U32, 1),
                                        (f"{arch}.embedding_length", U32, 64)])
    rep = F.run_files_gguf(hf, p)
    assert not _of(rep, "gguf_config_differs_from_hf")
    n = _of(rep, "gguf_block_count_includes_mtp")
    assert len(n) == 1 and n[0]["level"] == "notice"
    assert n[0]["detail"]["expected_block_count"] == 5 and n[0]["detail"]["nextn_predict_layers"] == 1
    assert n[0]["detail"]["hf_mtp_key"] == "mtp_num_hidden_layers"
    assert reporting.classify(rep)["exit_code"] == 0
    # MTP の層を書き出さなかった版 (nextn なし、block_count = 層数) もそのまま合う
    p0 = _lm(tmp_path / "m0.gguf", arch, [(f"{arch}.block_count", U32, 4)])
    assert not _of(F.run_files_gguf(hf, p0), "gguf_config_differs_from_hf")


@needs_gguf
@pytest.mark.parametrize("cfg,kv", [
    (_qwen35_cfg(mtp=None), [("qwen35.block_count", U32, 5), ("qwen35.nextn_predict_layers", U32, 1)]),
    (_qwen35_cfg(mtp=1), [("qwen35.block_count", U32, 6), ("qwen35.nextn_predict_layers", U32, 2)]),
    (_qwen35_cfg(mtp=1), [("qwen35.block_count", U32, 6), ("qwen35.nextn_predict_layers", U32, 1)]),
    (_qwen35_cfg(mtp=1), [("qwen35.block_count", U32, 5)]),
])
def test_mtp_block_count_not_explained_stays_warning(tmp_path, cfg, kv):
    """原盤に MTP の層数が無い・GGUF の nextn が原盤より多い・足しても合わない・nextn が無いのは warning。"""
    hf = _hf(tmp_path / "hf", config=cfg)
    rep = F.run_files_gguf(hf, _lm(tmp_path / "m.gguf", "qwen35", kv))
    assert [f["path"] for f in _of(rep, "gguf_config_differs_from_hf")] == ["qwen35.block_count"]


@needs_gguf
def test_mtp_not_applied_to_unlisted_arch(tmp_path):
    """MTP を block_count に足すと確かめていないアーキテクチャ (例: deepseek4) は足さない。"""
    hf = _hf(tmp_path / "hf", config={"model_type": "deepseek_v4", "num_hidden_layers": 4,
                                      "num_nextn_predict_layers": 1})
    p = _lm(tmp_path / "m.gguf", "deepseek4", [("deepseek4.block_count", U32, 5),
                                               ("deepseek4.nextn_predict_layers", U32, 1)])
    rep = F.run_files_gguf(hf, p)
    assert [f["path"] for f in _of(rep, "gguf_config_differs_from_hf")] == ["deepseek4.block_count"]
    assert not _of(rep, "gguf_block_count_includes_mtp")


# --------------------------------------------------------------------------- 3. 終了トークン

@needs_gguf
def test_eos_matches_any_base_source(tmp_path):
    hf = _hf(tmp_path / "hf", config={"model_type": "llama", "text_config": {"eos_token_id": 1}},
             gen={"eos_token_id": [1]}, eos_token="<|im_end|>")
    rep = F.run_files_gguf(hf, _lm(tmp_path / "m.gguf", eos=5))         # tokenizer_config の eos_token (ID 5)
    assert not _of(rep, "gguf_special_token_differs_from_hf")
    n = _of(rep, "base_eos_token_sources_differ")
    assert len(n) == 1 and n[0]["level"] == "notice"
    assert n[0]["detail"]["sources"] == {"config.json#text_config.eos_token_id": [1],
                                         "generation_config.json#eos_token_id": [1],
                                         "tokenizer_config.json#eos_token": [5]}
    assert n[0]["detail"]["gguf_matches"] == ["tokenizer_config.json#eos_token"]
    assert reporting.classify(rep)["exit_code"] == 0
    # どれとも合わなければ warning
    bad = F.run_files_gguf(hf, _lm(tmp_path / "b.gguf", eos=4))
    assert [f["level"] for f in _of(bad, "gguf_special_token_differs_from_hf")] == ["warning"]


@needs_gguf
def test_eos_sources_agree_no_notice(tmp_path):
    hf = _hf(tmp_path / "hf", config={"model_type": "llama", "eos_token_id": 5},
             gen={"eos_token_id": 5}, eos_token={"content": "<|im_end|>"})
    rep = F.run_files_gguf(hf, _lm(tmp_path / "m.gguf", eos=5))
    assert not _of(rep, "base_eos_token_sources_differ")
    assert not _of(rep, "gguf_special_token_differs_from_hf")


# --------------------------------------------------------------------------- 4. 設定値の対応づけ

@needs_gguf
def test_glm5next_config_map(tmp_path):
    lt = ["linear_attention", "linear_attention", "deepseek_sparse_attention", "linear_attention"]
    cfg = {"model_type": "glm5_next", "text_config": {
        "num_hidden_layers": 4, "num_nextn_predict_layers": 1, "layer_types": lt, "head_dim": 0,
        "num_key_value_heads": 64, "kv_lora_rank": 512, "qk_rope_head_dim": 64}}
    hf = _hf(tmp_path / "hf", config=cfg)

    def g(name, hckv, kl, bc=5):
        return _lm(tmp_path / name, "glm5-next", [
            ("glm5-next.block_count", U32, bc), ("glm5-next.nextn_predict_layers", U32, 1),
            ("glm5-next.attention.head_count_kv", (ARRAY, I32), hckv), ("glm5-next.attention.key_length", U32, kl)])
    rep = F.run_files_gguf(hf, g("ok.gguf", [0, 0, 1, 0, 1], 576))
    assert not _of(rep, "gguf_config_differs_from_hf")
    assert {"glm5-next.attention.head_count_kv", "glm5-next.attention.key_length",
            "glm5-next.block_count"} <= set(rep["results"]["comparison"]["config"]["compared"])
    bad = F.run_files_gguf(hf, g("bad.gguf", [0, 1, 1, 0, 1], 512))
    assert {f["path"] for f in _of(bad, "gguf_config_differs_from_hf")} == {
        "glm5-next.attention.head_count_kv", "glm5-next.attention.key_length"}


@needs_gguf
def test_raon1_config_map(tmp_path):
    cfg = {"model_type": "raon1_mini", "num_hidden_layers": 5, "head_dim": 128, "kv_lora_rank": 512,
           "qk_rope_head_dim": 64, "rda_config": {"rda_layers": [1, 2, 4], "mla_layers": [3, 5]}}
    hf = _hf(tmp_path / "hf", config=cfg)
    kv = [("raon1.block_count", U32, 5), ("raon1.attention.key_length", U32, 576),
          ("raon1.attention.head_count_kv", (ARRAY, I32), [0, 0, 1, 0, 1])]
    rep = F.run_files_gguf(hf, _lm(tmp_path / "ok.gguf", "raon1", kv))
    assert not _of(rep, "gguf_config_differs_from_hf")
    kv[2] = ("raon1.attention.head_count_kv", (ARRAY, I32), [0, 0, 1, 1, 1])
    bad = F.run_files_gguf(hf, _lm(tmp_path / "bad.gguf", "raon1", kv))
    assert [f["path"] for f in _of(bad, "gguf_config_differs_from_hf")] == ["raon1.attention.head_count_kv"]


@needs_gguf
def test_lfm3_config_map(tmp_path):
    cfg = {"model_type": "lfm3", "num_key_value_heads": 4, "layer_types": ["conv", "full_attention", "conv"]}
    hf = _hf(tmp_path / "hf", config=cfg)
    ok = _lm(tmp_path / "ok.gguf", "lfm3", [("lfm3.attention.head_count_kv", (ARRAY, I32), [0, 4, 0])])
    assert not _of(F.run_files_gguf(hf, ok), "gguf_config_differs_from_hf")
    bad = _lm(tmp_path / "bad.gguf", "lfm3", [("lfm3.attention.head_count_kv", (ARRAY, I32), [4, 4, 0])])
    assert len(_of(F.run_files_gguf(hf, bad), "gguf_config_differs_from_hf")) == 1


@needs_gguf
def test_gemma4_per_layer_config(tmp_path):
    lt = ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    cfg = {"model_type": "gemma4", "text_config": {
        "num_hidden_layers": 5, "head_dim": 256, "num_key_value_heads": 16, "layer_types": lt,
        "per_layer_config": {"02": {"head_dim": 512, "num_key_value_heads": 4},
                             "04": {"head_dim": 512, "num_key_value_heads": 4}}}}
    hf = _hf(tmp_path / "hf", config=cfg)

    def g(name, hckv, kl):
        return _lm(tmp_path / name, "gemma4", [
            ("gemma4.attention.head_count_kv", (ARRAY, I32), hckv), ("gemma4.attention.key_length", U32, kl),
            ("gemma4.attention.key_length_swa", U32, 256)])
    rep = F.run_files_gguf(hf, g("ok.gguf", [16, 16, 4, 16, 4], 512))
    assert not _of(rep, "gguf_config_differs_from_hf")
    assert "gemma4.attention.key_length" in rep["results"]["comparison"]["config"]["compared"]
    bad = F.run_files_gguf(hf, g("bad.gguf", [16, 16, 16, 16, 4], 256))
    assert {f["path"] for f in _of(bad, "gguf_config_differs_from_hf")} == {
        "gemma4.attention.head_count_kv", "gemma4.attention.key_length"}


@needs_gguf
@pytest.mark.parametrize("arch,draft_arch", [("dflash", "DFlash2DraftModel"),
                                             ("gemma4-assistant", "Gemma4AssistantForCausalLM")])
def test_draft_model_config(tmp_path, arch, draft_arch):
    kv = [(f"{arch}.block_count", U32, 3), (f"{arch}.embedding_length", U32, 32)]
    p = _lm(tmp_path / "d.gguf", arch, kv)
    # 原盤が本体のモデル: 設定値は対応しないので比べない (tokenizer・テンプレートは比べる)
    hf = _hf(tmp_path / "hf", config={"architectures": ["Qwen3ForCausalLM"], "num_hidden_layers": 64,
                                      "hidden_size": 5120})
    rep = F.run_files_gguf(hf, p)
    assert not _of(rep, "gguf_config_differs_from_hf")
    n = _of(rep, "gguf_draft_model_config_not_compared")
    assert len(n) == 1 and n[0]["level"] == "notice" and n[0]["detail"]["architecture"] == arch
    assert rep["results"]["comparison"]["tokens"]["n_gguf"] == len(TOKENS)
    assert reporting.classify(rep)["exit_code"] == 0
    p2 = _lm(tmp_path / "d2.gguf", arch, kv, template=TEMPLATE + "x")
    assert ("warning", "gguf_chat_template_differs_from_hf") in _kinds(F.run_files_gguf(hf, p2))
    # 原盤が下書き用のモデルそのもの: 設定値を比べる
    hf2 = _hf(tmp_path / "hf2", config={"architectures": [draft_arch], "num_hidden_layers": 4, "hidden_size": 32})
    rep2 = F.run_files_gguf(hf2, p)
    assert [f["path"] for f in _of(rep2, "gguf_config_differs_from_hf")] == [f"{arch}.block_count"]
    assert not _of(rep2, "gguf_draft_model_config_not_compared")


# --------------------------------------------------------------------------- 5. 拡張子が重みで中身が別の形式

def _mismatch_dir(d, name, data):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(data)
    return str(d)


@pytest.mark.parametrize("name,payload,kind", [
    ("model.gguf", ZIP_HEAD, "zip"), ("model.safetensors", ELF_HEAD, "elf")])
def test_weight_mismatch_scans_content(tmp_path, name, payload, kind):
    data = b"\x00" * 8192 + payload + b"\x00" * 4096
    b = _mismatch_dir(tmp_path / "b", name, data)
    a = tmp_path / "a"
    a.mkdir()
    write_safetensors(str(a / "x.safetensors"), {"w": np.ones((2, 2), np.float32)})
    for base in (None, str(a)):
        rep = F.run_files(base, b, external=False, manifest_name=None)
        mm = _of(rep, "weight_extension_format_mismatch")
        assert len(mm) == 1 and mm[0]["level"] == "danger"
        det = mm[0]["detail"]
        assert det["head_kind"] == kind and det["leading_zero_bytes"] == 8192 and det["all_zero"] is False
        assert det["first_nonzero_offset"] == 8192 and det["scan_truncated"] is False
        assert {"kind": kind, "offset": 8192} in det["embedded"]
        emb = _of(rep, "weight_file_embedded_executable_or_archive")
        assert len(emb) == 1 and emb[0]["level"] == "danger" and emb[0]["detail"]["kinds"] == [kind]
        assert emb[0]["path"] == name


def test_weight_mismatch_all_zero_has_no_extra_finding(tmp_path):
    b = _mismatch_dir(tmp_path / "b", "model.gguf", b"\x00" * 10000)
    rep = F.run_files(None, b, external=False, manifest_name=None)
    det = _of(rep, "weight_extension_format_mismatch")[0]["detail"]
    assert det["all_zero"] is True and det["head_kind"] == "zeros" and det["leading_zero_bytes"] == 10000
    assert det["embedded"] == [] and det["first_nonzero_offset"] is None
    assert not _of(rep, "weight_file_embedded_executable_or_archive")
    # 形式の目印でない中身 (テキスト) も追加の所見は出さない
    b2 = _mismatch_dir(tmp_path / "b2", "model.gguf", b"\x00" * 100 + b"hello world, not a weight file\n" * 20)
    rep2 = F.run_files(None, b2, external=False, manifest_name=None)
    assert _of(rep2, "weight_extension_format_mismatch")[0]["detail"]["head_kind"] == "text"
    assert not _of(rep2, "weight_file_embedded_executable_or_archive")


def test_weight_mismatch_scan_limit(tmp_path, monkeypatch):
    """上限 (先頭と末尾) を超えるファイルは両端だけを読み、省いたことを記録する。"""
    monkeypatch.setattr(gl, "GAP_SCAN_HEAD", 4096)
    monkeypatch.setattr(gl, "GAP_SCAN_TAIL", 1024)
    data = bytearray(64 * 1024)
    data[-512:-512 + len(ZIP_HEAD)] = ZIP_HEAD               # 末尾の範囲の中
    b = _mismatch_dir(tmp_path / "b", "model.gguf", bytes(data))
    rep = F.run_files(None, b, external=False, manifest_name=None)
    det = _of(rep, "weight_extension_format_mismatch")[0]["detail"]
    assert det["scan_truncated"] is True and det["scanned_bytes"] == 4096 + 1024
    assert det["leading_zero_bytes"] == 4096 and det["leading_zero_bytes_is_lower_bound"] is True
    assert det["head_kind"] == "zip" and det["first_nonzero_offset"] == len(data) - 512
    assert det["embedded"] == [{"kind": "zip", "offset": len(data) - 512}]
    assert _of(rep, "weight_file_embedded_executable_or_archive")
