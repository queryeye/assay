"""フォルダの中の GGUF どうしのテンプレートの食い違いを、役割 (本体・MTP 用・下書き用・mmproj など) ごとに比べる
ことの単体テスト。

役割はファイル名でなくヘッダの KV とテンソルの名前で決める (``files.gguf_role``)。同じ役割の中の食い違いは
warning ``gguf_chat_template_inconsistent``、役割の違う組の間の違いは notice ``gguf_chat_template_differs_across_roles``。
目印の点検と原盤との比較は役割に関係なく全部の GGUF に行う。

すべて無害な合成 (小さな F32 のテンソル、合成の語彙)。テンプレートは描画しない。
"""
import json
import os

import pytest

from _gguf_synth import ARRAY, STRING, TEMPLATE, f32_tensor, write_gguf
from kbi import reporting
from kbi.checks import files as F
from kbi.core import gguf_layout as gl, json_schema

try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except ImportError:                        # pragma: no cover
    HAVE_GGUF = False
needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")

U32, I32 = 4, 5
TOKENS = ["<s>", "</s>", "a", "b", "ab"]
T_MAIN = TEMPLATE
T_MTP = TEMPLATE + "{# mtp #}"
T_OTHER = TEMPLATE.replace("<|end|>", "<|eot|>")


def _tok():
    return [("tokenizer.ggml.model", STRING, "gpt2"), ("tokenizer.ggml.tokens", (ARRAY, STRING), TOKENS),
            ("tokenizer.ggml.token_type", (ARRAY, I32), [1] * len(TOKENS)),
            ("tokenizer.ggml.merges", (ARRAY, STRING), ["a b"]), ("tokenizer.ggml.bos_token_id", U32, 0)]


def _g(path, template, arch="qwen35", blocks=(0, 1), block_count=2, nextn=None, gtype=None):
    """blocks: テンソルを持つ層の番号。nextn: {arch}.nextn_predict_layers。"""
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    strings = {"general.architecture": arch, "tokenizer.chat_template": template}
    if gtype:
        strings["general.type"] = gtype
    kv = _tok() + [(f"{arch}.block_count", U32, block_count)]
    if nextn is not None:
        kv.append((f"{arch}.nextn_predict_layers", U32, nextn))
    write_gguf(str(path), [f32_tensor(f"blk.{i}.attn_q.weight", 4) for i in blocks] + [f32_tensor("token_embd.weight", 4)],
               strings=strings, kv=kv)
    return str(path)


def _run(base, d):
    rep = F.run_files(base, str(d), external=False, manifest_name=None)
    json_schema.validate_report(rep)
    return rep


def _of(rep, kind):
    return [f for f in rep["results"]["findings"] if f["kind"] == kind]


def _role(path):
    _st, lay = gl.structure(path)
    return F.gguf_role(lay)


# --------------------------------------------------------------------------- 役割の判定

def test_gguf_role_from_metadata(tmp_path):
    assert _role(_g(tmp_path / "a.gguf", T_MAIN))["role"] == "model"
    # 本体と MTP の層を両方持つ (番号 0 から): 本体
    assert _role(_g(tmp_path / "b.gguf", T_MAIN, blocks=(0, 1, 2), block_count=3, nextn=1))["role"] == "model"
    # MTP の層だけ (番号が block_count - nextn 以上): mtp
    r = _role(_g(tmp_path / "c.gguf", T_MTP, blocks=(2,), block_count=3, nextn=1))
    assert r["role"] == "mtp" and r["evidence"]["min_block_index"] == 2
    # nextn_predict_layers が 0 なら本体
    assert _role(_g(tmp_path / "d.gguf", T_MAIN, blocks=(2,), block_count=3, nextn=0))["role"] == "model"
    # 下書き用のアーキテクチャ・mmproj
    assert _role(_g(tmp_path / "e.gguf", T_MAIN, arch="dflash"))["role"] == "draft"
    assert _role(_g(tmp_path / "f.gguf", T_MAIN, arch="gemma4-assistant", blocks=(0, 1, 2, 3), block_count=4,
                    nextn=4))["role"] == "draft"
    assert _role(_g(tmp_path / "g.gguf", T_MAIN, arch="clip", gtype="mmproj"))["role"] == "mmproj"
    # 名前は使わない
    assert _role(_g(tmp_path / "mtp-model.gguf", T_MAIN))["role"] == "model"


# --------------------------------------------------------------------------- 原盤なし

def test_mtp_and_draft_templates_differ_only_across_roles(tmp_path):
    d = tmp_path / "d"
    _g(d / "model-Q4_K_M.gguf", T_MAIN)
    _g(d / "model-Q8_0.gguf", T_MAIN, blocks=(0, 1, 2), block_count=3, nextn=1)     # MTP の層を含む本体
    _g(d / "MTP" / "mtp-Q4_0.gguf", T_MTP, blocks=(2,), block_count=3, nextn=1)
    _g(d / "draft-Q8_0.gguf", T_OTHER, arch="dflash")
    rep = _run(None, d)
    assert not _of(rep, "gguf_chat_template_inconsistent")
    n = _of(rep, "gguf_chat_template_differs_across_roles")
    assert len(n) == 1 and n[0]["level"] == "notice" and n[0]["path"] == "tokenizer.chat_template"
    roles = n[0]["detail"]["roles"]
    assert set(roles) == {"model", "mtp", "draft"}
    assert roles["model"]["n_files"] == 2 and len(roles["model"]["sha256"]) == 1
    assert roles["mtp"]["files"] == ["MTP/mtp-Q4_0.gguf"]
    assert "model-Q4" not in json.dumps(n[0]["detail"]["roles"]["mtp"])
    assert reporting.classify(rep)["exit_code"] == 3                    # warning なし (原盤なしは判定できない)


def test_same_role_inconsistency_stays_warning(tmp_path):
    d = tmp_path / "d"
    _g(d / "model-Q4_K_M.gguf", T_MAIN)
    _g(d / "model-Q8_0.gguf", T_OTHER, blocks=(0, 1, 2), block_count=3, nextn=1)    # 本体どうしで違う
    _g(d / "mtp-Q4_0.gguf", T_MTP, blocks=(2,), block_count=3, nextn=1)
    _g(d / "mtp-Q8_0.gguf", T_MAIN, blocks=(2,), block_count=3, nextn=1)           # MTP どうしで違う
    rep = _run(None, d)
    inc = _of(rep, "gguf_chat_template_inconsistent")
    assert {(f["level"], f["detail"]["role"]) for f in inc} == {("warning", "model"), ("warning", "mtp")}
    m = next(f for f in inc if f["detail"]["role"] == "model")
    assert m["detail"]["files_by_variant"] == [["model-Q4_K_M.gguf"], ["model-Q8_0.gguf"]]
    assert len(_of(rep, "gguf_chat_template_differs_across_roles")) == 1
    assert reporting.classify(rep)["exit_code"] == 1


def test_same_template_across_roles_has_no_notice(tmp_path):
    d = tmp_path / "d"
    _g(d / "model-Q4_K_M.gguf", T_MAIN)
    _g(d / "mtp-Q4_0.gguf", T_MAIN, blocks=(2,), block_count=3, nextn=1)
    rep = _run(None, d)
    assert not _of(rep, "gguf_chat_template_inconsistent") and not _of(rep, "gguf_chat_template_differs_across_roles")


def test_markers_and_mmproj_are_unchanged(tmp_path):
    """目印は役割に関係なく全部の GGUF で数える。mmproj は食い違いの比較に入れない。"""
    d = tmp_path / "d"
    _g(d / "model-Q4_K_M.gguf", T_MAIN)
    _g(d / "mtp-Q4_0.gguf", T_MAIN + "{{ 'curl https://example.invalid/x' }}", blocks=(2,), block_count=3, nextn=1)
    _g(d / "mmproj-f16.gguf", T_OTHER, arch="clip", gtype="mmproj")
    rep = _run(None, d)
    k = {(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"]}
    assert ("warning", "chat_template_marker_command", "mtp-Q4_0.gguf:tokenizer.chat_template") in k
    assert ("warning", "chat_template_marker_remote", "mtp-Q4_0.gguf:tokenizer.chat_template") in k
    roles = _of(rep, "gguf_chat_template_differs_across_roles")[0]["detail"]["roles"]
    assert set(roles) == {"model", "mtp"}                               # mmproj は入れない
    assert not _of(rep, "gguf_chat_template_inconsistent")


# --------------------------------------------------------------------------- 原盤あり

@needs_gguf
def test_base_comparison_still_covers_every_role(tmp_path):
    hf = tmp_path / "hf"
    hf.mkdir()
    (hf / "tokenizer.json").write_text(json.dumps({"model": {"type": "BPE", "vocab": {t: i for i, t in enumerate(TOKENS)},
                                                             "merges": ["a b"]}, "added_tokens": []}))
    (hf / "tokenizer_config.json").write_text(json.dumps({"chat_template": T_MAIN}))
    (hf / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "bos_token_id": 0}))
    d = tmp_path / "d"
    _g(d / "model-Q4_K_M.gguf", T_MAIN)
    _g(d / "mtp-Q4_0.gguf", T_MTP, blocks=(2,), block_count=3, nextn=1)
    rep = _run(str(hf), d)
    k = {(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"]}
    assert ("warning", "gguf_chat_template_differs_from_hf", "mtp-Q4_0.gguf:tokenizer.chat_template") in k
    assert not any(kind == "gguf_chat_template_differs_from_hf" and p.startswith("model-")
                   for _, kind, p in k)
    assert ("notice", "gguf_chat_template_differs_across_roles", "tokenizer.chat_template") in k
    assert not _of(rep, "gguf_chat_template_inconsistent")
