"""GGUF の境界の場合 (未知のテンソルの型、分割ファイル、gemma4 の設定値の対応表) の単体テスト。

1. gguf パッケージが知らないテンソルの型 (独自の量子化形式) を含む GGUF: 原盤ありの比較が例外で落ちない
   (メタデータは比べ、構造は ``gguf_structure_undetermined``)。フォルダの中でも形式の不一致の danger にしない。
2. 分割 GGUF の 2 つ目以降 (``split.no`` が 0 でない): tokenizer・テンプレートが無いことを改変の warning にしない
   (notice ``gguf_split_continuation``)。フォルダの中の一式の欠けは notice ``gguf_split_incomplete``。
3. gemma4 の対応表: ``attention.key_length`` は ``global_head_dim``、``attention.key_length_swa`` は ``head_dim``、
   ``attention.head_count_kv`` は層ごとの配列。

すべて無害な合成 (小さな F32 のテンソル、合成の語彙。取得先は実在しない example.invalid だけを使う)。どこでも実行・描画しない。
"""
import json
import os
import struct

import pytest

from _gguf_synth import (ARRAY, STRING, TEMPLATE, f32_tensor, set_tensor_type, simple, write_gguf)
from kbi import cli, reporting
from kbi.checks import files as F
from kbi.core import determinism, gguf_layout as gl, json_schema

try:
    import gguf  # noqa: F401
    HAVE_GGUF = True
except ImportError:                        # pragma: no cover
    HAVE_GGUF = False
needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")

U32, I32, F32V, BOOL, U8 = 4, 5, 6, 7, 0
MZ_PAD = b"MZ" + b"\x00" * 4094
TOKENS = ["<s>", "</s>", "a", "b", "ab"]


def _kinds(rep, level=None):
    return {(f["level"], f["kind"]) for f in rep["results"]["findings"] if level is None or f["level"] == level}


def _tok_kv():
    return [("tokenizer.ggml.model", STRING, "gpt2"),
            ("tokenizer.ggml.tokens", (ARRAY, STRING), TOKENS),
            ("tokenizer.ggml.token_type", (ARRAY, I32), [3, 3, 1, 1, 1]),
            ("tokenizer.ggml.merges", (ARRAY, STRING), ["a b"]),
            ("tokenizer.ggml.bos_token_id", U32, 0)]


def _model(path, unknown_type=None, template=TEMPLATE, extra_kv=(), split=None, tensors=None, trailing=b""):
    """tokenizer と chat template を持つ合成の GGUF。unknown_type: 2 つ目のテンソルの型番号を書き換える値。"""
    kv = _tok_kv() + list(extra_kv)
    if split is not None:
        kv += [("split.no", 2, split[0]), ("split.count", 2, split[1])]
        if len(split) > 2:
            kv.append(("split.tensors.count", I32, split[2]))
    strings = {"general.architecture": "llama"}
    if template is not None:
        strings["tokenizer.chat_template"] = template
    ts = tensors or [f32_tensor("blk.0.attn_q.weight", 8), f32_tensor("blk.0.custom_quant.weight", 8, 2.0)]
    write_gguf(path, ts, strings=strings, kv=kv, trailing=trailing)
    if unknown_type is not None:
        set_tensor_type(path, ts[-1][0], unknown_type)
    return str(path)


def _hf(d, template=TEMPLATE, config=None):
    os.makedirs(d, exist_ok=True)
    vocab = {t: i for i, t in enumerate(TOKENS)}
    with open(os.path.join(d, "tokenizer.json"), "w") as fh:
        json.dump({"model": {"type": "BPE", "vocab": vocab, "merges": ["a b"]}, "added_tokens": []}, fh)
    with open(os.path.join(d, "tokenizer_config.json"), "w") as fh:
        json.dump({"chat_template": template}, fh)
    with open(os.path.join(d, "config.json"), "w") as fh:
        json.dump(config or {"model_type": "llama", "bos_token_id": 0}, fh)
    return str(d)


# --------------------------------------------------------------------------- 1. 未知のテンソルの型

@needs_gguf
def test_gguf_package_rejects_unknown_tensor_type(tmp_path):
    """前提の確認: gguf パッケージの読み取りは未知の型で例外を出す。"""
    from kbi.core import io_gguf
    p = _model(tmp_path / "u.gguf", unknown_type=42)
    with pytest.raises(ValueError):
        io_gguf.GGUFIndex.open(p)


@needs_gguf
@pytest.mark.parametrize("utype", [42, 143])
def test_unknown_tensor_type_gguf_vs_gguf(tmp_path, utype):
    base = _model(tmp_path / "base.gguf")
    der = _model(tmp_path / "der.gguf", unknown_type=utype)
    rep = F.run_files_gguf(base, der)
    json_schema.validate_report(rep)
    r = rep["results"]
    assert r["mode"] == "gguf_vs_gguf" and r["status"] == "differs"
    und = [f for f in r["findings"] if f["kind"] == "gguf_structure_undetermined"]
    assert len(und) == 1 and und[0]["detail"] == {"reason": "unknown_tensor_type",
                                                  "unknown_types": [f"type_{utype}"],
                                                  "n_unknown_type": 1, "n_tensors": 2}
    # メタデータは比べた (同じ tokenizer・テンプレートなので差分の所見は無い)
    assert {k for _, k in _kinds(rep)} == {"gguf_structure_undetermined"}
    assert r["comparison"]["tokens"]["n_deriv"] == len(TOKENS)
    assert reporting.classify(rep)["exit_code"] == 1


@needs_gguf
def test_unknown_tensor_type_still_finds_template_change(tmp_path):
    base = _model(tmp_path / "base.gguf")
    der = _model(tmp_path / "der.gguf", unknown_type=42,
                 template=TEMPLATE + "{{ 'curl https://example.invalid/x' }}")
    k = _kinds(F.run_files_gguf(base, der))
    assert ("warning", "gguf_chat_template_changed") in k
    assert ("warning", "chat_template_marker_command") in k


@needs_gguf
def test_unknown_tensor_type_hf_dir_vs_gguf_and_cli(tmp_path):
    hf = _hf(tmp_path / "hf")
    der = _model(tmp_path / "der.gguf", unknown_type=42)
    rep = F.run_files_gguf(hf, der)
    assert rep["results"]["mode"] == "hf_dir_vs_gguf"
    assert {k for _, k in _kinds(rep, "warning")} == {"gguf_structure_undetermined"}
    out = str(tmp_path / "r.json")
    assert cli.main(["files", hf, der, "-o", out]) == 1          # 4 (想定外の失敗) にしない


@needs_gguf
def test_unknown_tensor_type_in_folder_is_not_format_mismatch(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    _model(a / "m.gguf")
    _model(b / "m.gguf", unknown_type=42)
    for base in (str(a), None):
        rep = F.run_files(base, str(b), external=False, manifest_name=None)
        k = {(f["level"], f["kind"], f["path"]) for f in rep["results"]["findings"]}
        assert not any(kind == "weight_extension_format_mismatch" for _, kind, _ in k)
        assert ("warning", "gguf_structure_undetermined", "m.gguf") in k
        assert not any(kind == "gguf_unreadable" for _, kind, _ in k)
    ent = F.run_files(str(a), str(b), external=False, manifest_name=None)["results"]["gguf"][0]
    assert ent["mode"] == "gguf_vs_gguf"


@needs_gguf
def test_truncated_header_with_base_is_a_finding_not_a_crash(tmp_path):
    base = _model(tmp_path / "base.gguf")
    p = tmp_path / "t.gguf"
    full = open(_model(tmp_path / "full.gguf"), "rb").read()
    p.write_bytes(full[:120])                       # KV の途中で切れる
    rep = F.run_files_gguf(base, str(p))
    json_schema.validate_report(rep)
    assert rep["results"]["status"] == "not_compared"
    assert rep["results"]["comparison"] == {"skipped": "deriv_unreadable"}
    f = [x for x in rep["results"]["findings"] if x["kind"] == "gguf_unreadable"]
    assert f and f[0]["detail"]["error"] == "GGUFLayoutError"
    assert f[0]["detail"]["reason"] in ("truncated_header", "bad_array_length")
    assert cli.main(["files", base, str(p), "-o", str(tmp_path / "r.json")]) == 1
    rep2 = F.run_files_gguf(str(p), base)            # 原盤の側が読めない
    assert rep2["results"]["comparison"] == {"skipped": "base_unreadable"}


@needs_gguf
def test_own_metadata_reader_matches_gguf_package(tmp_path):
    """自前の KV の読み取りは gguf パッケージ (GGUFReader の contents) と同じ値を返す (レポートのバイトを保つ)。"""
    from kbi.core import io_gguf
    kv = [("x.u8", U8, 7), ("x.i32", I32, -5), ("x.f32", F32V, 0.1), ("x.b", BOOL, True),
          ("x.f64", 12, 1.0 / 3), ("x.i64", 11, -(1 << 40)), ("x.u16", 2, 65535),
          ("x.arr_f", (ARRAY, F32V), [0.1 * i for i in range(20)]),
          ("x.arr_b", (ARRAY, BOOL), [True, False] * 12), ("x.arr_s", (ARRAY, STRING), ["p", "q", "日本"]),
          ("x.nested", (ARRAY, (ARRAY, I32)), [[1, 2], [3]]), ("x.empty", (ARRAY, I32), []),
          ("x.bad_utf8", STRING, b"\xff\xfe"), ("general.sampling.temp", F32V, 0.7),
          ("tokenizer.chat_template.tool_use", STRING, TEMPLATE + "x")]
    p = _model(tmp_path / "m.gguf", extra_kv=kv)
    g = io_gguf.GGUFIndex.open(p)
    new = F.gguf_metadata(p)
    old_kv = {}
    for k in g.field_keys():
        if k.startswith("GGUF.") or k in F.GGUF_TOKEN_KEYS or k.startswith("tokenizer.chat_template"):
            continue
        old_kv[k] = F._gguf_value(g.field(k))
    assert determinism.dumps(new["kv"]) == determinism.dumps(old_kv)
    assert list(new["kv"]) == list(old_kv)
    assert new["kv"]["x.bad_utf8"] is None and new["kv"]["x.nested"] == [1, 2, 3]
    assert new["tokens"] == list(g.field("tokenizer.ggml.tokens"))
    assert new["merges"] == list(g.field("tokenizer.ggml.merges"))
    assert new["templates"] == {k: g.field(k) for k in g.field_keys() if k.startswith("tokenizer.chat_template")}


def test_read_metadata_rejects_duplicate_key(tmp_path):
    p = _model(tmp_path / "d.gguf", extra_kv=[("x.a", U32, 1), ("x.a", U32, 2)])
    with pytest.raises(gl.GGUFLayoutError) as e:
        gl.read_metadata(p)
    assert e.value.reason == "duplicate_kv_key"


# --------------------------------------------------------------------------- 2. 分割 GGUF

def _split_set(d, n=3, missing=(), trailing_on=None, tensors_count=None):
    os.makedirs(d, exist_ok=True)
    total = tensors_count if tensors_count is not None else n
    paths = []
    for i in range(n):
        if i in missing:
            continue
        name = os.path.join(d, f"model-{i + 1:05d}-of-{n:05d}.gguf")
        tr = MZ_PAD if trailing_on == i else b""
        if i == 0:
            _model(name, split=(0, n, total), tensors=[f32_tensor("blk.0.w", 8)], trailing=tr)
        else:
            write_gguf(name, [f32_tensor(f"blk.{i}.w", 8)], trailing=tr,
                       kv=[("split.no", 2, i), ("split.count", 2, n), ("split.tensors.count", I32, total)])
        paths.append(name)
    return paths


@needs_gguf
def test_split_continuation_with_base_is_notice_not_tamper(tmp_path):
    hf = _hf(tmp_path / "hf")
    parts = _split_set(str(tmp_path / "g"), n=3, trailing_on=2)
    base_first = parts[0]
    for base in (hf, base_first):
        rep = F.run_files_gguf(base, parts[2])
        json_schema.validate_report(rep)
        r = rep["results"]
        kinds = {k for _, k in _kinds(rep)}
        assert ("notice", "gguf_split_continuation") in _kinds(rep)
        assert not kinds & {"gguf_tokens_differ_from_hf", "gguf_merges_differ_from_hf",
                            "gguf_chat_template_differs_from_hf", "gguf_tokens_changed",
                            "gguf_chat_template_changed", "gguf_merges_changed"}
        # 構造の検査は行う (末尾の余りは原盤の有無によらず拾う)
        assert ("danger", "gguf_trailing_executable_or_archive") in _kinds(rep)
        assert r["status"] == "not_compared" and r["comparison"]["skipped"] == "split_continuation"
        assert r["comparison"]["split"]["deriv"] == {"no": 2, "count": 3, "tensors_count": 3}
    # 最初の分割はふつうに比べる (同じ tokenizer・テンプレート)
    rep = F.run_files_gguf(hf, parts[0])
    assert not any(f["level"] in ("danger", "warning") for f in rep["results"]["findings"])
    assert rep["results"]["status"] == "identical"


@needs_gguf
def test_split_decided_by_kv_not_by_name(tmp_path):
    """名前が分割の形でも KV に split.* が無ければ分割として扱わない。tokenizer が無いので
    tokenizer を持たない GGUF の notice になり、分割の notice は出ない。tokenizer を持てば比べる。"""
    hf = _hf(tmp_path / "hf")
    p = str(tmp_path / "x-00002-of-00002.gguf")
    write_gguf(p, [f32_tensor("w", 8)])
    k = _kinds(F.run_files_gguf(hf, p))
    assert ("notice", "gguf_split_continuation") not in k
    assert ("notice", "gguf_no_tokenizer_not_compared") in k
    p2 = str(tmp_path / "y-00002-of-00002.gguf")
    write_gguf(p2, [f32_tensor("w", 8)], strings={"general.architecture": "llama"},
               kv=[("tokenizer.ggml.tokens", (ARRAY, STRING), ["<s>", "</s>", "a"])])
    k2 = _kinds(F.run_files_gguf(hf, p2))
    assert ("notice", "gguf_split_continuation") not in k2
    assert ("warning", "gguf_tokens_differ_from_hf") in k2


@needs_gguf
def test_split_set_in_folder(tmp_path):
    hf = _hf(tmp_path / "hf")
    d = tmp_path / "d"
    _split_set(str(d / "Q4"), n=3)
    rep = F.run_files(hf, str(d), external=False, manifest_name=None)
    fs = rep["results"]["findings"]
    assert not any(f["kind"] in ("gguf_split_incomplete", "gguf_tokens_differ_from_hf",
                                 "gguf_chat_template_differs_from_hf") for f in fs)
    modes = {g["path"]: g["mode"] for g in rep["results"]["gguf"]}
    assert modes == {"Q4/model-00001-of-00003.gguf": "hf_dir_vs_gguf",
                     "Q4/model-00002-of-00003.gguf": "split_continuation",
                     "Q4/model-00003-of-00003.gguf": "split_continuation"}


def test_split_set_incomplete_is_notice(tmp_path):
    d = tmp_path / "d"
    _split_set(str(d), n=4, missing=(2,))
    rep = F.run_files(None, str(d), external=False, manifest_name=None)
    inc = [f for f in rep["results"]["findings"] if f["kind"] == "gguf_split_incomplete"]
    assert len(inc) == 1 and inc[0]["level"] == "notice"
    det = inc[0]["detail"]
    assert det["missing_split_no"] == [2] and det["split_count"] == 4 and det["first_split_present"] is True
    # テンソル数の合計が split.tensors.count と合わない
    d2 = tmp_path / "d2"
    _split_set(str(d2), n=2, tensors_count=5)
    inc2 = [f for f in F.run_files(None, str(d2), external=False, manifest_name=None)["results"]["findings"]
            if f["kind"] == "gguf_split_incomplete"]
    assert inc2 and inc2[0]["detail"]["tensors_count_expected"] == 5 and inc2[0]["detail"]["tensors_count_found"] == 2
    # そろった一式は所見なし
    d3 = tmp_path / "d3"
    _split_set(str(d3), n=2)
    assert not [f for f in F.run_files(None, str(d3), external=False, manifest_name=None)["results"]["findings"]
                if f["kind"] == "gguf_split_incomplete"]


# --------------------------------------------------------------------------- 3. gemma4 の対応表

def _gemma4_cfg(n_layers=18):
    lt = ["sliding_attention" if (i + 1) % 6 else "full_attention" for i in range(n_layers)]
    return {"architectures": ["Gemma4ForConditionalGeneration"], "model_type": "gemma4",
            "text_config": {"head_dim": 256, "global_head_dim": 512, "num_key_value_heads": 8,
                            "num_global_key_value_heads": 1, "num_attention_heads": 16,
                            "num_hidden_layers": n_layers, "layer_types": lt, "hidden_size": 64}}


def _gemma4_gguf(path, cfg, kv_override=None):
    t = cfg["text_config"]
    hc = [t["num_key_value_heads"] if x == "sliding_attention" else t["num_global_key_value_heads"]
          for x in t["layer_types"]]
    kv = {"gemma4.block_count": (U32, t["num_hidden_layers"]), "gemma4.embedding_length": (U32, t["hidden_size"]),
          "gemma4.attention.head_count": (U32, t["num_attention_heads"]),
          "gemma4.attention.head_count_kv": ((ARRAY, I32), hc),
          "gemma4.attention.key_length": (U32, t["global_head_dim"]),
          "gemma4.attention.key_length_swa": (U32, t["head_dim"])}
    kv.update(kv_override or {})
    write_gguf(path, [f32_tensor("w", 8)], strings={"general.architecture": "gemma4"},
               kv=[(k, ty, v) for k, (ty, v) in kv.items()])
    return str(path)


@needs_gguf
def test_gemma4_config_map(tmp_path):
    cfg = _gemma4_cfg()
    hf = _hf(tmp_path / "hf", config=cfg)
    p = _gemma4_gguf(tmp_path / "g.gguf", cfg)
    rep = F.run_files_gguf(hf, p)
    c = rep["results"]["comparison"]["config"]
    assert not any(f["kind"] == "gguf_config_differs_from_hf" for f in rep["results"]["findings"])
    assert {"gemma4.attention.key_length", "gemma4.attention.key_length_swa",
            "gemma4.attention.head_count_kv"} <= set(c["compared"])
    # 書き換えれば拾う (層ごとの配列の 1 か所、全体注意の head_dim)
    t = cfg["text_config"]
    hc = [t["num_key_value_heads"] if x == "sliding_attention" else 1 for x in t["layer_types"]]
    hc[5] = 8
    p2 = _gemma4_gguf(tmp_path / "g2.gguf", cfg, {"gemma4.attention.head_count_kv": ((ARRAY, I32), hc),
                                                  "gemma4.attention.key_length": (U32, 256)})
    bad = {f["path"] for f in F.run_files_gguf(hf, p2)["results"]["findings"]
           if f["kind"] == "gguf_config_differs_from_hf"}
    assert bad == {"gemma4.attention.head_count_kv", "gemma4.attention.key_length"}


@needs_gguf
def test_long_per_layer_array_is_compared_by_value(tmp_path):
    """汎用の対応表でも、層ごとの長い配列 (17 個以上) を「GGUF に無い」扱いにしない (値で比べる)。"""
    hf = _hf(tmp_path / "hf", config={"model_type": "llama", "num_key_value_heads": 4})
    p = str(tmp_path / "l.gguf")
    write_gguf(p, [f32_tensor("w", 8)], strings={"general.architecture": "llama"},
               kv=[("llama.attention.head_count_kv", (ARRAY, I32), [4] * 20)])
    assert not any(f["kind"] == "gguf_config_differs_from_hf" for f in F.run_files_gguf(hf, p)["results"]["findings"])
    p2 = str(tmp_path / "l2.gguf")
    write_gguf(p2, [f32_tensor("w", 8)], strings={"general.architecture": "llama"},
               kv=[("llama.attention.head_count_kv", (ARRAY, I32), [4] * 19 + [2])])
    assert any(f["kind"] == "gguf_config_differs_from_hf" for f in F.run_files_gguf(hf, p2)["results"]["findings"])


@needs_gguf
def test_split_continuation_alone_with_base_is_undetermined(tmp_path):
    """原盤を渡しても、分割の 2 つ目以降だけではメタデータを比べていない。所見が無くても「所見なし」(0) にせず
    「判定できない」(3) にする (--no-base の扱いと同じ考え方)。"""
    hf = _hf(tmp_path / "hf")
    parts = _split_set(str(tmp_path / "g"), n=3)
    out = str(tmp_path / "r.json")
    assert cli.main(["files", hf, parts[1], "-o", out]) == 3
    assert cli.main(["files", hf, parts[0], "-o", str(tmp_path / "r0.json")]) == 0      # 最初の分割は比べるので 0
    m = str(tmp_path / "m.json")
    assert cli.main(["report", out, "-o", m]) == 3
    assert json.load(open(m, encoding="utf-8"))["results"]["overall"]["outcome"] == "undetermined"
