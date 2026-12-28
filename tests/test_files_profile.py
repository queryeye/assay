"""配布物の素性 (results.profile)、掛けられる検査の見込み、原盤と見比べた印の単体テスト。

どれも観察と表示で、所見の重さ・件数・区分・終了コードを変えないことを併せて確かめる。合成の小さなフォルダだけを使う。
"""
import copy
import json
import os
import shutil

import numpy as np
import pytest

from _gguf_synth import TEMPLATE, f32_tensor, write_gguf
from _synth import write_safetensors
from kbi import cli, reporting
from kbi.checks import files as F
from kbi.core import applicability as A
from kbi.core import json_schema
from kbi.core import profile as P

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(obj if isinstance(obj, str) else json.dumps(obj))


def _folder(root, config=None, names=("model.layers.0.w",), n=64, template=True, **files):
    os.makedirs(root, exist_ok=True)
    if config is not None:
        _write(f"{root}/config.json", config)
    if names:
        write_safetensors(f"{root}/model.safetensors", {k: np.zeros(n, dtype=np.float32) for k in names})
    if template:
        _write(f"{root}/tokenizer_config.json", {"chat_template": "{{ messages }}"})
    for k, v in files.items():
        _write(f"{root}/{k}", v)
    return str(root)


LLAMA = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}


def _run(b, d):
    rep = F.run_files(b, d, external=False, manifest_name=None)
    json_schema.validate_report(rep)
    return rep


def _sum(rep):
    return P.summarize(rep["results"]["profile"])


def _merged(rep, lang="ja"):
    # レポートを書いて読み直した形でまとめる
    r = json.loads(json.dumps(rep))
    m = reporting.merge_reports([("files.json", "0" * 64, r)], lang=lang)
    return m, reporting.to_markdown(m)


# --------------------------------------------------------------------------- 素性

def test_plain_pair(tmp_path):
    b, d = (_folder(tmp_path / x, LLAMA) for x in "bd")
    rep = _run(b, d)
    p = rep["results"]["profile"]
    assert p["observations"] == [] and p["comparison"] == {"weight_bytes_ratio": 1.0, "n_common_weight_names": 1}
    x = p["deriv"]
    assert x["safetensors"] == {"n_tensors": 1, "dtypes": {"BF16": {"n": 1, "bytes": 128}}}
    assert x["model"] == [{"path": "config.json", "model_type": "llama", "architectures": ["LlamaForCausalLM"]}]
    assert x["quantization"]["stored_quantized"] is False
    ja, en = (P.lines(_sum(rep), lang) for lang in ("ja", "en"))
    assert len(ja) == len(en) == 3 and ja[0].startswith("派生: safetensors 1 ファイル") and en[2].startswith("Base: ")
    assert "BF16 (1 本、128 B)" in ja[0] and "BF16 (1, 128 B)" in en[0]
    assert P.screen_lines(_sum(rep), "en") == en[:2]
    assert not any("぀" <= c <= "鿿" for x in en for c in x)


def test_adapter_and_model_card(tmp_path):
    d = _folder(tmp_path / "d", None, ["base_model.x.lora_A.weight"], template=False, **{
        "adapter_config.json": {"peft_type": "LORA", "r": 45, "lora_alpha": 90, "target_modules": ["q_proj", "o_proj"],
                                "base_model_name_or_path": "org/base_model"},
        "README.md": "---\npipeline_tag: text-to-image  # c\nlibrary_name: 'peft'\n---\npipeline_tag: other\n"})
    s = _sum(_run(None, d))
    assert s["observations"] == ["adapter"] and s["base"] is None
    assert s["deriv"]["card"] == {"pipeline_tag": "text-to-image", "library_name": "peft"}
    ja, en = "\n".join(P.lines(s, "ja")), "\n".join(P.lines(s, "en"))
    assert "アダプタ (LORA): r 45、alpha 90、対象の層 o_proj / q_proj、元のモデル org/base_model" in ja
    assert "adapter (LORA): r 45, alpha 90, target layers o_proj / q_proj, made for org/base_model" in en


def test_observations_of_a_companion_part(tmp_path):
    b = _folder(tmp_path / "b", LLAMA, n=100000)
    d = _folder(tmp_path / "d", {"_class_name": "FluxPipeline"}, ["other.w"], n=8)
    rep = _run(b, d)
    assert rep["results"]["profile"]["observations"] == ["deriv_much_smaller", "no_common_weight_names"]
    assert "FluxPipeline" in "\n".join(P.lines(_sum(rep), "ja"))
    assert not {"deriv_much_smaller", "no_common_weight_names"} & {f["kind"] for f in rep["results"]["findings"]}
    assert _sum(_run(b, _folder(tmp_path / "e", LLAMA, ())))["observations"] == ["deriv_has_no_weights"]


@pytest.mark.parametrize("config,names,fam", [
    ({"quantization_config": {"quant_method": "fp8"}}, ["a.weight", "a.weight_scale"], []),
    ({"quantization_config": {"quant_method": "exl3", "bits": 3.0}}, ["a.trellis"], ["exl3"]),
    ({"quantization": {"bits": 4, "group_size": 64}}, ["a.weight"], ["mlx"]),
    ({"quantization_config": {"quant_method": "x", "config_groups": {"g": {"format": "mxfp4-pack"}}}}, ["a.w"],
     ["mxfp4"])])
def test_quantization(tmp_path, config, names, fam):
    b = _folder(tmp_path / "b", {**LLAMA, **config}, [*names, "k.w"])
    s = _sum(_run(b, _folder(tmp_path / "d", LLAMA, ["k.w"])))
    assert s["base"]["quantized"] is True and s["base"]["families"] == fam and s["deriv"]["quantized"] is False
    assert s["observations"] == ["base_stored_quantized"]
    assert "原盤そのものが量子化の格納" in P.lines(s, "ja")[-1] and "stored quantized" in P.lines(s, "en")[-1]


def test_gguf_file_types_match_the_gguf_package():
    gguf = pytest.importorskip("gguf")
    pkg = {int(x): x.name for x in gguf.LlamaFileType if x.name != "GUESSED"}
    both = set(pkg) & set(P.GGUF_FILE_TYPES)                    # パッケージの版によって、新しい値が無い・増えている
    assert len(both) > 25 and all(pkg[i] == P.GGUF_FILE_TYPES[i] for i in both)
    assert len(P.GGUF_FILE_TYPES) == 35 and P.GGUF_FILE_TYPES[38] == "MOSTLY_MXFP4_MOE" and P.GGUF_FILE_TYPES[40] == "MOSTLY_Q1_0"
    # 表にだけある値・パッケージにだけある値は、どちらの版も知っている範囲より新しいものだけ
    assert min(set(P.GGUF_FILE_TYPES) - both, default=99) > max(both) and min(set(pkg) - both, default=99) > max(both)


def test_gguf_folder_and_single_file(tmp_path):
    pytest.importorskip("gguf")
    d = tmp_path / "d"
    d.mkdir()
    write_gguf(str(d / "m.gguf"), [f32_tensor("w", 8)], strings={"general.architecture": "llama",
                                                                 "tokenizer.chat_template": TEMPLATE},
               u32={"general.file_type": 15})
    b = _folder(tmp_path / "b", LLAMA)
    for rep in (_run(b, str(d)), F.run_files_gguf(b, str(d / "m.gguf")), F.run_files_gguf(None, str(d / "m.gguf"))):
        s = _sum(rep)
        g = s["deriv"]["gguf"]
        assert g["architectures"]["values"] == ["llama"] and g["file_types"]["values"] == ["MOSTLY_Q4_K_M"] and g["n_tensors"] == 1
        assert g["types"]["rows"] == [["F32", 1, 32]]
    s = _sum(F.run_files_gguf(str(d / "m.gguf"), str(d / "m.gguf")))
    assert s["base"]["gguf"] == s["deriv"]["gguf"] and P.lines(s, "en")


ODD = (None, True, -1, 1.5, 10 ** 400, float("nan"), "x", "", [], [1], [None], {}, {"a": 1}, {"a": {"n": "x"}})


def _walk(x, path=()):
    yield path
    for k, v in (x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ()):
        yield from _walk(v, path + (k,))


def test_a_profile_from_outside_never_raises(tmp_path):
    """どの欄がどの型に入れ替わっていても、素性の行・見込み・まとめが例外で止まらない。"""
    b = _folder(tmp_path / "b", {**LLAMA, "quantization_config": {"quant_method": "fp8", "config_groups": {
        "g": {"format": "f"}}}})
    d = _folder(tmp_path / "d", LLAMA, **{"adapter_config.json": {"r": 1, "target_modules": ["a"]},
                                          "README.md": "---\nlibrary_name: x\n---\n"})
    good = _run(b, d)["results"]["profile"]
    good["deriv"]["gguf"] = P._gguf([{"path": "m.gguf", "types": {"F32": [1, 4]}, "file_type": 1, "n_tensors": 1,
                                      "architecture": "llama", "split": {"count": 2}}], 1)
    good["deriv"]["formats"]["gguf"] = {"n_files": 1, "bytes": 4}
    assert P.summarize(good)["deriv"]["gguf"]["n_split"] == 1
    n = 0
    for path in _walk(good):
        for bad in ODD:
            p = copy.deepcopy(good)
            if path:
                x = p
                for k in path[:-1]:
                    x = x[k]
                x[path[-1]] = bad
            else:
                p = bad
            s = P.summarize(p)
            if s is not None:
                for lang in ("ja", "en"):
                    assert all(isinstance(t, str) for t in P.lines(s, lang) + P.screen_lines(s, lang))
                    assert set(A.evaluate(s, lang)) == set(A.CHECKS)
                json.dumps(s, allow_nan=False)
            n += 1
    assert n > 500


def test_markdown_section(tmp_path):
    d = _folder(tmp_path / "d", {"model_type": "a|b`c\n# x*y*<i>", "architectures": ["[z](u)"]})
    rep = _run(_folder(tmp_path / "b", LLAMA), d)
    for lang, head in (("ja", "## 配布物の素性"), ("en", "## What is being inspected")):
        md = _merged(rep, lang)[1].splitlines()
        i = md.index(head)
        assert i < md.index("## 総合の決め方" if lang == "ja" else "## How the overall result is decided")
        body = [x for x in md[i + 1:i + 9] if x.startswith("- ")]
        assert 3 <= len(body) <= 5 and "\n# x" not in "\n".join(md)
        text = "\n".join(body)
        assert "<i>" not in text and "[z](u)" not in text and "*y*" not in text.replace("\\*", "")
    old = copy.deepcopy(rep)
    del old["results"]["profile"]
    m, md = _merged(old)
    assert "## 配布物の素性" not in md and "profile" not in m["results"]["checks"][0]
    assert not any("applicable" in x for x in m["results"]["not_run"]) and "この組で実行できる" not in md
    assert not {"profile", "profile_error"} & set(m["results"]["checks"][0])
    assert _merged(rep)[0]["results"]["overall"] == m["results"]["overall"]


def test_screen(tmp_path, capsys):
    b, d = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", LLAMA)
    out = str(tmp_path / "r.json")
    for lang, word in (("ja", "派生: safetensors"), ("en", "Derivative: safetensors")):
        cli.main(["files", b, d, "--no-external", "-o", out, "--lang", lang])
        assert word in capsys.readouterr().out
        cli.main(["files", b, d, "--no-external", "-o", out, "--lang", lang, "-q"])
        assert word not in capsys.readouterr().out
        cli.main(["report", out, "-o", str(tmp_path / "all.json"), "--lang", lang])
        text = capsys.readouterr().out
        assert ("この組で実行できるもの: shape, " if lang == "ja" else "can be run on this pair: shape, ") in text


# --------------------------------------------------------------------------- 掛けられる検査の見込み

def _ok(s, lang="en"):
    return {k for k, v in A.evaluate(s, lang).items() if v["applicable"]}


def test_applicability(tmp_path):
    b = _folder(tmp_path / "b", LLAMA)
    d = _folder(tmp_path / "d", LLAMA)
    s = _sum(_run(b, d))
    assert _ok(s) == {"shape", "behavior", "lens", "trigger", "merge"}
    assert "do not show a quantized version" in A.evaluate(s, "en")["quantstatic"]["reason"]
    assert _ok(_sum(_run(None, d))) == set()
    q = _folder(tmp_path / "q", {**LLAMA, "quantization_config": {"quant_method": "exl3"}}, ["model.layers.0.trellis"])
    s = _sum(_run(b, q))
    assert _ok(s) == {"quantstatic", "quantcross"}
    ev = A.evaluate(s, "ja")
    assert ev["quantcross"]["command"].startswith("assay quant cross --backend hf FULL QUANT ")
    assert ev["trigger"]["reason"] == "派生が量子化の格納"
    ad = _folder(tmp_path / "a", None, ["x.lora_A.weight", "x.lora_B.weight"], **{
        "adapter_config.json": {"peft_type": "LORA", "r": 1}})
    s = _sum(_run(b, ad))
    assert _ok(s) == {"shape", "lens"} and "アダプタ" in A.evaluate(s, "ja")["trigger"]["reason"]   # shape はアダプタの差を調べる
    s = _sum(_run(ad, b))
    assert not {"shape", "lens"} & _ok(s) and "原盤がアダプタ" in A.evaluate(s, "ja")["shape"]["reason"]
    other = _folder(tmp_path / "o", {"model_type": "mamba", "architectures": ["MambaForCausalLM"]})
    assert "lens" not in _ok(_sum(_run(other, d)))
    no_t = _folder(tmp_path / "n", LLAMA, template=False)
    assert _ok(_sum(_run(b, no_t))) == {"shape", "lens", "merge"}
    remote = _folder(tmp_path / "r", {**LLAMA, "auto_map": {"AutoModel": "m.X"}})
    assert any("auto_map" in n for n in A.evaluate(_sum(_run(b, remote)), "ja")["trigger"]["notes"])


AB = ("x.lora_A.weight", "x.lora_B.weight")


@pytest.mark.parametrize("config,names,ok", [
    ({"peft_type": "LORA"}, AB, True), ({"peft_type": "LORA", "use_rslora": True}, AB, True),
    ({"peft_type": "LORA"}, (*AB, "e.lora_embedding_A", "e.lora_embedding_B"), True),     # 計算できる組が 1 つはある
    ({"peft_type": "LORA", "use_dora": True}, AB, False), ({"peft_type": "LORA"}, (*AB, "x.lora_magnitude_vector"), False),
    ({"peft_type": "LORA", "init_lora_weights": "pissa"}, AB, False), ({"peft_type": "LORA"}, AB[:1], False),
    ({"peft_type": "LOHA"}, ("x.hada_w1_a", "x.hada_w1_b"), False), ({"peft_type": "LOKR"}, ("x.lokr_w1",), False),
    ({"peft_type": "IA3"}, ("x.ia3_l",), False), ({"peft_type": "LORA"}, ("x.weight",), False),
    ({"r": 1}, AB, False), ({"peft_type": ["LORA"]}, AB, False), ("{broken", AB, False), ([1], AB, False)])
def test_shape_is_offered_only_for_a_plain_lora(tmp_path, config, names, ok):
    """アダプタに shape を勧めるのは、shape が差を計算できる素の LoRA だけ。種類を読み取れないものも勧めない。"""
    b = _folder(tmp_path / "b", LLAMA, ["x.weight"])
    s = _sum(_run(b, _folder(tmp_path / "a", None, names, **{"adapter_config.json": config})))
    assert s["deriv"]["adapter"]["plain_lora"] is ok
    assert _ok(s) == ({"shape", "lens"} if ok else set())
    for k in ("behavior", "trigger", "merge"):                          # マージしたフォルダが要る
        assert "派生がアダプタ" in A.evaluate(s, "ja")[k]["reason"]
    if not ok:
        assert A.evaluate(s, "en")["lens"] == A.evaluate(s, "en")["shape"]
        for lang, words in (("ja", ("この種類のアダプタは未対応", "マージしたフォルダなら実行できる")),
                            ("en", ("this kind of adapter is not supported", "can be run on the folder merged"))):
            assert all(w in A.evaluate(s, lang)["shape"]["reason"] for w in words)


def test_plain_lora_agrees_with_shape(tmp_path):
    """素性の判定と、shape が実際に計算できたか (``plan`` の usable) が合う。"""
    from kbi.checks import shape_adapter as sad
    from kbi.checks.shape import FLOAT_DTYPES
    from kbi.core import io_safetensors as io
    b = str(tmp_path / "b")
    os.makedirs(b)
    write_safetensors(f"{b}/model.safetensors", {"x.weight": np.ones((4, 4), dtype=np.float32)})
    for i, (cfg, extra) in enumerate((({"peft_type": "LORA"}, ()), ({"peft_type": "LORA", "use_dora": True}, ()),
                                      ({"peft_type": "LORA"}, ("x.lora_magnitude_vector",)), ({"peft_type": "LOHA"}, ()))):
        d = str(tmp_path / f"a{i}")
        _write(f"{d}/adapter_config.json", {**cfg, "r": 2, "lora_alpha": 2})
        write_safetensors(f"{d}/adapter_model.safetensors", {
            "x.lora_A.weight": np.ones((2, 4), dtype=np.float32), "x.lora_B.weight": np.ones((4, 2), dtype=np.float32),
            **{n: np.ones(4, dtype=np.float32) for n in extra}})
        usable = sad.plan(d, io.ShardIndex.from_dir(d), io.ShardIndex.from_dir(b), FLOAT_DTYPES,
                          lambda *_a, **_k: None)["usable"]
        assert _sum(_run(b, d))["deriv"]["adapter"]["plain_lora"] is usable is (i == 0)


def test_a_custom_format_is_not_called_unquantized(tmp_path):
    """重みの形式が分からない派生を「量子化版ではない」と言わない (分からないだけ)。"""
    d = _folder(tmp_path / "d", None, (), template=False)
    with open(f"{d}/w.zzz", "wb") as fh:
        fh.write(b"\1" * (2 << 20))
    s = _sum(_run(_folder(tmp_path / "b", LLAMA), d))
    assert s["deriv"]["formats"] == {"other": [1, 2 << 20]} and _ok(s) == set()
    for k in ("quantstatic", "quantcross"):
        assert A.evaluate(s, "ja")[k]["reason"] == "派生に safetensors の重みも GGUF も無い"


def test_applicability_gguf(tmp_path):
    pytest.importorskip("gguf")
    q, f = str(tmp_path / "q.gguf"), str(tmp_path / "f.gguf")
    for p, ft in ((q, 15), (f, 1)):
        write_gguf(p, [f32_tensor("w", 8)], strings={"general.architecture": "llama"}, u32={"general.file_type": ft})
    s = _sum(F.run_files_gguf(f, q))
    s["deriv"].update(quantized=True, families=["gguf"])                # 合成の GGUF のテンソルは F32 なので、ここで置き換える
    ev = A.evaluate(s, "en")
    assert _ok(s) == {"quantstatic", "quantcross"}
    assert ev["quantcross"]["command"].startswith("assay quant cross FULL.gguf QUANT.gguf ")
    s["base"] = _sum(_run(None, _folder(tmp_path / "b", LLAMA)))["deriv"]
    assert _ok(s) == {"quantstatic"}
    assert A.evaluate(s, "en")["quantstatic"]["command"].startswith("assay quant static FULL QUANT.gguf ")


def test_full_precision_safetensors_next_to_a_quantized_gguf(tmp_path):
    """フル精度の safetensors と量子化の GGUF が同じフォルダにある配布: 前者は shape などに、後者は quant static に渡せる。"""
    b = _folder(tmp_path / "b", LLAMA)
    x = _run(b, _folder(tmp_path / "d", LLAMA))["results"]["profile"]
    x["deriv"]["formats"]["gguf"] = {"n_files": 1, "bytes": 9}
    x["deriv"]["quantization"].update(stored_quantized=True, families=["gguf"], by=["tensor_types"])
    s = P.summarize(x)
    assert x["deriv"]["quantization"]["safetensors_quantized"] is False
    assert _ok(s) == {"shape", "behavior", "lens", "trigger", "merge", "quantstatic"}
    assert A.evaluate(s, "en")["quantstatic"]["command"].startswith("assay quant static FULL QUANT.gguf ")
    q = _folder(tmp_path / "q", {**LLAMA, "quantization_config": {"quant_method": "exl3"}}, ["model.layers.0.trellis"])
    assert _run(b, q)["results"]["profile"]["deriv"]["quantization"]["safetensors_quantized"] is True


def test_not_run_is_split(tmp_path):
    rep = _run(_folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", LLAMA))
    for lang, yes, no in (("ja", "この組で実行できる", "この形式では実行できない:"),
                          ("en", "Can be run on this pair", "Cannot be run on files of this form:")):
        m, md = _merged(rep, lang)
        nr = {x["check"]: x for x in m["results"]["not_run"]}
        assert nr["shape"]["applicable"] is True and nr["quantcross"]["applicable"] is False
        assert "- `shape`: `assay shape BASE DERIV --decl decl.json -o shape.json`" in md
        assert md.index(yes) < md.index("- `shape`") < md.index(no) < md.index("- `quantcross`")
    # レポートごとに結論が違えば分けない
    q = _run(_folder(tmp_path / "b", LLAMA), _folder(
        tmp_path / "q", {**LLAMA, "quantization_config": {"quant_method": "exl3"}}, ["a.trellis"]))
    m = reporting.merge_reports([("a.json", "0" * 64, rep), ("b.json", "1" * 64, q)])
    assert not any("applicable" in x for x in m["results"]["not_run"])


def test_every_not_run_check_has_conditions():
    assert set(A.CHECKS) == set(reporting.CHECK_GROUPS) - {"files"}


def test_readme_table_matches():
    for lang, name in (("en", "README.md"), ("ja", "README.ja.md")):
        p = next((x for x in (os.path.join(ROOT, "public", name), os.path.join(ROOT, name))
                  if os.path.exists(x) and "assay" in open(x, encoding="utf-8").read()), None)
        if p is None:
            pytest.skip("README not found")
        text = open(p, encoding="utf-8").read()
        assert "|---|---|\n" + "\n".join(A.table_rows(lang)) + "\n\n" in text


# --------------------------------------------------------------------------- 原盤と見比べた印

def _found(rep, kind):
    return {f["path"]: f["detail"] for f in rep["results"]["findings"] if f["kind"] == kind}


def _code_pair(tmp_path, edit=None, target="m.X"):
    out = []
    for x in "bd":
        out.append(_folder(tmp_path / x, {**LLAMA, "auto_map": {"AutoModel": target}}, **{
            "m.py": "from .h import f\n", "h.py": "f = 1\n"}))
    if edit:
        edit(out[1])
    return _found(_run(*out), "config_remote_code_present")["config.json:auto_map.AutoModel"]["identical_in_base"]


def test_identical_remote_code(tmp_path):
    assert _code_pair(tmp_path / "1") is True
    assert _code_pair(tmp_path / "2", lambda d: _write(f"{d}/m.py", "x = 1\n")) is False
    assert _code_pair(tmp_path / "3", lambda d: _write(f"{d}/h.py", "f = 2\n")) is False        # 指す先が読み込む側
    assert _code_pair(tmp_path / "4", lambda d: _write(f"{d}/new.py", "")) is False
    assert _code_pair(tmp_path / "5", target="org/repo--m.X") is False
    assert _code_pair(tmp_path / "6", target="gone.X") is False
    assert _code_pair(tmp_path / "7", lambda d: _write(f"{d}/sub/x.SO", "x")) is False


def test_trust_remote_code_needs_the_same_bundled_code(tmp_path):
    """値が同じでも、同梱のコードが 1 つでも違う・増えているなら「原盤にも同じものがある」とは言わない。"""
    def pair(root, edit=None):
        out = [_folder(root / x, LLAMA, **{"m.py": "x = 1\n", "tokenizer_config.json": {"trust_remote_code": True},
                                          "sub/config.json": {"trust_remote_code": True}}) for x in "bd"]
        if edit:
            _write(f"{out[1]}/{edit}", "y = 1\n")
        got = _found(_run(*out), "config_remote_code_present")
        return [got[f"{f}:trust_remote_code"]["identical_in_base"] for f in ("sub/config.json", "tokenizer_config.json")]
    assert pair(tmp_path / "1") == [True, True]
    assert pair(tmp_path / "2", "m.py") == pair(tmp_path / "3", "new.py") == [False, False]
    A_, B_ = ({"root": str(tmp_path / "1" / x)} for x in "bd")       # ハッシュの無いコードは、同じと言わない
    same = {"sub/config.json": {"sha256": "0"}, "m.py": {}}
    assert F._same_remote_code("sub/config.json:trust_remote_code", A_, B_, same, same) is False
    # 値が違うものは別の種類の所見になる。そのときも「原盤にも同じものがある」とは言わない
    A_, B_ = ({"root": str(tmp_path / x)} for x in "bd")
    for x, v in (("b", "m.Y"), ("d", "m.X")):
        _folder(tmp_path / x, {**LLAMA, "auto_map": {"AutoModel": v}}, **{"m.py": ""})
    same = {"config.json": {"sha256": "0"}, "m.py": {"sha256": "1"}}
    assert F._same_remote_code("config.json:auto_map.AutoModel", A_, B_, same, same) is False
    assert F._same_remote_code("config.json:model_type", A_, B_, same, same) is True
    assert F._same_remote_code("config.json:model_type", A_, B_, {}, same) is False


def test_same_remote_code_values(tmp_path):
    """値の形ごとに、原盤と同じと言えるか (両側の中身は同じ)。"""
    cfg = {"auto_map": {"ok": "m.X", "list": ["m.X", None], "bad_list": ["m.X", "gone.Y"], "num": 1, "plain": "X", "repo": "a--m.X",
                        "nested": "pkg.m.X"},
           "custom_pipelines": {"p": {"impl": "m.X", "pt": ["AutoModel"]}, "q": {"impl": "gone.X"}, "r": {"impl": "r--m.X"}}, "impl": "gone.X"}
    sides = []
    for x in "bd":
        sides.append({"root": str(tmp_path / x)})
        for k in ("config.json", "sub/config.json"):
            _write(f"{tmp_path}/{x}/{k}", cfg)
        _write(f"{tmp_path}/{x}/list.json", [1])
    fs = {k: {"sha256": k} for k in ("config.json", "sub/config.json", "list.json", "m.py", "pkg/m.py", "sub/m.py", "a--m.py")}

    def same(key, k="config.json", fa=fs, fb=fs):
        return F._same_remote_code(f"{k}:{key}", *sides, fa, fb)
    got = {k: same(f"auto_map.{k}") for k in cfg["auto_map"]}
    assert got == {"ok": True, "list": True, "bad_list": False, "num": False, "plain": False, "repo": False, "nested": True}
    assert [same(f"custom_pipelines.{k}") for k in ("p.impl", "p.pt", "q.impl", "r.impl")] == [True, True, False, False]
    assert same("impl") is True                             # custom_pipelines の中でなければ、コードを指すキーではない
    # 下位フォルダの設定は、そのフォルダのコードを指す
    assert same("auto_map.ok", "sub/config.json") is True
    less = {k: v for k, v in fs.items() if k != "sub/m.py"}
    assert same("auto_map.ok", "sub/config.json", less, less) is False and same("auto_map.ok", fa=less, fb=less) is True
    assert same("gone") is False is same("auto_map.ok", "gone.json") is same("a", "list.json")
    assert same("auto_map.ok", fb={**fs, "new.py": {"sha256": "n"}}) is False is same("auto_map.ok", fb={**fs, "m.py": {"sha256": "n"}})


def test_identical_files_are_marked(monkeypatch):
    def f(level, kind, path):
        return {"level": level, "kind": kind, "path": path, "detail": {"x": 1}}
    fa = {"a": {"sha256": "1"}, "b": {"sha256": "2"}, "n": {}}
    fb = {"a": {"sha256": "1"}, "b": {"sha256": "3"}, "n": {}, "new": {"sha256": "4"}}
    fs = [f("danger", "k", "a"), f("warning", "k", "a"), f("notice", "k", "a"), *(f("danger", "k", p) for p in ("b", "n", "new", "gone")),
          f("warning", "config_remote_code_present", "a:x"), f("info", "config_remote_code_present", "a:x")]

    def deep(*a):
        raise RecursionError
    monkeypatch.setattr(F, "_same_remote_code", deep)
    F.mark_identical_in_base(fs, {}, {}, fa, fb)
    assert [x["detail"] for x in fs] == [{"x": 1, "identical_in_base": True}] * 2 + [{"x": 1}] * 5 + [
        {"x": 1, "identical_in_base": False}, {"x": 1}]
    fs = [f("warning", "file_only_in_base", "p/t"), f("warning", "file_only_in_deriv", "q/t"), f("info", "k", "q/t")]
    F.mark_moved_files(fs, {"p/t": {"sha256": "1"}}, {"q/t": {"sha256": "1"}})
    assert [x["detail"] for x in fs] == [{"x": 1, "same_content_at": "q/t"}, {"x": 1, "same_content_at": "p/t"}, {"x": 1}]


def test_moved_files_are_paired(tmp_path):
    b = _folder(tmp_path / "b", LLAMA, **{"old/tok.json": '{"a": 1}', "old/other.json": '{"b": 1}'})
    d = _folder(tmp_path / "d", LLAMA, **{"new/tok.json": '{"a": 1}', "new/other.json": '{"b": 2}',
                                          "new2/tok.json": '{"a": 1}'})
    rep = _run(b, d)
    fb, fd = _found(rep, "file_only_in_base"), _found(rep, "file_only_in_deriv")
    assert fb["old/tok.json"]["same_content_at"] == "new/tok.json"
    assert fd["new/tok.json"]["same_content_at"] == "old/tok.json"
    assert not any("same_content_at" in x for x in (fb["old/other.json"], fd["new/other.json"], fd["new2/tok.json"]))


def test_base_side_notices_are_merged():
    K = "base_eos_token_sources_differ"

    def fs():
        return [{"level": "notice", "kind": K, "path": f"{p}:tokenizer.ggml.eos_token_id",
                 "detail": {"sources": {"a": [1]}, "gguf": i, "gguf_matches": [p]}} for i, p in enumerate(("x.gguf", "y.gguf"))]
    got = fs()
    F.merge_base_side_notices(got, ["x.gguf", "y.gguf"])
    assert got == [{"level": "notice", "kind": K, "path": "*.gguf:tokenizer.ggml.eos_token_id", "detail": {
        "sources": {"a": [1]}, "n_gguf": 2, "n_gguf_omitted": 0, "gguf_files": [
            {"path": "x.gguf", "gguf": 0, "gguf_matches": ["x.gguf"]},
            {"path": "y.gguf", "gguf": 1, "gguf_matches": ["y.gguf"]}]}}]
    one, differ, warn = fs()[:1], fs(), fs()
    differ[1]["detail"]["sources"] = {"a": [2]}
    warn[1]["level"] = "warning"
    for x in (one, differ, warn):
        want = copy.deepcopy(x)
        F.merge_base_side_notices(x, ["x.gguf", "y.gguf"])
        assert x == want


def test_profile_reads_no_weight_file_twice_and_ignores_links(tmp_path):
    b, d = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", LLAMA)
    shutil.copy(f"{d}/model.safetensors", tmp_path / "far.safetensors")
    os.symlink(tmp_path / "far.safetensors", f"{b}/linked.safetensors")
    os.mkfifo(f"{b}/README.md")                             # 読むと止まるもの
    assert "README.md" not in F._listed_files(b) and "linked.safetensors" not in F._listed_files(b) and "model.safetensors" in F._listed_files(b)


# --------------------------------------------------------------------------- 画面と終了コード (日本語・英語)

def _cli(capsys, *args):
    try:
        code = cli.main([str(a) for a in args])
    except SystemExit as e:
        code = e.code
    got = capsys.readouterr()
    return code, got.out, got.err


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_files_screen_and_usage(tmp_path, capsys, lang):
    en = lang == "en"
    b, d, out = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", {**LLAMA, "vocab_size": 7}), tmp_path / "r.json"
    text = tmp_path / "t.txt"
    text.write_text("x")
    base = ("files", "-o", out, "--no-external", "--lang", lang)
    for bad in ((b,), (b, d, d), ("--no-base", b, d), ("--no-base",), ("--no-base", text), (b, text), (text, d),
                (tmp_path / "gone", d)):
        assert _cli(capsys, *base, *bad)[0] == 2 and not out.exists()
    code, text_, _ = _cli(capsys, *base, b, d)
    rep = json.loads(out.read_text())
    assert code == reporting.classify(rep)["exit_code"] == 1
    n = rep["results"]["counts"]
    assert text_.startswith("kbi files: ")
    head = "Findings" if en else "所見の件数"
    assert (f"{head}: danger {n['danger']} / warning {n['warning']} / notice {n['notice']} / info {n['info']}  "
            f"(status {rep['results']['status']})") in text_ and n["warning"] > 0
    assert reporting._external_scanners_md(reporting.entry(rep)["external_scanners"], lang).replace("**", "") in text_
    assert "**" not in text_ and "kbi files" in text_
    ext = "External scanners: disabled (--no-external)" if en else "外部スキャナ: 無効 (--no-external)"
    no_base = "Not compared with the base (--no-base)" if en else "原盤との比較は未実施 (--no-base)"
    plain, hashed = ((cli.FILES_WEIGHTS_LINE_EN, cli.FILES_WEIGHTS_HASHED_LINE_EN) if en else
                     (cli.FILES_WEIGHTS_LINE, cli.FILES_WEIGHTS_HASHED_LINE))
    assert ext in text_ and no_base not in text_ and plain in text_ and hashed not in text_
    _, text_, _ = _cli(capsys, *base, "--hash-weights", b, d)
    assert hashed in text_ and plain not in text_
    code, text_, _ = _cli(capsys, *base, "-q", "--no-base", d)
    assert code == 3 and no_base in text_ and plain not in text_
    assert ("only the checks that need no base were run" if en else "原盤が要らない検査だけを行った") in text_
    assert json.loads(out.read_text())["results"]["mode"] == "deriv_only"


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_report_screen_and_exit_code(tmp_path, capsys, lang):
    en = lang == "en"
    b, d = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", {**LLAMA, "vocab_size": 7})
    f, g, out = tmp_path / "f.json", tmp_path / "g.json", tmp_path / "all.json"
    _cli(capsys, "files", b, d, "--no-external", "-o", f)
    _cli(capsys, "files", b, b, "--no-external", "-o", g)
    note = "required checks with --require" if en else "受入の判断には --require で"
    guide = "How to read findings: " if en else "所見の読み方: "
    gaps = "Explanations of what was not inspected" if en else "読まなかった・読み切れなかったものの解説"
    run = "of these, can be run on this pair: shape" if en else "この組で実行できるもの: shape"
    reason = "Reason: required checks are missing: shape" if en else "理由: 必須に指定した検査が無い: shape"
    code, text, _ = _cli(capsys, "report", f, "-o", out, "--lang", lang)
    m = json.loads(out.read_text())
    assert code == m["results"]["overall"]["exit_code"] == 1 and m.get("lang") == ("en" if en else None)
    assert (tmp_path / "all.md").exists() and str(tmp_path / "all.md") in text
    assert note in text and guide in text and run in text and reason not in text
    assert (gaps in text) is bool(m["results"]["coverage_gaps"])
    assert ("Checks not run: shape, " if en else "実施していない検査: shape, ") in text
    assert reporting.weights_head(m["results"]["weights_comparison"], lang) in text
    code, text, _ = _cli(capsys, "report", g, "-o", out, "--lang", lang, "--require", "files", "shape")
    assert code == 3 and note not in text and reason in text
    code, text, _ = _cli(capsys, "report", g, "-o", out, "--lang", lang, "--md", tmp_path / "x.md")
    assert code == 0 and (tmp_path / "x.md").exists()
    assert (guide in text) is bool(json.loads(out.read_text())["results"]["finding_guide"])
    # 素性の無いレポートでは、実行できるかの行を出さない
    old = json.loads(g.read_text())
    del old["results"]["profile"]
    g.write_text(json.dumps(old))
    text = _cli(capsys, "report", g, "-o", out, "--lang", lang)[1]
    assert run not in text and ("can be run on this pair" if en else "この組で実行できるもの") not in text
    assert (gaps in text) is bool(json.loads(out.read_text())["results"]["coverage_gaps"])
    # どれも実行できない組
    _cli(capsys, "files", "--no-base", d, "--no-external", "-o", f)
    code, text, _ = _cli(capsys, "report", f, "-o", out, "--lang", lang)
    assert code == 3 and ("can be run on this pair: none (" if en else "この組で実行できるもの: なし (") in text
    assert _cli(capsys, "report", tmp_path / "gone.json", "-o", out, "--lang", lang)[0] == 2


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_report_screen_of_optional_lines(tmp_path, capsys, monkeypatch, lang):
    """参考欄・重みの比較・解説の行は、まとめにそれがあるときだけ出す。"""
    en = lang == "en"
    f, out = tmp_path / "f.json", tmp_path / "all.json"
    d = _folder(tmp_path / "d", LLAMA)
    _cli(capsys, "files", d, d, "--no-external", "-o", f)
    real, change = reporting.merge_reports, {}

    def fake(loaded, **kw):
        m = real(loaded, **kw)
        m["results"].update(change)
        return m
    monkeypatch.setattr(reporting, "merge_reports", fake)
    monkeypatch.setattr(reporting, "write_merged", lambda *a: None)
    ref = {"check": "actprobe", "verdict": "not_judged", "file": "ap.json", "note": "the note"}
    change.update(reference=[ref], not_run=[], coverage_gaps=[1])
    text = _cli(capsys, "report", f, "-o", out, "--lang", lang)[1]
    assert ("[reference, not counted] actprobe" if en else "[参考・総合に数えない] actprobe") in text and "the note" in text
    assert ("Checks not run: none\n" if en else "実施していない検査: なし\n") in text
    assert ("can be run on this pair" if en else "この組で実行できるもの") not in text       # 1 件も無ければ、その行も出さない
    gaps = "Explanations of what was not inspected" if en else "読み切れなかったものの解説"
    weights = "Weight comparison: " if en else "重みの比較: "
    require = "--require"
    assert gaps in text and weights in text and require not in text
    change.update(reference=[], coverage_gaps=[], weights_comparison=None)
    code, text, _ = _cli(capsys, "report", f, "-o", out, "--lang", lang)
    assert code == 0 and ("Decision record: " if en else "判定資料: ") in text
    assert gaps not in text and weights not in text and "actprobe" not in text


def test_gguf_package_is_needed_only_with_a_base(tmp_path, capsys, monkeypatch):
    """原盤なしの .gguf の点検は gguf のパッケージが無くてもできる。"""
    p = str(tmp_path / "m.gguf")
    write_gguf(p, [f32_tensor("w", 8)], strings={"general.architecture": "llama"})
    asked = []
    monkeypatch.setattr(cli, "_need", lambda *a: asked.append(a[0]))
    assert _cli(capsys, "files", "--no-base", p, "-o", tmp_path / "r.json")[0] == 3 and asked == []


# --------------------------------------------------------------------------- 配布物の中身がどんな値でも止まらない

def _deep(n=400):
    x = "x"
    for _ in range(n):
        x = [x]
    return x


# json に書ける、設定の値として考えにくいもの (NaN・無限大・桁の多い整数・対にならないサロゲート・深い入れ子を含む)
BAD_VALUES = (None, True, False, 0, -1, 1.5, 10 ** 400, -10 ** 400, float("nan"), float("inf"), "", "x", "\ud800", "x" * 5000,
              [], [1], [None], [[1]], ["a", 1, None], [{}], {}, {"a": 1}, {"": None}, {"a": {"b": [1]}}, {"\ud800": "\ud800"},
              _deep())
CONFIG_KEYS = (("model_type",), ("architectures",), ("_class_name",), ("auto_map",), ("quantization_config",),
               *(("quantization_config", k) for k in ("quant_method", "quant_algo", "format", "bits", "config_groups")),
               ("quantization_config", "config_groups", "g"), ("quantization_config", "config_groups", "g", "format"),
               ("text_config",), ("text_config", "quantization_config"), ("text_config", "quantization_config", "format"),
               ("quantization",), ("quantization", "format"), ("quantization", "bits"))
QUANT_KEYS = ((), ("quantization",), ("quantization", "format"), ("format",), ("quant_method",), ("config_groups",), ("bits",))
ADAPTER_KEYS = ((), *((k,) for k in (
    "peft_type", "r", "lora_alpha", "target_modules", "base_model_name_or_path", "use_dora", "init_lora_weights",
    "layer_replication", "rank_pattern", "alpha_pattern", "use_rslora", "eva_config", "use_new", "new_config")))


def _set(d, path, v):
    """d の写しの path の値を v にしたもの (path が空なら v そのもの)。"""
    if not path:
        return v
    out = dict(d) if isinstance(d, dict) else {}
    out[path[0]] = _set(out.get(path[0]), path[1:], v)
    return out


def _side_of(files, names=("m.lora_A.weight", "m.lora_B.weight")):
    fs = {k: {"size": 1, "category": "config"} for k in files}
    fs["model.safetensors"] = {"size": 9, "category": "weights"}
    return P.side(fs, {"names": set(names), "dtypes": {"F32": [2, 8]}}, [], files.get, False)


def _check_profile(p):
    from kbi.core import determinism
    determinism.dumps(p)                                    # レポートに書ける
    s = P.summarize(json.loads(json.dumps(p)))
    for lang in ("ja", "en"):
        assert P.lines(s, lang) and set(A.evaluate(s, lang)) == set(A.CHECKS)


@pytest.mark.parametrize("name,keys", [
    ("config.json", ((), *CONFIG_KEYS)), ("model_index.json", ((), ("_class_name",), ("architectures",), ("model_type",))),
    ("quant_config.json", QUANT_KEYS), ("quantization_config.json", QUANT_KEYS), ("hf_quant_config.json", QUANT_KEYS),
    ("adapter_config.json", ADAPTER_KEYS)])
def test_any_type_in_any_config_field(name, keys):
    base = {"peft_type": "LORA"} if name == "adapter_config.json" else {}
    ok = _side_of({"config.json": LLAMA})
    for path in keys:
        for v in BAD_VALUES:
            d = _side_of({name: _set(base, path, v)})
            _check_profile(P.build(d, ok, {"a"}, {"b"}))
            _check_profile(P.build(ok, d, {"a"}, {"b"}))


@pytest.mark.parametrize("name,obj", [
    ("config.json", {**LLAMA, "quantization_config": {"format": [1]}}),
    ("config.json", {**LLAMA, "quantization_config": {"format": {"a": 1}}}),
    ("config.json", {**LLAMA, "quantization_config": {"quant_method": [], "bits": {}, "config_groups": [1]}}),
    ("quant_config.json", {"quantization": {"format": [[1]]}}),
    ("adapter_config.json", {"peft_type": ["LORA"], "r": {}, "target_modules": [[1], {}, "a"]}),
    ("README.md", "---\nlibrary_name: [[\n---\n"), ("README.md", "---\npipeline_tag: '\x00'\n---\n")])
def test_files_completes_with_odd_config_values(tmp_path, name, obj):
    b, d = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", LLAMA, **{name: obj})
    for rep in (_run(b, d), _run(d, b)):
        assert "error" not in rep["results"]["profile"] and _sum(rep)


def _raw_safetensors(path, header):
    h = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(len(h).to_bytes(8, "little") + h + b"\0" * 64)


def test_any_type_in_a_safetensors_header(tmp_path):
    for i, key in enumerate((None, "dtype", "shape", "data_offsets")):
        for j, v in enumerate((*BAD_VALUES, [0, 10 ** 4000], [0, 10 ** 30], "F8_E4M3", "\ud800" * 40)):
            d = _folder(tmp_path / f"{i}_{j}", LLAMA, names=())
            e = {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}
            _raw_safetensors(f"{d}/model.safetensors", {"a": v if key is None else {**e, key: v}, "\ud800": e, "b": e})
            tally = {}
            F.stl.inspect(f"{d}/model.safetensors", tally)
            _check_profile(P.build(P.side({"model.safetensors": {"size": 9, "category": "weights"}}, tally, [],
                                          lambda k: None, False), None, set(), set()))


def test_any_type_in_gguf_metadata(tmp_path):
    kinds = ((0, 1), (3, -1), (4, 15), (5, -(2 ** 31)), (6, float("nan")), (7, True), (8, "x"), (8, b"\xff\xfe"), (10, 2 ** 64 - 1),
             (11, -(2 ** 63)), (12, float("inf")), ((9, 4), [1]), ((9, 8), ["a"]), ((9, 8), []))
    b = _folder(tmp_path / "b", LLAMA)
    for i, key in enumerate(("general.architecture", "general.file_type", "general.type", "split.count", "split.no",
                             "x.block_count", "x.nextn_predict_layers")):
        for j, (t, v) in enumerate(kinds):
            p = str(tmp_path / f"{i}_{j}.gguf")
            kv = [("general.architecture", 8, "x"), ("x.block_count", 4, 1)]
            write_gguf(p, [("blk.0.w", 1, [2], b"\0" * 4)], kv=[x for x in kv if x[0] != key] + [(key, t, v)])
            for rep in (F.run_files_gguf(None, p), F.run_files_gguf(b, p), F.run_files_gguf(p, p)):
                assert "error" not in rep["results"]["profile"], (key, t, v)
                _check_profile(rep["results"]["profile"])


def test_huge_numbers_and_many_types():
    many = {f"T{i:03}": [i + 1, 10 ** 40] for i in range(P.MAX_TYPES + 7)}
    p = P.build(P.side({"m.safetensors": {"size": 1, "category": "weights"}}, {"dtypes": many}, [], None, False), None, set(), set())
    st = p["deriv"]["safetensors"]
    assert len(st["dtypes"]) == P.MAX_TYPES and st["n_dtypes_omitted"] == 7 and st["dtypes"]["T056"] == {"n": 57, "bytes": None}
    s = P.summarize(p)
    assert s["deriv"]["dtypes"]["n_more"] == P.MAX_TYPES + 7 - 5 and "52 more kinds" in P.lines(s, "en")[0]


@pytest.mark.parametrize("where", ["build", "gguf_entry", "summary_value"])
def test_a_failure_in_the_profile_does_not_stop_files(tmp_path, monkeypatch, capsys, where):
    """素性だけを「作れなかった」とし、所見・件数・終了コードは変わらない。"""
    b, d = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", {**LLAMA, "model_type": "x"}, **{"m.py": "x = 1\n"})
    write_gguf(f"{d}/m.gguf", [f32_tensor("w", 8)])
    good, good1 = _run(b, d), F.run_files_gguf(None, f"{d}/m.gguf")

    def boom(*a, **k):
        raise KeyError("x")
    if where == "summary_value":
        monkeypatch.setattr(P, "build", lambda *a: {"deriv": {"x": {1}, "y": object()}})
    else:
        monkeypatch.setattr(P, where, boom)
    err = "TypeError" if where == "summary_value" else "KeyError"
    for rep, want in ((_run(b, d), good), (F.run_files_gguf(None, f"{d}/m.gguf"), good1)):
        assert rep["results"]["profile"] == {"note": P.NOTE, "error": err}
        rest = [{k: v for k, v in r["results"].items() if k != "profile"} for r in (rep, want)]
        assert rest[0] == rest[1]
    for lang, text in (("ja", f"配布物の素性: 作れなかった ({err})"), ("en", f"could not be determined ({err})")):
        assert reporting.profile_lines(rep, lang)[0].count(text) == 1
        m, md = _merged(rep, lang)
        assert text.split(" (")[0] in md and err in md and all("applicable" not in x for x in m["results"]["not_run"])
    assert P.error_line({"error": [1]}, "ja") is P.error_line(None, "ja") is None


# --------------------------------------------------------------------------- 原盤が GGUF

def _q4(name="w"):
    return (name, 2, [32], b"\0" * 18)


def _gguf_file(path, tensors, ft=2, **strings):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_gguf(str(path), tensors, strings={"general.architecture": "llama", "tokenizer.chat_template": TEMPLATE,
                                            **{k.replace("_", "."): v for k, v in strings.items()}}, u32={"general.file_type": ft})
    return str(path)


def test_quantized_gguf_base_is_the_same_as_a_folder_or_a_file(tmp_path):
    b, d = (_gguf_file(f"{tmp_path}/{x}/m.gguf", [_q4()]) for x in "bd")
    B_, D_ = os.path.dirname(b), os.path.dirname(d)
    got = []
    for rep in (_run(B_, D_), F.run_files_gguf(b, d), F.run_files_gguf(B_, d)):
        s = _sum(rep)
        assert s["base"]["quantized"] and s["observations"] == ["base_stored_quantized"]
        assert s["base"]["gguf"]["types"]["rows"] == [["Q4_0", 1, 18]]
        ev = A.evaluate(s, "en")
        assert not {"quantstatic", "quantcross"} & set(_ok(s)) and "stored quantized" in ev["quantstatic"]["reason"]
        got.append((P.lines(s, "en"), ev))
    assert got[0] == got[1] == got[2]
    # フル精度の GGUF も並ぶ原盤なら、原盤はフル精度で渡せる
    _gguf_file(f"{B_}/f.gguf", [f32_tensor("w", 32)], ft=0)
    for rep in (_run(B_, D_), F.run_files_gguf(B_, d)):
        s = _sum(rep)
        assert s["base"]["quantized"] and s["base"]["full_precision"] and not s["observations"]
        assert {"quantstatic", "quantcross"} <= set(_ok(s)) and "FULL.gguf QUANT.gguf" in A.evaluate(s, "ja")["quantstatic"]["command"]


def test_gguf_base_in_a_subfolder(tmp_path):
    """GGUF が下位フォルダにある原盤でも、派生をフォルダで渡したときと 1 本で渡したときの結論が同じ。"""
    _gguf_file(f"{tmp_path}/b/Q4/m.gguf", [_q4()])
    _gguf_file(f"{tmp_path}/b/odd/m.gguf_file", [_q4()])
    d = _gguf_file(f"{tmp_path}/d/Q4/m.gguf", [_q4()])
    a, b = (_sum(r) for r in (_run(str(tmp_path / "b"), str(tmp_path / "d")), F.run_files_gguf(str(tmp_path / "b"), d)))
    assert a["base"] == b["base"] and a["base"]["gguf"]["n_read"] == 2
    assert a["observations"] == b["observations"] == ["base_stored_quantized"] and A.evaluate(a, "en") == A.evaluate(b, "en")


def test_a_projector_is_not_a_full_precision_version(tmp_path):
    b, d = (_gguf_file(f"{tmp_path}/{x}/m.gguf", [_q4()]) for x in "bd")
    _gguf_file(f"{tmp_path}/b/mmproj.gguf", [f32_tensor("v", 32)], ft=0, general_type="mmproj")
    s = _sum(_run(os.path.dirname(b), os.path.dirname(d)))
    assert s["observations"] == ["base_stored_quantized"] and "quantstatic" not in _ok(s)


def test_base_safetensors_next_to_a_quantized_gguf(tmp_path):
    b, d = _folder(tmp_path / "b", LLAMA), _gguf_file(f"{tmp_path}/d/m.gguf", [_q4()])
    _gguf_file(f"{b}/q.gguf", [_q4()])
    s = _sum(_run(b, os.path.dirname(d)))
    assert s["base"]["quantized"] and not s["base"]["safetensors_quantized"] and not s["observations"]
    ev = A.evaluate(s, "en")
    assert ev["quantstatic"]["command"].startswith("assay quant static FULL QUANT.gguf") and not ev["quantcross"]["applicable"]
    assert {"shape", "behavior"} <= set(_ok(_sum(_run(b, _folder(tmp_path / "d2", LLAMA)))))


def test_only_the_largest_base_gguf_headers_are_read(tmp_path, monkeypatch):
    b, d = _folder(tmp_path / "b", LLAMA), _folder(tmp_path / "d", LLAMA)
    n = F.MAX_BASE_GGUF_HEADERS
    for i in range(n + 2):
        _gguf_file(f"{b}/{i}.gguf", [f32_tensor("w", 8 * (i + 1))], ft=0)
    with open(f"{b}/{n + 1}.gguf", "r+b") as fh:            # 読めないものは飛ばす
        fh.write(b"XXXX")
    s = _sum(_run(b, d))
    assert (s["base"]["gguf"]["n_read"], s["base"]["gguf"]["n_not_read"]) == (n - 1, 3)
    assert f"(headers read: {n - 1} of {n + 2})" in "".join(P.lines(s, "en"))
    assert f"(ヘッダを読んだのは {n + 2} ファイルのうち {n - 1})" in "".join(P.lines(s, "ja"))


def test_base_folder_of_a_single_gguf_is_read_like_a_pair_of_folders(tmp_path):
    """派生を .gguf 1 本で渡しても、原盤のフォルダの素性はフォルダどうしのときと同じ (下位フォルダの重み・テンプレート・カードも)。"""
    b = _folder(tmp_path / "b", LLAMA, template=False, **{"chat_template.jinja": "x", "README.md": "---\nlibrary_name: x\n---\n"})
    os.mkdir(f"{b}/sub")
    write_safetensors(f"{b}/sub/x.safetensors", {"k": np.zeros(4, dtype=np.float32)}, dtypes={"k": "F32"})
    _write(f"{b}/short.bin_", "GGUF")
    d = _gguf_file(f"{tmp_path}/d/m.gguf", [_q4()])
    x, y = (r["results"]["profile"]["base"] for r in (_run(b, os.path.dirname(d)), F.run_files_gguf(b, d)))
    assert x == y and y["safetensors"]["dtypes"]["F32"]["n"] == 1 and y["loadable"]["chat_template"] and y["card"] == {"library_name": "x"}
    os.unlink(f"{b}/chat_template.jinja")
    assert F.run_files_gguf(b, d)["results"]["profile"]["base"]["loadable"]["chat_template"] is False
    with open(d, "wb") as fh:                               # 派生の GGUF が読めない
        fh.write(b"GGUFxxxx" * 9)
    p = F.run_files_gguf(b, d)["results"]["profile"]
    assert "gguf" not in p["deriv"] and p["deriv"]["formats"]["gguf"]["n_files"] == 1


def test_largest_gguf_files_ties_and_unreadable(tmp_path, monkeypatch):
    fs = {f"{i}.gguf": {"size": 5, "category": "gguf"} for i in reversed(range(F.MAX_BASE_GGUF_HEADERS + 1))}
    seen = []

    def read(path):
        seen.append(os.path.basename(path))
        raise OSError
    monkeypatch.setattr(F.gguf_layout, "read_layout", read)
    assert F._gguf_entries("x", {**fs, "a.bin": {"size": 9, "category": "pickle"}}) == []
    assert seen == [f"{i}.gguf" for i in range(F.MAX_BASE_GGUF_HEADERS)]


def test_omitted_counts_of_gguf(tmp_path):
    ents = [{"path": f"{i}.gguf", "types": {"F32": [1, 4]}, "file_type": i % 7, "n_tensors": 1, "architecture": f"a{i % 6}",
             "split": None, "role": "model"} for i in range(P.MAX_GGUF_FILES + 3)]
    files = {e["path"]: {"size": 1, "category": "gguf"} for e in ents}
    s = P.summarize(P.build(P.side(files, {}, ents, None, False), None, set(), set()))
    g = s["deriv"]["gguf"]
    assert (g["architectures"]["n_more"], g["file_types"]["n_more"], g["n_files_omitted"]) == (1, 2, 3)
    en, ja = P.lines(s, "en")[1], P.lines(s, "ja")[1]
    assert "a4 / 1 more kind," in en and "2 more kinds" in en and "3 more files not listed" in en
    assert "ほか 1 種" in ja and "ほか 3 ファイルは一覧に載せていない" in ja


def test_merged_notice_says_how_many_files_are_left_out():
    n = F.MAX_LISTED + 4
    ps = [f"{i:03}.gguf" for i in range(n)]
    fs = [{"level": "notice", "kind": "base_eos_token_sources_differ", "path": f"{p}:e",
           "detail": {"sources": {}, "gguf": 1, "gguf_matches": []}} for p in ps]
    F.merge_base_side_notices(fs, ps)
    d = fs[0]["detail"]
    assert len(fs) == 1 and (d["n_gguf"], d["n_gguf_omitted"], len(d["gguf_files"])) == (n, 4, F.MAX_LISTED)


# --------------------------------------------------------------------------- 量子化の検査とアダプタ

LORA = {"peft_type": "LORA", "r": 1, "lora_alpha": 1, "target_modules": ["q"]}


def _adapter_folder(root):
    os.makedirs(root)
    _write(f"{root}/adapter_config.json", LORA)
    ts = {f"base_model.model.model.layers.0.q.lora_{x}.weight": np.zeros((1, 1), dtype=np.float32) for x in "AB"}
    write_safetensors(f"{root}/adapter_model.safetensors", ts, dtypes=dict.fromkeys(ts, "F16"))
    return str(root)


def test_quant_checks_are_not_offered_for_an_adapter(tmp_path):
    b = _folder(tmp_path / "b", LLAMA)
    d = _adapter_folder(tmp_path / "d")
    s = _sum(_run(b, d))
    assert A._float16_only(s) and "adapter" in s["observations"]
    for lang, text in (("en", "only an adapter"), ("ja", "派生がアダプタだけ")):
        ev = A.evaluate(s, lang)
        assert all(not ev[k]["applicable"] and text in ev[k]["reason"] for k in ("quantstatic", "quantcross"))
    # モデル全体の量子化版の GGUF が同じフォルダにあれば、そちらを渡せる
    _gguf_file(f"{d}/m.gguf", [_q4()])
    s = _sum(_run(b, d))
    ev = A.evaluate(s, "en")
    assert ev["quantstatic"]["applicable"] and "QUANT.gguf" in ev["quantstatic"]["command"]
    assert "adapter" not in s["observations"] and not ev["behavior"]["applicable"] and "adapter (LORA)" in P.lines(s, "en")[1]
    # 原盤がアダプタ
    assert "the base" in A.evaluate(_sum(_run(d, d)), "en")["quantstatic"]["reason"]


def test_quant_checks_are_not_offered_for_an_adapter_gguf(tmp_path):
    b = _folder(tmp_path / "b", LLAMA)
    d = _adapter_folder(tmp_path / "d")
    g = _gguf_file(f"{d}/a.gguf", [_q4("w.lora_a")], general_type="adapter")
    for rep in (_run(b, d), F.run_files_gguf(b, g)):
        assert "only an adapter" in A.evaluate(_sum(rep), "en")["quantstatic"]["reason"]


def test_singular_and_plural(tmp_path):
    one, two = (_sum(_run(_folder(tmp_path / f"b{n}", LLAMA), _folder(tmp_path / f"d{n}", LLAMA, [f"w{i}" for i in range(n)])))
                for n in (1, 2))
    assert ": 1 tensor, " in P.lines(one, "en")[0] and ": 2 tensors, " in P.lines(two, "en")[0]
