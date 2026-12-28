"""チュートリアルの道具 (examples/tutorial/) のうち、モデルの切り詰めとマージの作成の確認 (numpy のみ、合成の小さなテンソル)。

- ``make_small_model.py``: 残した語・層の値が原盤と同じバイトで、tokenizer と config.json が重みの形に合うこと。
- ``make_merge.py`` と ``decl_merge.json``: 正しい宣言は所見なし、重みを間違えた宣言は fail になること。
- 文書に載せた宣言が ``decl_merge.json`` と同じこと (文書がリポジトリの根にあるときだけ)。
"""
import json
import os
import re
import sys

import numpy as np
import pytest

from _synth import bf16_round, write_safetensors
from kbi import cli
from kbi.core import io_safetensors as io

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUT = os.path.join(ROOT, "examples", "tutorial")
sys.path.insert(0, TUT)
import make_derivatives as md  # noqa: E402
import make_merge as mm  # noqa: E402
import make_small_model as ms  # noqa: E402

HID, NL, WORDS = 32, 21, 24           # make_merge.py は第 15 層と第 20 層のテンソルを変える
CHARS = ["<a>", "<b>"] + [chr(ord("a") + i) for i in range(10)]


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    d = tmp_path_factory.mktemp("tut") / "base"
    d.mkdir()
    rng = np.random.default_rng(0)
    t = {"model.embed_tokens.weight": rng.standard_normal((WORDS, HID)), "model.norm.weight": np.ones(HID)}
    for i in range(NL):
        t[f"model.layers.{i}.self_attn.o_proj.weight"] = rng.standard_normal((HID, HID))
        t[f"model.layers.{i}.mlp.down_proj.weight"] = rng.standard_normal((HID, 2 * HID))
    write_safetensors(str(d / "model.safetensors"), {k: bf16_round(v) for k, v in t.items()})
    merges = [["a", c] for c in "bcdefghij"] + [["b", "c"], ["b", "d"], ["b", "e"]]
    vocab = {w: i for i, w in enumerate(CHARS + ["".join(m) for m in merges])}
    assert len(vocab) == WORDS
    (d / "tokenizer.json").write_text(json.dumps({"added_tokens": [], "model": {
        "type": "BPE", "vocab": vocab, "merges": [" ".join(m) for m in merges]}}))
    (d / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama",
                                               "vocab_size": WORDS, "num_hidden_layers": NL}))
    (d / "README.md").write_text("base\n")
    return str(d)


def _bytes(ti) -> bytes:
    with open(ti.path, "rb") as fh:
        fh.seek(ti.offset)
        return fh.read(ti.nbytes)


def test_small_model_keeps_values_and_fits_together(base, tmp_path):
    out = str(tmp_path / "small")
    assert ms.main(["--base", base, "--out", out, "--vocab", "16", "--layers", "2"]) == 0
    a, b = io.ShardIndex.from_dir(base), io.ShardIndex.from_dir(out)
    assert sorted(b.names()) == sorted(n for n in a.names() if not re.match(r"model\.layers\.([2-9]|1\d|20)\.", n))
    for n in b.names():
        want = _bytes(a[n])
        assert _bytes(b[n]) == (want[: 16 * HID * 2] if n == ms.EMBED else want), n
    assert list(b[ms.EMBED].shape) == [16, HID]
    with open(os.path.join(out, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    assert (cfg["vocab_size"], cfg["num_hidden_layers"]) == (16, 2)
    with open(os.path.join(out, "tokenizer.json"), encoding="utf-8") as fh:
        m = json.load(fh)["model"]
    assert sorted(m["vocab"].values()) == list(range(16))
    assert len(m["merges"]) == 16 - len(CHARS) and all(x.replace(" ", "") in m["vocab"] for x in m["merges"])


@pytest.mark.parametrize("args", [["--vocab", "12"], ["--vocab", "25"], ["--layers", "0"], ["--layers", "22"]])
def test_small_model_rejects_sizes_it_cannot_make(base, tmp_path, args):
    out = tmp_path / "small"
    with pytest.raises(SystemExit):
        ms.main(["--base", base, "--out", str(out)] + (["--vocab", "16"] if args[0] == "--layers" else []) + args)
    assert not out.exists()


def test_small_model_does_not_overwrite_the_base(base):
    with pytest.raises(SystemExit):
        ms.main(["--base", base, "--out", base, "--vocab", "16", "--layers", "2"])
    assert os.path.exists(os.path.join(base, "model.safetensors"))


def test_merge_and_its_declarations(base, tmp_path):
    w = str(tmp_path)
    r1 = md.make_rank1(base, w, md.DEFAULT_TENSOR, 0.05, 20261126)
    assert mm.main(["--base", base, "--s1", r1["dir"], "--out", w]) == 0
    assert not os.path.exists(os.path.join(w, "source_b.tmp"))
    args = ["--lang", "en", "merge", base, os.path.join(w, "merged"), "--source", r1["dir"],
            "--source", os.path.join(w, "source_b"), "-q"]
    out = os.path.join(w, "m.json")
    for decl, rc, verdict, bad in (
            (os.path.join(TUT, "decl_merge.json"), 0, "consistent_with_self_measurement", []),
            (os.path.join(w, "decl_merge_wrong.json"), 1, "fail", ["merge.coef_abs_tol"])):
        assert cli.main(args + ["--decl", decl, "-o", out]) == rc
        with open(out, encoding="utf-8") as fh:
            res = json.load(fh)["results"]
        assert res["verdict"] == verdict
        assert [x["rule"] for x in res["declaration_check"]["rules"] if not x["ok"]] == bad
        assert sorted(r["tensor"] for r in res["rows"]) == sorted([md.DEFAULT_TENSOR, mm.TENSOR_B])


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "docs", "tutorial.ja.md")),
                    reason="the English and Japanese tutorials are not under docs/")
def test_declaration_in_the_tutorial_is_the_file():
    with open(os.path.join(TUT, "decl_merge.json"), encoding="utf-8") as fh:
        want = json.load(fh)
    for fn in ("tutorial.md", "tutorial.ja.md"):
        with open(os.path.join(ROOT, "docs", fn), encoding="utf-8") as fh:
            blocks = re.findall(r"```json\n(.*?)```", fh.read(), re.DOTALL)
        assert want in [json.loads(b) for b in blocks], fn
