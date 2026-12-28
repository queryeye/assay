import hashlib
import json
import os
import struct

import numpy as np
import pytest

from _synth import bf16_round, make_pair, write_safetensors
from kbi.core import io_safetensors as io


def test_index_and_changed_tensors(tmp_path):
    bdir, ddir, expected, _ = make_pair(tmp_path, shards=2, deriv_shards=3)
    bi = io.ShardIndex.from_dir(bdir)
    di = io.ShardIndex.from_dir(ddir)
    assert len(bi.files) == 2 and len(di.files) == 3          # シャード割りが違っても突合できる
    assert set(bi.tensors) == set(di.tensors)
    assert bi.index_json_mismatch == [] and di.index_json_mismatch == []
    d = io.diff_models(bi, di, workers=3)
    assert d["changed_tensors"] == expected
    assert d["counts"]["changed"] == 6
    assert d["counts"]["unchanged"] == len(bi.tensors) - 6
    assert d["changed_by_class"] == {"down_proj": 3, "o_proj": 3}
    assert d["keyset"] == {"only_in_base": [], "only_in_deriv": []}
    assert d["dtype_diff"] == [] and d["shape_diff"] == []
    # ハッシュは全共通テンソル分、値は直接計算と一致
    n = expected[0]
    assert d["tensor_sha256"][n]["base"] != d["tensor_sha256"][n]["deriv"]
    raw = open(bi[n].path, "rb").read()[bi[n].offset:bi[n].offset + bi[n].nbytes]
    assert d["tensor_sha256"][n]["base"] == hashlib.sha256(raw).hexdigest()


def test_selective_load_matches_written_values(tmp_path):
    a = bf16_round(np.random.default_rng(1).standard_normal((7, 5)).astype(np.float32))
    b = np.arange(12, dtype=np.float32).reshape(3, 4)
    p = tmp_path / "m.safetensors"
    write_safetensors(str(p), {"a.weight": a, "b.weight": b, "c": np.arange(4)},
                      metadata={"format": "pt", "note": "x"},
                      dtypes={"b.weight": "F32", "c": "I64"})
    idx = io.ShardIndex.from_dir(str(tmp_path))
    assert idx.metadata == {"m.safetensors": {"format": "pt", "note": "x"}}
    got = io.load_tensors(idx, ["a.weight"])
    assert list(got) == ["a.weight"]
    np.testing.assert_array_equal(got["a.weight"], a)
    np.testing.assert_array_equal(io.load_tensor(idx["b.weight"]), b)
    np.testing.assert_array_equal(io.load_tensor(idx["c"]), np.arange(4))
    assert idx["a.weight"].dtype == "BF16" and idx["a.weight"].shape == (7, 5)


def test_against_official_safetensors_reader(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    a = np.random.default_rng(2).standard_normal((4, 6)).astype(np.float32)
    p = tmp_path / "x.safetensors"
    st.save_file({"w": a, "v": a[:2].copy()}, str(p), metadata={"k": "v"})
    idx = io.ShardIndex.from_dir(str(tmp_path))
    np.testing.assert_array_equal(io.load_tensor(idx["w"]), a)
    np.testing.assert_array_equal(io.load_tensor(idx["v"]), a[:2])
    assert idx.metadata["x.safetensors"] == {"k": "v"}


def test_keyset_dtype_shape_diff(tmp_path):
    w = np.ones((2, 3), np.float32)
    write_safetensors(str(tmp_path / "b" / "m.safetensors"),
                      {"x": w, "y": w, "z": w, "only_b": w})
    write_safetensors(str(tmp_path / "d" / "m.safetensors"),
                      {"x": w, "y": w.reshape(3, 2), "z": w, "only_d": w},
                      dtypes={"z": "F32"})
    bi = io.ShardIndex.from_dir(str(tmp_path / "b"))
    di = io.ShardIndex.from_dir(str(tmp_path / "d"))
    d = io.diff_models(bi, di, include_hashes=False)
    assert d["keyset"] == {"only_in_base": ["only_b"], "only_in_deriv": ["only_d"]}
    assert d["shape_diff"] == [{"tensor": "y", "base": [2, 3], "deriv": [3, 2]}]
    assert d["dtype_diff"] == [{"tensor": "z", "base": "BF16", "deriv": "F32"}]
    # y は shape だけ違いバイト列は同じなので changed にならない。z はバイト列が違う
    assert d["changed_tensors"] == ["z"]
    assert "tensor_sha256" not in d


def test_index_json_mismatch_is_recorded(tmp_path):
    w = np.ones((2, 2), np.float32)
    write_safetensors(str(tmp_path / "model-1.safetensors"), {"a": w})
    write_safetensors(str(tmp_path / "model-2.safetensors"), {"b": w})
    json.dump({"weight_map": {"a": "model-2.safetensors", "b": "model-2.safetensors",
                              "ghost": "model-1.safetensors"}},
              open(tmp_path / "model.safetensors.index.json", "w"))
    idx = io.ShardIndex.from_dir(str(tmp_path))
    mm = {m["tensor"]: m for m in idx.index_json_mismatch}
    assert set(mm) == {"a", "ghost"}
    assert mm["ghost"]["actual"] is None


def test_rejects_bad_headers(tmp_path):
    p = tmp_path / "bad.safetensors"
    hdr = json.dumps({"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 30]}}).encode()
    p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 30)
    with pytest.raises(io.SafetensorsFormatError):
        io.ShardIndex.from_dir(str(tmp_path))
    p.write_bytes(struct.pack("<Q", 10 ** 12) + b"{}")
    with pytest.raises(io.SafetensorsFormatError):
        io.ShardIndex.from_dir(str(tmp_path))
    hdr = json.dumps({"w": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}}).encode()
    p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 8)   # データが足りない
    with pytest.raises(io.SafetensorsFormatError):
        io.ShardIndex.from_dir(str(tmp_path))


def test_duplicate_tensor_across_shards(tmp_path):
    w = np.ones((2, 2), np.float32)
    write_safetensors(str(tmp_path / "a.safetensors"), {"x": w})
    write_safetensors(str(tmp_path / "b.safetensors"), {"x": w})
    with pytest.raises(io.SafetensorsFormatError):
        io.ShardIndex.from_dir(str(tmp_path))


def test_tensor_class_rule():
    assert io.tensor_class("model.language_model.layers.5.mlp.down_proj.weight") == "down_proj"
    assert io.tensor_class("model.layers.0.self_attn.o_proj.weight") == "o_proj"


def test_no_safetensors_error_and_the_files_report(tmp_path):
    from kbi.checks import files as F
    with pytest.raises(FileNotFoundError) as ei:
        io.ShardIndex.from_dir(str(tmp_path))
    assert isinstance(ei.value, io.NoSafetensorsError)
    assert str(ei.value) == f"{tmp_path}: フォルダの直下に safetensors の重みが無い"
    assert ei.value.en == f"{tmp_path}: no safetensors weights directly in the folder"
    assert F._st_metadata(str(tmp_path)) == (None, "FileNotFoundError")       # files のレポートの項目は変わらない
    for n in ("p.bin", "q.pickle", "r.pkl"):
        (tmp_path / n).write_bytes(b"")
        with pytest.raises(io.NoSafetensorsError) as ei:
            io.ShardIndex.from_dir(str(tmp_path))
        assert n in str(ei.value) and n in ei.value.en and "ほか" not in str(ei.value) and "more" not in ei.value.en
