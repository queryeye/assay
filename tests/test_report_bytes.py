"""レポートの再現性: 同一入力 → 同一バイト (cmp 相当)。時刻・ホストは本体に入らない。"""
import filecmp
import json
import math
import socket

import numpy as np
import pytest

from _synth import make_pair
from kbi.core import determinism, json_schema, svd
from kbi.core import io_safetensors as io


def _run(bdir, ddir, out, workers):
    bi = io.ShardIndex.from_dir(bdir)
    di = io.ShardIndex.from_dir(ddir)
    diff = io.diff_models(bi, di, workers=workers)
    determinism.write_report(str(out / "diff.json"), json_schema.diff_report(bi, di, diff),
                             runinfo={"elapsed_s": 0.123})
    rows = []
    for n in reversed(diff["changed_tensors"]):           # 処理順を変えても結果は同じ
        res = svd.spectral(io.load_tensor(bi[n]), io.load_tensor(di[n]))
        rows.append({"tensor": n, **res.stats()})
    rep = json_schema.spectral_report(bi, di, rows, {"topk": 8, "method": "numpy"})
    determinism.write_report(str(out / "spectral.json"), rep)


def test_same_input_same_bytes(tmp_path):
    bdir, ddir, _, _ = make_pair(tmp_path / "m")
    (tmp_path / "o1").mkdir(); (tmp_path / "o2").mkdir()
    _run(bdir, ddir, tmp_path / "o1", workers=1)
    _run(bdir, ddir, tmp_path / "o2", workers=4)
    for f in ("diff.json", "spectral.json"):
        assert filecmp.cmp(tmp_path / "o1" / f, tmp_path / "o2" / f, shallow=False), f
    body = (tmp_path / "o1" / "diff.json").read_text(encoding="utf-8")
    assert socket.gethostname() not in body
    assert "elapsed_s" not in body and "0.123" not in body
    ri = json.loads((tmp_path / "o1" / "diff.runinfo.json").read_text())
    assert ri["elapsed_s"] == 0.123 and "host" in ri and "written_at" in ri
    rep = json.loads((tmp_path / "o1" / "spectral.json").read_text())
    json_schema.validate_report(rep)
    assert rep["results"]["rows"] == sorted(rep["results"]["rows"], key=lambda r: r["tensor"])


def test_canonical_float_and_types():
    b = determinism.dumps({"b": np.float32(0.1), "a": [np.int64(3), (1, 2)], "c": {3, 1},
                           "n": float("nan"), "z": -0.0, "x": 1 / 3})
    obj = json.loads(b)
    assert list(obj) == ["a", "b", "c", "n", "x", "z"]
    assert obj["a"] == [3, [1, 2]] and obj["c"] == [1, 3]
    assert obj["n"] == "NaN" and obj["z"] == 0.0
    assert obj["x"] == 0.3333333333
    assert b.endswith(b"\n") and not b.endswith(b"\n\n")
    # 最下位ビットだけ違う値は同じバイトになる
    x = 0.123456789012345
    assert determinism.dumps(x) == determinism.dumps(math.nextafter(x, 1))


def test_volatile_keys_rejected():
    with pytest.raises(json_schema.ReportSchemaError):
        json_schema.make_report("shape.diff", {}, {}, {"counts": {}, "keyset": {}, "dtype_diff": [],
                                                      "shape_diff": [], "changed_by_class": {},
                                                      "changed_tensors": [], "elapsed_s": 1.0})
    with pytest.raises(json_schema.ReportSchemaError):
        json_schema.make_report("shape.spectral", {}, {}, {"definitions": {}, "rows": [{"tensor": "x"}]})
