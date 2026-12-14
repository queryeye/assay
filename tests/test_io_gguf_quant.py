"""GGUF の量子化の補助 (kbi/core/io_gguf_ext.py。quantstatic が使う) の単体テスト。gguf パッケージが無ければ skip する。
"""
import numpy as np
import pytest

try:
    import gguf
    HAVE_GGUF = True
except ImportError:                       # pragma: no cover
    gguf = None
    HAVE_GGUF = False

needs_gguf = pytest.mark.skipif(not HAVE_GGUF, reason="the gguf package is not installed")


@needs_gguf
@pytest.mark.parametrize("qt", ["Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1"])
def test_affine_params_reproduce_dequantize(tmp_path, qt):
    """block_affine の step / offset と gguf の復元から、復元値 = offset + step·level がビット一致する。"""
    from kbi.core import io_gguf as ig
    from kbi.core import io_gguf_ext as ige
    x = np.random.default_rng(3).standard_normal((4, 64)).astype(np.float32)
    w = gguf.GGUFWriter(str(tmp_path / "q.gguf"), "llama")
    w.add_tensor("t", gguf.quants.quantize(x, gguf.GGMLQuantizationType[qt]),
                 raw_dtype=gguf.GGMLQuantizationType[qt])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    g = ig.GGUFIndex.open(str(tmp_path / "q.gguf"))
    y = g.dequantize("t")
    step, off, lo, hi, _ = ige.affine_params(g, "t")
    lev = np.round((y - off) / np.where(step == 0, 1, step))
    assert lev.min() >= lo and lev.max() <= hi
    np.testing.assert_array_equal((off + step * lev).astype(np.float32), y)
    assert ige.quantize(x, qt) == g.raw_bytes("t")


@needs_gguf
def test_llama_permute_keeps_shape_and_values():
    from kbi.core import io_gguf_ext as ige
    w = np.arange(8 * 3, dtype=np.float32).reshape(8, 3)
    p = ige.llama_permute(w, 2)
    assert p.shape == w.shape and sorted(p.ravel()) == sorted(w.ravel())
    assert not np.array_equal(p, w)
    assert ige.apply_transform(w, None) is w
