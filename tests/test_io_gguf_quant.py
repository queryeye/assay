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


# --------------------------------------------------------------------------- 使った gguf パッケージの表示

@needs_gguf
def test_gguf_version_names_the_files_when_they_are_not_the_released_package(tmp_path, monkeypatch):
    """入っている版の番号のとおりの中身なら番号だけ、別の複製・手元から入れたもの・書き換えたものなら理由と sha256 も書く。"""
    import base64
    import hashlib
    import os
    import shutil
    import types
    from importlib import metadata
    from kbi.core import io_gguf_ext as ige
    src = os.path.dirname(ige.gguf.__file__)
    site = tmp_path / "site"
    (site / "gguf").mkdir(parents=True)
    names = ("constants.py", "quants.py", "tensor_mapping.py")
    for n in names:
        shutil.copy(os.path.join(src, n), site / "gguf" / n)
    (site / "gguf" / "__init__.py").write_text("")
    info = site / "gguf-9.8.7.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: gguf\nVersion: 9.8.7\n")

    def sha(n):
        return hashlib.sha256((site / "gguf" / n).read_bytes())
    record = "".join(f"gguf/{n},sha256={base64.urlsafe_b64encode(sha(n).digest()).rstrip(b'=').decode()},1\n" for n in names)
    (info / "RECORD").write_text(record)
    dist = metadata.PathDistribution(info)
    monkeypatch.setattr(metadata, "distribution", lambda name: {"gguf": dist}[name])

    def version(where=site):
        monkeypatch.setattr(ige, "gguf", types.SimpleNamespace(__file__=str(where / "gguf" / "__init__.py")))
        ige.gguf_version.cache_clear()
        return ige.gguf_version()
    try:
        assert version() == "9.8.7"
        digests = ", ".join(f"{n} sha256 {sha(n).hexdigest()[:16]}" for n in names)
        shutil.copytree(site / "gguf", tmp_path / "other" / "gguf")
        assert version(tmp_path / "other") == f"9.8.7 [another copy than the installed package; {digests}]"
        with open(tmp_path / "other" / "gguf" / "quants.py", "a") as fh:       # 別の複製で中身も違う: 別の複製だと言う
            fh.write("# changed\n")
        assert version(tmp_path / "other").startswith("9.8.7 [another copy than the installed package; ")
        (info / "direct_url.json").write_text("{\"url\": \"file:///x\"}")
        assert version() == f"9.8.7 [installed from a local folder or a repository, not from a package index; {digests}]"
        (info / "direct_url.json").unlink()
        with open(site / "gguf" / "tensor_mapping.py", "a") as fh:
            fh.write("# changed\n")
        assert version().startswith("9.8.7 [files changed after installation; ") and sha("tensor_mapping.py").hexdigest()[:16] in version()
        (info / "RECORD").unlink()                                   # 記録の無い入れ方: 場所だけで決める
        assert version() == "9.8.7"
        (site / "gguf" / "quants.py").unlink()                       # 確かめられないときは番号だけ
        assert version(tmp_path / "other").startswith("9.8.7 [") and version() == "9.8.7"
        monkeypatch.setattr(metadata, "distribution", lambda name: (_ for _ in ()).throw(metadata.PackageNotFoundError(name)))
        assert version(tmp_path / "other").startswith("version unknown [not an installed package; constants.py")
    finally:
        ige.gguf_version.cache_clear()
