"""単体テスト用の合成 Q4_K (素朴な参照の量子化器)。numpy だけで書く。

書くのは無害な合成だけ: 与えた float32 の重みを Q4_K の 144 バイトのブロックに詰めた生バイト列 [行, 行のバイト数]。
GGUF への書き出しは各テストの補助 (gguf パッケージの ``GGUFWriter`` と ``raw_dtype``) で行う。
"""
import numpy as np


def _f16(x):
    return np.asarray(x, np.float16)


def q4k_pack(X, tamper_rows=(), const=-0.03):
    """素朴な Q4_K の量子化器 (超ブロックの d・dmin を F16 に丸め、小ブロックの scale・min を 6 ビットの符号にし、
    格納されたスケールで最近接 + 切り詰め)。X: float32 [行, 256 の倍数]。返り値は生バイト uint8 [行, 行のバイト数]。

    tamper_rows に挙げた行は、step を巨大にしオフセットを const にして、全要素を定数にしたブロックにする (素朴な量子化器
    の出力とは合わない)。"""
    m, n = X.shape
    xb = X.reshape(-1, 8, 32).astype(np.float64)
    nb = xb.shape[0]
    mn = np.minimum(xb.min(-1), 0.0)
    mx = xb.max(-1)
    scale = np.maximum((mx - mn) / 15.0, 1e-8)
    negmin = -mn
    d = _f16(scale.max(-1) / 63.0).astype(np.float64)
    dmin = _f16(np.maximum(negmin.max(-1), 1e-8) / 63.0).astype(np.float64)
    sc = np.clip(np.rint(scale / d[:, None]), 1, 63).astype(np.int64)
    mm = np.clip(np.rint(negmin / dmin[:, None]), 0, 63).astype(np.int64)
    rows = np.repeat(np.arange(m), n // 256)
    tam = np.isin(rows, list(tamper_rows))
    if tam.any():
        d[tam] = 8.0
        sc[tam] = 63
        dmin[tam] = float(_f16(-const))
        mm[tam] = 1
    step = (d.astype(np.float32)[:, None] * sc.astype(np.float32)).astype(np.float64)
    off = -(dmin.astype(np.float32)[:, None] * mm.astype(np.float32)).astype(np.float64)
    lv = np.clip(np.rint((xb - off[:, :, None]) / step[:, :, None]), 0, 15).astype(np.uint8)
    blk = np.zeros((nb, 144), np.uint8)
    blk[:, 0:2] = _f16(d).reshape(-1, 1).view(np.uint8)
    blk[:, 2:4] = _f16(dmin).reshape(-1, 1).view(np.uint8)
    blk[:, 4:8] = (sc[:, :4] & 0x3F) | ((sc[:, 4:] & 0x30) << 2)
    blk[:, 8:12] = (mm[:, :4] & 0x3F) | ((mm[:, 4:] & 0x30) << 2)
    blk[:, 12:16] = (sc[:, 4:] & 0x0F) | ((mm[:, 4:] & 0x0F) << 4)
    qs = lv.reshape(nb, 4, 2, 32)
    blk[:, 16:] = (qs[:, :, 0, :] | (qs[:, :, 1, :] << 4)).reshape(nb, 128)
    return blk.reshape(m, -1)
