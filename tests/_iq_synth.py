"""単体テスト用の合成 IQ4_XS (素朴な量子化器)。numpy と gguf パッケージだけで書く。

書くのは無害な合成だけ: 与えた float32 の重みを IQ4_XS の 136 バイトのブロックに詰めた生バイト列 [行, 行のバイト数]。
バイトの並びは gguf パッケージの復元 (gguf.quants.IQ4_XS.dequantize_blocks) に合わせ、16 値の表はその場で
gguf.quants.IQ4_NL.kvalues から読む (表を写さない)。量子化器の選び方 (重要度の行列なし、小ブロックの尺度は最大の
|x| から) は素朴なもので、llama.cpp の量子化器と同じバイトにはならない。
"""
import numpy as np


def iq4xs_pack(X):
    """X: float32 [行, 256 の倍数]。返り値は生バイト uint8 [行, 行のバイト数]。"""
    from gguf import quants as gq
    kv = np.asarray(gq.IQ4_NL.kvalues, np.float64)
    m, n = X.shape
    xb = X.reshape(-1, 8, 32).astype(np.float64)
    nb = xb.shape[0]
    amax = np.abs(xb).max(-1)                                  # 小ブロックの最大の |x|
    sub = amax / 127.0                                         # 小ブロックの尺度 (表の端 -127 に最大が載る大きさ)
    d = np.asarray(np.maximum(sub.max(-1), 1e-12) / 31.0, np.float16).astype(np.float64)
    ls = np.clip(np.rint(sub / np.where(d[:, None] > 0, d[:, None], 1.0)), 1, 31).astype(np.int64)
    dl = (d.astype(np.float32)[:, None] * (ls.astype(np.float32))).astype(np.float64)
    t = xb / dl[:, :, None]
    idx = np.abs(t[..., None] - kv[None, None, None, :]).argmin(-1).astype(np.uint8)   # 最近接の表の値
    blk = np.zeros((nb, 136), np.uint8)
    blk[:, 0:2] = np.asarray(d, np.float16).reshape(-1, 1).view(np.uint8)
    sc = (ls + 32).astype(np.int64)                            # 格納は (scale + 32) の 6 ビット
    hi = np.zeros(nb, np.uint16)
    for i in range(8):
        hi |= ((sc[:, i] >> 4) & 3).astype(np.uint16) << np.uint16(2 * i)
    blk[:, 2:4] = hi.reshape(-1, 1).view(np.uint8)
    lo = (sc & 0x0F).astype(np.uint8)
    blk[:, 4:8] = lo[:, 0::2] | (lo[:, 1::2] << 4)
    q = idx.reshape(nb, 8, 2, 16)
    blk[:, 8:] = (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).reshape(nb, 128)
    return blk.reshape(m, -1)
