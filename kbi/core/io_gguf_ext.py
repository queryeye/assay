"""GGUF の読み込みの補助のうち、files・shape の検査が使わないもの (量子化版を原盤と突き合わせる検査 quantstatic と、
その試験の道具が使う)。``gguf`` パッケージ経由 (任意依存)。

読み込み (``GGUFIndex`` / ``GGUFTensor`` / ``dequantize`` / ``UnsupportedQuantType`` / ``HAVE_GGUF``) は
``kbi.core.io_gguf`` にある。ここの関数は ``GGUFIndex`` を受け取る (例: ``affine_params(g, name)``)。

- ``affine_params(g, name)``: ブロック量子化の型について、要素ごとの「量子化ステップ」と「オフセット」と
  符号の範囲を返す。復元値は ``offset + step * level`` (level は整数、[lo, hi])。ステップの定義は型ごと:

  | 型 | ブロック | step | offset | level |
  |---|---|---|---|---|
  | Q8_0 | 32 | d | 0 | −128..127 |
  | Q4_0 / Q5_0 | 32 | d | 0 | −8..7 / −16..15 |
  | Q4_1 / Q5_1 | 32 | d | m | 0..15 / 0..31 |
  | Q2_K | 256 (16×16) | d·sc | −dmin·m | 0..3 |
  | Q3_K | 256 (16×16) | d·(sc−32) | 0 | −4..3 |
  | Q4_K / Q5_K | 256 (8×32) | d·sc | −dmin·m | 0..15 / 0..31 |
  | Q6_K | 256 (16×16) | d·sc | 0 | −32..31 |

  I 系 (IQ*) / TQ* / MXFP4 / NVFP4 は格子・符号表型でステップが一様でないので対象外 (``None``)。IQ 系は quantstatic の
  種別 "codebook" (``kbi.checks.quantformats.gguf_codebook``) が復元値だけで比べる。
  F32 / F16 / BF16 は量子化ではなく浮動小数 (F16 は格子として扱える)。

- 量子化器のふるまい (誤差の許容の根拠。llama.cpp ``ggml-quants.c`` の参照実装): Q8_0 / Q4_0 / Q4_1 /
  Q5_0 / Q5_1 は丸める前のスケールで符号を決めてからスケールを F16 に丸めて格納する
  (``codes_from_unrounded_scale = True``)。K 系は格納後のスケール (F16 の d × 6 ビットの sc) で
  最近接丸め + 範囲への切り詰めをする (False)。
- ``quantize``: ``gguf.quants.quantize`` による自前の再量子化。
- ``hf_to_gguf_map`` / ``llama_permute`` / ``apply_transform`` / ``choose_transform``: HF 名 → GGUF 名の対応
  (gguf の TensorNameMap) と llama の q / k の並べ替え。構造ごとの変換規則 (``gguf_arch_rules``。norm に足す値、
  変換が合成するテンソル) がある構造は ``hf_to_gguf_map_ex`` がその規則で対応づける。

第三者由来の部分の帰属は NOTICE の 1〜3 (block_affine・llama_permute・EXPECTED_STEP_RULE /
expected_affine)。
"""
from __future__ import annotations

import functools

import numpy as np

from . import limits

from . import gguf_arch_rules as gar
from .io_gguf import QT, GGUFIndex, UnsupportedQuantType, _require, gguf, gq

FLOAT_TYPES = ("F32", "F16", "BF16", "F64")

# 型名 → (ブロックの要素数, level の範囲, codes_from_unrounded_scale)
AFFINE_TYPES = {
    "Q8_0": (32, (-128, 127), True),
    "Q4_0": (32, (-8, 7), True),
    "Q5_0": (32, (-16, 15), True),
    "Q4_1": (32, (0, 15), True),
    "Q5_1": (32, (0, 31), True),
    "Q2_K": (256, (0, 3), False),
    "Q3_K": (256, (-4, 3), False),
    "Q4_K": (256, (0, 15), False),
    "Q5_K": (256, (0, 31), False),
    "Q6_K": (256, (-32, 31), False),
}
# gguf.quants.quantize が実装している型 (自前の再量子化とバイト照合に使える)
REQUANTIZABLE = ("Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "BF16", "F16", "F32")

# スケールを共有する最小単位 (小ブロック) の要素数。ブロック単位の統計 (期待ステップとの比、切り詰め個数、
# ブロックの相対誤差) はこの単位で取る。
SUBBLOCK = {"Q8_0": 32, "Q4_0": 32, "Q5_0": 32, "Q4_1": 32, "Q5_1": 32,
            "Q2_K": 16, "Q3_K": 16, "Q6_K": 16, "Q4_K": 32, "Q5_K": 32}

# 期待ステップ (フル精度側 x だけから独立に決める。格納スケールは使わない)。
#   ("amax", n): 対称型。|step| = amax / n (llama.cpp の参照量子化器の nmax)。n = |lo| の型
#                (Q4_0 / Q5_0 / Q6_K / Q3_K) は参照実装と同じく、|x| 最大の要素が lo に載る向きに符号を取る。
#   ("minmax", hi): 最小値つき型。step = (max − min) / hi、offset = min。
#   ("minmax0", hi): K 系の最小値つき型。min を 0 以下に切り詰める: m = min(min(x), 0)、
#                step = (max − m) / hi、offset = m。
EXPECTED_STEP_RULE = {"Q8_0": ("amax", 127), "Q4_0": ("amax", 8), "Q5_0": ("amax", 16),
                      "Q6_K": ("amax", 32), "Q3_K": ("amax", 4),
                      "Q4_1": ("minmax", 15), "Q5_1": ("minmax", 31),
                      "Q2_K": ("minmax0", 3), "Q4_K": ("minmax0", 15), "Q5_K": ("minmax0", 31)}


def expected_affine(qtype: str, xb: np.ndarray):
    """xb: [n_subblocks, subblock] (float64)。x だけから決めた (step, offset) を [n_subblocks] で返す。
    step は符号つき (対称型で n = |lo| のものは |x| 最大の要素が lo に載る向き)。"""
    rule, n = EXPECTED_STEP_RULE[qtype]
    lo, hi = AFFINE_TYPES[qtype][1]
    if rule == "amax":
        idx = np.argmax(np.abs(xb), axis=1)
        smax = xb[np.arange(xb.shape[0]), idx]
        if n == -lo:                         # 最大要素を lo (負の端) に載せる: step = smax / lo
            step = smax / float(lo)
        else:
            step = np.abs(smax) / float(n)
        return step, np.zeros_like(step)
    mn = xb.min(axis=1)
    if rule == "minmax0":
        mn = np.minimum(mn, 0.0)
    mx = xb.max(axis=1)
    return (mx - mn) / float(hi), mn


# 名前の対応表・型の表・量子化の計算のファイル (gguf_version が、どの中身を使ったかを確かめるもの)
_GGUF_FILES = ("constants.py", "quants.py", "tensor_mapping.py")


def _gguf_origin(dist) -> str | None:
    """読み込んだ gguf が、dist (入っている配布物。無ければ None) の公開された版そのものでない理由の英語の文。そのものなら None。

    公開された版そのもの = 読み込んだファイルが dist の場所にあり、手元のフォルダや git から入れたもの (``direct_url.json``)
    でなく、中身が dist の記録 (RECORD) の sha256 と合う。記録の無い入れ方では、場所だけで決める。"""
    import base64
    import hashlib
    import os
    root = os.path.dirname(os.path.realpath(gguf.__file__))
    if dist is None:
        why = "not an installed package"
    elif os.path.realpath(str(dist.locate_file("gguf"))) != root:
        why = "another copy than the installed package"
    elif dist.read_text("direct_url.json"):
        why = "installed from a local folder or a repository, not from a package index"
    else:
        why = None
    recorded = {str(f): f.hash for f in (dist.files or ())} if dist is not None and why is None else {}
    digests = []
    for n in _GGUF_FILES:
        with open(os.path.join(root, n), "rb") as fh:
            d = hashlib.sha256(fh.read())
        digests.append(f"{n} sha256 {d.hexdigest()[:16]}")
        h = recorded.get(f"gguf/{n}")
        if h is not None and h.mode == "sha256" and h.value != base64.urlsafe_b64encode(d.digest()).rstrip(b"=").decode():
            why = "files changed after installation"
    return None if why is None else f"{why}; {', '.join(digests)}"


@functools.lru_cache(maxsize=1)
def gguf_version() -> str | None:
    """レポートに書く、使った gguf パッケージの版。入っている版の番号のとおりの中身なら番号だけ、そうでなければ (PYTHONPATH で別の
    複製を読ませた、llama.cpp の開発版を入れたなど。版の番号は同じことが多い) 番号の後ろに理由とファイルの sha256 を足す。"""
    from importlib import metadata
    try:
        dist = metadata.distribution("gguf")
        ver = dist.version
    except Exception:
        dist = ver = None
    try:
        origin = _gguf_origin(dist)
    except Exception:                    # 確かめられない置き方 (zip の中など): 番号だけ
        origin = None
    return ver if origin is None else f"{ver or 'version unknown'} [{origin}]"


def affine_params(g: GGUFIndex, name):
    """(step, offset, lo, hi, codes_from_unrounded_scale)。step / offset は論理形状の float32。
    対象外の型は None。"""
    t = g.tensors[name]
    if t.qtype not in AFFINE_TYPES:
        return None
    bs, (lo, hi), unrounded = AFFINE_TYPES[t.qtype]
    _, type_size = gguf.GGML_QUANT_SIZES[QT[t.qtype]]
    blocks = g.raw(name).view(np.uint8).reshape(-1, type_size)
    step, off = block_affine(t.qtype, blocks)
    return (step.reshape(t.shape), off.reshape(t.shape), lo, hi, unrounded)


def _f16(b: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(b).view(np.float16).astype(np.float32)


def block_affine(qtype: str, blocks: np.ndarray):
    """[n_blocks, type_size] の uint8 → (step, offset) [n_blocks, block_size] float32。
    gguf.quants の復元と同じ演算順 (float32) で、復元値 = step * level + offset がビット一致する。

    出所: ブロックのバイト配置 (d / dmin / scales の位置と 6 ビットのスケールの詰め方) は gguf-py
    (llama.cpp の gguf-py/gguf/quants.py、MIT License, Copyright (c) 2023 Georgi Gerganov) の
    ``dequantize_blocks`` に合わせて書いた。Q4_K / Q5_K のスケールの展開は ``gq.Q4_K.get_scale_min``
    をそのまま呼ぶ (NOTICE 参照)。"""
    n = blocks.shape[0]
    QK = 256
    if qtype == "Q8_0":
        d = _f16(blocks[:, :2])
        return np.repeat(d, 32, axis=1), np.zeros((n, 32), np.float32)
    if qtype in ("Q4_0", "Q5_0"):
        d = _f16(blocks[:, :2])
        return np.repeat(d, 32, axis=1), np.zeros((n, 32), np.float32)
    if qtype in ("Q4_1", "Q5_1"):
        d = _f16(blocks[:, :2])
        m = _f16(blocks[:, 2:4])
        return np.repeat(d, 32, axis=1), np.repeat(m, 32, axis=1)
    if qtype in ("Q4_K", "Q5_K"):
        d = _f16(blocks[:, 0:2])
        dmin = _f16(blocks[:, 2:4])
        sc, m = gq.Q4_K.get_scale_min(blocks[:, 4:16])
        st = (d * sc.astype(np.float32))                 # [n, 8]
        dm = (dmin * m.astype(np.float32))
        return np.repeat(st, 32, axis=1), np.repeat(-dm, 32, axis=1)
    if qtype == "Q6_K":
        scales = blocks[:, QK // 2 + QK // 4: QK // 2 + QK // 4 + QK // 16].view(np.int8).astype(np.float32)
        d = _f16(blocks[:, -2:])
        st = d * scales                                  # [n, 16]
        return np.repeat(st, 16, axis=1), np.zeros((n, QK), np.float32)
    if qtype == "Q2_K":
        scales = blocks[:, :QK // 16]
        d = _f16(blocks[:, QK // 16 + QK // 4: QK // 16 + QK // 4 + 2])
        dmin = _f16(blocks[:, QK // 16 + QK // 4 + 2: QK // 16 + QK // 4 + 4])
        st = d * (scales & 0xF).astype(np.float32)
        ml = dmin * (scales >> 4).astype(np.float32)
        return np.repeat(st, 16, axis=1), np.repeat(-ml, 16, axis=1)
    if qtype == "Q3_K":
        sc_raw = blocks[:, QK // 8 + QK // 4: QK // 8 + QK // 4 + 12]
        d = _f16(blocks[:, -2:])
        lsc, hsc = sc_raw[:, :8], sc_raw[:, 8:12]
        lsc = (lsc.reshape(n, 1, 8) >> np.array([0, 4], np.uint8).reshape(1, 2, 1)).reshape(n, 16)
        hsc = (hsc.reshape(n, 1, 4) >> np.array([0, 2, 4, 6], np.uint8).reshape(1, 4, 1)).reshape(n, 16)
        sc = (lsc & 0x0F) | ((hsc & 0x03) << 4)
        sc = (sc.astype(np.int8) - np.int8(32)).astype(np.float32)
        st = d * sc
        return np.repeat(st, 16, axis=1), np.zeros((n, QK), np.float32)
    raise UnsupportedQuantType(qtype)


def quantize(x: np.ndarray, qtype: str) -> bytes:
    """gguf.quants.quantize による自前の再量子化 (対応する型のみ)。生バイト列を返す。"""
    _require()
    if qtype not in REQUANTIZABLE:
        raise UnsupportedQuantType(f"gguf.quants has no quantizer for {qtype}")
    if qtype == "F32":
        return np.ascontiguousarray(x, dtype="<f4").tobytes()
    if qtype == "F16":
        return np.ascontiguousarray(x, dtype="<f2").tobytes()
    return np.ascontiguousarray(gq.quantize(np.asarray(x, dtype=np.float32), QT[qtype])).tobytes()


# --------------------------------------------------------------------------- 名前の対応

def _arch_enum(arch: str):
    for k, v in gguf.MODEL_ARCH_NAMES.items():
        if v == arch:
            return k
    return None


def llama_permute(w: np.ndarray, n_head: int, n_head_kv: int | None = None) -> np.ndarray:
    """convert_hf_to_gguf.py の LlamaModel.permute と同じ並べ替え (rotary の対の並びを変える)。

    出所: llama.cpp (https://github.com/ggml-org/llama.cpp) の convert_hf_to_gguf.py、
    ``LlamaModel.permute``。MIT License, Copyright (c) 2023-2024 The ggml authors (NOTICE 参照)。"""
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
            .swapaxes(1, 2).reshape(w.shape))


# 変換で行の並べ替えが入るアーキテクチャ (convert_hf_to_gguf.py で permute を呼ぶもの)
_PERMUTE_ARCHS = {"llama"}


# mapping.note: <arch>.block_count が整数でないか、1 以上 limits.MAX_GGUF_BLOCK_COUNT 以下でない (名前の表を作らない)
MAP_NOTE_BLOCK_COUNT = "block_count out of range"


def extra_length1_dims(full_shape, quant_shape, quant_type: str) -> bool:
    """量子化側 (GGUF) の形が、フル精度側の形に長さ 1 の次元を足しただけのものか: 量子化側の次元の数が多く、量子化側の
    形から長さ 1 の次元をいくつか消す (残りの順は変えない) とフル精度側の形になる。浮動小数でない型 (ブロック量子化) では、
    いちばん内側の次元 (ブロックを切る向き) も同じであること。同じ形、フル精度側に量子化側に無い長さ 1 の次元がある形、
    長さ 1 でない次元の違いは False。"""
    f, q = tuple(int(d) for d in full_shape), tuple(int(d) for d in quant_shape)
    if len(q) <= len(f):
        return False
    j = 0
    for d in q:                                  # f が q の部分列で、q の残り (消す次元) が全部長さ 1 か
        if j < len(f) and d == f[j]:
            j += 1
        elif d != 1:
            return False
    if j != len(f):
        return False
    if quant_type not in FLOAT_TYPES and (f[-1:] or (1,)) != q[-1:]:
        return False
    return True


def hf_to_gguf_map(g: GGUFIndex, hf_names, full_shapes: dict | None = None) -> tuple:
    """HF のテンソル名 → (GGUF の名前, 変換) の対応表と、対応しなかった HF 名と、記録。

    gguf パッケージの TensorNameMap (convert_hf_to_gguf.py と同じ表) を使う。変換は
    ``{"op": "llama_permute", "n_head": .., "n_head_kv": ..}`` か None。
    full_shapes: HF 名 → フル精度側の形 (省略可)。GGUF 側の形がフル精度側の形に長さ 1 の次元を足しただけのもの
    (``extra_length1_dims``) のときだけ、並べ替えの候補の行の数をフル精度側の形から取る (比べるのはその形なので)。
    ほかは GGUF 側の形の先頭の長さ。

    構造ごとの変換規則 (``gguf_arch_rules``) がある構造は、その規則で対応づける (``hf_to_gguf_map_ex``。この関数は
    合成されたテンソルを返さない)。
    """
    return hf_to_gguf_map_ex(g, hf_names, full_shapes)[:3]


def hf_to_gguf_map_ex(g: GGUFIndex, hf_names, full_shapes: dict | None = None, full_dtypes: dict | None = None,
                      full_config=None) -> tuple:
    """``hf_to_gguf_map`` に、変換が合成して書くテンソルの対応 (構造ごとの規則がある構造だけ。無ければ None) を足した
    4 つ組。full_dtypes: HF 名 → フル精度側の dtype (norm に値を足す型を変換と同じにするため)。full_config: フル精度側の
    config.json の中身 (読めなければ None)。"""
    _require()
    arch = g.arch
    ae = _arch_enum(arch) if arch else None
    rule = gar.rule_for(arch)
    nb = g.field(f"{arch}.block_count") if arch else None
    out, unmatched = {}, []
    if (ae is None and rule is None) or nb is None:
        return out, sorted(hf_names), {"arch": arch, "note": "unknown architecture or block_count"}, None
    if (isinstance(nb, bool) or not isinstance(nb, (int, np.integer))
            or not 0 < int(nb) <= limits.MAX_GGUF_BLOCK_COUNT):
        # 名前の表は層の数に比例して作られるので、範囲の外の値では表を作らない (対応 0 件になり、pass にならない)
        val = int(nb) if isinstance(nb, (int, np.integer)) and not isinstance(nb, bool) else gar.shown_value(nb)
        return out, sorted(hf_names), {"arch": arch, "note": MAP_NOTE_BLOCK_COUNT, "block_count": val,
                                       "limit": limits.MAX_GGUF_BLOCK_COUNT}, None
    if rule is not None:
        return _rule_map(g, rule, ae, int(nb), hf_names, full_shapes, full_dtypes, full_config)
    tmap = gguf.get_tensor_name_map(ae, int(nb))
    n_head = g.field(f"{arch}.attention.head_count")
    n_head_kv = g.field(f"{arch}.attention.head_count_kv")
    for hn in sorted(hf_names):
        gn = tmap.get_name(hn, try_suffixes=(".weight", ".bias"))
        if gn is None or gn not in g:
            unmatched.append(hn)
            continue
        tr = None
        # q / k は「並べ替えあり / なし」の両方を候補にし、どちらが量子化側と一致するかは
        # 呼び出し側が実データで決める (choose_transform)。expected は変換スクリプトの既定。
        if n_head:
            if gn.endswith("attn_q.weight"):
                tr = {"op": "llama_permute", "n_head": int(n_head), "n_head_kv": int(n_head),
                      "expected": arch in _PERMUTE_ARCHS}
            elif gn.endswith("attn_k.weight"):
                tr = {"op": "llama_permute", "n_head": int(n_head),
                      "n_head_kv": int(n_head_kv or n_head), "expected": arch in _PERMUTE_ARCHS}
            if tr is not None:
                try:                             # 形が並べ替えに合わなければ候補にしない
                    shp = g[gn].shape
                    fs = (full_shapes or {}).get(hn)
                    rows = (int(fs[0]) if fs is not None and extra_length1_dims(fs, shp, g[gn].qtype)
                            else shp[0])
                    nh = tr["n_head_kv"] if tr["n_head"] != tr["n_head_kv"] else tr["n_head"]
                    if rows % (2 * nh):
                        tr = None
                except Exception:
                    tr = None
        out[hn] = (gn, tr)
    return out, unmatched, {"arch": arch, "block_count": int(nb),
                            "permute_archs": sorted(_PERMUTE_ARCHS),
                            "map_source": f"gguf {gguf_version()} TensorNameMap"}, None


# 構造ごとの規則の記録に載せる名前の数
_RULE_LISTED = 50


def _pos_int(v):
    """正の整数 (Python の int か numpy の整数。真偽値は除く) なら int、ほかは None。"""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) <= 0:
        return None
    return int(v)


def _rule_map(g: GGUFIndex, rule, ae, nb: int, hf_names, full_shapes, full_dtypes, full_config) -> tuple:
    """構造ごとの変換規則 (``gguf_arch_rules.ArchRule``) による対応づけ。``hf_to_gguf_map_ex`` と同じ 4 つ組。

    - 名前: 規則の置き換えの後の名前を、規則の名前の表で引く。入っている gguf パッケージがこの構造を知っていれば
      TensorNameMap でも引き、両方が同じ名前を返したものだけを対応づける (違えば対応づけず、name_table_check に書く)。
      どちらの場合も対応は同じになる (gguf が知っているかで結果を変えない)。mmproj に行く名前は対応づけず、対応しなかった
      名前にも数えない (arch_rules.mmproj_excluded)。
    - attn_q / attn_k: 並べ替えの候補 (expected = 並べ替えあり)。head の数は GGUF の head_count / head_count_kv で、
      config.json に num_attention_heads / num_key_value_heads があれば一致を確かめる。数が読めない・合わない、行の数が
      並べ替えに合わないものは対応づけず、理由を arch_rules.not_mapped に書く。
    - norm: 規則の末尾で終わる名前に、規則で決まった変換 ``norm_shift`` を付ける (データから選ばない)。
    - 合成されたテンソル: 規則の層ごとの合成を、フル精度側の仮の名前 (``synthesized:<GGUF 名>``) との対にして返す。
      量子化側に無ければ、その仮の名前を対応しなかったフル精度側の名前に足す。
    """
    arch = g.arch
    h, _ = gar.text_config(full_config)
    own = gar.name_table(rule, nb)
    tmap = None
    if ae is not None:
        try:
            tmap = gguf.get_tensor_name_map(ae, nb)
        except Exception:                        # 表を作れない版は、知らないのと同じに扱う
            tmap = None
    out, unmatched, mmproj, not_mapped, disagree = {}, [], [], [], []
    # head の数 (GGUF が正。config.json にあれば一致を確かめる)
    nh = _pos_int(g.field(f"{arch}.attention.head_count"))
    kv_raw = g.field(f"{arch}.attention.head_count_kv")
    nkv = nh if kv_raw is None else _pos_int(kv_raw)
    qk_problem = None
    cfg_heads, cfg_unusable = {}, {}
    if nh is None or nkv is None:
        qk_problem = (f"{arch}.attention.head_count / head_count_kv of the GGUF is missing or not a positive integer, "
                      "so the row reordering of the conversion cannot be applied")
    elif h is not None:
        for key, have in zip(rule.qk_heads_config, (nh, nkv)):
            c = gar.config_int(h, key)
            if c is None:
                if key in h:                     # キーはあるが正の整数でない: 照合に使わず、理由を残す
                    cfg_unusable[gar.config_key_path(full_config, key)] = gar.config_why_not(
                        full_config, h, key, "a positive integer")
                continue
            cfg_heads[gar.config_key_path(full_config, key)] = c
            if c != have:
                qk_problem = (f"config.json {gar.config_key_path(full_config, key)} = {c} differs from the head count "
                              f"of the GGUF ({have}), so the row reordering of the conversion is not known")
    shifted = []
    for hn in sorted(hf_names):
        if gar.is_mmproj(rule, hn):
            mmproj.append(hn)
            continue
        s = gar.strip_name(rule, hn)
        gn = gar.lookup(own, s)
        if tmap is not None:
            gg = tmap.get_name(s, try_suffixes=gar.TRY_SUFFIXES)
            if gg != gn:
                disagree.append({"tensor": hn, "gguf_tensor_name_map": gg, "kbi_table": gn})
                unmatched.append(hn)
                continue
        if gn is None or gn not in g:
            unmatched.append(hn)
            continue
        leaf = gn[:gn.rfind(".")].rsplit(".", 1)[-1]
        tr = None
        if rule.qk_permute and leaf in ("attn_q", "attn_k"):
            reason = qk_problem
            if reason is None:
                heads = nh if leaf == "attn_q" else nkv
                try:
                    shp = g[gn].shape
                    fs = (full_shapes or {}).get(hn)
                    rows = (int(fs[0]) if fs is not None and extra_length1_dims(fs, shp, g[gn].qtype)
                            else int(shp[0]))
                except Exception:
                    rows = None
                if rows is None or rows % (2 * heads):
                    reason = (f"the first dimension ({rows}) is not a multiple of 2 x {heads} heads, so the row "
                              "reordering of the conversion cannot be applied")
                else:
                    tr = {"op": "llama_permute", "n_head": nh, "n_head_kv": nh if leaf == "attn_q" else nkv,
                          "expected": True}
            if reason is not None:
                not_mapped.append({"tensor": hn, "reason": reason})
                unmatched.append(hn)
                continue
        else:
            add = gar.norm_shift_for(rule, s)
            if add is not None:
                tr = {"op": "norm_shift", "add": add,
                      "compute_dtype": "F16" if (full_dtypes or {}).get(hn) == "F16" else "F32"}
                shifted.append(hn)
        out[hn] = (gn, tr)
    synth, s_info = _rule_synth(g, rule, nb, h, full_config, hf_names, not_mapped)
    ar = gar.describe(rule)
    if rule.mmproj_prefixes:
        ar["mmproj_excluded"] = {"count": len(mmproj), "prefixes": list(rule.mmproj_prefixes),
                                 "examples": mmproj[:_RULE_LISTED], "rule": gar.MMPROJ_RULE}
    if rule.qk_permute:
        ar["qk_permute"] = {"expected": "permuted", "n_head": nh, "n_head_kv": nkv,
                            "head_counts_from": f"GGUF {arch}.attention.head_count / head_count_kv",
                            "config_json": _heads_config_record(full_config, h, rule, cfg_heads, cfg_unusable,
                                                                qk_problem)}
    if rule.norm_shift:
        ar["norm_shift"] = {"name_suffix": rule.norm_shift[0], "add": float(rule.norm_shift[1]),
                            "n_tensors": len(shifted), "rule": gar.NORM_SHIFT_RULE}
    if s_info is not None:
        ar["synthesized"] = s_info
    if not_mapped:
        ar["not_mapped"] = {"count": len(not_mapped), "examples": not_mapped[:_RULE_LISTED]}
    ar["name_table_check"] = {"gguf_knows_arch": tmap is not None, "n_disagree": len(disagree),
                              "disagree": disagree[:_RULE_LISTED]}
    src = (f"gguf {gguf_version()} TensorNameMap, checked against the kbi name table for {arch}" if tmap is not None
           else f"kbi name table for {arch} (gguf {gguf_version()} does not know the architecture)")
    return out, unmatched, {"arch": arch, "block_count": nb, "map_source": src, "arch_rules": ar}, synth


def _heads_config_record(full_config, h, rule, checked: dict, unusable: dict, problem):
    """arch_rules.qk_permute.config_json: config.json の head の数との照合の記録。"""
    if checked or unusable:
        out = {"checked": checked, "agrees": problem is None}
        if unusable:
            out["unusable"] = unusable           # キーはあるが使えない値 (照合に使っていない)
        return out
    if h is None:
        return "not compared (" + gar.config_why_not(full_config, h, rule.qk_heads_config[0], "") + ")"
    return "not compared (config.json has no " + " / ".join(rule.qk_heads_config) + ")"


def _rule_synth(g: GGUFIndex, rule, nb: int, h, full_config, hf_names, not_mapped: list) -> tuple:
    """規則が合成するテンソルの対。返り値 ({"pairs": [...], "missing": [仮の名前]} か None, 記録か None)。
    pairs の要素は {"full": 仮の名前, "quant": GGUF 名, "shape": (長さ,), "value": float32 の値か None, "record": 行の
    mapping に書く記録}。"""
    if not rule.synthesized or not rule.synth_on:
        return None, None
    arch = g.arch
    have = {gar.strip_name(rule, n) for n in hf_names if not gar.is_mmproj(rule, n)}
    # 長さ: config.json の head_dim (変換が使う値)。GGUF の key_length とどちらもあれば一致すること
    hd = gar.config_int(h, rule.synth_length_config) if h is not None else None
    kl = _pos_int(g.field(f"{arch}.attention.key_length"))
    length, length_from, length_problem = None, None, None
    if hd is not None and kl is not None and hd != kl:
        length_problem = (f"config.json {gar.config_key_path(full_config, rule.synth_length_config)} = {hd} differs "
                          f"from {arch}.attention.key_length of the GGUF ({kl}), so the length of the synthesized "
                          "tensor is not known")
    elif hd is not None:
        length, length_from = hd, f"config.json {gar.config_key_path(full_config, rule.synth_length_config)}"
    elif kl is not None:
        why = gar.config_why_not(full_config, h, rule.synth_length_config, "a positive integer")
        length, length_from = kl, f"GGUF {arch}.attention.key_length ({why})"
    else:
        why = gar.config_why_not(full_config, h, rule.synth_length_config, "a positive integer")
        length_problem = (f"{arch}.attention.key_length of the GGUF is missing or not a positive integer and {why}, "
                          "so the length of the synthesized tensor is not known")
    values = {}
    for leaf, (how, val) in rule.synthesized:
        if how == "const":
            values[leaf] = (float(np.float32(val)), "constant of the conversion rule", None)
            continue
        v = gar.config_float(h, val) if h is not None else None
        if v is not None:
            with np.errstate(over="ignore"):
                f32 = np.float32(v)
            if not np.isfinite(f32):
                v = None
        path = f"config.json {gar.config_key_path(full_config, val)}"
        if v is None:
            values[leaf] = (None, path, gar.config_why_not(full_config, h, val, "a finite number in float32"))
        else:
            values[leaf] = (float(f32), f"{path} ({v!r}) in float32", None)
    pairs, missing = [], []
    for bid in range(nb):
        if f"model.layers.{bid}.{rule.synth_on}" not in have:
            continue
        for leaf, _ in rule.synthesized:
            gn = f"blk.{bid}.{leaf}"
            vn = gar.SYNTH_PREFIX + gn
            if gn not in g:
                missing.append(vn)
                continue
            if length_problem is not None:
                not_mapped.append({"tensor": vn, "reason": length_problem})
                continue
            value, vfrom, vproblem = values[leaf]
            rec = {"rule": gar.SYNTH_MAPPING_RULE, "arch": arch,
                   "value": value, "value_from": vfrom, "length": length, "length_from": length_from}
            if vproblem is not None:
                rec["check"] = ("only that all elements are equal: " + vproblem + "; not a pass")
            pairs.append({"full": vn, "quant": gn, "shape": (length,), "value": value, "record": rec})
    info = {"n_tensors": len(pairs), "n_missing_in_quant": len(missing), "missing_in_quant": missing[:_RULE_LISTED],
            "values": {leaf: ({"value": v[0], "from": v[1]} if v[2] is None else
                              {"value": None, "from": v[1], "not_read": v[2]}) for leaf, v in values.items()},
            "length": length, "length_from": length_from, "rule": gar.SYNTHESIZED_RULE}
    if length_problem is not None:
        info["length_problem"] = length_problem
    return {"pairs": pairs, "missing": missing}, info


# 規則で決まっていて、データから選ばない変換 (行の transform に記録し、transform_choice は書かない)
FIXED_TRANSFORMS = ("norm_shift",)


def is_fixed_transform(tr: dict | None) -> bool:
    return tr is not None and tr.get("op") in FIXED_TRANSFORMS


def apply_transform(w: np.ndarray, tr: dict | None) -> np.ndarray:
    if tr is None:
        return w
    if tr["op"] == "llama_permute":
        return llama_permute(w, tr["n_head"], tr["n_head_kv"])
    if tr["op"] == "norm_shift":
        # 変換スクリプトと同じ計算: F16 のテンソルは float16 のまま、ほかは float32 に直してから足し、float32 で書く
        # (llama.cpp conversion/base.py の prepare_tensors が F16 / F32 以外を float32 に直してから modify_tensors
        # に渡し、conversion/muse_glimmer.py が data_torch + shift を書く。1 次元の norm は F32 で書かれる)
        dt = np.float16 if tr.get("compute_dtype") == "F16" else np.float32
        return (np.asarray(w).astype(dt) + dt(tr["add"])).astype(np.float32)
    raise ValueError(tr)


# 二乗誤差のどちらかが有限でない (値に NaN・inf がある) ときの記録 (choose_transform の rec["undetermined"])
TRANSFORM_UNDETERMINED = ("the squared error of at least one arrangement is not finite, so the data could not choose "
                          "the arrangement; chosen is only the arrangement used for the comparison")


def choose_transform(X: np.ndarray, tr: dict | None, Y: np.ndarray):
    """並べ替えあり / なしの両方を Y (量子化側の復元値) と比べ、一致する (二乗誤差の小さい) 側を採る。
    返り値 (採った X, 記録)。tr が None なら (X, None)。同点は変換スクリプトの既定 (expected) を採る。
    規則で決まった変換 (``FIXED_TRANSFORMS``。norm に足す値) は選ばずに当て、記録は None (行の transform に残る)。

    二乗誤差のどちらかが有限でない (値に NaN・inf がある) ときは、データからは選べない。そのときも比べる並びは従来と
    同じ (NaN は比較が偽なので並べ替えなし、両方 inf は同点で expected) にし、選べなかったことを記録の
    ``undetermined`` (``TRANSFORM_UNDETERMINED``) に残す (有限のときは記録に足さない)。"""
    if tr is None:
        return X, None
    if is_fixed_transform(tr):                   # 規則で決まった変換は選ばずに当てる (記録は行の transform)
        return apply_transform(X, tr), None
    Xp = apply_transform(X, tr)
    y = Y.astype(np.float64)
    e_p = float(np.square(Xp.astype(np.float64) - y).sum())
    e_r = float(np.square(X.astype(np.float64) - y).sum())
    if e_p == e_r:
        use = bool(tr.get("expected", True))
    else:
        use = e_p < e_r
    rec = {"op": tr["op"], "candidates": ["permuted", "not_permuted"],
           "chosen": "permuted" if use else "not_permuted",
           "expected": "permuted" if tr.get("expected", True) else "not_permuted",
           "sq_error": {"permuted": e_p, "not_permuted": e_r}}
    if not (np.isfinite(e_p) and np.isfinite(e_r)):
        rec["undetermined"] = TRANSFORM_UNDETERMINED
    return (Xp if use else X), rec
