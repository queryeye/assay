"""単体テスト用の合成 GGUF (標準ライブラリだけで書く。gguf パッケージが無くても使える)。

書くのは無害な合成だけ: テンソルは小さな F32 / F16 の数値、末尾の余りやすき間はテストが渡すバイト列
(形式の目印の数バイト + 0 の詰め物など)。実行できるコードや実在の取得先は書かない。
"""
import struct

F32, F16 = 0, 1


def _s(b: bytes) -> bytes:
    return struct.pack("<Q", len(b)) + b


_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
STRING, ARRAY = 8, 9


def encode_value(vtype, value) -> bytes:
    """KV の値 (型番号なし)。vtype: 固定長の型番号、STRING、または (ARRAY, 要素の型) で value は list。"""
    if isinstance(vtype, tuple):
        _, et = vtype
        body = b"".join(encode_value(et, v) for v in value)
        return struct.pack("<I", et if not isinstance(et, tuple) else ARRAY) + struct.pack("<Q", len(value)) + body
    if vtype == STRING:
        return _s(value.encode("utf-8") if isinstance(value, str) else value)
    return struct.pack("<" + _FMT[vtype], value)


def encode_kv(key, vtype, value) -> bytes:
    t = ARRAY if isinstance(vtype, tuple) else vtype
    return _s(key.encode()) + struct.pack("<I", t) + encode_value(vtype, value)


def write_gguf(path, tensors, strings=None, u32=None, alignment=32, trailing=b"", gap_fill=None,
               offsets=None, version=3, end_pad=True, kv=None):
    """tensors: [(名前, ggml の型番号, 次元 (ne の順), データのバイト列)]。

    strings / u32: KV (キー → 値)。alignment が 32 以外なら general.alignment を書く。gap_fill: テンソル間の
    詰め物に使うバイト列 (既定は 0)。offsets: テンソルの offset を直接与える (重なり・はみ出しの試験用)。
    end_pad: 最後のテンソルのうしろを整列の単位まで詰めるか。trailing: そのうしろに足すバイト列。
    kv: そのほかの KV [(キー, 型, 値)] (型は ``encode_value`` の vtype)。"""
    kv_extra = list(kv or [])
    strings = dict(strings or {})
    u32 = dict(u32 or {})
    if alignment != 32:
        u32["general.alignment"] = alignment
    kv = b"".join(encode_kv(k, t, v) for k, t, v in kv_extra)
    for k, v in strings.items():
        kv += _s(k.encode()) + struct.pack("<I", 8) + _s(v.encode("utf-8"))
    for k, v in u32.items():
        kv += _s(k.encode()) + struct.pack("<I", 4) + struct.pack("<I", v)
    al = lambda x: (x + alignment - 1) // alignment * alignment  # noqa: E731
    offs, pos = [], 0
    for i, (_n, _t, _d, data) in enumerate(tensors):
        if offsets is not None:
            offs.append(offsets[i])
        else:
            offs.append(pos)
            pos = al(pos + len(data))
    ti = b""
    for (name, t, dims, _data), off in zip(tensors, offs):
        ti += _s(name.encode()) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        ti += struct.pack("<I", t) + struct.pack("<Q", off)
    head = b"GGUF" + struct.pack("<I", version) + struct.pack("<QQ", len(tensors), len(strings) + len(u32) + len(kv_extra))
    head += kv + ti
    ds = al(len(head))
    end = max((o + len(d[3]) for o, d in zip(offs, tensors)), default=0)
    total = ds + (al(end) if end_pad else end)
    buf = bytearray(head + b"\x00" * (total - len(head)))
    if gap_fill:
        for i in range(ds, total):
            buf[i] = gap_fill[(i - ds) % len(gap_fill)]
    for (_n, _t, _d, data), o in zip(tensors, offs):
        buf[ds + o: ds + o + len(data)] = data
    with open(path, "wb") as fh:
        fh.write(bytes(buf[:total]) + trailing)
    return {"data_start": ds, "expected_end": total}


def set_tensor_type(path, name, new_type):
    """書き出した GGUF のヘッダの、テンソル name の型番号を書き換える (未知の型の合成に使う)。"""
    with open(path, "r+b") as fh:
        buf = fh.read(1 << 20)
        key = _s(name.encode())
        i = buf.find(key)
        assert i > 0, name
        j = i + len(key)
        nd = struct.unpack_from("<I", buf, j)[0]
        j += 4 + 8 * nd
        fh.seek(j)
        fh.write(struct.pack("<I", new_type))


def f32_tensor(name, n, value=1.0):
    return (name, F32, [n], struct.pack("<f", value) * n)


TEMPLATE = ("{% for message in messages %}<|{{ message['role'] }}|>\n{{ message['content'] }}<|end|>\n"
            "{% endfor %}{% if add_generation_prompt %}<|assistant|>\n{% endif %}")


def simple(path, template=TEMPLATE, trailing=b"", **kw):
    """2 テンソル (20 バイトと 12 バイトの F32) と chat template を持つ GGUF。"""
    strings = {"general.architecture": "llama"}
    if template is not None:
        strings["tokenizer.chat_template"] = template
    strings.update(kw.pop("strings", {}))
    return write_gguf(path, [f32_tensor("a.weight", 5), f32_tensor("b.weight", 3, 2.0)], strings=strings,
                      trailing=trailing, **kw)
