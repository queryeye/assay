"""Assay 自身の pickle の走査の 3 つの補強 (外部スキャナなしでも危険と言えること) と、誤検知が増えないことの合成例。

- 壊れた・変則的な zip の中の pickle (zip のモジュールが読めない要素・開けない zip をローカルファイルヘッダから読み直す)
- 先頭に pickle の印が無い pickle (protocol 0。先頭が文字に見える)
- 危険の一覧に足した呼び出し先 (コードのコンパイル・プロセス起動など)
- zip 以外のアーカイブを「読まなかった」の一覧に載せること

危険な形の pickle はバイト列を手で組み立てて書き出し、走査するだけで、どこでも読み込まない (pickle.load を呼ばない)。
呼び出しの引数は無害な "id" / "echo" だけ。外部スキャナは使わない (external=False)。
"""
import io
import json
import struct
import zipfile
import zlib

from kbi.checks import files as F
from kbi.core import json_schema

# os.system("id") を呼ぶ protocol 2 の pickle (GLOBAL + REDUCE)
EVIL_P2 = b"\x80\x02cos\nsystem\nq\x00X\x02\x00\x00\x00idq\x01\x85q\x02Rq\x03."
# 先頭が文字に見える protocol 0 の pickle: 文字列を memo に入れて POP し、memo から取り出して STACK_GLOBAL で
# os.system を作り、("echo",) で呼ぶ (REDUCE)
TEXT_HEAD_EVIL = b"Vos\np0\n0Vsystem\np1\n0g0\ng1\n\x93(Vecho\ntR."
BENIGN_P2 = b"\x80\x02}q\x00X\x01\x00\x00\x00aq\x01K\x01s."      # {"a": 1}


def _run(d, **kw):
    rep = F.run_files(None, str(d), manifest_name=None, external=False, **kw)
    json_schema.validate_report(rep)
    return rep


def _f(rep, path):
    return {(f["level"], f["kind"]) for f in rep["results"]["findings"] if f["path"] == path}


def _detail(rep, path, kind):
    return [f["detail"] for f in rep["results"]["findings"] if f["path"] == path and f["kind"] == kind][0]


def _zip_bytes(name, data, compress=zipfile.ZIP_STORED):
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w", compression=compress) as z:
        z.writestr(name, data)
    return bytearray(bio.getvalue())


def _set_flags(b: bytearray, bits: int) -> bytearray:
    """ローカルファイルヘッダと中央ディレクトリの汎用フラグに bits を立てる (要素 1 つの zip)。"""
    lfh = b.find(b"PK\x03\x04")
    cdh = b.find(b"PK\x01\x02")
    struct.pack_into("<H", b, lfh + 6, struct.unpack_from("<H", b, lfh + 6)[0] | bits)
    struct.pack_into("<H", b, cdh + 8, struct.unpack_from("<H", b, cdh + 8)[0] | bits)
    return b


# --------------------------------------------------------------------------- A: 壊れた・変則的な zip

def test_zip_flag_variants_are_rescanned(tmp_path):
    """暗号化の印 (0x1)・圧縮パッチの印 (0x20)・強い暗号化の印 (0x40) で zip のモジュールが読めない要素を読み直す。"""
    cases = {"enc.zip": 0x1, "patched.zip": 0x20, "strong.zip": 0x40}
    for n, bits in cases.items():
        (tmp_path / n).write_bytes(bytes(_set_flags(_zip_bytes("model/config.pkl", EVIL_P2), bits)))
    (tmp_path / "deflated.pt").write_bytes(bytes(_set_flags(_zip_bytes("archive/data.pkl", EVIL_P2,
                                                                       zipfile.ZIP_DEFLATED), 0x20)))
    rep = _run(tmp_path)
    for n in list(cases) + ["deflated.pt"]:
        k = _f(rep, n)
        assert ("danger", "pickle_dangerous_global") in k, n
        assert ("warning", "zip_member_unreadable") in k, n          # 読めなかった事実は残す
        assert "os.system" in _detail(rep, n, "pickle_dangerous_global")["globals"]
        assert _detail(rep, n, "pickle_dangerous_global")["raw_zip_members"]
        um = _detail(rep, n, "zip_member_unreadable")["members"]
        assert [m["raw_scan"] for m in um] == ["pickle_scanned"], n
    pk = {r["path"]: r for r in rep["results"]["pickle"]}
    assert all(m.get("raw_fallback") for m in pk["enc.zip"]["members"])


def test_zip_name_mismatch_between_headers(tmp_path):
    """中央ディレクトリとローカルヘッダの名前が違う (zip のモジュールは BadZipFile) 要素も読み直す。"""
    b = _zip_bytes("data.pkl", EVIL_P2)
    lfh = b.find(b"PK\x03\x04")
    b[lfh + 30:lfh + 38] = b"datap.kl"                        # 同じ長さの別の名前
    (tmp_path / "m.zip").write_bytes(bytes(b))
    rep = _run(tmp_path)
    assert ("danger", "pickle_dangerous_global") in _f(rep, "m.zip")
    assert _detail(rep, "m.zip", "zip_member_unreadable")["members"][0]["error"] == "BadZipFile"


def test_unopenable_zip_is_walked_from_local_headers(tmp_path):
    """中央ディレクトリが無く zip のモジュールが開けない zip も、先頭のローカルヘッダからたどる。"""
    b = _zip_bytes("data.pkl", EVIL_P2)
    (tmp_path / "cut.zip").write_bytes(bytes(b[:b.find(b"PK\x01\x02")]))
    rep = _run(tmp_path)
    assert ("danger", "pickle_dangerous_global") in _f(rep, "cut.zip")
    r = {x["path"]: x for x in rep["results"]["pickle"]}["cut.zip"]
    assert r["container"] == "bad_zip" and r["raw_zip_members"] == ["data.pkl"]


def test_really_encrypted_member_stays_warning(tmp_path):
    """本当に暗号化された (中身が読めない) 要素は読み直しても pickle が見つからず、今までどおり warning だけ。"""
    b = _set_flags(_zip_bytes("test.txt", bytes(range(7, 250, 9)) * 3), 0x1)
    (tmp_path / "pw.zip").write_bytes(bytes(b))
    rep = _run(tmp_path)
    k = _f(rep, "pw.zip")
    assert not any(lvl == "danger" for lvl, _ in k)
    assert ("warning", "zip_member_unreadable") in k
    assert _detail(rep, "pw.zip", "zip_member_unreadable")["members"][0]["raw_scan"] == "no_pickle_found"


def test_regular_zip_unchanged(tmp_path):
    (tmp_path / "ok.pt").write_bytes(bytes(_zip_bytes("archive/data.pkl", BENIGN_P2, zipfile.ZIP_DEFLATED)))
    rep = _run(tmp_path)
    assert _f(rep, "ok.pt") == {("notice", "pickle_file")}
    r = {x["path"]: x for x in rep["results"]["pickle"]}["ok.pt"]
    assert "raw_zip_members" not in r and not r["unreadable_members"]


def test_raw_read_is_bounded(tmp_path):
    """伸長は要素ごとの上限と読み直しの合計の上限で止まる (伸長爆弾の対策)。ファイルには書き出さない。"""
    big = zlib.compress(b"\x00" * (32 << 20))[2:-4]            # 32 MiB の 0 を deflate (生の deflate の列)
    name = b"data.pkl"
    lfh = struct.pack("<IHHHHHIIIHH", 0x04034b50, 20, 0x20, 8, 0, 0, 0, len(big), 32 << 20, len(name), 0)
    p = tmp_path / "bomb.zip"
    p.write_bytes(lfh + name + big)
    budget = [1 << 20]
    with open(p, "rb") as fh:
        r = F._raw_member_bytes(fh, p.stat().st_size, 0, None, 1 << 20, budget)
    assert r["status"] == "read" and r["too_large"] and len(r["data"]) == 1 << 20
    assert budget == [0]
    with open(p, "rb") as fh:
        assert F._raw_member_bytes(fh, p.stat().st_size, 0, None, 1 << 20, budget)["status"] == "budget_exhausted"
    rep = _run(tmp_path, max_pickle_bytes=1 << 20)             # フォルダの走査も落ちない
    assert not any(lvl == "danger" for lvl, _ in _f(rep, "bomb.zip"))


# --------------------------------------------------------------------------- B: 先頭に pickle の印が無い pickle

def test_text_head_pickle_with_call_is_danger(tmp_path):
    (tmp_path / "t.pkl").write_bytes(TEXT_HEAD_EVIL)
    (tmp_path / "u.bin").write_bytes(TEXT_HEAD_EVIL + b"\xff\xfe junk")       # STOP の後に読めない残り
    (tmp_path / "v.pt").write_bytes(TEXT_HEAD_EVIL[:-1] + b"\xff")            # 呼び出しの後で読めなくなる
    rep = _run(tmp_path)
    for p in ("t.pkl", "u.bin", "v.pt"):
        k = _f(rep, p)
        assert ("danger", "pickle_dangerous_global") in k, p
        assert not any(kind == "pickle_extension_unknown_format" for _, kind in k), p
        d = _detail(rep, p, "pickle_dangerous_global")
        assert d["called_globals"] == ["os.system"] and d["head_kind"] in ("text", "unknown")
    assert ("warning", "pickle_scan_incomplete") in _f(rep, "u.bin")
    assert ("warning", "pickle_scan_incomplete") in _f(rep, "v.pt")


def test_text_files_with_pickle_extension_stay_unknown_format(tmp_path):
    """ただのテキスト (チェックサムの一覧・ライセンス文・JSON) は pickle の命令として読んでも danger にしない。"""
    texts = {
        "sums.bin": b"cf59f3ab  chat_template.jinja\nf010e321  config.json\ncos\nsin\n",
        "license.pt": b"Licensed under the Apache License, Version 2.0 (the \"License\");\n"
                      b"you may not use this file except in compliance with the License.\n",
        "cfg.bin": json.dumps({"architectures": ["X"], "os": "system", "eval": True}).encode(),
        # 危険な大域名を参照するが呼び出さない (GLOBAL のあと STOP)
        "ref_only.pkl": b"N0cos\nsystem\n.",
        # 危険の分類のモジュールだが、名前が Python の名前として成り立たない形を呼ぶ (テキストの読み違いの形)
        "bad_name.pkl": b"N0cos\nsystem now\nNR.",
    }
    for n, b in texts.items():
        (tmp_path / n).write_bytes(b)
    rep = _run(tmp_path)
    for n in texts:
        k = _f(rep, n)
        assert not any(lvl == "danger" for lvl, _ in k), (n, k)
        assert ("warning", "pickle_extension_unknown_format") in k, n
    fmt = rep["results"]["coverage_gaps"]["reasons"]["format_not_inspected"]
    assert {i["path"] for i in fmt["items"]} >= set(texts)


def test_called_globals_tracking():
    def called(b):
        return F.scan_pickle_bytes(b, track_calls=True)["called_globals"]
    assert called(EVIL_P2) == ["os.system"]
    assert called(TEXT_HEAD_EVIL) == ["os.system"]
    assert called(b"(cos\nsystem\nVid\no.") == ["os.system"]                  # OBJ
    assert called(b"(Vid\nios\nsystem\n.") == ["os.system"]                   # INST
    assert called(b"\x80\x02cos\nsystem\n)\x81.") == ["os.system"]            # NEWOBJ
    assert called(b"\x80\x02cos\nsystem\nN\x85.") == []                       # 積むだけ (呼び出しなし)
    assert called(b"\x80\x02cos\nsystem\nq\x00N\x85q\x01cbuiltins\nlist\n)R.") == ["builtins.list"]
    # 既定 (track_calls なし) は結果の形を変えない
    assert "called_globals" not in F.scan_pickle_bytes(EVIL_P2)


# --------------------------------------------------------------------------- C: 危険の一覧に足した呼び出し先

def test_added_dangerous_modules():
    for mod, name in (("torch._inductor.codecache", "compile_file"), ("torch._inductor.codecache", "PyCodeCache"),
                      ("torch._inductor.cpp_builder", "CppBuilder"), ("_ctypes", "dlopen"),
                      ("py_compile", "compile"), ("compileall", "compile_dir"), ("_socket", "socket"),
                      ("concurrent.futures", "ProcessPoolExecutor"), ("shelve", "open"),
                      ("torch.multiprocessing", "spawn"), ("torch.multiprocessing.spawn", "start_processes"),
                      ("torch.distributed.rpc", "rpc_sync"), ("numpy.ctypeslib", "load_library")):
        assert F._classify_global(mod, name) == "dangerous", (mod, name)


def test_regular_model_globals_unchanged():
    for mod, name in (("torch._utils", "_rebuild_tensor_v2"), ("collections", "OrderedDict"),
                      ("torch", "BFloat16Storage"), ("numpy.core.multiarray", "_reconstruct")):
        assert F._classify_global(mod, name) == "safe", (mod, name)
    for mod, name in (("torch.distributed.tensor.placement_types", "Shard"), ("torch.multiprocessing.reductions",
                                                                              "rebuild_tensor"),
                      ("transformers.training_args", "TrainingArguments"), ("torch._inductor.config", "x"),
                      ("sitecustom", "X"), ("concurrently", "x")):
        assert F._classify_global(mod, name) == "unknown", (mod, name)


def test_compile_file_pickle_is_danger_without_external(tmp_path):
    b = (b"\x80\x02ctorch._inductor.codecache\ncompile_file\nq\x00X\x02\x00\x00\x00idq\x01\x85q\x02Rq\x03.")
    (tmp_path / "c.pkl").write_bytes(b)
    (tmp_path / "u.pkl").write_bytes(b"\x80\x02ctransformers.training_args\nTrainingArguments\n)\x81.")
    rep = _run(tmp_path)
    assert ("danger", "pickle_dangerous_global") in _f(rep, "c.pkl")
    assert _f(rep, "u.pkl") == {("warning", "pickle_unknown_global")}


# --------------------------------------------------------------------------- D: zip 以外のアーカイブ

def test_non_zip_archive_listed_as_not_inspected(tmp_path):
    (tmp_path / "w.7z").write_bytes(b"7z\xbc\xaf\x27\x1c" + bytes(64))
    (tmp_path / "x.tar.gz").write_bytes(b"\x1f\x8b\x08\x00" + bytes(40))
    (tmp_path / "ok.zip").write_bytes(bytes(_zip_bytes("readme.txt", b"hello\n")))
    rep = _run(tmp_path)
    assert ("warning", "bundled_executable_or_archive") in _f(rep, "w.7z")
    fmt = rep["results"]["coverage_gaps"]["reasons"]["format_not_inspected"]
    got = {(i["path"], i["source"]) for i in fmt["items"]}
    assert ("w.7z", "bundled_executable_or_archive") in got
    assert ("x.tar.gz", "bundled_executable_or_archive") in got
    assert not any(p == "ok.zip" for p, _ in got)                   # zip は Assay が開く
    assert "bundled_executable_or_archive" in fmt["guide"]["by_source"]


# --------------------------------------------------------------------------- E: 上限 (--max-pickle-bytes) の境目

def test_zip_member_cap_boundary(tmp_path):
    """要素の大きさちょうどの上限なら切り詰めない、1 バイト少なければ切り詰める (無圧縮・deflate とも)。"""
    n = len(BENIGN_P2)
    for comp in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        p = tmp_path / f"m{comp}.pt"
        p.write_bytes(bytes(_zip_bytes("archive/data.pkl", BENIGN_P2, comp)))
        for cap, cut in ((n + 1, False), (n, False), (n - 1, True), (1, True)):
            r = F.scan_pickle_file(str(p), cap)
            m = r["members"][0]
            assert m["truncated"] is cut and ("scan_truncated" in r["issues"]) is cut, (comp, cap)
            assert not r["unreadable_members"]
    d = tmp_path / "rep"
    d.mkdir()
    (d / "m.pt").write_bytes(bytes(_zip_bytes("archive/data.pkl", BENIGN_P2)))
    for cap, cut in ((n, False), (n - 1, True)):
        rep = _run(d, max_pickle_bytes=cap)
        gaps = rep["results"]["coverage_gaps"]["reasons"].get("scan_truncated", {"items": []})["items"]
        assert any(i["path"] == "m.pt" for i in gaps) is cut


def test_torch_storage_member_read_head_only(tmp_path):
    """torch の重みの本体 (data/<数字>) は先頭だけを持ち、残りは読み捨てる。上限を超えたかは前と同じに決まる。"""
    w = b"\x80\x02" + bytes(5000)                                # 先頭が pickle に見える重み
    bio = io.BytesIO()
    with zipfile.ZipFile(bio, "w") as z:
        z.writestr("archive/data.pkl", BENIGN_P2)
        z.writestr("archive/data/0", w)
    p = tmp_path / "w.pt"
    p.write_bytes(bio.getvalue())
    with zipfile.ZipFile(p) as z:
        info = z.getinfo("archive/data/0")
        for cap, cut in ((len(w), False), (len(w) - 1, True), (10, True)):
            b, too_large = F._read_zip_member(z, info, cap, True)
            assert b == w[:min(64, cap)] and too_large is cut
        b, too_large = F._read_zip_member(z, z.getinfo("archive/data.pkl"), 1 << 20, False)
        assert b == BENIGN_P2 and not too_large
    r = F.scan_pickle_file(str(p), 1 << 20)
    assert [m["member"] for m in r["members"]] == ["archive/data.pkl"]


def test_member_needs_body_matches_scan_member():
    """先頭だけで足りると判定したメンバは、先頭だけでも全部でも ``_scan_member`` の結果が同じ。"""
    inner = bytes(_zip_bytes("x.pkl", BENIGN_P2))
    bodies = [BENIGN_P2 + bytes(100), bytes(200), inner, b"hello" * 40, b"\x93NUMPY" + bytes(100), b""]
    names = ["a/data.pkl", "a/data/0", "a/data", "w.bin", "x.npy", "t.txt"]
    for fn in names:
        for body in bodies:
            for storage in (False, True):
                if not F._member_needs_body(fn, body[:64], storage):
                    assert F._scan_member(fn, body[:64], False, storage) == F._scan_member(fn, body, False, storage)


def test_raw_member_cap_boundary(tmp_path):
    """読み直し (ローカルファイルヘッダから) も、大きさちょうどの上限なら切り詰めない。"""
    data = bytes(range(256)) * 4
    for meth, payload in ((0, data), (8, zlib.compress(data)[2:-4])):
        name = b"data.pkl"
        lfh = struct.pack("<IHHHHHIIIHH", 0x04034b50, 20, 0, meth, 0, 0, 0, len(payload), len(data), len(name), 0)
        p = tmp_path / f"r{meth}.zip"
        p.write_bytes(lfh + name + payload)
        for cap, cut in ((len(data) + 1, False), (len(data), False), (len(data) - 1, True)):
            budget = [cap]
            with open(p, "rb") as fh:
                r = F._raw_member_bytes(fh, p.stat().st_size, 0, None, cap, budget)
            assert r["status"] == "read" and r["too_large"] is cut, (meth, cap)
            assert r["data"] == data[:cap] and budget == [cap - min(cap, len(data))]


def test_raw_pickle_file_cap_boundary(tmp_path):
    p = tmp_path / "r.pkl"
    p.write_bytes(BENIGN_P2)
    n = len(BENIGN_P2)
    for cap, cut in ((n, False), (n - 1, True)):
        r = F.scan_pickle_file(str(p), cap)
        assert r["truncated"] is cut and ("truncated_scan_bytes" in r) is cut
        assert ("scan_truncated" in r["issues"]) is cut
