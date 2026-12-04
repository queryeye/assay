"""公開用の文書の英語版と日本語版の食い違いを防ぐテスト (2026-12-02)。

README・チュートリアル・所見の一覧は、英語版 (``README.md``・``docs/tutorial.md``・``docs/findings.md``) と日本語版
(``*.ja.md``) を 1 対 1 で対応させる。訳の中身までは確かめられないので、形が揃っていることを確かめる。

- 見出しの数と階層の並び (``#`` の数の列) が同じ。
- コードブロック (```) の数と、それぞれの言語の指定が同じ。
- バッククォートで囲んだ理由コード (``xxx_yyy`` の形) の集合が同じ。
- 冒頭の相互リンク (English | 日本語) がある。

原稿が ``public/`` にある開発用のリポジトリ (``public/README.md`` と ``public/README.ja.md``) でも、切り出した公開側
(``README.md`` と ``README.ja.md`` が直下) でも動く。どちらも無ければ飛ばす。
"""
import os
import re

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = (("README.md", "README.ja.md"), ("docs/tutorial.md", "docs/tutorial.ja.md"),
         ("docs/findings.md", "docs/findings.ja.md"))
FENCE = re.compile(r"^(\s*)```(.*)$")
CODE = re.compile(r"`([^`\n]+)`")
REASON = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+")


def _bases() -> list:
    """2 言語の文書が置かれているフォルダ (開発用のリポジトリの原稿 public/ と、公開側の根)。"""
    out = []
    for d in (os.path.join(ROOT, "public"), ROOT):
        if os.path.exists(os.path.join(d, "README.ja.md")):
            out.append(d)
    return out


def _pairs() -> list:
    out = []
    for d in _bases():
        for en, ja in PAIRS:
            out.append((os.path.join(d, *en.split("/")), os.path.join(d, *ja.split("/"))))
    return out


def parse(text: str) -> dict:
    """見出しの階層の列、コードブロックの言語の列、コードブロックの外のインラインコードの理由コードの集合。"""
    heads, blocks, codes = [], [], set()
    in_code = False
    for line in text.split("\n"):
        m = FENCE.match(line)
        if m:
            if not in_code:
                blocks.append(m.group(2).strip())
            in_code = not in_code
            continue
        if in_code:
            continue
        h = re.match(r"^(#{1,6}) \S", line)
        if h:
            heads.append(len(h.group(1)))
        codes.update(c for c in CODE.findall(line) if REASON.fullmatch(c))
    assert not in_code, "閉じていないコードブロック"
    return {"heads": heads, "blocks": blocks, "codes": codes}


def _read(p: str) -> str:
    with open(p, encoding="utf-8") as fh:
        return fh.read()


needs_docs = pytest.mark.skipif(not _bases(), reason="2 言語の公開用の文書が無い")


@needs_docs
@pytest.mark.parametrize("en,ja", _pairs(), ids=lambda p: os.path.relpath(p, ROOT))
def test_pair_has_same_shape(en, ja):
    assert os.path.exists(en) and os.path.exists(ja), (en, ja)
    a, b = parse(_read(en)), parse(_read(ja))
    assert a["heads"] == b["heads"], "見出しの数か階層の並びが違う"
    assert a["blocks"] == b["blocks"], "コードブロックの数か言語の指定が違う"
    assert a["codes"] == b["codes"], {"英語版だけ": sorted(a["codes"] - b["codes"]),
                                      "日本語版だけ": sorted(b["codes"] - a["codes"])}
    assert a["heads"] and a["heads"][0] == 1


@needs_docs
@pytest.mark.parametrize("en,ja", _pairs(), ids=lambda p: os.path.relpath(p, ROOT))
def test_pair_links_each_other(en, ja):
    ten, tja = _read(en), _read(ja)
    n_en, n_ja = os.path.basename(en), os.path.basename(ja)
    head_en, head_ja = "\n".join(ten.split("\n")[:5]), "\n".join(tja.split("\n")[:5])
    assert f"**English** | [日本語]({n_ja})" in head_en, en
    assert f"[English]({n_en}) | **日本語**" in head_ja, ja


@needs_docs
def test_english_docs_link_english_and_japanese_docs_link_japanese():
    """英語版からは英語版へ、日本語版からは日本語版へリンクする (相互リンクの行を除く)。"""
    link = re.compile(r"\]\(([^)#]+\.md)(?:#[^)]*)?\)")
    for en, ja in _pairs():
        for p, want_ja in ((en, False), (ja, True)):
            lines = _read(p).split("\n")[5:]
            for target in link.findall("\n".join(lines)):
                assert target.endswith(".ja.md") == want_ja, (p, target)


def test_parse_ignores_code_blocks():
    r = parse("# A\n\n```sh\n# not a heading `x_y`\n```\n\n## B `a_b` `c`\n```json\n{}\n```\n")
    assert r == {"heads": [1, 2], "blocks": ["sh", "json"], "codes": {"a_b"}}
