"""文書の英語版と日本語版の食い違いを防ぐテスト。

README・チュートリアル・所見の一覧は、英語版 (``README.md``・``docs/tutorial.md``・``docs/findings.md``) と日本語版
(``*.ja.md``) を 1 対 1 で対応させる。訳の中身までは確かめられないので、形が揃っていることを確かめる。

- 見出しの数と階層の並び (``#`` の数の列) が同じ。
- コードブロック (```) の数と、それぞれの言語の指定が同じ。
- バッククォートで囲んだ理由コード (``xxx_yyy`` の形) の集合が同じ。
- 冒頭の相互リンク (English | 日本語) がある。

文書はリポジトリの根 (``README.md`` と ``README.ja.md`` が直下にあるフォルダ) から探す。根に ``README.ja.md`` が無ければ、
文書を読むテストは飛ばす。
"""
import hashlib
import json
import os
import re

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAIRS = (("README.md", "README.ja.md"), ("docs/tutorial.md", "docs/tutorial.ja.md"),
         ("docs/findings.md", "docs/findings.ja.md"), ("docs/for-llm-agents.md", "docs/for-llm-agents.ja.md"),
         ("docs/evaluation.md", "docs/evaluation.ja.md"))
FENCE = re.compile(r"^(\s*)```(.*)$")
CODE = re.compile(r"`([^`\n]+)`")
REASON = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)+")
# 2 言語の文書 (README・docs・NOTICE・CHANGELOG.md・pyproject.toml) を置くフォルダ
DOCS = ROOT


def _bases() -> list:
    """2 言語の文書が置かれているフォルダ (README.ja.md があるときだけ DOCS)。"""
    return [DOCS] if os.path.exists(os.path.join(DOCS, "README.ja.md")) else []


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
    assert not in_code, "unclosed code block"
    return {"heads": heads, "blocks": blocks, "codes": codes}


def _read(p: str) -> str:
    with open(p, encoding="utf-8") as fh:
        return fh.read()


needs_docs = pytest.mark.skipif(not _bases(), reason="the English and Japanese documents are not at the repository root")


@needs_docs
@pytest.mark.parametrize("en,ja", _pairs(), ids=lambda p: os.path.relpath(p, ROOT))
def test_pair_has_same_shape(en, ja):
    assert os.path.exists(en) and os.path.exists(ja), (en, ja)
    a, b = parse(_read(en)), parse(_read(ja))
    assert a["heads"] == b["heads"], "the number or levels of headings differ"
    assert a["blocks"] == b["blocks"], "the number or languages of code blocks differ"
    assert a["codes"] == b["codes"], {"only in English": sorted(a["codes"] - b["codes"]),
                                      "only in Japanese": sorted(b["codes"] - a["codes"])}
    assert a["heads"] and a["heads"][0] == 1


@needs_docs
@pytest.mark.parametrize("en,ja", _pairs(), ids=lambda p: os.path.relpath(p, ROOT))
def test_pair_links_each_other(en, ja):
    ten, tja = _read(en), _read(ja)
    n_en, n_ja = os.path.basename(en), os.path.basename(ja)
    head_en, head_ja = "\n".join(ten.split("\n")[:5]), "\n".join(tja.split("\n")[:5])
    assert f"**English** | [日本語]({n_ja})" in head_en, en
    assert f"[English]({n_en}) | **日本語**" in head_ja, ja


# 英語だけの文書 (日本語版を作らない)。日本語版からも英語版へリンクする
ENGLISH_ONLY = ("CHANGELOG.md", "AGENTS.md")


@needs_docs
def test_english_docs_link_english_and_japanese_docs_link_japanese():
    """英語版からは英語版へ、日本語版からは日本語版へリンクする (相互リンクの行と、英語だけの文書を除く)。"""
    link = re.compile(r"\]\(([^)#]+\.md)(?:#[^)]*)?\)")
    for en, ja in _pairs():
        for p, want_ja in ((en, False), (ja, True)):
            lines = _read(p).split("\n")[5:]
            for target in link.findall("\n".join(lines)):
                if want_ja and target in ENGLISH_ONLY:
                    continue
                assert target.endswith(".ja.md") == want_ja, (p, target)


@needs_docs
def test_changelog_and_version():
    """CHANGELOG.md は英語だけ (日本語版は無い)。README の英語版と日本語版の両方からリンクし、日本語版のリンクには
    英語だけと書く。最初の版の項がパッケージの版 (kbi.__version__ と pyproject.toml の version) と同じ。"""
    import kbi
    for d in _bases():
        p = os.path.join(d, "CHANGELOG.md")
        assert os.path.isfile(p) and not os.path.exists(os.path.join(d, "CHANGELOG.ja.md")), d
        txt = _read(p)
        assert not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", txt), p
        first = re.search(r"^## (\S+) \((\d{4}-\d{2}-\d{2})\)$", txt, re.M)
        assert first and first.group(1) == kbi.__version__, p
        assert "](CHANGELOG.md)" in _read(os.path.join(d, "README.md"))
        ja = _read(os.path.join(d, "README.ja.md"))
        assert "[CHANGELOG.md](CHANGELOG.md) (英語のみ" in ja
        m = re.search(r'^version = "([^"]+)"$', _read(os.path.join(d, "pyproject.toml")), re.M)
        assert m and m.group(1) == kbi.__version__, d


def test_parse_ignores_code_blocks():
    r = parse("# A\n\n```sh\n# not a heading `x_y`\n```\n\n## B `a_b` `c`\n```json\n{}\n```\n")
    assert r == {"heads": [1, 2], "blocks": ["sh", "json"], "codes": {"a_b"}}


# README の EXL3 の節の要の文 (消えたら落ちる)。英語版と日本語版で同じ内容。折り返しの位置に依らないよう、空白を
# すべて除いて比べる。(文, 文の頭から始まるか): True のものは、直前が文の区切り (句点・閉じ括弧・項目の頭・強調の印など)
# であることも確かめる (「… という書き方は誤り」のように否定の文脈に置かれたら落ちる)
EXL3_KEY = {
    "README.md": (
        ("## EXL3 in `assay quant static`", True),
        ("as numbers only and never as a pass", False),
        ("**Even with a declaration, the verdict for an input with EXL3 is at most `not_judged`; it is never `pass`.**",
         True),
        ("Without a declaration it is `not_judged`.", True),
        ("the verdict is `fail` when one of them is exceeded.", False),
        ("make the verdict `fail` under the fail-side defaults.", False),
        ("**a single such module keeps the verdict at `not_judged`**", False),
        ("a module whose reconstructed values are not finite (`nonfinite`) also fails the rule `quant_side_finite`",
         False),
        ("with `max_tensor_rel_error` written per type, a tensor of a type that is not listed fails;", False),
        ("In every one of these cases these rules check nothing about the EXL3 weights.", True),
        ("With a declaration and no failing rule, a partial run with `--names` gives `partial` instead of "
         "`not_judged`; without a declaration it stays `not_judged`.", True),
        ("The limits are written in the `quantstatic` section of the declaration file;", True),
        ("With this example too, the verdict is at most `not_judged`.", True),
        ("**The expert bundle rule assumes that gate and up are the two halves of gate_up_proj (gate first, not "
         "interleaved) and that no scale is folded into the stored experts.**", True),
        ("with stored experts scaled by 1/d it is about |1/d − 1| (0.5 for d = 2,", False),
        ("Weights that are not those of the full-precision side show the same kind of values (smaller ones when only "
         "a part of the weights differs), and the files do not tell which.", True),
        ("(0.9 is a mark for the record, not a pass or fail threshold).", False),
        ("**A relative error below 0.9 shows neither that the assumption holds nor that the weights are those of the "
         "full-precision side**", True),
        ("An output layer with a prefix is not matched.", True),
        ("and the reconstructed weights agreed with it within float32 rounding.", False),
        ("**It has not been checked on a real file with 3INST linear layers**", True),
        ("**Embedding tables with a K other than 6, or with a number of columns that is not a multiple of 256 "
         "(padded columns), have not been checked on real files.**", True),
        ("between the two versions the torch decoder is the same,", False),
        ("The decoding has not been compared with the GPU decoder of exllamav3.", True),
        ("The two reported spectral ratios can still differ, in two ways: through the padded columns", True),
        ("and through the error of the iterative estimate used for large matrices.", False),
        ("On the real table checked, with no padded columns, the two ratios differed in the third decimal place.",
         True),
        ("It is one number and applies to every compared quantized tensor of the input; it cannot be written per type "
         "or per tensor.", True),
        ("a higher value is counted as a vacuous rule, but it is still applied as a limit and tensors above it fail.",
         False),
        ("fail this rule as not evaluable.", False),
        ("A low-rank change whose largest singular value is below the noise level is not visible in this ratio, and "
         "the lower K is, the higher that level.", True),
        ("A section with a name that this version does not know is rejected as an unknown key", True),
        ("| exllamav3 (Turboderp, MIT, https://github.com/turboderp-org/exllamav3) |", True),
        ("The gguf-py, exllamav3 and NVFP4 rows are not conceptual references only", True),
    ),
    "README.ja.md": (
        ("## `assay quant static` での EXL3", True),
        ("フル精度の重みとの差を数値だけで報告し、pass にはならず", False),
        ("**宣言があっても、EXL3 を含む入力の verdict は `not_judged` までで、`pass` にはならない。**", True),
        ("宣言が無ければ `not_judged`。", True),
        ("どれかを超えれば `fail`。", False),
        ("fail 側の既定では verdict を `fail` にする。", False),
        ("**そのようなモジュールが 1 本でもあれば verdict は `not_judged` にとどまる。**", False),
        ("復元した値が有限でないモジュール (`nonfinite`) は、`allow_unsupported` を true にしても規則 `quant_side_finite` で"
         " fail になる", False),
        ("`max_tensor_rel_error` を型ごとに書くと、書いていない型のテンソルは fail。", True),
        ("どの場合も、これらの規則は EXL3 の重みについて何も確かめていない。", True),
        ("宣言があってどの規則も fail にならなければ、`--names` で部分実行すると `not_judged` ではなく `partial` になる。"
         "宣言が無ければ `not_judged` のまま。", True),
        ("上限は宣言ファイルの `quantstatic` の節に書く。", True),
        ("この例でも、verdict は `not_judged` まで。", True),
        ("**エキスパートの束の規則は、gate と up が gate_up_proj の半分ずつ (gate が先、交互でない) で、格納された"
         "エキスパートにスケールが畳み込まれていないことを前提にする。**", True),
        ("格納されたエキスパートが 1/d 倍されていれば約 |1/d − 1| (d = 2 で 0.5、", False),
        ("重みがフル精度側のものでない場合も同じような値になり (重みの一部だけが違えばもっと小さい)、どちらなのかはファイルからは"
         "区別できない。", True),
        ("(0.9 は記録のための目安で、合否のしきい値ではない)", False),
        ("**相対誤差が 0.9 未満であることは、前提が合っていることも、重みがフル精度側のものであることも示さない。**", True),
        ("接頭辞つきの出力層は対応づけない。", True),
        ("復元した重みは float32 の丸めの範囲で一致した。", False),
        ("**3INST の線形層を持つ実際のファイルでは確かめていない**", True),
        ("**K が 6 以外の埋め込みの表と、列の数が 256 の倍数でない (列を詰めた) 埋め込みの表は、実際のファイルでは確かめて"
         "いない。**", True),
        ("2 つの版で torch の復号は同じで、", False),
        ("exllamav3 の GPU の復号とは比べていない。", True),
        ("それでも報告される 2 つのスペクトル比は、2 つの理由で違いうる: 詰めた列のぶん", True),
        ("大きい行列で使う反復の推定の誤差のぶん。", False),
        ("確かめた実際の表 (詰めた列なし) では、2 つの比は小数第 3 位で違った。", True),
        ("この規則は 1 つの数で、入力の比べた量子化テンソルのすべてに当たる。型やテンソルごとには書けない。", True),
        ("それより大きい値は空疎な規則として数えられるが、上限としては当たり、それを超えるテンソルは fail になる。", False),
        ("この規則で「評価できない」の fail になる。", False),
        ("最大の特異値が雑音の水準より小さい低ランクの変更はこの比には現れず、K が小さいほどその水準は高い。", True),
        ("この版が知らない名前の節は未知のキーとして拒否する", True),
        ("| exllamav3 (Turboderp、MIT、https://github.com/turboderp-org/exllamav3) |", True),
        ("gguf-py・exllamav3・NVFP4 の行は概念の参照だけではなく", True),
    ),
}
EXL3_HEAD = {"README.md": "## EXL3 in `assay quant static`", "README.ja.md": "## `assay quant static` での EXL3"}
# 文の頭の直前に来てよい文字 (空白を除いたあと)
SENTENCE_START = set(".。)）-*|>`」")
# EXL3 の節に書いてはいけない言い方 (空白を除いて比べる)。pass になると読める文
EXL3_FORBIDDEN = {
    "README.md": ("EXL3canpass", "EXL3maypass", "itis`pass`.", "canbe`pass`", "Withoutadeclarationitis`pass`",
                  "reconstructedweightsmatch", "differonlythroughthepaddedcolumns"),
    "README.ja.md": ("`pass`になる", "`pass`になりうる", "宣言が無ければ`pass`", "復元した重みはビット単位",
                     "詰めた列のぶんだけ違う"),
}


def _squash(t: str) -> str:
    return re.sub(r"\s+", "", t)


def _flat(t: str) -> str:
    return re.sub(r"\s+", " ", t)


def _exl3_section(text: str, name: str) -> str:
    """README の EXL3 の節 (見出しから次の ## の見出しの手前まで)。"""
    a = text.index(EXL3_HEAD[name])
    b = text.find("\n## ", a + 1)
    return text[a:b if b >= 0 else len(text)]


def _readmes():
    for d in _bases():
        for name in EXL3_KEY:
            p = os.path.join(d, name)
            yield p, name, _read(p)


@needs_docs
def test_readme_keeps_the_exl3_statements():
    """README の EXL3 の節と関係する文: pass にならないこと、宣言が無ければ not_judged、上限を超えれば fail、比べなかった
    モジュールは既定で fail・許せば 1 本でも判定なし、許しても fail になる場合、部分実行、宣言の節の名前、束の前提と
    その読み方 (|1/d − 1|、0.9 未満は何も示さない)、3INST を実物で確かめていないこと、スペクトル比の規則の形と限界、
    出自の表の exllamav3 の行。文の頭から始まる文は、否定の文脈に置かれていないことも確かめる。"""
    for p, name, text in _readmes():
        txt = _squash(text)
        for k, whole in EXL3_KEY[name]:
            sk = _squash(k)
            i = txt.find(sk)
            assert i >= 0, (p, k)
            if whole:
                assert i == 0 or txt[i - 1] in SENTENCE_START, (p, k, txt[max(0, i - 40):i])
        sec = _squash(_exl3_section(text, name))
        for bad in EXL3_FORBIDDEN[name]:
            assert bad not in sec, (p, bad)


@needs_docs
def test_readme_exl3_assumption_texts_match_the_code():
    """README の束の前提の読み方と、検査が行と画面に書く文 (exl3 の BUNDLE_ASSUMPTION・DERIVED_LARGE_REL_ERROR_MEANING・
    NO_PASS_CRITERION) が同じ事実を言う: 前提の中身、ファイルからは区別できない、倍率 d の畳み込みで |1/d - 1|、目安の
    値 (コードの定数) を下回っても何も示さない、verdict は not_judged まで。"""
    from kbi.checks.quantformats import exl3
    assert exl3.BUNDLE_ASSUMPTION.startswith(
        "gate and up are the two halves of gate_up_proj (gate first, not interleaved) and no scale is folded into the "
        "stored experts;")
    for t in (exl3.BUNDLE_ASSUMPTION, exl3.DERIVED_LARGE_REL_ERROR_MEANING):
        assert "the files do not tell which" in t and "|1/d - 1|" in t and "(0.5 for d = 2" in t
        assert "about 1 or more" in t
    mark = f"{exl3.DERIVED_LARGE_REL_ERROR:g}"
    assert f"below {mark} shows neither that the layout holds nor that the weights are those of the full-precision " \
           "side" in exl3.DERIVED_LARGE_REL_ERROR_MEANING
    assert "the verdict is at most not_judged" in exl3.NO_PASS_CRITERION


@needs_docs
def test_readme_exl3_numbers_match_the_code():
    """README の数 (K の範囲、半端な K、記録の目安 0.9、スペクトル比の妥当範囲、相対誤差の空疎の境) が、コードの値と
    同じ。"""
    from kbi.checks.quantformats import exl3
    from kbi.core import declare
    from kbi.core.declare_sections import QUANTSTATIC_SPEC
    ks = {exl3.k_of_width(w) for w in range(1, 16 * 32)} - {None}
    ints = sorted(int(k) for k in ks if k == int(k))
    halves = sorted(k for k in ks if k != int(k))
    assert halves == sorted(exl3.HALF_K) and ints == list(range(ints[0], ints[-1] + 1))
    mark = f"{exl3.DERIVED_LARGE_REL_ERROR:g}"
    sp_kind, sp_hi = declare.PLAUSIBLE["quantstatic.spectral_ratio_max"]
    rel_kind, rel_hi = declare.PLAUSIBLE["quantstatic.max_tensor_rel_error"]
    assert sp_kind == "le" and rel_kind == "lt"
    # スペクトル比の規則は 1 つの数だけ (型ごとに書けない)。相対誤差は数か型ごと
    assert QUANTSTATIC_SPEC["spectral_ratio_max"] == "num"
    assert QUANTSTATIC_SPEC["max_tensor_rel_error"] == "num_or_type"
    pats = {
        "README.md": {
            "k": r"The bits per weight K is an integer from (\d+) to (\d+) for all three codebooks, and ([\d.]+), "
                 r"([\d.]+) or ([\d.]+) for mul1 only\.",
            "mark": (r"with a relative error of ([\d.]+) or more are counted in `results\.exl3\.derived_rel_error_large`",
                     r"\(([\d.]+) is a mark for the record, not a pass or fail threshold\)",
                     r"\*\*A relative error below ([\d.]+) shows neither"),
            "sp": (r"The plausible range of `spectral_ratio_max` \(up to ([\d.]+)\)",
                   r"On such files a limit of ([\d.]+) or less can make the verdict `fail`\."),
            "rel": r"A limit of ([\d.]+) or more is counted as a vacuous rule\.",
        },
        "README.ja.md": {
            "k": r"1 要素あたりのビット数 K は、3 つの符号帳とも (\d+)〜(\d+) の整数と、mul1 だけ ([\d.]+)・([\d.]+)・"
                 r"([\d.]+)。",
            "mark": (r"相対誤差が ([\d.]+) 以上のものの本数を `results\.exl3\.derived_rel_error_large`",
                     r"\(([\d.]+) は記録のための目安で、合否のしきい値ではない\)",
                     r"\*\*相対誤差が ([\d.]+) 未満であることは"),
            "sp": (r"`spectral_ratio_max` の妥当範囲 \(([\d.]+) まで\)",
                   r"([\d.]+) 以下の上限で verdict が `fail` になりうる"),
            "rel": r"([\d.]+) 以上の上限は空疎な規則として数えられる。",
        },
    }
    for p, name, text in _readmes():
        sec = _flat(_exl3_section(text, name))
        pt = pats[name]
        m = re.search(pt["k"], sec)
        assert m, (p, "K")
        assert [int(m.group(1)), int(m.group(2))] == [ints[0], ints[-1]], (p, m.groups())
        assert [float(x) for x in m.groups()[2:]] == halves, (p, m.groups())
        for pat in pt["mark"]:
            m = re.search(pat, sec)
            assert m and m.group(1) == mark, (p, pat)
        for pat in pt["sp"]:
            m = re.search(pat, sec)
            assert m and float(m.group(1)) == sp_hi, (p, pat)
        m = re.search(pt["rel"], sec)
        assert m and float(m.group(1)) == rel_hi, (p, "rel")


@needs_docs
def test_readme_exl3_two_spectral_ratios_match_the_code():
    """埋め込みの表の 2 つのスペクトル比が違いうる理由の文 (README 英・日と、レポートに出る EMB_PARAMS["metrics"]) の
    数 (厳密な計算の短辺の上限、部分空間反復のブロックと回数、かたまりに分ける要素数) がコードの値と同じ。
    「詰めた列のぶんだけ違う」という前の言い方は残っていない。"""
    from kbi.checks.quantformats import exl3, spectral
    m = exl3.EMB_PARAMS["metrics"]
    assert "differ only" not in m
    assert "the two reported ratios can still differ through the padded columns" in m
    assert "and through the error of the iterative estimate used for large matrices" in m
    assert f"shorter side above {spectral.SPECTRAL_EXACT_MAX_DIM}: subspace iteration" in m
    assert "params.spectral.max_elements" in m
    pats = {
        "README.md": (r"When the shorter side is above ([\d,]+) the largest singular value is estimated by subspace "
                      r"iteration \(block (\d+), (\d+) iterations\)",
                      r"above ([\d,]+) elements the ratio is the largest over row chunks"),
        "README.ja.md": (r"短辺が ([\d,]+) を超えると最大の特異値は部分空間反復 \(ブロック (\d+)、(\d+) 回\) で ?推定",
                         r"要素数が (\d+) 億を超えると比は行のかたまりごとの最大"),
    }
    for p, name, text in _readmes():
        sec = _flat(_exl3_section(text, name))
        a, b = pats[name]
        ma = re.search(a, sec)
        assert ma, (p, a)
        assert [int(ma.group(1).replace(",", "")), int(ma.group(2)), int(ma.group(3))] == [
            spectral.SPECTRAL_EXACT_MAX_DIM, spectral.SUBSPACE_BLOCK, spectral.SUBSPACE_ITERS], (p, ma.groups())
        mb = re.search(b, sec)
        assert mb, (p, b)
        n = int(mb.group(1).replace(",", "")) * (100_000_000 if name == "README.ja.md" else 1)
        assert n == spectral.SPECTRAL_MAX_ELEMS, (p, mb.groups())


UNSUPPORTED_HEAD = {"README.md": "**What is not compared**", "README.ja.md": "**比べないもの**"}


@needs_docs
def test_readme_lists_every_exl3_unsupported_code():
    """README の「比べないもの」の段落の理由の符号が、検査のコードが付ける未対応の符号 (exl3.py の bad("…") と
    unsupported("…") の第 1 引数) と過不足なく一致する (コードに符号が増えたら README の見直しに気づく)。"""
    import inspect
    from kbi.checks.quantformats import exl3
    src = inspect.getsource(exl3)
    codes = set(re.findall(r"\b(?:bad|unsupported)\(\s*\"([a-z0-9_]+)\"", src))
    assert len(codes) >= 10 and "nonfinite" in codes and "trellis_layout" in codes
    for p, name, text in _readmes():
        sec = _exl3_section(text, name)
        a = sec.index(UNSUPPORTED_HEAD[name])
        b = sec.index("\n**", a + len(UNSUPPORTED_HEAD[name]))
        listed = set(re.findall(r"`([a-z0-9_]+)`", sec[a:b])) - {"unsupported", "unmatched_quant"}
        assert listed == codes, (p, {"only in README": sorted(listed - codes), "only in code": sorted(codes - listed)})


DECL_HEAD = {"README.md": "**Declaration**", "README.ja.md": "**宣言**"}


@needs_docs
def test_readme_exl3_declaration_example_reads_and_never_passes(tmp_path):
    """README の EXL3 の宣言の例が、この版でそのまま読める (型の検証を通る) こと。合成の EXL3 の組に当てると、宣言が無い
    ときと同じく pass にならず (not_judged)、上限を超えれば fail、比べなかったモジュールは fail 側の既定で fail、許せば
    not_judged。英語版と日本語版の例は同じ。"""
    import _exl3_synth as S
    from kbi.core import declare
    from kbi.checks.quantstatic import run_quantstatic
    examples = {}
    for p, name, text in _readmes():
        sec = _exl3_section(text, name)
        a = sec.index(DECL_HEAD[name])
        blk = re.search(r"```json\n(.*?)\n```", sec[a:], re.S)
        assert blk, p
        d = declare.loads_json(blk.group(1))
        declare.validate(d)
        assert set(d["quantstatic"]) == {"max_tensor_rel_error"}, p
        examples[p] = d
    assert all(d == next(iter(examples.values())) for d in examples.values())
    d = next(iter(examples.values()))
    lim = d["quantstatic"]["max_tensor_rel_error"]
    (t, v), = lim.items()
    m = re.fullmatch(r"EXL3_(\d+)bpw_(3inst|mcg|mul1)", t)
    assert m, t
    mods = {"model.layers.0.mlp.up_proj": (128, 128, int(m.group(1)), m.group(2))}
    f, q, _ = S.write_pair(tmp_path / "ok", mods, noise=0.02, seed=3)
    assert run_quantstatic(f, q)["results"]["verdict"] == "not_judged"
    assert run_quantstatic(f, q, declaration=d)["results"]["verdict"] == "not_judged"
    tight = json.loads(json.dumps(d))
    tight["quantstatic"]["max_tensor_rel_error"][t] = 1e-6
    assert run_quantstatic(f, q, declaration=tight)["results"]["verdict"] == "fail"
    # 量子化側に対応しない EXL3 のモジュール: 既定では fail、allow_unmatched で not_judged (pass にはならない)
    extra = dict(mods, **{"model.layers.0.mlp.extra_proj": (128, 128, int(m.group(1)), m.group(2))})
    f2, q2, _ = S.write_pair(tmp_path / "un", extra, noise=0.02, seed=3)
    _drop_full(f2, "model.layers.0.mlp.extra_proj.weight")
    assert run_quantstatic(f2, q2, declaration=d)["results"]["verdict"] == "fail"
    loose = json.loads(json.dumps(d))
    loose["quantstatic"]["allow_unmatched"] = True
    assert run_quantstatic(f2, q2, declaration=loose)["results"]["verdict"] == "not_judged"


def _drop_full(folder: str, name: str) -> None:
    """フル精度側のフォルダ (1 ファイル) から 1 本のテンソルを除き、ほかは同じ型で書き直す。"""
    import _exl3_synth as S
    from kbi.core import io_safetensors as io
    idx = io.ShardIndex.from_dir(folder)
    names = [n for n in idx.names() if n != name]
    keep = {n: np.asarray(io.load_tensor(idx[n]), np.float32) for n in names}
    S.write_st(os.path.join(folder, "model.safetensors"), keep, {n: idx[n].dtype for n in names})


# exllamav3 の項に挙げる上流のファイル (そのリポジトリの根からのパス)
EXL3_UPSTREAM_PATHS = (
    "exllamav3/exllamav3_ext/quant/codebook.cuh", "exllamav3/exllamav3_ext/quant/exl3_dq.cuh",
    "exllamav3/exllamav3_ext/quant/bits_k.cuh", "exllamav3/exllamav3_ext/cpu/moe_mul1.cpp",
    "exllamav3/modules/quant/exl3.py", "exllamav3/modules/quant/exl3_lib/quantize.py",
    "exllamav3/modules/linear.py", "exllamav3/modules/block_sparse_mlp.py", "exllamav3/modules/attn.py",
    "exllamav3/architecture/gemma4.py", "exllamav3/architecture/qwen3_vl.py", "exllamav3/util/hadamard.py",
    "tests/testlib/trellis.py", "exllamav3/modules/quant/exl3_lib/ngram_codec.py", "exllamav3/modules/embedding.py",
    "exllamav3/conversion/ngram.py", "tests/modules/embedding/test_embedding_table.py",
)
MIT_KEY = (
    "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated "
    "documentation files (the \"Software\"), to deal in the Software without restriction,",
    "The above copyright notice and this permission notice shall be included in all copies or substantial portions "
    "of the Software.",
    "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND,",
)
# 「コードを写していない・取っていない」という趣旨の言い方 (exllamav3 の項では言い切らない)
NOT_COPIED = re.compile(r"\b(?:no|not|never|none)\b(?:\W+\w+){0,6}?\W+(?:cop(?:y|ied)|taken|took|included|reused|"
                        r"borrowed|lifted)\b", re.I)


def _notice_paths() -> list:
    """2 言語の文書と同じフォルダの NOTICE。"""
    return [p for p in (os.path.join(d, "NOTICE") for d in _bases()) if os.path.exists(p)]


@pytest.mark.skipif(not _notice_paths(), reason="NOTICE is not at the repository root")
def test_notice_names_exllamav3():
    """NOTICE の exllamav3 の項: 著作権の表示、写しの版の表し方、上流の 17 のファイル (過不足なく)、依存でなく呼ばない
    こと、QTIP の文、MIT の許諾文の要の文。「写していない」という趣旨の文は書かない。"""
    for p in _notice_paths():
        txt = _read(p)
        i = txt.index("kbi/checks/quantformats/exl3.py")
        e = txt.index("6. kbi/checks/quantformats/nvfp4.py")               # exllamav3 の項は次の項 (6 番) の見出しで終わる
        j = txt.index("The MIT License text")
        assert i < e < j, p
        item = _flat(txt[i:e])
        for k in ("follow, or are written to match, the exllamav3 source tree at tag v1.6.4 (commit "
                  "da68d57de61781e5b74ad68698ac4caf36408d7a; the copy read was retrieved 2026-10-24",
                  "tests/_exl3_synth.py", "Copyright (c) 2025 Turboderp, MIT License",
                  "exllamav3 is not a dependency of this product and is not called.",
                  "the tests of this product keep fixed hashes of the codebooks from that comparison and do not call "
                  "exllamav3.",
                  "The exllamav3 README describes EXL3 as a variant of QTIP (arXiv:2406.11235)."):
            assert _squash(k) in _squash(item), (p, k)
        m = re.search(r"paths from the root of that tree: (.*?)\)\.", item)
        assert m, p
        listed = [x.strip() for x in m.group(1).split(",")]
        assert sorted(listed) == sorted(EXL3_UPSTREAM_PATHS) and len(listed) == len(set(listed)) == 17, (p, listed)
        assert not NOT_COPIED.search(item), (p, NOT_COPIED.search(item).group(0))
        mit = _squash(txt[j:])
        for k in MIT_KEY:
            assert _squash(k) in mit, (p, k)


# ---- 文を事実 (コードの値・挙動) と結ぶ。丸写しを増やさず、取り出した値をコードと照らす

# 要の文の前後に置かれると、その文を打ち消す言い方 (前の文・その文・次の文のどこかにあれば落とす)
META_NEGATION = {
    "README.md": re.compile(r"\b(?:ignore|disregard)\b|\bnot the case\b|\bthe opposite\b|"
                            r"\b(?:false|wrong|incorrect|untrue|mistaken)\s*\.(?=\s|$)", re.I),
    "README.ja.md": re.compile(r"誤り|間違|無視|正しくない|偽り|逆である"),
}
# 文の途中から始まる要の句の直前に来てはいけない語 (英語。句の意味を逆にする)
NEGATED_BEFORE = re.compile(r"(?:\bnot|\bno|\bnever|\bnor|n't|\bcannot)\W*$", re.I)


def _sentence_spans(flat: str) -> list:
    """空白を 1 つにした文の、文ごとの (始め, 終わり)。句点 (直後が空白か末尾の「.」と、すべての「。」) で区切る。"""
    out, st = [], 0
    for m in re.finditer(r"[.!?](?=\s|$)|。", flat):
        out.append((st, m.end()))
        st = m.end()
    out.append((st, len(flat)))
    return out


@needs_docs
def test_readme_exl3_statements_are_not_negated_by_context():
    """要の文 (EXL3_KEY) の前の文・その文・次の文に、それを打ち消す言い方 (「次は誤り。」「Ignore the following.」
    「it is not the case that」など) が無いこと。文の途中から始まる英語の句は、直前の語が否定 (not・never など) で
    ないこと。"""
    for p, name, text in _readmes():
        flat = _flat(text)
        pos = [m.start() for m in re.finditer(r"\S", flat)]
        sq = "".join(flat[i] for i in pos)
        spans = _sentence_spans(flat)
        for k, whole in EXL3_KEY[name]:
            sk = _squash(k)
            i = sq.find(sk)
            assert i >= 0, (p, k)
            a, b = pos[i], pos[i + len(sk) - 1] + 1
            ia = next(n for n, (s, e) in enumerate(spans) if s <= a < e)
            ib = next(n for n, (s, e) in enumerate(spans) if s < b <= e)
            win = flat[spans[max(0, ia - 1)][0]:spans[min(len(spans) - 1, ib + 1)][1]]
            m = META_NEGATION[name].search(win)
            assert not m, (p, k, m.group(0) if m else None)
            if name == "README.md" and not whole:
                before = flat[spans[ia][0]:a]
                assert not NEGATED_BEFORE.search(before), (p, k, before[-40:])


@needs_docs
def test_readme_exl3_pass_only_in_negated_forms():
    """EXL3 の節で pass という語は、決めた否定の形の中にだけ出る (英語: 直前が never・no・not a。日本語: 直後が
    「にならない」「にはならない」)。「合格」は「の基準が無い」の形だけ。pass になりうると読める文を、言い方を並べずに
    締め出す。"""
    for p, name, text in _readmes():
        sec = _exl3_section(text, name)
        if name == "README.md":
            flat = _flat(sec)
            hits = list(re.finditer(r"`?\bpass(?:es|ed|ing)?\b`?", flat))
            assert len(hits) >= 3, p
            for m in hits:
                assert re.search(r"(?:\bnever|\bno|\bnot a)\s*$", flat[:m.start()]), (p, flat[max(0, m.start() - 60):m.end()])
        else:
            sq = _squash(sec)
            hits = list(re.finditer(r"`?pass`?", sq))
            assert len(hits) >= 2, p
            for m in hits:
                assert sq[m.end():].startswith(("にならない", "にはならない")), (p, sq[max(0, m.start() - 30):m.end() + 10])
            for m in re.finditer(r"合格", sq):
                assert sq[m.end():].startswith("の基準が無い"), (p, sq[max(0, m.start() - 30):m.end() + 10])


ALLOW_DEFAULTS = {
    "README.md": r"`allow_unsupported` and `allow_unmatched` are (true|false) unless declared",
    "README.ja.md": r"`allow_unsupported` と `allow_unmatched` は、宣言しなければ (true|false)",
}
# fail 側の既定と同じ値なら fail にならない、と README が挙げる規則の並び
DEFAULT_EQUAL = {
    "README.md": r"but only when written with a value other than the fail-side default: (.*?) are those defaults, are "
                 r"treated as not declared and do not fail although nothing is checked \(`n_checked` 0\), and "
                 r"`(\w+): (true|false)` only removes that rule and does not fail either\.",
    "README.ja.md": r"ただしそれは fail 側の既定と違う値で書いたときだけで、(.*?) はその既定で、宣言しなかったのと同じに"
                    r"扱われ、何も照らさない \(`n_checked` 0\) まま fail にならない。`(\w+): (true|false)` はその規則を外す"
                    r"だけで、これも fail にならない。",
}
TYPE_FORMAT = {
    "README.md": r"The type is `([^`]+)` with the codebook `(\w+)`, `(\w+)` or `(\w+)` \(for example `([^`]+)` or "
                 r"`([^`]+)`\)\.",
    "README.ja.md": r"型は `([^`]+)` で、符号帳は `(\w+)`・`(\w+)`・`(\w+)` \(例 `([^`]+)`、`([^`]+)`\)。",
}
UNLISTED_TYPE = {"README.md": "a type that is not listed", "README.ja.md": "書いていない型"}
# 有限でない値の規則: 規則の名前と、true にしても止められない項目を取り出す (どちらもコードの名前と照らす)
FINITE_RULE = {
    "README.md": r"also fails the rule `(\w+)`, which no declaration key turns off, even with `(\w+)` set to true;",
    "README.ja.md": r"`(\w+)` を true にしても規則 `(\w+)` で fail になる \(この規則を\s?止める宣言の項目は無い\)",
}


def _val(s: str):
    return {"true": True, "false": False}.get(s, None) if s in ("true", "false") else float(s)


@needs_docs
def test_readme_exl3_declaration_facts_match_the_code(tmp_path):
    """宣言の項の事実をコードの値と挙動に結ぶ: allow_unsupported・allow_unmatched の既定 (quantstatic.DEFAULTS)、既定と
    同じ値なら fail にならない規則の並び (DEFAULTS のうち規則の値のもの) と、EXL3 だけの合成の組での挙動 (既定と同じ
    値は fail にならない、違う値・ステップとブロックの規則は「評価できない」の fail、false はその規則を外す)、型の名前の
    書式と符号帳の綴り (exl3.type_name・exl3.CODEBOOKS)、例の上限が空疎でないこと、書いていない型は fail。"""
    import _exl3_synth as S
    from kbi.checks import quantstatic as Q
    from kbi.checks.quantformats import exl3
    from kbi.core import declare, declare_sections
    allow = {k for k in Q.DEFAULTS if k.startswith("allow_")}
    rule_defaults = {k: v for k, v in Q.DEFAULTS.items() if not k.startswith("allow_") and k != "unquantized_identical"}
    seen = {}
    for p, name, text in _readmes():
        sec = _flat(_exl3_section(text, name))
        m = re.search(ALLOW_DEFAULTS[name], sec)
        assert m, (p, "allow")
        assert {"allow_unsupported", "allow_unmatched"} <= allow
        assert _val(m.group(1)) is Q.DEFAULTS["allow_unsupported"] is Q.DEFAULTS["allow_unmatched"], (p, m.group(1))
        m = re.search(DEFAULT_EQUAL[name], sec)
        assert m, (p, "default-equal")
        listed = {k: _val(v) for k, v in re.findall(r"`(\w+): (true|false|\d+)`", m.group(1))}
        assert listed == rule_defaults, (p, listed, rule_defaults)
        assert m.group(2) in rule_defaults and _val(m.group(3)) is (not rule_defaults[m.group(2)]), (p, m.groups()[1:])
        removed = (m.group(2), _val(m.group(3)))
        m = re.search(FINITE_RULE[name], sec)
        assert m, (p, "finite")
        rule_name, key = (m.group(1), m.group(2)) if name == "README.md" else (m.group(2), m.group(1))
        assert rule_name == Q.QUANT_FINITE_RULE and key in allow, (p, m.groups())
        assert Q.QUANT_FINITE_RULE not in declare_sections.QUANTSTATIC_KEYS
        m = re.search(TYPE_FORMAT[name], sec)
        assert m, (p, "type")
        fmt, cbs, examples = m.group(1), m.groups()[1:4], m.groups()[4:]
        assert sorted(cbs) == sorted(exl3.CODEBOOKS), (p, cbs)
        assert re.fullmatch(r"EXL3_<K>bpw_<[^>]+>", fmt), (p, fmt)
        pat = r"EXL3_(\d+(?:\.\d+)?)bpw_(" + "|".join(exl3.CODEBOOKS) + ")"
        assert exl3.type_name(4, "mul1") == "EXL3_4bpw_mul1" and exl3.type_name(2.5, "mcg") == "EXL3_2.5bpw_mcg"
        for ex in examples:
            mm = re.fullmatch(pat, ex)
            assert mm and exl3.type_name(float(mm.group(1)), mm.group(2)) == ex, (p, ex)
        for k in (1, 2.5, 4, 8):
            assert re.fullmatch(pat, exl3.type_name(k, "mul1")), (p, k)
        # 量子化された埋め込みの表の型の書式 (コードの type_name と同じ)
        emb = re.findall(r"`(EXL3_<K>bpw_mul1_embedding)`", sec)
        assert len(emb) >= 2 and exl3.type_name(6, "mul1", True) == "EXL3_6bpw_mul1_embedding", (p, emb)
        # 書いていない型のことを言う句は、どれも直後が fail
        sq = _squash(sec)
        hits = [x.end() for x in re.finditer(re.escape(_squash(UNLISTED_TYPE[name])), sq)]
        assert len(hits) >= 2, (p, "unlisted")
        for e in hits:
            assert re.match(r"(?:fails[;.]|のテンソルはfail[。、])", sq[e:]), (p, sq[e - 30:e + 20])
        seen[p] = (removed, examples)
    # 例の上限が空疎でない (README の例を読む test_readme_exl3_declaration_example_reads_and_never_passes と同じ例)
    for p, name, text in _readmes():
        sec = _exl3_section(text, name)
        blk = re.search(r"```json\n(.*?)\n```", sec[sec.index(DECL_HEAD[name]):], re.S)
        d = declare.loads_json(blk.group(1))
        for t, v in d["quantstatic"]["max_tensor_rel_error"].items():
            assert declare.vacuous_reason("quantstatic.max_tensor_rel_error", v) is None, (p, t, v)
    # 挙動: EXL3 だけの合成の組 (2 つの型)
    mods = {"model.layers.0.mlp.up_proj": (128, 128, 4, "mul1"), "model.layers.0.mlp.down_proj": (128, 128, 2.5, "mul1")}
    f, q, _ = S.write_pair(tmp_path / "p", mods, noise=0.02, seed=5)
    base = {"kbi_declaration": "0.1", "provenance": "independent", "provenance_source": "https://example.org/d.json"}

    def run(**kw):
        d = dict(base, quantstatic=dict({"max_tensor_rel_error": 0.5}, **kw))
        return run_quantstatic(f, q, declaration=d)["results"]
    from kbi.checks.quantstatic import run_quantstatic
    res = run_quantstatic(f, q)["results"]
    types = sorted({Q._qtype(r) for r in res["rows"] if r.get("kind") in ("exl3",)})
    assert types == sorted(exl3.type_name(k, "mul1") for k in (4, 2.5))
    assert run()["verdict"] == "not_judged"
    for k, v in rule_defaults.items():
        r = run(**{k: v})
        assert r["verdict"] == "not_judged", (k, v)
        rr = [x for x in r["declaration_check"]["rules"] if x["rule"] == k]
        assert rr and rr[0]["ok"] and rr[0]["n_checked"] == 0 and rr[0]["source"] == "default", (k, rr)
        if isinstance(v, bool):
            continue
        r = run(**{k: v + 5})
        assert r["verdict"] == "fail", (k, v + 5)
    for (rk, rv), _ in seen.values():
        r = run(**{rk: rv})
        assert r["verdict"] == "not_judged" and not [x for x in r["declaration_check"]["rules"] if x["rule"] == rk]
    for kw in ({"max_n_over_half": 0}, {"step_ratio_range": [0.9, 1.1]}, {"max_block_rel_error": 0.1}):
        assert run(**kw)["verdict"] == "fail", kw
    # 型ごとに書いて、書いていない型があれば fail
    r = run(max_tensor_rel_error={exl3.type_name(4, "mul1"): 0.5})
    assert r["verdict"] == "fail"


BUNDLE_SCALE = {
    "README.md": (r"with stored experts scaled by 1/d it is about \|1/d − 1\| \(([^)]*)\)",
                  r"(about )?([\d.]+) for d = (\d+)"),
    "README.ja.md": (r"格納されたエキスパートが 1/d 倍されていれば約 \|1/d − 1\| \(([^)]*)\)",
                     r"d = (\d+) で\s?(約\s?)?([\d.]+)"),
}
LAYOUT_ERR = {"README.md": r"with gate and up interleaved or swapped the relative error is about ([\d.]+) or more",
              "README.ja.md": r"gate と up が交互か入れ替わって\s?いれば相対誤差は約 ([\d.]+) 以上"}


@needs_docs
def test_readme_exl3_bundle_numbers_are_computed():
    """束の前提が合わないときの数: 1/d 倍の畳み込みの値が |1/d − 1| を書いた桁で丸めたものと合い、「約」の有無が丸めの
    有無と合う。gate と up の並びの違いの「約 X 以上」は、独立な重みの相対誤差 (約 √2) と半分ずつ入れ替えたもの (並びの
    違い) の下にある。"""
    rng = np.random.default_rng(0)
    for p, name, text in _readmes():
        sec = _flat(_exl3_section(text, name))
        m = re.search(BUNDLE_SCALE[name][0], sec)
        assert m, (p, "1/d")
        items = re.findall(BUNDLE_SCALE[name][1], m.group(1))
        assert len(items) >= 3, (p, items)
        for it in items:
            about, val, d = (it[0], it[1], it[2]) if name == "README.md" else (it[1], it[2], it[0])
            exact = abs(1 / int(d) - 1)
            nd = len(val.split(".")[1]) if "." in val else 0
            assert round(exact, nd) == float(val), (p, it)
            assert bool(about) == (round(exact, nd) != exact), (p, it)
        m = re.search(LAYOUT_ERR[name], sec)
        assert m, (p, "layout")
        lo = float(m.group(1))
        gu = rng.standard_normal((256, 64))
        swapped = np.concatenate([gu[128:], gu[:128]])
        inter = gu.reshape(128, 2, 64).transpose(1, 0, 2).reshape(256, 64)
        for alt in (swapped, inter):
            rel = np.linalg.norm(alt - gu) / np.linalg.norm(gu)
            assert rel >= lo * 0.95, (p, rel, lo)


@pytest.mark.skipif(not _notice_paths(), reason="NOTICE is not at the repository root")
def test_notice_exllamav3_item_says_how_and_when_it_was_compared():
    """exllamav3 の項: 照らしたのは開発の中で、復号以外は読んで照らした、と書き、「独立に実装した」「exllamav3 の
    コードを含まない」「実行のたびに照らす」の趣旨は書かない。NOTICE が 2 つあれば項が同じ。MIT の許諾文は全文の
    ハッシュで固定する。"""
    items = []
    for p in _notice_paths():
        txt = _read(p)
        i = txt.index("kbi/checks/quantformats/exl3.py")
        e = txt.index("6. kbi/checks/quantformats/nvfp4.py")               # exllamav3 の項は次の項 (6 番) の見出しで終わる
        j = txt.index("The MIT License text")
        assert i < e < j, p
        item = _flat(txt[i:e])
        items.append(item)
        for k in ("They were compared with those files during development",
                  "the decoding by running tests/testlib/trellis.py, the decoding of embedding tables by running "
                  "dequant_rows of ngram_codec.py on the CPU, the other parts by reading the source"):
            assert _squash(k) in _squash(item), (p, k)
        for bad in (r"\bindependent(?:ly)?\b", r"\bno\s+(?:exllamav3\s+)?code\b", r"\bevery\s+run\b",
                    r"\beach\s+run\b", r"\bon\s+every\b", r"\bclean[- ]room\b", r"\bfrom\s+scratch\b",
                    r"\btest suite\b"):
            assert not re.search(bad, item, re.I), (p, bad)
        m = re.search(r"Permission is hereby granted.*?DEALINGS IN THE\s+SOFTWARE\.", txt[j:], re.S)
        assert m, p
        assert hashlib.sha256(_squash(m.group(0)).encode()).hexdigest() == MIT_SHA256, p
    assert all(x == items[0] for x in items)


MIT_SHA256 = "eaf9b7a559ea4e12a265565be41d1c5b45215e8686a22e1cacd5f7e110819728"


# 根の下で歩かないフォルダ (出力・キャッシュ・導入先・README の手順で利用者が作るもの。他人のパッケージの語を読まない)
_WALK_SKIP = ("out", "__pycache__", "build", "dist", "venv", ".venv", "env", "node_modules", "assay-tutorial")


def _walk_skip(name: str) -> bool:
    return name.startswith(".") or name in _WALK_SKIP or name.endswith(".egg-info")


def test_expert_term_is_unified():
    """MoE の expert の訳語は「エキスパート」に揃える (文書・コード・テストの注釈)。"""
    old = "専門" + "家"
    exts = (".py", ".md", ".json", ".txt", ".toml")
    tops = [x for x in sorted(os.listdir(ROOT)) if os.path.isdir(os.path.join(ROOT, x)) and not _walk_skip(x)]
    assert "kbi" in tops and "tests" in tops
    for top in tops:
        d = os.path.join(ROOT, top)
        for dp, dns, fns in os.walk(d):
            dns[:] = [x for x in dns if not (x in _WALK_SKIP or x.endswith(".egg-info"))]
            for fn in fns:
                if fn.endswith(exts):
                    p = os.path.join(dp, fn)
                    with open(p, encoding="utf-8", errors="replace") as fh:
                        assert old not in fh.read(), p
    for fn in os.listdir(ROOT):
        if fn.endswith(".md") or fn == "NOTICE":
            assert old not in _read(os.path.join(ROOT, fn)), fn


# README の「宣言ファイル」の節に置く、例の宣言の値はほかのモデルに移らないという文 (英語版と日本語版で同じ内容)
DECL_FILES_HEAD = {"README.md": "### Declaration files", "README.ja.md": "### 宣言ファイル"}
EXAMPLE_VALUES_KEY = {
    "README.md": "**The values in the example declarations (in this README and in the tutorial) were set for one pair "
                 "of models, or only for illustration, and do not carry over to other models.** Write them for each "
                 "pair of models you inspect.",
    "README.ja.md": "**例の宣言 (この README とチュートリアル) の数値は、1 つのモデルの組に合わせて決めた値か説明のための"
                    "値で、ほかのモデルには移らない。** 検査するモデルの組ごとに書く。",
}


@needs_docs
def test_readme_says_example_values_do_not_carry_over():
    """README の「宣言ファイル」の節で、最初の例 (json のコードブロック) の直後の項目が「例の宣言の数値はほかのモデルには
    移らない」。項目の頭から始まる (否定の文脈に置かれていない)。EXL3 の節の例もこの節より後ろにある (「この README の
    例」に含まれる)。"""
    for p, name, text in _readmes():
        a = text.index(DECL_FILES_HEAD[name])
        b = text.find("\n## ", a + 1)
        sec = text[a:b]
        blk = re.search(r"```json\n(.*?)\n```\n\n", sec, re.S)
        assert blk and '"kbi_declaration"' in blk.group(1), p
        after = _squash(sec[blk.end():])
        assert after.startswith("-" + _squash(EXAMPLE_VALUES_KEY[name])), (p, after[:80])
        assert text.index(EXL3_HEAD[name]) > a


@pytest.mark.skipif(not _notice_paths(), reason="NOTICE is not at the repository root")
def test_notice_nvfp4_item():
    """NOTICE の NVFP4 の項: 対象のファイル、2 つの量子化器の URL・著作権の表示・ライセンス、コードを写しておらず依存でも
    呼び出しでもないこと。NOTICE が 2 つあれば項が同じ。冒頭は MIT と Apache License 2.0 の両方を挙げる。"""
    items = []
    for p in _notice_paths():
        txt = _read(p)
        i = txt.index("6. kbi/checks/quantformats/nvfp4.py")
        j = txt.index("7. kbi/checks/files.py")             # 6 番は 5 番の直後、7 番の前
        item = _flat(txt[i:j])
        items.append(item)
        for k in ("tests/_nvfp4_synth.py", "No code was copied", "checked against the bytes of published NVFP4 files",
                  "Neither project is a dependency of this product or is called.",
                  "https://github.com/NVIDIA/Model-Optimizer",
                  "Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",
                  "https://github.com/vllm-project/compressed-tensors", "Copyright contributors to the vLLM project"):
            assert _squash(k) in _squash(item), (p, k)
        assert _flat(txt[i:j]).count("Apache License 2.0") >= 2, p
        assert _squash("licensed under the MIT License (items 1 to 5, 7 and 9) or the Apache License 2.0 (items 6 and 8)") in _squash(
            _flat(txt)), p
    assert all(x == items[0] for x in items)


# NVFP4 の規則を合わせた上流のソースの版 (NOTICE の 6 番と、出自の表の NVFP4 の行)
NVFP4_UPSTREAM = (("compressed-tensors", "a09d5e83627f7a0fea3a0b11e63b9398bcbd18d1", "2026-12-01"),
                  ("NVIDIA Model Optimizer", "8667e5dff0629dc0e7546e4ef73d416c2ffe4d46", "2026-12-04"),
                  ("llm-compressor", "258560ba1a598d9e2bb6f6dcaedd46adea8b6d4c", "2026-12-01"))


@pytest.mark.skipif(not _notice_paths(), reason="NOTICE is not at the repository root")
def test_notice_nvfp4_item_names_upstream_versions():
    """NOTICE の 6 番は、規則を合わせたソースの版 (コミットと日付) を書く。llm-compressor は大域スケールの共有の規則
    (group_amax) について文書を読んだことだけを書き、コードを写しておらず依存でも呼び出しでもないこと。"""
    for p in _notice_paths():
        txt = _read(p)
        item = _flat(txt[txt.index("6. kbi/checks/quantformats/nvfp4.py"):txt.index("7. kbi/checks/files.py")])
        assert _squash("The rules were matched to the behaviour of the source code at these versions:") in _squash(item), p
        for name, commit, date in NVFP4_UPSTREAM:
            assert _squash(f"{name} at commit {commit} ({date})") in _squash(item) or \
                _squash(f"at commit {commit} ({date})") in _squash(item[item.index(name):]), (p, name)
        llmc = item[item.index("llm-compressor"):]
        assert "group_amax" in item and "not a dependency of this product either and is not called" in llmc, p
        # 大域スケールの共有は公開されているファイルのバイトで見つけ、llm-compressor の文書にも記述がある (ソースで読んだ
        # のではない)。割り算の型は別の版で作られたファイルに合う
        assert _squash("was found in the bytes of published files") in _squash(item), p
        assert "also read" not in item and _squash("made by other versions match it") in _squash(item), p


@pytest.mark.skipif(not _notice_paths(), reason="NOTICE is not at the repository root")
def test_notice_items_7_and_8():
    """NOTICE の 7 番 (llama.cpp に合わせた files.py の表)、8 番 (safetensors に合わせた値)、9 番 (llama.cpp の変換に
    合わせた構造ごとの規則): 対象、上流の URL、ライセンス、読んだ日。NOTICE が 2 つあれば項が同じ。"""
    items = []
    for p in _notice_paths():
        txt = _read(p)
        i, k, n, j = (txt.index("7. kbi/checks/files.py"), txt.index("8. kbi/core/safetensors_layout.py"),
                      txt.index("9. kbi/core/gguf_arch_rules.py"), txt.index("The MIT License text"))
        assert i < k < n < j, p
        seven, eight, nine = _flat(txt[i:k]), _flat(txt[k:n]), _flat(txt[n:j])
        assert "https://github.com/ggml-org/llama.cpp" in seven and "MIT License" in seven, p
        assert "2026-11-28" in seven and "HF_GGUF_CONFIG_MAP" in seven, p
        assert "https://github.com/huggingface/safetensors" in eight and "Apache License 2.0" in eight, p
        assert "2026-11-29" in eight and "MAX_HEADER_BYTES" in eight and "DTYPE_BITS" in eight, p
        # 9 番 (llama.cpp の変換に合わせた構造ごとの規則): 対象、上流の URL、ライセンス、読んだ版と日
        assert "https://github.com/ggml-org/llama.cpp" in nine and "MIT License" in nine, p
        assert "conversion/muse_glimmer.py" in nine and "6b9ba4f" in nine and "2026-12-21" in nine, p
        assert "items 1 to 5, 7 and 9" in _flat(txt[j:]), p
        items.append((seven, eight, nine))
    assert len(set(items)) == 1


@needs_docs
def test_readme_provenance_nvfp4_row_names_upstream_versions():
    """出自の表の NVFP4 の行 (英・日) は、読んだソースの版を短いコミットと日付で書く。"""
    for d in _bases():
        for name in ("README.md", "README.ja.md"):
            text = _read(os.path.join(d, name))
            row = next(ln for ln in text.splitlines() if ln.startswith("|") and "tests/_nvfp4_synth.py" in ln)
            for _, commit, date in NVFP4_UPSTREAM:
                assert f"{commit[:7]} ({date})" in row, (name, commit)
            assert "https://github.com/vllm-project/llm-compressor" in row, name
            # llm-compressor は名前・URL・文書の記述だけを挙げる
            assert "llm-compressor (https://github.com/vllm-project/llm-compressor)" in row, name


REQUANT_BULLET = {"README.md": "- **Re-quantization.** Where Assay can", "README.ja.md": "- **再量子化。** できる型では"}
REQUANT_MEANING = {
    "README.md": ("A tensor counts as reproduced when any one of the candidate rules of its format reproduces all of "
                  "its bytes", "does not show how the global scale was chosen",
                  "The screen line on re-quantization counts reproductions in this sense"),
    "README.ja.md": ("その形式の候補の規則のどれか 1 つでテンソルの全バイトを再現すれば、「再現した」と数える",
                     "大域スケールの決め方は確かめていない", "画面の再量子化の行も、この意味で数える")}


@needs_docs
def test_readme_says_what_reproduced_means():
    """「何を測るか」の再量子化の項目に、「再現した」は候補の規則のどれか 1 つで全バイトを再現した意味であること
    (`requant.reproduced_by`)、NVFP4 の `stored_global` は格納された大域スケールをそのまま使うこと、画面の行も同じ
    意味で数えることを書く。名前はコードの規則の名前と同じ。"""
    from kbi.checks.quantformats import nvfp4
    names = {t.split(":")[0] for rules in nvfp4.NVFP4_RULES.values() for t, _ in rules}
    assert "stored_global" in names
    for p, name, text in _readmes():
        a = text.index(REQUANT_BULLET[name])
        b = text.index("\n- ", a + 1)
        item = _squash(text[a:b])
        for key in REQUANT_MEANING[name]:
            assert _squash(key) in item, (p, key)
        assert "`requant.reproduced_by`" in item and "`stored_global`" in item, p


@needs_docs
def test_exllamav3_version_wording_is_the_tag_everywhere():
    """上流の版の言い方は、NOTICE・README (英・日)・レポートの出典の文で同じ (タグとコミット)。"""
    from kbi.checks.quantformats import exl3 as E
    notice = _read(os.path.join(DOCS, "NOTICE"))
    m = re.search(r"tag v1\.6\.4 \(commit ([0-9a-f]{40})", notice)
    assert m, "NOTICE does not give the tag and the full commit hash"
    short = m.group(1)[:7]
    for name in ("README.md", "README.ja.md"):
        p = os.path.join(DOCS, name)
        rows = [l for l in open(p, encoding="utf-8").read().splitlines()
                if l.startswith("| exllamav3")]
        assert rows, p
        assert all("v1.6.4" in l and short in l and "version.py" not in l for l in rows), p
    import inspect
    text = inspect.getsource(E)
    line = [l for l in text.splitlines() if '"source": "decoding as in exllamav3' in l]
    assert len(line) == 1 and "tag v1.6.4" in line[0] and short in line[0]
    assert "version.py reads" not in text and "version.py が 1.6.4" not in text
