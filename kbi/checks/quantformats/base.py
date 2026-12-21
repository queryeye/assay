"""量子化の形式の登録表 (quantstatic が形式ごとの部分を引く)。

形式は ``QuantFormat`` の部分クラスの実体を 1 つ作って ``register`` に渡す。登録の順は意味を持つ:
種別の判定 (``detect``) と名前の対応づけ (``pair``) はこの順に試し、レポートの params に形式が足す項目
(``params_expected_step`` / ``params_extra``) もこの順に並ぶ。

1 つの形式が持つもの (既定はどれも「何もしない」):

- ``kind``: ``results.rows[].kind`` の値 (例 "affine")。登録表のキー。
- ``has_scale``: スケールを持つ量子化か。False の形式 (スケールの無い浮動小数の格子) は、ブロック単位の規則
  (step 比・切り詰め・ブロックの相対誤差) と「再量子化の保証が無い型」の被覆の対象から外れる。
- ``detect(full, fn, quant, qn)``: 量子化側のテンソル qn がこの形式か (ヘッダだけで決める)。
- ``pair(full, quant)``: 読み口の組み合わせがこの形式の対応づけの対象なら
  ``(pairs, unmatched_full, unmatched_quant, scale_names, info)`` を返す。対象外なら None。
- ``is_aux_name(name, quant=None)``: 量子化側の補助テンソル (スケールなど。重みとは対応づけない) の名前か。quant を
  渡されたら、その入力に自分の形式の重みがあるときだけ補助としてよい。
- ``full_side_aux(full, fn, quant, qn)``: 量子化側がこの形式の対で、フル精度側の値を復元するのに使うフル精度側の
  補助テンソル (フル精度側の FP8 のスケールなど) の名前。対応しなかった名前に数えない。既定は無し。
- ``used_aux_tensors(quant)``: 量子化側で、この形式の重みの復元に使われる補助テンソルの名前の集合。
- ``measure(ctx)``: 復元と測定。``ctx`` (``MeasureContext``) の ``row`` に scheme / stats / requant を書き、
  ``(X, D, N, NI, mk, align)`` を返す (スペクトル指標の入力。下の ``MeasureContext`` を参照)。その場で
  行を確定する (未対応など) ときは None を返す。
- ``results_key`` と ``results_summary(rows)``: results に形式ごとのまとめを置くキーと中身。
- ``params_expected_step(rows)`` / ``params_extra(rows)``: レポートの params (``expected_step`` の中と末尾) に
  足す説明。rows は全行 (その形式のテンソルがあったときだけ出す形式は、rows を見て空の dict を返す)。

既存のレポートのバイトを変えずに形式を足すための口 (既定は従来の動き):

- ``shape_matches(full, fn, quant, qn)``: フル精度側と量子化側の形が対応するか。既定は形の完全一致。
  詰めた符号 (4 ビット × 2 を 1 バイトに入れるなど) の形式は、論理の形で比べる。
- ``full_name_for(quant, name)``: 量子化側の名前がフル精度側の別の名前に当たる形式 (``*.weight_packed`` →
  ``*.weight`` など) は、その名前を返す。既定は None (同名だけで対応づける)。
- ``results_optional``: True なら ``results_summary`` が None のとき results にキーを出さない。
- ``notes(rows)``: レポートの notes の末尾に足す文 (既定は無し)。
- ``full_values(full, fn)``: フル精度側の値、精度の型の名前、格子の間隔 (フル精度側を複数渡したときの元どうしの
  比較に使う。既定は読み口のとおりで間隔は None (型の ulp)。フル精度側を復元してから比べる形式は、その復元した値と
  要素ごとの格子の間隔を返す)。
- ``derived_pairs(full, quant, un_f, un_q)``: safetensors どうしの同名と読み替えの対応づけのあとで、まだ対応しない
  量子化側の名前を、フル精度側の別の格納 (結ばれた埋め込み、束ねたエキスパートの一部、融合した射影の一部) に対応づける
  形式は、``(pairs, used_full)`` を返す (pairs: 足す (フル精度側の名前, 量子化側の名前, None)。フル精度側の名前は
  ``Source.add_view`` で作った部分の名前でもよい。used_full: 対応しなかった名前から外すフル精度側の名前)。行に書く
  記録は ``full.derived`` に置く。既定は None (何も足さない)。
- ``mapping_info(full, quant, un_f, un_q)``: safetensors どうしの同名の対応づけのあとで、レポートの mapping に足す
  形式ごとの記録 (対応しなかった名前の説明など)。既定は空 (何も足さない)。
- ``results_summary_for(rows, full, quant, unmatched_quant=None)``・``uncovered_types(rows)``・
  ``uncovered_not_compared(results, allowed)``・``findings(rows)``・``verdict_notes(results)``: 入力の読み口 (と対応
  しなかった量子化側の名前) も見るまとめ、宣言があっても被覆に数えない型 (合否の基準を持たない形式)、比べなかった
  テンソルのうち allow_* を true にしても被覆の外にする単位と not_judged_reason の先頭の文 (FP8 は、名前の規則で
  対応づけた行の単位もここで被覆の外にする)、形式の所見、verdict の注記。既定は ``results_summary`` と空 (足すものなし)。
- ``params_extra_for(rows, full, quant)``・``notes_for(rows, full, quant)``: 入力の読み口も見て決める params の欄と
  notes の文 (測った行に無いもの、たとえば形が合わなかったテンソルや names= で選ばなかったテンソルの格納の形によって
  文を変える形式用)。既定は ``params_extra(rows)``・``notes(rows)`` をそのまま呼ぶ。
- ``checks_full_finite``: True の形式は、フル精度側の値が有限か (``measure.full_nonfinite``) を ``measure`` の中で、比べる
  値が決まったところで確かめ、有限でなければ行に ``full_side_nonfinite`` と理由を書いて未対応にする。既定 False (quantstatic
  が ``measure`` の前に ``ctx.X`` を確かめる)。
- ``has_scale`` が False で、行の ``stats`` に量子化ステップ単位の偏差 (``max_dev_steps`` など) を書かない形式 (要素ごとの
  丸めでない形式) の行は、偏差の集計とステップの規則の被覆から外れ、テンソルの相対誤差とスペクトルの規則だけが当たる。
- 行に ``quant_type`` を書いた形式は、集計と宣言の型の単位にその名前を使う (書かなければ ``quant_dtype``)。
  ``method_assessment.judged`` を False にした行は、判定の規則から外れる (判定なし。``quantstatic`` の説明を参照)。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

# 名前の規則で対応づける形式 (EXL3・FP8 の expert_bundle) が共通に使うもの。
# エキスパートの番号として読む数字の並び (ASCII の数字、先頭の 0 なし、9 桁まで。合わないものは対応づけず理由を書く。
# int() に巨大な桁を渡さない)
EXPERT_INDEX = re.compile(r"0|[1-9][0-9]{0,8}")
# 規則で対応づけた行の相対誤差が大きいものを数えるときの境 (記録のための目安。合否のしきい値ではなく、判定には使わない)
DERIVED_LARGE_REL_ERROR = 0.9


@dataclass
class MeasureContext:
    """``QuantFormat.measure`` の入力。

    - full / fn, quant / qn: 読み口 (``source.Source``) とテンソルの名前。tr: 名前の対応づけが付けた変換。
    - X: フル精度側の値 (float32。読み口が並べ替える前)。
    - want: テンソル全体の D / N / NI を作るか (スペクトル指標を行列全体で計算するとき)。
    - pieces: 部分ごとに計算するか (そのときは mk(e, a, b) → (D, N, NI) を返す)。
    - requant: 自前の再量子化とバイト照合を行うか。
    - row: その行の辞書 (書き足す)。
    - device / spectral_max_elems: スペクトル指標を形式の側で計算するとき (行を確定して None を返す形式) の設定。
    """
    full: object
    fn: str
    quant: object
    qn: str
    tr: dict | None
    X: object
    want: bool
    pieces: bool
    requant: bool
    row: dict = field(default_factory=dict)
    device: str | None = None                   # スペクトル指標を torch で計算するデバイス (形式が自分で計算するとき)
    spectral_max_elems: int | None = None       # 部分ごとに計算する要素数の上限 (同上)


class QuantFormat:
    kind: str = ""
    has_scale: bool = True
    results_key: str | None = None
    results_optional: bool = False
    # スペクトル比の定義が再量子化との比と違う形式のとき、その定義の説明 (spectral_ratio_max の結果に記録する)。既定 None
    spectral_metric: str | None = None
    # フル精度側の値が有限かを形式の measure の中で確かめる (復元してから比べる値が決まる形式など)。False なら quantstatic が
    # measure の前に ctx.X を確かめ、有限でない値があれば未対応の行にする (measure.full_nonfinite)
    checks_full_finite: bool = False
    # 測った数値が BLAS のスレッド数で変わる形式 (float32 の行列積で復元する形式など)。この形式のテンソルを選んだ実行
    # では、quantstatic はワーカーを並べても BLAS のスレッド数を変えない (レポートを --workers によらず同じにするため)
    blas_thread_sensitive: bool = False

    def detect(self, full, fn, quant, qn) -> bool:
        return False

    def pair(self, full, quant):
        return None

    def is_aux_name(self, name: str, quant=None) -> bool:
        return False

    def full_side_aux(self, full, fn, quant, qn) -> list:
        return []

    def full_name_for(self, quant, name: str):
        return None

    def shape_matches(self, full, fn, quant, qn) -> bool:
        return full.shape(fn) == quant.shape(qn)

    def used_aux_tensors(self, quant) -> set:
        return set()

    def measure(self, ctx: MeasureContext):
        raise NotImplementedError

    def results_summary(self, rows: list):
        return None

    def params_expected_step(self, rows=None) -> dict:
        return {}

    def params_extra(self, rows=None) -> dict:
        return {}

    def notes(self, rows) -> list:
        return []

    def params_extra_for(self, rows, full, quant) -> dict:
        """``params`` のこの形式の欄 (入力の読み口も見る形式用。既定は ``params_extra``)。"""
        return self.params_extra(rows)

    def notes_for(self, rows, full, quant) -> list:
        """この形式の注記 (入力の読み口も見る形式用。既定は ``notes``)。"""
        return self.notes(rows)

    def mapping_info(self, full, quant, un_f, un_q) -> dict:
        return {}

    def derived_pairs(self, full, quant, un_f, un_q):
        return None

    def results_summary_for(self, rows: list, full, quant, unmatched_quant=None):
        """``results`` のこの形式のまとめ (入力の読み口も見る形式用。既定は ``results_summary``)。unmatched_quant:
        対応しなかった量子化側の名前。"""
        return self.results_summary(rows)

    def uncovered_types(self, rows: list) -> dict:
        """判定ありの量子化の行のうち、宣言の規則がかかっても被覆に数えない型 {型: 理由} (合否の基準を持たない形式)。
        既定は空。"""
        return {}

    def uncovered_not_compared(self, results: dict, allowed: set) -> tuple:
        """比べなかったこの形式のテンソルのうち、宣言の allow_* (allowed: true にした名前の集合) で fail にならないものを
        被覆の外にする単位 ({単位: 理由}) と、not_judged_reason の先頭に置く文 (無ければ None)。既定は ({}, None)。"""
        return {}, None

    def findings(self, rows: list) -> list:
        """この形式の所見 (``results.findings`` の末尾に足す)。既定は空。"""
        return []

    def verdict_notes(self, results: dict) -> list:
        """この形式の verdict の注記 (末尾に足す)。既定は空。"""
        return []

    def full_values(self, full, fn):
        """フル精度側の値 (この形式の測定で比べる値)、その値の精度を表す型の名前、要素ごとの格子の間隔 (量子化済みの
        値を復元したときだけ。ほかは None)。フル精度側を複数渡したときに、元どうしの違いを測るのに使う。既定は読み口の
        とおり (``load_float`` と dtype)。"""
        return full.load_float(fn), full.dtype(fn), None


_FORMATS: list = []
_BY_KIND: dict = {}


def register(fmt: QuantFormat) -> QuantFormat:
    """形式を登録表の末尾に足す。同じ kind は登録できない。"""
    if not fmt.kind:
        raise ValueError("format kind is empty")
    if fmt.kind in _BY_KIND or fmt.kind in ("unquantized", "unsupported", "shape_mismatch"):
        raise ValueError(f"format kind {fmt.kind!r} already registered or reserved")
    _FORMATS.append(fmt)
    _BY_KIND[fmt.kind] = fmt
    return fmt


def formats() -> tuple:
    """登録順の形式。"""
    return tuple(_FORMATS)


def get(kind: str) -> QuantFormat:
    return _BY_KIND[kind]


def quant_kinds() -> tuple:
    """量子化として測る種別 (登録順)。"""
    return tuple(f.kind for f in _FORMATS)


def unscaled_kinds() -> tuple:
    """スケールを持たない形式の種別。"""
    return tuple(f.kind for f in _FORMATS if not f.has_scale)


def blas_thread_sensitive_kinds() -> tuple:
    """測った数値が BLAS のスレッド数で変わる形式の種別。"""
    return tuple(f.kind for f in _FORMATS if f.blas_thread_sensitive)


def detect_kind(full, fn, quant, qn):
    """登録順に detect を試し、最初に当たった形式の kind (無ければ None)。"""
    for f in _FORMATS:
        if f.detect(full, fn, quant, qn):
            return f.kind
    return None


def pair_with_formats(full, quant):
    """登録順に pair を試し、最初に対象とした形式の結果 (無ければ None)。"""
    for f in _FORMATS:
        out = f.pair(full, quant)
        if out is not None:
            return out
    return None


def mapping_info_all(full, quant, un_f, un_q) -> dict:
    """登録順に mapping_info を集めたもの (どの形式も足さなければ空)。"""
    out: dict = {}
    for f in _FORMATS:
        out.update(f.mapping_info(full, quant, un_f, un_q))
    return out


def derived_pairs_all(full, quant, un_f, un_q):
    """登録順に derived_pairs を集めたもの ((pairs, used_full)。どの形式も足さなければ None)。"""
    pairs, used = [], set()
    for f in _FORMATS:
        out = f.derived_pairs(full, quant, un_f, un_q)
        if out:
            pairs += out[0]
            used |= set(out[1])
    return (pairs, used) if pairs else None


def full_name_for_any(quant, name: str):
    """登録順に full_name_for を試し、最初に返った名前 (無ければ None)。"""
    for f in _FORMATS:
        out = f.full_name_for(quant, name)
        if out is not None:
            return out
    return None


def is_aux_name_any(name: str, extra: Callable[[str], bool] | None = None, quant=None) -> bool:
    """どれかの形式の補助テンソルの名前か (extra は形式によらない判定。活性化のスケールなど)。quant (量子化側の読み口)
    を渡すと、形式はその入力に自分の重みがあるときだけ補助とすることができる。"""
    if extra is not None and extra(name):
        return True
    return any(f.is_aux_name(name, quant) for f in _FORMATS)


def full_side_aux_for(full, fn, quant, qn) -> list:
    """フル精度側の fn と量子化側の qn の対で、量子化側の形式がフル精度側の値の復元に使うフル精度側の補助テンソルの
    名前 (量子化側の種別を判定した形式の ``full_side_aux``。どの形式にも当たらなければ空)。"""
    k = detect_kind(full, fn, quant, qn)
    return _BY_KIND[k].full_side_aux(full, fn, quant, qn) if k is not None else []
