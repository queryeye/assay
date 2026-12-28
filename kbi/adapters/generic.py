"""汎用アダプタ: テンソル名から層番号・モジュール名・役割を正規表現で解決する。

役割 (role):
- ``residual_write``: 残差ストリームに書く線形層 (出力次元 = hidden)。例 o_proj、down_proj
- ``residual_read``: 残差から読む線形層 (入力次元 = hidden)。例 q/k/v_proj、up/gate_proj、MoE の router
- ``embedding`` / ``lm_head`` / ``norm`` / ``scalar`` / ``router_param`` / ``other`` / ``unknown``

``residual_axis`` は形状のうち残差次元にあたる軸 (2 次元 [出力, 入力] なら書く = 0、読む = 1)。
``expert_axis`` は MoE のエキスパートの軸 (3 次元のとき)。
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks|layer)\.(\d+)\.")

WRITE_LEAVES = {"o_proj", "down_proj", "out_proj", "dense_4h_to_h", "wo", "w2", "fc2"}
READ_LEAVES = {"q_proj", "k_proj", "v_proj", "up_proj", "gate_proj", "gate_up_proj", "qkv_proj",
               "query_key_value", "dense_h_to_4h", "wq", "wk", "wv", "w1", "w3", "fc1"}
EMBED_LEAVES = {"embed_tokens", "wte", "tok_embeddings", "word_embeddings"}
HEAD_LEAVES = {"lm_head"}


@dataclass(frozen=True)
class TensorRole:
    name: str
    layer: int | None
    module: str              # 層番号より後ろ、.weight を除いた部分 (例 self_attn.o_proj)。層外は名前全体
    role: str
    residual_axis: int | None = None
    expert_axis: int | None = None
    tower: str = "language"

    @property
    def side(self) -> str | None:
        """2 次元に直したときの残差側: 書く = "out" (行)、読む = "in" (列)。"""
        if self.residual_axis is None:
            return None
        nd_last = 2 if self.expert_axis is None else 3
        return "out" if self.residual_axis == nd_last - 2 else "in"

    def to_dict(self) -> dict:
        return {"layer": self.layer, "module": self.module, "role": self.role,
                "residual_axis": self.residual_axis, "expert_axis": self.expert_axis,
                "tower": self.tower, "side": self.side}


class GenericAdapter:
    name = "generic"
    hidden_size: int | None = None
    # 層モジュールの列へのパス (先頭の "model" はモデルのオブジェクト自身)。読み込んだモデルの層を扱う検査が使う。
    # 汎用アダプタでは推測しない (None のときは layer_modules が止まる)。
    layer_path: str | None = None

    def __init__(self, config: dict | None = None):
        self.config = config or {}
        t = self.config.get("text_config", self.config)
        self.hidden_size = t.get("hidden_size") if isinstance(t, dict) else None

    # 派生アダプタで上書きする
    def tower_of(self, name: str) -> str:
        if "vision" in name or "visual" in name:
            return "vision"
        if "audio" in name:
            return "audio"
        return "language"

    def resolve(self, name: str, shape: tuple) -> TensorRole:
        shape = tuple(shape)
        m = LAYER_RE.search(name)
        layer = int(m.group(1)) if m else None
        module = name[m.end():] if m else name
        for suf in (".weight", ".bias"):
            if module.endswith(suf):
                module = module[: -len(suf)]
                break
        leaf = module.split(".")[-1]
        tower = self.tower_of(name)
        is_bias = name.endswith(".bias")
        nd = len(shape)
        if leaf in EMBED_LEAVES:
            return TensorRole(name, layer, module, "embedding", 1 if nd == 2 else None, None, tower)
        if leaf in HEAD_LEAVES:
            return TensorRole(name, layer, module, "lm_head", 1 if nd == 2 else None, None, tower)
        if "norm" in leaf or leaf.startswith("ln"):
            return TensorRole(name, layer, module, "norm", None, None, tower)
        if is_bias:
            role = "residual_write" if leaf in WRITE_LEAVES else "other"
            return TensorRole(name, layer, module, role, 0 if role == "residual_write" else None,
                              None, tower)
        if leaf in WRITE_LEAVES and nd in (2, 3):
            return TensorRole(name, layer, module, "residual_write", nd - 2,
                              0 if nd == 3 else None, tower)
        if leaf in READ_LEAVES and nd in (2, 3):
            return TensorRole(name, layer, module, "residual_read", nd - 1,
                              0 if nd == 3 else None, tower)
        if nd <= 1:
            return TensorRole(name, layer, module, "scalar", None, None, tower)
        return TensorRole(name, layer, module, "unknown", None, None, tower)

    # ------------------------------------------------------------------ 読み込んだモデルの層・残差側

    def layer_modules(self, model):
        """``layer_path`` をたどって層モジュールの列 (ModuleList など) を返す。

        パスの先頭要素 ("model") はモデルのオブジェクト自身を指す。途中で属性が無ければ
        ``AttributeError`` (別の系統のモデルを誤ったアダプタで読んだ可能性があるので推測で続けない)。"""
        if not self.layer_path:
            raise ValueError(f"no known location of the decoder layers for this structure (adapter {self.name!r}); only "
                             "the Llama structure and the multimodal Gemma 4 structure are known")
        parts = self.layer_path.split(".")
        obj = model
        for i, a in enumerate(parts[1:], 1):
            if not hasattr(obj, a):
                raise AttributeError(f"adapter {self.name!r}: {'.'.join(parts[:i])} has no attribute "
                                     f"{a!r} (layer_path={self.layer_path})")
            obj = getattr(obj, a)
        return obj

    def layer_module(self, model, i: int):
        layers = self.layer_modules(model)
        n = len(layers)
        if not 0 <= int(i) < n:
            raise IndexError(f"layer {i} out of range (0..{n - 1})")
        return layers[int(i)]

    @staticmethod
    def residual_side_vector(role: TensorRole, u, v):
        """ΔW の特異ベクトル (u: 出力側、v: 入力側) のうち、残差ストリームの次元にあたる方を返す。

        規則: 残差に**書く**テンソル (o_proj、down_proj など。side = "out") は u、
        残差から**読む**テンソル (q/k/v/up/gate_proj など。side = "in") は v。役割が決まらない
        テンソル (norm、scalar、unknown) は残差側が無いので ``ValueError``。
        戻り値は (ベクトル, "u" または "v")。"""
        side = role.side
        if side == "out":
            return u, "u"
        if side == "in":
            return v, "v"
        raise ValueError(f"{role.name}: role {role.role!r} has no residual side (no residual-stream vector)")


Adapter = GenericAdapter
