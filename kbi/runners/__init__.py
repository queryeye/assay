"""モデルを実行するバックエンド。

すべてのバックエンドは ``kbi.runners.base.Backend`` と同じ形 (``encode_chat`` / ``greedy`` /
``logits`` / ``describe`` / ``close``) を持つ。検査側 (``kbi.checks.quantcross`` など) はこの形だけを使う。

- ``gguf_runner.LlamaCppBackend``: llama-cpp-python (GGUF、CPU)。``logits_all`` で全位置の logits。
- ``hf_runner.HFBackend``: transformers + torch (safetensors。CUDA / CPU)。
"""
