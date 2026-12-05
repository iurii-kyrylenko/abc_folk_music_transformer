from typing import cast

import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic

from components import ABCTransformer
from config.cfg import (
    block_size,
    n_embd,
    n_head,
    n_layer,
    tokenizer_file,
    inference_weights_file,
)
from tokenizer import CharTokenizer


class OnnxKVCacheWrapper(nn.Module):
    """Wraps KV-cached ABCTransformer with unified tensor inputs/outputs for ONNX."""

    def __init__(self, model: ABCTransformer):
        super().__init__()
        self.model = model
        self.n_layer = len(cast(torch.Tensor, model.transformer.h))

    def forward(
        self,
        idx: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Unpack (n_layer, B, n_head, past_len, head_dim) -> list of (k, v) per layer
        # On the first (prefill) step, past_len == 0
        past_kvs = (
            [(past_k[i], past_v[i]) for i in range(self.n_layer)]
            if past_k.size(3) > 0
            else None
        )

        logits, _, new_kvs = self.model(idx, past_kvs=past_kvs, use_cache=True)

        # Stack updated per-layer caches back into two tensors
        present_k = torch.stack([kv[0] for kv in new_kvs], dim=0)
        present_v = torch.stack([kv[1] for kv in new_kvs], dim=0)
        return logits, present_k, present_v


if __name__ == "__main__":
    tokenizer = CharTokenizer.load(tokenizer_file)
    base_model = ABCTransformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
    )
    state_dict = torch.load(
        inference_weights_file, map_location="cpu", weights_only=True
    )
    base_model.load_state_dict(state_dict)
    base_model.eval()

    wrapper = OnnxKVCacheWrapper(base_model)
    head_dim = n_embd // n_head

    # Dummy inputs with dynamic seq_len and past_len (tested with past_len > 0 so concat ops trace)
    dummy_idx = torch.zeros((1, 1), dtype=torch.long)
    dummy_past_k = torch.zeros((n_layer, 1, n_head, 4, head_dim), dtype=torch.float32)
    dummy_past_v = torch.zeros((n_layer, 1, n_head, 4, head_dim), dtype=torch.float32)

    fp32_path = "transformer_data/abc_kv_fp32.onnx"
    int8_path = "transformer_data/abc_kv.onnx"

    torch.onnx.export(
        wrapper,
        (dummy_idx, dummy_past_k, dummy_past_v),
        fp32_path,
        input_names=["idx", "past_k", "past_v"],
        output_names=["logits", "present_k", "present_v"],
        dynamic_axes={
            "idx": {1: "seq_len"},
            "past_k": {3: "past_len"},
            "past_v": {3: "past_len"},
            "logits": {1: "seq_len"},
            "present_k": {3: "total_len"},
            "present_v": {3: "total_len"},
        },
        opset_version=17,
        dynamo=False,  # Use classic TorchScript exporter for clean dynamic-axis KV slicing
    )

    # Quantize linear weights to INT8 (~5 MB final model, fast CPU SIMD)
    quantize_dynamic(fp32_path, int8_path, weight_type=QuantType.QInt8)
    print(f"Exported quantized KV-cache ONNX model to {int8_path}")
