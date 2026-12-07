import math
from typing import cast
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F

from components import ABCTransformer
from config.cfg import (
    block_size,
    n_embd,
    n_head,
    n_layer,
    tokenizer_file,
    inference_weights_file,
    device,
)
from dataset import val_loader
from tokenizer import CharTokenizer

EVAL_BATCHES = 50  # Set to None to evaluate the entire validation set
HEAD_DIM = n_embd // n_head


def eval_pytorch(model: ABCTransformer) -> float:
    model.eval()
    losses: list[float] = []
    with torch.inference_mode():
        for i, (x, y) in enumerate(val_loader):
            if EVAL_BATCHES is not None and i >= EVAL_BATCHES:
                break
            _, loss = model(x, targets=y, use_cache=False)
            losses.append(loss.item())
    return sum(losses) / len(losses)


def eval_onnx(onnx_path: str) -> float:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    losses: list[float] = []
    empty_k = np.zeros((n_layer, 1, n_head, 0, HEAD_DIM), dtype=np.float32)
    empty_v = np.zeros((n_layer, 1, n_head, 0, HEAD_DIM), dtype=np.float32)

    for i, (x_batch, y_batch) in enumerate(val_loader):
        if EVAL_BATCHES is not None and i >= EVAL_BATCHES:
            break

        # ONNX model was exported with batch_size=1, so iterate over sequences in the batch
        x_cpu = x_batch.cpu().numpy().astype(np.int64)
        y_cpu = y_batch.cpu()

        for b in range(x_cpu.shape[0]):
            x_seq = x_cpu[b : b + 1]  # (1, block_size)
            y_seq = y_cpu[b]  # (block_size,)

            logits_np, _, _ = sess.run(
                None, {"idx": x_seq, "past_k": empty_k, "past_v": empty_v}
            )
            logits_arr = cast(np.ndarray, logits_np)
            logits = torch.from_numpy(logits_arr[0])
            loss = F.cross_entropy(logits, y_seq)
            losses.append(loss.item())

    return sum(losses) / len(losses)


if __name__ == "__main__":
    tokenizer = CharTokenizer.load(tokenizer_file)

    model = ABCTransformer(
        vocab_size=tokenizer.vocab_size,
        n_embd=n_embd,
        n_head=n_head,
        n_layer=n_layer,
        block_size=block_size,
    )
    state_dict = torch.load(
        inference_weights_file, map_location=device, weights_only=True
    )
    model.load_state_dict(state_dict)
    model.to(device)

    pt_loss = eval_pytorch(model)
    onnx_fp32_loss = eval_onnx("transformer_data/abc_kv_fp32.onnx")
    onnx_int8_loss = eval_onnx("transformer_data/abc_kv.onnx")

    print(f"PyTorch FP32 Loss : {pt_loss:.4f} (PPL: {math.exp(pt_loss):.2f})")
    print(
        f"ONNX FP32 Loss    : {onnx_fp32_loss:.4f} (PPL: {math.exp(onnx_fp32_loss):.2f})"
    )
    print(
        f"ONNX INT8 Loss    : {onnx_int8_loss:.4f} (PPL: {math.exp(onnx_int8_loss):.2f})"
    )
