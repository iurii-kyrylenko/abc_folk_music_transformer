## Model

Upgrade for the components.py file. It replaces learned absolute positional embeddings (wpe), LayerNorm, and the GELU MLP with RoPE, RMSNorm, and SwiGLU, while keeping all external class names, method signatures, and interfaces (ABCTransformer, forward, generate) identical so the train.py, dataset.py, and generate.py work without modification.

Key Changes Made to components.py

- RMSNorm (nn.RMSNorm): Uses PyTorch's native nn.RMSNorm (available in PyTorch 2.4+), which is fast on Apple Silicon (mps) and removes bias parameters.
- Rotary Positional Embeddings (RoPE): Removes wpe completely and precomputes cos/sin buffers up to block_size. Applied directly to q and k inside CausalSelfAttention.
- SwiGLU FFN (SwiGLUMLP): Uses hidden_dim = 344 (the nearest multiple of 8 to $\frac{8}{3} \times 128$) without bias so your total parameter count stays right around ~814K parameters (slightly leaner and more expressive than your original 834,816).
- Flash Attention (F.scaled_dot_product_attention): Replaces the manual attention matrix and causal mask buffer with PyTorch's fused SDPA (is_causal=True), which maps cleanly to Apple Metal kernels.

## Params

For pretraining your ~814K-parameter character-level ABC model on IrishMAN using your MacBook Pro with Apple Silicon (mps), switch to block_size = 256 and batch_size = 64 (with learning_rate = 6e-4).

Why These Exact Values Work Best

- block_size = 256 (up from 128):
	- Musical Structure: An average Irish folk tune in ABC notation is ~250–450 characters long (headers + A-part + B-part). At 128, the model forgets the key signature (K:) and opening motif before finishing the tune. At 256, it captures full A/B phrase transitions cleanly.
	- Why not 512 yet? Your dataset splits tunes into fixed block_size chunks ((len(self.data) - 1) // block_size). At 256, tunes fit comfortably without excessive cross-tune boundary noise, and attention stays very fast.
- batch_size = 64 (up from 8):
	- Metal GPU Utilization: At n_embd = 128 and batch_size = 8, each step processes only 1,024 tokens, meaning Python and MPS kernel-launch overhead takes more time than the actual math. Increasing to 64 (16,384 tokens per step) saturates your MacBook's GPU cores and cuts epoch training time by roughly 4x–5x.
	- Memory Footprint: Even with block_size = 256 and batch_size = 64, activations for an 814K-parameter model use well under 150 MB of unified memory.
- learning_rate = 6e-4 (up from 3e-4):
	- Because you are increasing the batch size by 8x (smoother gradients) and training a small model with RMSNorm + SwiGLU, 3e-4 will converge noticeably slower per epoch. Raising learning_rate to 6e-4 (ideally paired with cosine decay) restores fast convergence.

## Train

Update train.py with cosine learning rate decay (with linear warmup), gradient clipping (1.0), and bfloat16 autocast tailored for Apple Silicon (mps).

Key Upgrades in train.py

- bfloat16 Autocast (torch.amp.autocast): Accelerates matrix multiplications on Apple Silicon GPUs while keeping master weights in float32 (no GradScaler needed for bfloat16). Falls back cleanly to float32 if running on CPU.
- Warmup + Cosine LR Schedule (LambdaLR): Warms up for the first 3% of steps (stabilizing early gradients at lr = 6e-4), then decays smoothly to 10% of peak LR (6e-5) by the final epoch for cleaner musical structure.
- Gradient Clipping (clip_grad_norm_): Caps gradient norms at 1.0 to prevent occasional loss spikes on unusual ABC tokens or long ornament chains.
- Checkpoint Compatibility: Saves and restores scheduler_state_dict so resuming mid-training preserves the exact learning rate curve.