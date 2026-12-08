# ABC Folk Music Transformer

A lightweight, decoder-only Transformer trained from scratch in PyTorch to generate symbolic folk music in **ABC notation**. Built with modern architectural upgrades—**Rotary Positional Embeddings (RoPE)**, **RMSNorm**, **SwiGLU**, and **Sliding-Window KV-Caching**—trained on **Apple Silicon (MPS / Metal)** and exported to **INT8-quantized ONNX Runtime** for fast, dependency-light CPU inference.

**Generated examples, converted to mp3**:\
[01](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/01.mp3?raw=true)&nbsp;
[02](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/02.mp3?raw=true)&nbsp;
[03](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/03.mp3?raw=true)&nbsp;
[04](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/04.mp3?raw=true)&nbsp;
[05](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/05.mp3?raw=true)&nbsp;
[06](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/06.mp3?raw=true)&nbsp;
[07](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/07.mp3?raw=true)&nbsp;
[08](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/08.mp3?raw=true)&nbsp;
[09](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/09.mp3?raw=true)&nbsp;
[10](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/10.mp3?raw=true)&nbsp;
[11](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/11.mp3?raw=true)&nbsp;
[12](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/12.mp3?raw=true)<br>
[A Jingle Bells Variation](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/mp3/13.mp3?raw=true)

---

## Highlights & Benchmarks

Trained on the **IrishMAN** dataset (`sander-wood/irishman`, ~216K folk tunes) using a 98-token character-level vocabulary (`95` ABC characters + `<bos>`, `<eos>`, `<pad>`).

### Model Variants

| Model Variant | `n_embd` | `n_head` | `n_layer` | `block_size` | Parameters | Best Val Loss | Bits / Char |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Micro** | 128 | 4 | 4 | 256 | 816,768 | 0.7435 | 1.07 |
| **Scaled Folk v1** | **256** | **8** | **6** | **384** | **4,796,672** | **0.6187** | **0.89** |

### Inference Optimization & Fidelity Benchmarks (4.80M Model)

To serve the model in constrained CPU environments (such as 0.1 vCPU containers) without sacrificing musical coherence, the inference pipeline combines **unrotated-key KV-caching**, **ONNX graph export**, and **dynamic INT8 quantization**:

| Runtime / Format | Precision | KV-Cache | Validation Loss | Perplexity | Model Size | Single-Thread CPU Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch (Baseline)** | FP32 | No | `0.6187` | `1.86` | ~19.2 MB | 92.3 tok/s |
| **PyTorch (Cached)** | FP32 | Yes | `0.6187` | `1.86` | ~19.2 MB | **1,111.8 tok/s** (~12x speedup) |
| **ONNX Runtime** | FP32 | Yes | `0.6188` | `1.86` | ~19.2 MB | Native C++ graph execution |
| **ONNX Runtime (Prod)** | **INT8** | **Yes** | **`0.6209`** | **`1.86`** | **~5.0 MB** | Zero-PyTorch runtime (~140 MB Docker image) |

### Musical Capabilities & Limitations (4.80M Model)

Given the compact 4.80M parameter budget, these capabilities hold reliably across **~75–80% of generation runs** (at `temperature=0.8`, `top_k=15`):

* **Meter & Bar Counting:** Usually generates rhythmically accurate measures across `4/4` (reels/marches), `3/4` (waltzes), `6/8` (jigs), and pickup bars (anacrusis).
* **Long-Range Form:** Frequently recalls opening motifs across 8-bar sections, repeat markers (`|: ... :|`), and first/second endings (`1 ... :|2 ...`).
* **Functional Harmony & Modulations:** Produces diatonic chord accompaniments (`"C"`, `"G7"`, `"Am"`, `"F"`), secondary dominants, and mid-tune key changes (`[K:F]`, `[K:C]`).
* **Known Failure Modes (~20–25% of runs):** The model may occasionally drift from the prompted time signature (e.g., falling back to `4/4` rhythms despite an `M:3/4` header), fall into repetitive loops, or lose structural coherence on longer continuations.

---

## Architecture & Inference Design

Instead of legacy GPT-2 components (learned absolute positional embeddings, LayerNorm, GELU MLP), this model adopts modern LLM design choices tailored to relative musical intervals and low-latency inference:

* **Tokenization (`tokenizer.py`):** Character-level tokenizer (`vocab_size = 98`) preserving exact beat durations, bar lines (`|`), accidentals (`^`, `_`, `=`), and chord quotes.
* **Sliding-Window RoPE + KV-Cache (`components.py`, `rope.py`):** Caches raw, **unrotated** Key and Value tensors up to `block_size = 384` and applies split-half Rotary Positional Embeddings dynamically over the active window `[0 .. k_len - 1]` on each step. This drops linear projections from `O(T²)` to `O(T)` during decoding while keeping relative positional distances mathematically exact even when generating tunes longer than 384 tokens.
* **ONNX-Compatible RMSNorm (`components.py`):** Custom parameter-matched `RMSNorm` module (`weight` state key) enabling clean export to ONNX opset 17 alongside native PyTorch compatibility.
* **Feed-Forward Network (`components.py`):** **SwiGLU** (`hidden_dim = 688`, rounded to a multiple of 8 for Metal and CPU SIMD kernel alignment).
* **ONNX Export & INT8 Quantization (`export_onnx.py`):** Packs per-layer KV caches into unified dynamic-axis tensors (`past_k`, `past_v`) and applies `quantize_dynamic` (`QInt8`), shrinking the model to ~5 MB and removing PyTorch from the production container.

---

## Project Structure

```text
src
├── config/
│   └── cfg.py          # Model dimensions, batch size, learning rate, and MPS device config
├── api.py              # FastAPI server powered by ONNX Runtime (/generate, /generate-abc, /generate-stream)
├── tokenizer.py        # Character-level tokenizer builder, encoder, and JSON serializer
├── dataset.py          # IrishMAN loader with epoch-level random chunk offset shifting
├── rope.py             # Precomputed RoPE frequencies and split-half rotation helpers
├── components.py       # RMSNorm, CausalSelfAttention (with KV-cache), SwiGLUMLP, Block, and ABCTransformer
├── train.py            # AdamW + warmup/cosine LR schedule, bfloat16 autocast, checkpointing
├── generate.py         # Local PyTorch autoregressive ABC music generation with temperature & top-k sampling
├── extract_weights.py  # Extracts clean inference weights from training checkpoints
├── export_onnx.py      # Exports KV-cached model to ONNX FP32 and quantizes to ONNX INT8
├── eval_onnx.py        # Evaluates validation cross-entropy loss across PyTorch FP32, ONNX FP32, and ONNX INT8
└── benchmark.py        # Benchmarks single-thread CPU throughput with and without KV-caching
transformer_data        # Directory for checkpoints, PyTorch/ONNX weights, and tokenizer vocabulary
examples                # Examples of generated tunes
train_reports           # Training and validation loss logs
```

---

## Getting Started

### 1. Environment Setup
Requires Python 3.10+ (with Apple Silicon `mps` support for local training):

```bash
# Full development, training, and ONNX export environment
pip install torch datasets tqdm fastapi uvicorn[standard] onnx onnxruntime numpy

# Lightweight production inference only (no PyTorch required)
pip install onnxruntime numpy fastapi uvicorn[standard] pydantic
```

The repository includes the pre-built vocabulary (`tokenizer.json`), PyTorch weights (`inference_weights_384_4.8m.pth`), and quantized ONNX model (`abc_kv.onnx`). To jump straight to generation, skip to **#5: Generate Tunes** or **#6: Web API**.

### 2. Build the Vocabulary
Downloads `sander-wood/irishman` and saves `transformer_data/tokenizer.json`:

```bash
PYTHONPATH=src python src/tokenizer.py
```

### 3. Train the Model
Configure hyperparameters in `src/config/cfg.py` and launch pretraining (automatically saves `checkpoint_*.pth` and `best_checkpoint_*.pth` after each epoch):

```bash
PYTHONPATH=src python src/train.py
```

**Training Features (`train.py`):**
* **Random Chunk Offsets:** Shifts sequence start boundaries every epoch (`set_random_offset()`) so the model sees varied phrase alignments.
* **Apple Silicon Acceleration:** Uses `torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)` and gradient clipping (`max_norm = 1.0`).
* **Cosine Learning Rate Decay:** 3% linear warmup followed by cosine decay down to `10%` of peak LR, with decoupled weight decay (`0.01` on 2D weights only).

### 4. Extract Weights, Export ONNX & Verify Loss

1. **Extract clean inference weights** from a training checkpoint:
   ```bash
   PYTHONPATH=src python src/extract_weights.py
   ```
2. **Export to ONNX and quantize to INT8** (produces `abc_kv_fp32.onnx` and `abc_kv.onnx`):
   ```bash
   PYTHONPATH=src python src/export_onnx.py
   ```
3. **Verify validation loss** across PyTorch FP32, ONNX FP32, and ONNX INT8:
   ```bash
   PYTHONPATH=src python src/eval_onnx.py
   ```

### 5. Generate Tunes Locally
Edit the ABC header prompt in `src/generate.py` (steering meter `M:`, unit length `L:`, rhythm `R:`, or key `K:`) and run:

```bash
PYTHONPATH=src python src/generate.py
```

### 6. Web API (ONNX Runtime + Streaming)
Start the FastAPI server (uses `abc_kv.onnx` with single-threaded ONNX Runtime for zero thread contention):

```bash
PYTHONPATH=src uvicorn api:app --host 0.0.0.0 --port 8000
```

* **Interactive Swagger Docs:** `http://localhost:8000/docs`
* **Endpoints:**
  * `POST /generate` — Returns JSON with `abc_notation` and `tokens_generated`
  * `POST /generate-abc` — Returns raw plain-text ABC notation
  * `POST /generate-stream` — Streams generated ABC characters live via chunked transfer
  * `GET /health` — Health check endpoint for container orchestrators

Test live character streaming with `curl -N`:

```bash
curl -N -X POST "http://localhost:8000/generate-stream" \
  -H "Content-Type: application/json" \
  -d '{
        "prompt": "X:3\nT:Tune\nM:3/4\nQ:1/4=200\nK:C\n|:\"C\"",
        "max_new_tokens": 1500,
        "temperature": 0.8,
        "top_k": 15,
        "seed": 1
      }'
```

### 7. Containerize
The production `Dockerfile` packages only the ONNX runtime, tokenizer, and `abc_kv.onnx` (~140 MB image without PyTorch):

```bash
docker build -t folk-abc-api .
docker run --rm -p 8000:8000 --name folk-api folk-abc-api
```

---

## Sample Output

**Prompt:**
```abc
X:3
T:Tune
M:3/4
K:C
|"C"
```

**Generated Continuation (`inference_weights_384_4.8m.pth`, `temperature=0.8`, `top_k=15`):**
```abc
X:3
T:Tune
M:3/4
K:C
|"C" [gc]2 ec ec |"G7" g2 fd B2 | GB dB dB |"C" ag ge c2 | [gc]2 ec ec |"G7" g2 fd B2 | 
 Bc BG AB |"C" c2 c2 z2 ::"G7" dG BG AB |"C" ce ge c2 |"G7" g3 g g2 |"C" g2 ec ec |"G7" dG BG AB | 
"C" ce ge c2 |"G7" g3 g g2 |1"C" c2 c2 z2 :|2"C" c2 c2 z!fine! |:[K:F]"C7" c2 BA GB |"F" A2 FA c2 | 
"C7" B2 EG B2 |"F" dc Ac f2 |"C7" c2 BA GB |"F" A2 FA c2 |"C7" E2 GB eg |1"F" f2 f2 z2 :|2 
"F" f2 f2 z2 |:[K:C]"C" e2 B2 B2 | cB cd ef |"G7" g2 ^fg ag |"C" e2 c'2 b2 | e2 B2 B2 | cB cd ef | 
"G7" g2 df Bd |"C" c2 c2 z2 :|
```

---

## Rendering ABC to Audio

Online browser tools for instant sheet music rendering and MIDI playback:
* [ABC RectangleRed](https://abc.rectanglered.com)
* [Michael Eskin's ABC Transcription Tools](https://michaeleskin.com/abctools/abctools.html)

To convert generated `.abc` tunes into playable MIDI or WAV files locally on macOS:

```bash
brew install abcmidi fluid-synth
abc2midi tune.abc -o tune.mid
```

---

## Roadmap

* **Client-Side WebAssembly Inference (`onnxruntime-web`):** Run `abc_kv.onnx` (~5 MB) directly in the browser via WASM for zero-latency, offline-capable generation.
* **Header-Pinned Context Window:** Keep initial metadata headers (`X:`, `M:`, `L:`, `K:`) pinned during long generations beyond `block_size = 384`.
* **Bar-Aware BPE Tokenizer:** Experiment with a 512–1,024 token domain BPE tokenizer to double effective context length while preserving bar boundaries.
* **Best-of-N Validator:** Filter generated candidates using `abc2midi` syntax/meter checks before rendering audio.
