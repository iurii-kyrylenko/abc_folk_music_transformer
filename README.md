# ABC Folk Music Transformer

A lightweight, decoder-only Transformer trained from scratch in PyTorch to generate symbolic folk music in **ABC notation**. Built with modern architectural upgrades—**Rotary Positional Embeddings (RoPE)**, **RMSNorm**, **SwiGLU**, and **Fused Scaled Dot-Product Attention (SDPA)**—and optimized for **Apple Silicon (MPS / Metal)**.

**Examples**:
&nbsp;&nbsp;[01](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_01.mp3?raw=true)
&nbsp;&nbsp;[02](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_02.mp3?raw=true)
&nbsp;&nbsp;[03](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_03.mp3?raw=true)
&nbsp;&nbsp;[04](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_04.mp3?raw=true)
&nbsp;&nbsp;[05](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_05.mp3?raw=true)
&nbsp;&nbsp;[06](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_06.mp3?raw=true)
&nbsp;&nbsp;[07](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_07.mp3?raw=true)
&nbsp;&nbsp;[08](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_08.mp3?raw=true)
&nbsp;&nbsp;[09](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_09.mp3?raw=true)
&nbsp;&nbsp;[10](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_10.mp3?raw=true)
&nbsp;&nbsp;[11](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_11.mp3?raw=true)
&nbsp;&nbsp;[12](https://cdn.jsdelivr.net/gh/iurii-kyrylenko/abc_folk_music_transformer@main/examples/example_12.mp3?raw=true)

---

## Highlights & Benchmarks

Trained on the **IrishMAN** dataset (`sander-wood/irishman`, ~216K folk tunes) using a 98-token character-level vocabulary (`95` ABC characters + `<bos>`, `<eos>`, `<pad>`).

| Model Variant | `n_embd` | `n_head` | `n_layer` | `block_size` | Parameters | Best Val Loss | Bits / Char |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Micro** | 128 | 4 | 4 | 256 | 816,768 | 0.7435 | 1.07 |
| **Scaled Folk v1** | **256** | **8** | **6** | **384** | **4,796,672** | **0.6187** | **0.89** |

### Musical Capabilities (4.80M Model)
* **Strict Meter & Bar Counting:** Generates rhythmically accurate measures across `4/4` (reels/marches), `3/4` (waltzes), `6/8` (jigs), and pickup bars (anacrusis).
* **Long-Range Form:** Recalls opening motifs across 8-bar sections, repeat markers (`|: ... :|`), and first/second endings (`1 ... :|2 ...`).
* **Functional Harmony & Modulations:** Produces diatonic chord accompaniments (`"C"`, `"G7"`, `"Am"`, `"F"`), secondary dominants, and mid-tune key changes (`[K:F]`, `[K:C]`).

---

## Architecture

Instead of legacy GPT-2 components (learned absolute positional embeddings, LayerNorm, GELU MLP), this model adopts modern LLM design choices tailored to relative musical intervals and Apple Metal execution:

* **Tokenization (`tokenizer.py`):** Character-level tokenizer (`vocab_size = 98`) preserving exact beat durations, bar lines (`|`), accidentals (`^`, `_`, `=`), and chord quotes.
* **Positional Encoding (`rope.py`):** Split-half **RoPE** applied to Query and Key projections so attention scores naturally capture relative distances between notes and repeating phrases.
* **Normalization (`components.py`):** Native `nn.RMSNorm` for fast, bias-free stabilization on MPS.
* **Feed-Forward Network (`components.py`):** **SwiGLU** (`hidden_dim = 688`, rounded to a multiple of 8 for Metal kernel alignment).
* **Attention (`components.py`):** `F.scaled_dot_product_attention(..., is_causal=True)` using PyTorch's fused Metal kernels.

---

## Project Structure

```text
src
├── config.cfg.py       # Model dimensions, batch size, learning rate, and MPS device config
├── api.py              # Web api
├── tokenizer.py        # Character-level tokenizer builder, encoder, and JSON serializer
├── dataset.py          # IrishMAN loader with epoch-level random chunk offset shifting
├── rope.py             # Precomputed RoPE frequencies and split-half rotation helpers
├── components.py       # CausalSelfAttention, SwiGLUMLP, Block, and ABCTransformer
├── train.py            # AdamW + warmup/cosine LR schedule, bfloat16 autocast, checkpointing
├── generate.py         # Autoregressive ABC music generation with temperature & top-k sampling
└── extract_weights.py  # A tool to extract weights from checkpoint file
transformer_data        # Directory to store checkpoints, weights and tokenizer vocabulary
examples                # Examples of generated tunes
train_repors            # Dynamic of losses during training
```

---

## Getting Started

### 1. Environment Setup
Requires Python 3.10+ and PyTorch with Apple Silicon (`mps`) support:

```bash
pip install torch datasets tqdm uvicorn fastapi
```

The repository includes the tokenizer data and weights of trained models.
To quick start go directly to the step [**#5: Generate Tunes"**](#5-generate-tunes).

### 2. Build the Vocabulary
Downloads `sander-wood/irishman` and saves `tokenizer.json`:

```bash
python tokenizer.py
```

### 3. Train the Model
Configure hyperparameters in `config.py` and launch pretraining (automatically saves `checkpoint_*.pth` and `best_checkpoint_*.pth` after each epoch):

```bash
python train.py
```

**Training Features (`train.py`):**
* **Random Chunk Offsets:** Shifts sequence start boundaries every epoch (`set_random_offset()`) so the model sees varied phrase alignments.
* **Apple Silicon Acceleration:** Uses `torch.amp.autocast(device_type="mps", dtype=torch.bfloat16)` and gradient clipping (`max_norm = 1.0`).
* **Cosine Learning Rate Decay:** 3% linear warmup followed by cosine decay down to `10%` of peak LR, with decoupled weight decay (`0.01` on 2D weights only).


### 4. Extract model weights from the checkpoint
We need only model weights at inference stage. To extract them from a large checpoint file run:

```bash
python extract_eights.py
```

### 5. Generate Tunes
Edit the ABC header prompt in `generate.py` (steering meter `M:`, unit length `L:`, rhythm `R:`, or key `K:`) and run:

```bash
python generate.py
```

### 6. Web API
Start web server:

```bash
PYTHONPATH=src uvicorn api:app --host 0.0.0.0 --port 8000
```

Open page: http://localhost:8000/docs

To test `/generate-stream` endpoit run:

```bash
 curl -N -X POST "http://localhost:8000/generate-stream" \
  -H "Content-Type: application/json" \
  -d '{
        "prompt": "X:3\nT:Tune\nM:3/4\nQ:1/4=200\nK:C\n|:\"C\"",
        "max_new_tokens": 1000,
        "temperature": 0.8,
        "top_k": 15
      }'
```

### 7. Containerize
Build image:

```bash
docker build -t folk-abc-api .
```

Run container:

```bash
docker run -p 8000:8000 --name folk-api folk-abc-api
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

There are a lot of online tools, e.g.
- https://abc.rectanglered.com
- https://michaeleskin.com/abctools/abctools.html

To convert generated `.abc` tunes into playable MIDI or WAV files on macOS:

```bash
brew install abcmidi fluid-synth
abc2midi tune.abc -o tune.mid
```

---

## Roadmap

* **Header-Pinned Context Window:** Keep initial metadata headers (`X:`, `M:`, `L:`, `K:`) pinned during long generations beyond `block_size = 384`.
* **Bar-Aware BPE Tokenizer:** Experiment with a 512–1,024 token domain BPE tokenizer to double effective context length while preserving bar boundaries.
* **Best-of-N Validator:** Filter generated candidates using `abc2midi` syntax/meter checks before rendering audio.
