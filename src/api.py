# PYTHONPATH=src uvicorn api:app --host 0.0.0.0 --port 8000
# http://localhost:8000/docs

from contextlib import asynccontextmanager
import os
from typing import cast
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
import numpy as np
from numpy.random import Generator
import onnxruntime as ort
from pydantic import BaseModel, Field

from tokenizer import CharTokenizer

BLOCK_SIZE = 384
N_EMBD = 256
N_HEAD = 8
N_LAYER = 6
HEAD_DIM = N_EMBD // N_HEAD
TOKENIZER_FILE = "transformer_data/tokenizer.json"
ONNX_MODEL_FILE = "transformer_data/abc_kv.onnx"

ml_context = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    tokenizer = CharTokenizer.load(TOKENIZER_FILE)

    # Configure single-threaded execution to prevent thread contention on 0.1 vCPU
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        ONNX_MODEL_FILE,
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )

    ml_context["session"] = session
    ml_context["tokenizer"] = tokenizer
    yield
    ml_context.clear()


app = FastAPI(title="Scaled Folk ABC Generator API", lifespan=lifespan)

raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        default='X:3\nT:Tune\nM:3/4\nQ:1/4=200\nK:C\n|:"C"',
        description="Starting ABC notation",
    )
    max_new_tokens: int = Field(default=500, ge=1, le=2048)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int | None = Field(default=15, ge=1)
    seed: int | None = Field(default=None, ge=0, examples=[None])


class GenerateResponse(BaseModel):
    abc_notation: str
    tokens_generated: int


def _sample_next_token(
    rng: Generator, logits: np.ndarray, temperature: float, top_k: int | None
) -> int:
    """Fast NumPy temperature + top-k sampling on 1D logits array."""
    scaled = logits / temperature
    if top_k is not None and top_k < scaled.shape[0]:
        top_idx = np.argpartition(scaled, -top_k)[-top_k:]
        top_logits = scaled[top_idx]
        top_logits -= np.max(top_logits)
        probs = np.exp(top_logits)
        probs /= np.sum(probs)
        return int(rng.choice(top_idx, p=probs))

    scaled -= np.max(scaled)
    probs = np.exp(scaled)
    probs /= np.sum(probs)
    return int(rng.choice(len(scaled), p=probs))


def _run_generation(request: GenerateRequest) -> tuple[str, int]:
    session: ort.InferenceSession = ml_context["session"]
    tokenizer: CharTokenizer = ml_context["tokenizer"]

    bos_id = tokenizer.get_token_id("<bos>")
    eos_id = tokenizer.get_token_id("<eos>")

    try:
        prompt_ids = tokenizer.encode(request.prompt) if request.prompt else []
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt contains unsupported character not in vocabulary: {e}",
        )

    input_ids = [bos_id] + prompt_ids
    generated_ids = list(input_ids)

    # 1. Prefill phase: empty initial KV-cache (past_len = 0)
    cond_ids = input_ids[-BLOCK_SIZE:]
    idx = np.array([cond_ids], dtype=np.int64)
    past_k = np.zeros((N_LAYER, 1, N_HEAD, 0, HEAD_DIM), dtype=np.float32)
    past_v = np.zeros((N_LAYER, 1, N_HEAD, 0, HEAD_DIM), dtype=np.float32)

    try:
        logits, past_k, past_v = session.run(
            None, {"idx": idx, "past_k": past_k, "past_v": past_v}
        )

        rng = np.random.default_rng(request.seed)

        # 2. Decode phase: 1 token per step
        for _ in range(request.max_new_tokens):
            next_id = _sample_next_token(
                rng=rng,
                logits=cast(np.ndarray, logits)[0, -1, :],
                temperature=request.temperature,
                top_k=request.top_k,
            )
            generated_ids.append(next_id)
            if next_id == eos_id:
                break

            next_idx = np.array([[next_id]], dtype=np.int64)
            logits, past_k, past_v = session.run(
                None, {"idx": next_idx, "past_k": past_k, "past_v": past_v}
            )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    abc_text = tokenizer.decode(generated_ids).replace("<bos>", "").replace("<eos>", "")
    tokens_generated = len(generated_ids) - len(input_ids)
    return abc_text, tokens_generated


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/generate", response_model=GenerateResponse)
def generate_tune(request: GenerateRequest):
    abc_text, tokens_generated = _run_generation(request)
    return GenerateResponse(
        abc_notation=abc_text,
        tokens_generated=tokens_generated,
    )


@app.post("/generate-abc", response_class=PlainTextResponse)
def generate_tune_plain(request: GenerateRequest):
    abc_text, _ = _run_generation(request)
    return abc_text


def _stream_tokens(request: GenerateRequest, prompt_ids: list[int]):
    session: ort.InferenceSession = ml_context["session"]
    tokenizer: CharTokenizer = ml_context["tokenizer"]

    bos_id = tokenizer.get_token_id("<bos>")
    eos_id = tokenizer.get_token_id("<eos>")

    # Yield the initial prompt immediately
    if request.prompt:
        yield request.prompt

    input_ids = [bos_id] + prompt_ids
    cond_ids = input_ids[-BLOCK_SIZE:]
    idx = np.array([cond_ids], dtype=np.int64)
    past_k = np.zeros((N_LAYER, 1, N_HEAD, 0, HEAD_DIM), dtype=np.float32)
    past_v = np.zeros((N_LAYER, 1, N_HEAD, 0, HEAD_DIM), dtype=np.float32)

    logits, past_k, past_v = session.run(
        None, {"idx": idx, "past_k": past_k, "past_v": past_v}
    )

    rng = np.random.default_rng(request.seed)

    for _ in range(request.max_new_tokens):
        next_id = _sample_next_token(
            rng=rng,
            logits=cast(np.ndarray, logits)[0, -1, :],
            temperature=request.temperature,
            top_k=request.top_k,
        )
        if next_id == eos_id:
            break

        yield tokenizer.decode([next_id])

        next_idx = np.array([[next_id]], dtype=np.int64)
        logits, past_k, past_v = session.run(
            None, {"idx": next_idx, "past_k": past_k, "past_v": past_v}
        )


@app.post("/generate-stream")
def generate_tune_stream(request: GenerateRequest):
    tokenizer: CharTokenizer = ml_context["tokenizer"]
    try:
        prompt_ids = tokenizer.encode(request.prompt) if request.prompt else []
    except KeyError as e:
        raise HTTPException(
            status_code=400,
            detail=f"Prompt contains unsupported character not in vocabulary: {e}",
        )

    return StreamingResponse(
        _stream_tokens(request, prompt_ids),
        media_type="text/plain; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # Prevents reverse proxies (like Render/Nginx) from buffering chunks
        },
    )
