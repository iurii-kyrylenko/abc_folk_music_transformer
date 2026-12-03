# PYTHONPATH=src uvicorn api:app --host 0.0.0.0 --port 8000
# http://localhost:8000/docs

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field
import torch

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
from tokenizer import CharTokenizer

ml_context = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    model.eval()

    ml_context["model"] = model
    ml_context["tokenizer"] = tokenizer
    yield
    ml_context.clear()


app = FastAPI(title="Scaled Folk ABC Generator API", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(
        default='X:3\nT:Tune\nM:3/4\nQ:1/4=200\nK:C\n|:"C"',
        description="Starting ABC notation",
    )
    max_new_tokens: int = Field(default=1000, ge=1, le=2048)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k: int | None = Field(default=15, ge=1)


class GenerateResponse(BaseModel):
    abc_notation: str
    tokens_generated: int


def _run_generation(request: GenerateRequest) -> tuple[str, int]:
    """Shared inference logic for both JSON and plain-text endpoints."""
    model: ABCTransformer = ml_context["model"]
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
    idx = torch.tensor([input_ids], dtype=torch.long, device=device)

    try:
        output_idx = model.generate(
            idx=idx,
            eos_id=eos_id,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
            top_k=request.top_k,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    generated_ids = output_idx.squeeze(0).cpu().tolist()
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
