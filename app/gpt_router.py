"""FastAPI routes for the mini-GPT: compare the base model with the RL-tuned one."""

from typing import Literal

from fastapi import APIRouter, HTTPException, Query

from app.gpt_service import generate

router = APIRouter(prefix="/gpt", tags=["Mini-GPT (RL post-trained)"])


@router.get("/generate")
def gpt_generate(
    prompt: str = Query("what did the count of monte cristo do", description="Question or text to respond to"),
    model: Literal["rl", "base"] = Query("rl", description="rl = post-trained with RL, base = original GPT"),
    temperature: float = Query(0.7, gt=0, le=2.0),
    seed: int | None = Query(None, description="Optional seed for reproducible output"),
):
    try:
        return generate(prompt, which=model, temperature=temperature, seed=seed)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
