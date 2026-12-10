import os

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

app = FastAPI(title="Kids Story V2 — kiểm tra model local")
MODEL_URL = os.getenv("STORY_MODEL_URL", "http://127.0.0.1:8080").rstrip("/")


class ModelTest(BaseModel):
    prompt: str = Field(min_length=1, max_length=1200)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Nhập nội dung thử.")
        return value


@app.post("/api/model-test")
def model_test(request: ModelTest):
    try:
        response = httpx.post(
            f"{MODEL_URL}/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": request.prompt}],
                "max_tokens": 384,
            },
            timeout=httpx.Timeout(120.0, connect=3.0),
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
        return {
            "draft": choice["message"]["content"],
            "finish_reason": choice["finish_reason"],
            "review_status": "pending",
        }
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Qwen3 phản hồi quá lâu.") from exc
    except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(502, "Không nhận được phản hồi hợp lệ từ Qwen3.") from exc