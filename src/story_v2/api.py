"""FastAPI interface for the guarded Base/SFT/Tiny M8 inference service."""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from .demo import DemoService, read
from .demo_runtime import RuntimeFailure


class GenerateRequest(BaseModel):
    """Only story preferences cross the API boundary; model paths stay server-side."""
    model_config = ConfigDict(extra="forbid")
    topic: str = Field(strict=True, min_length=1, max_length=200)
    characters: str = Field(strict=True, min_length=1, max_length=300)
    lesson: str = Field(strict=True, min_length=1, max_length=300)
    length: Literal["ngắn", "vừa"] = "vừa"
    model: Literal["Base", "SFT", "Tiny"]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: str = Field(strict=True, min_length=32, max_length=32)
    vote: Literal["like", "dislike"]
    reason: Literal["tiếng Việt", "sai yêu cầu", "khó hiểu", "chưa phù hợp tuổi", "khác"]
    comment: str = Field(default="", strict=True, max_length=1000)
    consent: bool = False


def create_app(root: str | Path, cfg: dict, service: DemoService | None = None,
               static_dir: str | Path | None = None) -> FastAPI:
    """Create an app around M8's guarded service; injectable service aids local tooling."""
    project_root = Path(root).resolve()
    demo = service or DemoService(project_root, cfg)
    receipts: OrderedDict[str, tuple[float, dict]] = OrderedDict()
    receipt_ttl_seconds = 30 * 60
    max_receipts = 32

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        # Release the one model worker when a local API process is stopped cleanly.
        try:
            demo.runtime.close()
        except RuntimeFailure:
            pass

    app = FastAPI(title="Kids Story V2 API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def safe_validation_error(_request: Request, error: RequestValidationError):
        # Pydantic's error context can contain rejected values, so return field names only.
        fields = sorted({".".join(str(part) for part in item["loc"] if part != "body")
                         for item in error.errors()})
        return JSONResponse(status_code=422, content={
            "status": "invalid_request",
            "message": "Vui lòng kiểm tra các trường đã nhập.",
            "fields": fields,
        })

    @app.get("/api/v1/health")
    def health():
        # This confirms the API process only; it does not claim GPU/model readiness.
        return {"status": "ok", "runtime": demo.runtime.state}

    @app.get("/api/v1/models")
    def models():
        labels = {
            "Base": ("Qwen gốc", "Model nền chưa fine-tune."),
            "SFT": ("Qwen đã tinh chỉnh QLoRA", "Adapter SFT đã lưu."),
            "Tiny": ("Transformer tự xây", "Model học tập; có thể sinh câu chưa mạch lạc."),
        }
        return {"models": [
            {"id": key, "name": labels[key][0], "description": labels[key][1],
             "available": demo.versions.get(key) != "missing"}
            for key in ("Base", "SFT", "Tiny")
        ]}

    @app.get("/api/v1/status")
    def status():
        state = demo.runtime.state
        return {"state": state, "model": demo.runtime.model,
                "waiting": len(demo.runtime.waiting), "active": demo.runtime.active}

    @app.post("/api/v1/generate")
    def generate(payload: GenerateRequest):
        # FastAPI runs this sync endpoint in a threadpool while Runtime controls GPU admission.
        try:
            result = demo.generate_result(payload.topic, payload.characters, payload.lesson,
                                          payload.length, payload.model)
        except RuntimeFailure as error:
            code = str(error)
            status_code = 429 if code == "queue_full" else 504 if code in ("queue_timeout", "generation_timeout") else 503
            messages = {
                "queue_full": "Hàng đợi đã đầy. Bạn thử lại sau nhé.",
                "queue_timeout": "Đã hết thời gian chờ. Bạn thử lại sau nhé.",
                "generation_timeout": "Tạo truyện quá thời hạn; kết quả đã được hủy.",
                "worker_unavailable_restart_runtime": "Worker chưa dừng được. Cần khởi động lại runtime.",
            }
            raise HTTPException(status_code=status_code, detail={
                "status": "error", "error_code": code if code in messages else "runtime_error",
                "message": messages.get(code, "Worker lỗi hoặc mất kết nối. Kiểm tra runtime rồi thử lại."),
            }) from None

        response = {key: result[key] for key in (
            "request_id", "model", "status", "decision", "reason_codes", "quality_flags",
            "error_code", "story", "message", "elapsed_seconds")}
        # Guard block/review/error never carries a story. Keep the invariant at the API edge too.
        if result["status"] != "output_allow":
            response["story"] = ""
        receipt = result.get("_receipt")
        if receipt is not None:
            now = time.monotonic()
            for key, (created, _value) in list(receipts.items()):
                if now - created > receipt_ttl_seconds:
                    receipts.pop(key, None)
            receipts[result["request_id"]] = (now, receipt)
            receipts.move_to_end(result["request_id"])
            while len(receipts) > max_receipts:
                receipts.popitem(last=False)
        if result.get("error_code"):
            code = result["error_code"]
            status_code = 429 if code == "queue_full" else 504 if code in ("queue_timeout", "generation_timeout") else 422 if code == "invalid_length" else 503
            raise HTTPException(status_code=status_code, detail={
                "status": "unavailable" if status_code == 503 else "error",
                "error_code": code, "message": result["message"],
                "request_id": result["request_id"],
            })
        return response

    @app.post("/api/v1/feedback")
    def feedback(payload: FeedbackRequest):
        item = receipts.pop(payload.request_id, None)
        if item is None or time.monotonic() - item[0] > receipt_ttl_seconds:
            raise HTTPException(status_code=404, detail={
                "status": "unavailable", "message": "Không còn yêu cầu hợp lệ để gắn phản hồi."})
        message = demo.feedback(item[1], payload.vote, payload.reason, payload.comment, payload.consent)
        return {"status": "saved", "message": message}

    # The exported Next.js app is served from this same origin in Colab/local demo mode.
    frontend = Path(static_dir) if static_dir else project_root / "web" / "out"
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="web")
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/demo_m8.json")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--web-dist", default=None)
    args = parser.parse_args()
    root = Path(args.root).resolve()
    cfg = read(root / args.config)
    import uvicorn
    uvicorn.run(create_app(root, cfg, static_dir=args.web_dist), host=args.host,
                port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
