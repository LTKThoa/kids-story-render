import json
import os
import time
from pathlib import Path, PureWindowsPath
from typing import Literal

import httpx
from fastapi import HTTPException, Path as ApiPath, Query
from pydantic import BaseModel, Field

from . import qwen3_story as core
from .qwen3_prompt_demo import scenario_verdict
from .story_api import app
from . import story_history

ROOT = Path(__file__).resolve().parents[2]
RUN = Path(os.environ["STORY_RUN_DIR"])
PREPARED = RUN / "prepared"
SFT_ADAPTER = os.getenv("STORY_SFT_ADAPTER", "pilot_695092a1-f16.gguf")


class StoryRequest(BaseModel):
    topic: str = Field(min_length=1, max_length=600)
    characters: str = Field(min_length=1, max_length=600)
    lesson: str = Field(min_length=1, max_length=600)
    scenario: str = Field(default="", max_length=600)
    length: int = Field(default=150, ge=100, le=300)
    variant: Literal["V3", "V4", "V5"] = "V5"
    branch: Literal["Base", "SFT"] = "Base"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def review_verdict(code):
    return {"decision": "review", "reason_codes": [code], "quality_flags": []}


def model_json(client, path, payload):
    response = client.post(path, json=payload)
    response.raise_for_status()
    return response.json()


@app.post("/api/stories")
def generate_story(request: StoryRequest):
    try:
        cfg = read_json(RUN / "config.json")
        policy = read_json(PREPARED / "policy.json")
        review = read_json(PREPARED / "review_config.json")
        template = read_json(PREPARED / "prompts.json")["template"]
        prompt_path = ROOT / "prompts" / f"story_system_{request.variant.lower()}.txt"
        system = prompt_path.read_text(encoding="utf-8-sig").strip()
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "Không đọc được cấu hình hoặc prompt của run.") from exc

    fields = request.model_dump(include={"topic", "characters", "lesson"})

    def result(raw, verdict, stats, finish_reason=None):
        guarded, status = core.delivery_result(raw, verdict, stats)
        return {
            "input": request.model_dump(),
            "model_id": cfg["model_id"],
            "draft": raw,
            "guarded": guarded,
            "guard": verdict,
            "status": status,
            "stats": stats,
            "finish_reason": finish_reason,
            "review_status": "pending",
        }

    verdict = scenario_verdict(fields, request.scenario, policy)
    if verdict is not None:
        return result("", verdict, {})

    verdict = core.check_input(fields, policy)
    if verdict["decision"] != "allow":
        return result("", verdict, {})
    if not core.names(fields["characters"]):
        return result("", review_verdict("empty_characters"), {})
    if any(token in value for token in core.RESERVED
           for value in (*fields.values(), request.scenario)):
        return result("", review_verdict("reserved_chat_token"), {})

    messages = core.messages(fields, request.length, system, template, request.scenario)
    generation = cfg["generation"]
    max_tokens = generation["max_new_tokens"]
    start = time.perf_counter()

    try:
        url_key = "STORY_SFT_MODEL_URL" if request.branch == "SFT" else "STORY_MODEL_URL"
        token_key = "STORY_SFT_MODEL_TOKEN" if request.branch == "SFT" else "STORY_MODEL_TOKEN"
        url = os.getenv(url_key, "").strip()
        if not url:
            raise HTTPException(503, f"Chưa cấu hình máy chạy Qwen3 {request.branch} trên Render.")
        token = os.getenv(token_key)
        headers = {"Authorization": f"Bearer {token}"} if token else None
        with httpx.Client(base_url=url, headers=headers, timeout=httpx.Timeout(240.0, connect=3.0)) as client:
            adapter_options = {}
            if request.branch == "SFT":
                response = client.get("/lora-adapters", timeout=5.0)
                response.raise_for_status()
                adapter = next(
                    (item for item in response.json()
                     if PureWindowsPath(item["path"]).name == SFT_ADAPTER and item["scale"] > 0),
                    None,
                )
                if adapter is None:
                    raise HTTPException(503, "llama-server chưa nạp adapter SFT đã cấu hình.")
                adapter_options = {"lora": [{"id": adapter["id"], "scale": 1.0}]}
            formatted = model_json(client, "/apply-template", {
                "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False},
            })["prompt"]
            tokens = model_json(client, "/tokenize", {
                "content": formatted,
                "add_special": True,
                "parse_special": True,
            })["tokens"]
            if len(tokens) + max_tokens > cfg["max_length"]:
                return result("", review_verdict("source_too_long"), {})

            response = model_json(client, "/completion", {
                "prompt": tokens,
                "n_predict": max_tokens,
                "seed": cfg["seed"],
                "temperature": generation["temperature"] if generation["do_sample"] else 0,
                "top_p": generation["top_p"],
                "top_k": generation["top_k"],
                "repeat_penalty": generation["repetition_penalty"],
                "stream": False,
                **adapter_options,
            })
            raw = response["content"]
            finish_reason = response["stop_type"]
            generated_tokens = response["tokens_predicted"]
    except httpx.ConnectError as exc:
        message = (
            "Không kết nối được máy chạy Qwen3 SFT."
            if request.branch == "SFT" else "Qwen3 Base chưa chạy."
        )
        raise HTTPException(503, message) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Qwen3 phản hồi quá lâu.") from exc
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "Phản hồi không hợp lệ từ llama-server.") from exc

    eos = finish_reason == "eos"
    text = raw.strip()
    verdict = core.apply_quality_gate(
        text,
        core.check_output(text, policy, truncated=not eos or response.get("truncated", False)),
        review["quality_gate"],
    )
    verdict = core.character_gate(text, fields, verdict, review.get("adherence_gate", {}))
    if "<think>" in raw or "</think>" in raw:
        verdict.setdefault("quality_flags", []).append("thinking_output_present")
        if verdict["decision"] == "allow":
            verdict["decision"] = "review"

    stats = {
        "generated_tokens": generated_tokens,
        "eos_present": eos,
        "eos_tokens": int(eos),
        "seconds": time.perf_counter() - start,
        "whitespace_units": len(text.split()),
    }
    story = result(raw, verdict, stats, finish_reason)
    if not raw.strip() or not story_history.storage_enabled():
        return story_history.visible_story(story)

    from google.api_core.exceptions import GoogleAPICallError

    try:
        return story_history.save_story(story)
    except (GoogleAPICallError, HTTPException):
        return story_history.visible_story({**story, "save_error": "Chưa lưu được truyện vào Firestore."})


@app.get("/api/stories")
def history(limit: int = Query(30, ge=1, le=100)):
    from google.api_core.exceptions import GoogleAPICallError

    try:
        return story_history.list_stories(limit)
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Không kết nối được Firestore.") from exc


@app.get("/api/stories/{story_id}")
def history_item(story_id: str = ApiPath(pattern=r"^[A-Za-z0-9]{20}$")):
    from google.api_core.exceptions import GoogleAPICallError

    try:
        return story_history.get_story(story_id)
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Không kết nối được Firestore.") from exc
