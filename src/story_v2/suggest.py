# M2: dùng model đã ghim để đề xuất bản Việt; đề xuất AI không phải quyết định của người duyệt.
"""Create human-review-only Vietnamese edit suggestions with a pinned model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from story_v2.names import extract_name_candidates

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
PROMPT_VERSION = "vietnamese-story-edit-proposal-2-name-review"


def _read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _hash_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Thử đọc phần JSON trong phản hồi; không đọc được thì trả None để xử lý ở nhánh review.
def _parse_object(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


# Chạy trên GPU, lưu từng đề xuất và kiểm tra cấu hình khi resume; phản hồi lỗi cần người xem lại.
def propose(input_path: Path, output_path: Path, *, limit: int | None = None,
            resume: bool = False) -> dict:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as error:
        raise RuntimeError("Run in Colab after installing torch, transformers, accelerate, and bitsandbytes") from error
    if not torch.cuda.is_available():
        raise RuntimeError("AI suggestions require a Colab GPU; no GPU is active")

    input_path, output_path = Path(input_path), Path(output_path)
    rows = _read_jsonl(input_path)
    if limit is not None:
        rows = rows[:limit]
    if len({row.get("source_id") for row in rows}) != len(rows) or any(not row.get("source_id") for row in rows):
        raise ValueError("Input must have unique, non-empty source_id values")
    config_path = output_path.with_suffix(output_path.suffix + ".config.json")
    config = {"input_sha256": _hash_file(input_path), "model_id": MODEL_ID,
              "model_revision": MODEL_REVISION, "prompt_version": PROMPT_VERSION,
              "limit": limit}
    completed = set()
    if output_path.exists():
        if not resume or not config_path.exists():
            raise FileExistsError("Output exists; pass --resume only for the same input/config")
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume config differs from the existing suggestion run")
        for item in _read_jsonl(output_path):
            if item.get("suggestion_status") == "complete":
                completed.add(item["source_id"])
    else:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, quantization_config=quantization,
        device_map="auto", torch_dtype=torch.float16)
    system = (
        "Bạn là biên tập viên truyện tiếng Việt cho trẻ 6–8 tuổi. Đối chiếu bản tiếng Anh và tiếng Việt. "
        "Đề xuất bản tiếng Việt tự nhiên, giữ nguyên sự kiện, quan hệ, cảm xúc và kết thúc; không thêm bài học/tình tiết. "
        "Rà riêng mọi tên nhân vật/người/động vật được gọi tên trong truyện Anh, kể cả tên chỉ xuất hiện trong lời thoại; "
        "đối chiếu với bản Việt. Không coi từ viết hoa đầu câu là tên nếu không có bằng chứng. "
        "Với mỗi tên, ghi current_vi_forms chỉ khi thấy trong bản Việt; suggested_vi là tên đề xuất hoặc giữ nguyên tên gốc; "
        "action phải là keep_original, localize hoặc uncertain; kèm bằng chứng ngắn từ cả hai bản. Không bịa tên hay đổi đại từ/giới tính. "
        "Nếu không chắc, action=uncertain và nêu lý do. Không tự áp dụng hay phê duyệt. "
        "Chỉ trả JSON với suggested_vi (string), issues (array), name_candidates (array chuỗi tên tiếng Anh), "
        "name_mapping (object ánh xạ tên Anh sang object có current_vi_forms, suggested_vi, action, evidence_en, evidence_vi), "
        "confidence (0..1), uncertainty (array). Nếu không có tên riêng, dùng name_candidates=[] và name_mapping={}."
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    completed_count, failed_count = len(completed), 0
    with output_path.open(mode, encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(rows, 1):
            source_id = row["source_id"]
            if source_id in completed:
                continue
            english_text = row.get("en", "")
            screen_names = row.get("english_name_candidates", [])
            if not isinstance(screen_names, list):
                screen_names = []
            heuristic_names = extract_name_candidates(english_text)
            user = json.dumps({
                "en": english_text,
                "vi": row.get("vi", row.get("processed_text", "")),
                "heuristic_name_candidates": list(dict.fromkeys([*screen_names, *heuristic_names])),
            }, ensure_ascii=False)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
            if inputs["input_ids"].shape[-1] > 3072:
                result = {"suggestion_status": "needs_manual_review", "error": "input_too_long"}
                failed_count += 1
            else:
                inputs = {key: value.to(model.device) for key, value in inputs.items()}
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=700, do_sample=False,
                                               pad_token_id=tokenizer.eos_token_id,
                                               eos_token_id=tokenizer.eos_token_id)
                raw = tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                parsed = _parse_object(raw)
                if (not parsed or not isinstance(parsed.get("suggested_vi"), str) or
                        not isinstance(parsed.get("issues"), list) or
                        not isinstance(parsed.get("name_candidates"), list) or
                        any(not isinstance(name, str) for name in parsed.get("name_candidates", [])) or
                        not isinstance(parsed.get("name_mapping"), dict)):
                    result = {"suggestion_status": "needs_manual_review", "raw_response": raw,
                              "error": "invalid_model_json"}
                    failed_count += 1
                else:
                    result = {"suggestion_status": "complete", "suggested_vi": parsed["suggested_vi"],
                              "issues": parsed["issues"], "name_candidates": parsed["name_candidates"],
                              "name_mapping": parsed["name_mapping"],
                              "confidence": parsed.get("confidence"),
                              "uncertainty": parsed.get("uncertainty", []), "raw_response": raw}
                    completed_count += 1
            stream.write(json.dumps({"source_id": source_id, "suggestion_status": result["suggestion_status"],
                                     "suggestion_model": f"{MODEL_ID}@{MODEL_REVISION}",
                                     "prompt_version": PROMPT_VERSION, **result},
                                    ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            print(f"{index}/{len(rows)} {source_id} {result['suggestion_status']}", flush=True)
    return {"complete_suggestions": completed_count, "needs_manual_review": failed_count,
            "output": str(output_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        result = propose(args.input, args.output, limit=args.limit, resume=args.resume)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"Suggestion generation failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
