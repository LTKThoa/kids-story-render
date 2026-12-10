# M2: rà gợi ý tên/vai vế riêng; mapping được lưu để review, không tự duyệt truyện.
"""Suggest natural Vietnamese character names without editing story text."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from story_v2.names import extract_name_candidates

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
MODEL_REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
PROMPT_VERSION = "natural-vietnamese-character-names-v2"
NATURAL_NAME_OVERRIDES = {
    "tom": "Tâm",
    "jerry": "Gia Huy",
    "lily": "Ly",
    "sue": "Xuân",
    "sam": "Sâm",
}


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            rows.append(row)
    return rows


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parse_object(text: str) -> dict | None:
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _unique(values: list[str]) -> list[str]:
    result, seen = [], set()
    for value in values:
        if isinstance(value, str) and value.strip() and value.casefold() not in seen:
            result.append(value.strip())
            seen.add(value.casefold())
    return result


# Ưu tiên những tên người dùng đã chỉ định trước khi kiểm tra phản hồi AI; không suy ra approval.
def apply_name_overrides(parsed: dict | None, candidates: list[str]) -> dict:
    """Apply the user's explicit name choices before validating model output."""
    if not isinstance(parsed, dict):
        parsed = {
            "detected_names": list(candidates), "name_mapping": {}, "role_mapping": {},
            "not_names": [], "uncertain": list(candidates),
        }
    else:
        parsed = dict(parsed)
    detected = parsed.get("detected_names", [])
    name_mapping = parsed.get("name_mapping", {})
    role_mapping = parsed.get("role_mapping", {})
    not_names = parsed.get("not_names", [])
    uncertain = parsed.get("uncertain", [])
    detected = detected if isinstance(detected, list) else []
    name_mapping = name_mapping if isinstance(name_mapping, dict) else {}
    role_mapping = role_mapping if isinstance(role_mapping, dict) else {}
    not_names = not_names if isinstance(not_names, list) else []
    uncertain = uncertain if isinstance(uncertain, list) else []
    applied = {}
    for candidate in _unique([*candidates, *[v for v in detected if isinstance(v, str)]]):
        localized = NATURAL_NAME_OVERRIDES.get(candidate.casefold())
        if not localized:
            continue
        for key in list(name_mapping):
            if str(key).casefold() == candidate.casefold():
                del name_mapping[key]
        for key in list(role_mapping):
            if str(key).casefold() == candidate.casefold():
                del role_mapping[key]
        name_mapping[candidate] = localized
        detected = [v for v in detected if not isinstance(v, str) or v.casefold() != candidate.casefold()]
        detected.append(candidate)
        not_names = [v for v in not_names if not isinstance(v, str) or v.casefold() != candidate.casefold()]
        uncertain = [v for v in uncertain if not isinstance(v, str) or v.casefold() != candidate.casefold()]
        applied[candidate] = localized
    parsed.update({"detected_names": detected, "name_mapping": name_mapping,
                   "role_mapping": role_mapping, "not_names": not_names,
                   "uncertain": uncertain, "applied_overrides": applied})
    return parsed


# Kiểm tra cấu trúc mapping và tên Việt bị trùng; tính hợp lệ không chứng minh thay tên đúng ngữ cảnh.
def validate_name_response(parsed: dict, candidates: list[str]) -> dict:
    """Validate compact mappings; never infer an approval decision."""
    required = ("detected_names", "name_mapping", "role_mapping", "not_names", "uncertain")
    if not isinstance(parsed, dict) or any(key not in parsed for key in required):
        raise ValueError("response_missing_required_fields")
    detected = parsed["detected_names"]
    not_names = parsed["not_names"]
    uncertain = parsed["uncertain"]
    name_mapping = parsed["name_mapping"]
    role_mapping = parsed["role_mapping"]
    if any(not isinstance(value, list) for value in (detected, not_names, uncertain)):
        raise ValueError("name_lists_must_be_arrays")
    if any(not isinstance(item, str) or not item.strip()
           for values in (detected, not_names, uncertain) for item in values):
        raise ValueError("name_lists_must_contain_nonempty_strings")
    for label, mapping in (("name_mapping", name_mapping), ("role_mapping", role_mapping)):
        if not isinstance(mapping, dict) or any(
            not isinstance(key, str) or not key.strip() or
            not isinstance(value, str) or not value.strip()
            for key, value in mapping.items()
        ):
            raise ValueError(f"{label}_must_map_nonempty_strings")

    detected = _unique(detected)
    not_names = _unique(not_names)
    uncertain = _unique(uncertain)
    name_mapping = {key.strip(): value.strip() for key, value in name_mapping.items()}
    role_mapping = {key.strip(): value.strip() for key, value in role_mapping.items()}
    all_candidates = _unique([*candidates, *detected, *name_mapping.keys(), *role_mapping.keys(), *not_names, *uncertain])
    categorized = {value.casefold() for value in [*name_mapping, *role_mapping, *not_names, *uncertain]}
    gaps = [name for name in all_candidates if name.casefold() not in categorized]
    multi_category = []
    for name in all_candidates:
        count = sum(name.casefold() in {value.casefold() for value in group}
                    for group in (name_mapping, role_mapping, not_names, uncertain))
        if count > 1:
            multi_category.append(name)
    duplicate_localized = {}
    for english, localized in name_mapping.items():
        duplicate_localized.setdefault(localized.casefold(), []).append(english)
    collisions = [names for names in duplicate_localized.values() if len(names) > 1]
    unchanged = [english for english, localized in name_mapping.items()
                 if english.casefold() == localized.casefold()]
    status = "complete" if not gaps and not multi_category and not uncertain and not collisions and not unchanged else "needs_manual_review"
    return {
        "suggestion_status": status,
        "name_candidates": all_candidates,
        "detected_names": detected,
        "name_mapping": name_mapping,
        "role_mapping": role_mapping,
        "not_names": not_names,
        "uncertain": uncertain,
        "mapping_gaps": gaps,
        "validation_warnings": {
            "multiple_categories": multi_category,
            "duplicate_vietnamese_names": collisions,
            "unchanged_name_suggestions": unchanged,
        },
    }


# Đọc truyện và ứng viên tên, sinh gợi ý trên GPU; lưu cả ca không chắc để review thủ công.
def propose(input_path: Path, output_path: Path, *, limit: int | None = None,
            resume: bool = False, overwrite: bool = False) -> dict:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as error:
        raise RuntimeError("Run in Colab after installing torch, transformers, accelerate, and bitsandbytes") from error
    if not torch.cuda.is_available():
        raise RuntimeError("Natural name suggestions require a Colab GPU; no GPU is active")

    input_path, output_path = Path(input_path), Path(output_path)
    rows = _read_jsonl(input_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        rows = rows[:limit]
    if len({row.get("source_id") for row in rows}) != len(rows) or any(not row.get("source_id") for row in rows):
        raise ValueError("Input must have unique, non-empty source_id values")
    config_path = output_path.with_suffix(output_path.suffix + ".config.json")
    config = {"input_sha256": _sha(input_path), "model_id": MODEL_ID,
              "model_revision": MODEL_REVISION, "prompt_version": PROMPT_VERSION,
              "name_overrides": NATURAL_NAME_OVERRIDES, "limit": limit}
    if resume and overwrite:
        raise ValueError("Use either --resume or --overwrite, not both")
    completed = set()
    previous_manual_review = 0
    if output_path.exists() and resume:
        if not config_path.exists():
            raise FileExistsError("Cannot resume without the existing run config")
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume config differs from the existing name-suggestion run")
        for item in _read_jsonl(output_path):
            source_id = item.get("source_id")
            if source_id in completed:
                raise ValueError(f"Duplicate source_id in resumable output: {source_id}")
            if source_id:
                completed.add(source_id)
                if item.get("suggestion_status") != "complete":
                    previous_manual_review += 1
    elif output_path.exists() and not overwrite:
        raise FileExistsError("Output exists; pass --resume for the same input/config or --overwrite to replace it")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    system = (
        "Bạn là biên tập viên bản địa hóa truyện cho trẻ 6–8 tuổi. Mục tiêu là đổi tên nhân vật có tên riêng "
        "sang một tên gọi tự nhiên với độc giả Việt Nam, không phiên âm máy móc. Chọn tên Việt phổ biến, dễ đọc, "
        "nhất quán trong truyện; giữ các nhân vật khác nhau có tên khác nhau. Không dịch nghĩa của tên và không tự "
        "đổi quan hệ, giới tính hoặc vai trò. Các mapping Tom->Tâm, Jerry->Gia Huy, Lily->Ly, Sue->Xuân, Sam->Sâm "
        "là quyết định cố định của người dùng: áp dụng đúng chính tả/cách viết hoa, không thay thế bằng mapping khác. "
        "Với các tên người còn lại, bắt buộc đề xuất một tên Việt tự nhiên khác tên Anh; không được trả lại nguyên tên Anh. "
        "Nếu không xác định được giới tính/ngữ cảnh, ghi uncertain thay vì giữ tên Anh. Danh xưng như Mom/Dad không phải "
        "tên riêng: đưa vào role_mapping với từ xưng hô tiếng Việt, không đưa vào name_mapping. "
        "Từ viết hoa đầu câu/greeting không phải tên nếu thiếu bằng chứng. Phân loại mọi ứng viên đầu vào vào đúng một nhóm: "
        "name_mapping, role_mapping, not_names hoặc uncertain. Nếu giới tính/ngữ cảnh không đủ để chọn tên tự nhiên, ghi uncertain. "
        "Chỉ trả một JSON ngắn, không markdown, không giải thích ngoài JSON, không chép truyện vào output. Schema bắt buộc: "
        '{"detected_names":[],"name_mapping":{},"role_mapping":{},"not_names":[],"uncertain":[]}. '
        "name_mapping ánh xạ tên Anh sang tên riêng tiếng Việt; role_mapping ánh xạ danh xưng Anh sang cách gọi tiếng Việt."
    )
    print("Loading pinned tokenizer…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True,
                                      bnb_4bit_compute_dtype=torch.float16)
    print("Loading 4-bit model on GPU…", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, quantization_config=quantization,
        device_map="auto", torch_dtype=torch.float16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    failed = previous_manual_review
    with output_path.open(mode, encoding="utf-8", newline="\n") as stream:
        for index, row in enumerate(rows, 1):
            source_id = row["source_id"]
            if source_id in completed:
                continue
            english = row.get("en", "")
            vietnamese = row.get("processed_text", row.get("vi", ""))
            screen_names = row.get("english_name_candidates", [])
            if not isinstance(screen_names, list):
                screen_names = []
            candidates = _unique([*screen_names, *extract_name_candidates(english)])
            payload = {"en": english, "vi": vietnamese, "heuristic_candidates": candidates}
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, return_tensors="pt", truncation=False)
            if inputs["input_ids"].shape[-1] > 3072:
                prepared = apply_name_overrides(None, candidates)
                result = {"suggestion_status": "needs_manual_review", "name_candidates": candidates,
                          "name_mapping": prepared["name_mapping"], "role_mapping": {},
                          "uncertain": prepared["uncertain"], "mapping_gaps": [],
                          "applied_overrides": prepared["applied_overrides"],
                          "error": "input_too_long"}
                failed += 1
            else:
                inputs = {key: value.to(model.device) for key, value in inputs.items()}
                with torch.inference_mode():
                    generated = model.generate(**inputs, max_new_tokens=320, do_sample=False,
                                               pad_token_id=tokenizer.eos_token_id,
                                               eos_token_id=tokenizer.eos_token_id)
                raw = tokenizer.decode(generated[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
                parsed = _parse_object(raw)
                prepared = apply_name_overrides(parsed, candidates)
                try:
                    result = validate_name_response(prepared, candidates)
                    if parsed is None:
                        result["suggestion_status"] = "needs_manual_review"
                        result["error"] = "invalid_json"
                except ValueError as error:
                    result = {"suggestion_status": "needs_manual_review", "name_candidates": candidates,
                              "name_mapping": prepared.get("name_mapping", {}),
                              "role_mapping": prepared.get("role_mapping", {}),
                              "mapping_gaps": candidates, "error": str(error)}
                result["applied_overrides"] = prepared.get("applied_overrides", {})
                result["raw_response"] = raw
                if result["suggestion_status"] != "complete":
                    failed += 1
            result.update({"source_id": source_id,
                           "suggestion_model": f"{MODEL_ID}@{MODEL_REVISION}",
                           "prompt_version": PROMPT_VERSION})
            stream.write(json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            print(f"{index}/{len(rows)} {source_id} {result['suggestion_status']}", flush=True)
    return {"rows_requested": len(rows), "completed_mappings": len(rows) - failed,
            "needs_manual_review": failed, "output": str(output_path)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Replace the existing generated suggestion file and config")
    args = parser.parse_args()
    try:
        result = propose(args.input, args.output, limit=args.limit, resume=args.resume, overwrite=args.overwrite)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(2, f"Name suggestion failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
