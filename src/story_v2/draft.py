# M2: ghép đề xuất dịch và mapping thành bản nháp để người dùng đọc, không thay thế bản đã duyệt.
"""Prepare pending human-review drafts from existing AI translations and name maps."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from story_v2.review import _apply_draft_mappings, _read_jsonl

DRAFT_VERSION = "ai-translation-plus-natural-name-map-v1"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# Đọc các artifact có sẵn, giữ bản approved và tạo nháp riêng cho phần cần review; không tự gọi model.
def prepare_drafts(input_path: Path, suggestions_path: Path, name_suggestions_path: Path,
                   output_path: Path) -> dict:
    input_path, suggestions_path = Path(input_path), Path(suggestions_path)
    name_suggestions_path, output_path = Path(name_suggestions_path), Path(output_path)
    config_path = output_path.with_suffix(output_path.suffix + ".config.json")
    if output_path.exists() or config_path.exists():
        raise FileExistsError(f"Refusing to overwrite draft output/config: {output_path}")
    records = _read_jsonl(input_path)
    suggestions = _read_jsonl(suggestions_path)
    names = _read_jsonl(name_suggestions_path)
    source_ids = [row.get("source_id") for row in records]
    if any(not source_id for source_id in source_ids) or len(set(source_ids)) != len(source_ids):
        raise ValueError("Input must have unique, non-empty source_id values")
    suggestion_by_id = {row.get("source_id"): row for row in suggestions if row.get("source_id")}
    names_by_id = {row.get("source_id"): row for row in names if row.get("source_id")}
    if len(suggestion_by_id) != len(suggestions) or len(names_by_id) != len(names):
        raise ValueError("Suggestion files must have unique, non-empty source_id values")
    pending_ids = {row["source_id"] for row in records
                    if row.get("review_status", "pending") == "pending"}
    if set(names_by_id) != pending_ids:
        raise ValueError(
            f"Name suggestions must cover exactly the pending records "
            f"(expected {len(pending_ids)}, got {len(names_by_id)})"
        )
    config = {
        "draft_version": DRAFT_VERSION,
        "input_sha256": _sha(input_path),
        "text_suggestions_sha256": _sha(suggestions_path),
        "name_suggestions_sha256": _sha(name_suggestions_path),
        "records": len(records),
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {"records": len(records), "preserved_non_pending": 0,
               "ai_translation_drafts": 0, "fallback_to_current_text": 0,
               "name_replacements": 0, "unmapped_name_rows": 0}
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for original in records:
            row = dict(original)
            if row.get("review_status", "pending") != "pending":
                summary["preserved_non_pending"] += 1
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                continue
            suggestion = suggestion_by_id.get(row["source_id"], {})
            name_suggestion = names_by_id.get(row["source_id"], {})
            current_text = row.get("processed_text", row.get("vi", ""))
            suggested_text = suggestion.get("suggested_vi")
            if suggestion.get("suggestion_status") == "complete" and isinstance(suggested_text, str) and suggested_text.strip():
                draft_text = suggested_text.strip()
                draft_source = "ai_translation"
                summary["ai_translation_drafts"] += 1
            else:
                draft_text = current_text
                draft_source = "current_text_fallback"
                summary["fallback_to_current_text"] += 1
            draft_text, replacements = _apply_draft_mappings(
                draft_text, name_suggestion.get("name_mapping", {}),
                name_suggestion.get("role_mapping", {}))
            if name_suggestion.get("mapping_gaps") or name_suggestion.get("uncertain"):
                summary["unmapped_name_rows"] += 1
            summary["name_replacements"] += sum(item["count"] for item in replacements)
            row["original_text"] = row.get("original_text", row.get("vi", ""))
            row["processed_text"] = draft_text
            row["review_status"] = "pending"
            row["ai_draft_source"] = draft_source
            row["ai_draft_text_suggestion_status"] = suggestion.get("suggestion_status", "not_generated")
            row["ai_draft_name_suggestion_status"] = name_suggestion.get("suggestion_status", "not_generated")
            row["ai_draft_name_replacements"] = replacements
            row["ai_draft_name_replacement_count"] = sum(item["count"] for item in replacements)
            row["ai_draft_created_from"] = DRAFT_VERSION
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    summary["output"] = str(output_path)
    summary["config"] = str(config_path)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--suggestions", type=Path, required=True)
    parser.add_argument("--name-suggestions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = prepare_drafts(args.input, args.suggestions, args.name_suggestions, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Draft preparation failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
