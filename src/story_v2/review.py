# M2: xuất/nhập phiếu duyệt văn bản; quyết định người đọc gắn với ID và hash phiên bản nguồn.
"""Export and import human Vietnamese story-text review sheets."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from story_v2.names import extract_name_candidates


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    records = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected object at {path}:{line_no}")
            records.append(row)
    return records


# Chuẩn bị thay tên trên nháp theo ranh giới, tránh thay dây chuyền; vẫn cần người đọc xác nhận.
def _apply_draft_mappings(text: str, *mappings: dict) -> tuple[str, list[dict]]:
    """Apply only exact, whole-word name/role mappings to an AI draft."""
    applied = []
    seen = set()
    pairs = []
    for mapping in mappings:
        if not isinstance(mapping, dict):
            continue
        for source, target in mapping.items():
            if not isinstance(source, str) or not source.strip():
                continue
            if not isinstance(target, str) or not target.strip():
                continue
            key = source.strip().casefold()
            if key in seen or key == target.strip().casefold():
                continue
            seen.add(key)
            pairs.append((source.strip(), target.strip()))
    for source, target in sorted(pairs, key=lambda pair: (-len(pair[0]), pair[0].casefold())):
        pattern = re.compile(rf"(?<!\w){re.escape(source)}(?!\w)", re.IGNORECASE)
        text, count = pattern.subn(lambda _: target, text)
        if count:
            applied.append({"source": source, "target": target, "count": count})
    return text, applied


# Đặt nguyên bản và gợi ý ở các cột riêng để người đọc so sánh; phiếu bắt đầu với quyết định pending.
def export_review(input_path: Path, output_path: Path,
                  candidates_path: Path | None = None, suggestions_path: Path | None = None,
                  limit: int | None = None,
                  name_suggestions_path: Path | None = None,
                  overwrite: bool = False) -> int:
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite review sheet: {output_path}; pass --overwrite to replace it")
    records = _read_jsonl(input_path)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        records = records[:limit]
    flags_by_id = {}
    if candidates_path:
        for candidate in _read_jsonl(candidates_path):
            if candidate.get("source_id"):
                flags_by_id[candidate["source_id"]] = ";".join(candidate.get("flags", []))
    suggestions_by_id = {}
    if suggestions_path:
        for suggestion in _read_jsonl(suggestions_path):
            suggestions_by_id[suggestion.get("source_id")] = suggestion
    name_suggestions_by_id = {}
    if name_suggestions_path:
        for suggestion in _read_jsonl(name_suggestions_path):
            name_suggestions_by_id[suggestion.get("source_id")] = suggestion
    required = ("source_id", "source_row_id", "en", "vi")
    seen = set()
    for row in records:
        if not all(key in row for key in required):
            raise ValueError("Input record is missing source_id/source_row_id/en/vi")
        if row["source_id"] in seen:
            raise ValueError(f"Duplicate source_id: {row['source_id']}")
        seen.add(row["source_id"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ["source_id", "source_row_id", "original_en", "source_original_vi", "original_vi",
               "original_vi_sha256", "ai_suggestion_status", "ai_suggested_vi",
               "ai_notes", "ai_name_suggestion_status", "ai_name_mapping", "ai_role_mapping",
               "ai_name_uncertain", "ai_name_mapping_gaps", "ai_confidence", "ai_draft_source",
               "ai_draft_name_replacements", "final_vi",
               "screen_score", "name_candidates", "name_candidate_source", "flags", "decision",
               "reviewer", "reviewed_at", "reason"]
    with output_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for row in records:
            vi = row.get("processed_text", row["vi"])
            suggestion = suggestions_by_id.get(row["source_id"], {})
            heuristic_names = extract_name_candidates(row["en"])
            screen_names = row.get("english_name_candidates", [])
            name_suggestion = name_suggestions_by_id.get(row["source_id"], {})
            ai_names = suggestion.get("name_candidates", [])
            localized_candidates = name_suggestion.get("name_candidates", [])
            if not isinstance(screen_names, list):
                screen_names = []
            if not isinstance(ai_names, list):
                ai_names = []
            if not isinstance(localized_candidates, list):
                localized_candidates = []
            names = list(dict.fromkeys(
                name for name in [*heuristic_names, *screen_names, *ai_names, *localized_candidates]
                if isinstance(name, str) and name.strip()
            ))
            mapping = name_suggestion.get("name_mapping", suggestion.get("name_mapping", {}))
            role_mapping = name_suggestion.get("role_mapping", {})
            not_names = name_suggestion.get("not_names", [])
            uncertain = name_suggestion.get("uncertain", [])
            if not isinstance(mapping, dict):
                mapping = {}
            if not isinstance(role_mapping, dict):
                role_mapping = {}
            if not isinstance(not_names, list):
                not_names = []
            if not isinstance(uncertain, list):
                uncertain = []
            mapped = {str(key).casefold() for key in [*mapping, *role_mapping, *not_names]}
            uncertain_set = {value.casefold() for value in uncertain if isinstance(value, str)}
            mapping_gaps = [name for name in names
                            if name.casefold() not in mapped or name.casefold() in uncertain_set]
            name_sources = []
            if heuristic_names:
                name_sources.append("heuristic")
            if screen_names:
                name_sources.append("screen")
            if ai_names or localized_candidates:
                name_sources.append("AI")
            draft_replacements = row.get("ai_draft_name_replacements", [])
            if not isinstance(draft_replacements, list):
                draft_replacements = []
            writer.writerow({
                "source_id": row["source_id"], "source_row_id": row["source_row_id"],
                "original_en": row["en"],
                "source_original_vi": row.get("original_text", row["vi"]),
                "original_vi": vi,
                "original_vi_sha256": _sha(vi),
                "ai_suggestion_status": suggestion.get("suggestion_status", "not_generated"),
                "ai_suggested_vi": suggestion.get("suggested_vi", ""),
                "ai_notes": ";".join(str(item) for item in suggestion.get("issues", [])),
                "ai_name_suggestion_status": name_suggestion.get("suggestion_status", "not_generated"),
                "ai_name_mapping": json.dumps(mapping, ensure_ascii=False),
                "ai_role_mapping": json.dumps(role_mapping, ensure_ascii=False),
                "ai_name_uncertain": ";".join(str(value) for value in uncertain),
                "ai_name_mapping_gaps": ";".join(mapping_gaps),
                "ai_confidence": suggestion.get("confidence", ""),
                "ai_draft_source": row.get("ai_draft_source", ""),
                "ai_draft_name_replacements": json.dumps(draft_replacements, ensure_ascii=False),
                "final_vi": vi, "screen_score": row.get("screen_score", ""),
                "name_candidates": ";".join(names),
                "name_candidate_source": ";".join(name_sources),
                "flags": flags_by_id.get(row["source_id"], ";".join(row.get("screen_flags", []))),
                "decision": "pending", "reviewer": "", "reviewed_at": "", "reason": "",
            })
    return len(records)


# Kiểm tra ID/hash trước khi nhập quyết định; giữ lịch sử và đưa văn bản đã sửa về pending để duyệt lại.
def import_review(input_path: Path, csv_path: Path, output_path: Path) -> dict:
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite reviewed output: {output_path}")
    source_rows = _read_jsonl(input_path)
    by_id = {row["source_id"]: row for row in source_rows}
    if len(by_id) != len(source_rows):
        raise ValueError("Input contains duplicate source_id values")
    imported, seen = {}, set()
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        expected = {"source_id", "source_row_id", "original_vi_sha256", "final_vi",
                    "decision", "reviewer"}
        if not expected.issubset(set(reader.fieldnames or [])):
            raise ValueError(f"Review sheet missing columns: {sorted(expected - set(reader.fieldnames or []))}")
        for line_no, item in enumerate(reader, 2):
            source_id = item["source_id"]
            if source_id not in by_id:
                raise ValueError(f"Unknown source_id on CSV line {line_no}: {source_id}")
            if source_id in seen:
                raise ValueError(f"Duplicate source_id on CSV line {line_no}: {source_id}")
            seen.add(source_id)
            source = by_id[source_id]
            if str(source["source_row_id"]) != item["source_row_id"]:
                raise ValueError(f"source_row_id mismatch on CSV line {line_no}")
            current_text = source.get("processed_text", source["vi"])
            if _sha(current_text) != item["original_vi_sha256"]:
                raise ValueError(f"Stale original text hash on CSV line {line_no}")
            decision = (item["decision"] or "pending").strip().lower()
            if decision not in {"pending", "keep", "apply", "reject"}:
                raise ValueError(f"Unsupported decision on CSV line {line_no}: {decision}")
            final_vi = item["final_vi"] or ""
            reviewer = (item.get("reviewer") or "").strip()
            reviewed_at = (item.get("reviewed_at") or "").strip()
            reason = (item.get("reason") or "").strip()
            edited = final_vi != current_text
            if decision in {"keep", "apply", "reject"} and not reviewer:
                raise ValueError(f"Decision needs reviewer on CSV line {line_no}")
            if decision == "apply" and not final_vi.strip():
                raise ValueError(f"apply requires non-empty final_vi on CSV line {line_no}")
            if decision == "keep" and edited:
                raise ValueError(f"Changed final_vi must use decision=apply on CSV line {line_no}")
            if decision == "reject" and edited:
                raise ValueError(f"Rejected records cannot contain edits on CSV line {line_no}")
            # Any edited text remains pending for a second human review round.
            status = "pending" if edited or decision == "pending" else (
                "rejected" if decision == "reject" else "approved")
            updated = dict(source)
            updated.update({
                "original_text": source.get("original_text", source["vi"]),
                "processed_text": final_vi if edited else current_text,
                "review_status": status, "review_decision": decision,
                "reviewer": reviewer or None, "reviewed_at": reviewed_at or None,
                "edit_reason": reason or None,
                "original_text_sha256": _sha(source.get("original_text", source["vi"])),
                "current_text_sha256": _sha(final_vi if edited else current_text),
            })
            imported[source_id] = updated
    for source_id, source in by_id.items():
        if source_id not in imported:
            untouched = dict(source)
            untouched.setdefault("review_status", "pending")
            imported[source_id] = untouched
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for source in source_rows:
            stream.write(json.dumps(imported[source["source_id"]], ensure_ascii=False,
                                    sort_keys=True) + "\n")
    counts = {state: sum(row["review_status"] == state for row in imported.values())
              for state in ("approved", "pending", "rejected")}
    return {"records": len(imported), "review_status_counts": counts,
            "created_at_utc": datetime.now(timezone.utc).isoformat()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export")
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--candidates", type=Path)
    export.add_argument("--suggestions", type=Path)
    export.add_argument("--name-suggestions", type=Path)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--limit", type=int)
    export.add_argument("--overwrite", action="store_true", help="Replace an existing generated review sheet")
    apply = sub.add_parser("import")
    apply.add_argument("--input", type=Path, required=True)
    apply.add_argument("--csv", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "export":
            count = export_review(args.input, args.output, args.candidates,
                                  args.suggestions, args.limit, args.name_suggestions,
                                  overwrite=args.overwrite)
            print(json.dumps({"exported_rows": count, "review_status": "pending",
                              "output": str(args.output)}, ensure_ascii=False))
        else:
            result = import_review(args.input, args.csv, args.output)
            print(json.dumps(result, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"Review failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
