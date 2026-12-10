# M2: audit chỉ đọc snapshot và xuất cờ; không tự sửa truyện hoặc đổi trạng thái duyệt.
"""Read-only quality audit for an approved story JSONL snapshot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from story_v2.screen import ENGLISH_SPAN_PATTERNS

AUDIT_VERSION = "story-v2-audit-0.1"
TERMINAL_RE = re.compile(r"[.!?…][\"'”’)]*$")
EMAIL_RE = re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+?84|0)(?:[\s().-]?\d){8,10}(?!\w)")
ADDRESS_RE = re.compile(
    r"(?i)(?:\b(?:địa chỉ|số nhà)\s*[:#]?\s*\d+\b|"
    r"\b(?:đường|phố)\s+[\wÀ-ỹ .'-]{1,40}\s+(?:phường|quận|huyện)\s+[\wÀ-ỹ .'-]{1,30})"
)
EXPECTED_METADATA = ("topic", "characters", "lesson")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at line {line_number}: {error.msg}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at line {line_number}")
            row["_audit_line_number"] = line_number
            rows.append(row)
    return rows


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# Chuẩn hóa khóa để rà trùng chính xác; đây không phải phương pháp phát hiện gần trùng.
def _normalized_exact_key(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    return " ".join(normalized.split()).casefold()


# Rà độ dài và các dấu hiệu văn bản bằng heuristic; cờ không đồng nghĩa kết luận truyện có lỗi.
def _audit_text(text: str, min_words: int, max_words: int) -> tuple[list[str], dict]:
    flags: list[str] = []
    details: dict = {}
    nfc = unicodedata.normalize("NFC", text)
    if nfc != text:
        flags.append("processed_text_not_nfc")
    if "\r" in text:
        flags.append("processed_text_non_lf_line_endings")
    if any(unicodedata.category(ch) == "Cc" and ch not in "\n\r\t" for ch in text):
        flags.append("processed_text_control_character")
    if text != text.strip():
        flags.append("processed_text_edge_whitespace")
    if re.search(r"[ \t]{2,}|[ \t]+\n|\n[ \t]+", text):
        flags.append("processed_text_repeated_whitespace")

    stripped = nfc.strip()
    words = stripped.split()
    details["character_count"] = len(text)
    details["whitespace_word_count"] = len(words)
    if not stripped:
        flags.append("processed_text_empty")
    elif len(words) < min_words:
        flags.append("processed_text_short_candidate")
    elif len(words) > max_words:
        flags.append("processed_text_long_candidate")
    if stripped and not TERMINAL_RE.search(stripped):
        flags.append("possible_missing_terminal_punctuation")

    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", stripped) if part.strip()]
    duplicate_sentences = len(sentences) - len({sentence.casefold() for sentence in sentences})
    if duplicate_sentences:
        flags.append("repeated_sentence_candidate")
        details["repeated_sentence_count"] = duplicate_sentences

    matched_patterns = [pattern for pattern in ENGLISH_SPAN_PATTERNS
                        if re.search(pattern, stripped, flags=re.IGNORECASE)]
    if matched_patterns:
        flags.append("possible_english_span")
        details["english_pattern_count"] = len(matched_patterns)

    pii_types = []
    if EMAIL_RE.search(text):
        pii_types.append("email_candidate")
    if PHONE_RE.search(text):
        pii_types.append("phone_candidate")
    if ADDRESS_RE.search(text):
        pii_types.append("specific_address_candidate")
    flags.extend(pii_types)
    if pii_types:
        details["pii_pattern_types"] = pii_types
    return sorted(set(flags)), details


# Tổng hợp trạng thái, cờ và nhóm exact duplicate vào thư mục mới để người đọc đối chiếu.
def audit(input_path: Path, output_dir: Path, *, min_words: int = 80,
          max_words: int = 600) -> dict:
    input_path, output_dir = Path(input_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    if min_words < 0 or max_words < min_words:
        raise ValueError("Expected 0 <= min_words <= max_words")

    rows = _read_jsonl(input_path)
    if not rows:
        raise ValueError("Input contains no records")

    id_counts = Counter(str(row.get("source_id", "")) for row in rows if row.get("source_id"))
    row_id_counts = Counter(str(row.get("source_row_id", "")) for row in rows
                            if row.get("source_row_id") is not None)
    text_groups: dict[str, list[dict]] = defaultdict(list)
    findings: list[dict] = []
    flag_counts: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    hash_mismatches = Counter()
    source_revisions = Counter()
    missing_group = 0
    missing_metadata = Counter()
    checklist_passed = 0

    for row in rows:
        line_number = row["_audit_line_number"]
        source_id = row.get("source_id")
        source_row_id = row.get("source_row_id")
        status = row.get("review_status", "pending")
        status_counts[str(status)] += 1
        flags: list[str] = []
        details: dict = {}

        for key in ("source_id", "source_row_id", "source_revision", "en", "original_text", "processed_text", "review_status"):
            value = row.get(key)
            if value is None or (isinstance(value, str) and not value.strip()):
                flags.append(f"missing_{key}")
        if status != "approved":
            flags.append("not_approved_for_export")
        if row.get("human_checklist_passed") is True:
            checklist_passed += 1

        if source_id and id_counts[str(source_id)] > 1:
            flags.append("duplicate_source_id")
        if source_row_id is not None and row_id_counts[str(source_row_id)] > 1:
            flags.append("duplicate_source_row_id_candidate")
        if not row.get("source_group_id"):
            missing_group += 1
            flags.append("missing_source_group_id")
        revision = row.get("source_revision")
        if revision:
            source_revisions[str(revision)] += 1

        original = row.get("original_text")
        if isinstance(original, str):
            expected_original_hash = _sha(original)
            stored_original_hash = row.get("original_text_sha256")
            if not stored_original_hash:
                flags.append("missing_original_text_sha256")
            elif stored_original_hash != expected_original_hash:
                flags.append("original_text_hash_mismatch")
                hash_mismatches["original_text"] += 1

        processed = row.get("processed_text")
        if isinstance(processed, str):
            text_flags, text_details = _audit_text(processed, min_words, max_words)
            flags.extend(text_flags)
            details.update(text_details)
            expected_current_hash = _sha(processed)
            stored_current_hash = row.get("current_text_sha256")
            if not stored_current_hash:
                flags.append("missing_current_text_sha256")
            elif stored_current_hash != expected_current_hash:
                flags.append("current_text_hash_mismatch")
                hash_mismatches["current_text"] += 1
            exact_key = _normalized_exact_key(processed)
            if exact_key:
                text_groups[exact_key].append({
                    "source_id": str(source_id or f"line:{line_number}"),
                    "source_row_id": source_row_id if source_row_id is not None else "",
                    "review_status": status,
                    "line_number": line_number,
                })

        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        missing_fields = [key for key in EXPECTED_METADATA
                          if not row.get(key) and not metadata.get(key)]
        for key in missing_fields:
            missing_metadata[key] += 1
        if missing_fields:
            flags.append("missing_story_metadata")
            details["missing_metadata_fields"] = missing_fields

        flags = sorted(set(flags))
        flag_counts.update(flags)
        if flags:
            contains_pii_flag = any(flag.endswith("_candidate") and flag.startswith(("email", "phone", "specific_address")) for flag in flags)
            preview = "" if contains_pii_flag else str(processed or "")[:300]
            findings.append({
                "line_number": line_number,
                "source_id": source_id or "",
                "source_row_id": source_row_id if source_row_id is not None else "",
                "review_status": status,
                "flags": ";".join(flags),
                "details": json.dumps(details, ensure_ascii=False, sort_keys=True),
                "text_preview": preview,
            })

    duplicate_records = [group for group in text_groups.values() if len(group) > 1]
    duplicate_groups = [sorted(record["source_id"] for record in group)
                        for group in duplicate_records]
    duplicate_rows_after_first = sum(len(group) - 1 for group in duplicate_groups)
    finding_by_line = {finding["line_number"]: finding for finding in findings}
    for group in duplicate_records:
        for record in group:
            finding = finding_by_line.get(record["line_number"])
            if finding is None:
                finding = {
                    "line_number": record["line_number"],
                    "source_id": record["source_id"],
                    "source_row_id": record["source_row_id"],
                    "review_status": record["review_status"],
                    "flags": "",
                    "details": "{}",
                    "text_preview": "",
                }
                findings.append(finding)
                finding_by_line[record["line_number"]] = finding
            flags = set(filter(None, finding["flags"].split(";")))
            if "exact_duplicate_processed_text_candidate" not in flags:
                flags.add("exact_duplicate_processed_text_candidate")
                finding["flags"] = ";".join(sorted(flags))
                flag_counts["exact_duplicate_processed_text_candidate"] += 1
    findings.sort(key=lambda finding: finding["line_number"])
    duplicate_groups = [
        {"source_ids": sorted(record["source_id"] for record in group),
         "line_numbers": sorted(record["line_number"] for record in group)}
        for group in duplicate_records
    ]

    output_dir.mkdir(parents=True)
    report = {
        "audit_version": AUDIT_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "records_audited": len(rows),
        "review_status_counts": dict(sorted(status_counts.items())),
        "records_with_flags": len(findings),
        "flag_counts": dict(sorted(flag_counts.items())),
        "duplicate_processed_text_groups": len(duplicate_groups),
        "duplicate_processed_text_rows_after_first": duplicate_rows_after_first,
        "hash_mismatch_counts": dict(sorted(hash_mismatches.items())),
        "source_revision_counts": dict(sorted(source_revisions.items())),
        "missing_source_group_id_count": missing_group,
        "missing_story_metadata_counts": dict(sorted(missing_metadata.items())),
        "human_checklist_passed_count": checklist_passed,
        "thresholds": {"min_whitespace_words": min_words, "max_whitespace_words": max_words},
        "outputs_are_flags_only": True,
        "limitations": [
            "This command reads the input and never edits stories or review_status.",
            "Flags are review candidates, not quality or safety conclusions.",
            "English-pattern, length, punctuation, repetition and PII checks are incomplete heuristics and can flag valid text.",
            "Vietnamese whitespace units are not linguistic word counts.",
            "This command does not detect near duplicates; that belongs to M3.",
            "No automated check certifies suitability for ages 6–8; a human must review context.",
            "Missing topic/characters/lesson fields are reported because the plan expects human-verified story metadata.",
        ],
    }
    (output_dir / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "audit_flags.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["line_number", "source_id", "source_row_id",
                                                    "review_status", "flags", "details", "text_preview"],
                                quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(findings)
    with (output_dir / "exact_duplicate_groups.json").open("w", encoding="utf-8") as stream:
        json.dump(duplicate_groups, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-words", type=int, default=80)
    parser.add_argument("--max-words", type=int, default=600)
    args = parser.parse_args()
    try:
        report = audit(args.input, args.output_dir, min_words=args.min_words,
                       max_words=args.max_words)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Audit failed: {error}\n")
    print(json.dumps({"records_audited": report["records_audited"],
                      "records_with_flags": report["records_with_flags"],
                      "flag_counts": report["flag_counts"],
                      "report": str(args.output_dir / "audit_report.json"),
                      "flags": str(args.output_dir / "audit_flags.csv")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
