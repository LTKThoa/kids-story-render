# M2: xếp hạng pool để ưu tiên đọc thủ công, không chấm chất lượng sư phạm hoặc an toàn.
"""Rank a story pool for human review using transparent CPU heuristics."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCREEN_VERSION = "story-v2-screen-0.1"
ENGLISH_SPAN_PATTERNS = (
    r"\bonce upon a time\b", r"\bone day\b", r"\band then\b",
    r"\bthey were\b", r"\bhe was\b", r"\bshe was\b",
    r"\bthe little\b", r"\bsaid,?\s+[\"']",
)
NAME_PATTERNS = (
    r"\b(?:named|called)\s+([A-Z][a-z]{1,20})\b",
    r"\b(?:tên|tên là)\s+([A-ZĐ][a-zà-ỹ]{1,20})\b",
)


def _read_rows(path: Path) -> list[dict]:
    result = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object on line {line_no}")
            result.append(row)
    return result


# Gắn cờ và trừ điểm bằng heuristic; giữ nguyên các trường nguồn của bản ghi.
def screen_record(record: dict) -> dict:
    en, vi = record.get("en"), record.get("vi")
    flags, score = [], 100
    if not isinstance(en, str) or not en.strip():
        flags.append("en_missing_or_empty")
        score -= 100
    if not isinstance(vi, str) or not vi.strip():
        flags.append("vi_missing_or_empty")
        score -= 100
    vi = vi if isinstance(vi, str) else ""
    normalized = unicodedata.normalize("NFC", vi)
    units = normalized.split()
    if len(units) < 80:
        flags.append("vi_short_candidate")
        score -= 20
    elif len(units) > 600:
        flags.append("vi_long_candidate")
        score -= 10
    if normalized.strip() and not re.search(r"[.!?…][\"'”’)]*$", normalized.strip()):
        flags.append("vi_missing_final_punctuation")
        score -= 8
    if any(unicodedata.category(ch) == "Cc" and ch not in "\r\n\t" for ch in normalized):
        flags.append("vi_control_character")
        score -= 30
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized) if part.strip()]
    if sentences:
        duplicate_count = len(sentences) - len({item.casefold() for item in sentences})
        if duplicate_count:
            flags.append("vi_repeated_sentence_candidate")
            score -= min(30, duplicate_count * 10)
    matched_english = [pattern for pattern in ENGLISH_SPAN_PATTERNS
                       if re.search(pattern, normalized, flags=re.IGNORECASE)]
    if matched_english:
        flags.append("possible_english_span")
        score -= min(30, 10 * len(matched_english))
    names = sorted({match.group(1) for pattern in NAME_PATTERNS
                    for match in re.finditer(pattern, en or "")}) if isinstance(en, str) else []
    if names:
        flags.append("english_name_candidates")
        score -= 2
    return {
        **record,
        "screen_version": SCREEN_VERSION,
        "screen_score": max(0, score),
        "screen_flags": sorted(set(flags)),
        "english_name_candidates": names,
        "review_status": record.get("review_status", "pending"),
    }


# Sắp theo điểm rồi ID để chọn shortlist ổn định; lọt shortlist chưa có nghĩa được duyệt để train.
def screen_pool(input_path: Path, output_dir: Path, *, shortlist_size: int = 300) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output: {output_dir}")
    if shortlist_size < 1:
        raise ValueError("shortlist_size must be positive")
    rows = _read_rows(input_path)
    screened = [screen_record(row) for row in rows]
    if len({row.get("source_id") for row in screened}) != len(screened):
        raise ValueError("Input has missing or duplicate source_id values")
    ranked = sorted(screened, key=lambda row: (-row["screen_score"], row["source_id"]))
    shortlist = ranked[:min(shortlist_size, len(ranked))]
    flag_counts = Counter(flag for row in screened for flag in row["screen_flags"])
    output_dir.mkdir(parents=True)
    for name, content in (("screened.jsonl", screened), ("shortlist.jsonl", shortlist)):
        with (output_dir / name).open("w", encoding="utf-8", newline="\n") as stream:
            for row in content:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path), "screen_version": SCREEN_VERSION,
        "records_scanned": len(screened), "shortlist_size": len(shortlist),
        "score_is_heuristic_not_quality_label": True,
        "flag_counts": dict(sorted(flag_counts.items())),
        "shortlist_policy": "highest heuristic score, then source_id ascending",
        "limitations": [
            "Heuristics do not confirm translation quality, name localization, safety, or age suitability.",
            "English-span and name detection are incomplete and can be wrong.",
            "Shortlist membership is not approval for training; all rows remain pending.",
            "No near-duplicate detection is performed by this command.",
        ],
    }
    (output_dir / "screen_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shortlist-size", type=int, default=300)
    args = parser.parse_args()
    try:
        report = screen_pool(args.input, args.output_dir, shortlist_size=args.shortlist_size)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.exit(2, f"Screening failed: {error}\n")
    print(json.dumps({"records_scanned": report["records_scanned"],
                      "shortlist_size": report["shortlist_size"],
                      "report": str(args.output_dir / "screen_report.json")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
