# M1: khảo sát dữ liệu trên CPU; các dấu hiệu bất thường chỉ là ứng viên cần review.
"""CPU-only descriptive checks for a revision-pinned story sample."""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


# Giữ thông tin dòng JSON lỗi trong danh sách để báo cáo, không bỏ mất lỗi đọc âm thầm.
def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("row is not an object")
                rows.append(record)
            except (json.JSONDecodeError, ValueError) as error:
                rows.append({"_invalid_line": line_number, "_error": str(error)})
    return rows


# Độ dài dùng đơn vị cách trắng; số câu và câu lặp chỉ là ước lượng bằng quy tắc.
def text_stats(text: str) -> dict:
    stripped = text.strip()
    words = stripped.split()
    sentences = [part for part in re.split(r"(?<=[.!?])\s+", stripped) if part]
    repeated = len(sentences) - len(set(s.casefold() for s in sentences))
    latin = sum(1 for char in text if "LATIN" in unicodedata.name(char, ""))
    letters = sum(char.isalpha() for char in text)
    return {
        "characters": len(text),
        "whitespace_units": len(words),
        "sentences_approx": len(sentences),
        "repeated_sentences_approx": repeated,
        "latin_letter_ratio": round(latin / letters, 4) if letters else 0.0,
        "ends_with_terminal_punctuation": bool(re.search(r"[.!?…][\"'”’)]*$", stripped)),
    }


# Tổng hợp thống kê, exact duplicates và xuất danh sách pending; không tự phê duyệt truyện.
def analyze(input_path: Path, output_dir: Path) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    rows = read_jsonl(input_path)
    exact_vi, exact_en = Counter(), Counter()
    candidates, lengths = [], {"en": [], "vi": []}
    invalid_lines = 0
    for row in rows:
        if "_invalid_line" in row:
            invalid_lines += 1
            candidates.append({"line_number": row["_invalid_line"], "review_status": "pending",
                               "flags": ["invalid_json"], "reason": row["_error"]})
            continue
        flags = []
        for field in ("en", "vi"):
            value = row.get(field)
            if not isinstance(value, str):
                flags.append(f"{field}_not_string")
                continue
            if not value.strip():
                flags.append(f"{field}_empty")
            if any(unicodedata.category(char) == "Cc" and char not in "\n\r\t" for char in value):
                flags.append(f"{field}_control_character")
            lengths[field].append(text_stats(value))
            if value.strip():
                (exact_en if field == "en" else exact_vi)[value.strip()] += 1
            stats = text_stats(value)
            if len(value) > 0 and not stats["ends_with_terminal_punctuation"]:
                flags.append(f"{field}_possible_truncation")
            if stats["repeated_sentences_approx"]:
                flags.append(f"{field}_repeated_sentence")
        if flags:
            candidates.append({"source_id": row.get("source_id"),
                               "source_row_id": row.get("source_row_id"),
                               "review_status": "pending", "flags": sorted(set(flags))})

    def summarize(values: list[dict]) -> dict:
        if not values:
            return {"count": 0}
        def avg(field: str) -> float:
            return round(sum(item[field] for item in values) / len(values), 2)
        return {"count": len(values), "mean_characters": avg("characters"),
                "mean_whitespace_units": avg("whitespace_units"),
                "mean_sentences_approx": avg("sentences_approx"),
                "latin_letter_ratio_mean": avg("latin_letter_ratio")}

    output_dir.mkdir(parents=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(input_path), "records_read": len(rows),
        "invalid_json_lines": invalid_lines,
        "language_columns": {field: summarize(values) for field, values in lengths.items()},
        "exact_duplicate_text_counts": {
            "en_duplicate_rows_after_first": sum(count - 1 for count in exact_en.values() if count > 1),
            "vi_duplicate_rows_after_first": sum(count - 1 for count in exact_vi.values() if count > 1),
        },
        "review_candidate_count": len(candidates),
        "review_candidates_pending": True,
        "limitations": [
            "EDA flags are heuristics and do not determine story quality or age suitability.",
            "Whitespace units are not Vietnamese lexical word counts.",
            "Possible truncation based on terminal punctuation can flag valid dialogue or titles.",
            "This report does not establish near-duplicate removal.",
        ],
    }
    (output_dir / "eda_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "review_candidates.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for candidate in candidates:
            stream.write(json.dumps(candidate, ensure_ascii=False, sort_keys=True) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = analyze(args.input, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(2, f"EDA failed: {error}\n")
    print(json.dumps({"records_read": report["records_read"],
                      "review_candidate_count": report["review_candidate_count"],
                      "report": str(args.output_dir / "eda_report.json")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
