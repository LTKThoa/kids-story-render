# M3: rà trùng, nhận quyết định người duyệt, chia theo nhóm rồi xuất SFT; chưa huấn luyện model.
"""M3 near-duplicate review, group split, and SFT export."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

DEFAULT_THRESHOLD = 0.65
DEFAULT_NGRAM = 3
PAIR_FIELDS = (
    "pair_type", "source_id_a", "source_row_id_a", "source_group_id_a",
    "text_sha256_a", "text_a", "source_id_b", "source_row_id_b",
    "source_group_id_b", "text_sha256_b", "text_b", "jaccard_score",
    "decision", "reviewer", "reviewed_at", "reason",
)
TOKEN_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object")
            rows.append(row)
    return rows


def _validate_rows(rows: list[dict]) -> None:
    if not rows:
        raise ValueError("Input JSONL is empty")
    seen = set()
    for index, row in enumerate(rows, 1):
        source_id = row.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError(f"Missing source_id on input record {index}")
        if source_id in seen:
            raise ValueError(f"Duplicate source_id: {source_id}")
        seen.add(source_id)
        if row.get("source_row_id") is None:
            raise ValueError(f"Missing source_row_id: {source_id}")
        if not isinstance(row.get("source_group_id"), str) or not row["source_group_id"].strip():
            raise ValueError(f"Missing source_group_id: {source_id}")
        if not isinstance(row.get("processed_text"), str) or not row["processed_text"].strip():
            raise ValueError(f"Missing processed_text: {source_id}")


# Chuẩn hóa Unicode/khoảng trắng/chữ hoa thường cho khóa so trùng; không sửa nguyên bản tại đây.
def _normalise_exact(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _word_ngrams(text: str, ngram: int) -> set[tuple[str, ...]]:
    normalized = unicodedata.normalize("NFC", text).casefold()
    tokens = TOKEN_RE.findall(normalized)
    return {tuple(tokens[i:i + ngram]) for i in range(max(0, len(tokens) - ngram + 1))}


# Jaccard là tỷ lệ n-gram chung trên hợp; điểm cao chỉ tạo ứng viên, chưa xác nhận near duplicate.
def word_ngram_jaccard(text_a: str, text_b: str, ngram: int = DEFAULT_NGRAM) -> float:
    if ngram < 1:
        raise ValueError("ngram must be at least 1")
    grams_a, grams_b = _word_ngrams(text_a, ngram), _word_ngrams(text_b, ngram)
    union = grams_a | grams_b
    return len(grams_a & grams_b) / len(union) if union else 0.0


def _jaccard_sets(grams_a: set, grams_b: set) -> float:
    union = grams_a | grams_b
    return len(grams_a & grams_b) / len(union) if union else 0.0


def _record_text_hash(row: dict) -> str:
    return sha256_text(_normalise_exact(row["processed_text"]))


def _pair_entry(row_a: dict, row_b: dict, pair_type: str, score: float) -> dict:
    return {
        "pair_type": pair_type,
        "source_id_a": row_a["source_id"],
        "source_row_id_a": str(row_a["source_row_id"]),
        "source_group_id_a": row_a["source_group_id"],
        "text_sha256_a": _record_text_hash(row_a),
        "text_a": row_a["processed_text"],
        "source_id_b": row_b["source_id"],
        "source_row_id_b": str(row_b["source_row_id"]),
        "source_group_id_b": row_b["source_group_id"],
        "text_sha256_b": _record_text_hash(row_b),
        "text_b": row_b["processed_text"],
        "jaccard_score": f"{score:.8f}",
        "decision": "pending",
        "reviewer": "",
        "reviewed_at": "",
        "reason": "",
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with Path(path).open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=PAIR_FIELDS, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: dict | list) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _complete(directory: Path, names: list[str]) -> dict:
    hashes = {name: file_sha256(directory / name) for name in names}
    _write_json(directory / "COMPLETE.json", hashes)
    return hashes


def _verify_prepared_artifacts(baseline_path: Path) -> None:
    complete_path = baseline_path.parent / "COMPLETE.json"
    if not complete_path.is_file():
        raise ValueError("near-review COMPLETE.json is missing")
    hashes = json.loads(complete_path.read_text(encoding="utf-8"))
    if not isinstance(hashes, dict) or hashes.get(baseline_path.name) != file_sha256(baseline_path):
        raise ValueError("near-review baseline hash mismatch")
    # The user edits near_review.csv; the paired exports and provenance stay immutable.
    for name, digest in hashes.items():
        if name == "near_review.csv":
            continue
        artifact = baseline_path.parent / name
        if not artifact.is_file() or file_sha256(artifact) != digest:
            raise ValueError(f"near-review artifact hash mismatch: {name}")


# Xuất cặp trên ngưỡng và mẫu dưới ngưỡng để người đọc kiểm tra giới hạn phát hiện; giữ pending.
def prepare_near(input_path: Path, output_dir: Path, *, threshold: float = DEFAULT_THRESHOLD,
                 ngram: int = DEFAULT_NGRAM, sample_size: int = 50, seed: int = 42) -> dict:
    """Create exact groups and pending review rows for candidates and a low-score sample."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if ngram < 1 or sample_size < 0:
        raise ValueError("ngram must be positive and sample_size non-negative")
    rows = read_jsonl(input_path)
    _validate_rows(rows)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite M3 near-review output: {output_dir}")

    exact_buckets: dict[str, list[dict]] = defaultdict(list)
    grams = []
    for row in rows:
        exact_buckets[_record_text_hash(row)].append(row)
        grams.append(_word_ngrams(row["processed_text"], ngram))
    exact_groups = [
        {"normalized_text_sha256": digest, "source_ids": sorted(row["source_id"] for row in bucket)}
        for digest, bucket in sorted(exact_buckets.items()) if len(bucket) > 1
    ]
    exact_pairs = {
        frozenset((a["source_id"], b["source_id"]))
        for bucket in exact_buckets.values() for a, b in itertools.combinations(bucket, 2)
    }
    candidates, below = [], []
    for i, j in itertools.combinations(range(len(rows)), 2):
        if frozenset((rows[i]["source_id"], rows[j]["source_id"])) in exact_pairs:
            continue
        score = _jaccard_sets(grams[i], grams[j])
        pair = _pair_entry(rows[i], rows[j], "near_candidate" if score >= threshold else "below_threshold_sample", score)
        if score >= threshold:
            candidates.append(pair)
        else:
            below.append(pair)
    rng = random.Random(seed)
    sample = rng.sample(below, min(sample_size, len(below)))
    review_rows = candidates + sample
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_csv(output_dir / "near_candidates.csv", candidates)
    _write_csv(output_dir / "below_threshold_sample.csv", sample)
    _write_csv(output_dir / "near_review.csv", review_rows)
    baseline = {
        "schema_version": 1,
        "input_path_name": input_path.name,
        "input_sha256": file_sha256(input_path),
        "record_count": len(rows),
        "source_ids": [row["source_id"] for row in rows],
        "row_text_hashes": {row["source_id"]: _record_text_hash(row) for row in rows},
        "source_groups": {row["source_id"]: row["source_group_id"] for row in rows},
        "exact_groups": exact_groups,
        "review_pairs": [
            {key: pair[key] for key in ("pair_type", "source_id_a", "source_id_b", "text_sha256_a", "text_sha256_b", "jaccard_score")}
            for pair in review_rows
        ],
        "config": {"threshold": threshold, "ngram": ngram, "below_threshold_sample_size": len(sample), "seed": seed},
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_dir / "exact_groups.json", exact_groups)
    _write_json(output_dir / "review_baseline.json", baseline)
    hashes = _complete(output_dir, ["near_candidates.csv", "below_threshold_sample.csv", "near_review.csv", "exact_groups.json", "review_baseline.json"])
    return {"records": len(rows), "exact_duplicate_groups": len(exact_groups),
            "exact_duplicate_records": sum(len(group["source_ids"]) for group in exact_groups),
            "near_candidates": len(candidates), "below_threshold_review_sample": len(sample),
            "review_rows": len(review_rows), "output_dir": str(output_dir), "hashes": hashes}


# Kiểm tra hash và quyết định từng cặp; gộp nhóm theo nguồn/trùng đã xác nhận mà không sửa truyện.
def import_near_review(input_path: Path, review_csv: Path, baseline_path: Path, output_dir: Path) -> dict:
    """Validate every pair decision and derive lineage groups without editing source data."""
    input_path, review_csv, baseline_path, output_dir = map(Path, (input_path, review_csv, baseline_path, output_dir))
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite M3 reviewed output: {output_dir}")
    _verify_prepared_artifacts(baseline_path)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    if file_sha256(input_path) != baseline.get("input_sha256"):
        raise ValueError("input hash mismatch; prepare a fresh near-review sheet")
    rows = read_jsonl(input_path)
    _validate_rows(rows)
    by_id = {row["source_id"]: row for row in rows}
    if set(by_id) != set(baseline.get("source_ids", [])):
        raise ValueError("input source IDs do not match review baseline")
    expected = {}
    for pair in baseline.get("review_pairs", []):
        key = tuple(sorted((pair["source_id_a"], pair["source_id_b"])))
        expected[key] = pair
    seen = {}
    with review_csv.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(PAIR_FIELDS).issubset(set(reader.fieldnames or [])):
            raise ValueError("near review CSV is missing required columns")
        for line_no, item in enumerate(reader, 2):
            key = tuple(sorted((item.get("source_id_a", ""), item.get("source_id_b", ""))))
            if key not in expected:
                raise ValueError(f"Unexpected or changed pair on CSV line {line_no}")
            if key in seen:
                raise ValueError(f"Duplicate pair on CSV line {line_no}")
            pair = expected[key]
            if item.get("pair_type") != pair["pair_type"]:
                raise ValueError(f"Pair type changed on CSV line {line_no}")
            score = float(item.get("jaccard_score", "nan"))
            if abs(score - float(pair["jaccard_score"])) > 1e-7:
                raise ValueError(f"Jaccard score changed on CSV line {line_no}")
            for suffix in ("a", "b"):
                sid = item.get(f"source_id_{suffix}", "")
                if sid not in by_id:
                    raise ValueError(f"Unknown source ID on CSV line {line_no}")
                source = by_id[sid]
                original_hash = baseline["row_text_hashes"].get(sid)
                if original_hash != item.get(f"text_sha256_{suffix}"):
                    raise ValueError(f"Stale text hash on CSV line {line_no}")
                if item.get(f"source_row_id_{suffix}") != str(source.get("source_row_id")):
                    raise ValueError(f"source_row_id changed on CSV line {line_no}")
                if item.get(f"source_group_id_{suffix}") != source.get("source_group_id"):
                    raise ValueError(f"source_group_id changed on CSV line {line_no}")
                if item.get(f"text_{suffix}") != source.get("processed_text"):
                    raise ValueError(f"text changed on CSV line {line_no}")
            decision = (item.get("decision") or "pending").strip().lower()
            if decision not in {"confirmed", "distinct"}:
                raise ValueError(f"pending or unsupported decision on CSV line {line_no}")
            if not (item.get("reviewer") or "").strip():
                raise ValueError(f"reviewer is required on CSV line {line_no}")
            reviewed_at = (item.get("reviewed_at") or "").strip()
            if not reviewed_at:
                raise ValueError(f"reviewed_at is required on CSV line {line_no}")
            try:
                timestamp = datetime.fromisoformat(reviewed_at.replace("Z", "+00:00"))
            except ValueError as error:
                raise ValueError(f"reviewed_at must be ISO 8601 with timezone on CSV line {line_no}") from error
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(f"reviewed_at must include a timezone on CSV line {line_no}")
            if not (item.get("reason") or "").strip():
                raise ValueError(f"reason is required on CSV line {line_no}")
            seen[key] = {**pair, "decision": decision, "reviewer": item["reviewer"].strip(),
                         "reviewed_at": reviewed_at, "reason": item["reason"].strip()}
    if set(seen) != set(expected):
        raise ValueError(f"near review incomplete: {len(expected) - len(seen)} decisions missing")

    parent = {}
    def find(value):
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    for row in rows:
        find(row["source_group_id"])
    for group in baseline.get("exact_groups", []):
        ids = group["source_ids"]
        for sid in ids[1:]:
            union(by_id[ids[0]]["source_group_id"], by_id[sid]["source_group_id"])
    for key, decision in seen.items():
        if decision["decision"] == "confirmed":
            union(by_id[key[0]]["source_group_id"], by_id[key[1]]["source_group_id"])
    members: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        members[find(row["source_group_id"])].append(row["source_id"])
    group_ids = {sid: min(ids) for ids in members.values() for sid in ids}
    review_hash = file_sha256(review_csv)
    updated = []
    for row in rows:
        output = dict(row)
        output["m3_group_id"] = group_ids[row["source_id"]]
        output["m3_near_review_sha256"] = review_hash
        updated.append(output)
    output_dir.mkdir(parents=True, exist_ok=False)
    _write_jsonl(output_dir / "near_reviewed.jsonl", updated)
    _write_jsonl(output_dir / "near_decisions.jsonl", [seen[key] for key in sorted(seen)])
    counts = Counter(item["decision"] for item in seen.values())
    manifest = {
        "schema_version": 1, "input_sha256": baseline["input_sha256"],
        "review_csv_sha256": review_hash, "record_count": len(rows),
        "source_group_count": len(set(row["source_group_id"] for row in rows)),
        "m3_group_count": len(set(group_ids.values())),
        "near_decision_counts": dict(counts),
        "exact_duplicate_groups": len(baseline.get("exact_groups", [])),
        "reviewer_ids": sorted({item["reviewer"] for item in seen.values()}),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_dir / "manifest.json", manifest)
    hashes = _complete(output_dir, ["near_reviewed.jsonl", "near_decisions.jsonl", "manifest.json"])
    return {**manifest, "output_dir": str(output_dir), "hashes": hashes}


def _characters_text(value) -> str:
    if isinstance(value, list):
        return "; ".join(str(item).strip() for item in value if str(item).strip())
    if isinstance(value, str):
        return value.strip()
    return ""


# Chia theo nhóm có seed để cùng một nhóm không nằm ở cả train lẫn validation; tỷ lệ có thể lệch mục tiêu.
def _assign_validation_groups(records: list[dict], seed: int, validation_ratio: float) -> set[str]:
    if not 0.0 < validation_ratio < 1.0:
        raise ValueError("validation_ratio must be strictly between 0 and 1")
    sizes = Counter(row["m3_group_id"] for row in records)
    groups = list(sizes)
    if len(groups) < 2:
        raise ValueError("At least two distinct groups are required for train/validation split")
    target = min(len(records) - 1, max(1, round(len(records) * validation_ratio)))
    rng = random.Random(seed)
    rng.shuffle(groups)
    validation, current = set(), 0
    for group in groups:
        size = sizes[group]
        if current + size >= len(records):
            continue
        if abs(current + size - target) < abs(current - target):
            validation.add(group)
            current += size
    if not validation:
        smallest = min(groups, key=lambda group: (sizes[group], groups.index(group)))
        validation.add(smallest)
    return validation


# Tạo yêu cầu từ metadata; độ dài tham khảo được tính từ truyện theo đơn vị cách trắng.
def _render_user(template: str, metadata: dict, text: str) -> str:
    values = {
        "topic": str(metadata["topic"]).strip(),
        "characters": _characters_text(metadata["characters"]),
        "lesson": str(metadata["lesson"]).strip(),
        "length_units": len(re.findall(r"\S+", text)),
    }
    try:
        result = template.format_map(values)
    except (KeyError, ValueError) as error:
        raise ValueError(f"Invalid user template: {error}") from error
    if not result.strip():
        raise ValueError("User template produced empty content")
    return result


# Chỉ lấy truyện và metadata approved; loại exact duplicate, chia nhóm và xuất messages cùng provenance riêng.
def export_sft(input_path: Path, output_dir: Path, system_prompt: str, user_template: str, *,
               seed: int = 42, validation_ratio: float = 0.1,
               rights_status: str = "unverified") -> dict:
    """Export only story- and metadata-approved, exact-deduplicated records."""
    input_path, output_dir = Path(input_path), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite SFT output: {output_dir}")
    if not isinstance(system_prompt, str) or not system_prompt.strip():
        raise ValueError("system_prompt must be non-empty")
    if not isinstance(user_template, str) or not user_template.strip():
        raise ValueError("user_template must be non-empty")
    rows = read_jsonl(input_path)
    _validate_rows(rows)
    hashes = {row.get("m3_near_review_sha256") for row in rows}
    groups = {row.get("m3_group_id") for row in rows}
    if None in hashes or len(hashes) != 1 or None in groups:
        raise ValueError("Input must come from a completed near-review import with group IDs")
    eligible = []
    for row in rows:
        if row.get("review_status") != "approved" or row.get("metadata_review_status") != "approved":
            continue
        metadata = row.get("metadata")
        if not isinstance(metadata, dict) or any(not str(metadata.get(key, "")).strip() for key in ("topic", "lesson")) or not _characters_text(metadata.get("characters")):
            raise ValueError(f"Approved record has missing metadata: {row['source_id']}")
        eligible.append(row)
    if len(eligible) < 2:
        raise ValueError("At least two fully approved records are required for SFT export")
    eligible.sort(key=lambda row: row["source_id"])
    unique, seen_text = [], {}
    for row in eligible:
        text_hash = _record_text_hash(row)
        if text_hash in seen_text:
            if seen_text[text_hash]["m3_group_id"] != row["m3_group_id"]:
                raise ValueError("Exact duplicates are assigned to different M3 groups")
            continue
        seen_text[text_hash] = row
        unique.append(row)
    if len(unique) < 2:
        raise ValueError("Exact deduplication left fewer than two SFT records")
    validation_groups = _assign_validation_groups(unique, seed, validation_ratio)
    split_rows = {"train": [], "validation": []}
    for row in unique:
        split = "validation" if row["m3_group_id"] in validation_groups else "train"
        metadata = row["metadata"]
        user_content = _render_user(user_template, metadata, row["processed_text"])
        split_rows[split].append({
            "messages": [
                {"role": "system", "content": system_prompt.strip()},
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": row["processed_text"]},
            ],
            "metadata": {
                "source_id": row["source_id"], "source_row_id": row["source_row_id"],
                "source_group_id": row["source_group_id"], "m3_group_id": row["m3_group_id"],
                "topic": metadata["topic"], "characters": metadata["characters"],
                "lesson": metadata["lesson"], "target_sha256": sha256_text(row["processed_text"]),
            },
        })
    train_groups = {row["metadata"]["m3_group_id"] for row in split_rows["train"]}
    val_groups = {row["metadata"]["m3_group_id"] for row in split_rows["validation"]}
    if not split_rows["train"] or not split_rows["validation"] or train_groups & val_groups:
        raise ValueError("Invalid split: empty partition or group leakage")
    if len({row["metadata"]["source_id"] for group in split_rows.values() for row in group}) != len(unique):
        raise ValueError("SFT split contains duplicate source IDs")
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, examples in split_rows.items():
        _write_jsonl(output_dir / f"{name}.jsonl", examples)
    split_summary = {
        name: {"records": len(examples), "source_ids": [row["metadata"]["source_id"] for row in examples],
               "group_ids": sorted({row["metadata"]["m3_group_id"] for row in examples})}
        for name, examples in split_rows.items()
    }
    manifest = {
        "schema_version": 1,
        "input_sha256": file_sha256(input_path),
        "near_review_sha256": next(iter(hashes)),
        "system_prompt_sha256": sha256_text(system_prompt.strip()),
        "user_template_sha256": sha256_text(user_template),
        "rights_status": rights_status,
        "seed": seed,
        "validation_ratio_requested": validation_ratio,
        "source_records": len(rows), "story_and_metadata_approved": len(eligible),
        "exact_duplicates_removed": len(eligible) - len(unique),
        "exported_records": len(unique), "split": split_summary,
        "limitations": ["Near-duplicate threshold and sampled pairs require human review.",
                        "Rights status is recorded as declared and is not independently verified.",
                        "SFT export does not establish story quality or child safety."],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(output_dir / "manifest.json", manifest)
    artifact_hashes = _complete(output_dir, ["train.jsonl", "validation.jsonl", "manifest.json"])
    return {"source_records": len(rows), "eligible_records": len(eligible),
            "exact_duplicates_removed": len(eligible) - len(unique), "exported_records": len(unique),
            "train_records": len(split_rows["train"]), "validation_records": len(split_rows["validation"]),
            "output_dir": str(output_dir), "hashes": artifact_hashes}


def _load_text(path: Path) -> str:
    value = Path(path).read_text(encoding="utf-8")
    if not value.strip():
        raise ValueError(f"Prompt file is empty: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    near = commands.add_parser("prepare-near")
    near.add_argument("--input", type=Path, required=True)
    near.add_argument("--output-dir", type=Path, required=True)
    near.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    near.add_argument("--ngram", type=int, default=DEFAULT_NGRAM)
    near.add_argument("--sample-size", type=int, default=50)
    near.add_argument("--seed", type=int, default=42)
    apply = commands.add_parser("import-near")
    apply.add_argument("--input", type=Path, required=True)
    apply.add_argument("--review-csv", type=Path, required=True)
    apply.add_argument("--baseline", type=Path, required=True)
    apply.add_argument("--output-dir", type=Path, required=True)
    sft = commands.add_parser("export-sft")
    sft.add_argument("--input", type=Path, required=True)
    sft.add_argument("--output-dir", type=Path, required=True)
    sft.add_argument("--system-prompt", type=Path, required=True)
    sft.add_argument("--user-template", type=Path, required=True)
    sft.add_argument("--seed", type=int, default=42)
    sft.add_argument("--validation-ratio", type=float, default=0.1)
    sft.add_argument("--rights-status", default="unverified")
    args = parser.parse_args()
    try:
        if args.command == "prepare-near":
            result = prepare_near(args.input, args.output_dir, threshold=args.threshold,
                                  ngram=args.ngram, sample_size=args.sample_size, seed=args.seed)
        elif args.command == "import-near":
            result = import_near_review(args.input, args.review_csv, args.baseline, args.output_dir)
        else:
            result = export_sft(args.input, args.output_dir, _load_text(args.system_prompt),
                                _load_text(args.user_template), seed=args.seed,
                                validation_ratio=args.validation_ratio, rights_status=args.rights_status)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        parser.exit(2, f"M3 {args.command} failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
