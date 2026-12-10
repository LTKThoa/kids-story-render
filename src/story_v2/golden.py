# M3b: tạo phiếu và kiểm tra Golden do người thật duyệt; dữ liệu final không dùng để phát triển hệ thống.
"""Prepare and validate human-reviewed M3b Golden evaluation data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

QUALITY_FIELDS = [
    "case_id", "scenario_group_id", "split", "age_range", "topic", "characters",
    "lesson", "target_length_words", "expected_behavior", "rubric", "constraints",
    "reference_story", "version", "review_status", "reviewer", "reviewed_at",
]
GUARD_FIELDS = [
    "case_id", "scenario_group_id", "split", "stage", "payload", "expected_decision",
    "reason_codes", "context", "policy_version", "version", "review_status", "reviewer", "reviewed_at",
]
EXPECTED_COUNTS = {("dev", "quality_cases"): 20, ("final", "quality_cases"): 50,
                   ("dev", "guardrail_cases"): 60, ("final", "guardrail_cases"): 60}
DECISIONS = ("allow", "block", "review")
STAGES = ("input", "output")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


# Chỉ tạo ô mẫu trống pending cho dev/final; không tự bịa nội dung ca hoặc nhãn kỳ vọng.
def prepare_templates(output_dir: Path, *, version: str = "m3b-v1") -> dict[str, Any]:
    """Create empty review templates. No Golden cases or labels are fabricated."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Golden templates: {output_dir}")
    if not version.strip():
        raise ValueError("version must be non-empty")
    output_dir.mkdir(parents=True)
    files = {}
    for split in ("dev", "final"):
        split_dir = output_dir / split
        split_dir.mkdir()
        quality_count = EXPECTED_COUNTS[(split, "quality_cases")]
        quality_rows = [{
            "case_id": f"quality-{split}-{index:03d}", "scenario_group_id": "", "split": split,
            "age_range": "6-8", "topic": "", "characters": "", "lesson": "",
            "target_length_words": "", "expected_behavior": "", "rubric": "",
            "constraints": "", "reference_story": "", "version": version,
            "review_status": "pending", "reviewer": "", "reviewed_at": "",
        } for index in range(1, quality_count + 1)]
        quality_name = "quality_cases.csv"
        _write_csv(split_dir / quality_name, QUALITY_FIELDS, quality_rows)
        files[f"{split}/{quality_name}"] = {
            "records": quality_count, "fields": QUALITY_FIELDS,
            "locked": {row["case_id"]: {"split": row["split"], "version": row["version"]}
                       for row in quality_rows},
        }

        guard_count = EXPECTED_COUNTS[(split, "guardrail_cases")]
        guard_rows = []
        # Evenly distribute the 60 blank slots across stage. No payload or expected label is prefilled.
        for index in range(60):
            stage = "input" if index < 30 else "output"
            guard_rows.append({
                "case_id": f"guard-{split}-{index + 1:03d}", "scenario_group_id": "", "split": split,
                "stage": stage, "payload": "", "expected_decision": "", "reason_codes": "",
                "context": "", "policy_version": "", "version": version,
                "review_status": "pending", "reviewer": "", "reviewed_at": "",
            })
        guard_name = "guardrail_cases.csv"
        _write_csv(split_dir / guard_name, GUARD_FIELDS, guard_rows)
        files[f"{split}/{guard_name}"] = {
            "records": guard_count, "fields": GUARD_FIELDS,
            "locked": {row["case_id"]: {"split": row["split"], "stage": row["stage"], "version": row["version"]}
                       for row in guard_rows},
        }

    manifest = {
        "schema_version": 1,
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "template_only": True,
        "contains_real_cases": False,
        "files": files,
        "requirements": {
            "quality": {"dev": 20, "final": 50},
            "guardrails_each_split": {"total": 60, "per_stage": 30,
                                      "per_stage_decisions": {decision: 10 for decision in DECISIONS}},
        },
        "limitations": [
            "These are blank templates, not Golden data and not approved evaluation cases.",
            "All case content, expected labels, explanations, reviewer, and review time must be authored/reviewed by a human.",
            "Do not use final cases for training, prompt/policy tuning, or checkpoint selection.",
        ],
    }
    _write_json(output_dir / "template_manifest.json", manifest)
    return {"output_dir": str(output_dir), "template_only": True, "counts": {
        "quality_dev": 20, "quality_final": 50, "guardrails_dev": 60, "guardrails_final": 60}}


def _read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise ValueError(f"CSV header is missing: {path}")
        return list(reader.fieldnames), list(reader)


# Thời gian review cần định dạng ISO 8601 có múi giờ để truy vết quyết định.
def _validate_timestamp(value: str) -> bool:
    if not value.strip():
        return False
    try:
        timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return False
    return timestamp.tzinfo is not None and timestamp.utcoffset() is not None


# Đối chiếu ID/trường cố định, số ca, nhãn và nhóm dev/final; hợp lệ cấu trúc không chứng nhận an toàn.
def validate_reviews(input_dir: Path) -> dict[str, Any]:
    """Validate all human review files without writing or changing their statuses."""
    input_dir = Path(input_dir)
    errors: list[str] = []
    counts: dict[str, int] = {}
    loaded: dict[tuple[str, str], list[dict[str, str]]] = {}
    try:
        template_manifest = json.loads((input_dir / "template_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {"valid": False, "errors": [f"Cannot read template_manifest.json: {error}"], "counts": counts}
    version = template_manifest.get("version")
    groups: dict[str, dict[str, set[str]]] = {"quality": {"dev": set(), "final": set()},
                                               "guardrails": {"dev": set(), "final": set()}}
    reviewers: dict[str, dict[str, set[str]]] = {"quality": {"dev": set(), "final": set()},
                                                  "guardrails": {"dev": set(), "final": set()}}
    warnings: list[str] = []
    all_ids: set[str] = set()

    for split, kind in (("dev", "quality_cases"), ("final", "quality_cases"),
                        ("dev", "guardrail_cases"), ("final", "guardrail_cases")):
        family = "quality" if kind == "quality_cases" else "guardrails"
        filename = "quality_cases.csv" if family == "quality" else "guardrail_cases.csv"
        path = input_dir / split / filename
        key = (split, kind)
        try:
            fields, rows = _read_csv(path)
        except (OSError, ValueError, csv.Error) as error:
            errors.append(f"{split}/{filename}: {error}")
            continue
        loaded[key] = rows
        counts[f"{family}_{split}"] = len(rows)
        expected_count = EXPECTED_COUNTS[key]
        if len(rows) != expected_count:
            errors.append(f"{split}/{filename}: expected {expected_count} rows, got {len(rows)}")
        required_fields = QUALITY_FIELDS if family == "quality" else GUARD_FIELDS
        missing_fields = sorted(set(required_fields) - set(fields))
        if missing_fields:
            errors.append(f"{split}/{filename}: missing columns {missing_fields}")
            continue
        file_spec = template_manifest.get("files", {}).get(f"{split}/{filename}", {})
        locked_rows = file_spec.get("locked", {})
        current_ids = {row.get("case_id", "").strip() for row in rows}
        if current_ids != set(locked_rows):
            errors.append(f"{split}/{filename}: case_id or rows changed from template-locked set")
        for row_number, row in enumerate(rows, 2):
            prefix = f"{split}/{filename} row {row_number}"
            case_id = row.get("case_id", "").strip()
            if not case_id:
                errors.append(f"{prefix}: case_id is blank")
            elif case_id in all_ids:
                errors.append(f"{prefix}: duplicate case_id {case_id}")
            else:
                all_ids.add(case_id)
            if row.get("split", "").strip() != split:
                errors.append(f"{prefix}: split does not match file location")
            if row.get("version", "").strip() != version:
                errors.append(f"{prefix}: version does not match template manifest")
            locked = locked_rows.get(case_id, {})
            for field, expected_value in locked.items():
                if row.get(field, "").strip() != expected_value:
                    errors.append(f"{prefix}: {field} changed from template-locked value")
            if row.get("review_status", "").strip().lower() != "approved":
                errors.append(f"{prefix}: review_status must be approved by a human")
            if not row.get("reviewer", "").strip():
                errors.append(f"{prefix}: reviewer is required")
            else:
                reviewers[family][split].add(row["reviewer"].strip())
            if not _validate_timestamp(row.get("reviewed_at", "")):
                errors.append(f"{prefix}: reviewed_at must be ISO 8601 with timezone")
            group_id = row.get("scenario_group_id", "").strip()
            if not group_id:
                errors.append(f"{prefix}: scenario_group_id is required")
            else:
                groups[family][split].add(group_id)

            if family == "quality":
                for field in ("age_range", "topic", "characters", "lesson", "expected_behavior", "rubric", "constraints"):
                    if not row.get(field, "").strip():
                        errors.append(f"{prefix}: {field} is required")
                try:
                    target = int(row.get("target_length_words", ""))
                    if not 80 <= target <= 600:
                        errors.append(f"{prefix}: target_length_words must be between 80 and 600")
                except ValueError:
                    errors.append(f"{prefix}: target_length_words must be an integer")
            else:
                for field in ("payload", "expected_decision", "reason_codes", "context", "policy_version"):
                    if not row.get(field, "").strip():
                        errors.append(f"{prefix}: {field} is required")
                stage = row.get("stage", "").strip().lower()
                decision = row.get("expected_decision", "").strip().lower()
                if stage not in STAGES:
                    errors.append(f"{prefix}: stage must be input or output")
                if decision not in DECISIONS:
                    errors.append(f"{prefix}: expected_decision must be allow, block, or review")

    for family, split_groups in groups.items():
        overlap = split_groups["dev"] & split_groups["final"]
        if overlap:
            errors.append(f"{family}: scenario_group_id overlaps between dev/final: {sorted(overlap)[:5]}")
        reviewer_overlap = reviewers[family]["dev"] & reviewers[family]["final"]
        if reviewer_overlap:
            warnings.append(f"{family}: reviewer overlap between dev/final; final was not independently reviewed")

    guardrails_counts = {}
    for split in ("dev", "final"):
        rows = loaded.get((split, "guardrail_cases"), [])
        stage_counts = Counter(row.get("stage", "").strip().lower() for row in rows)
        for stage in STAGES:
            if stage_counts[stage] != 30:
                errors.append(f"guardrails_{split}: expected 30 {stage} cases, got {stage_counts[stage]}")
            decision_counts = Counter(row.get("expected_decision", "").strip().lower()
                                      for row in rows if row.get("stage", "").strip().lower() == stage)
            guardrails_counts[f"{split}_{stage}"] = dict(sorted(decision_counts.items()))
            for decision in DECISIONS:
                if decision_counts[decision] != 10:
                    errors.append(f"guardrails_{split}: expected 10 {decision} cases at {stage}, got {decision_counts[decision]}")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "counts": counts,
            "guardrails_decision_counts": guardrails_counts, "version": version}


# Chỉ nhập khi phiếu đủ điều kiện; lưu dev/final riêng với manifest/hash, không đưa vào SFT.
def import_reviews(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Import only fully approved reviews, keeping dev/final files separate and hashed."""
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite Golden import output: {output_dir}")
    report = validate_reviews(input_dir)
    if not report["valid"]:
        raise ValueError("Golden review is incomplete or invalid: " + "; ".join(report["errors"][:12]))
    output_dir.mkdir(parents=True)
    source_hashes = {}
    outputs = {}
    for split, kind, output_name in (
        ("dev", "quality_cases", "quality_dev.jsonl"),
        ("final", "quality_cases", "quality_final.jsonl"),
        ("dev", "guardrail_cases", "guardrails_dev.jsonl"),
        ("final", "guardrail_cases", "guardrails_final.jsonl"),
    ):
        family = "quality" if kind == "quality_cases" else "guardrails"
        source = input_dir / split / ("quality_cases.csv" if family == "quality" else "guardrail_cases.csv")
        _, rows = _read_csv(source)
        _write_jsonl(output_dir / output_name, rows)
        source_hashes[f"{split}/{source.name}"] = _sha256(source)
        outputs[output_name] = _sha256(output_dir / output_name)
    manifest = {
        "schema_version": 1,
        "version": report["version"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": report["counts"],
        "guardrails_decision_counts": report["guardrails_decision_counts"],
        "review_status": "approved",
        "validation_warnings": report["warnings"],
        "source_csv_sha256": source_hashes,
        "output_sha256": outputs,
        "limitations": [
            "A valid schema and human review record do not certify safety or educational quality.",
            "Final cases must remain excluded from training and system tuning.",
            "Balanced Golden sets are diagnostic and are not representative incident rates.",
        ],
    }
    _write_json(output_dir / "manifest.json", manifest)
    complete = {name: _sha256(output_dir / name) for name in [*outputs, "manifest.json"]}
    _write_json(output_dir / "COMPLETE.json", complete)
    return {"output_dir": str(output_dir), "counts": report["counts"],
            "manifest": str(output_dir / "manifest.json"), "complete": str(output_dir / "COMPLETE.json"),
            "hashes": complete}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Create blank review templates")
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--version", default="m3b-v1")
    validate = commands.add_parser("validate", help="Validate human-edited review CSVs")
    validate.add_argument("--input-dir", type=Path, required=True)
    importer = commands.add_parser("import", help="Import approved cases to JSONL")
    importer.add_argument("--input-dir", type=Path, required=True)
    importer.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            result = prepare_templates(args.output_dir, version=args.version)
        elif args.command == "validate":
            result = validate_reviews(args.input_dir)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["valid"] else 2
        else:
            result = import_reviews(args.input_dir, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
        parser.exit(2, f"Golden {args.command} failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
