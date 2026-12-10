"""Audit the confirmed 300-story source on CPU before a new PhoBERT run."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from . import phobert_story_v3 as core
from .tiny_data import read_json, read_rows, write_json


def audit(root, source, output, tokenizer_path, config_path):
    original_path = root / "data/review/m3_round7_near_reviewed_v1/near_reviewed.jsonl"
    originals = {r["source_id"]: r for r in read_rows(original_path)}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 300 or {r["source_id"] for r in rows} != set(originals):
        raise ValueError("The CSV must contain exactly the 300 original source IDs")
    if len({r["source_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source ID")
    # Keep every existing split and source group together. New groups use a stable hash.
    membership = {}
    group_splits = {}
    for split in ("train", "validation"):
        for row in read_rows(root / "data/processed/sft_round7_m3_v1" / (split + ".jsonl")):
            sid = row["metadata"]["source_id"]
            membership[sid] = split
            group = originals[sid]["m3_group_id"]
            if group in group_splits and group_splits[group] != split:
                raise ValueError("Existing source group crosses splits")
            group_splits[group] = split
    for sid, row in originals.items():
        group = row["m3_group_id"]
        if group not in group_splits:
            bucket = int(hashlib.sha256(("42:" + group).encode()).hexdigest()[:8], 16)
            group_splits[group] = "validation" if bucket % 10 == 0 else "train"
        membership.setdefault(sid, group_splits[group])

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    cfg = read_json(config_path)
    output.mkdir(parents=True, exist_ok=False)
    results = []
    counts = {s: {"total": 0, "fits": 0, "metadata_pending": 0} for s in ("train", "validation")}
    for row in rows:
        sid = row["source_id"]
        if row["target_text"] != originals[sid]["processed_text"]:
            raise ValueError("Story changed since the source snapshot: " + sid)
        names = json.loads(row["characters_json"])
        if not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("Missing character phrase")
        if not row["topic"].strip() or not row["lesson"].strip():
            raise ValueError("Missing topic/lesson")
        fields = {"topic": row["topic"], "characters": "; ".join(names), "lesson": row["lesson"]}
        source_text = core.source_text(fields, len(row["target_text"].split()))
        source_ids = tokenizer(core.segment(source_text), add_special_tokens=True)["input_ids"]
        target_ids = tokenizer(core.segment(row["target_text"]), add_special_tokens=False)["input_ids"]
        fits = len(source_ids) <= cfg["source_max_tokens"] and len(target_ids) + 1 <= cfg["target_max_tokens"]
        pending = row["metadata_status"] == "ai_proposed_pending_confirmation"
        split = membership[sid]
        counts[split]["total"] += 1
        counts[split]["fits"] += int(fits)
        counts[split]["metadata_pending"] += int(pending)
        results.append({**row, "split": split, "source_tokens": len(source_ids),
                        "target_tokens_with_eos": len(target_ids) + 1, "fits_context": fits})
    with (output / "token_audit.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    write_json(output / "readiness.json", {
        "counts": counts, "required": {"train": cfg["min_train"], "validation": cfg["min_validation"]},
        "content_confirmation": "user confirmed all 300 in chat",
        "new_metadata_confirmation": "pending", "training_executed": False,
        "source_csv_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_jsonl_sha256": hashlib.sha256(original_path.read_bytes()).hexdigest(),
        "next_step": "Confirm proposed metadata and curate complete targets that fit the model context."
    })
    print(json.dumps({"audit": str(output), "counts": counts}, ensure_ascii=False), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.source, args.output, args.tokenizer, args.config)


if __name__ == "__main__":
    main()
