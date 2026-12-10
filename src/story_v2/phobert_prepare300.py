"""Prepare the source300 revision and report every excluded pair before GPU training."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from . import phobert_adjustment as adjustment
from . import phobert_checkpoint_review as runtime
from . import phobert_story_v3 as core
from .guardrails import check_input, check_output
from .phobert_conditioning_audit import literal_presence
from .tiny_data import read_json, read_rows, seal, write_json


def load_revision(root, revision):
    manifest = read_json(revision / "manifest.json")
    paths = {
        "dataset_sha256": revision / "dataset300.csv",
        "changes_sha256": revision / "changes.json",
        "source_audit_sha256": root / "runs/source300_token_audit_20261204/token_audit.csv",
        "original_source_sha256": root / "data/review/m3_round7_near_reviewed_v1/near_reviewed.jsonl",
    }
    for key, path in paths.items():
        if runtime.file_hash(path) != manifest[key]:
            raise ValueError("Source revision hash mismatch: " + key)
    with paths["dataset_sha256"].open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    originals = {r["source_id"]: r for r in read_rows(paths["original_source_sha256"])}
    with paths["source_audit_sha256"].open(encoding="utf-8-sig", newline="") as handle:
        old = {r["source_id"]: r for r in csv.DictReader(handle)}
    if len(rows) != 300 or len({r["source_id"] for r in rows}) != 300 or set(originals) != {r["source_id"] for r in rows}:
        raise ValueError("Expected 300 unique original IDs")
    groups = {}
    for row in rows:
        sid = row["source_id"]
        if row["split"] not in ("train", "validation") or row["split"] != old[sid]["split"]:
            raise ValueError("Original split changed")
        if row["original_sha256"] != hashlib.sha256(old[sid]["target_text"].encode()).hexdigest():
            raise ValueError("Original story hash changed")
        group = originals[sid]["m3_group_id"]
        if groups.get(group, row["split"]) != row["split"]:
            raise ValueError("Source group leakage")
        groups[group] = row["split"]
    return rows, manifest


def prepare(root, revision, tokenizer_path, config_path, output, confirmed=False, audit_only=False):
    if output.resolve().is_relative_to(revision.resolve()):
        raise ValueError("Output must be outside the revision snapshot")
    if output.exists():
        raise ValueError("Output already exists; use a new run directory")
    rows, source = load_revision(root, revision)
    cfg = adjustment.validate_config(read_json(config_path))
    policy = read_json(root / "configs/age_6_8_policy.json")
    runtime_cfg = runtime.load_config(config_path.parent / cfg["runtime_review_config"])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    encoded = {"train": [], "validation": []}
    excluded, records, audit = [], [], []
    target_splits = {}
    for candidate in rows:
        sid, split, text = candidate["source_id"], candidate["split"], candidate["target_text"]
        if not text.strip():
            raise ValueError("Empty target")
        # Normalize descriptive character labels only to literal phrases in this target.
        names = adjustment.suggest_character_phrases(json.loads(candidate["characters_json"]), text)
        fields = {"topic": candidate["topic"], "characters": "; ".join(names), "lesson": candidate["lesson"]}
        if any(not value.strip() for value in fields.values()):
            raise ValueError("Empty metadata")
        verdict = runtime.apply_quality_gate(text, check_output(text, policy), runtime_cfg["quality_gate"])
        reasons = []
        input_verdict = check_input(fields, policy)
        if input_verdict["decision"] != "allow":
            reasons += input_verdict["reason_codes"]
        if verdict["decision"] != "allow":
            reasons += verdict["reason_codes"] + verdict["quality_flags"]
        if not all(literal_presence(names, text).values()):
            reasons.append("requested_characters_missing")
        target_hash = hashlib.sha256(text.encode()).hexdigest()
        row = {"metadata": {"source_id": sid, "topic": fields["topic"], "characters": names,
                            "lesson": fields["lesson"], "target_sha256": target_hash},
               "messages": [
                   {"role": "system", "content": "Truyện tiếng Việt cho trẻ 6–8 tuổi."},
                   {"role": "user", "content": core.source_text(fields, len(text.split()))},
                   {"role": "assistant", "content": text}]}
        try:
            item = core.encode_pair(row, tokenizer, cfg)
        except ValueError as error:
            if not str(error).startswith("overlength:"):
                raise
            reasons.append(str(error))
            item = None
        if target_hash in target_splits:
            raise ValueError("Duplicate target within/across source splits")
        target_splits[target_hash] = split
        audit.append({"source_id": sid, "split": split, "characters": names, "guard": verdict,
                      "input_guard": input_verdict, "source_tokens": len(item["input_ids"]) if item else None,
                      "target_tokens": len(item["labels"]) if item else None,
                      "eligible": not reasons, "reasons": reasons})
        if reasons:
            excluded.append({"source_id": sid, "split": split, "reasons": reasons})
            continue
        encoded[split].append(item)
        records.append({"split": split, "row": row})
    counts = {split: len(items) for split, items in encoded.items()}
    ready = counts["train"] >= cfg["min_train"] and counts["validation"] >= cfg["min_validation"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "readiness.json", {
        "status": "ready" if ready else "insufficient_eligible_pairs", "counts": counts,
        "required": {"train": cfg["min_train"], "validation": cfg["min_validation"]},
        "source_rows": len(rows), "excluded": len(excluded), "training_executed": False,
        "confirmation": "user_confirmed_at_execution" if confirmed else "pending",
        "audit_only": audit_only})
    write_json(output / "excluded.json", excluded)
    write_json(output / "pair_audit.json", audit)
    print(json.dumps({"output": str(output), "counts": counts, "ready": ready}, ensure_ascii=False), flush=True)
    if audit_only:
        return ready
    if not confirmed:
        raise ValueError("Read the revision and confirm it in notebook cell 8 before preparing training data")
    if not ready:
        raise ValueError("Insufficient complete pairs. Read readiness.json before GPU training")
    for split, items in encoded.items():
        (output / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    # Capture the complete revision and the actual confirmation action in this new run.
    shutil.copyfile(revision / "dataset300.csv", output / "source300.csv")
    shutil.copyfile(revision / "changes.json", output / "revision_history.json")
    write_json(output / "confirmed_pairs.json", records)
    write_json(output / "confirmation.json", {
        "actor": "user_running_notebook", "action": "CONFIRM_REVISED_DATA=True",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "revision_manifest_sha256": runtime.file_hash(revision / "manifest.json"),
        "scope": "metadata and revised story pairs in the named revision",
        "quality_evaluation": "pending"})
    write_json(output / "config.json", cfg)
    write_json(output / "policy.json", policy)
    write_json(output / "runtime_config.json", runtime_cfg)
    tokenizer.save_pretrained(output / "tokenizer")
    old_manifest = read_json(tokenizer_path.parent / "manifest.json")
    write_json(output / "manifest.json", {
        "stage": "phobert_adjustment_prepared", "counts": counts,
        "model_id": old_manifest["model_id"], "revision": old_manifest["revision"],
        "provenance": source, "source_sha256": adjustment.dependencies(),
        "preparation_module_sha256": runtime.file_hash(Path(__file__)),
        "environment": core.environment(), "quality_review": "pending", "rights_status": "unverified"})
    seal(output)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--revision", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-reviewed", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    prepare(args.root, args.revision, args.tokenizer, args.config, args.output,
            confirmed=args.confirm_reviewed, audit_only=args.audit_only)


if __name__ == "__main__":
    main()
