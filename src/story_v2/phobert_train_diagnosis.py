"""Diagnose a trained source300 pilot on seen prompts and controlled name changes."""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import re
from pathlib import Path

from . import phobert_checkpoint_review as review
from . import phobert_story_v3 as core
from .phobert_conditioning_audit import literal_presence, names_from_fields, similarity, teacher_loss
from .tiny_data import read_json, read_rows, seal, verify, write_json


def diagnostic_names(value):
    return names_from_fields(re.split(r"[;,]|\bvà\b", value, flags=re.IGNORECASE))


def validate_config(cfg):
    for key in ("train_samples", "validation_samples"):
        if type(cfg.get(key)) is not int or not 1 <= cfg[key] <= 10:
            raise ValueError("Diagnostic sample count must be between 1 and 10")
    if type(cfg.get("seed")) is not int or type(cfg.get("max_new_tokens")) is not int or not 1 <= cfg["max_new_tokens"] <= 250:
        raise ValueError("Invalid diagnostic seed/token budget")
    if not isinstance(cfg["generation_variants"], list) or not cfg["generation_variants"] or any(not isinstance(v, str) for v in cfg["generation_variants"]) or len(set(cfg["generation_variants"])) != len(cfg["generation_variants"]):
        raise ValueError("Choose unique generation variants")
    if not isinstance(cfg["replacement_characters"], str) or not diagnostic_names(cfg["replacement_characters"]):
        raise ValueError("Replacement character names are required")
    return cfg


def select_pairs(records, encoded, cfg):
    by_id = {r["row"]["metadata"]["source_id"]: r for r in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate confirmed source IDs")
    selected = []
    for split, limit in (("train", cfg["train_samples"]), ("validation", cfg["validation_samples"])):
        candidates = sorted(encoded[split], key=lambda r: r["source_id"])
        if len(candidates) < limit:
            raise ValueError("Not enough diagnostic pairs in " + split)
        for encoded_row in random.Random(cfg["seed"]).sample(candidates, limit):
            confirmed = by_id.get(encoded_row["source_id"])
            if confirmed is None or confirmed["split"] != split:
                raise ValueError("Prepared pair ID/split differs from confirmed data")
            selected.append((split, confirmed["row"], encoded_row))
    return selected


def run(pilot, output, config_path, review_config_path):
    cfg = validate_config(read_json(config_path))
    runtime_cfg = review.load_config(review_config_path)
    if any(v not in runtime_cfg["variants"] for v in cfg["generation_variants"]):
        raise ValueError("Unknown generation variant")
    manifest, train_cfg, policy = review.verify_run(pilot)
    prepared = Path(manifest["prepared"])
    verify(prepared, ["manifest.json", "train.jsonl", "validation.jsonl", "confirmed_pairs.json"])
    pairs = select_pairs(read_json(prepared / "confirmed_pairs.json"),
                         {s: read_rows(prepared / (s + ".jsonl")) for s in ("train", "validation")}, cfg)
    review.create_output(output, pilot, prepared)
    write_json(output / "config.json", cfg)
    write_json(output / "review_config.json", runtime_cfg)
    epoch = int(manifest["selected_checkpoint"].split("_")[-1])
    model, tokenizer, evidence = review.load_checkpoint(pilot, epoch, manifest)
    model.eval()
    records = []
    private = ["# Chẩn đoán mẫu train và đổi tên",
               "Chỉ người lớn đọc. Loss khi đổi tên vẫn dùng nhãn gốc để đối chiếu, không phải mục tiêu đúng cho đề mới."]
    errors = 0
    for split, pair, encoded in pairs:
        target = pair["messages"][-1]["content"]
        length = len(target.split())
        fields = core.fields_from_row(pair)
        reconstructed = core.encode_pair(pair, tokenizer, train_cfg)
        if reconstructed != encoded:
            raise ValueError("Current segmentation/tokenizer differs from prepared pair")
        private.extend(["", "## " + split + " / " + encoded["source_id"], "### Truyện đích", target])
        previous = {}
        for condition in ("seen_prompt", "renamed_characters"):
            edited = dict(fields)
            if condition == "renamed_characters":
                edited["characters"] = cfg["replacement_characters"]
            local_review = copy.deepcopy(runtime_cfg)
            local_review["seed"] = cfg["seed"]
            local_review["reference_length"] = length
            local_train = copy.deepcopy(train_cfg)
            local_train["generation"]["max_new_tokens"] = cfg["max_new_tokens"]
            loss = teacher_loss(model, tokenizer, edited, encoded["labels"], length, train_cfg["source_max_tokens"])
            for variant in cfg["generation_variants"]:
                raw, verdict, stats = review.generate(model, tokenizer, local_train, policy, local_review, edited, variant)
                presence = literal_presence(diagnostic_names(edited["characters"]), raw)
                item = {"source_id": encoded["source_id"], "split": split, "condition": condition,
                        "variant": variant, "reference_length": length, "original_target_loss": loss,
                        "requested_names": len(presence), "present_names": sum(presence.values()),
                        "all_requested_names_present": all(presence.values()),
                        "guard": verdict, "stats": stats,
                        "output_vs_original_target": similarity(target, raw)}
                if condition == "seen_prompt":
                    previous[variant] = (raw, loss)
                else:
                    original_raw, original_loss = previous[variant]
                    item["renamed_input_loss_delta"] = loss - original_loss
                    item["output_vs_seen_prompt"] = similarity(original_raw, raw)
                records.append(item)
                errors += int(verdict["decision"] == "error")
                private.extend(["### " + condition + " / " + variant,
                                json.dumps(edited, ensure_ascii=False), raw,
                                json.dumps({"guard": verdict, "stats": stats}, ensure_ascii=False)])
                # Stream metadata only. Raw/reference text stays in the private file.
                print(json.dumps({k: item[k] for k in ("source_id", "split", "condition", "variant",
                      "original_target_loss", "requested_names", "present_names")}, ensure_ascii=False), flush=True)
                write_json(output / "results.json", records)
                (output / "PRIVATE_REVIEW.md").write_text("\n".join(private), encoding="utf-8")
    summary = []
    for split in ("train", "validation"):
        for condition in ("seen_prompt", "renamed_characters"):
            for variant in cfg["generation_variants"]:
                group = [r for r in records if (r["split"], r["condition"], r["variant"]) == (split, condition, variant)]
                summary.append({"split": split, "condition": condition, "variant": variant, "cases": len(group),
                                "all_names_present": sum(r["all_requested_names_present"] for r in group),
                                "guard_allow": sum(r["guard"]["decision"] == "allow" for r in group),
                                "eos_present": sum(bool(r["stats"].get("eos_present")) for r in group)})
    with (output / "summary.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_json(output / "report.json", {"status": "failed" if errors else "complete",
               "checkpoint": evidence, "cases": len(pairs), "generations": len(records),
               "errors": errors, "summary": summary, "training_executed": False, "quality_review": "pending",
               "config_sha256": review.file_hash(config_path),
               "review_config_sha256": review.file_hash(review_config_path),
               "prepared_complete_sha256": review.file_hash(prepared / "COMPLETE.json"),
               "pilot_complete_sha256": review.file_hash(pilot / "COMPLETE.json"),
               "diagnosis_module_sha256": review.file_hash(Path(__file__))})
    if errors:
        raise ValueError("Generation errors occurred. Read partial diagnostic report.")
    seal(output)
    print("Báo cáo: " + str(output / "report.json"), flush=True)
    print("Truyện người lớn đối chiếu: " + str(output / "PRIVATE_REVIEW.md"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--review-config", type=Path, required=True)
    args = parser.parse_args()
    run(args.run, args.output, args.config, args.review_config)


if __name__ == "__main__":
    main()
