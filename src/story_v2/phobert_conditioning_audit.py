"""Audit sealed input/target pairs and test sensitivity to controlled input changes."""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from difflib import SequenceMatcher
import gc
import hashlib
import json
import random
import re
from pathlib import Path

from . import phobert_checkpoint_review as review
from . import phobert_story_v3 as training
from .guardrails import normalize
from .tiny_data import load_corpus, read_json, read_rows, seal, verify, write_json


def names_from_fields(value):
    names = value if isinstance(value, list) else value.split(";")
    return [re.sub(r"\([^)]*\)", "", name).strip() for name in names if name.strip()]


def literal_presence(names, text):
    text = normalize(text)
    return {name: bool(re.search(r"(?<!\w)" + re.escape(normalize(name)) + r"(?!\w)", text))
            for name in names if name}


def join_pairs(splits, encoded):
    """Require one exact source-ID join per prepared example; never guess by row index."""
    result = {}
    seen = set()
    for split in ("train", "validation"):
        by_id = {}
        for row in splits[split]:
            sid = row["metadata"]["source_id"]
            if sid in by_id:
                raise ValueError("Duplicate original source ID")
            by_id[sid] = row
        result[split] = []
        for item in encoded[split]:
            sid = item["source_id"]
            if sid in seen or sid not in by_id:
                raise ValueError("Ambiguous or missing prepared source ID")
            seen.add(sid)
            result[split].append((by_id[sid], item))
    return result


def audit_pairs(pairs):
    rows, private = [], ["# PRIVATE DATA AUDIT", "",
        "Chỉ người lớn đọc. Dữ liệu train/validation đã có, không phải final.",
        "Cờ khớp chữ chỉ để rà soát; không thay đổi approval hoặc metadata gốc."]
    inputs = {}
    for split, examples in pairs.items():
        for row, encoded in examples:
            target = row["messages"][-1]["content"]
            fields = training.fields_from_row(row)
            source = training.source_text(fields, len(target.split()))
            presence = literal_presence(names_from_fields(row["metadata"]["characters"]), target)
            target_hash = hashlib.sha256(target.encode("utf-8")).hexdigest()
            if target_hash != row["metadata"]["target_sha256"]:
                raise ValueError("Original target hash mismatch")
            key = normalize(source)
            inputs.setdefault(key, set()).add(target_hash)
            item = {"source_id": encoded["source_id"], "split": split,
                    "target_sha256": target_hash,
                    "source_tokens": len(encoded["input_ids"]), "target_tokens": len(encoded["labels"]),
                    "missing_literal_character_count": sum(not hit for hit in presence.values()),
                    "literal_character_presence": presence,
                    "opening_8_units": " ".join(normalize(target).split()[:8]),
                    "audit_review_status": "pending"}
            rows.append(item)
            private.extend(["", "## " + split + " / " + encoded["source_id"],
                "Input thật khi prepare: " + source,
                "Khớp chữ tên/vai trò (không phải nhãn chất lượng): " + json.dumps(presence, ensure_ascii=False),
                "Target gốc, không sửa:", "", target])
    summary = {
        "counts": {s: len(v) for s, v in pairs.items()},
        "rows_with_missing_literal_character": sum(r["missing_literal_character_count"] > 0 for r in rows),
        "identical_inputs_with_multiple_target_hashes": sum(len(v) > 1 for v in inputs.values()),
        "common_openings": Counter(r["opening_8_units"] for r in rows).most_common(5),
        "semantic_metadata_alignment": "pending_human_review",
    }
    return {"summary": summary, "rows": rows}, "\n".join(private)


def load_pairs(root, run):
    review.verify_files(run, ["manifest.json", "history.json"])
    manifest = read_json(run / "manifest.json")
    if manifest.get("mode") != "pilot" or manifest["code_sha256"] != review.file_hash(training.__file__):
        raise ValueError("Pilot/source contract mismatch")
    # Resolve the known sibling directory so CPU audit also works on Windows.
    prepared = run.parent / "prepared"
    verify(prepared, ["manifest.json", "config.json", "train.jsonl", "validation.jsonl"])
    if review.file_hash(prepared / "COMPLETE.json") != manifest["prepared_complete_sha256"]:
        raise ValueError("Prepared hash mismatch")
    cfg = read_json(prepared / "config.json")
    splits, provenance = load_corpus(cfg, root)
    if provenance != read_json(prepared / "manifest.json")["provenance"]:
        raise ValueError("Corpus provenance differs from the training snapshot")
    encoded = {s: read_rows(prepared / (s + ".jsonl")) for s in ("train", "validation")}
    pairs = join_pairs(splits, encoded)
    expected = read_json(prepared / "manifest.json")["counts"]
    if {s: len(v) for s, v in pairs.items()} != expected:
        raise ValueError("Prepared counts mismatch")
    return pairs, prepared, provenance


def variants(fields, replacements):
    yield "original_input", copy.deepcopy(fields)
    for key in ("characters", "topic", "lesson"):
        changed = copy.deepcopy(fields)
        changed[key] = replacements[key]
        if changed[key] == fields[key]:
            raise ValueError("Diagnostic replacement must change the field")
        yield "change_" + key, changed


def similarity(original, changed):
    a, b = normalize(original), normalize(changed)
    def grams(text):
        words = text.split()
        return {tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2))}
    ga, gb = grams(a), grams(b)
    return {"exact_same_normalized_output": a == b,
            "character_sequence_similarity": SequenceMatcher(None, a, b, autojunk=False).ratio(),
            "word_trigram_jaccard": len(ga & gb) / len(ga | gb) if ga | gb else None}


def teacher_loss(model, tokenizer, fields, target_labels, length, max_source):
    import torch
    inputs = tokenizer(training.segment(training.source_text(fields, length)),
                       truncation=False)["input_ids"]
    if len(inputs) > max_source:
        raise ValueError("Diagnostic source exceeds original context")
    batch = training.collate([{"input_ids": inputs, "labels": target_labels}], tokenizer.pad_token_id, "cuda")
    with torch.inference_mode():
        value = model(**batch).loss
    result = float(value.detach().cpu())
    import math
    if not math.isfinite(result):
        raise ValueError("Non-finite conditional loss")
    return result


def run(root, pilot, output, config_path, review_config_path, cpu_only=False):
    cfg = read_json(config_path)
    if (not cfg["epochs"] or any(type(e) is not int or e < 1 for e in cfg["epochs"])
            or type(cfg["samples_per_split"]) is not int or not 1 <= cfg["samples_per_split"] <= 5):
        raise ValueError("Invalid diagnostic scope")
    if set(cfg["replacements"]) != {"characters", "topic", "lesson"}:
        raise ValueError("Invalid field replacement config")
    pairs, prepared, corpus_provenance = load_pairs(root, pilot)
    review.create_output(output, pilot, prepared)
    report, private = audit_pairs(pairs)
    evidence = {"training_executed": False, "final_used": False, "quality_review": "pending",
        "run_complete_sha256": review.file_hash(pilot / "COMPLETE.json"),
        "config": cfg, "config_sha256": review.file_hash(config_path),
        "corpus_provenance": corpus_provenance,
        "local_source_sha256": {p.name: review.file_hash(p) for p in Path(__file__).parent.glob("*.py")}}
    write_json(output / "data_audit.json", {**evidence, **report})
    (output / "PRIVATE_DATA_AUDIT.md").write_text(private, encoding="utf-8")
    # Opening snippets stay in the adult audit artifact, not the standard log.
    print(json.dumps({k: v for k, v in report["summary"].items() if k != "common_openings"},
                     ensure_ascii=False), flush=True)
    if cpu_only:
        write_json(output / "status.json", {"status": "cpu_audit_complete", "gpu_probe_executed": False})
        seal(output)
        return

    import torch
    review_cfg = review.load_config(review_config_path)
    if cfg["generation_variant"] not in review_cfg["variants"]:
        raise ValueError("Unknown generation variant")
    manifest, train_cfg, policy = review.verify_run(pilot)
    evidence["inference_provenance"] = review.provenance(review_config_path)
    evidence["review_config"] = review_cfg
    selected = []
    for split, examples in pairs.items():
        ordered = sorted(examples, key=lambda pair: pair[1]["source_id"])
        if len(ordered) < cfg["samples_per_split"]:
            raise ValueError("Not enough train/validation samples")
        chosen = random.Random(cfg["seed"]).sample(ordered, cfg["samples_per_split"])
        selected.extend((split, row, encoded) for row, encoded in chosen)
    records, checkpoint_evidence = [], []
    private = ["# PRIVATE CONDITIONING REVIEW", "",
        "Chỉ người lớn đọc. Train/validation, không phải bộ final hoặc điểm chất lượng.",
        "Prompt đổi từng trường là fixture tổng hợp. Target gốc cố ý giữ cố định để đối chiếu loss; không phải đáp án đúng của prompt đã đổi.",
        "Loss delta/độ giống nhau chỉ là chẩn đoán; không chứng minh model hiểu ngữ nghĩa."]

    def save(status):
        write_json(output / "conditioning_report.json", {**evidence, "status": status,
            "checkpoints": checkpoint_evidence, "results": records})
        (output / "PRIVATE_CONDITIONING_REVIEW.md").write_text("\n".join(private), encoding="utf-8")

    save("running")
    try:
        for epoch in cfg["epochs"]:
            model, tokenizer, cp = review.load_checkpoint(pilot, epoch, manifest)
            checkpoint_evidence.append(cp)
            try:
                for split, row, encoded in selected:
                    # Exact re-encoding tests the real prepared mapping, including shifted labels/EOS.
                    if training.encode_pair(row, tokenizer, train_cfg) != encoded:
                        raise ValueError("Re-encoded source/labels differ from sealed prepared example")
                    fields = training.fields_from_row(row)
                    length = len(row["messages"][-1]["content"].split())
                    case_cfg = {**review_cfg, "reference_length": length}
                    base_raw, base_loss = None, None
                    for variant_name, changed_fields in variants(fields, cfg["replacements"]):
                        loss = teacher_loss(model, tokenizer, changed_fields, encoded["labels"],
                                            length, train_cfg["source_max_tokens"])
                        raw, verdict, stats = review.generate(model, tokenizer, train_cfg, policy,
                            case_cfg, changed_fields, cfg["generation_variant"])
                        if verdict["decision"] == "error" or not stats:
                            raise RuntimeError("Conditioning generation failed or input not accepted")
                        if variant_name == "original_input":
                            base_raw, base_loss = raw, loss
                        record = {"epoch": epoch, "split": split, "source_id": encoded["source_id"],
                            "input_variant": variant_name, "conditional_target_loss": loss,
                            "loss_delta_from_original_input": loss - base_loss,
                            "output_similarity_to_original_input": similarity(base_raw, raw),
                            "requested_character_literal_presence": literal_presence(
                                names_from_fields(changed_fields["characters"]), raw),
                            "guard": verdict, "stats": stats, "review_status": "pending"}
                        records.append(record)
                        private.extend(["", "## " + str(epoch) + " / " + split + " / " + encoded["source_id"] + " / " + variant_name,
                            "Input: " + json.dumps(changed_fields, ensure_ascii=False),
                            "Target gốc chỉ dùng đối chiếu loss:", row["messages"][-1]["content"],
                            "Output thô chưa duyệt:", raw])
                        # No raw text/input/target printed in the normal notebook log.
                        print(json.dumps({"epoch": epoch, "split": split, "input_variant": variant_name,
                            "loss_delta": record["loss_delta_from_original_input"],
                            "output_similarity": record["output_similarity_to_original_input"],
                            "decision": verdict["decision"]}), flush=True)
                        save("running")
            finally:
                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
    except Exception:
        save("failed")
        raise
    save("complete")
    seal(output)
    print("Conditioning report: " + str(output / "conditioning_report.json"), flush=True)
    print("Private adult data review: " + str(output / "PRIVATE_DATA_AUDIT.md"), flush=True)
    print("Private adult generation review: " + str(output / "PRIVATE_CONDITIONING_REVIEW.md"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--review-config", required=True, type=Path)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    run(args.root, args.run, args.output, args.config, args.review_config, args.cpu_only)


if __name__ == "__main__":
    main()
