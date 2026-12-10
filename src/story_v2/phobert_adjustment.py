"""Reviewed-data adjustment pipeline; all edited examples stay pending until confirmed."""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil

from . import phobert_checkpoint_review as runtime
from . import phobert_story_v3 as core
from .phobert_conditioning_audit import literal_presence, names_from_fields
from .tiny_data import load_corpus, read_json, read_rows, seal, verify, write_json


COLUMNS = ["source_id", "split", "original_row_sha256", "topic", "characters_json", "lesson",
           "target_text", "suggested_characters_json", "audit_flags", "decision",
           "metadata_checked", "text_checked", "reviewer", "reviewed_at", "notes"]


def validate_config(cfg):
    for key in ("min_train", "min_validation", "accumulation", "epochs", "patience", "smoke_examples"):
        if type(cfg.get(key)) is not int or cfg[key] < 1:
            raise ValueError("Invalid positive integer: " + key)
    if (cfg["batch_size"] != 1 or cfg["epochs"] > 30 or cfg["min_train"] < 10
            or cfg["min_validation"] < 2 or type(cfg["seed"]) is not int):
        raise ValueError("Invalid pilot scope")
    for key in ("learning_rate", "cross_attention_learning_rate", "gradient_clip", "initial_loss_scale"):
        if not isinstance(cfg[key], (float, int)) or not math.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError("Invalid optimizer setting: " + key)
    if not 0 <= cfg["warmup_ratio"] < 1 or not 0 <= cfg["weight_decay"] < 1:
        raise ValueError("Invalid warmup/weight decay")
    if (not 4 <= cfg["source_max_tokens"] <= 256 or not 4 <= cfg["target_max_tokens"] <= 256
            or not 1 <= cfg["generation"]["max_new_tokens"] <= 254):
        raise ValueError("Context must fit the original PhoBERT model")
    return cfg


def row_hash(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def dependencies():
    # Follow local imports; unrelated API/UI files must not invalidate a model reload.
    directory = Path(__file__).parent
    pending, found = [Path(__file__)], {}
    while pending:
        path = pending.pop()
        if path.name in found:
            continue
        found[path.name] = runtime.file_hash(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = [node.module.split(".")[0]] if node.module else [a.name for a in node.names]
                pending.extend(directory / (name + ".py") for name in names
                               if (directory / (name + ".py")).is_file())
    return dict(sorted(found.items()))


def suggest_character_phrases(names, target):
    """Suggest only phrases already present literally; never approve or invent names."""
    suggestions = []
    for name in names_from_fields(names):
        candidates = [name, name.split(" - ")[0].strip()]
        words = name.split()
        if len(words) == 2 and normalize_word(words[0]) == normalize_word(words[1]):
            candidates.append(words[0])
        for start in (0, 1):
            candidates.extend(" ".join(words[start:end]) for end in range(len(words), start + 1, -1))
        match = next((c for c in candidates if c and literal_presence([c], target)[c]), name)
        suggestions.append(match)
    return suggestions


def normalize_word(value):
    return value.casefold().strip()


def seal_evidence(output, excluded=()):
    write_json(output / "COMPLETE.json", {p.relative_to(output).as_posix(): runtime.file_hash(p)
        for p in output.rglob("*") if p.is_file() and p.name not in
        {"COMPLETE.json", "desktop.ini", *excluded}})


def export_review(root, pilot, output, review_config=None):
    runtime.verify_files(pilot, ["manifest.json", "history.json"])
    manifest = read_json(pilot / "manifest.json")
    if (manifest.get("stage") != "phobert_finetuned" or manifest.get("mode") != "pilot"
            or manifest["code_sha256"] != runtime.file_hash(core.__file__)):
        raise ValueError("Export review requires the original sealed v3 pilot")
    prepared = pilot.parent / "prepared"
    verify(prepared, ["config.json", "manifest.json", "train.jsonl", "validation.jsonl"])
    if runtime.file_hash(prepared / "COMPLETE.json") != manifest["prepared_complete_sha256"]:
        raise ValueError("Prepared snapshot changed")
    base_cfg = read_json(prepared / "config.json")
    splits, provenance = load_corpus(base_cfg, root)
    if provenance != read_json(prepared / "manifest.json")["provenance"]:
        raise ValueError("Corpus differs from the training source")
    runtime.create_output(output, pilot, prepared)
    originals, form = [], []
    private = ["# PRIVATE CURATION REVIEW", "Chỉ người lớn đọc. Mọi đề xuất sửa là AI suggestion/pending.",
               "Không tự đổi approval gốc. Chỉ approve sau khi đọc cả metadata và truyện."]
    for split, rows in splits.items():
        for row in rows:
            meta = row["metadata"]
            target = row["messages"][-1]["content"]
            names = names_from_fields(meta["characters"])
            presence = literal_presence(names, target)
            flags = ["literal_characters_need_review"] if not all(presence.values()) else []
            flags.append("context_length_must_be_rechecked")
            originals.append({"split": split, "row": row})
            form.append({"source_id": meta["source_id"], "split": split, "original_row_sha256": row_hash(row),
                "topic": meta["topic"], "characters_json": json.dumps(meta["characters"], ensure_ascii=False),
                "lesson": meta["lesson"], "target_text": target,
                "suggested_characters_json": json.dumps(suggest_character_phrases(meta["characters"], target), ensure_ascii=False),
                "audit_flags": ";".join(flags), "decision": "pending"})
            private.extend(["", "## " + split + " / " + meta["source_id"],
                "Chủ đề: " + meta["topic"], "Nhân vật: " + json.dumps(meta["characters"], ensure_ascii=False),
                "Bài học: " + meta["lesson"], "Cờ: " + "; ".join(flags), target])
    (output / "originals.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in originals), encoding="utf-8")
    # Prioritize lexical mismatches, but keep the original split and source IDs.
    form.sort(key=lambda x: ("literal_characters_need_review" not in x["audit_flags"], x["split"], x["source_id"]))
    with (output / "review.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(form)
    (output / "PRIVATE_CURATION_REVIEW.md").write_text("\n".join(private), encoding="utf-8")
    shutil.copytree(prepared / "tokenizer", output / "tokenizer")
    write_json(output / "manifest.json", {"stage": "phobert_curation_queue", "provenance": provenance,
        "counts": {s: len(rows) for s, rows in splits.items()},
        "model_id": read_json(prepared / "manifest.json")["model_id"],
        "revision": read_json(prepared / "manifest.json")["revision"],
        "review_csv_mutable": True, "review_status": "pending", "rights_status": "unverified",
        "suggestion_method": "literal phrase shortening only, semantic review pending",
        "source_sha256": dependencies()})
    shutil.copyfile(prepared / "policy.json", output / "policy.json")
    write_json(output / "runtime_config.json", runtime.load_config(
        review_config or root / "configs/phobert_checkpoint_review.json"))
    seal_evidence(output, excluded={"review.csv"})
    print(json.dumps({"queue": str(output), "rows": len(form), "review_status": "pending"}), flush=True)


def accepted_rows(queue):
    verify(queue, ["manifest.json", "originals.jsonl", "policy.json", "runtime_config.json"])
    source_rows = read_rows(queue / "originals.jsonl")
    originals = {x["row"]["metadata"]["source_id"]: x for x in source_rows}
    if len(source_rows) != len(originals):
        raise ValueError("Duplicate original source ID")
    with (queue / "review.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen, accepted, audit = set(), {"train": [], "validation": []}, []
    for edited in rows:
        sid = edited["source_id"]
        if sid in seen or sid not in originals:
            raise ValueError("Duplicate or unknown review source ID")
        seen.add(sid)
        original = originals[sid]
        row = original["row"]
        if edited["split"] != original["split"] or edited["original_row_sha256"] != row_hash(row):
            raise ValueError("Source hash/split changed")
        if edited["decision"] not in ("pending", "approve", "reject"):
            raise ValueError("Invalid review decision")
        if edited["decision"] != "approve":
            audit.append({"source_id": sid, "decision": edited["decision"]})
            continue
        if (not edited["reviewer"].strip() or edited["reviewer"].strip().casefold() in
                {"ai", "codex", "chatgpt", "assistant", "pending"}
                or edited["metadata_checked"] != "yes" or edited["text_checked"] != "yes"):
            raise ValueError("Approved rows require human reviewer and both checks=yes")
        reviewed_at = datetime.fromisoformat(edited["reviewed_at"].replace("Z", "+00:00"))
        if reviewed_at.tzinfo is None:
            raise ValueError("reviewed_at must include timezone")
        names = json.loads(edited["characters_json"])
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("characters_json must be a nonempty list of strings")
        if any(not edited[k].strip() for k in ("topic", "lesson", "target_text")):
            raise ValueError("Empty reviewed content")
        if not all(literal_presence(names_from_fields(names), edited["target_text"]).values()):
            raise ValueError("Requested character phrase missing from curated target; review its wording")
        fields = {"topic": edited["topic"], "characters": "; ".join(names), "lesson": edited["lesson"]}
        policy = read_json(queue / "policy.json")
        from .guardrails import check_input, check_output
        quality_config = read_json(queue / "runtime_config.json")
        output_verdict = runtime.apply_quality_gate(edited["target_text"],
            check_output(edited["target_text"], policy), quality_config["quality_gate"])
        if check_input(fields, policy)["decision"] != "allow" or output_verdict["decision"] != "allow":
            raise ValueError("Curated input/target requires guard review")
        revised = json.loads(json.dumps(row))
        revised["metadata"].update(topic=fields["topic"], characters=names, lesson=fields["lesson"],
            target_sha256=hashlib.sha256(edited["target_text"].encode()).hexdigest())
        revised["messages"][-1]["content"] = edited["target_text"]
        revised["messages"][1]["content"] = core.source_text(fields, len(edited["target_text"].split()))
        revision = {"source_id": sid, "split": original["split"], "original_row_sha256": row_hash(row),
            "reviewer": edited["reviewer"], "reviewed_at": edited["reviewed_at"],
            "revised_row_sha256": row_hash(revised), "notes": edited["notes"]}
        accepted[original["split"]].append(revised)
        audit.append(revision)
    if seen != set(originals):
        raise ValueError("Review form must retain all original IDs; use reject instead of deleting rows")
    # Revisions may change text but must never introduce duplicate targets across splits.
    hashes = {s: {r["metadata"]["target_sha256"] for r in rs} for s, rs in accepted.items()}
    if any(len(hashes[s]) != len(accepted[s]) for s in accepted):
        raise ValueError("Duplicate revised targets within a split")
    if hashes["train"] & hashes["validation"]:
        raise ValueError("Revised target leakage across train/validation")
    return accepted, audit


def prepare(queue, output, config_path):
    if output.resolve().is_relative_to(queue.resolve()):
        raise ValueError("Prepared output must be outside the sealed curation queue")
    cfg = validate_config(read_json(config_path))
    rows, audit = accepted_rows(queue)
    counts = {s: len(v) for s, v in rows.items()}
    if counts["train"] < cfg["min_train"] or counts["validation"] < cfg["min_validation"]:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "readiness.json", {"approved_counts": counts,
            "required": {"train": cfg["min_train"], "validation": cfg["min_validation"]},
            "status": "needs_human_review", "training_executed": False})
        raise ValueError("Human-confirmed pairs are insufficient; read readiness.json. No training started.")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(queue / "tokenizer", local_files_only=True)
    encoded = {"train": [], "validation": []}
    overlength = []
    for split, examples in rows.items():
        for row in examples:
            try:
                encoded[split].append(core.encode_pair(row, tokenizer, cfg))
            except ValueError as error:
                if not str(error).startswith("overlength:"):
                    raise
                overlength.append({"source_id": row["metadata"]["source_id"], "split": split,
                                   "reason": str(error), "review_status": "pending"})
    output.mkdir(parents=True, exist_ok=False)
    counts = {s: len(v) for s, v in encoded.items()}
    write_json(output / "overlength_pending.json", overlength)
    write_json(output / "revision_history.json", audit)
    write_json(output / "config.json", cfg)
    write_json(output / "readiness.json", {"counts": counts,
        "required": {"train": cfg["min_train"], "validation": cfg["min_validation"]}, "overlength": len(overlength)})
    if counts["train"] < cfg["min_train"] or counts["validation"] < cfg["min_validation"]:
        raise ValueError("Not enough approved, complete pairs fit context; inspect readiness.json. No training started.")
    for split, examples in encoded.items():
        (output / (split + ".jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in examples), encoding="utf-8")
    shutil.copyfile(queue / "policy.json", output / "policy.json")
    runtime_cfg = runtime.load_config(config_path.parent / cfg["runtime_review_config"])
    if cfg["dev_generation_variant"] not in runtime_cfg["variants"]:
        raise ValueError("Unknown development generation variant")
    write_json(output / "runtime_config.json", runtime_cfg)
    tokenizer.save_pretrained(output / "tokenizer")
    source = read_json(queue / "manifest.json")
    write_json(output / "manifest.json", {"stage": "phobert_adjustment_prepared", "counts": counts,
        "model_id": source["model_id"], "revision": source["revision"],
        "queue_complete_sha256": runtime.file_hash(queue / "COMPLETE.json"),
        "review_csv_sha256": runtime.file_hash(queue / "review.csv"),
        "provenance": source["provenance"], "source_sha256": dependencies(),
        "environment": core.environment(), "quality_review": "pending", "rights_status": "unverified"})
    seal(output)
    print(json.dumps({"prepared": str(output), "counts": counts}), flush=True)


def prepared_contract(prepared):
    verify(prepared, ["manifest.json", "config.json", "train.jsonl", "validation.jsonl", "policy.json"])
    manifest = read_json(prepared / "manifest.json")
    if (manifest["stage"] != "phobert_adjustment_prepared" or manifest["source_sha256"] != dependencies()
            or manifest["environment"] != core.environment()):
        raise ValueError("Prepared code/environment changed")
    producer_hash = manifest.get("preparation_module_sha256")
    if producer_hash:
        producer = Path(__file__).with_name("phobert_prepare300.py")
        if runtime.file_hash(producer) != producer_hash:
            raise ValueError("Source300 preparation code changed")
    return manifest, validate_config(read_json(prepared / "config.json"))


def train(prepared, output, smoke=False):
    manifest, cfg = prepared_contract(prepared)
    cfg = dict(cfg)
    if smoke:
        cfg.update(epochs=1, patience=1)
    import torch
    from transformers import AutoTokenizer, EncoderDecoderModel
    if not torch.cuda.is_available():
        raise ValueError("GPU required")
    runtime.create_output(output, prepared, prepared)
    write_json(output / "effective_training_config.json", {**cfg, "smoke": smoke})
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); torch.cuda.manual_seed_all(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer", local_files_only=True)
    policy = read_json(prepared / "policy.json")
    runtime_cfg = read_json(prepared / "runtime_config.json")
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(manifest["model_id"], manifest["model_id"],
        encoder_revision=manifest["revision"], decoder_revision=manifest["revision"],
        encoder_attn_implementation="eager", decoder_attn_implementation="eager")
    for config in (model.config, model.generation_config):
        config.decoder_start_token_id = tokenizer.bos_token_id
        config.pad_token_id = tokenizer.pad_token_id
        config.eos_token_id = tokenizer.eos_token_id
    model.config.decoder.use_cache = False
    model.gradient_checkpointing_enable(); model.to("cuda")
    # Cross-attention is newly initialized: give it a separate, explicit experimental rate.
    groups = {"base": [], "cross_attention": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups["cross_attention" if ".crossattention." in name else "base"].append(parameter)
    if not groups["cross_attention"]:
        raise ValueError("Cross-attention parameter group not found")
    optimizer = torch.optim.AdamW([
        {"params": groups["base"], "lr": cfg["learning_rate"]},
        {"params": groups["cross_attention"], "lr": cfg["cross_attention_learning_rate"]}], weight_decay=cfg["weight_decay"])
    train_rows, val_rows = [read_rows(prepared / (s + ".jsonl")) for s in ("train", "validation")]
    if smoke:
        train_rows, val_rows = train_rows[:cfg["smoke_examples"]], val_rows[:2]
    total_steps = math.ceil(len(train_rows) / cfg["accumulation"]) * cfg["epochs"]
    warmup = max(1, int(total_steps * cfg["warmup_ratio"]))
    def scale(step):
        return (step + 1) / warmup if step < warmup else max(0.0, (total_steps - step) / max(1, total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["initial_loss_scale"])
    best, bad, history, updates, skips = math.inf, 0, [], 0, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        order = list(train_rows); random.Random(cfg["seed"] + epoch).shuffle(order)
        losses = []
        for index, row in enumerate(order):
            window = min(cfg["accumulation"], len(order) - (index // cfg["accumulation"]) * cfg["accumulation"])
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**core.collate([row], tokenizer.pad_token_id, "cuda")).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss")
            scaler.scale(loss / window).backward(); losses.append(float(loss.detach()))
            if (index + 1) % cfg["accumulation"] == 0 or index + 1 == len(order):
                scaler.unscale_(optimizer)
                if updates == 0:
                    norms = [p.grad.detach().float().norm() for p in groups["cross_attention"] if p.grad is not None]
                    cross_norm = float(torch.stack(norms).norm()) if norms else 0.0
                    if cross_norm == 0:
                        raise ValueError("No cross-attention gradient; inspect conditioning before continuing")
                    print(json.dumps({"first_cross_attention_gradient_norm": cross_norm if math.isfinite(cross_norm) else None}), flush=True)
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"]))
                if norm == 0:
                    raise ValueError("Zero training gradient")
                before = scaler.get_scale(); scaler.step(optimizer); scaler.update()
                if scaler.get_scale() >= before:
                    updates += 1; scheduler.step()
                else:
                    skips += 1
                optimizer.zero_grad(set_to_none=True)
            if (index + 1) % 10 == 0:
                print(json.dumps({"epoch": epoch, "example": index + 1, "loss": losses[-1], "updates": updates, "skips": skips}), flush=True)
        model.eval(); total, tokens = 0.0, 0
        with torch.inference_mode():
            for row in val_rows:
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(**core.collate([row], tokenizer.pad_token_id, "cuda")).loss
                count = len(row["labels"]); total += float(loss) * count; tokens += count
        value = total / tokens
        if not math.isfinite(value) or updates == 0:
            raise ValueError("Invalid validation loss or no successful updates")
        checkpoint = output / ("epoch_" + str(epoch))
        model.save_pretrained(checkpoint, safe_serialization=True); tokenizer.save_pretrained(checkpoint)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "epoch": epoch, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()}, checkpoint / "training_state.pt")
        history.append({"epoch": epoch, "checkpoint": checkpoint.name, "train_loss": sum(losses) / len(losses),
            "validation_token_mean_loss": value, "updates": updates, "skips": skips})
        # Generation is assessed separately from teacher-forced validation loss.
        from .phobert_v2_diagnose import CASES
        rng_cpu, rng_cuda, rng_python = torch.get_rng_state(), torch.cuda.get_rng_state_all(), random.getstate()
        model.config.decoder.use_cache = True
        dev_rows, private = [], ["# PRIVATE DEV REVIEW", "Prompt tổng hợp; người lớn duyệt, quality pending."]
        for case in CASES:
            raw, verdict, stats = runtime.generate(model, tokenizer, cfg, policy, runtime_cfg,
                case["fields"], cfg["dev_generation_variant"])
            dev_rows.append({"case_id": case["case_id"], "fixture": "synthetic", "guard": verdict, "stats": stats})
            private.extend(["", "## " + case["case_id"], json.dumps(case["fields"], ensure_ascii=False), raw])
            if verdict["decision"] == "error":
                raise ValueError("Development generation failed")
        model.config.decoder.use_cache = False
        torch.set_rng_state(rng_cpu); torch.cuda.set_rng_state_all(rng_cuda); random.setstate(rng_python)
        write_json(output / f"dev_epoch_{epoch}.json", dev_rows)
        (output / f"PRIVATE_DEV_EPOCH_{epoch}.md").write_text("\n".join(private), encoding="utf-8")
        if value < best:
            best, bad, selected = value, 0, checkpoint.name
        else:
            bad += 1
        write_json(output / "history.json", history)
        print(json.dumps(history[-1]), flush=True)
        if bad >= cfg["patience"]:
            break
    write_json(output / "manifest.json", {"stage": "phobert_adjusted", "mode": "smoke" if smoke else "pilot",
        "prepared": str(prepared.resolve()), "prepared_complete_sha256": runtime.file_hash(prepared / "COMPLETE.json"),
        "selected_checkpoint": selected, "source_sha256": dependencies(), "environment": core.environment(),
        "quality_review": "pending", "gpu": torch.cuda.get_device_name(0), "updates": updates, "skips": skips})
    seal_evidence(output)


def verify_trained_run(run, allow_smoke=False):
    runtime.verify_files(run, ["manifest.json", "history.json"])
    manifest = read_json(run / "manifest.json")
    if (manifest.get("stage") != "phobert_adjusted" or manifest.get("mode") not in
            ({"pilot", "smoke"} if allow_smoke else {"pilot"})):
        raise ValueError("Only a completed adjusted pilot can be used for inference")
    prepared = Path(manifest["prepared"])
    _source, cfg = prepared_contract(prepared)
    if (manifest["source_sha256"] != dependencies() or manifest["environment"] != core.environment()
            or manifest["prepared_complete_sha256"] != runtime.file_hash(prepared / "COMPLETE.json")):
        raise ValueError("Adjusted run contract mismatch")
    return manifest, cfg, read_json(prepared / "policy.json")


def reload_check(run, output):
    manifest, cfg, policy = verify_trained_run(run, allow_smoke=True)
    runtime.create_output(output, run, Path(manifest["prepared"]))
    epoch = int(manifest["selected_checkpoint"].split("_")[-1])
    model, tokenizer, evidence = runtime.load_checkpoint(run, epoch, manifest)
    runtime_cfg = read_json(Path(manifest["prepared"]) / "runtime_config.json")
    from .phobert_v2_diagnose import CASES
    _raw, verdict, stats = runtime.generate(model, tokenizer, cfg, policy, runtime_cfg,
        CASES[0]["fields"], cfg["dev_generation_variant"])
    report = {"status": "failed" if verdict["decision"] == "error" else "passed",
        "quality_review": "pending", "guard": verdict, "stats": stats, "checkpoint": evidence,
        "run_complete_sha256": runtime.file_hash(run / "COMPLETE.json")}
    write_json(output / "reload.json", report)
    if report["status"] == "failed":
        raise ValueError("Fresh-process reload generation failed")
    seal(output)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["export-review", "prepare", "smoke", "train", "reload-check"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--queue", type=Path)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    required = {"export-review": ["run"], "prepare": ["queue", "config"],
                "smoke": ["prepared"], "train": ["prepared"], "reload-check": ["run"]}[args.command]
    if any(getattr(args, name) is None for name in required):
        parser.error("Missing arguments for " + args.command + ": " + ", ".join(required))
    if args.command == "export-review":
        export_review(args.root, args.run, args.output, args.config)
    elif args.command == "prepare":
        prepare(args.queue, args.output, args.config)
    elif args.command == "reload-check":
        reload_check(args.run, args.output)
    else:
        train(args.prepared, args.output, smoke=args.command == "smoke")


if __name__ == "__main__":
    main()
