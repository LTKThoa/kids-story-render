"""Resume completed PhoBERT epochs into a new run, preserving the interrupted source."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import struct

from . import phobert_adjustment as adjustment
from . import phobert_checkpoint_review as runtime
from . import phobert_story_v3 as core
from .tiny_data import read_json, read_rows, verify, write_json


def history_state(history):
    best, bad, selected = math.inf, 0, None
    for row in history:
        value = float(row["validation_token_mean_loss"])
        if not math.isfinite(value):
            raise ValueError("Non-finite history loss")
        if value < best:
            best, bad, selected = value, 0, row["checkpoint"]
        else:
            bad += 1
    return best, bad, selected


def valid_weights(path):
    """Read the safetensors header and verify its offsets against the complete file."""
    if not path.is_file() or path.stat().st_size < 10:
        return False
    try:
        with path.open("rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            if not 2 <= size <= min(64 * 1024 * 1024, path.stat().st_size - 8):
                return False
            header = json.loads(handle.read(size))
        offsets = [value["data_offsets"] for key, value in header.items() if key != "__metadata__"]
        payload = path.stat().st_size - 8 - size
        return bool(offsets) and all(0 <= start <= end <= payload for start, end in offsets) and max(end for _, end in offsets) == payload
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return False


def checkpoint_complete(source, epoch):
    directory = source / ("epoch_" + str(epoch))
    required = ["config.json", "generation_config.json", "tokenizer_config.json",
                "vocab.txt", "bpe.codes", "training_state.pt"]
    if any(not (directory / name).is_file() or (directory / name).stat().st_size == 0 for name in required):
        return False
    if not valid_weights(directory / "model.safetensors"):
        return False
    # A history row plus the dev result marks the original epoch-end boundary.
    if not (source / f"dev_epoch_{epoch}.json").is_file():
        return False
    try:
        for name in ("config.json", "generation_config.json", "tokenizer_config.json"):
            read_json(directory / name)
        dev = read_json(source / f"dev_epoch_{epoch}.json")
        return isinstance(dev, list) and bool(dev)
    except (OSError, ValueError):
        return False


def inspect_run(source, prepared):
    verify(prepared, ["manifest.json", "config.json", "train.jsonl", "validation.jsonl"])
    cfg = adjustment.validate_config(read_json(prepared / "config.json"))
    effective = read_json(source / "effective_training_config.json")
    if effective != {**cfg, "smoke": False}:
        raise ValueError("Interrupted run config differs from the prepared pilot")
    current = read_json(source / "history.json")
    prior = read_json(source / "prior_history.json") if (source / "prior_history.json").is_file() else []
    by_epoch = {}
    for row in prior + current:
        epoch = row["epoch"]
        if type(epoch) is not int or row["checkpoint"] != f"epoch_{epoch}":
            raise ValueError("Invalid checkpoint history")
        if epoch in by_epoch and by_epoch[epoch] != row:
            raise ValueError("Conflicting history rows")
        by_epoch[epoch] = row
    history = [by_epoch[e] for e in sorted(by_epoch)]
    if not history or [r["epoch"] for r in history] != list(range(1, len(history) + 1)):
        raise ValueError("History must contain consecutive epoch boundaries")
    complete = [r["epoch"] for r in history if checkpoint_complete(source, r["epoch"])]
    if not complete:
        raise ValueError("No complete checkpoint is visible. Wait for Drive sync and inspect files.")
    last = max(complete)
    history = [r for r in history if r["epoch"] <= last]
    best, bad, selected = history_state(history)
    selected_epoch = int(selected.split("_")[-1])
    if selected_epoch not in complete:
        raise ValueError("Best historical checkpoint is incomplete; cannot preserve checkpoint selection")
    return {"last_epoch": last, "next_epoch": last + 1, "max_epochs": cfg["epochs"],
            "best_validation_loss": best, "bad_epochs": bad, "selected_checkpoint": selected,
            "history": history, "cfg": cfg, "available_epochs": complete,
            "training_required": last < cfg["epochs"] and bad < cfg["patience"],
            "optimizer_state_validation": "deferred_until_resume_load"}


def copy_checkpoint(source, output, name):
    # Copy only the last/best checkpoint, avoiding duplication of every historical epoch.
    directory = source / name
    destination = output / name
    destination.mkdir()
    for path in directory.iterdir():
        if path.is_file() and path.name != "desktop.ini":
            shutil.copyfile(path, destination / path.name)
    epoch = int(name.split("_")[-1])
    for filename in (f"dev_epoch_{epoch}.json", f"PRIVATE_DEV_EPOCH_{epoch}.md"):
        if (source / filename).is_file():
            shutil.copyfile(source / filename, output / filename)


def restore_state(state, plan, optimizer, scheduler, scaler, torch):
    last = plan["history"][-1]
    if state.get("epoch") != plan["last_epoch"]:
        raise ValueError("Optimizer epoch differs from history")
    for key in ("optimizer", "scheduler", "scaler", "torch_rng", "cuda_rng"):
        if key not in state:
            raise ValueError("Incomplete training state: " + key)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    if scheduler.last_epoch != last["updates"]:
        raise ValueError("Scheduler/update count mismatch")
    if len(state["cuda_rng"]) != torch.cuda.device_count():
        raise ValueError("CUDA device count differs from the saved RNG state")
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    # Legacy epochs did not save Python RNG. Their global random stream stayed at seed.
    if "python_rng" in state:
        random.setstate(state["python_rng"])
    else:
        random.seed(plan["cfg"]["seed"])


def resume(source, prepared, output):
    manifest, cfg = adjustment.prepared_contract(prepared)
    plan = inspect_run(source, prepared)
    if output.resolve().is_relative_to(source.resolve()) or output.resolve().is_relative_to(prepared.resolve()):
        raise ValueError("Resume output must be outside source artifacts")
    import torch
    from transformers import AutoTokenizer, EncoderDecoderModel
    if not torch.cuda.is_available():
        raise ValueError("GPU NVIDIA required to resume")
    runtime.create_output(output, source, prepared)
    write_json(output / "effective_training_config.json", {**cfg, "smoke": False})
    write_json(output / "prior_history.json", plan["history"])
    last_name = "epoch_" + str(plan["last_epoch"])
    source_files = [p for p in (source / last_name).iterdir() if p.is_file() and p.name != "desktop.ini"]
    evidence = {p.name: runtime.file_hash(p) for p in source_files}
    write_json(output / "resume_provenance.json", {
        "source": str(source.resolve()), "prepared": str(prepared.resolve()),
        "last_epoch": plan["last_epoch"], "next_epoch": plan["next_epoch"],
        "max_epochs": cfg["epochs"], "source_checkpoint_sha256": evidence,
        "history_sha256": runtime.file_hash(source / "history.json"),
        "prepared_complete_sha256": runtime.file_hash(prepared / "COMPLETE.json"),
        "resume_module_sha256": runtime.file_hash(Path(__file__)),
        "optimizer_state_validation": "pending"})
    print(json.dumps({k: plan[k] for k in ("last_epoch", "next_epoch", "max_epochs", "training_required")}), flush=True)
    for name in sorted({last_name, plan["selected_checkpoint"]}):
        copy_checkpoint(source, output, name)
    # The copied bytes must match the checkpoint inspected before the copy.
    for name, expected in evidence.items():
        if runtime.file_hash(output / last_name / name) != expected:
            raise ValueError("Source checkpoint changed during resume snapshot")
    model = EncoderDecoderModel.from_pretrained(output / last_name, local_files_only=True, use_safetensors=True)
    model.config.decoder.use_cache = False
    model.gradient_checkpointing_enable()
    model.to("cuda")
    tokenizer = AutoTokenizer.from_pretrained(output / last_name, local_files_only=True)
    policy = read_json(prepared / "policy.json")
    runtime_cfg = read_json(prepared / "runtime_config.json")
    groups = {"base": [], "cross_attention": []}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            groups["cross_attention" if ".crossattention." in name else "base"].append(parameter)
    if not groups["cross_attention"]:
        raise ValueError("Cross-attention parameter group missing")
    optimizer = torch.optim.AdamW([
        {"params": groups["base"], "lr": cfg["learning_rate"]},
        {"params": groups["cross_attention"], "lr": cfg["cross_attention_learning_rate"]}],
        weight_decay=cfg["weight_decay"])
    train_rows, val_rows = [read_rows(prepared / (s + ".jsonl")) for s in ("train", "validation")]
    total_steps = math.ceil(len(train_rows) / cfg["accumulation"]) * cfg["epochs"]
    warmup = max(1, int(total_steps * cfg["warmup_ratio"]))
    def scale(step):
        return (step + 1) / warmup if step < warmup else max(0.0, (total_steps - step) / max(1, total_steps - warmup))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, scale)
    scaler = torch.amp.GradScaler("cuda", init_scale=cfg["initial_loss_scale"])
    # This local project checkpoint contains optimizer/RNG objects from the user's own run.
    state = torch.load(output / last_name / "training_state.pt", map_location="cpu", weights_only=False)
    restore_state(state, plan, optimizer, scheduler, scaler, torch)
    del state
    best, bad, selected = history_state(plan["history"])
    available = {last_name, selected}
    history = [r for r in plan["history"] if r["checkpoint"] in available]
    updates, skips = plan["history"][-1]["updates"], plan["history"][-1]["skips"]
    write_json(output / "history.json", history)
    provenance = read_json(output / "resume_provenance.json")
    provenance["optimizer_state_validation"] = "passed"
    write_json(output / "resume_provenance.json", provenance)
    for epoch in (range(plan["next_epoch"], cfg["epochs"] + 1) if plan["training_required"] else []):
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
            "cuda_rng": torch.cuda.get_rng_state_all(), "python_rng": random.getstate()}, checkpoint / "training_state.pt")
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
    write_json(output / "manifest.json", {"stage": "phobert_adjusted", "mode": "pilot",
        "prepared": str(prepared.resolve()), "prepared_complete_sha256": runtime.file_hash(prepared / "COMPLETE.json"),
        "selected_checkpoint": selected, "source_sha256": adjustment.dependencies(), "environment": core.environment(),
        "quality_review": "pending", "gpu": torch.cuda.get_device_name(0), "updates": updates, "skips": skips})
    adjustment.seal_evidence(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "resume"])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "inspect":
        plan = inspect_run(args.source, args.prepared)
        print(json.dumps({k: v for k, v in plan.items() if k not in {"history", "cfg"}}, ensure_ascii=False), flush=True)
    else:
        if args.output is None:
            parser.error("--output is required for resume")
        resume(args.source, args.prepared, args.output)


if __name__ == "__main__":
    main()
