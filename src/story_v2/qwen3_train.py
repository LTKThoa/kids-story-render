"""QLoRA training, sealed Trainer checkpoints and fresh-process Qwen3 reload checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from . import qwen3_story as story
from .tiny_data import read_json, read_rows, seal, verify, write_json

RESUME_FILES = ["trainer_state.json", "optimizer.pt", "scheduler.pt", "scaler.pt", "rng_state.pth",
                "adapter_config.json", "adapter_model.safetensors"]


def contract(prepared, mode):
    manifest, cfg = story.prepared_contract(prepared)
    return {"prepared_complete": story.digest(prepared / "COMPLETE.json"),
            "mode": mode, "config": cfg, "code": story.code_hashes(), "environment": story.versions()}


def validate_resume(checkpoint, expected):
    checkpoint = Path(checkpoint).resolve()
    verify(checkpoint, RESUME_FILES)
    parent = checkpoint.parent.parent
    old = read_json(parent / "training_contract.json")
    if old != expected:
        raise ValueError("Resume data/config/code/environment/mode differs from the saved run")
    state = read_json(checkpoint / "trainer_state.json")
    if checkpoint.name != "checkpoint-" + str(state["global_step"]) or state["global_step"] <= 0:
        raise ValueError("Checkpoint step differs from Trainer state")
    return state


def adapter_fingerprint(model):
    from peft import get_peft_model_state_dict
    import torch
    value = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model).items()):
        if not torch.isfinite(tensor).all():
            raise ValueError("Non-finite adapter tensor")
        value.update(name.encode())
        value.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def verify_run(run, prepared, allow_smoke=False):
    verify(run, ["manifest.json", "training_contract.json", "adapter/adapter_config.json",
                 "adapter/adapter_model.safetensors", "metrics.json"])
    manifest = read_json(run / "manifest.json")
    modes = {"smoke", "pilot"} if allow_smoke else {"pilot"}
    if manifest.get("stage") != "qwen3_qlora" or manifest.get("mode") not in modes:
        raise ValueError("Expected a completed Qwen3 pilot")
    if read_json(run / "training_contract.json") != contract(prepared, manifest["mode"]):
        raise ValueError("Qwen3 run/prepared/environment contract mismatch")
    return manifest


def check_smoke(prepared, checked):
    verify(checked, ["report.json"])
    report = read_json(checked / "report.json")
    if (report.get("status") != "passed" or report.get("mode") != "smoke"
            or report.get("prepared_complete") != story.digest(prepared / "COMPLETE.json")
            or report.get("environment") != story.versions() or report.get("code") != story.code_hashes()):
        raise ValueError("Pilot needs a successful fresh-process smoke reload for this prepared snapshot")


def train(prepared, output, mode, smoke_check=None, resume_from=None):
    if mode not in ("smoke", "pilot"):
        raise ValueError("Unknown training mode")
    manifest, cfg = story.prepared_contract(prepared)
    expected = contract(prepared, mode)
    if mode == "pilot":
        if smoke_check is None:
            raise ValueError("Pilot requires --smoke-check")
        check_smoke(prepared, smoke_check)
    if resume_from is not None:
        if mode != "pilot":
            raise ValueError("Resume is for the pilot run")
        validate_resume(resume_from, expected)
    story.fresh_output(output, prepared, *([resume_from.parent.parent] if resume_from else []))
    write_json(output / "training_contract.json", expected)
    write_json(output / "resume.json", {"source": str(resume_from) if resume_from else None,
               "source_complete": story.digest(resume_from / "COMPLETE.json") if resume_from else None})
    model, tokenizer, cfg = story.load_base(prepared)
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, EarlyStoppingCallback, TrainerCallback, set_seed
    set_seed(cfg["seed"])
    train_cfg = cfg["training"]
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        task_type="CAUSAL_LM", r=train_cfg["lora_r"], lora_alpha=train_cfg["lora_alpha"],
        lora_dropout=train_cfg["lora_dropout"], target_modules=train_cfg["target_modules"], bias="none"))
    model.print_trainable_parameters()
    rows = {split: read_rows(prepared / (split + ".jsonl")) for split in ("train", "validation")}
    if mode == "smoke":
        rows["train"] = rows["train"][:8]
        rows["validation"] = rows["validation"][:2]
    initial_fingerprint = adapter_fingerprint(model)

    class SealedCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if state.is_world_process_zero:
                directory = Path(args.output_dir) / ("checkpoint-" + str(state.global_step))
                if any(not (directory / name).is_file() for name in RESUME_FILES):
                    raise ValueError("Checkpoint save incomplete; optimizer/scaler/RNG state is required")
                seal(directory)
                print("Checkpoint có thể resume: " + str(directory), flush=True)
            return control

    def collator(features):
        return {key: torch.tensor(value, dtype=torch.long)
                for key, value in story.pad_batch(features, tokenizer.pad_token_id).items()}

    pilot = mode == "pilot"
    args = TrainingArguments(
        output_dir=str(output / "checkpoints"), num_train_epochs=train_cfg["epochs"],
        max_steps=-1 if pilot else train_cfg["smoke_steps"],
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"], warmup_ratio=train_cfg["warmup_ratio"],
        weight_decay=train_cfg["weight_decay"], max_grad_norm=train_cfg["max_grad_norm"],
        fp16=True, bf16=False, optim="adamw_torch",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="steps" if pilot else "no", eval_steps=train_cfg["save_steps"],
        save_strategy="steps" if pilot else "no", save_steps=train_cfg["save_steps"],
        save_total_limit=2, save_safetensors=True, save_only_model=False,
        load_best_model_at_end=pilot, metric_for_best_model="eval_loss", greater_is_better=False,
        logging_steps=train_cfg["logging_steps"], report_to="none", push_to_hub=False,
        seed=cfg["seed"], data_seed=cfg["seed"], remove_unused_columns=False,
        dataloader_num_workers=0, prediction_loss_only=True)
    callbacks = [SealedCheckpoint()]
    if pilot:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=train_cfg["early_stopping_patience"]))
    trainer = Trainer(model=model, args=args, train_dataset=rows["train"], eval_dataset=rows["validation"],
                      data_collator=collator, processing_class=tokenizer, callbacks=callbacks)
    result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
    evaluation = trainer.evaluate()
    if not math.isfinite(float(evaluation["eval_loss"])) or not math.isfinite(float(result.metrics["train_loss"])):
        raise ValueError("Non-finite train/evaluation loss")
    if trainer.state.global_step <= 0:
        raise ValueError("No optimizer steps completed")
    fingerprint = adapter_fingerprint(model)
    if mode == "smoke" and fingerprint == initial_fingerprint:
        raise ValueError("Smoke adapter weights did not change")
    adapter = output / "adapter"
    trainer.save_model(adapter)
    tokenizer.save_pretrained(adapter)
    write_json(output / "trainer_log.json", trainer.state.log_history)
    write_json(output / "metrics.json", {"train": result.metrics, "evaluation": evaluation})
    write_json(output / "manifest.json", {
        "stage": "qwen3_qlora", "mode": mode, "prepared": str(prepared.resolve()),
        "prepared_complete": story.digest(prepared / "COMPLETE.json"),
        "model_id": cfg["model_id"], "revision": manifest["revision"], "environment": story.versions(),
        "global_step": trainer.state.global_step, "epoch": trainer.state.epoch,
        "best_checkpoint": trainer.state.best_model_checkpoint, "adapter_fingerprint": fingerprint,
        "gpu": torch.cuda.get_device_name(0), "quality_review": "pending"})
    seal(output)
    print(json.dumps({"run": str(output), "mode": mode, "global_step": trainer.state.global_step}), flush=True)


def reload_check(prepared, run, output):
    manifest = verify_run(run, prepared, allow_smoke=True)
    story.fresh_output(output, prepared, run)
    model, tokenizer, cfg = story.load_base(prepared)
    model = story.attach_adapter(model, prepared, run, allow_smoke=True)
    fingerprint = adapter_fingerprint(model)
    if fingerprint != manifest["adapter_fingerprint"]:
        raise ValueError("Adapter fingerprint differs after fresh-process reload")
    case = read_json(prepared / "dev.json")[0]
    fields = {key: case[key] for key in ("topic", "characters", "lesson")}
    raw, verdict, stats = story.guarded_generate(
        model, tokenizer, cfg, read_json(prepared / "policy.json"), read_json(prepared / "review_config.json"),
        read_json(prepared / "prompts.json"), fields, int(case["target_length_words"]), case.get("scenario", ""))
    report = {"status": "failed" if verdict["decision"] == "error" else "passed", "mode": manifest["mode"],
              "adapter_fingerprint": fingerprint, "guard": verdict, "stats": stats,
              "prepared_complete": story.digest(prepared / "COMPLETE.json"), "environment": story.versions(),
              "code": story.code_hashes(), "quality_review": "pending"}
    write_json(output / "report.json", report)
    (output / "PRIVATE_OUTPUT.md").write_text(raw, encoding="utf-8")
    if report["status"] == "failed":
        raise ValueError("Reload generation failed; inspect report.json")
    seal(output)
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["smoke", "train", "reload-check"])
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--smoke-check", type=Path)
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    if args.command == "reload-check":
        if args.run is None:
            parser.error("reload-check requires --run")
        reload_check(args.prepared, args.run, args.output)
    else:
        train(args.prepared, args.output, "smoke" if args.command == "smoke" else "pilot",
              args.smoke_check, args.resume_from)


if __name__ == "__main__":
    main()
