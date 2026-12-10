"""M5: chạy SFT QLoRA qua Unsloth trên Colab; CPU import không nạp thư viện GPU."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import time
from pathlib import Path

from .baseline import GPUBackend, sha256, write_json
from .prompt_experiment import object_hash, read_jsonl, verify_files
from .sft import encode_example, pad_batch


# Hash artifact theo đường dẫn tương đối; không ghi weights/base model vào Git.
def seal(directory, marker="COMPLETE.json"):
    directory = Path(directory)
    write_json(directory / marker, {str(p.relative_to(directory)): sha256(p)
               for p in sorted(directory.rglob("*")) if p.is_file() and p != directory / marker})


def verify_artifact(directory, names):
    directory = Path(directory)
    hashes = json.loads((directory / "COMPLETE.json").read_text(encoding="utf-8"))
    for name in names:
        target = (directory / name).resolve()
        if not target.is_relative_to(directory.resolve()) or sha256(target) != hashes.get(name):
            raise ValueError(f"Artifact hash mismatch: {name}")
    return hashes


def corpus_contract(corpus_dir):
    corpus = Path(corpus_dir)
    verify_files(corpus, ("manifest.json", "effective_config.json", "selected_prompt.json", "train.jsonl", "validation.jsonl"))
    manifest = json.loads((corpus / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((corpus / "effective_config.json").read_text(encoding="utf-8"))
    selected = json.loads((corpus / "selected_prompt.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "ready" or selected.get("variant") != "P1" or cfg.get("backend") != "unsloth":
        raise ValueError("Need a ready M5 P1/Unsloth corpus")
    return {"corpus_complete_sha256": sha256(corpus / "COMPLETE.json"),
            "config_sha256": sha256(corpus / "effective_config.json"),
            "selected_prompt_sha256": sha256(corpus / "selected_prompt.json"),
            "training_source_sha256": sha256(__file__),
            "sft_source_sha256": sha256(Path(__file__).with_name("sft.py"))}, manifest, cfg, selected


# Resume luôn ghi run MỚI; checkpoint nguồn phải có optimizer/scheduler/RNG cùng contract.
def validate_resume(checkpoint, contract, mode):
    checkpoint = Path(checkpoint)
    previous = checkpoint.parent.parent
    old = json.loads((previous / "training_contract.json").read_text(encoding="utf-8"))
    if old.get("contract") != contract or old.get("mode") != mode:
        raise ValueError("Resume corpus/config/code/mode differs from checkpoint")
    for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_config.json", "adapter_model.safetensors"):
        if not (checkpoint / name).is_file():
            raise ValueError(f"Incomplete resume checkpoint: {name}")
    state = json.loads((checkpoint / "trainer_state.json").read_text(encoding="utf-8"))
    if not checkpoint.name.endswith("-" + str(state["global_step"])):
        raise ValueError("Checkpoint step mismatch")
    if mode == "smoke" and state["global_step"] >= 10:
        raise ValueError("Smoke already reached 10 steps; start a fresh run instead")
    return old


def versions():
    names = ("torch", "unsloth", "unsloth_zoo", "transformers", "peft", "trl", "bitsandbytes", "accelerate", "datasets")
    return {name: importlib.metadata.version(name) for name in names}


# Unsloth phải import trước transformers/peft. Tải snapshot Qwen chính thức rồi nạp từ đường dẫn local.
def load_base(cfg, selected):
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")
    os.environ.setdefault("WANDB_DISABLED", "true")
    from unsloth import FastLanguageModel
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("M5 requires an actual CUDA GPU; no CPU training fallback")
    model_spec = selected["model_config"]
    info = HfApi().model_info(model_spec["model_id"], revision=model_spec["model_revision"])
    if info.sha != model_spec["model_revision"]:
        raise ValueError("Pinned model revision mismatch")
    local = snapshot_download(model_spec["model_id"], revision=info.sha,
        allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken", "README.md"])
    official = AutoTokenizer.from_pretrained(local, trust_remote_code=False)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=local, max_seq_length=cfg["max_length"], dtype=torch.float16,
        load_in_4bit=True, quantization_config=quant, device_map={"": 0},
        fix_tokenizer=False, use_exact_model_name=True, trust_remote_code=False)
    if tokenizer.get_vocab() != official.get_vocab() or tokenizer.chat_template != official.chat_template:
        raise ValueError("Unsloth changed pinned tokenizer/template; stop rather than silently compare")
    if tokenizer.pad_token_id is None:
        raise ValueError("Pinned tokenizer needs its declared PAD token")
    props = torch.cuda.get_device_properties(0)
    environment = {"python": platform.python_version(), "versions": versions(), "gpu_name": props.name,
                   "gpu_vram_bytes": props.total_memory, "cuda": torch.version.cuda,
                   "resolved_revision": info.sha, "local_base_snapshot": local,
                   "model_card_sha256": sha256(Path(local) / "README.md"),
                   "model_license": (info.card_data or {}).get("license", "unverified"),
                   "tokenizer_vocab_sha256": object_hash(tokenizer.get_vocab()),
                   "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()}
    return model, tokenizer, FastLanguageModel, torch, environment


# Token/label được tạo lại từ snapshot đã lọc; không cho trainer cắt hoặc tokenize lại.
def encoded_splits(corpus, tokenizer, manifest):
    if (object_hash(tokenizer.get_vocab()) != manifest["tokenizer_vocab_sha256"]
            or hashlib.sha256(tokenizer.chat_template.encode()).hexdigest() != manifest["chat_template_sha256"]):
        raise ValueError("Runtime tokenizer differs from corpus tokenizer")
    result = {}
    for split in ("train", "validation"):
        rows = read_jsonl(Path(corpus) / (split + ".jsonl"))
        if len(rows) != manifest["eligible_counts"][split]:
            raise ValueError("Filtered split count mismatch")
        result[split] = []
        for row in rows:
            item = encode_example(tokenizer, row["messages"])
            if len(item["input_ids"]) > manifest["max_length"]:
                raise ValueError("Filtered sample unexpectedly exceeds max_length")
            result[split].append({k: item[k] for k in ("input_ids", "attention_mask", "labels")})
    return result


def adapter_fingerprint(model):
    from peft import get_peft_model_state_dict
    digest = hashlib.sha256()
    for name, tensor in sorted(get_peft_model_state_dict(model).items()):
        digest.update(name.encode())
        digest.update(tensor.detach().float().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def check_smoke(smoke_check_dir, contract):
    smoke_check_dir = Path(smoke_check_dir)
    verify_artifact(smoke_check_dir, ("check.json",))
    report = json.loads((smoke_check_dir / "check.json").read_text(encoding="utf-8"))
    if report.get("status") != "passed" or report.get("mode") != "smoke" or report.get("contract") != contract:
        raise ValueError("Pilot requires compatible 10-step smoke and fresh-process reload check")
    return report


# Chọn checkpoint chỉ bằng validation; hòa lấy checkpoint sớm hơn, không nhìn final/dev output.
def select_checkpoint(history):
    entries = [row for row in history if "eval_loss" in row]
    if not entries or any(not math.isfinite(float(row["eval_loss"])) for row in entries):
        raise ValueError("Validation loss missing/nonfinite")
    return min(entries, key=lambda row: (row["eval_loss"], row["step"]))


def train(corpus_dir, output_dir, *, mode, smoke_check_dir=None, resume_from=None):
    if mode not in ("smoke", "pilot"):
        raise ValueError("Training mode must be smoke or pilot")
    contract, manifest, cfg, selected = corpus_contract(corpus_dir)
    smoke = check_smoke(smoke_check_dir, contract) if mode == "pilot" and smoke_check_dir else None
    if mode == "pilot" and smoke is None:
        raise ValueError("--smoke-check-dir required before pilot")
    previous = validate_resume(resume_from, contract, mode) if resume_from else None
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "training_contract.json", {"contract": contract, "mode": mode})
    write_json(output / "effective_config.json", cfg)
    write_json(output / "selected_prompt.json", selected)
    state = {"stage": "M5", "mode": mode, "status": "running", "contract": contract,
             "corpus_dir": str(Path(corpus_dir).resolve()), "pid": os.getpid(),
             "resume_from": str(resume_from) if resume_from else None,
             "source_counts": manifest["source_counts"], "eligible_counts": manifest["eligible_counts"],
             "excluded_count": manifest["excluded_count"], "quality_review_status": "pending",
             "started_unix": time.time()}
    write_json(output / "manifest.json", state)
    environment = {"python": platform.python_version()}
    try:
        model, tokenizer, fast, torch, environment = load_base(cfg, selected)
        if previous and json.loads((Path(resume_from).parent.parent / "environment.json").read_text())["versions"] != environment["versions"]:
            raise ValueError("Resume library versions changed")
        if smoke and smoke["versions"] != environment["versions"]:
            raise ValueError("Pilot stack differs from smoke; rerun smoke for this stack")
        write_json(output / "environment.json", environment)
        (output / "model_card.md").write_text((Path(environment["local_base_snapshot"]) / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
        data = encoded_splits(corpus_dir, tokenizer, manifest)
        if mode == "smoke":
            data["train"] = data["train"][:cfg["smoke_train_limit"]]
        from datasets import Dataset
        from trl import SFTConfig, SFTTrainer
        from transformers import TrainerCallback, set_seed
        set_seed(cfg["seed"])
        lora = cfg["lora"]
        model = fast.get_peft_model(model, r=lora["r"], target_modules=lora["target_modules"],
            lora_alpha=lora["alpha"], lora_dropout=lora["dropout"], bias="none",
            use_gradient_checkpointing=True, random_state=cfg["seed"], use_rslora=False)
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        if not trainable or any("lora_" not in n for n, _ in trainable):
            raise ValueError("Only LoRA adapter parameters may be trainable")
        initial_fingerprint = adapter_fingerprint(model)
        gradient_evidence = {"finite": True, "nonzero_seen": False, "hook_calls": 0}
        def inspect_gradient(gradient):
            gradient_evidence["hook_calls"] += 1
            if not bool(torch.isfinite(gradient).all()):
                gradient_evidence["finite"] = False
                raise RuntimeError("Non-finite adapter gradient")
            gradient_evidence["nonzero_seen"] |= bool((gradient != 0).any())
            return gradient
        hooks = [p.register_hook(inspect_gradient) for _, p in trainable]
        class CheckedTrainer(SFTTrainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                value = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
                loss = value[0] if return_outputs else value
                if not bool(torch.isfinite(loss).all()):
                    raise RuntimeError("Non-finite SFT loss")
                return value
        class JsonLogs(TrainerCallback):
            def on_log(self, args, state, control, logs=None, **kwargs):
                values = {"step": state.global_step, **(logs or {})}
                with (output / "training_log.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(values) + "\n")
        def collate(features):
            batch = pad_batch(features, tokenizer.pad_token_id)
            return {key: torch.tensor(value, dtype=torch.long) for key, value in batch.items()}
        pilot = mode == "pilot"
        args = SFTConfig(output_dir=str(output / "checkpoints"),
            per_device_train_batch_size=cfg["microbatch"], per_device_eval_batch_size=1,
            gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
            learning_rate=cfg["learning_rate"], warmup_ratio=cfg["warmup_ratio"], weight_decay=cfg["weight_decay"],
            num_train_epochs=cfg["epochs"], max_steps=-1 if pilot else cfg["smoke_steps"],
            optim="adamw_torch", fp16=True, bf16=False, gradient_checkpointing=True,
            packing=False, max_length=cfg["max_length"], dataset_kwargs={"skip_prepare_dataset": True},
            completion_only_loss=False, assistant_only_loss=False,
            eval_strategy="epoch" if pilot else "steps", eval_steps=None if pilot else 10,
            save_strategy="epoch" if pilot else "steps", save_steps=cfg["checkpoint_save_steps"],
            load_best_model_at_end=pilot, metric_for_best_model="eval_loss", greater_is_better=False,
            save_only_model=False, save_safetensors=True, logging_steps=1, logging_nan_inf_filter=False,
            seed=cfg["seed"], data_seed=cfg["seed"], report_to="none", remove_unused_columns=False,
            dataloader_num_workers=0, torch_compile=False)
        trainer = CheckedTrainer(model=model, processing_class=tokenizer, args=args,
            train_dataset=Dataset.from_list(data["train"]), eval_dataset=Dataset.from_list(data["validation"]),
            data_collator=collate, callbacks=[JsonLogs()])
        # Kiểm tra dữ liệu trainer thật vẫn giữ labels=-100 của prompt trước khi bước optimizer đầu tiên.
        for split, actual in (("train", trainer.train_dataset), ("validation", trainer.eval_dataset)):
            if any(actual[i][key] != data[split][i][key] for i in range(len(actual)) for key in ("input_ids", "labels", "attention_mask")):
                raise ValueError("Trainer changed precomputed token labels")
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        training_started = time.perf_counter()
        result = trainer.train(resume_from_checkpoint=str(resume_from) if resume_from else None)
        torch.cuda.synchronize()
        environment["training_wall_seconds"] = time.perf_counter() - training_started
        environment["peak_allocated_vram_bytes"] = torch.cuda.max_memory_allocated()
        environment["peak_reserved_vram_bytes"] = torch.cuda.max_memory_reserved()
        if not math.isfinite(float(result.training_loss)) or not gradient_evidence["finite"] or not gradient_evidence["nonzero_seen"]:
            raise ValueError("Training did not establish finite loss and nonzero adapter gradients")
        if not pilot and trainer.state.global_step != 10:
            raise ValueError("Smoke must complete exactly 10 optimizer steps")
        if pilot and not trainer.state.best_model_checkpoint:
            raise ValueError("No validation-selected checkpoint")
        for hook in hooks:
            hook.remove()
        final_fingerprint = adapter_fingerprint(model)
        if final_fingerprint == initial_fingerprint:
            raise ValueError("Adapter weights did not change")
        adapter_dir = output / "adapter"
        model.save_pretrained(adapter_dir, safe_serialization=True)
        tokenizer.save_pretrained(output / "tokenizer")
        evals = [r for r in trainer.state.log_history if "eval_loss" in r]
        best = select_checkpoint(evals)
        if pilot and Path(trainer.state.best_model_checkpoint).name != f"checkpoint-{best['step']}":
            raise ValueError("Checkpoint selection differs from minimum validation/earliest tie rule")
        state.update(status="trained_reload_pending", global_step=trainer.state.global_step,
            training_loss=float(result.training_loss), gradient_evidence=gradient_evidence,
            adapter_changed=True, adapter_fingerprint=final_fingerprint,
            best_checkpoint=trainer.state.best_model_checkpoint if pilot else str(output / "checkpoints/checkpoint-10"),
            validation_history=evals, selection_rule="min_validation_loss_then_earliest_checkpoint")
    except Exception as error:
        state.update(status="failed", error_type=type(error).__name__, error=str(error),
                     oom="outofmemory" in type(error).__name__.lower() or "out of memory" in str(error).lower())
        raise
    finally:
        state["finished_unix"] = time.time()
        write_json(output / "manifest.json", state)
        write_json(output / "environment.json", environment)
        seal(output, "COMPLETE.json" if state["status"] == "trained_reload_pending" else "FAILED.json")
    return state


# Luôn gọi bằng process mới từ notebook; không coi save thành công là bằng chứng reload thành công.
def reload_check(run_dir, output_dir):
    run_dir, output = Path(run_dir), Path(output_dir)
    verify_artifact(run_dir, ("manifest.json", "effective_config.json", "selected_prompt.json",
                              "adapter/adapter_config.json", "adapter/adapter_model.safetensors"))
    state = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = json.loads((run_dir / "effective_config.json").read_text(encoding="utf-8"))
    selected = json.loads((run_dir / "selected_prompt.json").read_text(encoding="utf-8"))
    if state["status"] != "trained_reload_pending" or state["pid"] == os.getpid():
        raise ValueError("Reload requires trained artifact and a new process")
    current_contract, manifest, _, _ = corpus_contract(state["corpus_dir"])
    if current_contract != state["contract"]:
        raise ValueError("Corpus/config/code changed since training")
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "mode": state["mode"], "contract": state["contract"], "pid": os.getpid()}
    try:
        model, tokenizer, fast, torch, env = load_base(cfg, selected)
        if env["versions"] != json.loads((run_dir / "environment.json").read_text())["versions"]:
            raise ValueError("Reload library versions differ")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(run_dir / "adapter"), is_trainable=False)
        if adapter_fingerprint(model) != state["adapter_fingerprint"]:
            raise ValueError("Reloaded adapter fingerprint mismatch")
        fast.for_inference(model)
        model.eval()
        row = read_jsonl(Path(state["corpus_dir"]) / "train.jsonl")[0]
        sample = encode_example(tokenizer, row["messages"])
        tensors = {key: torch.tensor([sample[key]], device=model.device) for key in ("input_ids", "attention_mask", "labels")}
        with torch.inference_mode():
            loss = model(**tensors).loss
            if not bool(torch.isfinite(loss)):
                raise ValueError("Reload loss is non-finite")
            prompt_ids = sample["input_ids"][:sample["target_start"]]
            ids = torch.tensor([prompt_ids], device=model.device)
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                max_new_tokens=32, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        report.update(status="passed", versions=env["versions"], reload_loss=float(loss),
                      generated_tokens=int(generated.shape[-1] - len(prompt_ids)),
                      adapter_fingerprint=state["adapter_fingerprint"], source_run=str(run_dir.resolve()),
                      quality_review_status="pending")
        if report["generated_tokens"] < 1:
            raise ValueError("Reload generated no tokens")
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_json(output / "check.json", report)
        seal(output, "COMPLETE.json" if report["status"] == "passed" else "FAILED.json")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("train")
    runner.add_argument("--corpus-dir", type=Path, required=True)
    runner.add_argument("--output-dir", type=Path, required=True)
    runner.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    runner.add_argument("--smoke-check-dir", type=Path)
    runner.add_argument("--resume-from", type=Path)
    reload = sub.add_parser("reload-check")
    reload.add_argument("--run-dir", type=Path, required=True)
    reload.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "train":
            result = train(args.corpus_dir, args.output_dir, mode=args.mode,
                           smoke_check_dir=args.smoke_check_dir, resume_from=args.resume_from)
        else:
            result = reload_check(args.run_dir, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        parser.exit(2, f"M5 {args.command} failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
