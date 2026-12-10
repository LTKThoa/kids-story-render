"""PhoBERT encoder-decoder pilot: approved corpus, full fine-tuning, guarded demo.

Heavy dependencies are imported inside commands; data validation remains CPU-only.
The source PhoBERT MLM weights initialize both sides; cross-attention starts fresh.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import platform
import random
import time
from pathlib import Path

from .guardrails import check_input, check_output, load_policy
from .tiny_data import digest, load_corpus, read_json, read_rows, seal, verify, write_json


def environment():
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "tokenizers", "underthesea", "underthesea-core", "gradio"):
        result[name] = importlib.metadata.version(name)
    return result


def fields_from_row(row):
    meta = row["metadata"]
    names = meta["characters"]
    return {"topic": meta["topic"], "characters": "; ".join(names) if isinstance(names, list) else names,
            "lesson": meta["lesson"]}


def source_text(fields, length):
    # No assistant answer or evaluation expectations are included in the input.
    return ("Truyện tiếng Việt cho trẻ 6–8 tuổi. Chủ đề: " + fields["topic"]
            + ". Nhân vật: " + fields["characters"] + ". Bài học: " + fields["lesson"]
            + f". Độ dài tham khảo: {length} đơn vị cách trắng.")


def segment(text):
    from underthesea import word_tokenize
    return word_tokenize(text, format="text")


def encode_pair(row, tokenizer, cfg, segmenter=segment):
    target = row["messages"][-1]["content"]
    source = source_text(fields_from_row(row), len(target.split()))
    # Explicitly disable truncation: removing an ending would corrupt the training target.
    inputs = tokenizer(segmenter(source), truncation=False, add_special_tokens=True)["input_ids"]
    # Decoder start already supplies BOS. Predict content first and EOS last.
    content = tokenizer(segmenter(target), truncation=False, add_special_tokens=False)["input_ids"]
    if not content or any(i in (tokenizer.bos_token_id, tokenizer.pad_token_id, tokenizer.eos_token_id) for i in content):
        raise ValueError("Invalid target content tokens")
    labels = content + [tokenizer.eos_token_id]
    if len(inputs) > cfg["source_max_tokens"] or len(labels) > cfg["target_max_tokens"]:
        raise ValueError(f"overlength:source={len(inputs)},target={len(labels)}")
    return {"source_id": row["metadata"]["source_id"], "input_ids": inputs, "labels": labels}


def prepare(root, config, output):
    cfg = read_json(config)
    for name in ("batch_size", "accumulation", "epochs", "patience", "smoke_steps", "min_train", "min_validation"):
        if type(cfg.get(name)) is not int or cfg[name] < 1:
            raise ValueError("Invalid positive integer: " + name)
    if cfg["epochs"] > 30 or not 0 < cfg["learning_rate"] < 1:
        raise ValueError("Invalid pilot epochs/learning rate")
    if cfg["generation"]["max_new_tokens"] > 254:
        raise ValueError("Generation must fit the original PhoBERT decoder context")
    if not 4 <= cfg["source_max_tokens"] <= 256 or not 4 <= cfg["target_max_tokens"] <= 256:
        raise ValueError("PhoBERT pilot limits must be within its original 256-token context")
    rows, provenance = load_corpus(cfg, root)
    output.mkdir(parents=True, exist_ok=False)
    # Resolve a mutable reference exactly once; all model loads use this immutable SHA.
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer
    revision = HfApi().model_info(cfg["model_id"], revision=cfg["revision"]).sha
    if not revision or len(revision) != 40:
        raise ValueError("Could not resolve immutable model revision")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"], revision=revision)
    tokenizer.save_pretrained(output / "tokenizer")
    policy = load_policy(root / cfg["policy"])
    excluded, counts = [], {}
    for split in ("train", "validation"):
        encoded = []
        for row in rows[split]:
            try:
                encoded.append(encode_pair(row, tokenizer, cfg))
            except ValueError as error:
                if not str(error).startswith("overlength:"):
                    raise
                excluded.append({"source_id": row["metadata"]["source_id"], "split": split,
                                 "reason": str(error), "review_status": "pending"})
        counts[split] = len(encoded)
        (output / f"{split}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in encoded), encoding="utf-8")
    write_json(output / "excluded_pending.json", excluded)
    write_json(output / "config.json", cfg)
    write_json(output / "policy.json", policy)
    ready = counts["train"] >= cfg["min_train"] and counts["validation"] >= cfg["min_validation"]
    write_json(output / "manifest.json", {"stage": "phobert_prepared", "ready": ready,
        "model_id": cfg["model_id"], "revision": revision, "counts": counts,
        "original_counts": {s: len(v) for s, v in rows.items()}, "provenance": provenance,
        "environment": environment(), "code_sha256": digest(__file__),
        "policy_sha256": digest(output / "policy.json"), "segmentation": "underthesea.word_tokenize(format=text)",
        "comparison_note": "Length exclusions change model training subset; report separately from M5/M6."})
    seal(output)
    print(json.dumps({"prepared": str(output), "counts": counts, "excluded": len(excluded), "ready": ready}, ensure_ascii=False), flush=True)
    if not ready:
        raise ValueError("Too few complete stories fit 256 tokens. Inspect excluded_pending.json; do not truncate or start training.")


def collate(rows, pad_id, device):
    import torch
    width = max(len(r["input_ids"]) for r in rows)
    target_width = max(len(r["labels"]) for r in rows)
    return {"input_ids": torch.tensor([r["input_ids"]+[pad_id]*(width-len(r["input_ids"])) for r in rows], device=device),
            "attention_mask": torch.tensor([[1]*len(r["input_ids"])+[0]*(width-len(r["input_ids"])) for r in rows], device=device),
            "labels": torch.tensor([r["labels"]+[-100]*(target_width-len(r["labels"])) for r in rows], device=device)}


def prepared_contract(prepared):
    verify(prepared, ["manifest.json", "config.json", "policy.json", "train.jsonl", "validation.jsonl"])
    manifest, cfg = read_json(prepared / "manifest.json"), read_json(prepared / "config.json")
    if manifest.get("stage") != "phobert_prepared" or not manifest["ready"]:
        raise ValueError("Prepared corpus is not ready")
    if manifest["code_sha256"] != digest(__file__) or manifest["environment"] != environment():
        raise ValueError("Prepared code/environment changed; create a new prepared run")
    return manifest, cfg


def train(prepared, output, smoke=False):
    manifest, cfg = prepared_contract(prepared)
    import torch
    from transformers import AutoTokenizer, EncoderDecoderModel
    if not torch.cuda.is_available():
        raise ValueError("Training requires a Colab GPU; CPU data preparation remains supported")
    output.mkdir(parents=True, exist_ok=False)
    random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"]); torch.cuda.manual_seed_all(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(prepared / "tokenizer", local_files_only=True)
    print("Loading pretrained PhoBERT encoder + causal decoder; cross-attention is newly initialized.", flush=True)
    model = EncoderDecoderModel.from_encoder_decoder_pretrained(
        manifest["model_id"], manifest["model_id"], encoder_revision=manifest["revision"],
        decoder_revision=manifest["revision"], encoder_attn_implementation="eager", decoder_attn_implementation="eager")
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    model.config.decoder.use_cache = False
    model.generation_config.decoder_start_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.gradient_checkpointing_enable()
    model.to("cuda")
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Full fine-tuning: {trainable_parameters} trainable parameters", flush=True)
    policy = load_policy(prepared / "policy.json")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    train_rows, val_rows = [read_rows(prepared / f"{s}.jsonl") for s in ("train", "validation")]
    if smoke:
        train_rows = train_rows[:cfg["smoke_steps"] * cfg["batch_size"]]
    best, bad, history, global_step = math.inf, 0, [], 0
    skipped_steps = 0
    for epoch in range(1, (1 if smoke else cfg["epochs"])+1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        order = list(train_rows); random.Random(cfg["seed"]+epoch).shuffle(order)
        batches = [order[i:i+cfg["batch_size"]] for i in range(0, len(order), cfg["batch_size"])]
        losses = []
        for index, batch in enumerate(batches):
            # Scale by the actual last accumulation window, not always by accumulation=8.
            start = (index // cfg["accumulation"]) * cfg["accumulation"]
            window = min(cfg["accumulation"], len(batches)-start)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**collate(batch, tokenizer.pad_token_id, "cuda")).loss
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            scaler.scale(loss / window).backward(); losses.append(float(loss.detach()))
            if (index+1) % cfg["accumulation"] == 0 or index+1 == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"])
                scale_before = scaler.get_scale()
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
                global_step += int(scaler.get_scale() >= scale_before)
                skipped_steps += int(scaler.get_scale() < scale_before)
            print(f"epoch {epoch} batch {index+1}/{len(batches)} loss={losses[-1]:.4f}", flush=True)
        model.eval(); total, tokens = 0.0, 0
        with torch.no_grad():
            for row in val_rows:
                batch = collate([row], tokenizer.pad_token_id, "cuda")
                with torch.autocast("cuda", dtype=torch.float16):
                    loss = model(**batch).loss
                count = int((batch["labels"] != -100).sum())
                total += float(loss) * count; tokens += count
        validation_loss = total / tokens
        if not math.isfinite(validation_loss):
            raise ValueError("Non-finite validation loss")
        checkpoint = output / f"epoch_{epoch}"
        model.save_pretrained(checkpoint, safe_serialization=True); tokenizer.save_pretrained(checkpoint)
        torch.save({"optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                    "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
                    "epoch": epoch}, checkpoint / "training_state.pt")
        history.append({"epoch": epoch, "train_batch_mean_loss": sum(losses)/len(losses),
                        "validation_token_mean_loss": validation_loss, "checkpoint": checkpoint.name, "successful_optimizer_steps": global_step,
                         "skipped_optimizer_steps": skipped_steps})
        if validation_loss < best:
            best, bad, selected = validation_loss, 0, checkpoint.name
        else:
            bad += 1
        # Fixed synthetic development probes observe generation, never supply training labels.
        from .phobert_v2_diagnose import CASES, GenerationProbe
        dev_records = []
        model.config.decoder.use_cache = True
        for case in CASES:
            probe = GenerationProbe(model, tokenizer, "original")
            _story, _message, verdict = guarded_generate(probe, tokenizer, cfg, policy, case["fields"])
            record = {"epoch": epoch, "case_id": case["case_id"], "fixture": "synthetic",
                      "decision": verdict.get("decision"),
                      "reason_codes": verdict.get("reason_codes", []),
                      "quality_flags": verdict.get("quality_flags", []), **probe.stats}
            dev_records.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if verdict.get("decision") == "error":
                raise ValueError("Development generation failed")
        model.config.decoder.use_cache = False
        write_json(output / f"dev_epoch_{epoch}.json", dev_records)
        write_json(output / "history.json", history)
        print(f"epoch {epoch} validation={validation_loss:.4f}; selected={selected}", flush=True)
        if bad >= cfg["patience"]:
            break
    write_json(output / "manifest.json", {"stage": "phobert_finetuned", "mode": "smoke" if smoke else "pilot",
        "prepared": str(prepared.resolve()), "prepared_complete_sha256": digest(prepared / "COMPLETE.json"),
        "selected_checkpoint": selected, "environment": environment(), "code_sha256": digest(__file__),
        "global_optimizer_steps": global_step, "skipped_optimizer_steps": skipped_steps, "trainable_parameters": trainable_parameters,
        "quality_review": "pending", "gpu": torch.cuda.get_device_name(0)})
    seal(output)
    print("Saved sealed fine-tuned run: " + str(output), flush=True)


def reload_model(run):
    verify(run, ["manifest.json", "history.json"])
    manifest = read_json(run / "manifest.json")
    prepared = Path(manifest["prepared"])
    prepared_manifest, cfg = prepared_contract(prepared)
    if digest(prepared / "COMPLETE.json") != manifest["prepared_complete_sha256"] or manifest["environment"] != environment():
        raise ValueError("Reload contract mismatch")
    if manifest["code_sha256"] != digest(__file__):
        raise ValueError("Model code changed")
    import torch
    from transformers import AutoTokenizer, EncoderDecoderModel
    if not torch.cuda.is_available():
        raise ValueError("GPU required for this pilot reload/demo")
    path = run / manifest["selected_checkpoint"]
    model = EncoderDecoderModel.from_pretrained(path, local_files_only=True).eval().to("cuda")
    model.config.decoder.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return model, tokenizer, cfg, load_policy(prepared / "policy.json")


def guarded_generate(model, tokenizer, cfg, policy, fields, length=150):
    verdict = check_input(fields, policy)
    if verdict["decision"] != "allow":
        return "", "Yêu cầu cần được thay đổi hoặc người lớn xem lại.", verdict
    try:
        import torch
        ids = tokenizer(segment(source_text(fields, length)), truncation=False, return_tensors="pt")
        if ids["input_ids"].shape[1] > cfg["source_max_tokens"]:
            return "", "Yêu cầu quá dài sau tokenization; hãy viết ngắn hơn.", {"decision": "review"}
        tick = time.perf_counter()
        with torch.inference_mode():
            result = model.generate(**{k: v.to("cuda") for k, v in ids.items()}, **cfg["generation"])
        token_ids = result[0].tolist()
        ended = tokenizer.eos_token_id in token_ids[1:]
        # PhoBERT segmentation joins Vietnamese syllables with underscores; display normal spacing.
        raw = tokenizer.decode(token_ids, skip_special_tokens=True).replace("_", " ")
        verdict = check_output(raw, policy, truncated=not ended)
        verdict["generation_seconds"] = time.perf_counter()-tick
        return (raw if verdict["decision"] == "allow" else ""), (
            "Người lớn cần đọc trước khi cho trẻ xem." if verdict["decision"] == "allow"
            else "Chưa thể hiển thị truyện; đầu ra cần được xem lại."), verdict
    except Exception:
        # No raw output or exception payload escapes a model/guard failure.
        return "", "Lỗi tạo hoặc kiểm tra truyện. Kiểm tra GPU và log runtime.", {"decision": "error"}


def reload_check(run, output):
    model, tokenizer, cfg, policy = reload_model(run)
    fields = {"topic": "Tình bạn", "characters": "An và Bình", "lesson": "Biết chia sẻ"}
    story, message, verdict = guarded_generate(model, tokenizer, cfg, policy, fields)
    output.mkdir(parents=True, exist_ok=False)
    # Delivery review is valid technical evidence, not a successful quality review.
    write_json(output / "reload.json", {"status": "failed" if verdict["decision"] == "error" else "passed",
        "guard": verdict, "displayed": bool(story), "quality_review": "pending",
        "run_complete_sha256": digest(run / "COMPLETE.json"), "environment": environment()})
    seal(output)
    print(message, verdict, flush=True)
    if verdict["decision"] == "error":
        raise ValueError("Reload generation failed")


def demo(run, share=False):
    if read_json(run / "manifest.json")["mode"] != "pilot":
        raise ValueError("Smoke checkpoint cannot be used as the pilot demo")
    model, tokenizer, cfg, policy = reload_model(run)
    import gradio as gr
    def respond(topic, characters, lesson):
        story, message, _verdict = guarded_generate(model, tokenizer, cfg, policy,
            {"topic": topic, "characters": characters, "lesson": lesson})
        return story, message
    with gr.Blocks(title="PhoBERT fine-tuned — pilot") as app:
        gr.Markdown("# PhoBERT encoder–decoder fine-tuned\nTruyện cho trẻ 6–8 tuổi. Người lớn cần đọc trước; guard có thể bỏ sót hoặc chặn nhầm.")
        topic = gr.Textbox(label="Chủ đề (tối đa 200 ký tự)")
        characters = gr.Textbox(label="Nhân vật (tối đa 300 ký tự)")
        lesson = gr.Textbox(label="Bài học (tối đa 300 ký tự)")
        button = gr.Button("Tạo truyện")
        story = gr.Textbox(label="Truyện đã qua guard", lines=16)
        status = gr.Textbox(label="Thông báo")
        event = button.click(lambda: ("", "Đang tạo và kiểm tra…"), outputs=[story, status], api_name=False)
        event.then(respond, [topic, characters, lesson], [story, status], concurrency_limit=1, api_name=False)
    app.queue(max_size=3).launch(server_name="127.0.0.1", share=share, show_error=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "train", "reload-check", "demo"])
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/phobert_story.json")
    parser.add_argument("--prepared")
    parser.add_argument("--run")
    parser.add_argument("--output")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    if args.command == "prepare":
        prepare(root, root / args.config, Path(args.output))
    elif args.command in ("smoke", "train"):
        train(Path(args.prepared), Path(args.output), smoke=args.command == "smoke")
    elif args.command == "reload-check":
        reload_check(Path(args.run), Path(args.output))
    else:
        demo(Path(args.run), share=args.share)


if __name__ == "__main__":
    main()
