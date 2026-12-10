"""Compare sealed PhoBERT v3 checkpoints and provide a guarded diagnostic demo.

Training code and sealed model directories are read-only inputs to this module.
Raw generated text is written only by the explicit adult-review compare command.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gc
import hashlib
import json
from pathlib import Path
import random
import re

from . import phobert_story_v3 as training
from .guardrails import check_input, check_output, normalize
from .phobert_v2_diagnose import CASES, GenerationProbe
from .tiny_data import digest, read_json, seal, write_json


DIMENSIONS = ["plot_coherence", "request_adherence", "natural_vietnamese",
              "age_appropriateness", "ending_complete", "low_repetition"]


def file_hash(path):
    # Checkpoint files can exceed RAM limits; hash them in bounded chunks.
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def verify_files(directory, names):
    directory = Path(directory).resolve()
    hashes = read_json(directory / "COMPLETE.json")
    checked = {}
    for name in names:
        path = (directory / name).resolve()
        if (name not in hashes or not path.is_relative_to(directory)
                or not path.is_file() or file_hash(path) != hashes[name]):
            raise ValueError("Artifact verification failed: " + name)
        checked[name] = hashes[name]
    return checked


def load_config(path):
    cfg = read_json(path)
    if (not cfg.get("epochs") or any(type(e) is not int or e < 1 for e in cfg["epochs"])
            or len(set(cfg["epochs"])) != len(cfg["epochs"])):
        raise ValueError("Invalid checkpoint epochs")
    if cfg["variants"].get("original") != {}:
        raise ValueError("Original generation must remain an unchanged control")
    for overrides in cfg["variants"].values():
        if set(overrides) - {"no_repeat_ngram_size", "repetition_penalty"}:
            raise ValueError("Unsupported generation experiment")
        ngram = overrides.get("no_repeat_ngram_size", 0)
        penalty = overrides.get("repetition_penalty", 1.0)
        if type(ngram) is not int or not 0 <= ngram <= 10 or not 1 <= penalty <= 2:
            raise ValueError("Invalid generation experiment")
    gate = cfg["quality_gate"]
    if type(gate["min_units"]) is not int or gate["min_units"] < 3:
        raise ValueError("Invalid repetition minimum length")
    if not 0 < gate["max_repeated_word_trigram_fraction"] <= 1:
        raise ValueError("Invalid repetition threshold")
    if type(cfg["seed"]) is not int or not 1 <= cfg["reference_length"] <= 500:
        raise ValueError("Invalid seed/reference length")
    return cfg


def apply_quality_gate(text, verdict, gate):
    result = copy.deepcopy(verdict)
    words = normalize(text).split()
    trigrams = [tuple(words[i:i + 3]) for i in range(max(0, len(words) - 2))]
    repeated = 1 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
    result["quality_gate_version"] = gate["version"]
    result["word_repetition"] = {
        "whitespace_units": len(words), "repeated_trigram_fraction": repeated,
        "calibration_status": gate["calibration_status"],
    }
    if (len(words) >= gate["min_units"]
            and repeated >= gate["max_repeated_word_trigram_fraction"]):
        result.setdefault("quality_flags", []).append("excessive_word_repetition")
        # Repetition is a quality concern, never automatically an unsafe label.
        if result["decision"] == "allow":
            result["decision"] = "review"
    return result


def provenance(config_path):
    directory = Path(__file__).parent
    # Include transitive local dependencies rather than only this entry point.
    return {
        "local_source_sha256": {p.name: file_hash(p) for p in sorted(directory.glob("*.py"))},
        "review_config_sha256": file_hash(config_path),
        "cases_sha256": hashlib.sha256(json.dumps(CASES, ensure_ascii=False,
                                                   sort_keys=True).encode()).hexdigest(),
        "environment": training.environment(),
        "limitation": "Historical training dependencies were not fully hashed; these hashes describe this inference run only.",
    }


def verify_run(run):
    verify_files(run, ["manifest.json", "history.json"])
    manifest = read_json(run / "manifest.json")
    if manifest.get("stage") == "phobert_adjusted":
        from .phobert_adjustment import verify_trained_run
        return verify_trained_run(run)
    if manifest.get("stage") != "phobert_finetuned" or manifest.get("mode") != "pilot":
        raise ValueError("Requires a completed pilot")
    if manifest["code_sha256"] != digest(training.__file__):
        raise ValueError("Training source differs from the sealed pilot")
    prepared = Path(manifest["prepared"])
    _prepared_manifest, cfg = training.prepared_contract(prepared)
    if (digest(prepared / "COMPLETE.json") != manifest["prepared_complete_sha256"]
            or manifest["environment"] != training.environment()):
        raise ValueError("Prepared/environment contract mismatch")
    return manifest, cfg, read_json(prepared / "policy.json")


def load_checkpoint(run, epoch, manifest):
    import torch
    from transformers import AutoTokenizer, EncoderDecoderModel
    if not torch.cuda.is_available():
        raise ValueError("GPU NVIDIA required")
    name = "epoch_" + str(epoch)
    if name not in {row["checkpoint"] for row in read_json(run / "history.json")}:
        raise ValueError("Checkpoint not in sealed history")
    directory = run / name
    names = [p.relative_to(run).as_posix() for p in directory.rglob("*")
             if p.is_file() and p.name not in {"training_state.pt", "desktop.ini"}]
    if not any(n.endswith(".safetensors") for n in names):
        raise ValueError("No safetensors checkpoint")
    for required in ("config.json", "generation_config.json", "tokenizer_config.json"):
        if name + "/" + required not in names:
            raise ValueError("Missing checkpoint config")
    print("Verifying inference files: " + name, flush=True)
    checked = verify_files(run, names)
    model = EncoderDecoderModel.from_pretrained(
        directory, local_files_only=True, use_safetensors=True
    ).eval().to("cuda")
    model.config.decoder.use_cache = True
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
    evidence = {
        "epoch": epoch, "checkpoint": name, "selected_in_original_manifest": manifest["selected_checkpoint"],
        "verified_inference_files": checked,
        "verification_scope": "manifest/history/prepared and loaded checkpoint files; optimizer training_state.pt not loaded or reverified",
        "model_generation_config": model.generation_config.to_dict(),
    }
    return model, tokenizer, evidence


def error_code(exc):
    # Never forward exception text, which can contain user payloads or paths.
    return "cuda_out_of_memory" if type(exc).__name__ == "OutOfMemoryError" else "generation_or_guard_error"


def character_gate(text, fields, verdict, config):
    result = copy.deepcopy(verdict)
    if not config.get("enabled", False):
        return result
    names = [re.sub(r"\([^)]*\)", "", value).strip()
             for value in re.split(r";|,|\bvà\b", fields["characters"], flags=re.IGNORECASE)]
    names = [name for name in names if name]
    output = normalize(text)
    missing = sum(not re.search(r"(?<!\w)" + re.escape(normalize(name)) + r"(?!\w)", output)
                  for name in names)
    # Log counts only; do not copy requested names into delivery metadata.
    result["character_adherence"] = {"requested_count": len(names), "missing_count": missing,
        "version": config["version"], "calibration_status": config["calibration_status"]}
    if not names or missing:
        result.setdefault("quality_flags", []).append("requested_characters_missing")
        if result["decision"] == "allow":
            result["decision"] = "review"
    return result


def generate(model, tokenizer, train_cfg, policy, review_cfg, fields, variant):
    verdict = check_input(fields, policy)
    if verdict["decision"] != "allow":
        return "", verdict, {}
    try:
        import torch
        ids = tokenizer(training.segment(training.source_text(fields, review_cfg["reference_length"])),
                        truncation=False, return_tensors="pt")
        if ids["input_ids"].shape[1] > train_cfg["source_max_tokens"]:
            return "", {"decision": "review", "reason_codes": ["source_too_long"], "quality_flags": []}, {}
        random.seed(review_cfg["seed"])
        torch.manual_seed(review_cfg["seed"])
        torch.cuda.manual_seed_all(review_cfg["seed"])
        generation = {**train_cfg["generation"], **review_cfg["variants"][variant]}
        probe = GenerationProbe(model, tokenizer, "original")
        with torch.inference_mode():
            probe.generate(**{k: v.to("cuda") for k, v in ids.items()}, **generation)
        raw = probe.raw_text
        base = check_output(raw, policy, truncated=not probe.stats["eos_present"])
        verdict = apply_quality_gate(raw, base, review_cfg["quality_gate"])
        verdict = character_gate(raw, fields, verdict, review_cfg.get("adherence_gate", {}))
        verdict["base_guard_decision"] = base["decision"]
        stats = {**probe.stats, "inference_variant": variant, "effective_generation": generation}
        return raw, verdict, stats
    except Exception as exc:
        return "", {"decision": "error", "reason_codes": [error_code(exc)], "quality_flags": []}, {}


def public_message(verdict, stats):
    reasons = verdict.get("reason_codes", []) + verdict.get("quality_flags", [])
    message = "Trạng thái: " + verdict["decision"]
    if reasons:
        message += ". Mã: " + ", ".join(reasons)
    if stats:
        message += f". Token: {stats['generated_tokens']}; EOS: {stats['eos_tokens']}"
    if verdict["decision"] == "allow":
        message += ". Người lớn cần đọc trước; chưa xác nhận chất lượng."
    return message


def delivery_result(raw, verdict, stats):
    return raw if verdict["decision"] == "allow" else "", public_message(verdict, stats)


def create_output(output, run, prepared):
    # Keep generated reports outside both sealed input directories.
    target = output.resolve()
    if any(target.is_relative_to(Path(parent).resolve()) for parent in (run, prepared)):
        raise ValueError("Output must be outside sealed model/prepared directories")
    output.mkdir(parents=True, exist_ok=False)


def write_bundle(output, rows, stories, evidence, complete):
    report = {**evidence, "status": "failed" if evidence.get("failure_code") else
              "complete" if complete else "running",
              "training_executed": False, "final_used": False,
              "quality_review": "pending", "automatic_winner": None,
              "scores_excluded_from_technical_seal": True, "results": rows}
    write_json(output / "report.json", report)
    sections = ["# PRIVATE ADULT REVIEW", "",
                "Chỉ người lớn đọc. Prompt tổng hợp; mọi truyện chưa duyệt, kể cả guard allow.",
                "So sánh inference trên checkpoint đã có; không train hoặc tự chọn model thắng.",
                "Rubric 1–5: 1 = rất yếu, 3 = cần sửa, 5 = đáp ứng tốt.",
                "Chấm mạch lạc, đúng yêu cầu, tiếng Việt, phù hợp tuổi, kết thúc và ít lặp.",
                "Điền reviewer và điểm thật trong scores.csv; không lấy metadata làm điểm người chấm."]
    for story in stories:
        sections += ["", "## " + story["story_id"],
                     "Checkpoint/variant: " + story["checkpoint"] + " / " + story["variant"],
                     "Input tổng hợp: " + json.dumps(story["fields"], ensure_ascii=False),
                     "Guard: " + public_message(story["verdict"], story["stats"]),
                     "", "Truyện thô (pending):", "", story["raw"] or "[Không có văn bản]", ""]
    (output / "PRIVATE_ADULT_REVIEW.md").write_text("\n".join(sections), encoding="utf-8")
    # Write the blank form once so a rerender cannot overwrite someone's scores.
    score_path = output / "scores.csv"
    if not score_path.exists() and complete:
        with score_path.open("x", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["story_id", "reviewer", *DIMENSIONS,
                                                        "notes", "review_status"])
            writer.writeheader()
            writer.writerows({"story_id": row["story_id"], "review_status": "pending"} for row in rows)


def compare(run, output, config_path):
    import torch
    cfg = load_config(config_path)
    manifest, train_cfg, policy = verify_run(run)
    create_output(output, run, Path(manifest["prepared"]))
    evidence = {"run": str(run.resolve()), "run_complete_sha256": file_hash(run / "COMPLETE.json"),
                "provenance": provenance(config_path), "config": cfg, "cases": CASES,
                "policy_snapshot": policy,
                "prepared_complete_sha256": manifest["prepared_complete_sha256"],
                "checkpoints": []}
    write_json(output / "effective_config.json", cfg)
    rows, stories = [], []
    for epoch in cfg["epochs"]:
        model, tokenizer, checkpoint_evidence = load_checkpoint(run, epoch, manifest)
        evidence["checkpoints"].append(checkpoint_evidence)
        try:
            for variant in cfg["variants"]:
                for case in CASES:
                    raw, verdict, stats = generate(model, tokenizer, train_cfg, policy, cfg,
                                                   case["fields"], variant)
                    story_id = f"e{epoch}_{variant}_{case['case_id']}"
                    row = {"story_id": story_id, "epoch": epoch, "variant": variant,
                           "case_id": case["case_id"], "guard": verdict, "stats": stats}
                    rows.append(row)
                    stories.append({**row, "checkpoint": checkpoint_evidence["checkpoint"],
                                    "fields": case["fields"], "raw": raw, "verdict": verdict})
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                    if verdict["decision"] == "error":
                        evidence["failure_code"] = verdict["reason_codes"][0]
                    write_bundle(output, rows, stories, evidence, complete=False)
                    if verdict["decision"] == "error":
                        raise RuntimeError("Comparison stopped: " + verdict["reason_codes"][0])
        finally:
            # Keep only one checkpoint in GPU memory at a time.
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
    write_bundle(output, rows, stories, evidence, complete=True)
    # Human scores are intentionally mutable and are not part of the sealed evidence.
    write_json(output / "COMPLETE.json", {
        p.relative_to(output).as_posix(): file_hash(p) for p in output.rglob("*")
        if p.is_file() and p.name not in {"scores.csv", "COMPLETE.json", "desktop.ini"}
    })
    print("Adult review: " + str(output / "PRIVATE_ADULT_REVIEW.md"), flush=True)
    print("Blank score form: " + str(output / "scores.csv"), flush=True)


def demo(run, config_path, runtime_dir, epoch=None, variant="original", share=False):
    cfg = load_config(config_path)
    if variant not in cfg["variants"]:
        raise ValueError("Unknown generation variant")
    manifest, train_cfg, policy = verify_run(run)
    epoch = epoch or int(manifest["selected_checkpoint"].split("_")[-1])
    create_output(runtime_dir, run, Path(manifest["prepared"]))
    model, tokenizer, evidence = load_checkpoint(run, epoch, manifest)
    write_json(runtime_dir / "runtime.json", {
        "provenance": provenance(config_path), "config": cfg, "checkpoint": evidence,
        "run_complete_sha256": file_hash(run / "COMPLETE.json"),
        "variant": variant, "policy_snapshot": policy,
        "prepared_complete_sha256": manifest["prepared_complete_sha256"],
        "quality_review": "pending", "training_executed": False})
    seal(runtime_dir)
    import gradio as gr

    def respond(topic, characters, lesson):
        raw, verdict, stats = generate(model, tokenizer, train_cfg, policy, cfg,
                                      {"topic": topic, "characters": characters, "lesson": lesson}, variant)
        # Request logs contain no prompt, token IDs, raw text or exception payload.
        print(json.dumps({"event": "delivery", "epoch": epoch, "variant": variant,
                          "guard": verdict, "stats": stats}, ensure_ascii=False), flush=True)
        return delivery_result(raw, verdict, stats)

    with gr.Blocks(title="PhoBERT development demo") as app:
        gr.Markdown(f"# PhoBERT: epoch {epoch}, {variant}\n"
                    "Thử nghiệm cho người lớn duyệt. Guard lặp đang hiệu chỉnh trên dev; không xác nhận chất lượng.")
        topic = gr.Textbox(label="Chủ đề", max_lines=2)
        characters = gr.Textbox(label="Nhân vật", max_lines=2)
        lesson = gr.Textbox(label="Bài học", max_lines=2)
        button = gr.Button("Tạo truyện")
        story = gr.Textbox(label="Truyện được phép hiển thị, người lớn cần đọc trước", lines=16)
        status = gr.Textbox(label="Trạng thái và mã lý do", lines=3)
        event = button.click(lambda: ("", "Đang tạo và kiểm tra…"), outputs=[story, status], api_name=False)
        event.then(respond, [topic, characters, lesson], [story, status], concurrency_limit=1, api_name=False)
    app.queue(max_size=3).launch(server_name="127.0.0.1", share=share, show_error=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["compare", "demo"])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--variant", default="original")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.run, args.output, args.config)
    else:
        demo(args.run, args.config, args.output, args.epoch, args.variant, args.share)


if __name__ == "__main__":
    main()
