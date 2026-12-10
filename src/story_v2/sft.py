"""M5: chuẩn bị SFT trên CPU, giữ prompt P1 và mask loss assistant thực tế."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

from .baseline import sha256, write_json
from .prompt_experiment import object_hash, read_jsonl, verify_files


def preflight(config_path, root):
    """Chỉ đọc dữ liệu/config, không import torch/Unsloth hoặc gọi mạng."""
    root, config_path = Path(root).resolve(), Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("backend") != "unsloth" or cfg.get("packing") is not False:
        raise ValueError("M5 requires explicit Unsloth backend and packing=False")
    if cfg.get("small_pilot_authorized") is not True or cfg.get("source_approved_count") != 232:
        raise ValueError("Small 232-record pilot requires explicit authorization")
    if cfg.get("max_length") not in (1024, 768, 512):
        raise ValueError("Use max_length 1024, then 768/512 as separate OOM runs")
    if (cfg.get("seed") != 42 or cfg.get("smoke_steps") != 10 or cfg.get("microbatch") != 1
            or cfg.get("gradient_accumulation_steps") != 8 or not 1 <= cfg.get("epochs", 0) <= 3):
        raise ValueError("Invalid M5 pilot/smoke schedule")
    for key in ("learning_rate", "weight_decay", "warmup_ratio"):
        if not isinstance(cfg.get(key), (int, float)) or not math.isfinite(cfg[key]) or cfg[key] < 0:
            raise ValueError("Invalid optimizer setting")
    if cfg["learning_rate"] == 0 or cfg["warmup_ratio"] > 1 or cfg.get("smoke_train_limit", 0) < 1:
        raise ValueError("Invalid learning rate/warmup/smoke size")
    lora = cfg.get("lora", {})
    if (lora.get("r") != 8 or lora.get("alpha") != 16 or lora.get("dropout") != 0.05
            or lora.get("target_modules") != ["q_proj", "k_proj", "v_proj", "o_proj"]):
        raise ValueError("LoRA pilot must match rank/alpha/dropout/targets in the approved plan")
    selected_dir = root / cfg["selected_prompt_dir"]
    verify_files(selected_dir, ("selected_prompt.json", "protocol_amendment.json"))
    selected = json.loads((selected_dir / "selected_prompt.json").read_text(encoding="utf-8"))
    spec = selected["prompt"]
    if (selected.get("variant") != "P1" or selected.get("selected_by") != "user_via_chat"
            or spec.get("example_messages") or not spec.get("system")
            or object_hash({k: v for k, v in spec.items() if k != "sha256"}) != spec.get("sha256")):
        raise ValueError("Require user-selected frozen P1 without examples and valid hash")
    model = selected["model_config"]
    if (model.get("model_id") != "Qwen/Qwen2.5-3B-Instruct"
            or model.get("model_revision") != "aa8e72537993ba99e69dfaafa59ed015b17504d1"
            or model.get("seed") != cfg["seed"]):
        raise ValueError("Model/revision/seed must match the frozen baseline")
    dataset = root / cfg["dataset_dir"]
    verify_files(dataset, ("manifest.json", "train.jsonl", "validation.jsonl"))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    source = root / cfg["reviewed_source"]
    if sha256(source) != manifest.get("input_sha256"):
        raise ValueError("Reviewed source hash mismatch")
    reviewed_rows = read_jsonl(source)
    reviewed = {row["source_id"]: row for row in reviewed_rows}
    if len(reviewed) != len(reviewed_rows):
        raise ValueError("Duplicate source IDs")
    result, groups, ids = {}, {}, set()
    for split in ("train", "validation"):
        rows = read_jsonl(dataset / (split + ".jsonl"))
        declaration = manifest["split"][split]
        if len(rows) != declaration["records"] or not rows:
            raise ValueError("Dataset split count mismatch")
        group_set, split_ids, prepared = set(), set(), []
        for row in rows:
            metadata, messages = row["metadata"], row["messages"]
            sid, group = metadata["source_id"], metadata["m3_group_id"]
            if sid in ids or not group:
                raise ValueError("Duplicate source ID or empty group")
            ids.add(sid)
            split_ids.add(sid)
            group_set.add(group)
            original = reviewed.get(sid, {})
            if ([m.get("role") for m in messages] != ["system", "user", "assistant"]
                    or original.get("review_status") != "approved"
                    or original.get("metadata_review_status") != "approved"
                    or original.get("m3_group_id") != group
                    or messages[-1]["content"] != original.get("processed_text")
                    or hashlib.sha256(messages[-1]["content"].encode()).hexdigest() != metadata.get("target_sha256")):
                raise ValueError("SFT source approval/provenance mismatch")
            expected_user = spec["user_template"].format(
                topic=str(metadata["topic"]).strip(),
                characters="; ".join(metadata["characters"]) if isinstance(metadata["characters"], list) else metadata["characters"],
                lesson=str(metadata["lesson"]).strip(), length_units=len(messages[-1]["content"].split()))
            if expected_user.strip() != messages[1]["content"].strip():
                raise ValueError("SFT user request differs from frozen template")
            updated = copy.deepcopy(row)
            updated["messages"][0]["content"] = spec["system"]
            prepared.append(updated)
        if split_ids != set(declaration["source_ids"]) or group_set != set(declaration["group_ids"]):
            raise ValueError("Split membership differs from manifest")
        result[split], groups[split] = prepared, group_set
    if groups["train"] & groups["validation"] or len(ids) != cfg["source_approved_count"]:
        raise ValueError("Group leakage or source count differs from authorized snapshot")
    hashes = {"config": sha256(config_path), "dataset_complete": sha256(dataset / "COMPLETE.json"),
              "reviewed_source": sha256(source), "selected_prompt": sha256(selected_dir / "selected_prompt.json")}
    return {"config": cfg, "selected": selected, "rows": result, "input_sha256": hashes,
            "source_counts": {split: len(rows) for split, rows in result.items()}}


# Chỉ assistant đích và token kết thúc lượt có label; mọi ví dụ/prompt/newline cuối được mask.
def encode_example(tokenizer, messages):
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Last message must be the target assistant")
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
        raise ValueError("Empty/non-text conversation")
    if any(token in m["content"] for m in messages for token in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")):
        raise ValueError("Reserved chat tokens in content need manual review")
    # Transformers 5 mặc định return_dict=True; yêu cầu list ID rõ ràng để không lấy nhầm các khóa dictionary.
    full = list(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, return_dict=False))
    prefix = list(tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False))
    if not all(isinstance(token, int) for token in full + prefix):
        raise ValueError("Chat template must return flat integer token IDs with return_dict=False")
    eot = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if not isinstance(eot, int) or eot == tokenizer.unk_token_id:
        raise ValueError("Missing official Qwen end-of-turn token")
    if full[:len(prefix)] != prefix:
        raise ValueError("Chat-template prefix mismatch; cannot safely mask target")
    ends = [i for i in range(len(prefix), len(full)) if full[i] == eot]
    if len(ends) != 1 or ends[0] <= len(prefix):
        raise ValueError("Need exactly one nonempty target turn ending")
    labels = [-100] * len(full)
    end = ends[0]
    labels[len(prefix):end + 1] = full[len(prefix):end + 1]
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels,
            "target_start": len(prefix), "target_end": end}


def pad_batch(features, pad_token_id):
    """Padding bên phải; tuyệt đối không tính loss trên padding, kể cả PAD trùng EOS."""
    if not features or pad_token_id is None:
        raise ValueError("Need features and a pad token")
    width = max(len(row["input_ids"]) for row in features)
    batch = {key: [] for key in ("input_ids", "attention_mask", "labels")}
    for row in features:
        n = len(row["input_ids"])
        if len(row["labels"]) != n or len(row["attention_mask"]) != n:
            raise ValueError("Token/label/mask length mismatch")
        batch["input_ids"].append(list(row["input_ids"]) + [pad_token_id] * (width - n))
        batch["attention_mask"].append(list(row["attention_mask"]) + [0] * (width - n))
        batch["labels"].append(list(row["labels"]) + [-100] * (width - n))
    return batch


# Không cắt token/truyện: mẫu quá dài được ghi riêng và bỏ khỏi snapshot hợp lệ của cả hai nhánh học.
def build_corpus(prepared, tokenizer, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    cfg = prepared["config"]
    eligible, excluded, lengths, audits = {}, [], [], []
    for split, rows in prepared["rows"].items():
        accepted = []
        with (output / (split + ".jsonl")).open("x", encoding="utf-8") as stream:
            for row in rows:
                meta = row["metadata"]
                try:
                    encoded = encode_example(tokenizer, row["messages"])
                except ValueError as error:
                    excluded.append({"source_id": meta["source_id"], "split": split,
                                     "reason": str(error), "review_status": "pending"})
                    continue
                size = len(encoded["input_ids"])
                lengths.append({"source_id": meta["source_id"], "split": split, "tokens": size})
                if size > cfg["max_length"]:
                    excluded.append({"source_id": meta["source_id"], "split": split,
                                     "tokens": size, "reason": "too_long_no_truncation", "review_status": "pending"})
                    continue
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if len(audits) < 3:
                    audits.append({"source_id": meta["source_id"], "tokens": [
                        {"position": i, "token_id": token, "label": encoded["labels"][i],
                         "token": tokenizer.convert_ids_to_tokens(token)} for i, token in enumerate(encoded["input_ids"])],
                         "target_start": encoded["target_start"], "target_end": encoded["target_end"]})
                accepted.append({"source_id": meta["source_id"], "metadata": meta, **encoded})
        eligible[split] = accepted
    write_json(output / "excluded_pending.json", excluded)
    write_json(output / "lengths.json", lengths)
    write_json(output / "token_label_audit.json", audits)
    write_json(output / "effective_config.json", cfg)
    write_json(output / "selected_prompt.json", prepared["selected"])
    valid = bool(eligible["train"] and eligible["validation"])
    manifest = {"stage": "M5_corpus", "status": "ready" if valid else "blocked_empty_split",
                "source_counts": prepared["source_counts"], "eligible_counts": {s: len(r) for s, r in eligible.items()},
                "excluded_count": len(excluded), "max_length": cfg["max_length"],
                "input_sha256": prepared["input_sha256"], "tokenizer_vocab_sha256": object_hash(tokenizer.get_vocab()),
                "chat_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
                "small_pilot_authorized": True, "rights_status": "unverified",
                "tiny_must_use_same_filtered_snapshot": True,
                "limitations": ["232 source records are a user-approved small pilot, not the original 300-500 target.",
                                "Length filtering can reduce the pilot further; counts must be reported."]}
    write_json(output / "manifest.json", manifest)
    write_json(output / "COMPLETE.json", {p.name: sha256(p) for p in output.iterdir() if p.is_file()})
    if not valid:
        raise ValueError("No eligible train/validation records; see corpus diagnostic files")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        data = preflight(args.config, args.root)
        if args.output_dir:
            # Tokenizer tải riêng trên CPU; không import torch, không nạp model weights.
            from transformers import AutoTokenizer
            model = data["selected"]["model_config"]
            tokenizer = AutoTokenizer.from_pretrained(model["model_id"], revision=model["model_revision"], trust_remote_code=False)
            report = build_corpus(data, tokenizer, args.output_dir)
        else:
            report = {"source_counts": data["source_counts"], "tokenization_executed": False, "training_executed": False}
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        parser.exit(2, f"M5 preparation failed: {error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
