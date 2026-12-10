# M4b: so P0/P1/P2 trên cùng dev; chuẩn bị CPU, inference GPU và giữ đầy đủ kết quả/lỗi.
"""M4b dev-only prompt experiments; CPU preparation and explicit GPU runs."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from .baseline import GPUBackend, prepare, sha256, write_json

VARIANTS = ("P0", "P1", "P2")


# Băm biểu diễn JSON có thứ tự khóa cố định để đối chiếu prompt/messages và bản ghi kết quả.
def object_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# So hash các artifact cần dùng với COMPLETE.json trước khi tin vào snapshot hoặc kết quả.
def verify_files(directory, names):
    directory = Path(directory)
    complete = json.loads((directory / "COMPLETE.json").read_text(encoding="utf-8"))
    for name in names:
        if Path(name).name != name or sha256(directory / name) != complete.get(name):
            raise ValueError(f"Artifact hash mismatch: {name}")
    return complete


# Kiểm tra train và nguồn approved, chọn ba ví dụ khác nhóm; chỉ bốn trường yêu cầu dev vào prompt.
def prepare_experiment(config_path, root):
    root, config_path = Path(root).resolve(), Path(config_path).resolve()
    experiment = json.loads(config_path.read_text(encoding="utf-8"))
    cfg, dev_requests, hashes, warnings = prepare(root / experiment["baseline_config"], root)
    if experiment.get("split") != "dev":
        raise ValueError("M4b is dev only; final is sealed")
    source = root / experiment["reviewed_source"]
    dataset = root / experiment["train_dir"]
    complete = verify_files(dataset, ("manifest.json", "train.jsonl"))
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    if sha256(source) != manifest.get("input_sha256"):
        raise ValueError("Reviewed source hash differs from train snapshot")
    reviewed_rows = read_jsonl(source)
    reviewed = {row["source_id"]: row for row in reviewed_rows}
    if len(reviewed) != len(reviewed_rows):
        raise ValueError("Duplicate reviewed source IDs")
    train = read_jsonl(dataset / "train.jsonl")
    declared = manifest["split"]["train"]
    ids = [row["metadata"]["source_id"] for row in train]
    if (len(ids) != len(set(ids)) or len(ids) != declared["records"]
            or set(ids) != set(declared["source_ids"])):
        raise ValueError("Train IDs/counts differ from manifest")
    validation = manifest["split"]["validation"]
    if (set(ids) & set(validation["source_ids"])
            or set(declared["group_ids"]) & set(validation["group_ids"])):
        raise ValueError("Train/validation leakage in manifest")
    by_id = {}
    for row in train:
        metadata, messages = row["metadata"], row["messages"]
        if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
            raise ValueError("Train messages must be system/user/assistant")
        if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in messages):
            raise ValueError("Empty train messages")
        original = reviewed.get(metadata["source_id"], {})
        target_hash = hashlib.sha256(messages[2]["content"].encode()).hexdigest()
        if (original.get("review_status") != "approved"
                or original.get("metadata_review_status") != "approved"
                or metadata.get("target_sha256") != target_hash
                or messages[2]["content"] != original.get("processed_text")
                or metadata.get("m3_group_id") not in declared["group_ids"]
                or metadata.get("m3_group_id") != original.get("m3_group_id")):
            raise ValueError("Few-shot candidate lacks approved source/provenance")
        by_id[metadata["source_id"]] = row
    requested = experiment.get("example_source_ids", [])
    if requested:
        if len(requested) != 3 or len(set(requested)) != 3 or any(i not in by_id for i in requested):
            raise ValueError("P2 requires three distinct IDs from train")
        examples = [by_id[i] for i in requested]
    else:
        candidates = sorted(train, key=lambda row: row["metadata"]["source_id"])
        random.Random(cfg["seed"]).shuffle(candidates)
        examples, groups = [], set()
        for row in candidates:
            group = row["metadata"]["m3_group_id"]
            if group not in groups:
                examples.append(row)
                groups.add(group)
            if len(examples) == 3:
                break
    if len(examples) != 3 or len({row["metadata"]["m3_group_id"] for row in examples}) != 3:
        raise ValueError("Need three distinct train groups for P2")
    system_path = root / experiment["p1_system_prompt"]
    system = system_path.read_text(encoding="utf-8").strip()
    if not system:
        raise ValueError("Empty P1 system prompt")
    fewshot = [copy.deepcopy(message) for example in examples for message in example["messages"][1:]]
    provenance = [{"source_id": row["metadata"]["source_id"],
                   "m3_group_id": row["metadata"]["m3_group_id"],
                   "target_sha256": row["metadata"]["target_sha256"],
                   "messages_sha256": object_hash(row["messages"]),
                   "approval": "story_and_metadata_approved_in_hashed_source"} for row in examples]
    prompts = {
        "P0": {"version": "m4b-P0-v1", "system": None, "example_messages": []},
        "P1": {"version": "m4b-P1-v1", "system": system, "example_messages": []},
        "P2": {"version": "m4b-P2-v1", "system": system, "example_messages": fewshot},
    }
    for prompt in prompts.values():
        prompt["user_template"] = (root / cfg["user_template"]).read_text(encoding="utf-8")
        prompt["sha256"] = object_hash(prompt)
    requests = []
    for dev in dev_requests:
        for variant in VARIANTS:
            spec = prompts[variant]
            messages = ([{"role": "system", "content": spec["system"]}] if spec["system"] else [])
            messages += copy.deepcopy(spec["example_messages"]) + [copy.deepcopy(dev["messages"][-1])]
            requests.append({"case_id": dev["case_id"], "variant": variant,
                             "prompt_version": spec["version"], "prompt_sha256": spec["sha256"],
                             "messages": messages, "messages_sha256": object_hash(messages)})
    random.Random(cfg["seed"]).shuffle(requests)
    golden = root / cfg["golden_dir"]
    cases = {case["case_id"]: case for case in read_jsonl(golden / "quality_dev.jsonl")}
    hashes.update(experiment_config=sha256(config_path), train=complete["train.jsonl"],
                  train_manifest=complete["manifest.json"], reviewed_source=sha256(source),
                  p1_system=sha256(system_path))
    return {"experiment": experiment, "model_config": cfg, "prompts": prompts,
            "example_provenance": provenance, "requests": requests,
            "dev_review_context": cases, "input_sha256": hashes, "warnings": warnings}


# Báo cả cỡ mẫu; p95 dùng nearest-rank, không tự nội suy hay điền số khi chưa có dữ liệu.
def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "median": None, "p95": None}
    return {"n": len(values), "median": statistics.median(values),
            "p95": values[math.ceil(0.95 * len(values)) - 1]}


# Giữ lỗi/OOM/truncation trong mẫu số; guard/UI timing chưa triển khai được để null, không giả bằng 0.
def performance(rows):
    report = {}
    for variant in VARIANTS:
        items = [row for row in rows if row["variant"] == variant]
        success = [row for row in items if row["status"] == "success"]
        metrics = {key: distribution([row[key] for row in items if row.get(key) is not None])
                   for key in ("request_seconds", "generation_seconds", "input_tokens", "output_tokens",
                               "output_whitespace_units", "peak_vram_bytes", "peak_vram_reserved_bytes")}
        report[variant] = {"attempted": len(items), "successful": len(success),
                           "failed": len(items) - len(success),
                           "oom": sum(row.get("error_code") == "oom" for row in items),
                           "truncated": sum(bool(row.get("truncated")) for row in items), **metrics}
    return {"variants": report, "p95_method": "nearest_rank", "guard_timing_status": "pending_M8b",
            "input_guard_seconds": None, "output_guard_seconds": None,
            "total_to_display_seconds": None,
            "limitations": ["Request timing includes tokenization/generation/decoding, not guard/UI.",
                            "Failures and truncation remain in attempted counts; metric n reports availability.",
                            "Small dev benchmark on one runtime; no cross-tokenizer speed comparison."]}


# Nạp model một lần rồi chạy 60 request với cùng seed/cấu hình; không tự retry để thay kết quả xấu.
def run_experiment(config_path, root, output_dir, *, backend=None):
    prepared = prepare_experiment(config_path, root)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    backend = backend if backend is not None else GPUBackend(prepared["model_config"])
    runtime = {"python": platform.python_version(), "platform": platform.platform(),
               "experiment_source_sha256": sha256(__file__),
               "baseline_source_sha256": sha256(Path(__file__).with_name("baseline.py"))}
    try:
        runtime["code_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True,
                                                         stderr=subprocess.DEVNULL).strip()
        runtime["code_dirty"] = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root, text=True))
    except (OSError, subprocess.CalledProcessError):
        runtime["code_commit"] = "unavailable"
    write_json(output / "prepared.json", prepared)
    manifest = {"stage": "M4b", "split": "dev", "status": "running", "expected_results": 60,
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "selection_status": "pending_human_scores", "warnings": prepared["warnings"],
                "guardrails": "not_implemented_raw_adult_review_only"}
    write_json(output / "manifest.json", manifest)
    rows = []
    started = time.perf_counter()
    try:
        backend.load()
        runtime["cold_load_seconds"] = time.perf_counter() - started
        if hasattr(backend, "model_card"):
            (output / "model_card.md").write_text(backend.model_card, encoding="utf-8")
        with (output / "outputs.jsonl").open("x", encoding="utf-8") as stream:
            for request in prepared["requests"]:
                row = {**request, "seed": prepared["model_config"]["seed"], "status": "error",
                       "input_tokens": None, "output_tokens": None,
                       "generation_seconds": None, "peak_vram_bytes": None,
                       "input_guard_seconds": None, "output_guard_seconds": None}
                tick = time.perf_counter()
                try:
                    row["input_tokens"] = backend.count_input_tokens(request["messages"])
                    row.update(backend.generate(request["messages"], row["seed"]))
                    row.update(status="success", output_whitespace_units=len(row["raw_output"].split()))
                except Exception as error:
                    row.update(error_type=type(error).__name__, error=str(error), finish_reason="error",
                               error_code="oom" if "outofmemory" in type(error).__name__.lower()
                               or "out of memory" in str(error).lower() else "generation_error")
                    if backend.torch is not None and backend.torch.cuda.is_available():
                        backend.torch.cuda.empty_cache()
                row["request_seconds"] = time.perf_counter() - tick
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                print(f"{len(rows)}/60 {row['case_id']} {row['variant']} {row['status']}", flush=True)
        failures = sum(row["status"] != "success" for row in rows)
        manifest.update(status="completed_with_errors" if failures else "completed", failed_results=failures)
        write_json(output / "performance.json", performance(rows))
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        runtime.update(backend.environment)
        write_json(output / "environment.json", runtime)
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
        hashes = {p.name: sha256(p) for p in output.iterdir() if p.is_file()}
        write_json(output / ("COMPLETE.json" if manifest["status"].startswith("completed") else "FAILED.json"), hashes)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.prepare_only:
            data = prepare_experiment(args.config, args.root)
            result = {"requests": len(data["requests"]), "examples": data["example_provenance"],
                      "warnings": data["warnings"], "inference_executed": False}
        else:
            if args.output_dir is None:
                raise ValueError("--output-dir required")
            result = run_experiment(args.config, args.root, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.exit(2, f"M4b failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 2 if result.get("status") == "completed_with_errors" else 0


if __name__ == "__main__":
    raise SystemExit(main())
