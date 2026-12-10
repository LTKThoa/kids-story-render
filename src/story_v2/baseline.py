"""M4 baseline: CPU preparation, explicit GPU inference, dev only."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


# Hash giúp đối chiếu đúng phiên bản file dữ liệu, cấu hình và kết quả đã lưu.
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# Chuẩn bị trên CPU: kiểm tra dữ liệu và tạo yêu cầu; chưa tải model hoặc train.
def prepare(config_path, root):
    root = Path(root).resolve()
    config_path = Path(config_path).resolve()
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    # Chỉ dùng dev để phát triển; không mở bộ final khi thử/chỉnh hệ thống.
    if cfg.get("split") != "dev":
        raise ValueError("M4 accepts dev only; final is sealed")
    if not isinstance(cfg.get("seed"), int) or isinstance(cfg["seed"], bool):
        raise ValueError("seed must be an integer")
    revision = cfg.get("model_revision", "")
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError("Model revision must be a pinned commit SHA")
    generation = cfg["generation"]
    if (not isinstance(generation["max_new_tokens"], int) or generation["max_new_tokens"] < 1
            or generation["temperature"] <= 0 or not 0 < generation["top_p"] <= 1
            or generation["repetition_penalty"] <= 0):
        raise ValueError("Invalid generation configuration")
    # Thư mục Golden lấy từ config; COMPLETE.json lưu hash để phát hiện file bị thay đổi.
    golden = root / cfg["golden_dir"]
    manifest_path = golden / "manifest.json"
    complete = json.loads((golden / "COMPLETE.json").read_text(encoding="utf-8"))
    if sha256(manifest_path) != complete.get("manifest.json"):
        raise ValueError("Golden manifest hash mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # Đây là nguồn 20 ĐỀ baseline, không phải tập truyện train.jsonl dùng cho SFT.
    cases_path = golden / "quality_dev.jsonl"
    digest = sha256(cases_path)
    if (manifest.get("review_status") != "approved"
            or digest != manifest["output_sha256"].get(cases_path.name)
            or digest != complete.get(cases_path.name)):
        raise ValueError("Golden dev approval/hash mismatch")
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(cases) != 20 or manifest["counts"].get("quality_dev") != 20:
        raise ValueError("M4 requires exactly 20 quality dev cases")
    ids = set()
    system_path, template_path = root / cfg["system_prompt"], root / cfg["user_template"]
    system = system_path.read_text(encoding="utf-8").strip()
    template = template_path.read_text(encoding="utf-8")
    # Chỉ cho phép bốn trường yêu cầu; rubric và truyện tham chiếu không được đưa vào prompt.
    import string
    fields = {field for _, field, _, _ in string.Formatter().parse(template) if field is not None}
    if fields != {"topic", "characters", "lesson", "length_units"} or not system:
        raise ValueError("Prompt template must use exactly the four request fields")
    requests = []
    for case in cases:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip() or case_id in ids:
            raise ValueError("Missing/duplicate case_id")
        ids.add(case_id)
        # Kiểm tra trạng thái/thông tin duyệt đã ghi; không tự xác nhận chất lượng nội dung.
        if (case.get("split") != "dev" or case.get("review_status") != "approved"
                or case.get("age_range") != "6-8"
                or not case.get("reviewer", "").strip() or not case.get("reviewed_at", "").strip()):
            raise ValueError("Dev case must have age 6-8 and human review records")
        if any(not isinstance(case.get(key), str) or not case[key].strip()
               for key in ("topic", "characters", "lesson")):
            raise ValueError("Missing request fields")
        length = int(case["target_length_words"])
        if not 80 <= length <= 600:
            raise ValueError("Invalid target length")
        # Lấy bốn trường yêu cầu để điền vào mẫu prompt, không đưa đáp án kỳ vọng vào model.
        user = template.format(topic=case["topic"], characters=case["characters"],
                               lesson=case["lesson"], length_units=length)
        requests.append({"case_id": case_id, "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user}]})
    hashes = {"config": sha256(config_path), "golden_manifest": sha256(manifest_path),
              "quality_dev": digest, "system_prompt": sha256(system_path),
              "user_template": sha256(template_path)}
    return cfg, requests, hashes, manifest.get("validation_warnings", [])


# Backend nạp và sinh truyện bằng Qwen gốc; M4b cũng dùng lại backend này.
class GPUBackend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.torch = self.model = self.tokenizer = None
        self.environment = {}

    def load(self):
        # Import thư viện GPU tại lúc nạp model để phần chuẩn bị dữ liệu vẫn chạy CPU độc lập.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from huggingface_hub import HfApi, hf_hub_download
        self.torch = torch
        if not torch.cuda.is_available():
            raise RuntimeError("No CUDA GPU; stop baseline inference")
        props = torch.cuda.get_device_properties(0)
        self.environment.update(gpu_name=props.name, gpu_vram_bytes=props.total_memory,
                                cuda_version=torch.version.cuda)
        for name in ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface-hub"):
            self.environment[name] = importlib.metadata.version(name)
        # Kiểm tra đúng revision đã ghim và lưu model card; không tự đổi sang bản main.
        info = HfApi().model_info(self.cfg["model_id"], revision=self.cfg["model_revision"])
        if info.sha != self.cfg["model_revision"]:
            raise RuntimeError("Model revision differs; no fallback allowed")
        card = Path(hf_hub_download(self.cfg["model_id"], "README.md", revision=info.sha))
        self.environment.update(model_card_sha256=sha256(card),
                                model_license=(info.card_data or {}).get("license", "unverified"),
                                resolved_revision=info.sha)
        self.model_card = card.read_text(encoding="utf-8")
        # Nạp trọng số 4-bit NF4 để giảm VRAM; phép tính dùng float16, không cập nhật trọng số.
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                  bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["model_id"], revision=info.sha,
                                                       trust_remote_code=False)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.cfg["model_id"], revision=info.sha, quantization_config=quant,
            device_map={"": 0}, torch_dtype=torch.float16, trust_remote_code=False)
        # Chế độ đánh giá tắt dropout; đây chưa phải vòng huấn luyện SFT.
        self.model.eval()
        torch.cuda.synchronize()

    # Đếm token sau khi áp chat template để tính cả system prompt và ví dụ few-shot nếu có.
    def count_input_tokens(self, messages):
        # Chat template biến danh sách role/content thành định dạng hội thoại chính thức của model.
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return len(self.tokenizer(rendered, add_special_tokens=False, truncation=False)["input_ids"])

    def generate(self, messages, seed):
        from transformers import set_seed
        torch = self.torch
        # Đặt lại seed cho từng đề; không bảo đảm kết quả giống từng bit giữa các môi trường.
        set_seed(seed)
        # Chat template biến danh sách role/content thành định dạng hội thoại chính thức của model.
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(rendered, return_tensors="pt", add_special_tokens=False, truncation=False)
        n = inputs["input_ids"].shape[-1]
        options = self.cfg["generation"]
        # Không tự cắt prompt nếu vượt context vì có thể làm thay đổi yêu cầu/ví dụ.
        if n + options["max_new_tokens"] > self.model.config.max_position_embeddings:
            raise ValueError("Input plus output exceeds context; no silent truncation")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        # Đồng bộ GPU để đo thời gian sinh; thống kê VRAM được đặt lại cho từng yêu cầu.
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started = time.perf_counter()
        # Chỉ suy luận, không lưu gradient; generate() sinh token tiếp theo từ prompt.
        with torch.inference_mode():
            result = self.model.generate(**inputs, **options, do_sample=True,
                                         pad_token_id=self.tokenizer.eos_token_id)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        # generate() trả cả prompt và câu trả lời; bỏ n token đầu để chỉ lấy truyện mới sinh.
        tokens = result[0][n:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        # EOS là token kết thúc; chạm giới hạn token được gắn cờ có khả năng bị cắt.
        reason = "eos" if tokens and tokens[-1] in eos else "length" if len(tokens) >= options["max_new_tokens"] else "other"
        return {"raw_output": self.tokenizer.decode(tokens, skip_special_tokens=True),
                "input_tokens": n, "output_tokens": len(tokens), "generation_seconds": elapsed,
                "finish_reason": reason, "truncated": reason == "length",
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_vram_reserved_bytes": torch.cuda.max_memory_reserved(),
                "rendered_prompt_sha256": hashlib.sha256(rendered.encode()).hexdigest()}


def run(config_path, root, output_dir, *, mode="smoke", backend=None):
    if mode not in ("smoke", "dev"):
        raise ValueError("mode must be smoke or dev")
    cfg, requests, hashes, warnings = prepare(config_path, root)
    # Smoke thử 3 đề đầu; chế độ dev chạy đủ 20 đề để đánh giá baseline.
    selected = requests[:3] if mode == "smoke" else requests
    output = Path(output_dir)
    # Mỗi lượt phải có thư mục mới; từ chối ghi đè để giữ lịch sử và log lỗi cũ.
    output.mkdir(parents=True, exist_ok=False)
    backend = backend if backend is not None else GPUBackend(cfg)
    runtime = {"python": platform.python_version(), "platform": platform.platform()}
    try:
        runtime["code_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        runtime["code_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=root, text=True))
    except (OSError, subprocess.CalledProcessError):
        runtime["code_commit"] = "unavailable"
    runtime["baseline_source_sha256"] = sha256(__file__)
    write_json(output / "effective_config.json", cfg)
    # Lưu đúng messages đã gửi để đối chiếu với output, seed và cấu hình của lượt chạy.
    write_json(output / "requests.json", selected)
    manifest = {"stage": "M4", "mode": mode, "split": "dev", "status": "running",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "input_sha256": hashes, "expected_cases": len(selected), "warnings": warnings,
                "quality_review_status": "pending", "guardrails": "not_implemented_M4_raw_adult_review_only"}
    write_json(output / "manifest.json", manifest)
    started = time.perf_counter()
    results = []
    try:
        backend.load()
        # Thời gian kiểm tra/tải/nạp model tách khỏi thời gian sinh từng truyện.
        runtime["cold_load_seconds"] = time.perf_counter() - started
        if hasattr(backend, "model_card"):
            (output / "model_card.md").write_text(backend.model_card, encoding="utf-8")
        with (output / "outputs.jsonl").open("x", encoding="utf-8") as stream:
            for request in selected:
                item = {**request, "seed": cfg["seed"], "status": "error"}
                tick = time.perf_counter()
                try:
                    item.update(backend.generate(request["messages"], cfg["seed"]))
                    item["status"] = "success"
                # Giữ cả ca lỗi trong kết quả; không âm thầm sinh lại để thay output xấu.
                except Exception as error:
                    item.update(error_type=type(error).__name__, error=str(error), finish_reason="error")
                    if backend.torch is not None and backend.torch.cuda.is_available():
                        backend.torch.cuda.empty_cache()
                item["request_seconds"] = time.perf_counter() - tick
                stream.write(json.dumps(item, ensure_ascii=False) + "\n")
                # Ghi từng kết quả xuống file ngay để giảm mất tiến độ khi Colab ngắt phiên.
                stream.flush()
                results.append(item)
                print(f"{len(results)}/{len(selected)} {item['case_id']} {item['status']}", flush=True)
        failures = sum(item["status"] == "error" for item in results)
        manifest.update(status="completed_with_errors" if failures else "completed",
                        success_cases=len(results)-failures, failed_cases=failures)
    except Exception as error:
        manifest.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    # Dù nạp/sinh bị lỗi, vẫn cố lưu môi trường và manifest để truy nguyên nguyên nhân.
    finally:
        runtime.update(backend.environment)
        write_json(output / "environment.json", runtime)
        manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(output / "manifest.json", manifest)
        # COMPLETE/FAILED ghi hash artifact; COMPLETE không đồng nghĩa chất lượng truyện đạt.
        artifact_hashes = {path.name: sha256(path) for path in output.iterdir() if path.is_file()}
        write_json(output / "COMPLETE.json" if manifest["status"].startswith("completed") else output / "FAILED.json", artifact_hashes)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mode", choices=("smoke", "dev"), default="smoke")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        # --prepare-only chỉ kiểm tra 20 đề và hash, không chạy inference hay tải model.
        if args.prepare_only:
            _, cases, hashes, warnings = prepare(args.config, args.root)
            result = {"prepared_dev_cases": len(cases), "hashes": hashes, "warnings": warnings,
                      "inference_executed": False}
        else:
            if args.output_dir is None:
                raise ValueError("--output-dir is required for inference")
            result = run(args.config, args.root, args.output_dir, mode=args.mode)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError) as error:
        parser.exit(2, f"Baseline failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") != "completed_with_errors" else 2


if __name__ == "__main__":
    raise SystemExit(main())
