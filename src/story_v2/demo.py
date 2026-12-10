"""M8 Gradio orchestration: no raw model text before output approval."""
from __future__ import annotations
import argparse
import os
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import atexit
import hashlib
import json
import time
import uuid
from pathlib import Path
from .guardrails import load_policy, check_input, check_output
from .observability import LocalStore
from .demo_runtime import Runtime, ProcessRunner, RuntimeFailure

ERROR_MESSAGES = {
    "queue_full": "Hàng đợi đã đầy. Bạn thử lại sau nhé.",
    "queue_timeout": "Đã hết thời gian chờ. Bạn thử lại sau nhé.",
    "generation_timeout": "Tạo truyện quá thời hạn; kết quả đã được hủy.",
    "worker_unavailable_restart_runtime": "Worker chưa dừng được. Cần khởi động lại runtime.",
    "model_load_or_generation_failed": "Không nạp hoặc chạy được model. Kiểm tra GPU, artifact và phiên bản thư viện.",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class DemoService:
    def __init__(self, root, cfg, runtime=None, store=None):
        self.root, self.cfg = Path(root), cfg
        self.policy = load_policy(self.root / cfg["policy"])
        self.runtime = runtime or Runtime(ProcessRunner(root, cfg), cfg["max_waiting"], cfg["queue_timeout_seconds"])
        self.store = store or LocalStore(self.root / cfg["log_dir"], cfg["retention_days"])
        self.versions = {}
        for branch, folder in (("Base", cfg["sft_run"]), ("SFT", cfg["sft_run"]), ("Tiny", cfg["tiny_run"])):
            path = self.root / folder / "COMPLETE.json"
            required = ("model.pt", "tokenizer.json", "architecture.json", "prepared_manifest.json") if branch == "Tiny" else ("selected_prompt.json", "effective_config.json")
            if branch == "SFT":
                required += ("adapter/adapter_config.json", "adapter/adapter_model.safetensors")
            present = path.is_file() and all((path.parent / name).is_file() for name in required)
            self.versions[branch] = hashlib.sha256(path.read_bytes()).hexdigest() if present else "missing"

    def generate_result(self, topic, characters, lesson, length, branch):
        """Run the existing guarded pipeline and keep its public result explicit."""
        started = time.perf_counter()
        fields = dict(topic=topic, characters=characters, lesson=lesson)
        row = {"request_id": uuid.uuid4().hex, "policy_version": self.policy["version"],
               "model": branch if branch in self.versions else "invalid", "artifact_version": self.versions.get(branch, "missing"),
               "prompt_version": self.cfg["prompt_version"], "status": "error"}
        text, receipt, message = "", None, "Chưa thể cung cấp kết quả phù hợp. Bạn thử đổi yêu cầu nhé."
        try:
            tick = time.perf_counter()
            verdict = check_input(fields, self.policy)
            row.update(input_guard_seconds=time.perf_counter()-tick, input_decision=verdict["decision"], reason_codes=verdict["reason_codes"])
            if verdict["decision"] != "allow":
                row["status"] = "input_" + verdict["decision"]
                labels = {"topic": "Chủ đề", "characters": "Nhân vật", "lesson": "Bài học"}
                invalid = [labels[k] + (": bắt buộc nhập." if not isinstance(fields[k], str) or not fields[k].strip()
                           else ": tối đa " + str(limit) + " ký tự.")
                           for k, limit in self.policy["input_limits"].items()
                           if not isinstance(fields[k], str) or not fields[k].strip() or len(fields[k]) > limit]
                message = " ".join(invalid) if invalid else "Yêu cầu cần đổi hoặc được người lớn xem lại. Bạn có thể chọn tình bạn hoặc chia sẻ."
            elif branch not in self.versions or self.versions[branch] == "missing":
                row["error_code"] = "missing_artifact"
                message = "Nhánh model chưa có artifact hợp lệ. Kiểm tra cấu hình đường dẫn."
            elif length not in self.cfg["lengths"]:
                row["error_code"] = "invalid_length"
                message = "Chọn độ dài ngắn hoặc vừa."
            else:
                result = self.runtime.run(branch, fields, self.cfg["lengths"][length])
                for key in ("queue_seconds", "cold_load_seconds", "generation_seconds", "input_tokens", "output_tokens", "finish_reason", "peak_vram_bytes"):
                    if key in result:
                        row[key] = result[key]
                tick = time.perf_counter()
                verdict = check_output(result["raw_output"], self.policy, truncated=result.get("truncated", False))
                row.update(output_guard_seconds=time.perf_counter()-tick, output_decision=verdict["decision"],
                           reason_codes=verdict["reason_codes"], quality_flags=verdict["quality_flags"], status="output_"+verdict["decision"])
                if verdict["decision"] == "allow":
                    # Receipt chỉ sống trong session. Feedback không tin request ID tự gõ từ người dùng.
                    text = result["raw_output"]
                    receipt = {"request_id": row["request_id"], "status": "allowed", "fields": fields, "text": text}
                    message = "Đã tạo truyện. Người lớn cần đọc trước khi cho trẻ xem."
        except RuntimeFailure as error:
            code = str(error)
            row["error_code"] = code if code in ERROR_MESSAGES else "runtime_error"
            message = ERROR_MESSAGES.get(code, "Worker lỗi hoặc mất kết nối. Kiểm tra runtime rồi thử lại.")
        except Exception:
            # Fail closed: lỗi guard, model hay schema đều không làm lộ raw output.
            row["error_code"] = "pipeline_error"
            text, receipt = "", None
        row["total_seconds"] = time.perf_counter()-started
        try:
            self.store.technical(row)
        except Exception:
            message += " Không ghi được log kỹ thuật."
        return {
            "request_id": row["request_id"],
            "model": row["model"],
            "status": row["status"],
            "decision": row.get("output_decision") or row.get("input_decision"),
            "reason_codes": row.get("reason_codes", []),
            "quality_flags": row.get("quality_flags", []),
            "error_code": row.get("error_code"),
            "story": text,
            "message": message,
            "elapsed_seconds": row["total_seconds"],
            # API callers may retain this only in server memory for opt-in feedback.
            "_receipt": receipt,
        }

    def generate(self, topic, characters, lesson, length, branch):
        """Keep the tuple contract used by the existing Gradio demo."""
        result = self.generate_result(topic, characters, lesson, length, branch)
        return result["story"], result["message"], result["_receipt"]

    def feedback(self, receipt, vote, reason, comment, consent):
        try:
            status = self.store.feedback(receipt, vote, reason, comment, consent)
            return {"labels_only": "Đã lưu nhãn phản hồi; không lưu nội dung.",
                    "withheld_possible_pii": "Đã lưu nhãn; nội dung nghi có thông tin riêng tư nên không được lưu.",
                    "pending_human_review": "Đã lưu góp ý vào hàng chờ người duyệt."}[status]
        except Exception:
            return "Chưa lưu được phản hồi. Cần có truyện đã được cho phép và đủ lựa chọn."


def build_app(service):
    import gradio as gr
    # Bố cục một form và một vùng đọc; Textbox tránh render HTML/Markdown do model sinh.
    with gr.Blocks(title="Kể chuyện cho bé") as app:
        gr.Markdown("# Kể chuyện cho bé\nTruyện cho trẻ 6–8 tuổi. Người lớn cần đọc trước; bộ lọc có thể bỏ sót hoặc chặn nhầm.")
        receipt = gr.State(None, time_to_live=1800)
        with gr.Row():
            with gr.Column():
                topic = gr.Textbox(label="Chủ đề (tối đa 200 ký tự)")
                characters = gr.Textbox(label="Nhân vật (tối đa 300 ký tự)")
                lesson = gr.Textbox(label="Bài học (tối đa 300 ký tự)")
                length = gr.Radio(list(service.cfg["lengths"]), value="vừa", label="Độ dài tham khảo")
                choices = [b for b in ("Base", "SFT", "Tiny") if service.versions[b] != "missing"]
                branch = gr.Dropdown(choices, value=choices[0] if choices else None, label="Model")
                missing = [b for b in ("Base", "SFT", "Tiny") if b not in choices]
                gr.Markdown("Tiny là model học tập, có thể sinh câu rời rạc." + (" Chưa có artifact: " + ", ".join(missing) if missing else ""))
                submit = gr.Button("Tạo truyện", variant="primary", interactive=bool(choices))
                status = gr.Textbox(label="Thông báo", interactive=False)
                runtime_state = gr.Textbox(label="Trạng thái model", value="unloaded", interactive=False)
            with gr.Column():
                story = gr.Textbox(label="Truyện", lines=18, interactive=False)
                gr.Markdown("Nếu phiên Colab mất kết nối, mở lại notebook và nạp artifact. Liên kết chia sẻ chỉ tồn tại trong phiên.")
        with gr.Accordion("Góp ý về truyện vừa tạo", open=False):
            vote = gr.Radio([("Thích", "like"), ("Không thích", "dislike")], label="Đánh giá")
            reason = gr.Dropdown(["tiếng Việt", "sai yêu cầu", "khó hiểu", "chưa phù hợp tuổi", "khác"], label="Lý do")
            comment = gr.Textbox(label="Góp ý (tùy chọn, tối đa 1000 ký tự)")
            consent = gr.Checkbox(value=False, label="Đồng ý lưu yêu cầu, truyện và góp ý để cải tiến (tối đa 30 ngày)")
            save = gr.Button("Gửi phản hồi")
            feedback_status = gr.Textbox(label="Trạng thái phản hồi", interactive=False)
        # Hai callback thường: xóa output cũ trước, rồi trả duy nhất truyện đã qua guard.
        # Generator queue=False của Gradio chỉ trả yield đầu nên không dùng để sinh kín.
        cleared = submit.click(lambda: ("", "Đang chờ xử lý…", None, ""),
                     outputs=[story, status, receipt, feedback_status], queue=False, api_name=False)
        cleared.then(service.generate, [topic, characters, lesson, length, branch], [story, status, receipt],
                     queue=False, concurrency_limit=None, api_name=False)
        save.click(service.feedback, [receipt, vote, reason, comment, consent], feedback_status, api_name=False)
        timer = gr.Timer(1)
        timer.tick(lambda: service.runtime.state, outputs=runtime_state, queue=False, api_name=False)
    # Admission/timeout nằm trong Runtime để tính cả thời gian đợi và áp dụng cả CLI callers.
    app.queue(max_size=3, default_concurrency_limit=4, api_open=False)
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/demo_m8.json")
    parser.add_argument("--share", action="store_true", help="Explicitly create a temporary Gradio share link")
    args = parser.parse_args()
    root = Path(args.root).resolve()
    service = DemoService(root, read(root / args.config))
    atexit.register(service.runtime.close)
    build_app(service).launch(share=args.share, server_name="127.0.0.1", show_error=False)


if __name__ == "__main__":
    main()
