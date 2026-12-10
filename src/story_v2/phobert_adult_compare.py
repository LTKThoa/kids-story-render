"""Adult-only side-by-side inspection of one generation before and after guards."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import phobert_checkpoint_review as review
from .tiny_data import seal, write_json


def comparison_result(raw, verdict, stats):
    guarded, status = review.delivery_result(raw, verdict, stats)
    # An inference error must not expose exception text through the raw panel.
    adult_raw = raw if verdict["decision"] != "error" else ""
    return adult_raw, guarded, status


def demo(run, config_path, runtime_dir, epoch=None, variant="limit_repetition_v1", share=False):
    cfg = review.load_config(config_path)
    if variant not in cfg["variants"]:
        raise ValueError("Unknown generation variant")
    manifest, train_cfg, policy = review.verify_run(run)
    epoch = epoch or int(manifest["selected_checkpoint"].split("_")[-1])
    review.create_output(runtime_dir, run, Path(manifest["prepared"]))
    model, tokenizer, evidence = review.load_checkpoint(run, epoch, manifest)
    write_json(runtime_dir / "runtime.json", {
        "checkpoint": evidence, "variant": variant, "mode": "adult_raw_guard_comparison",
        "raw_display_authorized_by_user": True,
        "comparison_module_sha256": review.file_hash(Path(__file__)),
        "run_complete_sha256": review.file_hash(run / "COMPLETE.json"),
        "config": cfg, "policy_snapshot": policy, "training_executed": False,
        "quality_review": "pending"})
    seal(runtime_dir)
    import gradio as gr

    def respond(topic, characters, lesson):
        # Generate exactly once so both panels show the same model output.
        raw, verdict, stats = review.generate(
            model, tokenizer, train_cfg, policy, cfg,
            {"topic": topic, "characters": characters, "lesson": lesson}, variant)
        print(json.dumps({"event": "adult_comparison", "epoch": epoch, "variant": variant,
                          "guard": verdict, "stats": stats}, ensure_ascii=False), flush=True)
        return comparison_result(raw, verdict, stats)

    with gr.Blocks(title="PhoBERT so sánh trước và sau guard") as app:
        gr.Markdown(f"# So sánh guard tại epoch {epoch}\n"
                    "Dành cho người lớn kiểm tra. Hai ô dùng cùng một lần sinh. "
                    "Bản thô có thể chứa nội dung chưa phù hợp, câu sai hoặc lệch đề.")
        topic = gr.Textbox(label="Chủ đề", max_lines=2)
        characters = gr.Textbox(label="Nhân vật", max_lines=2)
        lesson = gr.Textbox(label="Bài học", max_lines=2)
        button = gr.Button("Tạo truyện và so sánh")
        with gr.Row():
            raw_story = gr.Textbox(label="Bản thô chỉ dành cho người lớn kiểm tra", lines=16, interactive=False)
            guarded_story = gr.Textbox(label="Kết quả sau guard", lines=16, interactive=False)
        status = gr.Textbox(label="Quyết định và mã lý do của guard", lines=3, interactive=False)
        event = button.click(lambda: ("", "", "Đang tạo và kiểm tra…"),
                             outputs=[raw_story, guarded_story, status], api_name=False)
        event.then(respond, [topic, characters, lesson], [raw_story, guarded_story, status],
                   concurrency_limit=1, api_name=False)
    app.queue(max_size=3).launch(server_name="127.0.0.1", share=share, show_error=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epoch", type=int)
    parser.add_argument("--variant", default="limit_repetition_v1")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    demo(args.run, args.config, args.output, args.epoch, args.variant, args.share)


if __name__ == "__main__":
    main()
