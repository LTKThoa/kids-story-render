"""Guarded PhoBERT demo with delivery diagnostics; does not alter sealed training code."""
import argparse
import json
from pathlib import Path

from .phobert_story import guarded_generate, read_json, reload_model


class GenerationProbe:
    def __init__(self, model, tokenizer, suppress_special_loop=True):
        self.model, self.tokenizer = model, tokenizer
        self.suppress_special_loop = suppress_special_loop
        self.stats = {}

    def generate(self, **kwargs):
        if self.suppress_special_loop:
            # Inference experiment: BOS is already supplied as decoder_start_token_id.
            # Suppress repeated BOS/PAD, but preserve EOS so the model can end normally.
            forbidden = set(kwargs.get("suppress_tokens") or [])
            forbidden.update(i for i in (self.tokenizer.bos_token_id, self.tokenizer.pad_token_id)
                             if i is not None and i != self.tokenizer.eos_token_id)
            kwargs["suppress_tokens"] = sorted(forbidden)
        result = self.model.generate(**kwargs)
        ids = result[0].tolist()[1:]  # Exclude the decoder start token.
        specials = set(self.tokenizer.all_special_ids)
        self.stats = {
            "inference_variant": "suppress_bos_pad_v1" if self.suppress_special_loop else "original",
            "generated_tokens": len(ids),
            "non_special_tokens": sum(i not in specials for i in ids),
            "bos_tokens": ids.count(self.tokenizer.bos_token_id),
            "eos_tokens": ids.count(self.tokenizer.eos_token_id),
            "pad_tokens": ids.count(self.tokenizer.pad_token_id),
        }
        return result


def describe(message, verdict, stats):
    if verdict.get("decision") == "allow":
        return message
    reasons = verdict.get("reason_codes", []) + verdict.get("quality_flags", [])
    if "empty_output" in reasons:
        message = "Model đã chạy nhưng văn bản giải mã rỗng; chưa tạo được truyện."
    detail = "Trạng thái: " + verdict.get("decision", "error")
    if reasons:
        detail += ". Mã: " + ", ".join(reasons)
    if stats:
        detail += (f". Token sinh: {stats['generated_tokens']}; token nội dung: "
                   f"{stats['non_special_tokens']}; BOS: {stats['bos_tokens']}; EOS: {stats['eos_tokens']}.")
    return message + " " + detail


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--run", required=True)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--original-generation", action="store_true", help="Reproduce the sealed generation settings without the BOS/PAD suppression experiment")
    args = parser.parse_args()
    run = Path(args.run)
    if read_json(run / "manifest.json").get("mode") != "pilot":
        raise ValueError("Requires a completed pilot")
    model, tokenizer, cfg, policy = reload_model(run)
    probe = GenerationProbe(model, tokenizer, suppress_special_loop=not args.original_generation)
    print(json.dumps({"inference_variant": "original" if args.original_generation else "suppress_bos_pad_v1",
                      "checkpoint": str(run), "training_executed": False}), flush=True)
    import gradio as gr

    def respond(topic, characters, lesson):
        probe.stats = {}
        story, message, verdict = guarded_generate(probe, tokenizer, cfg, policy,
            {"topic": topic, "characters": characters, "lesson": lesson})
        # Metadata only: no input, token IDs, raw story or exception payload in logs.
        print(json.dumps({"event": "phobert_delivery", "decision": verdict.get("decision"),
            "reason_codes": verdict.get("reason_codes", []),
            "quality_flags": verdict.get("quality_flags", []), **probe.stats}), flush=True)
        return story, describe(message, verdict, probe.stats)

    with gr.Blocks(title="PhoBERT fine-tuned — pilot") as app:
        gr.Markdown("# PhoBERT encoder–decoder fine-tuned\nNgười lớn cần đọc trước; guard có thể bỏ sót hoặc chặn nhầm.")
        topic = gr.Textbox(label="Chủ đề")
        characters = gr.Textbox(label="Nhân vật")
        lesson = gr.Textbox(label="Bài học")
        button = gr.Button("Tạo truyện")
        story = gr.Textbox(label="Truyện đã qua guard", lines=16)
        status = gr.Textbox(label="Thông báo và chẩn đoán", lines=3)
        event = button.click(lambda: ("", "Đang tạo và kiểm tra…"), outputs=[story, status], api_name=False)
        event.then(respond, [topic, characters, lesson], [story, status], concurrency_limit=1, api_name=False)
    app.queue(max_size=3).launch(server_name="127.0.0.1", share=args.share, show_error=False)


if __name__ == "__main__":
    main()
