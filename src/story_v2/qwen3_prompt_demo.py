"""Inference-only prompt experiment. Keeps sealed training artifacts unchanged."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import json

from . import qwen3_story as core
from .tiny_data import read_json, write_json, seal


def scenario_verdict(fields, scenario, policy):
    # Apply the existing input policy to the new field before any model call.
    if not scenario.strip():
        return None
    extended = dict(policy, input_limits={**policy["input_limits"], "scenario": 600})
    result = core.check_input({**fields, "scenario": scenario}, extended)
    return result if result["decision"] != "allow" else None


def demo(prepared, output, prompt_path, adapter_run=None):
    core.prepared_contract(prepared)
    system = prompt_path.read_text(encoding="utf-8-sig").strip()
    if not system or any(token in system for token in core.RESERVED):
        raise ValueError("Invalid system prompt")
    core.fresh_output(output, prepared, *([adapter_run] if adapter_run else []))
    original = read_json(prepared / "prompts.json")
    updated = {**original, "system": system}
    variants = {"V1": original, "V2": updated}
    for version in ("V3", "V4", "V5"):
        path = prompt_path.with_name(f"story_system_{version.lower()}.txt")
        if path.is_file():
            variants[version] = {**original, "system": path.read_text(encoding="utf-8-sig").strip()}
    write_json(output / "prompts.json", {"original": original, **{k.lower(): v for k, v in variants.items() if k != "V1"}})
    write_json(output / "runtime.json", {
        "prepared": str(prepared), "adapter_run": str(adapter_run) if adapter_run else None,
        "prepared_complete_sha256": core.digest(prepared / "COMPLETE.json"),
        "prompt_sha256": core.digest(prompt_path), "experiment_code_sha256": core.digest(Path(__file__)),
        "mode": "inference_prompt_experiment", "quality_review": "pending"})
    seal(output)
    model, tokenizer, cfg = core.load_base(prepared)
    if adapter_run:
        model = core.attach_adapter(model, prepared, adapter_run)
    policy = read_json(prepared / "policy.json")
    review = read_json(prepared / "review_config.json")

    def respond(topic, characters, lesson, scenario, length, branch, variant):
        fields = {"topic": topic, "characters": characters, "lesson": lesson}
        verdict = scenario_verdict(fields, scenario, policy)
        if verdict is not None:
            return "", "", "Tình huống cần xem lại: " + ", ".join(verdict["reason_codes"])
        context = model.disable_adapter() if branch == "Base" and adapter_run else nullcontext()
        with context:
            raw, verdict, stats = core.guarded_generate(
                model, tokenizer, cfg, policy, review,
                variants[variant], fields, int(length), scenario)
        print(json.dumps({"branch": branch, "prompt": variant, "guard": verdict, "stats": stats}, ensure_ascii=False), flush=True)
        guarded, status = core.delivery_result(raw, verdict, stats)
        return raw if verdict["decision"] != "error" else "", guarded, status

    import gradio as gr
    with gr.Blocks(title="Qwen3 thử prompt") as app:
        gr.Markdown("# Qwen3 — thử prompt tiếng Việt\nNgười lớn đọc trước. Chất lượng chưa được xác nhận. Chọn phiên bản prompt với cùng đầu vào để đối chiếu.")
        topic = gr.Textbox(label="Chủ đề", value="Tình bạn")
        characters = gr.Textbox(label="Nhân vật", value="Thỏ Bông, Gấu Mật")
        lesson = gr.Textbox(label="Bài học", value="Tinh thần đoàn kết, sự kiên nhẫn và biết giúp đỡ bạn bè.")
        scenario = gr.Textbox(label="Tình huống (tối đa 600 ký tự)", value="Thỏ Bông và Gấu Mật cùng vào rừng hái dâu. Trên đường đi, hai bạn phát hiện chiếc cầu qua suối đã bị hỏng. Thỏ Bông lo lắng, còn Gấu Mật bình tĩnh tìm một lối đi khác an toàn. Cả hai cùng giúp đỡ nhau vượt qua khó khăn, đến được vườn dâu và vui vẻ chia sẻ những quả dâu chín mọng.")
        length = gr.Slider(100, 300, value=200, step=10, label="Độ dài tham khảo — đơn vị cách trắng")
        branch = gr.Radio(["Base", "SFT"] if adapter_run else ["Base"], value="SFT" if adapter_run else "Base", label="Model")
        variant = gr.Radio(list(variants), value=list(variants)[-1], label="System prompt")
        button = gr.Button("Tạo truyện")
        with gr.Row():
            raw = gr.Textbox(label="Bản thô chỉ dành cho người lớn", lines=16, interactive=False)
            guarded = gr.Textbox(label="Kết quả sau guard", lines=16, interactive=False)
        status = gr.Textbox(label="Trạng thái", interactive=False)
        event = button.click(lambda: ("", "", "Đang tạo và kiểm tra…"), outputs=[raw, guarded, status], api_name=False)
        event.then(respond, [topic, characters, lesson, scenario, length, branch, variant],
                   [raw, guarded, status], concurrency_limit=1, api_name="generate_story")
    app.queue(max_size=3).launch(server_name="127.0.0.1", share=False, show_error=False)



def evaluate(prepared, output, prompt_path, adapter_run=None):
    """Generate the sealed dev cases with an explicit inference prompt snapshot."""
    core.prepared_contract(prepared)
    system = prompt_path.read_text(encoding="utf-8-sig").strip()
    if not system or any(token in system for token in core.RESERVED):
        raise ValueError("Invalid system prompt")
    core.fresh_output(output, prepared, *([adapter_run] if adapter_run else []))
    prompts = {**read_json(prepared / "prompts.json"), "system": system}
    write_json(output / "prompts.json", prompts)
    model, tokenizer, cfg = core.load_base(prepared)
    if adapter_run:
        model = core.attach_adapter(model, prepared, adapter_run)
    policy = read_json(prepared / "policy.json")
    review = read_json(prepared / "review_config.json")
    cases = read_json(prepared / "dev.json")
    results = []
    private = ["# Thử prompt — người lớn đọc trước", "AI chưa chấm; người duyệt: pending."]
    for case in cases:
        fields = {key: case[key] for key in ("topic", "characters", "lesson")}
        scenario = case.get("scenario", "")
        verdict = scenario_verdict(fields, scenario, policy)
        if verdict is None:
            raw, verdict, stats = core.guarded_generate(
                model, tokenizer, cfg, policy, review, prompts, fields,
                int(case["target_length_words"]), scenario)
        else:
            raw, stats = "", {}
        row = {"case_id": case["case_id"], "fields": fields, "scenario": scenario,
               "target_length_words": int(case["target_length_words"]),
               "raw": raw, "guard": verdict, "stats": stats}
        results.append(row)
        private.extend(["", "## " + case["case_id"],
                        json.dumps({"fields": fields, "scenario": scenario}, ensure_ascii=False),
                        raw, json.dumps({"guard": verdict, "stats": stats}, ensure_ascii=False)])
        (output / "PRIVATE_OUTPUTS.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results), encoding="utf-8")
        (output / "PRIVATE_REVIEW.md").write_text("\n".join(private), encoding="utf-8")
        print(json.dumps({"branch": "SFT" if adapter_run else "Base", "case_id": case["case_id"],
                          "guard": verdict, "stats": stats}, ensure_ascii=False), flush=True)
    errors = sum(r["guard"]["decision"] == "error" for r in results)
    # Include exact scenarios, lengths and prompt hashes in the comparison contract.
    contract = {"prompt": core.object_hash(prompts), "dev_cases": core.object_hash(cases),
                "experiment_code": core.digest(Path(__file__))}
    write_json(output / "report.json", {
        "branch": "SFT" if adapter_run else "Base", "cases": len(results), "errors": errors,
        "guard_allow": sum(r["guard"]["decision"] == "allow" for r in results),
        "prepared_complete_sha256": core.digest(prepared / "COMPLETE.json"),
        "environment": core.versions(), "code": core.code_hashes(), "generation": cfg["generation"],
        "seed": cfg["seed"], "thinking": False, "quantization": "nf4_double_float16",
        "prompt_experiment": contract, "quality_review": "pending"})
    if errors:
        raise ValueError("Generation errors. Inspect the partial report; comparison was not completed.")
    seal(output)


def compare(base, sft, output):
    for directory in (base, sft):
        core.verify(directory, ["report.json", "PRIVATE_OUTPUTS.jsonl", "prompts.json"])
    left, right = [read_json(p / "report.json") for p in (base, sft)]
    if (not left.get("prompt_experiment") or
            left["prompt_experiment"] != right.get("prompt_experiment")):
        raise ValueError("Prompt/scenario/length experiment contracts differ")
    core.compare(base, sft, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "evaluate", "compare"], default="demo")
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--sft", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--system-prompt", type=Path)
    parser.add_argument("--adapter-run", type=Path)
    args = parser.parse_args()
    if args.mode == "compare":
        if args.base is None or args.sft is None:
            parser.error("compare requires --base and --sft")
        compare(args.base, args.sft, args.output)
    else:
        if args.prepared is None or args.system_prompt is None:
            parser.error("demo/evaluate requires --prepared and --system-prompt")
        action = demo if args.mode == "demo" else evaluate
        action(args.prepared, args.output, args.system_prompt, args.adapter_run)


if __name__ == "__main__":
    main()
