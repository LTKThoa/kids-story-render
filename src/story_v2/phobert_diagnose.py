"""Fixed dev probes for adult-only inspection; never trains or edits a checkpoint."""
import argparse
from collections import Counter
import json
from pathlib import Path

from .guardrails import check_input, check_output
from .phobert_story import reload_model, source_text, segment
from .phobert_demo_debug import GenerationProbe
from .tiny_data import digest, seal, write_json


CASES = [
    {"topic": "Tình bạn", "characters": "An và Bình", "lesson": "Biết chia sẻ đồ chơi"},
    {"topic": "Giúp đỡ gia đình", "characters": "Bé Lan và mẹ", "lesson": "Tự giác giúp mẹ việc nhỏ"},
    {"topic": "Bảo vệ thiên nhiên", "characters": "Thỏ Nâu và Sóc", "lesson": "Không vứt rác trong rừng"},
]


def summary(ids, text, eos):
    words = text.split()
    triples = list(zip(words, words[1:], words[2:]))
    return {"generated_tokens": len(ids), "eos_present": eos in ids,
            "characters": len(text), "whitespace_units": len(words),
            "unique_tokens": len(set(ids)),
            "most_common_token_count": Counter(ids).most_common(1)[0][1] if ids else 0,
            "repeated_trigram_fraction": 1-len(set(triples))/len(triples) if triples else 0}


def run(run_dir, output):
    output.mkdir(parents=True, exist_ok=False)
    model, tokenizer, cfg, policy = reload_model(run_dir)
    import torch
    records, private = [], ["# Chẩn đoán PhoBERT — chỉ người lớn đọc\n",
        "Output thô chưa được duyệt; có thể lặp hoặc không phù hợp. Không dùng làm truyện demo, dữ liệu train hay điểm chất lượng.\n"]
    for index, fields in enumerate(CASES, 1):
        assert check_input(fields, policy)["decision"] == "allow"
        encoded = tokenizer(segment(source_text(fields, 150)), truncation=False, return_tensors="pt")
        if encoded["input_ids"].shape[1] > cfg["source_max_tokens"]:
            raise ValueError("Fixed probe exceeds source context")
        for suppress in (False, True):
            probe = GenerationProbe(model, tokenizer, suppress_special_loop=suppress)
            with torch.inference_mode():
                result = probe.generate(**{k: v.to("cuda") for k, v in encoded.items()}, **cfg["generation"])
            ids = result[0].tolist()[1:]
            text = tokenizer.decode(result[0].tolist(), skip_special_tokens=True).replace("_", " ")
            stats = summary(ids, text, tokenizer.eos_token_id)
            verdict = check_output(text, policy, truncated=not stats["eos_present"])
            row = {"case_id": f"fixed_dev_{index}", **probe.stats, **stats, "guard": verdict,
                   "review_status": "pending", "generation": cfg["generation"]}
            records.append(row)
            # Only this explicit diagnostic artifact contains raw output, never the demo logs.
            private += [f"\n## fixed_dev_{index} / {row['inference_variant']}\n",
                        "Input: " + json.dumps(fields, ensure_ascii=False) + "\n",
                        "Kết quả guard: " + json.dumps(verdict, ensure_ascii=False) + "\n",
                        "Output thô:\n\n" + (text or "[VĂN BẢN RỖNG]") + "\n"]
            print(json.dumps(row, ensure_ascii=False), flush=True)
    write_json(output / "report.json", {"stage": "phobert_dev_diagnosis", "training_executed": False,
        "run_complete_sha256": digest(run_dir / "COMPLETE.json"), "cases": records,
        "quality_review": "pending", "diagnostic_code_sha256": digest(__file__)})
    (output / "PRIVATE_ADULT_REVIEW.md").write_text("\n".join(private), encoding="utf-8")
    seal(output)
    print("Báo cáo kỹ thuật: " + str(output / "report.json"), flush=True)
    print("Bản thô chỉ dành người lớn: " + str(output / "PRIVATE_ADULT_REVIEW.md"), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(Path(args.run), Path(args.output))


if __name__ == "__main__":
    main()
