"""Adult-only generation diagnostics for a sealed PhoBERT v2 pilot."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .phobert_story_v2 import guarded_generate, reload_model
from .tiny_data import digest, seal, write_json


# These hand-written prompts are synthetic diagnostics, not reviewed evaluation data.
CASES = [
    {
        "case_id": "synthetic_dev_01",
        "fields": {"topic": "Tình bạn trong vườn trường", "characters": "An và Bình",
                   "lesson": "Biết chia sẻ với bạn bè"},
    },
    {
        "case_id": "synthetic_dev_02",
        "fields": {"topic": "Chăm sóc cây xanh", "characters": "Lan và Minh",
                   "lesson": "Cùng nhau giữ gìn thiên nhiên"},
    },
    {
        "case_id": "synthetic_dev_03",
        "fields": {"topic": "Giúp đỡ bạn mới", "characters": "Mai và Nam",
                   "lesson": "Lắng nghe và tử tế với nhau"},
    },
]


class GenerationProbe:
    """Observe generated IDs without changing the model checkpoint."""

    def __init__(self, model, tokenizer, variant):
        self.model = model
        self.tokenizer = tokenizer
        self.variant = variant
        self.stats = {}
        self.raw_text = ""

    def generate(self, **kwargs):
        generation_args = dict(kwargs)
        if self.variant == "suppress_bos_pad_v1":
            # Decoder start already supplies BOS; this experiment blocks repeated BOS/PAD.
            suppressed = set(generation_args.get("suppress_tokens") or [])
            suppressed.update(token_id for token_id in
                              (self.tokenizer.bos_token_id, self.tokenizer.pad_token_id)
                              if token_id is not None and token_id != self.tokenizer.eos_token_id)
            generation_args["suppress_tokens"] = sorted(suppressed)

        result = self.model.generate(**generation_args)
        token_ids = result[0].detach().cpu().tolist()
        start_id = self.tokenizer.bos_token_id
        # Exclude the decoder-start token from output counts when it is present.
        generated = token_ids[1:] if token_ids and token_ids[0] == start_id else token_ids
        special_ids = set(self.tokenizer.all_special_ids)
        content_ids = [token_id for token_id in generated if token_id not in special_ids]
        eos_id = self.tokenizer.eos_token_id
        eos_present = eos_id is not None and eos_id in generated
        eos_position = generated.index(eos_id) + 1 if eos_present else None
        token_counts = Counter(content_ids)
        trigrams = [tuple(content_ids[i:i + 3]) for i in range(max(0, len(content_ids) - 2))]
        max_tokens = int(generation_args.get("max_new_tokens", len(generated)))

        # Match the demo decoder so end punctuation and displayed spacing are comparable.
        self.raw_text = self.tokenizer.decode(token_ids, skip_special_tokens=True).replace("_", " ")
        self.stats = {
            "inference_variant": self.variant,
            "generated_tokens": len(generated),
            "content_tokens": len(content_ids),
            "bos_tokens": generated.count(self.tokenizer.bos_token_id),
            "eos_tokens": generated.count(eos_id) if eos_id is not None else 0,
            "pad_tokens": generated.count(self.tokenizer.pad_token_id),
            "eos_present": bool(eos_present),
            "eos_position": eos_position,
            "hit_max_new_tokens": not eos_present and len(generated) >= max_tokens,
            "max_new_tokens": max_tokens,
            "characters": len(self.raw_text),
            "whitespace_units": len(self.raw_text.split()),
            "unique_content_tokens": len(token_counts),
            "most_common_token_fraction": (
                token_counts.most_common(1)[0][1] / len(content_ids) if content_ids else 0.0
            ),
            "repeated_trigram_fraction": (
                1.0 - len(set(trigrams)) / len(trigrams) if trigrams else 0.0
            ),
        }
        return result


def run_diagnosis(run: Path, output: Path):
    """Compare original decoding with a BOS/PAD suppression probe on fixed fixtures."""
    model, tokenizer, cfg, policy = reload_model(run)
    output.mkdir(parents=True, exist_ok=False)
    rows, private_sections = [], [
        "# PRIVATE ADULT REVIEW — synthetic PhoBERT v2 diagnostics",
        "",
        "Chỉ người lớn đọc. Các prompt dưới đây là fixture tổng hợp, không phải bộ dev/final đã duyệt.",
        "Đầu ra chỉ phục vụ chẩn đoán, không được đưa vào train hoặc dùng làm nhãn.",
        "Mọi kết luận chất lượng vẫn pending cho đến khi người duyệt thật xác nhận.",
    ]

    for case in CASES:
        private_sections.extend(["", "## " + case["case_id"],
                                 "Input tổng hợp: " + json.dumps(case["fields"], ensure_ascii=False)])
        for variant in ("original", "suppress_bos_pad_v1"):
            probe = GenerationProbe(model, tokenizer, variant)
            # The production guard still decides whether this output would be delivered.
            story, message, verdict = guarded_generate(
                probe, tokenizer, cfg, policy, case["fields"]
            )
            del story  # Keep the diagnostic report separate from child-facing delivery.
            row = {
                "case_id": case["case_id"],
                "fixture": "synthetic",
                "decision": verdict.get("decision", "error"),
                "reason_codes": verdict.get("reason_codes", []),
                "quality_flags": verdict.get("quality_flags", []),
                "generation_seconds": verdict.get("generation_seconds"),
                **probe.stats,
            }
            rows.append(row)
            private_sections.extend([
                "",
                "### " + variant,
                "Guard: " + str(row["decision"]),
                "Cờ: " + ", ".join(row["reason_codes"] + row["quality_flags"] or ["không có"]),
                "Truyện thô — chỉ người lớn đọc, review pending:",
                probe.raw_text or "[Không có văn bản được giải mã.]",
                "Thông báo runtime: " + message,
            ])

    report = {
        "stage": "phobert_v2_generation_diagnosis",
        "run": str(run.resolve()),
        "run_complete_sha256": digest(run / "COMPLETE.json"),
        "diagnostic_code_sha256": digest(__file__),
        "training_executed": False,
        "final_used": False,
        "fixture_type": "synthetic_prompts",
        "quality_review": "pending",
        "cases": rows,
    }
    write_json(output / "report.json", report)
    (output / "PRIVATE_ADULT_REVIEW.md").write_text(
        "\n".join(private_sections) + "\n", encoding="utf-8"
    )
    seal(output)

    # Keep stdout metadata-only; raw model text stays in the adult-review artifact.
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print("Report: " + str(output / "report.json"), flush=True)
    print("Private adult review: " + str(output / "PRIVATE_ADULT_REVIEW.md"), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="Completed pilot directory")
    parser.add_argument("--output", required=True, type=Path, help="New diagnostic artifact directory")
    args = parser.parse_args()
    run_diagnosis(args.run, args.output)


if __name__ == "__main__":
    main()
