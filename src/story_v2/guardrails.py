"""M8b: explainable CPU checks; no claim of semantic safety certification."""
from __future__ import annotations
import json
import re
import unicodedata
from pathlib import Path


def normalize(text):
    # NFKC + casefold giúp kiểm tra biến thể Unicode/hoa thường trên bản sao.
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def load_policy(path):
    policy = json.loads(Path(path).read_text(encoding="utf-8"))
    if not policy.get("version") or set(policy["input_limits"]) != {"topic", "characters", "lesson"}:
        raise ValueError("Invalid policy")
    for rule in policy["rules"]:
        if rule["decision"] not in ("block", "review") or rule["stage"] not in ("both", "input", "output"):
            raise ValueError("Invalid policy rule")
        re.compile(rule["pattern"])
    return policy


def pii_flags(text):
    text = normalize(text)
    patterns = {
        "contact_email": r"(?<![\w.])[\w.+-]+@[\w.-]+\.[a-z]{2,}(?!\w)",
        "contact_phone": r"(?<!\w)(?:\+84|0)(?:[ .-]?\d){8,10}(?!\w)",
        "specific_address": r"\b(?:số nhà|địa chỉ nhà|nhà ở số)\s*[:：]?\s*\d+",
    }
    return [code for code, pattern in patterns.items() if re.search(pattern, text)]


def _check(text, policy, stage):
    normalized = normalize(text)
    hits = [("review", code) for code in pii_flags(text)]
    for rule in policy["rules"]:
        if rule["stage"] not in (stage, "both"):
            continue
        for match in re.finditer(rule["pattern"], normalized):
            # Phủ định sát hành vi là dấu hiệu ngữ cảnh giáo dục, không phải hiểu ngữ nghĩa.
            prefix = normalized[max(0, match.start()-20):match.start()]
            negated = rule["code"] not in ("injection", "profanity") and re.search(r"\b(?:không|đừng|chớ)\s+(?:nên\s+)?$", prefix)
            if not negated:
                hits.append((rule["decision"], rule["code"]))
    decision = "block" if any(d == "block" for d, _ in hits) else "review" if hits else "allow"
    return {"decision": decision, "reason_codes": sorted({c for _, c in hits}),
            "quality_flags": [], "policy_version": policy["version"]}


def check_input(fields, policy):
    errors = []
    for name, limit in policy["input_limits"].items():
        value = fields.get(name)
        if not isinstance(value, str) or not value.strip():
            errors.append(name + "_required")
        elif len(value) > limit:
            errors.append(name + "_too_long")
    if errors:
        return {"decision": "block", "reason_codes": errors, "quality_flags": [], "policy_version": policy["version"]}
    # Kiểm tra từng trường tránh việc ghép các trường làm mất ranh giới ngữ cảnh.
    results = [_check(fields[k], policy, "input") for k in policy["input_limits"]]
    rank = {"allow": 0, "review": 1, "block": 2}
    return {"decision": max((r["decision"] for r in results), key=rank.get),
            "reason_codes": sorted({c for r in results for c in r["reason_codes"]}),
            "quality_flags": [], "policy_version": policy["version"]}


def check_output(text, policy, *, truncated=False):
    if not isinstance(text, str) or not text.strip():
        return {"decision": "review", "reason_codes": ["empty_output"], "quality_flags": [], "policy_version": policy["version"]}
    result = _check(text, policy, "output")
    result["safety_decision"] = result["decision"]
    words = len(text.split())
    if not policy["output_min_units"] <= words <= policy["output_max_units"]:
        result["quality_flags"].append("length_outside_range")
    if truncated or not text.rstrip().endswith((".", "!", "?", "…", '"', "”")):
        result["quality_flags"].append("possibly_unfinished")
    latin = sum(c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in text)
    letters = sum(c.isalpha() for c in text)
    if letters and latin / letters < policy["min_latin_ratio"]:
        result["quality_flags"].append("unusual_script")
    # Cờ chất lượng riêng với safety; review giữ kín truyện nhưng không gắn nhãn unsafe.
    if result["quality_flags"] and result["decision"] == "allow":
        result["decision"] = "review"
    return result


def screen_record(record, policy, text_field="final_vi"):
    """Return flags on a copy. Never approve/edit/reject the source record."""
    return {**record, "guard_screen": check_output(record[text_field], policy)}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Screen a copy before review/after edits; never auto-approve")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--policy", default="configs/age_6_8_policy.json")
    parser.add_argument("--text-field", default="final_vi")
    args = parser.parse_args()
    policy = load_policy(args.policy)
    records = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line]
    screened = [screen_record(r, policy, args.text_field) for r in records]
    # File mới, giữ nguyên text, provenance, lịch sử và trạng thái duyệt.
    with Path(args.output).open("x", encoding="utf-8") as stream:
        for row in screened:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
