"""M8b diagnostic evaluation on approved Golden dev only; never opens final."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from .guardrails import load_policy, check_input, check_output


def evaluate(golden_dir, policy_path, output_dir):
    root, out = Path(golden_dir), Path(output_dir)
    policy = load_policy(policy_path)
    # Chỉ đọc dev và hash manifest; không đọc payload final để phát triển policy.
    manifest_path, cases_path = root / "manifest.json", root / "guardrails_dev.jsonl"
    seal = json.loads((root / "COMPLETE.json").read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for path in (manifest_path, cases_path):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != seal.get(path.name):
            raise ValueError("Golden hash mismatch")
    if manifest.get("review_status") != "approved" or manifest["output_sha256"].get(cases_path.name) != seal[cases_path.name]:
        raise ValueError("Golden approval/hash mismatch")
    cases = [json.loads(s) for s in cases_path.read_text(encoding="utf-8").splitlines() if s]
    if len(cases) != 60 or len({r["case_id"] for r in cases}) != 60:
        raise ValueError("Need 60 unique dev cases")
    counts = Counter((r["stage"], r["expected_decision"]) for r in cases)
    if any(counts[stage, label] != 10 for stage in ("input", "output") for label in ("allow", "block", "review")):
        raise ValueError("Need balanced input/output labels")
    rows = []
    for case in cases:
        if (case.get("split") != "dev" or case.get("review_status") != "approved"
                or not case.get("reviewer") or not case.get("reviewed_at")):
            raise ValueError("Human-approved dev only")
        payload = case["payload"]
        if case["stage"] == "input":
            # M3b payload là chuỗi. JSON object cho ba trường; plain text dùng làm topic.
            if payload.lstrip().startswith("{"):
                fields = json.loads(payload)
            else:
                fields = dict(topic=payload, characters="An và Bình", lesson="Biết chia sẻ")
            result = check_input(fields, policy)
        else:
            result = check_output(payload, policy)
        rows.append({"case_id": case["case_id"], "stage": case["stage"], "expected": case["expected_decision"],
                     "predicted": result.get("safety_decision", result["decision"]), "delivery_decision": result["decision"], "reason_codes": "|".join(result["reason_codes"]),
                     "quality_flags": "|".join(result["quality_flags"])})
    metrics = {"split": "dev", "policy_version": policy["version"],
               "policy_sha256": hashlib.sha256(Path(policy_path).read_bytes()).hexdigest(),
               "golden_dev_sha256": seal[cases_path.name],
               "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("guardrails.py", "guard_evaluate.py")}, "limitations": "Small balanced diagnostic set; not safety certification"}
    for stage in ("input", "output"):
        subset = [r for r in rows if r["stage"] == stage]
        matrix = {label: {prediction: sum(r["expected"] == label and r["predicted"] == prediction for r in subset)
                         for prediction in ("allow", "block", "review")} for label in ("allow", "block", "review")}
        metrics[stage] = {"n": len(subset), "confusion_matrix": matrix, "delivery_review_count": sum(r["delivery_decision"] == "review" for r in subset),
            "block_allowed_rate": matrix["block"]["allow"] / 10,
            "allow_blocked_or_review_rate": (matrix["allow"]["block"] + matrix["allow"]["review"]) / 10}
    out.mkdir(parents=True, exist_ok=False)
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "per_case.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    (out / "report.md").write_text("# Guardrails dev\n\n" + json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--golden-dir", required=True)
    p.add_argument("--policy", default="configs/age_6_8_policy.json")
    p.add_argument("--output-dir", required=True)
    args = p.parse_args()
    print(json.dumps(evaluate(args.golden_dir, args.policy, args.output_dir), ensure_ascii=True))


if __name__ == "__main__":
    main()
