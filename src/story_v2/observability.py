"""M8c local technical logs and opt-in feedback; no external services."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone, timedelta
import json
import threading
from pathlib import Path
from .guardrails import pii_flags

TECH_FIELDS = {"request_id", "model", "artifact_version", "prompt_version", "policy_version", "status",
               "input_decision", "output_decision", "reason_codes", "quality_flags", "error_code",
               "input_guard_seconds", "cold_load_seconds", "generation_seconds", "output_guard_seconds",
               "total_seconds", "queue_seconds", "input_tokens", "output_tokens", "finish_reason", "peak_vram_bytes"}
REASONS = {"tiếng Việt", "sai yêu cầu", "khó hiểu", "chưa phù hợp tuổi", "khác"}


class LocalStore:
    def __init__(self, directory, retention_days=30):
        if retention_days <= 0:
            raise ValueError("retention_days must be positive")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days
        self.lock = threading.Lock()
        self.purge()

    def purge(self, now=None):
        # Xóa toàn bộ file ngày hết hạn, kể cả nội dung đã opt-in; không đọc payload vào log.
        now = now or datetime.now(timezone.utc)
        with self.lock:
            for path in self.directory.glob("*-????-??-??.jsonl"):
                try:
                    day = datetime.strptime(path.stem[-10:], "%Y-%m-%d").replace(tzinfo=timezone.utc)
                except ValueError:
                    continue
                if now - day >= timedelta(days=self.retention_days):
                    path.unlink()

    def _append(self, kind, row):
        self.purge()
        now = datetime.now(timezone.utc)
        path = self.directory / (kind + "-" + now.strftime("%Y-%m-%d") + ".jsonl")
        with self.lock, path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({**row, "created_at": now.isoformat()}, ensure_ascii=False) + "\n")

    def technical(self, row):
        # Allowlist thay vì lọc vài từ khóa: raw text/exception/stack không thể lọt qua.
        self._append("requests", {k: v for k, v in row.items() if k in TECH_FIELDS})

    def feedback(self, receipt, vote, reason, comment="", consent=False):
        if not receipt or receipt.get("status") != "allowed":
            raise ValueError("feedback_requires_allowed_request")
        if type(consent) is not bool or vote not in ("like", "dislike") or reason not in REASONS:
            raise ValueError("invalid_feedback")
        if not isinstance(comment, str) or len(comment) > 1000:
            raise ValueError("invalid_comment")
        row = {"request_id": receipt["request_id"], "vote": vote, "reason": reason,
               "consent": bool(consent), "review_status": "pending"}
        if consent:
            content = {"input": receipt["fields"], "output": receipt["text"], "comment": comment}
            if pii_flags(json.dumps(content, ensure_ascii=False)):
                # Không lưu payload nghi PII; nhãn phản hồi vẫn được ghi riêng.
                row["content_status"] = "withheld_possible_pii"
            else:
                row.update(content=content, content_status="pending_human_review")
        self._append("feedback", row)
        return row.get("content_status", "labels_only")

    def summary(self):
        self.purge()
        requests, feedback = [], []
        with self.lock:
            for kind, target in (("requests", requests), ("feedback", feedback)):
                for path in self.directory.glob(kind + "-*.jsonl"):
                    target.extend(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
        latencies = sorted(r["total_seconds"] for r in requests if "total_seconds" in r)
        import math
        import statistics
        return {"requests": len(requests), "statuses": dict(Counter(r.get("status") for r in requests)),
                "feedback": len(feedback), "median_seconds": statistics.median(latencies) if latencies else None,
                "p95_seconds": latencies[max(0, math.ceil(len(latencies)*.95)-1)] if latencies else None,
                "errors": sum(r.get("status") == "error" for r in requests),
                "input_decisions": dict(Counter(r.get("input_decision", "not_checked") for r in requests)),
                "output_decisions": dict(Counter(r.get("output_decision", "not_checked") for r in requests)),
                "quality_drift": "not_inferred_from_feedback"}


    def export_pending(self, output):
        """Export labels to a new review file; content remains in the private opt-in store."""
        import csv
        self.purge()
        with self.lock:
            rows = [json.loads(line) for path in self.directory.glob("feedback-*.jsonl")
                    for line in path.read_text(encoding="utf-8").splitlines() if line]
        fields = ["request_id", "vote", "reason", "consent", "content_status", "created_at", "review_status", "decision_reason"]
        with Path(output).open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "review_status": "pending", "decision_reason": ""})
        return len(rows)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("summary", "export-pending", "purge"))
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--retention-days", type=int, default=30)
    parser.add_argument("--output")
    args = parser.parse_args()
    store = LocalStore(args.log_dir, args.retention_days)
    if args.command == "export-pending":
        if not args.output:
            parser.error("--output required")
        print(store.export_pending(args.output))
    elif args.command == "summary":
        print(json.dumps(store.summary(), ensure_ascii=True))
    else:
        store.purge()


if __name__ == "__main__":
    main()
