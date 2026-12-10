"""Collect existing dev reports for notebook 24 without loading model weights."""
import csv
import json
from pathlib import Path


def load_comparison(root, m7_run, qwen_session, phobert_audit):
    runs = Path(root) / "runs"
    chart = json.loads((runs / m7_run / "chart_data.json").read_text(encoding="utf-8"))
    ranking = sorted(
        ({"Model M7": name, "Số truyện": row["n"], "Điểm AI": row["mean_quality"],
          **row["dimensions"]} for name, row in chart["models"].items()),
        key=lambda row: row["Điểm AI"], reverse=True)
    session = runs / qwen_session
    if not session.is_dir():
        raise FileNotFoundError(session)
    reports = []
    stories = {}
    for path in sorted(session.glob("**/summary.csv")):
        parent = path.parent
        if not (parent / "COMPLETE.json").is_file():
            continue
        if parent.parent == session and parent.name.startswith("comparison_"):
            version = "V1"
        elif parent.name == "comparison" and parent.parent.name.startswith("prompt_"):
            version = parent.parent.name.split("_")[1].upper()
        else:
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            pairs = list(csv.DictReader(handle))
        if not pairs or len({r["case_id"] for r in pairs}) != len(pairs):
            raise ValueError(f"Báo cáo thiếu hoặc trùng đề: {path}")
        run = str(parent.relative_to(session))
        for branch in ("Base", "SFT"):
            reports.append({"Prompt": version, "Run": run, "Model": branch, "Số đề": len(pairs),
                            "Guard allow": sum(r[branch + "_guard"] == "allow" for r in pairs)})
        stories[run] = parent / "PRIVATE_COMPARISON.md"
    with (runs / phobert_audit / "audit/summary.csv").open(encoding="utf-8-sig", newline="") as handle:
        diagnostics = list(csv.DictReader(handle))
    return ranking, chart["epochs"], reports, stories, diagnostics
