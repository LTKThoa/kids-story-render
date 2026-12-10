# Báo cáo M2: vẽ từ artifact hiện có; phân biệt gợi ý AI với quyết định người duyệt.
"""Generate reproducible charts and a Markdown report from reviewed M2 artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"JSONL row {line_number} must be an object: {path}")
            rows.append(value)
    return rows


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_csv(path: Path | None) -> list[dict[str, str]]:
    if path is None:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _count_status(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts = Counter(str(row.get(key) or "missing") for row in rows)
    return dict(sorted(counts.items()))


def _has_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, dict)):
        return bool(value)
    return value is not None


def _clean_label(value: Any) -> str | None:
    if isinstance(value, str):
        text = re.sub(r"\s+", " ", value).strip()
        return text or None
    return None


def _mapping_pairs(raw: str | None) -> list[tuple[str, str]]:
    if not raw or not raw.strip():
        return []
    try:
        mapping = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return []
    if not isinstance(mapping, dict):
        return []
    pairs = []
    for source, target in mapping.items():
        source_name = _clean_label(source)
        if isinstance(target, dict):
            target_name = _clean_label(target.get("suggested_vi") or target.get("final_vi") or target.get("name_vi"))
        else:
            target_name = _clean_label(target)
        if source_name and target_name:
            pairs.append((source_name, target_name))
    return pairs


def _csv_summaries(sample_names_csv: Path | None, confirmation_names_csv: Path | None,
                   draft_names_csv: Path | None) -> tuple[dict[str, Any], Counter[tuple[str, str]], Counter[str]]:
    sample_rows = read_csv(sample_names_csv)
    confirmation_rows = read_csv(confirmation_names_csv)
    draft_rows = read_csv(draft_names_csv)
    decisions = Counter()
    mappings: Counter[tuple[str, str]] = Counter()
    suggestion_status = Counter()
    for rows, decision_key in ((sample_rows, "decision"), (draft_rows, "decision")):
        for row in rows:
            decision = _clean_label(row.get(decision_key)) or "not_recorded"
            decisions[decision] += 1
            for column in ("ai_name_mapping", "ai_role_mapping"):
                mappings.update(_mapping_pairs(row.get(column)))
            status = _clean_label(row.get("ai_name_suggestion_status") or row.get("ai_name_suggestion_status"))
            if status:
                suggestion_status[status] += 1
    confirmation_counts = Counter(_clean_label(row.get("decision")) or "not_recorded"
                                  for row in confirmation_rows)
    return ({
        "name_confirmation_records": len(confirmation_rows),
        "name_confirmation_counts": dict(sorted(confirmation_counts.items())),
        "name_draft_records": len(sample_rows) + len(draft_rows),
        "name_draft_decision_counts": dict(sorted(decisions.items())),
        "name_suggestion_status_counts": dict(sorted(suggestion_status.items())),
    }, mappings, suggestion_status)


# Tổng hợp số lượng thực từ snapshot, screening và audit; không suy ra chất lượng chỉ từ trạng thái approved.
def build_summary(round7_path: Path, screen_report_path: Path, audit_report_path: Path,
                  sample_names_csv: Path | None = None, confirmation_names_csv: Path | None = None,
                  draft_names_csv: Path | None = None) -> dict[str, Any]:
    """Aggregate descriptive counts; AI suggestions are kept separate from human decisions."""
    rows = read_jsonl(round7_path)
    screen = read_json(screen_report_path)
    audit = read_json(audit_report_path)
    story_counts = _count_status(rows, "review_status")
    metadata_counts = _count_status(rows, "metadata_review_status")
    coverage = {field: sum(_has_value((row.get("metadata") or {}).get(field))
                           for row in rows if isinstance(row.get("metadata"), dict))
                for field in ("topic", "characters", "lesson")}
    approved = [row for row in rows if row.get("metadata_review_status") == "approved"]
    topic_counts: Counter[str] = Counter()
    character_counts: Counter[str] = Counter()
    lesson_counts: Counter[str] = Counter()
    topic_counts_all: Counter[str] = Counter()
    character_counts_all: Counter[str] = Counter()
    lesson_counts_all: Counter[str] = Counter()
    lengths = []
    length_bins_by_status: dict[str, Counter[str]] = {}
    numeric_rows = []
    for row in rows:
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        text = row.get("processed_text")
        text = text if isinstance(text, str) else ""
        units = len(text.split())
        status = _clean_label(row.get("metadata_review_status")) or "missing"
        bins = length_bins_by_status.setdefault(status, Counter())
        bin_name = ("under_80" if units < 80 else "80_to_200" if units <= 200 else
                    "201_to_400" if units <= 400 else "401_to_600" if units <= 600 else "over_600")
        bins[bin_name] += 1
        topic_all = _clean_label(metadata.get("topic"))
        if topic_all:
            topic_counts_all[topic_all] += 1
        chars = metadata.get("characters", [])
        character_count = len(chars) if isinstance(chars, list) else 0
        if isinstance(chars, list):
            character_counts_all.update(label for item in chars if (label := _clean_label(item)))
        lesson_all = _clean_label(metadata.get("lesson"))
        if lesson_all:
            lesson_counts_all[lesson_all] += 1
        numeric_rows.append({
            "Độ dài ký tự": len(text),
            "Cụm cách trắng": units,
            "Số câu (xấp xỉ)": len(re.findall(r"[.!?…]+(?=\s|$)", text)),
            "Số đoạn": len([part for part in re.split(r"\n\s*\n", text.strip()) if part.strip()]),
            "Số nhân vật metadata": character_count,
        })
    for row in approved:
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        topic = _clean_label(metadata.get("topic"))
        if topic:
            topic_counts[topic] += 1
        characters = metadata.get("characters", [])
        if isinstance(characters, list):
            character_counts.update(label for item in characters if (label := _clean_label(item)))
        lesson = _clean_label(metadata.get("lesson"))
        if lesson:
            lesson_counts[lesson] += 1
        text = row.get("processed_text")
        if isinstance(text, str):
            lengths.append(len(text.split()))
    matrix_topics = [label for label, _ in topic_counts_all.most_common(10)]
    matrix_characters = [label for label, _ in character_counts_all.most_common(12)]
    topic_character_counts = {topic: Counter() for topic in matrix_topics}
    for row in rows:
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        topic = _clean_label(metadata.get("topic"))
        characters = metadata.get("characters", [])
        if topic in topic_character_counts and isinstance(characters, list):
            topic_character_counts[topic].update(
                label for item in characters if (label := _clean_label(item)) in matrix_characters)
    topic_character_matrix = [[topic_character_counts[topic].get(character, 0)
                                for character in matrix_characters] for topic in matrix_topics]
    numeric_labels = list(numeric_rows[0]) if numeric_rows else []

    def pearson(left: str, right: str) -> float | None:
        pairs = [(float(item[left]), float(item[right])) for item in numeric_rows]
        if len(pairs) < 2:
            return None
        xs, ys = zip(*pairs)
        x_mean, y_mean = sum(xs) / len(xs), sum(ys) / len(ys)
        x_var = sum((x - x_mean) ** 2 for x in xs)
        y_var = sum((y - y_mean) ** 2 for y in ys)
        if x_var == 0 or y_var == 0:
            return None
        return round(sum((x - x_mean) * (y - y_mean) for x, y in pairs) / (x_var * y_var) ** 0.5, 3)

    correlation_matrix = [[1.0 if left == right and len(numeric_rows) > 1 else pearson(left, right)
                           for right in numeric_labels] for left in numeric_labels]
    csv_summary, mappings, _ = _csv_summaries(sample_names_csv, confirmation_names_csv, draft_names_csv)
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {"round7_jsonl": str(round7_path), "screen_report_json": str(screen_report_path),
                   "audit_report_json": str(audit_report_path), "sample_name_review_csv": str(sample_names_csv) if sample_names_csv else None,
                   "name_confirmation_csv": str(confirmation_names_csv) if confirmation_names_csv else None,
                   "name_draft_review_csv": str(draft_names_csv) if draft_names_csv else None},
        "source_records": int(screen.get("records_scanned", 0)),
        "shortlist_records": int(screen.get("shortlist_size", len(rows))),
        "round7_records": len(rows),
        "story_review_counts": story_counts,
        "metadata_review_counts": metadata_counts,
        "metadata_field_coverage": coverage,
        "metadata_approved_records": len(approved),
        "top_topics": [[label, count] for label, count in topic_counts.most_common(15)],
        "top_characters": [[label, count] for label, count in character_counts.most_common(20)],
        "top_lessons": [[label, count] for label, count in lesson_counts.most_common(15)],
        "top_topics_all_metadata": [[label, count] for label, count in topic_counts_all.most_common(15)],
        "top_characters_all_metadata": [[label, count] for label, count in character_counts_all.most_common(20)],
        "top_lessons_all_metadata": [[label, count] for label, count in lesson_counts_all.most_common(15)],
        "topic_label_frequency_distribution_all": {
            "once": sum(count == 1 for count in topic_counts_all.values()),
            "twice": sum(count == 2 for count in topic_counts_all.values()),
            "three_to_five": sum(3 <= count <= 5 for count in topic_counts_all.values()),
            "six_or_more": sum(count >= 6 for count in topic_counts_all.values()),
        },
        "approved_story_whitespace_units": {"count": len(lengths), "min": min(lengths) if lengths else None,
                                             "median": sorted(lengths)[len(lengths) // 2] if lengths else None,
                                             "max": max(lengths) if lengths else None},
        "approved_story_length_bins": {
            "under_80": sum(length < 80 for length in lengths),
            "80_to_200": sum(80 <= length <= 200 for length in lengths),
            "201_to_400": sum(201 <= length <= 400 for length in lengths),
            "401_to_600": sum(401 <= length <= 600 for length in lengths),
            "over_600": sum(length > 600 for length in lengths),
        },
        "story_length_bins_by_metadata_status": {status: dict(sorted(counts.items()))
                                                  for status, counts in sorted(length_bins_by_status.items())},
        "topic_character_cooccurrence": {"topics": matrix_topics, "characters": matrix_characters,
                                         "counts": topic_character_matrix},
        "numeric_correlations": {"labels": numeric_labels, "matrix": correlation_matrix,
                                 "method": "Pearson (mô tả)", "records": len(numeric_rows)},
        "audit_records_audited": audit.get("records_audited", 0),
        "audit_flag_counts": dict(sorted((audit.get("flag_counts") or {}).items())),
        **csv_summary,
        "name_mapping_suggestions": [[source, target, count]
                                      for (source, target), count in mappings.most_common(30)],
        "interpretation_notes": [
            "Tên và vai vế trong các cột gợi ý AI là đề xuất, không phải nhãn đã được duyệt.",
            "Metadata và phân bố tên được tổng hợp từ artifact M2 hiện có; số đếm không chứng nhận chất lượng truyện.",
            "Độ dài tính theo đơn vị cách trắng, không phải số từ tiếng Việt theo ngôn ngữ học.",
            "Biểu đồ chủ đề/nhân vật và heatmap dùng mọi trường metadata hiện có, kể cả hàng pending; hàng thiếu trường không tự được gán nhãn.",
            "Heatmap chỉ hiển thị tối đa 10 chủ đề và 12 nhân vật phổ biến nhất; các biểu đồ tóm tắt không liệt kê mọi nhãn hiếm.",
            "Tương quan Pearson giữa độ dài ký tự, đơn vị cách trắng, số câu xấp xỉ, số đoạn và số nhân vật chỉ mô tả đồng biến; không chứng minh nguyên nhân.",
            "Cờ audit là ứng viên cần xem, không phải kết luận lỗi.",
        ],
    }


# Tạo biểu đồ từ summary, chỉ dùng thư viện vẽ khi được gọi để phần đọc/tổng hợp vẫn độc lập.
def _write_charts(summary: dict[str, Any], output_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise RuntimeError("Cần matplotlib để vẽ biểu đồ. Cài requirements-report.txt trước khi chạy.") from error

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.titleweight": "bold", "figure.facecolor": "white"})
    generated = []

    def save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(output_dir / name, dpi=160, bbox_inches="tight")
        plt.close()
        generated.append(name)

    stages = ["Mẫu nguồn", "Shortlist", "Round 7"]
    values = [summary["source_records"], summary["shortlist_records"], summary["round7_records"]]
    plt.figure(figsize=(7, 4))
    bars = plt.bar(stages, values, color=["#8fb8de", "#5689bd", "#244f73"])
    plt.title("Quy mô dữ liệu qua các bước M2")
    plt.ylabel("Số truyện")
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(), str(value), ha="center", va="bottom")
    save("01_quy_mo_du_lieu.png")

    statuses = sorted(set(summary["story_review_counts"]) | set(summary["metadata_review_counts"]))
    x = list(range(len(statuses)))
    width = 0.36
    plt.figure(figsize=(7, 4))
    b1 = plt.bar([i-width/2 for i in x], [summary["story_review_counts"].get(s, 0) for s in statuses], width, label="Duyệt truyện")
    b2 = plt.bar([i+width/2 for i in x], [summary["metadata_review_counts"].get(s, 0) for s in statuses], width, label="Duyệt metadata")
    plt.xticks(x, statuses)
    plt.ylabel("Số truyện")
    plt.title("Trạng thái duyệt trong round7")
    plt.legend()
    for bars in (b1, b2):
        for bar in bars:
            plt.text(bar.get_x()+bar.get_width()/2, bar.get_height(), str(int(bar.get_height())), ha="center", va="bottom", fontsize=8)
    save("02_trang_thai_duyet.png")

    coverage = summary["metadata_field_coverage"]
    plt.figure(figsize=(7, 4))
    bars = plt.bar(list(coverage), list(coverage.values()), color="#4e9a86")
    plt.title("Độ phủ trường metadata")
    plt.ylabel("Số truyện có nội dung")
    plt.ylim(0, max([*coverage.values(), 1]) * 1.15)
    for bar in bars:
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height(), str(int(bar.get_height())), ha="center", va="bottom")
    save("03_do_phu_metadata.png")

    topic_title = f"Chủ đề có metadata (N={summary['metadata_field_coverage']['topic']}/{summary['round7_records']} hàng)"
    character_title = f"Nhân vật có metadata (N={summary['metadata_field_coverage']['characters']}/{summary['round7_records']} hàng)"
    for key, title, filename, color in (("top_topics_all_metadata", topic_title, "04_chu_de.png", "#d18a42"),
                                        ("top_characters_all_metadata", character_title, "05_nhan_vat.png", "#7856a8")):
        items = summary[key][:12]
        plt.figure(figsize=(9, max(4, 0.34 * len(items))))
        if items:
            labels, counts = zip(*items)
            positions = list(range(len(labels)))
            plt.barh(positions, counts, color=color)
            plt.yticks(positions, labels)
            plt.gca().invert_yaxis()
            for y, count in enumerate(counts):
                plt.text(count, y, f" {count}", va="center")
        plt.title(title)
        plt.xlabel("Số lần xuất hiện")
        save(filename)

    mappings = summary["name_mapping_suggestions"][:15]
    plt.figure(figsize=(9, max(4, 0.36 * len(mappings))))
    if mappings:
        labels = [f"{source} → {target}" for source, target, _ in mappings]
        counts = [count for _, _, count in mappings]
        positions = list(range(len(labels)))
        plt.barh(positions, counts, color="#c35b69")
        plt.yticks(positions, labels)
        plt.gca().invert_yaxis()
        for y, count in enumerate(counts):
            plt.text(count, y, f" {count}", va="center")
    plt.title("Mapping tên/vai vế do AI gợi ý (chưa đồng nghĩa đã duyệt)")
    plt.xlabel("Số đề xuất trong các phiếu")
    save("06_goi_y_mapping_ten.png")

    flags = summary["audit_flag_counts"]
    plt.figure(figsize=(9, max(4, 0.38 * len(flags))))
    if flags:
        items = sorted(flags.items(), key=lambda item: (-item[1], item[0]))
        labels, counts = zip(*items)
        positions = list(range(len(labels)))
        plt.barh(positions, counts, color="#b68a36")
        plt.yticks(positions, labels)
        plt.gca().invert_yaxis()
        for y, count in enumerate(counts):
            plt.text(count, y, f" {count}", va="center")
    plt.title("Cờ audit M2 (ứng viên cần xem)")
    plt.xlabel("Số lần bị gắn cờ")
    save("07_co_audit.png")

    bins_by_status = summary["story_length_bins_by_metadata_status"]
    bin_order = ["under_80", "80_to_200", "201_to_400", "401_to_600", "over_600"]
    status_order = [status for status in ("approved", "pending", "rejected", "missing") if status in bins_by_status]
    x = list(range(len(bin_order)))
    width = 0.8 / max(1, len(status_order))
    plt.figure(figsize=(9, 4.5))
    for index, status in enumerate(status_order):
        values = [bins_by_status[status].get(label, 0) for label in bin_order]
        offsets = [position - 0.4 + width/2 + index*width for position in x]
        bars = plt.bar(offsets, values, width, label=f"Metadata {status}")
        for bar in bars:
            if bar.get_height():
                plt.text(bar.get_x()+bar.get_width()/2, bar.get_height(), str(int(bar.get_height())), ha="center", va="bottom", fontsize=8)
    plt.xticks(x, ["<80", "80–200", "201–400", "401–600", ">600"])
    plt.title("Phân loại độ dài truyện theo trạng thái metadata")
    plt.ylabel("Số truyện; độ dài theo cụm cách trắng")
    plt.xlabel("Ngưỡng audit tham khảo, không phải nhãn chất lượng")
    plt.legend()
    save("08_phan_bo_do_dai.png")

    co = summary["topic_character_cooccurrence"]
    plt.figure(figsize=(max(8, 0.65*len(co["characters"])), max(5, 0.45*len(co["topics"]))))
    if co["topics"] and co["characters"]:
        image = plt.imshow(co["counts"], cmap="YlGnBu", aspect="auto")
        plt.colorbar(image, label="Số truyện")
        plt.xticks(range(len(co["characters"])), co["characters"], rotation=45, ha="right")
        plt.yticks(range(len(co["topics"])), co["topics"])
        for row_index, row in enumerate(co["counts"]):
            for column_index, value in enumerate(row):
                plt.text(column_index, row_index, str(value), ha="center", va="center", fontsize=8)
    plt.title("Heatmap đồng xuất hiện chủ đề – nhân vật\n(metadata có sẵn, gồm pending; top 10 × 12)")
    save("09_heatmap_chu_de_nhan_vat.png")

    corr = summary["numeric_correlations"]
    plt.figure(figsize=(8, 7))
    if corr["labels"]:
        import numpy as np
        values = np.array([[float("nan") if value is None else value for value in row]
                           for row in corr["matrix"]], dtype=float)
        image = plt.imshow(np.ma.masked_invalid(values), cmap="coolwarm", vmin=-1, vmax=1)
        plt.colorbar(image, label="Hệ số tương quan Pearson")
        plt.xticks(range(len(corr["labels"])), corr["labels"], rotation=45, ha="right")
        plt.yticks(range(len(corr["labels"])), corr["labels"])
        for row_index, row in enumerate(corr["matrix"]):
            for column_index, value in enumerate(row):
                plt.text(column_index, row_index, "n/a" if value is None else f"{value:.2f}",
                         ha="center", va="center", fontsize=8)
    plt.title("Tương quan mô tả giữa đặc trưng truyện\n(không suy ra quan hệ nhân quả)")
    save("10_heatmap_tuong_quan.png")

    distribution = summary["topic_label_frequency_distribution_all"]
    plt.figure(figsize=(7, 4))
    bars = plt.bar(["1 truyện", "2 truyện", "3–5 truyện", "6+ truyện"], list(distribution.values()),
                   color="#658b73")
    plt.title(f"Tần suất các nhãn chủ đề (mọi metadata có sẵn, N={summary['metadata_field_coverage']['topic']})")
    plt.ylabel("Số nhãn chủ đề khác nhau")
    for bar in bars:
        plt.text(bar.get_x()+bar.get_width()/2, bar.get_height(), str(int(bar.get_height())), ha="center", va="bottom")
    save("11_tan_suat_nhan_chu_de.png")
    return generated


# Liên kết biểu đồ và ghi rõ giới hạn của dữ liệu, các cờ và thống kê mô tả.
def _write_report(summary: dict[str, Any], chart_names: list[str], output_dir: Path) -> None:
    def table(counts: dict[str, int]) -> str:
        return "\n".join(f"| {name} | {count} |" for name, count in counts.items()) or "| (không có) | 0 |"
    topics = "\n".join(f"| {name} | {count} |" for name, count in summary["top_topics"]) or "| (không có) | 0 |"
    characters = "\n".join(f"| {name} | {count} |" for name, count in summary["top_characters"]) or "| (không có) | 0 |"
    mappings = "\n".join(f"| {source} | {target} | {count} |" for source, target, count in summary["name_mapping_suggestions"]) or "| (không có) | — | 0 |"
    charts = "\n".join(f"![{name}](charts/{name})" for name in chart_names)
    content = f"""# Báo cáo trực quan M2

Tạo lúc (UTC): {summary['created_at_utc']}

## Quy mô và trạng thái

- Mẫu nguồn: {summary['source_records']:,}; shortlist: {summary['shortlist_records']:,}; round7: {summary['round7_records']:,}.
- Duyệt truyện: {summary['story_review_counts']}.
- Duyệt metadata: {summary['metadata_review_counts']}.
- Metadata đã approved: {summary['metadata_approved_records']:,} / {summary['round7_records']:,} truyện.
- Độ phủ trường trên toàn round7: {summary['metadata_field_coverage']}.
- Biểu đồ độ dài và tương quan dùng đủ {summary['round7_records']:,} hàng. Biểu đồ metadata dùng mọi giá trị đã có, kể cả pending; trường thiếu không được tự điền.
- Bảng chủ đề bên dưới chỉ liệt kê tối đa 15 nhãn đã duyệt có cùng cách viết; nhãn khác nhau được tính riêng. Biểu đồ chủ đề/nhân vật có tính cả metadata pending và ghi mẫu số theo số hàng có trường đó.

| Cờ audit | Số lần |
|---|---:|
{table(summary['audit_flag_counts'])}

## Chủ đề và nhân vật trong metadata approved

| Chủ đề | Số truyện |
|---|---:|
{topics}

| Nhân vật | Số lần ghi nhận |
|---|---:|
{characters}

## Gợi ý mapping tên/vai vế của AI

| Tên nguồn | Gợi ý tiếng Việt | Số đề xuất |
|---|---|---:|
{mappings}

Các mapping trên được trích từ phiếu gợi ý AI; không biểu thị đã được người duyệt chấp nhận. Trạng thái phiếu xác nhận tên: {summary['name_confirmation_counts']}. Trạng thái quyết định trong các phiếu nháp: {summary['name_draft_decision_counts']}.

## Biểu đồ

{charts}

## Giới hạn

""" + "\n".join(f"- {note}" for note in summary["interpretation_notes"]) + "\n"
    (output_dir / "REPORT.md").write_text(content, encoding="utf-8")


# Xuất summary, biểu đồ và báo cáo vào thư mục mới; giữ file chẩn đoán nếu xuất báo cáo bị lỗi.
def generate(round7_path: Path, screen_report_path: Path, audit_report_path: Path,
             output_dir: Path, sample_names_csv: Path | None = None,
             confirmation_names_csv: Path | None = None, draft_names_csv: Path | None = None) -> dict[str, Any]:
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    summary = build_summary(round7_path, screen_report_path, audit_report_path,
                            sample_names_csv, confirmation_names_csv, draft_names_csv)
    output_dir.mkdir(parents=True)
    try:
        chart_dir = output_dir / "charts"
        chart_dir.mkdir()
        chart_names = _write_charts(summary, chart_dir)
        _write_report(summary, chart_names, output_dir)
        (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:
        # Preserve generated diagnostic files rather than deleting a partially written report.
        raise
    return {"output_dir": str(output_dir), "charts": chart_names, "round7_records": summary["round7_records"]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round7", type=Path, required=True)
    parser.add_argument("--screen-report", type=Path, required=True)
    parser.add_argument("--audit-report", type=Path, required=True)
    parser.add_argument("--sample-names-csv", type=Path)
    parser.add_argument("--confirmation-names-csv", type=Path)
    parser.add_argument("--draft-names-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = generate(args.round7, args.screen_report, args.audit_report, args.output_dir,
                          args.sample_names_csv, args.confirmation_names_csv, args.draft_names_csv)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"M2 visualization failed: {error}\n")
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


