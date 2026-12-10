# M1: lấy mẫu từ Hugging Face theo revision đã ghim; lưu nguồn và hash để truy vết.
"""Fetch a revision-pinned, seeded block sample from Hugging Face Dataset Viewer."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from math import isfinite
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

DATASET_ID = "nampdn-ai/tinystories-vietnamese"
DEFAULT_REVISION = "eb37a7aa8cc44ad9841175163a460fed5c2c1b24"
BLOCK_SIZE = 100


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# Gọi API với giới hạn kích thước, kiểm tra revision và retry có giới hạn khi gặp lỗi HTTP phù hợp.
def request_json(url: str, *, expected_revision: str | None = None) -> tuple[dict, dict]:
    for attempt in range(5):
        request = Request(url, headers={"User-Agent": "kids-story-v2/0.1"})
        try:
            with urlopen(request, timeout=45) as response:
                payload = response.read(8 * 1024 * 1024 + 1)
                if len(payload) > 8 * 1024 * 1024:
                    raise ValueError("Response exceeds 8 MiB; refusing oversized response")
                headers = {key.lower(): value for key, value in response.headers.items()}
            if expected_revision and headers.get("x-revision") != expected_revision:
                raise ValueError("Dataset Viewer revision header is missing or mismatched")
            return json.loads(payload), headers
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 4:
                raise
            delay = 60.0 if error.code == 429 else 2.0 ** attempt
            retry_after = error.headers.get("Retry-After") if error.headers else None
            if retry_after:
                try:
                    requested = float(retry_after)
                except ValueError:
                    try:
                        requested = (parsedate_to_datetime(retry_after) -
                                     datetime.now(timezone.utc)).total_seconds()
                    except (TypeError, ValueError, OverflowError):
                        requested = 0.0
                if isfinite(requested):
                    delay = max(delay, requested)
            if delay > 900:
                raise OSError(f"HTTP {error.code}; retry after {delay:.0f}s") from error
            print(f"HTTP {error.code}; retry {attempt + 1}/4 in {delay:.0f}s", flush=True)
            time.sleep(delay)


# Chọn các block có seed để tái lập; lấy mẫu theo cụm không tương đương lấy từng dòng độc lập.
def sample_source(output_dir: Path, *, revision: str = DEFAULT_REVISION,
                  limit: int = 1000, seed: int = 42,
                  request_interval: float = 2.0) -> dict:
    """Fetch seeded 100-row clusters; this is not an IID row sample."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    if len(revision) != 40 or any(ch not in "0123456789abcdef" for ch in revision):
        raise ValueError("revision must be a 40-character lowercase commit SHA")
    if limit < BLOCK_SIZE or limit > 10_000 or limit % BLOCK_SIZE:
        raise ValueError("limit must be 100..10000 and divisible by 100")
    if request_interval < 0:
        raise ValueError("request_interval must be nonnegative")

    info_url = f"https://huggingface.co/api/datasets/{DATASET_ID}/revision/{revision}"
    info, _ = request_json(info_url)
    resolved_revision = info.get("sha")
    if resolved_revision != revision:
        raise ValueError("Hub did not resolve the requested immutable revision")

    base = "https://datasets-server.huggingface.co/rows?"
    params = {"dataset": DATASET_ID, "config": "default", "split": "train",
              "offset": 0, "length": 1}
    time.sleep(request_interval)
    first, first_headers = request_json(base + urlencode(params), expected_revision=revision)
    features = {item.get("name"): item.get("type") for item in first.get("features", [])}
    if not all(name in features for name in ("en", "vi")):
        raise ValueError(f"Expected en/vi columns; received {sorted(features)}")
    total_rows = first.get("num_rows_total")
    if not isinstance(total_rows, int) or total_rows < limit:
        raise ValueError("Dataset Viewer did not report enough rows for requested sample")
    block_count = total_rows // BLOCK_SIZE
    selected = sorted(random.Random(seed).sample(range(block_count), limit // BLOCK_SIZE))

    records, evidence = [], [{"offset": 0, "revision": first_headers.get("x-revision")}]
    for block_number in selected:
        offset = block_number * BLOCK_SIZE
        query = {"dataset": DATASET_ID, "config": "default", "split": "train",
                 "offset": offset, "length": BLOCK_SIZE}
        time.sleep(request_interval)
        payload, headers = request_json(base + urlencode(query), expected_revision=revision)
        rows = payload.get("rows")
        if not isinstance(rows, list) or len(rows) != BLOCK_SIZE:
            raise ValueError(f"Incomplete row block at offset {offset}")
        evidence.append({"offset": offset, "revision": headers.get("x-revision")})
        for item in rows:
            row_index, row = item.get("row_idx"), item.get("row")
            if not isinstance(row_index, int) or not isinstance(row, dict):
                raise ValueError(f"Malformed row at offset {offset}")
            if not isinstance(row.get("en"), str) or not isinstance(row.get("vi"), str):
                raise ValueError(f"Expected string en/vi values at source row {row_index}")
            records.append({
                "source_id": f"{DATASET_ID}@{revision}:train:{row_index}",
                "source_group_id": f"{DATASET_ID}@{revision}:train:{row_index}",
                "source_revision": revision, "source_split": "train",
                "source_row_id": row_index, "en": row["en"], "vi": row["vi"],
            })

    output_dir.mkdir(parents=True)
    sample_path = output_dir / "sample.jsonl"
    with sample_path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "dataset_id": DATASET_ID, "revision": revision, "split": "train",
        "features": features, "sample_count": len(records), "seed": seed,
        "sampling_method": "seeded_random_contiguous_blocks_cluster_sample",
        "block_size": BLOCK_SIZE, "selected_block_indices": selected,
        "not_iid_note": "Rows are sampled in contiguous blocks; this is a cluster sample.",
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "request_interval_seconds": request_interval,
        "viewer_responses": evidence, "license_label": info.get("cardData", {}).get("license"),
        "rights_status": "unverified",
        "sample_sha256": sha256(sample_path.read_bytes()),
    }
    manifest_path = output_dir / "source_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--request-interval", type=float, default=2.0)
    args = parser.parse_args()
    try:
        manifest = sample_source(args.output_dir, revision=args.revision,
                                 limit=args.limit, seed=args.seed,
                                 request_interval=args.request_interval)
    except (HTTPError, URLError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Dataset sampling failed: {exc}\n")
    print(json.dumps({key: manifest[key] for key in
                      ("dataset_id", "revision", "sample_count", "sampling_method")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
