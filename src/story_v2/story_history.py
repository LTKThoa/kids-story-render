import math
import os
import re
import unicodedata
from collections import Counter
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import lru_cache
from typing import Literal

from fastapi import APIRouter, HTTPException, Path, Query
from google.api_core.exceptions import AlreadyExists, GoogleAPICallError, NotFound
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.firestore import Client, DELETE_FIELD
from pydantic import BaseModel

router = APIRouter()
story_scope: ContextVar[str | None] = ContextVar("story_scope", default=None)
story_author: ContextVar[tuple[str, str] | None] = ContextVar("story_author", default=None)


def storage_enabled():
    return bool(os.getenv("STORY_FIRESTORE_PROJECT") or os.getenv("FIRESTORE_EMULATOR_HOST"))


@lru_cache
def firestore_client():
    host = os.environ.get("FIRESTORE_EMULATOR_HOST", "")
    project = os.environ.get("STORY_FIRESTORE_PROJECT", "").strip()
    if host:
        project = project or "demo-kids-story"
        if host.rsplit(":", 1)[0] != "127.0.0.1" or not project.startswith("demo-"):
            raise HTTPException(503, "Cấu hình Firestore Emulator không hợp lệ.")
    elif not project or project.startswith("demo-"):
        raise HTTPException(503, "Hãy cấu hình Project ID của Cloud Firestore.")

    try:
        return Client(project=project)
    except DefaultCredentialsError as exc:
        raise HTTPException(503, "FastAPI chưa có thông tin xác thực Cloud Firestore.") from exc


def collection():
    owner = story_scope.get()
    if owner is None:
        raise HTTPException(401, "Đăng nhập Google để truy cập truyện.")
    client = firestore_client()
    if not owner:
        return client.collection("stories")
    return client.collection("story_users").document(owner).collection("stories")


def visible_story(story):
    visible = dict(story)
    owner = visible.pop("author_id", None)
    author = story_author.get()
    if owner and author:
        visible["can_publish"] = bool(
            owner == author[0]
            and visible.get("guard", {}).get("decision") == "allow"
            and (visible.get("guarded") or "").strip()
        )
    if story_scope.get() != "" and "draft" in visible:
        visible["draft"] = ""
    return visible


def save_story(story):
    document = collection().document()
    record = {
        **story,
        "id": document.id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    author = story_author.get()
    if author:
        record.update(author_id=author[0], author_name=author[1])
    document.create(record, retry=None, timeout=5)
    return visible_story(record)


def list_stories(limit, bookmarked=False):
    sort_field = "bookmarked_at" if bookmarked else "created_at"
    query = collection().order_by(sort_field, direction="DESCENDING").limit(limit)
    return [visible_story({"id": item.id, **item.to_dict()}) for item in query.stream(retry=None, timeout=5)]


def get_story(story_id):
    snapshot = collection().document(story_id).get(retry=None, timeout=5)
    if not snapshot.exists:
        raise HTTPException(404, "Không tìm thấy truyện.")
    story = visible_story(snapshot.to_dict())
    if story.get("can_publish"):
        story["published"] = public_stories().document(story_id).get(retry=None, timeout=5).exists
    return story


class BookmarkRequest(BaseModel):
    bookmarked: bool


def search_key(text):
    simplified = unicodedata.normalize("NFD", text.casefold()).replace("đ", "d")
    return "".join(character for character in simplified if not unicodedata.combining(character))


@router.get("/api/collection")
def story_collection(
    limit: int = Query(100, ge=1, le=100),
    offset: int = Query(0, ge=0),
    search: str = Query("", max_length=100),
):
    try:
        query = collection().order_by("bookmarked_at", direction="DESCENDING")
        needle = search_key(search.strip())
        if not needle:
            snapshots = query.offset(offset).limit(limit).stream(retry=None, timeout=5)
            return [visible_story({"id": item.id, **item.to_dict()}) for item in snapshots]

        matches = []
        skipped = 0
        summaries = query.select(["input", "created_at", "bookmarked_at"])
        for item in summaries.stream(retry=None, timeout=10):
            entry = item.to_dict()
            fields = entry.get("input", {})
            if not any(needle in search_key(fields.get(key) or "") for key in ("topic", "characters")):
                continue
            if skipped < offset:
                skipped += 1
                continue
            matches.append({"id": item.id, **entry})
            if len(matches) == limit:
                break
        return matches
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Không đọc được bộ sưu tập.") from exc


@router.put("/api/stories/{story_id}/bookmark")
def bookmark_story(request: BookmarkRequest, story_id: str = Path(pattern=r"^[A-Za-z0-9]{20}$")):
    bookmarked_at = datetime.now(timezone.utc).isoformat() if request.bookmarked else None
    try:
        collection().document(story_id).update(
            {"bookmarked_at": bookmarked_at if request.bookmarked else DELETE_FIELD},
            retry=None,
            timeout=5,
        )
    except NotFound as exc:
        raise HTTPException(404, "Không tìm thấy truyện.") from exc
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Không cập nhật được bộ sưu tập.") from exc
    return {"id": story_id, "bookmarked_at": bookmarked_at}


PUBLIC_STORY_ID = r"^[A-Za-z0-9]{20}$"


def public_stories():
    return firestore_client().collection("public_stories")


@router.get("/api/public/stories")
def public_catalog(
    limit: int = Query(20, ge=1, le=50),
    after: str | None = Query(None, pattern=PUBLIC_STORY_ID),
):
    try:
        catalog = public_stories()
        query = catalog.order_by("published_at", direction="DESCENDING")
        if after:
            anchor = catalog.document(after).get(retry=None, timeout=5)
            if not anchor.exists:
                raise HTTPException(404, "Không tìm thấy trang truyện.")
            query = query.start_after(anchor)
        items = list(query.select(["topic", "lesson", "characters", "author_name"]).limit(limit + 1).stream(retry=None, timeout=8))
        results = [{"id": row.id, **row.to_dict()} for row in items[:limit]]
        return {"items": results, "next_cursor": results[-1]["id"] if len(items) > limit else None}
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Chưa tải được truyện công khai.") from exc


@router.get("/api/public/search")
def search_public_stories(
    q: str = Query(min_length=1, max_length=300),
    offset: int = Query(0, ge=0),
    limit: int = Query(12, ge=1, le=20),
):
    terms = Counter(re.findall(r"[^\W_]+", search_key(q)))
    if not terms:
        return {"items": [], "has_more": False}

    fields = ("topic", "lesson", "characters", "author_name")
    try:
        snapshots = list(public_stories().select([*fields, "story"]).stream(timeout=12))
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Chưa tìm được truyện công khai.") from exc

    documents = []
    frequencies = Counter()
    for snapshot in snapshots:
        record = snapshot.to_dict()
        content = " ".join(str(record.get(field) or "") for field in (*fields[:3], "story"))
        words = Counter(re.findall(r"[^\W_]+", search_key(content)))
        frequencies.update(words.keys())
        documents.append((snapshot.id, record, words))

    weights = {word: 1 + math.log((len(documents) + 1) / (count + 1))
               for word, count in frequencies.items()}
    ranked = []
    for story_id, record, words in documents:
        score = sum(count * words[word] * weights[word] ** 2
                    for word, count in terms.items() if word in words)
        if score:
            norm = math.sqrt(sum((count * weights[word]) ** 2 for word, count in words.items()))
            ranked.append((score / norm, story_id, record))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    items = [{"id": story_id, **{field: record.get(field) for field in fields}}
             for _, story_id, record in ranked[offset:offset + limit]]
    return {"items": items, "has_more": len(ranked) > offset + limit}


@router.get("/api/public/stories/{story_id}")
def public_story(story_id: str = Path(pattern=PUBLIC_STORY_ID)):
    try:
        snapshot = public_stories().document(story_id).get(retry=None, timeout=5)
        if not snapshot.exists:
            raise HTTPException(404, "Không tìm thấy truyện công khai.")
        record = snapshot.to_dict()
        fields = ("topic", "lesson", "characters", "author_name", "story", "published_at")
        return {"id": snapshot.id, **{field: record[field] for field in fields}}
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Chưa mở được truyện công khai.") from exc


class PublishRequest(BaseModel):
    author_visibility: Literal["named", "anonymous"]


@router.put("/api/stories/{story_id}/publish")
def publish_story(request: PublishRequest, story_id: str = Path(pattern=PUBLIC_STORY_ID)):
    author = story_author.get()
    if author is None:
        raise HTTPException(401, "Đăng nhập để đăng truyện.")

    try:
        snapshot = collection().document(story_id).get(retry=None, timeout=5)
        if not snapshot.exists or snapshot.to_dict().get("author_id") != author[0]:
            raise HTTPException(404, "Không tìm thấy truyện do bạn tạo.")
        story = snapshot.to_dict()
        if story.get("guard", {}).get("decision") != "allow" or not (story.get("guarded") or "").strip():
            raise HTTPException(409, "Chỉ đăng được truyện đã qua guard.")
        fields = story["input"]
        record = {
            "topic": fields["topic"],
            "lesson": fields["lesson"],
            "characters": fields["characters"],
            "author_name": "Ẩn danh" if request.author_visibility == "anonymous" else story["author_name"],
            "story": story["guarded"],
            "published_at": datetime.now(timezone.utc).isoformat(),
        }
        public_ref = public_stories().document(story_id)
        try:
            public_ref.create(record, retry=None, timeout=8)
        except AlreadyExists:
            pass
        return {"id": story_id, "published": True}
    except GoogleAPICallError as exc:
        raise HTTPException(503, "Chưa đăng được truyện.") from exc
