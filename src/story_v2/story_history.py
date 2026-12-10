import os
import unicodedata
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import lru_cache

from fastapi import APIRouter, HTTPException, Path, Query
from google.api_core.exceptions import GoogleAPICallError, NotFound
from google.auth.exceptions import DefaultCredentialsError
from google.cloud.firestore import Client, DELETE_FIELD
from pydantic import BaseModel

router = APIRouter()
story_scope: ContextVar[str | None] = ContextVar("story_scope", default=None)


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
    if story_scope.get() == "" or "draft" not in story:
        return story
    return {**story, "draft": ""}


def save_story(story):
    document = collection().document()
    record = {
        **story,
        "id": document.id,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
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
    return visible_story(snapshot.to_dict())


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