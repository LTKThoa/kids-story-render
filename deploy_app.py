import hashlib
import os
import re

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from google.auth.exceptions import GoogleAuthError, TransportError
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.id_token import verify_firebase_token

from local_web import app
from story_v2.story_history import story_author, story_scope

PROJECT = os.getenv("STORY_FIRESTORE_PROJECT", "").strip()
WEB_API_KEY = os.getenv("FIREBASE_WEB_API_KEY", "").strip()
WEB_APP_ID = os.getenv("FIREBASE_WEB_APP_ID", "").strip()
TEAM_EMAILS = {
    email.strip().casefold()
    for email in os.getenv("STORY_ALLOWED_EMAILS", "").split(",")
    if email.strip()
}
PUBLIC_PATHS = {"/", "/healthz", "/auth/config", "/api/public/stories", "/api/public/search"}
PUBLIC_STORY = re.compile(r"/api/public/stories/[A-Za-z0-9]{20}")


@app.get("/healthz", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.get("/auth/config", include_in_schema=False)
def auth_config():
    if not (PROJECT and WEB_API_KEY and WEB_APP_ID):
        raise HTTPException(503, "Chưa cấu hình đăng nhập Google trên Render.")
    return {
        "apiKey": WEB_API_KEY,
        "appId": WEB_APP_ID,
        "projectId": PROJECT,
        "authDomain": f"{PROJECT}.firebaseapp.com",
    }


@app.get("/api/session", include_in_schema=False)
def session(request: Request):
    return {"email": request.state.email}


def auth_error(status, message):
    headers = {"WWW-Authenticate": "Bearer"} if status == 401 else {}
    return JSONResponse({"detail": message}, status_code=status, headers=headers)


@app.middleware("http")
async def require_google_login(request, call_next):
    if request.method in {"GET", "HEAD"} and (request.url.path in PUBLIC_PATHS or PUBLIC_STORY.fullmatch(request.url.path)):
        response = await call_next(request)
        if request.url.path == "/":
            response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
        return response

    if not PROJECT:
        return auth_error(503, "Chưa cấu hình quyền đăng nhập trên Render.")

    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token or len(token) > 8192:
        return auth_error(401, "Đăng nhập bằng Google để tiếp tục.")
    try:
        claims = await run_in_threadpool(
            verify_firebase_token, token, GoogleRequest(), audience=PROJECT
        )
    except TransportError:
        return auth_error(503, "Chưa kết nối được tới dịch vụ xác thực Google.")
    except (GoogleAuthError, ValueError):
        return auth_error(401, "Phiên đăng nhập hết hạn hoặc không hợp lệ.")

    email = claims.get("email")
    uid = claims.get("sub")
    firebase = claims.get("firebase") or {}
    if (
        claims.get("iss") != f"https://securetoken.google.com/{PROJECT}"
        or not isinstance(uid, str)
        or not uid
        or firebase.get("sign_in_provider") != "google.com"
    ):
        return auth_error(401, "Phiên đăng nhập Google không hợp lệ.")
    if not isinstance(email, str) or not email or claims.get("email_verified") is not True:
        return auth_error(403, "Hãy dùng tài khoản Google có email đã xác minh.")

    team_member = email.casefold() in TEAM_EMAILS
    if not team_member and request.url.path.rstrip("/") == "/api/model-test":
        return auth_error(403, "Chỉ nhóm được dùng API kiểm thử model.")

    request.state.email = email
    author_id = hashlib.sha256(uid.encode("utf-8")).hexdigest()
    owner = "" if team_member else author_id
    display_name = str(claims.get("name") or "").strip()[:80] or "Người dùng Google"
    author_token = story_author.set((author_id, display_name))
    scope_token = story_scope.set(owner)
    try:
        response = await call_next(request)
    finally:
        story_scope.reset(scope_token)
        story_author.reset(author_token)
    response.headers["Cache-Control"] = "private, no-store"
    return response
