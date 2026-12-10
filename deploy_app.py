import os

from fastapi import HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from google.auth.exceptions import GoogleAuthError, TransportError
from google.auth.transport.requests import Request as GoogleRequest
from google.oauth2.id_token import verify_firebase_token

from local_web import app

PROJECT = os.getenv("STORY_FIRESTORE_PROJECT", "").strip()
WEB_API_KEY = os.getenv("FIREBASE_WEB_API_KEY", "").strip()
WEB_APP_ID = os.getenv("FIREBASE_WEB_APP_ID", "").strip()
ALLOWED_EMAILS = {
    email.strip().casefold()
    for email in os.getenv("STORY_ALLOWED_EMAILS", "").split(",")
    if email.strip()
}
PUBLIC_PATHS = {"/", "/healthz", "/auth/config"}


@app.get("/healthz", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.get("/auth/config", include_in_schema=False)
def auth_config():
    if not (PROJECT and WEB_API_KEY and WEB_APP_ID and ALLOWED_EMAILS):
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
async def require_team_login(request, call_next):
    if request.method in {"GET", "HEAD"} and request.url.path in PUBLIC_PATHS:
        response = await call_next(request)
        if request.url.path == "/":
            response.headers["Cross-Origin-Opener-Policy"] = "same-origin-allow-popups"
        return response

    if not (PROJECT and ALLOWED_EMAILS):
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
    firebase = claims.get("firebase") or {}
    if (
        claims.get("iss") != f"https://securetoken.google.com/{PROJECT}"
        or not claims.get("sub")
        or firebase.get("sign_in_provider") != "google.com"
    ):
        return auth_error(401, "Phiên đăng nhập Google không hợp lệ.")
    if not isinstance(email, str) or claims.get("email_verified") is not True or email.casefold() not in ALLOWED_EMAILS:
        return auth_error(403, "Tài khoản Google này chưa được cấp quyền.")
    request.state.email = email
    response = await call_next(request)
    response.headers["Cache-Control"] = "private, no-store"
    return response
