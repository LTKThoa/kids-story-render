import base64
import binascii
import os
import secrets

from fastapi.responses import PlainTextResponse

from local_web import app


def team_credentials():
    users = [
        (os.getenv(f"STORY_USER_{index}", ""), os.getenv(f"STORY_PASSWORD_{index}", ""))
        for index in (1, 2)
    ]
    if any(not name or ":" in name or len(password) < 16 for name, password in users):
        raise RuntimeError("Configure two team accounts with passwords of at least 16 characters.")
    if users[0][0] == users[1][0]:
        raise RuntimeError("Configure a different name for each team account.")
    return [(name.encode(), password.encode()) for name, password in users]


accounts = team_credentials()


@app.get("/healthz", include_in_schema=False)
def health():
    return {"status": "ok"}


@app.middleware("http")
async def require_team_login(request, call_next):
    if request.method == "GET" and request.url.path == "/healthz":
        return await call_next(request)
    scheme, _, encoded = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() == "basic":
        try:
            name, separator, password = base64.b64decode(encoded, validate=True).partition(b":")
        except (ValueError, binascii.Error):
            separator = b""
        if separator:
            for expected_name, expected_password in accounts:
                name_matches = secrets.compare_digest(name, expected_name)
                password_matches = secrets.compare_digest(password, expected_password)
                if name_matches and password_matches:
                    response = await call_next(request)
                    response.headers["Cache-Control"] = "private, no-store"
                    return response
    return PlainTextResponse(
        "Đăng nhập để mở Xưởng truyện nhỏ.",
        status_code=401,
        headers={"WWW-Authenticate": 'Basic realm="Kids Story", charset="UTF-8"'},
    )
