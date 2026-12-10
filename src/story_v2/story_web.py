from pathlib import Path

from fastapi.responses import FileResponse

from .story_generation_api import app

PAGE = Path(__file__).with_name("story_web.html")


@app.get("/", include_in_schema=False)
def story_web():
    return FileResponse(PAGE, media_type="text/html")
