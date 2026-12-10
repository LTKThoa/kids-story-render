from pathlib import Path
from fastapi.responses import FileResponse
from story_v2 import story_generation_api
from story_v2 import story_history


app = story_generation_api.app
app.include_router(story_history.router)

@app.get("/", include_in_schema=False)
def story_web():
    return FileResponse(Path(__file__).with_name("story_web.html"), media_type="text/html")
