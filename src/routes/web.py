from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

PAGE = Path(__file__).resolve().parents[1] / "static" / "index.html"

web_router = APIRouter(include_in_schema=False)


@web_router.get("/")
async def index():
    # no-cache: the browser asks again, so a new version shows without a hard refresh
    return FileResponse(PAGE, media_type="text/html", headers={"Cache-Control": "no-cache"})
