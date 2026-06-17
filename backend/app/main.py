from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import APP_VERSION, router
from app.core.config import FRONTEND_ROOT, STORAGE_ROOT, ensure_directories
from app.db.session import init_db


def create_app() -> FastAPI:
    ensure_directories()
    init_db()
    app = FastAPI(title="DocLens Final API", version=APP_VERSION)
    app.include_router(router)
    app.mount("/storage", StaticFiles(directory=STORAGE_ROOT), name="storage")
    frontend_public = FRONTEND_ROOT / "dist" if (FRONTEND_ROOT / "dist").exists() else FRONTEND_ROOT
    app.mount("/static", StaticFiles(directory=frontend_public), name="frontend_static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(frontend_public / "index.html")

    return app


app = create_app()
