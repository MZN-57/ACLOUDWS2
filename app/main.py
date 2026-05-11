from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from app.routes import predict, upload
from app.core.config import get_settings
from app.core.logging import setup_logging
import logging
import os

settings = get_settings()
setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name, debug=settings.debug)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

static_dir = os.path.join(BASE_DIR, "webPages", "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

app.include_router(predict.router)
app.include_router(upload.router)


@app.get("/health")
async def health():
    return {"status": "ok", "env": settings.env}

@app.get("/")
async def root():
    return FileResponse(os.path.join(BASE_DIR, "webPages", "index.html"))

@app.get("/dashboard")
async def dashboard():
    return FileResponse(os.path.join(BASE_DIR, "webPages", "dashboard.html"))

@app.get("/analyze")
async def analyze():
    return FileResponse(os.path.join(BASE_DIR, "webPages", "analyze.html"))

@app.get("/history")
async def history():
    return FileResponse(os.path.join(BASE_DIR, "webPages", "history.html"))

@app.get("/favicon.ico")
async def favicon():
    favicon_path = os.path.join(BASE_DIR, "webPages", "images", "favicon.ico")
    return FileResponse(favicon_path)