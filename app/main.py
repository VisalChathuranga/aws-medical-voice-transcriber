import os
import shutil
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import logging

from .settings import settings
from .transcriber import transcribe_uploaded
from .models import TranscribeResponse, TranscriptTurn, TranscriptWord

app = FastAPI(title="Medical Transcription (S3 + Transcribe Medical)")
logger = logging.getLogger("uvicorn.error")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")

@app.get("/")
async def root():
    return FileResponse(os.path.join(static_dir, "index.html"))

UPLOAD_DIR = settings.local_audio_dir
OUTPUT_DIR = settings.output_dir
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.post("/api/transcribe", response_model=TranscribeResponse)
async def transcribe_endpoint(file: UploadFile = File(...)):
    safe_name = file.filename.replace(" ", "_")
    temp_path = os.path.join(UPLOAD_DIR, safe_name)
    try:
        with open(temp_path, "wb") as f:
            f.write(await file.read())
    except Exception as e:
        logger.exception("Failed to save upload")
        raise HTTPException(status_code=400, detail=f"Upload save failed: {e}")

    try:
        job_name, service, txt_path, turns, conf = transcribe_uploaded(temp_path)
    except Exception as e:
        logger.exception("Transcription pipeline error")
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    basename = os.path.basename(txt_path)
    download_url = f"/api/download/{basename}"

    def turn_to_model(t):
        return TranscriptTurn(
            speaker=t["speaker"],
            words=[TranscriptWord(text=w["text"]) for w in t["words"]],
            text=t["text"],
        )

    return TranscribeResponse(
        job_name=job_name,
        service=service,
        transcript_txt_path=txt_path,
        download_url=download_url,
        document_confidence=conf,
        turns=[turn_to_model(t) for t in turns],
    )

@app.get("/api/download/{name}")
async def download_txt(name: str):
    path = os.path.join(OUTPUT_DIR, name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path, filename=name, media_type="text/plain")

@app.post("/api/clear")
async def clear_cache():
    """Clear local audio + transcripts."""
    try:
        if os.path.exists(UPLOAD_DIR):
            for file in Path(UPLOAD_DIR).glob("*"):
                file.unlink()
        if os.path.exists(OUTPUT_DIR):
            for file in Path(OUTPUT_DIR).glob("*"):
                file.unlink()

        os.makedirs(UPLOAD_DIR, exist_ok=True)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        return {"message": "Cache cleared successfully", "status": "success"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")
