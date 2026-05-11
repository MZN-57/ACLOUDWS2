import logging
import os
from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from app.services.file_service import save_file
from app.db.database import SessionLocal
from app.model.file import File as FileModel

router = APIRouter()
logger = logging.getLogger(__name__)

@router.post("/upload")
async def upload_resume(file: UploadFile = File(...)):
    # Validate file type
    allowed_extensions = ['.pdf', '.docx', '.txt']
    file_ext = os.path.splitext(file.filename)[1].lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(status_code=400, detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}")
    
    db = SessionLocal()
    try:
        file_id, file_path = await save_file(file)
        db_file = FileModel(file_id=file_id, file_path=file_path)
        db.add(db_file)
        db.commit()
    except Exception as exc:
        db.rollback()
        logger.exception("Upload failed for file: %s", file.filename)
        raise HTTPException(status_code=500, detail="Upload failed") from exc
    finally:
        db.close()

    return JSONResponse(content={
        "file_id": file_id,
        "status": "file uploaded!",
        "filename": file.filename
    })