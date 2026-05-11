from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from app.services.ai_service import resume_analyze
from app.services.text_extraction_service import extract_text
from app.services.file_service import get_local_processing_path
from app.db.database import SessionLocal
from app.model.file import File as FileModel
import os

router = APIRouter()

@router.post("/predict/{file_id}")
def predict(file_id: str):
    db = SessionLocal()
    temp_path = None

    try:
        file_record = db.query(FileModel).filter(FileModel.file_id == file_id).first()

        if not file_record:
            raise HTTPException(status_code=404, detail="File not found")
        
        local_path, temp_path = get_local_processing_path(file_record.file_path)

        if not os.path.exists(local_path):
            raise HTTPException(status_code=404, detail="File not found on disk")

        text = extract_text(local_path)

        if not text:
            raise HTTPException(status_code=400, detail="Could not extract text from file")
        
        result = resume_analyze(text)

        return JSONResponse(content={
            "file_id": file_id,
            "result": result
        })
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        db.close()