import uuid
import tempfile
from urllib.parse import urlparse
import boto3
from app.core.config import get_settings
from app.services.storage.factory import get_storage_service

async def save_file(file):
    content = await file.read()
    file_name = file.filename or "resume.bin"
    ext = ""
    if "." in file_name:
        ext = "." + file_name.rsplit(".", 1)[1].lower()
    unique_filename = f"{uuid.uuid4()}{ext}"
    key = f"uploads/{unique_filename}"

    storage = get_storage_service()
    file_path = storage.upload_bytes(content=content, key=key, content_type=file.content_type)

    file_id = str(uuid.uuid4())
    return file_id, file_path


def get_local_processing_path(stored_path: str) -> tuple[str, str | None]:
    """
    Return a local path for extraction and optional temp path to clean up.
    For local backend, temp path is None.
    """
    if not stored_path.startswith("s3://"):
        return stored_path, None

    parsed = urlparse(stored_path)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")
    settings = get_settings()
    s3_client = boto3.client("s3", region_name=settings.aws_region)

    suffix = "." + key.rsplit(".", 1)[-1] if "." in key else ""
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        s3_client.download_fileobj(bucket, key, tmp)
        return tmp.name, tmp.name