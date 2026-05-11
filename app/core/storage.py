from pathlib import Path
from app.core.config import get_settings
from app.services.storage.factory import get_storage_service


def upload_file_to_s3(file_path: str, object_name: str | None = None):
    """
    Backward-compatible wrapper.
    Uses configured storage backend and returns storage URI/path.
    """
    path_obj = Path(file_path)
    key = object_name or path_obj.name
    content = path_obj.read_bytes()
    storage = get_storage_service()
    return storage.upload_bytes(content=content, key=key)


def delete_file_from_s3(object_name: str):
    """
    Backward-compatible no-op delete result.
    Kept for compatibility with legacy callers.
    """
    settings = get_settings()
    if settings.storage_backend.lower() == "s3":
        # Optional delete can be implemented when required by routes.
        return True
    return True