from app.core.config import get_settings
from app.services.storage.interface import StorageService
from app.services.storage.local_storage import LocalStorageService
from app.services.storage.s3_storage import S3StorageService


def get_storage_service() -> StorageService:
    settings = get_settings()
    if settings.storage_backend.lower() == "s3":
        return S3StorageService()
    return LocalStorageService()
