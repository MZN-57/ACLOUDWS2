from pathlib import Path
from app.core.config import get_settings
from app.services.storage.interface import StorageService


class LocalStorageService(StorageService):
    def __init__(self) -> None:
        settings = get_settings()
        self.base_dir = Path(settings.local_files_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def upload_bytes(self, content: bytes, key: str, content_type: str | None = None) -> str:
        file_path = self.base_dir / key
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(content)
        return str(file_path.as_posix())

    def exists(self, key: str) -> bool:
        return (self.base_dir / key).exists()

    def resolve_path(self, key: str) -> str:
        return str((self.base_dir / key).as_posix())
