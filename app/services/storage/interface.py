from abc import ABC, abstractmethod


class StorageService(ABC):
    @abstractmethod
    def upload_bytes(self, content: bytes, key: str, content_type: str | None = None) -> str:
        raise NotImplementedError

    @abstractmethod
    def exists(self, key: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def resolve_path(self, key: str) -> str:
        raise NotImplementedError
