import boto3
from botocore.exceptions import ClientError
from app.core.config import get_settings
from app.services.storage.interface import StorageService


class S3StorageService(StorageService):
    def __init__(self) -> None:
        settings = get_settings()
        self.bucket = settings.s3_bucket_name
        self.client = boto3.client("s3", region_name=settings.aws_region)

    def upload_bytes(self, content: bytes, key: str, content_type: str | None = None) -> str:
        extra = {"ContentType": content_type} if content_type else {}
        self.client.put_object(Bucket=self.bucket, Key=key, Body=content, **extra)
        return f"s3://{self.bucket}/{key}"

    def exists(self, key: str) -> bool:
        try:
            self.client.head_object(Bucket=self.bucket, Key=key)
            return True
        except ClientError:
            return False

    def resolve_path(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"
