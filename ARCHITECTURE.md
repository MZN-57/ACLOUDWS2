# Production Architecture (AWS)

## Components

- Frontend: Static site on S3 (+ optional CloudFront CDN).
- API: FastAPI on EC2 behind Nginx/ALB, served with Gunicorn/Uvicorn workers.
- ML: Local HuggingFace model with lazy loading (first inference), CPU-friendly config.
- Database: PostgreSQL on RDS via SQLAlchemy URL abstraction.
- File storage: Local or S3 through pluggable storage service selected by environment.

## Request flow

1. User uploads resume via `/upload`.
2. API stores file in local disk or S3 (based on `STORAGE_BACKEND`).
3. Metadata is saved in DB (`file_id`, `file_path`).
4. `/predict/{file_id}` fetches file metadata, materializes local file if source is S3, then runs extraction.
5. NLP pipeline lazily loads model on first inference and reuses singleton bundle afterwards.

## Compatibility mode

- Local development remains supported by defaults:
  - SQLite database
  - local `files/` storage
  - same route contracts
- AWS mode is enabled by `.env` only, with no route changes.
