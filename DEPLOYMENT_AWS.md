# AWS Deployment Guide

## 1) Provision resources

- EC2 instance (Ubuntu 22.04, t3.small recommended).
- RDS PostgreSQL instance.
- S3 bucket for uploaded resumes.
- Optional CloudFront distribution for static frontend hosted in S3.

## 2) EC2 IAM and security

- Attach IAM role to EC2 with least privilege for target S3 bucket.
- Do not use static AWS keys on EC2.
- Allow inbound 80/443 to EC2 (or ALB).
- Allow PostgreSQL inbound from EC2 security group only.

## 3) App setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Set `.env` values:

- `DATABASE_URL` for RDS PostgreSQL.
- `STORAGE_BACKEND=s3`
- `S3_BUCKET_NAME=<bucket>`
- `AWS_REGION=<region>`

## 4) DB initialization

```bash
python create_db.py
```

## 5) Run API with Gunicorn

```bash
gunicorn app.main:app -c gunicorn_conf.py
```

## 6) Frontend migration to S3

- Upload `app/webPages` static assets to S3 static-hosting bucket.
- Update API base URL in frontend JS to EC2/ALB endpoint.
- Optional: place CloudFront in front of S3 for caching and TLS.

## 7) Health checks and logs

- Health endpoint: `GET /health`
- API logs are emitted to stdout/stderr for CloudWatch ingestion.
