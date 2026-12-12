# Resume Entity Extraction API (NER on AWS)

A FastAPI service that extracts structured information from resumes using a fine-tuned **BERT Named Entity Recognition** model, with a web dashboard and a production deployment path on **AWS** (EC2, S3, RDS).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![AWS](https://img.shields.io/badge/AWS-232F3E?logo=amazonwebservices&logoColor=white)

## Overview

Upload a resume (PDF) and the API returns the entities found in it, such as the candidate's name, skills, companies, job titles, education and certifications.

- **Model:** `dslim/bert-base-NER` fine-tuned with **LoRA** (PEFT, r=32) for token classification on resume-specific labels.
- **Entities:** `PERSON`, `EMAIL`, `LOCATION`, `SKILL`, `EXPERTISE`, `COMPANY`, `DESIGNATION`, `EXPERIENCE`, `EDUCATION`, `CERTIFICATION`, `LANGUAGE`, `ACTION`, `COLLABORATION` and more.
- **Text extraction:** pdfplumber, with pypdf as a fallback.
- **Frontend:** static HTML pages (dashboard, analyze, history) served by the API or hosted on S3.

## Architecture

```
Client ──► FastAPI (Gunicorn/Uvicorn on EC2)
              │
              ├── /upload ─────► Storage (local disk or S3) + metadata in DB (SQLite or RDS PostgreSQL)
              └── /predict/{id} ─► Text extraction ─► BERT + LoRA NER (lazy-loaded, CPU) ─► entities
```

- **Pluggable storage:** `STORAGE_BACKEND=local|s3`, selected by environment.
- **Database:** SQLAlchemy, so the same code runs on SQLite locally and PostgreSQL on RDS.
- **Model loading:** loaded once on the first request and reused, which keeps startup fast and memory low.
- **Small instances:** CPU-only PyTorch and pinned dependencies keep the service stable on a 1 GB EC2 instance.

See [ARCHITECTURE.md](ARCHITECTURE.md) and [DEPLOYMENT_AWS.md](DEPLOYMENT_AWS.md) for details.

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/upload` | Upload a resume file; returns a `file_id` |
| `POST` | `/predict/{file_id}` | Run entity extraction on an uploaded file |
| `GET` | `/health` | Health check |
| `GET` | `/`, `/dashboard`, `/analyze`, `/history` | Web interface |

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
python create_db.py
uvicorn app.main:app --reload
```

Then open http://localhost:8000.

## Deploy on AWS

```bash
# on EC2, with .env pointing to RDS and S3
python create_db.py
gunicorn app.main:app -c gunicorn_conf.py
```

The full guide (IAM role, security groups, S3 static frontend, CloudFront) is in [DEPLOYMENT_AWS.md](DEPLOYMENT_AWS.md).

## Project structure

```
app/
├── main.py              # FastAPI app and page routes
├── routes/              # /upload and /predict endpoints
├── services/            # NLP, text extraction, file and storage services (local / S3)
├── model/               # LoRA adapter, tokenizer and label config
├── db/                  # SQLAlchemy setup
├── notebook/            # Model training notebook
└── webPages/            # Frontend
```

## Tech stack

FastAPI · Hugging Face Transformers · PEFT (LoRA) · PyTorch · SQLAlchemy · PostgreSQL · boto3 · Gunicorn · AWS EC2 / S3 / RDS
