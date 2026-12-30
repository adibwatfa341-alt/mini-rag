# mini-rag

Ask questions about your own TXT and PDF files, in Arabic or English, and get an answer that shows **which file and page it came from**.

[![Tests](https://github.com/adibwatfa341-alt/mini-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/adibwatfa341-alt/mini-rag/actions/workflows/tests.yml)
![Python 3.10](https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL + PGVector](https://img.shields.io/badge/PostgreSQL-PGVector-4169E1?logo=postgresql&logoColor=white)
![Docker Compose](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

[How it works](#how-it-works) · [Results](#retrieval-results) · [Run it](#run-it-with-docker) · [API](#api) · [Tests](#tests) · [Limits](#limits)

![An Arabic question answered from a library document, with the two passages it came from](docs/answer-ar.png)

<details>
<summary>The same page with an English question</summary>

![An English question answered from a trail guide, with its source](docs/answer-en.png)

</details>

## What it does

- **Answers with sources:** every answer lists the file, the page and the text it was taken from.
- **Arabic and English:** splitting, prompts and the page work in both, also when the question and the file are in different languages.
- **Works in the background:** uploads are split and indexed by Celery workers, and a task whose worker dies runs again.
- **Your choice of model:** Cohere or any OpenAI-compatible API for the answers, and local embeddings that need no API key.
- **Two vector stores:** PGVector or Qdrant, behind one interface.

## How it works

```mermaid
flowchart LR
    A[Upload TXT / PDF] --> B[Celery: split by sentence, keep the page]
    B --> C[Embed: local model, Cohere or OpenAI]
    C --> D[(PGVector or Qdrant)]
    Q[Question] --> D
    D --> E[LLM answers from the found text]
    E --> F[Answer + file, page, score]
```

An answer looks like this:

```json
{
  "signal": "rag_answer_success",
  "answer": "No, open fires are forbidden all year [1].",
  "is_cut": false,
  "sources": [
    {"number": 1, "cited": true, "source": "Cedar trail.pdf", "page": 3, "score": 0.73, "chunk_id": 9, "text": "..."}
  ]
}
```

`cited` is true when the answer refers to that source by its number. `is_cut` is true when the answer reached the token limit before its end.

## Where it started, and what I changed

I learned RAG with the Arabic [mini-RAG course](https://github.com/bakrianoo/mini-rag) by Abu Bakr Soliman (Apache License 2.0). The architecture comes from that course: I wrote lessons 1 to 7 step by step (see the first commits), then imported the code of lesson 17 as a base. The commits after the import are what is different here:

**New**
- Answers list their sources: file name, page number, score, and whether the answer cited them.
- A splitter that cuts at sentence ends, with Arabic punctuation (`؟ ؛`), and works on PDF text and very long lines.
- Embeddings on the CPU without an API key (`EMBEDDING_BACKEND="LOCAL"`).
- Measured retrieval (below) and automated tests.

**Fixed**
- The app containers ran the migrations and then stopped. Migrations now run once, in their own service.
- A failed task was marked as still running, so its retry was skipped.
- The same processing request could not run twice, and running it again, or twice at the same moment, duplicated chunks and vectors.
- A task whose worker was lost did not run again, and one unreadable file stopped the whole project.
- Cohere embedded questions as if they were documents, and its prompt was cut before the question.
- The PGVector query could not use the HNSW index.
- The Qdrant backend did not work.
- The `file_id` returned by the upload was not accepted by the processing endpoint.

## Retrieval results

40 questions (20 Arabic and 16 English in the language of the document, 4 across languages) on 6 short documents. Hit@k means the text that answers the question is inside the first k chunks. Model: `paraphrase-multilingual-MiniLM-L12-v2`.

Text as it comes out of a PDF, with a line break every 70 characters:

| Splitter | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| Course, size 100 (its default) | 59 | 50% | 72% | 78% | 0.62 |
| Course, size 500 | 17 | 55% | 85% | 95% | 0.71 |
| **Mine, size 250 (default here)** | 36 | **72%** | 85% | **95%** | **0.81** |

Clean text with one paragraph per line:

| Splitter | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR |
|---|---|---|---|---|---|
| Course, size 100 (its default) | 36 | 72% | 88% | 92% | 0.82 |
| **Mine, size 250 (default here)** | 36 | 70% | 85% | 95% | 0.80 |

What this says: on clean text the two are about the same. The gain is on PDF text, where the course splitter depends on the line breaks. One question is 2.5 points, and I wrote the documents and questions for this test, so small differences mean nothing. The model reads 128 tokens at a time, so longer chunks are embedded in parts and averaged. Run it on your own files before trusting a number.

```bash
cd src
python -m evaluation.run
```

It needs no database and no API key. The data is in `src/evaluation/data`.

## Run it with Docker

```bash
cd docker/env
for f in app postgres grafana postgres-exporter rabbitmq redis; do cp .env.example.$f .env.$f; done
# put your OPENAI_API_KEY in .env.app, and change the passwords
cd ..
docker compose up -d --build
```

- The page: http://localhost (upload a file, ask, see the answer with its sources). It opens project 1; `?project=2` opens another
- API docs: http://localhost:8000/docs
- Flower (tasks): http://localhost:5555, user `admin`

The first indexing downloads the embedding model (about 220 MB). See [docker/README.md](docker/README.md) for monitoring and volumes.

## Run it for development

Python 3.10. On Windows, add `--pool=solo` to the worker command.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r src/requirements-dev.txt
cd docker && docker compose up -d pgvector rabbitmq redis
cd ../src && cp .env.example .env                      # put your keys here
(cd models/db_schemes/minirag && alembic upgrade head)

uvicorn main:app --reload --port 8000
python -m celery -A celery_app worker --queues=default,file_processing,data_indexing --loglevel=info
```

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/api/v1/data/upload/{project_id}` | Upload a file, returns `file_id` |
| POST | `/api/v1/data/process/{project_id}` | Split one file (`file_id`) or all files |
| POST | `/api/v1/data/process-and-push/{project_id}` | Split and index in one go |
| GET | `/api/v1/data/files/{project_id}` | The files, how many chunks each has and how many of them are indexed |
| GET | `/api/v1/data/tasks/{workflow_task_id}` | Is a process-and-push request processing, retrying, failed (with the reason) or ready |
| POST | `/api/v1/nlp/index/push/{project_id}` | Index the chunks |
| GET | `/api/v1/nlp/index/info/{project_id}` | Index size |
| POST | `/api/v1/nlp/index/search/{project_id}` | Search only |
| POST | `/api/v1/nlp/index/answer/{project_id}` | Answer with sources |

A Postman collection is in `src/assets/mini-rag.postman_collection.json`.

## Project layout

```
docker/            Docker Compose, nginx, Prometheus, env examples
docs/              Screenshots
src/
  main.py          FastAPI app
  celery_app.py    Celery app and queues
  routes/          Endpoints and request schemas
  controllers/     Upload, splitting, search and answers
  tasks/           Background processing and indexing
  models/          Database models and migrations
  stores/          LLM providers, vector stores and prompts
  static/          The web page
  evaluation/      Retrieval test: questions, documents, runner
  tests/           Unit and integration tests
```

## Tests

```bash
cd src
pytest                          # the integration tests need the pgvector container
pytest -m "not integration"     # without Docker
```

Both run on GitHub Actions on every push, with a real PGVector database.

## Limits

- No login and no rate limit: do not put it on the open internet as it is. Other devices on your network can open port 80; every other port is for this computer only.
- Scanned PDFs without a text layer are not read (no OCR).
- Search is by meaning only, so exact codes such as `E04` can rank below similar text.

## License

Apache License 2.0, the same as the course. See [LICENSE](LICENSE).
