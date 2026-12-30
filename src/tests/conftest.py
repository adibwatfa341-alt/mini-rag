import os

# The settings come from here, never from a real .env with real keys
os.environ.update({
    "APP_NAME": "test", "APP_VERSION": "0",
    "FILE_ALLOWED_TYPES": '["text/plain", "application/pdf"]',
    "FILE_MAX_SIZE": "10", "FILE_DEFAULT_CHUNK_SIZE": "512000",
    "OPENAI_API_KEY": "test", "COHERE_API_KEY": "test",
    "GENERATION_BACKEND": "OPENAI", "EMBEDDING_BACKEND": "LOCAL",
    "EMBEDDING_MODEL_SIZE": "3", "VECTOR_DB_BACKEND": "PGVECTOR",
    "CELERY_BROKER_URL": "memory://", "CELERY_RESULT_BACKEND": "cache+memory://",
})
