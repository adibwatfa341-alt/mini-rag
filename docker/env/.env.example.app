APP_NAME="mini-RAG"
APP_VERSION="1.0"

FILE_ALLOWED_TYPES=["text/plain", "application/pdf"]
FILE_MAX_SIZE=10
FILE_DEFAULT_CHUNK_SIZE=512000

POSTGRES_USERNAME="postgres"
POSTGRES_PASSWORD="postgres_password"
POSTGRES_HOST="pgvector"
POSTGRES_PORT=5432
POSTGRES_MAIN_DATABASE="minirag"

# ========================= LLM Config =========================
# Generation: OPENAI (or any OpenAI-compatible server through OPENAI_API_URL) or COHERE
# Embedding: LOCAL (no API key), COHERE or OPENAI
GENERATION_BACKEND="OPENAI"
EMBEDDING_BACKEND="LOCAL"

OPENAI_API_KEY="your-key"
OPENAI_API_URL=""
COHERE_API_KEY="your-key"

GENERATION_MODEL_ID="gpt-4o-mini"

# For COHERE: embed-multilingual-v3.0 with size 1024
EMBEDDING_MODEL_ID="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
EMBEDDING_MODEL_SIZE=384

INPUT_DEFAULT_MAX_CHARACTERS=2048
GENERATION_DEFAULT_MAX_TOKENS=1000
GENERATION_DEFAULT_TEMPERATURE=0.1
# One try; there may be two. Keep proxy_read_timeout in docker/nginx/default.conf above both
LLM_TIMEOUT_SECONDS=120

# ========================= Vector DB Config =========================
# PGVECTOR or QDRANT. QDRANT_URL empty = local folder (single process only)
VECTOR_DB_BACKEND="PGVECTOR"
VECTOR_DB_PATH="qdrant_db"
QDRANT_URL="http://qdrant:6333"
VECTOR_DB_DISTANCE_METHOD="cosine"
VECTOR_DB_PGVEC_INDEX_THRESHOLD=100

# ========================= Template Config =========================
PRIMARY_LANG="ar"
DEFAULT_LANG="en"

# ========================= Celery Task Queue Config =========================
CELERY_BROKER_URL="amqp://minirag_user:minirag_rabbitmq_2222@rabbitmq:5672/minirag_vhost"
CELERY_RESULT_BACKEND="redis://:minirag_redis_2222@redis:6379/0"
CELERY_TASK_SERIALIZER="json"
CELERY_TASK_TIME_LIMIT=600
# true: a task whose worker is lost runs again on another one
CELERY_TASK_ACKS_LATE=true
CELERY_WORKER_CONCURRENCY=2
CELERY_FLOWER_PASSWORD="minirag_flower_2222"
