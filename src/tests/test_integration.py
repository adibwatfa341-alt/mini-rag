"""Runs against the real Postgres from docker compose, in its own temporary database."""
import os
import subprocess
import sys
import uuid
from pathlib import Path
from types import SimpleNamespace

import psycopg2
import pytest
from celery.exceptions import Ignore
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker

pytestmark = pytest.mark.integration

SERVER = {
    "host": os.getenv("TEST_POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("TEST_POSTGRES_PORT", "5400")),
    "user": "postgres",
    "password": os.getenv("TEST_POSTGRES_PASSWORD", "postgres_password"),
}
MIGRATIONS = Path(__file__).resolve().parents[1] / "models" / "db_schemes" / "minirag"


def admin(sql):
    connection = psycopg2.connect(dbname="postgres", **SERVER)
    connection.autocommit = True
    connection.cursor().execute(sql)
    connection.close()


@pytest.fixture(scope="module")
def database():
    name = f"minirag_test_{uuid.uuid4().hex[:8]}"
    try:
        admin(f"CREATE DATABASE {name}")
    except psycopg2.OperationalError as error:
        pytest.skip(f"Postgres is not running: {error}")

    old = {k: v for k, v in os.environ.items() if k.startswith("POSTGRES_")}
    os.environ.update({
        "POSTGRES_HOST": SERVER["host"], "POSTGRES_PORT": str(SERVER["port"]),
        "POSTGRES_USERNAME": SERVER["user"], "POSTGRES_PASSWORD": SERVER["password"],
        "POSTGRES_MAIN_DATABASE": name,
    })
    try:
        subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=MIGRATIONS, check=True)
        yield name
    finally:
        for key in [k for k in os.environ if k.startswith("POSTGRES_")]:
            del os.environ[key]
        os.environ.update(old)
        admin(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
async def db_client(database):
    engine = create_async_engine(
        f"postgresql+asyncpg://{SERVER['user']}:{SERVER['password']}@{SERVER['host']}:{SERVER['port']}/{database}")
    yield sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


def fake_embed(text, document_type=None):
    texts = [text] if isinstance(text, str) else text
    return [[1.0, float(len(t) % 7), 0.5] for t in texts]


@pytest.fixture
def tasks(database, monkeypatch, tmp_path):
    """The real task code, with a fake embedding model and files in a temporary folder."""
    import tasks.data_indexing as indexing
    import tasks.file_processing as processing
    from controllers import ProjectController
    from stores.llm.providers import LocalEmbeddingProvider

    monkeypatch.setattr(LocalEmbeddingProvider, "embed_text",
                        lambda self, text, document_type=None: fake_embed(text))
    monkeypatch.setattr(ProjectController, "get_project_path", lambda self, project_id: str(tmp_path))
    return SimpleNamespace(process=processing._process_project_files, index=indexing._index_data_content,
                           module=processing, folder=tmp_path)


def task(task_id=None):
    return SimpleNamespace(request=SimpleNamespace(id=task_id or str(uuid.uuid4())))


async def add_file(tasks, db_client, project_id, name="note.txt", text="One. Two. Three. " * 20):
    from models.AssetModel import AssetModel
    from models.db_schemes import Asset
    from models.ProjectModel import ProjectModel

    (tasks.folder / name).write_text(text, encoding="utf-8")
    await (await ProjectModel.create_instance(db_client)).get_project_or_create_one(project_id)
    await (await AssetModel.create_instance(db_client)).create_asset(Asset(
        asset_project_id=project_id, asset_type="file", asset_name=name,
        asset_size=1, asset_config={"original_name": "My note.txt"}))


async def count(db_client, table):
    from sqlalchemy import text
    async with db_client() as session:
        return (await session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()


async def test_processing_and_indexing_twice_makes_no_duplicates(tasks, db_client):
    await add_file(tasks, db_client, 1)

    first = await tasks.process(task(), 1, None, 100, 20, 0)
    await tasks.index(task(), 1, 0)
    second = await tasks.process(task(), 1, None, 100, 20, 0)  # same arguments, new request
    await tasks.index(task(), 1, 0)
    await tasks.index(task(), 1, 0)

    assert first["inserted_chunks"] == second["inserted_chunks"] > 1
    assert await count(db_client, "chunks WHERE chunk_project_id = 1") == second["inserted_chunks"]
    assert await count(db_client, "collection_3_1") == second["inserted_chunks"]


async def test_retry_after_an_unexpected_error_really_runs(tasks, db_client, monkeypatch):
    await add_file(tasks, db_client, 2, name="two.txt")
    same_task = task()

    with monkeypatch.context() as broken:
        broken.setattr(tasks.module.ProcessController, "get_file_content",
                       lambda self, file_id: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            await tasks.process(same_task, 2, None, 100, 20, 0)

    result = await tasks.process(same_task, 2, None, 100, 20, 0)
    assert result["project_id"] == 2 and result["inserted_chunks"] > 1

    # Delivered once more after success: the stored result comes back, nothing runs
    assert await tasks.process(same_task, 2, None, 100, 20, 0) == result


async def test_a_task_that_is_still_running_is_not_started_again(tasks, db_client):
    from utils.idempotency_manager import IdempotencyManager

    await add_file(tasks, db_client, 3, name="three.txt")
    running = task()
    args = {"project_id": 3, "file_id": None, "chunk_size": 100, "overlap_size": 20, "do_reset": 0}
    await IdempotencyManager(db_client, None).create_task_record(
        "tasks.file_processing.process_project_files", args, running.request.id)

    with pytest.raises(Ignore):
        await tasks.process(running, 3, None, 100, 20, 0)


@pytest.mark.parametrize("method", ["cosine", "dot"])
async def test_pgvector_search_order_index_and_metadata(tasks, db_client, method):
    from sqlalchemy import text
    from models.ChunkModel import ChunkModel
    from stores.vectordb.providers import PGVectorProvider

    project_id, table = (4, "collection_3_4") if method == "cosine" else (5, "collection_3_5")
    await add_file(tasks, db_client, project_id, name=f"{method}.txt")
    await tasks.process(task(), project_id, None, 50, 0, 1)
    chunks = await (await ChunkModel.create_instance(db_client)).get_project_chunks(project_id)

    db = PGVectorProvider(db_client, default_vector_size=3, distance_method=method, index_threshold=2)
    await db.connect()
    await db.create_collection(table, 3, do_reset=True)
    ids = [c.chunk_id for c in chunks]
    vectors = [[1.0, i, 0.0] for i in range(len(ids))]
    assert await db.insert_many(table, [c.chunk_text for c in chunks], vectors,
                                [c.chunk_metadata for c in chunks], ids)

    query = [1.0, 0.0, 0.0] if method == "cosine" else [0.0, 1.0, 0.0]
    found = await db.search_by_vector(table, query, limit=3)
    expected = ids[:3] if method == "cosine" else ids[::-1][:3]
    assert [d.chunk_id for d in found] == expected
    assert [d.score for d in found] == sorted((d.score for d in found), reverse=True)
    assert found[0].metadata["source"] == "My note.txt"
    assert table in await db.list_all_collections()

    async with db_client() as session:
        await session.execute(text("SET enable_seqscan = off"))
        plan = "\n".join((await session.execute(text(
            f"EXPLAIN SELECT chunk_id, vector {db.distance_operator} '[1,0,0]' AS distance "
            f"FROM {table} ORDER BY distance ASC LIMIT 3"))).scalars())
    assert f"{table}_vector_idx" in plan

    assert not await db.insert_many(table, ["x"], [[1, 0, 0]], [None], [None])
    assert await db.search_by_vector("collection_3_999", query, limit=3) == []
    assert await db.get_collection_info("collection_3_999") is None
