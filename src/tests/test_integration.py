"""Runs against the real Postgres from docker compose, in its own temporary database."""
import asyncio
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
    "host": os.getenv("TEST_POSTGRES_HOST", "127.0.0.1"),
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


def task(task_id=None, retries=0, redelivered=False):
    return SimpleNamespace(request=SimpleNamespace(
        id=task_id or str(uuid.uuid4()), retries=retries, delivery_info={"redelivered": redelivered}))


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


async def test_file_list_shows_which_files_are_processed(tasks, db_client):
    from models.AssetModel import AssetModel
    await add_file(tasks, db_client, 90, name="done.txt")
    await add_file(tasks, db_client, 90, name="new.txt")
    done = await tasks.process(task(), 90, "done.txt", 100, 0, 0)

    records = await (await AssetModel.create_instance(db_client)).get_assets_with_chunk_ids(90, "file")
    assert [(asset.asset_name, len(chunk_ids)) for asset, chunk_ids in records] == [
        ("done.txt", done["inserted_chunks"]), ("new.txt", 0)]


async def test_retry_after_an_unexpected_error_really_runs(tasks, db_client, monkeypatch):
    await add_file(tasks, db_client, 2, name="two.txt")
    same_task = task()

    with monkeypatch.context() as broken:
        broken.setattr(tasks.module.ChunkModel, "replace_asset_chunks",
                       lambda self, **kwargs: 1 / 0)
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


async def test_requests_at_the_same_time_make_no_duplicates(tasks, db_client):
    await add_file(tasks, db_client, 10, name="ten.txt")

    results = await asyncio.gather(*(tasks.process(task(), 10, None, 100, 20, 0) for _ in range(4)))
    assert await count(db_client, "chunks WHERE chunk_project_id = 10") == results[0]["inserted_chunks"]

    await asyncio.gather(*(tasks.index(task(), 10, 0) for _ in range(4)))
    assert await count(db_client, "collection_3_10") == results[0]["inserted_chunks"]


async def test_a_bad_file_does_not_stop_the_others(tasks, db_client):
    await add_file(tasks, db_client, 11, name="broken.pdf", text="not a pdf")
    await add_file(tasks, db_client, 11, name="nul.txt", text="Before\x00 after.")
    await add_file(tasks, db_client, 11, name="good.txt")

    result = await tasks.process(task(), 11, None, 100, 20, 0)
    assert result["failed_files"] == ["broken.pdf"] and result["processed_files"] == 2
    assert await count(db_client, "chunks WHERE chunk_project_id = 11") == result["inserted_chunks"]


async def test_nothing_is_deleted_when_no_file_can_be_read(tasks, db_client):
    await add_file(tasks, db_client, 12, name="twelve.txt")
    first = await tasks.process(task(), 12, None, 100, 20, 0)
    (tasks.folder / "twelve.txt").unlink()

    with pytest.raises(Exception, match="No file could be read"):
        await tasks.process(task(), 12, None, 100, 20, 1)
    assert await count(db_client, "chunks WHERE chunk_project_id = 12") == first["inserted_chunks"]


async def test_reset_with_one_file_keeps_the_other_files(tasks, db_client):
    await add_file(tasks, db_client, 13, name="a13.txt")
    await add_file(tasks, db_client, 13, name="b13.txt")
    first = await tasks.process(task(), 13, None, 100, 20, 0)
    await tasks.index(task(), 13, 0)

    one = await tasks.process(task(), 13, "a13.txt", 100, 20, 1)
    await tasks.index(task(), 13, one["do_reset"])
    assert one["processed_files"] == 1 and one["do_reset"] == 0
    assert await count(db_client, "chunks WHERE chunk_project_id = 13") == first["inserted_chunks"]
    assert await count(db_client, "collection_3_13") == first["inserted_chunks"]


@pytest.mark.parametrize("project_id,again", [(14, {"retries": 1}), (15, {"redelivered": True})])
async def test_an_interrupted_task_runs_again(tasks, db_client, project_id, again):
    from utils.idempotency_manager import IdempotencyManager

    await add_file(tasks, db_client, project_id, name=f"{project_id}.txt")
    args = {"project_id": project_id, "file_id": None, "chunk_size": 100, "overlap_size": 20, "do_reset": 0}
    lost = str(uuid.uuid4())
    await IdempotencyManager(db_client, None).create_task_record(
        "tasks.file_processing.process_project_files", args, lost)

    result = await tasks.process(task(lost, **again), project_id, None, 100, 20, 0)
    assert result["inserted_chunks"] > 1


async def test_a_database_failure_does_not_hide_the_first_error(tasks, db_client, monkeypatch):
    from utils.idempotency_manager import IdempotencyManager

    await add_file(tasks, db_client, 16, name="16.txt")
    same_task, real = task(), IdempotencyManager.update_task_status

    async def no_failure_update(self, execution_id, status, result=None):
        if status == "FAILURE":
            raise ConnectionError("database is down")
        await real(self, execution_id, status, result)

    with monkeypatch.context() as broken:
        broken.setattr(IdempotencyManager, "update_task_status", no_failure_update)
        broken.setattr(tasks.module.ChunkModel, "replace_asset_chunks", lambda self, **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            await tasks.process(same_task, 16, None, 100, 20, 0)

    same_task.request.retries = 1
    assert (await tasks.process(same_task, 16, None, 100, 20, 0))["inserted_chunks"] > 1


async def test_parallel_first_requests_create_the_project_once(db_client):
    from models.ProjectModel import ProjectModel

    model = await ProjectModel.create_instance(db_client)
    projects = await asyncio.gather(*(model.get_project_or_create_one(20) for _ in range(8)))
    assert {p.project_id for p in projects} == {20} and projects[0].project_uuid


async def test_index_scan_returns_as_many_results_as_asked(tasks, db_client, monkeypatch):
    from sqlalchemy import event
    from models.ChunkModel import ChunkModel
    from stores.vectordb.providers import PGVectorProvider

    await add_file(tasks, db_client, 21, name="21.txt", text="Some words here. " * 600)
    await tasks.process(task(), 21, None, 50, 0, 0)
    model = await ChunkModel.create_instance(db_client)
    chunks = await model.get_project_chunks(21, page_size=200)
    assert len(chunks) == 200

    db = PGVectorProvider(db_client, default_vector_size=3, distance_method="cosine", index_threshold=2)
    await db.connect()
    await db.create_collection("collection_3_21", 3)
    assert await db.insert_many("collection_3_21", [c.chunk_text for c in chunks],
                                [[1.0, i, 0.0] for i in range(200)], [None] * 200, [c.chunk_id for c in chunks])

    # 200 rows are few enough for a full scan; force the index, as with a large project
    engine = db_client.kw["bind"].sync_engine
    event.listen(engine, "begin", lambda connection: connection.exec_driver_sql("SET LOCAL enable_seqscan = off"))
    assert len(await db.search_by_vector("collection_3_21", [1.0, 0.0, 0.0], limit=50)) == 50


async def test_one_file_is_indexed_without_the_others(tasks, db_client, monkeypatch):
    from models.AssetModel import AssetModel
    from stores.llm.providers import LocalEmbeddingProvider
    from stores.vectordb.providers import PGVectorProvider

    await add_file(tasks, db_client, 22, name="a22.txt")
    await add_file(tasks, db_client, 22, name="b22.txt")
    await tasks.process(task(), 22, "a22.txt", 100, 0, 0)
    b = await tasks.process(task(), 22, "b22.txt", 100, 0, 0)
    assert b["file_id"] == "b22.txt"

    embedded = []
    monkeypatch.setattr(LocalEmbeddingProvider, "embed_text",
                        lambda self, text, document_type=None: embedded.extend(text) or fake_embed(text))
    result = await tasks.index(task(), 22, b["do_reset"], b["file_id"])
    assert result["inserted_items_count"] == len(embedded) == b["inserted_chunks"]

    # The list has to tell the two files apart: only one can be found by a question
    records = await (await AssetModel.create_instance(db_client)).get_assets_with_chunk_ids(22, "file")
    db = PGVectorProvider(db_client, default_vector_size=3)
    indexed = await db.get_existing_ids("collection_3_22", [i for _, ids in records for i in ids])
    assert [(a.asset_name, indexed.issuperset(ids)) for a, ids in records] == [("a22.txt", False), ("b22.txt", True)]
    assert await db.get_existing_ids("collection_3_999", [1]) == set()


async def test_reset_keeps_the_chunks_of_files_it_did_not_read(tasks, db_client):
    await add_file(tasks, db_client, 23, name="a23.txt")
    await add_file(tasks, db_client, 23, name="gone23.txt")
    first = await tasks.process(task(), 23, None, 100, 0, 0)
    (tasks.folder / "gone23.txt").unlink()

    again = await tasks.process(task(), 23, None, 100, 0, 1)
    assert again["failed_files"] == ["gone23.txt"] and again["do_reset"] == 1
    assert await count(db_client, "chunks WHERE chunk_project_id = 23") == first["inserted_chunks"]
    await tasks.index(task(), 23, again["do_reset"])
    assert await count(db_client, "collection_3_23") == first["inserted_chunks"]


async def test_chunks_deleted_meanwhile_do_not_hide_others(tasks, db_client):
    from models.ChunkModel import ChunkModel

    await add_file(tasks, db_client, 24, name="a24.txt")
    await add_file(tasks, db_client, 24, name="b24.txt")
    await tasks.process(task(), 24, None, 50, 0, 0)
    model = await ChunkModel.create_instance(db_client)
    everything = [c.chunk_id for c in await model.get_project_chunks(24, page_size=1000)]

    page = await model.get_project_chunks(24, page_size=3)
    async def no_vectors(chunk_ids): pass
    await model.replace_asset_chunks(page[0].chunk_asset_id, [], no_vectors)
    rest = await model.get_project_chunks(24, after_id=page[-1].chunk_id, page_size=1000)
    b_chunks = [c.chunk_id for c in rest]
    assert b_chunks and b_chunks == everything[-len(b_chunks):]
    assert len(b_chunks) == await model.get_total_chunks_count(24)


@pytest.mark.parametrize("project_id,size,indexed", [(25, 3072, True), (26, 4096, False)])
async def test_large_vectors_can_be_stored_and_searched(tasks, db_client, project_id, size, indexed):
    from sqlalchemy import text
    from models.ChunkModel import ChunkModel
    from stores.vectordb.providers import PGVectorProvider

    await add_file(tasks, db_client, project_id, name=f"{project_id}.txt")
    await tasks.process(task(), project_id, None, 50, 0, 0)
    chunks = await (await ChunkModel.create_instance(db_client)).get_project_chunks(project_id)
    ids, table = [c.chunk_id for c in chunks], f"collection_{size}_{project_id}"
    vector = lambda i: [1.0, float(i)] + [0.0] * (size - 2)

    db = PGVectorProvider(db_client, default_vector_size=size, distance_method="cosine", index_threshold=2)
    await db.connect()
    await db.create_collection(table, size)
    assert await db.insert_many(table, [c.chunk_text for c in chunks], [vector(i) for i in range(len(ids))], None, ids)
    assert [d.chunk_id for d in await db.search_by_vector(table, vector(0), limit=3)] == ids[:3]
    assert await db.is_index_existed(table) is indexed

    if indexed:
        async with db_client() as session:
            await session.execute(text("SET enable_seqscan = off"))
            plan = "\n".join((await session.execute(text(
                f"EXPLAIN SELECT chunk_id, {db._compared_column} <=> CAST(:v AS {db.compared_type}) AS distance "
                f"FROM {table} ORDER BY distance ASC LIMIT 3"), {"v": str(vector(0))})).scalars())
        assert f"{table}_vector_idx" in plan


async def test_a_task_that_keeps_killing_its_worker_stops(tasks, db_client):
    from utils.idempotency_manager import MAX_REDELIVERIES, WorkerLostTooOften

    await add_file(tasks, db_client, 27, name="27.txt")
    await tasks.process(task(), 27, None, 100, 0, 0)
    again = task(redelivered=True)
    for _ in range(MAX_REDELIVERIES):
        await tasks.index(again, 27, 0)
    with pytest.raises(WorkerLostTooOften):
        await tasks.index(again, 27, 0)
    await tasks.index(task(redelivered=True), 27, 0)  # another task has its own count
    with pytest.raises(WorkerLostTooOften):
        for _ in range(MAX_REDELIVERIES + 1):
            await tasks.process(again, 27, None, 100, 0, 0)
