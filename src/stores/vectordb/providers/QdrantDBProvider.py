import logging
from typing import List

from qdrant_client import QdrantClient, models

from models.db_schemes import RetrievedDocument
from ..VectorDBEnums import DistanceMethodEnums
from ..VectorDBInterface import VectorDBInterface


class QdrantDBProvider(VectorDBInterface):

    def __init__(self, db_client: str, default_vector_size: int = 786,
                 distance_method: str = None, index_threshold: int = 100, url: str = None):

        self.client = None
        self.db_client = db_client
        self.url = url
        self.distance_method = models.Distance.COSINE
        self.default_vector_size = default_vector_size

        if distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = models.Distance.DOT

        self.logger = logging.getLogger('uvicorn')

    async def connect(self):
        # The local folder is locked by one process, so the API and the worker
        # together need a Qdrant server (QDRANT_URL).
        if self.url:
            self.client = QdrantClient(url=self.url)
        else:
            self.client = QdrantClient(path=self.db_client)

    async def disconnect(self):
        if self.client:
            self.client.close()
        self.client = None

    async def is_collection_existed(self, collection_name: str) -> bool:
        return self.client.collection_exists(collection_name=collection_name)

    async def list_all_collections(self) -> List:
        return [c.name for c in self.client.get_collections().collections]

    async def get_collection_info(self, collection_name: str) -> dict:
        if not await self.is_collection_existed(collection_name):
            return None

        info = self.client.get_collection(collection_name=collection_name)
        return {
            "table_info": {"tablename": collection_name, "status": info.status.value},
            "record_count": info.points_count,
        }

    async def delete_collection(self, collection_name: str):
        if await self.is_collection_existed(collection_name):
            self.logger.info(f"Deleting collection: {collection_name}")
            return self.client.delete_collection(collection_name=collection_name)
        return False

    async def create_collection(self, collection_name: str,
                                embedding_size: int,
                                do_reset: bool = False):
        if do_reset:
            await self.delete_collection(collection_name=collection_name)

        if await self.is_collection_existed(collection_name):
            return False

        self.logger.info(f"Creating new Qdrant collection: {collection_name}")
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(size=embedding_size, distance=self.distance_method),
        )
        return True

    async def insert_one(self, collection_name: str, text: str, vector: list,
                         metadata: dict = None, record_id: int = None):
        return await self.insert_many(
            collection_name=collection_name, texts=[text], vectors=[vector],
            metadata=[metadata], record_ids=[record_id],
        )

    async def insert_many(self, collection_name: str, texts: list,
                          vectors: list, metadata: list = None,
                          record_ids: list = None, batch_size: int = 50):

        if not await self.is_collection_existed(collection_name):
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False

        if metadata is None:
            metadata = [None] * len(texts)

        if record_ids is None or not (len(texts) == len(vectors) == len(metadata) == len(record_ids)):
            self.logger.error(f"Invalid data items for collection: {collection_name}")
            return False

        points = [
            models.PointStruct(id=record_id, vector=vector, payload={"text": text, "metadata": meta})
            for text, vector, meta, record_id in zip(texts, vectors, metadata, record_ids)
        ]

        # The point id is the chunk id, so inserting again replaces the old point.
        for i in range(0, len(points), batch_size):
            self.client.upsert(collection_name=collection_name, points=points[i:i + batch_size], wait=True)

        return True

    async def delete_by_ids(self, collection_name: str, record_ids: list):
        if not record_ids or not await self.is_collection_existed(collection_name):
            return False

        self.client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=record_ids),
            wait=True,
        )
        return True

    async def get_existing_ids(self, collection_name: str, record_ids: list) -> set:
        """Which of these chunks have a vector."""
        if not record_ids or not await self.is_collection_existed(collection_name):
            return set()

        existing = set()
        for i in range(0, len(record_ids), 1000):
            points = self.client.retrieve(collection_name=collection_name, ids=record_ids[i:i + 1000],
                                          with_payload=False, with_vectors=False)
            existing.update(point.id for point in points)
        return existing

    async def search_by_vector(self, collection_name: str, vector: list, limit: int = 5):

        if not await self.is_collection_existed(collection_name):
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return []

        results = self.client.search(
            collection_name=collection_name,
            query_vector=vector,
            limit=limit,
        )

        return [
            RetrievedDocument(
                chunk_id=result.id,
                text=result.payload["text"],
                metadata=result.payload.get("metadata") or {},
                score=result.score,
            )
            for result in results
        ]
