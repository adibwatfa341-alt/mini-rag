from ..VectorDBInterface import VectorDBInterface
from ..VectorDBEnums import (DistanceMethodEnums, PgVectorTableSchemeEnums, 
                             PgVectorDistanceMethodEnums, PgVectorIndexTypeEnums,
                             PgVectorOperatorEnums)
import logging
from typing import List
from models.db_schemes import RetrievedDocument
from sqlalchemy.sql import text as sql_text
import json

# The most dimensions an HNSW index accepts, for each pgvector type
MAX_INDEXED_VECTOR = 2000
MAX_INDEXED_HALFVEC = 4000

class PGVectorProvider(VectorDBInterface):

    def __init__(self, db_client, default_vector_size: int = 786,
                       distance_method: str = None, index_threshold: int=100):
        
        self.db_client = db_client
        self.default_vector_size = default_vector_size
        
        self.index_threshold = index_threshold

        self.is_dot = distance_method == DistanceMethodEnums.DOT.value
        if self.is_dot:
            self.distance_method = PgVectorDistanceMethodEnums.DOT.value
            self.distance_operator = PgVectorOperatorEnums.DOT.value
        else:
            self.distance_method = PgVectorDistanceMethodEnums.COSINE.value
            self.distance_operator = PgVectorOperatorEnums.COSINE.value

        # Larger vectors are indexed (and so compared) in half precision. Above that there
        # is no index, and a search reads the whole table.
        self.can_index = default_vector_size is None or default_vector_size <= MAX_INDEXED_HALFVEC
        self.compared_type = "vector"
        if self.can_index and default_vector_size and default_vector_size > MAX_INDEXED_VECTOR:
            self.compared_type = f"halfvec({default_vector_size})"
            self.distance_method = self.distance_method.replace("vector_", "halfvec_")

        # NLPController names the tables collection_{vector_size}_{project_id}
        self.pgvector_table_prefix = "collection_"

        self.logger = logging.getLogger("uvicorn")
        self.default_index_name = lambda collection_name: f"{collection_name}_vector_idx"


    async def connect(self):
        async with self.db_client() as session:
            try:
                # Check if vector extension already exists
                result = await session.execute(sql_text(
                    "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
                ))
                extension_exists = result.scalar_one_or_none()
                
                if not extension_exists:
                    # Only create if it doesn't exist
                    await session.execute(sql_text("CREATE EXTENSION vector"))
                    await session.commit()
            except Exception as e:
                # If extension already exists or any other error, just log and continue
                self.logger.warning(f"Vector extension setup: {str(e)}")
                await session.rollback()

    async def disconnect(self):
        pass

    async def is_collection_existed(self, collection_name: str) -> bool:

        record = None
        async with self.db_client() as session:
            async with session.begin():
                list_tbl = sql_text(f'SELECT 1 FROM pg_tables WHERE tablename = :collection_name')
                results = await session.execute(list_tbl, {"collection_name": collection_name})
                record = results.scalar_one_or_none()

        return bool(record)
    
    async def list_all_collections(self) -> List:
        records = []
        async with self.db_client() as session:
            async with session.begin():
                list_tbl = sql_text('SELECT tablename FROM pg_tables WHERE starts_with(tablename, :prefix)')
                results = await session.execute(list_tbl, {"prefix": self.pgvector_table_prefix})
                records = results.scalars().all()
        
        return records
    
    async def get_collection_info(self, collection_name: str) -> dict:
        if not await self.is_collection_existed(collection_name=collection_name):
            return None

        async with self.db_client() as session:
            async with session.begin():
                
                table_info_sql = sql_text(f'''
                    SELECT schemaname, tablename, tableowner, tablespace, hasindexes 
                    FROM pg_tables 
                    WHERE tablename = :collection_name
                ''')

                count_sql = sql_text(f'SELECT COUNT(*) FROM {collection_name}')

                table_info = await session.execute(table_info_sql, {"collection_name": collection_name})
                record_count = await session.execute(count_sql)

                table_data = table_info.fetchone()
                if not table_data:
                    return None
                
                return {
                    "table_info": {
                        "schemaname": table_data[0],
                        "tablename": table_data[1],
                        "tableowner": table_data[2],
                        "tablespace": table_data[3],
                        "hasindexes": table_data[4],
                    },
                    "record_count": record_count.scalar_one(),
                }
            
    async def delete_collection(self, collection_name: str):
        async with self.db_client() as session:
            async with session.begin():
                self.logger.info(f"Deleting collection: {collection_name}")

                delete_sql = sql_text(f'DROP TABLE IF EXISTS {collection_name}')
                await session.execute(delete_sql)
                await session.commit()
        
        return True

    async def create_collection(self, collection_name: str,
                                      embedding_size: int,
                                      do_reset: bool = False):
        
        if do_reset:
            _ = await self.delete_collection(collection_name=collection_name)

        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.info(f"Creating collection: {collection_name}")
            async with self.db_client() as session:
                async with session.begin():
                    await self._lock(session, collection_name)
                    create_sql = sql_text(
                        f'CREATE TABLE IF NOT EXISTS {collection_name} ('
                            f'{PgVectorTableSchemeEnums.ID.value} bigserial PRIMARY KEY,'
                            f'{PgVectorTableSchemeEnums.TEXT.value} text, '
                            f'{PgVectorTableSchemeEnums.VECTOR.value} vector({embedding_size}), '
                            f'{PgVectorTableSchemeEnums.METADATA.value} jsonb DEFAULT \'{{}}\', '
                            f'{PgVectorTableSchemeEnums.CHUNK_ID.value} integer, '
                            f'FOREIGN KEY ({PgVectorTableSchemeEnums.CHUNK_ID.value}) REFERENCES chunks(chunk_id) ON DELETE CASCADE'
                        ')'
                    )
                    await session.execute(create_sql)
            
            return True

        return False
    
    async def is_index_existed(self, collection_name: str) -> bool:
        index_name = self.default_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                check_sql = sql_text(f""" 
                                    SELECT 1 
                                    FROM pg_indexes 
                                    WHERE tablename = :collection_name
                                    AND indexname = :index_name
                                    """)
                results = await session.execute(check_sql, {"index_name": index_name, "collection_name": collection_name})
                
                return bool(results.scalar_one_or_none())
            
    @property
    def _compared_column(self):
        """The indexed expression. A search has to use the same one, or it does not use the index."""
        column = PgVectorTableSchemeEnums.VECTOR.value
        return column if self.compared_type == "vector" else f"CAST({column} AS {self.compared_type})"

    async def create_vector_index(self, collection_name: str,
                                        index_type: str = PgVectorIndexTypeEnums.HNSW.value):
        if not self.can_index:
            return False

        is_index_existed = await self.is_index_existed(collection_name=collection_name)
        if is_index_existed:
            return False
        
        async with self.db_client() as session:
            async with session.begin():
                await self._lock(session, collection_name)
                count_sql = sql_text(f'SELECT COUNT(*) FROM {collection_name}')
                result = await session.execute(count_sql)
                records_count = result.scalar_one()

                if records_count < self.index_threshold:
                    return False
                
                self.logger.info(f"START: Creating vector index for collection: {collection_name}")
                
                index_name = self.default_index_name(collection_name)
                create_idx_sql = sql_text(
                                            f'CREATE INDEX IF NOT EXISTS {index_name} ON {collection_name} '
                                            f'USING {index_type} (({self._compared_column}) {self.distance_method})'
                                          )

                await session.execute(create_idx_sql)

                self.logger.info(f"END: Created vector index for collection: {collection_name}")

    async def reset_vector_index(self, collection_name: str, 
                                       index_type: str = PgVectorIndexTypeEnums.HNSW.value) -> bool:
        
        index_name = self.default_index_name(collection_name)
        async with self.db_client() as session:
            async with session.begin():
                drop_sql = sql_text(f'DROP INDEX IF EXISTS {index_name}')
                await session.execute(drop_sql)
        
        return await self.create_vector_index(collection_name=collection_name, index_type=index_type)

    
    async def insert_one(self, collection_name: str, text: str, vector: list,
                         metadata: dict = None, record_id: int = None):
        return await self.insert_many(
            collection_name=collection_name, texts=[text], vectors=[vector],
            metadata=[metadata], record_ids=[record_id],
        )

    async def insert_many(self, collection_name: str, texts: list,
                         vectors: list, metadata: list = None,
                         record_ids: list = None, batch_size: int = 50):
        
        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.error(f"Can not insert new records to non-existed collection: {collection_name}")
            return False
        
        if not metadata or len(metadata) == 0:
            metadata = [None] * len(texts)

        # record_ids are chunk ids: each vector row must point to its chunk
        if (not record_ids or None in record_ids
                or not (len(texts) == len(vectors) == len(metadata) == len(record_ids))):
            self.logger.error(f"Invalid data items for collection: {collection_name}")
            return False
        
        async with self.db_client() as session:
            async with session.begin():
                # Indexing the same chunks again replaces their rows, also when
                # two tasks do it at the same time
                await self._lock(session, collection_name)
                await session.execute(self._delete_sql(collection_name), {"ids": list(record_ids)})

                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i+batch_size]
                    batch_vectors = vectors[i:i + batch_size]
                    batch_metadata = metadata[i:i + batch_size]
                    batch_record_ids = record_ids[i:i + batch_size]

                    values = []

                    for _text, _vector, _metadata, _record_id in zip(batch_texts, batch_vectors, batch_metadata, batch_record_ids):
                        
                        metadata_json = json.dumps(_metadata, ensure_ascii=False) if _metadata is not None else "{}"
                        values.append({
                            'text': _text,
                            'vector': "[" + ",".join([ str(v) for v in _vector ]) + "]",
                            'metadata': metadata_json,
                            'chunk_id': _record_id
                        })
                    
                    batch_insert_sql = sql_text(f'INSERT INTO {collection_name} '
                                    f'({PgVectorTableSchemeEnums.TEXT.value}, '
                                    f'{PgVectorTableSchemeEnums.VECTOR.value}, '
                                    f'{PgVectorTableSchemeEnums.METADATA.value}, '
                                    f'{PgVectorTableSchemeEnums.CHUNK_ID.value}) '
                                    f'VALUES (:text, :vector, :metadata, :chunk_id)')
                    
                    await session.execute(batch_insert_sql, values)

        await self.create_vector_index(collection_name=collection_name)

        return True
    
    async def _lock(self, session, collection_name: str):
        """One writer per collection, until the end of the transaction."""
        await session.execute(sql_text('SELECT pg_advisory_xact_lock(hashtext(:name))'), {"name": collection_name})

    def _delete_sql(self, collection_name: str):
        return sql_text(f'DELETE FROM {collection_name} '
                        f'WHERE {PgVectorTableSchemeEnums.CHUNK_ID.value} = ANY(:ids)')

    async def delete_by_ids(self, collection_name: str, record_ids: list):
        if not record_ids or not await self.is_collection_existed(collection_name=collection_name):
            return False

        async with self.db_client() as session:
            async with session.begin():
                await session.execute(self._delete_sql(collection_name), {"ids": list(record_ids)})

        return True

    async def get_existing_ids(self, collection_name: str, record_ids: list) -> set:
        """Which of these chunks have a vector."""
        if not record_ids or not await self.is_collection_existed(collection_name=collection_name):
            return set()

        async with self.db_client() as session:
            result = await session.execute(
                sql_text(f'SELECT {PgVectorTableSchemeEnums.CHUNK_ID.value} FROM {collection_name} '
                         f'WHERE {PgVectorTableSchemeEnums.CHUNK_ID.value} = ANY(:ids)'),
                {"ids": list(record_ids)})
            return set(result.scalars().all())

    async def search_by_vector(self, collection_name: str, vector: list, limit: int):

        is_collection_existed = await self.is_collection_existed(collection_name=collection_name)
        if not is_collection_existed:
            self.logger.error(f"Can not search for records in a non-existed collection: {collection_name}")
            return []

        vector = "[" + ",".join([ str(v) for v in vector ]) + "]"
        async with self.db_client() as session:
            async with session.begin():
                # An HNSW scan returns at most ef_search rows (40 by default, 1000 at most).
                # pgvector recommends at least twice the limit.
                await session.execute(sql_text(f'SET LOCAL hnsw.ef_search = {min(max(40, 2 * int(limit)), 1000)}'))

                # Ordering by the distance itself, ascending, is what lets
                # Postgres use the HNSW index. Ordering by a computed score does not.
                search_sql = sql_text(
                    f'SELECT {PgVectorTableSchemeEnums.CHUNK_ID.value} AS chunk_id, '
                    f'{PgVectorTableSchemeEnums.TEXT.value} AS text, '
                    f'{PgVectorTableSchemeEnums.METADATA.value} AS metadata, '
                    f'{self._compared_column} {self.distance_operator} CAST(:vector AS {self.compared_type}) AS distance '
                    f'FROM {collection_name} '
                    f'ORDER BY distance ASC '
                    f'LIMIT :limit'
                )

                result = await session.execute(search_sql, {"vector": vector, "limit": limit})

                return [
                    RetrievedDocument(
                        chunk_id=record.chunk_id,
                        text=record.text,
                        metadata=record.metadata or {},
                        # <#> returns the negative inner product, <=> returns 1 - cosine
                        score=-record.distance if self.is_dot else 1 - record.distance,
                    )
                    for record in result.fetchall()
                ]
