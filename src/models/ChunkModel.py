from .BaseDataModel import BaseDataModel
from .db_schemes import DataChunk
from .enums.DataBaseEnum import DataBaseEnum
from sqlalchemy.future import select
from sqlalchemy import func, delete

class ChunkModel(BaseDataModel):

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.db_client = db_client

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        return instance

    async def create_chunk(self, chunk: DataChunk):

        async with self.db_client() as session:
            async with session.begin():
                session.add(chunk)
            await session.commit()
            await session.refresh(chunk)
        return chunk

    async def get_chunk(self, chunk_id: str):

        async with self.db_client() as session:
            result = await session.execute(select(DataChunk).where(DataChunk.chunk_id == chunk_id))
            chunk = result.scalar_one_or_none()
        return chunk

    async def insert_many_chunks(self, chunks: list, batch_size: int=100):

        async with self.db_client() as session:
            async with session.begin():
                for i in range(0, len(chunks), batch_size):
                    batch = chunks[i:i+batch_size]
                    session.add_all(batch)
            await session.commit()
        return len(chunks)

    async def replace_asset_chunks(self, asset_id: int, chunks: list, delete_vectors):
        """
        Swap the chunks of one file in a single transaction. The lock makes a second
        request for the same file wait, so it replaces these chunks instead of adding to them.
        delete_vectors(chunk_ids) removes the vectors of the old chunks.
        """
        async with self.db_client() as session:
            async with session.begin():
                await session.execute(select(func.pg_advisory_xact_lock(func.hashtext(f"asset_{asset_id}"))))

                old_ids = (await session.execute(
                    select(DataChunk.chunk_id).where(DataChunk.chunk_asset_id == asset_id)
                )).scalars().all()

                if old_ids:
                    await delete_vectors(old_ids)
                    await session.execute(delete(DataChunk).where(DataChunk.chunk_asset_id == asset_id))

                session.add_all(chunks)
        return len(chunks)

    async def get_project_chunks(self, project_id: int, asset_id: int=None, after_id: int=0, page_size: int=50):
        """
        The next page of chunks, of the whole project or of one file. Pages continue after the
        last chunk id: with page numbers, chunks deleted meanwhile would make a page skip others.
        """
        async with self.db_client() as session:
            stmt = (
                select(DataChunk)
                .where(*self._chunks_filter(project_id, asset_id), DataChunk.chunk_id > after_id)
                .order_by(DataChunk.chunk_id)
                .limit(page_size)
            )
            result = await session.execute(stmt)
            records = result.scalars().all()
        return records

    @staticmethod
    def _chunks_filter(project_id: int, asset_id: int=None):
        conditions = [DataChunk.chunk_project_id == project_id]
        if asset_id is not None:
            conditions.append(DataChunk.chunk_asset_id == asset_id)
        return conditions

    async def get_total_chunks_count(self, project_id: int, asset_id: int=None):
        total_count = 0
        async with self.db_client() as session:
            count_sql = select(func.count(DataChunk.chunk_id)).where(*self._chunks_filter(project_id, asset_id))
            records_count = await session.execute(count_sql)
            total_count = records_count.scalar()
        
        return total_count


