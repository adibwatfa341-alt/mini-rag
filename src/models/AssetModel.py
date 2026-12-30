from .BaseDataModel import BaseDataModel
from .db_schemes import Asset, DataChunk
from .enums.DataBaseEnum import DataBaseEnum
from sqlalchemy.dialects.postgresql import array_agg
from sqlalchemy.future import select

class AssetModel(BaseDataModel):

    def __init__(self, db_client: object):
        super().__init__(db_client=db_client)
        self.db_client = db_client

    @classmethod
    async def create_instance(cls, db_client: object):
        instance = cls(db_client)
        return instance

    async def create_asset(self, asset: Asset):

        async with self.db_client() as session:
            async with session.begin():
                session.add(asset)
            await session.commit()
            await session.refresh(asset)
        return asset

    async def get_all_project_assets(self, asset_project_id: str, asset_type: str):

        async with self.db_client() as session:
            stmt = select(Asset).where(
                Asset.asset_project_id == asset_project_id,
                Asset.asset_type == asset_type
            )
            result = await session.execute(stmt)
            records = result.scalars().all()
        return records

    async def get_assets_with_chunk_ids(self, asset_project_id: int, asset_type: str):
        """Pairs of (asset, chunk ids); a file that was not split yet has an empty list."""

        async with self.db_client() as session:
            stmt = (
                select(Asset, array_agg(DataChunk.chunk_id).filter(DataChunk.chunk_id.is_not(None)))
                .outerjoin(DataChunk, DataChunk.chunk_asset_id == Asset.asset_id)
                .where(Asset.asset_project_id == asset_project_id, Asset.asset_type == asset_type)
                .group_by(Asset.asset_id)
                .order_by(Asset.asset_id)
            )
            return [(asset, chunk_ids or []) for asset, chunk_ids in (await session.execute(stmt)).all()]

    async def get_asset_record(self, asset_project_id: str, asset_name: str):

        async with self.db_client() as session:
            stmt = select(Asset).where(
                Asset.asset_project_id == asset_project_id,
                Asset.asset_name == asset_name
            )
            result = await session.execute(stmt)
            record = result.scalar_one_or_none()
        return record


    
