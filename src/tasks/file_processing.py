from celery_app import celery_app, get_setup_utils
from helpers.config import get_settings
import asyncio
from celery.exceptions import Ignore
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from models.AssetModel import AssetModel
from models.db_schemes import DataChunk
from models import ResponseSignal
from models.enums.AssetTypeEnum import AssetTypeEnum
from controllers import ProcessController
from controllers import NLPController
from utils.idempotency_manager import IdempotencyManager, WorkerLostTooOften

import logging
logger = logging.getLogger(__name__)


class NoReadableText(Exception):
    """None of the files could be read. The page knows this error by its name."""


@celery_app.task(
                 bind=True, name="tasks.file_processing.process_project_files",
                 autoretry_for=(Exception,), dont_autoretry_for=(WorkerLostTooOften,),
                 reject_on_worker_lost=True,
                 retry_kwargs={'max_retries': 3, 'countdown': 60}
                )
def process_project_files(self, project_id: int, 
                          file_id: int, chunk_size: int,
                          overlap_size: int, do_reset: int):

    return asyncio.run(
        _process_project_files(self, project_id, file_id, chunk_size,
                               overlap_size, do_reset)
    )


def is_second_attempt(request) -> bool:
    """A retry, or a message the broker sent again because its worker was lost."""
    return bool(request.retries or (request.delivery_info or {}).get("redelivered"))


async def _process_project_files(task_instance, project_id: int, 
                                 file_id: int, chunk_size: int,
                                 overlap_size: int, do_reset: int):

    
    db_engine, vectordb_client = None, None
    idempotency_manager, task_record = None, None
    
    try:

        (db_engine, db_client, llm_provider_factory, 
        vectordb_provider_factory,
        generation_client, embedding_client,
        vectordb_client, template_parser) = await get_setup_utils()

        # Create idempotency manager
        idempotency_manager = IdempotencyManager(db_client, db_engine)

        # Define task arguments for idempotency check
        task_args = {
            "project_id": project_id,
            "file_id": file_id,
            "chunk_size": chunk_size,
            "overlap_size": overlap_size,
            "do_reset": do_reset
        }
        
        task_name = "tasks.file_processing.process_project_files"

        settings = get_settings()

        await idempotency_manager.check_redeliveries(task_instance.request, task_name)

        # Check if task should execute (600 seconds = 10 minutes timeout)
        should_execute, existing_task = await idempotency_manager.should_execute_task(
            task_name=task_name,
            task_args=task_args,
            celery_task_id=task_instance.request.id,
            task_time_limit=settings.CELERY_TASK_TIME_LIMIT,
            take_over=is_second_attempt(task_instance.request)
        )

        if not should_execute:
            if existing_task.status == 'SUCCESS':
                return existing_task.result
            logger.warning(f"Task is already running | status: {existing_task.status}")
            raise Ignore()

        if existing_task:
            # Update existing task with new celery task ID
            await idempotency_manager.update_task_status(
                execution_id=existing_task.execution_id,
                status='PENDING'
            )
            task_record = existing_task
        else:
            # Create new task record
            task_record = await idempotency_manager.create_task_record(
                task_name=task_name,
                task_args=task_args,
                celery_task_id=task_instance.request.id
            )
        
        # Update status to STARTED
        await idempotency_manager.update_task_status(
            execution_id=task_record.execution_id,
            status='STARTED'
        )


        project_model = await ProjectModel.create_instance(
            db_client=db_client
        )

        project = await project_model.get_project_or_create_one(
            project_id=project_id
        )

        nlp_controller = NLPController(
            vectordb_client=vectordb_client,
            generation_client=generation_client,
            embedding_client=embedding_client,
            template_parser=template_parser,
        )

        asset_model = await AssetModel.create_instance(
                db_client=db_client
            )

        if file_id:
            asset_record = await asset_model.get_asset_record(
                asset_project_id=project.project_id,
                asset_name=file_id
            )

            if asset_record is None:
                raise Exception(f"No assets for file: {file_id}")

            project_files = [asset_record]
        
        else:
            

            project_files = await asset_model.get_all_project_assets(
                asset_project_id=project.project_id,
                asset_type=AssetTypeEnum.FILE.value,
            )

        if len(project_files) == 0:

            raise Exception(f"No files found for project_id: {project.project_id}")
        
        process_controller = ProcessController(project_id=project_id)

        no_records = 0
        failed_files = []

        chunk_model = await ChunkModel.create_instance(
                            db_client=db_client
                        )

        collection_name = nlp_controller.create_collection_name(project_id=project.project_id)

        # Read everything before deleting anything. One bad file must not stop the others.
        files_chunks = []
        for asset in project_files:

            asset_name = asset.asset_name
            source = (asset.asset_config or {}).get("original_name") or asset_name

            try:
                file_content = process_controller.get_file_content(file_id=asset_name)
                if file_content is None:
                    raise FileNotFoundError("the file is missing or its type is not supported")

                file_chunks = process_controller.process_file_content(
                    file_content=file_content,
                    source=source,
                    chunk_size=chunk_size,
                    overlap_size=overlap_size
                )
            except Exception as e:
                logger.error(f"Error while processing file: {asset_name} | {e}")
                failed_files.append(asset_name)
                continue

            if len(file_chunks) == 0:
                logger.error(f"No text found in file: {asset_name}")
                failed_files.append(asset_name)

            files_chunks.append((asset.asset_id, file_chunks))

        if not any(file_chunks for _, file_chunks in files_chunks):
            raise NoReadableText(f"No file could be read for project_id: {project.project_id}")

        # Every file that was read is replaced below, with its vectors. Nothing else is deleted: a
        # file that failed, or was added meanwhile, keeps its chunks. do_reset is for the next task,
        # which then builds the vector collection again; never for a single file.
        do_reset = 1 if do_reset == 1 and not file_id else 0

        async def delete_vectors(chunk_ids):
            await vectordb_client.delete_by_ids(collection_name=collection_name, record_ids=chunk_ids)

        for asset_id, file_chunks in files_chunks:

            # Processing a file again (or a retry) replaces its chunks and their vectors
            no_records += await chunk_model.replace_asset_chunks(
                asset_id=asset_id,
                chunks=[
                    DataChunk(
                        chunk_text=chunk.page_content,
                        chunk_metadata=chunk.metadata,
                        chunk_order=i+1,
                        chunk_project_id=project.project_id,
                        chunk_asset_id=asset_id
                    )
                    for i, chunk in enumerate(file_chunks)
                ],
                delete_vectors=delete_vectors
            )

        result = {
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "inserted_chunks": no_records,
            "processed_files": len(project_files) - len(failed_files),
            "failed_files": failed_files,
            "project_id": project_id,
            "file_id": file_id,
            "do_reset": do_reset
        }

        # The full result is stored: a redelivered task returns it to the next task in the chain
        await idempotency_manager.update_task_status(
            execution_id=task_record.execution_id,
            status='SUCCESS',
            result=result
        )

        logger.warning(f"inserted_chunks: {no_records}")

        return result

    except Ignore:
        raise
    except Exception as e:
        logger.error(f"Task failed: {str(e)}")
        # A retry has the same celery task id. Left as STARTED, it would be skipped.
        if task_record:
            try:
                await idempotency_manager.update_task_status(
                    execution_id=task_record.execution_id,
                    status='FAILURE',
                    result={"error": str(e)}
                )
            except Exception as status_error:
                logger.error(f"Could not save the task failure: {status_error}")
        raise
    finally:
        try:
            if db_engine:
                await db_engine.dispose()
            
            if vectordb_client:
                await vectordb_client.disconnect()
        except Exception as e:
            logger.error(f"Task failed while cleaning: {str(e)}")
