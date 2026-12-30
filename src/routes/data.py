from fastapi import FastAPI, APIRouter, Depends, UploadFile, status, Request
from fastapi.responses import JSONResponse
import os
from helpers.config import get_settings, Settings
from controllers import DataController, ProjectController, ProcessController
import aiofiles
from models import ResponseSignal
import logging
from .schemes.data import ProcessRequest
from .schemes.project import ProjectId
from models.ProjectModel import ProjectModel
from models.ChunkModel import ChunkModel
from models.AssetModel import AssetModel
from models.db_schemes import DataChunk, Asset
from models.enums.AssetTypeEnum import AssetTypeEnum
from controllers import NLPController
from tasks.file_processing import NoReadableText, process_project_files
from tasks.process_workflow import process_and_push_workflow
from celery_app import celery_app

logger = logging.getLogger('uvicorn.error')

data_router = APIRouter(
    prefix="/api/v1/data",
    tags=["api_v1", "data"],
)

@data_router.post("/upload/{project_id}")
async def upload_data(request: Request, project_id: ProjectId, file: UploadFile,
                      app_settings: Settings = Depends(get_settings)):
        
    
    project_model = await ProjectModel.create_instance(
        db_client=request.app.db_client
    )

    project = await project_model.get_project_or_create_one(
        project_id=project_id
    )

    # validate the file properties
    data_controller = DataController()

    is_valid, result_signal = data_controller.validate_uploaded_file(file=file)

    if not is_valid:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": result_signal
            }
        )

    project_dir_path = ProjectController().get_project_path(project_id=project_id)
    file_path, file_id = data_controller.generate_unique_filepath(
        orig_file_name=file.filename,
        project_id=project_id
    )

    try:
        async with aiofiles.open(file_path, "wb") as f:
            while chunk := await file.read(app_settings.FILE_DEFAULT_CHUNK_SIZE):
                await f.write(chunk)
    except Exception as e:

        logger.error(f"Error while uploading file: {e}")

        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={
                "signal": ResponseSignal.FILE_UPLOAD_FAILED.value
            }
        )

    # store the assets into the database
    asset_model = await AssetModel.create_instance(
        db_client=request.app.db_client
    )

    asset_resource = Asset(
        asset_project_id=project.project_id,
        asset_type=AssetTypeEnum.FILE.value,
        asset_name=file_id,
        asset_size=os.path.getsize(file_path),
        asset_config={"original_name": file.filename},
    )

    asset_record = await asset_model.create_asset(asset=asset_resource)

    return JSONResponse(
            content={
                "signal": ResponseSignal.FILE_UPLOAD_SUCCESS.value,
                "file_id": asset_record.asset_name,
            }
        )

@data_router.post("/process/{project_id}")
async def process_endpoint(request: Request, project_id: ProjectId, process_request: ProcessRequest):

    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size
    do_reset = process_request.do_reset

    task = process_project_files.delay(
        project_id=project_id,
        file_id=process_request.file_id,
        chunk_size=chunk_size,
        overlap_size=overlap_size,
        do_reset=do_reset,
    )

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESSING_SUCCESS.value,
            "task_id": task.id
        }
    )

@data_router.post("/process-and-push/{project_id}")
async def process_and_push_endpoint(request: Request, project_id: ProjectId, process_request: ProcessRequest):

    chunk_size = process_request.chunk_size
    overlap_size = process_request.overlap_size
    do_reset = process_request.do_reset

    workflow_task = process_and_push_workflow.delay(
        project_id=project_id,
        file_id=process_request.file_id,
        chunk_size=chunk_size,
        overlap_size=overlap_size,
        do_reset=do_reset,
    )

    return JSONResponse(
        content={
            "signal": ResponseSignal.PROCESS_AND_PUSH_WORKFLOW_READY.value,
            "workflow_task_id": workflow_task.id
        }
    )

@data_router.get("/files/{project_id}")
async def list_files(request: Request, project_id: ProjectId):

    asset_model = await AssetModel.create_instance(
        db_client=request.app.db_client
    )

    records = await asset_model.get_assets_with_chunk_ids(
        asset_project_id=project_id,
        asset_type=AssetTypeEnum.FILE.value,
    )

    nlp_controller = NLPController(
        vectordb_client=request.app.vectordb_client,
        generation_client=request.app.generation_client,
        embedding_client=request.app.embedding_client,
        template_parser=request.app.template_parser,
    )
    # A chunk without a vector can not be found by a question
    indexed_ids = await request.app.vectordb_client.get_existing_ids(
        collection_name=nlp_controller.create_collection_name(project_id=project_id),
        record_ids=[chunk_id for _, chunk_ids in records for chunk_id in chunk_ids],
    )

    return {
        "files": [
            {
                "file_id": asset.asset_name,
                "name": (asset.asset_config or {}).get("original_name") or asset.asset_name,
                "chunks": len(chunk_ids),
                "indexed_chunks": len(indexed_ids.intersection(chunk_ids)),
            }
            for asset, chunk_ids in records
        ]
    }

# Not async: reading a task result blocks, so FastAPI runs this one in a thread
@data_router.get("/tasks/{workflow_task_id}")
def get_workflow_status(workflow_task_id: str):
    """
    Where a process-and-push request stands: processing, retrying, failed or ready.
    retrying and failed also have a reason: unreadable (the file), indexing or server.
    """

    workflow = celery_app.AsyncResult(workflow_task_id)
    if workflow.state != "SUCCESS":
        return _task_status(workflow, "server")

    # The workflow task only starts these two; the second waits for the first
    process_task = celery_app.AsyncResult(workflow.result["process_task_id"])
    if process_task.state != "SUCCESS":
        is_unreadable = type(process_task.result).__name__ == NoReadableText.__name__
        return _task_status(process_task, "unreadable" if is_unreadable else "server")

    push_task = celery_app.AsyncResult(workflow.result["workflow_id"])
    if push_task.state != "SUCCESS":
        return _task_status(push_task, "indexing")

    return {"status": "ready", "chunks": process_task.result["inserted_chunks"]}

def _task_status(task, reason: str) -> dict:
    status = {"RETRY": "retrying", "FAILURE": "failed", "REVOKED": "failed", "IGNORED": "failed"}.get(task.state)
    return {"status": status, "reason": reason} if status else {"status": "processing"}
