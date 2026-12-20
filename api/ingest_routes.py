"""
api/ingest_routes.py
FastAPI Router cho Document Ingestion & Vector Store Management.
Cung cấp các API:
1. POST /api/v1/documents/upload: Tải lên tài liệu (.pdf, .docx, .txt, .csv, .md) và nạp vào ChromaDB.
2. GET /api/v1/documents/stats: Xem trạng thái và số lượng vector trong ChromaDB.
3. POST /api/v1/documents/reset: Xóa và tái tạo lại Collection trong ChromaDB.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from core.auth_schemas import UserPublic
from core.config import get_settings
from core.exceptions import (
    DocumentIngestionError,
    DocumentLoadError,
    DuplicateDocumentError,
    UnsupportedFileTypeError,
)
from documents.hasher import DocumentHasher
from documents.ingestion import DocumentIngestionPipeline, IngestionResult
from documents.loader_factory import DocumentLoaderFactory
from rag.vector_store import ChromaVectorStoreManager, get_vector_store_manager
from services.auth_service import get_optional_current_user

logger = logging.getLogger("api_ingest_routes")
router = APIRouter(prefix="/api/v1/documents", tags=["Document Ingestion & Vector Store"])

# Per-user ingestion pipelines (tránh hash registry của user A chặn user B nạp cùng tệp)
_ingestion_pipelines: Dict[str, DocumentIngestionPipeline] = {}
_pipeline_lock = threading.Lock()


def get_ingestion_pipeline(user_id: Optional[str] = None) -> DocumentIngestionPipeline:
    owner_key = (user_id or "").strip() or "__default__"
    with _pipeline_lock:
        if owner_key not in _ingestion_pipelines:
            _ingestion_pipelines[owner_key] = DocumentIngestionPipeline()
        return _ingestion_pipelines[owner_key]


# --- Pydantic Schemas ---

class IngestResponse(BaseModel):
    """Phản hồi sau khi nạp tài liệu vào hệ thống."""
    success: bool
    file_name: str
    file_hash: str
    is_duplicate: bool
    total_raw_docs: int
    total_chunks: int
    new_chunks_added: int
    duplicate_chunks_ignored: int
    processing_time_ms: float
    message: str


class VectorStoreStatsResponse(BaseModel):
    """Thống kê trạng thái Vector Store."""
    collection_name: str
    persist_directory: str
    total_chunks_count: int
    embedding_provider: str
    supported_file_types: List[str]


class DeleteChunksRequest(BaseModel):
    """Yêu cầu xóa các vector chunks theo ID hoặc theo tên tệp."""
    chunk_ids: Optional[List[str]] = Field(default=None, description="Danh sách chunk_id cần xóa")
    file_name: Optional[str] = Field(default=None, description="Tên tệp nguồn cần xóa toàn bộ chunks")


# --- Endpoints ---

@router.post(
    "/upload",
    response_model=IngestResponse,
    summary="Upload và Ingest Tài liệu",
    description="Nhận file (.pdf, .docx, .txt, .csv, .md), chia tách thành chunks và lưu trữ vào ChromaDB persistent storage.",
)
async def upload_document(
    file: UploadFile = File(..., description="Tệp tài liệu cần nạp vào cơ sở tri thức"),
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> IngestResponse:
    """
    Endpoint tải lên tài liệu mới vào hệ thống RAG:
    - Kiểm tra định dạng hợp lệ (.pdf, .docx, .txt, .csv, .md)
    - Tính mã băm SHA-256 chống nạp trùng
    - Chia tách văn bản RecursiveCharacterTextSplitter (1000/200)
    - Nạp vào ChromaDB Persistent Storage
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tên tệp không hợp lệ.",
        )

    file_ext = Path(file.filename).suffix.lower()
    if not DocumentLoaderFactory.is_supported(file.filename):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Định dạng tệp '{file_ext}' không được hỗ trợ. "
                f"Các định dạng hợp lệ: {', '.join(DocumentLoaderFactory.get_supported_extensions())}"
            ),
        )

    # Lưu tệp tạm thời để xử lý
    temp_dir = tempfile.mkdtemp(prefix="rag_upload_")
    temp_file_path = Path(temp_dir) / file.filename

    try:
        with open(temp_file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        uid = current_user.user_id if current_user else None
        pipeline = get_ingestion_pipeline(user_id=uid)
        vstore = get_vector_store_manager(user_id=uid)

        # Thực thi pipeline nạp tài liệu
        result: IngestionResult = pipeline.process_file(
            file_path=temp_file_path,
            skip_if_file_duplicate=False,
        )

        # Thêm các chunks mới vào ChromaDB
        added_ids: List[str] = []
        if result.chunks:
            added_ids = vstore.add_documents(result.chunks, skip_duplicates=True)

        msg = (
            f"Nạp thành công tài liệu '{file.filename}'. "
            f"Đã thêm {len(added_ids)} chunks mới vào ChromaDB."
        )
        if result.is_duplicate:
            msg = f"Tài liệu '{file.filename}' đã tồn tại, không có chunk nào cần nạp thêm."

        return IngestResponse(
            success=True,
            file_name=file.filename,
            file_hash=result.file_hash,
            is_duplicate=result.is_duplicate,
            total_raw_docs=result.total_raw_docs,
            total_chunks=result.total_chunks,
            new_chunks_added=len(added_ids),
            duplicate_chunks_ignored=result.duplicate_chunks,
            processing_time_ms=result.processing_time_ms,
            message=msg,
        )

    except Exception as exc:
        logger.exception("Lỗi khi nạp tệp %s: %s", file.filename, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Quá trình nạp tài liệu thất bại: {str(exc)}",
        )
    finally:
        # Dọn dẹp tệp tạm
        shutil.rmtree(temp_dir, ignore_errors=True)


@router.get(
    "/stats",
    response_model=VectorStoreStatsResponse,
    summary="Thống kê Vector Database",
    description="Xem tổng số lượng vector chunks, tên collection và đường dẫn persistent storage.",
)
async def get_vector_store_stats(
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> VectorStoreStatsResponse:
    """Trả về thông tin chi tiết về ChromaDB Vector Store của người dùng hiện tại."""
    settings = get_settings()
    uid = current_user.user_id if current_user else None
    vstore = get_vector_store_manager(user_id=uid)
    total_count = vstore.count()

    return VectorStoreStatsResponse(
        collection_name=vstore.collection_name,
        persist_directory=vstore.persist_directory,
        total_chunks_count=total_count,
        embedding_provider=settings.EMBEDDING_PROVIDER,
        supported_file_types=DocumentLoaderFactory.get_supported_extensions(),
    )


@router.post(
    "/reset",
    summary="Reset Vector Database",
    description="Xóa toàn bộ các chunks trong collection hiện tại của ChromaDB.",
)
async def reset_vector_store(
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    """Xóa trắng collection của người dùng hiện tại."""
    uid = current_user.user_id if current_user else None
    vstore = get_vector_store_manager(user_id=uid)
    vstore.reset()
    pipeline = get_ingestion_pipeline(user_id=uid)
    pipeline.registry.clear()

    return {
        "success": True,
        "message": f"Đã reset thành công collection '{vstore.collection_name}'.",
        "remaining_chunks": vstore.count(),
    }


@router.get(
    "/chunks",
    summary="Liệt kê Vector Chunks",
    description="Trả về danh sách các tệp và vector chunks đang lưu trong ChromaDB.",
)
async def list_vector_chunks(
    limit: int = 500,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    """Liệt kê các chunks và thống kê theo từng tệp nguồn của người dùng hiện tại."""
    uid = current_user.user_id if current_user else None
    vstore = get_vector_store_manager(user_id=uid)
    chunks = vstore.list_chunks(limit=limit)

    files_map: Dict[str, int] = {}
    for ch in chunks:
        fname = ch.get("file_name") or "unknown"
        files_map[fname] = files_map.get(fname, 0) + 1

    files_summary = [
        {"file_name": fname, "chunk_count": cnt}
        for fname, cnt in sorted(files_map.items(), key=lambda x: x[0].lower())
    ]

    return {
        "total_chunks": vstore.count(),
        "files": files_summary,
        "chunks": chunks,
    }


@router.delete(
    "/chunks",
    summary="Xóa Vector Chunks",
    description="Xóa các vector chunks cụ thể theo chunk_ids hoặc toàn bộ chunks của một file_name.",
)
async def delete_vector_chunks(
    payload: DeleteChunksRequest,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    """Xóa từng chunk hoặc toàn bộ chunks của một tệp khỏi ChromaDB của người dùng hiện tại."""
    uid = current_user.user_id if current_user else None
    vstore = get_vector_store_manager(user_id=uid)
    pipeline = get_ingestion_pipeline(user_id=uid)
    deleted_count = 0

    if payload.file_name:
        deleted_count += vstore.delete_by_source(payload.file_name)
    if payload.chunk_ids:
        deleted_count += vstore.delete_chunks(payload.chunk_ids)

    if deleted_count > 0:
        pipeline.registry.clear()

    return {
        "success": True,
        "deleted_count": deleted_count,
        "remaining_chunks": vstore.count(),
        "message": f"Đã xóa {deleted_count} vector chunks.",
    }
