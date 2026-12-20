"""
api/analytics_routes.py
FastAPI Router cho phân hệ Phân tích Dữ liệu Doanh thu (.xlsx, .csv) trong phiên chat.
Chỉ xử lý tầng giao tiếp HTTP, validate dữ liệu đầu vào và gọi RevenueAnalyticsService.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
from urllib.parse import quote
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status

from core.analytics_schemas import (
    AnalyticsAnalyzeRequest,
    AnalyticsAnalyzeResponse,
    AnalyticsExportRequest,
    DatasetProfile,
)
from services.excel_report_exporter import export_analytics_to_xlsx
from services.revenue_analytics import get_revenue_analytics_service
from services.revenue_dataset_store import get_dataset_store

logger = logging.getLogger("api_analytics_routes")
router = APIRouter(prefix="/api/v1/analytics", tags=["Revenue Data Analytics"])


@router.post(
    "/upload",
    response_model=DatasetProfile,
    summary="Tải tệp dữ liệu doanh thu (.xlsx, .csv) vào phiên chat",
    description="Đọc, tự nhận diện dòng header/cột doanh thu, lọc dòng tổng cộng và gắn tệp vào session_id.",
)
async def upload_revenue_dataset(
    session_id: str = Form(..., description="Mã phiên hội thoại cần đính kèm tệp"),
    file: UploadFile = File(..., description="Tệp dữ liệu doanh thu (.xlsx, .xls, .csv)"),
    sheet_name: Optional[str] = Form(default=None, description="Tên sheet Excel cụ thể (tuỳ chọn)"),
) -> DatasetProfile:
    """Tiếp nhận tệp doanh thu và trả về DatasetProfile kèm các câu hỏi gợi ý."""
    clean_session = session_id.strip()
    if not clean_session:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mã phiên (session_id) không được để trống.",
        )

    file_name = file.filename or "revenue_data.csv"
    file_bytes = await file.read()

    service = get_revenue_analytics_service()
    profile = service.load_and_profile(
        session_id=clean_session,
        file_name=file_name,
        file_bytes=file_bytes,
        sheet_name=sheet_name.strip() if sheet_name else None,
    )
    return profile


@router.get(
    "/datasets/{session_id}",
    response_model=List[DatasetProfile],
    summary="Danh sách tệp dữ liệu đang gắn trong phiên",
)
async def list_session_datasets(session_id: str) -> List[DatasetProfile]:
    """Lấy danh sách các dataset doanh thu hiện đang đính kèm với session_id."""
    store = get_dataset_store()
    return store.list_session_datasets(session_id.strip())


@router.delete(
    "/datasets/{session_id}/{dataset_id}",
    summary="Gỡ tệp dữ liệu khỏi phiên chat",
)
async def delete_session_dataset(session_id: str, dataset_id: str) -> Dict[str, Any]:
    """Xóa tệp dữ liệu khỏi bộ nhớ phiên."""
    store = get_dataset_store()
    deleted = store.delete_dataset(session_id=session_id.strip(), dataset_id=dataset_id.strip())
    return {
        "session_id": session_id,
        "dataset_id": dataset_id,
        "deleted": deleted,
        "message": "Đã gỡ tệp dữ liệu khỏi phiên chat." if deleted else "Tệp dữ liệu không tồn tại hoặc đã được gỡ trước đó.",
    }


@router.post(
    "/analyze",
    response_model=AnalyticsAnalyzeResponse,
    summary="Phân tích đồng bộ tệp doanh thu & xuất KPI + Biểu đồ",
)
async def analyze_revenue_dataset(payload: AnalyticsAnalyzeRequest) -> AnalyticsAnalyzeResponse:
    """Endpoint đồng bộ cho phép gọi phân tích trực tiếp ngoài luồng SSE chat."""
    service = get_revenue_analytics_service()
    analytics_payload, citations = service.analyze_query(
        session_id=payload.session_id.strip(),
        query=payload.query.strip(),
        dataset_id=payload.dataset_id.strip(),
    )

    answer_parts: List[str] = []
    async for token in service.stream_analysis_narrative(
        query=payload.query.strip(),
        payload=analytics_payload,
    ):
        answer_parts.append(token)

    return AnalyticsAnalyzeResponse(
        session_id=payload.session_id.strip(),
        dataset_id=analytics_payload.dataset_id,
        answer="".join(answer_parts),
        analytics=analytics_payload,
        citations=[c.to_dict() for c in citations],
    )


@router.post(
    "/export/xlsx",
    summary="Xuất báo cáo phân tích số liệu ra tệp chuẩn (.xlsx)",
    description=(
        "Sinh tệp Excel gồm các sheet Tong_Quan_KPI, Bang_Tong_Hop, Du_Lieu_Bieu_Do "
        "(kèm biểu đồ Excel gốc) và Du_Lieu_Goc_Lam_Sach (nếu dataset còn trong phiên)."
    ),
)
async def export_analytics_excel(payload: AnalyticsExportRequest) -> Response:
    """Xuất kết quả phân tích số liệu sang tệp báo cáo chuẩn .xlsx."""
    raw_df = None
    if payload.include_raw_data and payload.session_id and payload.session_id.strip():
        target_ds_id = (payload.dataset_id or payload.analytics.dataset_id or "").strip() or None
        stored = get_dataset_store().get_dataset(
            session_id=payload.session_id.strip(),
            dataset_id=target_ds_id,
        )
        if stored is not None:
            raw_df = stored.dataframe

    xlsx_bytes, ascii_filename, sheet_names = export_analytics_to_xlsx(
        payload=payload.analytics,
        query=payload.query,
        narrative=payload.narrative,
        dataframe=raw_df,
        include_raw_data=payload.include_raw_data,
        report_title=payload.report_title,
        department=payload.department,
        prepared_by=payload.prepared_by,
    )

    content_disposition = (
        f'attachment; filename="{ascii_filename}"; '
        f"filename*=UTF-8''{quote(ascii_filename)}"
    )
    return Response(
        content=xlsx_bytes,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={
            "Content-Disposition": content_disposition,
            "X-Report-Sheets": ",".join(sheet_names),
            "Access-Control-Expose-Headers": "Content-Disposition, X-Report-Sheets",
        },
    )
