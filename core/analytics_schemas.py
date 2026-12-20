"""
core/analytics_schemas.py
Pydantic Schemas chuẩn cho phân hệ Phân tích Dữ liệu Doanh thu & Biểu đồ Trực quan.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class ColumnMapping(BaseModel):
    """Ánh xạ các cột ngữ nghĩa tự động nhận diện từ tệp dữ liệu."""
    dataset_domain: Literal["revenue", "payroll", "general"] = Field(
        default="revenue",
        description="Miền nghiệp vụ tự động nhận diện: revenue (Doanh thu), payroll (Bảng lương), general (Số liệu chung)",
    )
    date_col: Optional[str] = Field(default=None, description="Tên cột thời gian (ngày/tháng/quý/năm)")
    revenue_col: str = Field(..., description="Tên cột chỉ số chính (Doanh thu, Tổng thu nhập Gross...)")
    primary_metric_label: Optional[str] = Field(
        default=None,
        description="Nhãn hiển thị của chỉ số chính (VD: Tổng thu nhập (Gross), Doanh thu)",
    )
    category_cols: List[str] = Field(
        default_factory=list,
        description="Danh sách cột phân loại (sản phẩm, bộ phận, phòng ban, mã NV, khu vực...)",
    )
    numeric_cols: List[str] = Field(
        default_factory=list,
        description="Danh sách toàn bộ các cột số liệu hợp lệ trong bảng",
    )
    quantity_col: Optional[str] = Field(default=None, description="Tên cột số lượng bán / ngày công nếu có")
    profit_col: Optional[str] = Field(default=None, description="Tên cột lợi nhuận nếu có (chỉ dùng cho miền revenue)")
    net_col: Optional[str] = Field(default=None, description="Tên cột Thực lãnh (Net) đối với bảng lương")
    base_salary_col: Optional[str] = Field(default=None, description="Tên cột Lương cơ bản đối với bảng lương")
    deduction_col: Optional[str] = Field(default=None, description="Tên cột Khấu trừ / BHXH đối với bảng lương")
    entity_name_col: Optional[str] = Field(default=None, description="Tên cột Họ và tên đi kèm Mã NV nếu có")


class DatasetProfile(BaseModel):
    """Hồ sơ tóm tắt của tệp dữ liệu doanh thu sau khi nạp và chuẩn hóa."""
    dataset_id: str = Field(..., description="Mã định danh dataset trong phiên")
    session_id: str = Field(..., description="Mã phiên hội thoại sở hữu dataset")
    file_name: str = Field(..., description="Tên tệp gốc (.xlsx/.csv)")
    sheet_name: Optional[str] = Field(default=None, description="Tên sheet được đọc (đối với Excel)")
    available_sheets: List[str] = Field(default_factory=list, description="Danh sách sheet có trong file Excel")
    row_count: int = Field(..., description="Số dòng dữ liệu hợp lệ sau khi làm sạch")
    excluded_summary_rows: int = Field(
        default=0,
        description="Số dòng tổng hợp (Tổng cộng/Total) đã tự động loại bỏ để tránh cộng dồn x2",
    )
    columns: List[str] = Field(default_factory=list, description="Danh sách tên cột sau khi chuẩn hóa")
    column_mapping: ColumnMapping = Field(..., description="Ánh xạ cột thời gian, doanh thu, phân loại")
    date_range: Optional[str] = Field(default=None, description="Khoảng thời gian dữ liệu nếu có cột ngày")
    total_revenue: float = Field(..., description="Tổng giá trị chỉ số chính toàn bộ tệp (đã tính bằng Python)")
    formatted_total_revenue: str = Field(..., description="Tổng giá trị chỉ số chính định dạng dễ đọc")
    currency_unit: str = Field(default="", description="Đơn vị tiền tệ phát hiện được (rỗng nếu tệp không khai báo)")
    dataset_domain: str = Field(default="revenue", description="Miền nghiệp vụ: revenue | payroll | general")
    primary_metric_label: str = Field(default="Tổng doanh thu", description="Nhãn chỉ số chính hiển thị trên UI")
    evaluated_formula_cells: int = Field(
        default=0,
        description="Số lượng ô công thức Excel đã tự động tính lại khi file chưa có cache",
    )
    suggested_questions: List[str] = Field(
        default_factory=list,
        description="Các câu hỏi gợi ý phân tích nhanh theo đúng cấu trúc cột của tệp",
    )


class KPIMetric(BaseModel):
    """Một thẻ chỉ số tổng kết (KPI Card) hiển thị trực quan trên giao diện."""
    label: str = Field(..., description="Tên chỉ số (VD: Tổng doanh thu)")
    value: float = Field(..., description="Giá trị số thực")
    formatted_value: str = Field(..., description="Giá trị định dạng đẹp (VD: 1,25 tỷ VNĐ)")
    delta: Optional[str] = Field(default=None, description="Mức tăng trưởng (VD: +12,4% so với kỳ trước)")
    delta_positive: Optional[bool] = Field(default=None, description="True nếu xu hướng tích cực, False nếu giảm")
    subtext: Optional[str] = Field(default=None, description="Chú thích bổ sung ngắn gọn")


class ChartSeries(BaseModel):
    """Định nghĩa một chuỗi dữ liệu (series) trên biểu đồ Recharts."""
    key: str = Field(..., description="Tên khóa dữ liệu trong từng object của mảng data")
    label: str = Field(..., description="Nhãn hiển thị tiếng Việt trong Legend/Tooltip")
    color: str = Field(default="#1A73E8", description="Mã màu hiển thị")


class ChartSpec(BaseModel):
    """Đặc tả biểu đồ trực quan chuẩn hóa để ReactJS Recharts render trực tiếp."""
    id: str = Field(..., description="Mã định danh biểu đồ")
    chart_type: Literal["bar", "line", "pie"] = Field(..., description="Loại biểu đồ mặc định")
    title: str = Field(..., description="Tiêu đề biểu đồ")
    subtitle: Optional[str] = Field(default=None, description="Phụ đề giải thích phạm vi dữ liệu")
    x_key: str = Field(..., description="Tên trường nhãn trục X (hoặc tên lát cắt Pie)")
    unit: str = Field(default="", description="Đơn vị hiển thị trên trục/tooltip (rỗng nếu chưa khai báo)")
    series: List[ChartSeries] = Field(default_factory=list, description="Danh sách chuỗi số liệu")
    data: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Mảng điểm dữ liệu đã gom nhóm gọn nhẹ (tối đa Top N + Khác)",
    )


class AnalyticsPayload(BaseModel):
    """Gói dữ liệu tổng kết & biểu đồ gọn nhẹ trả qua SSE và lưu lịch sử phiên."""
    dataset_id: str = Field(..., description="Mã dataset đã phân tích")
    file_name: str = Field(..., description="Tên tệp nguồn")
    sheet_name: Optional[str] = Field(default=None, description="Tên sheet nguồn nếu là Excel")
    row_count: int = Field(..., description="Số dòng dữ liệu tham gia tính toán")
    excluded_summary_rows: int = Field(default=0, description="Số dòng tổng hợp đã loại trừ")
    kpis: List[KPIMetric] = Field(default_factory=list, description="Danh sách KPI tổng kết")
    charts: List[ChartSpec] = Field(default_factory=list, description="Danh sách biểu đồ trực quan")
    currency_unit: str = Field(default="", description="Đơn vị tiền tệ của bộ dữ liệu (rỗng nếu chưa khai báo)")
    dataset_domain: str = Field(default="revenue", description="Miền nghiệp vụ: revenue | payroll | general")
    primary_metric_label: str = Field(default="Doanh thu", description="Nhãn chỉ số chính đang phân tích")
    evaluated_formula_cells: int = Field(default=0, description="Số ô công thức Excel đã tự động tính lại")
    summary_table_title: Optional[str] = Field(
        default=None,
        description="Tiêu đề rõ ngữ cảnh cho bảng tóm tắt (VD: Bảng xếp hạng Top 10 Tháng cao nhất)",
    )
    summary_table_columns: List[Dict[str, str]] = Field(
        default_factory=list,
        description="Định nghĩa cột động cho bảng tóm tắt (key, label, fmt)",
    )
    summary_table: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Bảng tóm tắt gọn nhẹ (Top nhóm/kỳ) phục vụ đối chiếu nhanh",
    )
    data_notes: List[str] = Field(
        default_factory=list,
        description="Các ghi chú đính chính dữ liệu (cột không tồn tại, năm chưa đủ 365 ngày...)",
    )


class AnalyticsAnalyzeRequest(BaseModel):
    """Yêu cầu phân tích đồng bộ một dataset đã tải lên."""
    session_id: str = Field(..., min_length=1, max_length=128)
    dataset_id: str = Field(..., min_length=1, max_length=128)
    query: str = Field(default="Tổng kết doanh thu và vẽ biểu đồ trực quan", min_length=1, max_length=2000)


class AnalyticsAnalyzeResponse(BaseModel):
    """Phản hồi đồng bộ cho API phân tích doanh thu."""
    session_id: str
    dataset_id: str
    answer: str
    analytics: AnalyticsPayload
    citations: List[Dict[str, Any]] = Field(default_factory=list)


class AnalyticsExportRequest(BaseModel):
    """Yêu cầu xuất kết quả phân tích số liệu ra tệp báo cáo chuẩn (.xlsx)."""
    analytics: AnalyticsPayload = Field(..., description="Gói dữ liệu phân tích (KPI, biểu đồ, bảng tổng hợp)")
    query: Optional[str] = Field(default=None, max_length=4000, description="Câu hỏi phân tích của người dùng")
    narrative: Optional[str] = Field(default=None, description="Nội dung nhận xét tổng kết AI đã sinh ra")
    session_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Mã phiên để tra cứu dữ liệu gốc đã làm sạch trong SessionDatasetStore",
    )
    dataset_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Định danh dataset (fallback sang analytics.dataset_id nếu để trống)",
    )
    include_raw_data: bool = Field(
        default=True,
        description="Có đính kèm sheet dữ liệu gốc đã làm sạch hay không",
    )
    report_title: str = Field(
        default="BÁO CÁO PHÂN TÍCH DỮ LIỆU NỘI BỘ",
        max_length=200,
        description="Tiêu đề chính trên banner báo cáo Excel",
    )
    department: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Phòng ban tùy chọn (chỉ hiển thị khi có giá trị)",
    )
    prepared_by: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Người lập báo cáo tùy chọn (chỉ hiển thị khi có giá trị)",
    )
