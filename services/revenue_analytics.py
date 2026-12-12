"""
services/revenue_analytics.py
Engine phân tích dữ liệu doanh thu (.xlsx, .csv) theo nguyên tắc Deterministic Calculation First:
- Tự động quét dòng tiêu đề (Auto Header Detection) và chọn sheet tốt nhất cho Excel.
- Tự động phát hiện và loại bỏ dòng 'Tổng cộng / Total' tránh cộng dồn x2.
- Chuẩn hóa số tiền thông minh (phân biệt định dạng Việt Nam 1.500.000 vs Quốc tế 1500.50).
- Chuẩn hóa ngày tháng đa định dạng (Excel serial, dd/mm/yyyy, yyyy-mm-dd, Tháng/Quý).
- Tính toán chính xác KPI & gom nhóm Top N + 'Khác' để sinh biểu đồ Cột (Bar), Đường (Line), Tròn (Pie).
- Hỗ trợ Intent Router phân tách rạch ròi giữa câu hỏi quy chế nội bộ và câu hỏi phân tích số liệu.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import logging
import math
import re
import unicodedata
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

import pandas as pd

from core.analytics_schemas import (
    AnalyticsPayload,
    ChartSeries,
    ChartSpec,
    ColumnMapping,
    DatasetProfile,
    KPIMetric,
)
from core.config import get_settings
from core.exceptions import DatasetNotFoundError, InvalidDatasetError
from services.excel_formula_evaluator import (
    load_excel_sheets_with_formulas,
    load_excel_sheets_with_metadata,
)
from services.memory import ChatMessage
from services.output_parser import SourceCitation
from services.revenue_dataset_store import SessionDatasetStore, StoredDataset, get_dataset_store

logger = logging.getLogger("revenue_analytics")

MAX_DATASET_BYTES = 20 * 1024 * 1024  # 20 MB
DEFAULT_TOP_N = 7
MAX_TOP_N = 15

# Bảng màu chuẩn phong cách Google Material / Gemini
CHART_PALETTE = [
    "#1A73E8",
    "#34A853",
    "#FBBC04",
    "#EA4335",
    "#9334E6",
    "#00ACC1",
    "#F06292",
    "#8D6E63",
]

# Các từ khóa nhận diện cột ngữ nghĩa (đã bỏ dấu tiếng Việt khi so khớp)
REVENUE_KEYWORDS = (
    "doanh thu", "doanhthu", "revenue", "sales", "thanh tien", "thanhtien",
    "tong tien", "tongtien", "gia tri", "giatri", "amount", "income", "turnover",
    "doanh so", "doanhso", "net sales", "gross sales",
)
DATE_KEYWORDS = (
    "ngay", "thang", "quy", "nam", "thoi gian", "thoigian",
    "date", "month", "quarter", "year", "period", "time", "created_at", "order_date",
)
QUANTITY_KEYWORDS = (
    "so luong", "soluong", "qty", "quantity", "units", "don hang", "so don", "count",
)
PROFIT_KEYWORDS = (
    "loi nhuan", "loinhuan", "profit", "margin", "net income", "lai gop", "lai rong", "tien lai",
)
PAYROLL_SIGNAL_KEYWORDS = (
    "luong", "thu nhap", "gross", "thuc lanh", "net", "bhxh", "phu cap",
    "tang ca", "ngay cong", "ma nv", "manv", "tien luong", "quy luong", "thuong kpi",
)
GROSS_KEYWORDS = ("tong thu nhap", "thu nhap gross", "gross", "tong luong")
NET_KEYWORDS = ("thuc lanh", "thuc nhan", "luong net", "thu nhap net", "net")
BASE_SALARY_KEYWORDS = ("luong co ban", "luong cb", "base salary", "basic salary", "muc luong")
DEDUCTION_KEYWORDS = ("khoan tru", "bhxh", "bhyt", "bao hiem", "khau tru", "thue tncn", "deduction", "tax")
EMPLOYEE_ID_KEYWORDS = ("ma nv", "manv", "ma nhan vien", "employee id", "emp id")
EMPLOYEE_NAME_KEYWORDS = ("ho va ten", "ho ten", "ten nhan vien", "employee name", "full name")
CATEGORICAL_NUMERIC_KEYWORDS = (
    "weekday", "day of week", "day_of_week", "dayofweek",
    "is_weekend", "is weekend", "is_holiday", "is holiday", "thu trong tuan",
)
RATE_OR_PRICE_KEYWORDS = ("price", "intensity", "rate", "ratio", "margin", "gia", "don gia", "ty le")
CATEGORY_KEYWORDS = (
    "san pham", "sanpham", "product", "item", "hang hoa", "dich vu",
    "bo phan", "bophan", "phong ban", "phongban", "department", "team", "don vi",
    "khu vuc", "khuvuc", "vung", "mien", "region", "branch", "chi nhanh", "cua hang",
    "kenh", "channel", "nhom", "danh muc", "category", "khach hang", "customer", "segment",
    "ma nv", "manv", "ma nhan vien", "chuc vu", "vi tri",
    "weekday", "day of week", "day_of_week", "dayofweek",
)

# Regex nhận diện dòng tổng hợp cuối bảng cần loại bỏ để tránh cộng dồn x2
SUMMARY_ROW_PATTERN = re.compile(
    r"^\s*(?:tổng\s*$|tổng\s+cộng|tổng\s+hợp|tổng\s+doanh\s+thu|tổng\s+số|tổng\s+lương|tổng\s+quỹ|"
    r"tổng\s+thu\s+nhập|cộng|total|grand\s+total|sub\s*total|sum)\b",
    re.IGNORECASE,
)

# Tín hiệu Intent Router: Quy chế nội bộ vs Phân tích dữ liệu
POLICY_STRONG_PATTERN = re.compile(
    r"(?:điều\s+\d+|chương\s+[ivxlcdm\d]+|khoản\s+\d+|quy\s+chế|quy\s+định|chính\s+sách|"
    r"nghỉ\s+phép|làm\s+việc\s+từ\s+xa|\bwfh\b|bảo\s+mật|mật\s+khẩu|phúc\s+lợi|bảo\s+hiểm|"
    r"hợp\s+đồng|kỷ\s+luật|khen\s+thưởng|hội\s+đồng\s+quản\s+trị|đại\s+hội\s+đồng|cổ\s+đông|"
    r"ban\s+kiểm\s+soát|tổng\s+giám\s+đốc|thẩm\s+quyền|thủ\s+tục|công\s+tác\s+phí|nhân\s+sự|"
    r"nội\s+quy|sổ\s+tay|quy\s+trình|cơ\s+cấu\s+tổ\s+chức|tài\s+liệu\s+nội\s+bộ|quyền\s+và\s+nghĩa\s+vụ)",
    re.IGNORECASE,
)
ANALYTICS_STRONG_PATTERN = re.compile(
    r"(?:doanh\s+thu|doanh\s+số|lợi\s+nhuận|số\s+liệu|biểu\s+đồ|chart|tổng\s+kết|tổng\s+hợp|"
    r"phân\s+tích|xu\s+hướng|tăng\s+trưởng|tỷ\s+trọng|"
    r"quỹ\s+lương|bảng\s+lương|thu\s+nhập|\bgross\b|\bnet\b|thực\s+lãnh|lương\s+cơ\s+bản|phụ\s+cấp|"
    r"tăng\s+ca|\bot\b|thưởng\s+kpi|bhxh|mã\s+nv|nhân\s+viên|"
    r"cơ\s+cấu\s+(?:doanh\s+thu|tỷ\s+trọng|bán\s+hàng|sản\s+phẩm|bộ\s+phận|phòng\s+ban|khu\s+vực|quỹ\s+lương|thu\s+nhập)|"
    r"\btop\s*\d*\b|cao\s+nhất|thấp\s+nhất|lớn\s+nhất|nhỏ\s+nhất|xếp\s+hạng|"
    r"theo\s+tháng|theo\s+quý|theo\s+ngày|theo\s+năm|theo\s+sản\s+phẩm|theo\s+bộ\s+phận|theo\s+khu\s+vực|"
    r"theo\s+phòng\s+ban|theo\s+kênh|báo\s+cáo\s+doanh|file|tệp|excel|csv|bảng\s+số|kpi|trung\s+bình|"
    r"vẽ\s+lại|đổi\s+sang\s+biểu\s+đồ|lọc\s+theo|so\s+sánh\s+nhóm)",
    re.IGNORECASE,
)
FOLLOWUP_ANALYTICS_PATTERN = re.compile(
    r"(?:còn\s+(?:quý|tháng|năm|nhóm|sản\s+phẩm|bộ\s+phận)|lọc\s+|vẽ\s+|chi\s+tiết\s+hơn|"
    r"so\s+sánh|tách\s+theo|nhóm\s+đầu|tháng\s+đó|kỳ\s+trước|kỳ\s+này|toàn\s+kỳ)",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt và chuyển chữ thường để so khớp linh hoạt."""
    s = unicodedata.normalize("NFD", str(text))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.replace("đ", "d").replace("Đ", "D")
    return re.sub(r"\s+", " ", s.lower()).strip()


def parse_smart_number(value: Any) -> Optional[float]:
    """
    Chuyển đổi chuỗi số tiền/số lượng sang float chính xác, phân biệt định dạng Việt Nam và Quốc tế:
    - Loại bỏ đơn vị tiền tệ (VND, VNĐ, đ, $, USD, €) và khoảng trắng.
    - Hỗ trợ số âm kế toán trong ngoặc đơn: '(1.200.000)' -> -1200000.0.
    - Nếu có cả '.' và ',': dấu xuất hiện sau cùng là dấu thập phân, dấu kia là phân cách hàng nghìn.
    - Nếu chỉ có '.': khớp '^\\d{1,3}(\\.\\d{3})+$' -> phân cách hàng nghìn; ngược lại -> thập phân.
    - Nếu chỉ có ',': khớp '^\\d{1,3}(,\\d{3})+$' -> phân cách hàng nghìn; ngược lại -> thập phân.
    """
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)

    raw = str(value).strip()
    if not raw or raw in {"-", "--", "N/A", "n/a", "null", "None", "nan"}:
        return None

    # Kiểm tra số âm kiểu kế toán (1.500.000)
    is_negative = False
    if raw.startswith("(") and raw.endswith(")"):
        is_negative = True
        raw = raw[1:-1].strip()

    # Loại bỏ ký hiệu tiền tệ và khoảng trắng
    cleaned = re.sub(r"(?i)\b(?:vnd|vnđ|usd|eur|đồng|dong)\b", "", raw)
    cleaned = cleaned.replace("₫", "").replace("đ", "").replace("Đ", "").replace("$", "").replace("€", "")
    cleaned = cleaned.replace(" ", "").replace("\u00a0", "").strip()

    if cleaned.startswith("-"):
        is_negative = not is_negative
        cleaned = cleaned[1:]
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:]

    if not cleaned:
        return None

    # Chỉ giữ lại chuỗi chỉ gồm chữ số, dấu chấm, dấu phẩy
    if not re.fullmatch(r"[\d.,]+", cleaned):
        return None

    has_dot = "." in cleaned
    has_comma = "," in cleaned

    try:
        if has_dot and has_comma:
            last_dot = cleaned.rfind(".")
            last_comma = cleaned.rfind(",")
            if last_dot > last_comma:
                # Quốc tế: 1,250,000.75
                num_str = cleaned.replace(",", "")
            else:
                # Việt Nam / Châu Âu: 1.250.000,75
                num_str = cleaned.replace(".", "").replace(",", ".")
        elif has_dot:
            if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", cleaned):
                # Phân cách hàng nghìn tiếng Việt: 1.500.000 hoặc 500.000
                num_str = cleaned.replace(".", "")
            else:
                # Dấu thập phân quốc tế: 1500.50 hoặc 12.5
                num_str = cleaned
        elif has_comma:
            if re.fullmatch(r"\d{1,3}(?:,\d{3})+", cleaned):
                # Phân cách hàng nghìn kiểu Mỹ: 1,500,000
                num_str = cleaned.replace(",", "")
            else:
                # Dấu thập phân tiếng Việt: 1500,5
                num_str = cleaned.replace(",", ".")
        else:
            num_str = cleaned

        val = float(num_str)
        return -val if is_negative else val
    except ValueError:
        return None


def format_exact_number(value: float, unit: str = "") -> str:
    """Định dạng số chính xác đến từng đơn vị (VD: 275.080.114 VNĐ) phục vụ đối chiếu kế toán/nhân sự."""
    suffix = f" {unit}" if unit else ""
    rounded = round(value, 2)
    if abs(rounded - round(rounded)) < 1e-6:
        return f"{int(round(rounded)):,}{suffix}".replace(",", ".")
    return (
        f"{rounded:,.2f}{suffix}"
        .replace(",", "X").replace(".", ",").replace("X", ".")
    )


def format_vnd(value: float, unit: str = "") -> str:
    """
    Định dạng giá trị số gọn đẹp theo chuẩn đọc tiếng Việt.
    Chỉ gắn đơn vị tiền tệ khi `unit` không rỗng để tránh tự gán 'VNĐ' cho dữ liệu chưa khai báo đơn vị.
    """
    suffix = f" {unit}" if unit else ""
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000_000:
        return (
            f"{sign}{abs_val / 1_000_000_000:,.2f} tỷ{suffix}"
            .replace(",", "X").replace(".", ",").replace("X", ".")
        )
    if abs_val >= 1_000_000:
        return (
            f"{sign}{abs_val / 1_000_000:,.2f} triệu{suffix}"
            .replace(",", "X").replace(".", ",").replace("X", ".")
        )
    if abs_val == int(abs_val):
        return f"{sign}{int(abs_val):,}{suffix}".replace(",", ".")
    return (
        f"{sign}{abs_val:,.2f}{suffix}"
        .replace(",", "X").replace(".", ",").replace("X", ".")
    )


def parse_smart_dates(series: pd.Series) -> pd.Series:
    """
    Chuẩn hóa cột thời gian đa định dạng sang pandas Timestamp:
    - Excel serial date (số nguyên/thực trong khoảng 30000..60000).
    - Chuỗi 'Tháng 01/2025', 'T1/2025', 'Q1/2025', '2025-Q1'.
    - Chuỗi 'dd/mm/yyyy' (dayfirst=True) và ISO 'yyyy-mm-dd'.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce")

    parsed_values: List[Any] = []
    for raw in series:
        if pd.isna(raw):
            parsed_values.append(pd.NaT)
            continue
        if isinstance(raw, (int, float)) and not isinstance(raw, bool):
            # Excel serial date (năm ~1982 đến ~2064)
            if 30000 <= raw <= 60000:
                parsed_values.append(pd.to_datetime("1899-12-30") + pd.to_timedelta(float(raw), unit="D"))
                continue
            # Năm dạng 2024, 2025
            if 1990 <= raw <= 2100 and float(raw).is_integer():
                parsed_values.append(pd.Timestamp(year=int(raw), month=1, day=1))
                continue

        text = str(raw).strip()
        if not text:
            parsed_values.append(pd.NaT)
            continue

        # Mẫu "Tháng 01/2025" hoặc "T1/2025" hoặc "01/2025"
        m_month = re.fullmatch(r"(?:tháng|thang|t)?\s*(\d{1,2})\s*[-/]\s*(\d{4})", text, re.IGNORECASE)
        if m_month:
            month_num, year_num = int(m_month.group(1)), int(m_month.group(2))
            if 1 <= month_num <= 12:
                parsed_values.append(pd.Timestamp(year=year_num, month=month_num, day=1))
                continue

        # Mẫu "2025-01"
        m_ym = re.fullmatch(r"(\d{4})\s*[-/]\s*(\d{1,2})", text)
        if m_ym:
            year_num, month_num = int(m_ym.group(1)), int(m_ym.group(2))
            if 1 <= month_num <= 12:
                parsed_values.append(pd.Timestamp(year=year_num, month=month_num, day=1))
                continue

        # Mẫu Quý: "Q1/2025", "Quý 2 2025", "2025-Q3"
        m_q1 = re.fullmatch(r"(?:quý|quy|q)\s*([1-4])\s*[-/\s]\s*(\d{4})", text, re.IGNORECASE)
        if m_q1:
            q_num, year_num = int(m_q1.group(1)), int(m_q1.group(2))
            parsed_values.append(pd.Timestamp(year=year_num, month=(q_num - 1) * 3 + 1, day=1))
            continue
        m_q2 = re.fullmatch(r"(\d{4})\s*[-/\s]\s*(?:quý|quy|q)\s*([1-4])", text, re.IGNORECASE)
        if m_q2:
            year_num, q_num = int(m_q2.group(1)), int(m_q2.group(2))
            parsed_values.append(pd.Timestamp(year=year_num, month=(q_num - 1) * 3 + 1, day=1))
            continue

        # Chuỗi ISO yyyy-mm-dd ưu tiên dayfirst=False, còn dd/mm/yyyy dùng dayfirst=True
        is_iso = bool(re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}", text))
        ts = pd.to_datetime(text, dayfirst=not is_iso, errors="coerce")
        parsed_values.append(ts)

    return pd.Series(parsed_values, index=series.index)


def _detect_header_row(raw_df: pd.DataFrame, max_scan_rows: int = 10) -> int:
    """
    Quét tối đa 10 dòng đầu để tìm dòng tiêu đề (header) hợp lệ nhất.
    Tránh lỗi file Excel có 2-3 dòng tiêu đề công ty ở trên cùng tạo ra nhiều cột 'Unnamed'.
    """
    if raw_df.empty:
        return 0

    scan_limit = min(max_scan_rows, len(raw_df))
    best_row = 0
    best_score = -1.0

    for idx in range(scan_limit):
        row = raw_df.iloc[idx]
        non_null = [str(v).strip() for v in row if pd.notna(v) and str(v).strip() != ""]
        if len(non_null) < 2:
            # Dòng chỉ có 1 ô (thường là tiêu đề công ty / banner) -> điểm thấp
            score = len(non_null) * 0.5
        else:
            unique_ratio = len(set(non_null)) / len(non_null)
            # Ưu tiên ô dạng chuỗi không phải toàn chữ số thuần
            text_cells = sum(1 for v in non_null if parse_smart_number(v) is None)
            keyword_hits = 0
            for v in non_null:
                norm = _strip_accents(v)
                if any(k in norm for k in REVENUE_KEYWORDS + DATE_KEYWORDS + CATEGORY_KEYWORDS + PAYROLL_SIGNAL_KEYWORDS):
                    keyword_hits += 1
            score = len(non_null) * 1.5 + text_cells * 1.0 + unique_ratio * 2.0 + keyword_hits * 3.0

        if score > best_score:
            best_score = score
            best_row = idx

    return best_row


def _normalize_dataframe_with_meta(
    raw_df: pd.DataFrame,
    sheet_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[pd.DataFrame, List[int]]:
    """
    Áp dụng dòng header tự nhận diện (hỗ trợ gộp header 2 tầng có merge ngang/dọc)
    và trả về kèm danh sách chỉ số hàng gốc 0-based trong `raw_df` để đối chiếu công thức SUM.
    """
    if raw_df.empty:
        return raw_df, []

    header_idx = _detect_header_row(raw_df)
    num_cols = raw_df.shape[1]
    merged_ranges: List[Tuple[int, int, int, int]] = (sheet_meta or {}).get("merged_ranges", [])

    def _clean_cell_text(val: Any) -> str:
        if pd.isna(val):
            return ""
        return re.sub(r"\s+", " ", str(val).replace("\n", " ")).strip()

    parent_vals = [_clean_cell_text(raw_df.iat[header_idx, c]) for c in range(num_cols)]

    # Kiểm tra xem dòng header_idx + 1 có phải dòng sub-header (tiêu đề con của ô gộp) không
    is_two_row_header = False
    if header_idx + 1 < len(raw_df):
        child_vals = [_clean_cell_text(raw_df.iat[header_idx + 1, c]) for c in range(num_cols)]
        child_non_empty = [v for v in child_vals if v]
        child_numeric = sum(1 for v in child_non_empty if parse_smart_number(v) is not None)

        has_header_merge = any(
            (r1 == header_idx == r2 and c2 > c1) or (r1 == header_idx and r2 == header_idx + 1)
            for r1, c1, r2, c2 in merged_ranges
        )
        has_parent_gap_with_child = any(
            not parent_vals[c] and child_vals[c] for c in range(num_cols)
        )
        if len(child_non_empty) >= 2 and child_numeric == 0 and (has_header_merge or has_parent_gap_with_child):
            is_two_row_header = True

    if is_two_row_header:
        # Lan truyền tên tiêu đề cha theo vùng merge ngang (hoặc các ô trống kề bên có tiêu đề con)
        filled_parents = list(parent_vals)
        for r1, c1, r2, c2 in merged_ranges:
            if r1 <= header_idx <= r2 and c2 > c1 and c1 < num_cols:
                p_txt = filled_parents[c1]
                if p_txt:
                    for c in range(c1, min(c2 + 1, num_cols)):
                        if not filled_parents[c]:
                            filled_parents[c] = p_txt

        # Fallback nếu không có metadata merge: lấp ô trống ngay bên phải nếu hàng dưới có text con
        if not merged_ranges:
            last_parent = ""
            for c in range(num_cols):
                if filled_parents[c]:
                    last_parent = filled_parents[c]
                elif child_vals[c] and last_parent:
                    filled_parents[c] = last_parent

        raw_col_names: List[str] = []
        for c in range(num_cols):
            p = filled_parents[c]
            ch = child_vals[c]
            if p and ch:
                p_norm = _strip_accents(p)
                ch_norm = _strip_accents(ch)
                if p_norm in ch_norm:
                    raw_col_names.append(ch)
                elif ch_norm in p_norm:
                    raw_col_names.append(p)
                else:
                    raw_col_names.append(f"{p} - {ch}")
            else:
                raw_col_names.append(p or ch or f"Cot_{c + 1}")
        data_start_idx = header_idx + 2
    else:
        raw_col_names = [v or f"Cot_{c + 1}" for c, v in enumerate(parent_vals)]
        data_start_idx = header_idx + 1

    seen: Dict[str, int] = {}
    new_cols: List[str] = []
    for name in raw_col_names:
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        new_cols.append(name)

    df = raw_df.iloc[data_start_idx:].copy()
    df.columns = new_cols
    non_empty_mask = df.notna().any(axis=1)
    orig_row_indices = [int(idx) for idx in df.index[non_empty_mask]]
    df = df.loc[non_empty_mask].reset_index(drop=True)
    # Bỏ các cột hoàn toàn trống
    df = df.dropna(axis=1, how="all")
    return df, orig_row_indices


def _normalize_dataframe_with_header(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Áp dụng dòng header tự nhận diện và dọn các cột/dòng rỗng hoàn toàn."""
    df, _ = _normalize_dataframe_with_meta(raw_df, None)
    return df


class RevenueAnalyticsService:
    """
    Dịch vụ phân tích dữ liệu doanh thu và sinh biểu đồ trực quan.
    """

    def __init__(self, store: Optional[SessionDatasetStore] = None) -> None:
        self.store = store or get_dataset_store()

    # =========================================================================
    # 1. Nạp tệp (.csv, .xlsx) & Tự động nhận diện cấu trúc
    # =========================================================================

    def load_and_profile(
        self,
        session_id: str,
        file_name: str,
        file_bytes: bytes,
        sheet_name: Optional[str] = None,
    ) -> DatasetProfile:
        """Đọc tệp .csv / .xlsx, làm sạch dữ liệu, tính tổng sơ bộ và lưu vào SessionDatasetStore."""
        if not file_bytes:
            raise InvalidDatasetError("Tệp tải lên rỗng (0 byte).", file_name=file_name)
        if len(file_bytes) > MAX_DATASET_BYTES:
            raise InvalidDatasetError(
                f"Dung lượng tệp vượt quá giới hạn tối đa ({MAX_DATASET_BYTES // (1024 * 1024)} MB).",
                file_name=file_name,
            )

        ext = file_name.lower().rsplit(".", 1)[-1] if "." in file_name else ""
        if ext not in {"csv", "xlsx", "xls"}:
            raise InvalidDatasetError(
                "Chỉ hỗ trợ tệp dữ liệu định dạng .xlsx, .xls hoặc .csv.",
                file_name=file_name,
            )

        selected_sheet: Optional[str] = None
        available_sheets: List[str] = []
        evaluated_formula_cells = 0
        orig_row_indices: List[int] = []
        sum_formula_rows: Set[int] = set()

        if ext == "csv":
            df = self._read_csv_bytes(file_bytes, file_name)
        else:
            df, selected_sheet, available_sheets, evaluated_formula_cells, orig_row_indices, sum_formula_rows = (
                self._read_excel_bytes(file_bytes, file_name, preferred_sheet=sheet_name)
            )

        if df.empty or len(df.columns) == 0:
            raise InvalidDatasetError("Không tìm thấy dữ liệu bảng hợp lệ trong tệp.", file_name=file_name)

        # Tự động tách dòng tổng bộ phận thành cột 'Bộ phận', loại bỏ dòng TỔNG và dòng ghi chú/footer
        df, excluded_summary_rows = self._clean_section_subtotals_and_footers(
            df=df,
            orig_row_indices=orig_row_indices,
            sum_formula_rows=sum_formula_rows,
        )
        if df.empty:
            raise InvalidDatasetError("Tệp không còn dòng dữ liệu chi tiết nào sau khi làm sạch.", file_name=file_name)

        # Nhận diện cột ngữ nghĩa & chuẩn hóa kiểu dữ liệu
        mapping, cleaned_df, currency_unit = self._detect_and_clean_columns(df, file_name)

        # Tính tổng chỉ số chính & khoảng thời gian
        total_revenue = float(cleaned_df[mapping.revenue_col].sum())
        date_range: Optional[str] = None
        if mapping.date_col and "_parsed_date" in cleaned_df.columns:
            valid_dates = cleaned_df["_parsed_date"].dropna()
            if not valid_dates.empty:
                min_d = valid_dates.min().strftime("%d/%m/%Y")
                max_d = valid_dates.max().strftime("%d/%m/%Y")
                date_range = f"{min_d} – {max_d}" if min_d != max_d else min_d

        dataset_id = f"ds-{uuid.uuid4().hex[:10]}"
        suggested_questions = self._build_suggested_questions(mapping)

        if mapping.dataset_domain == "revenue":
            profile_metric_label = "Tổng doanh thu"
        else:
            rev_name = mapping.revenue_col
            profile_metric_label = rev_name if rev_name.lower().startswith("tổng") else f"Tổng {rev_name}"

        profile = DatasetProfile(
            dataset_id=dataset_id,
            session_id=session_id,
            file_name=file_name,
            sheet_name=selected_sheet,
            available_sheets=available_sheets,
            row_count=len(cleaned_df),
            excluded_summary_rows=excluded_summary_rows,
            columns=[c for c in cleaned_df.columns if not c.startswith("_")],
            column_mapping=mapping,
            date_range=date_range,
            total_revenue=round(total_revenue, 2),
            formatted_total_revenue=format_vnd(total_revenue, currency_unit),
            currency_unit=currency_unit,
            dataset_domain=mapping.dataset_domain,
            primary_metric_label=profile_metric_label,
            evaluated_formula_cells=evaluated_formula_cells,
            suggested_questions=suggested_questions,
        )

        self.store.save_dataset(session_id=session_id, profile=profile, dataframe=cleaned_df)
        logger.info(
            "Đã nạp dataset '%s' (domain=%s, id=%s, session=%s): %d dòng (lọc %d dòng tổng, tính %d ô công thức), %s=%s",
            file_name,
            mapping.dataset_domain,
            dataset_id,
            session_id,
            len(cleaned_df),
            excluded_summary_rows,
            evaluated_formula_cells,
            profile_metric_label,
            profile.formatted_total_revenue,
        )
        return profile

    def _read_csv_bytes(self, file_bytes: bytes, file_name: str) -> pd.DataFrame:
        """Đọc CSV tự động xử lý encoding (UTF-8-SIG/UTF-8/Latin-1) và dấu phân cách (',' hoặc ';')."""
        text: Optional[str] = None
        for enc in ("utf-8-sig", "utf-8", "cp1258", "latin-1"):
            try:
                text = file_bytes.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            raise InvalidDatasetError("Không thể giải mã bảng mã ký tự của tệp CSV.", file_name=file_name)

        # Tự dò dấu phân cách bằng csv.Sniffer
        sep = ","
        sample = "\n".join(text.splitlines()[:10])
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
            sep = dialect.delimiter
        except Exception:
            if sample.count(";") > sample.count(","):
                sep = ";"

        try:
            raw_df = pd.read_csv(io.StringIO(text), sep=sep, header=None, dtype=object)
        except Exception as exc:
            raise InvalidDatasetError(f"Lỗi đọc cấu trúc CSV: {exc}", file_name=file_name) from exc

        return _normalize_dataframe_with_header(raw_df)

    def _read_excel_bytes(
        self,
        file_bytes: bytes,
        file_name: str,
        preferred_sheet: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, Optional[str], List[str], int, List[int], Set[int]]:
        """Đọc file Excel (.xlsx/.xls), tự tính công thức chưa cache, gộp header 2 tầng và chọn sheet chi tiết."""
        try:
            sheet_dfs, sheets, evaluated_count, sheet_meta = load_excel_sheets_with_metadata(file_bytes)
        except Exception as exc:
            raise InvalidDatasetError(f"Không thể mở tệp Excel: {exc}", file_name=file_name) from exc

        if not sheets:
            raise InvalidDatasetError("Tệp Excel không có sheet nào.", file_name=file_name)

        if preferred_sheet and preferred_sheet in sheets:
            raw_df = sheet_dfs.get(preferred_sheet, pd.DataFrame())
            meta = sheet_meta.get(preferred_sheet, {})
            norm_df, orig_rows = _normalize_dataframe_with_meta(raw_df, meta)
            return norm_df, preferred_sheet, sheets, evaluated_count, orig_rows, set(meta.get("sum_formula_rows", set()))

        # Chấm điểm từng sheet để ưu tiên sheet dữ liệu chi tiết (doanh thu hoặc bảng lương)
        best_sheet = sheets[0]
        best_df = pd.DataFrame()
        best_orig_rows: List[int] = []
        best_sum_rows: Set[int] = set()
        best_score = -1.0

        for s_name in sheets:
            try:
                raw_df = sheet_dfs.get(s_name, pd.DataFrame())
                meta = sheet_meta.get(s_name, {})
                norm_df, orig_rows = _normalize_dataframe_with_meta(raw_df, meta)
                if norm_df.empty:
                    continue
                col_norms = [_strip_accents(c) for c in norm_df.columns]
                rev_bonus = 50.0 if any(any(k in cn for k in REVENUE_KEYWORDS) for cn in col_norms) else 0.0
                payroll_bonus = 55.0 if any(any(k in cn for k in GROSS_KEYWORDS + NET_KEYWORDS + BASE_SALARY_KEYWORDS) for cn in col_norms) else 0.0
                date_bonus = 20.0 if any(any(k in cn for k in DATE_KEYWORDS) for cn in col_norms) else 0.0
                s_norm = _strip_accents(s_name)
                summary_penalty = -40.0 if any(tok in s_norm for tok in ("tong hop", "tong_hop", "summary")) else 0.0
                score = min(len(norm_df), 500) + len(norm_df.columns) * 3.0 + max(rev_bonus, payroll_bonus) + date_bonus + summary_penalty
                if score > best_score:
                    best_score = score
                    best_sheet = s_name
                    best_df = norm_df
                    best_orig_rows = orig_rows
                    best_sum_rows = set(meta.get("sum_formula_rows", set()))
            except Exception:
                continue

        return best_df, best_sheet, sheets, evaluated_count, best_orig_rows, best_sum_rows

    @staticmethod
    def _clean_section_subtotals_and_footers(
        df: pd.DataFrame,
        orig_row_indices: List[int],
        sum_formula_rows: Set[int],
    ) -> Tuple[pd.DataFrame, int]:
        """
        Làm sạch bảng tổng hợp đa tầng:
        1. Cắt bỏ dòng TỔNG cuối bảng và mọi dòng ghi chú/footer phía sau không có số liệu (VD: 'Thành viên nhóm').
        2. Phát hiện các dòng tổng bộ phận (=SUM(...) hoặc 'BỘ PHẬN ...' có STT trống), tách nhãn bộ phận thành
           cột 'Bộ phận' cho các nhân sự bên dưới rồi loại bỏ dòng tổng bộ phận để tránh cộng trùng 2x.
        3. Loại bỏ các dòng rác hoàn toàn trống số liệu.
        """
        if df.empty:
            return df, 0

        col_norms = {c: _strip_accents(c) for c in df.columns}
        stt_col = next((c for c in df.columns[:3] if col_norms[c] in {"stt", "no", "tt"}), None)

        # Nhận diện các cột có dữ liệu số (bỏ qua cột STT)
        numeric_like_cols: List[str] = []
        for col in df.columns:
            if col == stt_col:
                continue
            vals = [v for v in df[col] if pd.notna(v) and str(v).strip() not in {"", "-", "--", "—"}]
            if not vals:
                continue
            parsed_cnt = sum(1 for v in vals if parse_smart_number(v) is not None)
            if parsed_cnt / len(vals) >= 0.35:
                numeric_like_cols.append(col)

        def _row_num_count(row_series: pd.Series) -> int:
            cnt = 0
            for c in numeric_like_cols:
                if parse_smart_number(row_series[c]) is not None:
                    cnt += 1
            return cnt

        check_cols = list(df.columns[: min(4, len(df.columns))])
        excluded = 0

        # Bước 1: Tìm dòng TỔNG cuối bảng -> loại dòng TỔNG và các dòng footer ghi chú rỗng số liệu phía sau
        grand_total_positions: List[int] = []
        for pos in range(len(df)):
            if any(
                bool(SUMMARY_ROW_PATTERN.match(str(df.iloc[pos][c]).strip()))
                for c in check_cols
                if pd.notna(df.iloc[pos][c])
            ):
                grand_total_positions.append(pos)

        keep_mask = [True] * len(df)
        if grand_total_positions:
            for gt_pos in grand_total_positions:
                keep_mask[gt_pos] = False
                excluded += 1
            # Các dòng nằm sau dòng TỔNG cuối cùng mà không có số liệu (VD: danh sách Thành viên nhóm) -> cắt bỏ
            last_gt = grand_total_positions[-1]
            if len(numeric_like_cols) >= 2:
                for pos in range(last_gt + 1, len(df)):
                    if _row_num_count(df.iloc[pos]) == 0:
                        keep_mask[pos] = False

        # Bước 2: Phát hiện dòng tổng bộ phận (hàng có >=2 công thức SUM hoặc nhãn 'BỘ PHẬN...' với STT trống)
        section_header_pat = re.compile(
            r"^\s*(?:bộ\s*phận|phòng\s*ban|phòng|nhóm|khối|chi\s*nhánh|đơn\s*vị|department|team)\b",
            re.IGNORECASE,
        )
        section_positions: Dict[int, str] = {}
        for pos in range(len(df)):
            if not keep_mask[pos]:
                continue
            orig_r = orig_row_indices[pos] if pos < len(orig_row_indices) else -1
            is_sum_row = orig_r in sum_formula_rows

            stt_empty = True
            if stt_col is not None:
                stt_val = df.iloc[pos][stt_col]
                stt_empty = pd.isna(stt_val) or str(stt_val).strip() == ""

            label_text: Optional[str] = None
            for c in df.columns[: min(3, len(df.columns))]:
                if c == stt_col:
                    continue
                raw_v = df.iloc[pos][c]
                if pd.notna(raw_v):
                    txt = str(raw_v).strip()
                    if txt and parse_smart_number(txt) is None:
                        label_text = txt
                        break

            is_section_label = bool(label_text and section_header_pat.match(label_text) and stt_empty)
            if (is_sum_row and stt_empty and label_text) or is_section_label:
                section_positions[pos] = label_text or "Khác"

        has_dept_col = any(
            k in cn
            for cn in col_norms.values()
            for k in ("bo phan", "phong ban", "department")
        )
        section_values: List[str] = []
        kept_indices: List[int] = []
        current_section = "Chưa phân loại"

        for pos in range(len(df)):
            if not keep_mask[pos]:
                continue
            if pos in section_positions:
                current_section = section_positions[pos]
                excluded += 1
                continue
            # Loại bỏ các dòng ghi chú/tiêu đề lọt vào bảng (không có ô số hợp lệ nào)
            if len(numeric_like_cols) >= 2 and _row_num_count(df.iloc[pos]) == 0:
                continue
            kept_indices.append(pos)
            section_values.append(current_section)

        cleaned_df = df.iloc[kept_indices].reset_index(drop=True)
        if section_positions and not has_dept_col and len(section_values) == len(cleaned_df) and len(set(section_values)) >= 1:
            cleaned_df["Bộ phận"] = section_values

        return cleaned_df, excluded

    def _detect_and_clean_columns(
        self,
        df: pd.DataFrame,
        file_name: str,
    ) -> Tuple[ColumnMapping, pd.DataFrame, str]:
        """Tự động phát hiện miền dữ liệu (Doanh thu / Bảng lương / Chung), chuẩn hóa toàn bộ cột số và cột phân loại."""
        cleaned = df.copy()
        col_norms = {col: _strip_accents(col) for col in cleaned.columns}

        # Chuyển đổi thử các cột số bằng parse_smart_number (bỏ qua ô trống và dấu '-')
        numeric_candidates: Dict[str, pd.Series] = {}
        for col in cleaned.columns:
            parsed = cleaned[col].apply(parse_smart_number)
            non_null_raw = sum(
                1
                for v in cleaned[col]
                if pd.notna(v) and str(v).strip() not in {"", "-", "--", "—", "N/A", "n/a"}
            )
            if non_null_raw == 0:
                continue
            valid_ratio = parsed.notna().sum() / non_null_raw
            if valid_ratio >= 0.65:
                numeric_candidates[col] = parsed.astype(float)

        if not numeric_candidates:
            raise InvalidDatasetError(
                "Không tìm thấy cột số liệu hợp lệ trong tệp.",
                file_name=file_name,
            )

        # Ép kiểu float sạch cho TẤT CẢ các cột số hợp lệ (loại trừ cột năm/STT/mã số & cột phân loại dạng mã như Weekday)
        id_or_year_bad = ("stt", "id", "ma ", "nam", "year", "thang", "month")
        categorical_numeric_cols: set[str] = set()
        numeric_cols: List[str] = []
        for col, ser in numeric_candidates.items():
            norm = col_norms[col]
            nunique_val = int(ser.dropna().nunique())
            is_cat_code = (
                (norm == "thu" or any(k in norm for k in CATEGORICAL_NUMERIC_KEYWORDS))
                and 2 <= nunique_val <= 12
            )
            if is_cat_code:
                categorical_numeric_cols.add(col)
                cleaned[col] = ser.apply(
                    lambda v: str(int(v)) if pd.notna(v) and float(v).is_integer() else (str(v) if pd.notna(v) else "Chưa phân loại")
                )
                continue

            cleaned[col] = ser.fillna(0.0)
            if not any(bad in norm for bad in id_or_year_bad):
                numeric_cols.append(col)
        if not numeric_cols:
            numeric_cols = [c for c in numeric_candidates.keys() if c not in categorical_numeric_cols] or list(numeric_candidates.keys())

        # Nhận diện miền nghiệp vụ (dataset_domain): 'payroll' vs 'revenue' vs 'general'
        payroll_hits = sum(
            1 for norm in col_norms.values() if any(k in norm for k in PAYROLL_SIGNAL_KEYWORDS)
        )
        has_explicit_revenue = any(
            col in numeric_candidates and any(k in col_norms[col] for k in REVENUE_KEYWORDS)
            for col in cleaned.columns
        )
        if payroll_hits >= 2 and not has_explicit_revenue:
            dataset_domain = "payroll"
        elif has_explicit_revenue:
            dataset_domain = "revenue"
        else:
            dataset_domain = "general"

        # 1. Chọn cột chỉ số chính (revenue_col / primary metric)
        def _is_net_col(norm_str: str) -> bool:
            return norm_str == "nhan" or any(k in norm_str for k in NET_KEYWORDS)

        revenue_col: Optional[str] = None
        if dataset_domain == "payroll":
            for col in numeric_cols:
                if any(k in col_norms[col] for k in GROSS_KEYWORDS):
                    revenue_col = col
                    break
            if revenue_col is None:
                for col in numeric_cols:
                    if _is_net_col(col_norms[col]):
                        revenue_col = col
                        break
            if revenue_col is None:
                for col in numeric_cols:
                    if any(k in col_norms[col] for k in BASE_SALARY_KEYWORDS):
                        revenue_col = col
                        break
        else:
            for col in numeric_cols:
                if any(k in col_norms[col] for k in REVENUE_KEYWORDS):
                    revenue_col = col
                    break

        if revenue_col is None:
            fallback_candidates = [
                col for col in numeric_cols
                if not any(bad in col_norms[col] for bad in ("ngay cong", "gio tang ca", "so luong"))
            ] or numeric_cols
            revenue_col = max(fallback_candidates, key=lambda c: abs(cleaned[c].sum()))

        # 2. Phát hiện đơn vị tiền tệ CHỈ từ cột chỉ số chính & mẫu giá trị của cột đó (tránh khớp nhầm cột 'Hợp đồng')
        currency_unit = ""
        rev_col_raw = str(revenue_col)
        rev_col_norm = col_norms[revenue_col]
        sample_vals = " ".join(str(v) for v in df[revenue_col].dropna().head(20))

        if re.search(r"\busd\b", rev_col_norm) or "$" in rev_col_raw or "$" in sample_vals or re.search(r"\bUSD\b", sample_vals, re.IGNORECASE):
            currency_unit = "USD"
        elif re.search(r"\beur\b", rev_col_norm) or "€" in rev_col_raw or "€" in sample_vals or re.search(r"\bEUR\b", sample_vals, re.IGNORECASE):
            currency_unit = "EUR"
        elif (
            re.search(r"\b(?:vnd|vnđ|đồng|dong)\b", rev_col_raw, re.IGNORECASE)
            or "₫" in rev_col_raw
            or re.search(r"(?:vnd|vnđ|đồng|₫|\d\s*đ\b)", sample_vals, re.IGNORECASE)
            or (
                any(
                    vn_kw in rev_col_norm
                    for vn_kw in (
                        "doanh thu", "thanh tien", "tong tien", "doanh so",
                        "luong", "thu nhap", "thuc lanh", "gross", "net",
                    )
                )
                and cleaned[revenue_col].abs().median() >= 100_000
            )
        ):
            currency_unit = "VNĐ"

        # 3. Chọn các cột phụ trợ theo đúng miền nghiệp vụ
        profit_col: Optional[str] = None
        quantity_col: Optional[str] = None
        net_col: Optional[str] = None
        base_salary_col: Optional[str] = None
        deduction_col: Optional[str] = None
        entity_name_col: Optional[str] = None

        if dataset_domain == "payroll":
            # Tổng hợp cột dẫn xuất 'Tổng phụ cấp' nếu bảng chỉ có các cột phụ cấp con (ăn trưa, điện thoại, trách nhiệm...)
            allowance_cols = [c for c in numeric_cols if "phu cap" in col_norms[c]]
            if len(allowance_cols) >= 2 and not any(
                any(tk in col_norms[c] for tk in ("tong", "total", "cong")) for c in allowance_cols
            ):
                cleaned["Tổng phụ cấp"] = cleaned[allowance_cols].sum(axis=1)
                numeric_cols.append("Tổng phụ cấp")
                col_norms["Tổng phụ cấp"] = "tong phu cap"

            deduction_candidates: List[str] = []
            for col in numeric_cols:
                norm = col_norms[col]
                if net_col is None and col != revenue_col and _is_net_col(norm):
                    net_col = col
                elif base_salary_col is None and any(k in norm for k in BASE_SALARY_KEYWORDS):
                    base_salary_col = col
                elif any(k in norm for k in DEDUCTION_KEYWORDS):
                    deduction_candidates.append(col)

            if deduction_candidates:
                deduction_col = next(
                    (c for c in deduction_candidates if any(tk in col_norms[c] for tk in ("tong", "total", "cong"))),
                    deduction_candidates[0],
                )
        else:
            for col in numeric_cols:
                if col == revenue_col:
                    continue
                norm = col_norms[col]
                if profit_col is None and any(k in norm for k in PROFIT_KEYWORDS):
                    profit_col = col
                elif quantity_col is None and any(k in norm for k in QUANTITY_KEYWORDS):
                    quantity_col = col

        # Tìm cột Họ và tên (để hiển thị kèm Mã NV khi xếp hạng)
        for col, norm in col_norms.items():
            if col not in numeric_candidates and any(k in norm for k in EMPLOYEE_NAME_KEYWORDS):
                entity_name_col = col
                break

        # 4. Chọn cột thời gian (date_col)
        date_col: Optional[str] = None
        excluded_numeric = set(numeric_cols)
        for col, norm in col_norms.items():
            if col in excluded_numeric:
                continue
            if any(k in norm for k in DATE_KEYWORDS):
                parsed_dt = parse_smart_dates(cleaned[col])
                if parsed_dt.notna().sum() >= max(1, int(len(cleaned) * 0.5)):
                    date_col = col
                    cleaned["_parsed_date"] = parsed_dt
                    break

        if date_col is None:
            for col in cleaned.columns:
                if col in excluded_numeric or col in numeric_candidates:
                    continue
                parsed_dt = parse_smart_dates(cleaned[col])
                if parsed_dt.notna().sum() >= max(2, int(len(cleaned) * 0.7)):
                    date_col = col
                    cleaned["_parsed_date"] = parsed_dt
                    break

        # 5. Chọn các cột phân loại (category_cols)
        excluded_cols = excluded_numeric | {date_col, entity_name_col}
        cat_priority: List[str] = []
        cat_others: List[str] = []
        for col in cleaned.columns:
            if col in excluded_cols or col.startswith("_") or (col in numeric_candidates and col not in categorical_numeric_cols):
                continue
            norm = col_norms[col]
            if any(bad in norm for bad in ("stt", "ghi chu", "note", "mo ta", "description")):
                continue
            nunique = cleaned[col].dropna().astype(str).str.strip().nunique()
            if nunique < 2:
                continue
            cleaned[col] = cleaned[col].fillna("Chưa phân loại").astype(str).str.strip().replace("", "Chưa phân loại")
            if any(k in norm for k in CATEGORY_KEYWORDS):
                cat_priority.append(col)
            elif nunique <= max(30, int(len(cleaned) * 0.8)):
                cat_others.append(col)

        # Với bảng lương, ưu tiên Phòng ban / Bộ phận đứng đầu, tiếp theo là Mã NV
        if dataset_domain == "payroll":
            cat_priority.sort(
                key=lambda c: 0
                if any(k in col_norms[c] for k in ("phong ban", "bo phan", "department", "don vi"))
                else (1 if any(k in col_norms[c] for k in EMPLOYEE_ID_KEYWORDS) else 2)
            )

        category_cols = (cat_priority + cat_others)[:5]
        if not category_cols and entity_name_col:
            cleaned[entity_name_col] = cleaned[entity_name_col].fillna("Chưa phân loại").astype(str).str.strip()
            category_cols = [entity_name_col]

        primary_metric_label = "Doanh thu" if dataset_domain == "revenue" else revenue_col

        mapping = ColumnMapping(
            dataset_domain=dataset_domain,
            date_col=date_col,
            revenue_col=revenue_col,
            primary_metric_label=primary_metric_label,
            category_cols=category_cols,
            numeric_cols=numeric_cols,
            quantity_col=quantity_col,
            profit_col=profit_col,
            net_col=net_col,
            base_salary_col=base_salary_col,
            deduction_col=deduction_col,
            entity_name_col=entity_name_col,
        )
        return mapping, cleaned, currency_unit

    @staticmethod
    def _build_suggested_questions(mapping: ColumnMapping) -> List[str]:
        """Sinh các câu hỏi gợi ý sát với miền dữ liệu và cấu trúc cột thực tế của tệp."""
        if mapping.dataset_domain == "payroll":
            suggestions = ["Tổng kết toàn bộ quỹ lương (Gross & Net) và vẽ biểu đồ theo phòng ban"]
            emp_col = next(
                (c for c in mapping.category_cols if any(k in _strip_accents(c) for k in EMPLOYEE_ID_KEYWORDS)),
                None,
            )
            if emp_col:
                suggestions.append(f"Top 5 {emp_col} có tổng thu nhập (Gross) cao nhất")
            dept_col = next(
                (c for c in mapping.category_cols if any(k in _strip_accents(c) for k in ("phong ban", "bo phan", "department"))),
                None,
            )
            if dept_col:
                suggestions.append(f"So sánh tỷ trọng quỹ lương theo {dept_col} (biểu đồ cột & tròn)")
            if mapping.net_col:
                suggestions.append(f"Tính tổng {mapping.revenue_col}, tổng {mapping.net_col} và vẽ biểu đồ so sánh")
            return suggestions[:4]

        suggestions = ["Tổng kết doanh thu toàn kỳ và vẽ biểu đồ trực quan"]
        if mapping.date_col:
            suggestions.append("Phân tích xu hướng doanh thu theo tháng (biểu đồ đường)")
        if mapping.category_cols:
            first_cat = mapping.category_cols[0]
            suggestions.append(f"So sánh doanh thu và tỷ trọng theo {first_cat} (biểu đồ cột & tròn)")
        if len(mapping.category_cols) > 1:
            second_cat = mapping.category_cols[1]
            suggestions.append(f"Top 5 {second_cat} mang lại doanh thu cao nhất")
        return suggestions[:4]

    # =========================================================================
    # 2. Intent Router (Phân biệt câu hỏi Quy chế nội bộ vs Phân tích số liệu)
    # =========================================================================

    def should_route_to_analytics(
        self,
        session_id: str,
        query: str,
        dataset_id: Optional[str] = None,
        history: Optional[List[ChatMessage]] = None,
    ) -> Optional[StoredDataset]:
        """
        Quyết định xem câu hỏi hiện tại có nên điều phối sang phân hệ Phân tích Doanh thu không.
        - Trả về StoredDataset nếu nên phân tích dữ liệu.
        - Trả về None nếu nên giữ luồng RAG tài liệu nội bộ (CleanRAGCore).
        """
        record = self.store.get_dataset(session_id=session_id, dataset_id=dataset_id)
        if record is None:
            return None

        q_lower = query.lower().strip()
        q_norm = _strip_accents(query)

        # Kiểm tra xem câu hỏi có nhắc trực tiếp tới tên cột hoặc tên file trong dataset không
        col_match = any(
            len(_strip_accents(col)) >= 3 and _strip_accents(col) in q_norm
            for col in record.profile.columns
        )
        file_stem = record.profile.file_name.rsplit(".", 1)[0]
        file_match = len(file_stem) >= 3 and _strip_accents(file_stem) in q_norm

        has_analytics_signal = bool(ANALYTICS_STRONG_PATTERN.search(q_lower)) or col_match or file_match
        has_policy_signal = bool(POLICY_STRONG_PATTERN.search(q_lower))

        # 1. Nếu rõ ràng là câu hỏi quy chế/tổ chức nội bộ và KHÔNG có tín hiệu phân tích số liệu -> về CleanRAGCore
        if has_policy_signal and not has_analytics_signal:
            return None

        # 2. Nếu có tín hiệu phân tích số liệu / biểu đồ / tên cột / tên tệp -> vào RevenueAnalyticsService
        if has_analytics_signal:
            return record

        # 3. Nếu người dùng hỏi nối tiếp ngắn gọn ngay sau một lượt phân tích dữ liệu (và không phải quy chế)
        word_count = len(q_lower.split())
        if history and not has_policy_signal:
            recent_assistant = [m for m in history if m.role == "assistant"]
            if recent_assistant and getattr(recent_assistant[-1], "analytics", None):
                if word_count <= 12 or bool(FOLLOWUP_ANALYTICS_PATTERN.search(q_lower)):
                    return record

        # 4. Câu hỏi không liên quan tới dữ liệu -> giữ về CleanRAGCore dù phiên đang đính kèm tệp
        return None

    # =========================================================================
    # 3. Tính toán Tổng kết KPI & Sinh Biểu đồ Trực quan (Bar / Line / Pie)
    # =========================================================================

    @staticmethod
    def _parse_query_intent(query: str, mapping: ColumnMapping) -> Dict[str, Any]:
        """
        Phân tích ý định chi tiết từ câu hỏi:
        - ranking_mode: 'top' | 'bottom' | 'chronological'
        - top_n: số lượng mục cần xếp hạng
        - time_granularity: 'Y' | 'Q' | 'D' | 'M' | None
        - primary_dimension: 'time' | 'category'
        - agg_func: 'sum' | 'mean'
        """
        q_lower = query.lower()
        q_norm = _strip_accents(query)

        # Nhận diện phép tổng hợp trung bình hay cộng dồn
        agg_func = (
            "mean"
            if re.search(r"(?:trung\s+bình|bình\s+quân|\bavg\b|\baverage\b|\bmean\b)", q_lower)
            else "sum"
        )

        # Nhận diện chế độ xếp hạng (Top N cao nhất / thấp nhất)
        is_bottom = bool(re.search(r"(?:thấp\s+nhất|ít\s+nhất|kém\s+nhất|nhỏ\s+nhất|đáy)", q_lower))
        is_top = bool(re.search(r"(?:\btop\s*\d+\b|cao\s+nhất|lớn\s+nhất|tốt\s+nhất|dẫn\s+đầu|xếp\s+hạng)", q_lower))
        if is_bottom and not is_top:
            ranking_mode = "bottom"
        elif is_top:
            ranking_mode = "top"
        else:
            ranking_mode = "chronological"

        # Trích xuất số lượng N từ "top 10" hoặc "10 tháng cao nhất"
        top_n: Optional[int] = None
        m_top = re.search(r"\btop\s*(\d{1,2})\b", q_lower)
        if m_top:
            top_n = max(2, min(24, int(m_top.group(1))))
        else:
            m_num_rank = re.search(
                r"\b(\d{1,2})\s+(?:tháng|quý|năm|ngày|kỳ|sản\s+phẩm|bộ\s+phận|phòng\s+ban|khu\s+vực|nhóm|mã\s*nv|nhân\s+viên)\s+"
                r"(?:có\s+[\w\s]{1,35}?\s+)?(?:cao|thấp|lớn|nhỏ|ít|tốt)\s+nhất",
                q_lower,
            )
            if m_num_rank:
                top_n = max(2, min(24, int(m_num_rank.group(1))))

        # Nhận diện cấp thời gian
        time_granularity: Optional[str] = None
        if re.search(
            r"(?:theo\s+năm|từng\s+năm|các\s+năm|so\s+sánh[^\n]{0,25}năm|\b\d*\s*năm\s+(?:nào\s+)?(?:có\s+[\w\s]{0,30}?)?(?:cao|thấp|lớn|nhỏ)\s+nhất|top\s*\d*\s*năm)",
            q_lower,
        ):
            time_granularity = "Y"
        elif re.search(
            r"(?:theo\s+quý|từng\s+quý|các\s+quý|\b\d*\s*quý\s+(?:nào\s+)?(?:có\s+[\w\s]{0,30}?)?(?:cao|thấp|lớn|nhỏ)\s+nhất|top\s*\d*\s*quý)",
            q_lower,
        ):
            time_granularity = "Q"
        elif re.search(
            r"(?:theo\s+ngày|từng\s+ngày|\b\d*\s*ngày\s+(?:có\s+[\w\s]{0,30}?)?(?:cao|thấp|lớn|nhỏ)\s+nhất|top\s*\d*\s*ngày)",
            q_lower,
        ):
            time_granularity = "D"
        elif re.search(
            r"(?:theo\s+tháng|từng\s+tháng|các\s+tháng|\b\d*\s*tháng\s+(?:nào\s+)?(?:có\s+[\w\s]{0,30}?)?(?:cao|thấp|lớn|nhỏ)\s+nhất|top\s*\d*\s*tháng)",
            q_lower,
        ):
            time_granularity = "M"

        mentions_time = time_granularity is not None or bool(
            re.search(r"(?:xu\s+hướng|theo\s+thời\s+gian|các\s+tháng|các\s+quý|các\s+năm)", q_lower)
        )
        mentions_cat = any(
            len(_strip_accents(col)) >= 3 and _strip_accents(col) in q_norm
            for col in mapping.category_cols
        ) or bool(re.search(r"(?:sản\s+phẩm|bộ\s+phận|phòng\s+ban|khu\s+vực|kênh|danh\s+mục|nhóm|mã\s*nv|nhân\s+viên|chức\s+vụ|weekday|thứ\s+trong\s+tuần)", q_lower))

        if mentions_cat and any(
            len(_strip_accents(col)) >= 3 and _strip_accents(col) in q_norm
            for col in mapping.category_cols
        ):
            primary_dimension = "category"
        elif mentions_time and not mentions_cat:
            primary_dimension = "time"
        elif mentions_cat and not mentions_time:
            primary_dimension = "category"
        elif time_granularity is not None and (ranking_mode != "chronological" or time_granularity == "Y"):
            primary_dimension = "time"
        else:
            primary_dimension = "category" if mapping.category_cols else "time"

        return {
            "ranking_mode": ranking_mode,
            "top_n": top_n,
            "time_granularity": time_granularity,
            "primary_dimension": primary_dimension,
            "agg_func": agg_func,
        }

    @staticmethod
    def _select_target_metrics(query: str, mapping: ColumnMapping) -> List[str]:
        """
        Chọn động 1 hoặc nhiều cột chỉ số dựa trên câu hỏi người dùng:
        - Bảo toàn đúng thứ tự người dùng nhắc trong câu hỏi (không sắp theo độ dài tên cột).
        - Tự động đưa cột gắn với từ khóa xếp hạng/tổng hợp ('có <col> cao nhất', 'trung bình <col>') lên vị trí đầu (primary_col).
        """
        q_norm = _strip_accents(query)
        available = mapping.numeric_cols or [mapping.revenue_col]
        avail_norms = {col: _strip_accents(col) for col in available}

        if mapping.dataset_domain == "payroll":
            matched_spans: List[Tuple[int, str]] = []
            seen_cols: Set[str] = set()

            def _add_at(pos: int, col_name: Optional[str]) -> None:
                if col_name and col_name in available and col_name not in seen_cols:
                    seen_cols.add(col_name)
                    matched_spans.append((pos, col_name))

            # 1) Khớp trực tiếp tên cột theo ranh giới từ (tránh "NHÂN" khớp nhầm "nhân viên" / "nhân sự")
            for col in sorted(available, key=lambda c: len(avail_norms[c]), reverse=True):
                c_norm = avail_norms[col]
                if len(c_norm) < 3:
                    continue
                if c_norm == "nhan":
                    m_col = re.search(r"\bnhan\b(?!\s*(?:vien|su|xet))", q_norm)
                else:
                    m_col = re.search(r"(?<!\w)" + re.escape(c_norm) + r"(?!\w)", q_norm)
                if m_col:
                    _add_at(m_col.start(), col)

            # 2) Khớp theo từ khóa nghiệp vụ bảng lương
            payroll_patterns: List[Tuple[str, Optional[str]]] = [
                (r"(?:\bgross\b|tong thu nhap|quy luong|tong luong|chi phi luong)", mapping.revenue_col),
                (r"(?:\bnet\b|thuc lanh|thuc nhan|\bnhan\b(?!\s*(?:vien|su|xet)))", mapping.net_col),
                (r"(?:luong co ban|luong cb)", mapping.base_salary_col),
                (r"(?:khoan\s*tru|khau\s*tru|\bbhxh\b|\bbhyt\b|bao hiem)", mapping.deduction_col),
            ]
            for pat, target_col in payroll_patterns:
                m = re.search(pat, q_norm)
                if m and target_col:
                    _add_at(m.start(), target_col)

            m_ot = re.search(r"(?:tang ca|\bot\b)", q_norm)
            if m_ot:
                for col in available:
                    if "tang ca" in avail_norms[col] or re.search(r"\bot\b", avail_norms[col]):
                        _add_at(m_ot.start(), col)
                        break

            m_kpi = re.search(r"(?:thuong|\bkpi\b)", q_norm)
            if m_kpi:
                for col in available:
                    if "thuong" in avail_norms[col] or "kpi" in avail_norms[col]:
                        _add_at(m_kpi.start(), col)
                        break

            m_pc = re.search(r"phu\s+cap", q_norm)
            if m_pc:
                has_sub_pc = any(kw in q_norm for kw in ("an trua", "dien thoai", "trach nhiem"))
                if "Tổng phụ cấp" in available and not has_sub_pc:
                    _add_at(m_pc.start(), "Tổng phụ cấp")
                else:
                    for col in available:
                        if "phu cap" in avail_norms[col] and col != "Tổng phụ cấp":
                            _add_at(m_pc.start(), col)

            if not matched_spans:
                return [mapping.revenue_col]

            matched_spans.sort(key=lambda item: item[0])
            selected = [col for _, col in matched_spans]

            # Ưu tiên đưa chỉ số gắn với từ khóa xếp hạng ("cao nhất", "thấp nhất", "top N") lên đầu
            rank_cues = re.findall(
                r"(?:top\s*\d+[^\n,.?!;]{0,40}|[a-z0-9\s]{1,35}\s+(?:cao nhat|thap nhat|lon nhat|nho nhat)|(?:xep hang|theo)\s+[a-z0-9\s]{1,35})",
                q_norm,
            )
            if rank_cues:
                cue_text = " ".join(rank_cues)
                promoted: Optional[str] = None
                if mapping.net_col and mapping.net_col in selected and re.search(
                    r"(?:\bnet\b|thuc lanh|thuc nhan|\bnhan\b(?!\s*(?:vien|su|xet)))", cue_text
                ):
                    promoted = mapping.net_col
                elif mapping.base_salary_col and mapping.base_salary_col in selected and re.search(
                    r"(?:luong co ban|luong cb)", cue_text
                ):
                    promoted = mapping.base_salary_col
                elif mapping.revenue_col in selected and re.search(
                    r"(?:\bgross\b|tong thu nhap|quy luong|tong luong)", cue_text
                ):
                    promoted = mapping.revenue_col
                elif mapping.deduction_col and mapping.deduction_col in selected and re.search(
                    r"(?:khoan\s*tru|khau\s*tru|\bbhxh\b|\bbhyt\b|bao hiem)", cue_text
                ):
                    promoted = mapping.deduction_col
                if promoted and promoted in selected:
                    selected.remove(promoted)
                    selected.insert(0, promoted)

            return selected[:5]

        # Miền revenue / general: khớp theo vị trí xuất hiện trong câu hỏi (tránh trùng span)
        claimed_spans: List[Tuple[int, int]] = []
        matched_with_pos: List[Tuple[int, str]] = []

        def _is_claimed(s: int, e: int) -> bool:
            return any(not (e <= cs or s >= ce) for cs, ce in claimed_spans)

        for col in sorted(available, key=lambda c: len(avail_norms[c]), reverse=True):
            c_norm = avail_norms[col]
            if len(c_norm) < 3:
                continue
            pat = re.compile(r"(?<!\w)" + re.escape(c_norm) + r"(?!\w)")
            for m in pat.finditer(q_norm):
                if not _is_claimed(m.start(), m.end()):
                    claimed_spans.append((m.start(), m.end()))
                    matched_with_pos.append((m.start(), col))
                    break

        # Khớp thêm từ đồng nghĩa tiếng Việt nếu cột đó chưa được nhắc trực tiếp
        matched_cols_set = {col for _, col in matched_with_pos}
        synonym_checks: List[Tuple[str, Optional[str]]] = [
            (r"(?:\bdoanh thu\b|\bdoanh so\b)", mapping.revenue_col),
            (r"\bloi nhuan\b", mapping.profit_col),
            (r"\bso luong\b", mapping.quantity_col),
        ]
        for syn_pat, target_col in synonym_checks:
            if target_col and target_col in available and target_col not in matched_cols_set:
                m = re.search(syn_pat, q_norm)
                if m:
                    matched_with_pos.append((m.start(), target_col))
                    matched_cols_set.add(target_col)

        matched_with_pos.sort(key=lambda item: item[0])
        selected = [col for _, col in matched_with_pos]

        if not selected:
            return [mapping.revenue_col]

        # Thăng hạng lên đầu nếu câu hỏi chỉ định rõ cột xếp hạng hoặc trung bình
        promoted_col: Optional[str] = None
        for col in selected:
            c_norm = avail_norms[col]
            rank_cue = re.search(
                r"(?:(?:co|theo|xep\s+hang|trung\s+binh|binh\s+quan)\s+" + re.escape(c_norm) + r"(?:\s+(?:cao|thap|lon|nho|it|tot)\s+nhat)?|"
                + re.escape(c_norm) + r"\s+(?:cao|thap|lon|nho|it|tot)\s+nhat)",
                q_norm,
            )
            if rank_cue:
                promoted_col = col
                break

        if promoted_col and promoted_col in selected:
            selected.remove(promoted_col)
            selected.insert(0, promoted_col)

        return selected[:6]

    @staticmethod
    def _detect_zero_condition(query: str, mapping: ColumnMapping) -> Optional[str]:
        """Phát hiện truy vấn lọc điều kiện bằng 0 (VD: 'Sales = 0', 'Sales bằng 0')."""
        q_norm = _strip_accents(query)
        available = mapping.numeric_cols or [mapping.revenue_col]
        avail_norms = {col: _strip_accents(col) for col in available}

        for col in sorted(available, key=lambda c: len(avail_norms[c]), reverse=True):
            c_norm = avail_norms[col]
            if len(c_norm) < 3:
                continue
            pat = re.compile(
                r"(?<!\w)" + re.escape(c_norm) + r"\s*(?:=|==|bang)\s*0(?!\d)"
                r"|(?:khong\s+co|bang\s+0)\s+" + re.escape(c_norm) + r"(?!\w)"
            )
            if pat.search(q_norm):
                return col

        if mapping.dataset_domain == "payroll" and mapping.deduction_col:
            if re.search(
                r"(?:khoan\s+tru|khau\s+tru|\bbhxh\b|\bbhyt\b|bao\s+hiem)\s*(?:=|==|bang)\s*0(?!\d)"
                r"|(?:khong\s+(?:bi\s+|co\s+)?(?:khoan\s+tru|khau\s+tru|\bbhxh\b|\bbhyt\b|bao\s+hiem|tru\b))",
                q_norm,
            ):
                return mapping.deduction_col

        if re.search(r"(?:doanh\s+thu|doanh\s+so)\s*(?:=|==|bang)\s*0(?!\d)", q_norm):
            return mapping.revenue_col
        return None

    @staticmethod
    def _detect_missing_requested_dimensions(query: str, profile: DatasetProfile) -> List[str]:
        """Kiểm tra các chiều phân tích người dùng hỏi nhưng không tồn tại trong tệp để đính chính rõ."""
        q_norm = _strip_accents(query)
        col_norms = [_strip_accents(c) for c in profile.columns]
        notes: List[str] = []

        checks: List[Tuple[str, Tuple[str, ...], str]] = [
            (r"(?:quoc gia|country|\bnuoc\b)", ("quoc gia", "country", "nation"), "Quốc gia (Country)"),
            (
                r"(?:danh muc san pham|product category|loai san pham|nganh hang)",
                ("danh muc", "category", "loai san pham", "nganh hang", "product category"),
                "Danh mục sản phẩm (Product Category)",
            ),
            (r"(?:khu vuc|vung mien|\bregion\b)", ("khu vuc", "vung", "mien", "region", "area"), "Khu vực (Region)"),
            (r"(?:thanh pho|tinh thanh|\bcity\b)", ("thanh pho", "tinh", "city", "province"), "Thành phố (City)"),
        ]

        if profile.dataset_domain != "payroll":
            checks.append(
                (r"(?:phong ban|bo phan|\bdepartment\b)", ("phong ban", "bo phan", "department", "team"), "Phòng ban / Bộ phận")
            )
        else:
            checks.extend(
                [
                    (r"(?:thue\s*tncn|thue\s*thu\s*nhap\s*ca\s*nhan)", ("thue tncn", "thue thu nhap", "tncn"), "Thuế TNCN"),
                    (r"(?:thuong\s*kpi|thuong\s*hieu\s*suat|\bkpi\b)", ("thuong kpi", "kpi", "hieu suat"), "Thưởng KPI"),
                    (r"(?:ngay\s*cong\s*chuan|cong\s*chuan)", ("ngay cong chuan", "cong chuan"), "Ngày công chuẩn"),
                    (r"(?:tien\s*tang\s*ca|tang\s*ca|\bot\b)", ("tang ca", "ot", "lam them"), "Tiền tăng ca / OT"),
                    (r"(?:\bma\s*nv\b|ma\s*nhan\s*vien)", ("ma nv", "ma nhan vien", "manv"), "Mã nhân viên (Mã NV)"),
                ]
            )

        missing_labels: List[str] = []
        for q_pat, col_kws, label in checks:
            if re.search(q_pat, q_norm):
                if not any(any(kw in cn for kw in col_kws) for cn in col_norms):
                    missing_labels.append(label)

        if missing_labels:
            notes.append(
                f"Đính chính cột không tồn tại: Tệp '{profile.file_name}' không có cột {', '.join(missing_labels)}. "
                f"Các cột thực tế trong tệp: {', '.join(profile.columns)}."
            )
        return notes

    def analyze_query(
        self,
        session_id: str,
        query: str,
        dataset_id: Optional[str] = None,
    ) -> Tuple[AnalyticsPayload, List[SourceCitation]]:
        """
        Thực thi toàn bộ phép tính tổng kết xác định bằng pandas và tạo ChartSpec (Bar/Line/Pie).
        Hỗ trợ đa miền (Doanh thu, Bảng lương, Tổng hợp) và chọn động một hoặc nhiều chỉ số.
        """
        record = self.store.get_dataset(session_id=session_id, dataset_id=dataset_id)
        if record is None:
            raise DatasetNotFoundError(dataset_id=dataset_id or "active", session_id=session_id)

        profile = record.profile
        mapping = profile.column_mapping
        df = record.dataframe.copy()
        unit = profile.currency_unit
        domain = mapping.dataset_domain

        # Phân tích ý định truy vấn (Top N, chiều thời gian/danh mục, cấp thời gian)
        intent = self._parse_query_intent(query, mapping)
        ranking_mode: str = intent["ranking_mode"]
        primary_dimension: str = intent["primary_dimension"]
        top_n_time: int = intent["top_n"] or 10
        top_n_cat: int = min(MAX_TOP_N, intent["top_n"] or DEFAULT_TOP_N)

        # Chọn chỉ số mục tiêu dựa trên câu hỏi (hỗ trợ đa chỉ số, VD: Gross & Net)
        target_metrics = self._select_target_metrics(query, mapping)
        primary_col = target_metrics[0]
        primary_display_label = "Doanh thu" if (domain == "revenue" and primary_col == mapping.revenue_col) else primary_col

        # Kiểm tra bộ lọc thời gian đơn giản (hỗ trợ khoảng năm 2013-2017, không thu hẹp khi so sánh toàn kỳ)
        df, filter_note = self._apply_query_filters(df, mapping, query)
        if df.empty:
            df = record.dataframe.copy()
            filter_note = None

        data_notes: List[str] = self._detect_missing_requested_dimensions(query, profile)
        comparison_note = self._build_entity_comparison_note(df, query, mapping, primary_col, unit)
        if comparison_note:
            data_notes.append(comparison_note)

        # Kiểm tra xem có phải truy vấn lọc điều kiện = 0 (VD: 'Sales = 0 và ngày nào có Clicks/Views')
        zero_cond_col = self._detect_zero_condition(query, mapping)
        if zero_cond_col is not None and zero_cond_col in df.columns:
            return self._analyze_zero_condition_query(
                df=df,
                profile=profile,
                mapping=mapping,
                cond_col=zero_cond_col,
                target_metrics=target_metrics,
                query=query,
                data_notes=data_notes,
            )

        row_count = len(df)
        total_primary = float(df[primary_col].sum())
        avg_primary = total_primary / row_count if row_count > 0 else 0.0

        if domain == "payroll":
            entity_noun = "nhân viên"
        elif domain == "revenue":
            is_daily_series = (
                bool(mapping.date_col)
                and "_parsed_date" in df.columns
                and df["_parsed_date"].dropna().dt.date.nunique() >= max(2, int(row_count * 0.95))
            )
            entity_noun = "ngày" if is_daily_series else "giao dịch/dòng"
        else:
            entity_noun = "bản ghi"

        # 1. Tính KPI Cards theo đúng miền nghiệp vụ
        kpis: List[KPIMetric] = []
        if domain == "payroll":
            primary_kpi_title = (
                primary_col if primary_col.lower().startswith("tổng") else f"Tổng {primary_col}"
            )
            kpis.append(
                KPIMetric(
                    label=primary_kpi_title,
                    value=round(total_primary, 2),
                    formatted_value=format_vnd(total_primary, unit),
                    subtext=f"Chính xác: {format_exact_number(total_primary, unit)} • {row_count} {entity_noun}",
                )
            )
            # Thêm các chỉ số phụ được hỏi (hoặc Thực lãnh Net mặc định cho tổng quan bảng lương)
            added_cols = {primary_col}
            extra_kpi_cols = list(target_metrics[1:])
            if mapping.net_col and mapping.net_col not in added_cols and mapping.net_col not in extra_kpi_cols:
                extra_kpi_cols.insert(0, mapping.net_col)

            max_extra = 3 if len(target_metrics) >= 3 else 2
            for extra_col in extra_kpi_cols[:max_extra]:
                if extra_col in df.columns and extra_col not in added_cols:
                    added_cols.add(extra_col)
                    extra_val = float(df[extra_col].sum())
                    extra_title = extra_col if extra_col.lower().startswith("tổng") else f"Tổng {extra_col}"
                    kpis.append(
                        KPIMetric(
                            label=extra_title,
                            value=round(extra_val, 2),
                            formatted_value=format_vnd(extra_val, unit),
                            subtext=f"Chính xác: {format_exact_number(extra_val, unit)}",
                        )
                    )

            if len(target_metrics) < 3 and len(kpis) < 4:
                kpis.append(
                    KPIMetric(
                        label=f"{primary_display_label} trung bình",
                        value=round(avg_primary, 2),
                        formatted_value=format_vnd(avg_primary, unit),
                        subtext=f"Trên {row_count:,} {entity_noun}".replace(",", "."),
                    )
                )
        elif domain == "revenue":
            if len(target_metrics) >= 2:
                # Khi người dùng hỏi nhiều chỉ tiêu (VD: Sales, Profit, Clicks, Views), hiển thị đủ KPI cho từng chỉ tiêu
                for m_col in target_metrics[:4]:
                    m_total = float(df[m_col].sum())
                    m_avg = m_total / row_count if row_count > 0 else 0.0
                    m_title = "Tổng doanh thu" if m_col == mapping.revenue_col and _strip_accents(m_col) == "doanh thu" else f"Tổng {m_col}"
                    sub_parts = [f"TB: {format_vnd(m_avg, unit)}/{entity_noun}"]
                    if (
                        mapping.profit_col
                        and m_col == mapping.profit_col
                        and mapping.revenue_col in target_metrics
                        and mapping.revenue_col != mapping.profit_col
                    ):
                        base_rev_sum = float(df[mapping.revenue_col].sum())
                        if base_rev_sum > 0:
                            ratio_pct = m_total / base_rev_sum * 100.0
                            if 0.0 <= ratio_pct <= 100.0:
                                sub_parts.append(f"Biên LN: {ratio_pct:.1f}%")
                            else:
                                sub_parts.append(f"Tỷ lệ {m_col}/{mapping.revenue_col}: {ratio_pct:.1f}% (vượt 100%)")
                    elif m_col == primary_col:
                        sub_parts.append(filter_note or profile.date_range or f"{row_count:,} {entity_noun}".replace(",", "."))
                    kpis.append(
                        KPIMetric(
                            label=m_title,
                            value=round(m_total, 2),
                            formatted_value=format_vnd(m_total, unit),
                            subtext=" • ".join(sub_parts),
                        )
                    )
            else:
                total_title = "Tổng doanh thu" if primary_col == mapping.revenue_col else f"Tổng {primary_col}"
                avg_title = "Doanh thu trung bình" if primary_col == mapping.revenue_col else f"{primary_col} trung bình"
                kpis.append(
                    KPIMetric(
                        label=total_title,
                        value=round(total_primary, 2),
                        formatted_value=format_vnd(total_primary, unit),
                        subtext=filter_note or profile.date_range or f"{row_count:,} {entity_noun}".replace(",", "."),
                    )
                )
                kpis.append(
                    KPIMetric(
                        label=avg_title,
                        value=round(avg_primary, 2),
                        formatted_value=format_vnd(avg_primary, unit),
                        subtext=f"Trên {row_count:,} {entity_noun}".replace(",", "."),
                    )
                )
                # Chỉ tính tỷ lệ Profit / Sales khi đang phân tích chính cột Sales/Doanh thu (không bao giờ chia Profit cho Clicks/Weekday/Promotion)
                if (
                    primary_col == mapping.revenue_col
                    and mapping.profit_col
                    and mapping.profit_col in df.columns
                    and mapping.profit_col != primary_col
                ):
                    total_profit = float(df[mapping.profit_col].sum())
                    ratio_pct = (total_profit / total_primary * 100.0) if total_primary > 0 else 0.0
                    if 0.0 <= ratio_pct <= 100.0:
                        profit_subtext = f"Biên lợi nhuận ({mapping.profit_col} / {primary_col}): {ratio_pct:.1f}%"
                    else:
                        profit_subtext = (
                            f"Tỷ lệ {mapping.profit_col} / {primary_col}: {ratio_pct:.1f}% "
                            "(vượt chuẩn 0–100%, cần kiểm tra lại đơn vị/định nghĩa cột)"
                        )
                    kpis.append(
                        KPIMetric(
                            label="Tổng lợi nhuận",
                            value=round(total_profit, 2),
                            formatted_value=format_vnd(total_profit, unit),
                            subtext=profit_subtext,
                        )
                    )
        else:
            kpis.append(
                KPIMetric(
                    label=primary_col if primary_col.lower().startswith("tổng") else f"Tổng {primary_col}",
                    value=round(total_primary, 2),
                    formatted_value=format_vnd(total_primary, unit),
                    subtext=filter_note or profile.date_range or f"{row_count:,} {entity_noun}".replace(",", "."),
                )
            )
            kpis.append(
                KPIMetric(
                    label=f"{primary_col} trung bình",
                    value=round(avg_primary, 2),
                    formatted_value=format_vnd(avg_primary, unit),
                    subtext=f"Trên {row_count:,} {entity_noun}".replace(",", "."),
                )
            )

        charts: List[ChartSpec] = []
        summary_table: List[Dict[str, Any]] = []
        summary_table_title: Optional[str] = None
        summary_table_columns: List[Dict[str, str]] = []

        # Xác định loại biểu đồ người dùng ưu tiên (nếu có nói rõ trong câu hỏi)
        q_lower = query.lower()
        want_line = any(k in q_lower for k in ("biểu đồ đường", "line chart", "xu hướng"))
        want_pie = any(k in q_lower for k in ("biểu đồ tròn", "pie chart", "tỷ trọng", "cơ cấu", "phần trăm", "%"))
        want_bar = any(k in q_lower for k in ("biểu đồ cột", "bar chart", "so sánh", "top", "xếp hạng"))

        # 2. Biểu đồ theo thời gian (Xếp hạng Top/Bottom N toàn kỳ HOẶC Chuỗi xu hướng)
        time_ranked_rows: List[Dict[str, Any]] = []
        time_table_title: Optional[str] = None
        time_table_cols: List[Dict[str, str]] = []
        if mapping.date_col and "_parsed_date" in df.columns:
            time_charts, growth_kpi, time_ranked_rows, time_table_title, time_table_cols = self._build_time_series_chart(
                df=df,
                mapping=mapping,
                unit=unit,
                query=query,
                intent=intent,
                top_n=top_n_time,
                metric_cols=target_metrics,
                metric_label=primary_display_label,
                data_notes=data_notes,
            )
            if growth_kpi is not None and len(kpis) < 4:
                kpis.append(growth_kpi)
            charts.extend(time_charts)

        # 3. Biểu đồ theo danh mục (Phòng ban / Mã NV / Sản phẩm / Khu vực / Weekday...) -> Bar Chart & Pie Chart
        cat_summary_rows: List[Dict[str, Any]] = []
        cat_table_title: Optional[str] = None
        cat_agg_func: str = intent.get("agg_func", "sum")
        target_cat_cols = self._select_target_categories(mapping.category_cols, query, mapping=mapping)
        for idx, cat_col in enumerate(target_cat_cols):
            if cat_col not in df.columns:
                continue
            metric_cols_for_chart = target_metrics if idx == 0 else [primary_col]
            bar_chart, pie_chart, top_kpi, cat_rows, cat_title = self._build_category_charts(
                df=df,
                cat_col=cat_col,
                metric_cols=metric_cols_for_chart,
                mapping=mapping,
                unit=unit,
                top_n=top_n_cat,
                chart_idx=idx,
                ascending=(ranking_mode == "bottom" and primary_dimension == "category"),
                agg_func=cat_agg_func,
            )
            if idx == 0 and top_kpi is not None and len(kpis) < 4:
                kpis.append(top_kpi)
            if idx == 0:
                if ranking_mode != "chronological" and intent["top_n"] is not None:
                    cat_summary_rows = [r for r in cat_rows if not str(r.get("name", "")).startswith("Khác (")][:top_n_cat]
                    cat_table_title = f"Bảng xếp hạng Top {len(cat_summary_rows)} theo {cat_col} ({'thấp nhất' if ranking_mode == 'bottom' and primary_dimension == 'category' else 'cao nhất'})"
                else:
                    cat_summary_rows = cat_rows
                    cat_table_title = cat_title

            if want_pie and not want_bar:
                if pie_chart:
                    charts.append(pie_chart)
                if bar_chart and idx == 0:
                    charts.append(bar_chart)
            else:
                if bar_chart:
                    charts.append(bar_chart)
                if pie_chart and (idx == 0 or want_pie):
                    charts.append(pie_chart)

        # Chọn bảng tóm tắt & thứ tự biểu đồ khớp đúng chiều người dùng hỏi
        if primary_dimension == "time" and time_ranked_rows:
            summary_table = time_ranked_rows
            summary_table_title = time_table_title
            summary_table_columns = time_table_cols
        elif cat_summary_rows:
            summary_table = cat_summary_rows
            summary_table_title = cat_table_title
        elif time_ranked_rows:
            summary_table = time_ranked_rows
            summary_table_title = time_table_title
            summary_table_columns = time_table_cols

        # Sắp xếp ưu tiên biểu đồ theo yêu cầu người dùng
        if primary_dimension == "time" and (ranking_mode != "chronological" or intent.get("time_granularity") == "Y"):
            charts.sort(key=lambda c: 0 if c.id == "revenue_time_ranked" else (1 if c.id == "revenue_over_time" else 2))
        elif want_line:
            charts.sort(key=lambda c: 0 if c.chart_type == "line" else 1)
        elif want_pie and not want_bar:
            charts.sort(key=lambda c: 0 if c.chart_type == "pie" else 1)

        charts = charts[:3]
        kpis = kpis[:4]

        payload = AnalyticsPayload(
            dataset_id=profile.dataset_id,
            file_name=profile.file_name,
            sheet_name=profile.sheet_name,
            row_count=row_count,
            excluded_summary_rows=profile.excluded_summary_rows,
            kpis=kpis,
            charts=charts,
            currency_unit=unit,
            dataset_domain=domain,
            primary_metric_label=primary_display_label,
            evaluated_formula_cells=profile.evaluated_formula_cells,
            summary_table_title=summary_table_title,
            summary_table_columns=summary_table_columns,
            summary_table=summary_table,
            data_notes=data_notes,
        )

        sheet_info = f" • Sheet: {profile.sheet_name}" if profile.sheet_name else ""
        excluded_info = (
            f" • Đã tự động loại {profile.excluded_summary_rows} dòng tổng hợp"
            if profile.excluded_summary_rows > 0
            else ""
        )
        citation = SourceCitation(
            source=profile.file_name,
            page=profile.sheet_name or "Toàn bộ bảng",
            score=1.0,
            snippet=(
                f"Phân tích trực tiếp {row_count} dòng dữ liệu từ tệp '{profile.file_name}'{sheet_info}. "
                f"Tổng {primary_display_label}: {format_exact_number(total_primary, unit)}{excluded_info}."
            ),
            metadata={
                "dataset_id": profile.dataset_id,
                "dataset_domain": domain,
                "sheet_name": profile.sheet_name,
                "row_count": row_count,
                "metric_col": primary_col,
                "date_col": mapping.date_col,
            },
        )

        return payload, [citation]

    def _analyze_zero_condition_query(
        self,
        df: pd.DataFrame,
        profile: DatasetProfile,
        mapping: ColumnMapping,
        cond_col: str,
        target_metrics: List[str],
        query: str,
        data_notes: List[str],
    ) -> Tuple[AnalyticsPayload, List[SourceCitation]]:
        """Phân tích chuyên biệt truy vấn lọc điều kiện = 0 (VD: 'Có bao nhiêu ngày Sales = 0 có Clicks & Views?')."""
        unit = profile.currency_unit
        domain = mapping.dataset_domain
        total_rows = len(df)
        is_daily = (
            bool(mapping.date_col)
            and "_parsed_date" in df.columns
            and df["_parsed_date"].dropna().dt.date.nunique() >= max(2, int(total_rows * 0.95))
        )
        entity_noun = "nhân viên" if domain == "payroll" else ("ngày" if is_daily else "dòng")

        zero_df = df[df[cond_col] == 0].copy()
        if "_parsed_date" in zero_df.columns:
            zero_df = zero_df.sort_values("_parsed_date")
        total_zero = len(zero_df)
        pct_total = (total_zero / total_rows * 100.0) if total_rows > 0 else 0.0

        check_cols = [c for c in target_metrics if c != cond_col and c in df.columns]
        if not check_cols:
            for c in mapping.numeric_cols:
                if c != cond_col and c not in check_cols:
                    check_cols.append(c)
                if len(check_cols) >= 2:
                    break

        kpis: List[KPIMetric] = [
            KPIMetric(
                label=f"Số {entity_noun} {cond_col} = 0",
                value=float(total_zero),
                formatted_value=f"{total_zero:,} {entity_noun}".replace(",", "."),
                subtext=f"Chiếm {pct_total:.2f}% trên tổng {total_rows:,} {entity_noun}".replace(",", "."),
            )
        ]

        chart_data: List[Dict[str, Any]] = []
        chart_title = f"Phân loại các {entity_noun} có {cond_col} = 0"
        chart_unit = entity_noun
        chart_series_label = f"Số {entity_noun}"
        use_entity_view = (
            domain == "payroll"
            and bool(mapping.entity_name_col)
            and mapping.entity_name_col in zero_df.columns
        )

        if use_entity_view:
            focus_col = (
                mapping.net_col
                if mapping.net_col and mapping.net_col in zero_df.columns and mapping.net_col != cond_col
                else (check_cols[0] if check_cols else mapping.revenue_col)
            )
            if focus_col in zero_df.columns and focus_col not in check_cols:
                check_cols.insert(0, focus_col)
            if focus_col in zero_df.columns and pd.api.types.is_numeric_dtype(zero_df[focus_col]):
                zero_df = zero_df.sort_values(focus_col, ascending=False)

            if total_zero > 0 and focus_col in zero_df.columns:
                total_focus = float(zero_df[focus_col].sum())
                avg_focus = total_focus / total_zero
                focus_title = focus_col if focus_col.lower().startswith("tổng") else f"Tổng {focus_col} (nhóm = 0)"
                kpis.extend(
                    [
                        KPIMetric(
                            label=focus_title,
                            value=round(total_focus, 2),
                            formatted_value=format_vnd(total_focus, unit),
                            subtext=f"Chính xác: {format_exact_number(total_focus, unit)}",
                        ),
                        KPIMetric(
                            label=f"{focus_col} trung bình",
                            value=round(avg_focus, 2),
                            formatted_value=format_vnd(avg_focus, unit),
                            subtext=f"Trên {total_zero} {entity_noun} có {cond_col} = 0",
                        ),
                    ]
                )
                entity_col = mapping.entity_name_col or ""
                for _, r in zero_df.head(15).iterrows():
                    chart_data.append(
                        {
                            "name": str(r[entity_col]).strip(),
                            "revenue": round(float(r[focus_col]), 2),
                        }
                    )
                chart_title = f"{focus_col} của nhóm {entity_noun} có {cond_col} = 0"
                chart_unit = unit
                chart_series_label = focus_col
        elif len(check_cols) >= 2 and total_zero > 0:
            c1, c2 = check_cols[0], check_cols[1]
            c1_gt0 = int((zero_df[c1] > 0).sum())
            c2_gt0 = int((zero_df[c2] > 0).sum())
            both_gt0 = int(((zero_df[c1] > 0) & (zero_df[c2] > 0)).sum())
            only_c1 = int(((zero_df[c1] > 0) & (zero_df[c2] == 0)).sum())
            only_c2 = int(((zero_df[c1] == 0) & (zero_df[c2] > 0)).sum())
            neither = int(((zero_df[c1] == 0) & (zero_df[c2] == 0)).sum())

            kpis.extend([
                KPIMetric(
                    label=f"Có cả {c1} > 0 & {c2} > 0",
                    value=float(both_gt0),
                    formatted_value=f"{both_gt0:,} {entity_noun}".replace(",", "."),
                    subtext=f"Trong {total_zero} {entity_noun} {cond_col} = 0",
                ),
                KPIMetric(
                    label=f"Có {c1} > 0",
                    value=float(c1_gt0),
                    formatted_value=f"{c1_gt0:,} {entity_noun}".replace(",", "."),
                    subtext=f"Chỉ {c1} > 0: {only_c1} {entity_noun}",
                ),
                KPIMetric(
                    label=f"Có {c2} > 0",
                    value=float(c2_gt0),
                    formatted_value=f"{c2_gt0:,} {entity_noun}".replace(",", "."),
                    subtext=f"Không có cả 2: {neither} {entity_noun}",
                ),
            ])
            chart_data = [
                {"name": f"Có cả {c1} & {c2} > 0", "revenue": both_gt0},
                {"name": f"Chỉ có {c1} > 0", "revenue": only_c1},
                {"name": f"Chỉ có {c2} > 0", "revenue": only_c2},
                {"name": f"Không có {c1} & {c2}", "revenue": neither},
            ]
        elif len(check_cols) == 1 and total_zero > 0:
            c1 = check_cols[0]
            c1_gt0 = int((zero_df[c1] > 0).sum())
            c1_eq0 = total_zero - c1_gt0
            kpis.append(
                KPIMetric(
                    label=f"Có {c1} > 0",
                    value=float(c1_gt0),
                    formatted_value=f"{c1_gt0:,} {entity_noun}".replace(",", "."),
                    subtext=f"Không có {c1}: {c1_eq0} {entity_noun}",
                )
            )
            chart_data = [
                {"name": f"Có {c1} > 0", "revenue": c1_gt0},
                {"name": f"{c1} = 0", "revenue": c1_eq0},
            ]

        charts: List[ChartSpec] = []
        if chart_data:
            charts.append(
                ChartSpec(
                    id="zero_condition_breakdown",
                    chart_type="bar",
                    title=chart_title,
                    subtitle=f"Tổng {total_zero} {entity_noun} có {cond_col} = 0",
                    x_key="name",
                    unit=chart_unit,
                    series=[ChartSeries(key="revenue", label=chart_series_label, color=CHART_PALETTE[0])],
                    data=chart_data,
                )
            )

        # Bảng chi tiết các dòng thỏa điều kiện = 0
        display_cols = list(check_cols[:3])
        if domain != "payroll" and mapping.profit_col and mapping.profit_col not in display_cols and mapping.profit_col != cond_col:
            display_cols.append(mapping.profit_col)
        elif domain == "payroll" and mapping.revenue_col and mapping.revenue_col not in display_cols and mapping.revenue_col != cond_col:
            display_cols.append(mapping.revenue_col)

        first_col_label = (
            mapping.entity_name_col
            if use_entity_view and mapping.entity_name_col
            else (mapping.date_col or "STT")
        )
        table_columns: List[Dict[str, str]] = [
            {"key": "period", "label": first_col_label, "fmt": "text"},
            {"key": "revenue", "label": cond_col, "fmt": "metric"},
        ]
        for idx, dcol in enumerate(display_cols, start=1):
            col_norm = _strip_accents(dcol)
            fmt = "float2" if any(k in col_norm for k in RATE_OR_PRICE_KEYWORDS) else "metric"
            table_columns.append({"key": f"metric_{idx}", "label": dcol, "fmt": fmt})

        summary_rows: List[Dict[str, Any]] = []
        for row_idx, (_, r) in enumerate(zero_df.head(25).iterrows(), start=1):
            if "_parsed_date" in zero_df.columns and pd.notna(r["_parsed_date"]):
                p_label = r["_parsed_date"].strftime("%d/%m/%Y")
            elif use_entity_view and mapping.entity_name_col:
                p_label = str(r[mapping.entity_name_col]).strip()
            elif mapping.date_col and mapping.date_col in zero_df.columns:
                p_label = str(r[mapping.date_col])
            else:
                p_label = f"Dòng {row_idx}"
            row_dict: Dict[str, Any] = {
                "period": p_label,
                "revenue": round(float(r[cond_col]), 2),
            }
            for idx, dcol in enumerate(display_cols, start=1):
                row_dict[f"metric_{idx}"] = round(float(r[dcol]), 2)
            summary_rows.append(row_dict)

        payload = AnalyticsPayload(
            dataset_id=profile.dataset_id,
            file_name=profile.file_name,
            sheet_name=profile.sheet_name,
            row_count=total_rows,
            excluded_summary_rows=profile.excluded_summary_rows,
            kpis=kpis[:4],
            charts=charts,
            currency_unit=unit,
            dataset_domain=domain,
            primary_metric_label=cond_col,
            evaluated_formula_cells=profile.evaluated_formula_cells,
            summary_table_title=f"Danh sách {min(len(summary_rows), 25)}/{total_zero} {entity_noun} có {cond_col} = 0",
            summary_table_columns=table_columns,
            summary_table=summary_rows,
            data_notes=data_notes,
        )

        citation = SourceCitation(
            source=profile.file_name,
            page=profile.sheet_name or "Toàn bộ bảng",
            score=1.0,
            snippet=f"Lọc {total_zero} {entity_noun} có {cond_col} = 0 trên tổng số {total_rows} {entity_noun} trong '{profile.file_name}'.",
            metadata={"dataset_id": profile.dataset_id, "cond_col": cond_col, "zero_count": total_zero},
        )
        return payload, [citation]

    def _apply_query_filters(
        self,
        df: pd.DataFrame,
        mapping: ColumnMapping,
        query: str,
    ) -> Tuple[pd.DataFrame, Optional[str]]:
        """
        Áp dụng bộ lọc thời gian thông minh:
        - Hỗ trợ khoảng năm ('2013-2017', 'từ năm 2013 đến 2017').
        - Không lọc cứng về 1 năm duy nhất khi câu hỏi nhắc >= 2 năm hoặc hỏi so sánh từng năm / toàn kỳ.
        """
        if not mapping.date_col or "_parsed_date" not in df.columns:
            return df, None

        filtered = df
        notes: List[str] = []

        # 1. Kiểm tra khoảng năm (VD: "từ năm 2013 đến 2017", "2013-2017")
        m_range = re.search(
            r"(?:từ\s+)?(?:năm\s*)?(20\d{2})\s*(?:[-–—]|đến|tới|to)\s*(?:năm\s*)?(20\d{2})",
            query,
            re.IGNORECASE,
        )
        if m_range:
            y1, y2 = int(m_range.group(1)), int(m_range.group(2))
            y_start, y_end = min(y1, y2), max(y1, y2)
            years_ser = filtered["_parsed_date"].dt.year
            sub = filtered[(years_ser >= y_start) & (years_ser <= y_end)]
            if not sub.empty:
                if len(sub) < len(filtered):
                    notes.append(f"Giai đoạn {y_start}–{y_end}")
                filtered = sub
        else:
            years_found = sorted(set(re.findall(r"\b(20\d{2})\b", query)))
            is_multi_year_intent = bool(
                re.search(
                    r"(?:từng\s+năm|các\s+năm|theo\s+năm|so\s+sánh[^\n]{0,25}năm|toàn\s+kỳ|toàn\s+bộ|tất\s+cả)",
                    query,
                    re.IGNORECASE,
                )
            )
            m_year = re.search(r"\bnăm\s*(20\d{2})\b", query, re.IGNORECASE)
            if m_year and len(years_found) == 1 and not is_multi_year_intent:
                year_val = int(m_year.group(1))
                sub = filtered[filtered["_parsed_date"].dt.year == year_val]
                if not sub.empty:
                    filtered = sub
                    notes.append(f"Năm {year_val}")

        is_multi_quarter = bool(re.search(r"(?:từng\s+quý|các\s+quý|theo\s+quý)", query, re.IGNORECASE))
        m_quarter = re.search(r"\b(?:quý|quy|q)\s*([1-4])\b", query, re.IGNORECASE)
        if m_quarter and not is_multi_quarter:
            q_val = int(m_quarter.group(1))
            sub = filtered[filtered["_parsed_date"].dt.quarter == q_val]
            if not sub.empty:
                filtered = sub
                notes.append(f"Quý {q_val}")

        is_multi_month = bool(re.search(r"(?:từng\s+tháng|các\s+tháng|theo\s+tháng)", query, re.IGNORECASE))
        m_month = re.search(r"\btháng\s*(\d{1,2})\b", query, re.IGNORECASE)
        if m_month and not is_multi_month:
            m_val = int(m_month.group(1))
            if 1 <= m_val <= 12:
                sub = filtered[filtered["_parsed_date"].dt.month == m_val]
                if not sub.empty:
                    filtered = sub
                    notes.append(f"Tháng {m_val}")

        return filtered, ("Lọc: " + ", ".join(notes)) if notes else None

    def _build_time_series_chart(
        self,
        df: pd.DataFrame,
        mapping: ColumnMapping,
        unit: str,
        query: str,
        intent: Dict[str, Any],
        top_n: int = 10,
        metric_col: Optional[str] = None,
        metric_cols: Optional[List[str]] = None,
        metric_label: Optional[str] = None,
        data_notes: Optional[List[str]] = None,
    ) -> Tuple[List[ChartSpec], Optional[KPIMetric], List[Dict[str, Any]], Optional[str], List[Dict[str, str]]]:
        """
        Tổng hợp số liệu theo thời gian (Năm/Quý/Tháng/Ngày), hỗ trợ đa chỉ số:
        - Xếp hạng Top/Bottom N trên toàn bộ kỳ (VD: 'Top 5 ngày có Sales cao nhất kèm Profit, Price...').
        - Định dạng ngày đầy đủ dd/mm/yyyy khi dữ liệu trải dài nhiều năm.
        - Tự phát hiện năm chưa đủ 365 ngày khi so sánh theo năm và ghi chú rõ vào data_notes.
        """
        valid = df.dropna(subset=["_parsed_date"]).copy()
        if valid.empty:
            return [], None, [], None, []

        valid_metrics = [m for m in (metric_cols or [metric_col or mapping.revenue_col]) if m in valid.columns]
        if not valid_metrics:
            valid_metrics = [mapping.revenue_col]

        rev_col = valid_metrics[0]
        series_label = metric_label or (
            "Doanh thu" if mapping.dataset_domain == "revenue" and rev_col == mapping.revenue_col else rev_col
        )
        granularity = intent.get("time_granularity")
        ranking_mode = intent.get("ranking_mode", "chronological")
        primary_dim = intent.get("primary_dimension", "category")

        unique_days = valid["_parsed_date"].dt.date.nunique()
        unique_months = valid["_parsed_date"].dt.to_period("M").nunique()
        unique_years = valid["_parsed_date"].dt.year.nunique()

        if granularity == "Y":
            valid["_period"] = valid["_parsed_date"].dt.to_period("Y")
            label_fn = lambda p: str(p.year)
            period_label = "Năm"
        elif granularity == "Q":
            valid["_period"] = valid["_parsed_date"].dt.to_period("Q")
            label_fn = lambda p: f"Q{p.quarter}/{p.year}"
            period_label = "Quý"
        elif granularity == "D" or (granularity is None and unique_months <= 1 and 2 <= unique_days <= 35):
            valid["_period"] = valid["_parsed_date"].dt.to_period("D")
            label_fn = (lambda p: p.strftime("%d/%m/%Y")) if unique_years > 1 else (lambda p: p.strftime("%d/%m"))
            period_label = "Ngày"
        else:
            valid["_period"] = valid["_parsed_date"].dt.to_period("M")
            label_fn = lambda p: f"T{p.month:02d}/{p.year}"
            period_label = "Tháng"

        # Xác định phép gom nhóm hợp lý theo từng cột (mean cho giá/tỷ lệ/intensity, sum cho doanh số/lợi nhuận/traffic)
        agg_spec: Dict[str, str] = {}
        for m_col in valid_metrics:
            m_norm = _strip_accents(m_col)
            if granularity != "D" and any(k in m_norm for k in RATE_OR_PRICE_KEYWORDS):
                agg_spec[m_col] = "mean"
            else:
                agg_spec[m_col] = "sum"

        grouped_all = valid.groupby("_period", as_index=False).agg(agg_spec).sort_values("_period").reset_index(drop=True)
        day_counts = valid.groupby("_period").size().to_dict()
        grouped_all["_day_count"] = grouped_all["_period"].map(lambda p: int(day_counts.get(p, 0)))

        if len(grouped_all) < 2:
            return [], None, [], None, []

        total_periods = len(grouped_all)
        total_rev = float(grouped_all[rev_col].sum())
        unit_label = f"Đơn vị: {unit}" if unit else "Đơn vị: Theo tệp gốc"

        # Cảnh báo khi so sánh theo Năm có năm chưa đủ 365 ngày
        if granularity == "Y" and data_notes is not None and total_periods >= 2:
            max_days = max(int(d) for d in grouped_all["_day_count"])
            if max_days >= 360:
                incomplete_years = [
                    (label_fn(r["_period"]), int(r["_day_count"]))
                    for _, r in grouped_all.iterrows()
                    if int(r["_day_count"]) < 365
                ]
                for yr_lbl, d_cnt in incomplete_years:
                    note = f"Lưu ý phạm vi thời gian: Năm {yr_lbl} chỉ có {d_cnt} ngày dữ liệu (chưa đủ 365 ngày) khi so sánh tổng cả năm."
                    if note not in data_notes:
                        data_notes.append(note)

        # Tính tăng trưởng kỳ cuối so với kỳ liền trước
        growth_kpi: Optional[KPIMetric] = None
        last_val = float(grouped_all.iloc[-1][rev_col])
        prev_val = float(grouped_all.iloc[-2][rev_col])
        last_label = label_fn(grouped_all.iloc[-1]["_period"])
        prev_label = label_fn(grouped_all.iloc[-2]["_period"])
        if prev_val > 0:
            pct = ((last_val - prev_val) / prev_val) * 100.0
            sign = "+" if pct >= 0 else ""
            growth_kpi = KPIMetric(
                label=f"Tăng trưởng ({last_label})",
                value=round(pct, 2),
                formatted_value=f"{sign}{pct:.1f}%",
                delta=f"So với {prev_label}",
                delta_positive=pct >= 0,
                subtext=f"Kỳ gần nhất: {format_vnd(last_val, unit)}",
            )

        result_charts: List[ChartSpec] = []
        summary_rows: List[Dict[str, Any]] = []
        table_title: Optional[str] = None
        table_columns: List[Dict[str, str]] = []

        # Định nghĩa cấu trúc cột bảng tóm tắt
        table_columns.append({"key": "period", "label": period_label, "fmt": "text"})
        if granularity == "Y":
            table_columns.append({"key": "day_count", "label": "Số ngày", "fmt": "int"})
        table_columns.append({
            "key": "revenue",
            "label": series_label,
            "fmt": "float2" if any(k in _strip_accents(rev_col) for k in RATE_OR_PRICE_KEYWORDS) else "metric",
        })
        for idx, m_col in enumerate(valid_metrics[1:], start=1):
            fmt = "float2" if any(k in _strip_accents(m_col) for k in RATE_OR_PRICE_KEYWORDS) else "metric"
            table_columns.append({"key": f"metric_{idx}", "label": m_col, "fmt": fmt})

        def _row_to_point(row: pd.Series, include_share: bool = False) -> Dict[str, Any]:
            val0 = round(float(row[rev_col]), 2)
            pt: Dict[str, Any] = {
                "period": label_fn(row["_period"]),
                "revenue": val0,
            }
            if granularity == "Y":
                pt["day_count"] = int(row["_day_count"])
            for idx, m_col in enumerate(valid_metrics[1:], start=1):
                pt[f"metric_{idx}"] = round(float(row[m_col]), 2)
            if include_share:
                pt["share"] = round((val0 / total_rev * 100.0), 1) if total_rev > 0 else 0.0
            return pt

        # Nhánh 1: Người dùng yêu cầu xếp hạng Top/Bottom N theo kỳ thời gian (trên TOÀN BỘ kỳ)
        if primary_dim == "time" and ranking_mode in {"top", "bottom"}:
            ascending = ranking_mode == "bottom"
            effective_top_n = (
                total_periods
                if (granularity == "Y" and intent.get("top_n") is None and total_periods <= 15)
                else top_n
            )
            ranked_df = grouped_all.sort_values(rev_col, ascending=ascending).head(effective_top_n)
            rank_word = "thấp nhất" if ascending else "cao nhất"
            actual_n = len(ranked_df)

            ranked_points = [_row_to_point(row, include_share=True) for _, row in ranked_df.iterrows()]
            chart_series = [ChartSeries(key="revenue", label=series_label, color=CHART_PALETTE[0])]
            if len(valid_metrics) == 2:
                chart_series.append(ChartSeries(key="metric_1", label=valid_metrics[1], color=CHART_PALETTE[1]))

            ranked_chart = ChartSpec(
                id="revenue_time_ranked",
                chart_type="bar",
                title=f"Top {actual_n} {period_label} có {series_label} {rank_word} toàn kỳ",
                subtitle=f"Xếp hạng trên toàn bộ {total_periods} {period_label.lower()} • {unit_label}",
                x_key="period",
                unit=unit,
                series=chart_series,
                data=ranked_points,
            )
            result_charts.append(ranked_chart)
            summary_rows = ranked_points
            table_columns.append({"key": "share", "label": "Tỷ trọng", "fmt": "pct"})
            table_title = f"Bảng xếp hạng Top {actual_n} {period_label} có {series_label} {rank_word} toàn kỳ"

        # Nhánh 2: Biểu đồ đường chuỗi xu hướng theo thời gian (giới hạn 24 kỳ gần nhất cho gọn)
        display_grouped = grouped_all.tail(24) if total_periods > 24 else grouped_all
        chrono_points = [_row_to_point(row, include_share=False) for _, row in display_grouped.iterrows()]

        range_note = (
            f"{len(chrono_points)} {period_label.lower()} gần nhất (trong tổng số {total_periods} {period_label.lower()})"
            if total_periods > 24
            else f"{len(chrono_points)} {period_label.lower()}"
        )
        line_series = [ChartSeries(key="revenue", label=series_label, color=CHART_PALETTE[0])]
        if len(valid_metrics) == 2:
            line_series.append(ChartSeries(key="metric_1", label=valid_metrics[1], color=CHART_PALETTE[1]))

        line_chart = ChartSpec(
            id="revenue_over_time",
            chart_type="line",
            title=f"Xu hướng {series_label} theo {period_label}",
            subtitle=f"{range_note} • {unit_label}",
            x_key="period",
            unit=unit,
            series=line_series,
            data=chrono_points,
        )
        result_charts.append(line_chart)

        if not summary_rows:
            if granularity == "Y":
                summary_rows = chrono_points
                table_title = f"Bảng so sánh theo {period_label} ({len(chrono_points)} năm)"
            else:
                recent_slice = chrono_points[-10:]
                summary_rows = recent_slice
                table_title = f"Chi tiết {series_label} theo chuỗi thời gian ({len(recent_slice)} {period_label.lower()} gần nhất)"

        return result_charts, growth_kpi, summary_rows, table_title, table_columns

    @staticmethod
    def _build_entity_comparison_note(
        df: pd.DataFrame,
        query: str,
        mapping: ColumnMapping,
        primary_col: str,
        unit: str,
    ) -> Optional[str]:
        """So sánh trực tiếp 2 đối tượng/nhân sự cụ thể khi người dùng hỏi tên trong truy vấn."""
        entity_col = mapping.entity_name_col
        if not entity_col or entity_col not in df.columns or primary_col not in df.columns:
            return None

        q_norm = _strip_accents(query)
        raw_names = [
            str(v).strip()
            for v in df[entity_col].dropna().tolist()
            if str(v).strip() and str(v).strip().lower() not in ("nan", "none", "null")
        ]
        unique_names = list(dict.fromkeys(raw_names))
        if len(unique_names) < 2:
            return None

        used_spans: List[Tuple[int, int]] = []
        matched_items: List[Tuple[int, str]] = []
        for name in sorted(unique_names, key=lambda n: len(_strip_accents(n)), reverse=True):
            n_norm = _strip_accents(name)
            if len(n_norm) < 2:
                continue
            for m in re.finditer(r"(?<!\w)" + re.escape(n_norm) + r"(?!\w)", q_norm):
                s, e = m.start(), m.end()
                if any(not (e <= us or s >= ue) for us, ue in used_spans):
                    continue
                used_spans.append((s, e))
                matched_items.append((s, name))
                break

        if len(matched_items) < 2:
            return None

        matched_items.sort(key=lambda item: item[0])
        name_a, name_b = matched_items[0][1], matched_items[1][1]
        col_series = df[entity_col].astype(str).str.strip()
        val_a = float(df.loc[col_series == name_a, primary_col].sum())
        val_b = float(df.loc[col_series == name_b, primary_col].sum())
        diff = val_a - val_b
        if diff > 0:
            rel_txt = f"{name_a} cao hơn {name_b} {format_exact_number(diff, unit)}"
        elif diff < 0:
            rel_txt = f"{name_a} thấp hơn {name_b} {format_exact_number(abs(diff), unit)}"
        else:
            rel_txt = f"{name_a} bằng {name_b}"

        note = (
            f"So sánh trực tiếp ({primary_col}): {name_a} đạt {format_exact_number(val_a, unit)} "
            f"vs {name_b} đạt {format_exact_number(val_b, unit)} ({rel_txt})."
        )
        if mapping.revenue_col != primary_col and mapping.revenue_col in df.columns:
            rev_a = float(df.loc[col_series == name_a, mapping.revenue_col].sum())
            rev_b = float(df.loc[col_series == name_b, mapping.revenue_col].sum())
            note += (
                f" | {mapping.revenue_col}: {name_a} = {format_exact_number(rev_a, unit)}, "
                f"{name_b} = {format_exact_number(rev_b, unit)}."
            )
        return note

    def _select_target_categories(
        self,
        category_cols: List[str],
        query: str,
        mapping: Optional[ColumnMapping] = None,
    ) -> List[str]:
        """Chọn cột phân loại phù hợp nhất với câu hỏi người dùng (hỗ trợ Bộ phận, Mã NV và Họ tên)."""
        if not category_cols:
            return []
        q_norm = _strip_accents(query)

        if mapping and mapping.dataset_domain == "payroll":
            # Ưu tiên cột Bộ phận / Phòng ban trước để tránh 'BỘ PHẬN NHÂN SỰ' khớp nhầm từ khóa cá nhân
            if re.search(r"(?:bo\s*phan|phong\s*ban|\bdepartment\b|\bteam\b)", q_norm):
                dept_cols = [
                    col
                    for col in category_cols
                    if any(k in _strip_accents(col) for k in ("bo phan", "phong ban", "department", "team"))
                ]
                if dept_cols:
                    return dept_cols[:2]

            if re.search(r"(?:\bma\s*nv\b|manv|ma\s*nhan\s*vien)", q_norm):
                for col in category_cols:
                    if any(k in _strip_accents(col) for k in EMPLOYEE_ID_KEYWORDS):
                        return [col]

        matched: List[str] = []
        for col in category_cols:
            col_norm = _strip_accents(col)
            if re.search(r"(?<!\w)" + re.escape(col_norm) + r"(?!\w)", q_norm) or any(
                re.search(r"(?<!\w)" + re.escape(tok) + r"(?!\w)", q_norm)
                for tok in col_norm.split()
                if len(tok) >= 3
            ):
                matched.append(col)

        if not matched and mapping and mapping.dataset_domain == "payroll":
            if re.search(
                r"(?:top\s*\d+|cao\s*nhat|thap\s*nhat|tung\s+nhan\s*(?:vien|su)|moi\s+(?:nhan\s*vien|nguoi)|ho\s*va\s*ten|ho\s*ten|ca\s*nhan|\bai\b|\bnguoi\b)",
                q_norm,
            ):
                if mapping.entity_name_col:
                    matched.append(mapping.entity_name_col)
                else:
                    for col in category_cols:
                        if any(k in _strip_accents(col) for k in EMPLOYEE_NAME_KEYWORDS + EMPLOYEE_ID_KEYWORDS):
                            matched.append(col)
                            break

        if matched:
            return matched[:2]
        return category_cols[:2]

    def _build_category_charts(
        self,
        df: pd.DataFrame,
        cat_col: str,
        metric_cols: List[str],
        mapping: ColumnMapping,
        unit: str,
        top_n: int,
        chart_idx: int,
        ascending: bool = False,
        agg_func: str = "sum",
    ) -> Tuple[Optional[ChartSpec], Optional[ChartSpec], Optional[KPIMetric], List[Dict[str, Any]], Optional[str]]:
        """
        Gom nhóm theo danh mục với giới hạn Top N + nhóm 'Khác'.
        Hỗ trợ cả phép cộng dồn ('sum') và tính trung bình ('mean' - dùng cho chiều như Weekday).
        """
        valid_metrics = [m for m in metric_cols if m in df.columns] or [mapping.revenue_col]
        primary_col = valid_metrics[0]
        primary_label = (
            "Doanh thu"
            if mapping.dataset_domain == "revenue" and primary_col == mapping.revenue_col
            else primary_col
        )

        is_mean = agg_func == "mean"
        grouped_obj = df.groupby(cat_col, as_index=False)[valid_metrics]
        grouped = (
            grouped_obj.mean() if is_mean else grouped_obj.sum()
        ).sort_values(primary_col, ascending=ascending).reset_index(drop=True)
        if grouped.empty:
            return None, None, None, [], None

        # Nếu nhóm theo Mã NV và có cột Họ tên tương ứng 1-1, ghép thêm tên để HR dễ đọc
        name_lookup: Dict[str, str] = {}
        cat_norm = _strip_accents(cat_col)
        if (
            mapping.entity_name_col
            and mapping.entity_name_col in df.columns
            and mapping.entity_name_col != cat_col
            and any(k in cat_norm for k in EMPLOYEE_ID_KEYWORDS)
        ):
            pairs = df[[cat_col, mapping.entity_name_col]].dropna().drop_duplicates(subset=[cat_col])
            name_lookup = {str(r[cat_col]): str(r[mapping.entity_name_col]) for _, r in pairs.iterrows()}

        def _fmt_cat_label(raw_cat: Any) -> str:
            key = str(raw_cat)
            if key in name_lookup and name_lookup[key] and name_lookup[key] != key:
                return f"{key} ({name_lookup[key]})"
            return key

        total_rev = float(grouped[primary_col].sum())
        total_groups = len(grouped)
        unit_label = f"Đơn vị: {unit}" if unit else "Đơn vị: Theo tệp gốc"

        # KPI nhóm dẫn đầu (luôn lấy nhóm có giá trị chỉ số chính lớn nhất)
        leader_row = grouped.iloc[-1] if ascending else grouped.iloc[0]
        top_name = _fmt_cat_label(leader_row[cat_col])
        top_val = float(leader_row[primary_col])
        if is_mean:
            top_kpi = KPIMetric(
                label=f"TB cao nhất ({cat_col})",
                value=round(top_val, 2),
                formatted_value=f"{cat_col} = {top_name}" if str(top_name).isdigit() else top_name,
                delta=f"TB: {format_vnd(top_val, unit)}",
                delta_positive=True,
                subtext=f"Trung bình {primary_label} cao nhất",
            )
        else:
            top_share = (top_val / total_rev * 100.0) if total_rev > 0 else 0.0
            if mapping.dataset_domain == "revenue":
                total_noun = "tổng doanh thu"
            elif primary_label.lower().startswith("tổng"):
                total_noun = primary_label.lower()
            else:
                total_noun = f"tổng {primary_label}"
            top_kpi = KPIMetric(
                label=f"Dẫn đầu ({cat_col})",
                value=round(top_val, 2),
                formatted_value=top_name,
                delta=f"{top_share:.1f}% {total_noun}",
                delta_positive=True,
                subtext=format_vnd(top_val, unit),
            )

        # Áp dụng gom nhóm Top N + 'Khác' (chỉ áp dụng khi tính tổng 'sum', không gom tổng các giá trị trung bình)
        others_count = 0
        if total_groups > top_n:
            top_df = grouped.head(top_n).copy()
            others_df = grouped.iloc[top_n:]
            others_count = len(others_df)
            others_sums = {m: float(others_df[m].sum()) for m in valid_metrics}
            if not is_mean and others_sums[primary_col] != 0 and not ascending:
                others_dict: Dict[str, Any] = {cat_col: f"Khác ({others_count} mục)"}
                others_dict.update(others_sums)
                others_row = pd.DataFrame([others_dict])
                display_df = pd.concat([top_df, others_row], ignore_index=True)
            else:
                display_df = top_df
        else:
            display_df = grouped

        data_points: List[Dict[str, Any]] = []
        for _, row in display_df.iterrows():
            val0 = round(float(row[primary_col]), 2)
            point: Dict[str, Any] = {
                "name": _fmt_cat_label(row[cat_col]),
                "revenue": val0,
            }
            if not is_mean:
                point["share"] = round((val0 / total_rev * 100.0), 1) if total_rev > 0 else 0.0
            for m_idx, m_col in enumerate(valid_metrics[1:], start=1):
                point[f"metric_{m_idx}"] = round(float(row[m_col]), 2)
            data_points.append(point)

        rank_desc = "thấp nhất" if ascending else "cao nhất"
        metric_prefix = f"Trung bình {primary_label}" if is_mean else primary_label
        subtitle = (
            f"Top {top_n} {rank_desc} và nhóm Khác ({others_count} mục còn lại) • Tổng {total_groups} nhóm"
            if (not is_mean and others_count > 0 and not ascending)
            else f"Toàn bộ {total_groups} nhóm • {unit_label}"
        )
        table_title = (
            f"Bảng xếp hạng {metric_prefix} theo {cat_col}"
            if is_mean
            else (
                f"Bảng xếp hạng Top {min(top_n, total_groups)} theo {cat_col} ({rank_desc})"
                + (f" và nhóm Khác ({others_count} mục)" if others_count > 0 and not ascending else "")
            )
        )

        bar_series: List[ChartSeries] = [
            ChartSeries(
                key="revenue",
                label=metric_prefix,
                color=CHART_PALETTE[0 if len(valid_metrics) > 1 else (chart_idx % len(CHART_PALETTE))],
            )
        ]
        for m_idx, m_col in enumerate(valid_metrics[1:], start=1):
            bar_series.append(
                ChartSeries(
                    key=f"metric_{m_idx}",
                    label=f"Trung bình {m_col}" if is_mean else m_col,
                    color=CHART_PALETTE[m_idx % len(CHART_PALETTE)],
                )
            )

        bar_title = (
            f"So sánh {' & '.join([metric_prefix] + valid_metrics[1:])} theo {cat_col}"
            if len(valid_metrics) > 1
            else f"{metric_prefix} theo {cat_col}"
        )

        bar_chart = ChartSpec(
            id=f"bar_by_cat_{chart_idx}",
            chart_type="bar",
            title=bar_title,
            subtitle=subtitle,
            x_key="name",
            unit=unit,
            series=bar_series,
            data=data_points,
        )

        pie_chart: Optional[ChartSpec] = None
        if not is_mean:
            pie_chart = ChartSpec(
                id=f"pie_by_cat_{chart_idx}",
                chart_type="pie",
                title=f"Cơ cấu Tỷ trọng {primary_label} theo {cat_col}",
                subtitle=subtitle,
                x_key="name",
                unit=unit,
                series=[
                    ChartSeries(key="revenue", label=primary_label, color=CHART_PALETTE[(chart_idx + 1) % len(CHART_PALETTE)]),
                ],
                data=data_points,
            )

        return bar_chart, pie_chart, top_kpi, data_points, table_title

    # =========================================================================
    # 4. Sinh Bản Tổng kết & Nhận xét (Streaming LLM hoặc Fallback Mock)
    # =========================================================================

    async def stream_analysis_narrative(
        self,
        query: str,
        payload: AnalyticsPayload,
    ) -> AsyncIterator[str]:
        """
        Stream phần nhận xét tổng kết bằng ngôn ngữ tự nhiên dựa trên số liệu đã tính toán.
        - Nếu LLM_PROVIDER != 'mock' và có cấu hình hợp lệ: gọi LLM với prompt chống ảo giác.
        - Nếu 'mock' hoặc LLM lỗi: dùng bản tổng kết Markdown xác định 100% từ số liệu.
        """
        settings = get_settings()
        provider = (settings.LLM_PROVIDER or "mock").strip().lower()

        if provider in {"openai", "ollama"}:
            api_key = settings.OPENAI_API_KEY if provider == "openai" else "ollama"
            base_url = settings.OPENAI_BASE_URL if provider == "openai" else settings.OLLAMA_BASE_URL
            if api_key and not api_key.startswith("your_"):
                try:
                    async for token in self._stream_via_openai_compat(
                        query=query,
                        payload=payload,
                        api_key=api_key,
                        base_url=base_url,
                        model_name=settings.LLM_MODEL_NAME,
                    ):
                        yield token
                    return
                except Exception as exc:
                    logger.warning("LLM analytics narrative lỗi, chuyển sang bản tổng kết chuẩn: %s", exc)

        # Fallback: sinh bản tổng kết Markdown chuẩn xác 100% từ KPI & bảng đã tính
        markdown_report = self._build_deterministic_markdown(payload)
        chunk_size = 24
        for i in range(0, len(markdown_report), chunk_size):
            yield markdown_report[i : i + chunk_size]
            await asyncio.sleep(0.005)

    async def _stream_via_openai_compat(
        self,
        query: str,
        payload: AnalyticsPayload,
        api_key: str,
        base_url: str,
        model_name: str,
    ) -> AsyncIterator[str]:
        """Gọi OpenAI/OpenRouter/Ollama streaming với dữ liệu tổng kết đã tính sẵn."""
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key, base_url=base_url)

        compact_context = {
            "file_name": payload.file_name,
            "sheet_name": payload.sheet_name,
            "dataset_domain": payload.dataset_domain,
            "primary_metric_label": payload.primary_metric_label,
            "currency_unit": payload.currency_unit or "chưa khai báo trong tệp gốc",
            "row_count": payload.row_count,
            "evaluated_formula_cells": payload.evaluated_formula_cells,
            "excluded_summary_rows": payload.excluded_summary_rows,
            "data_notes": payload.data_notes,
            "kpis": [k.model_dump() for k in payload.kpis],
            "summary_table_title": payload.summary_table_title,
            "summary_table_columns": payload.summary_table_columns,
            "summary_table": payload.summary_table[:25],
            "charts": [
                {
                    "title": c.title,
                    "chart_type": c.chart_type,
                    "subtitle": c.subtitle,
                    "series": [{"key": s.key, "label": s.label} for s in c.series],
                    "data": c.data[:15],
                }
                for c in payload.charts
            ],
        }

        domain_rule = (
            "5. Tệp hiện tại thuộc miền BẢNG LƯƠNG / NHÂN SỰ (`payroll`). TUYỆT ĐỐI KHÔNG gọi các chỉ số lương/thu nhập là 'Doanh thu' hay 'Lợi nhuận' hay 'Biên lợi nhuận'."
            if payload.dataset_domain == "payroll"
            else "5. Giữ đúng tên chỉ số và bản chất nghiệp vụ theo `primary_metric_label` trong JSON. Nếu có `data_notes` (cột không tồn tại, năm chưa đủ 365 ngày...), BẮT BUỘC phải nêu rõ cho người dùng."
        )

        system_prompt = (
            "Bạn là chuyên gia phân tích tài chính & dữ liệu doanh nghiệp nội bộ. "
            "Hãy trả lời câu hỏi của người dùng bằng tiếng Việt rõ ràng, súc tích, định dạng Markdown đẹp.\n"
            "QUY TẮC BẮT BUỘC:\n"
            "1. CHỈ sử dụng đúng các con số đã được Python tính sẵn trong JSON bên dưới; "
            "TUYỆT ĐỐI KHÔNG tự bịa số liệu hoặc cộng trừ lại sai lệch.\n"
            "2. Nếu `currency_unit` là 'chưa khai báo trong tệp gốc', TUYỆT ĐỐI KHÔNG tự gắn 'VNĐ' hay 'USD'.\n"
            "3. Nếu tỷ lệ Profit / Sales vượt 100%, hãy ghi rõ đây là tỷ lệ số học giữa 2 cột và lưu ý người dùng kiểm tra định nghĩa dữ liệu, không gọi là biên lợi nhuận chuẩn.\n"
            "4. Trình bày sát trực tiếp câu hỏi người dùng (đặc biệt nếu hỏi Top N theo tháng/quý/năm/nhóm/mã NV, hãy liệt kê đúng thứ tự trong `summary_table`).\n"
            f"{domain_rule}"
        )
        user_prompt = (
            f"Câu hỏi người dùng: {query}\n\n"
            f"Dữ liệu tổng kết đã tính toán chính xác (JSON):\n"
            f"```json\n{json.dumps(compact_context, ensure_ascii=False, indent=2)}\n```"
        )

        stream = await client.chat.completions.create(
            model=model_name,
            temperature=0.0,
            stream=True,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        async for chunk in stream:
            delta = chunk.choices[0].delta if chunk.choices else None
            if delta and delta.content:
                yield delta.content

    @staticmethod
    def _build_deterministic_markdown(payload: AnalyticsPayload) -> str:
        """Sinh báo cáo Markdown tổng kết trực tiếp từ kết quả tính toán (offline/mock), thích ứng theo miền dữ liệu."""
        if payload.dataset_domain == "payroll":
            heading = f"### Báo cáo Tổng kết Bảng lương — `{payload.file_name}`"
        elif payload.dataset_domain == "revenue":
            heading = f"### Báo cáo Tổng kết Doanh thu — `{payload.file_name}`"
        else:
            heading = f"### Báo cáo Phân tích Dữ liệu — `{payload.file_name}`"

        lines: List[str] = [
            heading,
            "",
            "**1. Chỉ số Tổng quan (KPI):**",
        ]
        for kpi in payload.kpis:
            extra = f" *({kpi.delta})*" if kpi.delta else ""
            sub = f" — {kpi.subtext}" if kpi.subtext else ""
            lines.append(f"- **{kpi.label}**: **{kpi.formatted_value}**{extra}{sub}")

        if payload.evaluated_formula_cells > 0:
            lines.append(
                f"- *Xử lý công thức Excel*: Hệ thống đã tự động tính toán lại **{payload.evaluated_formula_cells} ô công thức** "
                "chưa có giá trị cache trong tệp."
            )

        if payload.excluded_summary_rows > 0:
            lines.append(
                f"- *Lưu ý làm sạch dữ liệu*: Hệ thống đã tự động loại bỏ **{payload.excluded_summary_rows} dòng tổng hợp** "
                "(Tổng cộng/Total) để đảm bảo số liệu không bị cộng dồn."
            )

        for note in payload.data_notes:
            lines.append(f"- ⚠️ {note}")

        if payload.summary_table:
            unit = payload.currency_unit
            table_heading = payload.summary_table_title or "Chi tiết số liệu tổng hợp"
            lines.append("")
            lines.append(f"**2. {table_heading}:**")
            lines.append("")

            if payload.summary_table_columns:
                col_defs = payload.summary_table_columns
                headers = [c["label"] for c in col_defs]
                aligns = [":---" if c.get("fmt") == "text" else "---:" for c in col_defs]
                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join(aligns) + " |")
                for row in payload.summary_table[:25]:
                    cells: List[str] = []
                    for c in col_defs:
                        key = c["key"]
                        fmt = c.get("fmt", "metric")
                        raw_val = row.get(key)
                        if fmt == "text":
                            cells.append(str(raw_val if raw_val is not None else "—"))
                        elif fmt == "int":
                            cells.append(f"{int(round(float(raw_val or 0))):,}".replace(",", "."))
                        elif fmt == "float2":
                            cells.append(f"{float(raw_val or 0):,.2f}".replace(",", "X").replace(".", ",").replace("X", "."))
                        elif fmt == "pct":
                            cells.append(f"{float(raw_val or 0):.1f}%")
                        else:
                            cells.append(format_vnd(float(raw_val or 0), unit))
                    lines.append("| " + " | ".join(cells) + " |")
            else:
                has_share = any("share" in row for row in payload.summary_table)
                is_period_table = any("period" in row for row in payload.summary_table)
                first_col_header = "Kỳ thời gian" if is_period_table else "Nhóm / Đối tượng"

                primary_col_header = payload.primary_metric_label or "Giá trị"
                extra_series: List[Tuple[str, str]] = []
                if payload.charts:
                    first_chart = payload.charts[0]
                    if first_chart.series:
                        primary_col_header = first_chart.series[0].label
                        for s in first_chart.series[1:]:
                            if any(s.key in row for row in payload.summary_table):
                                extra_series.append((s.key, s.label))

                headers = [first_col_header, primary_col_header] + [lbl for _, lbl in extra_series]
                aligns = [":---", "---:"] + ["---:" for _ in extra_series]
                if has_share:
                    headers.append("Tỷ trọng")
                    aligns.append("---:")

                lines.append("| " + " | ".join(headers) + " |")
                lines.append("| " + " | ".join(aligns) + " |")
                for row in payload.summary_table[:15]:
                    name = str(row.get("period") or row.get("name") or "—")
                    rev = float(row.get("revenue", 0.0))
                    cells = [name, format_vnd(rev, unit)]
                    for key, _ in extra_series:
                        cells.append(format_vnd(float(row.get(key, 0.0)), unit))
                    if has_share:
                        share = float(row.get("share", 0.0))
                        cells.append(f"{share:.1f}%")
                    lines.append("| " + " | ".join(cells) + " |")

        lines.append("")
        hint = (
            "💡 *Bạn có thể chuyển đổi kiểu biểu đồ (Cột / Đường / Tròn) ngay phía trên hoặc đặt câu hỏi chi tiết hơn "
            "(ví dụ: Top 5 Mã NV theo Gross, so sánh Gross & Net theo phòng ban, chi tiết lương cơ bản / OT / KPI).* "
            if payload.dataset_domain == "payroll"
            else "💡 *Bạn có thể chuyển đổi kiểu biểu đồ (Cột / Đường / Tròn) ngay phía trên hoặc đặt câu hỏi chi tiết hơn "
            "(ví dụ: lọc theo quý/tháng, xem Top 5 sản phẩm, so sánh bộ phận).* "
        )
        lines.append(hint)
        return "\n".join(lines)


_revenue_analytics_service: Optional[RevenueAnalyticsService] = None


def get_revenue_analytics_service() -> RevenueAnalyticsService:
    """Singleton accessor cho RevenueAnalyticsService."""
    global _revenue_analytics_service
    if _revenue_analytics_service is None:
        _revenue_analytics_service = RevenueAnalyticsService()
    return _revenue_analytics_service
