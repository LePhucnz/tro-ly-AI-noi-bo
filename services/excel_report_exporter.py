"""
services/excel_report_exporter.py
Dịch vụ xuất kết quả phân tích số liệu ra tệp báo cáo Excel chuẩn (.xlsx) theo Clean Architecture.
Tính năng:
- Định dạng trình bày chuyên nghiệp (đồng bộ tông màu Gemini: #041E49, #1A73E8, #E8F0FE, #F0F4F9).
- Chống Excel Formula Injection và loại bỏ ký tự điều khiển XML bất hợp pháp.
- Tối đa 4 sheet: Tong_Quan_KPI, Bang_Tong_Hop, Du_Lieu_Bieu_Do (kèm biểu đồ Excel gốc), Du_Lieu_Goc_Lam_Sach.
- Bảo toàn tuyệt đối đơn vị gốc của dữ liệu (không tự ý gắn VNĐ nếu currency_unit rỗng).
"""

from __future__ import annotations

import io
import math
import re
import unicodedata
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl
import pandas as pd
from openpyxl.cell.cell import MergedCell
from openpyxl.chart import BarChart, LineChart, PieChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from core.analytics_schemas import AnalyticsPayload, ChartSpec

# ==============================================================================
# Hằng số giao diện & bảo mật
# ==============================================================================
DEFAULT_REPORT_TITLE = "BÁO CÁO PHÂN TÍCH DỮ LIỆU NỘI BỘ"
MAX_RAW_EXPORT_ROWS = 10_000
MAX_SLUG_LENGTH = 45

_ILLEGAL_XML_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_FORMULA_INJECTION_PREFIXES = ("=", "+", "-", "@", "\t", "\r")
_NON_ADDITIVE_KEYWORDS = (
    "trung bình",
    "trung binh",
    "tb ",
    "(tb)",
    "avg",
    "average",
    "mean",
    "tỷ lệ",
    "ty le",
    "tỷ trọng",
    "ty trong",
    "ratio",
    "percent",
    "%",
    "đơn giá",
    "don gia",
)

# Bảng màu đồng bộ giao diện
COLOR_NAVY = "041E49"
COLOR_BLUE = "1A73E8"
COLOR_BLUE_DARK = "0B57D0"
COLOR_BLUE_LIGHT = "E8F0FE"
COLOR_SUBTITLE_BG = "F0F4F9"
COLOR_ZEBRA = "F8FAFD"
COLOR_BORDER = "D2D7DF"
COLOR_TEXT = "1F1F1F"
COLOR_MUTED = "444746"
COLOR_WARN_BG = "FEF7E0"
COLOR_WARN_TEXT = "7A4F01"
COLOR_WARN_BORDER = "F9AB00"

FONT_FAMILY = "Calibri"

_THIN_SIDE = Side(style="thin", color=COLOR_BORDER)
_DOUBLE_SIDE = Side(style="double", color=COLOR_BLUE_DARK)
_TOP_TOTAL_SIDE = Side(style="thin", color=COLOR_BLUE_DARK)
_WARN_SIDE = Side(style="thin", color=COLOR_WARN_BORDER)

BORDER_CELL = Border(left=_THIN_SIDE, right=_THIN_SIDE, top=_THIN_SIDE, bottom=_THIN_SIDE)
BORDER_TOTAL = Border(
    left=_THIN_SIDE,
    right=_THIN_SIDE,
    top=_TOP_TOTAL_SIDE,
    bottom=_DOUBLE_SIDE,
)
BORDER_WARN = Border(left=_WARN_SIDE, right=_WARN_SIDE, top=_WARN_SIDE, bottom=_WARN_SIDE)

FILL_NAVY = PatternFill(start_color=COLOR_NAVY, end_color=COLOR_NAVY, fill_type="solid")
FILL_SUBTITLE = PatternFill(start_color=COLOR_SUBTITLE_BG, end_color=COLOR_SUBTITLE_BG, fill_type="solid")
FILL_SECTION = PatternFill(start_color=COLOR_BLUE_LIGHT, end_color=COLOR_BLUE_LIGHT, fill_type="solid")
FILL_HEADER = PatternFill(start_color=COLOR_BLUE, end_color=COLOR_BLUE, fill_type="solid")
FILL_ZEBRA = PatternFill(start_color=COLOR_ZEBRA, end_color=COLOR_ZEBRA, fill_type="solid")
FILL_TOTAL = PatternFill(start_color=COLOR_BLUE_LIGHT, end_color=COLOR_BLUE_LIGHT, fill_type="solid")
FILL_WARN = PatternFill(start_color=COLOR_WARN_BG, end_color=COLOR_WARN_BG, fill_type="solid")
FILL_WHITE = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")

FONT_BANNER = Font(name=FONT_FAMILY, size=15, bold=True, color="FFFFFF")
FONT_SUBTITLE = Font(name=FONT_FAMILY, size=10, italic=True, color=COLOR_MUTED)
FONT_SECTION = Font(name=FONT_FAMILY, size=11, bold=True, color=COLOR_BLUE_DARK)
FONT_HEADER = Font(name=FONT_FAMILY, size=10, bold=True, color="FFFFFF")
FONT_LABEL = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_TEXT)
FONT_BODY = Font(name=FONT_FAMILY, size=10, bold=False, color=COLOR_TEXT)
FONT_TOTAL = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_BLUE_DARK)
FONT_WARN = Font(name=FONT_FAMILY, size=10, bold=False, color=COLOR_WARN_TEXT)
FONT_MUTED = Font(name=FONT_FAMILY, size=9, italic=True, color=COLOR_MUTED)

ALIGN_LEFT = Alignment(horizontal="left", vertical="center", wrap_text=True)
ALIGN_RIGHT = Alignment(horizontal="right", vertical="center", wrap_text=True)
ALIGN_CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)


# ==============================================================================
# Tiện ích làm sạch, định dạng & đặt tên tệp
# ==============================================================================

def sanitize_excel_text(value: Any) -> str:
    """
    Làm sạch chuỗi văn bản trước khi ghi vào ô Excel:
    - Loại bỏ ký tự điều khiển XML bất hợp pháp tránh IllegalCharacterError.
    - Chống Excel Formula Injection bằng tiền tố dấu nháy đơn (').
    """
    if value is None:
        return ""
    text = str(value)
    text = _ILLEGAL_XML_CHARS_RE.sub("", text)
    if text:
        lstripped = text.lstrip(" ")
        if text[0] in _FORMULA_INJECTION_PREFIXES or (
            lstripped and lstripped[0] in _FORMULA_INJECTION_PREFIXES
        ):
            text = "'" + text
    return text


def strip_markdown_for_excel(text: str) -> List[str]:
    """
    Chuyển văn bản Markdown nhận xét AI thành danh sách các dòng văn bản sạch để ghi
    từng dòng vào Excel (tránh vượt giới hạn chiều cao 409pt của một ô đơn).
    """
    if not text or not text.strip():
        return []

    cleaned_lines: List[str] = []
    in_code_block = False
    for raw_line in text.replace("\r\n", "\n").split("\n"):
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            continue
        if in_code_block:
            continue
        if not stripped:
            continue
        # Bỏ dòng phân cách bảng Markdown (| :--- | ---: |)
        if re.match(r"^\|[\s:\-\|]+\|$", stripped):
            continue
        # Bỏ bảng Markdown trùng lặp (số liệu đầy đủ đã có ở sheet Bang_Tong_Hop)
        if stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 3:
            continue

        line = stripped
        # Bỏ dấu heading Markdown (###, ##, #)
        line = re.sub(r"^#{1,6}\s+", "", line)
        # Bỏ blockquote >
        line = re.sub(r"^>\s*", "", line)
        # Bỏ inline bold/italic/code
        line = line.replace("**", "").replace("__", "").replace("`", "")
        line = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", line)
        # Chuẩn hóa bullet đầu dòng
        line = re.sub(r"^[-*]\s+", "• ", line)
        # Bỏ liên kết Markdown [label](url) -> label
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)
        line = _ILLEGAL_XML_CHARS_RE.sub("", line).strip()
        if line:
            cleaned_lines.append(line)

    return cleaned_lines


def build_analytics_export_filename(
    file_name: str,
    now: Optional[datetime] = None,
) -> Tuple[str, str]:
    """
    Sinh tên tệp báo cáo an toàn ASCII và UTF-8 theo mẫu:
    `Bao_cao_phan_tich_<slug>_YYYYMMDD_HHMM.xlsx`.
    """
    ts = (now or datetime.now()).strftime("%Y%m%d_%H%M")
    stem = Path(file_name or "du_lieu").stem
    stem = stem.replace("đ", "d").replace("Đ", "D")
    normalized = unicodedata.normalize("NFKD", stem)
    ascii_stem = "".join(ch for ch in normalized if not unicodedata.combining(ch))
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", ascii_stem).strip("_-")
    if not slug:
        slug = "du_lieu"
    slug = slug[:MAX_SLUG_LENGTH].rstrip("_-") or "du_lieu"
    final_name = f"Bao_cao_phan_tich_{slug}_{ts}.xlsx"
    return final_name, final_name


def _to_float(value: Any) -> Optional[float]:
    """Chuyển đổi an toàn sang số thực hữu hạn; trả None nếu không hợp lệ."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
        if math.isnan(num) or math.isinf(num):
            return None
        return num
    except (TypeError, ValueError):
        return None


def _number_format_for_metric(value: Optional[float]) -> str:
    """Chọn định dạng số gọn đẹp: số nguyên dùng #,##0, có phần thập phân dùng #,##0.00."""
    if value is not None and abs(value - round(value)) >= 1e-6:
        return "#,##0.00"
    return "#,##0"


def _attach_unit_if_declared(label: str, currency_unit: str) -> str:
    """
    Chỉ gắn `(currency_unit)` vào nhãn cột khi tệp gốc có khai báo đơn vị rõ ràng
    và nhãn chưa chứa đơn vị đó. Tuyệt đối không tự thêm 'VNĐ'.
    """
    unit = (currency_unit or "").strip()
    if not unit:
        return label
    if unit.lower() in label.lower():
        return label
    return f"{label} ({unit})"


def _domain_display_name(domain: str) -> str:
    """Chuyển mã miền nghiệp vụ sang tiếng Việt dễ đọc."""
    mapping = {
        "revenue": "Doanh thu / Kinh doanh",
        "payroll": "Bảng lương & Nhân sự",
        "general": "Dữ liệu chung",
    }
    return mapping.get((domain or "").strip().lower(), domain or "Dữ liệu chung")


def _estimate_wrapped_height(text: str, col_chars: float = 95.0, line_height: float = 15.0) -> float:
    """Ước lượng chiều cao dòng Excel khi bật wrap_text (giới hạn trong 18..200pt)."""
    if not text:
        return 18.0
    total_lines = 0
    for segment in text.split("\n"):
        total_lines += max(1, math.ceil(len(segment) / max(col_chars, 20.0)))
    return min(200.0, max(20.0, total_lines * line_height + 6.0))


def _apply_sheet_layout(
    ws: Worksheet,
    freeze_cell: Optional[str] = None,
    auto_filter_ref: Optional[str] = None,
    min_width: float = 12.0,
    max_width: float = 48.0,
) -> None:
    """Áp dụng freeze panes, auto filter, tự căn độ rộng cột (bỏ qua MergedCell) và khổ in Landscape."""
    if freeze_cell:
        ws.freeze_panes = freeze_cell
    if auto_filter_ref:
        ws.auto_filter.ref = auto_filter_ref

    col_widths: Dict[int, float] = {}
    for row in ws.iter_rows():
        for cell in row:
            if isinstance(cell, MergedCell):
                continue
            val = cell.value
            if val is None:
                continue
            # Bỏ qua chuỗi công thức khi ước lượng độ rộng
            if isinstance(val, str) and val.startswith("="):
                est = 14.0
            elif isinstance(val, (datetime, date)):
                est = 14.0
            elif isinstance(val, (int, float)):
                est = len(f"{val:,.2f}") + 3.0
            else:
                text = str(val)
                longest_line = max((len(line) for line in text.split("\n")), default=0)
                est = float(longest_line) + 3.0
            col_idx = cell.column
            if est > col_widths.get(col_idx, 0.0):
                col_widths[col_idx] = est

    for col_idx in range(1, max(ws.max_column, 1) + 1):
        width = max(min_width, min(max_width, col_widths.get(col_idx, min_width)))
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.views.sheetView[0].showGridLines = True
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = ws.ORIENTATION_LANDSCAPE
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0


def _style_banner(ws: Worksheet, row: int, start_col: int, end_col: int, text: str) -> None:
    """Ghi tiêu đề banner chính nền Navy chữ trắng đậm."""
    ws.merge_cells(start_row=row, start_column=start_col, end_row=row, end_column=end_col)
    cell = ws.cell(row=row, column=start_col, value=sanitize_excel_text(text))
    cell.font = FONT_BANNER
    cell.fill = FILL_NAVY
    cell.alignment = ALIGN_CENTER
    for c in range(start_col, end_col + 1):
        ws.cell(row=row, column=c).fill = FILL_NAVY
    ws.row_dimensions[row].height = 32


def _style_subtitle(ws: Worksheet, row: int, start_col: int, end_col: int, text: str) -> None:
    """Ghi dòng phụ đề nền xanh xám nhạt."""
    ws.merge_cells(start_row=row, start_column=start_col, end_row=row, end_column=end_col)
    cell = ws.cell(row=row, column=start_col, value=sanitize_excel_text(text))
    cell.font = FONT_SUBTITLE
    cell.fill = FILL_SUBTITLE
    cell.alignment = ALIGN_CENTER
    for c in range(start_col, end_col + 1):
        ws.cell(row=row, column=c).fill = FILL_SUBTITLE
    ws.row_dimensions[row].height = 20


def _style_section_title(ws: Worksheet, row: int, start_col: int, end_col: int, text: str) -> None:
    """Ghi tiêu đề mục nền xanh nhạt chữ xanh đậm."""
    ws.merge_cells(start_row=row, start_column=start_col, end_row=row, end_column=end_col)
    cell = ws.cell(row=row, column=start_col, value=sanitize_excel_text(text))
    cell.font = FONT_SECTION
    cell.fill = FILL_SECTION
    cell.alignment = ALIGN_LEFT
    for c in range(start_col, end_col + 1):
        cc = ws.cell(row=row, column=c)
        cc.fill = FILL_SECTION
        cc.border = BORDER_CELL
    ws.row_dimensions[row].height = 23


def _is_additive_column(label: str, fmt: str) -> bool:
    """Kiểm tra cột số liệu có phù hợp để đặt công thức =SUM(...) hay không."""
    if fmt not in {"metric", "int"}:
        return False
    lowered = (label or "").strip().lower()
    return not any(kw in lowered for kw in _NON_ADDITIVE_KEYWORDS)


def _infer_summary_columns(payload: AnalyticsPayload) -> List[Dict[str, str]]:
    """
    Xác định cấu trúc cột cho sheet `Bang_Tong_Hop`:
    - Ưu tiên `payload.summary_table_columns` nếu đã được khai báo rõ.
    - Ngược lại tự suy luận tương tự `_build_deterministic_markdown`.
    """
    if payload.summary_table_columns:
        return [
            {
                "key": str(c.get("key", "")),
                "label": str(c.get("label", c.get("key", ""))),
                "fmt": str(c.get("fmt", "metric")),
            }
            for c in payload.summary_table_columns
            if c.get("key")
        ]

    rows = payload.summary_table
    is_period_table = any("period" in r for r in rows)
    first_key = "period" if is_period_table else "name"
    first_label = "Kỳ thời gian" if is_period_table else "Nhóm / Đối tượng"

    primary_label = payload.primary_metric_label or "Giá trị"
    extra_cols: List[Dict[str, str]] = []
    if payload.charts:
        first_chart = payload.charts[0]
        if first_chart.series:
            primary_label = first_chart.series[0].label or primary_label
            for s in first_chart.series[1:]:
                if any(s.key in r for r in rows):
                    extra_cols.append({"key": s.key, "label": s.label or s.key, "fmt": "metric"})

    col_defs: List[Dict[str, str]] = [
        {"key": first_key, "label": first_label, "fmt": "text"},
        {"key": "revenue", "label": primary_label, "fmt": "metric"},
    ]
    col_defs.extend(extra_cols)
    if any("share" in r for r in rows):
        col_defs.append({"key": "share", "label": "Tỷ trọng", "fmt": "pct"})
    return col_defs


# ==============================================================================
# Các hàm dựng từng Sheet
# ==============================================================================

def _build_overview_sheet(
    wb: openpyxl.Workbook,
    payload: AnalyticsPayload,
    report_title: str,
    query: Optional[str],
    narrative: Optional[str],
    department: Optional[str],
    prepared_by: Optional[str],
    exported_at: datetime,
) -> Worksheet:
    """Dựng Sheet 1: `Tong_Quan_KPI`."""
    ws = wb.active
    ws.title = "Tong_Quan_KPI"

    final_title = (report_title or "").strip() or DEFAULT_REPORT_TITLE
    _style_banner(ws, 1, 1, 5, final_title)

    sheet_part = f" | Sheet: {payload.sheet_name}" if payload.sheet_name else ""
    subtitle_text = (
        f"Tệp nguồn: {payload.file_name}{sheet_part} | "
        f"Xuất lúc: {exported_at.strftime('%d/%m/%Y %H:%M')}"
    )
    _style_subtitle(ws, 2, 1, 5, subtitle_text)

    row = 4
    _style_section_title(ws, row, 1, 5, "THÔNG TIN CHUNG")
    row += 1

    unit_display = payload.currency_unit.strip() if payload.currency_unit else ""
    meta_rows: List[Tuple[str, Any]] = [
        ("Tệp dữ liệu nguồn", payload.file_name),
    ]
    if payload.sheet_name:
        meta_rows.append(("Sheet nguồn", payload.sheet_name))
    meta_rows.extend([
        ("Miền nghiệp vụ", _domain_display_name(payload.dataset_domain)),
        ("Đơn vị tính", unit_display or "Chưa khai báo trong tệp gốc"),
        ("Số dòng dữ liệu phân tích", int(payload.row_count)),
    ])
    if payload.excluded_summary_rows > 0:
        meta_rows.append(("Số dòng tổng hợp đã lọc", int(payload.excluded_summary_rows)))
    if payload.evaluated_formula_cells > 0:
        meta_rows.append(("Số ô công thức Excel đã tính lại", int(payload.evaluated_formula_cells)))
    if department and department.strip():
        meta_rows.append(("Phòng ban", department.strip()))
    if prepared_by and prepared_by.strip():
        meta_rows.append(("Người lập báo cáo", prepared_by.strip()))
    if query and query.strip():
        meta_rows.append(("Câu hỏi phân tích", query.strip()))

    for idx, (label, val) in enumerate(meta_rows):
        fill = FILL_ZEBRA if idx % 2 == 1 else FILL_WHITE
        lbl_cell = ws.cell(row=row, column=1, value=sanitize_excel_text(label))
        lbl_cell.font = FONT_LABEL
        lbl_cell.fill = FILL_SUBTITLE
        lbl_cell.alignment = ALIGN_LEFT
        lbl_cell.border = BORDER_CELL

        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=5)
        if isinstance(val, int):
            val_cell = ws.cell(row=row, column=2, value=val)
            val_cell.number_format = "#,##0"
            val_cell.alignment = ALIGN_LEFT
        else:
            val_cell = ws.cell(row=row, column=2, value=sanitize_excel_text(val))
            val_cell.alignment = ALIGN_LEFT
        val_cell.font = FONT_BODY
        val_cell.fill = fill
        for c in range(2, 6):
            cc = ws.cell(row=row, column=c)
            cc.fill = fill
            cc.border = BORDER_CELL
        ws.row_dimensions[row].height = _estimate_wrapped_height(str(val), col_chars=82.0)
        row += 1

    # Mục 1: Chỉ số tổng quan (KPI)
    row += 1
    _style_section_title(ws, row, 1, 5, "1. CHỈ SỐ TỔNG QUAN (KPI)")
    row += 1

    kpi_headers = ["STT", "Chỉ số", "Giá trị số", "Giá trị hiển thị", "Tăng trưởng / Ghi chú"]
    for col_idx, header in enumerate(kpi_headers, start=1):
        h_cell = ws.cell(row=row, column=col_idx, value=header)
        h_cell.font = FONT_HEADER
        h_cell.fill = FILL_HEADER
        h_cell.alignment = ALIGN_CENTER
        h_cell.border = BORDER_CELL
    ws.row_dimensions[row].height = 24
    row += 1

    if payload.kpis:
        for idx, kpi in enumerate(payload.kpis, start=1):
            fill = FILL_ZEBRA if idx % 2 == 0 else FILL_WHITE
            c_idx = ws.cell(row=row, column=1, value=idx)
            c_idx.alignment = ALIGN_CENTER
            c_idx.font = FONT_BODY
            c_idx.fill = fill
            c_idx.border = BORDER_CELL

            c_lbl = ws.cell(row=row, column=2, value=sanitize_excel_text(kpi.label))
            c_lbl.alignment = ALIGN_LEFT
            c_lbl.font = FONT_LABEL
            c_lbl.fill = fill
            c_lbl.border = BORDER_CELL

            num_val = _to_float(kpi.value)
            c_val = ws.cell(row=row, column=3, value=num_val)
            c_val.alignment = ALIGN_RIGHT
            c_val.font = FONT_BODY
            c_val.fill = fill
            c_val.border = BORDER_CELL
            if num_val is not None:
                c_val.number_format = _number_format_for_metric(num_val)

            c_fmt = ws.cell(row=row, column=4, value=sanitize_excel_text(kpi.formatted_value))
            c_fmt.alignment = ALIGN_RIGHT
            c_fmt.font = FONT_LABEL
            c_fmt.fill = fill
            c_fmt.border = BORDER_CELL

            note_parts = [p for p in [kpi.delta, kpi.subtext] if p and p.strip()]
            note_text = " — ".join(note_parts)
            c_note = ws.cell(row=row, column=5, value=sanitize_excel_text(note_text))
            c_note.alignment = ALIGN_LEFT
            c_note.font = FONT_BODY
            c_note.fill = fill
            c_note.border = BORDER_CELL

            ws.row_dimensions[row].height = max(22.0, _estimate_wrapped_height(note_text, col_chars=36.0))
            row += 1
    else:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
        empty_cell = ws.cell(row=row, column=1, value="Không có chỉ số KPI trong lần phân tích này.")
        empty_cell.font = FONT_MUTED
        empty_cell.alignment = ALIGN_CENTER
        for c in range(1, 6):
            ws.cell(row=row, column=c).border = BORDER_CELL
        row += 1

    section_num = 2
    # Mục 2: Lưu ý & đính chính dữ liệu (nếu có)
    if payload.data_notes:
        row += 1
        _style_section_title(ws, row, 1, 5, f"{section_num}. LƯU Ý & ĐÍNH CHÍNH DỮ LIỆU")
        section_num += 1
        row += 1
        for note in payload.data_notes:
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
            nc = ws.cell(row=row, column=1, value=sanitize_excel_text(f"• {note}"))
            nc.font = FONT_WARN
            nc.fill = FILL_WARN
            nc.alignment = ALIGN_LEFT
            for c in range(1, 6):
                cc = ws.cell(row=row, column=c)
                cc.fill = FILL_WARN
                cc.border = BORDER_WARN
            ws.row_dimensions[row].height = _estimate_wrapped_height(note, col_chars=96.0)
            row += 1

    # Mục 3: Tổng kết & Nhận xét phân tích (nếu có)
    narrative_lines = strip_markdown_for_excel(narrative or "")
    if narrative_lines:
        row += 1
        _style_section_title(ws, row, 1, 5, f"{section_num}. TỔNG KẾT & NHẬN XÉT PHÂN TÍCH")
        row += 1
        for line in narrative_lines:
            ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=5)
            lc = ws.cell(row=row, column=1, value=sanitize_excel_text(line))
            lc.font = FONT_BODY
            lc.fill = FILL_WHITE
            lc.alignment = ALIGN_LEFT
            for c in range(1, 6):
                cc = ws.cell(row=row, column=c)
                cc.fill = FILL_WHITE
                cc.border = BORDER_CELL
            ws.row_dimensions[row].height = _estimate_wrapped_height(line, col_chars=96.0)
            row += 1

    _apply_sheet_layout(ws, min_width=14.0, max_width=46.0)
    # Đặt độ rộng cân đối cho 5 cột của sheet tổng quan
    preferred_widths = {1: 28, 2: 34, 3: 18, 4: 24, 5: 42}
    for col_idx, width in preferred_widths.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    return ws


def _build_summary_table_sheet(wb: openpyxl.Workbook, payload: AnalyticsPayload) -> Optional[Worksheet]:
    """Dựng Sheet 2: `Bang_Tong_Hop` (bỏ qua nếu không có summary_table)."""
    if not payload.summary_table:
        return None

    ws = wb.create_sheet(title="Bang_Tong_Hop")
    col_defs = _infer_summary_columns(payload)
    num_cols = max(len(col_defs), 1)
    unit = (payload.currency_unit or "").strip()

    title = payload.summary_table_title or "Bảng tổng hợp số liệu"
    _style_banner(ws, 1, 1, num_cols, title)
    _style_subtitle(
        ws,
        2,
        1,
        num_cols,
        f"Nguồn: {payload.file_name} | Tổng số dòng bảng tổng hợp: {len(payload.summary_table):,}",
    )

    header_row = 4
    headers_display: List[str] = []
    for col_idx, cdef in enumerate(col_defs, start=1):
        label = cdef["label"]
        fmt = cdef.get("fmt", "metric")
        if fmt == "metric":
            label = _attach_unit_if_declared(label, unit)
        headers_display.append(label)
        h_cell = ws.cell(row=header_row, column=col_idx, value=sanitize_excel_text(label))
        h_cell.font = FONT_HEADER
        h_cell.fill = FILL_HEADER
        h_cell.alignment = ALIGN_CENTER
        h_cell.border = BORDER_CELL
    ws.row_dimensions[header_row].height = 25

    data_start_row = header_row + 1
    current_row = data_start_row
    has_other_bucket = False
    for row_idx, row_dict in enumerate(payload.summary_table):
        fill = FILL_ZEBRA if row_idx % 2 == 1 else FILL_WHITE
        for col_idx, cdef in enumerate(col_defs, start=1):
            key = cdef["key"]
            fmt = cdef.get("fmt", "metric")
            raw_val = row_dict.get(key)

            if fmt == "text":
                text_val = sanitize_excel_text(raw_val if raw_val is not None else "—")
                if "khác" in str(raw_val or "").lower():
                    has_other_bucket = True
                cell = ws.cell(row=current_row, column=col_idx, value=text_val)
                cell.alignment = ALIGN_LEFT
            elif fmt == "int":
                num = _to_float(raw_val)
                cell = ws.cell(row=current_row, column=col_idx, value=int(round(num)) if num is not None else None)
                cell.number_format = "#,##0"
                cell.alignment = ALIGN_RIGHT
            elif fmt == "float2":
                num = _to_float(raw_val)
                cell = ws.cell(row=current_row, column=col_idx, value=num)
                cell.number_format = "#,##0.00"
                cell.alignment = ALIGN_RIGHT
            elif fmt == "pct":
                # AnalyticsPayload lưu share ở thang 0..100 (VD: 25.4 -> 0.254 để format 0.0% đúng)
                num = _to_float(raw_val)
                cell = ws.cell(row=current_row, column=col_idx, value=(num / 100.0) if num is not None else None)
                cell.number_format = "0.0%"
                cell.alignment = ALIGN_RIGHT
            else:
                num = _to_float(raw_val)
                cell = ws.cell(row=current_row, column=col_idx, value=num)
                cell.number_format = _number_format_for_metric(num)
                cell.alignment = ALIGN_RIGHT

            cell.font = FONT_BODY
            cell.fill = fill
            cell.border = BORDER_CELL
        ws.row_dimensions[current_row].height = 20
        current_row += 1

    data_end_row = current_row - 1
    filter_ref = f"A{header_row}:{get_column_letter(num_cols)}{data_end_row}"

    # Dòng tổng cộng khi có >= 2 dòng dữ liệu
    if len(payload.summary_table) >= 2:
        total_row = current_row
        is_top_n_table = "top " in title.lower() and not has_other_bucket
        total_label = "Tổng nhóm hiển thị" if is_top_n_table else "Tổng cộng"
        for col_idx, cdef in enumerate(col_defs, start=1):
            fmt = cdef.get("fmt", "metric")
            col_letter = get_column_letter(col_idx)
            if col_idx == 1:
                cell = ws.cell(row=total_row, column=col_idx, value=total_label)
                cell.alignment = ALIGN_LEFT
            elif _is_additive_column(cdef["label"], fmt):
                cell = ws.cell(
                    row=total_row,
                    column=col_idx,
                    value=f"=SUM({col_letter}{data_start_row}:{col_letter}{data_end_row})",
                )
                cell.number_format = "#,##0"
                # Nếu có số thập phân trong cột, dùng #,##0.00
                if fmt == "metric":
                    has_frac = any(
                        (v := _to_float(r.get(cdef["key"]))) is not None and abs(v - round(v)) >= 1e-6
                        for r in payload.summary_table
                    )
                    if has_frac:
                        cell.number_format = "#,##0.00"
                cell.alignment = ALIGN_RIGHT
            elif fmt == "pct" and not is_top_n_table:
                cell = ws.cell(
                    row=total_row,
                    column=col_idx,
                    value=f"=SUM({col_letter}{data_start_row}:{col_letter}{data_end_row})",
                )
                cell.number_format = "0.0%"
                cell.alignment = ALIGN_RIGHT
            else:
                cell = ws.cell(row=total_row, column=col_idx, value="")
                cell.alignment = ALIGN_RIGHT

            cell.font = FONT_TOTAL
            cell.fill = FILL_TOTAL
            cell.border = BORDER_TOTAL
        ws.row_dimensions[total_row].height = 22

    _apply_sheet_layout(
        ws,
        freeze_cell=f"A{data_start_row}",
        auto_filter_ref=filter_ref,
        min_width=14.0,
        max_width=44.0,
    )
    return ws


def _create_excel_chart(
    ws: Worksheet,
    chart_spec: ChartSpec,
    header_row: int,
    data_start_row: int,
    data_end_row: int,
    series_count: int,
) -> Any:
    """Tạo đối tượng biểu đồ openpyxl gốc (BarChart / LineChart / PieChart) từ ChartSpec."""
    ctype = (chart_spec.chart_type or "bar").lower()
    cats = Reference(ws, min_col=1, min_row=data_start_row, max_row=data_end_row)

    if ctype == "line":
        chart = LineChart()
        data_ref = Reference(
            ws,
            min_col=2,
            max_col=1 + series_count,
            min_row=header_row,
            max_row=data_end_row,
        )
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats)
        chart.y_axis.title = sanitize_excel_text(chart_spec.unit) if chart_spec.unit else None
        chart.y_axis.number_format = "#,##0"
    elif ctype == "pie":
        chart = PieChart()
        # PieChart trong Excel chỉ biểu diễn 1 chuỗi số liệu
        data_ref = Reference(
            ws,
            min_col=2,
            max_col=2,
            min_row=header_row,
            max_row=data_end_row,
        )
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats)
    else:
        chart = BarChart()
        chart.type = "col"
        chart.grouping = "clustered"
        data_ref = Reference(
            ws,
            min_col=2,
            max_col=1 + series_count,
            min_row=header_row,
            max_row=data_end_row,
        )
        chart.add_data(data_ref, titles_from_data=True)
        chart.set_categories(cats)
        chart.y_axis.title = sanitize_excel_text(chart_spec.unit) if chart_spec.unit else None
        chart.y_axis.number_format = "#,##0"

    chart.title = sanitize_excel_text(chart_spec.title)
    chart.legend.position = "b"
    chart.width = 16.0
    chart.height = 9.5
    return chart


def _build_charts_sheet(wb: openpyxl.Workbook, payload: AnalyticsPayload) -> Optional[Worksheet]:
    """Dựng Sheet 3: `Du_Lieu_Bieu_Do` kèm biểu đồ Excel gốc bên cạnh bảng số liệu."""
    charts_with_data = [c for c in payload.charts if c.data]
    if not charts_with_data:
        return None

    ws = wb.create_sheet(title="Du_Lieu_Bieu_Do")
    _style_banner(ws, 1, 1, 6, "DỮ LIỆU & BIỂU ĐỒ TRỰC QUAN")
    _style_subtitle(
        ws,
        2,
        1,
        6,
        f"Tệp nguồn: {payload.file_name} | Số lượng biểu đồ: {len(charts_with_data)}",
    )

    current_row = 4
    for spec in charts_with_data:
        series_list = (
            spec.series
            if spec.series
            else [{"key": "revenue", "label": "Giá trị", "color": COLOR_BLUE}]
        )
        norm_series = [
            (s.key, s.label) if hasattr(s, "key") else (s["key"], s["label"])
            for s in series_list
        ]
        # PieChart chỉ hiển thị series đầu tiên trên biểu đồ, nhưng vẫn giữ đầy đủ cột trong bảng
        num_table_cols = 1 + len(norm_series)
        banner_end_col = max(num_table_cols, 4)

        title_text = spec.title
        if spec.subtitle:
            title_text = f"{spec.title} — {spec.subtitle}"
        _style_section_title(ws, current_row, 1, banner_end_col, title_text)

        header_row = current_row + 1
        h0 = ws.cell(row=header_row, column=1, value="Nhóm / Kỳ")
        h0.font = FONT_HEADER
        h0.fill = FILL_HEADER
        h0.alignment = ALIGN_CENTER
        h0.border = BORDER_CELL

        for s_idx, (_, s_label) in enumerate(norm_series, start=2):
            header_lbl = _attach_unit_if_declared(s_label, spec.unit)
            hc = ws.cell(row=header_row, column=s_idx, value=sanitize_excel_text(header_lbl))
            hc.font = FONT_HEADER
            hc.fill = FILL_HEADER
            hc.alignment = ALIGN_CENTER
            hc.border = BORDER_CELL
        ws.row_dimensions[header_row].height = 24

        data_start_row = header_row + 1
        r_cursor = data_start_row
        for d_idx, point in enumerate(spec.data):
            fill = FILL_ZEBRA if d_idx % 2 == 1 else FILL_WHITE
            label_val = point.get(spec.x_key, "")
            c_lbl = ws.cell(row=r_cursor, column=1, value=sanitize_excel_text(label_val))
            c_lbl.font = FONT_BODY
            c_lbl.fill = fill
            c_lbl.alignment = ALIGN_LEFT
            c_lbl.border = BORDER_CELL

            for s_idx, (s_key, _) in enumerate(norm_series, start=2):
                num = _to_float(point.get(s_key))
                cv = ws.cell(row=r_cursor, column=s_idx, value=num)
                cv.font = FONT_BODY
                cv.fill = fill
                cv.alignment = ALIGN_RIGHT
                cv.border = BORDER_CELL
                if num is not None:
                    cv.number_format = _number_format_for_metric(num)
            ws.row_dimensions[r_cursor].height = 19
            r_cursor += 1

        data_end_row = r_cursor - 1

        # Neo biểu đồ bên phải bảng để không bao giờ đè lên số liệu
        chart_obj = _create_excel_chart(
            ws=ws,
            chart_spec=spec,
            header_row=header_row,
            data_start_row=data_start_row,
            data_end_row=data_end_row,
            series_count=len(norm_series),
        )
        anchor_col_idx = max(num_table_cols + 2, 6)
        anchor_cell = f"{get_column_letter(anchor_col_idx)}{current_row}"
        ws.add_chart(chart_obj, anchor_cell)

        # Khoảng cách tối thiểu 21 dòng để biểu đồ 9.5cm không đè lên biểu đồ tiếp theo
        current_row += max(len(spec.data) + 4, 21)

    _apply_sheet_layout(ws, min_width=14.0, max_width=36.0)
    return ws


def _normalize_raw_cell_value(val: Any) -> Tuple[Any, Optional[str], Alignment]:
    """Chuẩn hóa giá trị ô DataFrame khi ghi sang sheet `Du_Lieu_Goc_Lam_Sach`."""
    if val is None:
        return None, None, ALIGN_LEFT
    if isinstance(val, (pd.Timestamp, datetime)):
        if pd.isna(val):
            return None, None, ALIGN_LEFT
        dt = val.to_pydatetime() if isinstance(val, pd.Timestamp) else val
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt, "dd/mm/yyyy", ALIGN_CENTER
    if isinstance(val, date):
        return val, "dd/mm/yyyy", ALIGN_CENTER
    if isinstance(val, bool):
        return ("Có" if val else "Không"), None, ALIGN_CENTER
    try:
        if pd.isna(val):
            return None, None, ALIGN_LEFT
    except (TypeError, ValueError):
        pass
    if isinstance(val, (int, float)):
        num = float(val)
        if math.isnan(num) or math.isinf(num):
            return None, None, ALIGN_RIGHT
        if isinstance(val, int) or abs(num - round(num)) < 1e-9:
            return int(round(num)), "#,##0", ALIGN_RIGHT
        return num, "#,##0.00", ALIGN_RIGHT
    return sanitize_excel_text(val), None, ALIGN_LEFT


def _build_raw_data_sheet(
    wb: openpyxl.Workbook,
    dataframe: Optional[pd.DataFrame],
    file_name: str,
) -> Optional[Worksheet]:
    """Dựng Sheet 4: `Du_Lieu_Goc_Lam_Sach` (lọc cột nội bộ `_`, giới hạn 10.000 dòng)."""
    if dataframe is None or dataframe.empty:
        return None

    visible_cols = [col for col in dataframe.columns if not str(col).startswith("_")]
    if not visible_cols:
        return None

    total_rows = len(dataframe)
    truncated = total_rows > MAX_RAW_EXPORT_ROWS
    export_df = dataframe[visible_cols].iloc[:MAX_RAW_EXPORT_ROWS] if truncated else dataframe[visible_cols]
    num_cols = len(visible_cols)

    ws = wb.create_sheet(title="Du_Lieu_Goc_Lam_Sach")
    _style_banner(ws, 1, 1, num_cols, "DỮ LIỆU GỐC ĐÃ LÀM SẠCH")

    subtitle = (
        f"Hiển thị {MAX_RAW_EXPORT_ROWS:,} / {total_rows:,} dòng dữ liệu đã làm sạch (tệp: {file_name})"
        if truncated
        else f"Toàn bộ {total_rows:,} dòng dữ liệu hợp lệ đã làm sạch (tệp: {file_name})"
    )
    _style_subtitle(ws, 2, 1, num_cols, subtitle)

    header_row = 4
    for col_idx, col_name in enumerate(visible_cols, start=1):
        hc = ws.cell(row=header_row, column=col_idx, value=sanitize_excel_text(col_name))
        hc.font = FONT_HEADER
        hc.fill = FILL_HEADER
        hc.alignment = ALIGN_CENTER
        hc.border = BORDER_CELL
    ws.row_dimensions[header_row].height = 24

    data_start_row = header_row + 1
    for r_offset, row_values in enumerate(export_df.itertuples(index=False, name=None)):
        excel_row = data_start_row + r_offset
        fill = FILL_ZEBRA if r_offset % 2 == 1 else FILL_WHITE
        for col_idx, raw_val in enumerate(row_values, start=1):
            norm_val, num_fmt, align = _normalize_raw_cell_value(raw_val)
            cell = ws.cell(row=excel_row, column=col_idx, value=norm_val)
            cell.font = FONT_BODY
            cell.fill = fill
            cell.alignment = align
            cell.border = BORDER_CELL
            if num_fmt:
                cell.number_format = num_fmt

    data_end_row = data_start_row + len(export_df) - 1
    filter_ref = f"A{header_row}:{get_column_letter(num_cols)}{max(data_end_row, header_row)}"
    _apply_sheet_layout(
        ws,
        freeze_cell=f"A{data_start_row}",
        auto_filter_ref=filter_ref,
        min_width=12.0,
        max_width=40.0,
    )
    return ws


# ==============================================================================
# Hàm public chính
# ==============================================================================

def export_analytics_to_xlsx(
    payload: AnalyticsPayload,
    query: Optional[str] = None,
    narrative: Optional[str] = None,
    dataframe: Optional[pd.DataFrame] = None,
    include_raw_data: bool = True,
    report_title: str = DEFAULT_REPORT_TITLE,
    department: Optional[str] = None,
    prepared_by: Optional[str] = None,
    exported_at: Optional[datetime] = None,
) -> Tuple[bytes, str, List[str]]:
    """
    Xuất gói `AnalyticsPayload` (và tùy chọn DataFrame đã làm sạch) thành tệp `.xlsx` trong bộ nhớ.

    Trả về:
        `(xlsx_bytes, ascii_filename, sheet_names)`
    """
    now = exported_at or datetime.now()
    wb = openpyxl.Workbook()

    _build_overview_sheet(
        wb=wb,
        payload=payload,
        report_title=report_title,
        query=query,
        narrative=narrative,
        department=department,
        prepared_by=prepared_by,
        exported_at=now,
    )
    _build_summary_table_sheet(wb=wb, payload=payload)
    _build_charts_sheet(wb=wb, payload=payload)
    if include_raw_data:
        _build_raw_data_sheet(wb=wb, dataframe=dataframe, file_name=payload.file_name)

    buf = io.BytesIO()
    wb.save(buf)
    xlsx_bytes = buf.getvalue()
    ascii_filename, _ = build_analytics_export_filename(payload.file_name, now=now)
    return xlsx_bytes, ascii_filename, list(wb.sheetnames)
