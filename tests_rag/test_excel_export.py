"""
tests_rag/test_excel_export.py
Bộ kiểm thử tự động cho tính năng Xuất Báo cáo Phân tích Số liệu chuẩn (.xlsx):
1. Pipeline đầy đủ từ tệp Excel mẫu -> analyze_query -> export_analytics_to_xlsx (đủ 4 sheet, tiêu đề mặc định, KPI, công thức SUM, biểu đồ nhúng, dữ liệu gốc đã làm sạch).
2. Bảo toàn đơn vị gốc (không tự gắn VNĐ), định dạng phần trăm `0.0%` và hiển thị `data_notes`.
3. Chống Excel Formula Injection và loại bỏ ký tự điều khiển XML bất hợp pháp.
4. Graceful fallback khi dataset không còn trong phiên (`dataframe=None`).
5. Kiểm thử API endpoint `POST /api/v1/analytics/export/xlsx` (có & không có raw data).
"""

from __future__ import annotations

import io
from datetime import datetime

import openpyxl
import pandas as pd
from fastapi.testclient import TestClient

from core.analytics_schemas import (
    AnalyticsPayload,
    ChartSeries,
    ChartSpec,
    KPIMetric,
)
from server import app
from services.excel_report_exporter import (
    DEFAULT_REPORT_TITLE,
    build_analytics_export_filename,
    export_analytics_to_xlsx,
    sanitize_excel_text,
    strip_markdown_for_excel,
)
from services.revenue_analytics import RevenueAnalyticsService
from services.revenue_dataset_store import SessionDatasetStore


def _make_sample_revenue_xlsx() -> bytes:
    """Tạo file .xlsx doanh thu mẫu có 2 dòng banner và 1 dòng Tổng cộng ở cuối."""
    buf = io.BytesIO()
    rows = [
        ["CÔNG TY CỔ PHẦN ABC - BÁO CÁO DOANH THU QUÝ I/2025", None, None, None],
        ["Đơn vị tính: VNĐ", None, None, None],
        ["Ngày", "Sản phẩm", "Bộ phận", "Doanh thu"],
        ["05/01/2025", "Phần mềm ERP", "Kinh doanh B2B", "1.500.000"],
        ["18/01/2025", "Dịch vụ Cloud", "Kinh doanh B2B", "2.500.000 đ"],
        ["10/02/2025", "Phần mềm CRM", "Kinh doanh SME", "3.000.000 VND"],
        ["22/02/2025", "Dịch vụ Cloud", "Kinh doanh SME", "4.000.000"],
        ["12/03/2025", "Phần mềm ERP", "Kinh doanh B2B", "5.000.000"],
        ["Tổng cộng", None, None, "16.000.000"],
    ]
    raw_df = pd.DataFrame(rows)
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        raw_df.to_excel(writer, index=False, header=False, sheet_name="DoanhThu_Q1")
    return buf.getvalue()


class TestExcelExporterHelpers:
    """Kiểm thử các tiện ích làm sạch text, markdown và đặt tên tệp."""

    def test_sanitize_excel_text_prevents_formula_injection_and_control_chars(self):
        assert sanitize_excel_text("=CMD|' /C calc'!A0").startswith("'=CMD")
        assert sanitize_excel_text("+SUM(1,2)").startswith("'+SUM")
        assert sanitize_excel_text("-10+20").startswith("'-10+20")
        assert sanitize_excel_text("@HYPERLINK(\"http://x\")").startswith("'@HYPERLINK")
        assert sanitize_excel_text("  =1+1").startswith("'  =1+1")
        cleaned = sanitize_excel_text("Xin\x00chào\x0bthế giới")
        assert "\x00" not in cleaned and "\x0b" not in cleaned
        assert cleaned == "Xinchàothế giới"
        assert sanitize_excel_text("Báo cáo bình thường") == "Báo cáo bình thường"

    def test_build_analytics_export_filename_ascii_and_timestamp(self):
        fixed_now = datetime(2026, 12, 20, 9, 15)
        ascii_name, utf8_name = build_analytics_export_filename(
            "Bảng doanh thu Quý 1 - Đợt 2.xlsx",
            now=fixed_now,
        )
        assert ascii_name == utf8_name
        assert ascii_name.startswith("Bao_cao_phan_tich_")
        assert ascii_name.endswith("_20261220_0915.xlsx")
        assert "Bang_doanh_thu" in ascii_name
        assert "Dot_2" in ascii_name

    def test_strip_markdown_removes_syntax_and_tables(self):
        md = (
            "### Báo cáo Tổng kết\n"
            "- **Tổng doanh thu**: `16.000.000 VNĐ`\n"
            "| Nhóm | Giá trị |\n"
            "| :--- | ---: |\n"
            "| Cloud | 6.500.000 |\n"
            "*Nhận xét*: Tăng trưởng ổn định."
        )
        lines = strip_markdown_for_excel(md)
        assert any("Báo cáo Tổng kết" in ln for ln in lines)
        assert any("• Tổng doanh thu: 16.000.000 VNĐ" in ln for ln in lines)
        assert not any(ln.startswith("|") for ln in lines)
        assert any("Nhận xét: Tăng trưởng ổn định." in ln for ln in lines)


class TestExcelReportExportPipeline:
    """Kiểm thử sinh tệp .xlsx đầy đủ 4 sheet từ RevenueAnalyticsService và AnalyticsPayload."""

    def test_full_revenue_pipeline_generates_4_sheets_and_charts(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        xlsx_input = _make_sample_revenue_xlsx()

        profile = service.load_and_profile(
            session_id="sess-export-1",
            file_name="bao_cao_doanh_thu_q1.xlsx",
            file_bytes=xlsx_input,
        )
        payload, _ = service.analyze_query(
            session_id="sess-export-1",
            query="Tổng kết doanh thu theo tháng và sản phẩm",
            dataset_id=profile.dataset_id,
        )
        stored = store.get_dataset("sess-export-1", profile.dataset_id)
        assert stored is not None

        xlsx_bytes, filename, sheet_names = export_analytics_to_xlsx(
            payload=payload,
            query="Tổng kết doanh thu theo tháng và sản phẩm",
            narrative="### Tổng kết\n- **Doanh thu** tăng mạnh vào tháng 3.",
            dataframe=stored.dataframe,
            include_raw_data=True,
        )

        assert filename.endswith(".xlsx")
        assert sheet_names == [
            "Tong_Quan_KPI",
            "Bang_Tong_Hop",
            "Du_Lieu_Bieu_Do",
            "Du_Lieu_Goc_Lam_Sach",
        ]

        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
        assert wb.sheetnames == sheet_names

        # Sheet 1: Tiêu đề mặc định & KPI
        ws_overview = wb["Tong_Quan_KPI"]
        assert ws_overview["A1"].value == DEFAULT_REPORT_TITLE
        overview_values = [
            cell.value for row in ws_overview.iter_rows() for cell in row if cell.value is not None
        ]
        assert 16_000_000.0 in overview_values
        assert any("Doanh thu tăng mạnh vào tháng 3." in str(v) for v in overview_values)

        # Sheet 2: Công thức SUM ở dòng tổng cộng
        ws_sum = wb["Bang_Tong_Hop"]
        last_row_vals = [ws_sum.cell(row=ws_sum.max_row, column=c).value for c in range(1, ws_sum.max_column + 1)]
        assert any(isinstance(v, str) and v.startswith("=SUM(") for v in last_row_vals)

        # Sheet 3: Biểu đồ Excel gốc được nhúng
        ws_charts = wb["Du_Lieu_Bieu_Do"]
        assert len(ws_charts._charts) >= 1

        # Sheet 4: Dữ liệu gốc đã làm sạch đúng 5 dòng (không còn dòng 'Tổng cộng')
        ws_raw = wb["Du_Lieu_Goc_Lam_Sach"]
        raw_data_rows = ws_raw.max_row - 4  # banner(1), subtitle(2), blank(3), header(4)
        assert raw_data_rows == 5
        raw_first_col = [ws_raw.cell(row=r, column=1).value for r in range(5, ws_raw.max_row + 1)]
        assert not any("tổng cộng" in str(v or "").lower() for v in raw_first_col)

    def test_preserves_undeclared_unit_pct_format_and_data_notes(self):
        payload = AnalyticsPayload(
            dataset_id="ds-general-1",
            file_name="du_lieu_chung.csv",
            row_count=4,
            currency_unit="",
            dataset_domain="general",
            primary_metric_label="Số lượng đơn",
            kpis=[
                KPIMetric(
                    label="Tổng số lượng đơn",
                    value=100.0,
                    formatted_value="100",
                    subtext="Không có đơn vị tiền tệ",
                )
            ],
            charts=[
                ChartSpec(
                    id="c1",
                    chart_type="pie",
                    title="Tỷ trọng theo kênh",
                    x_key="name",
                    unit="",
                    series=[ChartSeries(key="revenue", label="Số lượng đơn", color="#1A73E8")],
                    data=[
                        {"name": "Web", "revenue": 60},
                        {"name": "App", "revenue": 40},
                    ],
                )
            ],
            summary_table_title="Bảng phân bổ theo kênh",
            summary_table_columns=[
                {"key": "name", "label": "Kênh", "fmt": "text"},
                {"key": "revenue", "label": "Số lượng đơn", "fmt": "int"},
                {"key": "share", "label": "Tỷ trọng", "fmt": "pct"},
            ],
            summary_table=[
                {"name": "Web", "revenue": 60, "share": 60.0},
                {"name": "App", "revenue": 40, "share": 40.0},
            ],
            data_notes=["Tệp không khai báo cột chi phí và không có đơn vị tiền tệ."],
        )

        xlsx_bytes, _, sheet_names = export_analytics_to_xlsx(
            payload=payload,
            dataframe=None,
            include_raw_data=True,
        )
        # Không có DataFrame -> tự bỏ qua sheet Du_Lieu_Goc_Lam_Sach
        assert sheet_names == ["Tong_Quan_KPI", "Bang_Tong_Hop", "Du_Lieu_Bieu_Do"]

        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
        ws_overview = wb["Tong_Quan_KPI"]
        all_overview_text = " ".join(
            str(cell.value) for row in ws_overview.iter_rows() for cell in row if cell.value is not None
        )
        assert "VNĐ" not in all_overview_text
        assert "Chưa khai báo trong tệp gốc" in all_overview_text
        assert "Tệp không khai báo cột chi phí" in all_overview_text

        ws_sum = wb["Bang_Tong_Hop"]
        headers = [ws_sum.cell(row=4, column=c).value for c in range(1, 4)]
        assert all("VNĐ" not in str(h or "") for h in headers)
        # 60.0% phải được lưu là 0.6 với định dạng 0.0%
        pct_cell = ws_sum.cell(row=5, column=3)
        assert abs(pct_cell.value - 0.6) < 1e-6
        assert pct_cell.number_format == "0.0%"

        # Pie chart chỉ có 1 series
        ws_charts = wb["Du_Lieu_Bieu_Do"]
        assert len(ws_charts._charts) == 1

    def test_formula_injection_payload_is_escaped_in_workbook(self):
        payload = AnalyticsPayload(
            dataset_id="ds-sec-1",
            file_name="=CMD|' /C calc'!A0.xlsx",
            row_count=2,
            currency_unit="",
            dataset_domain="general",
            primary_metric_label="Giá trị",
            kpis=[KPIMetric(label="+Tổng", value=10.0, formatted_value="10")],
            charts=[],
            summary_table_title="Bảng an toàn",
            summary_table_columns=[
                {"key": "name", "label": "Tên mục", "fmt": "text"},
                {"key": "revenue", "label": "Giá trị", "fmt": "metric"},
            ],
            summary_table=[
                {"name": "=SUM(1,2)", "revenue": 4},
                {"name": "@cmd\x00test", "revenue": 6},
            ],
        )

        xlsx_bytes, filename, _ = export_analytics_to_xlsx(
            payload=payload,
            query="=1+1",
            narrative="Ghi chú\x0bđặc biệt",
        )
        assert filename.endswith(".xlsx")
        wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
        ws_sum = wb["Bang_Tong_Hop"]
        assert ws_sum["A5"].value == "'=SUM(1,2)"
        assert ws_sum["A6"].value == "'@cmdtest"


class TestAnalyticsExportAPI:
    """Kiểm thử API endpoint POST /api/v1/analytics/export/xlsx."""

    def test_export_endpoint_with_and_without_raw_data(self):
        client = TestClient(app)
        session_id = "sess-api-export-1"
        xlsx_input = _make_sample_revenue_xlsx()

        # 1. Upload dataset vào phiên
        up_resp = client.post(
            "/api/v1/analytics/upload",
            data={"session_id": session_id},
            files={
                "file": (
                    "doanh_thu_q1.xlsx",
                    xlsx_input,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert up_resp.status_code == 200
        dataset_id = up_resp.json()["dataset_id"]

        # 2. Gọi phân tích lấy payload
        analyze_resp = client.post(
            "/api/v1/analytics/analyze",
            json={
                "session_id": session_id,
                "dataset_id": dataset_id,
                "query": "Tổng kết doanh thu theo từng tháng",
            },
        )
        assert analyze_resp.status_code == 200
        analyze_data = analyze_resp.json()

        # 3. Xuất Excel kèm raw data
        export_resp = client.post(
            "/api/v1/analytics/export/xlsx",
            json={
                "session_id": session_id,
                "dataset_id": dataset_id,
                "query": "Tổng kết doanh thu theo từng tháng",
                "narrative": analyze_data["answer"],
                "analytics": analyze_data["analytics"],
                "include_raw_data": True,
            },
        )
        assert export_resp.status_code == 200
        assert (
            export_resp.headers["content-type"]
            == "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )
        assert "attachment;" in export_resp.headers["content-disposition"]
        assert ".xlsx" in export_resp.headers["content-disposition"]

        wb = openpyxl.load_workbook(io.BytesIO(export_resp.content))
        assert "Tong_Quan_KPI" in wb.sheetnames
        assert "Du_Lieu_Goc_Lam_Sach" in wb.sheetnames
        assert wb["Tong_Quan_KPI"]["A1"].value == DEFAULT_REPORT_TITLE

        # 4. Xuất Excel không kèm raw data (và kiểm tra fallback session không tồn tại vẫn 200)
        export_no_raw = client.post(
            "/api/v1/analytics/export/xlsx",
            json={
                "session_id": "non-existent-session",
                "analytics": analyze_data["analytics"],
                "include_raw_data": False,
            },
        )
        assert export_no_raw.status_code == 200
        wb_no_raw = openpyxl.load_workbook(io.BytesIO(export_no_raw.content))
        assert "Du_Lieu_Goc_Lam_Sach" not in wb_no_raw.sheetnames

        # Dọn dẹp dataset khỏi phiên test
        client.delete(f"/api/v1/analytics/datasets/{session_id}/{dataset_id}")
