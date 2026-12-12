"""
tests_rag/test_revenue_analytics.py
Bộ kiểm thử tự động toàn diện cho phân hệ Phân tích Dữ liệu Doanh thu & Biểu đồ Trực quan:
1. Chuẩn hóa số tiền thông minh (VN vs Quốc tế, số âm kế toán).
2. Tự động quét header Excel có dòng tiêu đề phụ & loại bỏ dòng 'Tổng cộng' tránh cộng dồn x2.
3. Gom nhóm Top 7 + 'Khác' cho biểu đồ Cột/Tròn khi có nhiều danh mục.
4. Intent Router phân tách rạch ròi câu hỏi quy chế nội bộ vs phân tích doanh thu.
5. Kiểm thử API endpoints: /analytics/upload, /analytics/datasets, /analytics/analyze, /chat/stream (SSE analytics).
"""

from __future__ import annotations

import io
import json
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from core.exceptions import InvalidDatasetError
from server import app
from services.revenue_analytics import (
    RevenueAnalyticsService,
    parse_smart_dates,
    parse_smart_number,
)
from services.revenue_dataset_store import SessionDatasetStore


def _make_excel_with_banner_and_total() -> bytes:
    """Tạo file .xlsx thực tế có 2 dòng tiêu đề công ty ở trên cùng và 1 dòng 'Tổng cộng' ở cuối."""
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


def _make_many_products_csv(num_products: int = 12) -> bytes:
    """Tạo file CSV có 12 sản phẩm để kiểm thử cơ chế gom Top 7 + nhóm 'Khác'."""
    lines = ["Ngay;San pham;Khu vuc;Doanh thu"]
    for i in range(1, num_products + 1):
        rev = (num_products + 1 - i) * 1_000_000
        month = ((i - 1) % 3) + 1
        lines.append(f"2025-0{month}-15;SP_{i:02d};Mien Nam;{rev}")
    return ("\ufeff" + "\n".join(lines)).encode("utf-8")


class TestSmartNumberAndDateParsing:
    """Kiểm thử hàm chuẩn hóa số tiền Việt Nam vs Quốc tế và ngày tháng."""

    def test_vietnamese_thousands_and_currency(self):
        assert parse_smart_number("1.500.000") == 1_500_000.0
        assert parse_smart_number("1.500.000 đ") == 1_500_000.0
        assert parse_smart_number("2.350.000,50 VND") == 2_350_000.5
        assert parse_smart_number("(500.000)") == -500_000.0

    def test_international_decimal_and_thousands(self):
        assert parse_smart_number("1500.50") == 1500.5
        assert parse_smart_number("1,250,000.75") == 1_250_000.75
        assert parse_smart_number("$1,200.5") == 1200.5
        assert parse_smart_number("1500,5") == 1500.5

    def test_invalid_numbers_return_none(self):
        assert parse_smart_number("abc") is None
        assert parse_smart_number("-") is None
        assert parse_smart_number(None) is None

    def test_parse_smart_dates_mixed_formats(self):
        s = pd.Series(["05/01/2025", "2025-02-15", "Tháng 03/2025", "Q2/2025", 45658])
        parsed = parse_smart_dates(s)
        assert parsed.notna().all()
        assert parsed.iloc[0].month == 1 and parsed.iloc[0].day == 5
        assert parsed.iloc[1].month == 2 and parsed.iloc[1].day == 15
        assert parsed.iloc[2].month == 3 and parsed.iloc[2].year == 2025
        assert parsed.iloc[3].month == 4 and parsed.iloc[3].year == 2025


class TestRevenueAnalyticsEngine:
    """Kiểm thử nạp Excel/CSV, lọc dòng tổng, gom Top 7 + Khác và Intent Router."""

    def test_excel_auto_header_and_exclude_total_row(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        xlsx_bytes = _make_excel_with_banner_and_total()

        profile = service.load_and_profile(
            session_id="sess-xlsx-1",
            file_name="bao_cao_doanh_thu_q1.xlsx",
            file_bytes=xlsx_bytes,
        )

        # Phải lọc đúng 1 dòng 'Tổng cộng' để tổng doanh thu = 16 triệu (không phải 32 triệu!)
        assert profile.row_count == 5
        assert profile.excluded_summary_rows == 1
        assert profile.total_revenue == 16_000_000.0
        assert profile.sheet_name == "DoanhThu_Q1"
        assert profile.column_mapping.revenue_col == "Doanh thu"
        assert profile.column_mapping.date_col == "Ngày"
        assert "Sản phẩm" in profile.column_mapping.category_cols

        # Phân tích và kiểm tra sinh đủ 3 loại biểu đồ (line, bar, pie)
        payload, citations = service.analyze_query(
            session_id="sess-xlsx-1",
            query="Tổng kết doanh thu và vẽ biểu đồ theo tháng và sản phẩm",
            dataset_id=profile.dataset_id,
        )
        chart_types = {c.chart_type for c in payload.charts}
        assert {"line", "bar", "pie"}.issubset(chart_types)
        assert payload.kpis[0].value == 16_000_000.0
        assert len(citations) == 1
        assert citations[0].source == "bao_cao_doanh_thu_q1.xlsx"

    def test_top_7_plus_others_grouping(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        csv_bytes = _make_many_products_csv(num_products=12)

        profile = service.load_and_profile(
            session_id="sess-csv-top7",
            file_name="doanh_thu_12_sp.csv",
            file_bytes=csv_bytes,
        )
        assert profile.row_count == 12
        # Tổng 12+11+...+1 = 78 triệu
        assert profile.total_revenue == 78_000_000.0

        payload, _ = service.analyze_query(
            session_id="sess-csv-top7",
            query="Phân tích cơ cấu doanh thu theo sản phẩm (biểu đồ cột và tròn)",
            dataset_id=profile.dataset_id,
        )
        bar_charts = [c for c in payload.charts if c.chart_type == "bar"]
        assert bar_charts, "Phải sinh biểu đồ cột cho sản phẩm"
        bar_data = bar_charts[0].data
        # Top 7 + 1 nhóm 'Khác (5 mục)' = 8 phần tử
        assert len(bar_data) == 8
        assert "Khác" in str(bar_data[-1]["name"])
        assert sum(float(item["revenue"]) for item in bar_data) == 78_000_000.0

    def test_intent_router_distinguishes_policy_vs_revenue(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        profile = service.load_and_profile(
            session_id="sess-router",
            file_name="doanh_thu.xlsx",
            file_bytes=_make_excel_with_banner_and_total(),
        )

        # Câu hỏi quy chế / tổ chức nội bộ -> PHẢI trả None để đi về CleanRAGCore
        assert service.should_route_to_analytics(
            session_id="sess-router",
            query="Điều 26 quy chế nội bộ quy định gì?",
            dataset_id=profile.dataset_id,
        ) is None

        assert service.should_route_to_analytics(
            session_id="sess-router",
            query="Chính sách làm việc từ xa WFH của công ty như thế nào?",
            dataset_id=profile.dataset_id,
        ) is None

        assert service.should_route_to_analytics(
            session_id="sess-router",
            query="Cơ cấu tổ chức công ty gồm những gì?",
            dataset_id=profile.dataset_id,
        ) is None

        assert service.should_route_to_analytics(
            session_id="sess-router",
            query="Ban kiểm soát có nhiệm vụ gì?",
            dataset_id=profile.dataset_id,
        ) is None

        # Câu hỏi phân tích doanh thu -> PHẢI định tuyến vào RevenueAnalyticsService
        routed = service.should_route_to_analytics(
            session_id="sess-router",
            query="Tổng kết doanh thu theo tháng và vẽ biểu đồ",
            dataset_id=profile.dataset_id,
        )
        assert routed is not None
        assert routed.profile.dataset_id == profile.dataset_id

        # Câu hỏi nối tiếp ngắn ngay sau lượt analytics -> vẫn đi về RevenueAnalyticsService
        from services.memory import ChatMessage
        prior_history = [
            ChatMessage(role="user", content="Tổng kết doanh thu"),
            ChatMessage(role="assistant", content="Báo cáo...", analytics={"dataset_id": profile.dataset_id}),
        ]
        followup = service.should_route_to_analytics(
            session_id="sess-router",
            query="Còn quý 2 thì sao?",
            dataset_id=profile.dataset_id,
            history=prior_history,
        )
        assert followup is not None

    def test_top_10_months_all_time_ranking_and_year_granularity(self):
        """Kiểm thử 'Top 10 tháng cao nhất toàn kỳ' trên 30 tháng: phải xếp giảm dần toàn kỳ, không cắt 10 tháng đầu."""
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)

        # Tạo dữ liệu 30 tháng từ T01/2015 đến T06/2017 với đỉnh cao nhất nằm rải rác (T03/2015, T04/2017, T03/2017...)
        rows = ["Order Date,Category,Sales,Profit"]
        peaks = {
            (2015, 3): 9500.0,
            (2017, 4): 8900.0,
            (2017, 3): 8400.0,
            (2016, 3): 7800.0,
        }
        year, month = 2015, 1
        for i in range(30):
            sales = peaks.get((year, month), 1000.0 + i * 50.0)
            profit = sales * 2.63  # Cố tình tạo Profit / Sales = 263% giống ecommerce_sales_data.xlsx
            rows.append(f"{year}-{month:02d}-15,Electronics,{sales},{profit}")
            month += 1
            if month > 12:
                month = 1
                year += 1

        csv_bytes = "\n".join(rows).encode("utf-8")
        profile = service.load_and_profile(
            session_id="sess-30m",
            file_name="ecommerce_sales_data.csv",
            file_bytes=csv_bytes,
        )

        # Không tự gắn VNĐ cho dữ liệu tiếng Anh không khai báo đơn vị tiền tệ
        assert profile.currency_unit == ""
        assert "VNĐ" not in profile.formatted_total_revenue

        payload, _ = service.analyze_query(
            session_id="sess-30m",
            query="Lấy cho tôi Top 10 tháng cao nhất toàn kỳ",
            dataset_id=profile.dataset_id,
        )

        # Kiểm tra bảng tóm tắt có đúng 10 tháng xếp GIẢM DẦN theo doanh thu thực tế toàn kỳ
        assert len(payload.summary_table) == 10
        assert payload.summary_table[0]["period"] == "T03/2015"
        assert payload.summary_table[1]["period"] == "T04/2017"
        assert payload.summary_table[2]["period"] == "T03/2017"
        assert payload.summary_table[3]["period"] == "T03/2016"
        revs = [float(r["revenue"]) for r in payload.summary_table]
        assert revs == sorted(revs, reverse=True)
        assert payload.summary_table_title and "Top 10 Tháng" in payload.summary_table_title

        # Kiểm tra biểu đồ đầu tiên là biểu đồ cột xếp hạng Top 10
        assert payload.charts[0].id == "revenue_time_ranked"
        assert payload.charts[0].chart_type == "bar"

        # Kiểm tra KPI lợi nhuận KHÔNG ghi nhầm "Biên lợi nhuận: 263.0%"
        profit_kpis = [k for k in payload.kpis if k.label == "Tổng lợi nhuận"]
        assert profit_kpis
        assert "Biên lợi nhuận" not in (profit_kpis[0].subtext or "")
        assert "Tỷ lệ Profit / Sales: 263.0%" in (profit_kpis[0].subtext or "")

        # Kiểm tra Markdown fallback không tự gắn VNĐ và có tiêu đề bảng rõ ràng
        md = service._build_deterministic_markdown(payload)
        assert "VNĐ" not in md
        assert "Top 10 Tháng" in md

        # Kiểm tra gom nhóm theo Năm ('theo năm')
        year_payload, _ = service.analyze_query(
            session_id="sess-30m",
            query="Tổng kết doanh thu theo năm",
            dataset_id=profile.dataset_id,
        )
        year_periods = [r["period"] for r in year_payload.summary_table]
        assert {"2015", "2016", "2017"}.issubset(set(year_periods))

    def test_invalid_file_raises_domain_error(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        with pytest.raises(InvalidDatasetError):
            service.load_and_profile(
                session_id="sess-bad",
                file_name="notes.txt",
                file_bytes=b"plain text",
            )


class TestRevenueAnalyticsAPI:
    """Kiểm thử tích hợp API upload, stream SSE analytics, sync analyze và dọn session."""

    def test_upload_and_stream_analytics_sse(self):
        client = TestClient(app)
        session_id = "test-api-analytics-sse"
        xlsx_bytes = _make_excel_with_banner_and_total()

        # 1. Upload file Excel
        upload_resp = client.post(
            "/api/v1/analytics/upload",
            data={"session_id": session_id},
            files={
                "file": (
                    "doanh_thu_q1.xlsx",
                    xlsx_bytes,
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert upload_resp.status_code == 200
        profile = upload_resp.json()
        assert profile["total_revenue"] == 16_000_000.0
        dataset_id = profile["dataset_id"]

        # 2. Kiểm tra danh sách dataset trong phiên
        list_resp = client.get(f"/api/v1/analytics/datasets/{session_id}")
        assert list_resp.status_code == 200
        assert len(list_resp.json()) >= 1

        # 3. Gọi /api/v1/chat/stream kèm dataset_id và xác nhận SSE phát event 'analytics'
        with client.stream(
            "POST",
            "/api/v1/chat/stream",
            json={
                "session_id": session_id,
                "query": "Tổng kết doanh thu và xuất biểu đồ trực quan",
                "dataset_id": dataset_id,
            },
        ) as resp:
            assert resp.status_code == 200
            raw_sse = "".join(resp.iter_text())

        assert "event: analytics" in raw_sse
        assert "event: token" in raw_sse
        assert "event: citations" in raw_sse
        assert "event: done" in raw_sse

        # 4. Gọi endpoint đồng bộ /api/v1/analytics/analyze
        sync_resp = client.post(
            "/api/v1/analytics/analyze",
            json={
                "session_id": session_id,
                "dataset_id": dataset_id,
                "query": "So sánh doanh thu theo sản phẩm",
            },
        )
        assert sync_resp.status_code == 200
        sync_data = sync_resp.json()
        assert len(sync_data["analytics"]["kpis"]) >= 2
        assert len(sync_data["analytics"]["charts"]) >= 2

        # 5. Xóa session phải tự dọn luôn dataset đính kèm
        del_resp = client.delete(f"/api/v1/sessions/{session_id}")
        assert del_resp.status_code == 200
        after_list = client.get(f"/api/v1/analytics/datasets/{session_id}")
        assert after_list.status_code == 200
        assert after_list.json() == []


def _make_payroll_excel_uncached_formulas() -> tuple[bytes, float, float]:
    """
    Tạo tệp .xlsx Bảng lương 12 NV, 6 phòng ban bằng openpyxl với công thức (=ROUND, =SUMIF, =SUM)
    chưa có giá trị cache (cached_val = None).
    Trả về: (xlsx_bytes, expected_total_gross, expected_total_net)
    """
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Bang_Luong_Chi_Tiet"

    ws.append(["CÔNG TY CỔ PHẦN CÔNG NGHỆ - BẢNG THANH TOÁN TIỀN LƯƠNG THÁNG 03/2025"])
    ws.append(["Đơn vị tính: VNĐ"])
    ws.append([
        "Mã NV", "Họ và tên", "Phòng ban", "Lương cơ bản", "Ngày công chuẩn",
        "Ngày công thực tế", "Phụ cấp chức vụ", "Phụ cấp ăn trưa & đi lại",
        "Giờ tăng ca", "Lương theo ngày công", "Tiền tăng ca (OT)",
        "Thưởng KPI", "Tổng thu nhập (Gross)", "BHXH (10.5%)", "Thực lãnh (Net)",
    ])

    employees = [
        ("NV001", "Nguyễn Minh Khang", "Kỹ thuật", 28_000_000, 22, 22, 4_000_000, 1_500_000, 12, 3_500_000),
        ("NV003", "Lê Hoàng Nam", "Kỹ thuật", 25_000_000, 22, 22, 2_500_000, 1_500_000, 10, 3_000_000),
        ("NV008", "Hoàng Gia Huy", "Kinh doanh", 20_000_000, 22, 22, 2_000_000, 1_200_000, 6, 8_000_000),
        ("NV006", "Đặng Thu Hà", "Kỹ thuật", 22_000_000, 22, 22, 2_000_000, 1_500_000, 8, 2_500_000),
        ("NV011", "Lý Mai Phương", "Tài chính - Kế toán", 17_500_000, 22, 22, 1_500_000, 1_200_000, 4, 2_500_000),
        ("NV002", "Trần Bảo Anh", "Thiết kế", 18_000_000, 22, 21, 1_500_000, 1_200_000, 0, 2_000_000),
        ("NV004", "Phạm Minh Tuấn", "Kinh doanh", 14_000_000, 22, 22, 1_000_000, 1_200_000, 0, 6_000_000),
        ("NV005", "Vũ Ngọc Lan", "Kinh doanh", 10_000_000, 22, 20, 0, 1_200_000, 0, 1_500_000),
        ("NV007", "Bùi Quốc Bảo", "Nhân sự", 17_000_000, 22, 22, 1_000_000, 1_200_000, 0, 2_000_000),
        ("NV009", "Đỗ Hải Yến", "Nhân sự", 15_500_000, 22, 22, 1_000_000, 1_200_000, 0, 2_000_000),
        ("NV010", "Ngô Đức Thắng", "Vận hành", 8_000_000, 22, 22, 0, 1_200_000, 0, 800_000),
        ("NV012", "Trịnh Thanh Tâm", "Vận hành", 7_000_000, 22, 21, 0, 1_200_000, 0, 500_000),
    ]

    expected_gross = 0.0
    expected_net = 0.0

    from services.excel_formula_evaluator import _excel_round

    for idx, emp in enumerate(employees, start=4):
        code, name, dept, base, std_d, act_d, pos_allow, lunch_allow, ot_h, kpi = emp
        ws.append([
            code, name, dept, base, std_d, act_d, pos_allow, lunch_allow, ot_h,
            f"=ROUND(D{idx}/E{idx}*F{idx},0)",
            f"=ROUND(D{idx}/E{idx}/8*1.5*I{idx},0)",
            kpi,
            f"=J{idx}+G{idx}+H{idx}+K{idx}+L{idx}",
            f"=ROUND(D{idx}*10.5%,0)",
            f"=M{idx}-N{idx}",
        ])
        sal_by_day = _excel_round(base / std_d * act_d, 0)
        ot_pay = _excel_round(base / std_d / 8 * 1.5 * ot_h, 0)
        gross = sal_by_day + pos_allow + lunch_allow + ot_pay + kpi
        bhxh = _excel_round(base * 0.105, 0)
        net = gross - bhxh
        expected_gross += gross
        expected_net += net

    # Thêm dòng Tổng cộng dùng công thức =SUM(...) để kiểm thử lọc dòng tổng sau khi tính công thức
    ws.append([
        "Tổng cộng", None, None, "=SUM(D4:D15)", None, None, "=SUM(G4:G15)",
        "=SUM(H4:H15)", "=SUM(I4:I15)", "=SUM(J4:J15)", "=SUM(K4:K15)",
        "=SUM(L4:L15)", "=SUM(M4:M15)", "=SUM(N4:N15)", "=SUM(O4:O15)",
    ])

    # Sheet 2 dùng =SUMIF(...) liên sheet
    ws2 = wb.create_sheet("Tong_Hop_Phong_Ban")
    ws2.append(["BẢNG TỔNG HỢP THEO PHÒNG BAN"])
    ws2.append(["Phòng ban", "Tổng Gross", "Tổng Net"])
    for r_i, dept in enumerate(["Kỹ thuật", "Kinh doanh", "Nhân sự", "Tài chính - Kế toán", "Thiết kế", "Vận hành"], start=3):
        ws2.append([
            dept,
            f"=SUMIF(Bang_Luong_Chi_Tiet!$C$4:$C$15, A{r_i}, Bang_Luong_Chi_Tiet!$M$4:$M$15)",
            f"=SUMIF(Bang_Luong_Chi_Tiet!$C$4:$C$15, A{r_i}, Bang_Luong_Chi_Tiet!$O$4:$O$15)",
        ])

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue(), expected_gross, expected_net


class TestExcelFormulaAndPayrollAnalytics:
    """Kiểm thử tính công thức Excel chưa cache và phân tích đa miền Bảng lương (Gross/Net)."""

    def test_payroll_excel_uncached_formulas_and_domain_detection(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        xlsx_bytes, expected_gross, expected_net = _make_payroll_excel_uncached_formulas()

        profile = service.load_and_profile(
            session_id="sess-payroll",
            file_name="bang_luong_thang_03.xlsx",
            file_bytes=xlsx_bytes,
        )

        # 1. Phải tính lại các ô công thức chưa cache và chọn sheet chi tiết
        assert profile.evaluated_formula_cells > 0
        assert profile.sheet_name == "Bang_Luong_Chi_Tiet"
        assert profile.row_count == 12
        assert profile.excluded_summary_rows == 1

        # 2. Phải nhận diện đúng miền payroll, không gán nhầm 'Phụ cấp ăn trưa & đi lại' thành Lợi nhuận
        assert profile.dataset_domain == "payroll"
        assert profile.column_mapping.profit_col is None
        assert profile.column_mapping.revenue_col == "Tổng thu nhập (Gross)"
        assert profile.column_mapping.net_col == "Thực lãnh (Net)"
        assert profile.currency_unit == "VNĐ"
        assert profile.total_revenue == expected_gross

        # 3. Câu hỏi 1: Top 5 Mã NV -> phải xếp theo Gross (NV001, NV003, NV008, NV006, NV011), KHÔNG theo Lương cơ bản
        q1_payload, _ = service.analyze_query(
            session_id="sess-payroll",
            query="Top 5 Mã NV có thu nhập cao nhất",
            dataset_id=profile.dataset_id,
        )
        assert len(q1_payload.summary_table) == 5
        top5_names = [str(r["name"]) for r in q1_payload.summary_table]
        assert top5_names[0].startswith("NV001")
        assert top5_names[1].startswith("NV003")
        assert top5_names[2].startswith("NV008")  # Gross NV008 > NV006 dù Lương cơ bản thấp hơn
        assert top5_names[3].startswith("NV006")
        assert top5_names[4].startswith("NV011")  # NV011 thắng NV002 ở Gross
        md1 = service._build_deterministic_markdown(q1_payload)
        assert "Doanh thu" not in md1
        assert "Lợi nhuận" not in md1
        assert "Biên lợi nhuận" not in md1

        # 4. Câu hỏi 2: Tổng kết toàn bộ quỹ lương theo Phòng ban -> tổng phải bằng Gross (không phải 202M Base)
        q2_payload, _ = service.analyze_query(
            session_id="sess-payroll",
            query="Tổng kết toàn bộ quỹ lương theo phòng ban",
            dataset_id=profile.dataset_id,
        )
        assert q2_payload.kpis[0].value == expected_gross
        dept_rows = {r["name"]: r for r in q2_payload.summary_table}
        assert dept_rows["Tài chính - Kế toán"]["revenue"] > dept_rows["Thiết kế"]["revenue"]
        assert abs(sum(r["revenue"] for r in q2_payload.summary_table) - expected_gross) < 1.0

        # 5. Câu hỏi 3: Tổng thu nhập Gross, tổng thực lãnh Net và vẽ biểu đồ -> có đủ KPI Gross/Net + biểu đồ đa chuỗi
        q3_payload, _ = service.analyze_query(
            session_id="sess-payroll",
            query="Tính tổng thu nhập Gross, tổng thực lãnh Net và vẽ biểu đồ theo phòng ban",
            dataset_id=profile.dataset_id,
        )
        kpi_values = {k.label: k.value for k in q3_payload.kpis}
        assert any("Gross" in lbl and val == expected_gross for lbl, val in kpi_values.items())
        assert any("Net" in lbl and val == expected_net for lbl, val in kpi_values.items())

        multi_bar = next((c for c in q3_payload.charts if c.chart_type == "bar" and len(c.series) == 2), None)
        assert multi_bar is not None, "Phải sinh biểu đồ cột nhóm đa chuỗi (Gross & Net)"
        assert "Gross" in multi_bar.series[0].label
        assert "Net" in multi_bar.series[1].label
        assert "metric_1" in multi_bar.data[0]
        md3 = service._build_deterministic_markdown(q3_payload)
        assert "Thực lãnh (Net)" in md3

    def test_sumif_cross_sheet_formula_evaluation(self):
        """Kiểm thử trực tiếp sheet Tong_Hop_Phong_Ban dùng =SUMIF liên sheet được tính chính xác."""
        from services.excel_formula_evaluator import load_excel_sheets_with_formulas

        xlsx_bytes, expected_gross, expected_net = _make_payroll_excel_uncached_formulas()
        sheet_dfs, sheet_names, evaluated_count = load_excel_sheets_with_formulas(xlsx_bytes)
        assert evaluated_count > 0
        assert "Tong_Hop_Phong_Ban" in sheet_names

        summary_df = sheet_dfs["Tong_Hop_Phong_Ban"]
        # Row 0: banner, Row 1: header, Rows 2..7: 6 phòng ban
        dept_gross_sum = sum(float(summary_df.iloc[r, 1]) for r in range(2, 8))
        dept_net_sum = sum(float(summary_df.iloc[r, 2]) for r in range(2, 8))
        assert dept_gross_sum == expected_gross
        assert dept_net_sum == expected_net


def _make_ecommerce_daily_dataset() -> tuple[bytes, int, float, float, float, float]:
    """
    Tạo dữ liệu mô phỏng ecommerce_sales_data.xlsx từ 01/01/2013 đến 19/11/2017 (năm 2017 có 323 ngày),
    có cột: Date, Sales, Profit, Clicks, Views, Product Price, Competitor Price, Promotion Intensity, Weekday (0..6).
    """
    dates = pd.date_range("2013-01-01", "2017-11-19", freq="D")
    rows = []
    total_sales = 0.0
    total_profit = 0.0
    total_clicks = 0.0
    total_views = 0.0

    # Các ngày Sales = 0 cố định: 20 ngày, trong đó 18 ngày có Clicks > 0 & Views > 0, 1 ngày chỉ Clicks > 0, 1 ngày cả hai = 0
    zero_dates = set(dates[10:30])
    only_clicks_date = dates[28]
    no_traffic_date = dates[29]

    # Top 5 ngày có Sales cao nhất nằm rải rác ở 2016 và 2017 (không trùng ngày có Promotion Intensity cao nhất ở 2013)
    peak_sales = {
        pd.Timestamp("2017-03-04"): 287.0,
        pd.Timestamp("2016-03-12"): 282.0,
        pd.Timestamp("2017-03-15"): 277.0,
        pd.Timestamp("2017-03-17"): 276.0,
        pd.Timestamp("2017-03-29"): 276.0,
    }
    high_promo_date = pd.Timestamp("2013-12-28")

    for idx, dt in enumerate(dates):
        weekday = dt.weekday()  # 0..6
        if dt in zero_dates:
            sales = 0.0
            profit = 0.0
            if dt == no_traffic_date:
                clicks, views = 0.0, 0.0
            elif dt == only_clicks_date:
                clicks, views = 500.0, 0.0
            else:
                clicks, views = 8000.0, 40000.0
        elif dt in peak_sales:
            sales = peak_sales[dt]
            profit = round(sales * 2.5, 2)
            clicks, views = 15000.0, 80000.0
        else:
            # Làm cho năm 2016 cao nhất và Weekday = 6 có trung bình Sales cao nhất
            year_boost = 35.0 if dt.year == 2016 else 0.0
            wd_boost = 45.0 if weekday == 6 else (idx % 10) * 3.0
            sales = round(80.0 + year_boost + wd_boost, 2)
            profit = round(sales * 2.6, 2)
            clicks = float(9000 + (idx % 20) * 100)
            views = float(50000 + (idx % 25) * 500)

        promo = 0.38 if dt == high_promo_date else 0.01
        prod_price = round(120.0 + (idx % 15), 2)
        comp_price = round(115.0 + (idx % 12), 2)

        total_sales += sales
        total_profit += profit
        total_clicks += clicks
        total_views += views

        rows.append({
            "Date": dt.strftime("%Y-%m-%d"),
            "Sales": sales,
            "Profit": profit,
            "Clicks": clicks,
            "Views": views,
            "Product Price": prod_price,
            "Competitor Price": comp_price,
            "Promotion Intensity": promo,
            "Weekday": weekday,
        })

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(rows).to_excel(writer, index=False, sheet_name="EcommerceData")
    return buf.getvalue(), len(dates), round(total_sales, 2), round(total_profit, 2), round(total_clicks, 2), round(total_views, 2)


class TestEcommerceAnalyticsBugFixes:
    """Kiểm thử hồi quy 5 câu hỏi thực tế trên bộ dữ liệu ecommerce_sales_data."""

    def test_five_ecommerce_queries_end_to_end(self):
        store = SessionDatasetStore()
        service = RevenueAnalyticsService(store=store)
        xlsx_bytes, total_days, exp_sales, exp_profit, exp_clicks, exp_views = _make_ecommerce_daily_dataset()

        profile = service.load_and_profile(
            session_id="sess-ecom-5q",
            file_name="ecommerce_sales_data.xlsx",
            file_bytes=xlsx_bytes,
        )

        # Weekday phải được nhận diện là cột phân loại, KHÔNG nằm trong numeric_cols
        assert profile.row_count == total_days
        assert "Weekday" in profile.column_mapping.category_cols
        assert "Weekday" not in profile.column_mapping.numeric_cols
        assert profile.currency_unit == ""

        # Câu 1: Hỏi toàn bộ 2013-2017 cho Sales, Profit, Clicks, Views -> KHÔNG thu hẹp về 2013, đủ 4 KPI
        q1, _ = service.analyze_query(
            session_id="sess-ecom-5q",
            query="Tổng hợp Sales, Profit, Clicks, Views toàn bộ từ năm 2013 đến 2017",
            dataset_id=profile.dataset_id,
        )
        assert q1.row_count == total_days
        q1_kpi_map = {k.label: k.value for k in q1.kpis}
        assert q1_kpi_map["Tổng Sales"] == exp_sales
        assert q1_kpi_map["Tổng Profit"] == exp_profit
        assert q1_kpi_map["Tổng Clicks"] == exp_clicks
        assert q1_kpi_map["Tổng Views"] == exp_views
        assert any("/ngày" in (k.subtext or "") for k in q1.kpis)

        # Câu 2: So sánh Sales và Profit từng năm 2013-2017 -> đủ 5 năm (KHÔNG thu hẹp về 2017), cảnh báo 2017 chưa đủ 365 ngày
        q2, _ = service.analyze_query(
            session_id="sess-ecom-5q",
            query="So sánh Sales và Profit từng năm 2013-2017, năm nào cao nhất và năm 2017 có đủ năm không?",
            dataset_id=profile.dataset_id,
        )
        assert q2.row_count == total_days
        years_in_table = [r["period"] for r in q2.summary_table]
        assert set(years_in_table) == {"2013", "2014", "2015", "2016", "2017"}
        assert q2.summary_table[0]["period"] == "2016"  # Năm cao nhất
        assert "metric_1" in q2.summary_table[0]  # Có cả Profit
        assert any("2017" in n and "365 ngày" in n for n in q2.data_notes)

        # Câu 3: Đếm chính xác số ngày Sales = 0 và ngày có Clicks > 0, Views > 0
        q3, _ = service.analyze_query(
            session_id="sess-ecom-5q",
            query="Có bao nhiêu ngày Sales = 0? Trong các ngày đó có bao nhiêu ngày vẫn có Clicks và Views?",
            dataset_id=profile.dataset_id,
        )
        q3_kpis = {k.label: k.value for k in q3.kpis}
        assert q3_kpis["Số ngày Sales = 0"] == 20.0
        assert q3_kpis["Có cả Clicks > 0 & Views > 0"] == 18.0
        assert q3_kpis["Có Clicks > 0"] == 19.0
        assert q3_kpis["Có Views > 0"] == 18.0
        assert len(q3.summary_table) == 20
        assert all(r["revenue"] == 0.0 for r in q3.summary_table)

        # Câu 4: Top 5 ngày Sales cao nhất kèm Profit, Product Price, Competitor Price, Promotion Intensity
        q4, _ = service.analyze_query(
            session_id="sess-ecom-5q",
            query="Liệt kê Top 5 ngày có Sales cao nhất kèm Profit, Product Price, Competitor Price, Promotion Intensity",
            dataset_id=profile.dataset_id,
        )
        assert len(q4.summary_table) == 5
        assert q4.summary_table[0]["period"] == "04/03/2017"
        assert q4.summary_table[0]["revenue"] == 287.0
        assert q4.summary_table[1]["period"] == "12/03/2016"
        assert q4.summary_table[1]["revenue"] == 282.0
        assert "metric_1" in q4.summary_table[0]  # Profit
        assert "metric_2" in q4.summary_table[0]  # Product Price
        assert "metric_3" in q4.summary_table[0]  # Competitor Price
        assert "metric_4" in q4.summary_table[0]  # Promotion Intensity
        md4 = service._build_deterministic_markdown(q4)
        assert "04/03/2017" in md4 and "Product Price" in md4 and "Promotion Intensity" in md4

        # Câu 5: Weekday nào có trung bình Sales cao nhất + hỏi thêm quốc gia & danh mục sản phẩm
        q5, _ = service.analyze_query(
            session_id="sess-ecom-5q",
            query="Weekday nào có trung bình Sales cao nhất? Ngoài ra quốc gia và danh mục sản phẩm nào bán tốt nhất?",
            dataset_id=profile.dataset_id,
        )
        assert q5.summary_table[0]["name"] == "6"
        # Không được tính tỷ lệ vô lý hay gọi giao dịch/dòng cho Weekday
        for kpi in q5.kpis:
            assert "Weekday" not in (kpi.subtext or "") or "Trung bình" in (kpi.subtext or "") or "6" in kpi.formatted_value
            assert "Biên lợi nhuận" not in (kpi.subtext or "")
            assert "giao dịch" not in (kpi.subtext or "")
        assert any("Quốc gia" in n and "Danh mục sản phẩm" in n for n in q5.data_notes)
        md5 = service._build_deterministic_markdown(q5)
        assert "Đính chính cột không tồn tại" in md5


class TestMergedHeaderGroupedPayrollFixes:
    """Kiểm thử bảng lương tiêu đề gộp 2 tầng, nhóm bộ phận =SUM(...) và dòng ghi chú cuối bảng."""

    @staticmethod
    def _build_grouped_payroll_workbook() -> bytes:
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Bảng lương nhân viên"

        ws["A1"] = "BẢNG QUẢN LÝ LƯƠNG "
        ws["G2"] = 1.0
        ws["I2"] = 2025.0

        row4 = [
            "STT", "HỌ VÀ TÊN", "CHỨC VỤ", "LƯƠNG CƠ BẢN",
            "NGÀY CÔNG THỰC TẾ", "LƯƠNG THỰC TẾ ", "PHỤ CẤP", None, None,
            "TỔNG LƯƠNG", "CÁC KHOẢN TRỪ ", None, None, "NHẬN",
        ]
        for idx, val in enumerate(row4, start=1):
            ws.cell(row=4, column=idx, value=val)

        row5 = [
            None, None, None, None, None, None,
            "PHỤ CẤP ĂN TRƯA", "PHỤ CẤP ĐIỆN THOẠI", "PHỤ CẤP TRÁCH NGHIỆM",
            None, "BHXH\n(8%)", "BHYT\n(1,5%)", "TỔNG", None,
        ]
        for idx, val in enumerate(row5, start=1):
            ws.cell(row=5, column=idx, value=val)

        for mr in [
            "A1:O1", "A2:C2", "A4:A5", "B4:B5", "C4:C5", "D4:D5",
            "E4:E5", "F4:F5", "G4:I4", "J4:J5", "K4:M4", "N4:N5", "O5:O6", "A20:C20",
        ]:
            ws.merge_cells(mr)

        ws.cell(row=6, column=2, value="BỘ PHẬN QUẢN LÝ")
        for col_idx, col_ltr in enumerate("DEFGHIJKLMN", start=4):
            ws.cell(row=6, column=col_idx, value=f"=SUM({col_ltr}7:{col_ltr}13)")

        mgmt_rows = [
            (1, "Nguyễn Hải Nam", "Giám Đốc", 59500000, 26, None, 1700000, 1000000, None, None, "=K7+L7"),
            (2, "Nguyễn Văn Huy", "Phó Giám Đốc", 29500000, 26, None, 1700000, 1000000, None, None, "=K8+L8"),
            (3, "Đào Bùi Lâm Huy", "Trưởng Phòng", 20880000, 26, None, None, 800000, "=D9*8%", "=D9*1.5%", "=K9+L9"),
            (4, "Đoàn Vũ Hồng Sơn", "Phó phòng", 17680000, 26, None, 500000, 500000, None, None, None),
            (5, "Nguyễn Văn A", "Kế toán trưởng", 12400000, 26, None, 500000, 300000, None, None, None),
            (6, "Nguyễn Văn B", "Kế toán trưởng", 12400000, 26, None, 500000, 300000, "=D12*8%", "=D12*1.5%", "=K12+L12"),
            (7, "Nguyễn Văn C", "Trợ lý giám đốc", 14560000, 26, None, None, None, "=D13*8%", "=D13*1.5%", "=K13+L13"),
        ]
        for offset, (stt, name, role, base, days, pc_at, pc_dt, pc_tn, bhxh, bhyt, tru_tong) in enumerate(mgmt_rows):
            r = 7 + offset
            ws.cell(row=r, column=1, value=stt)
            ws.cell(row=r, column=2, value=name)
            ws.cell(row=r, column=3, value=role)
            ws.cell(row=r, column=4, value=base)
            ws.cell(row=r, column=5, value=days)
            ws.cell(row=r, column=6, value=f"=ROUND((D{r}/25)*E{r},-3)")
            ws.cell(row=r, column=7, value=pc_at)
            ws.cell(row=r, column=8, value=pc_dt)
            ws.cell(row=r, column=9, value=pc_tn)
            ws.cell(row=r, column=10, value=f"=ROUND(F{r}+H{r}+I{r},0)")
            ws.cell(row=r, column=11, value=bhxh)
            ws.cell(row=r, column=12, value=bhyt)
            ws.cell(row=r, column=13, value=tru_tong)
            ws.cell(row=r, column=14, value=f"=J{r}-M{r}")

        ws.cell(row=14, column=2, value="BỘ PHẬN NHÂN SỰ")
        for col_idx, col_ltr in enumerate("DEFGHIJKLMN", start=4):
            ws.cell(row=14, column=col_idx, value=f"=SUM({col_ltr}15:{col_ltr}19)")

        hr_rows = [
            (1, "Nguyễn Văn D", "Nhân viên", 6880000, 26, 620000),
            (2, "Nguyễn Văn E", "Nhân viên", 6880000, 26, 270000),
            (3, "Nguyễn Văn F", "Nhân viên", 6880000, 26, 270000),
            (4, "Nguyễn N", "Nhân viên", 6880000, 26, 330000),
            (5, "Nguyễn Văn G", "Nhân viên", 6880000, 26, 330000),
        ]
        for offset, (stt, name, role, base, days, pc_at) in enumerate(hr_rows):
            r = 15 + offset
            ws.cell(row=r, column=1, value=stt)
            ws.cell(row=r, column=2, value=name)
            ws.cell(row=r, column=3, value=role)
            ws.cell(row=r, column=4, value=base)
            ws.cell(row=r, column=5, value=days)
            ws.cell(row=r, column=6, value=f"=ROUND(D{r}/25*E{r},-3)")
            ws.cell(row=r, column=7, value=pc_at)
            ws.cell(row=r, column=10, value=f"=ROUND(F{r}+G{r}+I{r},0)")
            ws.cell(row=r, column=11, value=f"=D{r}*8%")
            ws.cell(row=r, column=12, value=f"=D{r}*1.5%")
            ws.cell(row=r, column=13, value=f"=K{r}+L{r}")
            ws.cell(row=r, column=14, value=f"=J{r}-M{r}")

        ws.cell(row=20, column=1, value="TỔNG")
        for col_idx, col_ltr in enumerate("DEFGHIJKLMN", start=4):
            ws.cell(row=20, column=col_idx, value=f"=SUM({col_ltr}6,{col_ltr}14)")

        ws.cell(row=22, column=2, value="Thành viên nhóm")
        for r, name in [(22, "Nguyễn Hải Nam"), (23, "Nguyễn Văn Huy"), (24, "Đào Bùi Lâm Huy"), (25, "Đoàn Vũ Hồng Sơn")]:
            ws.cell(row=r, column=3, value=name)

        buf = io.BytesIO()
        wb.save(buf)
        return buf.getvalue()

    def test_grouped_payroll_five_queries_exact_and_no_double_counting(self):
        service = RevenueAnalyticsService()
        raw_bytes = self._build_grouped_payroll_workbook()
        profile = service.load_and_profile(
            session_id="sess-grouped-payroll",
            file_name="[1OFFICE]_Mau_bang_luong.xlsx",
            file_bytes=raw_bytes,
        )
        record = service.store.get_dataset("sess-grouped-payroll", profile.dataset_id)
        df = record.dataframe

        assert profile.dataset_domain == "payroll"
        assert profile.row_count == 12
        assert "Bộ phận" in df.columns
        assert set(df["Bộ phận"].dropna().unique()) == {"BỘ PHẬN QUẢN LÝ", "BỘ PHẬN NHÂN SỰ"}
        assert "Chưa phân loại" not in set(df["CHỨC VỤ"].dropna().unique())
        assert "Nguyễn Hải Nam" not in set(df["CHỨC VỤ"].dropna().unique())

        assert df["LƯƠNG CƠ BẢN"].sum() == pytest.approx(201_320_000, abs=1)
        assert df["TỔNG LƯƠNG"].sum() == pytest.approx(219_991_000, abs=1)
        assert df["NHẬN"].sum() == pytest.approx(212_178_200, abs=1)
        assert df["Tổng phụ cấp"].sum() == pytest.approx(10_620_000, abs=1)
        ded_col = profile.column_mapping.deduction_col
        assert ded_col is not None
        assert df[ded_col].sum() == pytest.approx(7_812_800, abs=1)

        # Q1: Tất cả 4 chỉ số (Lương cơ bản, Tổng lương, Tổng các khoản trừ, Thực nhận) — không nhân 2
        q1, _ = service.analyze_query(
            session_id="sess-grouped-payroll",
            query="Thống kê lương cơ bản, tổng lương, tổng các khoản trừ và thực nhận của nhân viên",
            dataset_id=profile.dataset_id,
        )
        kpi_vals = [round(k.value) for k in q1.kpis]
        assert 201_320_000 in kpi_vals
        assert 219_991_000 in kpi_vals
        assert 7_812_800 in kpi_vals
        assert 212_178_200 in kpi_vals

        # Q2: So sánh 2 bộ phận & Tổng phụ cấp (10.620.000)
        q2, _ = service.analyze_query(
            session_id="sess-grouped-payroll",
            query="So sánh chi phí lương giữa BỘ PHẬN QUẢN LÝ và BỘ PHẬN NHÂN SỰ, và cho biết tổng phụ cấp",
            dataset_id=profile.dataset_id,
        )
        q2_kpi_vals = [round(k.value) for k in q2.kpis]
        assert 219_991_000 in q2_kpi_vals
        assert 10_620_000 in q2_kpi_vals
        dept_chart = next((c for c in q2.charts if c.chart_type == "bar"), None)
        assert dept_chart is not None
        dept_names = {row["name"] for row in dept_chart.data}
        assert dept_names == {"BỘ PHẬN QUẢN LÝ", "BỘ PHẬN NHÂN SỰ"}

        # Q3: Nhân sự có khoản trừ bằng 0 và thực nhận của họ (đúng 4 người thật, không có Dòng 1..)
        q3, _ = service.analyze_query(
            session_id="sess-grouped-payroll",
            query="Liệt kê nhân sự có khoản trừ bằng 0 và thực nhận của họ",
            dataset_id=profile.dataset_id,
        )
        assert round(q3.kpis[0].value) == 4
        zero_rows = {row["period"]: round(row["metric_1"]) for row in q3.summary_table}
        assert zero_rows == {
            "Nguyễn Hải Nam": 64_580_000,
            "Nguyễn Văn Huy": 33_380_000,
            "Đoàn Vũ Hồng Sơn": 19_387_000,
            "Nguyễn Văn A": 13_696_000,
        }

        # Q4: Top 3 người thực nhận cao nhất + so sánh Nguyễn Văn A vs Nguyễn Văn B
        q4, _ = service.analyze_query(
            session_id="sess-grouped-payroll",
            query="Top 3 người thực nhận cao nhất và so sánh Nguyễn Văn A với Nguyễn Văn B",
            dataset_id=profile.dataset_id,
        )
        top3_names = [row["name"] for row in q4.summary_table[:3]]
        assert top3_names == ["Nguyễn Hải Nam", "Nguyễn Văn Huy", "Đào Bùi Lâm Huy"]
        top3_vals = [round(row["revenue"]) for row in q4.summary_table[:3]]
        assert top3_vals == [64_580_000, 33_380_000, 20_531_400]
        assert any("Nguyễn Văn A" in n and "Nguyễn Văn B" in n and "1.178.000" in n for n in q4.data_notes)

        # Q5: Câu hỏi bẫy thiếu cột Thuế TNCN, Thưởng KPI, Ngày công chuẩn -> phải đính chính rõ
        q5, _ = service.analyze_query(
            session_id="sess-grouped-payroll",
            query="Cho tôi biết Thuế TNCN, Thưởng KPI và Ngày công chuẩn theo từng nhân viên",
            dataset_id=profile.dataset_id,
        )
        joined_notes = " ".join(q5.data_notes)
        assert "Thuế TNCN" in joined_notes
        assert "Thưởng KPI" in joined_notes
        assert "Ngày công chuẩn" in joined_notes



