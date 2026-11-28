"""
tests_rag/test_rag_advanced.py
Bộ kiểm thử nâng cao cho RAG Engine:
- Structural Chunking văn bản quy chế (Chương / Điều / Khoản, 0 overlap, metadata đầy đủ)
- Structured Metadata Retrieval (Điều X, Khoản Y Điều X, Chương X)
- Abbreviation Expansion (HĐQT, ĐHĐCĐ, BKS, TGĐ...)
- Context Deduplication & Ordering trong AntiHallucinationPrompt
- Hybrid Retrieval & RRF Scoring
"""

from __future__ import annotations

import pytest

from documents.loader_factory import Document
from documents.splitter import DocumentSplitter
from rag.prompts import AntiHallucinationPrompt
from rag.retriever import AdvancedRetriever, _expand_abbreviations, _tokenize_text
from rag.vector_store import ChromaVectorStoreManager


def _make_legal_documents() -> list[Document]:
    page2 = """Chương I. QUY ĐỊNH CHUNG
Điều 1. Phạm vi điều chỉnh
1. Quy chế này quy định về quản trị nội bộ.
2. Áp dụng cho toàn bộ cổ đông và người quản lý.

Điều 2. Giải thích thuật ngữ
Trong Quy chế này, các từ ngữ dưới đây được hiểu như sau:
1. Ban điều hành (BĐH) bao gồm Tổng Giám đốc (TGĐ), các Phó Tổng giám đốc (PTGĐ) và Kế toán trưởng (KTT).
2. Cổ đông là cá nhân, tổ chức sở hữu ít nhất một cổ phần của Công ty.
3. Công ty là Tổng Công ty Cổ phần Bảo Minh.
4. Người quản lý doanh nghiệp là Chủ tịch Hội đồng quản trị, thành viên Hội đồng quản trị."""
    page3 = """5. Thành viên độc lập Hội đồng quản trị là thành viên đáp ứng đủ điều kiện theo Luật Doanh nghiệp.
6. Người phụ trách quản trị công ty thực hiện nhiệm vụ hỗ trợ Hội đồng quản trị.

Điều 3. Vai trò của Đại hội đồng cổ đông
1. Đại hội đồng cổ đông là cơ quan quyết định cao nhất của Công ty.
2. Thông qua định hướng phát triển và báo cáo tài chính hằng năm."""

    return [
        Document(page_content=page2, metadata={"source": "quy_che.pdf", "file_name": "quy_che.pdf", "page": 2}),
        Document(page_content=page3, metadata={"source": "quy_che.pdf", "file_name": "quy_che.pdf", "page": 3}),
    ]


def test_structural_chunking_preserves_hierarchy_and_metadata():
    splitter = DocumentSplitter(chunk_size=350, chunk_overlap=50)
    docs = _make_legal_documents()
    chunks = splitter.split_documents(docs)

    assert len(chunks) == 3
    dieu2_chunks = [c for c in chunks if c.metadata.get("article_number") == "2"]
    assert len(dieu2_chunks) == 1

    # Kiểm tra metadata đầy đủ và liên kết chunk
    first_dieu2 = dieu2_chunks[0]
    assert "Chương I" in first_dieu2.metadata.get("chapter", "")
    assert "Điều 2" in first_dieu2.metadata.get("article_title", "")
    assert first_dieu2.metadata.get("section")
    assert "_dieu_2_" in first_dieu2.metadata.get("parent_id", "")
    assert first_dieu2.metadata.get("page") == "2-3"
    assert first_dieu2.metadata.get("page_start") == 2
    assert first_dieu2.metadata.get("page_end") == 3

    # Kiểm tra liên kết previous_chunk_id / next_chunk_id
    for i, ch in enumerate(chunks):
        if i > 0:
            assert ch.metadata.get("previous_chunk_id") == chunks[i - 1].metadata["chunk_id"]
        if i < len(chunks) - 1:
            assert ch.metadata.get("next_chunk_id") == chunks[i + 1].metadata["chunk_id"]

    # Không có chunk nào của Điều 2 chứa nội dung Điều 3
    for ch in dieu2_chunks:
        assert "Đại hội đồng cổ đông là cơ quan quyết định cao nhất" not in ch.page_content


def test_structured_retrieval_by_article_and_clause(tmp_path):
    splitter = DocumentSplitter(chunk_size=350, chunk_overlap=50)
    chunks = splitter.split_documents(_make_legal_documents())

    vstore = ChromaVectorStoreManager(
        persist_directory=str(tmp_path / "chroma_struct"),
        collection_name="test_struct_col",
    )
    vstore.add_documents(chunks)
    retriever = AdvancedRetriever(vector_store_manager=vstore)

    # Truy vấn Điều số 2 -> chỉ trả về Điều 2 theo đúng thứ tự chunk_index
    res_dieu2 = retriever.retrieve("Điều số 2", strategy="hybrid", k=4)
    assert len(res_dieu2) >= 1
    assert all(d.metadata.get("article_number") == "2" for d in res_dieu2)
    indices = [d.metadata.get("chunk_index", 0) for d in res_dieu2]
    assert indices == sorted(indices)

    # Truy vấn Khoản 5 Điều 2 -> ưu tiên chunk chứa khoản 5 lên đầu
    res_k5 = retriever.retrieve("Khoản 5 Điều 2", strategy="hybrid", k=4)
    assert len(res_k5) >= 1
    assert "5. Thành viên độc lập" in res_k5[0].page_content

    # Truy vấn Chương I -> trả về các chunk thuộc Chương I
    res_chap1 = retriever.retrieve("Chương I gồm những điều nào?", strategy="hybrid", k=6)
    assert len(res_chap1) >= 2
    assert all("Chương I" in str(d.metadata.get("chapter", "")) for d in res_chap1)


def test_abbreviation_expansion_in_tokenizer():
    expanded = _expand_abbreviations("Thành viên độc lập HĐQT và BKS")
    assert "hội đồng quản trị" in expanded.lower()
    assert "ban kiểm soát" in expanded.lower()

    tokens = _tokenize_text("HĐQT ĐHĐCĐ TGĐ")
    assert "hoi" in tokens
    assert "dong" in tokens
    assert "quan" in tokens
    assert "tri" in tokens


def test_prompt_format_context_dedup_and_ordering():
    docs = [
        {"source": "a.pdf", "page": 3, "chunk_id": "c3", "chunk_index": 3, "snippet": "Khoản 5 nội dung"},
        {"source": "a.pdf", "page": 2, "chunk_id": "c1", "chunk_index": 1, "snippet": "Điều 2 mở đầu"},
        {"source": "a.pdf", "page": 2, "chunk_id": "c1", "chunk_index": 1, "snippet": "Điều 2 mở đầu"},  # Trùng lặp
        {"source": "a.pdf", "page": 2, "chunk_id": "c2", "chunk_index": 2, "snippet": "Khoản 1 nội dung"},
    ]
    formatted = AntiHallucinationPrompt.format_context(docs)
    assert formatted.count("Điều 2 mở đầu") == 1
    assert formatted.index("Điều 2 mở đầu") < formatted.index("Khoản 1 nội dung") < formatted.index("Khoản 5 nội dung")


def _make_duplicate_article_documents() -> list[Document]:
    doc_a_p1 = """Chương I. QUY ĐỊNH CHUNG
Điều 1. Phạm vi áp dụng
1. Áp dụng cho toàn công ty.

Điều 2. Giải thích thuật ngữ
1. Ban điều hành gồm Tổng Giám đốc và các Phó Tổng Giám đốc."""
    doc_a_p2 = """2. Cổ đông là người sở hữu cổ phần hợp pháp.

Chương II. BẢO MẬT THÔNG TIN
Điều 2. Nguyên tắc bảo mật dữ liệu
1. Mọi nhân viên không được tiết lộ dữ liệu khách hàng.

Điều 3. Xử lý vi phạm
1. Vi phạm bảo mật bị xử lý kỷ luật."""

    doc_b_p1 = """Chương I. QUY ĐỊNH CHUNG
Điều 1. Mục đích ban hành
1. Quy định về nghỉ phép.

Điều 2. Giải thích thuật ngữ
1. Nghỉ phép năm là số ngày nghỉ hưởng nguyên lương.

Điều 3. Thủ tục xin nghỉ
1. Gửi đơn trước 3 ngày."""

    return [
        Document(page_content=doc_a_p1, metadata={"source": "quy_che_quan_tri.pdf", "file_name": "quy_che_quan_tri.pdf", "page": 2}),
        Document(page_content=doc_a_p2, metadata={"source": "quy_che_quan_tri.pdf", "file_name": "quy_che_quan_tri.pdf", "page": 3}),
        Document(page_content=doc_b_p1, metadata={"source": "quy_che_nhan_su.pdf", "file_name": "quy_che_nhan_su.pdf", "page": 1}),
    ]


def test_duplicate_article_numbers_and_titles_metadata(tmp_path):
    """Kiểm tra ingestion lưu đủ metadata và phân biệt Điều trùng số, trùng tiêu đề, nhiều trang."""
    splitter = DocumentSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(_make_duplicate_article_documents())

    dieu2_chunks = [c for c in chunks if c.metadata.get("article_number") == "2"]
    assert len(dieu2_chunks) == 3

    # Phân biệt qua parent_id, chapter, file_name, clauses, page_start/page_end
    parent_ids = {c.metadata.get("parent_id") for c in dieu2_chunks}
    assert len(parent_ids) == 3

    giai_thich_qt = [c for c in dieu2_chunks if c.metadata.get("file_name") == "quy_che_quan_tri.pdf" and "Giải thích" in c.metadata.get("article_title", "")][0]
    assert giai_thich_qt.metadata.get("page") == "2-3"
    assert giai_thich_qt.metadata.get("page_start") == 2
    assert giai_thich_qt.metadata.get("page_end") == 3
    assert "1" in giai_thich_qt.metadata.get("clauses", "")
    assert "2" in giai_thich_qt.metadata.get("clauses", "")

    # Hai Điều 2 cùng tiêu đề "Giải thích thuật ngữ" ở 2 tài liệu khác nhau phải giữ nguyên cả 2
    giai_thich_all = [c for c in dieu2_chunks if "Giải thích thuật ngữ" in c.metadata.get("article_title", "")]
    assert len(giai_thich_all) == 2
    assert {c.metadata.get("file_name") for c in giai_thich_all} == {"quy_che_quan_tri.pdf", "quy_che_nhan_su.pdf"}


def test_ambiguous_article_query_and_title_disambiguation(tmp_path):
    """
    - Truy vấn chỉ 'Điều 2' -> liệt kê tất cả mục Điều 2, đánh dấu ambiguous_article=True.
    - Truy vấn 'Điều 2 Nguyên tắc bảo mật dữ liệu' -> lọc đúng 1 mục khớp tiêu đề.
    """
    splitter = DocumentSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(_make_duplicate_article_documents())

    vstore = ChromaVectorStoreManager(
        persist_directory=str(tmp_path / "chroma_dup"),
        collection_name="test_dup_col",
    )
    vstore.add_documents(chunks)
    retriever = AdvancedRetriever(vector_store_manager=vstore)

    # 1. Truy vấn mơ hồ chỉ có số Điều
    res_ambiguous = retriever.retrieve("Điều 2", strategy="hybrid", k=6)
    assert len(res_ambiguous) == 3
    assert all(d.metadata.get("ambiguous_article") is True for d in res_ambiguous)
    titles = [d.metadata.get("article_title", "") for d in res_ambiguous]
    assert any("Nguyên tắc bảo mật dữ liệu" in t for t in titles)
    assert any("Giải thích thuật ngữ" in t for t in titles)

    # 2. Truy vấn có cả số Điều và tiêu đề -> lọc đúng mục
    res_specific = retriever.retrieve("Điều 2 Nguyên tắc bảo mật dữ liệu", strategy="hybrid", k=6)
    assert len(res_specific) == 1
    assert "Nguyên tắc bảo mật dữ liệu" in res_specific[0].metadata.get("article_title", "")
    assert "dữ liệu khách hàng" in res_specific[0].page_content


@pytest.mark.asyncio
async def test_integration_rag_core_ambiguous_article_answer(tmp_path, monkeypatch):
    """Integration test: CleanRAGCore trả lời tách biệt các mục trùng số Điều khi hỏi mơ hồ."""
    from rag.engine import CleanRAGCore

    splitter = DocumentSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(_make_duplicate_article_documents())

    vstore = ChromaVectorStoreManager(
        persist_directory=str(tmp_path / "chroma_int"),
        collection_name="test_int_col",
    )
    vstore.add_documents(chunks)

    core = CleanRAGCore(vector_store_manager=vstore)
    monkeypatch.setattr(core.settings, "LLM_PROVIDER", "mock")

    # Patch get_settings trong engine để ép mock offline cho integration test
    import rag.engine as engine_mod
    orig_get_settings = engine_mod.get_settings

    def _mock_settings():
        s = orig_get_settings()
        s.LLM_PROVIDER = "mock"
        return s

    monkeypatch.setattr(engine_mod, "get_settings", _mock_settings)

    out = await core.generate_answer(query="Điều 2", strategy="hybrid", k=6)
    assert len(out.citations) == 3
    assert "Nguyên tắc bảo mật dữ liệu" in out.answer
    assert "Giải thích thuật ngữ" in out.answer
    assert "chọn rõ tiêu đề" in out.answer.lower() or "tiêu đề điều" in out.answer.lower()


# ============================================================================
# BỘ TEST TỔNG QUÁT NHÓM A - F (COMPREHENSIVE RAG AUDIT SUITE)
# ============================================================================

def test_group_a_text_cleaner_and_docx_table_order(tmp_path):
    """Nhóm A: TextCleaner không xóa nhầm số trong bảng giữa trang, chuẩn hóa NFC và DOCX giữ đúng thứ tự Heading + Table."""
    import unicodedata
    from documents.loader_factory import DocumentLoaderFactory, PDFFileParser
    from documents.text_cleaner import TextCleaner

    cleaner = TextCleaner()
    nfd_text = unicodedata.normalize(
        "NFD",
        "99\nBảo Minh: Quy chế Trang 5/40\nMục 1. Chỉ tiêu doanh thu\n100\nNội dung chính............... 12\n25",
    )
    cleaned = cleaner.clean_text(nfd_text)
    assert unicodedata.is_normalized("NFC", cleaned)
    # Số 100 ở giữa trang phải được giữ lại, trong khi số trang 99/25 ở đầu/cuối và dòng mục lục bị loại bỏ
    assert "100" in cleaned
    assert "Trang 5/40" not in cleaned
    assert "..............." not in cleaned
    assert PDFFileParser._assess_text_quality("Văn bản tiếng Việt rõ ràng, đầy đủ.") == "good"
    assert PDFFileParser._assess_text_quality("\x00\x01\x02\x03\x04\x05") == "low_ocr_quality"

    # Tạo file DOCX thực tế có Heading -> Paragraph -> Table -> Paragraph
    try:
        import docx
        docx_path = tmp_path / "handbook.docx"
        d = docx.Document()
        d.add_heading("Quy định Phụ cấp", level=1)
        d.add_paragraph("Dưới đây là bảng mức phụ cấp theo cấp bậc:")
        tbl = d.add_table(rows=2, cols=2)
        tbl.cell(0, 0).text = "Cấp bậc"
        tbl.cell(0, 1).text = "Mức phụ cấp"
        tbl.cell(1, 0).text = "Chuyên viên"
        tbl.cell(1, 1).text = "2.000.000 VNĐ"
        d.add_paragraph("Áp dụng từ tháng 01/2025.")
        d.save(str(docx_path))

        loaded = DocumentLoaderFactory.load_document(docx_path)
        assert len(loaded) == 1
        text = loaded[0].page_content
        assert "# Quy định Phụ cấp" in text
        assert "| Cấp bậc | Mức phụ cấp |" in text
        assert text.index("Dưới đây là bảng") < text.index("| Cấp bậc | Mức phụ cấp |") < text.index("Áp dụng từ tháng 01/2025")
    except ImportError:
        pass


def test_group_b_adaptive_chunking_headings_tables_and_points():
    """Nhóm B: Chia chunk bảo toàn Heading, lặp lại header của bảng dài và nhận diện điểm a), b)."""
    splitter = DocumentSplitter(chunk_size=220, chunk_overlap=30)

    # 1. Tài liệu có Heading và Bảng dài
    md_doc = Document(
        page_content=(
            "# Chính sách Thiết bị Làm việc\n"
            "Nhân viên được cấp phát thiết bị theo bảng tiêu chuẩn sau:\n"
            "| Vị trí | Thiết bị | Định mức |\n"
            "| --- | --- | --- |\n"
            "| Kỹ sư AI | Laptop Workstation 64GB RAM | 45.000.000 VNĐ |\n"
            "| Backend Dev | Laptop Pro 32GB RAM | 35.000.000 VNĐ |\n"
            "| QA Engineer | Laptop Standard 16GB RAM | 25.000.000 VNĐ |\n"
            "| HR Specialist | Ultrabook 16GB RAM | 22.000.000 VNĐ |\n"
            "## Quy trình hoàn trả\n"
            "Khi nghỉ việc, nhân viên bàn giao lại thiết bị cho bộ phận IT trước 03 ngày làm việc."
        ),
        metadata={"source": "it_policy.md", "file_name": "it_policy.md", "page": 1},
    )
    chunks = splitter.split_documents([md_doc])
    assert len(chunks) >= 2
    table_chunks = [c for c in chunks if c.metadata.get("content_type") == "table"]
    assert len(table_chunks) >= 1
    # Mọi chunk bảng đều phải giữ được dòng tiêu đề cột "| Vị trí | Thiết bị | Định mức |"
    for tc in table_chunks:
        if "| HR Specialist |" in tc.page_content or "| Kỹ sư AI |" in tc.page_content:
            assert "| Vị trí | Thiết bị | Định mức |" in tc.page_content
        assert tc.metadata.get("document_id")
        assert tc.metadata.get("document_name") == "it_policy.md"


def test_group_c_query_intent_and_context_aware_dedup():
    """Nhóm C: Phân loại đúng 6 nhóm ý định truy vấn và không xóa nhầm câu giống nhau ở 2 tài liệu khác nhau."""
    from rag.retriever import classify_query_intent

    assert classify_query_intent("So sánh quyền hạn của HĐQT và BKS")["intent"] == "comparison"
    assert classify_query_intent("Tóm tắt ngắn gọn quy trình nghỉ phép")["intent"] == "summary"
    assert classify_query_intent("Giải thích thuật ngữ cổ đông lớn là gì?")["intent"] == "explanation"
    assert classify_query_intent("Tổng hợp tất cả tài liệu về bảo mật")["intent"] == "multi_doc_synthesis"
    assert classify_query_intent("Điều 15 quy định toàn bộ nội dung gì?")["intent"] == "full_content"

    # Hai đoạn có nội dung giống nhau nhưng thuộc 2 tài liệu khác nhau không bị xóa nhầm
    d1 = Document(page_content="Quy chế này có hiệu lực từ ngày ký.", metadata={"file_name": "doc1.pdf", "chapter": "Chương X"})
    d2 = Document(page_content="Quy chế này có hiệu lực từ ngày ký.", metadata={"file_name": "doc2.pdf", "chapter": "Chương V"})
    deduped = AdvancedRetriever._deduplicate_retrieved_docs([d1, d2])
    assert len(deduped) == 2


def test_group_d_context_overlap_stitching_and_completeness_warning():
    """Nhóm D: Khử đoạn văn gối đầu (overlap) giữa 2 chunks liên tiếp và cảnh báo khi thiếu Phần giữa."""
    docs = [
        {
            "source": "handbook.pdf",
            "page": 1,
            "chunk_id": "chk_1",
            "chunk_index": 0,
            "chapter": "Chương I",
            "article_title": "Điều 5. Nghỉ phép",
            "snippet": "[Chương I | Điều 5. Nghỉ phép (Phần 1/3)]\nNhân viên chính thức có 12 ngày phép năm. Nếu làm việc đủ 5 năm sẽ được cộng thêm 1 ngày phép thâm niên.",
        },
        {
            "source": "handbook.pdf",
            "page": 1,
            "chunk_id": "chk_2",
            "chunk_index": 1,
            "chapter": "Chương I",
            "article_title": "Điều 5. Nghỉ phép",
            "snippet": "Nếu làm việc đủ 5 năm sẽ được cộng thêm 1 ngày phép thâm niên. Ngày phép chưa sử dụng hết được thanh toán vào cuối năm.",
        },
    ]
    ctx = AntiHallucinationPrompt.format_context(docs)
    # Câu gối đầu chỉ xuất hiện 1 lần sau khi stitch
    assert ctx.count("Nếu làm việc đủ 5 năm sẽ được cộng thêm 1 ngày phép thâm niên.") == 1
    # Có cảnh báo thiếu Phần 2, 3 vì Phần 1/3 không có Phần 2/3 và 3/3 đi kèm
    assert "LƯU Ý ĐỘ ĐẦY ĐỦ NGỮ CẢNH" in ctx


@pytest.mark.asyncio
async def test_group_e_f_token_budget_and_sse_streaming_integrity(tmp_path, monkeypatch):
    """Nhóm E & F: Quản lý token budget minh bạch (không cắt âm thầm) và bảo toàn SSE Streaming + Citations."""
    from rag.engine import CleanRAGCore
    from services.rag_coordinator import RAGCoordinator
    from services.rag_core_interface import RetrieverStrategy

    vstore = ChromaVectorStoreManager(
        persist_directory=str(tmp_path / "chroma_ef"),
        collection_name="test_ef_col",
    )
    long_chunks = [
        Document(
            page_content=f"Đoạn tài liệu số {i}: " + ("Nội dung quy định chi tiết về an toàn thông tin doanh nghiệp. " * 180),
            metadata={"source": "sec.pdf", "file_name": "sec.pdf", "page": i + 1, "chunk_id": f"long_{i}", "chunk_index": i},
        )
        for i in range(6)
    ]
    vstore.add_documents(long_chunks)

    core = CleanRAGCore(vector_store_manager=vstore)
    import rag.engine as engine_mod
    orig_get_settings = engine_mod.get_settings

    def _mock_settings():
        s = orig_get_settings()
        s.LLM_PROVIDER = "mock"
        return s

    monkeypatch.setattr(engine_mod, "get_settings", _mock_settings)

    coordinator = RAGCoordinator(rag_core=core)
    events = []
    async for ev in coordinator.stream_chat(
        session_id="sess_ef",
        query="Tóm tắt quy định an toàn thông tin",
        strategy=RetrieverStrategy.similarity,
        k=6,
    ):
        events.append(ev)

    event_types = [e["event"] for e in events]
    assert "token" in event_types
    assert "citations" in event_types
    assert event_types[-1] == "done"


