
"""
rag/engine.py
RAG Engine hoàn chỉnh thực thi BaseRAGCore theo mô hình Clean Architecture.
Kết nối ChromaVectorStoreManager, AdvancedRetriever, AntiHallucinationPrompt và OutputParser.
Hỗ trợ cả Streaming Response qua Server-Sent Events (SSE) và Synchronous Generation.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, AsyncIterator, Dict, List, Optional, Union

from core.config import get_settings
from core.exceptions import LLMGenerationError
from documents.loader_factory import Document
from rag.prompts import AntiHallucinationPrompt
from rag.retriever import AdvancedRetriever
from rag.vector_store import ChromaVectorStoreManager, get_vector_store_manager
try:
    from services.memory import ChatMessage
    from services.output_parser import RAGOutputParser, RAGParsedOutput, SourceCitation
    from services.rag_core_interface import BaseRAGCore, RetrieverStrategy
except ImportError:
    class ChatMessage:  # type: ignore
        def __init__(self, role: str, content: str, timestamp: float = 0.0, citations: Optional[List[Any]] = None):
            self.role = role
            self.content = content
            self.timestamp = timestamp
            self.citations = citations or []

    class SourceCitation:  # type: ignore
        def __init__(self, source: str, page: Optional[Union[int, str]] = None, score: Optional[float] = None, snippet: str = "", url: Optional[str] = None):
            self.source = source
            self.page = page
            self.score = score
            self.snippet = snippet
            self.url = url

        def to_dict(self) -> Dict[str, Any]:
            return {
                "source": self.source,
                "page": self.page,
                "score": round(self.score, 4) if self.score is not None else None,
                "snippet": self.snippet.strip(),
                "url": self.url,
            }

    class RAGParsedOutput:  # type: ignore
        def __init__(self, answer: str, citations: Optional[List[Any]] = None):
            self.answer = answer
            self.citations = citations or []

    class RAGOutputParser:  # type: ignore
        @classmethod
        def parse_documents(cls, raw_docs: List[Any]) -> List[SourceCitation]:
            citations: List[SourceCitation] = []
            for doc in raw_docs:
                meta = getattr(doc, "metadata", {}) or {}
                source = meta.get("file_name") or meta.get("source") or "Tài liệu nội bộ"
                page = meta.get("page")
                score = meta.get("score")
                snippet = getattr(doc, "page_content", str(doc)).strip()
                citations.append(SourceCitation(source=source, page=page, score=score, snippet=snippet))
            return citations

    from abc import ABC, abstractmethod
    class BaseRAGCore(ABC):  # type: ignore
        @abstractmethod
        async def retrieve_documents(self, query: str, strategy: Any = "similarity", k: int = 4, threshold: float = 0.5) -> List[SourceCitation]:
            pass

        @abstractmethod
        async def stream_answer(self, query: str, history: List[Any], citations: List[SourceCitation]) -> AsyncIterator[str]:
            pass

    from enum import Enum
    class RetrieverStrategy(str, Enum):  # type: ignore
        similarity = "similarity"
        mmr = "mmr"
        threshold = "threshold"
        similarity_score_threshold = "similarity_score_threshold"
        hybrid = "hybrid"

logger = logging.getLogger("rag_engine")


class CleanRAGCore(BaseRAGCore):
    """
    RAG Core hoàn chỉnh kế thừa BaseRAGCore của hệ thống.
    Thay thế DefaultInternalRAGCore bằng hệ thống truy vấn Vector Database ChromaDB thực tế,
    Advanced Retriever với 3 chiến lược và Prompt Chống ảo giác (Anti-Hallucination).
    """

    def __init__(
        self,
        retriever: Optional[AdvancedRetriever] = None,
        vector_store_manager: Optional[ChromaVectorStoreManager] = None,
    ) -> None:
        self.vector_store_manager = vector_store_manager or get_vector_store_manager()
        self.retriever = retriever or AdvancedRetriever(self.vector_store_manager)
        self.settings = get_settings()

    async def retrieve_documents(
        self,
        query: str,
        strategy: Union[RetrieverStrategy, str] = RetrieverStrategy.similarity,
        k: int = 4,
        threshold: float = 0.5,
    ) -> List[SourceCitation]:
        """
        Truy vấn tài liệu từ Vector Store theo chiến lược đã chọn và chuẩn hóa sang SourceCitation.

        :param query: Câu hỏi người dùng.
        :param strategy: 'similarity' | 'mmr' | 'similarity_score_threshold'.
        :param k: Số lượng tài liệu cần lấy.
        :param threshold: Ngưỡng lọc độ tương đồng.
        :return: Danh sách SourceCitation minh bạch nguồn gốc.
        """
        # Chuyển đổi RetrieverStrategy enum sang chuỗi nếu cần
        strat_str = strategy.value if isinstance(strategy, RetrieverStrategy) else str(strategy)

        # Chạy truy vấn bất đồng bộ qua threadpool để tránh chặn event loop
        loop = asyncio.get_running_loop()
        docs: List[Document] = await loop.run_in_executor(
            None,
            lambda: self.retriever.retrieve(
                query=query,
                strategy=strat_str,
                k=k,
                threshold=threshold,
            ),
        )

        # Chuyển đổi sang chuẩn SourceCitation qua RAGOutputParser
        citations = RAGOutputParser.parse_documents(docs)
        logger.info(
            "Truy vấn RAG ('%s', chiến lược=%s): tìm thấy %d tài liệu trích dẫn.",
            query[:30],
            strat_str,
            len(citations),
        )
        return citations

    async def stream_answer(
        self,
        query: str,
        history: List[ChatMessage],
        citations: List[SourceCitation],
    ) -> AsyncIterator[str]:
        """
        Sinh câu trả lời từng token (streaming) qua LLM thực tế.
        - Nếu không có trích dẫn: Từ chối lịch sự và dứt khoát.
        - Nếu có trích dẫn: Gửi context + câu hỏi đến LLM, stream phản hồi.
        - Fallback về mock nếu LLM không khả dụng.
        """
        # 1. Kiểm tra Anti-Hallucination: Từ chối lịch sự nếu không có tài liệu nào
        if not citations:
            refusal_message = (
                "Xin lỗi, tôi đã kiểm tra kỹ toàn bộ cơ sở dữ liệu tài liệu nội bộ "
                f"nhưng không tìm thấy thông tin phù hợp với câu hỏi: '{query}'. "
                "Vui lòng thử điều chỉnh lại từ khóa tìm kiếm hoặc liên hệ bộ phận liên quan để được hỗ trợ chính xác nhất."
            )
            words = refusal_message.split(" ")
            for idx, word in enumerate(words):
                yield word + (" " if idx < len(words) - 1 else "")
                await asyncio.sleep(0.02)
            return

        # 2. Xây dựng messages cho LLM từ Anti-Hallucination Prompt
        # Chuyển SourceCitation sang dạng Document-like để format_context xử lý
        citation_dicts = []
        for c in citations:
            c_meta = getattr(c, "metadata", {}) or {}
            citation_dicts.append({
                "source": c.source,
                "page": c.page,
                "snippet": c.snippet,
                "chunk_id": c_meta.get("chunk_id"),
                "chunk_index": c_meta.get("chunk_index"),
                "chapter": c_meta.get("chapter"),
                "article_number": c_meta.get("article_number"),
                "article_title": c_meta.get("article_title"),
            })

        # Chuyển chat_history sang dạng dict
        history_dicts = []
        for msg in history:
            if msg.content:
                history_dicts.append({"role": msg.role, "content": msg.content})

        # Quản lý ngân sách Token chi tiết (Token Budget Management) cho Tiếng Việt
        def _estimate_vn_tokens(text_str: str) -> int:
            if not text_str:
                return 0
            word_based = int(len(text_str.split()) * 1.38)
            char_based = len(text_str) // 3
            return max(word_based, char_based, 1)

        max_prompt_budget = 6000
        sys_tokens = _estimate_vn_tokens(AntiHallucinationPrompt.get_system_prompt())
        query_tokens = _estimate_vn_tokens(query) + 120

        # Ưu tiên giữ toàn bộ context tài liệu; cắt giảm lịch sử hội thoại trước nếu vượt ngân sách
        active_history = history_dicts[-6:]
        hist_tokens = sum(_estimate_vn_tokens(m.get("content", "")) for m in active_history)
        ctx_tokens = sum(_estimate_vn_tokens(c.get("snippet", "")) + 35 for c in citation_dicts)

        if sys_tokens + query_tokens + hist_tokens + ctx_tokens > max_prompt_budget and active_history:
            active_history = active_history[-2:]
            hist_tokens = sum(_estimate_vn_tokens(m.get("content", "")) for m in active_history)
            logger.info("[RAG-TRACE][TokenManagement] Đã thu gọn chat_history xuống %d lượt.", len(active_history))

        # Nếu riêng retrieved context vẫn vượt ngân sách, cắt có kiểm soát và thêm ghi chú minh bạch (không cắt âm thầm)
        avail_ctx_budget = max(1200, max_prompt_budget - sys_tokens - query_tokens - hist_tokens)
        if ctx_tokens > avail_ctx_budget and len(citation_dicts) > 1:
            kept_citations = []
            used_ctx = 0
            omitted_count = 0
            for c_item in citation_dicts:
                item_tok = _estimate_vn_tokens(c_item.get("snippet", "")) + 35
                if kept_citations and used_ctx + item_tok > avail_ctx_budget:
                    omitted_count += 1
                    continue
                kept_citations.append(c_item)
                used_ctx += item_tok
            if omitted_count > 0:
                kept_citations[-1] = dict(kept_citations[-1])
                kept_citations[-1]["snippet"] = (
                    kept_citations[-1]["snippet"]
                    + f"\n\n[THÔNG BÁO GIỚI HẠN TOKEN: Còn {omitted_count} đoạn trích liên quan chưa thể hiển thị hết trong cùng một lượt do giới hạn bộ nhớ ngữ cảnh. Hãy thông báo rõ cho người dùng nếu cần hỏi chi tiết từng phần.]"
                )
                citation_dicts = kept_citations
                logger.warning(
                    "[RAG-TRACE][TokenManagement] Context vượt ngân sách (%d > %d tokens): giữ %d đoạn, lược bớt %d đoạn kèm thông báo minh bạch.",
                    ctx_tokens,
                    avail_ctx_budget,
                    len(kept_citations),
                    omitted_count,
                )

        messages = AntiHallucinationPrompt.build_prompt_messages(
            question=query,
            documents=citation_dicts,
            chat_history=active_history,
        )
        total_est_tokens = sum(_estimate_vn_tokens(m.get("content", "")) for m in messages)
        logger.info(
            "[RAG-TRACE][ContextAssembly] citations=%d | system_tokens=%d | history_tokens=%d | context_tokens=%d | total_prompt_tokens=%d",
            len(citation_dicts),
            sys_tokens,
            hist_tokens,
            ctx_tokens,
            total_est_tokens,
        )

        # 3. Gọi LLM thực tế (OpenAI / Gemini / Ollama)
        settings = get_settings()
        self.settings = settings
        llm_provider = (settings.LLM_PROVIDER or "mock").strip().lower()

        api_key: Optional[str] = None
        base_url: Optional[str] = None

        if llm_provider == "ollama":
            api_key = "ollama"
            base_url = getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434/v1")
        elif llm_provider == "gemini":
            api_key = settings.GOOGLE_API_KEY
            base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        elif llm_provider != "mock":
            api_key = settings.OPENAI_API_KEY
            base_url = getattr(settings, "OPENAI_BASE_URL", None)

        if api_key and llm_provider != "mock":
            try:
                from openai import AsyncOpenAI

                client_kwargs = {"api_key": api_key}
                if base_url:
                    client_kwargs["base_url"] = base_url

                client = AsyncOpenAI(**client_kwargs)

                stream = await client.chat.completions.create(
                    model=settings.LLM_MODEL_NAME,
                    messages=messages,
                    temperature=settings.LLM_TEMPERATURE,
                    max_tokens=4096,
                    stream=True,
                )

                async for chunk in stream:
                    delta = chunk.choices[0].delta if chunk.choices else None
                    if delta and delta.content:
                        yield delta.content

                return  # Thành công, không cần fallback

            except Exception as e:
                logger.warning(
                    "LLM streaming thất bại (%s), fallback về mock response: %s",
                    llm_provider,
                    str(e)[:200],
                )

        # 4. Fallback: Mock response (khi không có API key hoặc LLM lỗi)
        # Tổng hợp toàn bộ nội dung từ tất cả citations, bỏ trùng lặp
        from pathlib import Path
        clean_sources = list({Path(c.source).name for c in citations})
        sources_str = ", ".join(f"'{name}'" for name in clean_sources)

        # Dedup và phát hiện trường hợp trùng số Điều (nhiều mục khác chương/tiêu đề/tài liệu)
        seen_snippets: set = set()
        unique_blocks = []
        distinct_sections: set = set()
        is_ambiguous = any((getattr(c, "metadata", {}) or {}).get("ambiguous_article") for c in citations)

        for c in citations:
            c_meta = getattr(c, "metadata", {}) or {}
            snippet_key = c.snippet.strip()[:100]
            if snippet_key and snippet_key not in seen_snippets:
                seen_snippets.add(snippet_key)
                sec_key = (
                    Path(str(c.source)).name,
                    c_meta.get("chapter", ""),
                    c_meta.get("article_title", ""),
                )
                distinct_sections.add(sec_key)
                if is_ambiguous:
                    header_parts = [p for p in [sec_key[0], sec_key[1], sec_key[2]] if p]
                    unique_blocks.append(f"**[{' | '.join(header_parts)}]**\n{c.snippet.strip()}")
                else:
                    unique_blocks.append(c.snippet.strip())

        combined_content = "\n\n---\n\n".join(unique_blocks) if is_ambiguous else "\n\n".join(unique_blocks)
        ambiguous_note = (
            "\n\n*Lưu ý: Hệ thống tìm thấy nhiều mục có cùng số Điều ở các chương/tài liệu khác nhau nên đã liệt kê tách biệt. "
            "Vui lòng cho biết rõ tiêu đề Điều hoặc tên tài liệu bạn muốn tra cứu chi tiết.*"
            if is_ambiguous or len(distinct_sections) > 1 and any((getattr(c, "metadata", {}) or {}).get("article_number") for c in citations)
            else ""
        )

        full_answer = (
            f"Dựa trên tài liệu nội bộ ({sources_str}), "
            f"câu trả lời cho câu hỏi '{query}' của bạn như sau:\n\n"
            f"{combined_content}"
            f"{ambiguous_note}\n\n"
            f"*(Chi tiết căn cứ và số trang được trích xuất ở mục tài liệu tham khảo bên dưới)*"
        )

        words = full_answer.split(" ")
        step = max(1, len(words) // 100)
        for idx in range(0, len(words), step):
            chunk_words = words[idx : idx + step]
            suffix = " " if (idx + step) < len(words) else ""
            yield " ".join(chunk_words) + suffix
            await asyncio.sleep(0.01)

    async def generate_answer(
        self,
        query: str,
        history: Optional[List[ChatMessage]] = None,
        strategy: Union[RetrieverStrategy, str] = RetrieverStrategy.similarity,
        k: int = 4,
        threshold: float = 0.5,
    ) -> RAGParsedOutput:
        """
        Phương thức đồng bộ hóa (Non-streaming) trả về toàn bộ câu trả lời và trích dẫn cùng lúc.
        """
        chat_hist = history or []
        citations = await self.retrieve_documents(query=query, strategy=strategy, k=k, threshold=threshold)

        tokens = []
        async for token in self.stream_answer(query=query, history=chat_hist, citations=citations):
            tokens.append(token)

        complete_answer = "".join(tokens)
        return RAGParsedOutput(answer=complete_answer, citations=citations)
