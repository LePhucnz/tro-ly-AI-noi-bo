
"""
rag/engine.py
RAG Engine hoàn chỉnh thực thi BaseRAGCore theo mô hình Clean Architecture.
Kết nối ChromaVectorStoreManager, AdvancedRetriever, AntiHallucinationPrompt và OutputParser.
Hỗ trợ cả Streaming Response qua Server-Sent Events (SSE) và Synchronous Generation.
"""

from __future__ import annotations

import asyncio
import logging
import threading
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
        self._user_retrievers: Dict[str, AdvancedRetriever] = {}
        self._retriever_lock = threading.RLock()

    def _get_retriever_for_user(self, user_id: Optional[str]) -> AdvancedRetriever:
        """Lấy AdvancedRetriever trỏ đúng vào ChromaDB collection riêng của `user_id`."""
        clean_uid = (user_id or "").strip()
        if not clean_uid:
            return self.retriever
        with self._retriever_lock:
            if clean_uid not in self._user_retrievers:
                user_vstore = get_vector_store_manager(user_id=clean_uid)
                self._user_retrievers[clean_uid] = AdvancedRetriever(user_vstore)
            return self._user_retrievers[clean_uid]

    async def retrieve_documents(
        self,
        query: str,
        strategy: Union[RetrieverStrategy, str] = RetrieverStrategy.similarity,
        k: int = 4,
        threshold: float = 0.5,
        user_id: Optional[str] = None,
    ) -> List[SourceCitation]:
        """
        Truy vấn tài liệu từ Vector Store theo chiến lược đã chọn và chuẩn hóa sang SourceCitation.

        :param query: Câu hỏi người dùng.
        :param strategy: 'similarity' | 'mmr' | 'similarity_score_threshold'.
        :param k: Số lượng tài liệu cần lấy.
        :param threshold: Ngưỡng lọc độ tương đồng.
        :param user_id: Nếu truyền, truy vấn riêng collection của người dùng đó.
        :return: Danh sách SourceCitation minh bạch nguồn gốc.
        """
        # Chuyển đổi RetrieverStrategy enum sang chuỗi nếu cần
        strat_str = strategy.value if isinstance(strategy, RetrieverStrategy) else str(strategy)
        target_retriever = self._get_retriever_for_user(user_id)

        # Chạy truy vấn bất đồng bộ qua threadpool để tránh chặn event loop
        loop = asyncio.get_running_loop()
        docs: List[Document] = await loop.run_in_executor(
            None,
            lambda: target_retriever.retrieve(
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

    @staticmethod
    def _format_legal_markdown(raw_text: str) -> str:
        """
        Chuẩn hóa bố cục trình bày văn bản pháp quy / quy chế sang Markdown dễ đọc:
        - Loại bỏ tag phân mảnh nội bộ kiểu `[... (Phần 2/3)]` xen giữa các phần.
        - Tách các Khoản (1., 2., ..., 9.) bị dính liền sau `.` / `;` / `:` xuống dòng riêng.
        - Tách các Điểm (a), b), c)...) sau `:` / `;` thành danh sách con thụt lề.
        - Chuẩn hóa gạch đầu dòng `•` thành Markdown list `-`.
        """
        import re
        if not raw_text or not raw_text.strip():
            return raw_text

        text = raw_text.strip()

        # 1. Xóa tag phân mảnh nội bộ `[... (Phần X/Y)]` và tag `[Chương ...]` lặp giữa các đoạn
        text = re.sub(r"\[[^\]]*\(Phần\s+\d+/\d+\)\]\s*", "", text)
        text = re.sub(r"^\[Chương[^\]]*\]\s*", "", text, flags=re.MULTILINE)

        # 2. Tách tiêu đề "Điều X. Tên điều" nếu bị dính liền với câu mở đầu hoặc Khoản 1 trên cùng dòng
        text = re.sub(
            r"(Điều\s+\d+\.[^\n]*?)\s+(1\.\s+)",
            r"**\1**\n\n\2",
            text,
            count=1,
        )

        # 3. Chuẩn hóa bullet '•' ở đầu dòng hoặc sau khoảng trắng thành '- '
        text = re.sub(r"(?:^|\n)\s*•\s*", "\n- ", text)
        text = re.sub(r"(?<=[:;])\s+•\s+", "\n- ", text)

        # 4. Tách các Điểm nhỏ a), b), c), d), đ)... bị dính liền sau ':' hoặc ';'
        text = re.sub(
            r"(?<=[:;])\s+([a-zđ]\))\s+",
            r"\n  - **\1** ",
            text,
        )

        # 5. Tách các Khoản (1., 2., ..., 99.) bị dính liền sau dấu '.', ';', ':'
        #    Dùng lookbehind dấu câu nên tránh được các số trong câu như "khoản 6", "Phụ lục 01", "48 tiếng"
        text = re.sub(
            r"(?<=[.;:])\s+(\d{1,2}\.)\s+(?=[A-ZÀ-ỸĐa-zà-ỹđ\(])",
            r"\n\n**\1** ",
            text,
        )

        # 6. Làm đẹp các Khoản đã ở sẵn đầu dòng (in đậm số khoản và đảm bảo có dòng trống ngăn cách)
        text = re.sub(
            r"(?:^|\n)(\d{1,2}\.)\s+",
            r"\n\n**\1** ",
            text,
        )
        # Dòng bắt đầu bằng điểm a), b) ở đầu dòng -> thụt lề thành sub-list
        text = re.sub(
            r"(?:^|\n)([a-zđ]\))\s+",
            r"\n  - **\1** ",
            text,
        )

        # 7. Thu gọn dòng trống thừa (tối đa 2 dấu xuống dòng)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    @staticmethod
    def _trim_snippet_to_clause(snippet: str, clause_num: str) -> str:
        """
        Cắt gọn đoạn trích trong trường hợp 1 chunk chứa cả phần đầu/cuối của Khoản khác,
        chỉ giữ lại đúng nội dung thuộc Khoản đang hỏi (giữ nguyên dòng header [...] ở đầu nếu có).
        """
        import re
        lines = snippet.splitlines()
        if not lines:
            return snippet

        header_lines: List[str] = []
        body_start = 0
        if lines[0].strip().startswith("[") and "]" in lines[0]:
            header_lines.append(lines[0])
            body_start = 1

        body_lines = lines[body_start:]
        clause_start_re = re.compile(r"^\s*(\d+)\.\s+")
        target_idx: Optional[int] = None
        end_idx: Optional[int] = None

        for idx, ln in enumerate(body_lines):
            m = clause_start_re.match(ln)
            if m:
                num = m.group(1)
                if num == clause_num and target_idx is None:
                    target_idx = idx
                elif target_idx is not None and num != clause_num:
                    end_idx = idx
                    break
                elif target_idx is None and num != clause_num:
                    # Nếu chưa thấy target_idx nhưng gặp khoản khác (ví dụ đầu chunk là phần tiếp của khoản trước,
                    # hoặc chunk chỉ chứa khoản khác) -> tiếp tục quét xem có target_idx phía sau không
                    continue

        if target_idx is not None:
            sliced = body_lines[target_idx:end_idx] if end_idx is not None else body_lines[target_idx:]
            return "\n".join(header_lines + sliced).strip()

        # Trường hợp chunk là phần tiếp nối của Khoản đang hỏi (không có '2.' ở đầu)
        # nhưng ở cuối chunk có thể dính sang '3. ...'
        for idx, ln in enumerate(body_lines):
            m = clause_start_re.match(ln)
            if m and m.group(1) != clause_num:
                if idx == 0:
                    return ""  # Chunk bắt đầu ngay bằng khoản khác -> loại bỏ
                return "\n".join(header_lines + body_lines[:idx]).strip()

        return snippet

    @classmethod
    def _filter_citations_by_scope(
        cls,
        query: str,
        citations: List[SourceCitation],
    ) -> List[SourceCitation]:
        """
        Scope Filtering: kiểm tra phạm vi câu hỏi (Điều Y, Khoản X) trước khi dựng context
        và trước khi fallback trả nội dung, ngăn chặn đưa nhầm khoản khác vào câu trả lời.
        """
        if not citations or not query:
            return citations

        import re
        art_m = re.search(r"(?:điều|dieu)\s*(?:số|so)?\s*(\d+)\b", query, re.IGNORECASE)
        cls_m = re.search(r"(?:khoản|khoan)\s*(?:số|so)?\s*(\d+)\b", query, re.IGNORECASE)
        chap_m = re.search(r"(?:chương|chuong|chưong)\s*([IVXLCDM]+|\d+)\b", query, re.IGNORECASE)

        if not art_m:
            if chap_m:
                roman_map = {
                    "1": "I", "2": "II", "3": "III", "4": "IV", "5": "V",
                    "6": "VI", "7": "VII", "8": "VIII", "9": "IX", "10": "X",
                    "11": "XI", "12": "XII", "13": "XIII", "14": "XIV", "15": "XV",
                    "16": "XVI", "17": "XVII", "18": "XVIII", "19": "XIX", "20": "XX",
                }
                rev_map = {v: k for k, v in roman_map.items()}
                c_key = chap_m.group(1).strip().upper()
                variants = [c_key]
                if c_key in roman_map:
                    variants.append(roman_map[c_key])
                elif c_key in rev_map:
                    variants.append(rev_map[c_key])
                chap_re = re.compile(
                    rf"(?:Chương|Chưong)\s+(?:{'|'.join(re.escape(v) for v in variants)})(?=[\.\s:\-\]]|$)",
                    re.IGNORECASE,
                )
                chap_filtered = [
                    c for c in citations
                    if chap_re.search(str((getattr(c, "metadata", {}) or {}).get("chapter") or ""))
                    or chap_re.search(c.snippet[:120])
                ]
                if chap_filtered:
                    return chap_filtered
            return citations

        target_art = art_m.group(1)
        filtered = [
            c for c in citations
            if str((getattr(c, "metadata", {}) or {}).get("article_number") or "") == target_art
        ]
        if not filtered:
            filtered = list(citations)

        is_ambiguous = any((getattr(c, "metadata", {}) or {}).get("ambiguous_article") for c in filtered)
        if cls_m and not is_ambiguous:
            target_cls = cls_m.group(1)
            scoped: List[SourceCitation] = []
            for c in filtered:
                c_meta = getattr(c, "metadata", {}) or {}
                cid_str = str(c_meta.get("clause_id") or "")
                clauses_csv = [x.strip() for x in str(c_meta.get("clauses") or "").split(",") if x.strip()]
                c_num_meta = str(c_meta.get("clause_number") or "")
                is_cont = bool(c_meta.get("is_clause_continuation", False))

                belongs_to_clause = (
                    cid_str.endswith(f"_khoan_{target_cls}")
                    or target_cls in clauses_csv
                    or c_num_meta == target_cls
                )
                # Nếu chunk cũ chưa có clause_id nhưng được retriever đánh dấu hoặc chứa đúng khoản
                if not belongs_to_clause and not cid_str and not clauses_csv:
                    belongs_to_clause = bool(
                        re.search(rf"^\s*{re.escape(target_cls)}\.\s+", c.snippet, re.MULTILINE)
                        or is_cont
                    )

                if belongs_to_clause:
                    trimmed_snippet = cls._trim_snippet_to_clause(c.snippet, target_cls)
                    if trimmed_snippet:
                        c_copy = SourceCitation(
                            source=c.source,
                            page=c.page,
                            score=c.score,
                            snippet=trimmed_snippet,
                            url=c.url,
                            metadata=dict(c_meta),
                        )
                        scoped.append(c_copy)

            if scoped:
                return scoped

        return filtered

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

        # 1.5. Scope Filtering trước khi dựng context cho LLM và trước Fallback
        citations = self._filter_citations_by_scope(query, citations)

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
            snippet_key = str(c_meta.get("chunk_id") or c.snippet.strip())
            if snippet_key and snippet_key not in seen_snippets:
                seen_snippets.add(snippet_key)
                sec_key = (
                    Path(str(c.source)).name,
                    c_meta.get("chapter", ""),
                    c_meta.get("article_title", ""),
                )
                distinct_sections.add(sec_key)
                formatted_snip = self._format_legal_markdown(c.snippet.strip())
                if is_ambiguous:
                    header_parts = [p for p in [sec_key[0], sec_key[1], sec_key[2]] if p]
                    unique_blocks.append(f"**[{' | '.join(header_parts)}]**\n\n{formatted_snip}")
                else:
                    unique_blocks.append(formatted_snip)

        if is_ambiguous:
            combined_content = "\n\n---\n\n".join(unique_blocks)
        else:
            # Gộp các phần của cùng một Điều/văn bản rồi chuẩn hóa lại bố cục tổng thể một lần nữa
            header_title = ""
            first_meta = (getattr(citations[0], "metadata", {}) or {}) if citations else {}
            chap_name = first_meta.get("chapter") or ""
            art_title = first_meta.get("article_title") or ""
            if art_title:
                chap_suffix = f" *({chap_name})*" if chap_name else ""
                header_title = f"**{art_title}**{chap_suffix}\n\n"
            joined_blocks = self._format_legal_markdown("\n\n".join(unique_blocks))
            # Tránh lặp lại dòng tiêu đề Điều nếu joined_blocks đã bắt đầu bằng tiêu đề Điều
            if header_title and art_title and not joined_blocks.lstrip("*").startswith(art_title[:20]):
                combined_content = f"{header_title}{joined_blocks}"
            else:
                combined_content = joined_blocks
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
