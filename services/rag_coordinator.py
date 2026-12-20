"""
services/rag_coordinator.py
Điều phối chu trình hội thoại RAG:
1. Quản lý lịch sử qua MemoryManager.
2. Tìm kiếm tài liệu bằng RAG Core (theo chiến lược similarity/mmr/threshold).
3. Đóng gói và phát SSE sự kiện: Citations -> Token Stream -> Done.
4. Tự động lưu trữ câu trả lời hoàn chỉnh vào bộ nhớ phiên.
"""

from __future__ import annotations

import inspect
import json
import logging
from typing import Any, AsyncIterator, Dict, Optional
from services.auth_service import scope_session_key
from services.memory import MemoryManager, get_memory_manager
from services.output_parser import RAGOutputParser, SourceCitation
from services.rag_core_interface import (
    BaseRAGCore,
    RetrieverStrategy,
    get_rag_core,
)
from services.revenue_analytics import RevenueAnalyticsService, get_revenue_analytics_service

logger = logging.getLogger("rag_coordinator")


class RAGCoordinator:
    """
    Bộ điều phối chính (Orchestrator) kết nối API, MemoryManager, OutputParser và RAG Core.
    """

    def __init__(
        self,
        memory_manager: Optional[MemoryManager] = None,
        rag_core: Optional[BaseRAGCore] = None,
        analytics_service: Optional[RevenueAnalyticsService] = None,
    ):
        self.memory = memory_manager or get_memory_manager()
        self.rag_core = rag_core or get_rag_core()
        self.analytics_service = analytics_service or get_revenue_analytics_service()

    def _supports_user_id_param(self) -> bool:
        """Kiểm tra RAG Core hiện tại có nhận tham số `user_id` trong `retrieve_documents` không."""
        try:
            sig = inspect.signature(self.rag_core.retrieve_documents)
            return "user_id" in sig.parameters
        except (TypeError, ValueError):
            return False

    async def stream_chat(
        self,
        session_id: str,
        query: str,
        strategy: RetrieverStrategy = RetrieverStrategy.similarity,
        k: int = 4,
        threshold: float = 0.5,
        dataset_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        """
        Async generator sinh ra các sự kiện SSE có định dạng:
        - data: {"type": "analytics", "analytics": {...}} (chỉ phát khi phân tích file doanh thu)
        - data: {"type": "token", "content": "..."}
        - data: {"type": "citations", "citations": [...]}
        - data: {"type": "done", "session_id": "...", ...}
        - data: {"type": "error", "message": "..."}
        """
        try:
            # 1. Ghi nhận tin nhắn người dùng vào Memory (tách biệt theo user_id)
            prior_history = self.memory.get_history(session_id, owner_id=user_id)
            self.memory.add_user_message(session_id=session_id, content=query, owner_id=user_id)
            history = self.memory.get_history(session_id, owner_id=user_id)
            scoped_ds_session = scope_session_key(session_id, user_id)

            # 1b. Intent Router: kiểm tra xem có định tuyến sang Phân tích Doanh thu hay không
            routed_dataset = self.analytics_service.should_route_to_analytics(
                session_id=scoped_ds_session,
                query=query,
                dataset_id=dataset_id,
                history=prior_history,
            )
            if routed_dataset is not None:
                payload, citations = self.analytics_service.analyze_query(
                    session_id=scoped_ds_session,
                    query=query,
                    dataset_id=routed_dataset.profile.dataset_id,
                )
                analytics_dict = payload.model_dump()

                # Phát sự kiện analytics (KPI Cards + ChartSpec) ngay để UI render biểu đồ
                yield {
                    "event": "analytics",
                    "data": json.dumps(
                        RAGOutputParser.format_analytics_event(analytics_dict),
                        ensure_ascii=False,
                    ),
                }

                # Stream phần nhận xét tổng kết bằng ngôn ngữ tự nhiên
                full_answer_parts: list[str] = []
                token_count = 0
                async for token in self.analytics_service.stream_analysis_narrative(
                    query=query,
                    payload=payload,
                ):
                    full_answer_parts.append(token)
                    token_count += 1
                    yield {
                        "event": "token",
                        "data": json.dumps(RAGOutputParser.format_token_event(token), ensure_ascii=False),
                    }

                # Phát trích dẫn nguồn tệp dữ liệu
                yield {
                    "event": "citations",
                    "data": json.dumps(RAGOutputParser.format_citations_event(citations), ensure_ascii=False),
                }

                # Lưu câu trả lời cùng payload analytics gọn nhẹ vào MemoryManager
                complete_answer = "".join(full_answer_parts)
                citation_dicts = [c.to_dict() for c in citations]
                self.memory.add_assistant_message(
                    session_id=session_id,
                    content=complete_answer,
                    citations=citation_dicts,
                    analytics=analytics_dict,
                    owner_id=user_id,
                )

                yield {
                    "event": "done",
                    "data": json.dumps(
                        RAGOutputParser.format_done_event(
                            session_id=session_id,
                            total_tokens=token_count,
                            strategy_used="revenue_analytics",
                        ),
                        ensure_ascii=False,
                    ),
                }
                return

            # 2. Truy vấn tài liệu tham khảo theo chiến lược được chọn (Luồng RAG mặc định)
            if user_id and self._supports_user_id_param():
                citations = await self.rag_core.retrieve_documents(
                    query=query,
                    strategy=strategy,
                    k=k,
                    threshold=threshold,
                    user_id=user_id,
                )
            else:
                citations = await self.rag_core.retrieve_documents(
                    query=query,
                    strategy=strategy,
                    k=k,
                    threshold=threshold,
                )

            # 3. Stream toàn bộ từng token của câu trả lời trước
            full_answer_parts: list[str] = []
            token_count = 0

            async for token in self.rag_core.stream_answer(
                query=query,
                history=history,
                citations=citations,
            ):
                full_answer_parts.append(token)
                token_count += 1
                yield {
                    "event": "token",
                    "data": json.dumps(RAGOutputParser.format_token_event(token), ensure_ascii=False),
                }

            # 4. Khi câu trả lời đã phát xong toàn bộ, mới phát sự kiện trích xuất tài liệu tham khảo (Citations)
            yield {
                "event": "citations",
                "data": json.dumps(RAGOutputParser.format_citations_event(citations), ensure_ascii=False),
            }

            # 5. Lưu câu trả lời hoàn chỉnh cùng citations vào MemoryManager
            complete_answer = "".join(full_answer_parts)
            citation_dicts = [c.to_dict() for c in citations]
            self.memory.add_assistant_message(
                session_id=session_id,
                content=complete_answer,
                citations=citation_dicts,
                owner_id=user_id,
            )

            # 6. Phát sự kiện hoàn tất (Done Event)
            yield {
                "event": "done",
                "data": json.dumps(
                    RAGOutputParser.format_done_event(
                        session_id=session_id,
                        total_tokens=token_count,
                        strategy_used=strategy.value,
                    ),
                    ensure_ascii=False,
                ),
            }

        except Exception as exc:
            logger.exception("Lỗi trong quá trình điều phối RAG: %s", exc)
            yield {
                "event": "error",
                "data": json.dumps(
                    RAGOutputParser.format_error_event(
                        error_msg=f"Đã xảy ra lỗi khi xử lý câu hỏi: {str(exc)}",
                        error_code="INTERNAL_SERVER_ERROR",
                    ),
                    ensure_ascii=False,
                ),
            }

    async def get_response_sync(
        self,
        session_id: str,
        query: str,
        strategy: RetrieverStrategy = RetrieverStrategy.similarity,
        k: int = 4,
        threshold: float = 0.5,
        dataset_id: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Phương thức lấy phản hồi dạng non-streaming (dành cho sync client)."""
        prior_history = self.memory.get_history(session_id, owner_id=user_id)
        self.memory.add_user_message(session_id=session_id, content=query, owner_id=user_id)
        history = self.memory.get_history(session_id, owner_id=user_id)
        scoped_ds_session = scope_session_key(session_id, user_id)

        routed_dataset = self.analytics_service.should_route_to_analytics(
            session_id=scoped_ds_session,
            query=query,
            dataset_id=dataset_id,
            history=prior_history,
        )
        if routed_dataset is not None:
            payload, citations = self.analytics_service.analyze_query(
                session_id=scoped_ds_session,
                query=query,
                dataset_id=routed_dataset.profile.dataset_id,
            )
            analytics_dict = payload.model_dump()
            full_answer_parts = []
            async for token in self.analytics_service.stream_analysis_narrative(query=query, payload=payload):
                full_answer_parts.append(token)
            complete_answer = "".join(full_answer_parts)
            citation_dicts = [c.to_dict() for c in citations]
            self.memory.add_assistant_message(
                session_id=session_id,
                content=complete_answer,
                citations=citation_dicts,
                analytics=analytics_dict,
                owner_id=user_id,
            )
            return {
                "session_id": session_id,
                "answer": complete_answer,
                "citations": citation_dicts,
                "strategy": "revenue_analytics",
                "analytics": analytics_dict,
            }

        if user_id and self._supports_user_id_param():
            citations = await self.rag_core.retrieve_documents(
                query=query,
                strategy=strategy,
                k=k,
                threshold=threshold,
                user_id=user_id,
            )
        else:
            citations = await self.rag_core.retrieve_documents(
                query=query,
                strategy=strategy,
                k=k,
                threshold=threshold,
            )

        full_answer_parts = []
        async for token in self.rag_core.stream_answer(query=query, history=history, citations=citations):
            full_answer_parts.append(token)

        complete_answer = "".join(full_answer_parts)
        citation_dicts = [c.to_dict() for c in citations]

        self.memory.add_assistant_message(
            session_id=session_id,
            content=complete_answer,
            citations=citation_dicts,
            owner_id=user_id,
        )

        return {
            "session_id": session_id,
            "answer": complete_answer,
            "citations": citation_dicts,
            "strategy": strategy.value,
        }

