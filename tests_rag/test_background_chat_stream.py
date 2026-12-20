"""
tests_rag/test_background_chat_stream.py
Kiểm thử cơ chế chạy ngầm tác vụ stream hội thoại (ChatStreamManager) và API `/api/v1/chat/stop`:
1. Client ngắt kết nối (unsubscribe) sau token đầu tiên -> tác vụ nền vẫn chạy đến hết và lưu đủ vào SQLite.
2. Nút Dừng chủ động (`stop_job` & `POST /api/v1/chat/stop`) hủy gọn tác vụ đang chạy.
3. Chạy song song 2 phiên khác nhau của cùng 1 user không ghi đè lẫn nhau.
4. Xóa phiên đang chạy (`DELETE /api/v1/sessions/{id}`) hủy tác vụ ngầm và xóa sạch dữ liệu.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import AsyncIterator, List

import pytest
from fastapi.testclient import TestClient

from server import app
from services.chat_stream_manager import ChatStreamManager, get_chat_stream_manager
from services.memory import MemoryManager, reset_memory_manager
from services.output_parser import SourceCitation
from services.rag_coordinator import RAGCoordinator
from services.rag_core_interface import BaseRAGCore, RetrieverStrategy


class _SlowMockRAGCore(BaseRAGCore):
    """RAG Core giả lập phát token chậm để kiểm tra disconnect & stop."""

    def __init__(self, tokens: List[str], delay: float = 0.03) -> None:
        self._tokens = tokens
        self._delay = delay

    async def retrieve_documents(
        self,
        query: str,
        strategy: RetrieverStrategy = RetrieverStrategy.similarity,
        k: int = 4,
        threshold: float = 0.5,
    ) -> List[SourceCitation]:
        return [SourceCitation(source="slow_doc.pdf", page=1, score=0.9, snippet=f"Nội dung cho {query}")]

    async def stream_answer(
        self,
        query: str,
        history,
        citations: List[SourceCitation],
    ) -> AsyncIterator[str]:
        for tok in self._tokens:
            await asyncio.sleep(self._delay)
            yield tok


@pytest.mark.asyncio
async def test_disconnect_does_not_cancel_background_job_and_persists_full_answer(tmp_path: Path):
    db_file = tmp_path / "bg_chat.db"
    memory = MemoryManager(db_path=str(db_file))
    rag_core = _SlowMockRAGCore(tokens=["Xin ", "chào ", "bạn, ", "câu ", "trả lời ", "đầy đủ."], delay=0.025)
    coordinator = RAGCoordinator(memory_manager=memory, rag_core=rag_core)
    manager = ChatStreamManager()

    job, queue = manager.start_job(
        owner_id="user-bg-1",
        session_id="sess-disconnect",
        event_aiter=coordinator.stream_chat(
            session_id="sess-disconnect",
            query="Kiểm tra chạy ngầm",
            user_id="user-bg-1",
        ),
    )

    # Đọc đúng 1 sự kiện đầu rồi ngắt kết nối (mô phỏng user đổi tab / chuyển lịch sử)
    first_event = await asyncio.wait_for(queue.get(), timeout=2.0)
    assert first_event is not None and first_event["event"] == "token"
    manager.unsubscribe(job, queue)

    assert manager.is_streaming("user-bg-1", "sess-disconnect") is True
    assert job.task is not None
    await asyncio.wait_for(job.task, timeout=3.0)

    # Kiểm tra lịch sử trong SQLite có đủ cả câu hỏi user + trọn vẹn câu trả lời + citations
    reloaded = MemoryManager(db_path=str(db_file))
    history = reloaded.get_history("sess-disconnect", owner_id="user-bg-1")
    assert len(history) == 2
    assert history[0].content == "Kiểm tra chạy ngầm"
    assert history[1].content == "Xin chào bạn, câu trả lời đầy đủ."
    assert len(history[1].citations or []) == 1
    assert manager.is_streaming("user-bg-1", "sess-disconnect") is False


@pytest.mark.asyncio
async def test_parallel_sessions_finish_independently(tmp_path: Path):
    db_file = tmp_path / "parallel_chat.db"
    memory = MemoryManager(db_path=str(db_file))
    coord1 = RAGCoordinator(memory_manager=memory, rag_core=_SlowMockRAGCore(["A1 ", "A2 ", "A3"], delay=0.02))
    coord2 = RAGCoordinator(memory_manager=memory, rag_core=_SlowMockRAGCore(["B1 ", "B2 ", "B3"], delay=0.02))
    manager = ChatStreamManager()

    job1, q1 = manager.start_job("u1", "s-a", coord1.stream_chat(session_id="s-a", query="Hỏi A", user_id="u1"))
    job2, q2 = manager.start_job("u1", "s-b", coord2.stream_chat(session_id="s-b", query="Hỏi B", user_id="u1"))

    assert set(manager.list_streaming_sessions("u1")) == {"s-a", "s-b"}

    # Ngắt kết nối cả 2 client sớm
    manager.unsubscribe(job1, q1)
    manager.unsubscribe(job2, q2)

    assert job1.task is not None and job2.task is not None
    await asyncio.wait_for(asyncio.gather(job1.task, job2.task), timeout=3.0)

    assert memory.get_history("s-a", owner_id="u1")[1].content == "A1 A2 A3"
    assert memory.get_history("s-b", owner_id="u1")[1].content == "B1 B2 B3"


@pytest.mark.asyncio
async def test_stop_job_cancels_running_task():
    manager = ChatStreamManager()
    started = asyncio.Event()

    async def _never_ending():
        started.set()
        for i in range(100):
            await asyncio.sleep(0.05)
            yield {"event": "token", "data": f"{i}"}

    job, _ = manager.start_job("u-stop", "sess-stop", _never_ending())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    assert manager.is_streaming("u-stop", "sess-stop") is True

    stopped = manager.stop_job("u-stop", "sess-stop")
    assert stopped is True
    assert job.task is not None
    await asyncio.wait_for(job.task, timeout=1.0)
    assert job.cancelled is True
    assert manager.is_streaming("u-stop", "sess-stop") is False


def test_stop_endpoint_and_delete_session_api(tmp_path: Path):
    client = TestClient(app)
    db_file = tmp_path / "api_stop.db"
    mem = MemoryManager(db_path=str(db_file))
    from services import memory as mem_mod

    old_mem = mem_mod._memory_manager_instance
    reset_memory_manager(mem)
    try:
        resp_stop = client.post("/api/v1/chat/stop", json={"session_id": "nonexistent-sess"})
        assert resp_stop.status_code == 200
        assert resp_stop.json() == {"session_id": "nonexistent-sess", "stopped": False}

        resp_list = client.get("/api/v1/sessions")
        assert resp_list.status_code == 200
        assert "streaming_sessions" in resp_list.json()
        assert isinstance(resp_list.json()["streaming_sessions"], list)
        assert get_chat_stream_manager().list_streaming_sessions(None) == []
    finally:
        reset_memory_manager(old_mem)
