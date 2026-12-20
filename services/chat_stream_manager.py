"""
services/chat_stream_manager.py
Quản lý các tác vụ stream hội thoại chạy ngầm độc lập với kết nối HTTP SSE.
Đảm bảo khi người dùng chuyển sang phiên lịch sử khác, đổi tab hoặc F5:
- Backend vẫn tiếp tục sinh đầy đủ câu trả lời AI và tự động lưu vào SQLite.
- Chỉ dừng thật sự khi người dùng bấm nút Dừng (Stop) hoặc xóa phiên.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Set, Tuple

from services.memory import _normalize_owner

logger = logging.getLogger("chat_stream_manager")


@dataclass
class ActiveChatJob:
    """Biểu diễn một tác vụ sinh câu trả lời AI đang chạy cho cặp `(owner_id, session_id)`."""

    job_key: Tuple[str, str]
    task: Optional[asyncio.Task[None]] = None
    subscribers: Set[asyncio.Queue[Optional[Dict[str, Any]]]] = field(default_factory=set)
    done: bool = False
    cancelled: bool = False


class ChatStreamManager:
    """
    Điều phối các tác vụ streaming SSE chạy nền theo `(owner_id, session_id)`.
    - Khi client ngắt kết nối (unsubscribe), `job.task` vẫn tiếp tục chạy đến khi hoàn tất.
    - Hỗ trợ dừng chủ động qua `stop_job(owner_id, session_id)`.
    """

    def __init__(self) -> None:
        self._jobs: Dict[Tuple[str, str], ActiveChatJob] = {}
        self._lock = threading.RLock()

    @staticmethod
    def _make_key(owner_id: Optional[str], session_id: str) -> Tuple[str, str]:
        return (_normalize_owner(owner_id), (session_id or "").strip())

    def start_job(
        self,
        owner_id: Optional[str],
        session_id: str,
        event_aiter: AsyncIterator[Dict[str, Any]],
    ) -> Tuple[ActiveChatJob, asyncio.Queue[Optional[Dict[str, Any]]]]:
        """
        Khởi chạy tác vụ nền tiêu thụ `event_aiter` và đăng ký sẵn 1 queue cho SSE client gọi đầu tiên.
        Nếu cùng `(owner_id, session_id)` đang có tác vụ cũ chưa xong, hủy tác vụ cũ trước.
        """
        job_key = self._make_key(owner_id, session_id)
        queue: asyncio.Queue[Optional[Dict[str, Any]]] = asyncio.Queue()

        with self._lock:
            existing = self._jobs.get(job_key)
            if existing is not None and not existing.done and existing.task is not None:
                existing.cancelled = True
                existing.task.cancel()

            job = ActiveChatJob(job_key=job_key)
            job.subscribers.add(queue)
            self._jobs[job_key] = job

        async def _runner() -> None:
            try:
                async for evt in event_aiter:
                    with self._lock:
                        subs = list(job.subscribers)
                    for q in subs:
                        try:
                            q.put_nowait(evt)
                        except Exception:
                            pass
            except asyncio.CancelledError:
                job.cancelled = True
                logger.info("Tác vụ chat ngầm đã được dừng chủ động cho key=%s", job_key)
            except Exception as exc:
                logger.exception("Lỗi trong tác vụ chat ngầm cho key=%s: %s", job_key, exc)
                err_evt = {
                    "event": "error",
                    "data": f'{{"type": "error", "message": "Lỗi luồng stream: {str(exc)}"}}',
                }
                with self._lock:
                    subs = list(job.subscribers)
                for q in subs:
                    try:
                        q.put_nowait(err_evt)
                    except Exception:
                        pass
            finally:
                with self._lock:
                    job.done = True
                    subs = list(job.subscribers)
                    if self._jobs.get(job_key) is job:
                        self._jobs.pop(job_key, None)
                for q in subs:
                    try:
                        q.put_nowait(None)
                    except Exception:
                        pass

        job.task = asyncio.create_task(_runner())
        return job, queue

    def unsubscribe(
        self,
        job: ActiveChatJob,
        queue: asyncio.Queue[Optional[Dict[str, Any]]],
    ) -> None:
        """Gỡ subscriber khi HTTP SSE đóng mà KHÔNG hủy tác vụ nền."""
        with self._lock:
            job.subscribers.discard(queue)

    def stop_job(self, owner_id: Optional[str], session_id: str) -> bool:
        """Dừng chủ động tác vụ đang chạy của `(owner_id, session_id)`."""
        job_key = self._make_key(owner_id, session_id)
        with self._lock:
            job = self._jobs.get(job_key)
            if job is None or job.done:
                return False
            job.cancelled = True
            task = job.task
        if task is not None and not task.done():
            task.cancel()
            return True
        return False

    def is_streaming(self, owner_id: Optional[str], session_id: str) -> bool:
        """Kiểm tra phiên có đang sinh câu trả lời ngầm hay không."""
        job_key = self._make_key(owner_id, session_id)
        with self._lock:
            job = self._jobs.get(job_key)
            return job is not None and not job.done

    def list_streaming_sessions(self, owner_id: Optional[str]) -> List[str]:
        """Trả về danh sách các `session_id` của `owner_id` đang stream ngầm."""
        owner_key = _normalize_owner(owner_id)
        with self._lock:
            return [
                sid
                for (o_key, sid), job in self._jobs.items()
                if o_key == owner_key and not job.done
            ]


_chat_stream_manager_instance: Optional[ChatStreamManager] = None
_manager_lock = threading.Lock()


def get_chat_stream_manager() -> ChatStreamManager:
    """Singleton accessor cho ChatStreamManager."""
    global _chat_stream_manager_instance
    with _manager_lock:
        if _chat_stream_manager_instance is None:
            _chat_stream_manager_instance = ChatStreamManager()
        return _chat_stream_manager_instance
