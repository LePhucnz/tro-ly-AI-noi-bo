"""
services/memory.py
Quản lý bộ nhớ lịch sử hội thoại (MemoryManager) tách biệt theo từng `owner_id` và `session_id`.
- Khi `db_path` được truyền (mặc định singleton `get_memory_manager()` dùng SQLite `APP_USERS_DB_PATH`):
  lưu bền vững lịch sử chat & tiêu đề phiên qua restart server (WAL mode, foreign_keys=ON).
- Khi `db_path=None`: giữ nguyên hoạt động thuần trong RAM (tương thích 100% unit tests cũ).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field

from core.config import get_settings
from core.db import UnifiedConnection, get_postgres_url

DEFAULT_OWNER_KEY = "__default__"


def _normalize_owner(owner_id: Optional[str]) -> str:
    clean = (owner_id or "").strip()
    return clean if clean else DEFAULT_OWNER_KEY


def _make_session_title(first_message: str, max_len: int = 60) -> str:
    """Tự động sinh tiêu đề ngắn gọn từ tin nhắn đầu tiên của người dùng."""
    normalized = " ".join((first_message or "").split())
    if not normalized:
        return "Cuộc trò chuyện mới"
    if len(normalized) <= max_len:
        return normalized
    return normalized[:max_len].rstrip() + "…"


class ChatMessage(BaseModel):
    """Mô hình dữ liệu cho từng lượt hội thoại."""
    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: float = Field(default_factory=time.time)
    citations: Optional[List[Dict[str, Any]]] = None
    analytics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """Chuyển đổi sang dict định dạng chuẩn (chỉ gắn analytics khi có dữ liệu biểu đồ gọn nhẹ)."""
        data: Dict[str, Any] = {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "citations": self.citations or [],
        }
        if self.analytics is not None:
            data["analytics"] = self.analytics
        return data


class MemoryManager:
    """
    Quản lý bộ nhớ hội thoại theo cặp `(owner_id, session_id)`.
    - Phân tách dữ liệu tuyệt đối giữa các tài khoản người dùng.
    - Hỗ trợ sliding window (giới hạn số lượng tin nhắn gần nhất) để tối ưu context length.
    - Hỗ trợ cả SQLite bền vững (`db_path != None`) và in-memory (`db_path == None`).
    - Thread-safe khi có nhiều request đồng thời.
    """

    def __init__(
        self,
        max_history_messages: int = 30,
        db_path: Optional[str] = None,
        pg_url: Optional[str] = None,
    ):
        self._max_history = max(1, int(max_history_messages))
        self._pg_url: Optional[str] = pg_url
        self._db_path: Optional[str] = str(db_path) if db_path else None
        self._storage: Dict[Tuple[str, str], List[ChatMessage]] = {}
        self._session_meta: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._lock = threading.RLock()

        if self._pg_url:
            self._init_schema()
        elif self._db_path:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
            self._init_schema()

    @property
    def _use_db(self) -> bool:
        return bool(self._pg_url or self._db_path)

    def _connect(self) -> UnifiedConnection:
        return UnifiedConnection(pg_url=self._pg_url, sqlite_path=self._db_path)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            if self._pg_url:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS chat_sessions (
                        owner_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        created_at DOUBLE PRECISION NOT NULL,
                        updated_at DOUBLE PRECISION NOT NULL,
                        PRIMARY KEY (owner_id, session_id)
                    );

                    CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner_updated
                        ON chat_sessions (owner_id, updated_at DESC);

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id BIGSERIAL PRIMARY KEY,
                        owner_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        timestamp DOUBLE PRECISION NOT NULL,
                        citations_json TEXT,
                        analytics_json TEXT,
                        FOREIGN KEY (owner_id, session_id)
                            REFERENCES chat_sessions (owner_id, session_id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_chat_messages_owner_session_id
                        ON chat_messages (owner_id, session_id, id);
                    """
                )
            else:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS chat_sessions (
                        owner_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        title TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        updated_at REAL NOT NULL,
                        PRIMARY KEY (owner_id, session_id)
                    );

                    CREATE INDEX IF NOT EXISTS idx_chat_sessions_owner_updated
                        ON chat_sessions (owner_id, updated_at DESC);

                    CREATE TABLE IF NOT EXISTS chat_messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        owner_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        timestamp REAL NOT NULL,
                        citations_json TEXT,
                        analytics_json TEXT,
                        FOREIGN KEY (owner_id, session_id)
                            REFERENCES chat_sessions (owner_id, session_id)
                            ON DELETE CASCADE
                    );

                    CREATE INDEX IF NOT EXISTS idx_chat_messages_owner_session_id
                        ON chat_messages (owner_id, session_id, id);
                    """
                )

    def _append_message(
        self,
        owner_id: Optional[str],
        session_id: str,
        msg: ChatMessage,
        title_candidate: Optional[str] = None,
    ) -> ChatMessage:
        owner_key = _normalize_owner(owner_id)
        now_ts = msg.timestamp

        if self._use_db:
            citations_json = json.dumps(msg.citations or [], ensure_ascii=False)
            analytics_json = (
                json.dumps(msg.analytics, ensure_ascii=False)
                if msg.analytics is not None
                else None
            )
            with self._lock, self._connect() as conn:
                existing = conn.execute(
                    "SELECT title FROM chat_sessions WHERE owner_id = ? AND session_id = ?",
                    (owner_key, session_id),
                ).fetchone()
                if existing is None:
                    initial_title = _make_session_title(title_candidate or msg.content)
                    conn.execute(
                        """
                        INSERT INTO chat_sessions (owner_id, session_id, title, created_at, updated_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (owner_key, session_id, initial_title, now_ts, now_ts),
                    )
                else:
                    conn.execute(
                        "UPDATE chat_sessions SET updated_at = ? WHERE owner_id = ? AND session_id = ?",
                        (now_ts, owner_key, session_id),
                    )

                conn.execute(
                    """
                    INSERT INTO chat_messages (
                        owner_id, session_id, role, content, timestamp, citations_json, analytics_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        owner_key,
                        session_id,
                        msg.role,
                        msg.content,
                        msg.timestamp,
                        citations_json,
                        analytics_json,
                    ),
                )
                self._trim_session_db(conn, owner_key, session_id)
            return msg

        key = (owner_key, session_id)
        with self._lock:
            if key not in self._storage:
                self._storage[key] = []
                self._session_meta[key] = {
                    "title": _make_session_title(title_candidate or msg.content),
                    "created_at": now_ts,
                    "updated_at": now_ts,
                }
            else:
                self._session_meta[key]["updated_at"] = now_ts
            self._storage[key].append(msg)
            self._trim_session_memory(key)
        return msg

    def add_user_message(
        self,
        session_id: str,
        content: str,
        owner_id: Optional[str] = None,
    ) -> ChatMessage:
        """Thêm tin nhắn người dùng vào session của `owner_id`."""
        clean = content.strip()
        msg = ChatMessage(role="user", content=clean)
        return self._append_message(owner_id, session_id, msg, title_candidate=clean)

    def add_assistant_message(
        self,
        session_id: str,
        content: str,
        citations: Optional[List[Dict[str, Any]]] = None,
        analytics: Optional[Dict[str, Any]] = None,
        owner_id: Optional[str] = None,
    ) -> ChatMessage:
        """Thêm câu trả lời của trợ lý kèm nguồn tham khảo và dữ liệu biểu đồ gọn nhẹ (nếu có)."""
        msg = ChatMessage(
            role="assistant",
            content=content.strip(),
            citations=citations or [],
            analytics=analytics,
        )
        return self._append_message(owner_id, session_id, msg)

    def get_history(
        self,
        session_id: str,
        owner_id: Optional[str] = None,
    ) -> List[ChatMessage]:
        """Lấy danh sách các tin nhắn trong session của `owner_id`."""
        owner_key = _normalize_owner(owner_id)
        if self._use_db:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT role, content, timestamp, citations_json, analytics_json
                    FROM chat_messages
                    WHERE owner_id = ? AND session_id = ?
                    ORDER BY id ASC
                    """,
                    (owner_key, session_id),
                ).fetchall()
            messages: List[ChatMessage] = []
            for r in rows:
                try:
                    citations = json.loads(r["citations_json"]) if r["citations_json"] else []
                except Exception:
                    citations = []
                try:
                    analytics = json.loads(r["analytics_json"]) if r["analytics_json"] else None
                except Exception:
                    analytics = None
                messages.append(
                    ChatMessage(
                        role=r["role"],
                        content=str(r["content"]),
                        timestamp=float(r["timestamp"]),
                        citations=citations,
                        analytics=analytics,
                    )
                )
            return messages

        with self._lock:
            return list(self._storage.get((owner_key, session_id), []))

    def get_history_as_dicts(
        self,
        session_id: str,
        owner_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Lấy lịch sử hội thoại dưới dạng danh sách từ điển."""
        return [msg.to_dict() for msg in self.get_history(session_id, owner_id=owner_id)]

    def format_history_for_prompt(
        self,
        session_id: str,
        max_messages: Optional[int] = None,
        owner_id: Optional[str] = None,
    ) -> str:
        """
        Định dạng lịch sử hội thoại thành chuỗi văn bản cho Prompt RAG/LLM.
        """
        history = self.get_history(session_id, owner_id=owner_id)
        if max_messages:
            history = history[-max_messages:]

        formatted_lines: List[str] = []
        for msg in history:
            role_label = "User" if msg.role == "user" else "Assistant"
            formatted_lines.append(f"{role_label}: {msg.content}")
        return "\n".join(formatted_lines)

    def clear_session(
        self,
        session_id: str,
        owner_id: Optional[str] = None,
    ) -> bool:
        """Xóa toàn bộ lịch sử của một session thuộc `owner_id`."""
        owner_key = _normalize_owner(owner_id)
        if self._use_db:
            with self._lock, self._connect() as conn:
                cur = conn.execute(
                    "DELETE FROM chat_sessions WHERE owner_id = ? AND session_id = ?",
                    (owner_key, session_id),
                )
                return cur.rowcount > 0

        key = (owner_key, session_id)
        with self._lock:
            if key in self._storage:
                del self._storage[key]
                self._session_meta.pop(key, None)
                return True
            return False

    def rename_session(
        self,
        session_id: str,
        title: str,
        owner_id: Optional[str] = None,
    ) -> bool:
        """Đổi tên hiển thị của một phiên hội thoại thuộc `owner_id`."""
        clean_title = " ".join((title or "").split())[:120]
        if not clean_title:
            return False
        owner_key = _normalize_owner(owner_id)
        now_ts = time.time()
        if self._use_db:
            with self._lock, self._connect() as conn:
                cur = conn.execute(
                    """
                    UPDATE chat_sessions
                    SET title = ?, updated_at = ?
                    WHERE owner_id = ? AND session_id = ?
                    """,
                    (clean_title, now_ts, owner_key, session_id),
                )
                return cur.rowcount > 0

        key = (owner_key, session_id)
        with self._lock:
            if key not in self._session_meta:
                return False
            self._session_meta[key]["title"] = clean_title
            self._session_meta[key]["updated_at"] = now_ts
            return True

    def list_active_sessions(self, owner_id: Optional[str] = None) -> List[str]:
        """Liệt kê tất cả `session_id` hiện có của `owner_id` (sắp xếp mới nhất trước)."""
        return [item["session_id"] for item in self.list_sessions_summary(owner_id=owner_id)]

    def list_sessions_summary(self, owner_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Liệt kê tóm tắt các phiên hội thoại của `owner_id` kèm tiêu đề và số tin nhắn."""
        owner_key = _normalize_owner(owner_id)
        if self._use_db:
            with self._lock, self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT s.session_id, s.title, s.created_at, s.updated_at,
                           COUNT(m.id) AS message_count
                    FROM chat_sessions s
                    LEFT JOIN chat_messages m
                        ON m.owner_id = s.owner_id AND m.session_id = s.session_id
                    WHERE s.owner_id = ?
                    GROUP BY s.owner_id, s.session_id
                    ORDER BY s.updated_at DESC
                    """,
                    (owner_key,),
                ).fetchall()
            return [
                {
                    "session_id": str(r["session_id"]),
                    "title": str(r["title"]),
                    "message_count": int(r["message_count"]),
                    "created_at": float(r["created_at"]),
                    "updated_at": float(r["updated_at"]),
                }
                for r in rows
            ]

        with self._lock:
            items: List[Dict[str, Any]] = []
            for (o_key, s_id), msgs in self._storage.items():
                if o_key != owner_key:
                    continue
                meta = self._session_meta.get((o_key, s_id), {})
                items.append(
                    {
                        "session_id": s_id,
                        "title": str(meta.get("title") or _make_session_title(msgs[0].content if msgs else "")),
                        "message_count": len(msgs),
                        "created_at": float(meta.get("created_at", 0.0)),
                        "updated_at": float(meta.get("updated_at", 0.0)),
                    }
                )
            items.sort(key=lambda x: x["updated_at"], reverse=True)
            return items

    def get_session_stats(
        self,
        session_id: str,
        owner_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Lấy thông tin tóm tắt của phiên làm việc."""
        history = self.get_history(session_id, owner_id=owner_id)
        return {
            "session_id": session_id,
            "total_messages": len(history),
            "last_active": history[-1].timestamp if history else None,
        }

    def _trim_session_memory(self, key: Tuple[str, str]) -> None:
        if len(self._storage[key]) > self._max_history:
            self._storage[key] = self._storage[key][-self._max_history:]

    def _trim_session_db(self, conn: Any, owner_key: str, session_id: str) -> None:
        conn.execute(
            """
            DELETE FROM chat_messages
            WHERE owner_id = ? AND session_id = ?
              AND id NOT IN (
                  SELECT id FROM chat_messages
                  WHERE owner_id = ? AND session_id = ?
                  ORDER BY id DESC
                  LIMIT ?
              )
            """,
            (owner_key, session_id, owner_key, session_id, self._max_history),
        )


# Global singleton instance for app-wide sharing
_memory_manager_instance: Optional[MemoryManager] = None
_memory_singleton_lock = threading.Lock()


def get_memory_manager() -> MemoryManager:
    """Lấy hoặc khởi tạo instance singleton bền vững (PostgreSQL hoặc SQLite) của MemoryManager."""
    global _memory_manager_instance
    with _memory_singleton_lock:
        if _memory_manager_instance is None:
            pg_url = get_postgres_url()
            if pg_url:
                _memory_manager_instance = MemoryManager(pg_url=pg_url)
            else:
                settings = get_settings()
                _memory_manager_instance = MemoryManager(db_path=settings.APP_USERS_DB_PATH)
        return _memory_manager_instance


def reset_memory_manager(manager: Optional[MemoryManager] = None) -> None:
    """Hỗ trợ test thay thế hoặc reset instance MemoryManager."""
    global _memory_manager_instance
    with _memory_singleton_lock:
        _memory_manager_instance = manager
