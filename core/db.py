"""
core/db.py
Lớp trừu tượng kết nối CSDL thống nhất hỗ trợ cả PostgreSQL (Neon/Vercel via psycopg)
và SQLite cục bộ (mặc định cho development và unit tests).
"""

from __future__ import annotations

import logging
import re
import sqlite3
from pathlib import Path
from typing import Any, Optional, Sequence

from core.config import get_settings

logger = logging.getLogger(__name__)

try:
    import psycopg
    from psycopg.rows import dict_row
    _HAS_PSYCOPG = True
except ImportError:
    psycopg = None  # type: ignore
    dict_row = None  # type: ignore
    _HAS_PSYCOPG = False


def has_psycopg() -> bool:
    return _HAS_PSYCOPG


def get_postgres_url() -> Optional[str]:
    """Trả về chuỗi kết nối PostgreSQL từ cấu hình/env nếu có và psycopg sẵn sàng."""
    url = get_settings().get_database_url()
    if url and (url.startswith("postgres://") or url.startswith("postgresql://")):
        return url
    return None


def is_integrity_error(exc: Exception) -> bool:
    """Kiểm tra lỗi vi phạm ràng buộc UNIQUE/FOREIGN KEY cho cả SQLite và PostgreSQL."""
    if isinstance(exc, sqlite3.IntegrityError):
        return True
    if _HAS_PSYCOPG and psycopg is not None:
        if isinstance(exc, psycopg.IntegrityError):
            return True
    return False


def _qmark_to_pyformat(sql: str) -> str:
    """Chuyển placeholder `?` kiểu SQLite sang `%s` kiểu psycopg (bỏ qua trong chuỗi nháy đơn)."""
    out: list[str] = []
    in_single = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'":
            out.append(ch)
            if in_single and i + 1 < n and sql[i + 1] == "'":
                out.append("'")
                i += 2
                continue
            in_single = not in_single
        elif ch == "?" and not in_single:
            out.append("%s")
        elif ch == "%" and not in_single:
            out.append("%%")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


class UnifiedConnection:
    """
    Wrapper mỏng thống nhất API giữa `sqlite3.Connection` và `psycopg.Connection`:
    - Hỗ trợ context manager (`with conn:`) tự commit / rollback và đóng kết nối.
    - Hỗ trợ `.execute(sql, params)` với placeholder `?` và trả về cursor hỗ trợ `.fetchone()`, `.fetchall()`, `.rowcount`.
    - Hỗ trợ `.executescript(sql)` cho khởi tạo schema.
    - Các dòng trả về đều hỗ trợ truy cập theo tên cột `row["col"]`.
    """

    def __init__(self, *, pg_url: Optional[str] = None, sqlite_path: Optional[str] = None) -> None:
        self.is_postgres = bool(pg_url)
        if pg_url:
            if not _HAS_PSYCOPG or psycopg is None:
                raise RuntimeError("Cần cài đặt `psycopg[binary]` để kết nối PostgreSQL (Neon).")
            self._conn: Any = psycopg.connect(pg_url, row_factory=dict_row)
        else:
            assert sqlite_path is not None
            Path(sqlite_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(sqlite_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            self._conn = conn

    def execute(self, sql: str, params: Sequence[Any] = ()) -> Any:
        if self.is_postgres:
            pg_sql = _qmark_to_pyformat(sql)
            return self._conn.execute(pg_sql, params or None)
        return self._conn.execute(sql, params)

    def executescript(self, script: str) -> None:
        if self.is_postgres:
            # Tách từng câu lệnh SQL an toàn theo dấu ';' kết thúc câu
            statements = [s.strip() for s in re.split(r";\s*(?:\n|$)", script) if s.strip()]
            for stmt in statements:
                self._conn.execute(stmt)
        else:
            self._conn.executescript(script)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        try:
            self._conn.close()
        except Exception:
            pass

    def __enter__(self) -> "UnifiedConnection":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            if exc_type is None:
                self._conn.commit()
            else:
                self._conn.rollback()
        finally:
            self.close()
