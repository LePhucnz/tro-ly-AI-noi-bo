"""
services/auth_service.py
Dịch vụ Xác thực Người dùng (Đăng ký, Đăng nhập, Đổi mật khẩu, Đăng xuất) bằng Python stdlib + SQLite.
- Băm mật khẩu an toàn với PBKDF2-HMAC-SHA256 (310.000 vòng, salt ngẫu nhiên 16 byte).
- Ký JWT Access Token chuẩn HS256 thuần stdlib kèm token_version để vô hiệu hóa token cũ ngay khi logout/đổi mật khẩu.
- Cung cấp FastAPI Dependencies (`get_current_user`, `get_optional_current_user`) và helper `scope_session_key`.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import HTTPException, Request, status

from core.auth_schemas import (
    AuthResponse,
    LoginRequest,
    RegisterRequest,
    UserPublic,
)
from core.config import get_settings
from core.db import UnifiedConnection, get_postgres_url, is_integrity_error
from core.exceptions import BaseRAGException

PBKDF2_ITERATIONS = 310_000
PBKDF2_ALGO = "sha256"
_SECRET_LOCK = threading.Lock()


# ==============================================================================
# Domain Exceptions cho Auth
# ==============================================================================

class AuthConflictError(BaseRAGException):
    """Lỗi xung đột khi username hoặc email đã tồn tại."""

    def __init__(self, message: str) -> None:
        super().__init__(message=message, error_code="AUTH_CONFLICT", status_code=409)


class AuthInvalidCredentialsError(BaseRAGException):
    """Lỗi sai tài khoản, mật khẩu hoặc token không hợp lệ."""

    def __init__(self, message: str = "Tên đăng nhập hoặc mật khẩu không chính xác.") -> None:
        super().__init__(message=message, error_code="AUTH_INVALID_CREDENTIALS", status_code=401)


# ==============================================================================
# Password Hashing & JWT HS256 Helpers (stdlib thuần)
# ==============================================================================

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def hash_password(password: str) -> str:
    """Băm mật khẩu bằng PBKDF2-HMAC-SHA256 kèm salt ngẫu nhiên 16 bytes."""
    salt = secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac(
        PBKDF2_ALGO,
        password.encode("utf-8"),
        salt,
        PBKDF2_ITERATIONS,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt_b64}${dk_b64}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Kiểm tra mật khẩu khớp với chuỗi băm PBKDF2 theo thời gian hằng (constant-time)."""
    try:
        scheme, iter_str, salt_b64, dk_b64 = stored_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected_dk = base64.b64decode(dk_b64.encode("ascii"))
    except Exception:
        return False

    actual_dk = hashlib.pbkdf2_hmac(
        PBKDF2_ALGO,
        password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(actual_dk, expected_dk)


def _resolve_secret_key(secret_override: Optional[str] = None, db_path: Optional[str] = None) -> str:
    """
    Lấy khóa bí mật ký JWT HS256:
    1. Ưu tiên biến override (nếu test) hoặc `settings.AUTH_SECRET_KEY`.
    2. Nếu chưa cấu hình: đọc hoặc tự sinh khóa 32 bytes lưu bền vững cạnh SQLite DB (`.auth_secret`).
    """
    if secret_override and secret_override.strip():
        return secret_override.strip()

    settings = get_settings()
    env_secret = (settings.AUTH_SECRET_KEY or "").strip()
    if env_secret:
        return env_secret

    resolved_db = Path(db_path or settings.APP_USERS_DB_PATH)
    secret_file = resolved_db.parent / ".auth_secret"
    with _SECRET_LOCK:
        try:
            if secret_file.exists():
                existing = secret_file.read_text(encoding="utf-8").strip()
                if existing:
                    return existing
            secret_file.parent.mkdir(parents=True, exist_ok=True)
            generated = secrets.token_hex(32)
            secret_file.write_text(generated, encoding="utf-8")
            try:
                os.chmod(secret_file, 0o600)
            except OSError:
                pass
            return generated
        except OSError:
            # Fallback cho môi trường serverless read-only (Vercel) khi chưa set AUTH_SECRET_KEY
            pg_url = get_postgres_url()
            if pg_url:
                return hashlib.sha256(f"auth-secret:{pg_url}".encode("utf-8")).hexdigest()
            return secrets.token_hex(32)


def create_access_token(
    user_id: str,
    username: str,
    token_version: int,
    ttl_seconds: int,
    secret_key: str,
) -> str:
    """Ký JWT Access Token HS256 chứa sub, username, ver (token_version), iat, exp."""
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload: Dict[str, Any] = {
        "sub": user_id,
        "username": username,
        "ver": int(token_version),
        "iat": now,
        "exp": now + max(60, int(ttl_seconds)),
        "type": "access",
    }
    header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"


def decode_access_token(token: str, secret_key: str) -> Optional[Dict[str, Any]]:
    """Giải mã và xác thực chữ ký + thời hạn của JWT Access Token HS256."""
    if not token or not isinstance(token, str):
        return None
    parts = token.strip().split(".")
    if len(parts) != 3:
        return None
    header_b64, payload_b64, sig_b64 = parts
    try:
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(secret_key.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            return None

        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        if header.get("alg") != "HS256":
            return None

        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        if payload.get("type") != "access":
            return None
        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            return None
        if not payload.get("sub"):
            return None
        return payload
    except Exception:
        return None


def scope_session_key(session_id: str, user_id: Optional[str]) -> str:
    """Tạo khóa phân tách session_id theo từng người dùng cho SessionDatasetStore."""
    clean_sid = (session_id or "").strip()
    if user_id and user_id.strip():
        return f"u:{user_id.strip()}:{clean_sid}"
    return clean_sid


# ==============================================================================
# AuthService (SQLite WAL mode)
# ==============================================================================

class AuthService:
    """Quản lý tài khoản người dùng và phiên đăng nhập bằng SQLite."""

    def __init__(
        self,
        db_path: Optional[str] = None,
        secret_key: Optional[str] = None,
        token_expire_hours: Optional[int] = None,
    ) -> None:
        settings = get_settings()
        self._pg_url: Optional[str] = get_postgres_url() if db_path is None else None
        self._db_path = str(db_path or settings.APP_USERS_DB_PATH)
        self._secret_override = secret_key
        self._token_expire_hours = (
            token_expire_hours if token_expire_hours is not None else settings.AUTH_TOKEN_EXPIRE_HOURS
        )
        if not self._pg_url:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> UnifiedConnection:
        return UnifiedConnection(pg_url=self._pg_url, sqlite_path=self._db_path)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            if self._pg_url:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        username TEXT NOT NULL,
                        email TEXT,
                        full_name TEXT NOT NULL,
                        department TEXT,
                        password_hash TEXT NOT NULL,
                        token_version INTEGER NOT NULL DEFAULT 1,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        last_login_at TEXT
                    );

                    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_username_lower ON users (LOWER(username));
                    CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_lower ON users (LOWER(email)) WHERE email IS NOT NULL;
                    """
                )
            else:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                        email TEXT UNIQUE COLLATE NOCASE,
                        full_name TEXT NOT NULL,
                        department TEXT,
                        password_hash TEXT NOT NULL,
                        token_version INTEGER NOT NULL DEFAULT 1,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        created_at TEXT NOT NULL,
                        last_login_at TEXT
                    );

                    CREATE INDEX IF NOT EXISTS idx_users_username ON users (username);
                    CREATE INDEX IF NOT EXISTS idx_users_email ON users (email);
                    """
                )

    def _ttl_seconds(self) -> int:
        return max(60, int(self._token_expire_hours) * 3600)

    def _secret(self) -> str:
        return _resolve_secret_key(self._secret_override, self._db_path)

    @staticmethod
    def _row_to_public(row: sqlite3.Row) -> UserPublic:
        return UserPublic(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            full_name=str(row["full_name"]),
            email=row["email"],
            department=row["department"],
            created_at=str(row["created_at"]),
            last_login_at=row["last_login_at"],
        )

    def _build_auth_response(self, row: sqlite3.Row) -> AuthResponse:
        ttl = self._ttl_seconds()
        token = create_access_token(
            user_id=str(row["user_id"]),
            username=str(row["username"]),
            token_version=int(row["token_version"]),
            ttl_seconds=ttl,
            secret_key=self._secret(),
        )
        return AuthResponse(
            access_token=token,
            token_type="bearer",
            expires_in=ttl,
            user=self._row_to_public(row),
        )

    def register(self, payload: RegisterRequest) -> AuthResponse:
        """Đăng ký tài khoản mới và tự động cấp JWT đăng nhập ngay."""
        user_id = uuid.uuid4().hex
        now_iso = _utc_now_iso()
        pw_hash = hash_password(payload.password)

        with self._lock, self._connect() as conn:
            dup_user = conn.execute(
                "SELECT 1 FROM users WHERE LOWER(username) = LOWER(?) LIMIT 1",
                (payload.username,),
            ).fetchone()
            if dup_user is not None:
                raise AuthConflictError(f"Tên đăng nhập '{payload.username}' đã được sử dụng.")

            if payload.email:
                dup_email = conn.execute(
                    "SELECT 1 FROM users WHERE LOWER(email) = LOWER(?) LIMIT 1",
                    (payload.email,),
                ).fetchone()
                if dup_email is not None:
                    raise AuthConflictError(f"Email '{payload.email}' đã được đăng ký.")

            try:
                conn.execute(
                    """
                    INSERT INTO users (
                        user_id, username, email, full_name, department,
                        password_hash, token_version, is_active, created_at, last_login_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, 1, ?, ?)
                    """,
                    (
                        user_id,
                        payload.username,
                        payload.email,
                        payload.full_name,
                        payload.department,
                        pw_hash,
                        now_iso,
                        now_iso,
                    ),
                )
            except Exception as exc:
                if is_integrity_error(exc):
                    raise AuthConflictError("Tên đăng nhập hoặc email đã tồn tại.") from exc
                raise

            row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert row is not None
            return self._build_auth_response(row)

    def login(self, payload: LoginRequest) -> AuthResponse:
        """Đăng nhập bằng username hoặc email (không phân biệt chữ hoa/thường)."""
        identifier = payload.username.strip()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM users
                WHERE LOWER(username) = LOWER(?) OR (email IS NOT NULL AND LOWER(email) = LOWER(?))
                LIMIT 1
                """,
                (identifier, identifier.lower()),
            ).fetchone()

            if row is None or int(row["is_active"]) != 1:
                raise AuthInvalidCredentialsError()
            if not verify_password(payload.password, str(row["password_hash"])):
                raise AuthInvalidCredentialsError()

            now_iso = _utc_now_iso()
            conn.execute(
                "UPDATE users SET last_login_at = ? WHERE user_id = ?",
                (now_iso, str(row["user_id"])),
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (str(row["user_id"]),)).fetchone()
            assert updated is not None
            return self._build_auth_response(updated)

    def get_user_by_token(self, token: str) -> Optional[UserPublic]:
        """Xác thực JWT và đối chiếu `token_version` trong DB."""
        decoded = decode_access_token(token, self._secret())
        if not decoded:
            return None
        user_id = str(decoded.get("sub", ""))
        token_ver = decoded.get("ver")
        if not user_id or token_ver is None:
            return None

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE user_id = ? LIMIT 1",
                (user_id,),
            ).fetchone()
            if row is None or int(row["is_active"]) != 1:
                return None
            if int(row["token_version"]) != int(token_ver):
                return None
            return self._row_to_public(row)

    def change_password(self, user_id: str, current_password: str, new_password: str) -> AuthResponse:
        """Đổi mật khẩu, tăng `token_version` để thu hồi token cũ và cấp token mới."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM users WHERE user_id = ? LIMIT 1", (user_id,)).fetchone()
            if row is None or int(row["is_active"]) != 1:
                raise AuthInvalidCredentialsError("Tài khoản không tồn tại.")
            if not verify_password(current_password, str(row["password_hash"])):
                raise AuthInvalidCredentialsError("Mật khẩu hiện tại không chính xác.")

            new_hash = hash_password(new_password)
            conn.execute(
                """
                UPDATE users
                SET password_hash = ?, token_version = token_version + 1
                WHERE user_id = ?
                """,
                (new_hash, user_id),
            )
            updated = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
            assert updated is not None
            return self._build_auth_response(updated)

    def logout(self, user_id: str) -> None:
        """Tăng `token_version` để vô hiệu hóa toàn bộ token đã cấp cho người dùng."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE users SET token_version = token_version + 1 WHERE user_id = ?",
                (user_id,),
            )


# ==============================================================================
# Singleton & FastAPI Dependencies
# ==============================================================================

_auth_service_instance: Optional[AuthService] = None
_auth_singleton_lock = threading.Lock()


def get_auth_service() -> AuthService:
    """Singleton accessor cho AuthService."""
    global _auth_service_instance
    with _auth_singleton_lock:
        if _auth_service_instance is None:
            _auth_service_instance = AuthService()
        return _auth_service_instance


def reset_auth_service(service: Optional[AuthService] = None) -> None:
    """Hỗ trợ test thay thế hoặc reset instance AuthService."""
    global _auth_service_instance
    with _auth_singleton_lock:
        _auth_service_instance = service


def _extract_bearer_token(request: Request) -> tuple[bool, Optional[str]]:
    """
    Trả về `(has_auth_header, bearer_token)`.
    Phân biệt rõ 'không gửi header' vs 'có gửi header nhưng sai định dạng'.
    """
    auth_header = request.headers.get("Authorization")
    if auth_header is None or not auth_header.strip():
        return False, None
    parts = auth_header.strip().split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
        return True, None
    return True, parts[1].strip()


def get_current_user(request: Request) -> UserPublic:
    """Dependency bắt buộc đăng nhập hợp lệ (luôn trả 401 nếu thiếu/sai token)."""
    has_header, token = _extract_bearer_token(request)
    if not has_header or not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Vui lòng đăng nhập để tiếp tục.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user = get_auth_service().get_user_by_token(token)
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user


def get_optional_current_user(request: Request) -> Optional[UserPublic]:
    """
    Dependency tương thích ngược:
    - Nếu client gửi header `Authorization`: BẮT BUỘC token hợp lệ, nếu sai/hết hạn luôn trả 401.
    - Nếu client KHÔNG gửi header: trả 401 nếu `settings.AUTH_REQUIRED == True`, ngược lại trả None.
    """
    has_header, token = _extract_bearer_token(request)
    if has_header:
        if not token:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        user = get_auth_service().get_user_by_token(token)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Phiên đăng nhập không hợp lệ hoặc đã hết hạn.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return user

    if get_settings().AUTH_REQUIRED:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Yêu cầu đăng nhập để sử dụng API này.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return None
