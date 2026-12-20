"""
services/livekit_service.py
Dịch vụ cấp JWT AccessToken chuẩn LiveKit (HS256) không phụ thuộc thêm SDK nhị phân ngoài stdlib.
Hỗ trợ cả LiveKit Cloud và Self-host livekit-server qua 3 biến môi trường:
LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Dict, Optional

from core.config import get_settings


def _b64url_encode(data: bytes) -> str:
    """Mã hóa Base64url không padding theo chuẩn JWT (RFC 7515)."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    """Giải mã Base64url kèm khôi phục padding."""
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


class LiveKitTokenService:
    """Tạo và kiểm tra JWT AccessToken tương thích LiveKit SFU."""

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        api_secret: Optional[str] = None,
    ) -> None:
        self._override_url = url
        self._override_key = api_key
        self._override_secret = api_secret

    def _resolve_credentials(self) -> tuple[Optional[str], Optional[str], Optional[str]]:
        settings = get_settings()
        url = (self._override_url if self._override_url is not None else settings.LIVEKIT_URL) or None
        key = (self._override_key if self._override_key is not None else settings.LIVEKIT_API_KEY) or None
        secret = (self._override_secret if self._override_secret is not None else settings.LIVEKIT_API_SECRET) or None
        return (
            url.strip() if url else None,
            key.strip() if key else None,
            secret.strip() if secret else None,
        )

    def is_configured(self) -> bool:
        """Kiểm tra đã cấu hình đủ LIVEKIT_URL, LIVEKIT_API_KEY và LIVEKIT_API_SECRET chưa."""
        url, key, secret = self._resolve_credentials()
        return bool(url and key and secret)

    def get_public_url(self) -> Optional[str]:
        """Trả về WebSocket URL công khai của LiveKit nếu đã cấu hình."""
        url, _, _ = self._resolve_credentials()
        return url

    def create_access_token(
        self,
        room_name: str,
        identity: str,
        participant_name: str,
        role: str = "candidate",
        ttl_seconds: int = 7200,
    ) -> Optional[str]:
        """
        Tạo JWT AccessToken chuẩn LiveKit RoomJoin với thuật toán HS256.
        Trả về None nếu chưa cấu hình LiveKit trong .env.
        """
        url, api_key, api_secret = self._resolve_credentials()
        if not (url and api_key and api_secret):
            return None

        now = int(time.time())
        header = {"alg": "HS256", "typ": "JWT"}
        payload: Dict[str, Any] = {
            "exp": now + max(60, int(ttl_seconds)),
            "iss": api_key,
            "nbf": max(0, now - 10),
            "sub": identity,
            "name": participant_name,
            "metadata": json.dumps({"role": role}, ensure_ascii=False),
            "video": {
                "room": room_name,
                "roomJoin": True,
                "canPublish": True,
                "canSubscribe": True,
                "canPublishData": True,
                "roomAdmin": role == "hr",
            },
        }

        header_b64 = _b64url_encode(
            json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
        )
        payload_b64 = _b64url_encode(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        )
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        sig = hmac.new(api_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        return f"{header_b64}.{payload_b64}.{_b64url_encode(sig)}"

    @staticmethod
    def verify_token_for_testing(token: str, api_secret: str) -> Dict[str, Any]:
        """Xác thực chữ ký HS256 và giải mã payload (dùng cho kiểm thử & chẩn đoán)."""
        parts = token.split(".")
        if len(parts) != 3:
            raise ValueError("JWT không đúng định dạng 3 phần.")
        header_b64, payload_b64, sig_b64 = parts
        signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
        expected_sig = hmac.new(api_secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, actual_sig):
            raise ValueError("Chữ ký HMAC HS256 không hợp lệ.")
        return json.loads(_b64url_decode(payload_b64).decode("utf-8"))


_livekit_service = LiveKitTokenService()


def get_livekit_service() -> LiveKitTokenService:
    """Trả về singleton LiveKitTokenService."""
    return _livekit_service
