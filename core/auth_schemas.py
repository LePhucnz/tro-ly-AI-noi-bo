"""
core/auth_schemas.py
Pydantic Schemas cho phân hệ Đăng ký, Đăng nhập & Quản lý Người dùng.
"""

from __future__ import annotations

import re
from typing import Optional
from pydantic import BaseModel, Field, field_validator

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9._-]+$")


class RegisterRequest(BaseModel):
    """Yêu cầu đăng ký tài khoản người dùng mới."""
    username: str = Field(..., min_length=3, max_length=40, description="Tên đăng nhập (chỉ gồm chữ, số, ., _, -)")
    password: str = Field(..., min_length=6, max_length=128, description="Mật khẩu tối thiểu 6 ký tự")
    full_name: str = Field(..., min_length=1, max_length=100, description="Họ và tên hiển thị")
    email: Optional[str] = Field(default=None, max_length=120, description="Email liên hệ (tùy chọn)")
    department: Optional[str] = Field(default=None, max_length=100, description="Phòng ban công tác (tùy chọn)")

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        clean = v.strip()
        if len(clean) < 3 or len(clean) > 40:
            raise ValueError("Tên đăng nhập phải từ 3 đến 40 ký tự.")
        if not _USERNAME_RE.match(clean):
            raise ValueError("Tên đăng nhập chỉ được chứa chữ cái không dấu, số và ký tự '.', '_', '-'.")
        return clean

    @field_validator("full_name")
    @classmethod
    def validate_full_name(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Họ và tên không được để trống.")
        return clean

    @field_validator("email")
    @classmethod
    def validate_email(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip().lower()
        if not clean:
            return None
        if "@" not in clean or "." not in clean.split("@")[-1]:
            raise ValueError("Địa chỉ email không hợp lệ.")
        return clean

    @field_validator("department")
    @classmethod
    def validate_department(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        clean = v.strip()
        return clean or None


class LoginRequest(BaseModel):
    """Yêu cầu đăng nhập bằng tên đăng nhập hoặc email."""
    username: str = Field(..., min_length=1, max_length=120, description="Tên đăng nhập hoặc email")
    password: str = Field(..., min_length=1, max_length=128, description="Mật khẩu")

    @field_validator("username")
    @classmethod
    def strip_username(cls, v: str) -> str:
        clean = v.strip()
        if not clean:
            raise ValueError("Vui lòng nhập tên đăng nhập hoặc email.")
        return clean


class ChangePasswordRequest(BaseModel):
    """Yêu cầu đổi mật khẩu tài khoản hiện tại."""
    current_password: str = Field(..., min_length=1, max_length=128, description="Mật khẩu hiện tại")
    new_password: str = Field(..., min_length=6, max_length=128, description="Mật khẩu mới tối thiểu 6 ký tự")


class UserPublic(BaseModel):
    """Thông tin công khai của người dùng (tuyệt đối không chứa password_hash)."""
    user_id: str
    username: str
    full_name: str
    email: Optional[str] = None
    department: Optional[str] = None
    created_at: str
    last_login_at: Optional[str] = None


class AuthResponse(BaseModel):
    """Phản hồi đăng ký / đăng nhập / đổi mật khẩu kèm JWT Access Token."""
    access_token: str
    token_type: str = "bearer"
    expires_in: int = Field(..., description="Thời gian hết hạn tính bằng giây")
    user: UserPublic
