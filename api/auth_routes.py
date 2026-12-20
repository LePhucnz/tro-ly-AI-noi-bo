"""
api/auth_routes.py
FastAPI Router cho phân hệ Đăng ký, Đăng nhập, Đổi mật khẩu & Thông tin Tài khoản.
"""

from __future__ import annotations

from typing import Dict
from fastapi import APIRouter, Depends, status

from core.auth_schemas import (
    AuthResponse,
    ChangePasswordRequest,
    LoginRequest,
    RegisterRequest,
    UserPublic,
)
from services.auth_service import (
    get_auth_service,
    get_current_user,
)

router = APIRouter(prefix="/api/v1/auth", tags=["Authentication & Users"])


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Đăng ký tài khoản mới",
    description="Tạo tài khoản mới với lịch sử chat và cơ sở tri thức tách biệt hoàn toàn.",
)
async def register_endpoint(payload: RegisterRequest) -> AuthResponse:
    """Đăng ký tài khoản và trả về JWT Access Token đăng nhập ngay."""
    return get_auth_service().register(payload)


@router.post(
    "/login",
    response_model=AuthResponse,
    summary="Đăng nhập",
    description="Đăng nhập bằng tên đăng nhập hoặc email và mật khẩu.",
)
async def login_endpoint(payload: LoginRequest) -> AuthResponse:
    """Xác thực người dùng và cấp JWT Access Token."""
    return get_auth_service().login(payload)


@router.get(
    "/me",
    response_model=UserPublic,
    summary="Thông tin tài khoản hiện tại",
)
async def get_me_endpoint(
    current_user: UserPublic = Depends(get_current_user),
) -> UserPublic:
    """Trả về thông tin công khai của người dùng đang đăng nhập."""
    return current_user


@router.post(
    "/change-password",
    response_model=AuthResponse,
    summary="Đổi mật khẩu tài khoản",
)
async def change_password_endpoint(
    payload: ChangePasswordRequest,
    current_user: UserPublic = Depends(get_current_user),
) -> AuthResponse:
    """Đổi mật khẩu, thu hồi token cũ và cấp JWT mới cho phiên hiện tại."""
    return get_auth_service().change_password(
        user_id=current_user.user_id,
        current_password=payload.current_password,
        new_password=payload.new_password,
    )


@router.post(
    "/logout",
    summary="Đăng xuất",
)
async def logout_endpoint(
    current_user: UserPublic = Depends(get_current_user),
) -> Dict[str, object]:
    """Vô hiệu hóa toàn bộ token cũ của tài khoản đang đăng nhập."""
    get_auth_service().logout(current_user.user_id)
    return {
        "success": True,
        "message": "Đã đăng xuất thành công.",
    }
