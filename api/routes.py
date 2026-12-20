"""
api/routes.py
FastAPI Router tiếp nhận request, tích hợp Server-Sent Events (SSE) streaming
thông qua sse-starlette, cung cấp endpoint quản lý phiên và lịch sử hội thoại.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional
import httpx
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from api.schemas import (
    ChatNonStreamingResponse,
    ChatRequest,
    ClearSessionResponse,
    HealthCheckResponse,
    RenameSessionRequest,
    SessionHistoryResponse,
    SessionListResponse,
    SessionMessageSchema,
    SessionSummarySchema,
    StopChatRequest,
)
from core.auth_schemas import UserPublic
from core.config import get_settings
from services.auth_service import get_optional_current_user, scope_session_key
from services.chat_stream_manager import get_chat_stream_manager
from services.memory import get_memory_manager
from services.rag_coordinator import RAGCoordinator
from services.rag_core_interface import get_rag_core
from services.revenue_dataset_store import get_dataset_store

logger = logging.getLogger("api_routes")
router = APIRouter(prefix="/api/v1", tags=["RAG Assistant & Streaming"])


@router.post(
    "/chat/stream",
    summary="SSE Streaming Chat Endpoint",
    description="Stream câu trả lời của AI và danh sách tài liệu tham khảo theo thời gian thực (SSE)",
    response_class=EventSourceResponse,
)
async def chat_stream_endpoint(
    request: Request,
    payload: ChatRequest,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> EventSourceResponse:
    """
    Endpoint chính xử lý Streaming phản hồi theo thời gian thực.
    - Nhận: session_id, query, strategy (similarity/mmr/threshold), k, threshold.
    - Trả về: SSE EventSourceResponse đẩy từng token chữ cái ra client mượt mà như ChatGPT.
    """
    # 1. Kiểm tra tính hợp lệ của query
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nội dung câu hỏi (query) không được để trống.",
        )

    clean_session_id = payload.session_id.strip()
    if not clean_session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mã phiên (session_id) không được để trống.",
        )

    coordinator = RAGCoordinator()
    uid = current_user.user_id if current_user else None
    stream_manager = get_chat_stream_manager()

    # Tách luồng sinh AI ra asyncio.Task độc lập để khi client đóng/đổi tab vẫn chạy đến hết và lưu SQLite
    job, queue = stream_manager.start_job(
        owner_id=uid,
        session_id=clean_session_id,
        event_aiter=coordinator.stream_chat(
            session_id=clean_session_id,
            query=clean_query,
            strategy=payload.strategy,
            k=payload.k,
            threshold=payload.threshold,
            dataset_id=payload.dataset_id,
            user_id=uid,
        ),
    )

    async def event_generator() -> AsyncIterator[dict[str, Any]]:
        """Đọc sự kiện từ background job; nếu client ngắt kết nối chỉ unsubscribe chứ KHÔNG hủy AI."""
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    if await request.is_disconnected():
                        logger.info(
                            "Client rời kết nối SSE của session %s — tác vụ AI vẫn tiếp tục chạy ngầm.",
                            clean_session_id,
                        )
                        break
                    continue

                if item is None:
                    break
                yield item
        except asyncio.CancelledError:
            logger.info("SSE generator bị đóng cho session %s — tác vụ AI vẫn tiếp tục chạy ngầm.", clean_session_id)
        except Exception as exc:
            logger.exception("Lỗi bất thường trong luồng event_generator: %s", exc)
            yield {
                "event": "error",
                "data": f'{{"error": "Lỗi luồng stream: {str(exc)}"}}',
            }
        finally:
            stream_manager.unsubscribe(job, queue)

    return EventSourceResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Chống buffer proxy của NGINX
        },
    )


@router.post(
    "/chat",
    response_model=ChatNonStreamingResponse,
    summary="Non-Streaming Chat Endpoint",
    description="Nhận câu trả lời hoàn chỉnh cùng nguồn tham khảo theo phương thức HTTP đồng bộ",
)
async def chat_sync_endpoint(
    payload: ChatRequest,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> ChatNonStreamingResponse:
    """Endpoint đồng bộ dành cho các client không hỗ trợ SSE streaming."""
    clean_query = payload.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nội dung câu hỏi (query) không được để trống.",
        )

    clean_session_id = payload.session_id.strip()
    if not clean_session_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Mã phiên (session_id) không được để trống.",
        )

    coordinator = RAGCoordinator()
    uid = current_user.user_id if current_user else None
    result = await coordinator.get_response_sync(
        session_id=clean_session_id,
        query=clean_query,
        strategy=payload.strategy,
        k=payload.k,
        threshold=payload.threshold,
        dataset_id=payload.dataset_id,
        user_id=uid,
    )
    return ChatNonStreamingResponse(**result)


@router.post(
    "/chat/stop",
    summary="Dừng chủ động tác vụ AI đang trả lời",
    description="Hủy tác vụ streaming ngầm của phiên chat khi người dùng bấm nút Dừng (Stop).",
)
async def stop_chat_endpoint(
    payload: StopChatRequest,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    """Dừng tác vụ sinh câu trả lời ngầm cho session_id thuộc người dùng hiện tại."""
    clean_sid = payload.session_id.strip()
    uid = current_user.user_id if current_user else None
    stopped = get_chat_stream_manager().stop_job(owner_id=uid, session_id=clean_sid)
    return {
        "session_id": clean_sid,
        "stopped": stopped,
    }


@router.get(
    "/sessions",
    response_model=SessionListResponse,
    summary="Danh sách phiên hội thoại",
    description="Lấy danh sách các session_id hiện đang được lưu trong MemoryManager",
)
async def list_sessions(
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> SessionListResponse:
    """Trả về danh sách các phiên làm việc thuộc về người dùng hiện tại."""
    memory = get_memory_manager()
    uid = current_user.user_id if current_user else None
    summaries = memory.list_sessions_summary(owner_id=uid)
    sessions = [s["session_id"] for s in summaries]
    streaming_sessions = get_chat_stream_manager().list_streaming_sessions(owner_id=uid)
    return SessionListResponse(
        active_sessions=sessions,
        total_sessions=len(sessions),
        sessions=[SessionSummarySchema(**s) for s in summaries],
        streaming_sessions=streaming_sessions,
    )


@router.get(
    "/sessions/{session_id}/history",
    response_model=SessionHistoryResponse,
    summary="Lịch sử hội thoại của một phiên",
    description="Truy xuất toàn bộ danh sách tin nhắn và nguồn tham khảo của một session_id",
)
async def get_session_history(
    session_id: str,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> SessionHistoryResponse:
    """Lấy chi tiết lịch sử tin nhắn của session thuộc người dùng hiện tại."""
    memory = get_memory_manager()
    uid = current_user.user_id if current_user else None
    history = memory.get_history(session_id=session_id, owner_id=uid)
    return SessionHistoryResponse(
        session_id=session_id,
        total_messages=len(history),
        messages=[
            SessionMessageSchema(
                role=m.role,
                content=m.content,
                timestamp=m.timestamp,
                citations=m.citations,
                analytics=m.analytics,
            )
            for m in history
        ],
    )


@router.patch(
    "/sessions/{session_id}",
    summary="Đổi tên hiển thị của phiên hội thoại",
)
async def rename_session(
    session_id: str,
    payload: RenameSessionRequest,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> Dict[str, Any]:
    """Đổi tiêu đề hiển thị cho một phiên chat thuộc người dùng hiện tại."""
    memory = get_memory_manager()
    uid = current_user.user_id if current_user else None
    updated = memory.rename_session(session_id=session_id, title=payload.title, owner_id=uid)
    if not updated:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Không tìm thấy phiên hội thoại.",
        )
    return {
        "session_id": session_id,
        "title": " ".join(payload.title.split())[:120],
        "updated": True,
    }


@router.delete(
    "/sessions/{session_id}",
    response_model=ClearSessionResponse,
    summary="Xóa phiên hội thoại",
    description="Xóa sạch lịch sử trao đổi của session_id khỏi bộ nhớ",
)
async def clear_session(
    session_id: str,
    current_user: Optional[UserPublic] = Depends(get_optional_current_user),
) -> ClearSessionResponse:
    """Xóa bỏ phiên làm việc của người dùng hiện tại."""
    memory = get_memory_manager()
    uid = current_user.user_id if current_user else None
    get_chat_stream_manager().stop_job(owner_id=uid, session_id=session_id)
    cleared = memory.clear_session(session_id, owner_id=uid)
    get_dataset_store().clear_session_datasets(scope_session_key(session_id, uid))
    return ClearSessionResponse(
        session_id=session_id,
        cleared=cleared,
        message="Đã xóa lịch sử phiên thành công." if cleared else "Phiên không tồn tại hoặc đã được xóa trước đó.",
    )


@router.get(
    "/health",
    response_model=HealthCheckResponse,
    summary="Kiểm tra trạng thái hệ thống",
)
async def health_check() -> HealthCheckResponse:
    """Kiểm tra tình trạng hoạt động của API và RAG backend."""
    memory = get_memory_manager()
    rag_core = get_rag_core()
    return HealthCheckResponse(
        status="healthy",
        active_sessions_count=len(memory.list_active_sessions()),
        rag_core=rag_core.__class__.__name__,
    )


class LLMConfigUpdateRequest(BaseModel):
    """Yêu cầu cập nhật cấu hình Model AI."""
    llm_provider: str = Field(..., description="Nhà cung cấp: mock, openai, gemini, ollama")
    llm_model_name: str = Field(..., description="Tên model AI")
    save_to_env: bool = Field(default=True, description="Lưu cấu hình vào tệp .env")


def _update_env_file(updates: Dict[str, str], env_path: Path = Path(".env")) -> bool:
    """Cập nhật các khóa cấu hình trong tệp .env mà vẫn giữ nguyên cấu trúc và ghi chú."""
    if not env_path.exists():
        return False
    lines = env_path.read_text(encoding="utf-8").splitlines()
    remaining = dict(updates)
    new_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in remaining:
            new_lines.append(f"{key}={remaining.pop(key)}")
        else:
            new_lines.append(line)
    for k, v in remaining.items():
        new_lines.append(f"{k}={v}")
    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return True


@router.get(
    "/llm/config",
    summary="Lấy cấu hình Model AI (.env & Ollama)",
)
async def get_llm_config() -> Dict[str, Any]:
    """Trả về cấu hình LLM hiện tại từ .env và danh sách model đã tải từ Ollama."""
    settings = get_settings()
    ollama_host = getattr(settings, "OLLAMA_HOST", "http://localhost:11434")
    ollama_models: List[str] = []
    ollama_online = False

    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{ollama_host.rstrip('/')}/api/tags")
            if resp.status_code == 200:
                ollama_online = True
                data = resp.json()
                for m in data.get("models", []):
                    name = m.get("name")
                    if name:
                        ollama_models.append(name)
    except Exception:
        pass

    env_options: List[Dict[str, str]] = []
    if settings.OPENAI_API_KEY and not settings.OPENAI_API_KEY.startswith("your_"):
        env_options.append({"provider": "openai", "model": "gpt-4o-mini", "label": "OpenAI (.env) • gpt-4o-mini"})
        env_options.append({"provider": "openai", "model": "gpt-4o", "label": "OpenAI (.env) • gpt-4o"})
    if settings.GOOGLE_API_KEY and not settings.GOOGLE_API_KEY.startswith("your_"):
        env_options.append({"provider": "gemini", "model": "gemini-2.5-flash", "label": "Google Gemini (.env) • gemini-2.5-flash"})
        env_options.append({"provider": "gemini", "model": "gemini-2.5-pro", "label": "Google Gemini (.env) • gemini-2.5-pro"})

    # Đảm bảo model đang cấu hình trong .env luôn xuất hiện trong danh sách
    current_pair = (settings.LLM_PROVIDER.lower(), settings.LLM_MODEL_NAME)
    if current_pair[0] in {"openai", "gemini"} and not any(
        (o["provider"], o["model"]) == current_pair for o in env_options
    ):
        env_options.insert(0, {
            "provider": current_pair[0],
            "model": current_pair[1],
            "label": f"{current_pair[0].title()} (.env) • {current_pair[1]}",
        })

    for m_name in ollama_models:
        env_options.append({"provider": "ollama", "model": m_name, "label": f"Ollama Local • {m_name}"})

    env_options.append({"provider": "mock", "model": "mock", "label": "Mock (Offline Demo • Không gọi LLM)"})

    return {
        "llm_provider": settings.LLM_PROVIDER,
        "llm_model_name": settings.LLM_MODEL_NAME,
        "ollama_online": ollama_online,
        "ollama_models": ollama_models,
        "options": env_options,
    }


@router.post(
    "/llm/config",
    summary="Cập nhật Model AI đang sử dụng",
)
async def update_llm_config(payload: LLMConfigUpdateRequest) -> Dict[str, Any]:
    """Chuyển đổi LLM_PROVIDER / LLM_MODEL_NAME trực tiếp và lưu vào tệp .env."""
    provider = payload.llm_provider.strip().lower()
    if provider not in {"mock", "openai", "gemini", "ollama"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="llm_provider phải là một trong: mock, openai, gemini, ollama.",
        )

    model_name = payload.llm_model_name.strip()
    if not model_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="llm_model_name không được để trống.",
        )

    os.environ["LLM_PROVIDER"] = provider
    os.environ["LLM_MODEL_NAME"] = model_name
    saved_to_env = False
    if payload.save_to_env:
        saved_to_env = _update_env_file({"LLM_PROVIDER": provider, "LLM_MODEL_NAME": model_name})

    get_settings.cache_clear()
    new_settings = get_settings()

    return {
        "success": True,
        "llm_provider": new_settings.LLM_PROVIDER,
        "llm_model_name": new_settings.LLM_MODEL_NAME,
        "saved_to_env": saved_to_env,
        "message": f"Đã chuyển sang model '{new_settings.LLM_MODEL_NAME}' ({new_settings.LLM_PROVIDER}).",
    }

