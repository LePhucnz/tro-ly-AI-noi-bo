"""
api/interview_routes.py
FastAPI REST & WebSocket Router cho phân hệ Phỏng vấn Trực tiếp cùng AI:
- Tạo phòng họp phỏng vấn, cấp token LiveKit & phân quyền tách biệt HR vs Ứng viên.
- Stream transcript hai chiều theo thời gian thực qua WebSocket.
- Chấm điểm trực tiếp & gợi ý câu hỏi chỉ gửi riêng tới socket của HR.
- Tổng hợp báo cáo đánh giá cuối buổi và TTS/STT tiếng Việt.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import logging
import secrets
import threading
import uuid
from typing import Any, Dict, List, Literal, Optional, Set
from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)

from core.config import get_settings
from core.exceptions import InterviewAccessDeniedError, InterviewRoomNotFoundError
from core.interview_schemas import (
    InterviewConfigResponse,
    InterviewCreateRequest,
    InterviewMode,
    InterviewReport,
    InterviewRoomDetail,
    InterviewRoomSummary,
    InterviewStatus,
    JoinRoomTokenResponse,
    ProctoringEventRequest,
    ProctoringEventType,
    SpeakerRole,
    TranscriptTurnRequest,
    TTSRequest,
    utc_now_iso,
)
from services.interview_evaluator import get_interview_evaluator
from services.interview_speech import (
    has_server_stt,
    synthesize_speech_mp3,
    transcribe_audio_bytes_detailed,
)
from services.interview_store import get_interview_store
from services.livekit_service import get_livekit_service

logger = logging.getLogger("api_interview_routes")
router = APIRouter(prefix="/api/v1/interview", tags=["Live AI Interview"])


def _verify_hr_access(request: Request) -> None:
    """Bảo vệ các API quản trị phòng của HR bằng X-HR-API-Key khi biến HR_API_KEY được cấu hình."""
    hr_key = (get_settings().HR_API_KEY or "").strip()
    if not hr_key:
        return
    provided = (
        request.headers.get("X-HR-API-Key")
        or request.query_params.get("hr_key")
        or ""
    ).strip()
    if not provided or not secrets.compare_digest(provided, hr_key):
        raise InterviewAccessDeniedError(
            "Thiếu hoặc sai khóa quản trị HR (header X-HR-API-Key)."
        )


class _InterviewConnectionHub:
    """Quản lý kết nối WebSocket theo từng phòng họp và tách biệt vai trò HR vs Ứng viên."""

    def __init__(self) -> None:
        self._rooms: Dict[
            str, Dict[WebSocket, tuple[Literal["hr", "candidate"], asyncio.AbstractEventLoop]]
        ] = {}
        self._lock = threading.RLock()

    async def register(
        self,
        room_id: str,
        websocket: WebSocket,
        role: Literal["hr", "candidate"],
    ) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            self._rooms.setdefault(room_id, {})[websocket] = (role, loop)

    async def unregister(self, room_id: str, websocket: WebSocket) -> None:
        with self._lock:
            conns = self._rooms.get(room_id)
            if not conns:
                return
            conns.pop(websocket, None)
            if not conns:
                self._rooms.pop(room_id, None)

    async def broadcast(
        self,
        room_id: str,
        payload: Dict[str, Any],
        roles: Optional[Set[Literal["hr", "candidate"]]] = None,
    ) -> None:
        target_roles = roles or {"hr", "candidate"}
        current_loop = asyncio.get_running_loop()
        with self._lock:
            targets = [
                (ws, ws_loop)
                for ws, (ws_role, ws_loop) in self._rooms.get(room_id, {}).items()
                if ws_role in target_roles
            ]
        dead: List[WebSocket] = []
        for ws, ws_loop in targets:
            try:
                if ws_loop is current_loop:
                    await ws.send_json(payload)
                else:
                    fut = asyncio.run_coroutine_threadsafe(ws.send_json(payload), ws_loop)
                    await asyncio.wrap_future(fut)
            except Exception:
                dead.append(ws)
        for ws in dead:
            await self.unregister(room_id, ws)


_hub = _InterviewConnectionHub()


def _compute_elapsed_sec(started_at: Optional[str], explicit_sec: Optional[float]) -> Optional[float]:
    if explicit_sec is not None:
        return max(0.0, float(explicit_sec))
    if not started_at:
        return None
    try:
        start_dt = datetime.fromisoformat(started_at)
        now_dt = datetime.now(timezone.utc)
        return max(0.0, round((now_dt - start_dt).total_seconds(), 2))
    except Exception:
        return None


async def _ensure_ai_opening_question(room_id: str) -> Optional[Dict[str, Any]]:
    """Ở chế độ AI Interviewer, tự động phát câu hỏi mở đầu nếu phòng chưa có phát biểu nào."""
    store = get_interview_store()
    evaluator = get_interview_evaluator()
    room = store.get_room(room_id)
    if room.mode != InterviewMode.AI_INTERVIEWER:
        return None
    if room.transcripts:
        return None

    ai_text, next_idx, is_finished = await evaluator.generate_ai_interviewer_reply(
        room=room,
        transcripts=[],
        live_eval=room.live_evaluation,
    )
    store.update_question_progress(room_id, next_idx)
    ai_entry = store.append_transcript(
        room_id=room_id,
        speaker=SpeakerRole.AI,
        speaker_name="AI Phỏng vấn",
        text=ai_text,
        timestamp_sec=0.0,
    )
    payload = {
        "type": "ai_question",
        "text": ai_text,
        "question_idx": next_idx,
        "is_finished": is_finished,
        "entry": ai_entry.model_dump(),
    }
    await _hub.broadcast(room_id, {"type": "transcript", "entry": ai_entry.model_dump()})
    await _hub.broadcast(room_id, payload)
    return payload


async def _complete_interview(room_id: str) -> InterviewReport:
    """Chốt buổi phỏng vấn, tạo báo cáo HR và thông báo tách biệt theo vai trò."""
    store = get_interview_store()
    evaluator = get_interview_evaluator()
    room = store.get_room(room_id)
    if room.final_report is not None and room.status == InterviewStatus.COMPLETED:
        return room.final_report

    report = evaluator.generate_final_report(
        room=room,
        transcripts=room.transcripts,
        live_eval=room.live_evaluation,
    )
    store.save_final_report(room_id, report)

    await _hub.broadcast(
        room_id,
        {"type": "interview_completed", "report": report.model_dump()},
        roles={"hr"},
    )
    await _hub.broadcast(
        room_id,
        {
            "type": "interview_completed",
            "message": "Buổi phỏng vấn đã kết thúc. Cảm ơn bạn đã tham gia!",
        },
        roles={"candidate"},
    )
    return report


async def _record_proctoring_event(
    room_id: str,
    event_type: ProctoringEventType,
    severity: Literal["low", "medium", "high"],
    title: str,
    detail: str,
    duration_sec: float = 0.0,
    timestamp_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Lưu sự kiện giám sát trung thực và gửi cảnh báo thời gian thực CHỈ tới socket của HR."""
    store = get_interview_store()
    evaluator = get_interview_evaluator()
    room = store.get_room(room_id)
    elapsed = _compute_elapsed_sec(room.started_at, timestamp_sec)
    event = store.append_proctoring_event(
        room_id=room_id,
        event_type=event_type,
        severity=severity,
        title=title,
        detail=detail,
        duration_sec=duration_sec,
        timestamp_sec=elapsed,
    )
    refreshed = store.get_room(room_id)
    integrity = evaluator.compute_integrity_summary(refreshed.proctoring_events)
    updated_eval = refreshed.live_evaluation.model_copy(deep=True)
    updated_eval.integrity = integrity
    updated_eval.updated_at = utc_now_iso()
    store.update_live_evaluation(room_id, updated_eval)

    await _hub.broadcast(
        room_id,
        {
            "type": "proctoring_alert",
            "event": event.model_dump(),
            "integrity": integrity.model_dump(),
            "live_evaluation": updated_eval.model_dump(),
        },
        roles={"hr"},
    )
    return {"recorded": True, "event_id": event.id}


async def _handle_final_turn(
    room_id: str,
    role: Literal["hr", "candidate"],
    text: str,
    speaker_override: Optional[SpeakerRole] = None,
    timestamp_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Xử lý trọn vẹn một lượt phát biểu: lưu DB -> broadcast transcript -> chấm live (chỉ HR) -> AI hỏi tiếp."""
    store = get_interview_store()
    evaluator = get_interview_evaluator()
    room = store.get_room(room_id)

    if room.status == InterviewStatus.WAITING:
        room = store.update_room_status(room_id, InterviewStatus.IN_PROGRESS, started_at=utc_now_iso())

    if speaker_override is not None:
        # Ứng viên không thể giả mạo lượt nói của HR hoặc AI
        if role == "candidate" and speaker_override != SpeakerRole.CANDIDATE:
            raise InterviewAccessDeniedError("Ứng viên chỉ có quyền gửi lượt phát biểu của chính mình.")
        speaker = speaker_override
    else:
        speaker = SpeakerRole.CANDIDATE if role == "candidate" else SpeakerRole.HR

    speaker_name = (
        room.candidate_name
        if speaker == SpeakerRole.CANDIDATE
        else ("AI Phỏng vấn" if speaker == SpeakerRole.AI else "HR / Người phỏng vấn")
    )
    elapsed = _compute_elapsed_sec(room.started_at, timestamp_sec)
    entry = store.append_transcript(
        room_id=room_id,
        speaker=speaker,
        speaker_name=speaker_name,
        text=text,
        timestamp_sec=elapsed,
    )
    await _hub.broadcast(room_id, {"type": "transcript", "entry": entry.model_dump()})

    refreshed_room = store.get_room(room_id)
    if speaker == SpeakerRole.CANDIDATE:
        suspicion = evaluator.detect_ai_reading_suspicion(
            refreshed_room.transcripts,
            entry,
            refreshed_room.proctoring_events,
        )
        if suspicion:
            await _record_proctoring_event(
                room_id=room_id,
                event_type=ProctoringEventType.AI_READING_SUSPECTED,
                severity="medium",
                title=suspicion[0],
                detail=suspicion[1],
                timestamp_sec=entry.timestamp_sec,
            )
            refreshed_room = store.get_room(room_id)

    cv_raw = store.get_cv_raw_text(room_id)
    live_eval = await evaluator.evaluate_turn(
        room=refreshed_room,
        transcripts=refreshed_room.transcripts,
        latest_turn=entry,
        cv_raw_text=cv_raw,
    )
    store.update_live_evaluation(room_id, live_eval)
    await _hub.broadcast(
        room_id,
        {"type": "evaluation_update", "live_evaluation": live_eval.model_dump()},
        roles={"hr"},
    )

    ai_payload: Optional[Dict[str, Any]] = None
    final_report: Optional[InterviewReport] = None
    if refreshed_room.mode == InterviewMode.AI_INTERVIEWER and speaker == SpeakerRole.CANDIDATE:
        ai_text, next_idx, is_finished = await evaluator.generate_ai_interviewer_reply(
            room=refreshed_room,
            transcripts=refreshed_room.transcripts,
            live_eval=live_eval,
        )
        store.update_question_progress(room_id, next_idx)
        ai_entry = store.append_transcript(
            room_id=room_id,
            speaker=SpeakerRole.AI,
            speaker_name="AI Phỏng vấn",
            text=ai_text,
            timestamp_sec=round(entry.timestamp_sec + 1.5, 2),
        )
        await _hub.broadcast(room_id, {"type": "transcript", "entry": ai_entry.model_dump()})
        ai_payload = {
            "type": "ai_question",
            "text": ai_text,
            "question_idx": next_idx,
            "is_finished": is_finished,
            "entry": ai_entry.model_dump(),
        }
        await _hub.broadcast(room_id, ai_payload)
        if is_finished:
            final_report = await _complete_interview(room_id)

    return {
        "entry": entry.model_dump(),
        "live_evaluation": live_eval.model_dump() if role == "hr" else None,
        "ai_reply": ai_payload,
        "final_report": final_report.model_dump() if (final_report and role == "hr") else None,
    }


@router.get(
    "/config",
    response_model=InterviewConfigResponse,
    summary="Kiểm tra trạng thái LiveKit, STT và TTS cho Phỏng vấn AI",
)
async def get_interview_config() -> InterviewConfigResponse:
    """Trả về thông tin cấu hình công khai (không lộ API secret)."""
    settings = get_settings()
    livekit = get_livekit_service()
    deepgram_key = (settings.DEEPGRAM_API_KEY or "").strip()
    return InterviewConfigResponse(
        livekit_configured=livekit.is_configured(),
        livekit_url=livekit.get_public_url(),
        stt_provider=(settings.INTERVIEW_STT_PROVIDER or "browser").strip().lower(),
        deepgram_configured=bool(deepgram_key and not deepgram_key.startswith("your_")),
        server_stt_available=has_server_stt(),
        tts_provider=(settings.INTERVIEW_TTS_PROVIDER or "edge").strip().lower(),
        tts_voice=settings.INTERVIEW_TTS_VOICE or "vi-VN-HoaiMyNeural",
        hr_auth_enabled=bool((settings.HR_API_KEY or "").strip()),
        public_base_url=(settings.INTERVIEW_PUBLIC_BASE_URL or "").strip() or None,
    )


@router.post(
    "/rooms",
    response_model=InterviewRoomDetail,
    dependencies=[Depends(_verify_hr_access)],
    summary="Tạo phòng phỏng vấn AI / Google Meet mới",
)
async def create_interview_room(payload: InterviewCreateRequest) -> InterviewRoomDetail:
    """Tạo phòng phỏng vấn mới, lấy ngữ cảnh công ty từ RAG và sinh bộ câu hỏi chuẩn hóa."""
    evaluator = get_interview_evaluator()
    store = get_interview_store()

    company_context = evaluator.fetch_company_culture_context(
        job_title=payload.criteria.job_title,
        culture_query=payload.company_culture_query,
    )
    question_plan = evaluator.build_question_plan(
        criteria=payload.criteria,
        initial_questions=payload.initial_questions,
        cv_summary=payload.cv_summary,
        company_context=company_context,
    )
    initial_eval = evaluator.initialize_live_evaluation(payload.criteria, question_plan)
    return store.create_room(
        req=payload,
        question_plan=question_plan,
        company_context=company_context,
        initial_eval=initial_eval,
    )


@router.get(
    "/rooms",
    response_model=List[InterviewRoomSummary],
    dependencies=[Depends(_verify_hr_access)],
    summary="Liệt kê danh sách phòng phỏng vấn",
)
async def list_interview_rooms() -> List[InterviewRoomSummary]:
    """Trả về danh sách các phòng phỏng vấn đã tạo cho HR."""
    return get_interview_store().list_rooms()


@router.get(
    "/rooms/{room_id}",
    response_model=InterviewRoomDetail,
    dependencies=[Depends(_verify_hr_access)],
    summary="Xem chi tiết phòng phỏng vấn (dành cho HR)",
)
async def get_interview_room(room_id: str) -> InterviewRoomDetail:
    """Lấy toàn bộ thông tin phòng, transcript, điểm live và báo cáo (chỉ HR)."""
    return get_interview_store().get_room(room_id)


@router.delete(
    "/rooms/{room_id}",
    dependencies=[Depends(_verify_hr_access)],
    summary="Xóa phòng phỏng vấn",
)
async def delete_interview_room(room_id: str) -> Dict[str, Any]:
    """Xóa phòng phỏng vấn khỏi SQLite."""
    deleted = get_interview_store().delete_room(room_id)
    if not deleted:
        raise InterviewRoomNotFoundError(room_id)
    return {"deleted": True, "room_id": room_id}


@router.get(
    "/rooms/{room_id}/join",
    response_model=JoinRoomTokenResponse,
    summary="Xác thực token vào phòng họp & cấp LiveKit AccessToken",
)
async def join_interview_room(
    room_id: str,
    token: str = Query(..., description="Mã truy cập phòng họp của HR hoặc Ứng viên"),
) -> JoinRoomTokenResponse:
    """
    Xác thực token của HR hoặc Ứng viên.
    Ứng viên chỉ nhận thông tin phòng họp tối thiểu và không bao giờ thấy hr_token hay bảng điểm.
    """
    store = get_interview_store()
    role = store.verify_token_role(room_id, token)
    room = store.get_room(room_id)
    settings = get_settings()
    livekit = get_livekit_service()

    participant_name = "HR Phỏng vấn" if role == "hr" else room.candidate_name
    identity = f"{role}-{room.room_id}-{uuid.uuid4().hex[:6]}"
    lk_token = livekit.create_access_token(
        room_name=room.room_id,
        identity=identity,
        participant_name=participant_name,
        role=role,
    )
    current_q = (
        room.question_plan[room.current_question_idx]
        if room.question_plan and 0 <= room.current_question_idx < len(room.question_plan)
        else None
    )

    return JoinRoomTokenResponse(
        room_id=room.room_id,
        role=role,
        participant_name=participant_name,
        candidate_name=room.candidate_name,
        job_title=room.criteria.job_title,
        mode=room.mode,
        status=room.status,
        livekit_configured=livekit.is_configured(),
        livekit_url=livekit.get_public_url(),
        livekit_token=lk_token,
        stt_provider=(settings.INTERVIEW_STT_PROVIDER or "browser").strip().lower(),
        server_stt_available=has_server_stt(),
        tts_provider=(settings.INTERVIEW_TTS_PROVIDER or "edge").strip().lower(),
        current_question=current_q if (role == "hr" or room.mode == InterviewMode.AI_INTERVIEWER) else None,
        transcripts=room.transcripts,
        question_plan=room.question_plan if role == "hr" else [],
        live_evaluation=room.live_evaluation if role == "hr" else None,
        final_report=room.final_report if role == "hr" else None,
        criteria=room.criteria if role == "hr" else None,
    )


@router.post(
    "/rooms/{room_id}/start",
    summary="Bắt đầu buổi phỏng vấn (kích hoạt câu hỏi mở đầu ở chế độ AI Interviewer)",
)
async def start_interview_room(
    room_id: str,
    token: str = Query(..., description="Mã truy cập phòng họp"),
) -> Dict[str, Any]:
    """Chuyển phòng sang trạng thái IN_PROGRESS và phát câu hỏi đầu tiên nếu AI chủ trì."""
    store = get_interview_store()
    role = store.verify_token_role(room_id, token)
    room = store.get_room(room_id)
    if room.status == InterviewStatus.WAITING:
        room = store.update_room_status(room_id, InterviewStatus.IN_PROGRESS, started_at=utc_now_iso())

    opening = await _ensure_ai_opening_question(room_id)
    refreshed = store.get_room(room_id)
    return {
        "room_id": room_id,
        "status": refreshed.status.value,
        "role": role,
        "ai_opening": opening,
    }


@router.post(
    "/rooms/{room_id}/turns",
    summary="Gửi lượt phát biểu vào transcript và kích hoạt chấm điểm live",
)
async def submit_interview_turn(
    room_id: str,
    payload: TranscriptTurnRequest,
    token: str = Query(..., description="Mã truy cập phòng họp"),
) -> Dict[str, Any]:
    """Cơ chế REST tương đương WebSocket transcript_final (dùng fallback hoặc test)."""
    store = get_interview_store()
    role = store.verify_token_role(room_id, token)
    return await _handle_final_turn(
        room_id=room_id,
        role=role,
        text=payload.text,
        speaker_override=payload.speaker,
        timestamp_sec=payload.timestamp_sec,
    )


@router.post(
    "/rooms/{room_id}/end",
    response_model=InterviewReport,
    summary="Kết thúc phỏng vấn và xuất báo cáo đánh giá tổng hợp",
)
async def end_interview_room(
    room_id: str,
    token: str = Query(..., description="Mã truy cập phòng họp của HR"),
) -> InterviewReport:
    """Chốt phòng họp và tạo báo cáo đánh giá tổng thể (chỉ HR được phép kết thúc sớm)."""
    role = get_interview_store().verify_token_role(room_id, token)
    if role != "hr":
        raise InterviewAccessDeniedError("Chỉ HR mới có quyền kết thúc cuộc phỏng vấn và xem báo cáo.")
    return await _complete_interview(room_id)


@router.post(
    "/rooms/{room_id}/leave",
    summary="Rời phòng phỏng vấn (hỗ trợ cả Ứng viên lẫn HR)",
)
async def leave_interview_room(
    room_id: str,
    token: str = Query(..., description="Mã truy cập phòng họp"),
) -> Dict[str, Any]:
    """
    Cho phép ứng viên rời phòng sạch sẽ:
    - Gửi thông báo `participant_left` tới HR.
    - Nếu ở chế độ AI chủ trì (`ai_interviewer`), tự động chốt buổi và sinh báo cáo cho HR
      nhưng KHÔNG bao giờ trả báo cáo cho ứng viên.
    """
    store = get_interview_store()
    role = store.verify_token_role(room_id, token)
    room = store.get_room(room_id)

    if role == "candidate":
        await _hub.broadcast(
            room_id,
            {
                "type": "participant_left",
                "role": "candidate",
                "participant_name": room.candidate_name,
                "message": f"Ứng viên {room.candidate_name} đã rời phòng phỏng vấn.",
            },
            roles={"hr"},
        )
        if room.mode == InterviewMode.AI_INTERVIEWER and room.status != InterviewStatus.COMPLETED:
            await _complete_interview(room_id)
        refreshed = store.get_room(room_id)
        return {
            "left": True,
            "room_id": room_id,
            "status": refreshed.status.value,
            "message": "Bạn đã rời phòng phỏng vấn. Cảm ơn bạn đã tham gia!",
        }

    return {
        "left": True,
        "room_id": room_id,
        "status": room.status.value,
        "message": "Đã rời màn hình phòng họp.",
    }


@router.post(
    "/tts",
    summary="Tổng hợp giọng nói tiếng Việt (MP3) cho AI Interviewer",
)
async def synthesize_interview_tts(payload: TTSRequest) -> Response:
    """Trả về audio/mpeg nếu Edge TTS hoặc OpenAI TTS khả dụng; trả 204 để trình duyệt tự đọc nếu offline."""
    audio_bytes, provider_used = await synthesize_speech_mp3(payload.text)
    if audio_bytes:
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"X-TTS-Provider": provider_used},
        )
    return Response(
        status_code=status.HTTP_204_NO_CONTENT,
        headers={"X-TTS-Fallback": "browser", "X-TTS-Provider": provider_used},
    )


@router.post(
    "/stt",
    summary="Nhận diện giọng nói từ audio chunk (Deepgram / OpenAI Whisper / Gemini)",
)
async def transcribe_interview_audio(
    audio: UploadFile = File(...),
) -> Dict[str, Any]:
    """Chuyển audio upload thành text qua Deepgram, OpenAI Whisper hoặc Gemini Audio."""
    raw = await audio.read()
    text, provider, err = await transcribe_audio_bytes_detailed(
        raw, content_type=audio.content_type or "audio/webm"
    )
    return {"text": text or "", "provider": provider, "error": err}


@router.post(
    "/rooms/{room_id}/proctoring",
    summary="Ghi nhận sự kiện giám sát trung thực (Anti-Cheat Lớp 1 & 3)",
)
async def submit_proctoring_event(
    room_id: str,
    payload: ProctoringEventRequest,
    token: str = Query(..., description="Mã truy cập phòng họp"),
) -> Dict[str, Any]:
    """Nhận sự kiện chống gian lận từ trình duyệt ứng viên và chỉ chuyển tiếp cho HR."""
    get_interview_store().verify_token_role(room_id, token)
    return await _record_proctoring_event(
        room_id=room_id,
        event_type=payload.event_type,
        severity=payload.severity,
        title=payload.title,
        detail=payload.detail,
        duration_sec=payload.duration_sec,
        timestamp_sec=payload.timestamp_sec,
    )


@router.websocket("/ws/{room_id}")
async def interview_websocket_endpoint(
    websocket: WebSocket,
    room_id: str,
    token: str = Query(...),
) -> None:
    """Kênh WebSocket hai chiều truyền transcript, gợi ý câu hỏi và chấm điểm live cho HR."""
    store = get_interview_store()
    try:
        role = store.verify_token_role(room_id, token)
    except InterviewRoomNotFoundError:
        await websocket.close(code=4404, reason="Phòng phỏng vấn không tồn tại.")
        return
    except InterviewAccessDeniedError:
        await websocket.close(code=4403, reason="Token không hợp lệ.")
        return

    await websocket.accept()
    await _hub.register(room_id, websocket, role)

    try:
        room = store.get_room(room_id)
        snapshot: Dict[str, Any] = {
            "type": "room_state",
            "role": role,
            "status": room.status.value,
            "mode": room.mode.value,
            "transcripts": [t.model_dump() for t in room.transcripts],
            "current_question": (
                room.question_plan[room.current_question_idx]
                if room.question_plan and 0 <= room.current_question_idx < len(room.question_plan)
                else None
            ),
        }
        if role == "hr":
            snapshot["live_evaluation"] = room.live_evaluation.model_dump()
            snapshot["proctoring_events"] = [e.model_dump() for e in room.proctoring_events]
            if room.final_report:
                snapshot["final_report"] = room.final_report.model_dump()
        await websocket.send_json(snapshot)

        while True:
            data = await websocket.receive_json()
            msg_type = str(data.get("type") or "").strip()

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if msg_type == "transcript_interim":
                interim_text = str(data.get("text") or "").strip()
                if interim_text:
                    speaker = "candidate" if role == "candidate" else "hr"
                    await _hub.broadcast(
                        room_id,
                        {
                            "type": "transcript_interim",
                            "speaker": speaker,
                            "text": interim_text,
                        },
                    )
                continue

            if msg_type == "transcript_final":
                text = str(data.get("text") or "").strip()
                if not text:
                    continue
                raw_speaker = data.get("speaker")
                speaker_override = SpeakerRole(raw_speaker) if raw_speaker in {"hr", "candidate", "ai"} else None
                raw_ts = data.get("timestamp_sec")
                ts_val = float(raw_ts) if raw_ts is not None else None
                await _handle_final_turn(
                    room_id=room_id,
                    role=role,
                    text=text,
                    speaker_override=speaker_override,
                    timestamp_sec=ts_val,
                )
                continue

            if msg_type == "ai_start":
                latest_room = store.get_room(room_id)
                if latest_room.status == InterviewStatus.WAITING:
                    store.update_room_status(room_id, InterviewStatus.IN_PROGRESS, started_at=utc_now_iso())
                await _ensure_ai_opening_question(room_id)
                continue

            if msg_type == "hr_ask_question" and role == "hr":
                q_text = str(data.get("text") or "").strip()
                if q_text:
                    await _handle_final_turn(
                        room_id=room_id,
                        role="hr",
                        text=q_text,
                        speaker_override=SpeakerRole.HR,
                    )
                continue

            if msg_type == "proctoring_event":
                raw_type = str(data.get("event_type") or "").strip()
                try:
                    ev_type = ProctoringEventType(raw_type)
                except ValueError:
                    continue
                raw_sev = str(data.get("severity") or "medium")
                sev: Literal["low", "medium", "high"] = (
                    raw_sev if raw_sev in {"low", "medium", "high"} else "medium"
                )  # type: ignore[assignment]
                title = str(data.get("title") or ev_type.value).strip()
                detail = str(data.get("detail") or "").strip()
                dur = float(data.get("duration_sec") or 0.0)
                raw_ts = data.get("timestamp_sec")
                ts_val = float(raw_ts) if raw_ts is not None else None
                await _record_proctoring_event(
                    room_id=room_id,
                    event_type=ev_type,
                    severity=sev,
                    title=title,
                    detail=detail,
                    duration_sec=dur,
                    timestamp_sec=ts_val,
                )
                continue

            if msg_type == "end_interview" and role == "hr":
                await _complete_interview(room_id)
                continue

    except WebSocketDisconnect:
        pass
    except Exception as exc:
        logger.warning("WebSocket phỏng vấn %s gặp lỗi: %s", room_id, exc)
    finally:
        await _hub.unregister(room_id, websocket)
