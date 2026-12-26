"""
services/interview_store.py
Lưu trữ bền vững phòng phỏng vấn, transcript và báo cáo đánh giá bằng SQLite (WAL mode).
Bảo đảm phân quyền tách biệt giữa hr_token và candidate_token, an toàn đa luồng.
"""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Literal, Optional

from core.config import get_settings
from core.cv_schemas import JobCriteria
from core.db import UnifiedConnection, get_postgres_url
from core.exceptions import InterviewAccessDeniedError, InterviewRoomNotFoundError
from core.interview_schemas import (
    InterviewCreateRequest,
    InterviewMode,
    InterviewReport,
    InterviewRoomDetail,
    InterviewRoomSummary,
    InterviewStatus,
    LiveEvaluationState,
    ProctoringEvent,
    ProctoringEventType,
    SpeakerRole,
    TranscriptEntry,
    utc_now_iso,
)


def _format_mm_ss(seconds: float) -> str:
    """Định dạng số giây thành chuỗi [mm:ss] hoặc mm:ss."""
    total_sec = max(0, int(round(seconds)))
    mins, secs = divmod(total_sec, 60)
    return f"{mins:02d}:{secs:02d}"


class InterviewStore:
    """Kho lưu trữ SQLite cho phòng phỏng vấn trực tiếp và lịch sử đánh giá."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        settings = get_settings()
        use_default = db_path is None or str(db_path) == str(settings.INTERVIEW_DB_PATH)
        self._pg_url: Optional[str] = get_postgres_url() if use_default else None
        resolved_path = db_path or settings.INTERVIEW_DB_PATH
        self._db_path = str(resolved_path)
        if not self._pg_url:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> UnifiedConnection:
        return UnifiedConnection(pg_url=self._pg_url, sqlite_path=self._db_path)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS interview_rooms (
                    room_id TEXT PRIMARY KEY,
                    candidate_name TEXT NOT NULL,
                    candidate_email TEXT,
                    mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    criteria_json TEXT NOT NULL,
                    cv_summary TEXT,
                    cv_raw_text TEXT,
                    question_plan_json TEXT NOT NULL,
                    current_question_idx INTEGER NOT NULL DEFAULT 0,
                    company_context TEXT NOT NULL DEFAULT '',
                    hr_token TEXT NOT NULL,
                    candidate_token TEXT NOT NULL,
                    live_evaluation_json TEXT NOT NULL,
                    final_report_json TEXT,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    ended_at TEXT
                );

                CREATE TABLE IF NOT EXISTS interview_transcripts (
                    id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL,
                    speaker TEXT NOT NULL,
                    speaker_name TEXT NOT NULL,
                    text TEXT NOT NULL,
                    timestamp_sec REAL NOT NULL,
                    formatted_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (room_id) REFERENCES interview_rooms(room_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_transcripts_room_created
                    ON interview_transcripts (room_id, created_at);

                CREATE TABLE IF NOT EXISTS interview_proctoring_events (
                    id TEXT PRIMARY KEY,
                    room_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    title TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    duration_sec REAL NOT NULL DEFAULT 0,
                    timestamp_sec REAL NOT NULL DEFAULT 0,
                    formatted_time TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (room_id) REFERENCES interview_rooms(room_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_proctoring_room_created
                    ON interview_proctoring_events (room_id, created_at);
                """
            )

    def create_room(
        self,
        req: InterviewCreateRequest,
        question_plan: List[str],
        company_context: str,
        initial_eval: LiveEvaluationState,
    ) -> InterviewRoomDetail:
        """Tạo phòng phỏng vấn mới kèm mã truy cập riêng cho HR và Ứng viên."""
        room_id = f"iv-{uuid.uuid4().hex[:10]}"
        hr_token = secrets.token_urlsafe(24)
        candidate_token = secrets.token_urlsafe(24)
        now = utc_now_iso()

        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO interview_rooms (
                    room_id, candidate_name, candidate_email, mode, status,
                    criteria_json, cv_summary, cv_raw_text, question_plan_json,
                    current_question_idx, company_context, hr_token, candidate_token,
                    live_evaluation_json, final_report_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    room_id,
                    req.candidate_name.strip(),
                    req.candidate_email,
                    req.mode.value,
                    InterviewStatus.WAITING.value,
                    req.criteria.model_dump_json(),
                    req.cv_summary,
                    req.cv_raw_text,
                    json.dumps(question_plan, ensure_ascii=False),
                    0,
                    company_context,
                    hr_token,
                    candidate_token,
                    initial_eval.model_dump_json(),
                    None,
                    now,
                ),
            )
            conn.commit()

        return self.get_room(room_id)

    def _row_to_detail(
        self,
        row: sqlite3.Row,
        transcripts: List[TranscriptEntry],
        proctoring_events: Optional[List[ProctoringEvent]] = None,
    ) -> InterviewRoomDetail:
        final_report = (
            InterviewReport.model_validate_json(row["final_report_json"])
            if row["final_report_json"]
            else None
        )
        return InterviewRoomDetail(
            room_id=row["room_id"],
            candidate_name=row["candidate_name"],
            candidate_email=row["candidate_email"],
            mode=InterviewMode(row["mode"]),
            status=InterviewStatus(row["status"]),
            criteria=JobCriteria.model_validate_json(row["criteria_json"]),
            cv_summary=row["cv_summary"],
            question_plan=json.loads(row["question_plan_json"]),
            current_question_idx=int(row["current_question_idx"]),
            company_context=row["company_context"] or "",
            hr_token=row["hr_token"],
            candidate_token=row["candidate_token"],
            candidate_join_path=f"/join/{row['room_id']}?token={row['candidate_token']}",
            transcripts=transcripts,
            proctoring_events=proctoring_events or [],
            live_evaluation=LiveEvaluationState.model_validate_json(row["live_evaluation_json"]),
            final_report=final_report,
            created_at=row["created_at"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
        )

    def get_room(self, room_id: str) -> InterviewRoomDetail:
        """Lấy thông tin chi tiết phòng phỏng vấn; ném 404 nếu không tồn tại."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM interview_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            if row is None:
                raise InterviewRoomNotFoundError(room_id)
            t_rows = conn.execute(
                "SELECT * FROM interview_transcripts WHERE room_id = ? ORDER BY created_at ASC, id ASC",
                (room_id,),
            ).fetchall()
            p_rows = conn.execute(
                "SELECT * FROM interview_proctoring_events WHERE room_id = ? ORDER BY created_at ASC, id ASC",
                (room_id,),
            ).fetchall()

        transcripts = [
            TranscriptEntry(
                id=r["id"],
                speaker=SpeakerRole(r["speaker"]),
                speaker_name=r["speaker_name"],
                text=r["text"],
                timestamp_sec=float(r["timestamp_sec"]),
                formatted_time=r["formatted_time"],
                created_at=r["created_at"],
            )
            for r in t_rows
        ]
        proctoring_events = [
            ProctoringEvent(
                id=r["id"],
                event_type=ProctoringEventType(r["event_type"]),
                severity=r["severity"],  # type: ignore[arg-type]
                title=r["title"],
                detail=r["detail"],
                duration_sec=float(r["duration_sec"]),
                timestamp_sec=float(r["timestamp_sec"]),
                formatted_time=r["formatted_time"],
                created_at=r["created_at"],
            )
            for r in p_rows
        ]
        return self._row_to_detail(row, transcripts, proctoring_events)

    def append_proctoring_event(
        self,
        room_id: str,
        event_type: ProctoringEventType,
        severity: Literal["low", "medium", "high"],
        title: str,
        detail: str,
        duration_sec: float = 0.0,
        timestamp_sec: Optional[float] = None,
    ) -> ProctoringEvent:
        """Ghi lại một sự kiện giám sát trung thực vào SQLite kèm mốc thời gian."""
        with self._lock, self._connect() as conn:
            room_row = conn.execute(
                "SELECT room_id FROM interview_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            if room_row is None:
                raise InterviewRoomNotFoundError(room_id)

            computed_sec = max(0.0, float(timestamp_sec)) if timestamp_sec is not None else 0.0
            event = ProctoringEvent(
                id=f"pr-{uuid.uuid4().hex[:10]}",
                event_type=event_type,
                severity=severity,
                title=title.strip()[:200],
                detail=detail.strip()[:1000],
                duration_sec=round(max(0.0, float(duration_sec)), 2),
                timestamp_sec=round(computed_sec, 2),
                formatted_time=_format_mm_ss(computed_sec),
                created_at=utc_now_iso(),
            )
            conn.execute(
                """
                INSERT INTO interview_proctoring_events (
                    id, room_id, event_type, severity, title, detail,
                    duration_sec, timestamp_sec, formatted_time, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    room_id,
                    event.event_type.value,
                    event.severity,
                    event.title,
                    event.detail,
                    event.duration_sec,
                    event.timestamp_sec,
                    event.formatted_time,
                    event.created_at,
                ),
            )
            conn.commit()
        return event

    def get_proctoring_events(self, room_id: str) -> List[ProctoringEvent]:
        """Lấy toàn bộ nhật ký sự kiện giám sát của một phòng phỏng vấn."""
        return self.get_room(room_id).proctoring_events

    def get_cv_raw_text(self, room_id: str) -> Optional[str]:
        """Lấy văn bản CV thô lưu trong phòng (nếu có) phục vụ đối chiếu chống mâu thuẫn."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT cv_raw_text FROM interview_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            if row is None:
                raise InterviewRoomNotFoundError(room_id)
            return row["cv_raw_text"]

    def list_rooms(self) -> List[InterviewRoomSummary]:
        """Liệt kê tất cả phòng phỏng vấn mới nhất trước."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM interview_rooms ORDER BY created_at DESC, room_id DESC"
            ).fetchall()

        summaries: List[InterviewRoomSummary] = []
        for row in rows:
            criteria_obj = json.loads(row["criteria_json"])
            live_eval_obj = json.loads(row["live_evaluation_json"])
            report_obj = json.loads(row["final_report_json"]) if row["final_report_json"] else None
            summaries.append(
                InterviewRoomSummary(
                    room_id=row["room_id"],
                    candidate_name=row["candidate_name"],
                    candidate_email=row["candidate_email"],
                    job_title=criteria_obj.get("job_title", ""),
                    mode=InterviewMode(row["mode"]),
                    status=InterviewStatus(row["status"]),
                    overall_score=(
                        float(report_obj["overall_score"])
                        if report_obj
                        else float(live_eval_obj.get("overall_score", 0.0))
                    ),
                    recommendation=report_obj.get("recommendation") if report_obj else None,
                    candidate_join_path=f"/join/{row['room_id']}?token={row['candidate_token']}",
                    created_at=row["created_at"],
                    started_at=row["started_at"],
                    ended_at=row["ended_at"],
                )
            )
        return summaries

    def delete_room(self, room_id: str) -> bool:
        """Xóa phòng phỏng vấn và toàn bộ transcript liên quan."""
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM interview_rooms WHERE room_id = ?", (room_id,))
            conn.commit()
            return cur.rowcount > 0

    def verify_token_role(self, room_id: str, token: str) -> Literal["hr", "candidate"]:
        """Xác thực token và trả về đúng vai trò ('hr' hoặc 'candidate')."""
        room = self.get_room(room_id)
        if not token:
            raise InterviewAccessDeniedError()
        if secrets.compare_digest(token, room.hr_token):
            return "hr"
        if secrets.compare_digest(token, room.candidate_token):
            return "candidate"
        raise InterviewAccessDeniedError()

    def update_room_status(
        self,
        room_id: str,
        status: InterviewStatus,
        started_at: Optional[str] = None,
        ended_at: Optional[str] = None,
    ) -> InterviewRoomDetail:
        """Cập nhật trạng thái cuộc phỏng vấn."""
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT started_at, ended_at FROM interview_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            if row is None:
                raise InterviewRoomNotFoundError(room_id)
            new_started = started_at or row["started_at"]
            new_ended = ended_at or row["ended_at"]
            conn.execute(
                """
                UPDATE interview_rooms
                SET status = ?, started_at = ?, ended_at = ?
                WHERE room_id = ?
                """,
                (status.value, new_started, new_ended, room_id),
            )
            conn.commit()
        return self.get_room(room_id)

    def update_question_progress(self, room_id: str, current_question_idx: int) -> None:
        """Cập nhật chỉ số câu hỏi hiện tại của AI Interviewer."""
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE interview_rooms SET current_question_idx = ? WHERE room_id = ?",
                (max(0, int(current_question_idx)), room_id),
            )
            conn.commit()

    def append_transcript(
        self,
        room_id: str,
        speaker: SpeakerRole,
        speaker_name: str,
        text: str,
        timestamp_sec: Optional[float] = None,
    ) -> TranscriptEntry:
        """Lưu thêm một lượt phát biểu vào SQLite theo mốc thời gian cuộc họp."""
        clean_text = text.strip()
        if not clean_text:
            raise ValueError("Nội dung transcript không được để trống.")

        with self._lock, self._connect() as conn:
            room_row = conn.execute(
                "SELECT started_at, created_at FROM interview_rooms WHERE room_id = ?",
                (room_id,),
            ).fetchone()
            if room_row is None:
                raise InterviewRoomNotFoundError(room_id)

            if timestamp_sec is None:
                last_row = conn.execute(
                    "SELECT timestamp_sec FROM interview_transcripts WHERE room_id = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                    (room_id,),
                ).fetchone()
                computed_sec = (float(last_row["timestamp_sec"]) + 8.0) if last_row else 0.0
            else:
                computed_sec = max(0.0, float(timestamp_sec))

            entry = TranscriptEntry(
                id=f"tr-{uuid.uuid4().hex[:10]}",
                speaker=speaker,
                speaker_name=speaker_name.strip() or speaker.value.upper(),
                text=clean_text,
                timestamp_sec=round(computed_sec, 2),
                formatted_time=_format_mm_ss(computed_sec),
                created_at=utc_now_iso(),
            )
            conn.execute(
                """
                INSERT INTO interview_transcripts (
                    id, room_id, speaker, speaker_name, text, timestamp_sec, formatted_time, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.id,
                    room_id,
                    entry.speaker.value,
                    entry.speaker_name,
                    entry.text,
                    entry.timestamp_sec,
                    entry.formatted_time,
                    entry.created_at,
                ),
            )
            conn.commit()
        return entry

    def update_live_evaluation(self, room_id: str, live_eval: LiveEvaluationState) -> None:
        """Lưu trạng thái đánh giá live mới nhất của phòng."""
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE interview_rooms SET live_evaluation_json = ? WHERE room_id = ?",
                (live_eval.model_dump_json(), room_id),
            )
            if cur.rowcount == 0:
                raise InterviewRoomNotFoundError(room_id)
            conn.commit()

    def save_final_report(self, room_id: str, report: InterviewReport) -> InterviewRoomDetail:
        """Lưu báo cáo tổng kết và đánh dấu hoàn tất phỏng vấn."""
        now = utc_now_iso()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE interview_rooms
                SET status = ?, ended_at = COALESCE(ended_at, ?), final_report_json = ?
                WHERE room_id = ?
                """,
                (InterviewStatus.COMPLETED.value, now, report.model_dump_json(), room_id),
            )
            if cur.rowcount == 0:
                raise InterviewRoomNotFoundError(room_id)
            conn.commit()
        return self.get_room(room_id)


_store_lock = threading.Lock()
_default_store: Optional[InterviewStore] = None
_default_store_path: Optional[str] = None


def get_interview_store(db_path: Optional[str] = None) -> InterviewStore:
    """Trả về InterviewStore theo singleton mặc định hoặc db_path chỉ định (cho testing)."""
    global _default_store, _default_store_path
    if db_path is not None:
        return InterviewStore(db_path=db_path)
    target_path = get_settings().INTERVIEW_DB_PATH
    with _store_lock:
        if _default_store is None or _default_store_path != target_path:
            _default_store = InterviewStore(db_path=target_path)
            _default_store_path = target_path
        return _default_store
