"""
core/interview_schemas.py
Pydantic Schemas định nghĩa cấu trúc dữ liệu cho phân hệ Phỏng vấn Trực tiếp cùng AI
(LiveKit Video/Audio, Transcript phân vai, Đánh giá thời gian thực & Báo cáo HR).
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

from core.cv_schemas import JobCriteria, MatchRating


def utc_now_iso() -> str:
    """Trả về chuỗi ISO-8601 UTC hiện tại."""
    return datetime.now(timezone.utc).isoformat()


class InterviewMode(str, Enum):
    """Chế độ vận hành của phòng phỏng vấn."""
    AI_INTERVIEWER = "ai_interviewer"  # AI trực tiếp hỏi, lắng nghe & đánh giá ứng viên
    HR_COPILOT = "hr_copilot"          # HR phỏng vấn ứng viên, AI nghe & chấm live cho HR


class InterviewStatus(str, Enum):
    """Trạng thái phòng phỏng vấn."""
    WAITING = "waiting"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"


class SpeakerRole(str, Enum):
    """Vai trò người phát biểu trong transcript."""
    HR = "hr"
    CANDIDATE = "candidate"
    AI = "ai"


class InterviewRecommendation(str, Enum):
    """Khuyến nghị tuyển dụng cuối buổi."""
    HIRE = "HIRE"
    CONSIDER = "CONSIDER"
    NO_HIRE = "NO_HIRE"


class InterviewCreateRequest(BaseModel):
    """Yêu cầu tạo phòng phỏng vấn mới từ giao diện HR."""
    candidate_name: str = Field(..., min_length=1, description="Họ và tên ứng viên")
    candidate_email: Optional[str] = Field(default=None, description="Email ứng viên (tùy chọn)")
    mode: InterviewMode = Field(
        default=InterviewMode.HR_COPILOT,
        description="Chế độ phỏng vấn: ai_interviewer hoặc hr_copilot",
    )
    criteria: JobCriteria = Field(..., description="Bộ tiêu chí tuyển dụng (JD) cần đánh giá")
    cv_summary: Optional[str] = Field(default=None, description="Tóm tắt CV hoặc điểm cần kiểm chứng")
    cv_raw_text: Optional[str] = Field(default=None, description="Nội dung văn bản CV thô (nếu có)")
    initial_questions: List[str] = Field(
        default_factory=list,
        description="Danh sách câu hỏi gợi ý sẵn (từ sàng lọc CV hoặc HR nhập thêm)",
    )
    company_culture_query: Optional[str] = Field(
        default=None,
        description="Từ khóa truy vấn quy chế/văn hóa công ty trong Vector DB",
    )

    @field_validator("candidate_name")
    @classmethod
    def validate_candidate_name(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            raise ValueError("Tên ứng viên (candidate_name) không được để trống.")
        return clean


class TranscriptEntry(BaseModel):
    """Một lượt phát biểu đã chuẩn hóa trong cuộc phỏng vấn."""
    id: str
    speaker: SpeakerRole
    speaker_name: str
    text: str
    timestamp_sec: float = 0.0
    formatted_time: str = "00:00"
    created_at: str = Field(default_factory=utc_now_iso)


class LiveCriterionScore(BaseModel):
    """Điểm đánh giá thời gian thực cho một tiêu chí JD."""
    criterion_name: str
    criterion_type: str = "required"
    weight: float = 1.0
    score: float = Field(default=0.0, ge=0.0, le=100.0)
    status: Literal["not_assessed", "strong", "partial", "weak"] = "not_assessed"
    evidence: List[str] = Field(default_factory=list)
    reasoning: str = "Chưa có dữ liệu từ câu trả lời của ứng viên."


class InterviewFlag(BaseModel):
    """Cảnh báo hoặc điểm sáng phát hiện trực tiếp trong lúc phỏng vấn."""
    flag_type: Literal["green", "red", "cv_mismatch"]
    title: str
    detail: str
    evidence: str = ""
    timestamp_sec: float = 0.0


class ProctoringEventType(str, Enum):
    """Loại sự kiện giám sát trung thực (Anti-Cheat Lớp 1, 2, 3)."""
    TAB_SWITCH = "tab_switch"
    WINDOW_BLUR = "window_blur"
    PASTE_DETECTED = "paste_detected"
    CAMERA_OFF = "camera_off"
    NO_FACE = "no_face"
    MULTIPLE_FACES = "multiple_faces"
    GAZE_AWAY = "gaze_away"
    AI_READING_SUSPECTED = "ai_reading_suspected"


class ProctoringEvent(BaseModel):
    """Một sự kiện cảnh báo gian lận / bất thường kèm mốc thời gian."""
    id: str
    event_type: ProctoringEventType
    severity: Literal["low", "medium", "high"] = "medium"
    title: str
    detail: str
    duration_sec: float = 0.0
    timestamp_sec: float = 0.0
    formatted_time: str = "00:00"
    created_at: str = Field(default_factory=utc_now_iso)


class IntegritySummary(BaseModel):
    """Chỉ số Trung thực & Thống kê giám sát phòng phỏng vấn (chỉ hiển thị cho HR)."""
    integrity_score: float = Field(default=100.0, ge=0.0, le=100.0)
    risk_level: Literal["LOW", "MEDIUM", "HIGH"] = "LOW"
    total_events: int = 0
    counts_by_type: Dict[str, int] = Field(default_factory=dict)
    recent_events: List[ProctoringEvent] = Field(default_factory=list)


class ProctoringEventRequest(BaseModel):
    """Payload gửi sự kiện giám sát từ trình duyệt ứng viên lên Backend."""
    event_type: ProctoringEventType
    severity: Literal["low", "medium", "high"] = "medium"
    title: str = Field(..., min_length=1, max_length=200)
    detail: str = Field(default="", max_length=1000)
    duration_sec: float = Field(default=0.0, ge=0.0)
    timestamp_sec: Optional[float] = None


class LiveEvaluationState(BaseModel):
    """Trạng thái chấm điểm & gợi ý thời gian thực dành riêng cho HR."""
    overall_score: float = Field(default=0.0, ge=0.0, le=100.0)
    match_rating: MatchRating = MatchRating.BORDERLINE
    criteria_scores: List[LiveCriterionScore] = Field(default_factory=list)
    flags: List[InterviewFlag] = Field(default_factory=list)
    suggested_followups: List[str] = Field(default_factory=list)
    company_fit_notes: str = "Đang thu thập thông tin về mức độ phù hợp với văn hóa và quy định công ty."
    integrity: IntegritySummary = Field(default_factory=IntegritySummary)
    turn_count: int = 0
    updated_at: str = Field(default_factory=utc_now_iso)


class InterviewReport(BaseModel):
    """Báo cáo tổng kết đánh giá ứng viên sau khi kết thúc phỏng vấn."""
    room_id: str
    candidate_name: str
    job_title: str
    mode: InterviewMode
    overall_score: float = Field(..., ge=0.0, le=100.0)
    match_rating: MatchRating
    is_passed: bool
    recommendation: InterviewRecommendation
    executive_summary: str
    strengths: List[str] = Field(default_factory=list)
    concerns: List[str] = Field(default_factory=list)
    company_culture_fit: str
    criteria_scores: List[LiveCriterionScore] = Field(default_factory=list)
    flags: List[InterviewFlag] = Field(default_factory=list)
    integrity: IntegritySummary = Field(default_factory=IntegritySummary)
    transcript_count: int = 0
    duration_sec: float = 0.0
    generated_at: str = Field(default_factory=utc_now_iso)


class InterviewRoomSummary(BaseModel):
    """Thông tin tóm tắt phòng phỏng vấn cho danh sách quản lý của HR."""
    room_id: str
    candidate_name: str
    candidate_email: Optional[str] = None
    job_title: str
    mode: InterviewMode
    status: InterviewStatus
    overall_score: Optional[float] = None
    recommendation: Optional[InterviewRecommendation] = None
    candidate_join_path: str
    created_at: str
    started_at: Optional[str] = None
    ended_at: Optional[str] = None


class InterviewRoomDetail(BaseModel):
    """Chi tiết phòng phỏng vấn đầy đủ (chỉ trả cho HR)."""
    room_id: str
    candidate_name: str
    candidate_email: Optional[str] = None
    mode: InterviewMode
    status: InterviewStatus
    criteria: JobCriteria
    cv_summary: Optional[str] = None
    question_plan: List[str] = Field(default_factory=list)
    current_question_idx: int = 0
    company_context: str = ""
    hr_token: str
    candidate_token: str
    candidate_join_path: str
    transcripts: List[TranscriptEntry] = Field(default_factory=list)
    proctoring_events: List[ProctoringEvent] = Field(default_factory=list)
    live_evaluation: LiveEvaluationState
    final_report: Optional[InterviewReport] = None
    created_at: str
    started_at: Optional[str] = None
    ended_at: Optional[str] = None


class JoinRoomTokenResponse(BaseModel):
    """
    Thông tin tham gia phòng họp sau khi xác thực token.
    Bảo mật nghiêm ngặt: khi role == 'candidate', tuyệt đối không chứa hr_token,
    live_evaluation hay flags nội bộ của HR.
    """
    room_id: str
    role: Literal["hr", "candidate"]
    participant_name: str
    candidate_name: str
    job_title: str
    mode: InterviewMode
    status: InterviewStatus
    livekit_configured: bool
    livekit_url: Optional[str] = None
    livekit_token: Optional[str] = None
    stt_provider: str = "browser"
    server_stt_available: bool = False
    tts_provider: str = "edge"
    current_question: Optional[str] = None
    transcripts: List[TranscriptEntry] = Field(default_factory=list)
    question_plan: List[str] = Field(default_factory=list)
    live_evaluation: Optional[LiveEvaluationState] = None
    final_report: Optional[InterviewReport] = None
    criteria: Optional[JobCriteria] = None


class TranscriptTurnRequest(BaseModel):
    """Gửi một lượt phát biểu qua REST (hỗ trợ kiểm thử và fallback khi mất WS)."""
    text: str = Field(..., min_length=1)
    speaker: Optional[SpeakerRole] = None
    timestamp_sec: Optional[float] = None


class TTSRequest(BaseModel):
    """Yêu cầu tổng hợp giọng nói tiếng Việt cho AI Interviewer."""
    text: str = Field(..., min_length=1, max_length=2000)


class InterviewConfigResponse(BaseModel):
    """Trạng thái cấu hình LiveKit / Speech / Bảo mật hiện tại của phân hệ Phỏng vấn."""
    livekit_configured: bool
    livekit_url: Optional[str] = None
    stt_provider: str
    deepgram_configured: bool
    server_stt_available: bool = False
    tts_provider: str
    tts_voice: str
    hr_auth_enabled: bool
    public_base_url: Optional[str] = None
