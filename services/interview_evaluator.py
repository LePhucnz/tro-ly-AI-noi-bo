"""
services/interview_evaluator.py
Bộ máy AI Điều phối & Đánh giá Phỏng vấn Trực tiếp (Chế độ AI Interviewer & HR Live Copilot):
- Lấy ngữ cảnh văn hóa / quy chế công ty từ ChromaDB RAG (nếu có).
- Sinh kịch bản câu hỏi theo JobCriteria & CV.
- Đánh giá câu trả lời theo thời gian thực kèm bằng chứng trích dẫn [mm:ss] (Anti-Hallucination).
- Tổng hợp báo cáo đánh giá mức độ phù hợp với vị trí & công ty sau buổi phỏng vấn.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple
import httpx

from core.config import get_settings
from core.cv_schemas import CriterionType, JobCriteria, JobCriterion, MatchRating
from core.interview_schemas import (
    IntegritySummary,
    InterviewFlag,
    InterviewRecommendation,
    InterviewReport,
    InterviewRoomDetail,
    LiveCriterionScore,
    LiveEvaluationState,
    ProctoringEvent,
    ProctoringEventType,
    SpeakerRole,
    TranscriptEntry,
    utc_now_iso,
)
from services.rag_core_interface import get_rag_core

logger = logging.getLogger("interview_evaluator")

_GENERIC_CRITERION_STOPWORDS = {
    "thanh", "thao", "kinh", "nghiem", "ky", "nang", "lam", "viec",
    "toi", "thieu", "nam", "ung", "vien", "biet", "su", "dung", "va",
    "voi", "cho", "co", "ban", "nang", "cao", "yeu", "cau", "ve",
    "trong", "cong", "viec", "tong", "so", "hieu", "he", "thong",
}


def _strip_accents(text: str) -> str:
    """Chuẩn hóa chuỗi tiếng Việt về không dấu chữ thường để đối chiếu từ khóa ổn định."""
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", stripped).strip().lower()


def _is_valid_api_key(value: Optional[str]) -> bool:
    clean = (value or "").strip()
    return bool(clean and not clean.startswith("your_"))


def _classify_candidate_turn_heuristic(text: str) -> Optional[str]:
    """Phát hiện nhanh meta-intent rõ ràng để fallback an toàn kể cả khi offline/mock."""
    norm = _strip_accents(text)
    if not norm:
        return None
    repeat_phrases = (
        "doc lai", "nhac lai", "noi lai cau hoi", "khong nghe ro",
        "chua nghe ro", "giai thich lai", "chua hieu cau hoi", "hoi lai",
        "lap lai", "doc cau hoi",
    )
    if any(ph in norm for ph in repeat_phrases):
        return "repeat_or_clarify"
    inappropriate_phrases = (
        "bi ngu", "do ngu", "ngu khong", "co ngu", "gian doi",
        "troll", "mat day", "vo duyen", "xao cho", "chui",
    )
    if any(ph in norm for ph in inappropriate_phrases):
        return "inappropriate"
    return None


def _clean_tts_plain_text(text: str) -> str:
    """Loại bỏ markdown đơn giản trong câu nói AI để TTS đọc tự nhiên."""
    clean = re.sub(r"\*\*([^*]+)\*\*", r"\1", (text or ""))
    clean = re.sub(r"`([^`]+)`", r"\1", clean)
    clean = re.sub(r"(?m)^\s*[-*•]\s+", "", clean)
    return " ".join(clean.split()).strip()


def _extract_criterion_keywords(criterion: JobCriterion) -> List[str]:
    """Tách các từ khóa cốt lõi từ tên/mô tả tiêu chí (hỗ trợ cả thuật ngữ kỹ thuật lẫn tiếng Việt)."""
    raw_name = _strip_accents(criterion.name)
    # Tách phần sau dấu hai chấm nếu có (VD: 'Tổng số năm kinh nghiệm tối thiểu: 3 năm')
    tokens = re.findall(r"[a-z0-9.+#/-]{2,}", raw_name)
    keywords = [t for t in tokens if t not in _GENERIC_CRITERION_STOPWORDS and not t.isdigit()]
    if not keywords and criterion.description:
        desc_tokens = re.findall(r"[a-z0-9.+#/-]{3,}", _strip_accents(criterion.description))
        keywords = [t for t in desc_tokens if t not in _GENERIC_CRITERION_STOPWORDS][:4]
    return list(dict.fromkeys(keywords))


def _score_to_rating(score: float) -> MatchRating:
    """Ánh xạ thang điểm 0-100 sang MatchRating chuẩn của hệ thống."""
    if score >= 85.0:
        return MatchRating.STRONG_FIT
    if score >= 70.0:
        return MatchRating.POTENTIAL_FIT
    if score >= 50.0:
        return MatchRating.BORDERLINE
    return MatchRating.NOT_FIT


class InterviewEvaluatorService:
    """Điều phối kịch bản hỏi, chấm điểm trực tiếp theo thời gian thực và báo cáo HR."""

    @staticmethod
    def fetch_company_culture_context(
        job_title: str,
        culture_query: Optional[str] = None,
    ) -> str:
        """
        Truy xuất ngữ cảnh quy chế nội bộ / văn hóa công ty từ ChromaDB RAG.
        An toàn tuyệt đối: trả về chuỗi rỗng nếu Vector Store chưa có dữ liệu.
        """
        query_text = (
            culture_query.strip()
            if culture_query and culture_query.strip()
            else f"quy định làm việc văn hóa công ty trách nhiệm yêu cầu đối với {job_title}"
        )
        try:
            rag_core = get_rag_core()
            result = rag_core.query(query=query_text, strategy="hybrid", k=3)
            docs = result.get("documents") or []
            snippets: List[str] = []
            for doc in docs[:3]:
                content = getattr(doc, "page_content", "") or ""
                if content.strip():
                    snippets.append(" ".join(content.strip().split())[:260])
            if snippets:
                return " | ".join(snippets)[:800]
            answer = (result.get("answer") or "").strip()
            if answer and "không tìm thấy" not in answer.lower() and "lỗi" not in answer.lower():
                return answer[:600]
        except Exception as exc:
            logger.debug("Bỏ qua lấy ngữ cảnh RAG cho phỏng vấn: %s", exc)
        return ""

    @staticmethod
    def build_question_plan(
        criteria: JobCriteria,
        initial_questions: Optional[List[str]] = None,
        cv_summary: Optional[str] = None,
        company_context: str = "",
    ) -> List[str]:
        """Xây dựng bộ 5-7 câu hỏi phỏng vấn bám sát JD, CV và văn hóa công ty."""
        plan: List[str] = [
            f"Chào bạn, cảm ơn bạn đã tham gia buổi phỏng vấn cho vị trí {criteria.job_title}. "
            "Bạn có thể giới thiệu ngắn gọn về kinh nghiệm làm việc gần đây và dự án bạn tâm đắc nhất không?"
        ]
        seen_norms = {_strip_accents(plan[0])}

        def _push(question: str) -> None:
            clean = " ".join((question or "").split()).strip()
            if clean and _strip_accents(clean) not in seen_norms:
                seen_norms.add(_strip_accents(clean))
                plan.append(clean)

        for q in (initial_questions or [])[:3]:
            _push(q)

        for skill in criteria.required_skills[:4]:
            if len(plan) >= 6:
                break
            already_covered = any(_strip_accents(skill) in _strip_accents(existing) for existing in plan)
            if not already_covered:
                _push(
                    f"Với yêu cầu về {skill}, bạn hãy chia sẻ một bài toán hoặc tình huống thực tế bạn từng trực tiếp xử lý và kết quả đạt được?"
                )

        if cv_summary and len(plan) < 6:
            _push(
                "Dựa trên hồ sơ CV của bạn, phần nào là đóng góp kỹ thuật hoặc nghiệp vụ trực tiếp của cá nhân bạn mà bạn tự tin nhất?"
            )

        culture_hint = (
            " theo quy chuẩn làm việc nội bộ của công ty"
            if company_context
            else ""
        )
        _push(
            f"Khi làm việc nhóm{culture_hint} và gặp áp lực deadline hoặc yêu cầu thay đổi đột xuất, "
            "bạn thường phối hợp và xử lý vấn đề như thế nào?"
        )
        return plan[:7]

    @staticmethod
    def initialize_live_evaluation(
        criteria: JobCriteria,
        question_plan: List[str],
    ) -> LiveEvaluationState:
        """Khởi tạo bảng điểm thời gian thực ban đầu trước khi vào câu hỏi."""
        effective_criteria = criteria.build_effective_criteria()
        scores = [
            LiveCriterionScore(
                criterion_name=c.name,
                criterion_type=c.criterion_type.value,
                weight=c.weight,
                score=0.0,
                status="not_assessed",
                evidence=[],
                reasoning="Chưa có dữ liệu từ câu trả lời của ứng viên.",
            )
            for c in effective_criteria
        ]
        return LiveEvaluationState(
            overall_score=0.0,
            match_rating=MatchRating.BORDERLINE,
            criteria_scores=scores,
            flags=[],
            suggested_followups=question_plan[:3],
            company_fit_notes="Chờ lắng nghe ứng viên chia sẻ về cách phối hợp và tuân thủ quy trình.",
            turn_count=0,
            updated_at=utc_now_iso(),
        )

    @staticmethod
    def _has_active_llm() -> bool:
        settings = get_settings()
        provider = (settings.LLM_PROVIDER or "mock").strip().lower()
        if provider == "mock":
            return False
        if provider == "openai":
            return _is_valid_api_key(settings.OPENAI_API_KEY) or _is_valid_api_key(settings.GOOGLE_API_KEY)
        if provider == "gemini":
            return _is_valid_api_key(settings.GOOGLE_API_KEY)
        return provider == "ollama"

    async def _call_gemini_json_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Gọi Gemini API với fallback tự động qua nhiều model khi gặp 404/429/5xx/lỗi mạng."""
        settings = get_settings()
        api_key = (settings.GOOGLE_API_KEY or "").strip()
        if not _is_valid_api_key(api_key):
            return None
        configured_model = (settings.LLM_MODEL_NAME or "").strip()
        raw_models = [
            configured_model if "gemini" in configured_model.lower() else "",
            "gemini-2.5-flash",
            "gemini-flash-latest",
            "gemini-3.5-flash-lite",
            "gemini-flash-lite-latest",
        ]
        candidate_models = list(dict.fromkeys(m for m in raw_models if m))
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                for model_name in candidate_models:
                    try:
                        resp = await client.post(
                            f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                            headers={"x-goog-api-key": api_key},
                            json={
                                "system_instruction": {"parts": [{"text": system_prompt}]},
                                "contents": [{"parts": [{"text": user_prompt}]}],
                                "generationConfig": {
                                    "temperature": temperature,
                                    "responseMimeType": "application/json",
                                },
                            },
                        )
                    except Exception as exc:
                        logger.warning("Gemini evaluator (%s) lỗi kết nối (%s), thử model kế tiếp.", model_name, type(exc).__name__)
                        continue
                    if resp.status_code in {404, 429, 500, 502, 503, 504}:
                        logger.warning("Gemini evaluator model %s trả %s, thử model kế tiếp.", model_name, resp.status_code)
                        continue
                    if resp.status_code != 200:
                        logger.warning("Gemini evaluator model %s trả mã %s.", model_name, resp.status_code)
                        return None
                    cands = resp.json().get("candidates") or []
                    if not cands:
                        return None
                    parts = cands[0].get("content", {}).get("parts") or []
                    raw_content = "".join(str(p.get("text") or "") for p in parts).strip()
                    json_match = re.search(r"\{[\s\S]*\}", raw_content)
                    return json.loads(json_match.group(0)) if json_match else None
            return None
        except Exception as exc:
            logger.debug("Gemini evaluator fallback sang deterministic: %s", exc)
            return None

    async def _call_json_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
    ) -> Optional[Dict[str, Any]]:
        """Gọi LLM (OpenAI-compatible, Gemini hoặc Ollama) yêu cầu trả về JSON; tự fallback sang Gemini nếu OpenAI lỗi."""
        settings = get_settings()
        provider = (settings.LLM_PROVIDER or "mock").strip().lower()

        if provider == "gemini":
            return await self._call_gemini_json_llm(system_prompt, user_prompt, temperature=temperature)

        if provider not in {"openai", "ollama"}:
            return None

        if provider == "openai":
            api_key = (settings.OPENAI_API_KEY or "").strip()
            if not _is_valid_api_key(api_key):
                return await self._call_gemini_json_llm(system_prompt, user_prompt, temperature=temperature)
            base_url = (settings.OPENAI_BASE_URL or "https://api.openai.com/v1").rstrip("/")
        else:
            api_key = "ollama"
            base_url = (settings.OLLAMA_BASE_URL or "http://localhost:11434/v1").rstrip("/")

        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.post(
                    f"{base_url}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.LLM_MODEL_NAME,
                        "temperature": temperature,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                )
                if resp.status_code != 200:
                    if provider == "openai" and resp.status_code in {401, 403, 429} and _is_valid_api_key(settings.GOOGLE_API_KEY):
                        logger.warning("OpenAI evaluator trả mã %s, fallback sang Gemini.", resp.status_code)
                        return await self._call_gemini_json_llm(system_prompt, user_prompt, temperature=temperature)
                    return None
                raw_content = resp.json()["choices"][0]["message"]["content"].strip()
                json_match = re.search(r"\{[\s\S]*\}", raw_content)
                if not json_match:
                    return None
                return json.loads(json_match.group(0))
        except Exception as exc:
            logger.debug("LLM evaluator lỗi kết nối (%s), kiểm tra fallback Gemini.", type(exc).__name__)
            if provider == "openai" and _is_valid_api_key(settings.GOOGLE_API_KEY):
                return await self._call_gemini_json_llm(system_prompt, user_prompt, temperature=temperature)
            return None

    @staticmethod
    def compute_integrity_summary(events: List[ProctoringEvent]) -> IntegritySummary:
        """Tính Chỉ số Trung thực (0-100) và mức rủi ro từ nhật ký giám sát."""
        deduction_map = {"low": 4.0, "medium": 9.0, "high": 16.0}
        score = 100.0
        counts: Dict[str, int] = {}
        for ev in events:
            score -= deduction_map.get(ev.severity, 9.0)
            key = ev.event_type.value
            counts[key] = counts.get(key, 0) + 1
        clamped = round(max(0.0, min(100.0, score)), 1)
        if clamped >= 80.0:
            risk = "LOW"
        elif clamped >= 55.0:
            risk = "MEDIUM"
        else:
            risk = "HIGH"
        return IntegritySummary(
            integrity_score=clamped,
            risk_level=risk,  # type: ignore[arg-type]
            total_events=len(events),
            counts_by_type=counts,
            recent_events=events[-25:],
        )

    @staticmethod
    def detect_ai_reading_suspicion(
        transcripts: List[TranscriptEntry],
        latest_turn: TranscriptEntry,
        proctoring_events: List[ProctoringEvent],
    ) -> Optional[Tuple[str, str]]:
        """
        Anti-Cheat Lớp 2: Phát hiện dấu hiệu đọc đáp án từ AI/kịch bản mẫu dựa trên:
        - Thời gian im lặng lâu bất thường hoặc vừa chuyển tab/paste/nhìn lệch màn hình.
        - Văn phong liệt kê sách giáo khoa thiếu trải nghiệm cá nhân cụ thể.
        """
        if latest_turn.speaker != SpeakerRole.CANDIDATE:
            return None

        text_norm = _strip_accents(latest_turn.text)
        word_count = len(text_norm.split())
        if word_count < 12:
            return None

        # Tính độ trễ so với câu hỏi gần nhất của HR hoặc AI
        prev_questions = [
            t for t in transcripts
            if t.id != latest_turn.id
            and t.speaker in {SpeakerRole.HR, SpeakerRole.AI}
            and t.timestamp_sec <= latest_turn.timestamp_sec
        ]
        response_delay = (
            latest_turn.timestamp_sec - prev_questions[-1].timestamp_sec
            if prev_questions
            else 0.0
        )

        # Kiểm tra sự kiện bất thường trong 40 giây trước khi trả lời
        recent_proctoring = [
            ev for ev in proctoring_events
            if ev.event_type != ProctoringEventType.AI_READING_SUSPECTED
            and -5.0 <= (latest_turn.timestamp_sec - ev.timestamp_sec) <= 40.0
        ]
        has_recent_paste = any(ev.event_type == ProctoringEventType.PASTE_DETECTED for ev in recent_proctoring)
        has_recent_distraction = any(
            ev.event_type in {ProctoringEventType.TAB_SWITCH, ProctoringEventType.WINDOW_BLUR, ProctoringEventType.GAZE_AWAY}
            for ev in recent_proctoring
        )

        textbook_markers = (
            "thu nhat", "thu hai", "thu ba", "tom lai la", "tong ket lai",
            "duoi day la", "cac loi ich chinh", "trong boi canh", "nhin chung la",
            "tuy nhien can luu y", "mot so giai phap chinh",
        )
        personal_markers = (
            "toi tung", "du an cua toi", "khi do", "su co", "bug", "gap loi",
            "khach hang", "team toi", "toi da sua", "chung toi da",
        )
        textbook_hits = sum(1 for mk in textbook_markers if mk in text_norm)
        personal_hits = sum(1 for mk in personal_markers if mk in text_norm)

        reasons: List[str] = []
        if has_recent_paste:
            reasons.append("phát hiện thao tác dán văn bản (Paste) ngay trước khi gửi đáp án")
        if has_recent_distraction and (word_count >= 20 or textbook_hits >= 1):
            reasons.append("vừa chuyển tab / rời màn hình rồi trả lời trôi chảy")
        if textbook_hits >= 2 and personal_hits == 0 and word_count >= 20:
            reasons.append("câu trả lời theo văn phong liệt kê sách giáo khoa, thiếu chi tiết dự án cá nhân")
        if response_delay >= 14.0 and word_count >= 30 and personal_hits == 0:
            reasons.append(f"im lặng {response_delay:.0f}s trước khi trả lời dài nhưng không nêu tình huống cụ thể")

        if not reasons:
            return None
        return (
            "Nghi vấn đọc đáp án từ AI / Tài liệu bên ngoài",
            f"Tại {latest_turn.formatted_time}: " + "; ".join(reasons) + ". Khuyến nghị HR hỏi xoáy vào sự cố thực tế.",
        )

    async def evaluate_turn(
        self,
        room: InterviewRoomDetail,
        transcripts: List[TranscriptEntry],
        latest_turn: TranscriptEntry,
        cv_raw_text: Optional[str] = None,
    ) -> LiveEvaluationState:
        """
        Cập nhật chấm điểm trực tiếp sau mỗi lượt trả lời của ứng viên.
        Luôn bảo đảm có bằng chứng trích dẫn [mm:ss] và không chặn luồng hội thoại.
        """
        current_eval = room.live_evaluation.model_copy(deep=True)
        current_eval.turn_count = len(transcripts)
        current_eval.integrity = self.compute_integrity_summary(room.proctoring_events)
        current_eval.updated_at = utc_now_iso()

        if latest_turn.speaker != SpeakerRole.CANDIDATE:
            return current_eval

        candidate_turns = [t for t in transcripts if t.speaker == SpeakerRole.CANDIDATE]
        deterministic_eval = self._evaluate_deterministic(
            room=room,
            transcripts=transcripts,
            candidate_turns=candidate_turns,
            latest_turn=latest_turn,
            previous_eval=current_eval,
            cv_raw_text=cv_raw_text,
        )

        # Bổ sung phân tích ngữ nghĩa sâu từ LLM nếu đang bật LLM thực tế (với kiểm tra chống ảo giác)
        if self._has_active_llm():
            llm_eval = await self._evaluate_with_llm(room, transcripts, deterministic_eval)
            if llm_eval is not None:
                llm_eval.integrity = deterministic_eval.integrity
                return llm_eval

        return deterministic_eval

    def _evaluate_deterministic(
        self,
        room: InterviewRoomDetail,
        transcripts: List[TranscriptEntry],
        candidate_turns: List[TranscriptEntry],
        latest_turn: TranscriptEntry,
        previous_eval: LiveEvaluationState,
        cv_raw_text: Optional[str] = None,
    ) -> LiveEvaluationState:
        """Đánh giá chuẩn xác dựa trên đối chiếu tiêu chí JD, số năm kinh nghiệm, độ sâu câu trả lời và CV."""
        effective_criteria = room.criteria.build_effective_criteria()
        prev_map = {c.criterion_name: c for c in previous_eval.criteria_scores}
        flags_map: Dict[str, InterviewFlag] = {
            f"{fl.flag_type}:{fl.title}": fl for fl in previous_eval.flags
        }

        updated_scores: List[LiveCriterionScore] = []
        assessed_weights = 0.0
        assessed_weighted_sum = 0.0

        depth_markers = (
            "toi uu", "thiet ke", "trien khai", "xu ly", "xay dung", "phan tich",
            "giam", "tang", "cache", "async", "production", "he thong", "du an",
            "vi du", "ket qua", "benchmark", "index", "docker", "test", "quy trinh",
        )
        negative_markers = (
            "chua tung", "chua lam", "chua biet", "chua co kinh nghiem",
            "khong biet", "chua dung", "chua su dung", "khong ro",
        )

        for crit in effective_criteria:
            prev = prev_map.get(crit.name)
            evidence_list = list(prev.evidence) if prev else []
            best_score = prev.score if prev else 0.0
            best_status = prev.status if prev else "not_assessed"
            best_reasoning = prev.reasoning if prev else "Chưa có dữ liệu từ câu trả lời của ứng viên."

            keywords = _extract_criterion_keywords(crit)

            for turn in candidate_turns:
                turn_norm = _strip_accents(turn.text)
                word_count = len(turn_norm.split())
                quote = f"[{turn.formatted_time}] {turn.text.strip()[:180]}"

                if crit.criterion_type == CriterionType.EXPERIENCE and crit.min_years:
                    year_matches = re.findall(r"\b(\d+(?:[.,]\d+)?)\s*(?:nam|year)", turn_norm)
                    if year_matches:
                        claimed_years = max(float(y.replace(",", ".")) for y in year_matches)
                        if quote not in evidence_list:
                            evidence_list.append(quote)
                        if claimed_years >= crit.min_years:
                            best_score = max(best_score, min(95.0, 82.0 + (claimed_years - crit.min_years) * 4.0))
                            best_status = "strong"
                            best_reasoning = f"Ứng viên xác nhận {claimed_years:g} năm kinh nghiệm (đạt ngưỡng tối thiểu {crit.min_years:g} năm)."
                        elif claimed_years >= crit.min_years * 0.6:
                            best_score = max(best_score, 65.0)
                            best_status = "partial"
                            best_reasoning = f"Ứng viên có {claimed_years:g} năm kinh nghiệm, thấp hơn mức kỳ vọng {crit.min_years:g} năm."
                        else:
                            best_score = max(best_score, 35.0)
                            best_status = "weak"
                            best_reasoning = f"Kinh nghiệm {claimed_years:g} năm chưa đạt yêu cầu {crit.min_years:g} năm."
                            flags_map[f"red:{crit.name}"] = InterviewFlag(
                                flag_type="red",
                                title=f"Thiếu hụt số năm kinh nghiệm ({crit.name})",
                                detail=best_reasoning,
                                evidence=quote,
                                timestamp_sec=turn.timestamp_sec,
                            )
                        continue

                matched_kw = any(
                    re.search(r"(?<!\w)" + re.escape(kw) + r"(?!\w)", turn_norm)
                    for kw in keywords
                )
                if not matched_kw:
                    continue

                if quote not in evidence_list:
                    evidence_list.append(quote)

                # Kiểm tra ứng viên thừa nhận chưa từng làm / không biết kỹ năng này
                if any(neg in turn_norm for neg in negative_markers):
                    if best_status == "not_assessed":
                        best_score = 20.0
                        best_status = "weak"
                        best_reasoning = f"Ứng viên chia sẻ chưa có kinh nghiệm thực tế về {crit.name}."
                        flags_map[f"red:{crit.name}"] = InterviewFlag(
                            flag_type="red",
                            title=f"Chưa có kinh nghiệm: {crit.name}",
                            detail="Ứng viên thừa nhận chưa từng làm hoặc chưa nắm vững tiêu chí này.",
                            evidence=quote,
                            timestamp_sec=turn.timestamp_sec,
                        )
                    continue

                depth_hits = sum(1 for mk in depth_markers if mk in turn_norm)
                has_numbers = bool(re.search(r"\d+", turn_norm))
                if depth_hits >= 2 or (depth_hits >= 1 and (has_numbers or word_count >= 18)):
                    cand_score = min(94.0, 82.0 + depth_hits * 2.5 + (2.0 if has_numbers else 0.0))
                    if cand_score > best_score:
                        best_score = round(cand_score, 1)
                        best_status = "strong"
                        best_reasoning = (
                            f"Trả lời rõ ràng, có chi tiết triển khai/kết quả thực tế liên quan đến {crit.name}."
                        )
                        flags_map[f"green:{crit.name}"] = InterviewFlag(
                            flag_type="green",
                            title=f"Nắm vững {crit.name}",
                            detail="Có ví dụ thực tế và mô tả cách triển khai/tối ưu cụ thể.",
                            evidence=quote,
                            timestamp_sec=turn.timestamp_sec,
                        )
                else:
                    cand_score = 64.0 if word_count >= 10 else 52.0
                    if cand_score > best_score:
                        best_score = cand_score
                        best_status = "partial"
                        best_reasoning = f"Đã đề cập tới {crit.name} nhưng cần hỏi đào sâu thêm về cách làm thực tế."

            score_obj = LiveCriterionScore(
                criterion_name=crit.name,
                criterion_type=crit.criterion_type.value,
                weight=crit.weight,
                score=round(best_score, 1),
                status=best_status,  # type: ignore[arg-type]
                evidence=evidence_list[:5],
                reasoning=best_reasoning,
            )
            updated_scores.append(score_obj)
            if score_obj.status != "not_assessed":
                assessed_weights += crit.weight
                assessed_weighted_sum += score_obj.score * crit.weight

        # Kiểm tra độ phù hợp văn hóa & cách làm việc nhóm
        culture_notes = previous_eval.company_fit_notes
        all_cand_norm = " ".join(_strip_accents(t.text) for t in candidate_turns)
        pos_culture_hits = [
            kw for kw in ("phoi hop", "team", "trach nhiem", "quy trinh", "tai lieu", "deadline", "hoc hoi", "chu dong")
            if kw in all_cand_norm
        ]
        neg_culture_hits = [
            kw for kw in ("khong thich quy trinh", "lam mot minh", "khong can team", "bo qua quy trinh")
            if kw in all_cand_norm
        ]
        latest_quote = f"[{latest_turn.formatted_time}] {latest_turn.text.strip()[:160]}"
        if neg_culture_hits:
            culture_notes = "Cảnh báo: Ứng viên có dấu hiệu không phù hợp với quy trình làm việc nhóm/nội quy."
            flags_map["red:culture_fit"] = InterviewFlag(
                flag_type="red",
                title="Rủi ro phù hợp văn hóa làm việc",
                detail=culture_notes,
                evidence=latest_quote,
                timestamp_sec=latest_turn.timestamp_sec,
            )
        elif pos_culture_hits:
            culture_notes = (
                f"Tín hiệu tích cực về văn hóa công ty ({', '.join(pos_culture_hits[:4])})."
            )
            if room.company_context:
                culture_notes += " Phù hợp định hướng làm việc theo quy chuẩn nội bộ."

        # Kiểm tra dấu hiệu mâu thuẫn với CV (nếu có)
        cv_source = _strip_accents(" ".join(filter(None, [room.cv_summary, cv_raw_text])))
        if cv_source:
            latest_norm = _strip_accents(latest_turn.text)
            for s in updated_scores:
                if s.status == "weak":
                    kws = [k for k in re.findall(r"[a-z0-9.+#/-]{3,}", _strip_accents(s.criterion_name)) if k not in _GENERIC_CRITERION_STOPWORDS]
                    if kws and any(k in cv_source for k in kws):
                        flags_map[f"cv_mismatch:{s.criterion_name}"] = InterviewFlag(
                            flag_type="cv_mismatch",
                            title=f"Lệch thông tin CV ở mục {s.criterion_name}",
                            detail="CV có nhắc tới kỹ năng/tiêu chí này nhưng khi phỏng vấn ứng viên trả lời chưa từng làm hoặc nắm chưa chắc.",
                            evidence=latest_quote,
                            timestamp_sec=latest_turn.timestamp_sec,
                        )
            cv_years = re.findall(r"\b(\d+(?:[.,]\d+)?)\s*(?:nam|year)", cv_source)
            said_years = re.findall(r"\b(\d+(?:[.,]\d+)?)\s*(?:nam|year)", latest_norm)
            if cv_years and said_years:
                max_cv_y = max(float(y.replace(",", ".")) for y in cv_years)
                max_said_y = max(float(y.replace(",", ".")) for y in said_years)
                if max_cv_y - max_said_y >= 1.5:
                    flags_map["cv_mismatch:years"] = InterviewFlag(
                        flag_type="cv_mismatch",
                        title="Chênh lệch số năm kinh nghiệm so với CV",
                        detail=f"CV thể hiện {max_cv_y:g} năm nhưng ứng viên trả lời trực tiếp {max_said_y:g} năm.",
                        evidence=latest_quote,
                        timestamp_sec=latest_turn.timestamp_sec,
                    )

        # Tổng hợp câu hỏi gợi ý tiếp theo cho HR (ưu tiên xác minh thực chiến nếu nghi đọc AI)
        followups: List[str] = []
        suspicion = self.detect_ai_reading_suspicion(transcripts, latest_turn, room.proctoring_events)
        if suspicion:
            s_title, s_detail = suspicion
            flags_map[f"red:ai_reading:{latest_turn.formatted_time}"] = InterviewFlag(
                flag_type="red",
                title=s_title,
                detail=s_detail,
                evidence=latest_quote,
                timestamp_sec=latest_turn.timestamp_sec,
            )
            followups.append(
                "Xác minh thực chiến (chống đọc kịch bản): Trong dự án gần nhất bạn trực tiếp làm, "
                "hãy kể một lỗi/sự cố cụ thể đã xảy ra, tên module/cấu hình liên quan và từng bước bạn tự tay xử lý?"
            )

        for sc in updated_scores:
            if sc.status in {"partial", "weak"}:
                followups.append(
                    f"Hỏi đào sâu '{sc.criterion_name}': Bạn có thể nêu cụ thể vai trò cá nhân, kiến trúc/cách làm và con số kết quả khi xử lý phần này không?"
                )
            elif sc.status == "not_assessed":
                followups.append(
                    f"Kiểm tra tiêu chí chưa hỏi '{sc.criterion_name}': Bạn hãy chia sẻ kinh nghiệm thực tế gần nhất liên quan tới {sc.criterion_name}?"
                )
        for q in room.question_plan:
            if len(followups) >= 4:
                break
            if q not in followups:
                followups.append(q)

        overall = round(assessed_weighted_sum / assessed_weights, 1) if assessed_weights > 0 else 0.0
        # Nếu ứng viên nói nhiều nhưng không khớp được tiêu chí nào (VD trả lời hoàn toàn lạc đề / từ chối toàn bộ)
        if assessed_weights == 0 and any(neg in all_cand_norm for neg in negative_markers):
            overall = 15.0

        return LiveEvaluationState(
            overall_score=overall,
            match_rating=_score_to_rating(overall),
            criteria_scores=updated_scores,
            flags=list(flags_map.values())[:10],
            suggested_followups=followups[:4],
            company_fit_notes=culture_notes,
            integrity=self.compute_integrity_summary(room.proctoring_events),
            turn_count=len(candidate_turns),
            updated_at=utc_now_iso(),
        )

    async def _evaluate_with_llm(
        self,
        room: InterviewRoomDetail,
        transcripts: List[TranscriptEntry],
        base_eval: LiveEvaluationState,
    ) -> Optional[LiveEvaluationState]:
        """Dùng LLM để tinh chỉnh nhận xét ngữ nghĩa nhưng khóa chặt bằng chứng chống ảo giác."""
        transcript_text = "\n".join(
            f"[{t.formatted_time}] ({t.speaker.value.upper()} - {t.speaker_name}): {t.text}"
            for t in transcripts[-12:]
        )
        all_cand_norm = _strip_accents(" ".join(t.text for t in transcripts if t.speaker == SpeakerRole.CANDIDATE))
        criteria_names = [c.criterion_name for c in base_eval.criteria_scores]

        system_prompt = (
            "Bạn là Chuyên gia Đánh giá Phỏng vấn AI cho HR. "
            "QUY TẮC BẮT BUỘC: Chỉ chấm điểm dựa trên những gì ỨNG VIÊN thực sự nói trong transcript, "
            "mọi trích dẫn phải là nguyên văn có trong lời ứng viên. Trả về đúng JSON hợp lệ."
        )
        user_prompt = (
            f"Vị trí: {room.criteria.job_title}\n"
            f"Ngữ cảnh công ty: {room.company_context or 'Chuẩn chuyên nghiệp, làm việc nhóm'}\n"
            f"Danh sách tiêu chí cần chấm: {json.dumps(criteria_names, ensure_ascii=False)}\n"
            f"Transcript gần nhất:\n{transcript_text}\n\n"
            "Hãy trả về JSON dạng:\n"
            '{"criteria_updates":[{"criterion_name":"...","score":0-100,"status":"strong|partial|weak|not_assessed","evidence_quote":"...","reasoning":"..."}],'
            '"suggested_followups":["..."],"company_fit_notes":"..."}'
        )
        data = await self._call_json_llm(system_prompt, user_prompt)
        if not data:
            return None

        updates_by_name = {
            item.get("criterion_name"): item
            for item in (data.get("criteria_updates") or [])
            if isinstance(item, dict) and item.get("criterion_name")
        }
        merged_scores: List[LiveCriterionScore] = []
        assessed_w = 0.0
        assessed_sum = 0.0

        for base_c in base_eval.criteria_scores:
            upd = updates_by_name.get(base_c.criterion_name)
            if not upd:
                merged_scores.append(base_c)
            else:
                quote = str(upd.get("evidence_quote") or "").strip()
                quote_norm = _strip_accents(quote)
                # Anti-hallucination: chỉ nhận điểm cao nếu trích dẫn thực sự nằm trong phát biểu ứng viên
                has_real_quote = len(quote_norm) >= 6 and quote_norm[:40] in all_cand_norm
                cand_status = upd.get("status", base_c.status)
                if cand_status not in {"not_assessed", "strong", "partial", "weak"}:
                    cand_status = base_c.status

                if has_real_quote:
                    new_score = max(0.0, min(100.0, float(upd.get("score", base_c.score))))
                    ev = list(base_c.evidence)
                    if quote not in ev:
                        ev.append(quote)
                    merged_scores.append(
                        LiveCriterionScore(
                            criterion_name=base_c.criterion_name,
                            criterion_type=base_c.criterion_type,
                            weight=base_c.weight,
                            score=round(new_score, 1),
                            status=cand_status,  # type: ignore[arg-type]
                            evidence=ev[:5],
                            reasoning=str(upd.get("reasoning") or base_c.reasoning),
                        )
                    )
                else:
                    merged_scores.append(base_c)

            last = merged_scores[-1]
            if last.status != "not_assessed":
                assessed_w += last.weight
                assessed_sum += last.score * last.weight

        overall = round(assessed_sum / assessed_w, 1) if assessed_w > 0 else base_eval.overall_score
        llm_followups = [str(x).strip() for x in (data.get("suggested_followups") or []) if str(x).strip()]
        return LiveEvaluationState(
            overall_score=overall,
            match_rating=_score_to_rating(overall),
            criteria_scores=merged_scores,
            flags=base_eval.flags,
            suggested_followups=(llm_followups or base_eval.suggested_followups)[:4],
            company_fit_notes=str(data.get("company_fit_notes") or base_eval.company_fit_notes),
            turn_count=base_eval.turn_count,
            updated_at=utc_now_iso(),
        )

    async def generate_ai_interviewer_reply(
        self,
        room: InterviewRoomDetail,
        transcripts: List[TranscriptEntry],
        live_eval: LiveEvaluationState,
    ) -> Tuple[str, int, bool]:
        """
        Sinh câu hỏi / phản hồi tiếp theo khi đang ở chế độ AI Tự Phỏng vấn (ai_interviewer).
        - Ưu tiên gọi LLM thật để hiểu ngữ nghĩa (lạc đề, đọc lại câu hỏi, thiếu nghiêm túc, đào sâu).
        - Fallback thông minh khi chạy offline/mock.
        Trả về: (noi_dung_ai_noi, next_question_idx, is_finished).
        """
        plan = room.question_plan or [f"Bạn hãy giới thiệu kinh nghiệm phù hợp với vị trí {room.criteria.job_title}."]
        cand_turns = [t for t in transcripts if t.speaker == SpeakerRole.CANDIDATE]
        ai_turns = [t for t in transcripts if t.speaker == SpeakerRole.AI]

        if not ai_turns and not cand_turns:
            return plan[0], 0, False

        current_idx = min(max(0, room.current_question_idx), len(plan) - 1)
        current_question = plan[current_idx]
        next_planned_question = plan[current_idx + 1] if current_idx + 1 < len(plan) else None
        latest_cand = cand_turns[-1] if cand_turns else None
        latest_text = (latest_cand.text if latest_cand else "").strip()
        word_count = len(latest_text.split())
        max_total_ai_turns = len(plan) * 2 + 3

        closing_message = (
            f"Cảm ơn {room.candidate_name} đã dành thời gian tham gia buổi phỏng vấn vị trí {room.criteria.job_title}. "
            "AI đã ghi nhận đầy đủ các câu trả lời của bạn để gửi báo cáo đánh giá tới bộ phận Nhân sự. Chúc bạn một ngày tốt lành!"
        )

        # Kiểm tra giới hạn lượt an toàn tránh lặp vô hạn
        if len(ai_turns) >= max_total_ai_turns:
            return closing_message, len(plan) - 1, True

        needs_real_world_probe = (
            latest_cand is not None
            and any("Xác minh thực chiến" in q for q in live_eval.suggested_followups)
            and not any("xác minh thực chiến" in t.text.lower() for t in ai_turns[-1:])
        )

        # 1. Gọi LLM thật để hiểu ngữ nghĩa & điều phối tự nhiên như người phỏng vấn thực thụ
        if latest_cand and self._has_active_llm():
            history_text = "\n".join(
                f"- {'AI' if t.speaker == SpeakerRole.AI else ('HR' if t.speaker == SpeakerRole.HR else 'Ứng viên')}: {t.text}"
                for t in transcripts[-10:]
            )
            system_prompt = (
                "Bạn là Chuyên viên Phỏng vấn AI chuyên nghiệp, lịch sự nhưng sắc bén, nói tiếng Việt tự nhiên.\n"
                "Nhiệm vụ: đọc kỹ ý nghĩa câu trả lời mới nhất của ứng viên so với câu hỏi hiện tại và quyết định bước tiếp theo.\n"
                "QUY TẮC BẮT BUỘC:\n"
                "1. Không bao giờ cảm ơn máy móc nếu ứng viên trả lời lạc đề, né tránh, nói đùa hoặc có lời lẽ thiếu nghiêm túc.\n"
                "2. Nếu ứng viên yêu cầu đọc lại / nhắc lại / giải thích câu hỏi -> intent='repeat_or_clarify', action='repeat' (nhắc lại rõ câu hỏi hiện tại).\n"
                "3. Nếu ứng viên trả lời lạc đề (ví dụ hỏi Backend nhưng nói sang công nghệ/nội dung không liên quan) -> intent='off_topic', action='redirect' (chỉ ra nhẹ nhàng sự lệch trọng tâm và dẫn ứng viên quay lại câu hỏi hiện tại).\n"
                "4. Nếu ứng viên nói đùa, công kích, xúc phạm hoặc thừa nhận gian dối -> intent='inappropriate', action='redirect' (giữ thái độ bình tĩnh, chuyên nghiệp, nhắc tập trung vào buổi phỏng vấn và mời trả lời lại câu hỏi hiện tại).\n"
                "5. Nếu ứng viên trả lời còn quá chung chung/ngắn hoặc có cảnh báo nghi đọc kịch bản -> intent='partial', action='follow_up' (hỏi đào sâu 1 câu sát với ý vừa nêu hoặc yêu cầu ví dụ sự cố thực tế).\n"
                "6. Nếu ứng viên trả lời đúng trọng tâm -> intent='answered'. Nếu còn câu hỏi kế tiếp dự kiến thì action='next_question' (nhận xét ngắn 1 câu bám sát chi tiết ứng viên vừa chia sẻ rồi chuyển sang câu hỏi kế tiếp). Nếu đã là câu cuối thì action='finish' (cảm ơn và kết thúc lịch sự).\n"
                "7. Viết trường reply ngắn gọn 1-3 câu tự nhiên như đang nói chuyện, KHÔNG dùng markdown (** , *, gạch đầu dòng) để đọc giọng nói mượt mà.\n"
                "Chỉ trả về đúng 1 JSON object hợp lệ."
            )
            user_prompt = (
                f"Vị trí tuyển dụng: {room.criteria.job_title}\n"
                f"Tên ứng viên: {room.candidate_name}\n"
                f"Tóm tắt CV: {(room.cv_summary or 'Không có')[:500]}\n"
                f"Ngữ cảnh công ty: {(room.company_context or 'Chuẩn chuyên nghiệp')[:400]}\n"
                f"Câu hỏi hiện tại ({current_idx + 1}/{len(plan)}): {current_question}\n"
                f"Câu hỏi kế tiếp dự kiến: {next_planned_question or 'KHÔNG CÒN (đây là câu cuối)'}\n"
                f"Cảnh báo nghi vấn đọc AI/kịch bản: {'CÓ - nên hỏi xác minh thực chiến' if needs_real_world_probe else 'Không'}\n"
                f"Lịch sử hội thoại gần nhất:\n{history_text}\n\n"
                f"Phát biểu mới nhất của ứng viên: {latest_text}\n\n"
                "Trả về JSON theo mẫu:\n"
                '{"intent":"answered|partial|off_topic|repeat_or_clarify|inappropriate","action":"next_question|follow_up|repeat|redirect|finish","reply":"..."}'
            )
            llm_data = await self._call_json_llm(system_prompt, user_prompt, temperature=0.2)
            if isinstance(llm_data, dict):
                raw_action = str(llm_data.get("action") or "").strip().lower()
                reply_text = _clean_tts_plain_text(str(llm_data.get("reply") or ""))
                if reply_text:
                    if raw_action in {"repeat", "redirect", "follow_up"}:
                        return reply_text, current_idx, False
                    if raw_action == "finish":
                        if current_idx >= len(plan) - 1 or len(ai_turns) >= max_total_ai_turns:
                            return reply_text, len(plan) - 1, True
                        # Nếu vẫn còn câu hỏi trong kế hoạch, không kết thúc sớm
                        return reply_text, current_idx + 1, False
                    if raw_action == "next_question":
                        next_idx = current_idx + 1
                        if next_idx >= len(plan):
                            return closing_message, len(plan) - 1, True
                        return reply_text, next_idx, False

        # 2. Fallback thông minh khi chạy offline/mock hoặc LLM gặp lỗi
        heuristic_intent = _classify_candidate_turn_heuristic(latest_text)
        if heuristic_intent == "repeat_or_clarify":
            return (
                f"Chắc chắn rồi, mình xin nhắc lại câu hỏi hiện tại: {current_question}",
                current_idx,
                False,
            )
        if heuristic_intent == "inappropriate":
            return (
                "Mình đề nghị chúng ta giữ tác phong chuyên nghiệp và tập trung vào buổi phỏng vấn nhé. "
                f"Mình xin quay lại câu hỏi hiện tại: {current_question}",
                current_idx,
                False,
            )

        if needs_real_world_probe:
            probe_real = (
                "Câu trả lời vừa rồi khá tổng quan. Để xác minh thực chiến, bạn có thể kể cụ thể một sự cố thực tế "
                "bạn từng tự tay debug trong dự án, nguyên nhân gốc và lệnh hoặc bước xử lý cụ thể?"
            )
            return probe_real, current_idx, False

        if latest_cand and word_count < 10 and current_idx < len(plan) - 1:
            probe = (
                "Bạn có thể nói rõ hơn một chút về tình huống cụ thể, "
                "cách bạn trực tiếp xử lý và kết quả đạt được được không?"
            )
            return probe, current_idx, False

        next_idx = current_idx + 1
        if next_idx >= len(plan):
            return closing_message, len(plan) - 1, True

        next_question = plan[next_idx]
        ack = (
            "Cảm ơn chia sẻ rất cụ thể của bạn."
            if word_count >= 20
            else "Mình đã ghi nhận câu trả lời của bạn."
        )
        return f"{ack} Câu hỏi tiếp theo: {next_question}", next_idx, False

    @staticmethod
    def generate_final_report(
        room: InterviewRoomDetail,
        transcripts: List[TranscriptEntry],
        live_eval: LiveEvaluationState,
    ) -> InterviewReport:
        """
        Tổng hợp báo cáo cuối buổi phỏng vấn cho HR.
        Các tiêu chí bắt buộc chưa được kiểm chứng trong buổi nói chuyện tính 0 điểm ở tổng điểm cuối.
        """
        total_w = 0.0
        weighted_sum = 0.0
        strengths: List[str] = []
        concerns: List[str] = []

        for crit_score in live_eval.criteria_scores:
            w = max(0.1, crit_score.weight)
            total_w += w
            eff_score = crit_score.score if crit_score.status != "not_assessed" else 0.0
            weighted_sum += eff_score * w

            if crit_score.status == "strong":
                ev_sample = f" (Bằng chứng: {crit_score.evidence[0]})" if crit_score.evidence else ""
                strengths.append(f"{crit_score.criterion_name} ({crit_score.score:.0f}/100){ev_sample}")
            elif crit_score.status in {"weak", "not_assessed"}:
                concerns.append(f"{crit_score.criterion_name}: {crit_score.reasoning}")

        for flag in live_eval.flags:
            if flag.flag_type == "green" and len(strengths) < 6:
                item = f"{flag.title}: {flag.detail}"
                if item not in strengths:
                    strengths.append(item)
            elif flag.flag_type in {"red", "cv_mismatch"}:
                item = f"{flag.title}: {flag.detail}"
                if item not in concerns:
                    concerns.append(item)

        final_score = round(weighted_sum / total_w, 1) if total_w > 0 else round(live_eval.overall_score, 1)
        rating = _score_to_rating(final_score)
        is_passed = final_score >= room.criteria.passing_score

        red_or_mismatch = [f for f in live_eval.flags if f.flag_type in {"red", "cv_mismatch"}]
        if is_passed and not red_or_mismatch:
            recommendation = InterviewRecommendation.HIRE
        elif final_score >= 50.0 or is_passed:
            recommendation = InterviewRecommendation.CONSIDER
        else:
            recommendation = InterviewRecommendation.NO_HIRE

        duration_sec = max((t.timestamp_sec for t in transcripts), default=0.0)
        cand_turn_count = sum(1 for t in transcripts if t.speaker == SpeakerRole.CANDIDATE)

        rec_vi = {
            InterviewRecommendation.HIRE: "ĐỀ XUẤT TUYỂN DỤNG (HIRE)",
            InterviewRecommendation.CONSIDER: "CÂN NHẮC THÊM / VÒNG TIẾP (CONSIDER)",
            InterviewRecommendation.NO_HIRE: "CHƯA PHÙ HỢP (NO_HIRE)",
        }[recommendation]

        integrity = InterviewEvaluatorService.compute_integrity_summary(room.proctoring_events)
        if integrity.risk_level in {"MEDIUM", "HIGH"}:
            concerns.append(
                f"Cảnh báo giám sát trung thực (Điểm trung thực: {integrity.integrity_score:.0f}/100, mức {integrity.risk_level}, "
                f"{integrity.total_events} sự kiện): HR cần kiểm tra lại nhật ký chuyển tab / khung hình."
            )

        summary_parts = [
            f"Ứng viên {room.candidate_name} hoàn thành buổi phỏng vấn vị trí {room.criteria.job_title} "
            f"({cand_turn_count} lượt trả lời) với điểm tổng hợp {final_score:.1f}/100 ({rating.value}).",
            f"Kết luận: {rec_vi} (ngưỡng đỗ: {room.criteria.passing_score:.0f}/100). Chỉ số trung thực: {integrity.integrity_score:.0f}/100 ({integrity.risk_level}).",
        ]
        if strengths:
            summary_parts.append(f"Điểm mạnh nổi bật: {strengths[0]}.")
        if concerns:
            summary_parts.append(f"Điểm cần lưu ý: {concerns[0]}.")

        return InterviewReport(
            room_id=room.room_id,
            candidate_name=room.candidate_name,
            job_title=room.criteria.job_title,
            mode=room.mode,
            overall_score=final_score,
            match_rating=rating,
            is_passed=is_passed,
            recommendation=recommendation,
            executive_summary=" ".join(summary_parts),
            strengths=strengths[:6],
            concerns=concerns[:6],
            company_culture_fit=live_eval.company_fit_notes,
            criteria_scores=live_eval.criteria_scores,
            flags=live_eval.flags,
            integrity=integrity,
            transcript_count=len(transcripts),
            duration_sec=round(duration_sec, 1),
            generated_at=utc_now_iso(),
        )


_evaluator = InterviewEvaluatorService()


def get_interview_evaluator() -> InterviewEvaluatorService:
    """Trả về singleton InterviewEvaluatorService."""
    return _evaluator
