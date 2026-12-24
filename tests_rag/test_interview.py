"""
tests_rag/test_interview.py
Kiểm thử toàn diện phân hệ Phỏng vấn Trực tiếp cùng AI (LiveKit JWT, SQLite Store,
phân quyền HR vs Ứng viên, WebSocket thời gian thực, AI Interviewer & HR Copilot).
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from core.config import get_settings
from services import interview_store as store_mod
from services.livekit_service import LiveKitTokenService
from server import app


@pytest.fixture()
def isolated_interview_env(tmp_path, monkeypatch):
    """Cô lập SQLite DB và cấu hình LiveKit giả lập cho từng test case."""
    db_file = tmp_path / "interviews_test.db"
    monkeypatch.setenv("INTERVIEW_DB_PATH", str(db_file))
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.delenv("HR_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_URL", raising=False)
    monkeypatch.delenv("LIVEKIT_API_KEY", raising=False)
    monkeypatch.delenv("LIVEKIT_API_SECRET", raising=False)
    get_settings.cache_clear()
    with store_mod._store_lock:
        store_mod._default_store = None
        store_mod._default_store_path = None
    yield db_file
    get_settings.cache_clear()
    with store_mod._store_lock:
        store_mod._default_store = None
        store_mod._default_store_path = None


def _sample_room_payload(mode: str = "hr_copilot", cv_summary: str | None = None) -> dict:
    return {
        "candidate_name": "Trần Minh Tuấn",
        "candidate_email": "tuan@example.com",
        "mode": mode,
        "criteria": {
            "job_title": "Senior Backend Python",
            "min_total_experience_years": 3,
            "required_skills": ["Python", "FastAPI", "Docker"],
            "preferred_skills": ["Redis"],
            "passing_score": 70.0,
        },
        "cv_summary": cv_summary,
        "initial_questions": ["Hãy chia sẻ một dự án FastAPI tối ưu hiệu năng mà bạn từng làm."],
    }


def test_livekit_hs256_token_generation_and_verification():
    lk = LiveKitTokenService(
        url="wss://demo.livekit.cloud",
        api_key="APIkey123",
        api_secret="SecretKeyMustBeLongEnoughForHS256Signing1234",
    )
    assert lk.is_configured() is True

    hr_jwt = lk.create_access_token(
        room_name="iv-demo01",
        identity="hr-iv-demo01",
        participant_name="HR Phỏng vấn",
        role="hr",
    )
    cand_jwt = lk.create_access_token(
        room_name="iv-demo01",
        identity="cand-iv-demo01",
        participant_name="Trần Minh Tuấn",
        role="candidate",
    )
    assert hr_jwt and cand_jwt

    hr_claims = LiveKitTokenService.verify_token_for_testing(
        hr_jwt, "SecretKeyMustBeLongEnoughForHS256Signing1234"
    )
    cand_claims = LiveKitTokenService.verify_token_for_testing(
        cand_jwt, "SecretKeyMustBeLongEnoughForHS256Signing1234"
    )
    assert hr_claims["iss"] == "APIkey123"
    assert hr_claims["video"]["room"] == "iv-demo01"
    assert hr_claims["video"]["roomJoin"] is True
    assert hr_claims["video"]["roomAdmin"] is True
    assert cand_claims["video"]["roomAdmin"] is False


def test_room_crud_auth_isolation_and_hr_api_key(isolated_interview_env, monkeypatch):
    client = TestClient(app)
    resp = client.post("/api/v1/interview/rooms", json=_sample_room_payload())
    assert resp.status_code == 200
    detail = resp.json()
    room_id = detail["room_id"]
    assert detail["hr_token"] != detail["candidate_token"]
    assert detail["candidate_join_path"] == f"/join/{room_id}?token={detail['candidate_token']}"

    # Ứng viên join không được thấy hr_token, bảng điểm live hay tiêu chí nội bộ
    cand_join = client.get(f"/api/v1/interview/rooms/{room_id}/join?token={detail['candidate_token']}")
    assert cand_join.status_code == 200
    cj = cand_join.json()
    assert cj["role"] == "candidate"
    assert cj["live_evaluation"] is None
    assert cj["final_report"] is None
    assert cj["question_plan"] == []
    assert "hr_token" not in cj

    # Token sai -> 403
    bad_join = client.get(f"/api/v1/interview/rooms/{room_id}/join?token=wrong-token")
    assert bad_join.status_code == 403

    # Ứng viên không có quyền kết thúc phỏng vấn -> 403
    cand_end = client.post(f"/api/v1/interview/rooms/{room_id}/end?token={detail['candidate_token']}")
    assert cand_end.status_code == 403

    # Kiểm tra HR_API_KEY guard
    monkeypatch.setenv("HR_API_KEY", "super-hr-secret")
    get_settings.cache_clear()
    unauth_list = client.get("/api/v1/interview/rooms")
    assert unauth_list.status_code == 403
    auth_list = client.get("/api/v1/interview/rooms", headers={"X-HR-API-Key": "super-hr-secret"})
    assert auth_list.status_code == 200
    assert any(r["room_id"] == room_id for r in auth_list.json())


def test_hr_copilot_websocket_live_evaluation_isolated_to_hr(isolated_interview_env):
    client = TestClient(app)
    room = client.post("/api/v1/interview/rooms", json=_sample_room_payload("hr_copilot")).json()
    room_id = room["room_id"]
    hr_token = room["hr_token"]
    cand_token = room["candidate_token"]

    with client.websocket_connect(f"/api/v1/interview/ws/{room_id}?token={hr_token}") as hr_ws, \
         client.websocket_connect(f"/api/v1/interview/ws/{room_id}?token={cand_token}") as cand_ws:
        hr_snap = hr_ws.receive_json()
        cand_snap = cand_ws.receive_json()
        assert hr_snap["type"] == "room_state" and "live_evaluation" in hr_snap
        assert cand_snap["type"] == "room_state" and "live_evaluation" not in cand_snap

        # Ứng viên trả lời chi tiết đầy đủ Python, FastAPI, Docker và 4 năm kinh nghiệm
        cand_ws.send_json({
            "type": "transcript_final",
            "text": (
                "Tôi có 4 năm kinh nghiệm lập trình Python và FastAPI. Trong dự án gần nhất tôi thiết kế "
                "API xử lý bất đồng bộ, tối ưu cache Redis giúp giảm 40% độ trễ, đóng gói Docker triển khai "
                "production và luôn phối hợp team theo quy trình."
            ),
            "timestamp_sec": 35.0,
        })

        # Ứng viên chỉ nhận lại transcript, không nhận evaluation_update
        cand_msg = cand_ws.receive_json()
        assert cand_msg["type"] == "transcript"
        assert cand_msg["entry"]["formatted_time"] == "00:35"

        hr_msg1 = hr_ws.receive_json()
        hr_msg2 = hr_ws.receive_json()
        assert {hr_msg1["type"], hr_msg2["type"]} == {"transcript", "evaluation_update"}
        eval_msg = hr_msg2 if hr_msg2["type"] == "evaluation_update" else hr_msg1
        live_eval = eval_msg["live_evaluation"]
        assert live_eval["overall_score"] >= 80.0
        assert live_eval["match_rating"] in {"STRONG_FIT", "POTENTIAL_FIT"}
        assert any(
            "[00:35]" in ev
            for cs in live_eval["criteria_scores"]
            for ev in cs["evidence"]
        )

        # HR kết thúc phỏng vấn -> chỉ HR nhận report đầy đủ
        hr_ws.send_json({"type": "end_interview"})
        hr_end = hr_ws.receive_json()
        cand_end = cand_ws.receive_json()
        assert hr_end["type"] == "interview_completed"
        assert hr_end["report"]["recommendation"] == "HIRE"
        assert hr_end["report"]["is_passed"] is True
        assert cand_end["type"] == "interview_completed"
        assert "report" not in cand_end


def test_ai_interviewer_mode_question_flow_and_cv_mismatch(isolated_interview_env):
    client = TestClient(app)
    payload = _sample_room_payload(
        mode="ai_interviewer",
        cv_summary="Ứng viên ghi 5 năm kinh nghiệm Python, FastAPI và Docker production.",
    )
    room = client.post("/api/v1/interview/rooms", json=payload).json()
    room_id = room["room_id"]
    cand_token = room["candidate_token"]
    hr_token = room["hr_token"]

    with client.websocket_connect(f"/api/v1/interview/ws/{room_id}?token={cand_token}") as cand_ws:
        _ = cand_ws.receive_json()  # room_state
        cand_ws.send_json({"type": "ai_start"})
        m1 = cand_ws.receive_json()
        m2 = cand_ws.receive_json()
        assert {m1["type"], m2["type"]} == {"transcript", "ai_question"}
        q_msg = m2 if m2["type"] == "ai_question" else m1
        assert q_msg["question_idx"] == 0
        assert len(q_msg["text"]) > 10

        # Ứng viên trả lời mâu thuẫn CV và chưa từng làm Docker
        cand_ws.send_json({
            "type": "transcript_final",
            "text": "Thực ra tôi mới có 1 năm kinh nghiệm Python thôi và chưa từng làm Docker bao giờ.",
            "timestamp_sec": 20.0,
        })
        frames = [cand_ws.receive_json(), cand_ws.receive_json(), cand_ws.receive_json()]
        frame_types = [f["type"] for f in frames]
        assert "ai_question" in frame_types
        assert "evaluation_update" not in frame_types

    # Kiểm tra HR xem chi tiết đã phát hiện cờ cv_mismatch / red flag và đánh giá yếu
    hr_detail = client.get(f"/api/v1/interview/rooms/{room_id}").json()
    flags = hr_detail["live_evaluation"]["flags"]
    assert any(fl["flag_type"] in {"cv_mismatch", "red"} for fl in flags)

    report_resp = client.post(f"/api/v1/interview/rooms/{room_id}/end?token={hr_token}")
    assert report_resp.status_code == 200
    report = report_resp.json()
    assert report["recommendation"] == "NO_HIRE"
    assert report["is_passed"] is False


def test_tts_endpoint_graceful_browser_fallback(isolated_interview_env, monkeypatch):
    monkeypatch.setenv("INTERVIEW_TTS_PROVIDER", "browser")
    get_settings.cache_clear()
    client = TestClient(app)
    resp = client.post("/api/v1/interview/tts", json={"text": "Xin chào ứng viên"})
    assert resp.status_code == 204
    assert resp.headers.get("X-TTS-Fallback") == "browser"


def test_stt_endpoint_with_gemini_fallback(isolated_interview_env, monkeypatch):
    from services import interview_speech

    interview_speech.reset_stt_provider_caches()
    monkeypatch.setenv("GOOGLE_API_KEY", "test-google-key")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()

    class _FakeResponse:
        status_code = 200

        @staticmethod
        def json():
            return {
                "candidates": [
                    {"content": {"parts": [{"text": "Tôi có 3 năm kinh nghiệm Python và FastAPI."}]}}
                ]
            }

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResponse()

    monkeypatch.setattr("services.interview_speech.httpx.AsyncClient", _FakeAsyncClient)

    client = TestClient(app)
    cfg = client.get("/api/v1/interview/config").json()
    assert cfg["server_stt_available"] is True

    stt_resp = client.post(
        "/api/v1/interview/stt",
        files={"audio": ("answer.webm", b"fake-audio-bytes", "audio/webm")},
    )
    assert stt_resp.status_code == 200
    assert stt_resp.json() == {
        "text": "Tôi có 3 năm kinh nghiệm Python và FastAPI.",
        "provider": "gemini_audio",
        "error": None,
    }


def test_proctoring_layers_1_2_3_and_strict_hr_isolation(isolated_interview_env):
    client = TestClient(app)
    room = client.post("/api/v1/interview/rooms", json=_sample_room_payload("hr_copilot")).json()
    room_id = room["room_id"]
    hr_token = room["hr_token"]
    cand_token = room["candidate_token"]

    with client.websocket_connect(f"/api/v1/interview/ws/{room_id}?token={hr_token}") as hr_ws, \
         client.websocket_connect(f"/api/v1/interview/ws/{room_id}?token={cand_token}") as cand_ws:
        hr_snap = hr_ws.receive_json()
        cand_snap = cand_ws.receive_json()
        assert "proctoring_events" in hr_snap
        assert "proctoring_events" not in cand_snap

        # Lớp 1 (tab_switch + paste_detected) & Lớp 3 (multiple_faces)
        cand_ws.send_json({
            "type": "proctoring_event",
            "event_type": "tab_switch",
            "severity": "medium",
            "title": "Chuyển tab trình duyệt",
            "detail": "Rời tab 8.5s",
            "duration_sec": 8.5,
            "timestamp_sec": 15.0,
        })
        cand_ws.send_json({
            "type": "proctoring_event",
            "event_type": "multiple_faces",
            "severity": "high",
            "title": "Phát hiện 2 người trong khung hình",
            "detail": "Có 2 khuôn mặt cùng lúc",
            "duration_sec": 3.0,
            "timestamp_sec": 22.0,
        })
        cand_ws.send_json({
            "type": "proctoring_event",
            "event_type": "paste_detected",
            "severity": "high",
            "title": "Dán văn bản (Paste)",
            "detail": "Dán 250 ký tự",
            "timestamp_sec": 25.0,
        })

        a1 = hr_ws.receive_json()
        a2 = hr_ws.receive_json()
        a3 = hr_ws.receive_json()
        assert all(m["type"] == "proctoring_alert" for m in (a1, a2, a3))
        assert a3["integrity"]["risk_level"] in {"MEDIUM", "HIGH"}
        assert a3["integrity"]["integrity_score"] < 70.0

        # Lớp 2: Ngay sau khi chuyển tab + paste, ứng viên gửi câu trả lời văn phong AI
        cand_ws.send_json({
            "type": "transcript_final",
            "text": (
                "Thứ nhất, FastAPI hỗ trợ bất đồng bộ rất tốt. Thứ hai, Docker giúp đóng gói đồng nhất môi trường. "
                "Thứ ba, các lợi ích chính là dễ mở rộng. Tổng kết lại đây là công nghệ hiện đại."
            ),
            "timestamp_sec": 30.0,
        })

        # Ứng viên CHỈ nhận được transcript, KHÔNG nhận proctoring_alert hay evaluation_update
        cand_msg = cand_ws.receive_json()
        assert cand_msg["type"] == "transcript"

        # HR nhận transcript + proctoring_alert (ai_reading_suspected) + evaluation_update kèm câu hỏi xác minh thực chiến
        hr_msgs = [hr_ws.receive_json(), hr_ws.receive_json(), hr_ws.receive_json()]
        hr_types = {m["type"] for m in hr_msgs}
        assert hr_types == {"transcript", "proctoring_alert", "evaluation_update"}
        eval_msg = next(m for m in hr_msgs if m["type"] == "evaluation_update")
        live_eval = eval_msg["live_evaluation"]
        assert live_eval["integrity"]["counts_by_type"].get("ai_reading_suspected", 0) >= 1
        assert any("Xác minh thực chiến" in q for q in live_eval["suggested_followups"])

        # Kết thúc phỏng vấn -> Báo cáo HR có đầy đủ thống kê Trung thực
        hr_ws.send_json({"type": "end_interview"})
        hr_end = hr_ws.receive_json()
        cand_end = cand_ws.receive_json()
        assert hr_end["type"] == "interview_completed"
        assert hr_end["report"]["integrity"]["total_events"] == 4
        assert hr_end["report"]["integrity"]["risk_level"] in {"MEDIUM", "HIGH"}
        assert cand_end["type"] == "interview_completed"
        assert "report" not in cand_end


@pytest.mark.asyncio
async def test_transcribe_audio_gemini_fallback_on_404_and_header_key(monkeypatch):
    import httpx
    from services import interview_speech

    interview_speech.reset_stt_provider_caches()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL_NAME", "gemini-2.5-flash")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-test-key")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()

    recorded_calls = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    async def fake_post(self, url, *args, **kwargs):
        recorded_calls.append({"url": url, "headers": kwargs.get("headers") or {}, "params": kwargs.get("params")})
        if len(recorded_calls) == 1:
            return FakeResponse(404, {"error": {"code": 404, "message": "model not found"}})
        return FakeResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": "Tôi có 4 năm kinh nghiệm Python và FastAPI."}]}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    try:
        text, provider, err = await interview_speech.transcribe_audio_bytes_detailed(
            b"fake-audio-bytes-webm",
            content_type="audio/webm;codecs=opus",
        )
        assert text == "Tôi có 4 năm kinh nghiệm Python và FastAPI."
        assert provider == "gemini_audio"
        assert err is None
        assert len(recorded_calls) == 2
        for call in recorded_calls:
            assert call["headers"].get("x-goog-api-key") == "dummy-google-test-key"
            assert not call["params"] or "key" not in call["params"]
            assert "key=" not in call["url"]
    finally:
        interview_speech.reset_stt_provider_caches()
        get_settings.cache_clear()


def test_interview_stt_endpoint_returns_transcript_and_surfaces_errors(isolated_interview_env, monkeypatch):
    import httpx
    from services import interview_speech

    interview_speech.reset_stt_provider_caches()
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-test-key")
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    get_settings.cache_clear()

    client = TestClient(app)

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    async def fake_post_ok(self, url, *args, **kwargs):
        return FakeResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": "Tôi từng tối ưu truy vấn PostgreSQL."}]}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_ok)
    ok_resp = client.post(
        "/api/v1/interview/stt",
        files={"audio": ("turn.webm", b"fake-webm-bytes", "audio/webm")},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {
        "text": "Tôi từng tối ưu truy vấn PostgreSQL.",
        "provider": "gemini_audio",
        "error": None,
    }

    interview_speech.reset_stt_provider_caches()

    async def fake_post_fail(self, url, *args, **kwargs):
        return FakeResponse(503, {"error": {"message": "service unavailable"}})

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post_fail)
    fail_resp = client.post(
        "/api/v1/interview/stt",
        files={"audio": ("turn.ogg", b"fake-ogg-bytes", "audio/ogg")},
    )
    assert fail_resp.status_code == 200
    fail_data = fail_resp.json()
    assert fail_data["text"] == ""
    assert fail_data["provider"] == "none"
    assert isinstance(fail_data["error"], str) and len(fail_data["error"]) > 0
    assert "dummy-google-test-key" not in fail_data["error"]
    interview_speech.reset_stt_provider_caches()


@pytest.mark.asyncio
async def test_ai_interviewer_meta_intents_and_no_early_finish(isolated_interview_env):
    from services.interview_evaluator import get_interview_evaluator
    from services.interview_store import get_interview_store

    client = TestClient(app)
    payload = _sample_room_payload(mode="ai_interviewer")
    room_data = client.post("/api/v1/interview/rooms", json=payload).json()
    room_id = room_data["room_id"]
    store = get_interview_store()
    evaluator = get_interview_evaluator()

    store.append_transcript(room_id, "ai", "AI Phỏng vấn", room_data["question_plan"][0], 0.0)
    store.append_transcript(room_id, "candidate", "Trần Minh Tuấn", "Bạn có thể đọc lại câu hỏi giúp tôi không?", 5.0)
    room = store.get_room(room_id)
    reply1, idx1, done1 = await evaluator.generate_ai_interviewer_reply(room, room.transcripts, room.live_evaluation)
    assert idx1 == 0
    assert done1 is False
    assert "nhắc lại câu hỏi" in reply1.lower()

    store.append_transcript(room_id, "ai", "AI Phỏng vấn", reply1, 7.0)
    store.append_transcript(room_id, "candidate", "Trần Minh Tuấn", "Bạn có phải bị ngu không?", 12.0)
    room = store.get_room(room_id)
    reply2, idx2, done2 = await evaluator.generate_ai_interviewer_reply(room, room.transcripts, room.live_evaluation)
    assert idx2 == 0
    assert done2 is False
    assert "cảm ơn câu trả lời" not in reply2.lower()
    assert "chuyên nghiệp" in reply2.lower()


@pytest.mark.asyncio
async def test_ai_interviewer_llm_contextual_reply_and_gemini_503_fallback(isolated_interview_env, monkeypatch):
    import httpx
    import json
    from services.interview_evaluator import get_interview_evaluator
    from services.interview_store import get_interview_store

    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL_NAME", "gemini-2.5-flash")
    monkeypatch.setenv("GOOGLE_API_KEY", "dummy-google-key")
    get_settings.cache_clear()

    client = TestClient(app)
    room_data = client.post("/api/v1/interview/rooms", json=_sample_room_payload("ai_interviewer")).json()
    room_id = room_data["room_id"]
    store = get_interview_store()
    evaluator = get_interview_evaluator()
    store.append_transcript(room_id, "ai", "AI Phỏng vấn", room_data["question_plan"][0], 0.0)
    store.append_transcript(room_id, "candidate", "Trần Minh Tuấn", "Mình thích làm app Android bằng Kotlin.", 8.0)

    calls = []

    class FakeResponse:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    async def fake_post(self, url, *args, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            return FakeResponse(503, {"error": {"code": 503, "message": "high demand"}})
        llm_json = {
            "intent": "off_topic",
            "action": "redirect",
            "reply": "Hiện chúng ta đang phỏng vấn vị trí Backend Python. Bạn vui lòng chia sẻ kinh nghiệm Python gần đây nhé.",
        }
        return FakeResponse(
            200,
            {"candidates": [{"content": {"parts": [{"text": json.dumps(llm_json, ensure_ascii=False)}]}}]},
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    room = store.get_room(room_id)
    reply, next_idx, finished = await evaluator.generate_ai_interviewer_reply(
        room, room.transcripts, room.live_evaluation
    )
    assert len(calls) == 2
    assert next_idx == 0
    assert finished is False
    assert "Backend Python" in reply


@pytest.mark.asyncio
async def test_tts_retry_gtts_fallback_and_cache(isolated_interview_env, monkeypatch):
    from services import interview_speech

    interview_speech.reset_tts_cache()
    monkeypatch.setenv("INTERVIEW_TTS_PROVIDER", "edge")
    monkeypatch.setenv("INTERVIEW_TTS_VOICE", "vi-VN-HoaiMyNeural")
    get_settings.cache_clear()

    # 1. Edge TTS lỗi lần 1 (close code 1006), thành công lần 2 + cache hit lần gọi sau
    edge_calls = []

    async def fake_edge_flaky(clean_text: str, voice: str):
        edge_calls.append(voice)
        if len(edge_calls) == 1:
            raise RuntimeError("close code 1006")
        return b"ID3" + b"\x00" * 300

    async def fake_sleep(_delay: float):
        return None

    monkeypatch.setattr(interview_speech, "_try_edge_tts", fake_edge_flaky)
    monkeypatch.setattr(interview_speech.asyncio, "sleep", fake_sleep)

    audio1, prov1 = await interview_speech.synthesize_speech_mp3("**Xin chào** bạn!")
    assert prov1 == "edge"
    assert audio1 is not None and len(audio1) >= 200
    assert len(edge_calls) == 2

    audio2, prov2 = await interview_speech.synthesize_speech_mp3("**Xin chào** bạn!")
    assert prov2 == "edge"
    assert audio2 == audio1
    assert len(edge_calls) == 2  # cache hit

    # 2. Edge TTS lỗi cả 3 lần -> fallback gTTS sạch
    interview_speech.reset_tts_cache()
    fail_voices = []

    async def fake_edge_always_fail(clean_text: str, voice: str):
        fail_voices.append(voice)
        raise RuntimeError("close code 1006")

    def fake_gtts_ok(clean_text: str):
        return b"ID3" + b"\x01" * 260

    monkeypatch.setattr(interview_speech, "_try_edge_tts", fake_edge_always_fail)
    monkeypatch.setattr(interview_speech, "_synthesize_gtts_sync", fake_gtts_ok)

    audio3, prov3 = await interview_speech.synthesize_speech_mp3("Câu hỏi dự phòng mới")
    assert prov3 == "gtts"
    assert audio3 is not None and len(audio3) >= 200
    assert len(fail_voices) == 3
    interview_speech.reset_tts_cache()


def test_candidate_leave_room_behavior(isolated_interview_env):
    client = TestClient(app)

    # 1. AI Interviewer: ứng viên rời phòng -> chốt báo cáo cho HR, không lộ báo cáo cho ứng viên
    ai_room = client.post("/api/v1/interview/rooms", json=_sample_room_payload("ai_interviewer")).json()
    ai_room_id = ai_room["room_id"]
    ai_cand_token = ai_room["candidate_token"]
    ai_hr_token = ai_room["hr_token"]

    with client.websocket_connect(f"/api/v1/interview/ws/{ai_room_id}?token={ai_hr_token}") as hr_ws:
        _ = hr_ws.receive_json()  # room_state
        leave_resp = client.post(f"/api/v1/interview/rooms/{ai_room_id}/leave?token={ai_cand_token}")
        assert leave_resp.status_code == 200
        body = leave_resp.json()
        assert body["left"] is True
        assert body["status"] == "completed"
        assert "report" not in body

        msg1 = hr_ws.receive_json()
        msg2 = hr_ws.receive_json()
        types = {msg1["type"], msg2["type"]}
        assert types == {"participant_left", "interview_completed"}

    # /end vẫn cấm ứng viên (403)
    end_forbidden = client.post(f"/api/v1/interview/rooms/{ai_room_id}/end?token={ai_cand_token}")
    assert end_forbidden.status_code == 403

    # 2. HR Copilot: ứng viên rời phòng -> chỉ báo HR, KHÔNG tự đóng phòng
    hc_room = client.post("/api/v1/interview/rooms", json=_sample_room_payload("hr_copilot")).json()
    hc_room_id = hc_room["room_id"]
    hc_cand_token = hc_room["candidate_token"]
    hc_hr_token = hc_room["hr_token"]

    with client.websocket_connect(f"/api/v1/interview/ws/{hc_room_id}?token={hc_hr_token}") as hr_ws:
        _ = hr_ws.receive_json()
        leave_hc = client.post(f"/api/v1/interview/rooms/{hc_room_id}/leave?token={hc_cand_token}")
        assert leave_hc.status_code == 200
        assert leave_hc.json()["status"] == "waiting"
        alert = hr_ws.receive_json()
        assert alert["type"] == "participant_left"
