"""
services/interview_speech.py
Tầng chuyển đổi giọng nói cho Phỏng vấn Trực tiếp cùng AI:
- TTS (Text-to-Speech): hỗ trợ Edge TTS (giọng Việt miễn phí), OpenAI TTS, hoặc fallback trình duyệt.
- STT (Speech-to-Text): hỗ trợ đa tầng (Deepgram -> OpenAI Whisper -> Gemini Audio)
  để chạy ổn định trên mọi trình duyệt kể cả Firefox / Safari khi Web Speech API không khả dụng.
"""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import io
import logging
import re
import time
from typing import List, Optional, Tuple
import httpx

from core.config import Settings, get_settings

logger = logging.getLogger("interview_speech")

_DEFAULT_GEMINI_STT_MODELS: Tuple[str, ...] = (
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
)
_SILENCE_SENTINELS = {
    "",
    '""',
    "''",
    "[im lặng]",
    "[silence]",
    "(im lặng)",
    "(silence)",
}
_OPENAI_COOLDOWN_SEC = 600.0
_TTS_CACHE_MAX_SIZE = 64
_TTS_MIN_AUDIO_BYTES = 200
_EDGE_FALLBACK_VOICE = "vi-VN-NamMinhNeural"
_EDGE_RETRY_BACKOFFS: Tuple[float, ...] = (0.0, 0.4, 0.9)

_cached_gemini_stt_model: Optional[str] = None
_deprecated_gemini_models: set[str] = set()
_openai_whisper_disabled_until: float = 0.0
_openai_tts_disabled_until: float = 0.0
_tts_audio_cache: "OrderedDict[Tuple[str, str, str], Tuple[bytes, str]]" = OrderedDict()


def reset_stt_provider_caches() -> None:
    """Đặt lại cache model/provider STT (chủ yếu dùng trong kiểm thử đơn vị)."""
    global _cached_gemini_stt_model, _openai_whisper_disabled_until
    _cached_gemini_stt_model = None
    _deprecated_gemini_models.clear()
    _openai_whisper_disabled_until = 0.0


def reset_tts_cache() -> None:
    """Đặt lại cache âm thanh TTS và cooldown OpenAI TTS."""
    global _openai_tts_disabled_until
    _openai_tts_disabled_until = 0.0
    _tts_audio_cache.clear()


def _normalize_text_for_tts(text: str, max_len: int = 1800) -> str:
    """Làm sạch ký tự markdown/thừa và chuẩn hóa ngắt nhịp để TTS đọc mượt mà."""
    cleaned = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    # Bỏ định dạng markdown phổ biến
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^\s*#+\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*•]\s+", "", cleaned)
    cleaned = cleaned.replace("*", " ").replace("#", " ")
    # Đổi xuống dòng thành dấu chấm ngắt câu nếu dòng trước chưa có dấu kết câu
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    joined_parts: List[str] = []
    for ln in lines:
        if ln and ln[-1] not in ".!?;:,":
            joined_parts.append(ln + ".")
        else:
            joined_parts.append(ln)
    result = re.sub(r"\s+", " ", " ".join(joined_parts)).strip()
    if len(result) > max_len:
        result = result[:max_len].rsplit(" ", 1)[0].strip()
    return result


def _cache_get_tts(key: Tuple[str, str, str]) -> Optional[Tuple[bytes, str]]:
    item = _tts_audio_cache.get(key)
    if item is not None:
        _tts_audio_cache.move_to_end(key)
        return item
    return None


def _cache_put_tts(key: Tuple[str, str, str], value: Tuple[bytes, str]) -> None:
    _tts_audio_cache[key] = value
    _tts_audio_cache.move_to_end(key)
    while len(_tts_audio_cache) > _TTS_CACHE_MAX_SIZE:
        _tts_audio_cache.popitem(last=False)


def _build_gemini_stt_models(settings: Settings) -> List[str]:
    """Tạo danh sách model Gemini thử nghiệm theo thứ tự ưu tiên, bỏ qua model đã báo 404."""
    candidates: List[str] = []
    if _cached_gemini_stt_model:
        candidates.append(_cached_gemini_stt_model)
    candidates.extend(_DEFAULT_GEMINI_STT_MODELS)

    configured_model = (settings.LLM_MODEL_NAME or "").strip()
    if (
        (settings.LLM_PROVIDER or "").strip().lower() == "gemini"
        and configured_model
        and "gemini" in configured_model.lower()
    ):
        candidates.append(configured_model)

    unique: List[str] = []
    for model_name in candidates:
        if model_name and model_name not in unique and model_name not in _deprecated_gemini_models:
            unique.append(model_name)

    if not unique:
        # Nếu mọi model đều từng bị đánh dấu 404, thử lại bộ mặc định để tránh kẹt vĩnh viễn
        unique = list(_DEFAULT_GEMINI_STT_MODELS)
    return unique


def _is_valid_key(value: Optional[str]) -> bool:
    clean = (value or "").strip()
    return bool(clean and not clean.startswith("your_"))


def has_server_stt() -> bool:
    """Kiểm tra Backend có ít nhất một nhà cung cấp STT (Deepgram, OpenAI Whisper hoặc Gemini) khả dụng."""
    settings = get_settings()
    return (
        _is_valid_key(settings.DEEPGRAM_API_KEY)
        or _is_valid_key(settings.OPENAI_API_KEY)
        or _is_valid_key(settings.GOOGLE_API_KEY)
    )


def _mime_to_extension(mime_type: str) -> str:
    if "ogg" in mime_type:
        return "ogg"
    if "mp4" in mime_type or "m4a" in mime_type:
        return "mp4"
    if "wav" in mime_type:
        return "wav"
    if "mpeg" in mime_type or "mp3" in mime_type:
        return "mp3"
    return "webm"


async def _try_edge_tts(clean_text: str, voice: str) -> Optional[bytes]:
    """Gọi Edge TTS 1 lần để sinh MP3 bytes."""
    import edge_tts  # type: ignore

    communicate = edge_tts.Communicate(clean_text, voice=voice)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio" and chunk.get("data"):
            buf.write(chunk["data"])
    audio_bytes = buf.getvalue()
    if audio_bytes and len(audio_bytes) >= _TTS_MIN_AUDIO_BYTES:
        return audio_bytes
    return None


def _synthesize_gtts_sync(clean_text: str) -> Optional[bytes]:
    """Chạy gTTS đồng bộ trong worker thread để làm fallback giọng Việt sạch."""
    from gtts import gTTS  # type: ignore

    tts = gTTS(text=clean_text, lang="vi", slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    audio_bytes = buf.getvalue()
    if audio_bytes and len(audio_bytes) >= _TTS_MIN_AUDIO_BYTES:
        return audio_bytes
    return None


async def _try_gtts_mp3(clean_text: str) -> Optional[bytes]:
    """Fallback TTS tiếng Việt sạch qua gTTS khi Edge TTS lỗi tạm thời."""
    try:
        return await asyncio.to_thread(_synthesize_gtts_sync, clean_text)
    except Exception as exc:
        logger.warning("gTTS fallback không khả dụng: %s", exc)
        return None


async def synthesize_speech_mp3(text: str) -> Tuple[Optional[bytes], str]:
    """
    Tổng hợp giọng nói MP3 tiếng Việt cho câu hỏi của AI Interviewer:
    - Cache LRU 64 câu gần nhất để phát lại tức thì.
    - OpenAI TTS (nếu cấu hình explicit, có cooldown 10 phút khi 401/403/429).
    - Edge TTS có retry tối đa 3 lần (backoff 0.4s -> 0.9s) và giọng dự phòng.
    - Fallback gTTS giọng tiếng Việt sạch thay vì đẩy về eSpeak rè của Linux.
    - Cuối cùng mới trả (None, 'browser').
    """
    global _openai_tts_disabled_until

    clean_text = _normalize_text_for_tts(text)
    if not clean_text:
        return None, "browser"

    settings = get_settings()
    provider = (settings.INTERVIEW_TTS_PROVIDER or "edge").strip().lower()
    if provider == "browser":
        return None, "browser"

    primary_voice = (settings.INTERVIEW_TTS_VOICE or "vi-VN-HoaiMyNeural").strip()
    cache_key = (provider, primary_voice, clean_text)
    cached = _cache_get_tts(cache_key)
    if cached is not None:
        return cached

    # 1. Tùy chọn OpenAI TTS nếu người dùng cấu hình explicitly
    if (
        provider == "openai"
        and _is_valid_key(settings.OPENAI_API_KEY)
        and time.monotonic() >= _openai_tts_disabled_until
    ):
        base_url = (settings.OPENAI_BASE_URL or "https://api.openai.com/v1").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=25.0) as client:
                resp = await client.post(
                    f"{base_url}/audio/speech",
                    headers={
                        "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "gpt-4o-mini-tts",
                        "voice": "alloy",
                        "input": clean_text,
                        "response_format": "mp3",
                    },
                )
                if resp.status_code == 200 and resp.content and len(resp.content) >= _TTS_MIN_AUDIO_BYTES:
                    result = (resp.content, "openai")
                    _cache_put_tts(cache_key, result)
                    return result
                if resp.status_code in {401, 403, 429}:
                    _openai_tts_disabled_until = time.monotonic() + _OPENAI_COOLDOWN_SEC
                logger.warning("OpenAI TTS trả mã %s: %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.warning("OpenAI TTS lỗi, chuyển fallback Edge/gTTS: %s", exc)

    # 2. Mặc định: Edge TTS có retry + backoff + giọng dự phòng
    fallback_voice = _EDGE_FALLBACK_VOICE if primary_voice != _EDGE_FALLBACK_VOICE else "vi-VN-HoaiMyNeural"
    attempt_voices = (primary_voice, primary_voice, fallback_voice)
    for idx, (voice, delay) in enumerate(zip(attempt_voices, _EDGE_RETRY_BACKOFFS), start=1):
        if delay > 0:
            await asyncio.sleep(delay)
        try:
            audio_bytes = await _try_edge_tts(clean_text, voice)
            if audio_bytes:
                result = (audio_bytes, "edge")
                _cache_put_tts(cache_key, result)
                return result
        except Exception as exc:
            logger.info(
                "Edge TTS lần %d/%d (voice=%s) thất bại: %s",
                idx,
                len(attempt_voices),
                voice,
                exc,
            )

    # 3. Fallback server sạch bằng gTTS (tránh rơi về giọng eSpeak rè trên Linux)
    gtts_bytes = await _try_gtts_mp3(clean_text)
    if gtts_bytes:
        result = (gtts_bytes, "gtts")
        _cache_put_tts(cache_key, result)
        return result

    return None, "browser"


async def _try_deepgram_stt(
    audio_bytes: bytes,
    base_mime: str,
    api_key: str,
) -> Tuple[bool, Optional[str], str, Optional[str]]:
    """Thử nhận diện giọng nói qua Deepgram Nova-2."""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.deepgram.com/v1/listen",
                params={
                    "model": "nova-2",
                    "language": "vi",
                    "smart_format": "true",
                    "punctuate": "true",
                },
                headers={
                    "Authorization": f"Token {api_key}",
                    "Content-Type": base_mime,
                },
                content=audio_bytes,
            )
            if resp.status_code == 200:
                payload = resp.json()
                channels = payload.get("results", {}).get("channels", [])
                transcript = ""
                if channels and channels[0].get("alternatives"):
                    transcript = channels[0]["alternatives"][0].get("transcript", "").strip()
                if transcript:
                    return True, transcript, "deepgram", None
                return False, None, "none", None
            logger.warning("Deepgram STT trả mã %s: %s", resp.status_code, resp.text[:200])
            return False, None, "none", f"Deepgram HTTP {resp.status_code}"
    except Exception as exc:
        logger.warning("Lỗi gọi Deepgram STT: %s", exc)
        return False, None, "none", f"Deepgram lỗi kết nối: {type(exc).__name__}"


async def _try_openai_whisper_stt(
    audio_bytes: bytes,
    base_mime: str,
    ext: str,
    api_key: str,
) -> Tuple[bool, Optional[str], str, Optional[str]]:
    """Thử nhận diện giọng nói qua OpenAI Whisper (tự tạm nghỉ 10 phút nếu 401/403/429)."""
    global _openai_whisper_disabled_until
    if time.monotonic() < _openai_whisper_disabled_until:
        return False, None, "none", "OpenAI Whisper đang tạm tắt do hết quota/lỗi xác thực"

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                files={"file": (f"answer.{ext}", audio_bytes, base_mime)},
                data={"model": "whisper-1", "language": "vi"},
            )
            if resp.status_code == 200:
                text = str(resp.json().get("text") or "").strip()
                if text:
                    return True, text, "openai_whisper", None
                return False, None, "none", None
            if resp.status_code in {401, 403, 429}:
                _openai_whisper_disabled_until = time.monotonic() + _OPENAI_COOLDOWN_SEC
            logger.warning("OpenAI Whisper STT trả mã %s: %s", resp.status_code, resp.text[:200])
            return False, None, "none", f"OpenAI Whisper HTTP {resp.status_code}"
    except Exception as exc:
        logger.warning("Lỗi gọi OpenAI Whisper STT: %s", exc)
        return False, None, "none", f"OpenAI Whisper lỗi kết nối: {type(exc).__name__}"


async def _try_gemini_stt(
    audio_bytes: bytes,
    base_mime: str,
    settings: Settings,
) -> Tuple[bool, Optional[str], str, Optional[str]]:
    """Thử nhận diện giọng nói qua Gemini Audio với tự động chuyển model nếu gặp 404."""
    global _cached_gemini_stt_model
    api_key = (settings.GOOGLE_API_KEY or "").strip()
    encoded = base64.b64encode(audio_bytes).decode("ascii")
    models_to_try = _build_gemini_stt_models(settings)
    last_error: Optional[str] = None

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            for model_name in models_to_try:
                try:
                    resp = await client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                        headers={"x-goog-api-key": api_key},
                        json={
                            "contents": [
                                {
                                    "parts": [
                                        {
                                            "text": (
                                                "Hãy chép nguyên văn chính xác lời nói tiếng Việt (kèm thuật ngữ công nghệ tiếng Anh nếu có) "
                                                "trong đoạn âm thanh sau. Chỉ trả về văn bản lời nói, không thêm bình luận. "
                                                "Nếu đoạn âm thanh chỉ có tiếng ồn hoặc im lặng, trả về chuỗi rỗng."
                                            )
                                        },
                                        {
                                            "inline_data": {
                                                "mime_type": base_mime,
                                                "data": encoded,
                                            }
                                        },
                                    ]
                                }
                            ],
                            "generationConfig": {"temperature": 0.0},
                        },
                    )
                except Exception as exc:
                    logger.warning("Lỗi kết nối Gemini STT (%s): %s", model_name, exc)
                    last_error = f"Gemini ({model_name}) lỗi kết nối: {type(exc).__name__}"
                    continue

                if resp.status_code == 200:
                    _cached_gemini_stt_model = model_name
                    cands = resp.json().get("candidates") or []
                    raw_text = ""
                    if cands:
                        parts = cands[0].get("content", {}).get("parts") or []
                        raw_text = "".join(str(p.get("text") or "") for p in parts).strip()
                    clean_text = raw_text.strip("\"'").strip()
                    if (
                        not raw_text
                        or raw_text.lower() in _SILENCE_SENTINELS
                        or not clean_text
                        or clean_text.lower() in _SILENCE_SENTINELS
                    ):
                        return True, None, "gemini_audio", None
                    return True, clean_text, "gemini_audio", None

                if resp.status_code == 404:
                    _deprecated_gemini_models.add(model_name)
                    if _cached_gemini_stt_model == model_name:
                        _cached_gemini_stt_model = None
                    logger.warning("Gemini STT model %s trả 404, chuyển sang model kế tiếp.", model_name)
                    last_error = f"Gemini model {model_name} không khả dụng (404)"
                    continue

                logger.warning("Gemini STT (%s) trả mã %s: %s", model_name, resp.status_code, resp.text[:200])
                last_error = f"Gemini ({model_name}) HTTP {resp.status_code}"
                if resp.status_code in {429, 500, 502, 503, 504}:
                    continue
                break
    except Exception as exc:
        logger.warning("Lỗi khởi tạo client Gemini STT: %s", exc)
        last_error = f"Gemini lỗi kết nối: {type(exc).__name__}"

    return False, None, "none", last_error or "Gemini STT thất bại"


async def transcribe_audio_bytes_detailed(
    audio_bytes: bytes,
    content_type: str = "audio/webm",
) -> Tuple[Optional[str], str, Optional[str]]:
    """
    Nhận diện giọng nói từ audio bytes theo thứ tự ưu tiên thích ứng cấu hình:
    1) Deepgram Nova-2 (nếu có DEEPGRAM_API_KEY)
    2) Gemini Audio trước nếu LLM_PROVIDER == 'gemini', ngược lại OpenAI Whisper trước
    3) Nhà cung cấp còn lại làm fallback
    Trả về (transcript_text, provider_name, error_message).
    """
    if not audio_bytes:
        return None, "none", None

    settings = get_settings()
    base_mime = (content_type or "audio/webm").split(";")[0].strip().lower() or "audio/webm"
    ext = _mime_to_extension(base_mime)
    errors: List[str] = []

    if _is_valid_key(settings.DEEPGRAM_API_KEY):
        handled, text, provider, err = await _try_deepgram_stt(
            audio_bytes, base_mime, str(settings.DEEPGRAM_API_KEY).strip()
        )
        if handled:
            return text, provider, None
        if err:
            errors.append(err)

    prefer_gemini = (settings.LLM_PROVIDER or "").strip().lower() == "gemini"
    has_gemini = _is_valid_key(settings.GOOGLE_API_KEY)
    has_openai = _is_valid_key(settings.OPENAI_API_KEY) and not settings.OPENAI_BASE_URL

    ordered_providers = ["gemini", "openai"] if (prefer_gemini and has_gemini) else ["openai", "gemini"]
    for prov in ordered_providers:
        if prov == "gemini" and has_gemini:
            handled, text, provider, err = await _try_gemini_stt(audio_bytes, base_mime, settings)
        elif prov == "openai" and has_openai:
            handled, text, provider, err = await _try_openai_whisper_stt(
                audio_bytes, base_mime, ext, str(settings.OPENAI_API_KEY).strip()
            )
        else:
            continue

        if handled:
            return text, provider, None
        if err:
            errors.append(err)

    if errors:
        return None, "none", f"Không thể nhận diện giọng nói từ máy chủ STT ({'; '.join(errors[:2])})."
    return None, "none", None


async def transcribe_audio_bytes(
    audio_bytes: bytes,
    content_type: str = "audio/webm",
) -> Tuple[Optional[str], str]:
    """Wrapper tương thích ngược trả về (transcript_text, provider_name)."""
    text, provider, _ = await transcribe_audio_bytes_detailed(audio_bytes, content_type=content_type)
    return text, provider
