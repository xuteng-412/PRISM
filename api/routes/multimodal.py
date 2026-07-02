from __future__ import annotations

import base64
import logging
import os
import tempfile
from typing import Any, Dict, List, Literal, Optional, cast

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from config.settings import settings
from core.memory.session_memory import SessionManager
from pipeline.orchestrator import run_pipeline
from schemas.contracts.v1 import PipelineInput
from multimodal.audio_emotion import get_audio_emotion_recognizer
from multimodal.emotion import get_emotion_recognizer
from multimodal.pipeline_emotion_llama import run_av_emotion_pipeline
from multimodal.tts import TextToSpeech, get_tts

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/multimodal", tags=["multimodal"])
_VIDEO_SUFFIX = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

_MIME_TO_EXT = {
    "video/mp4": ".mp4",
    "video/x-msvideo": ".avi",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/webm": ".webm",
    "audio/mpeg": ".mp3",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/flac": ".flac",
}


def _mime_to_ext(mime: str) -> str:
    """MIME 类型 → 文件后缀，未知返回空字符串。"""
    return _MIME_TO_EXT.get(mime, "")


class SpeechToTextResponse(BaseModel):
    text: str
    language: str
    duration: float
    confidence: float = 0.9


class EmotionDetectRequest(BaseModel):
    image_data: str


class EmotionDetectResponse(BaseModel):
    primary_emotion: str
    confidence: float
    all_emotions: Dict[str, float]
    face_detected: bool
    emotion_cn: str
    model_name: Optional[str] = None


class TextToSpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=5000)
    voice: Optional[str] = None
    rate: Optional[str] = "+0%"


class MultimodalChatRequest(BaseModel):
    session_id: Optional[str] = None
    text: Optional[str] = None
    audio_data: Optional[str] = None
    image_data: Optional[str] = None
    video_data: Optional[str] = None
    enable_tts: bool = True
    use_emotion_llama: bool = False
    emotion_pipeline_mode: str = "sequential"
    emotion_llama_task: str = "emotion"


class AVEmotionPipelineResponse(BaseModel):
    transcript: str
    language: str = ""
    duration: float = 0.0
    audio_emotion: Optional[Dict[str, Any]] = None
    visual_emotion: Optional[Dict[str, Any]] = None
    fused_emotion: Optional[Dict[str, Any]] = None
    emotion_llama_text: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class MultimodalChatResponse(BaseModel):
    session_id: str
    response: str
    audio_base64: Optional[str] = None
    emotion: Optional[Dict[str, Any]] = None
    visual_emotion: Optional[Dict[str, Any]] = None
    audio_emotion: Optional[Dict[str, Any]] = None
    fused_emotion: Optional[Dict[str, Any]] = None
    transcribed_text: Optional[str] = None
    emotion_llama: Optional[Dict[str, Any]] = None


async def _read_image_bytes(request: Request) -> bytes:
    content_type = request.headers.get("content-type", "")
    if "application/json" in content_type:
        payload = await request.json()
        image_data = payload.get("image_data") if isinstance(payload, dict) else None
        if not image_data:
            raise HTTPException(status_code=400, detail="Missing image_data")
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        return base64.b64decode(image_data)

    form = await request.form()
    image_file = form.get("image")
    image_data = form.get("image_data")
    if hasattr(image_file, "read"):
        return await image_file.read()
    if isinstance(image_data, str):
        if "," in image_data:
            image_data = image_data.split(",", 1)[1]
        return base64.b64decode(image_data)
    raise HTTPException(status_code=400, detail="Provide image file or image_data")


async def _detect_visual_emotion(image_bytes: bytes) -> Dict[str, Any]:
    recognizer = get_emotion_recognizer()
    result = recognizer.recognize_from_bytes(image_bytes)
    emotion_cn_map = {
        "angry": "愤怒",
        "disgust": "厌恶",
        "fear": "恐惧",
        "happy": "开心",
        "sad": "悲伤",
        "surprise": "惊讶",
        "neutral": "平静",
        "unknown": "未知",
    }
    return {
        "primary_emotion": result.primary_emotion,
        "confidence": result.confidence,
        "all_emotions": result.all_emotions,
        "face_detected": result.face_detected,
        "emotion_cn": emotion_cn_map.get(result.primary_emotion, result.primary_emotion),
        "model_name": settings.VISUAL_EMOTION_BACKEND,
    }


def _b64_decode(data: str) -> bytes:
    payload = data.split(",", 1)[1] if "," in data else data
    return base64.b64decode(payload)


def _build_emotion_context(
    *,
    fused_emotion: Optional[Dict[str, Any]],
    audio_emotion: Optional[Dict[str, Any]],
    visual_emotion: Optional[Dict[str, Any]],
) -> str:
    chunks: List[str] = []
    if fused_emotion:
        chunks.append(
            f"综合情绪={fused_emotion.get('primary_emotion')} confidence={float(fused_emotion.get('confidence') or 0):.2f} summary={fused_emotion.get('summary', '')}"
        )
    if audio_emotion:
        chunks.append(
            f"语音情绪={audio_emotion.get('primary_emotion')} confidence={float(audio_emotion.get('confidence') or 0):.2f}"
        )
    if visual_emotion:
        chunks.append(
            f"面部情绪={visual_emotion.get('primary_emotion')} confidence={float(visual_emotion.get('confidence') or 0):.2f}"
        )
    return "；".join(chunks)


@router.post("/speech-to-text", response_model=SpeechToTextResponse)
async def speech_to_text(
    audio: UploadFile = File(..., description="音频文件"),
    language: Optional[str] = Form(default=None, description="语言代码"),
):
    try:
        from multimodal.asr import get_speech_recognizer

        audio_bytes = await audio.read()
        # 根据上传文件的文件名或 MIME 类型推断后缀，支持视频文件（mp4 等）
        suffix = ""
        if audio.filename:
            suffix = os.path.splitext(audio.filename)[1]
        if not suffix and audio.content_type:
            suffix = _mime_to_ext(audio.content_type)
        if not suffix:
            suffix = ".wav"
        recognizer = get_speech_recognizer()
        result = recognizer.transcribe_bytes(audio_bytes, language=language, suffix=suffix)
        return SpeechToTextResponse(
            text=result.text,
            language=result.language,
            duration=result.duration,
            confidence=0.9,
        )
    except Exception as exc:
        logger.error("speech_to_text failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"语音识别失败: {exc}")


@router.post("/pipeline/av-emotion", response_model=AVEmotionPipelineResponse)
async def pipeline_av_emotion(
    media: UploadFile = File(..., description="视频或音频文件"),
    language: Optional[str] = Form(default=None, description="Whisper 语言代码"),
    pipeline_mode: str = Form(default="sequential"),
    llama_task: str = Form(default="emotion"),
    skip_emotion_llama: bool = Form(default=False),
):
    if pipeline_mode not in ("sequential", "parallel"):
        raise HTTPException(status_code=400, detail="pipeline_mode must be sequential or parallel")
    if llama_task not in ("emotion", "reason"):
        raise HTTPException(status_code=400, detail="llama_task must be emotion or reason")

    suffix = os.path.splitext(media.filename or "upload")[1].lower() or ".bin"
    data = await media.read()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    try:
        tmp.write(data)
        tmp.close()
        result = await run_av_emotion_pipeline(
            media_path=os.path.abspath(tmp.name),
            is_video=suffix in _VIDEO_SUFFIX,
            language=language,
            mode=cast(Literal["sequential", "parallel"], pipeline_mode),
            llama_task=cast(Literal["emotion", "reason"], llama_task),
            call_emotion_llama=not skip_emotion_llama,
        )
        return AVEmotionPipelineResponse(
            transcript=result.transcript,
            language=result.language,
            duration=result.duration,
            audio_emotion=result.audio_emotion,
            visual_emotion=result.visual_emotion,
            fused_emotion=result.fused_emotion,
            emotion_llama_text=result.emotion_llama_text,
            warnings=result.warnings,
        )
    finally:
        if os.path.exists(tmp.name):
            try:
                os.unlink(tmp.name)
            except OSError:
                pass


@router.post("/emotion-detect", response_model=EmotionDetectResponse)
async def detect_emotion(request: Request):
    try:
        image_bytes = await _read_image_bytes(request)
        result = await _detect_visual_emotion(image_bytes)
        return EmotionDetectResponse(**result)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("detect_emotion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"情绪识别失败: {exc}")


@router.post("/text-to-speech")
async def text_to_speech(request: TextToSpeechRequest):
    try:
        tts = get_tts(voice=request.voice)
        audio_bytes = await tts.synthesize_to_bytes(request.text, rate=request.rate)
        return Response(
            content=audio_bytes,
            media_type="audio/mpeg",
            headers={"Content-Disposition": "attachment; filename=speech.mp3"},
        )
    except Exception as exc:
        logger.error("text_to_speech failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"语音合成失败: {exc}")


@router.post("/text-to-speech/base64")
async def text_to_speech_base64(request: TextToSpeechRequest):
    try:
        tts = get_tts(voice=request.voice)
        base64_audio = await tts.synthesize_to_base64(request.text, rate=request.rate)
        return {"audio_base64": base64_audio, "format": "mp3", "voice": tts.voice}
    except Exception as exc:
        logger.error("text_to_speech_base64 failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"语音合成失败: {exc}")


@router.post("/chat", response_model=MultimodalChatResponse)
async def multimodal_chat(request: MultimodalChatRequest):
    try:
        from multimodal.asr import get_speech_recognizer

        transcribed_text: Optional[str] = None
        audio_emotion_info: Optional[Dict[str, Any]] = None
        visual_emotion_info: Optional[Dict[str, Any]] = None
        fused_emotion_info: Optional[Dict[str, Any]] = None
        emotion_llama_payload: Optional[Dict[str, Any]] = None

        if request.use_emotion_llama and (request.video_data or request.audio_data):
            media_bytes = _b64_decode(request.video_data or request.audio_data or "")
            suffix = ".mp4" if request.video_data else ".mp3"
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            try:
                tmp.write(media_bytes)
                tmp.close()
                pipeline_result = await run_av_emotion_pipeline(
                    media_path=os.path.abspath(tmp.name),
                    is_video=bool(request.video_data),
                    mode=cast(Literal["sequential", "parallel"], request.emotion_pipeline_mode),
                    llama_task=cast(Literal["emotion", "reason"], request.emotion_llama_task),
                    call_emotion_llama=True,
                )
                transcribed_text = pipeline_result.transcript
                audio_emotion_info = pipeline_result.audio_emotion
                visual_emotion_info = pipeline_result.visual_emotion
                fused_emotion_info = pipeline_result.fused_emotion
                emotion_llama_payload = {
                    "text": pipeline_result.emotion_llama_text,
                    "warnings": pipeline_result.warnings,
                    "audio_emotion": audio_emotion_info,
                    "visual_emotion": visual_emotion_info,
                    "fused_emotion": fused_emotion_info,
                    "language": pipeline_result.language,
                    "duration": pipeline_result.duration,
                }
            finally:
                if os.path.exists(tmp.name):
                    try:
                        os.unlink(tmp.name)
                    except OSError:
                        pass

        if request.audio_data and transcribed_text is None:
            audio_bytes = _b64_decode(request.audio_data)
            recognizer = get_speech_recognizer()
            asr_result = recognizer.transcribe_bytes(audio_bytes)
            transcribed_text = asr_result.text
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
                tmp_audio.write(audio_bytes)
                temp_audio_path = tmp_audio.name
            try:
                audio_emotion = get_audio_emotion_recognizer().recognize(
                    audio_path=temp_audio_path,
                    transcript=transcribed_text,
                )
                audio_emotion_info = {
                    "primary_emotion": audio_emotion.primary_emotion,
                    "confidence": audio_emotion.confidence,
                    "all_emotions": audio_emotion.all_emotions,
                    "model_name": audio_emotion.model_name,
                    "backend": audio_emotion.backend,
                    "warnings": audio_emotion.warnings,
                }
            finally:
                if os.path.exists(temp_audio_path):
                    os.unlink(temp_audio_path)

        if request.image_data:
            visual_emotion_info = await _detect_visual_emotion(_b64_decode(request.image_data))

        if settings.ENABLE_MULTIMODAL_EMOTION_FUSION and not fused_emotion_info:
            from multimodal.emotion_fusion import build_signal, fuse_emotions

            fused = fuse_emotions(
                build_signal("audio", audio_emotion_info),
                build_signal("visual", visual_emotion_info),
            )
            fused_emotion_info = fused.to_dict() if fused else None

        user_input = (request.text or transcribed_text or "").strip()
        if not user_input:
            if emotion_llama_payload and emotion_llama_payload.get("text"):
                user_input = "请结合下面的多模态情绪分析结果来回应来访者。"
            else:
                raise HTTPException(status_code=400, detail="请提供文本、音频或视频输入")

        emotion_context = _build_emotion_context(
            fused_emotion=fused_emotion_info,
            audio_emotion=audio_emotion_info,
            visual_emotion=visual_emotion_info,
        )
        if emotion_context:
            user_input = f"[多模态情绪线索] {emotion_context}\n\n来访者表达: {user_input}"

        if emotion_llama_payload and emotion_llama_payload.get("text"):
            user_input = (
                f"[Emotion-LLaMA 情绪解释]\n{emotion_llama_payload['text']}\n\n{user_input}"
            )

        session_id = request.session_id or SessionManager.create_session()

        inp = PipelineInput(
            text=user_input,
            session_id=session_id,
        )
        output = run_pipeline(inp)
        reply = output.intervention.get("reply", "")

        audio_base64 = None
        if request.enable_tts:
            try:
                audio_base64 = await get_tts().synthesize_to_base64(reply)
            except Exception as exc:
                logger.warning("TTS synthesis failed for multimodal chat: %s", exc)

        return MultimodalChatResponse(
            session_id=session_id,
            response=reply,
            audio_base64=audio_base64,
            emotion=fused_emotion_info or visual_emotion_info,
            visual_emotion=visual_emotion_info,
            audio_emotion=audio_emotion_info,
            fused_emotion=fused_emotion_info,
            transcribed_text=transcribed_text,
            emotion_llama=emotion_llama_payload,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("multimodal_chat failed")
        raise HTTPException(status_code=500, detail=f"处理失败: {exc}")


@router.get("/voices")
async def list_voices(language: str = "zh"):
    try:
        voices = await TextToSpeech.list_voices(language)
        return {
            "voices": [
                {
                    "name": voice.name,
                    "short_name": voice.short_name,
                    "gender": voice.gender,
                    "locale": voice.locale,
                }
                for voice in voices
            ]
        }
    except Exception as exc:
        logger.error("list_voices failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"获取声音列表失败: {exc}")


# ==================== 多模态安全过滤 API ====================

class ImageSafetyResponse(BaseModel):
    level: int = 0
    blocked: bool = False
    violations: List[Dict[str, Any]] = Field(default_factory=list)
    nsfw_prob: float = 0.0
    normal_prob: float = 0.0


class AudioSafetyResponse(BaseModel):
    level: int = 0
    blocked: bool = False
    keywords: List[str] = Field(default_factory=list)
    transcript: str = ""


class VideoSafetyResponse(BaseModel):
    blocked: bool = False
    audio_level: int = 0
    audio_keywords: List[str] = Field(default_factory=list)
    audio_transcript: str = ""
    video_level: int = 0
    video_violations: List[Dict[str, Any]] = Field(default_factory=list)
    processing_time: float = 0.0
    error: str = ""
    audio_error: str = ""
    video_error: str = ""


_video_safety_filter = None


def _get_video_safety_filter():
    global _video_safety_filter
    if _video_safety_filter is None:
        from modules.safety.multimodal.video_safety_filter import VideoSafetyFilter

        model_path = settings.SAFETY_MODEL_PATH or None
        _video_safety_filter = VideoSafetyFilter(
            device=settings.SAFETY_DEVICE,
            save_evidence=True,
            local_model_path=model_path,
        )
    return _video_safety_filter


@router.post("/safety/image", response_model=ImageSafetyResponse)
async def safety_check_image(image: UploadFile = File(..., description="图片文件")):
    try:
        import cv2, numpy as np
        from modules.safety.multimodal.frame_detector_local import FrameDetector

        data = await image.read()
        nparr = np.frombuffer(data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            raise HTTPException(status_code=400, detail="无法解码图片")

        model_path = settings.SAFETY_MODEL_PATH or None
        detector = FrameDetector(
            device=settings.SAFETY_DEVICE,
            confidence_threshold=0.5,
            local_model_path=model_path,
        )
        detector._load_classifier()
        result = detector.detect_frame(frame)

        violations = result.get("violations", [])
        probs = result.get("all_probs", {})
        return ImageSafetyResponse(
            level=result.get("level", 0),
            blocked=result.get("level", 0) >= 1,
            violations=violations,
            nsfw_prob=probs.get("nsfw", 0.0),
            normal_prob=probs.get("normal", 0.0),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("safety_check_image failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"图片安全检测失败: {exc}")


@router.post("/safety/audio", response_model=AudioSafetyResponse)
async def safety_check_audio(audio: UploadFile = File(..., description="音频文件")):
    try:
        from modules.safety.multimodal.audio_processor import AudioProcessor

        suffix = os.path.splitext(audio.filename or "audio")[1] or ".wav"
        data = await audio.read()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(data)
            tmp.close()
            ap = AudioProcessor(
                device=settings.SAFETY_DEVICE,
                filter_config_path=None,
            )
            result = ap.check_audio(tmp.name)
            # check_audio 返回 Dict，level 是 filter 原始值（1=高危, 2=警告）
            raw_level = result.get("level", 0)
            if raw_level == 1:
                contract_level = 2
                blocked = True
            elif raw_level == 2:
                contract_level = 1
                blocked = False
            else:
                contract_level = 0
                blocked = False
            return AudioSafetyResponse(
                level=contract_level,
                blocked=blocked,
                keywords=result.get("keywords", []),
                transcript=result.get("transcript", ""),
            )
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("safety_check_audio failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"音频安全检测失败: {exc}")


@router.post("/safety/video", response_model=VideoSafetyResponse)
async def safety_check_video(video: UploadFile = File(..., description="视频文件")):
    try:
        suffix = os.path.splitext(video.filename or "video")[1] or ".mp4"
        data = await video.read()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        try:
            tmp.write(data)
            tmp.close()
            vsf = _get_video_safety_filter()
            result = vsf.check_video_file(os.path.abspath(tmp.name))
            return VideoSafetyResponse(
                blocked=result.get("blocked", False),
                audio_level=result.get("audio_result", {}).get("level", 0),
                audio_keywords=result.get("audio_result", {}).get("keywords", []),
                audio_transcript=result.get("audio_result", {}).get("transcript", "") or "",
                video_level=result.get("video_result", {}).get("level", 0),
                video_violations=result.get("video_result", {}).get("violations", []),
                processing_time=result.get("processing_time", 0.0),
                error=result.get("error") or "",
                audio_error=result.get("audio_result", {}).get("error") or "",
                video_error=result.get("video_result", {}).get("error") or "",
            )
        finally:
            if os.path.exists(tmp.name):
                os.unlink(tmp.name)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("safety_check_video failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"视频安全检测失败: {exc}")


# ==================== 紧急推送 API ====================

class EmergencyPushRequest(BaseModel):
    session_id: str = Field(..., description="会话标识")
    matched_terms: List[str] = Field(..., description="命中的敏感词列表")
    user_text: str = Field(default="", description="用户原始输入文本")
    crisis_type: Optional[str] = Field(default=None, description="危机类型（可选，不填则自动分类）")


class EmergencyPushResponse(BaseModel):
    triggered: bool
    session_id: str
    crisis_type: str
    matched_terms: List[str]
    template_title: str = ""
    template: str = ""
    rescue_api_called: bool = False
    rescue_api_result: Dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    timestamp: str = ""


class EmergencyPushHistoryResponse(BaseModel):
    history: Dict[str, Any]
    push_count: int


@router.post("/safety/emergency-push", response_model=EmergencyPushResponse)
async def trigger_emergency_push(body: EmergencyPushRequest):
    """手动触发紧急推送（测试/管理用）。

    当高危关键词被检测到时，返回对应的危机话术模板，
    并模拟调用 120 救助 API。同一 session 在冷却期内不重复推送。
    """
    try:
        from modules.safety.emergency_push import get_emergency_push_service

        eps = get_emergency_push_service()
        result = eps.trigger(
            session_id=body.session_id,
            matched_terms=body.matched_terms,
            user_text=body.user_text,
            crisis_type=body.crisis_type,
        )
        return EmergencyPushResponse(**result.to_dict())
    except Exception as exc:
        logger.error("emergency_push failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"紧急推送失败: {exc}")


@router.get("/safety/emergency-push/history", response_model=EmergencyPushHistoryResponse)
async def get_emergency_push_history(session_id: Optional[str] = None):
    """查询紧急推送触发历史。

    不传 session_id 则返回所有会话的触发时间；
    传入 session_id 则返回该会话的触发状态与冷却剩余时间。
    """
    try:
        from modules.safety.emergency_push import get_emergency_push_service

        eps = get_emergency_push_service()
        history = eps.get_history(session_id=session_id)
        return EmergencyPushHistoryResponse(
            history=history,
            push_count=len(eps.trigger_history),
        )
    except Exception as exc:
        logger.error("get_emergency_push_history failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"查询历史失败: {exc}")


@router.delete("/safety/emergency-push/reset")
async def reset_emergency_push_cooldown(session_id: str):
    """重置某会话的紧急推送冷却期，使其可立即再次触发（管理操作用）。"""
    try:
        from modules.safety.emergency_push import get_emergency_push_service

        eps = get_emergency_push_service()
        ok = eps.reset_cooldown(session_id)
        return {
            "success": ok,
            "session_id": session_id,
            "message": "冷却期已重置" if ok else "该会话无冷却记录",
        }
    except Exception as exc:
        logger.error("reset_emergency_push_cooldown failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"重置冷却期失败: {exc}")
