"""
四阶段流水线编排（模块间仅传递 JSON / Pydantic dict）
================================================
"""

from __future__ import annotations

from typing import Optional

from config.settings import Settings, settings as default_settings
from modules.factory import PipelineServices
from modules.runtime import get_pipeline_services
from schemas.contracts import (
    EmotionAnalyzeRequest,
    EmotionTags,
    InterventionRequest,
    InterventionResult,
    PipelineInput,
    PipelineOutput,
    RouteDecision,
    RouteRequest,
    SafetyCheckRequest,
    SafetyCheckResult,
)

# 仅 blocked=True 才短路；level_2 只记录警告，继续走完整管线
EMERGENCY_SAFETY_LEVEL = 3


def run_pipeline(
    inp: PipelineInput,
    *,
    services: Optional[PipelineServices] = None,
    settings: Optional[Settings] = None,
) -> PipelineOutput:
    """
    顺序：安全 → 情感 → 路由 → 干预。
    安全阻断或 level >= EMERGENCY_SAFETY_LEVEL 时跳过情感与路由的真实调用，
    仍以占位 JSON 填满 emotion/route，便于前端与日志一致。
    """
    cfg = settings if settings is not None else default_settings
    svc = services if services is not None else get_pipeline_services(cfg)

    safety_req = SafetyCheckRequest(
        contract_version=inp.contract_version,
        text=inp.text,
        session_id=inp.session_id,
    )
    safety = svc.safety.check(safety_req)
    safety_dict = safety.model_dump()

    # PIPELINE TRACE — 安全阶段
    print("[PIPELINE:TRACE] SAFETY level=%d blocked=%s terms=%s" % (
        safety_dict.get("level", 0),
        safety_dict.get("blocked", False),
        safety_dict.get("matched_terms", []),
    ), flush=True)

    shortcut = bool(safety.blocked or safety.level >= EMERGENCY_SAFETY_LEVEL)

    if shortcut:
        emotion_tags = EmotionTags(
            primary_emotion="distress",
            intensity=1.0,
            risk=1.0,
            modality_notes={"shortcut": "safety_emergency"},
        )
        emotion_dict = emotion_tags.model_dump()
        route_decision = RouteDecision(
            route="crisis",
            reason="safety_blocked_or_emergency_level",
            confidence=1.0,
        )
        route_dict = route_decision.model_dump()
    else:
        emotion_req = EmotionAnalyzeRequest(
            contract_version=inp.contract_version,
            text=inp.text,
            audio_path=inp.audio_path,
            pre_extracted_audio_emotion=inp.pre_extracted_audio_emotion,
            safety=safety_dict,
            session_id=inp.session_id,
        )
        emotion_tags = svc.emotion.analyze(emotion_req)
        emotion_dict = emotion_tags.model_dump()

        # PIPELINE TRACE — 情绪阶段
        print("[PIPELINE:TRACE] EMOTION primary=%s intensity=%.2f risk=%.2f" % (
            emotion_dict.get("primary_emotion", "?"),
            float(emotion_dict.get("intensity", 0)),
            float(emotion_dict.get("risk", 0)),
        ), flush=True)

        route_req = RouteRequest(
            contract_version=inp.contract_version,
            emotion=emotion_dict,
            safety=safety_dict,
        )
        route_decision = svc.router.route(route_req)
        route_dict = route_decision.model_dump()

        # PIPELINE TRACE — 路由阶段
        print("[PIPELINE:TRACE] ROUTE → %s confidence=%.2f reason=%s" % (
            route_dict.get("route", "?"),
            float(route_dict.get("confidence", 0)),
            route_dict.get("reason", ""),
        ), flush=True)

    # ---------- 干预闭环（上游仅以 dict 传入，实现类须遵守 InterventionPort）----------
    intervention_req = InterventionRequest(
        contract_version=inp.contract_version,
        user_text=inp.text,
        route=route_dict,
        emotion=emotion_dict,
        safety=safety_dict,
        session_id=inp.session_id,
    )
    intervention = svc.intervention.intervene(intervention_req)

    # PIPELINE TRACE — 干预阶段
    print("[PIPELINE:TRACE] INTERVENTION route=%s reply_len=%d" % (
        route_dict.get("route", "?"),
        len(intervention.reply),
    ), flush=True)

    return PipelineOutput(
        contract_version=inp.contract_version,
        safety=safety_dict,
        emotion=emotion_dict,
        route=route_dict,
        intervention=intervention.model_dump(),
        stopped_after_safety=shortcut,
    )


def validate_stages(
    safety: SafetyCheckResult,
    emotion: EmotionTags,
    route: RouteDecision,
    intervention: InterventionResult,
) -> None:
    """调试辅助：强校验各阶段模型。"""
    SafetyCheckResult.model_validate(safety.model_dump())
    EmotionTags.model_validate(emotion.model_dump())
    RouteDecision.model_validate(route.model_dump())
    InterventionResult.model_validate(intervention.model_dump())


def run_video_pipeline(
    *,
    video_path: str,
    audio_path: Optional[str] = None,
    safety_text: str = "",
    session_id: Optional[str] = None,
    services: Optional[PipelineServices] = None,
    settings: Optional[Settings] = None,
) -> PipelineOutput:
    """视频管线：VideoPreprocessor 前置 → 四阶段管线。

    Args:
        video_path: 视频文件路径。
        audio_path: 可选的独立音频文件。
        safety_text: 用于安全检查的文本（若为空则用 ASR 产出）。
        session_id: 可选的会话 ID。
        services: 可注入的管线服务。
        settings: 可注入的配置。
    """
    from multimodal.video_preprocessor import PreprocessResult, VideoPreprocessor

    cfg = settings if settings is not None else default_settings
    svc = services if services is not None else get_pipeline_services(cfg)

    preprocessor = VideoPreprocessor()
    pre_result = preprocessor.process(video_path, audio_path=audio_path)

    # 安全检查用 text，如果调用方没给就用 ASR 产出
    safety_input = safety_text or pre_result.text or ""

    inp = PipelineInput(
        contract_version="1.2",
        text=safety_input,
        audio_path=audio_path or video_path,
        pre_extracted_audio_emotion=pre_result.audio_emotion,
        session_id=session_id,
    )

    # 组装 emotion request（绕过 PipelineInput 的局限，直接传给 emotion 分析）
    safety_req = SafetyCheckRequest(text=safety_input, session_id=session_id)
    safety = svc.safety.check(safety_req)
    safety_dict = safety.model_dump()

    shortcut = bool(safety.blocked or safety.level >= EMERGENCY_SAFETY_LEVEL)

    if shortcut:
        emotion_tags = EmotionTags(
            primary_emotion="distress",
            intensity=1.0,
            risk=1.0,
            modality_notes={"shortcut": "safety_emergency"},
        )
        emotion_dict = emotion_tags.model_dump()
        route_decision = RouteDecision(
            route="crisis",
            reason="safety_blocked_or_emergency_level",
            confidence=1.0,
        )
        route_dict = route_decision.model_dump()
    else:
        emotion_req = EmotionAnalyzeRequest(
            contract_version="1.2",
            text=pre_result.text,
            audio_path=inp.audio_path,
            pre_extracted_audio_emotion=pre_result.audio_emotion,
            pre_extracted_visual_emotion=pre_result.visual_emotion,
            safety=safety_dict,
            session_id=session_id,
        )
        emotion_tags = svc.emotion.analyze(emotion_req)
        emotion_dict = emotion_tags.model_dump()

        route_req = RouteRequest(
            contract_version="1.2",
            emotion=emotion_dict,
            safety=safety_dict,
        )
        route_decision = svc.router.route(route_req)
        route_dict = route_decision.model_dump()

    intervention_req = InterventionRequest(
        contract_version="1.2",
        user_text=pre_result.text,
        route=route_dict,
        emotion=emotion_dict,
        safety=safety_dict,
        session_id=session_id,
    )
    intervention = svc.intervention.intervene(intervention_req)

    return PipelineOutput(
        contract_version="1.2",
        safety=safety_dict,
        emotion=emotion_dict,
        route=route_dict,
        intervention=intervention.model_dump(),
        stopped_after_safety=shortcut,
    )
