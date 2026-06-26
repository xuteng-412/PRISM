"""情感分析 · EmotionService 实现。

- 有 video：视觉 + 音频 + 文本三模态融合
- 有 audio_path：语音情绪 + 文本辅助 → 融合
- 无 audio_path：关键词情绪分析
"""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Tuple

from schemas.contracts import EmotionAnalyzeRequest, EmotionTags
from multimodal.audio_emotion import AudioEmotionResult, get_audio_emotion_recognizer
from multimodal.emotion_fusion import EmotionSignal, FusedEmotionResult, build_signal, fuse_emotions

_SUPPORTED_EMOTIONS = (
    "neutral", "anxiety", "sadness", "anger",
    "fear", "stress", "happiness", "confusion",
)

_CONFLICT_PENALTY = 0.7
_CONFLICT_MAX_CONFIDENCE = 0.6
_MIXED_SIGNAL_RISK_BONUS = 0.1

_KEYWORD_GROUPS: Dict[str, list] = {
    "anxiety": [r"焦虑", r"紧张", r"担心", r"害怕", r"\banxious\b", r"\bnervous\b", r"\bworried\b"],
    "sadness": [r"难过", r"伤心", r"低落", r"委屈", r"\bsad\b", r"\bdown\b", r"\bdepressed\b"],
    "anger": [r"生气", r"愤怒", r"烦死", r"气死", r"\bangry\b", r"\bmad\b", r"\bfurious\b"],
    "fear": [r"恐惧", r"害怕", r"不敢", r"\bafraid\b", r"\bscared\b", r"\bfear\b"],
    "stress": [r"压力", r"崩溃", r"扛不住", r"\bstress\b", r"\boverwhelmed\b"],
    "happiness": [r"开心", r"高兴", r"轻松", r"\bhappy\b", r"\brelieved\b", r"\bglad\b"],
    "confusion": [r"迷茫", r"困惑", r"不知道", r"\bconfused\b", r"\blost\b"],
}

_EMOTION_RISK_BASE: Dict[str, float] = {
    "fear": 0.6,
    "anger": 0.5,
    "stress": 0.5,
    "anxiety": 0.4,
    "sadness": 0.4,
    "confusion": 0.2,
    "happiness": 0.0,
    "neutral": 0.0,
}

# 强度计算关键词（加重级症状词，区别于分类关键词）
_INTENSITY_KEYWORDS = [
    "焦虑", "紧张", "害怕", "难过", "伤心", "生气", "愤怒", "恐惧", "崩溃",
    "低落", "没兴趣", "吃不下", "睡不着", "受不了", "绝望", "撑不住",
    "严重", "非常", "特别", "极了", "死", "完全", "一直",
]


class EmotionService:
    """情绪分析服务。实现 EmotionPort 协议。"""

    def analyze(self, req: EmotionAnalyzeRequest) -> EmotionTags:
        text_primary, kw_count = self._text_emotion(req.text)
        audio_result: Optional[AudioEmotionResult] = None
        modality_notes: Dict[str, Any] = {"source": "text_keywords"}
        audio_duration_s: Optional[float] = None

        # 尝试语音情绪：优先用预提取数据，否则调 AudioEmotionRecognizer
        if req.pre_extracted_audio_emotion:
            pre = req.pre_extracted_audio_emotion
            audio_result = AudioEmotionResult(
                primary_emotion=pre.get("primary_emotion", "neutral"),
                confidence=float(pre.get("confidence", 0.0)),
                all_emotions=pre.get("all_emotions", {}),
                model_name=pre.get("model_name", "pre_extracted"),
                backend=pre.get("backend", "pre_extracted"),
                transcript=req.text,
            )
        elif req.audio_path and os.path.exists(req.audio_path):
            try:
                recognizer = get_audio_emotion_recognizer()
                audio_result = recognizer.recognize(
                    audio_path=req.audio_path,
                    transcript=req.text,
                )
            except Exception:
                audio_result = None

        # 计算强度
        intensity = self._compute_intensity(req.text, kw_count, audio_duration_s)

        # 构建各路信号
        signals: List[Optional[EmotionSignal]] = []

        # 文本信号（必选）
        text_signal = build_signal(
            source="text",
            payload={
                "primary_emotion": text_primary,
                "confidence": 0.3,
                "all_emotions": {},
            },
            model_name="text_keywords",
        )

        # 音频信号
        audio_signal: Optional[EmotionSignal] = None
        if audio_result and audio_result.primary_emotion != "neutral":
            audio_signal = build_signal(
                source="audio",
                payload={
                    "primary_emotion": audio_result.primary_emotion,
                    "confidence": audio_result.confidence,
                    "all_emotions": audio_result.all_emotions,
                    "model_name": audio_result.model_name,
                },
                model_name=audio_result.model_name,
            )

        # 视觉信号（v1.2 新增）
        visual_signal: Optional[EmotionSignal] = None
        if req.pre_extracted_visual_emotion:
            vis = req.pre_extracted_visual_emotion
            visual_signal = build_signal(
                source="visual",
                payload={
                    "primary_emotion": vis.get("primary_emotion", "neutral"),
                    "confidence": float(vis.get("confidence", 0.0)),
                    "all_emotions": vis.get("all_emotions", {}),
                    "model_name": vis.get("model_name", "HSEmotion"),
                },
                model_name=vis.get("model_name", "HSEmotion"),
            )

        # 融合：按可用信号数量决定来源标记
        fusion_signals = [s for s in [audio_signal, text_signal, visual_signal] if s is not None]
        is_tri = visual_signal is not None and audio_signal is not None

        fused = fuse_emotions(*fusion_signals)

        if fused:
            # ---- 信号冲突仲裁 ----
            all_primaries = {s.primary_emotion for s in fusion_signals}
            max_raw_conf = max(s.confidence for s in fusion_signals)
            if len(all_primaries) == len(fusion_signals) and max_raw_conf <= _CONFLICT_MAX_CONFIDENCE:
                fused.confidence *= _CONFLICT_PENALTY
                modality_notes["conflict_arbitration"] = True

            primary = fused.primary_emotion
            modality_notes["fusion_summary"] = fused.summary
            if is_tri:
                modality_notes["source"] = "tri_modal"
            else:
                modality_notes["source"] = "audio_fused"
            if audio_result:
                modality_notes["audio_model"] = audio_result.model_name
                modality_notes["audio_backend"] = audio_result.backend
                if audio_result.warnings:
                    modality_notes["audio_warnings"] = audio_result.warnings
            if visual_signal:
                modality_notes["visual_model"] = vis.get("model_name", "HSEmotion")

            modality_notes["text_emotion"] = text_primary
        else:
            primary = text_primary
            if req.audio_path:
                modality_notes["audio"] = "degraded_no_valid_signal"

        # 音频降级标记（audio_path 存在但不可用）
        if req.audio_path and audio_signal is None:
            modality_notes["audio"] = "degraded_no_valid_signal"

        # ---- risk 计算（含 intensity 加权 + mixed_signals 预警加分） ----
        risk = self._compute_risk(primary, intensity, req.safety)
        if fused and fused.mixed_signals:
            risk = round(min(risk + _MIXED_SIGNAL_RISK_BONUS, 1.0), 2)
            modality_notes["mixed_signals_risk_bonus"] = True

        return EmotionTags(
            primary_emotion=primary,
            intensity=intensity,
            risk=risk,
            modality_notes=modality_notes,
        )

    def _text_emotion(self, text: str) -> Tuple[str, int]:
        lowered = text.lower()
        scores = {emotion: 0 for emotion in _SUPPORTED_EMOTIONS}
        for emotion, patterns in _KEYWORD_GROUPS.items():
            for pattern in patterns:
                if re.search(pattern, lowered):
                    scores[emotion] += 1

        if "!" in text:
            scores["anger"] += 0.5
            scores["happiness"] += 0.25
        if "..." in text or "？" in text or "?" in text:
            scores["anxiety"] += 0.25
            scores["confusion"] += 0.25

        primary = max(scores.items(), key=lambda item: item[1])[0]
        total_hits = sum(scores.values())
        if total_hits == 0:
            return "neutral", 0
        return primary, round(total_hits)

    def _compute_intensity(self, text: str, kw_count: int, audio_duration_s: Optional[float]) -> float:
        kw_hits = sum(text.count(kw) for kw in _INTENSITY_KEYWORDS)
        # 持续时间词额外加分（暗示慢性/严重）
        for dur in ["两周", "几个月", "一直", "每天", "总是", "长期", "很久"]:
            if dur in text:
                kw_hits += 1
        kw_factor = min(kw_hits / 4.0, 1.0)

        if audio_duration_s and audio_duration_s > 0:
            cps = len(text) / audio_duration_s
            speed_factor = min(cps / 7.0, 1.0)
        else:
            speed_factor = 0.5

        intensity = speed_factor * 0.3 + kw_factor * 0.7
        return round(min(intensity, 1.0), 2)

    def _compute_risk(self, primary_emotion: str, intensity: float, safety: dict) -> float:
        base = _EMOTION_RISK_BASE.get(primary_emotion, 0.0)
        # 强度越高风险越大：intensity=0.0 不加分，intensity=1.0 加 0.25
        intensity_boost = intensity * 0.25
        safety_level = int(safety.get("level", 0))
        safety_bonus = 0.2 * safety_level
        return round(min(base + intensity_boost + safety_bonus, 1.0), 2)
