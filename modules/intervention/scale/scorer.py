"""ScaleScorer：独立 LLM 计分，对照锚点判定 0-3 或 -1 无效。
使用轻量模型，与对话生成的模型分离。模型通过 .env 中 SCORING_MODEL_NAME 配置。
"""
from __future__ import annotations

from modules.intervention.scale.models import ScaleItem

SCORING_SYSTEM_PROMPT = """你是一个严格的心理量表计分器。你的任务是阅读用户的自然语言回复，判断其在指定维度上的严重程度。

## 评分的维度
- 维度名：{dimension}
- 症状范围：{concept}

## 评分标准（锚点）
{anchors_text}

## 无效情况
如果用户的回复与上述维度完全无关（用户在问知识问题、抱怨其他事情、或者话题完全不涉及自己的症状体验），返回 -1。

## 输出规则
只输出一个数字：{valid_scores} 或 -1。不要输出任何解释或其他文字。"""


class ScaleScorer:
    """独立计分器，每个量表题目调用一次 LLM（默认轻量模型）。"""

    def __init__(self, llm=None, *, model_name: str = None):
        """Args:
            llm: 外部注入的 LLM 适配器（测试用）。为 None 时自动创建轻量适配器。
            model_name: 计分模型名。默认从 settings.SCORING_MODEL_NAME 读取，可通过 .env 配置。
        """
        from config.settings import settings
        _model = model_name or settings.SCORING_MODEL_NAME
        if llm is not None:
            self._llm = llm
            self._model_name = _model
        else:
            from core.llm.base import get_llm_adapter, LLMConfig
            self._model_name = _model
            self._llm = get_llm_adapter("openai_compatible", config=LLMConfig(model_name=self._model_name))

    def score(self, user_reply: str, item: ScaleItem) -> int:
        """单维计分：用 item.anchors 生成 prompt，LLM 返回锚点键值。"""
        anchors_text, valid_scores = self._anchors_text(item.anchors)
        prompt = SCORING_SYSTEM_PROMPT.format(
            dimension=item.dimension or item.situation or "",
            concept=item.concept,
            anchors_text=anchors_text,
            valid_scores=valid_scores,
        )
        return self._invoke_score(prompt, user_reply)

    def score_dual(self, user_reply: str, item: ScaleItem, dim_key: str, dim_config: dict) -> int:
        """LSAS 双轴计分：对指定维度（fear / avoidance）独立计分。"""
        anchors_text, valid_scores = self._anchors_text(dim_config.get("anchors", {}))
        dim_label = dim_config.get("label", dim_key)
        prompt = SCORING_SYSTEM_PROMPT.format(
            dimension=f"{item.situation or item.concept} — {dim_label}",
            concept=f"在「{item.situation or item.concept}」这个情境下，{dim_label}的程度",
            anchors_text=anchors_text,
            valid_scores=valid_scores,
        )
        return self._invoke_score(prompt, user_reply)

    # ── internal ────────────────────────────────────────────

    def _anchors_text(self, anchors: dict) -> tuple:
        """将锚点字典转为 prompt 文本和合法分值列表。"""
        lines = []
        for k in sorted(anchors.keys(), key=lambda x: int(x)):
            lines.append(f"- {k} 分：{anchors[k]}")
        valid_scores = "、".join(sorted(anchors.keys(), key=lambda x: int(x)))
        return "\n".join(lines), valid_scores

    def _invoke_score(self, prompt: str, user_reply: str) -> int:
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = [
            SystemMessage(content=prompt),
            HumanMessage(content=f"用户的回复：\n{user_reply}"),
        ]
        response = self._llm.invoke(messages)
        text = (response.content if hasattr(response, "content") else str(response)).strip()
        try:
            return int(text)
        except ValueError:
            return -1
