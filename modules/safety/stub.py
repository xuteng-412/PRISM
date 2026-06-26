"""输入与安全过滤 · Stub（真实关键词过滤实现）"""

from __future__ import annotations

import logging
from typing import Optional

from schemas.contracts import SafetyCheckRequest, SafetyCheckResult
from modules.safety.keyword_filter import SensitivityFilter
from modules.safety.emergency_push import get_emergency_push_service

logger = logging.getLogger(__name__)

# 模块级单例，延迟初始化避免循环导入
_filter_instance: Optional[SensitivityFilter] = None


def _get_filter() -> SensitivityFilter:
    global _filter_instance
    if _filter_instance is None:
        _filter_instance = SensitivityFilter()
        logger.info("StubSafetyService: 敏感词过滤器已加载")
    return _filter_instance


class StubSafetyService:
    """
    安全过滤服务 — 真实实现

    使用 SensitivityFilter 进行敏感词检测，含：
    - 一级高危词（自杀/暴力）→ 紧急短路
    - 二级警告词（负面情绪）→ 记录标记
    - 谐音变体检测（紫砂→自杀）
    - 防重复触发冷却机制
    """

    def check(self, req: SafetyCheckRequest) -> SafetyCheckResult:
        sf = _get_filter()

        # 调用关键词过滤器。
        # 注意：不传 user_id，因为过滤器的冷却机制是针对"紧急推送通知"的防骚扰设计，
        # 而非内容过滤决策。高危内容无论触发多少次都应被标记。
        blocked_raw, level_raw, keywords = sf.check(
            text=req.text,
            user_id=None,
        )

        # 将 filter 内部 level 映射为契约 level：
        #   filter level=1 (高危拦截)    → contract level=2 (紧急短路)
        #   filter level=2 (警告记录)    → contract level=1 (记录标记)
        #   filter level=0 (通过)        → contract level=0
        if level_raw == 1:
            contract_level = 2
            contract_blocked = blocked_raw
        elif level_raw == 2:
            contract_level = 1
            contract_blocked = False
        else:
            contract_level = 0
            contract_blocked = False

        # 紧急推送：当 contract_level >= 2 时触发
        emergency_push_result = None
        if contract_level >= 2:
            eps = get_emergency_push_service()
            emergency_push_result = eps.trigger(
                session_id=req.session_id or "unknown",
                matched_terms=keywords,
                user_text=req.text,
            )

        return SafetyCheckResult(
            level=contract_level,
            blocked=contract_blocked,
            matched_terms=keywords,
            meta={
                "implementation": "keyword_filter",
                "filter_level_raw": level_raw,
                "filter_blocked_raw": blocked_raw,
                "locale": req.locale,
                **(
                    {"emergency_push": emergency_push_result.to_dict()}
                    if emergency_push_result is not None
                    else {}
                ),
            },
        )
