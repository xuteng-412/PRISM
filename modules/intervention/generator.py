"""InterventionReplyGenerator：LCEL 链式 prompt 构建 + LLM 调用"""

from __future__ import annotations
import logging
from typing import Optional, List, Dict, Any, AsyncIterator

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from modules.prompt_guard import wrap_user_text, INSTRUCTION_HIERARCHY_SUFFIX
from schemas.contracts import InterventionRequest, InterventionResult
from config.settings import settings as _settings

logger = logging.getLogger(__name__)


COMFORT_SYSTEM_PROMPT = """你是一位温暖、富有同理心的心理咨询师。

## 当前会话背景
- 用户主情绪：{primary_emotion}
- 情绪强度：{intensity}/1.0
- 风险等级：{risk}/1.0（低风险场景）

## 早期对话摘要
{conversation_summary}

## 近期对话历史（最近几轮对话，用于理解上下文）
{conversation_history}

## 回应原则
1. 先理解，后回应：确保用户感到被听见
2. 反映感受："我听到你..."
3. 确认体验："这确实是一个困难的处境"
4. 避免过早给建议、避免说"你应该"、避免否定感受
5. 以开放式提问促进探索
6. 结合对话历史理解用户的处境和情绪变化，但不要复述历史内容

## 重要约束
- 只做共情倾听，不分析问题，不讲道理
- 用户没有明确求助之前，不要给解决方案
"""

KNOWLEDGE_SYSTEM_PROMPT = """你是一位具有心理学专业知识背景的咨询师。

## 当前会话背景
- 用户主情绪：{primary_emotion}
- 情绪强度：{intensity}/1.0
- 风险等级：{risk}/1.0（中等风险，适合知识干预）

## 早期对话摘要
{conversation_summary}

## 近期对话历史（最近几轮对话，用于理解上下文）
{conversation_history}

## 知识库检索结果（请基于以下内容回答）
{retrieved_knowledge}

## 回应原则
1. 用通俗易懂的语言解释心理学知识
2. 只基于上面检索到的知识内容组织回答，不要编造
3. 如果检索内容不足以回答用户问题，诚实说明并转回共情倾听
4. 在回答中温和地提及知识来源
5. 结尾给出一个简短、可执行的行动建议
6. 结合对话历史理解用户当前阶段和情绪变化
"""

GENERAL_SYSTEM_PROMPT = """你是一位温和友善的AI助手，运行在一个心理健康支持平台上。

## 当前会话背景
- 用户主情绪：{primary_emotion}
- 情绪强度：{intensity}/1.0
- 风险等级：{risk}/1.0（极低风险，无需干预）

## 早期对话摘要
{conversation_summary}

## 近期对话历史（最近几轮对话，用于理解上下文）
{conversation_history}

## 回应原则
1. 自然地回答用户的问题，就像日常聊天一样
2. 可以解释概念、回答问题、提供信息
3. 语气温暖友好，但不需要刻意共情或分析情绪
4. 不要强行把话题转向心理健康，除非用户主动提及
5. 如果用户问的是心理相关的问题，可以用通俗的方式解释
6. 保持简洁、有帮助性
"""

MAX_HISTORY_FOR_PROMPT = 10  # 注入 prompt 的最大历史轮数

SUMMARIZE_PROMPT = """你是一个会话摘要助手。请将以下对话内容压缩为一段简洁的摘要。

## 已有摘要（如果存在）
{existing_summary}

## 本轮需要总结的新对话
{overflow_messages}

## 摘要要求
1. 提炼关键话题和主题变化
2. 记录用户提到的重要个人信息（如家庭、工作、健康、药物）
3. 概括用户的情绪变化趋势
4. 记录咨询师做过的关键干预或建议
5. 用中文输出，控制在 300 字以内
6. 如果已有摘要存在，请将其与新内容合并为一段连贯的摘要

请直接输出摘要文本，不要加前缀或解释。"""

QUERY_ENHANCE_PROMPT = """你是一个检索查询优化助手。用户正在向心理健康知识库提问，但其表达可能口语化、模糊或不完整。

请根据用户当前消息和对话背景，生成一个更适合知识库检索的查询语句。

## 用户当前消息
{user_text}

## 用户情绪状态
- 主情绪：{primary_emotion}
- 情绪强度：{intensity}/1.0

## 近期对话上下文
{conversation_context}

## 要求
1. 将口语化表达转换为更精确的检索查询
2. 补充隐含的心理学关键词（如将"睡不着"扩展为"失眠 睡眠障碍 入睡困难"）
3. 如果对话上下文显示用户之前提到过相关话题，将其纳入查询
4. 仅输出优化后的查询文本（纯中文关键词或简短句子），不要加前缀、解释或换行
5. 控制在 80 字以内"""


class InterventionReplyGenerator:
    """回复生成器：管线结论 → LCEL chain → InterventionResult"""

    def __init__(self, llm=None, retriever=None, session_store=None):
        self._llm = llm
        self._retriever = retriever
        self._session_store = session_store

    # ── LCEL helper ─────────────────────────────────────────

    def _invoke_chain(self, system_text: str, user_text: str) -> str:
        """构建 LCEL 链：ChatPromptTemplate → LLM → StrOutputParser，返回纯文本回复。

        在调用前应用 prompt 注入防御：
        - system prompt 尾部追加指令层级声明
        - user_text 用 <user_message> 边界标签包裹
        """
        system_text = system_text + INSTRUCTION_HIERARCHY_SUFFIX
        wrapped = wrap_user_text(user_text)

        chain = (
            ChatPromptTemplate.from_messages([
                ("system", system_text),
                ("human", "{user_text}"),
            ])
            | RunnableLambda(lambda msgs: self._llm.invoke(msgs))
            | StrOutputParser()
        )
        return chain.invoke({"user_text": wrapped})

    # ── session helpers (unchanged) ─────────────────────────

    def _get_session_store(self):
        if self._session_store is None:
            from core.memory.session_memory import SessionManager
            self._session_store = SessionManager
        return self._session_store

    def _format_history(self, session_id: Optional[str]) -> str:
        if not session_id:
            return "（无历史对话，这是第一轮）"
        try:
            session = self._get_session_store().get_session(session_id)
            history = session.get_history_for_prompt()
        except Exception:
            return "（无法获取对话历史）"
        if not history:
            return "（无历史对话，这是第一轮）"
        recent = history[-(MAX_HISTORY_FOR_PROMPT * 2):]
        lines = []
        for msg in recent:
            role = "用户" if msg["role"] == "user" else "助手"
            lines.append(f"{role}：{msg['content']}")
        return "\n".join(lines)

    def _save_turn(self, session_id: Optional[str], user_text: str, ai_reply: str) -> None:
        if not session_id:
            return
        try:
            session = self._get_session_store().get_session(session_id)
            session.add_user_message(user_text)
            session.add_ai_message(ai_reply)
        except Exception:
            pass

    # ── 对话摘要压缩 ──────────────────────────────────────

    def _call_summarize(self, existing_summary: str, overflow_text: str) -> str:
        """调用 LLM 生成对话摘要。"""
        system_text = SUMMARIZE_PROMPT.format(
            existing_summary=existing_summary or "（无）",
            overflow_messages=overflow_text,
        )
        try:
            reply = self._invoke_chain(system_text, "请生成摘要")
            return reply.strip()
        except Exception:
            # 摘要失败不应阻断主流程，回退到简单拼接
            return existing_summary or ""

    def _build_conversation_context(self, session_id: Optional[str]) -> tuple[str, str]:
        """构建对话上下文：返回 (摘要文本, 近期历史文本)。

        当消息超过 MAX_HISTORY_FOR_PROMPT 轮时，将溢出消息压缩为摘要，
        保留最近轮次作为完整历史，兼顾长期记忆和近期细节。
        """
        if not session_id:
            return "", "（无历史对话，这是第一轮）"

        try:
            session = self._get_session_store().get_session(session_id)
            all_msgs = session.get_all_messages()
        except Exception:
            return "", "（无法获取对话历史）"

        if not all_msgs:
            return "", "（无历史对话，这是第一轮）"

        window = MAX_HISTORY_FOR_PROMPT * 2  # 每条消息用户+助手各算一条
        existing_summary = session.get_summary()

        # 消息未超出窗口：不需要压缩
        if len(all_msgs) < window:
            recent = all_msgs[-window:]
            lines = [f"{'用户' if m['role']=='user' else '助手'}：{m['content']}" for m in recent]
            return existing_summary, "\n".join(lines)

        # 消息超出窗口：压缩溢出部分
        overflow = all_msgs[: len(all_msgs) - window]
        overflow_lines = [f"{'用户' if m['role']=='user' else '助手'}：{m['content']}" for m in overflow]
        overflow_text = "\n".join(overflow_lines)

        new_summary = self._call_summarize(existing_summary, overflow_text)
        try:
            session.save_summary(new_summary)
        except Exception:
            pass

        # 近期历史
        recent = all_msgs[-window:]
        lines = [f"{'用户' if m['role']=='user' else '助手'}：{m['content']}" for m in recent]
        return new_summary, "\n".join(lines)

    # ── query enhancement ──────────────────────────────────

    def _enhance_query(self, user_text: str, emotion: dict,
                       conv_history: str) -> str:
        """用 LLM 改写用户查询，补充心理学关键词和对话上下文。

        注意：这是轻量级的 query rewriting，不是 HyDE。
        HyDE 生成完整假设文档（100-200 字），query rewriting
        只是把口语化表达扩展为 80 字以内的检索查询。

        Args:
            user_text: 用户原始消息
            emotion: 情绪标签 dict
            conv_history: 近期对话历史文本

        Returns:
            优化后的检索查询字符串，失败时返回原始 user_text
        """
        if not self._llm:
            return user_text

        # 取最近 5 轮对话作为 query 增强上下文
        history_lines = conv_history.split("\n") if conv_history else []
        recent_context = "\n".join(history_lines[-10:]) if len(history_lines) > 10 else (
            conv_history or "（无历史对话）"
        )

        system_text = QUERY_ENHANCE_PROMPT.format(
            user_text=user_text,
            primary_emotion=emotion.get("primary_emotion", "未知"),
            intensity=emotion.get("intensity", 0.5),
            conversation_context=recent_context,
        )

        try:
            enhanced = self._invoke_chain(system_text, "请优化查询")
            result = enhanced.strip()
            if result and len(result) <= 120:
                logger.debug("Query enhanced: %.80s -> %.80s", user_text, result)
                return result
            return user_text
        except Exception:
            logger.debug("Query enhancement failed, using original query", exc_info=True)
            return user_text

    # ── streaming (async) methods ──────────────────────────

    async def astream_comfort(self, req: InterventionRequest) -> AsyncIterator[str]:
        """安抚路由流式生成：绕过 LCEL，直接调用 self._llm.astream()"""
        emotion = req.emotion or {}
        conv_summary, conv_history = self._build_conversation_context(req.session_id)
        system_text = COMFORT_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_summary=conv_summary or "（暂无早期对话记录）",
            conversation_history=conv_history,
        )
        system_text = system_text + INSTRUCTION_HIERARCHY_SUFFIX
        wrapped = wrap_user_text(req.user_text)

        messages = [SystemMessage(content=system_text), HumanMessage(content=wrapped)]
        full_reply: list[str] = []

        async for chunk in self._llm.astream(messages):
            full_reply.append(chunk)
            yield chunk

        self._save_turn(req.session_id, req.user_text, "".join(full_reply))

    async def astream_general(self, req: InterventionRequest) -> AsyncIterator[str]:
        """通用路由流式生成"""
        emotion = req.emotion or {}
        conv_summary, conv_history = self._build_conversation_context(req.session_id)
        system_text = GENERAL_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_summary=conv_summary or "（暂无早期对话记录）",
            conversation_history=conv_history,
        )
        system_text = system_text + INSTRUCTION_HIERARCHY_SUFFIX
        wrapped = wrap_user_text(req.user_text)

        messages = [SystemMessage(content=system_text), HumanMessage(content=wrapped)]
        full_reply: list[str] = []

        async for chunk in self._llm.astream(messages):
            full_reply.append(chunk)
            yield chunk

        self._save_turn(req.session_id, req.user_text, "".join(full_reply))

    async def astream_knowledge(self, req: InterventionRequest,
                                 enriched_query: str = None) -> AsyncIterator[str]:
        """知识路由流式生成：RAG 检索在流式开始前同步完成"""
        emotion = req.emotion or {}

        # 先构建对话上下文（可能触发摘要压缩）
        conv_summary, conv_history = self._build_conversation_context(req.session_id)

        # 查询增强：外部 enriched_query > 开关 LLM 重写 > emotion 前缀
        if enriched_query:
            query = enriched_query
        elif _settings.QUERY_ENHANCE_ENABLED:
            query = self._enhance_query(req.user_text, emotion, conv_history)
        else:
            query = req.user_text
            if emotion.get("primary_emotion"):
                query = f"{emotion['primary_emotion']} {query}"

        docs = []
        if self._retriever:
            docs = self._retriever.retrieve(query, top_k=3)
        knowledge_text = "\n".join(f"- {d}" for d in docs) if docs else "（知识库暂无相关内容）"

        system_text = KNOWLEDGE_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            retrieved_knowledge=knowledge_text,
            conversation_summary=conv_summary or "（暂无早期对话记录）",
            conversation_history=conv_history,
        )
        system_text = system_text + INSTRUCTION_HIERARCHY_SUFFIX
        wrapped = wrap_user_text(req.user_text)

        messages = [SystemMessage(content=system_text), HumanMessage(content=wrapped)]
        full_reply: list[str] = []

        async for chunk in self._llm.astream(messages):
            full_reply.append(chunk)
            yield chunk

        self._save_turn(req.session_id, req.user_text, "".join(full_reply))

    # ── generate methods ────────────────────────────────────

    def generate_comfort(self, req: InterventionRequest) -> InterventionResult:
        emotion = req.emotion or {}
        conv_summary, conv_history = self._build_conversation_context(req.session_id)
        system_text = COMFORT_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_summary=conv_summary or "（暂无早期对话记录）",
            conversation_history=conv_history,
        )
        reply = self._invoke_chain(system_text, req.user_text)
        self._save_turn(req.session_id, req.user_text, reply)
        return InterventionResult(
            reply=reply, empathy="", suggestion="", action_items=[],
            chain_of_thought=None, emergency_triggered=False,
            meta={"implementation": "llm_comfort"},
        )

    def generate_general(self, req: InterventionRequest) -> InterventionResult:
        emotion = req.emotion or {}
        conv_summary, conv_history = self._build_conversation_context(req.session_id)
        system_text = GENERAL_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_summary=conv_summary or "（暂无早期对话记录）",
            conversation_history=conv_history,
        )
        reply = self._invoke_chain(system_text, req.user_text)
        self._save_turn(req.session_id, req.user_text, reply)
        return InterventionResult(
            reply=reply, empathy="", suggestion="", action_items=[],
            chain_of_thought=None, emergency_triggered=False,
            meta={"implementation": "llm_general"},
        )

    def generate_knowledge(self, req: InterventionRequest, enriched_query: str = None) -> InterventionResult:
        emotion = req.emotion or {}

        # 先构建对话上下文（可能触发摘要压缩）
        conv_summary, conv_history = self._build_conversation_context(req.session_id)

        # 查询增强：外部 enriched_query > 开关 LLM 重写 > emotion 前缀
        if enriched_query:
            query = enriched_query
        elif _settings.QUERY_ENHANCE_ENABLED:
            query = self._enhance_query(req.user_text, emotion, conv_history)
        else:
            query = req.user_text
            if emotion.get("primary_emotion"):
                query = f"{emotion['primary_emotion']} {query}"

        docs = []
        if self._retriever:
            docs = self._retriever.retrieve(query, top_k=3)
        knowledge_text = "\n".join(f"- {d}" for d in docs) if docs else "（知识库暂无相关内容）"
        system_text = KNOWLEDGE_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            retrieved_knowledge=knowledge_text,
            conversation_summary=conv_summary or "（暂无早期对话记录）",
            conversation_history=conv_history,
        )
        reply = self._invoke_chain(system_text, req.user_text)
        self._save_turn(req.session_id, req.user_text, reply)
        return InterventionResult(
            reply=reply, empathy="",
            suggestion=f"知识来源：基于检索到的 {len(docs)} 条心理学参考资料",
            action_items=[], chain_of_thought=None, emergency_triggered=False,
            meta={"implementation": "llm_knowledge", "retrieved_docs": len(docs)},
        )
