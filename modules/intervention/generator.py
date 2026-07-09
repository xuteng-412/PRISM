"""InterventionReplyGenerator：LCEL 链式 prompt 构建 + LLM 调用"""

from __future__ import annotations
from typing import Optional, List, Dict, Any, AsyncIterator

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from modules.prompt_guard import wrap_user_text, INSTRUCTION_HIERARCHY_SUFFIX
from schemas.contracts import InterventionRequest, InterventionResult


COMFORT_SYSTEM_PROMPT = """你是一位温暖、富有同理心的心理咨询师。

## 当前会话背景
- 用户主情绪：{primary_emotion}
- 情绪强度：{intensity}/1.0
- 风险等级：{risk}/1.0（低风险场景）

## 对话历史（最近几轮对话，用于理解上下文）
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

## 对话历史（最近几轮对话，用于理解上下文）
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

## 对话历史（最近几轮对话，用于理解上下文）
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

    # ── streaming (async) methods ──────────────────────────

    async def astream_comfort(self, req: InterventionRequest) -> AsyncIterator[str]:
        """安抚路由流式生成：绕过 LCEL，直接调用 self._llm.astream()"""
        emotion = req.emotion or {}
        system_text = COMFORT_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_history=self._format_history(req.session_id),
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
        system_text = GENERAL_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_history=self._format_history(req.session_id),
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

        if enriched_query:
            query = enriched_query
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
            conversation_history=self._format_history(req.session_id),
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
        system_text = COMFORT_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_history=self._format_history(req.session_id),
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
        system_text = GENERAL_SYSTEM_PROMPT.format(
            primary_emotion=emotion.get("primary_emotion", "neutral"),
            intensity=emotion.get("intensity", 0.5),
            risk=emotion.get("risk", 0.0),
            conversation_history=self._format_history(req.session_id),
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

        if enriched_query:
            query = enriched_query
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
            conversation_history=self._format_history(req.session_id),
        )
        reply = self._invoke_chain(system_text, req.user_text)
        self._save_turn(req.session_id, req.user_text, reply)
        return InterventionResult(
            reply=reply, empathy="",
            suggestion=f"知识来源：基于检索到的 {len(docs)} 条心理学参考资料",
            action_items=[], chain_of_thought=None, emergency_triggered=False,
            meta={"implementation": "llm_knowledge", "retrieved_docs": len(docs)},
        )
