"""
会话记忆模块
===========

这个模块负责管理心理咨询会话的状态和历史记录。
在心理咨询中，记住之前的对话内容非常重要，这样才能：
1. 保持对话的连贯性
2. 追踪情绪变化趋势
3. 了解治疗进展阶段

核心概念：
- Session（会话）：一次完整的心理咨询对话过程
- Memory（记忆）：存储对话历史和情绪记录
- Emotion Record（情绪记录）：记录用户每次表达的情绪状态

存储方式：
- 内存存储（默认）：适合开发测试，重启后丢失
- Redis存储：适合生产环境，需要Redis服务
- MySQL存储：适合生产环境，数据持久化，方便查看
"""

from typing import Any, Dict, List, Optional
from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_community.chat_message_histories import RedisChatMessageHistory
import json

from config.settings import settings


class SessionMetadata(BaseModel):
    """
    会话元数据类
    
    元数据是"关于数据的数据"，这里存储会话的基本信息。
    使用Pydantic可以自动进行数据验证和序列化。
    
    属性说明：
        session_id: 会话唯一标识符
        user_id: 用户ID（可选）
        created_at: 会话创建时间
        last_active: 最后活跃时间
        message_count: 消息总数
        emotion_history: 情绪历史记录
        key_topics: 讨论过的关键话题
    """
    model_config = ConfigDict(extra='ignore')

    session_id: str
    user_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    last_active: datetime = Field(default_factory=datetime.now)
    message_count: int = 0
    emotion_history: List[Dict[str, Any]] = Field(default_factory=list)
    key_topics: List[str] = Field(default_factory=list)
    scale_state: Optional[Dict[str, Any]] = None
    scale_history: List[Dict[str, Any]] = Field(default_factory=list)


class EmotionRecord(BaseModel):
    """
    情绪记录类
    
    每次用户表达情绪时，创建一条情绪记录。
    这些记录可以帮助追踪情绪变化趋势。
    
    属性说明：
        timestamp: 记录时间
        primary_emotion: 主要情绪类型（如anxiety, depression等）
        intensity: 情绪强度（1-10）
        triggers: 触发因素列表
        context: 情境上下文（用户说的话的摘要）
    """
    timestamp: datetime = Field(default_factory=datetime.now)
    primary_emotion: str
    intensity: int
    triggers: List[str] = Field(default_factory=list)
    context: Optional[str] = None


class TherapySessionMemory:
    """
    心理咨询会话记忆类
    
    这是核心类，负责管理整个会话的状态和历史。
    
    主要功能：
    1. 存储对话历史（用户和AI的消息）
    2. 记录情绪变化
    3. 追踪治疗阶段
    4. 管理会话元数据
    
    支持三种存储方式：
    - 内存存储（默认）：适合开发测试，重启后丢失
    - Redis存储：适合生产环境，需要Redis服务
    - MySQL存储：适合生产环境，数据持久化，方便查看
    """
    
    def __init__(
        self,
        session_id: str,
        max_history_turns: int = None,
        use_redis: bool = False,
        use_database: bool = None
    ):
        """
        初始化会话记忆
        
        Args:
            session_id: 会话唯一标识符
            max_history_turns: 最大保存的对话轮数（防止内存溢出）
            use_redis: 是否使用Redis存储
            use_database: 是否使用MySQL数据库存储（默认从配置读取）
        """
        self.session_id = session_id
        self.max_history_turns = max_history_turns or settings.MAX_HISTORY_TURNS
        self.use_redis = use_redis
        # 默认使用数据库存储（如果配置启用）
        self.use_database = use_database if use_database is not None else settings.USE_DATABASE
        
        # 创建元数据对象
        self.metadata = SessionMetadata(session_id=session_id)
        
        # 内存中存储消息的列表
        self._messages: List[BaseMessage] = []
        
        # 情绪记录列表
        self._emotion_records: List[EmotionRecord] = []

        # 如果使用Redis，创建Redis历史记录对象
        if use_redis:
            self._history = RedisChatMessageHistory(
                session_id=session_id,
                url=settings.REDIS_URL
            )
        else:
            self._history = None
        
        # 如果使用数据库，尝试加载已有数据
        if self.use_database:
            self._load_from_database()

    def _load_from_database(self) -> None:
        """
        从数据库加载会话数据
        
        如果会话已存在于数据库，加载其历史数据。
        """
        try:
            from core.memory.db_storage import DatabaseStorage
            
            # 加载会话元数据
            session_data = DatabaseStorage.load_session(self.session_id)
            if session_data:
                self.metadata = SessionMetadata(
                    session_id=session_data["session_id"],
                    user_id=session_data.get("user_id"),
                    created_at=session_data["created_at"],
                    last_active=session_data["last_active"],
                    message_count=session_data["message_count"],
                    key_topics=session_data.get("key_topics", []),
                    scale_history=session_data.get("scale_history", []),
                )
                
                # 加载消息历史
                self._messages = DatabaseStorage.get_messages(self.session_id)
                
                # 加载情绪记录
                emotion_data = DatabaseStorage.get_emotion_records(self.session_id)
                for ed in emotion_data:
                    record = EmotionRecord(
                        timestamp=ed["timestamp"],
                        primary_emotion=ed["primary_emotion"],
                        intensity=ed["intensity"],
                        triggers=ed.get("triggers", []),
                        context=ed.get("context")
                    )
                    self._emotion_records.append(record)
        except Exception as e:
            # 数据库加载失败，使用空会话
            print(f"从数据库加载会话失败: {e}")

    def _save_to_database(self) -> None:
        """
        保存会话数据到数据库
        """
        if not self.use_database:
            return
            
        try:
            from core.memory.db_storage import DatabaseStorage
            
            # 保存会话元数据
            DatabaseStorage.save_session(self.session_id, {
                "user_id": self.metadata.user_id,
                "message_count": self.metadata.message_count,
                "key_topics": self.metadata.key_topics,
                "scale_history": self.metadata.scale_history,
            })
        except Exception as e:
            print(f"保存会话到数据库失败: {e}")

    def add_message(self, message: BaseMessage) -> None:
        """
        添加消息到历史记录
        
        Args:
            message: LangChain消息对象（HumanMessage或AIMessage）
        """
        # 内存存储
        self._messages.append(message)
        
        # Redis存储
        if self.use_redis and self._history:
            if isinstance(message, HumanMessage):
                self._history.add_user_message(message.content)
            elif isinstance(message, AIMessage):
                self._history.add_ai_message(message.content)
        
        # 数据库存储
        if self.use_database:
            try:
                from core.memory.db_storage import DatabaseStorage
                role = "user" if isinstance(message, HumanMessage) else "assistant"
                DatabaseStorage.add_message(self.session_id, role, message.content)
            except Exception as e:
                print(f"保存消息到数据库失败: {e}")

        # 更新元数据
        self.metadata.message_count += 1
        self.metadata.last_active = datetime.now()
        
        # 保存元数据到数据库
        self._save_to_database()

    def add_user_message(self, content: str) -> None:
        """添加用户消息"""
        self.add_message(HumanMessage(content=content))

    def add_ai_message(self, content: str) -> None:
        """添加AI消息"""
        self.add_message(AIMessage(content=content))

    def get_messages(self) -> List[BaseMessage]:
        """获取所有消息"""
        # 如果使用数据库，从数据库获取最新消息
        if self.use_database:
            try:
                from core.memory.db_storage import DatabaseStorage
                messages = DatabaseStorage.get_messages(self.session_id)
                if messages:
                    self._messages = messages
            except Exception:
                pass
        
        # 根据存储方式获取消息
        if self.use_redis and self._history:
            messages = self._history.messages
        else:
            messages = self._messages

        # 如果消息太多，只保留最近的
        if len(messages) > self.max_history_turns * 2:
            return messages[-(self.max_history_turns * 2):]
        return messages

    def get_history_for_prompt(self) -> List[Dict[str, str]]:
        """获取用于Prompt的对话历史"""
        messages = self.get_messages()
        history = []
        
        for msg in messages:
            if isinstance(msg, HumanMessage):
                history.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                history.append({"role": "assistant", "content": msg.content})
        
        return history

    def add_emotion_record(self, record: EmotionRecord) -> None:
        """添加情绪记录"""
        self._emotion_records.append(record)
        
        # 保存到数据库
        if self.use_database:
            try:
                from core.memory.db_storage import DatabaseStorage
                DatabaseStorage.add_emotion_record(
                    self.session_id,
                    record.primary_emotion,
                    record.intensity,
                    record.triggers,
                    record.context
                )
            except Exception as e:
                print(f"保存情绪记录到数据库失败: {e}")
        
        # 更新元数据
        self.metadata.emotion_history.append({
            "timestamp": record.timestamp.isoformat(),
            "emotion": record.primary_emotion,
            "intensity": record.intensity
        })

    def get_emotion_trend(self, last_n: int = 5) -> Dict[str, Any]:
        """获取情绪趋势"""
        records = self._emotion_records[-last_n:] if self._emotion_records else []
        
        if not records:
            return {"trend": "stable", "average_intensity": 0}

        intensities = [r.intensity for r in records]
        avg_intensity = sum(intensities) / len(intensities)

        if len(intensities) >= 2:
            if intensities[-1] > intensities[0]:
                trend = "increasing"
            elif intensities[-1] < intensities[0]:
                trend = "decreasing"
            else:
                trend = "stable"
        else:
            trend = "stable"

        return {
            "trend": trend,
            "average_intensity": avg_intensity,
            "recent_emotions": [r.primary_emotion for r in records]
        }

    def add_key_topic(self, topic: str) -> None:
        """添加关键话题"""
        if topic not in self.metadata.key_topics:
            self.metadata.key_topics.append(topic)
            self._save_to_database()

    def get_context_summary(self) -> str:
        """获取上下文摘要"""
        parts = []
        if self.metadata.key_topics:
            parts.append(f"讨论的主要话题：{', '.join(self.metadata.key_topics)}")
        if self._emotion_records:
            latest = self._emotion_records[-1]
            parts.append(f"最近情绪状态：{latest.primary_emotion}（强度：{latest.intensity}/10）")
        parts.append(f"对话轮数：{self.metadata.message_count // 2}")
        return "\n".join(parts)

    def clear(self) -> None:
        """清空会话"""
        if self.use_redis and self._history:
            self._history.clear()
        
        # 从数据库删除
        if self.use_database:
            try:
                from core.memory.db_storage import DatabaseStorage
                DatabaseStorage.delete_session(self.session_id)
            except Exception as e:
                print(f"从数据库删除会话失败: {e}")
        
        self._messages = []
        self._emotion_records = []
        self.metadata = SessionMetadata(session_id=self.session_id)


class SessionManager:
    """
    会话管理器
    
    管理所有会话，支持内存和数据库两种存储模式。
    
    使用方式：
        session = SessionManager.get_session("user-123")
    """
    
    _sessions: Dict[str, TherapySessionMemory] = {}

    @classmethod
    def create_session(cls, **kwargs) -> str:
        """创建新会话"""
        import uuid
        session_id = str(uuid.uuid4())[:8]
        
        # 设置默认使用数据库
        if "use_database" not in kwargs:
            kwargs["use_database"] = settings.USE_DATABASE
        
        cls._sessions[session_id] = TherapySessionMemory(
            session_id=session_id,
            **kwargs
        )
        return session_id

    @classmethod
    def get_session(cls, session_id: str, **kwargs) -> TherapySessionMemory:
        """获取或创建会话"""
        # 先检查内存缓存
        if session_id in cls._sessions:
            return cls._sessions[session_id]
        
        # 设置默认使用数据库
        if "use_database" not in kwargs:
            kwargs["use_database"] = settings.USE_DATABASE
        
        # 如果使用数据库，检查数据库中是否存在
        if kwargs.get("use_database", settings.USE_DATABASE):
            try:
                from core.memory.db_storage import DatabaseStorage
                if DatabaseStorage.session_exists(session_id):
                    # 从数据库加载
                    session = TherapySessionMemory(
                        session_id=session_id,
                        **kwargs
                    )
                    cls._sessions[session_id] = session
                    return session
            except Exception as e:
                print(f"检查数据库会话失败: {e}")
        
        # 创建新会话
        cls._sessions[session_id] = TherapySessionMemory(
            session_id=session_id,
            **kwargs
        )
        return cls._sessions[session_id]

    @classmethod
    def remove_session(cls, session_id: str) -> None:
        """删除会话"""
        if session_id in cls._sessions:
            cls._sessions[session_id].clear()
            del cls._sessions[session_id]

    @classmethod
    def delete_session(cls, session_id: str) -> None:
        """删除会话（remove_session的别名）"""
        cls.remove_session(session_id)

    @classmethod
    def get_active_sessions(cls) -> List[str]:
        """获取所有活跃会话ID"""
        # 如果使用数据库，从数据库获取
        if settings.USE_DATABASE:
            try:
                from core.memory.db_storage import DatabaseStorage
                return DatabaseStorage.list_sessions()
            except Exception:
                pass
        return list(cls._sessions.keys())

    @classmethod
    def cleanup_inactive_sessions(cls, max_inactive_minutes: int = 30) -> int:
        """清理不活跃的会话"""
        from datetime import timedelta
        now = datetime.now()
        to_remove = []

        for session_id, session in cls._sessions.items():
            inactive_time = now - session.metadata.last_active
            if inactive_time > timedelta(minutes=max_inactive_minutes):
                to_remove.append(session_id)

        for session_id in to_remove:
            cls.remove_session(session_id)

        return len(to_remove)
