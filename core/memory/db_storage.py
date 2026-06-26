"""
数据库存储后端模块
=================

实现基于MySQL的会话存储功能。
将TherapySessionMemory的数据持久化到数据库。

主要功能：
1. 保存和加载会话
2. 保存和加载消息
3. 保存和加载情绪记录
"""

import json
from typing import List, Optional, Dict, Any
from datetime import datetime
from contextlib import contextmanager

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, BaseMessage

from schemas.database import db_manager, SessionModel, MessageModel, EmotionRecordModel
from config.settings import settings


class DatabaseStorage:
    """
    数据库存储后端
    
    提供会话数据的数据库持久化功能。
    所有方法都是类方法，不需要实例化。
    
    使用方式：
        DatabaseStorage.save_session(session_data)
        session = DatabaseStorage.load_session(session_id)
    """
    
    @classmethod
    @contextmanager
    def _get_db(cls):
        """
        获取数据库会话的上下文管理器
        
        自动处理提交和回滚。
        
        Yields:
            Session: SQLAlchemy会话对象
        """
        db = db_manager.get_session_direct()
        try:
            yield db
            db.commit()
        except Exception as e:
            db.rollback()
            raise e
        finally:
            db.close()
    
    @classmethod
    def save_session(cls, session_id: str, metadata: Dict[str, Any]) -> bool:
        """
        保存或更新会话信息
        
        如果会话已存在则更新，不存在则创建。
        
        Args:
            session_id: 会话ID
            metadata: 会话元数据字典
            
        Returns:
            bool: 保存是否成功
        """
        with cls._get_db() as db:
            # 查找现有会话
            existing = db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).first()
            
            if existing:
                # 更新现有会话
                existing.message_count = metadata.get("message_count", existing.message_count)
                existing.last_active = datetime.now()
                if metadata.get("key_topics"):
                    existing.key_topics = json.dumps(metadata["key_topics"], ensure_ascii=False)
                if metadata.get("scale_history"):
                    existing.scale_history = json.dumps(metadata["scale_history"], ensure_ascii=False)
                if metadata.get("user_id"):
                    existing.user_id = metadata["user_id"]
            else:
                # 创建新会话
                new_session = SessionModel(
                    session_id=session_id,
                    user_id=metadata.get("user_id"),
                    message_count=metadata.get("message_count", 0),
                    key_topics=json.dumps(metadata.get("key_topics", []), ensure_ascii=False),
                    scale_history=json.dumps(metadata.get("scale_history", []), ensure_ascii=False),
                    created_at=datetime.now(),
                    last_active=datetime.now()
                )
                db.add(new_session)
            
            return True
    
    @classmethod
    def load_session(cls, session_id: str) -> Optional[Dict[str, Any]]:
        """
        加载会话信息
        
        Args:
            session_id: 会话ID
            
        Returns:
            Dict: 会话数据字典，如果不存在返回None
        """
        with cls._get_db() as db:
            session = db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).first()
            
            if not session:
                return None
            
            return {
                "session_id": session.session_id,
                "user_id": session.user_id,
                "message_count": session.message_count,
                "key_topics": json.loads(session.key_topics) if session.key_topics else [],
                "scale_history": json.loads(session.scale_history) if session.scale_history else [],
                "created_at": session.created_at,
                "last_active": session.last_active
            }
    
    @classmethod
    def delete_session(cls, session_id: str) -> bool:
        """
        删除会话及其所有关联数据
        
        由于设置了级联删除，删除会话时会自动删除相关的消息和情绪记录。
        
        Args:
            session_id: 会话ID
            
        Returns:
            bool: 删除是否成功
        """
        with cls._get_db() as db:
            session = db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).first()
            
            if session:
                db.delete(session)
                return True
            return False
    
    @classmethod
    def add_message(cls, session_id: str, role: str, content: str) -> bool:
        """
        添加消息到数据库
        
        Args:
            session_id: 会话ID
            role: 消息角色（user/assistant/system）
            content: 消息内容
            
        Returns:
            bool: 添加是否成功
        """
        with cls._get_db() as db:
            # 检查会话是否存在
            session = db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).first()
            
            if not session:
                return False
            
            # 创建消息记录
            message = MessageModel(
                session_id=session_id,
                role=role,
                content=content,
                created_at=datetime.now()
            )
            db.add(message)
            
            # 更新会话的消息计数
            session.message_count += 1
            session.last_active = datetime.now()
            
            return True
    
    @classmethod
    def get_messages(cls, session_id: str, limit: int = None) -> List[BaseMessage]:
        """
        获取会话的所有消息
        
        Args:
            session_id: 会话ID
            limit: 最大返回数量（可选）
            
        Returns:
            List[BaseMessage]: LangChain消息对象列表
        """
        with cls._get_db() as db:
            query = db.query(MessageModel).filter(
                MessageModel.session_id == session_id
            ).order_by(MessageModel.created_at.asc())
            
            if limit:
                query = query.limit(limit)
            
            messages = query.all()
            
            # 转换为LangChain消息对象
            result = []
            for msg in messages:
                if msg.role == "user":
                    result.append(HumanMessage(content=msg.content))
                elif msg.role == "assistant":
                    result.append(AIMessage(content=msg.content))
                elif msg.role == "system":
                    result.append(SystemMessage(content=msg.content))
            
            return result
    
    @classmethod
    def add_emotion_record(
        cls,
        session_id: str,
        primary_emotion: str,
        intensity: int,
        triggers: List[str] = None,
        context: str = None
    ) -> bool:
        """
        添加情绪记录到数据库
        
        Args:
            session_id: 会话ID
            primary_emotion: 主要情绪
            intensity: 情绪强度（1-10）
            triggers: 触发因素列表
            context: 情境上下文
            
        Returns:
            bool: 添加是否成功
        """
        with cls._get_db() as db:
            # 检查会话是否存在
            session = db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).first()
            
            if not session:
                return False
            
            # 创建情绪记录
            record = EmotionRecordModel(
                session_id=session_id,
                primary_emotion=primary_emotion,
                intensity=intensity,
                triggers=json.dumps(triggers or [], ensure_ascii=False),
                context=context,
                created_at=datetime.now()
            )
            db.add(record)
            
            return True
    
    @classmethod
    def get_emotion_records(cls, session_id: str, limit: int = None) -> List[Dict[str, Any]]:
        """
        获取会话的情绪记录
        
        Args:
            session_id: 会话ID
            limit: 最大返回数量（可选）
            
        Returns:
            List[Dict]: 情绪记录字典列表
        """
        with cls._get_db() as db:
            query = db.query(EmotionRecordModel).filter(
                EmotionRecordModel.session_id == session_id
            ).order_by(EmotionRecordModel.created_at.asc())
            
            if limit:
                query = query.limit(limit)
            
            records = query.all()
            
            return [
                {
                    "primary_emotion": r.primary_emotion,
                    "intensity": r.intensity,
                    "triggers": json.loads(r.triggers) if r.triggers else [],
                    "context": r.context,
                    "timestamp": r.created_at
                }
                for r in records
            ]
    
    @classmethod
    def list_sessions(cls, limit: int = 100) -> List[str]:
        """
        列出所有会话ID
        
        Args:
            limit: 最大返回数量
            
        Returns:
            List[str]: 会话ID列表
        """
        with cls._get_db() as db:
            sessions = db.query(SessionModel.session_id).order_by(
                SessionModel.last_active.desc()
            ).limit(limit).all()
            
            return [s.session_id for s in sessions]
    
    @classmethod
    def session_exists(cls, session_id: str) -> bool:
        """
        检查会话是否存在
        
        Args:
            session_id: 会话ID
            
        Returns:
            bool: 是否存在
        """
        with cls._get_db() as db:
            count = db.query(SessionModel).filter(
                SessionModel.session_id == session_id
            ).count()
            return count > 0
