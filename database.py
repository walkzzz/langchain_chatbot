import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass


@dataclass
class ChatHistory:
    """聊天历史记录数据类"""
    id: Optional[int] = None
    user_message: str = ""
    agent_response: str = ""
    tools_used: Optional[List[str]] = None
    timestamp: Optional[datetime] = None
    session_id: str = ""
    
    def __post_init__(self):
        if self.tools_used is None:
            self.tools_used = []
        if self.timestamp is None:
            self.timestamp = datetime.now()


class ChatDatabase:
    """SQLite数据库管理类"""
    
    def __init__(self, db_path: str = "chat_history.db"):
        """
        初始化数据库连接
        
        Args:
            db_path: 数据库文件路径
        """
        self.db_path = db_path
        self.connection = None
        self._init_database()
    
    def _init_database(self):
        """初始化数据库表结构"""
        try:
            self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
            self.connection.row_factory = sqlite3.Row
            
            cursor = self.connection.cursor()
            
            # 创建聊天历史表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    agent_response TEXT NOT NULL,
                    tools_used TEXT NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # 创建会话表
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    last_activity DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            self.connection.commit()
            print(f"数据库初始化成功: {self.db_path}")
            
        except sqlite3.Error as e:
            print(f"数据库初始化失败: {e}")
            raise
    
    def save_chat_record(self, chat: ChatHistory) -> int:
        """
        保存聊天记录
        
        Args:
            chat: 聊天记录对象
            
        Returns:
            插入的记录ID
        """
        if not self.connection:
            raise RuntimeError("数据库连接未初始化")
            
        try:
            cursor = self.connection.cursor()
            
            # 保存会话记录
            cursor.execute("""
                INSERT OR REPLACE INTO sessions (session_id, last_activity)
                VALUES (?, CURRENT_TIMESTAMP)
            """, (chat.session_id,))
            
            # 保存聊天记录
            cursor.execute("""
                INSERT INTO chat_history (
                    session_id, user_message, agent_response, tools_used, timestamp
                ) VALUES (?, ?, ?, ?, ?)
            """, (
                chat.session_id,
                chat.user_message,
                chat.agent_response,
                json.dumps(chat.tools_used or []),
                chat.timestamp.isoformat() if chat.timestamp is not None else datetime.now().isoformat()
            ))
            
            record_id = cursor.lastrowid
            if record_id is None:
                raise RuntimeError("无法获取插入记录的ID")
                
            self.connection.commit()
            return record_id
            
        except sqlite3.Error as e:
            print(f"保存聊天记录失败: {e}")
            if self.connection:
                self.connection.rollback()
            raise
    
    def get_chat_history(self, session_id: str, limit: int = 50) -> List[ChatHistory]:
        """
        获取指定会话的聊天历史
        
        Args:
            session_id: 会话ID
            limit: 返回记录数量限制
            
        Returns:
            聊天历史记录列表
        """
        if self.connection is None:
            return []
            
        try:
            cursor = self.connection.cursor()
            
            cursor.execute("""
                SELECT * FROM chat_history 
                WHERE session_id = ? 
                ORDER BY timestamp DESC 
                LIMIT ?
            """, (session_id, limit))
            
            records = []
            for row in cursor.fetchall():
                chat = ChatHistory(
                    id=row['id'],
                    session_id=row['session_id'],
                    user_message=row['user_message'],
                    agent_response=row['agent_response'],
                    tools_used=json.loads(row['tools_used']),
                    timestamp=datetime.fromisoformat(row['timestamp'])
                )
                records.append(chat)
            
            return records
            
        except sqlite3.Error as e:
            print(f"获取聊天历史失败: {e}")
            return []
    
    def get_all_sessions(self) -> List[Dict[str, Any]]:
        """
        获取所有会话列表
        
        Returns:
            会话信息列表
        """
        if self.connection is None:
            return []
            
        try:
            cursor = self.connection.cursor()
            
            cursor.execute("""
                SELECT 
                    s.session_id,
                    s.created_at,
                    s.last_activity,
                    COUNT(c.id) as message_count
                FROM sessions s
                LEFT JOIN chat_history c ON s.session_id = c.session_id
                GROUP BY s.session_id
                ORDER BY s.last_activity DESC
            """)
            
            sessions = []
            for row in cursor.fetchall():
                sessions.append({
                    'session_id': row['session_id'],
                    'created_at': row['created_at'],
                    'last_activity': row['last_activity'],
                    'message_count': row['message_count']
                })
            
            return sessions
            
        except sqlite3.Error as e:
            print(f"获取会话列表失败: {e}")
            return []
    
    def delete_session(self, session_id: str) -> bool:
        """
        删除指定会话及其所有聊天记录
        
        Args:
            session_id: 会话ID
            
        Returns:
            删除是否成功
        """
        if self.connection is None:
            return False
            
        try:
            cursor = self.connection.cursor()
            
            # 删除聊天记录
            cursor.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
            
            # 删除会话
            cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            
            self.connection.commit()
            return cursor.rowcount > 0
            
        except sqlite3.Error as e:
            print(f"删除会话失败: {e}")
            if self.connection:
                self.connection.rollback()
            return False
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取数据库统计信息
        
        Returns:
            统计信息字典
        """
        if self.connection is None:
            return {
                'total_sessions': 0,
                'total_messages': 0,
                'most_active_session': None,
                'most_active_count': 0
            }
            
        try:
            cursor = self.connection.cursor()
            
            # 获取会话总数
            cursor.execute("SELECT COUNT(*) as total_sessions FROM sessions")
            total_sessions_result = cursor.fetchone()
            total_sessions = total_sessions_result['total_sessions'] if total_sessions_result else 0
            
            # 获取消息总数
            cursor.execute("SELECT COUNT(*) as total_messages FROM chat_history")
            total_messages_result = cursor.fetchone()
            total_messages = total_messages_result['total_messages'] if total_messages_result else 0
            
            # 获取最活跃的会话
            cursor.execute("""
                SELECT session_id, COUNT(*) as message_count
                FROM chat_history
                GROUP BY session_id
                ORDER BY message_count DESC
                LIMIT 1
            """)
            most_active = cursor.fetchone()
            
            return {
                'total_sessions': total_sessions,
                'total_messages': total_messages,
                'most_active_session': most_active['session_id'] if most_active else None,
                'most_active_count': most_active['message_count'] if most_active else 0
            }
            
        except sqlite3.Error as e:
            print(f"获取统计信息失败: {e}")
            return {
                'total_sessions': 0,
                'total_messages': 0,
                'most_active_session': None,
                'most_active_count': 0
            }
    
    def close(self):
        """关闭数据库连接"""
        if self.connection:
            self.connection.close()
            self.connection = None
    
    def __del__(self):
        """析构函数，确保连接关闭"""
        self.close()


# 全局数据库实例
chat_db = ChatDatabase()


def save_chat_to_db(session_id: str, user_message: str, agent_response: str, tools_used: Optional[List[str]] = None) -> int:
    """
    保存聊天记录到数据库的便捷函数
    
    Args:
        session_id: 会话ID
        user_message: 用户消息
        agent_response: 助手回复
        tools_used: 使用的工具列表
        
    Returns:
        记录ID
    """
    if tools_used is None:
        tools_used = []
    
    chat = ChatHistory(
        session_id=session_id,
        user_message=user_message,
        agent_response=agent_response,
        tools_used=tools_used
    )
    
    return chat_db.save_chat_record(chat)


def get_session_history(session_id: str, limit: int = 50) -> List[ChatHistory]:
    """
    获取会话历史记录的便捷函数
    
    Args:
        session_id: 会话ID
        limit: 记录数量限制
        
    Returns:
        聊天历史记录列表
    """
    return chat_db.get_chat_history(session_id, limit)


if __name__ == "__main__":
    # 测试数据库功能
    db = ChatDatabase("test.db")
    
    # 测试保存记录
    record_id = save_chat_to_db(
        session_id="test_session_001",
        user_message="你好，今天天气怎么样？",
        agent_response="今天天气晴朗，温度25度",
        tools_used=["get_weather"]
    )
    print(f"保存记录成功，ID: {record_id}")
    
    # 测试获取历史
    history = get_session_history("test_session_001")
    print(f"获取到 {len(history)} 条记录")
    
    # 测试统计信息
    stats = db.get_statistics()
    print("统计信息:", stats)
    
    db.close()
