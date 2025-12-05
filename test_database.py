#!/usr/bin/env python3
"""
测试SQLite数据库功能的脚本
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from database import ChatDatabase, ChatHistory, save_chat_to_db, get_session_history
import json

def test_database_functionality():
    """测试数据库基本功能"""
    print("=== 测试SQLite数据库功能 ===\n")
    
    # 创建测试数据库
    test_db = ChatDatabase("test_chat_history.db")
    
    # 测试1: 保存聊天记录
    print("1. 测试保存聊天记录...")
    record_id = save_chat_to_db(
        session_id="test_session_001",
        user_message="你好，今天北京的天气怎么样？",
        agent_response="今天北京天气晴朗，温度25度，适合外出。",
        tools_used=["get_weather"]
    )
    print(f"   保存成功，记录ID: {record_id}")
    
    # 测试2: 保存更多记录
    print("\n2. 测试保存更多记录...")
    test_messages = [
        ("计算 15 + 27", "15 + 27 = 42", ["calculate"]),
        ("斐波那契数列前10项", "Fibonacci sequence (0-10): [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55]", ["fibonacci"]),
        ("搜索人工智能的最新进展", "根据最新研究，人工智能在自然语言处理方面取得了显著进展...", ["web_search"])
    ]
    
    for i, (user_msg, agent_resp, tools) in enumerate(test_messages):
        record_id = save_chat_to_db(
            session_id="test_session_001",
            user_message=user_msg,
            agent_response=agent_resp,
            tools_used=tools
        )
        print(f"   记录 {i+1} 保存成功，ID: {record_id}")
    
    # 测试3: 获取历史记录
    print("\n3. 测试获取历史记录...")
    history = get_session_history("test_session_001", limit=10)
    print(f"   获取到 {len(history)} 条记录")
    
    for i, record in enumerate(history):
        print(f"   记录 {i+1}: {record.user_message[:50]}...")
    
    # 测试4: 获取会话列表
    print("\n4. 测试获取会话列表...")
    sessions = test_db.get_all_sessions()
    print(f"   获取到 {len(sessions)} 个会话")
    
    for session in sessions:
        print(f"   会话ID: {session['session_id']}, 消息数: {session['message_count']}")
    
    # 测试5: 获取统计信息
    print("\n5. 测试统计信息...")
    stats = test_db.get_statistics()
    print(f"   总消息数: {stats.get('total_messages', 0)}")
    print(f"   总会话数: {stats.get('total_sessions', 0)}")
    
    if 'most_active_session' in stats:
        most_active = stats['most_active_session']
        print(f"   最活跃会话: {most_active['session_id']} ({most_active['message_count']} 条消息)")
    
    # 测试6: 创建新会话
    print("\n6. 测试新会话...")
    record_id = save_chat_to_db(
        session_id="test_session_002",
        user_message="这是一个新会话的测试消息",
        agent_response="新会话测试成功！",
        tools_used=[]
    )
    print(f"   新会话记录保存成功，ID: {record_id}")
    
    # 重新获取统计信息
    stats = test_db.get_statistics()
    print(f"   更新后总消息数: {stats.get('total_messages', 0)}")
    print(f"   更新后总会话数: {stats.get('total_sessions', 0)}")
    
    # 测试7: 删除会话
    print("\n7. 测试删除会话...")
    success = test_db.delete_session("test_session_002")
    print(f"   删除会话结果: {'成功' if success else '失败'}")
    
    # 最终统计
    final_stats = test_db.get_statistics()
    print(f"   最终总消息数: {final_stats.get('total_messages', 0)}")
    print(f"   最终总会话数: {final_stats.get('total_sessions', 0)}")
    
    # 关闭数据库
    test_db.close()
    
    print("\n=== 数据库功能测试完成 ===")
    return True

def test_agent_integration():
    """测试Agent集成"""
    print("\n=== 测试Agent集成功能 ===\n")
    
    try:
        from agent import ChatAgentWithHistory, base_agent
        
        # 创建带历史记录的Agent
        agent = ChatAgentWithHistory(base_agent, session_id="integration_test")
        
        # 测试简单的消息
        print("1. 测试简单消息处理...")
        result = agent.invoke("你好，请介绍一下你自己")
        print(f"   响应: {result['response'][:100]}...")
        print(f"   使用的工具: {result.get('tools_used', [])}")
        print(f"   记录ID: {result['record_id']}")
        
        # 测试会话信息
        print("\n2. 测试会话信息...")
        session_info = agent.get_session_info()
        print(f"   会话ID: {session_info['session_id']}")
        print(f"   消息总数: {session_info['total_messages']}")
        print(f"   使用的工具: {session_info['tools_used']}")
        
        # 测试历史记录获取
        print("\n3. 测试历史记录获取...")
        history = agent.get_session_history()
        print(f"   历史记录数量: {len(history)}")
        
        # 测试数据库统计
        print("\n4. 测试数据库统计...")
        stats = agent.get_database_statistics()
        print(f"   数据库总消息数: {stats.get('total_messages', 0)}")
        
        print("\n=== Agent集成测试完成 ===")
        return True
        
    except Exception as e:
        print(f"Agent集成测试失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试SQLite数据库功能...\n")
    
    # 测试数据库功能
    db_test_success = test_database_functionality()
    
    # 测试Agent集成
    agent_test_success = test_agent_integration()
    
    print("\n" + "="*50)
    print("测试结果总结:")
    print(f"数据库功能测试: {'通过' if db_test_success else '失败'}")
    print(f"Agent集成测试: {'通过' if agent_test_success else '失败'}")
    
    if db_test_success and agent_test_success:
        print("\n✅ 所有测试通过！SQLite数据库功能已成功集成。")
    else:
        print("\n❌ 部分测试失败，请检查错误信息。")
    
    print("\n数据库文件位置:")
    print("- chat_history.db (主数据库)")
    print("- test_chat_history.db (测试数据库)")