#!/usr/bin/env python3
"""
LangGraph兼容版本的Agent，支持SQLite历史记录保存
"""

import os
import uuid
from typing import Dict, Any, List, Optional
from datetime import datetime

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import ArxivAPIWrapper
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

# 使用当前langchain版本可用的导入方式
from langchain.agents import create_agent

# 定义AgentExecutor的替代实现
class AgentExecutor:
    def __init__(self, agent, tools, verbose=False):
        self.agent = agent
        self.tools = tools
        self.verbose = verbose
    
    def invoke(self, inputs):
        return self.agent.run(inputs)

# 定义create_tool_calling_agent的替代实现
def create_tool_calling_agent(llm, tools, prompt):
    # create_agent只需要llm和tools两个参数
    return create_agent(llm, tools)

# 导入数据库模块
from database import save_chat_to_db, get_session_history, chat_db

# 设置环境变量
os.environ["TAVILY_API_KEY"] = "tvly-CT3q8Yv7Yv7Yv7Yv7Yv7Yv7Yv7Yv7Yv7Y"
os.environ["OPENAI_API_KEY"] = "sk-proj-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city}的天气：晴朗，25°C"

@tool
def calculate(expression: str) -> str:
    """计算数学表达式"""
    try:
        result = eval(expression)
        return f"{expression} = {result}"
    except:
        return "无法计算该表达式"

@tool
def fibonacci(n: int) -> str:
    """生成斐波那契数列的前n项"""
    if n <= 0:
        return "请输入大于0的整数"
    
    fib = [0, 1]
    for i in range(2, n):
        fib.append(fib[i-1] + fib[i-2])
    
    return f"Fibonacci sequence (0-{n-1}): {fib[:n]}"

# Arxiv工具
import arxiv
arxiv_tool = ArxivAPIWrapper(
    arxiv_search=arxiv.Search,
    arxiv_exceptions=(arxiv.ArxivError, arxiv.UnexpectedEmptyPageError, arxiv.HTTPError)
)

@tool
def search_arxiv(query: str, max_results: int = 5) -> str:
    """搜索Arxiv论文"""
    try:
        # 使用ArxivAPIWrapper的正确调用方式
        results = arxiv_tool.run(query)
        # 手动限制结果数量
        if isinstance(results, str) and len(results) > 1000:
            results = results[:1000]
        return results
    except Exception as e:
        return f"搜索失败: {e}"

# 网络搜索工具
try:
    from langchain_tavily import TavilySearch
    web_search = TavilySearch(max_results=2)
except ImportError:
    # 回退到旧版本
    from langchain_community.tools.tavily_search import TavilySearchResults
    web_search = TavilySearchResults(max_results=2)

# 所有工具列表
tools = [get_weather, calculate, fibonacci, search_arxiv, web_search]

# 创建基础Agent
llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

prompt = ChatPromptTemplate.from_messages([
    ("system", """你是一个有用的AI助手，可以访问各种工具来帮助用户。
    当前时间: {current_time}
    
    可用工具:
    - get_weather: 获取天气信息
    - calculate: 计算数学表达式
    - fibonacci: 生成斐波那契数列
    - search_arxiv: 搜索学术论文
    - web_search: 网络搜索
    
    请根据用户的问题选择合适的工具，并提供有帮助的回答。"""),
    ("placeholder", "{chat_history}"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"),
])

# 创建基础Agent
base_agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=base_agent, tools=tools, verbose=True)

# LangGraph兼容的Agent类
class LangGraphChatAgent:
    def __init__(self, session_id: Optional[str] = None):
        self.session_id = session_id or str(uuid.uuid4())
        self.agent_executor = agent_executor
    
    def invoke(self, input_text: str) -> Dict[str, Any]:
        """调用Agent并保存历史记录"""
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        try:
            # 执行Agent
            result = self.agent_executor.invoke({
                "input": input_text,
                "current_time": current_time
            })
            
            # 提取使用的工具
            tools_used = []
            if 'intermediate_steps' in result:
                for step in result['intermediate_steps']:
                    if hasattr(step[0], 'name'):
                        tools_used.append(step[0].name)
            
            # 保存到数据库
            record_id = save_chat_to_db(
                session_id=self.session_id,
                user_message=input_text,
                agent_response=result.get('output', ''),
                tools_used=tools_used
            )
            
            return {
                'response': result.get('output', ''),
                'tools_used': tools_used,
                'record_id': record_id,
                'session_id': self.session_id
            }
            
        except Exception as e:
            error_response = f"处理请求时出错: {str(e)}"
            
            # 保存错误记录
            record_id = save_chat_to_db(
                session_id=self.session_id,
                user_message=input_text,
                agent_response=error_response,
                tools_used=[]
            )
            
            return {
                'response': error_response,
                'tools_used': [],
                'record_id': record_id,
                'session_id': self.session_id,
                'error': str(e)
            }
    
    def get_session_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取当前会话的历史记录"""
        history_records = get_session_history(self.session_id, limit)
        # 将ChatHistory对象转换为字典
        return [{
            'id': record.id,
            'session_id': record.session_id,
            'user_message': record.user_message,
            'agent_response': record.agent_response,
            'tools_used': record.tools_used,
            'timestamp': record.timestamp
        } for record in history_records]
    
    def get_session_info(self) -> Dict[str, Any]:
        """获取会话信息"""
        history = self.get_session_history()
        tools_used = set()
        
        for record in history:
            if record.get('tools_used'):
                tools_used.update(record['tools_used'])
        
        return {
            'session_id': self.session_id,
            'total_messages': len(history),
            'tools_used': list(tools_used),
            'last_activity': history[0].get('timestamp') if history else None
        }

# 创建全局Agent实例（LangGraph需要这个）
agent = LangGraphChatAgent("default_session")

def chat_with_agent(input_text: str) -> Dict[str, Any]:
    """与Agent聊天的简单函数"""
    return agent.invoke(input_text)

if __name__ == "__main__":
    print("LangGraph兼容的聊天机器人已启动，支持SQLite历史记录保存！")
    print("数据库初始化成功:", chat_db.db_path)
    
    while True:
        user_input = input("\n您: ").strip()
        
        if user_input.lower() == 'exit':
            print("再见！")
            break
        elif user_input.lower() == 'info':
            info = agent.get_session_info()
            print(f"会话信息:")
            print(f"  会话ID: {info['session_id']}")
            print(f"  消息总数: {info['total_messages']}")
            print(f"  使用的工具: {info['tools_used']}")
        elif user_input.lower() == 'stats':
            stats = chat_db.get_statistics()
            print(f"数据库统计:")
            print(f"  总消息数: {stats.get('total_messages', 0)}")
            print(f"  总会话数: {stats.get('total_sessions', 0)}")
        elif user_input.lower() == 'new_session':
            agent.session_id = str(uuid.uuid4())
            print(f"新会话已创建: {agent.session_id}")
        else:
            result = agent.invoke(user_input)
            print(f"\n助手: {result['response']}")
            if result['tools_used']:
                print(f"使用的工具: {result['tools_used']}")
