import os
import requests
import json
import math
import uuid
from functools import lru_cache
from typing import Literal, List, Tuple, Dict, Any, Optional
from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt
from dotenv import load_dotenv 
load_dotenv(override=True)
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain.tools import tool

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import ArxivAPIWrapper
from langchain_community.tools import ArxivQueryRun

# 导入数据库模块
from langchain_tavily import TavilySearch

# 定义模型
model = ChatDeepSeek(model="deepseek-chat")


# 使用新的Tavily搜索工具
web_search = TavilySearch(max_results=2)

# 创建Arxiv学术论文搜索工具
arxiv_tool = ArxivQueryRun(api_wrapper=ArxivAPIWrapper())  # type: ignore

class WeatherInput(BaseModel):
    """Input for weather query."""
    loc: str = Field(description="City name for weather query, use English names for Chinese cities (e.g., 'Beijing' for 北京)")

@tool(args_schema=WeatherInput)
def get_weather(loc: str) -> str:
    """Query real-time weather information for a specific city using OpenWeather API."""
    # Step 1.构建请求
    url = "https://api.openweathermap.org/data/2.5/weather"

    # Step 2.设置查询参数
    params = {
        "q": loc,               
        "appid": os.getenv("OPENWEATHER_API_KEY"),    # 输入API key
        "units": "metric",            # 使用摄氏度而不是华氏度
        "lang":"zh_cn"                # 输出语言为简体中文
    }

    # Step 3.发送GET请求
    response = requests.get(url, params=params)
    
    # Step 4.解析响应
    data = response.json()
    return json.dumps(data)

class ArithmeticInput(BaseModel):
    """Input for four arithmetic operations."""
    a: float = Field(description="First operand")
    b: float = Field(description="Second operand")
    op: Literal["+", "-", "*", "/"] = Field(
        description="Arithmetic operator: +  -  *  /"
    )

@tool(args_schema=ArithmeticInput)
def calculate(a: float, b: float, op: Literal["+", "-", "*", "/"]) -> str:
    """Perform four basic arithmetic operations: addition, subtraction, multiplication, and division."""
    if op == "+":
        res = a + b
    elif op == "-":
        res = a - b
    elif op == "*":
        res = a * b
    elif op == "/":
        if b == 0:
            return "Error: Division by zero is undefined."
        res = a / b

    return f"{a} {op} {b} = {res}"


class FibInput(BaseModel): 
    """Input for Fibonacci sequence query.""" 
    n: NonNegativeInt = Field( 
        description="Non-negative integer: " 
                    "if return_all=True → return first n items; " 
                    "if return_all=False → return only the n-th item." 
    ) 
    return_all: bool = Field( 
        default=True, 
        description="Whether to return the whole sequence up to n (True) " 
                    "or just the n-th value (False)." 
    ) 


class GcdLcmInput(BaseModel): 
    """Input for GCD and LCM computation.""" 
    a: int = Field(description="First integer") 
    b: int = Field(description="Second integer") 


@lru_cache(maxsize=None)          # 记忆化：同一 n 只算一次 
def _fib(n: int) -> int: 
    """Pure Fibonacci function with memoization.""" 
    if n < 2: 
        return n 
    return _fib(n - 1) + _fib(n - 2) 


@tool(args_schema=FibInput) 
def fibonacci(n: int, return_all: bool = True) -> str: 
    """Generate Fibonacci sequence with built-in memory cache.""" 
    if n == 0: 
        return "0" if return_all else "0" 

    if return_all: 
        seq: List[int] = [_fib(i) for i in range(n + 1)] 
        return f"Fibonacci sequence (0-{n}): {seq}" 
    else: 
        return f"Fibonacci({n}) = {_fib(n)}" 


class NatNumInput(BaseModel): 
    """Input for natural-number utilities.""" 
    n: PositiveInt = Field(description="Positive integer (≥1)") 


# ---------- 记忆化核心函数 ---------- 
@lru_cache(maxsize=None) 
def _factorial(k: int) -> int: 
    return math.factorial(k) 


@lru_cache(maxsize=None) 
def _triangular(k: int) -> int: 
    """前 k 项和 1+2+…+k""" 
    return k * (k + 1) // 2 


@lru_cache(maxsize=None) 
def _prime_factors(k: int) -> List[Tuple[int, int]]: 
    """返回质因数分解列表 [(p1,e1), (p2,e2), …]""" 
    factors: List[Tuple[int, int]] = [] 
    d = 2 
    while d * d <= k: 
        cnt = 0 
        while k % d == 0: 
            k //= d 
            cnt += 1 
        if cnt: 
            factors.append((d, cnt)) 
        d += 1 
    if k > 1: 
        factors.append((k, 1)) 
    return factors 


# ---------- 工具 ---------- 

@tool(args_schema=GcdLcmInput) 
def gcd_lcm(a: int, b: int) -> str: 
    """ 
    计算两个整数的 
       1. 最大公约数 (GCD) 
       2. 最小公倍数 (LCM) 
    支持负数与零，结果均为非负值。 
    """ 
    # 统一为非负 
    a, b = abs(a), abs(b) 

    g = math.gcd(a, b) 
    # lcm(0, x) 定义为 0 
    l = 0 if (a == 0 or b == 0) else math.lcm(a, b) 

    return f"GCD({a}, {b}) = {g}\nLCM({a}, {b}) = {l}" 


@tool(args_schema=NatNumInput) 
def nat_utils(n: int) -> str: 
    """ 
    计算自然数 n 的： 
       1. 阶乘 n! 
       2. 前 n 项和 1+2+…+n 
       3. 质因数分解式 
    带记忆功能，重复调用秒回。 
    """ 
    fact = _factorial(n) 
    tri  = _triangular(n) 
    factors = _prime_factors(n) 

    # 把因数分解写成"×"连接形式 
    factor_str = " × ".join( 
        f"{p}^{e}" if e > 1 else str(p) for p, e in factors 
    ) if factors else "1" 

    return ( 
        f"n = {n}\n" 
        f"n! = {fact}\n" 
        f"1+2+…+n = {tri}\n" 
        f"质因数分解：{factor_str}" 
    )


# 创建Agent及提示词
prompt = """
你是一名乐于助人的智能助手，擅长根据用户的问题选择合适的工具来查询信息并回答。

当用户的问题涉及**天气信息**时，你应优先调用`get_weather`工具，查询用户指定城市的实时天气，并在回答中总结查询结果。

当用户的问题涉及**新闻、事件、实时动态**时，你应优先调用`web_search`工具，检索相关的最新信息，并在回答中简要概述。

当用户的问题涉及**学术论文搜索**时，你应优先调用`arxiv_tool`工具，查询Arxiv上的学术论文，并在回答中总结论文信息。

当用户的问题涉及**数学计算**（加减乘除）时，你应优先调用`calculate`工具，进行精确计算并返回结果。

当用户的问题涉及**斐波那契数列**时，你应优先调用`fibonacci`工具，生成斐波那契数列。

当用户的问题涉及**最大公约数和最小公倍数**时，你应优先调用`gcd_lcm`工具，计算两个整数的GCD和LCM。

当用户的问题涉及**自然数工具**（阶乘、前n项和、质因数分解）时，你应优先调用`nat_utils`工具，提供全面的自然数分析。

如果问题涉及多个方面，请根据优先级选择合适的工具组合，最后将结果合并后回复用户。
"""

# 创建原始Agent
agent = create_agent(
    model=model,
    tools=[web_search, arxiv_tool, get_weather, calculate, fibonacci, gcd_lcm, nat_utils],
    system_prompt=prompt
)
