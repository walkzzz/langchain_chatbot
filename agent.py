from dotenv import load_dotenv 
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from tools import web_search, arxiv_tool, get_weather, calculate, fibonacci, gcd_lcm, nat_utils


load_dotenv(override=True)
# 定义模型
model = ChatDeepSeek(model="deepseek-chat")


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

# 创建Agent
agent = create_agent(
    model=model,
    tools=[web_search, arxiv_tool, get_weather, calculate, fibonacci, gcd_lcm, nat_utils],
    system_prompt=prompt
)
