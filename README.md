# LangChain 聊天机器人

一个功能强大的智能聊天机器人，基于 LangChain 框架构建，支持多种工具调用、SQLite 数据持久化和 LangGraph API 部署。

## ✨ 功能特性

- 🤖 **智能对话**: 基于 LangChain 的智能对话系统
- 🔧 **多工具支持**: 集成天气查询、网络搜索、学术论文搜索、数学计算等工具
- 💾 **数据持久化**: 使用 SQLite 存储聊天历史记录
- 🌐 **API 部署**: 支持 LangGraph API 部署，提供 RESTful 接口
- 📊 **会话管理**: 支持多会话管理和统计功能
- 🔍 **实时搜索**: 集成 Tavily 搜索引擎，获取最新信息

## 🚀 快速开始

### 环境要求

- Python 3.8+
- 有效的 OpenAI API 密钥
- Tavily API 密钥（可选，用于网络搜索）

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置环境变量

创建 `.env` 文件并配置以下变量：

```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

### 运行聊天机器人

#### 方式一：直接运行

```bash
python agent.py
```

#### 方式二：使用 LangGraph API

```bash
langgraph dev
```

API 将运行在 `http://127.0.0.1:2024`

## 📁 项目结构

```
langchain_chatbot/
├── agent.py                 # 主聊天机器人实现
├── database.py              # 数据库操作模块
├── langgraph_agent.py       # LangGraph 代理实现
├── langgraph.json           # LangGraph 配置文件
├── requirements.txt         # 项目依赖
├── README.md               # 项目文档
└── .gitignore              # Git 忽略文件
```

## 🔧 可用工具

- **天气查询**: 获取指定城市的实时天气信息
- **网络搜索**: 使用 Tavily 搜索引擎获取最新信息
- **学术论文搜索**: 在 Arxiv 上搜索学术论文
- **数学计算**: 支持基本数学运算
- **斐波那契数列**: 生成斐波那契数列
- **GCD/LCM 计算**: 计算最大公约数和最小公倍数
- **自然数工具**: 阶乘、前n项和、质因数分解

## 💾 数据持久化

聊天机器人使用 SQLite 数据库存储：
- 会话信息
- 消息历史记录
- 工具使用统计

数据库文件：`chat_history.db`

## 🌐 API 接口

通过 LangGraph API 提供以下接口：

- `POST /chat` - 发送消息并获取回复
- `GET /sessions` - 获取会话列表
- `GET /sessions/{session_id}` - 获取特定会话详情
- `DELETE /sessions/{session_id}` - 删除会话

## 📊 会话管理

支持以下会话管理命令：
- `info` - 显示当前会话信息
- `stats` - 显示数据库统计信息
- `new_session` - 创建新会话
- `exit` - 退出程序

## 🔧 开发

### 添加新工具

在 `agent.py` 中添加新的工具函数，并使用 `@tool` 装饰器：

```python
@tool
def my_new_tool(param: str) -> str:
    """工具描述"""
    return "工具结果"
```

然后将工具添加到 `base_agent` 的工具列表中。

### 自定义提示词

修改 `prompt` 变量来自定义聊天机器人的行为。

## 🐛 故障排除

### 常见问题

1. **导入错误**: 确保已安装所有依赖包
2. **API 密钥错误**: 检查 `.env` 文件中的 API 密钥配置
3. **数据库错误**: 检查 SQLite 数据库文件权限

### 日志查看

LangGraph API 的日志可以在控制台查看，包含详细的运行信息。

## 📄 许可证

本项目采用 MIT 许可证。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📞 联系方式

如有问题，请通过以下方式联系：
- 提交 GitHub Issue
- 发送邮件至项目维护者