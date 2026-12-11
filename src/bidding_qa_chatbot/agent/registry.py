"""默认工具集的注册点。

**新增工具在这里注册即可，Agent 循环无需改动**（docs/agent.md 的约定）。
单独成模块而不是留在 `rag_tool.py` 里：检索工具不该负责注册图谱工具。
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from bidding_qa_chatbot.agent.base import ToolRegistry
from bidding_qa_chatbot.agent.graph_tool import GraphQueryTool
from bidding_qa_chatbot.agent.rag_tool import RagSearchTool
from bidding_qa_chatbot.agent.web_tools import WebSearchKeywordTool, WebSearchSemanticTool
from bidding_qa_chatbot.config import Settings
from bidding_qa_chatbot.retrieval.service import Retriever

if TYPE_CHECKING:
    from bidding_qa_chatbot.skills import SkillRuntime

logger = logging.getLogger(__name__)


def build_default_registry(
    retriever: Retriever,
    settings: Settings | None = None,
    *,
    graph: Any | None = None,
    web_search: Any | None = None,
    skills: SkillRuntime | None = None,
) -> ToolRegistry:
    """构造默认工具集。

    `graph`（`GraphService`）为 None 时不注册图谱工具——功能关闭（ENABLE_NEO4J=false）
    时模型不该看到一个永远不可用的工具。已注册但服务器宕机是另一回事：
    工具保留并返回明确的不可用提示（不注册的话模型会转而凭记忆编造交易数据，
    与 rag_tool 对「编码器缺失」的处理同一理由）。

    `web_search`（`WebSearchService`）同理；两个联网引擎**按各自可用性分别注册**
    （缺 key / 无 npx 的引擎不出现在工具列表里）。用户单轮是否能用它们，
    由 `ChatRequest.web_search` 在请求层再做一次门控。

    `skills` 来自仓库 `skills/` 目录；有可用 Skill 时才注册 `load_skill` /
    `read_skill_resource`，避免模型看到永远无内容的工具。
    """
    registry = ToolRegistry()
    registry.register(RagSearchTool(retriever, settings))
    if graph is not None:
        registry.register(GraphQueryTool(graph, settings))
    if web_search is not None:
        if web_search.keyword_available:
            registry.register(WebSearchKeywordTool(web_search, settings))
        if web_search.semantic_available:
            registry.register(WebSearchSemanticTool(web_search, settings))
    if skills is not None and skills.available:
        # 延迟导入：skills.tools 依赖 agent.base，放在模块顶层会形成
        # skills → agent → registry → skills 的循环导入。
        from bidding_qa_chatbot.skills.tools import skill_tools

        for tool in skill_tools(skills):
            registry.register(tool)
    logger.info("已注册工具: %s", registry.names)
    return registry
