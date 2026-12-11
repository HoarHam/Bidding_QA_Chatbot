"""运行时 Skills：项目维护的 SKILL.md + 按需加载工具。

与 Claude Code 的 `.claude/skills` 无关；这里是聊天 Agent 自己的运行时机制。
"""

from bidding_qa_chatbot.skills.loader import (
    Skill,
    SkillError,
    SkillResource,
    SkillRuntime,
)
from bidding_qa_chatbot.skills.prompt import render_skill_system
from bidding_qa_chatbot.skills.tools import LoadSkillTool, ReadSkillResourceTool, skill_tools

__all__ = [
    "LoadSkillTool",
    "ReadSkillResourceTool",
    "Skill",
    "SkillError",
    "SkillResource",
    "SkillRuntime",
    "render_skill_system",
    "skill_tools",
]
