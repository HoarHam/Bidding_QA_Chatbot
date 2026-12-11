"""把运行时 Skill 暴露成 Agent 工具。

- `load_skill`：只返回“已加载”与资源列表；完整指令由 Agent 注入 system prompt
  （工具也会把 instructions 放进 artifacts，便于 Agent/评测读取）。
- `read_skill_resource`：只能读取 SKILL.md 中声明的 `resources/` 文件。

这两个工具都是**无状态**的：它们不持有用户请求数据，也不接触 uploads 目录。
"""

from __future__ import annotations

from typing import Any

from bidding_qa_chatbot.agent.base import ToolResult, ToolSpec
from bidding_qa_chatbot.skills.loader import SkillError, SkillRuntime


class LoadSkillTool:
    spec = ToolSpec(
        name="load_skill",
        description=(
            "按名称加载项目运行时 Skill 的完整指令。\n"
            "当问题明显匹配某个 Skill 的用途（例如完整审查招标文件、按固定清单核对条款）时，"
            "先调用本工具；加载后完整指令会被注入系统提示，再按指令执行。\n"
            "可用 Skill 列表见系统提示中的「可用运行时 Skills」。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要加载的 Skill 名称，必须来自系统提示中的可用列表。",
                }
            },
            "required": ["name"],
        },
    )

    def __init__(self, runtime: SkillRuntime) -> None:
        self.runtime = runtime

    async def run(self, name: str = "") -> ToolResult:
        try:
            skill = self.runtime.get(name)
        except SkillError as exc:
            return ToolResult(
                name=self.spec.name,
                ok=False,
                error=exc.code,
                content=f"错误：{exc}",
            )

        resource_lines = [
            f"- {resource.path}" + (f"（{resource.description}）" if resource.description else "")
            for resource in skill.resources
        ]
        content = (
            f"已加载 Skill `{skill.name}`。\n"
            f"用途：{skill.description}\n"
            + ("可用资源：\n" + "\n".join(resource_lines) + "\n" if resource_lines else "")
            + "完整指令已注入 system prompt；需要清单/模板时调用 read_skill_resource。"
        )
        return ToolResult(
            name=self.spec.name,
            content=content,
            artifacts={
                "skill": skill.name,
                "skill_loaded": True,
                "skill_instructions": skill.instructions,
                "skill_resources": [resource.path for resource in skill.resources],
                "summary": f"加载 Skill：{skill.name}",
            },
        )


class ReadSkillResourceTool:
    spec = ToolSpec(
        name="read_skill_resource",
        description=(
            "读取已加载 Skill 声明的资源文件（清单、模板、规则表等）。\n"
            "path 必须使用系统提示/load_skill 返回的相对路径，例如 "
            "`resources/checklist.md`；不能读取其他目录或用户上传附件。"
        ),
        parameters={
            "type": "object",
            "properties": {
                "skill": {
                    "type": "string",
                    "description": "Skill 名称。",
                },
                "path": {
                    "type": "string",
                    "description": "资源相对路径，例如 resources/checklist.md。",
                },
            },
            "required": ["skill", "path"],
        },
    )

    def __init__(self, runtime: SkillRuntime) -> None:
        self.runtime = runtime

    async def run(self, skill: str = "", path: str = "") -> ToolResult:
        try:
            resource, text = self.runtime.read_resource(skill, path)
        except SkillError as exc:
            return ToolResult(
                name=self.spec.name,
                ok=False,
                error=exc.code,
                content=f"错误：{exc}",
            )

        return ToolResult(
            name=self.spec.name,
            content=f"【Skill 资源：{skill}/{resource.path}】\n{text}",
            artifacts={
                "skill": skill,
                "resource": resource.path,
                "summary": f"读取 Skill 资源：{resource.path}",
            },
        )


def skill_tools(runtime: SkillRuntime) -> list[Any]:
    return [LoadSkillTool(runtime), ReadSkillResourceTool(runtime)]
