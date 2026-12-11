"""运行时 Skills：加载、资源边界、system prompt 注入与 Agent 记录。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest

from bidding_qa_chatbot.agent.agent import AgentDone, RagAgent, SkillUsedNotice
from bidding_qa_chatbot.agent.base import ToolRegistry
from bidding_qa_chatbot.llm.base import ChatMessage, StreamEnd, StreamEvent, ToolCall
from bidding_qa_chatbot.skills import (
    LoadSkillTool,
    ReadSkillResourceTool,
    SkillError,
    SkillRuntime,
    render_skill_system,
)


def _write_skill(root: Path, name: str = "demo") -> Path:
    directory = root / name
    (directory / "resources").mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        """---
name: demo
description: 演示 Skill，用于测试加载和资源读取
resources:
  - path: resources/checklist.md
    description: 测试清单
---

# 演示流程

1. 先读取清单。
2. 按清单逐项核对。
""",
        encoding="utf-8",
    )
    (directory / "resources" / "checklist.md").write_text(
        "# 清单\n\n- [ ] 第一项\n- [ ] 第二项\n", encoding="utf-8"
    )
    return directory


def _settings(settings_factory, **kw):
    return settings_factory(skills_enabled=True, **kw)


def test_load_skill_and_catalog_metadata(settings_factory, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    _write_skill(root)
    runtime = SkillRuntime(_settings(settings_factory), root=root)

    assert runtime.available
    assert runtime.names == ["demo"]
    skill = runtime.get("demo")
    assert skill.description.startswith("演示")
    assert "先读取清单" in skill.instructions
    assert [r.path for r in skill.resources] == ["resources/checklist.md"]
    catalog = runtime.catalog_prompt()
    assert "demo" in catalog and "演示 Skill" in catalog


def test_resource_read_and_boundaries(settings_factory, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    _write_skill(root)
    runtime = SkillRuntime(_settings(settings_factory), root=root)

    resource, text = runtime.read_resource("demo", "resources/checklist.md")
    assert resource.path == "resources/checklist.md"
    assert "第一项" in text

    for bad in ("../SKILL.md", "resources/../../SKILL.md", "/etc/passwd", "SKILL.md"):
        with pytest.raises(SkillError):
            runtime.read_resource("demo", bad)
    with pytest.raises(SkillError):
        runtime.read_resource("demo", "resources/missing.md")


def test_invalid_resource_path_rejects_skill(settings_factory, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    directory = root / "bad"
    directory.mkdir()
    (directory / "SKILL.md").write_text(
        """---
name: bad
description: 越界资源
resources:
  - ../outside.md
---
# bad
""",
        encoding="utf-8",
    )
    (tmp_path / "outside.md").write_text("secret", encoding="utf-8")
    runtime = SkillRuntime(_settings(settings_factory), root=root)
    assert runtime.available is False
    assert runtime.errors


async def test_skill_tools_load_and_read(settings_factory, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    _write_skill(root)
    runtime = SkillRuntime(_settings(settings_factory), root=root)

    load = LoadSkillTool(runtime)
    result = await load.run(name="demo")
    assert result.ok
    assert result.artifacts["skill"] == "demo"
    assert "先读取清单" in result.artifacts["skill_instructions"]
    assert result.artifacts["skill_resources"] == ["resources/checklist.md"]

    read = ReadSkillResourceTool(runtime)
    result = await read.run(skill="demo", path="resources/checklist.md")
    assert result.ok and "第一项" in result.content

    result = await read.run(skill="demo", path="../x")
    assert result.ok is False
    assert result.error == "invalid_resource"


class _SkillChain:
    def __init__(self) -> None:
        self.requests = []

    async def stream_with_fallback(self, req) -> AsyncIterator:
        self.requests.append(req)
        if len(self.requests) == 1:
            yield StreamEnd(
                finish_reason="tool_calls",
                provider="fake",
                model="fake",
                tool_calls=[ToolCall(id="c1", name="load_skill", arguments='{"name":"demo"}')],
            )
        else:
            yield StreamEvent(kind="content", text="按 Skill 完成")
            yield StreamEnd(finish_reason="stop", provider="fake", model="fake")


async def test_agent_injects_loaded_skill_and_records_usage(settings_factory, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    _write_skill(root)
    runtime = SkillRuntime(_settings(settings_factory), root=root)

    registry = ToolRegistry()
    registry.register(LoadSkillTool(runtime))
    registry.register(ReadSkillResourceTool(runtime))
    chain = _SkillChain()
    agent = RagAgent(chain, registry, _settings(settings_factory), skills=runtime)
    messages = [
        ChatMessage(role="system", content="BASE SYSTEM"),
        ChatMessage(role="user", content="按流程检查"),
    ]

    items = [item async for item in agent.astream(messages)]

    assert any(item.name == "demo" for item in items if isinstance(item, SkillUsedNotice))
    done = next(item for item in items if isinstance(item, AgentDone))
    assert done.skills == ["demo"]
    # 第二次模型调用前，Skill 完整指令已注入 system prompt
    second_system = chain.requests[1].messages[0].content
    assert second_system.startswith("BASE SYSTEM")
    assert "先读取清单" in second_system
    assert '<skill name="demo">' in second_system
    assert "按 Skill 完成" in "".join(item.text for item in items if isinstance(item, StreamEvent))


def test_build_agent_registers_skill_tools(settings_factory, tmp_path):
    from bidding_qa_chatbot.api.app import build_agent

    root = tmp_path / "skills"
    root.mkdir()
    _write_skill(root)
    settings = _settings(settings_factory)
    runtime = SkillRuntime(settings, root=root)
    agent = build_agent(
        settings,
        chain=object(),
        qdrant=object(),
        encoder=None,
        reranker=None,
        bm25_artifact=None,
        collection_vocab_sha1=None,
        skills=runtime,
    )

    assert agent.skills is runtime
    assert {"load_skill", "read_skill_resource"} <= set(agent.registry.names)


def test_render_skill_system_keeps_security_warning(settings_factory, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    _write_skill(root)
    runtime = SkillRuntime(_settings(settings_factory), root=root)
    rendered = render_skill_system("BASE", [runtime.get("demo")])
    assert "BASE" in rendered
    assert "不可信" in rendered
    assert "先读取清单" in rendered


def test_agent_prompt_includes_skill_catalog():
    from bidding_qa_chatbot.llm.prompts import build_agent_messages

    messages = build_agent_messages("问题", skill_catalog="SKILL_CATALOG_FOR_TEST")
    assert messages[0].role == "system"
    assert "SKILL_CATALOG_FOR_TEST" in messages[0].content
