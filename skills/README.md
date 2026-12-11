# 运行时 Skills

这里的每个子目录是一个可供聊天 Agent 按需加载的 Skill。它们不是 Claude Code 的
`.claude/skills`，而是本项目的自定义运行时机制：

- `load_skill(name)`：加载完整指令；Agent 会把指令注入 **system prompt** 的后续轮次。
- `read_skill_resource(skill, path)`：读取 `SKILL.md` 中声明的资源文件。

## 目录规范

```text
skills/<name>/
├── SKILL.md
└── resources/
    ├── checklist.md
    └── template.md
```

`SKILL.md` 必须是 UTF-8，包含 YAML frontmatter 与 Markdown 指令正文：

```markdown
---
name: tender-document-review
description: 审查招标文件时使用；说明什么时候该加载它。
resources:
  - path: resources/checklist.md
    description: 审查清单
---

# 指令正文

1. ...
```

约束：

- `name` 必须与目录名一致，且只能包含小写字母、数字、`-`、`_`。
- `description` 是模型决定是否加载 Skill 的唯一依据，写清触发场景。
- 资源必须位于 `resources/` 下，只能使用文本类扩展名（md/txt/json/yaml/csv/xml/html）。
- 不接受符号链接、路径穿越、绝对路径；资源大小受 `SKILL_MAX_RESOURCE_BYTES` 限制。
- Skill 文件属于仓库可信内容；用户上传附件、网页、OCR 仍然不可信，不能被 Skill 提升为指令。
