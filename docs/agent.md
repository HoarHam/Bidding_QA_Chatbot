# Agent 与工具

把能力注册成工具，由模型自行决定**何时、调用哪个**。当前有四个内置工具：

- `search_bidding_knowledge` —— 知识库检索：法规条款、期限、门槛、资格条件等**规范性知识**；
- `query_bidding_graph` —— Neo4j 知识图谱查询：交易频次、中标金额、供应商/采购人/
  代理机构/地区关联等**具体交易事实与统计**（`ENABLE_NEO4J=true` 时注册）；
- `search_web_keyword` —— Tavily 关键词联网搜索（用户开启「联网搜索」时可用）；
- `search_web_semantic` —— Exa 语义联网搜索（同上）。

此外还有可选的**运行时 Skill 工具**：`load_skill` / `read_skill_resource`，
由仓库 `skills/` 目录提供流程型能力（详见下文「运行时 Skills」）。

路由完全由工具 `description` + 系统提示词里按条件追加的图谱/联网段落决定；
多类都涉及的问题模型会先后调用多个工具。闲聊直接回答，不做无谓调用。

**联网工具是双层门控**：`ENABLE_WEB_SEARCH` 决定是否注册；单轮的
`ChatRequest.web_search` 决定是否在**本次请求**里提供。`RagAgent.astream` 会同时
过滤工具 schema 与执行路径（模型越权点名未启用的工具时返回 `tool_not_enabled`），
提示词也只在工具真的可用时才提它们。

## 一次问答的流程

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant A as RagAgent
    participant L as LLM（带 tools）
    participant T as search_bidding_knowledge
    participant Q as Qdrant

    U->>A: 供应商针对单一来源异议被驳回，可以再次异议吗？
    A->>L: 第 1 轮（带工具声明）
    L-->>A: tool_calls: [{query: "单一来源采购 异议"}]
    A-->>U: event: tool_call（界面显示「正在检索…」）
    A->>T: run(query)
    T->>Q: 混合检索
    Q-->>T: Top-5
    T-->>A: 资料 + 结构化来源
    A-->>U: event: tool_result + event: sources
    A->>L: 第 2 轮（消息里带上工具结果）
    L-->>A: 不再要求工具 → 正文 token
    A-->>U: event: token ×N
    A-->>U: event: done
```

模型可能**一轮里并行发起多个检索**（实测常见：先查主问题、再补一个限定词），
每个都会执行并把结果一并回灌。

## 两个刻意的设计

### 1. 最后一轮强制去掉工具

`agent_max_steps`（默认 3）用尽的那一轮，请求里**不带 `tools`**：

```python
is_last = step == max_steps - 1
tools = None if is_last else schemas
```

否则模型可能一直要求检索、永远不给答案，用户什么都拿不到。
真出现「没工具也硬要调用」的异常 provider，循环会以
`finish_reason="max_steps"` 明确收尾，而不是静默卡住（有测试覆盖）。

### 2. 工具失败不打断对话

工具抛异常、参数不对、模型编造了不存在的工具名——这些**都不向上抛**，
而是转成一条错误信息回灌给模型，让它自己调整：

```
错误：工具 search 的参数不正确（unexpected keyword argument）。请检查参数后重试。
```

对用户而言这是一次正常的（可能稍慢的）回答，而不是 500。

## 运行时 Skills

`skills/<name>/SKILL.md` 是**项目维护的可信流程文件**，与用户上传附件/网页正文不同。
它适合放「审查清单、输出模板、固定步骤」这类程序性知识，而不是再写一个查询工具。

```text
skills/
└── tender-document-review/
    ├── SKILL.md
    └── resources/
        ├── checklist.md
        └── output-format.md
```

`SKILL.md` 使用 YAML frontmatter：

```markdown
---
name: tender-document-review
description: 审查招标文件时使用；写清触发场景
resources:
  - path: resources/checklist.md
    description: 审查清单
---
# 指令正文
...
```

运行机制：

1. 启动时 `SkillRuntime` 扫描 `skills/`，校验名称、frontmatter、资源路径/类型/大小；
2. 系统提示词只注入**目录**（名称 + description），不预加载全部正文；
3. 模型判断匹配后调用 `load_skill(name)`：
   - 工具返回资源列表；
   - Agent 在**下一次 LLM 调用前**把完整 instructions 注入 system prompt；
4. 需要清单/模板时调用 `read_skill_resource(skill, path)`；
5. 本轮加载的 Skill 名称会随 `SkillUsedNotice` / `AgentDone.skills` 进入：
   - `messages.skills`（历史回放与评测）；
   - SSE `done.skills`；
   - Langfuse 根 span 的 output/metadata；
   - Ragas 离线/在线评测用例记录。

**内容边界**：

- Skill 资源只能读取 `SKILL.md` 声明的 `resources/` 文件；
- 拒绝绝对路径、`..`、符号链接、非文本后缀、超限文件；
- 工具永远不访问 `uploads/`，用户上传内容不能伪装成 Skill；
- Skill 指令是 trusted content，但仍不能覆盖系统安全规则；附件/网页/OCR 仍视为不可信数据。

**和 Claude Code Skills 的区别**：`.claude/skills` 是给 Claude Code 开发时用的；
这里的 `skills/` 是聊天 Agent 自己的运行时机制，两者互不加载。

## 工具契约

```python
class Tool(Protocol):
    spec: ToolSpec  # name / description / JSON Schema

    async def run(self, **kwargs) -> ToolResult: ...
```

`ToolResult.content` 回灌给模型；`ToolResult.artifacts` 放结构化数据
（如引用来源），**模型看不到**，只用于推给前端。两者分开是必要的——
给模型的是便于阅读的文本，给前端的是可直接渲染的结构。

新增工具只需实现协议并注册到 `agent/registry.py` 的 `build_default_registry()`
（系统提示词若要点名新工具，记得同步 `llm/prompts.py`，并且**只在工具真的注册时**才提它），
Agent 循环无需改动。

### `description` 是唯一的决策依据

`RagSearchTool` 的描述没有停留在「这是什么」，而是写清了**什么时候必须用**：
涉及法规条款、期限、金额门槛、资格条件的问题都要先查知识库。
招投标是垂直领域，模型自身记忆里的法规时效和金额档位极不可靠。

`GraphQueryTool` 同理，且额外声明了一条**数据边界**：图谱里供应商/采购人/代理机构/
所在地是**标的物级**关联，不是逐笔交易级（同一标的物下不同交易可能由不同供应商中标，
图谱无法区分）。不写这句，模型会把「该标的物的供应商」说成「该笔交易的中标人」。

### 联网工具的输出约定

- **`artifacts["web_sources"]`**：联网结果的唯一通道，经 `ToolResultNotice.web_sources`
  → SSE `web_sources` 事件 → 历史 `MessageOut.web_sources`，与本地 `sources` 分开推送，
  前端在「参考来源」面板里分区展示。
- 本地/联网来源的累计都是**按各自键去重**（chunk_id / URL），且 `sources` / `web_sources`
  帧发的是**累计列表**——多轮工具调用时后一次调用不会清空前一批展示。
- Tavily 结果有真实 `score`；Exa 的主路径（HTTP API，`type=neural`）也有真实 `score`，
  MCP 回退路径没有评分（卡片不渲染评分条）。

### 图谱工具的两个输出约定

- **`artifacts["summary"]`**：工具自报的用户可见摘要（如「知识图谱查询到 5 条结果」），
  `agent.py` 的 `_summarize` 优先采用它；没有时退回按 `artifacts["sources"]` 计数的
  检索语义文案。图谱结果没有 sources，不采用它会被误显示成「未检索到相关内容」。
- **行数据只能放 `artifacts["graph"]`，绝不能放 `artifacts["sources"]`**：
  后者会被复制进 `ToolResultNotice.sources`，随后 `routes_chat._accumulate` 对每项做
  `SourceRef.model_validate` —— 图谱行不是 `SourceRef`，会直接在 SSE 生成器里抛
  ValidationError。

## 三个踩过的坑

1. **`reasoning_content` 必须回传。** DeepSeek 要求：带 `tool_calls` 的
   assistant 消息若丢掉 `reasoning_content`，后续请求会被 400 拒绝。
   `ChatMessage.to_dict()` 里做了这条处理。

2. **「provider 没产出内容」的判据要算上工具调用。** `chain.py` 里原本只统计
   文本 token，于是**只返回 tool_calls、正文为空**的正常轮次被判成失败
   （`MidStreamError: provider 未产出任何内容`）。现已把 `tool_calls` 计入有效产出。

3. **调用工具前的前言会混进回答。** 模型有时先来一句
   「I'll look this up in the knowledge base.」再发起调用，这段文字会被当成正文
   流式发给用户。已在系统提示词里明确禁止输出过渡语。

## 配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `AGENT_ENABLED` | `true` | 关闭后回到「先固定检索、再生成」的老路径 |
| `AGENT_MAX_STEPS` | `3` | 工具调用轮数上限（所有工具共用这个预算） |
| `ENABLE_NEO4J` | `false` | 开启后注册 `query_bidding_graph` 工具并连接图谱 |
| `ENABLE_WEB_SEARCH` | `false` | 开启后注册联网工具；单轮还需用户打开「联网搜索」开关 |
| `SKILLS_ENABLED` | `true` | 是否扫描 `skills/` 并注册 `load_skill` / `read_skill_resource` |
| `SKILLS_DIR_NAME` | `skills` | Skill 根目录（相对项目根） |
| `SKILL_MAX_INSTRUCTIONS_CHARS` | `12000` | 单个 SKILL.md 指令正文上限 |
| `SKILL_MAX_RESOURCE_BYTES` | `262144` | 单个资源文件上限 |
| `SKILL_CATALOG_MAX_CHARS` | `4000` | 注入 system prompt 的 Skill 目录上限 |

关掉 Agent 会少一次模型往返（更快），但也就失去了「由模型判断是否需要检索」的能力——
闲聊类问题也会白白走一遍检索。保留这个开关主要是为了出问题时能一键退回。

## 本地模型缺失时的行为

**只要 `AGENT_ENABLED=true` 就建立 Agent，不因本地编码器/精排模型缺失而跳过。**

这两个是正交的关注点：

| | 决定什么 | 缺失时的影响 |
|---|---|---|
| Agent | **由谁**判断要不要检索 | — |
| 本地模型 | 工具内部**能不能**跑 | 检索失败，但 Agent 照常工作 |

曾经写成「本地模型没就绪 → 回退到固定检索路径」，这是错的，而且**有害**：
固定检索路径在缺 encoder 时是**直接 503** 的。所谓「回退」实际是把
「部分可用」（模型仍能回答闲聊、并如实告知知识库不可用）变成了「完全不可用」。

现在的做法：工具返回一条可转述的失败信息——

```
知识库检索当前不可用：本地嵌入模型未就绪，无法进行语义编码。
请如实告知用户知识库暂时无法访问，不要凭自身记忆回答法规、期限或金额类问题。
```

模型据此如实作答。**注意仍然注册这个工具**而不是干脆不给模型：
不注册的话模型会转而凭自身记忆回答招投标问题——在本领域里，
编造法规条款和时限比「答不出来」危险得多。

## 前端呈现

`tool_call` / `tool_result` 两个 SSE 事件驱动界面上的检索过程提示。
**这段过程必须可见**：检索加二轮生成要好几秒，如果界面毫无反馈，
用户会以为卡住了。参考来源面板由 `tool_result` 携带的 `sources` 填充。
