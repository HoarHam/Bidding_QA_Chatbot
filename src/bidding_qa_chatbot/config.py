"""应用配置。

两条重要约束，改这个文件前务必先读：

1. **`load_dotenv()` 必须在本模块导入时立即执行**，且早于任何 `huggingface_hub` /
   `sentence_transformers` 的导入。`huggingface_hub` 在 import 时读取 `HF_ENDPOINT`
   环境变量，而本机无法直连 huggingface.co——如果顺序错了，模型下载会先卡住几分钟
   再报一个难以定位的网络错误。因此 `embeddings/*` 里的模型导入一律延迟到函数内部。

2. **`override=False`**：真实环境变量 > `.env` > 代码默认值。CI 里没有 `.env` 文件，
   靠环境变量注入，所以测试必须显式构造 `Settings(_env_file=None, ...)`。

字段名与 `.env` 中的 key 一一对应（`case_sensitive=False`，故 `llm_provider`
对应 `LLM_PROVIDER`）。少数 `.env` 里没有的 key（如 base_url、视觉模型名）给默认值，
保证现有 `.env` 无需改动即可工作。
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT_DIR / ".env"

# 必须在构造 Settings 之前执行：第三方库（huggingface_hub 等）直接读 os.environ，
# 它们看不到 pydantic-settings 解析出的对象。
load_dotenv(dotenv_path=ENV_FILE, override=False)


class Settings(BaseSettings):
    # env_file=None：.env 只由上面那次 load_dotenv 解析一次，
    # 避免 pydantic-settings 再解析一遍导致两套优先级互相打架。
    model_config = SettingsConfigDict(env_file=None, extra="ignore", case_sensitive=False)

    # ---------- LLM (需求 4/5) ----------
    llm_provider: Literal["deepseek", "zhipu", "vllm", "ollama"] = "deepseek"
    deepseek_api_key: SecretStr | None = None
    zhipu_api_key: SecretStr | None = None
    deepseek_model: str = "deepseek-flash"
    deepseek_thinking_model: str = "deepseek-flash"
    zhipu_model: str = "glm-4.7-flashx"
    zhipu_thinking_model: str = "glm-4.7-flashx"

    # 以下 key 在 .env 中不存在，给默认值以免强迫用户改 .env。
    deepseek_base_url: str = "https://api.deepseek.com"
    # zai-sdk 默认指向国际站 api.z.ai，而 .env 里的 key 是国内站 bigmodel.cn 的
    # {id}.{secret} 格式（SDK 内部按 '.' 切分并签 HS256 JWT）。必须显式覆盖。
    zhipu_base_url: str = "https://open.bigmodel.cn/api/paas/v4/"
    zhipu_vision_model: str = "glm-4.6v-flashx"  # 需求 6：图片解析
    llm_fallback_chain: str = "deepseek,zhipu,vllm"
    llm_connect_timeout: float = 5.0
    # 首 token 超时是「快速失败切换」的关键：比读超时短得多，
    # 才能在 provider 无响应时立刻换下一个，而不是干等 60 秒。
    llm_first_token_timeout: float = 15.0
    llm_read_timeout: float = 60.0
    llm_breaker_failures: int = 3
    llm_breaker_open_seconds: int = 60
    stream_restart_on_failure: bool = False

    # ---------- Agent ----------
    # 关闭后回到「先固定检索、再生成」的老路径（少一次模型往返，但不具备
    # 自主决定是否检索的能力）。保留这个开关是为了出问题时能一键退回。
    agent_enabled: bool = True
    # 工具调用轮数上限。达到上限的那一轮强制不带工具，逼模型作答，
    # 避免模型反复检索、用户什么都拿不到。
    agent_max_steps: int = 3

    # ---------- 历史消息自动摘要（前情提要） ----------
    # 只保留最近 N 条消息原文；更早的消息压缩成摘要注入后续轮次。
    history_window_messages: int = 12
    # 摘要本身的最大长度与生成摘要时的输入上限（字符）
    history_summary_max_chars: int = 2000
    history_summary_input_max_chars: int = 12000
    # 摘要调用超时（秒）；超时/失败时跳过摘要，不阻塞对话。
    history_summary_timeout: float = 60.0

    # ---------- Qdrant (需求 8) ----------
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "bid_qa"
    qdrant_vector_size: int = 512
    qdrant_distance: str = "cosine"
    qdrant_timeout: int = 30
    # 是否让 httpx 读取系统代理（Windows 注册表 / 环境变量）。
    # 默认 False：本机开启了系统代理（127.0.0.1:10808），httpx 默认会走它，
    # 而该代理连不通 Qdrant Cloud，表现为 ConnectError；直连反而正常（实测）。
    # 若你的网络确实必须经代理，设为 true。
    http_trust_env: bool = False

    # ---------- 检索调参 ----------
    retrieval_prefetch_dense: int = 20
    retrieval_prefetch_sparse: int = 20
    retrieval_top_k: int = 10
    rerank_top_k: int = 5
    rerank_enabled: bool = True
    # 默认不做分数截断：sentence-transformers 对单标签 CrossEncoder 会套一层
    # activation，predict() 返回的是 (0,1) 而非原始 logit，网上流传的 logit 阈值
    # 在这里不适用。先观察真实分布再调。
    rerank_min_score: float = 0.0
    max_context_chars: int = 6000
    sparse_strict: bool = False
    # ---------- 检索结果缓存（query embedding → Qdrant 候选文档） ----------
    # 同一个查询向量重复出现时跳过 Qdrant query_points，精排仍按当前问题重算。
    retrieval_cache_enabled: bool = True
    retrieval_cache_maxsize: int = Field(default=128, ge=0)
    # 0 表示不按时间过期；默认 10 分钟，避免重新入库后长时间命中旧候选。
    retrieval_cache_ttl: float = Field(default=600.0, ge=0.0)

    # ---------- 嵌入模型 (需求 6) ----------
    embed_model_name: str = "BAAI/bge-small-zh-v1.5"
    rerank_model_name: str = "BAAI/bge-reranker-base"
    # bge-zh 系列要求 query 侧加指令前缀、passage 侧不加。
    # 索引与查询必须用同一个值，否则分数会无声退化——所以放在配置里而非散在代码中。
    embed_query_instruction: str = "为这个句子生成表示以用于检索相关文章："

    # ---------- HuggingFace / 本地推理 ----------
    hf_token: SecretStr | None = None
    hf_endpoint: str = "https://hf-mirror.com"
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_api_key: SecretStr | None = None
    # 这是 vLLM 服务端的文件系统路径，必须原样透传。
    vllm_model: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_api_key: SecretStr | None = None
    ollama_model: str = "deepseek-r1:8b"

    # ---------- 附件 OCR（本地 GLM-OCR） ----------
    # GLM-OCR 走 Ollama **原生** /api/generate（images 为原始 base64），
    # 与上面的 ollama_base_url（以 /v1 结尾，供文本 provider 使用）刻意分开。
    ollama_ocr_base_url: str = "http://localhost:11434"
    ollama_ocr_model: str = "glm-ocr:latest"
    # 冷启动（首次加载模型）本机实测可达 ~2 分钟，热调用 <1s；10 页 PDF 逐页串行。
    ollama_ocr_timeout: float = 300.0
    # 让模型在两次请求之间保持加载，避免每个新用户都重新付出冷加载时间。
    ollama_ocr_keep_alive: str = "30m"
    # 模型默认运行时上下文只有 4096，必须显式提高，否则长文档被截断。
    ollama_ocr_num_ctx: int = 16384
    ollama_ocr_num_predict: int = 8192
    # 本地 CPU 推理，串行执行，避免并发把内存打满。
    ollama_ocr_max_concurrency: int = 1

    # ---------- 附件上传 / 解析 ----------
    max_upload_bytes: int = 10 * 1024 * 1024
    # 单个附件的 OCR 文本上限（进入 prompt 前截断）
    max_attachment_chars: int = 12000
    # 追问时注入的「最近附件」文本上限
    max_prior_attachment_chars: int = 4000
    attachment_pdf_max_pages: int = 10
    attachment_docx_max_images: int = 5
    # 追问上下文中注入最近多少个带附件的用户消息
    attachment_recent_limit: int = 1
    uploads_dir_name: str = "uploads"
    uploads_retention_days: int = 7

    # ---------- API 服务 ----------
    api_host: str = "0.0.0.0"
    api_port: int = 8001
    enable_ingest_endpoint: bool = False
    ingest_token: SecretStr | None = None

    # ---------- 关系数据库：账号与对话历史 ----------
    # 显式给出连接串时优先使用（云端/容器部署常用整串连接串，也会覆盖 alembic 的目标库）。
    # 同时接受 DATABASE_URL 与 DATABASE_URL_OVERRIDE 两个环境变量名：
    # 前者是业界通用叫法，而字段名带上 _override 后 pydantic 默认只会认后者——
    # 只认后者的话，按惯例设了 DATABASE_URL 的人会以为覆盖生效了，实际却连到了 .env 里的库。
    database_url_override: str | None = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL", "DATABASE_URL_OVERRIDE"),
    )
    db_echo: bool = False
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # ---------- 认证 ----------
    # 必须显式配置。不给默认值：默认密钥等于把所有人的账号交出去，
    # 而随机生成的临时密钥会在进程重启后让所有 token 失效、多 worker 下还会互相冲突。
    jwt_secret: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7  # 7 天
    password_min_length: int = 8

    # ---------- 知识图谱：Neo4j（已实现，见 bidding_qa_chatbot/graph/） ----------
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: SecretStr | None = None
    neo4j_database: str = "BiddingRelations"
    neo4j_max_connection_lifetime: int = 3600
    neo4j_max_connection_pool_size: int = 50
    neo4j_connection_timeout: int = 60
    # 服务端事务超时（秒）。与 connection_timeout 是两件事：后者是建连/握手超时（60s），
    # 前者限制单次查询在数据库侧的执行时长。
    neo4j_query_timeout: float = 8.0
    # 从连接池取连接的最长等待时间。驱动默认 60s——在 SSE 流里等 60s 等于界面卡死。
    neo4j_connection_acquisition_timeout: float = 10.0
    # 单次查询返回的最大行数（服务层硬上限；工具参数 limit 不能超过它）
    neo4j_max_rows: int = 100

    # ---------- 第二阶段：仅配置与可达性探测，不实现业务逻辑 ----------
    postgres_user: str | None = None
    postgres_password: SecretStr | None = None
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str | None = None
    enable_neo4j: bool = False
    enable_postgres: bool = False

    # ---------- 联网搜索：Tavily（关键词）+ Exa MCP（语义） ----------
    tavily_api_key: SecretStr | None = None
    exa_api_key: SecretStr | None = None
    enable_web_search: bool = False
    # 工具参数 max_results 的硬上限（工具默认返回 5 条）
    web_search_max_results: int = 10
    # Tavily 请求超时（秒）
    web_search_timeout: float = 20.0
    # 进程内缓存（只缓存 Tavily 关键词搜索）：同一查询在 TTL 内直接复用
    web_search_cache_ttl: float = 600.0
    web_search_cache_maxsize: int = 128
    # Exa MCP：每次调用拉起一个 npx 子进程（首次需下载包），超时给足；
    # 并发子进程上限，防止多路对话同时拉起大量 node 进程。
    exa_mcp_timeout: float = 30.0
    exa_mcp_max_concurrency: int = 2

    # ---------- Langfuse 可观测性 ----------
    # 未配置 KEY 时整个追踪模块静默禁用，不影响问答主流程。
    langfuse_enabled: bool = True
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    #: 是否把 prompt / 回答 / 工具结果正文上报到 Langfuse；false = 只报长度与条数。
    langfuse_capture_content: bool = True
    #: 出站 HTTP 超时（秒）。
    langfuse_timeout: float = 5.0
    #: 按 trace 采样（0.0~1.0）。只影响 span 上报；用户反馈打分始终上报。
    langfuse_sample_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    #: 环境标签，便于同一项目内分流（dev / staging / prod）。
    langfuse_environment: str = "dev"
    #: 单个正文文本字段上报到 Langfuse 的最大字符数，防止超长附件把请求撑爆。
    langfuse_max_content_chars: int = 12000

    # ---------- 综合评测（Ragas） ----------
    evaluate_enabled: bool = False
    #: 判分模型必须与被测 provider 不同源，避免自评虚高。
    evaluate_judge_provider: Literal["zhipu", "deepseek"] = "zhipu"
    evaluate_judge_model: str = "glm-5.3-flash"
    evaluate_judge_max_tokens: int = 8192
    evaluate_judge_timeout: float = 180.0
    #: 评测结果历史列表最多返回几条（只影响展示，不删文件）。
    evaluate_history_limit: int = 20
    #: 在线评测对**每个用户**最多取多少组最近的真实问答；总用例数为各用户之和。
    evaluate_online_limit: int = 10
    #: ragas 响应磁盘缓存目录；相对路径按项目根解析，空字符串关闭。
    evaluate_ragas_cache_dir: str = ".cache/ragas"
    evaluate_results_dir_name: str = "evaluations"
    evaluate_cases_filename: str = "evaluate_cases.json"

    # ---------- 运行时 Skills ----------
    # 项目根目录 skills/<name>/SKILL.md；只有仓库维护的 Skill 才是可信指令。
    skills_enabled: bool = True
    skills_dir_name: str = "skills"
    skill_max_instructions_chars: int = 12000
    skill_max_resource_bytes: int = 256 * 1024
    skill_catalog_max_chars: int = 4000

    # ---------- 路径 ----------
    data_dir: Path = Field(default=ROOT_DIR / "data")
    extracted_dir_name: str = "extracted"

    @model_validator(mode="after")
    def _export_hf_endpoint(self) -> Settings:
        """把 HF_ENDPOINT 写回 os.environ。

        子进程（如 `huggingface-cli`）与部分库只认环境变量，不认 Settings 对象。
        本机直连 huggingface.co 会超时，因此这一步是模型能否下载的前提。
        """
        if self.hf_endpoint and not os.environ.get("HF_ENDPOINT"):
            os.environ["HF_ENDPOINT"] = self.hf_endpoint
        if self.hf_token is not None and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = self.hf_token.get_secret_value()
        return self

    # ---------- 派生属性 ----------
    @property
    def database_url(self) -> str:
        """异步驱动连接串（psycopg3 的 async 模式）。

        密码必须做 URL 编码：随机密码里出现 `@` `/` `:` 等字符时，
        不编码会把连接串解析成完全不同的主机/端口——而且报错信息通常
        不会指向真正的原因。
        """
        if self.database_url_override:
            return self.database_url_override

        from urllib.parse import quote_plus

        password = self.postgres_password
        raw = password.get_secret_value() if password else ""
        user = quote_plus(self.postgres_user or "")
        return (
            f"postgresql+psycopg://{user}:{quote_plus(raw)}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db or ''}"
        )

    @property
    def langfuse_configured(self) -> bool:
        """Langfuse 是否具备启用条件。

        缺任一 KEY 都视为未配置：追踪是增强项，不能因为少填一个密钥就让
        启动失败或问答不可用。`LANGFUSE_ENABLED=false` 可显式关闭而不必删 KEY。
        """
        return (
            self.langfuse_enabled
            and self.langfuse_public_key is not None
            and bool(self.langfuse_public_key.get_secret_value().strip())
            and self.langfuse_secret_key is not None
            and bool(self.langfuse_secret_key.get_secret_value().strip())
        )

    @property
    def skills_dir(self) -> Path:
        return ROOT_DIR / self.skills_dir_name

    @property
    def evaluate_judge_configured(self) -> bool:
        key = (
            self.zhipu_api_key if self.evaluate_judge_provider == "zhipu" else self.deepseek_api_key
        )
        return key is not None and bool(key.get_secret_value().strip())

    @property
    def evaluate_cases_path(self) -> Path:
        return self.data_dir / "processed" / self.evaluate_cases_filename

    @property
    def evaluations_dir(self) -> Path:
        return self.data_dir / self.evaluate_results_dir_name

    @property
    def evaluate_ragas_cache_path(self) -> Path:
        path = Path(self.evaluate_ragas_cache_dir)
        return path if path.is_absolute() else ROOT_DIR / path

    @property
    def extracted_dir(self) -> Path:
        return self.data_dir / self.extracted_dir_name

    @property
    def uploads_dir(self) -> Path:
        """用户上传附件的根目录（data/ 已在 .gitignore 中，且不对外静态服务）。"""
        return self.data_dir / self.uploads_dir_name

    @property
    def images_dir(self) -> Path:
        return self.extracted_dir / "images"

    @property
    def corpus_cache_path(self) -> Path:
        return self.extracted_dir / "corpus.jsonl"

    @property
    def vision_cache_path(self) -> Path:
        return self.extracted_dir / "vision_cache.json"

    @property
    def fallback_chain(self) -> list[str]:
        """主 provider 置顶，其余按配置顺序跟随，去重且保持稳定。"""
        others = [p.strip() for p in self.llm_fallback_chain.split(",") if p.strip()]
        chain = [self.llm_provider] + [p for p in others if p != self.llm_provider]
        seen: set[str] = set()
        return [p for p in chain if not (p in seen or seen.add(p))]

    def model_for(self, provider: str, mode: str) -> str:
        """按 provider + 模式取模型名。

        注意 `DEEPSEEK_MODEL` 与 `DEEPSEEK_THINKING_MODEL` 当前都是 `deepseek-flash`，
        这是有意为之：同一个模型，靠请求参数切换思考模式，而不是换模型名。
        保留两个 key 是为了将来真拆成两个模型时改配置即可。
        """
        thinking = mode == "thinking"
        if provider == "deepseek":
            return self.deepseek_thinking_model if thinking else self.deepseek_model
        if provider == "zhipu":
            return self.zhipu_thinking_model if thinking else self.zhipu_model
        if provider == "vllm":
            return self.vllm_model
        if provider == "ollama":
            return self.ollama_model
        raise ValueError(f"未知 provider: {provider}")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def validate_runtime(settings: Settings) -> list[str]:
    """返回配置问题列表（空列表代表通过）。

    一次性汇总所有问题而非抛第一个异常——启动时把缺什么、错什么一次说清。
    """
    problems: list[str] = []
    if not settings.qdrant_url:
        problems.append("QDRANT_URL 未配置")
    if settings.qdrant_api_key is None:
        problems.append("QDRANT_API_KEY 未配置")
    if settings.qdrant_distance.lower() not in {"cosine", "dot", "euclid", "manhattan"}:
        problems.append(f"QDRANT_DISTANCE 取值非法: {settings.qdrant_distance}")
    if settings.jwt_secret is None:
        problems.append(
            "JWT_SECRET 未配置（登录与账号功能不可用）。生成一个："
            'python -c "import secrets;print(secrets.token_urlsafe(48))"'
        )
    if settings.qdrant_vector_size != 512:
        problems.append(
            f"QDRANT_VECTOR_SIZE={settings.qdrant_vector_size}，"
            f"但 {settings.embed_model_name} 输出 512 维，两者必须一致"
        )
    for provider in settings.fallback_chain:
        if provider == "deepseek" and settings.deepseek_api_key is None:
            problems.append("DEEPSEEK_API_KEY 未配置")
        if provider == "zhipu" and settings.zhipu_api_key is None:
            problems.append("ZHIPU_API_KEY 未配置")
    if settings.enable_neo4j and settings.neo4j_password is None:
        problems.append("ENABLE_NEO4J=true 但 NEO4J_PASSWORD 未配置（知识图谱查询不可用）")
    if settings.enable_web_search:
        if settings.tavily_api_key is None:
            problems.append("ENABLE_WEB_SEARCH=true 但 TAVILY_API_KEY 未配置（关键词联网不可用）")
        if settings.exa_api_key is None:
            problems.append("ENABLE_WEB_SEARCH=true 但 EXA_API_KEY 未配置（语义联网不可用）")
    if settings.evaluate_enabled and not settings.evaluate_judge_configured:
        problems.append(
            f"EVALUATE_ENABLED=true 但判分模型 {settings.evaluate_judge_provider} 的密钥未配置"
            "（Ragas 评测不可用）"
        )
    return problems
