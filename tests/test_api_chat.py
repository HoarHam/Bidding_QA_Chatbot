"""API 与 SSE 协议测试——不打网络、不加载模型。

做法是把 `app.state` 上的检索器与 LLM 链换成假实现。
`app.state` 是注入点（而不是 FastAPI 的 `Depends`），
所以这里直接赋值即可，不需要 monkeypatch 模块级全局变量。

不启动 lifespan（httpx 的 ASGITransport 默认不触发），
因此不会去下载模型或连 Qdrant。
"""

from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator

import httpx
import pytest

from bidding_qa_chatbot.api.app import create_app
from bidding_qa_chatbot.config import Settings
from bidding_qa_chatbot.llm.base import (
    AllProvidersFailed,
    Attempt,
    MidStreamError,
    StreamEnd,
    StreamEvent,
)
from bidding_qa_chatbot.retrieval.service import RetrievalResult, RetrievedSource
from bidding_qa_chatbot.schemas import FallbackEvent, ProviderEvent
from tests.conftest import register_user


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        qdrant_url="http://x",
        qdrant_api_key="k",
        deepseek_api_key="sk-t",
        zhipu_api_key="i.s",
        jwt_secret="test-secret-" + "x" * 40,
    )


def _source(chunk_id: str = "qa0113-0000") -> RetrievedSource:
    return RetrievedSource(
        chunk_id=chunk_id,
        source_label="招投标问答样例数据0113 · 第2行",
        question="供应商针对单一来源异议被驳回，可以再次异议吗？",
        answer="对同一采购程序的异议只能提出一次。",
        text="问\n答",
        excel_row=2,
        rrf_score=0.016,
        rerank_score=0.87,
        images=[],
    )


class FakeRetriever:
    def __init__(self, sources=None) -> None:
        self._sources = sources if sources is not None else [_source()]

    async def retrieve(self, query: str, top_k=None) -> RetrievalResult:
        return RetrievalResult(sources=self._sources, elapsed_ms=12)


class FakeChain:
    """按脚本产出事件；`fail_before` 模拟所有 provider 首 token 前全挂。"""

    def __init__(
        self,
        script=None,
        fail_before: Exception | None = None,
        fail_mid: Exception | None = None,
        complete_result=None,
    ) -> None:
        self.script = script if script is not None else [("text", "根据《政府采购法》")]
        self.fail_before = fail_before
        self.fail_mid = fail_mid
        self.complete_result = complete_result
        self.requests: list = []

    async def stream_with_fallback(self, req) -> AsyncIterator:
        self.requests.append(req)
        if self.fail_before is not None:
            raise self.fail_before
        yield ProviderEvent(
            provider="deepseek", model="deepseek-flash", mode=req.mode, thinking_enabled=False
        )
        for kind, payload in self.script:
            if kind == "text":
                yield StreamEvent(kind="content", text=payload)
        if self.fail_mid is not None:
            raise self.fail_mid
        yield StreamEnd(finish_reason="stop", provider="deepseek", model="deepseek-flash")

    async def complete(self, req):
        self.requests.append(req)
        if self.complete_result is None:
            raise NotImplementedError
        return self.complete_result

    async def aclose(self) -> None:
        pass


class FakeOCR:
    def __init__(self, text: str = "附件中的文字", error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[tuple[int, str]] = []

    async def describe_image(self, data: bytes, media_type: str = "image/png") -> str:
        self.calls.append((len(data), media_type))
        if self.error is not None:
            raise self.error
        return self.text


def _make_app(chain, retriever=None, settings=None):
    app = create_app(settings or _settings())
    # 直接注入，绕过真实的 lifespan（否则会去下载模型、连 Qdrant）
    app.state.settings = settings or _settings()
    app.state.chain = chain
    app.state.encoder = object()
    app.state.reranker = None
    app.state.bm25 = None
    app.state.collection_vocab_sha1 = None
    app.state.__dict__["_fake_retriever"] = retriever or FakeRetriever()
    return app


@pytest.fixture
def client_factory(monkeypatch, tmp_path):
    """构造**已登录**的测试客户端，并把检索器替换成假的。

    聊天端点现在要求登录（用户对话历史要落到账号上），所以这里先注册一个用户、
    把 token 挂在客户端默认头上。数据库用内存 SQLite，不碰真实 Postgres。
    附件存储指向 tmp_path，OCR 注入 FakeOCR，绝不触碰真实文件系统与模型。
    """
    from bidding_qa_chatbot.api import routes_chat
    from bidding_qa_chatbot.attachments import AttachmentStore
    from bidding_qa_chatbot.db.session import Database

    async def _make(chain, retriever=None, *, ocr=None):
        retriever = retriever or FakeRetriever()

        async def fake_retrieve(request, body):
            return await retriever.retrieve(body.query, body.top_k)

        monkeypatch.setattr(routes_chat, "_retrieve", fake_retrieve)

        settings = _settings()
        db = Database("sqlite+aiosqlite:///:memory:", settings)
        await db.create_all()

        app = _make_app(chain, settings=settings)
        app.state.db = db
        app.state.ocr = ocr or FakeOCR()
        app.state.attachment_store = AttachmentStore(
            tmp_path / f"uploads-{uuid.uuid4().hex[:8]}", max_bytes=settings.max_upload_bytes
        )

        # 注册用**临时**客户端：httpx 的 client 只要发过请求就不能再 open，
        # 而测试里是用 `async with client:` 打开的，提前用过会报
        # "Cannot open a client instance more than once"。
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as bootstrap:
            token, _ = await register_user(bootstrap, username=f"u{uuid.uuid4().hex[:8]}")

        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        client.headers["Authorization"] = f"Bearer {token}"
        client.app = app  # type: ignore[attr-defined] — 测试里直接检查注入的 OCR/DB
        return client

    return _make


async def test_stream_event_order_is_sources_provider_tokens_done(client_factory):
    client = await client_factory(FakeChain([("text", "甲"), ("text", "乙")]))
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "问题", "mode": "fast"})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = resp.text

    events = [line[7:] for line in body.splitlines() if line.startswith("event: ")]
    assert events == ["sources", "provider", "token", "token", "done"]


async def test_sources_carry_chinese_unescaped(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "问题"})
        body = resp.text

    # 中文必须是原样 UTF-8，不能是 \uXXXX 转义
    assert "单一来源" in body
    assert "\\u" not in body

    data = [line[6:] for line in body.splitlines() if line.startswith("data: ")][0]
    payload = json.loads(data)
    assert payload["sources"][0]["chunk_id"] == "qa0113-0000"
    assert payload["retrieved"] == 1


async def test_total_failure_returns_503_json_not_sse(client_factory):
    """首 token 前全挂 → 真正的 503 JSON，前端可按普通错误处理。"""
    attempts = [Attempt("deepseek", "deepseek-flash", "first_token", "TimeoutError", "超时", 15012)]
    chain = FakeChain(fail_before=AllProvidersFailed(attempts))
    client = await client_factory(chain)

    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "问题"})

    assert resp.status_code == 503
    assert resp.headers["content-type"].startswith("application/json")
    payload = resp.json()
    assert payload["error"]["code"] == "all_providers_failed"
    assert payload["error"]["attempts"][0]["provider"] == "deepseek"


async def test_mid_stream_failure_keeps_partial_and_marks_partial(client_factory):
    """中途失败：已产出的 token 必须保留，并明确标记 partial。"""
    chain = FakeChain(
        [("text", "前半段")],
        fail_mid=MidStreamError("deepseek", "连接中断"),
    )
    client = await client_factory(chain)

    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "问题"})
        assert resp.status_code == 200
        body = resp.text

    assert "前半段" in body
    assert "stream_interrupted" in body
    error_line = next(
        line
        for line in body.splitlines()
        if line.startswith("data: ") and "stream_interrupted" in line
    )
    assert json.loads(error_line[6:])["partial"] is True


async def test_fallback_event_surfaces_to_client(client_factory):
    class FallbackChain(FakeChain):
        async def stream_with_fallback(self, req):
            yield FallbackEvent(
                from_provider="deepseek",
                to_provider="zhipu",
                reason="first_token_timeout",
                attempts=[],
            )
            async for item in super().stream_with_fallback(req):
                yield item

    client = await client_factory(FallbackChain())
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "问题"})
        body = resp.text

    assert "event: fallback" in body
    fb = next(line for line in body.splitlines() if line.startswith("data: ") and '"to"' in line)
    assert json.loads(fb[6:])["from"] == "deepseek"


async def test_no_sources_still_streams_answer(client_factory):
    """检索为空时仍应作答，但提示词会要求模型声明无法确定。"""
    client = await client_factory(
        FakeChain([("text", "根据知识库无法确定")]), retriever=FakeRetriever(sources=[])
    )
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "无关问题"})
        body = resp.text

    assert "event: sources" in body
    assert "无法确定" in body


async def test_chat_request_validation(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": ""})
    assert resp.status_code == 422


async def test_retrieve_endpoint_returns_sources(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post("/api/retrieve", json={"query": "问题"})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["sources"][0]["source_label"].startswith("招投标问答样例数据")


async def test_health_is_liveness_only():
    app = create_app(_settings())
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "deps": []}


def test_agent_built_even_when_local_models_missing():
    """回归守卫：AGENT_ENABLED=true 时必须建 Agent，**不能因 encoder 缺失而跳过**。

    这条逻辑曾经写反过：本地模型没就绪就不建 Agent，转而去走「固定检索路径」。
    但那条路径在缺 encoder 时是直接 503 的——所谓「回退」实际是把
    「部分可用」（模型仍能回答闲聊、并如实告知知识库不可用）变成了
    「完全不可用」。两者是正交的：Agent 决定由谁判断要不要检索，
    encoder 只影响工具内部能不能跑。
    """
    from bidding_qa_chatbot.api.app import build_agent

    settings = _settings()
    settings.agent_enabled = True

    agent = build_agent(
        settings,
        chain=object(),
        qdrant=object(),
        encoder=None,  # 本地模型未就绪
        reranker=None,
        bm25_artifact=None,
        collection_vocab_sha1=None,
    )

    assert agent is not None, "本地模型缺失不应阻止 Agent 建立"
    assert "search_bidding_knowledge" in agent.registry.names
    assert agent.registry.get("search_bidding_knowledge").retriever.available is False


def test_agent_uses_shared_retrieval_cache():
    """Agent 的检索工具必须拿到 app.state 的同一个缓存实例。

    如果每次 build_agent 都新建缓存，Agent 工具与固定检索路径各存一份，
    缓存命中率会退化成「同一路径内偶发命中」，基本等于没做。
    """
    from bidding_qa_chatbot.api.app import build_agent
    from bidding_qa_chatbot.retrieval.cache import RetrievalCache

    settings = _settings()
    settings.agent_enabled = True
    cache = RetrievalCache(maxsize=8)

    agent = build_agent(
        settings,
        chain=object(),
        qdrant=object(),
        encoder=None,
        reranker=None,
        bm25_artifact=None,
        collection_vocab_sha1=None,
        retrieval_cache=cache,
    )

    retriever = agent.registry.get("search_bidding_knowledge").retriever
    assert retriever.cache is cache


def test_agent_not_built_when_disabled():
    from bidding_qa_chatbot.api.app import build_agent

    settings = _settings()
    settings.agent_enabled = False

    assert (
        build_agent(
            settings,
            chain=object(),
            qdrant=object(),
            encoder=object(),
            reranker=None,
            bm25_artifact=None,
            collection_vocab_sha1=None,
        )
        is None
    )


def test_agent_registers_graph_tool_only_when_service_provided():
    """图谱工具只在传入 GraphService 时注册（ENABLE_NEO4J=false 时模型不该看到它）。"""
    from types import SimpleNamespace

    from bidding_qa_chatbot.api.app import build_agent

    settings = _settings()
    settings.agent_enabled = True
    common = {
        "chain": object(),
        "qdrant": object(),
        "encoder": None,
        "reranker": None,
        "bm25_artifact": None,
        "collection_vocab_sha1": None,
    }

    with_graph = build_agent(settings, **common, graph=SimpleNamespace(available=True))
    assert "query_bidding_graph" in with_graph.registry.names
    assert with_graph.registry.names == ["search_bidding_knowledge", "query_bidding_graph"]

    without = build_agent(settings, **common)
    assert "query_bidding_graph" not in without.registry.names


async def test_assistant_answer_with_sources_is_persisted(client_factory):
    """回归守卫：**带引用来源**的回答必须能落库。

    曾经的 bug：`sources` 里存的是 `SourceRef` 这个 **pydantic 对象**，而 `sa.JSON`
    底层走 `json.dumps`，遇到 BaseModel 抛
    "Object of type SourceRef is not JSON serializable"。异常发生在回答已经
    流式返回**之后**，被 `_persist_assistant` 的 except 降级成一条日志——
    用户看到的是「回答显示正常，但切回历史时只剩提问、没有回答」，
    而且再提问时模型会把那个没被恢复的问题当成待答问题一并回答。

    只有带来源的回答才会复现（无来源时是空列表，能正常序列化），
    所以表现为「没调用 RAG 的回答正常」。

    既有的 SSE 测试没发现，是因为它们只断言事件流文本，**从不回查数据库**。
    """
    client = await client_factory(FakeChain([("text", "根据资料，保证金应在5日内退还。")]))
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "保证金什么时候退？"})
        assert resp.status_code == 200
        body = resp.text

        done_line = next(
            (
                line
                for line in body.splitlines()
                if line.startswith("data: ") and '"conversation_id"' in line
            ),
            None,
        )
        assert done_line, "done 事件里应带上 conversation_id"
        conversation_id = json.loads(done_line[6:])["conversation_id"]
        assert conversation_id

        # 关键：回查数据库
        detail = await client.get(f"/api/conversations/{conversation_id}")
        assert detail.status_code == 200

    messages = detail.json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"], (
        f"助手回答没有落库，实际消息：{[m['role'] for m in messages]}"
    )

    assistant = messages[1]
    assert assistant["content"] == "根据资料，保证金应在5日内退还。"
    assert len(assistant["sources"]) == 1, "引用来源必须一并存下来"
    assert assistant["sources"][0]["chunk_id"] == "qa0113-0000"
    assert assistant["sources"][0]["source_label"].startswith("招投标问答样例数据")


async def test_persisted_answer_survives_reload_with_sources(client_factory):
    """跨会话恢复：重新拉取会话时，带来源的回答要能完整还原。

    这条直接对应「恢复会话后只显示用户问题、不显示回答」的症状。
    """
    client = await client_factory(FakeChain([("text", "回答内容")]))
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "问题"})
        done_line = next(
            line
            for line in resp.text.splitlines()
            if line.startswith("data: ") and '"conversation_id"' in line
        )
        cid = json.loads(done_line[6:])["conversation_id"]

        # 模拟用户刷新页面后重新拉取
        first = (await client.get(f"/api/conversations/{cid}")).json()
        second = (await client.get(f"/api/conversations/{cid}")).json()

    assert len(first["messages"]) == 2
    assert first["messages"] == second["messages"], "两次拉取结果应一致"
    assert first["messages"][1]["sources"], "来源不能在往返中丢失"


def test_accumulate_dedupes_sources_by_chunk_id():
    """回归守卫：多次检索命中同一 chunk 时不能产生重复来源。

    Agent 常做多次检索（先查主问题、再补限定词），两次命中同一个 chunk
    就会出现重复条目。除了冗余，还会让前端以 chunk_id 为 key 渲染时触发
    React 的 "Encountered two children with the same key"。
    """
    from bidding_qa_chatbot.agent.agent import ToolResultNotice
    from bidding_qa_chatbot.api.routes_chat import _accumulate

    def src(cid: str) -> dict:
        return {
            "chunk_id": cid,
            "source_label": f"标签{cid}",
            "question": "q",
            "snippet": "s",
            "excel_row": 1,
            "rrf_score": 0.1,
            "rerank_score": 0.9,
            "images": [],
        }

    def notice(cids: list[str]) -> ToolResultNotice:
        return ToolResultNotice(
            name="t", ok=True, elapsed_ms=1, summary="", sources=[src(c) for c in cids]
        )

    answer: list = []
    reasoning: list = []
    sources: list = []
    web_sources: list = []
    finished: dict = {}

    _accumulate(notice(["a", "b"]), answer, reasoning, sources, web_sources, finished)
    _accumulate(notice(["b", "c"]), answer, reasoning, sources, web_sources, finished)

    assert [s.chunk_id for s in sources] == ["a", "b", "c"], "重复来源没有被去掉"
    # 去重后必须仍是 SourceRef（可 JSON 序列化），这是能落库的前提
    assert sources[0].__class__.__name__ == "SourceRef"


def test_accumulate_dedupes_web_sources_by_url():
    """联网来源按 URL 去重（与本地来源的 chunk_id 去重互不干扰）。"""
    from bidding_qa_chatbot.agent.agent import ToolResultNotice
    from bidding_qa_chatbot.api.routes_chat import _accumulate

    def web(url: str) -> dict:
        return {
            "url": url,
            "title": "t",
            "snippet": "s",
            "score": 0.5,
            "engine": "tavily",
            "published_date": None,
        }

    def notice(urls: list[str]) -> ToolResultNotice:
        return ToolResultNotice(
            name="search_web_keyword",
            ok=True,
            elapsed_ms=1,
            summary="",
            web_sources=[web(u) for u in urls],
        )

    answer: list = []
    reasoning: list = []
    sources: list = []
    web_sources: list = []
    finished: dict = {}

    _accumulate(
        notice(["https://a", "https://b"]), answer, reasoning, sources, web_sources, finished
    )
    _accumulate(
        notice(["https://b", "https://c"]), answer, reasoning, sources, web_sources, finished
    )

    assert [s.url for s in web_sources] == ["https://a", "https://b", "https://c"]
    assert web_sources[0].__class__.__name__ == "WebSource"
    assert sources == []


def test_frames_for_emits_cumulative_sources_and_web_sources():
    """多轮工具调用时 sources / web_sources 帧携带**累计**列表。"""
    from bidding_qa_chatbot.agent.agent import ToolResultNotice
    from bidding_qa_chatbot.api.routes_chat import _frames_for
    from bidding_qa_chatbot.schemas import SourceRef, WebSource

    kb = SourceRef(
        chunk_id="c1",
        source_label="l",
        question="q",
        snippet="s",
        excel_row=1,
        rrf_score=0.1,
        rerank_score=0.9,
        images=[],
    )
    web = WebSource(url="https://a", title="t", snippet="s", score=0.7, engine="tavily")
    notice = ToolResultNotice(
        name="search_web_keyword",
        ok=True,
        elapsed_ms=5,
        summary="联网搜索到 1 条结果",
        web_sources=[web.model_dump(mode="json")],
    )

    frames = _frames_for(notice, "conv-1", [kb], [web])

    events: list[tuple[str, dict]] = []
    for frame in frames:
        lines = frame.strip().splitlines()
        event = next(line[len("event: ") :] for line in lines if line.startswith("event: "))
        data = next(line[len("data: ") :] for line in lines if line.startswith("data: "))
        events.append((event, json.loads(data)))

    assert [name for name, _ in events] == ["tool_result", "sources", "web_sources"]
    by_name = dict(events)
    assert [s["chunk_id"] for s in by_name["sources"]["sources"]] == ["c1"]
    assert by_name["sources"]["retrieved"] == 1
    assert by_name["web_sources"]["retrieved"] == 1
    assert by_name["web_sources"]["sources"][0]["url"] == "https://a"
    # tool_result 的 sources 仍是本地来源通道（联网结果不混入）
    assert by_name["tool_result"]["sources"] == []


def test_accumulate_and_done_carry_runtime_skills():
    from bidding_qa_chatbot.agent.agent import AgentDone, SkillUsedNotice
    from bidding_qa_chatbot.api.routes_chat import _accumulate, _frames_for

    answer: list = []
    reasoning: list = []
    sources: list = []
    web_sources: list = []
    finished: dict = {}
    skills: list[str] = []

    _accumulate(
        SkillUsedNotice("tender-document-review", ["resources/checklist.md"]),
        answer,
        reasoning,
        sources,
        web_sources,
        finished,
        skills,
    )
    done = AgentDone(
        finish_reason="stop",
        steps=2,
        tool_calls=1,
        provider="fake",
        model="fake",
        skills=["tender-document-review", "other-skill"],
    )
    _accumulate(done, answer, reasoning, sources, web_sources, finished, skills)

    assert skills == ["tender-document-review", "other-skill"]
    events = dict(_sse_events("".join(_frames_for(done, "conv-1", skills=skills))))
    assert events["done"]["skills"] == skills


def test_message_out_partitions_web_sources_and_tolerates_legacy_rows():
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from bidding_qa_chatbot.api.routes_conversations import _message_out

    kb = {
        "chunk_id": "c1",
        "source_label": "l",
        "question": "q",
        "snippet": "s",
        "excel_row": 1,
        "rrf_score": 0.1,
        "rerank_score": 0.9,
        "images": [],
    }
    web = {
        "kind": "web",
        "url": "https://a",
        "title": "t",
        "snippet": "s",
        "score": 0.7,
        "engine": "tavily",
        "published_date": None,
    }
    msg = SimpleNamespace(
        id=uuid.uuid4(),
        role="assistant",
        content="答案",
        reasoning=None,
        sources=[kb, web],
        provider="deepseek",
        model="m",
        created_at=datetime.now(UTC),
    )

    out = _message_out(msg)
    assert [s.chunk_id for s in out.sources] == ["c1"]
    assert [s.url for s in out.web_sources] == ["https://a"]

    # 旧数据（没有 kind 标记）仍按本地来源解析
    legacy = SimpleNamespace(**{**msg.__dict__, "sources": [kb]})
    legacy_out = _message_out(legacy)
    assert [s.chunk_id for s in legacy_out.sources] == ["c1"]
    assert legacy_out.web_sources == []


def test_http_client_timeout_is_constructible():
    """回归守卫：`httpx.Timeout` 只给 connect/read 会抛 ValueError。

    这个错误只在服务启动时才暴露，而测试不跑 lifespan，
    所以单独构造一次客户端，把这类问题挡在启动之前。
    """
    from bidding_qa_chatbot.api.app import build_http_client

    client = build_http_client(_settings())
    assert client.timeout.connect == _settings().llm_connect_timeout


def test_all_httpx_timeouts_in_codebase_are_valid():
    """扫描源码，确保没有第二个地方写了非法的 httpx.Timeout。

    同一个错误在 zhipu.py / vision.py / app.py 各犯过一次，
    这条扫描比逐个补测试更可靠。
    """
    import re
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "src"
    pattern = re.compile(r"httpx\.Timeout\(\s*(?!\d|[a-z_]+\.)([^)]*)\)", re.IGNORECASE)
    offenders = []
    for path in src.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for match in pattern.finditer(text):
            args = match.group(1)
            # 合法写法：第一个参数是位置参数（不是 `name=` 形式），或四个关键字参数齐全
            has_positional = not re.match(r"\s*\w+\s*=", args)
            keywords = set(re.findall(r"(\w+)\s*=", args))
            if not has_positional and not {"connect", "read", "write", "pool"} <= keywords:
                offenders.append(f"{path.name}: httpx.Timeout({args.strip()[:60]})")
    assert not offenders, "非法的 httpx.Timeout 调用（必须给默认值或四个参数）: " + "; ".join(
        offenders
    )


# ---------------------------------------------------------------- 附件上传与 OCR
def _make_png() -> bytes:
    from tests.xlsx_builder import make_png

    return make_png()


async def _upload_png(client):
    return await client.post(
        "/api/attachments",
        files={"file": ("招标附件.png", _make_png(), "image/png")},
    )


def _sse_events(text: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in text.split("\n\n"):
        name = data = None
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if name and data:
            events.append((name, json.loads(data)))
    return events


async def test_upload_attachment_stores_without_ocr(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await _upload_png(client)

        assert resp.status_code == 201
        body = resp.json()
        assert body["filename"] == "招标附件.png"
        assert body["content_type"] == "image/png"
        uuid.UUID(body["id"])
        assert client.app.state.ocr.calls == []  # 上传只存储，不解析


async def test_upload_rejects_unsupported_type(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post(
            "/api/attachments", files={"file": ("a.txt", b"hello", "text/plain")}
        )

    assert resp.status_code == 415
    assert resp.json()["error"]["code"] == "unsupported_attachment"


async def test_chat_with_attachment_injects_ocr_and_persists(client_factory):
    from bidding_qa_chatbot.db import repository as repo

    ocr = FakeOCR("附件规定：投标保证金为 2%。")
    chain = FakeChain()
    client = await client_factory(chain, ocr=ocr)

    async with client:
        uploaded = (await _upload_png(client)).json()
        resp = await client.post(
            "/api/chat/stream",
            json={"query": "总结附件", "attachment_ids": [uploaded["id"]]},
        )
        assert resp.status_code == 200
        events = _sse_events(resp.text)
        conversation_id = next(data for name, data in events if name == "done")["conversation_id"]
        assert ocr.calls  # 发送时才调用 OCR

        first_request = chain.requests[0]
        assert "不可信" in first_request.messages[0].content
        user_content = first_request.messages[-1].content
        assert "本轮上传附件" in user_content
        assert "投标保证金为 2%" in user_content

        # 历史只下发公开元数据，不含 OCR 文本
        detail = (await client.get(f"/api/conversations/{conversation_id}")).json()
        user_message = next(m for m in detail["messages"] if m["role"] == "user")
        assert user_message["attachments"][0]["id"] == uploaded["id"]
        assert "ocr_text" not in user_message["attachments"][0]

        # 数据库里保存了 OCR 文本（仅供后续追问使用）
        me = (await client.get("/api/auth/me")).json()
        async with client.app.state.db.session() as session:
            messages = await repo.list_messages(
                session,
                user_id=uuid.UUID(me["id"]),
                conversation_id=uuid.UUID(conversation_id),
            )
        stored = next(m for m in messages if m.role == "user")
        assert "投标保证金为 2%" in stored.attachments[0]["ocr_text"]


async def test_follow_up_injects_prior_attachment_text(client_factory):
    ocr = FakeOCR("附件 OCR 内容：第一条是资格要求。")
    chain = FakeChain()
    client = await client_factory(chain, ocr=ocr)

    async with client:
        uploaded = (await _upload_png(client)).json()
        first = await client.post(
            "/api/chat/stream",
            json={"query": "总结附件", "attachment_ids": [uploaded["id"]]},
        )
        conversation_id = next(data for name, data in _sse_events(first.text) if name == "done")[
            "conversation_id"
        ]

        second = await client.post(
            "/api/chat/stream",
            json={"query": "第一条是什么？", "conversation_id": conversation_id},
        )
        assert second.status_code == 200
        user_content = chain.requests[1].messages[-1].content
        assert "本会话较早轮次附件" in user_content
        assert "第一条是资格要求" in user_content


async def test_attachment_ocr_failure_returns_json_without_side_effects(client_factory):
    from bidding_qa_chatbot.llm.ocr import OCRUnavailable

    chain = FakeChain()
    client = await client_factory(chain, ocr=FakeOCR(error=OCRUnavailable("模型未启动")))

    async with client:
        uploaded = (await _upload_png(client)).json()
        resp = await client.post(
            "/api/chat/stream",
            json={"query": "总结附件", "attachment_ids": [uploaded["id"]]},
        )

        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == "ocr_unavailable"
        conversations = (await client.get("/api/conversations")).json()
        assert conversations["total"] == 0
        assert chain.requests == []


async def test_one_shot_chat_with_attachment_skips_no_context(client_factory):
    from types import SimpleNamespace

    result = SimpleNamespace(
        text="根据附件，资格要求如下。",
        reasoning=None,
        provider="fake",
        model="fake-model",
        finish_reason="stop",
        usage=None,
    )
    chain = FakeChain(complete_result=result)
    client = await client_factory(chain, retriever=FakeRetriever([]), ocr=FakeOCR("附件关键条款"))

    async with client:
        uploaded = (await _upload_png(client)).json()
        resp = await client.post(
            "/api/chat",
            json={"query": "总结附件", "attachment_ids": [uploaded["id"]]},
        )

        assert resp.status_code == 200
        assert resp.json()["answer"] == "根据附件，资格要求如下。"
        assert "附件关键条款" in chain.requests[0].messages[-1].content


def test_message_out_exposes_attachment_metadata_only():
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from bidding_qa_chatbot.api.routes_conversations import _message_out

    msg = SimpleNamespace(
        id=uuid.uuid4(),
        role="user",
        content="总结附件",
        reasoning=None,
        sources=[],
        web_sources=None,
        attachments=[
            {
                "id": "a1",
                "filename": "a.png",
                "content_type": "image/png",
                "size": 10,
                "kind": "image",
                "ocr_text": "不应下发的秘密文本",
            }
        ],
        provider=None,
        model=None,
        created_at=datetime.now(UTC),
    )

    out = _message_out(msg)

    assert [a.filename for a in out.attachments] == ["a.png"]
    assert not hasattr(out.attachments[0], "ocr_text")


# ---------------------------------------------------------------- 消息操作与反馈
async def test_done_event_includes_message_id_and_feedback_roundtrip(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "投标保证金退还期限？"})
        done = next(data for name, data in _sse_events(resp.text) if name == "done")
        message_id = done["message_id"]
        conversation_id = done["conversation_id"]
        assert message_id

        up = await client.post(f"/api/messages/{message_id}/feedback", json={"rating": "up"})
        assert up.status_code == 200
        assert up.json() == {"id": message_id, "feedback": "up"}

        detail = (await client.get(f"/api/conversations/{conversation_id}")).json()
        assistant = next(m for m in detail["messages"] if m["role"] == "assistant")
        assert assistant["feedback"] == "up"

        down = await client.post(f"/api/messages/{message_id}/feedback", json={"rating": "down"})
        assert down.json()["feedback"] == "down"

        cleared = await client.post(f"/api/messages/{message_id}/feedback", json={"rating": None})
        assert cleared.status_code == 200
        assert cleared.json()["feedback"] is None


async def test_trace_id_persisted_and_feedback_scored(client_factory):
    """助手消息要带着本轮 trace id 落库，👍/👎 才能打到对应的 Langfuse trace。"""
    import sqlalchemy as sa

    from bidding_qa_chatbot.db.models import Message
    from bidding_qa_chatbot.observability import LangfuseObservability
    from tests.test_observability import FakeLangfuseClient

    client = await client_factory(FakeChain())
    fake = FakeLangfuseClient()
    client.app.state.observability = LangfuseObservability(client.app.state.settings, client=fake)

    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "投标保证金期限？"})
        done = next(data for name, data in _sse_events(resp.text) if name == "done")
        message_id = done["message_id"]

        async with client.app.state.db.session() as session:
            message = (
                await session.execute(sa.select(Message).where(Message.id == uuid.UUID(message_id)))
            ).scalar_one()
        assert message.trace_id == fake.trace_id

        # 非 Agent 路径的 trace 结构：检索 + 生成
        root = fake.roots[0]
        assert [child.name for child in root.children] == ["retrieval", "llm.generation"]
        assert root.ended is True

        up = await client.post(f"/api/messages/{message_id}/feedback", json={"rating": "up"})
        assert up.status_code == 200
        assert fake.scores[-1]["trace_id"] == fake.trace_id
        assert fake.scores[-1]["value"] == 1.0
        assert fake.scores[-1]["score_id"] == f"user-feedback-{message_id}"

        await client.post(f"/api/messages/{message_id}/feedback", json={"rating": None})
        assert fake.scores[-1]["value"] == 0.0


async def test_feedback_rejects_unknown_and_non_assistant(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "测试问题"})
        done = next(data for name, data in _sse_events(resp.text) if name == "done")
        detail = (await client.get(f"/api/conversations/{done['conversation_id']}")).json()
        user_message = next(m for m in detail["messages"] if m["role"] == "user")

        non_assistant = await client.post(
            f"/api/messages/{user_message['id']}/feedback", json={"rating": "up"}
        )
        assert non_assistant.status_code == 404

        unknown = await client.post(f"/api/messages/{uuid.uuid4()}/feedback", json={"rating": "up"})
        assert unknown.status_code == 404

        invalid = await client.post("/api/messages/not-a-uuid/feedback", json={"rating": "up"})
        assert invalid.status_code == 400


async def test_regenerate_updates_same_message_without_duplicates(client_factory):
    chain = FakeChain()
    client = await client_factory(chain)
    async with client:
        first = await client.post("/api/chat/stream", json={"query": "投标保证金期限？"})
        done = next(data for name, data in _sse_events(first.text) if name == "done")
        message_id = done["message_id"]
        conversation_id = done["conversation_id"]
        await client.post(f"/api/messages/{message_id}/feedback", json={"rating": "up"})

        before = (await client.get(f"/api/conversations/{conversation_id}")).json()["messages"]
        assert len(before) == 2

        chain.script = [("text", "重新生成后的回答")]
        second = await client.post(
            "/api/chat/stream",
            json={
                "query": "投标保证金期限？",
                "conversation_id": conversation_id,
                "regenerate_message_id": message_id,
            },
        )
        assert second.status_code == 200
        done2 = next(data for name, data in _sse_events(second.text) if name == "done")
        assert done2["message_id"] == message_id

        after = (await client.get(f"/api/conversations/{conversation_id}")).json()["messages"]
        assert len(after) == 2, "重新生成不应新增用户/助手消息"
        assistant = next(m for m in after if m["role"] == "assistant")
        assert assistant["id"] == message_id
        assert "重新生成后的回答" in assistant["content"]
        assert assistant["feedback"] is None, "重新生成后原反馈应清空"


async def test_regenerate_rejects_non_last_assistant_message(client_factory):
    chain = FakeChain()
    client = await client_factory(chain)
    async with client:
        first = await client.post("/api/chat/stream", json={"query": "第一问"})
        done = next(data for name, data in _sse_events(first.text) if name == "done")
        conversation_id = done["conversation_id"]
        old_message_id = done["message_id"]

        chain.script = [("text", "第二轮回答")]
        await client.post(
            "/api/chat/stream",
            json={"query": "第二问", "conversation_id": conversation_id},
        )

        resp = await client.post(
            "/api/chat/stream",
            json={
                "query": "第一问",
                "conversation_id": conversation_id,
                "regenerate_message_id": old_message_id,
            },
        )
        assert resp.status_code == 400


async def test_timings_are_persisted_and_returned_in_history(client_factory):
    client = await client_factory(FakeChain())
    async with client:
        resp = await client.post("/api/chat/stream", json={"query": "投标保证金期限？"})
        done = next(data for name, data in _sse_events(resp.text) if name == "done")
        timings = done["timings"]
        assert timings is not None
        for key in ("total_ms", "thinking_ms", "tool_ms", "generation_ms"):
            assert isinstance(timings[key], int) and timings[key] >= 0
        assert timings["total_ms"] >= timings["generation_ms"]

        detail = (await client.get(f"/api/conversations/{done['conversation_id']}")).json()
        assistant = next(m for m in detail["messages"] if m["role"] == "assistant")
        assert assistant["timings"] == timings, "历史回载应返回同一份用时"


async def test_history_summary_injected_into_stream_prompt(client_factory):
    from types import SimpleNamespace

    from bidding_qa_chatbot.db import repository as repo

    summary_result = SimpleNamespace(
        text="早前聊过投标保证金退还。",
        reasoning=None,
        provider="fake",
        model="fake-model",
        finish_reason="stop",
        usage=None,
    )
    chain = FakeChain(complete_result=summary_result)
    client = await client_factory(chain)

    async with client:
        me = (await client.get("/api/auth/me")).json()
        async with client.app.state.db.session() as session:
            conversation = await repo.create_conversation(session, user_id=uuid.UUID(me["id"]))
            for index in range(14):
                await repo.add_message(
                    session,
                    conversation=conversation,
                    role="user" if index % 2 == 0 else "assistant",
                    content=f"历史消息{index + 1}",
                )
            conversation_id = conversation.id

        resp = await client.post(
            "/api/chat/stream",
            json={"query": "继续", "conversation_id": str(conversation_id)},
        )
        assert resp.status_code == 200

        # 第一次 complete 是摘要；随后的 stream_with_fallback 才是回答请求
        stream_request = chain.requests[1]
        assert "早前聊过投标保证金退还" in stream_request.messages[0].content
