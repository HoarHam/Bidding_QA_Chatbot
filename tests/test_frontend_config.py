"""前端配置守卫。

这些断言针对的是「静态就能查、但一旦破坏后果很严重」的配置项——
它们坏掉时页面**看起来完全正常**（服务端渲染一切正常），
只有真正去点按钮才会发现整个前端是死的，非常难排查。

放在 Python 测试里是因为 CI 只跑 pytest，不为几个静态检查再引入一套 JS 测试运行时。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
NEXT_CONFIG = FRONTEND / "next.config.ts"
COMPOSER = FRONTEND / "components" / "Composer.tsx"

pytestmark = pytest.mark.skipif(not FRONTEND.exists(), reason="前端尚未创建")


def test_allowed_dev_origins_covers_loopback_aliases():
    """必须放行 127.0.0.1。

    Next 16 默认拦截陌生来源对开发资源（/_next/hmr 等）的请求。
    `localhost` 与 `127.0.0.1` 在它看来是**不同来源**——用 127.0.0.1 打开页面时，
    客户端 JS 被拦下，于是按钮、Enter、切换器**全部失效**，
    而服务端渲染的 HTML 完全正常，页面「能打开」但是死的。

    这个坑实测踩过：curl 不带 Origin 头测不出问题，只有真浏览器会暴露。
    """
    assert NEXT_CONFIG.exists(), "next.config.ts 不存在"
    source = NEXT_CONFIG.read_text(encoding="utf-8")

    match = re.search(r"allowedDevOrigins\s*:\s*\[([^\]]*)\]", source)
    assert match, "next.config.ts 缺少 allowedDevOrigins —— 用 127.0.0.1 访问时前端会完全失去交互"

    origins = {o.strip().strip("\"'") for o in match.group(1).split(",") if o.strip()}
    assert "127.0.0.1" in origins, f"allowedDevOrigins 未包含 127.0.0.1，实际为 {origins}"


def test_proxy_is_route_handler_not_rewrite():
    """代理必须用路由处理器，不能用 next.config 的 rewrites。

    `rewrites` 会**缓冲 SSE**：实测同一问题经 rewrites 时 44 个 token 帧
    全部落在同一毫秒（跨度 0ms），直连后端跨度 650ms。
    表现就是答案不再逐字出现、思考过程和正文一起蹦出来。
    """
    source = NEXT_CONFIG.read_text(encoding="utf-8")
    assert "/api/:path*" not in source, (
        "next.config.ts 里不该再有 /api 的 rewrites —— 它会缓冲 SSE，"
        "代理请用 app/api/[...path]/route.ts"
    )


def test_proxy_route_handler_streams_and_does_not_buffer():
    """代理必须原样透传上游 body，不得做缓冲式读取。"""
    route = FRONTEND / "app" / "api" / "[...path]" / "route.ts"
    assert route.exists(), "缺少代理路由处理器 app/api/[...path]/route.ts"
    source = route.read_text(encoding="utf-8")

    # 只看代码：注释里会把这些反模式写成反面教材，不能当成违规。
    code = re.sub(r"/\*.*?\*/", "", source, flags=re.S)
    code = re.sub(r"//[^\n]*", "", code)

    assert "upstream.body" in code, "代理应直接把上游 ReadableStream 交给 Response"

    for buffering in ("arrayBuffer", ".text()", "upstream.json"):
        assert buffering not in code, (
            f"代理里出现了缓冲式读取 `{buffering}` —— 会让流式退化成一次性显示"
        )

    # Next 16 破坏性变更：params 现在是 Promise
    assert "await ctx.params" in source or "await params" in source, (
        "Next 16 里 route handler 的 params 是 Promise，必须 await"
    )


def test_example_questions_are_real_text_not_placeholder():
    """示例问题必须以真实文本渲染。

    `placeholder` 按浏览器规范**不可选中**，把示例放进去用户就没法复制。
    断言示例以字符串字面量出现在组件里，并且没有出现在 placeholder 中。
    """
    source = COMPOSER.read_text(encoding="utf-8")
    assert "EXAMPLES" in source, "Composer 应把示例问题单独定义为常量"

    placeholder = re.search(r'placeholder="([^"]*)"', source)
    assert placeholder, "Composer 缺少 placeholder"
    text = placeholder.group(1)
    assert "异议" not in text and "保证金" not in text, (
        "示例问题不应写进 placeholder（placeholder 不可选中，用户无法复制）"
    )


def test_enter_guard_uses_native_is_composing():
    """Enter 的组字判断必须用原生 `isComposing`。

    曾经用 onCompositionStart/End 自己维护一个 ref，一旦 compositionend
    没有触发（中文输入法下并不罕见），该 ref 会永远停在 true，
    Enter 就再也不能发送、只能换行。
    """
    source = COMPOSER.read_text(encoding="utf-8")
    assert "isComposing" in source, "Enter 处理应使用原生 isComposing 判断组字状态"
    assert "composingRef" not in source, (
        "不要用自维护的 ref 判断组字——它可能卡在 true，导致 Enter 永久失效"
    )


def test_setturns_does_not_spread_history():
    """`setTurns` 不能把 history 展开进去。

    `history` 取自当前 `turns`，是**发给后端的对话上下文**，不是要新增的 UI 项。
    曾经写成 `setTurns(prev => [...prev, ...history, 新用户消息, 新助手消息])`，
    结果每发一条消息整个会话就被复制一遍，React 立刻报
    "Encountered two children with the same key"。

    这个 bug 由真实浏览器测试发现——静态检查和 curl 都看不出来。
    """
    shell = FRONTEND / "components" / "ChatShell.tsx"
    source = shell.read_text(encoding="utf-8")

    for block in re.findall(r"setTurns\(\(prev\)\s*=>\s*\[(.*?)\]\)", source, re.S):
        assert "...history" not in block, (
            "setTurns 里出现了 ...history：history 是发给后端的上下文，"
            "展开进 UI 列表会导致会话重复、React key 冲突"
        )


def test_only_one_send_button_label():
    """页面上只应有一个「发送」按钮。

    之前有一个纯提示文字「⏎ 发送」，外观像按钮却点不动，与真按钮并排极易混淆。
    这里限定「发送」只作为发送按钮的文案出现（提示语改写为不含该词的措辞）。
    """
    source = COMPOSER.read_text(encoding="utf-8")
    literal_count = source.count(">发送<") + len(re.findall(r"^\s*发送\s*$", source, re.M))
    assert literal_count <= 1, (
        f"Composer 里出现了 {literal_count} 处独立的「发送」文案，应只有发送按钮一处"
    )


def test_attach_button_is_icon_only_with_hidden_file_input():
    """上传附件按钮只显示图标，且 file input 不能带 placeholder。"""
    source = COMPOSER.read_text(encoding="utf-8")
    assert "Paperclip" in source, "上传附件按钮应使用 Paperclip 图标"
    assert 'aria-label="上传附件"' in source, "图标按钮必须有可访问名称"
    assert ">上传附件<" not in source, "上传附件按钮应只显示图标，不能有可见文字"
    assert 'type="file"' in source, "Composer 应包含隐藏的文件选择器"
    assert ".pdf" in source and ".docx" in source, "文件选择器应支持 PDF / DOCX"

    file_input = re.search(r'<input[\s\S]*?type="file"[\s\S]*?/>', source)
    assert file_input is not None
    assert "placeholder" not in file_input.group(0), (
        "file input 不要加 placeholder——静态检查会把它误认为输入框的 placeholder"
    )


def test_upload_helper_uses_multipart_without_manual_content_type():
    """上传必须用 FormData，且不能手动设置 content-type（boundary 由浏览器生成）。"""
    api = (FRONTEND / "lib" / "api.ts").read_text(encoding="utf-8")
    assert "FormData" in api
    assert 'form.append("file"' in api

    start = api.index("export async function uploadAttachment")
    next_export = api.find("\nexport async function", start + 1)
    block = api[start : next_export if next_export != -1 else len(api)]
    assert "content-type" not in block.lower(), (
        "手动设置 multipart 的 content-type 会丢掉 boundary，FastAPI 无法解析"
    )


def test_chat_shell_sends_attachment_ids():
    shell = (FRONTEND / "components" / "ChatShell.tsx").read_text(encoding="utf-8")
    assert "attachment_ids: attachmentIds" in shell
    assert "uploadAttachment" in shell


def test_message_actions_and_feedback_api():
    bubble = (FRONTEND / "components" / "MessageBubble.tsx").read_text(encoding="utf-8")
    assert 'data-testid="message-actions"' in bubble
    assert 'data-testid="feedback-up"' in bubble
    assert 'data-testid="feedback-down"' in bubble
    assert 'data-testid="regenerate"' in bubble
    assert "isLastAssistant" in bubble, "只有最后一条助手消息可以重新生成"

    api = (FRONTEND / "lib" / "api.ts").read_text(encoding="utf-8")
    assert "/api/messages/${encodeURIComponent(messageId)}/feedback" in api

    shell = (FRONTEND / "components" / "ChatShell.tsx").read_text(encoding="utf-8")
    assert "setMessageFeedback" in shell
    assert "regenerate_message_id" in shell
    assert "messageId: e.message_id" in shell


def test_message_timings_are_computed_and_rendered():
    bubble = (FRONTEND / "components" / "MessageBubble.tsx").read_text(encoding="utf-8")
    assert 'data-testid="message-timings"' in bubble
    assert "总用时" in bubble and "思考" in bubble
    assert "工具执行" in bubble and "生成回答" in bubble

    shell = (FRONTEND / "components" / "ChatShell.tsx").read_text(encoding="utf-8")
    assert "performance.now()" in shell
    assert "thinkingMs" in shell and "generationMs" in shell and "toolElapsedMs" in shell


def test_timings_are_mirrored_from_wire_format():
    types = (FRONTEND / "lib" / "types.ts").read_text(encoding="utf-8")
    assert "export interface MessageTimings" in types
    shell = (FRONTEND / "components" / "ChatShell.tsx").read_text(encoding="utf-8")
    assert "toTurnTimings" in shell
    assert "e.timings" in shell
    assert "m.timings" in shell


def test_message_list_respects_manual_scroll_up_during_streaming():
    """流式渲染不能强制把用户拉回底部。

    回归守卫：曾经每个 token 都调 scrollIntoView({behavior:"smooth"})，
    平滑动画的中间位置会反复把「离底部距离」判定为很小，覆盖用户的向上滚动，
    表现为向上滚动后无法停留。
    """
    source = (FRONTEND / "components" / "MessageList.tsx").read_text(encoding="utf-8")
    assert "scrollIntoView(" not in source, "不要用 scrollIntoView + smooth 跟随流式内容"
    assert "stickToBottomRef" in source, "应使用同步 ref 记录是否跟随底部"
    assert "onWheel" in source, "向上滚轮应能立即停止跟随"
    assert "el.scrollTop = el.scrollHeight" in source


def test_message_bubble_renders_runtime_skills():
    """运行时 Skill 名称要在助手气泡里可见（来自 done.skills / MessageOut.skills）。"""
    bubble = (FRONTEND / "components" / "MessageBubble.tsx").read_text(encoding="utf-8")
    assert 'data-testid="message-skills"' in bubble
    assert "turn.skills" in bubble

    types = (FRONTEND / "lib" / "types.ts").read_text(encoding="utf-8")
    assert "skills: string[]" in types
