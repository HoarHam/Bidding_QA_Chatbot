"""运行时 Skill 的加载与资源边界。

Skill 是**项目维护的可信流程文件**，放在仓库根目录 `skills/<name>/SKILL.md`：

    ---
    name: tender-document-review
    description: 审查招标文件时使用
    resources:
      - path: resources/checklist.md
        description: 审查清单
    ---
    # 指令正文 ...

与用户上传附件、网页正文、OCR 文本不同，Skill 内容来自代码仓库，可以被当作
指令；但资源读取仍必须限制在 `skills/<name>/resources/` 内，禁止路径穿越、
绝对路径、符号链接和任意文件类型。
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from bidding_qa_chatbot.config import Settings
from bidding_qa_chatbot.log import redact

logger = logging.getLogger(__name__)

SKILL_FILE = "SKILL.md"
RESOURCE_DIR = "resources"
ALLOWED_RESOURCE_SUFFIXES = {
    ".md",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".csv",
    ".xml",
    ".html",
}
_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_MAX_FRONTMATTER_CHARS = 4000


class SkillError(Exception):
    """带稳定错误码的 Skill 读取失败。"""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        super().__init__(message)


@dataclass(frozen=True, slots=True)
class SkillResource:
    path: str  # 相对 skill 目录的 POSIX 路径，例如 resources/checklist.md
    description: str
    size: int


@dataclass(frozen=True, slots=True)
class Skill:
    name: str
    description: str
    instructions: str
    resources: tuple[SkillResource, ...]
    directory: Path


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    if not text.startswith("---"):
        raise SkillError("invalid_skill", "SKILL.md 缺少 YAML frontmatter")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", text, re.S)
    if match is None:
        raise SkillError("invalid_skill", "SKILL.md frontmatter 未闭合")
    meta_text, body = match.groups()
    if len(meta_text) > _MAX_FRONTMATTER_CHARS:
        raise SkillError("invalid_skill", "SKILL.md frontmatter 过长")
    try:
        meta = yaml.safe_load(meta_text) or {}
    except yaml.YAMLError as exc:
        raise SkillError("invalid_skill", f"SKILL.md frontmatter 不是合法 YAML: {exc}") from exc
    if not isinstance(meta, dict):
        raise SkillError("invalid_skill", "SKILL.md frontmatter 必须是字典对象")
    return meta, body


def _normalize_resource_path(raw: str) -> str:
    value = str(raw).strip().replace("\\", "/")
    pure = PurePosixPath(value)
    if not value or pure.is_absolute() or ".." in pure.parts:
        raise SkillError("invalid_resource", f"资源路径非法: {raw}")
    if not pure.parts or pure.parts[0] != RESOURCE_DIR:
        raise SkillError("invalid_resource", f"资源必须位于 {RESOURCE_DIR}/ 下: {raw}")
    return pure.as_posix()


class SkillRuntime:
    """启动时扫描一次；资源内容按需读取（仍然每次校验路径）。"""

    def __init__(self, settings: Settings, root: Path | None = None) -> None:
        self.settings = settings
        self.root = (root or settings.skills_dir).resolve()
        self.skills: dict[str, Skill] = {}
        self.errors: list[str] = []
        if settings.skills_enabled:
            self.reload()
        else:
            logger.info("运行时 Skills 未启用（SKILLS_ENABLED=false）")

    @property
    def available(self) -> bool:
        return bool(self.skills)

    @property
    def names(self) -> list[str]:
        return sorted(self.skills)

    def reload(self) -> None:
        self.skills.clear()
        self.errors.clear()
        if not self.root.is_dir():
            logger.info("Skills 目录不存在，运行时 Skill 工具不注册: %s", self.root)
            return

        for child in sorted(self.root.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir() or child.name.startswith((".", "_")):
                continue
            try:
                skill = self._load_one(child)
            except SkillError as exc:
                message = f"{child.name}: {exc}"
                self.errors.append(message)
                logger.warning("跳过 Skill（%s）: %s", message, redact(str(exc)))
                continue
            if skill.name in self.skills:
                message = f"{child.name}: Skill 名称重复 `{skill.name}`"
                self.errors.append(message)
                logger.warning("跳过 Skill（%s）", message)
                continue
            self.skills[skill.name] = skill
        if self.skills:
            logger.info(
                "运行时 Skills 已加载: %s",
                ", ".join(self.names),
            )
        if self.errors:
            logger.warning("有 %d 个 Skill 未能加载", len(self.errors))

    def _load_one(self, directory: Path) -> Skill:
        # 目录本身不能是符号链接；解析后的目录必须仍在 skills 根目录内。
        if directory.is_symlink():
            raise SkillError("invalid_skill", "Skill 目录不能是符号链接")
        directory = directory.resolve()
        if not directory.is_relative_to(self.root):
            raise SkillError("invalid_skill", "Skill 目录越界")
        skill_file = directory / SKILL_FILE
        if not skill_file.is_file() or skill_file.is_symlink():
            raise SkillError("invalid_skill", f"缺少普通文件 {SKILL_FILE}")

        try:
            text = skill_file.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SkillError("invalid_skill", f"读取 {SKILL_FILE} 失败: {exc}") from exc

        meta, body = _split_frontmatter(text)
        name = str(meta.get("name") or "").strip()
        if not _NAME_RE.match(name):
            raise SkillError("invalid_skill", "name 必须是 2-64 位小写字母/数字/-/_")
        if name != directory.name:
            raise SkillError("invalid_skill", "frontmatter.name 必须与目录名一致")
        description = " ".join(str(meta.get("description") or "").split())
        if not description:
            raise SkillError("invalid_skill", "description 不能为空")
        if len(description) > 500:
            raise SkillError("invalid_skill", "description 不能超过 500 字符")
        instructions = body.strip()
        if not instructions:
            raise SkillError("invalid_skill", "指令正文不能为空")
        if len(instructions) > self.settings.skill_max_instructions_chars:
            raise SkillError(
                "invalid_skill",
                f"指令正文超过 {self.settings.skill_max_instructions_chars} 字符",
            )

        resources = self._load_resource_metadata(directory, meta.get("resources"))
        return Skill(
            name=name,
            description=description,
            instructions=instructions,
            resources=tuple(resources),
            directory=directory,
        )

    def _load_resource_metadata(self, directory: Path, raw: Any) -> list[SkillResource]:
        if raw is None:
            raw_items: list[Any] = [
                p.relative_to(directory).as_posix()
                for p in sorted((directory / RESOURCE_DIR).rglob("*"))
                if p.is_file()
            ]
        elif isinstance(raw, list):
            raw_items = raw
        else:
            raise SkillError("invalid_skill", "resources 必须是列表")

        resources: list[SkillResource] = []
        seen: set[str] = set()
        for item in raw_items:
            if isinstance(item, str):
                path, description = item, ""
            elif isinstance(item, dict):
                path = str(item.get("path") or "")
                description = " ".join(str(item.get("description") or "").split())
            else:
                raise SkillError("invalid_skill", "resources 项必须是字符串或字典对象")
            normalized = _normalize_resource_path(path)
            if normalized in seen:
                continue
            seen.add(normalized)
            raw_target = directory / PurePosixPath(normalized)
            resources_root = (directory / RESOURCE_DIR).resolve()
            if (directory / RESOURCE_DIR).is_symlink() or raw_target.is_symlink():
                raise SkillError("invalid_resource", f"资源不能是符号链接: {normalized}")
            target = raw_target.resolve()
            if not target.is_relative_to(resources_root):
                raise SkillError("invalid_resource", f"资源越界: {normalized}")
            if not target.is_file():
                raise SkillError("invalid_resource", f"资源不存在或不是普通文件: {normalized}")
            if target.suffix.lower() not in ALLOWED_RESOURCE_SUFFIXES:
                raise SkillError("invalid_resource", f"不允许的资源类型: {normalized}")
            size = target.stat().st_size
            if size > self.settings.skill_max_resource_bytes:
                raise SkillError(
                    "resource_too_large",
                    f"资源超过 {self.settings.skill_max_resource_bytes} 字节: {normalized}",
                )
            resources.append(SkillResource(path=normalized, description=description, size=size))
        return resources

    def get(self, name: str) -> Skill:
        skill = self.skills.get((name or "").strip())
        if skill is None:
            raise SkillError(
                "unknown_skill",
                f"不存在 Skill `{name}`。可用 Skills: {', '.join(self.names) or '无'}",
            )
        return skill

    def read_resource(self, skill_name: str, resource_path: str) -> tuple[SkillResource, str]:
        skill = self.get(skill_name)
        try:
            normalized = _normalize_resource_path(resource_path)
        except SkillError as exc:
            raise SkillError("invalid_resource", str(exc)) from exc
        resource = next((r for r in skill.resources if r.path == normalized), None)
        if resource is None:
            raise SkillError(
                "invalid_resource",
                f"Skill `{skill.name}` 未声明资源 `{resource_path}`",
            )

        raw_target = skill.directory / PurePosixPath(resource.path)
        resources_root = (skill.directory / RESOURCE_DIR).resolve()
        if (skill.directory / RESOURCE_DIR).is_symlink() or raw_target.is_symlink():
            raise SkillError("invalid_resource", "资源不能是符号链接")
        target = raw_target.resolve()
        if not target.is_relative_to(resources_root):
            raise SkillError("invalid_resource", "资源路径越界")
        if not target.is_file():
            raise SkillError("invalid_resource", "资源不存在或不是普通文件")
        if target.stat().st_size > self.settings.skill_max_resource_bytes:
            raise SkillError("resource_too_large", "资源读取时超过大小上限")
        try:
            return resource, target.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise SkillError("invalid_resource", f"读取资源失败: {exc}") from exc

    def catalog_prompt(self) -> str:
        """给模型的 Skill 目录（名称+用途），完整指令只在 load_skill 后注入。"""
        if not self.skills:
            return ""
        lines = [
            "## 可用运行时 Skills",
            "以下 Skill 是项目维护的可信流程说明。任务与某个 Skill 匹配时，"
            "先调用 `load_skill` 加载完整指令；需要其中的清单/模板时再调用 "
            "`read_skill_resource`。不要凭猜测执行 Skill 的步骤。",
        ]
        for skill in sorted(self.skills.values(), key=lambda s: s.name):
            lines.append(f"- `{skill.name}`：{skill.description}")
        text = "\n".join(lines)
        if len(text) > self.settings.skill_catalog_max_chars:
            text = text[: self.settings.skill_catalog_max_chars] + "\n…"
        return text
