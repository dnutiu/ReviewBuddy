"""Load read-only review skills through DeepAgents SkillsMiddleware."""

from dataclasses import dataclass
from os import getenv
from pathlib import Path

from deepagents.backends.filesystem import FilesystemBackend
from deepagents.middleware.skills import (
    SkillMetadata,
    SkillsMiddleware,
    _list_skills_with_errors,
)
from langchain.agents.middleware.types import ModelRequest
from langchain_core.messages import SystemMessage
from langchain_core.tools import StructuredTool

from ..application.ports import ReviewFailure

_SKILLS_SYSTEM_PROMPT = """## Review Skills

You have access to a read-only library of review skills that provide specialized checklists.

{skills_locations}{skills_load_warnings}

**Available Skills:**

{skills_list}

**How to Use Skills (Progressive Disclosure):**

1. Check which skills apply to the changed files and review instructions.
2. Call `load_skill` with the skill name (for example `review-correctness`) or its skill path (for example `/review-correctness/SKILL.md`) to read its full instructions.
3. Follow the loaded skill instructions while evaluating the merge request.
"""


def resolve_skills_dir() -> Path | None:
    """Resolve the review skills directory from env, cwd, or the repository root."""
    skills_dir = getenv("REVIEWBUDDY_SKILLS_DIR")
    if skills_dir:
        skills_path = Path(skills_dir)
        if not skills_path.is_dir():
            raise ReviewFailure("REVIEWBUDDY_SKILLS_DIR must point to a directory.")
        return skills_path

    for candidate in (
        Path.cwd() / "skills",
        Path(__file__).resolve().parents[3] / "skills",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _strip_frontmatter(content: str) -> str:
    """Return the Markdown body of a SKILL.md document without YAML frontmatter."""
    stripped = content.lstrip()
    if not stripped.startswith("---"):
        return content.strip()
    lines = stripped.splitlines()
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "\n".join(lines[index + 1 :]).strip()
    return content.strip()


@dataclass(frozen=True)
class ReviewSkills:
    """Bundle DeepAgents SkillsMiddleware and a read-only skill loader tool."""

    directory: Path | None
    backend: FilesystemBackend | None
    middleware: SkillsMiddleware | None
    tool: StructuredTool | None
    metadata: tuple[SkillMetadata, ...]

    def get_skill_names(self) -> list[str]:
        """Return the discovered skill names."""
        return [skill["name"] for skill in self.metadata]

    def get_skill_instructions(self, name: str) -> str | None:
        """Read and return the Markdown body for a discovered skill by name."""
        if self.backend is None:
            return None
        for skill in self.metadata:
            if skill["name"] == name:
                result = self.backend.read(skill["path"])
                if result.error or not result.file_data:
                    return None
                return _strip_frontmatter(result.file_data["content"])
        return None


class ReviewSkillsMiddleware(SkillsMiddleware):
    """Flatten SkillsMiddleware system blocks into one string for all providers."""

    def modify_request(self, request: ModelRequest) -> ModelRequest:
        updated = super().modify_request(request)
        system_message = updated.system_message
        if system_message is None or not isinstance(system_message.content, list):
            return updated
        parts: list[str] = []
        for block in system_message.content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return updated.override(system_message=SystemMessage(content="".join(parts)))


def load_review_skills() -> ReviewSkills:
    """Load review skills with DeepAgents FilesystemBackend and SkillsMiddleware."""
    skills_dir = resolve_skills_dir()
    if skills_dir is None:
        return ReviewSkills(None, None, None, None, ())

    backend = FilesystemBackend(root_dir=skills_dir, virtual_mode=True)
    discovered, _ = _list_skills_with_errors(backend, "/")
    by_name = {skill["name"]: skill for skill in discovered}
    by_path = {skill["path"]: skill for skill in discovered}
    middleware = ReviewSkillsMiddleware(
        backend=backend,
        sources=[("/", "ReviewBuddy")],
        system_prompt=_SKILLS_SYSTEM_PROMPT,
    )

    def load_skill(skill: str) -> str:
        """Load the full Markdown instructions for an available review skill."""
        key = skill.strip()
        entry = by_name.get(key) or by_path.get(key)
        if entry is None and key and not key.startswith("/"):
            entry = by_path.get(f"/{key}")
        if entry is None:
            available = ", ".join(sorted(by_name)) or "none"
            return f"Unknown review skill {skill!r}. Available skills: {available}."
        result = backend.read(entry["path"])
        if result.error or not result.file_data:
            return f"Review skill {entry['name']!r} could not be read."
        return _strip_frontmatter(result.file_data["content"])

    tool = StructuredTool.from_function(
        func=load_skill,
        name="load_skill",
        description=(
            "Load the full Markdown checklist for a review skill by name "
            "(for example 'review-correctness') or virtual skill path."
        ),
    )
    return ReviewSkills(
        directory=skills_dir,
        backend=backend,
        middleware=middleware,
        tool=tool,
        metadata=tuple(discovered),
    )
