"""Discover GitLab merge request references and describe compatibility findings."""

import re
from dataclasses import dataclass
from typing import Literal
from urllib.parse import SplitResult, urlsplit

MAX_COMPANIONS = 8
PROJECT_SLUG = r"[A-Za-z0-9_][A-Za-z0-9_.-]*"
MR_IID = r"[1-9][0-9]{0,17}"
REFERENCE_TOKENS = re.compile(
    r"<!--.*?(?:-->|\Z)"
    r"|^ {0,3}(?P<fence>(?P<marker>[`~])(?P=marker){2,})(?!(?P=marker))[^\n]*\n"
    r".*?(?:^ {0,3}(?P=fence)(?P=marker)*[ \t]*$|\Z)"
    r"|(?<!`)(?P<code>`+)(?!`).*?(?<!`)(?P=code)(?!`)"
    r"""|(?:\[[^\]\n]*\]\([ \t]*<?)?"""
    r"""(?P<url>(?:[A-Za-z][A-Za-z0-9+.-]*://|(?<![\w./@])/)[^\s<>"'`()\[\]{}]+)"""
    rf"|(?<![\w./@!\\-])(?P<path>{PROJECT_SLUG}(?:/{PROJECT_SLUG})*)?"
    rf"!(?P<iid>{MR_IID})(?![\w/-]|\.\w)",
    re.DOTALL | re.MULTILINE,
)
MR_URL_PATH = re.compile(
    rf"(?P<path>{PROJECT_SLUG}(?:/{PROJECT_SLUG})+)/-/merge_requests/"
    rf"(?P<iid>{MR_IID})(?:/(?:diffs|commits|pipelines|reports))?/?"
)


@dataclass(frozen=True)
class MergeRequestReference:
    """Identify a merge request relative to the project containing the description."""

    path: str | None
    iid: int

    def __str__(self) -> str:
        return f"{self.path or ''}!{self.iid}"

    def in_project(self, owner_path: str) -> "MergeRequestReference":
        """Expand same-namespace shorthand and normalize aliases for the owner."""
        if self.path is None:
            return self
        owner_path = owner_path.casefold()
        path = self.path.casefold()
        if "/" not in path:
            path = f"{owner_path.rsplit('/', 1)[0]}/{path}"
        return MergeRequestReference(None if path == owner_path else path, self.iid)


def _url_reference(value: str, instance: SplitResult) -> re.Match[str] | None:
    """Match only MR links under the configured GitLab instance's web root."""
    try:
        url = urlsplit(value.rstrip(".,;:!"))
        if not (value.startswith("/") and not value.startswith("//")) and (
            (url.scheme or instance.scheme) != instance.scheme
            or url.hostname != instance.hostname
            or (url.port if url.port is not None else 443) != (instance.port or 443)
            or url.username is not None
            or url.password is not None
        ):
            return None
    except ValueError:
        return None
    prefix = f"{instance.path.rstrip('/')}/"
    if not url.path.startswith(prefix):
        return None
    return MR_URL_PATH.fullmatch(url.path[len(prefix) :])


def linked_merge_requests(
    description: str | None, gitlab_url: str | None
) -> set[MergeRequestReference]:
    """Read GitLab shorthand and same-instance URLs from an MR description."""
    instance = urlsplit(gitlab_url) if gitlab_url else None
    references = set()
    for token in REFERENCE_TOKENS.finditer(description or ""):
        if url := token["url"]:
            match = _url_reference(url, instance) if instance else None
        else:
            match = token if token["iid"] else None
        if match:
            path = match["path"]
            iid = int(match["iid"])
            references.add(
                MergeRequestReference(path.casefold() if path else None, iid)
            )
    return references


@dataclass(frozen=True)
class Evidence:
    """Identify a line in one member's base or head."""

    member: int
    revision: Literal["base", "head"]
    path: str
    line: int


@dataclass(frozen=True)
class CompatibilityFinding:
    """Describe a mismatch and cite both sides of the contract."""

    title: str
    impact: str
    remediation: str
    evidence: list[Evidence]


@dataclass(frozen=True)
class CompatibilityResult:
    """Return findings and whether the model had enough context."""

    findings: list[CompatibilityFinding]
    incomplete: bool
