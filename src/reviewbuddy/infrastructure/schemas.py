"""Define the structured Pydantic schemas expected from review models."""

from typing import Literal

from pydantic import BaseModel, Field

from ..domain.compatibility import CompatibilityFinding
from ..domain.reviews import CodeSuggestion, Severity, Verdict


class FindingResponse(BaseModel):
    """Describe one finding in the format expected from the model."""

    severity: Severity
    path: str
    side: Literal["old", "new", "file"]
    line: int
    title: str = Field(min_length=1)
    explanation: str
    remediation: str
    suggestion: CodeSuggestion | None = None


class ReviewResponse(BaseModel):
    """Describe the verdict, summary, findings, and thread status expected from the model."""

    verdict: Verdict
    summary: str
    findings: list[FindingResponse]
    resolved_thread_ids: list[str] = Field(default_factory=list)
    still_open_thread_ids: list[str] = Field(default_factory=list)


class ContractItem(BaseModel):
    """Describe one externally visible contract changed in a linked merge request."""

    kind: Literal["api", "schema", "payload", "config", "event", "behavior", "other"]
    role: Literal["producer", "consumer", "both"]
    identifier: str = Field(min_length=1)
    summary: str
    revision: Literal["base", "head"]
    path: str
    line: int = Field(ge=1)


class MemberContractResponse(BaseModel):
    """Summarize the contracts produced or consumed by one linked merge request."""

    summary: str
    contracts: list[ContractItem] = Field(default_factory=list)
    incomplete: bool = False


class CompatibilityResponse(BaseModel):
    """Collect compatibility findings with evidence from two members each."""

    findings: list[CompatibilityFinding]
    incomplete: bool


class DurationEstimateResponse(BaseModel):
    """Return a short human-readable estimated review duration."""

    estimated_duration: str
