"""Pydantic models for agent answers, citations, opt-in, chat requests, and memory."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from jobmatch.models.posting import RemoteType
from jobmatch.models.search import SearchResult

AnswerStatus = Literal["answered", "templated", "resting"]


class CitedJob(BaseModel):
    """Stored posting summary attached to an AgentAnswer so clients and pages can link it."""

    model_config = ConfigDict(extra="forbid")

    posting_id: int = Field(gt=0)
    title: str
    company: str
    location: str | None = None
    remote_type: RemoteType | None = None
    salary_min_inr: int | None = None
    salary_max_inr: int | None = None
    skills: list[str] = Field(default_factory=list)
    url: str


class AgentAnswer(BaseModel):
    """Validated response returned by POST /v1/agent/chat."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: UUID
    turn: int = Field(ge=1)
    message_id: int = Field(gt=0)
    text: str
    cited_job_ids: list[int] = Field(default_factory=list)
    cited_jobs: list[CitedJob] = Field(default_factory=list)
    follow_up: str | None = None
    status: AnswerStatus
    fallback_reason: str | None = None
    degraded: list[str] = Field(default_factory=list)
    search_results: list[SearchResult] = Field(default_factory=list)


class AgentOptInRequest(BaseModel):
    """Request payload for POST /v1/agent/opt-in (separate from sign-up consent)."""

    model_config = ConfigDict(extra="forbid")

    not_in_eea_ch_uk: bool
    is_adult: bool
    accepted: bool = True


class AgentOptInResponse(BaseModel):
    """Response payload for POST /v1/agent/opt-in."""

    model_config = ConfigDict(extra="forbid")

    agent_enabled: bool
    notice: str


class AgentChatRequest(BaseModel):
    """Request payload for POST /v1/agent/chat."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: UUID | None = None
    message: str

    @field_validator("message")
    @classmethod
    def _clean_message(cls, value: str) -> str:
        return value.replace("\x00", "").strip()


class PreferenceEntry(BaseModel):
    """One stored user preference entry pointing back to the message it came from."""

    model_config = ConfigDict(extra="forbid")

    value: Any
    message_id: int | None = None


class MemoryTurn(BaseModel):
    """One plain-text turn stored in Postgres conversation memory."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: UUID
    turn: int = Field(ge=1)
    user_message_id: int = Field(gt=0)
    user_text: str
    assistant_message_id: int | None = None
    assistant_text: str | None = None
    cited_job_ids: list[int] = Field(default_factory=list)
    created_at: datetime


class MemoryResponse(BaseModel):
    """Response payload for GET /v1/memory."""

    model_config = ConfigDict(extra="forbid")

    preferences: dict[str, PreferenceEntry] = Field(default_factory=dict)
    updated_at: datetime | None = None
    turns: list[MemoryTurn] = Field(default_factory=list)
    history_turns_limit: int = Field(ge=0)
