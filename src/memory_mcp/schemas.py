from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ExtractedFacts(BaseModel):
    facts: list[str] = Field(description="Atomic, independently useful facts from the input.")


class ResolutionAction(StrEnum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    NOOP = "NOOP"


class ResolutionDecision(BaseModel):
    action: ResolutionAction
    memory_id: UUID | None = Field(
        default=None,
        description="Existing memory to update/delete, or related memory for NOOP.",
    )
    content: str | None = Field(default=None, description="New content for ADD or UPDATE.")
    reason: str = Field(description="Short explanation for the decision.")

    @field_validator("content")
    @classmethod
    def trim_content(cls, value: str | None) -> str | None:
        return value.strip() if value is not None else None

    @model_validator(mode="after")
    def validate_action_fields(self) -> Self:
        if self.action in (ResolutionAction.ADD, ResolutionAction.UPDATE):
            if not self.content or not self.content.strip():
                raise ValueError(f"{self.action} requires non-empty content")
        if self.action in (ResolutionAction.UPDATE, ResolutionAction.DELETE) and self.memory_id is None:
            raise ValueError(f"{self.action} requires memory_id")
        if self.action == ResolutionAction.ADD and self.memory_id is not None:
            raise ValueError("ADD cannot target an existing memory")
        if self.action in (ResolutionAction.DELETE, ResolutionAction.NOOP) and self.content is not None:
            raise ValueError(f"{self.action} cannot include content")
        return self


class MemoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    content: str
    is_active: bool = True
    supersedes_id: UUID | None = None
    score: float | None = None
