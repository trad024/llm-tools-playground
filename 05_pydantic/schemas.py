import os
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


class ActionItem(BaseModel):
    model_config = ConfigDict(extra="forbid")  # unknown keys = invalid
    task: str = Field(min_length=1)
    owner: Optional[str] = None
    deadline: Optional[str] = None
    status: Literal["committed", "tentative", "unassigned"]

    @field_validator("task", "owner", "deadline")
    @classmethod
    def not_blank(cls, v):
        if v is not None and not v.strip():
            raise ValueError("must not be blank")
        return v

    @model_validator(mode="after")
    def unassigned_iff_no_owner(self):  # rule from the Stage 3 prompt
        if (self.owner is None) != (self.status == "unassigned"):
            raise ValueError("status 'unassigned' must go with owner null, and only then")
        return self


class Meeting(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_items: list[ActionItem]
    decisions: list[str]
    open_questions: list[str]


class Settings(BaseModel):
    """Config validation: fail fast on a bad .env instead of deep inside a run."""
    GROQ_API_KEY: SecretStr = Field(min_length=1)
    LMNR_PROJECT_API_KEY: SecretStr = Field(min_length=1)
    LMNR_BASE_URL: str = Field(pattern=r"^https?://[^/:]+$")  # scheme + host, no port
    LMNR_HTTP_PORT: int = Field(ge=1, le=65535)
    LMNR_GRPC_PORT: int = Field(ge=1, le=65535)

    @classmethod
    def from_env(cls):
        return cls(**{k: os.getenv(k, "") for k in cls.model_fields})
