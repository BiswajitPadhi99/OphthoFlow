from __future__ import annotations
from pydantic import BaseModel, Field


class EndpointInfo(BaseModel):
    host: str
    port: int
    started_at: str
    heartbeat_at: str
    pid: int


class InvokeRequest(BaseModel):
    tool_name: str
    args: dict = Field(default_factory=dict)
    image_path: str | None = None
    session_dir: str | None = None


class RagQueryRequest(BaseModel):
    query: str
    intent: dict | None = None
    n_final: int = 10


class ToolError(BaseModel):
    error: str
    detail: str | None = None
