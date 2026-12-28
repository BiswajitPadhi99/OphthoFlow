from __future__ import annotations
from typing import TypedDict, Annotated
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class AgentState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    session_id: str
    session_dir: str
    user_text: str
    _attachments: list[str]
    input_artifacts: list[str]
    user_modality: str | None
    answer: str | None
