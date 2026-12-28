from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from agent.state import AgentState
from agent import nodes
from agent import tools as T


class Ctx:
    def __init__(self, llm, endpoints, cfg):
        self.llm = llm
        self.endpoints = endpoints
        self.cfg = cfg

    def rag_query(self, q):
        return T.http_rag(self.endpoints.rag_base(), q)

    def get_tools(self, modality):
        return T.http_get_tools(self.endpoints.tool_base(), modality)

    def invoke_tool(self, *, tool_name, image_path, args, session_dir=None):
        return T.http_invoke(self.endpoints.tool_base(), tool_name, image_path, session_dir, args)


def _bind(fn, ctx):
    return lambda state: fn(state=state, ctx=ctx)


def build_graph(ctx):
    g = StateGraph(AgentState)
    g.add_node("prepare", _bind(nodes.prepare, ctx))
    g.add_node("agent", _bind(nodes.agent, ctx))
    g.add_edge(START, "prepare")
    g.add_edge("prepare", "agent")
    g.add_edge("agent", END)
    return g.compile(checkpointer=MemorySaver())
