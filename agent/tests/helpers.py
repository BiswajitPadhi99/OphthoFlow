from langchain_core.messages import AIMessage


class FakeLLM:
    def __init__(self, scripted):
        self.scripted = list(scripted)
        self.bound_tools = None

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = tools
        self.bind_kwargs = kwargs
        return self

    def invoke(self, messages):
        self.last_messages = messages
        return self.scripted.pop(0)


def ai(content="", tool_calls=None):
    return AIMessage(content=content, tool_calls=tool_calls or [])


def tool_call(name, args=None, id="c1"):
    return {"name": name, "args": args or {}, "id": id, "type": "tool_call"}


class FakeCtx:
    def __init__(self, llm, tool_defs=None, cfg=None, rag=None, invoke=None):
        self.llm = llm
        self._defs = tool_defs or {}
        self.cfg = cfg or {"max_tool_steps": 8, "sequential_tools": False,
                           "planner_reasoning": False, "refine_checkpoint": False}
        self._rag = rag
        self._invoke = invoke

    def rag_query(self, q):
        if self._rag:
            return self._rag(q)
        return {"results": [{"text": "DR is graded on the ETDRS scale.", "source": "nei",
                             "section_type": "background", "score": 0.9,
                             "source_url": "https://nei.example/dr"}], "flags": {}}

    def get_tools(self, modality):
        return self._defs.get(modality, [])

    def invoke_tool(self, *, tool_name, image_path, args, session_dir=None):
        if self._invoke:
            return self._invoke(tool_name=tool_name, image_path=image_path,
                                args=args, session_dir=session_dir)
        if tool_name == "modality_detection":
            return {"pred_label": "CFP", "confidence": 0.9}
        if "quality" in tool_name:
            return {"labels": ["good_quality", "bad_quality"], "probs": [0.99, 0.01]}
        return {"tool": tool_name, "pred_label": "negative", "confidence": 0.8}
