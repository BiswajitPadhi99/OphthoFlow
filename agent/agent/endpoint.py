from __future__ import annotations
from pathlib import Path
from backend import registry_io


class BackendOffline(Exception):
    pass


class Endpoints:
    def __init__(self, registry_dir, max_age_s: float = 60.0):
        self.reg = Path(registry_dir)
        self.max_age_s = max_age_s

    def _base(self, fname: str, label: str) -> str:
        ep = registry_io.read_endpoint(self.reg / fname)
        if ep is None or registry_io.is_stale(ep, self.max_age_s):
            raise BackendOffline(f"{label} backend offline; relaunch it")
        return f"http://{ep['host']}:{ep['port']}"

    def tool_base(self) -> str:
        return self._base("tool_backend_endpoint.json", "tool")

    def rag_base(self) -> str:
        return self._base("rag_backend_endpoint.json", "rag")
