from __future__ import annotations
import json, shutil, uuid
from pathlib import Path


class ArtifactStore:
    def __init__(self, session_dir: str):
        self.dir = Path(session_dir)
        self.adir = self.dir / "artifacts"
        self.adir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        self.index = json.loads(self.index_path.read_text()) if self.index_path.exists() else {}

    def _save(self):
        tmp = self.index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.index, indent=2))
        tmp.replace(self.index_path)

    def ingest(self, image_path: str) -> str:
        n = sum(1 for k in self.index if k.startswith("img_")) + 1
        aid = f"img_{n:03d}"
        dst = self.adir / f"{aid}{Path(image_path).suffix}"
        shutil.copyfile(image_path, dst)
        self.index[aid] = {"path": str(dst), "kind": "input",
                           "modality": None, "gradable": None, "caveat": None}
        self._save()
        return aid

    def register_output(self, path: str, kind: str = "generated") -> str:
        aid = f"art_{uuid.uuid4().hex[:8]}"
        self.index[aid] = {"path": str(path), "kind": kind,
                           "modality": None, "gradable": None, "caveat": None}
        self._save()
        return aid

    def set_meta(self, aid: str, **kw):
        self.index[aid].update(kw); self._save()

    def get_meta(self, aid: str) -> dict:
        return self.index[aid]

    def get_path(self, aid: str) -> str:
        return self.index[aid]["path"]

    def ids(self, kind: str | None = None):
        return [k for k, v in self.index.items() if kind is None or v["kind"] == kind]
