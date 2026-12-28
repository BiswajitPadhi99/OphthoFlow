import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..')))

from pathlib import Path

EMBED_MODEL = "NeuML/pubmedbert-base-embeddings"
EMBED_DIM = 768
GENERAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERAL_DIM = 384
EMBED_BATCH = 128

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCES_GLOB = "sources/*/extracted"
SCRATCH_ROOT = Path(_os.path.expandvars("${EYEAI_DATA}/scratch/knowledge_base"))
STORE_DIR = REPO_ROOT / "store"
STORE_PATH = STORE_DIR / "ophthorag.sqlite"
STORE_PATH_GENERAL = STORE_DIR / "kb.sqlite"
HF_CACHE = Path(_os.path.expandvars("${EYEAI_DATA}/hf_cache"))

K_DENSE = 50
K_BM25 = 50
RRF_K = 60
ALPHA = 0.8
REGISTER_MODE = "demote"
DEMOTE_FACTOR = 0.5
MIN_TOP_SCORE = 0.30
THIN_COVERAGE_N = 3
N_FINAL = 10
