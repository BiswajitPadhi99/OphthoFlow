import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))

from pathlib import Path

SOURCE = "eyewiki"
NAME = "EyeWiki — American Academy of Ophthalmology"
BASE_URL = "https://eyewiki.org"
API = "https://eyewiki.org/w/api.php"
CATEGORY = "Category:Articles"

REGISTER = "clinician"
LICENSE = "© American Academy of Ophthalmology (EyeWiki) — caller-confirmed reuse terms"

USER_AGENT = "OphthoFlow-KB-extractor/0.1 (research; contact <contact-email>)"
REQUEST_TIMEOUT = 45.0
RATE_LIMIT_SECONDS = 0.5
MAXLAG = 5
MAX_RETRIES = 5
CM_LIMIT = 500

SCRATCH_ROOT = Path(_os.path.expandvars("${EYEAI_DATA}/scratch/knowledge_base"))
CACHE_DIR = SCRATCH_ROOT / "sources_cache" / SOURCE
EXTRACTED_DIR = Path(__file__).resolve().parent / "extracted"

MAX_CHUNK_TOKENS = 380

DROP_SECTION_KEYS = ("reference", "bibliograph", "external link")
