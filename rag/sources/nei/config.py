import os as _os
_os.environ.setdefault('EYEAI_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..', '..')))

from pathlib import Path

SOURCE = "nei"
NAME = "National Eye Institute — Eye Conditions and Diseases"
BASE_URL = "https://www.nei.nih.gov"
SITEMAP_INDEX = f"{BASE_URL}/sitemap.xml"

CANONICAL_PREFIX = "/eye-health-information/eye-conditions-and-diseases/"

EXCLUDE_SLUGS = {"eye-health-organizations-database"}

REGISTER = "patient"
LICENSE = "Public Domain (U.S. federal government work — NEI/NIH)"

USER_AGENT = "OphthoFlow-KB-extractor/0.1 (research; contact <contact-email>)"
REQUEST_TIMEOUT = 30.0
RATE_LIMIT_SECONDS = 1.0
MAX_RETRIES = 4

SCRATCH_ROOT = Path(_os.path.expandvars("${EYEAI_DATA}/scratch/knowledge_base"))
CACHE_DIR = SCRATCH_ROOT / "sources_cache" / SOURCE
EXTRACTED_DIR = Path(__file__).resolve().parent / "extracted"

MAX_CHUNK_TOKENS = 380

SEL_MAIN = "#main-content"
SEL_SECTION = ".c-section"
SEL_SECTION_HEADING = ".c-section__heading"
SEL_SECTION_BODY = ".c-text"
SEL_AT_A_GLANCE = ".c-at-a-glance__content"
SEL_AAG_ITEM = ".c-at-a-glance__item"
SEL_AAG_LABEL = ".c-at-a-glance__label"
SEL_AAG_DESC = ".c-at-a-glance__description"
SEL_CALLOUT = ".c-callout__content"
