from pathlib import Path

_PATH = Path(__file__).parent / "system_prompt.txt"
SYSTEM_PROMPT = _PATH.read_text().strip()
