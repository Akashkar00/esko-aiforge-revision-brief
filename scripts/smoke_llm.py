"""One-off live smoke test: run LLM extraction on inputs/email.txt."""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
logging.basicConfig(level=logging.WARNING)

from app.email_parser import extract_changes  # noqa: E402
from app.llm import llm_status  # noqa: E402

text = Path("inputs/email.txt").read_text(encoding="utf-8")
print("status:", llm_status())
res = extract_changes(text, use_llm=True)
print("extractor:", res.extractor)
print(json.dumps(res.model_dump(), indent=2, ensure_ascii=False))
