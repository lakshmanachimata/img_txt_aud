import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["SKIP_MODEL_LOAD"] = "1"
os.environ["API_KEY"] = "test-key-value-123"
os.environ["HOST"] = "127.0.0.1"
os.environ["DATA_DIR"] = str(ROOT / "data" / "pytest")
os.environ["VISION_MODEL"] = "qwen2.5vl:32b"
os.environ["RETENTION_MINUTES"] = "60"
os.environ["MAX_PAGES"] = "40"
