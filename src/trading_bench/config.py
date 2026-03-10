import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATASETS_DIR = Path(__file__).parent / "datasets"
RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini/gemini-2.5-pro")
DEFAULT_CONCURRENCY = 5
DEFAULT_TIMEOUT = 120
