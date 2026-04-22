import os
from pathlib import Path

# --- Application Metadata ---
APP_NAME = "PaperMind AI"
APP_VERSION = "2.0.0"
APP_TAGLINE = "Elite NLP Research Paper Intelligence"

# --- Directory Structure ---
BASE_DIR = Path(__file__).parent
UPLOAD_DIR = BASE_DIR / "uploads"
EXPORT_DIR = BASE_DIR / "exports"
DATA_DIR = BASE_DIR / "data"

for d in [UPLOAD_DIR, EXPORT_DIR, DATA_DIR]:
    d.mkdir(exist_ok=True)

# --- NLP Settings ---
SPACY_MODEL = "en_core_web_sm"
TOP_KEYWORDS = 20
MAX_FILE_SIZE_MB = 30

# --- Summarization ---
# Use extractive NLP by default (fast). 
# Set to True if transformers/torch are installed and 8GB+ RAM available.
ENABLE_ABSTRACTIVE = True 
SUMMARIZER_MODEL = "facebook/bart-large-cnn"

# --- UI Settings ---
THEMES = ["Dark", "Light"]
DEFAULT_THEME = "Dark"

# --- Security ---
DB_PATH = "analyzer.db"
