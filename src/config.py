
import os
from pathlib import Path
from dotenv import load_dotenv

# Project root directory
ROOT = Path(__file__).resolve().parent.parent

# Load environment variables
load_dotenv(ROOT / ".env")


# Azure infrastructure
OPENAI_ENDPOINT = os.environ["AZURE_OPENAI_ENDPOINT"]
SEARCH_ENDPOINT = os.environ["AZURE_SEARCH_ENDPOINT"]
STORAGE_ACCOUNT = os.environ["AZURE_STORAGE_ACCOUNT"]


# AI models
EMBEDDING_MODEL = os.environ["EMBEDDING_MODEL"]
LLM_MODEL = os.environ["LLM_MODEL"]

DIMENSIONS = int(
    os.getenv("EMBEDDING_DIMENSIONS", "512")
)


# Retrieval configuration
INDEX_NAME = os.getenv("SEARCH_INDEX", "audit-section")
TOP_K = int(os.getenv("TOP_K", "5"))
VECTOR_K = int(os.getenv("VECTOR_K", "50"))


# Indexing configuration
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "64"))


# Local data paths
DATA_DIR = ROOT / "data"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
CHUNKS_DIR = SILVER_DIR / "chunks"
CACHE_PATH = SILVER_DIR / "embeddings.db"


# Backend URL
API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)
