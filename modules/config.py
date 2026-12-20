
from pathlib import Path


# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

DOCUMENTS_DIR = DATA_DIR / "documents"

MUSIC_KNOWLEDGE_DIR = DATA_DIR / "music_knowledge"

DATABASE_DIR = BASE_DIR / "database"

TESTS_DIR = BASE_DIR / "tests"


# =====================================
# 2. DATABASE CONFIGURATION
# =====================================

COLLECTION_NAME = "melody_ai_knowledge"

VECTOR_DATABASE = "chromadb"


# =====================================
# 3. EMBEDDING CONFIGURATION
# =====================================

EMBEDDING_MODEL = "keepitreal/vietnamese-sbert"

EMBEDDING_DIMENSION = 768

EMBEDDING_BATCH_SIZE = 32


# =====================================
# 4. RETRIEVAL CONFIGURATION
# =====================================

VECTOR_CANDIDATES = 50

KEYWORD_CANDIDATES = 50

DEFAULT_TOP_K = 5


# =====================================
# 5. RERANKING CONFIGURATION
# =====================================

RRF_K = 60

RRF_WEIGHT = 0.35

KEYWORD_WEIGHT = 0.25

COVERAGE_WEIGHT = 0.40


# =====================================
# 6. DOCUMENT CONFIGURATION
# =====================================

SUPPORTED_DOCUMENT_FORMATS = [".pdf"]

DOCUMENT_ENCODING = "utf-8"


# =====================================
# 7. KNOWLEDGE CONFIGURATION
# =====================================

SUPPORTED_KNOWLEDGE_FORMATS = [".json"]

KNOWLEDGE_LANGUAGE = "vi"
