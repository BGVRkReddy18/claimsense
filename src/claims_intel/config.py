from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "claims.duckdb"
ARTIFACTS_DIR = ROOT / "artifacts"
SQL_DIR = Path(__file__).resolve().parent / "sql"

# Time-based split: train on the past, validate and test on the future, as in production.
TRAIN_END = "2025-04-01"
VALID_END = "2025-07-01"

# Outcomes arrive at most this many days after submission; history features must look back past it.
ADJUDICATION_LAG_DAYS = 30
