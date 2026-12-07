"""Load raw CSVs into DuckDB and build the claim feature table with SQL."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from claims_intel.config import DB_PATH, RAW_DIR, SQL_DIR

TABLES = ["payers", "providers", "patients", "claims", "remits", "code_crosswalk"]

# Medical codes are identifiers, not numbers: keep them as text so "99214" and "0001U" both survive.
CODE_COLUMNS = {"cpt_code", "icd10_code", "place_of_service", "denial_reason_code"}


def build(raw_dir: Path = RAW_DIR, db_path: Path = DB_PATH) -> int:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(db_path)) as con:
        for t in TABLES:
            path = raw_dir / f"{t}.csv"
            columns = pd.read_csv(path, nrows=0).columns
            codes = [c for c in columns if c in CODE_COLUMNS]
            types = ", types={" + ", ".join(f"'{c}': 'VARCHAR'" for c in codes) + "}" if codes else ""
            con.execute(
                f"CREATE OR REPLACE TABLE {t} AS SELECT * FROM read_csv(?, header=true{types})",
                [str(path)],
            )
        con.execute((SQL_DIR / "features.sql").read_text())
        return con.execute("SELECT COUNT(*) FROM claim_features").fetchone()[0]


def load_features(db_path: Path = DB_PATH) -> pd.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.execute("SELECT * FROM claim_features").df()


def main() -> None:
    n = build()
    print(f"built claim_features with {n:,} rows in {DB_PATH}")


if __name__ == "__main__":
    main()
