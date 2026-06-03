import os
import sqlite3
from contextlib import contextmanager
from typing import Any

import pandas as pd

from src.config import Config


class EvalStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or Config.EVAL_DB_PATH
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self._ensure_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_runs (
                    run_id TEXT PRIMARY KEY,
                    timestamp TEXT,
                    model TEXT,
                    total_cases INTEGER,
                    avg_faithfulness REAL,
                    avg_relevance REAL,
                    avg_completeness REAL,
                    avg_citation_accuracy REAL,
                    avg_grounding_pct REAL,
                    pass_rate REAL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_cases (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    case_id TEXT,
                    question TEXT,
                    source_type TEXT,
                    faithfulness REAL,
                    relevance REAL,
                    completeness REAL,
                    citation_accuracy REAL,
                    grounding_pct REAL,
                    passed INTEGER,
                    latency_s REAL,
                    FOREIGN KEY (run_id) REFERENCES benchmark_runs(run_id)
                )
                """
            )
            self._ensure_column(conn, "benchmark_runs", "avg_citation_accuracy REAL")
            self._ensure_column(conn, "benchmark_runs", "avg_grounding_pct REAL")
            self._ensure_column(conn, "benchmark_cases", "citation_accuracy REAL")
            self._ensure_column(conn, "benchmark_cases", "grounding_pct REAL")

    def _ensure_column(self, conn: sqlite3.Connection, table: str, column_sql: str) -> None:
        column_name = column_sql.split()[0]
        columns = self._table_columns(conn, table)
        if column_name not in columns:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column_sql}")

    def _table_columns(self, conn: sqlite3.Connection, table: str) -> list[str]:
        rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
        return [row[1] for row in rows]

    def _insert_row(self, conn: sqlite3.Connection, table: str, payload: dict[str, Any], replace: bool = False) -> None:
        columns = self._table_columns(conn, table)
        filtered = {key: payload.get(key) for key in columns if key in payload}
        if not filtered:
            return
        column_sql = ", ".join(filtered.keys())
        placeholder_sql = ", ".join([":" + key for key in filtered.keys()])
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        conn.execute(f"{verb} INTO {table} ({column_sql}) VALUES ({placeholder_sql})", filtered)

    def record_run(self, payload: dict[str, Any]) -> None:
        with self._connect() as conn:
            self._insert_row(conn, "benchmark_runs", payload, replace=True)

    def record_cases(self, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with self._connect() as conn:
            for row in rows:
                self._insert_row(conn, "benchmark_cases", row, replace=False)

    def list_runs(self) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_runs ORDER BY timestamp DESC, run_id DESC"
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def list_cases(self, run_id: str) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM benchmark_cases WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
        return pd.DataFrame([dict(row) for row in rows])

    def get_latest_run_id(self) -> str | None:
        runs = self.list_runs()
        if runs.empty:
            return None
        return str(runs.iloc[0]["run_id"])

    def get_previous_run_id(self, run_id: str) -> str | None:
        runs = self.list_runs()
        if runs.empty:
            return None
        run_ids = [str(value) for value in runs["run_id"].tolist()]
        if run_id not in run_ids:
            return run_ids[0] if run_ids else None
        index = run_ids.index(run_id)
        if index + 1 >= len(run_ids):
            return None
        return run_ids[index + 1]