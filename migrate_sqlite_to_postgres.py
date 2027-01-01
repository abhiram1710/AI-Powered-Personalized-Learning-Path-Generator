"""Manual one-time SQLite -> PostgreSQL migration helper."""
from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

ROOT = Path(__file__).resolve().parent
APP_DIR = ROOT / "AI POWERED PERSONALISED LEARNING PATH GENERATOR"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import auth_db

TABLES = [
    "users",
    "user_profiles",
    "skill_gaps",
    "course_recommendations",
    "learning_path",
    "quizzes",
    "quiz_results",
    "progress",
    "quiz_answers",
    "password_reset_tokens",
    "completed_courses",
    "courses",
]


def get_postgres_url():
    value = os.getenv("DATABASE_URL", "").strip()
    if value:
        return value
    secrets_path = ROOT / ".streamlit" / "secrets.toml"
    if secrets_path.exists():
        with secrets_path.open("rb") as handle:
            data = tomllib.load(handle)
        value = str(data.get("database", {}).get("url", "")).strip()
        if value:
            return value
    raise RuntimeError("No PostgreSQL URL found. Set DATABASE_URL or add database.url in .streamlit/secrets.toml")


def ensure_sqlite_source(path: Path):
    sqlite_db = path if path.exists() else ROOT / "learning.db"
    if not sqlite_db.exists():
        raise FileNotFoundError(f"SQLite database not found at {sqlite_db}")
    return sqlite_db


def build_upsert_sql(table: str, columns):
    conflict_key = "id" if "id" in columns else "course_id" if table == "courses" else "token_hash" if table == "password_reset_tokens" else "user_id"
    assignments = ", ".join(f"{column}=EXCLUDED.{column}" for column in columns if column != conflict_key)
    return (
        f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('%s' for _ in columns)}) "
        f"ON CONFLICT ({conflict_key}) DO UPDATE SET {assignments}"
    )


def migrate():
    sqlite_path = ensure_sqlite_source(ROOT / "learning.db")
    postgres_url = get_postgres_url()

    auth_db.database_backend = lambda: "postgresql"
    auth_db._database_url = lambda: postgres_url
    auth_db.init_db()

    with sqlite3.connect(sqlite_path) as sqlite_conn:
        sqlite_conn.row_factory = sqlite3.Row
        with auth_db.connect() as pg_db:
            for table in TABLES:
                rows = sqlite_conn.execute(f"SELECT * FROM {table}").fetchall()
                if not rows:
                    continue
                columns = list(rows[0].keys())
                sql = build_upsert_sql(table, columns)
                for row in rows:
                    values = tuple(row[column] for column in columns)
                    pg_db.execute(sql, values)
            pg_db.commit()

    print(f"Migrated SQLite database from {sqlite_path} to PostgreSQL successfully.")


if __name__ == "__main__":
    migrate()
