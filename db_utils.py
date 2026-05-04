import pandas as pd
import sqlite3
import sqlalchemy
from sqlalchemy import create_engine, text
import re


def sanitize_column_name(col: str) -> str:
    """Sanitize column names to be SQL-safe."""
    col = col.strip().lower()
    col = re.sub(r"[^\w]", "_", col)
    col = re.sub(r"_+", "_", col)
    col = col.strip("_")
    return col


def load_csv_to_sqlite(df: pd.DataFrame, table_name: str = "data") -> sqlalchemy.engine.Engine:
    """
    Load a pandas DataFrame into an in-memory SQLite database.
    Returns a SQLAlchemy engine connected to that DB.
    """
    # Sanitize column names
    df = df.copy()
    df.columns = [sanitize_column_name(c) for c in df.columns]

    # Try to parse date columns automatically
    for col in df.columns:
        if "date" in col or "time" in col:
            try:
                df[col] = pd.to_datetime(df[col])
            except Exception:
                pass

    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    df.to_sql(table_name, engine, index=False, if_exists="replace")
    return engine


def get_schema_info(engine: sqlalchemy.engine.Engine, table_name: str = "data") -> str:
    """
    Return a human-readable schema description of the table,
    including column names, types, and a few sample values.
    """
    with engine.connect() as conn:
        result = conn.execute(text(f"PRAGMA table_info({table_name})"))
        columns = result.fetchall()

        sample_result = conn.execute(text(f"SELECT * FROM {table_name} LIMIT 3"))
        sample_rows = sample_result.fetchall()
        sample_cols = sample_result.keys()

    schema_lines = [f"Table: {table_name}", "Columns:"]
    for col in columns:
        schema_lines.append(f"  - {col[1]} ({col[2]})")

    schema_lines.append("\nSample rows:")
    for row in sample_rows:
        row_dict = dict(zip(sample_cols, row))
        schema_lines.append(f"  {row_dict}")

    return "\n".join(schema_lines)


def run_query(engine: sqlalchemy.engine.Engine, sql: str) -> pd.DataFrame:
    """Execute a SQL query and return results as a DataFrame."""
    with engine.connect() as conn:
        df = pd.read_sql_query(text(sql), conn)
    return df


def get_table_name(engine: sqlalchemy.engine.Engine) -> str:
    """Return the first table name in the database."""
    with engine.connect() as conn:
        result = conn.execute(text("SELECT name FROM sqlite_master WHERE type='table'"))
        tables = result.fetchall()
    return tables[0][0] if tables else "data"
