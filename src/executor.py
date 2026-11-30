"""
executor.py
------------
Runs a validated SQL string against the local SQLite store and returns the
result as a pandas DataFrame, plus the row count actually returned (useful
for the insight LLM to know if results were truncated by the row cap).
"""

import sqlite3
from dataclasses import dataclass

import pandas as pd

from sql_guard import validate, SQLValidationError


@dataclass
class QueryResult:
    sql: str
    dataframe: pd.DataFrame
    row_count: int
    error: str | None = None


def run_query(db_path: str, sql: str) -> QueryResult:
    try:
        safe_sql = validate(sql)
    except SQLValidationError as e:
        return QueryResult(sql=sql, dataframe=pd.DataFrame(), row_count=0, error=str(e))

    conn = sqlite3.connect(db_path)
    try:
        df = pd.read_sql_query(safe_sql, conn)
    except Exception as e:
        return QueryResult(sql=safe_sql, dataframe=pd.DataFrame(), row_count=0, error=str(e))
    finally:
        conn.close()

    return QueryResult(sql=safe_sql, dataframe=df, row_count=len(df), error=None)


if __name__ == "__main__":
    db = "../data/delivery.db"
    result = run_query(db, "SELECT model, COUNT(*) AS units FROM deliveries GROUP BY model ORDER BY units DESC LIMIT 5")
    print("SQL run:", result.sql)
    print("Error:", result.error)
    print(result.dataframe)

    bad_result = run_query(db, "DROP TABLE deliveries")
    print("\nBlocked query error:", bad_result.error)
