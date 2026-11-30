"""
sql_guard.py
-------------
Validates LLM-generated SQL before it ever touches the database. This is a
mandatory step in any text-to-SQL system: an LLM can hallucinate a DROP
TABLE, an UPDATE, or a query against a table that doesn't exist. None of
that should be possible here.

Rules enforced:
  1. Exactly one statement (no chained/stacked queries via ';').
  2. Must start with SELECT (read-only).
  3. No DDL/DML keywords anywhere (DROP, DELETE, UPDATE, INSERT, ALTER,
     ATTACH, PRAGMA, etc.) even if disguised inside a subquery or comment.
  4. Only references the single known table (`deliveries`).
  5. A row cap is enforced (LIMIT injected if missing) so a malformed query
     can't return the entire table into an LLM prompt by accident.
"""

import re

ALLOWED_TABLE = "deliveries"
MAX_ROWS = 500

FORBIDDEN_KEYWORDS = [
    "DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "ATTACH", "DETACH",
    "PRAGMA", "VACUUM", "REINDEX", "CREATE", "REPLACE", "TRUNCATE",
    "GRANT", "REVOKE",
]


class SQLValidationError(ValueError):
    pass


def _strip_sql_comments(sql: str) -> str:
    sql = re.sub(r"--.*?$", "", sql, flags=re.MULTILINE)
    sql = re.sub(r"/\*.*?\*/", "", sql, flags=re.DOTALL)
    return sql


def validate(sql: str) -> str:
    """
    Returns a cleaned, safe version of the SQL, or raises SQLValidationError.
    """
    if not sql or not sql.strip():
        raise SQLValidationError("Empty SQL.")

    cleaned = _strip_sql_comments(sql).strip()
    # Drop a single trailing semicolon; reject if more than one statement remains
    cleaned = cleaned.rstrip(";").strip()
    if ";" in cleaned:
        raise SQLValidationError("Multiple SQL statements are not allowed.")

    if not re.match(r"^\s*SELECT\b", cleaned, flags=re.IGNORECASE):
        raise SQLValidationError("Only SELECT statements are allowed.")

    upper = cleaned.upper()
    for kw in FORBIDDEN_KEYWORDS:
        if re.search(rf"\b{kw}\b", upper):
            raise SQLValidationError(f"Forbidden keyword detected: {kw}")

    # Table allowlist: every FROM/JOIN target must be the allowed table
    tables_referenced = re.findall(r"\b(?:FROM|JOIN)\s+([a-zA-Z_][a-zA-Z0-9_]*)", cleaned, flags=re.IGNORECASE)
    for t in tables_referenced:
        if t.lower() != ALLOWED_TABLE:
            raise SQLValidationError(f"Query references unknown table: {t}")

    if not tables_referenced:
        raise SQLValidationError("Query does not reference any table.")

    # Enforce a row cap if the model forgot a LIMIT
    if not re.search(r"\bLIMIT\s+\d+\b", upper):
        cleaned = f"{cleaned}\nLIMIT {MAX_ROWS}"

    return cleaned


if __name__ == "__main__":
    good = "SELECT model, COUNT(*) AS n FROM deliveries GROUP BY model ORDER BY n DESC"
    print("OK  :", validate(good))

    bad_cases = [
        "DROP TABLE deliveries",
        "SELECT * FROM deliveries; DROP TABLE deliveries",
        "UPDATE deliveries SET model = 'x'",
        "SELECT * FROM users",
        "",
        "SELECT * FROM deliveries -- ; DELETE FROM deliveries",
    ]
    for case in bad_cases:
        try:
            result = validate(case)
            print("PASSED (check manually):", repr(case)[:60], "-> cleaned to:", repr(result))
        except SQLValidationError as e:
            print("BLOCKED (correctly):     ", repr(case)[:60], "->", e)
