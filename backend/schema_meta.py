import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List


def _quote_identifier(name: str) -> str:
    return "\"" + name.replace("\"", "\"\"") + "\""


@lru_cache(maxsize=128)
def introspect_schema(db_path: str) -> dict:
    path = Path(db_path)
    if not path.exists():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        tables: List[dict] = []
        relationships: List[str] = []
        schema_lines = [f"Database: {path.stem}", "Tables:"]

        table_rows = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()

        for table_row in table_rows:
            table_name = table_row["name"]
            columns: List[dict] = []
            column_lines: List[str] = []

            table_info = conn.execute(f"PRAGMA table_info({_quote_identifier(table_name)})").fetchall()
            for column in table_info:
                column_meta = {
                    "name": column["name"],
                    "type": column["type"],
                    "notnull": bool(column["notnull"]),
                    "default": column["dflt_value"],
                    "primary_key": bool(column["pk"]),
                }
                columns.append(column_meta)
                column_lines.append(f"- {column_meta['name']} ({column_meta['type'] or 'TEXT'})")

            fk_rows = conn.execute(f"PRAGMA foreign_key_list({_quote_identifier(table_name)})").fetchall()
            foreign_keys: List[dict] = []
            for fk in fk_rows:
                fk_meta = {
                    "from": fk["from"],
                    "table": fk["table"],
                    "to": fk["to"],
                }
                foreign_keys.append(fk_meta)
                relationships.append(f"{table_name}.{fk_meta['from']} -> {fk_meta['table']}.{fk_meta['to']}")

            tables.append(
                {
                    "name": table_name,
                    "columns": columns,
                    "foreign_keys": foreign_keys,
                    "create_sql": table_row["sql"],
                }
            )

            schema_lines.append(f"Table: {table_name}")
            schema_lines.extend(f"  {line}" for line in column_lines)
            if foreign_keys:
                schema_lines.append("  Foreign keys:")
                for fk in foreign_keys:
                    schema_lines.append(f"    {table_name}.{fk['from']} -> {fk['table']}.{fk['to']}")
            schema_lines.append("")

        return {
            "db_name": path.stem,
            "db_path": str(path),
            "tables": tables,
            "table_names": [table["name"] for table in tables],
            "relationships": relationships,
            "schema_text": "\n".join(schema_lines).strip(),
        }
    finally:
        conn.close()


def format_schema_text(schema: dict) -> str:
    return schema.get("schema_text", "")


def execute_query(sql: str, db_path: str) -> dict:
    path = Path(db_path)
    if not path.exists():
        return {"success": False, "error": f"Database not found: {db_path}", "columns": [], "rows": [], "row_count": 0}

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        result_rows = [dict(row) for row in rows]
        return {
            "success": True,
            "error": None,
            "columns": columns,
            "rows": result_rows,
            "row_count": len(result_rows),
        }
    except Exception as exc:
        return {
            "success": False,
            "error": str(exc),
            "columns": [],
            "rows": [],
            "row_count": 0,
        }
    finally:
        conn.close()

