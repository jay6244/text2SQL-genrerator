import json
import math
import os
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, TypedDict

import requests
from langgraph.graph import END, START, StateGraph
from sentence_transformers import SentenceTransformer

from benchmark import BENCHMARK, SAMPLE_CASES, find_case, resolve_case, sample_cases
from schema_meta import execute_query, format_schema_text, introspect_schema

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_GENERATE_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e4b")
OLLAMA_FALLBACK_MODEL = os.environ.get("OLLAMA_FALLBACK_MODEL", "mistral:latest")
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_TIMEOUT = int(os.environ.get("OLLAMA_TIMEOUT", "120"))
SCHEMA_TOP_K = int(os.environ.get("SCHEMA_TOP_K", "6"))
ALLOW_EMPTY_RESULT = os.environ.get("ALLOW_EMPTY_RESULT", "0") == "1"

FORBIDDEN_SQL = (
    "DROP",
    "DELETE",
    "INSERT",
    "UPDATE",
    "ALTER",
    "CREATE",
    "ATTACH",
    "DETACH",
    "PRAGMA",
    "VACUUM",
    "REINDEX",
)


class PipelineState(TypedDict, total=False):
    instance_id: str
    db: str
    db_path: str
    question: str
    case: dict
    max_refinements: int
    refinement_count: int
    schema_info: dict
    plan: dict
    sql: str
    validation: dict
    steps: list
    error_history: list
    success: bool
    result: dict
    final_sql: str


def _post_json(url: str, payload: dict) -> dict:
    response = requests.post(url, json=payload, timeout=OLLAMA_TIMEOUT)
    response.raise_for_status()
    return response.json()


def call_ollama_generate(
    prompt: str,
    *,
    temperature: float = 0.1,
    num_predict: int = 1024,
    model: Optional[str] = None,
) -> str:
    payload = {
        "model": model or OLLAMA_GENERATE_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    data = _post_json(f"{OLLAMA_URL}/api/generate", payload)
    return data.get("response", "").strip()


def call_ollama_generate_with_fallback(prompt: str, *, temperature: float = 0.1, num_predict: int = 1024) -> str:
    models = [OLLAMA_GENERATE_MODEL]
    if OLLAMA_FALLBACK_MODEL and OLLAMA_FALLBACK_MODEL not in models:
        models.append(OLLAMA_FALLBACK_MODEL)

    last_response = ""
    for model in models:
        response = call_ollama_generate(prompt, temperature=temperature, num_predict=num_predict, model=model)
        if response:
            return response
        last_response = response
    return last_response


def _looks_truncated_sql(sql: str) -> bool:
    text = sql.strip()
    if not text:
        return True
    if text.count("(") > text.count(")"):
        return True
    if text.count("'") % 2 == 1 or text.count('"') % 2 == 1:
        return True
    if text.rstrip().upper().endswith((
        "AS",
        "FROM",
        "WHERE",
        "JOIN",
        "AND",
        "OR",
        "ON",
        "SELECT",
        "WITH",
        ",",
        "+",
        "-",
        "*",
        "/",
        "=",
    )):
        return True
    return False


def call_ollama_embeddings(text: str) -> Optional[List[float]]:
    payload = {"model": OLLAMA_EMBED_MODEL, "prompt": text}
    endpoints = (f"{OLLAMA_URL}/api/embeddings", f"{OLLAMA_URL}/api/embed")
    last_error = None
    for endpoint in endpoints:
        try:
            data = _post_json(endpoint, payload)
            embedding = data.get("embedding") or data.get("embeddings")
            if embedding:
                if isinstance(embedding[0], list):
                    return embedding[0]
                return embedding
        except Exception as exc:
            last_error = exc
    if last_error is not None:
        return None
    return None


def extract_json(raw: str) -> Optional[dict]:
    text = re.sub(r"```(?:json)?|```", "", raw, flags=re.IGNORECASE).strip()
    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


def _strip_code_fences(text: str) -> str:
    return re.sub(r"```(?:sql)?|```", "", text, flags=re.IGNORECASE).strip()


def clean_sql(raw: str) -> str:
    text = _strip_code_fences(raw)
    if not text:
        return ""

    match = re.search(r"(?is)\b(with|select)\b[\s\S]*", text)
    if match:
        text = match.group(0).strip()

    if ";" in text[:-1]:
        text = text.split(";", 1)[0].strip()

    if not text.endswith(";"):
        text += ";"
    return text


def normalize_sqlite_dialect(sql: str) -> str:
    text = sql
    text = re.sub(r"EXTRACT\s*\(\s*MONTH\s+FROM\s+([^)]+)\)", r"strftime('%m', \1)", text, flags=re.IGNORECASE)
    text = re.sub(r"EXTRACT\s*\(\s*YEAR\s+FROM\s+([^)]+)\)", r"strftime('%Y', \1)", text, flags=re.IGNORECASE)
    text = re.sub(r"DATE_TRUNC\s*\(\s*'month'\s*,\s*([^)]+)\)", r"strftime('%Y-%m-01', \1)", text, flags=re.IGNORECASE)
    text = re.sub(r"DATE_TRUNC\s*\(\s*'year'\s*,\s*([^)]+)\)", r"strftime('%Y-01-01', \1)", text, flags=re.IGNORECASE)
    text = re.sub(r"\bILIKE\b", "LIKE", text, flags=re.IGNORECASE)
    text = re.sub(r"::\s*DATE\b", "", text, flags=re.IGNORECASE)
    return clean_sql(text)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def _cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def _lexical_score(question: str, doc: str) -> float:
    q_tokens = set(_tokenize(question))
    d_tokens = set(_tokenize(doc))
    if not q_tokens or not d_tokens:
        return 0.0
    return len(q_tokens & d_tokens) / len(q_tokens)


def _question_table_hints(question: str, table_names: List[str]) -> List[str]:
    q = question.lower()
    available = set(table_names)
    hints: List[str] = []

    def add(table: str) -> None:
        if table in available and table not in hints:
            hints.append(table)

    if "customer_unique_id" in q or ("customer" in q and ("unique" in q or "identifier" in q)):
        add("customers")
    if any(token in q for token in ("payment", "average payment", "aov")):
        add("order_payments")
    if any(token in q for token in ("sales", "spend", "spent", "price")):
        add("order_items")
    if "order" in q or "delivered" in q or "purchase" in q:
        add("orders")

    if "given name" in q or "given names" in q or "player name" in q:
        add("player")
    if any(token in q for token in ("games played", "home runs", "runs", "hits", "batting")):
        add("batting")
    if "postseason" in q or "playoff" in q:
        add("batting_postseason")

    return hints


@lru_cache(maxsize=64)
def _schema_documents(db_path: str) -> List[dict]:
    schema = introspect_schema(db_path)
    docs: List[dict] = []
    for table in schema["tables"]:
        columns = ", ".join(column["name"] for column in table["columns"])
        fks = table.get("foreign_keys", [])
        fk_text = "; ".join(f"{fk['from']} -> {fk['table']}.{fk['to']}" for fk in fks) if fks else "none"
        docs.append(
            {
                "id": f"table:{table['name']}",
                "kind": "table",
                "table": table["name"],
                "text": f"Table {table['name']}. Columns: {columns}. Foreign keys: {fk_text}.",
            }
        )
    for rel in schema["relationships"]:
        docs.append(
            {
                "id": f"relationship:{rel}",
                "kind": "relationship",
                "table": None,
                "text": f"Relationship {rel}.",
            }
        )
    return docs


def _focused_schema_text(schema: dict, table_names: List[str]) -> str:
    if not table_names:
        return schema.get("schema_text", "")

    selected = set(table_names)
    lines = [f"Database: {schema['db_name']}", "Tables:"]
    for table in schema["tables"]:
        if table["name"] not in selected:
            continue
        lines.append(f"Table: {table['name']}")
        for column in table["columns"]:
            column_type = column["type"] or "TEXT"
            lines.append(f"  - {column['name']} ({column_type})")
        fk_rows = table.get("foreign_keys", [])
        if fk_rows:
            lines.append("  Foreign keys:")
            for fk in fk_rows:
                lines.append(f"    {table['name']}.{fk['from']} -> {fk['table']}.{fk['to']}")
        lines.append("")
    return "\n".join(lines).strip()


def _schema_contract(schema: dict, table_names: List[str], join_hints: List[str]) -> dict:
    selected = set(table_names)
    tables: List[dict] = []
    for table in schema["tables"]:
        if table["name"] not in selected:
            continue
        tables.append(
            {
                "name": table["name"],
                "columns": [column["name"] for column in table["columns"]],
                "foreign_keys": [
                    {
                        "from": fk["from"],
                        "table": fk["table"],
                        "to": fk["to"],
                    }
                    for fk in table.get("foreign_keys", [])
                ],
            }
        )

    return {
        "db_name": schema["db_name"],
        "allowed_tables": [table["name"] for table in tables],
        "tables": tables,
        "join_hints": join_hints,
    }


class SchemaRetriever:
    def __init__(self) -> None:
        self._embedding_model = self._load_embedding_model()
        self._use_ollama_embeddings = self._embedding_model is None
        self._doc_vectors: dict[tuple[str, str], Optional[List[float]]] = {}

    def _load_embedding_model(self) -> Optional[SentenceTransformer]:
        try:
            return SentenceTransformer(EMBEDDING_MODEL)
        except Exception:
            return None

    def _embed(self, text: str) -> Optional[List[float]]:
        if self._embedding_model is not None:
            try:
                vector = self._embedding_model.encode(text, normalize_embeddings=True)
                return vector.tolist() if hasattr(vector, "tolist") else list(vector)
            except Exception:
                self._embedding_model = None

        if not self._use_ollama_embeddings:
            return None

        vector = call_ollama_embeddings(text)
        if vector is None:
            self._use_ollama_embeddings = False
        return vector

    def _doc_vector(self, db_path: str, doc: dict) -> Optional[List[float]]:
        key = (db_path, doc["id"])
        if key not in self._doc_vectors:
            self._doc_vectors[key] = self._embed(doc["text"])
        return self._doc_vectors[key]

    def retrieve(self, case: dict, top_k: int = SCHEMA_TOP_K) -> dict:
        db_path = case["db_path"]
        question = case["question"]
        schema = introspect_schema(db_path)
        query_vector = self._embed(question)
        docs = _schema_documents(db_path)
        hinted_tables = _question_table_hints(question, schema["table_names"])

        scored: List[tuple[float, dict]] = []
        for doc in docs:
            lexical = _lexical_score(question, doc["text"])
            doc_vector = self._doc_vector(db_path, doc) if query_vector is not None else None
            embedding_score = _cosine_similarity(query_vector, doc_vector) if query_vector is not None and doc_vector is not None else 0.0
            score = 0.75 * embedding_score + 0.25 * lexical
            if doc["kind"] == "table" and doc["table"] in hinted_tables:
                score += 1.0
            if doc["kind"] == "table" and "postseason" in str(doc["table"]).lower() and "postseason" not in question.lower():
                score -= 0.35
            scored.append((score, doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        top_docs = scored[:top_k]

        selected_tables: List[str] = []
        selected_columns: List[str] = []
        selected_relationships: List[str] = []

        for table_name in hinted_tables:
            if table_name not in selected_tables:
                selected_tables.append(table_name)
                table_meta = next(table for table in schema["tables"] if table["name"] == table_name)
                selected_columns.extend(f"{table_name}.{column['name']}" for column in table_meta["columns"])

        for _, doc in top_docs:
            if doc["kind"] == "table" and doc["table"] not in selected_tables:
                selected_tables.append(doc["table"])
                table_meta = next(table for table in schema["tables"] if table["name"] == doc["table"])
                selected_columns.extend(f"{doc['table']}.{column['name']}" for column in table_meta["columns"])
            if doc["kind"] == "relationship":
                selected_relationships.append(doc["text"].replace("Relationship ", "").rstrip("."))

        for rel in schema["relationships"]:
            if any(table in rel for table in selected_tables) and rel not in selected_relationships:
                selected_relationships.append(rel)

        focused_tables = list(selected_tables)
        for rel in selected_relationships:
            parts = re.findall(r"[A-Za-z0-9_]+", rel)
            for part in parts:
                if part in schema["table_names"] and part not in focused_tables:
                    focused_tables.append(part)

        focused_schema_text = _focused_schema_text(schema, focused_tables)
        schema_contract = _schema_contract(schema, focused_tables, selected_relationships)

        return {
            "db_name": schema["db_name"],
            "db_path": db_path,
            "schema_text": format_schema_text(schema),
            "focused_schema_text": focused_schema_text,
            "schema_contract": schema_contract,
            "matches": [
                {
                    "id": doc["id"],
                    "kind": doc["kind"],
                    "table": doc["table"],
                    "score": round(score, 4),
                    "text": doc["text"],
                }
                for score, doc in top_docs
            ],
            "relevant_tables": selected_tables,
            "relevant_columns": selected_columns,
            "join_conditions": selected_relationships,
            "reasoning": "Retrieved the most relevant schema pieces for this Spider2-Lite database.",
        }


SCHEMA_RETRIEVER = SchemaRetriever()


def _append_step(state: PipelineState, agent: str, status: str, output: dict, message: str) -> PipelineState:
    steps = list(state.get("steps", []))
    steps.append(
        {
            "agent": agent,
            "status": status,
            "output": output,
            "message": message,
        }
    )
    return {**state, "steps": steps}


def _heuristic_plan(question: str, schema_info: dict) -> dict:
    q = question.lower()
    tables = schema_info.get("relevant_tables", [])
    plan = {
        "intent": "Answer the question with the retrieved schema",
        "tables": tables,
        "joins": list(schema_info.get("join_conditions", [])),
        "filters": [],
        "group_by": [],
        "order_by": [],
        "limit": None,
        "requires_subquery": False,
        "notes": "Fallback plan used because the planner response was not valid JSON.",
    }

    top_match = re.search(r"\btop\s+(\d+)\b", q)
    if top_match:
        plan["limit"] = int(top_match.group(1))
    if any(token in q for token in ("each ", "per ", "for every")):
        plan["group_by"].append("group by the natural entity mentioned in the question")
    if any(token in q for token in ("highest", "most", "largest", "max")):
        plan["order_by"].append("sort descending by the requested measure")
    if any(token in q for token in ("lowest", "smallest", "min")):
        plan["order_by"].append("sort ascending by the requested measure")
    if any(token in q for token in ("between", "after", "before", "during", "in ")):
        plan["filters"].append("apply the relevant time or value filter")
    return plan


def _planner_prompt(question: str, schema_info: dict) -> str:
    return f"""You are a SQL planning agent.
Return JSON only.

Question:
{question}

Relevant schema:
{json.dumps(schema_info, indent=2)}

Output schema:
{{
  "intent": "short description",
  "tables": ["table1", "table2"],
  "joins": ["join condition"],
  "filters": ["filter condition"],
  "group_by": ["column or expression"],
  "order_by": ["ordering"],
  "limit": 3,
  "requires_subquery": true,
  "notes": "short note"
}}

Rules:
- Use only the retrieved tables.
- Keep the plan concise and SQLite-friendly.
- Return JSON only."""


def _generate_plan(question: str, schema_info: dict) -> dict:
    raw = call_ollama_generate(_planner_prompt(question, schema_info), temperature=0.1, num_predict=800)
    parsed = extract_json(raw)
    if not parsed:
        return _heuristic_plan(question, schema_info)

    parsed.setdefault("tables", schema_info.get("relevant_tables", []))
    parsed.setdefault("joins", list(schema_info.get("join_conditions", [])))
    parsed.setdefault("filters", [])
    parsed.setdefault("group_by", [])
    parsed.setdefault("order_by", [])
    parsed.setdefault("limit", None)
    parsed.setdefault("requires_subquery", False)
    parsed.setdefault("notes", "")
    return parsed


def _sql_prompt(question: str, schema_info: dict, plan: dict) -> str:
    schema_contract = schema_info.get("schema_contract", {})
    schema_text = schema_info.get("focused_schema_text", schema_info.get("schema_text", ""))
    return f"""You are a SQLite query generator.
Return SQL only. No markdown. No explanation. No code fences.

Question:
{question}

Plan:
{json.dumps(plan, indent=2)}

Schema contract:
{json.dumps(schema_contract, indent=2)}

Readable schema:
{schema_text}

Rules:
- Use SQLite syntax only.
- Return a single read-only SELECT query. WITH clauses are allowed if needed.
- Never use INSERT, UPDATE, DELETE, DROP, CREATE, ALTER, ATTACH, DETACH, PRAGMA, or multiple statements.
- Prefer explicit joins and simple aliases.
- Do not reference a table alias outside the CTE or SELECT block where it is defined.
- If you need a value in a later CTE, project it in an earlier CTE first and then use the CTE alias.
- Write the full query from scratch. Do not copy broken SQL structure from earlier attempts.
- Use only the exact table names and column names listed in the schema contract.
- Do not invent helper tables, helper columns, or summary columns that are not in the schema contract.
- Do not add comments or prose inside the SQL output.
- Use SQLite date functions such as strftime when needed.
- End the query with a semicolon.

SQL:
"""


def _generate_sql(question: str, schema_info: dict, plan: dict) -> str:
    raw = call_sql_generation(
        _sql_prompt(question, schema_info, plan),
        call_ollama_generate_with_fallback,
        temperature=0.0,
        num_predict=1600,
    )
    if _looks_truncated_sql(raw):
        raw = call_sql_generation(
            _sql_prompt(question, schema_info, plan),
            call_ollama_generate_with_fallback,
            temperature=0.0,
            num_predict=2000,
        )
    return normalize_sqlite_dialect(raw)


def _refine_prompt(question: str, schema_info: dict, plan: dict, sql: str, error: str, attempt: int) -> str:
    schema_contract = schema_info.get("schema_contract", {})
    schema_text = schema_info.get("focused_schema_text", schema_info.get("schema_text", ""))
    recent_errors = schema_info.get("recent_errors", [])
    return f"""You are a SQLite query critic and fixer.
Return corrected SQL only.

Question:
{question}

Plan:
{json.dumps(plan, indent=2)}

Schema contract:
{json.dumps(schema_contract, indent=2)}

Readable schema:
{schema_text}

Broken SQL:
{sql}

Error:
{error}

Recent errors:
{json.dumps(recent_errors, indent=2)}

Rules:
- Fix the specific issue.
- Keep it as a single read-only query.
- Use SQLite syntax only.
- Do not keep broken aliases from the previous query if they were the source of the error.
- If the previous SQL was truncated or incomplete, rewrite the whole query from scratch.
- If the error says the query returned 0 rows, reconsider the table choice and rewrite from scratch using the exact schema contract.
- Do not reference a table alias outside the CTE or SELECT block where it is defined.
- Use only the exact table names and column names listed in the schema contract.
- Do not invent helper tables, helper columns, or summary columns that are not in the schema contract.
- Do not add comments or prose inside the SQL output.
- End with a semicolon.

Attempt: {attempt}
SQL:
"""


def _refine_sql(question: str, schema_info: dict, plan: dict, sql: str, error: str, attempt: int) -> str:
    use_groq = should_use_groq_fallback(attempt)
    raw = call_sql_generation(
        _refine_prompt(question, schema_info, plan, sql, error, attempt),
        call_ollama_generate_with_fallback,
        temperature=0.0,
        num_predict=1600,
        prefer_groq=use_groq,
    )
    if _looks_truncated_sql(raw) or "no such column" in error.lower() or "incomplete input" in error.lower():
        raw = call_sql_generation(
            _refine_prompt(question, schema_info, plan, sql, error, attempt),
            call_ollama_generate_with_fallback,
            temperature=0.0,
            num_predict=2200,
            prefer_groq=use_groq,
        )
    return normalize_sqlite_dialect(raw)


def _is_read_only_sql(sql: str) -> tuple[bool, str]:
    normalized = sql.strip()
    if not normalized:
        return False, "Empty SQL query"

    upper = normalized.upper()
    if ";" in normalized[:-1]:
        return False, "Multiple SQL statements are not allowed"

    stripped = normalized.lstrip().upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH")):
        return False, "Query must be a read-only SELECT statement"

    for keyword in FORBIDDEN_SQL:
        if keyword in upper:
            return False, f"Forbidden operation detected: {keyword}"

    return True, ""


def validate_sql(sql: str, db_path: str) -> dict:
    normalized = normalize_sqlite_dialect(sql)
    allowed, reason = _is_read_only_sql(normalized)
    if not allowed:
        return {"valid": False, "error": reason, "result": None, "sql": normalized}

    result = execute_query(normalized.rstrip(";"), db_path)
    if result["success"]:
        if result["row_count"] == 0 and not ALLOW_EMPTY_RESULT:
            return {
                "valid": False,
                "error": "Query executed successfully but returned 0 rows",
                "result": result,
                "sql": normalized,
            }
        return {"valid": True, "error": None, "result": result, "sql": normalized}
    return {"valid": False, "error": result["error"], "result": None, "sql": normalized}


def _resolve_input(instance_id: Optional[str] = None, question: Optional[str] = None) -> dict:
    if instance_id:
        case = find_case(instance_id)
        if case is not None:
            return case
    if question:
        case = resolve_case(question=question)
        return case
    raise ValueError("A Spider2-Lite instance_id or exact benchmark question is required")


def schema_retrieval_node(state: PipelineState) -> PipelineState:
    case = state["case"]
    schema_info = SCHEMA_RETRIEVER.retrieve(case)
    return _append_step(
        {**state, "schema_info": schema_info},
        "Schema Retrieval",
        "done",
        schema_info,
        "Retrieved the most relevant schema tables and relationships.",
    )


def query_planner_node(state: PipelineState) -> PipelineState:
    question = state["question"]
    schema_info = state["schema_info"]
    plan = _generate_plan(question, schema_info)
    return _append_step(
        {**state, "plan": plan},
        "Query Planner",
        "done",
        plan,
        "Prepared the query strategy before SQL generation.",
    )


def sql_generation_node(state: PipelineState) -> PipelineState:
    question = state["question"]
    schema_info = state["schema_info"]
    plan = state["plan"]
    sql = _generate_sql(question, schema_info, plan)
    return _append_step(
        {**state, "sql": sql},
        "SQL Generator",
        "done",
        {"sql": sql},
        "Generated the first SQL draft.",
    )


def validation_node(state: PipelineState) -> PipelineState:
    sql = state["sql"]
    db_path = state["db_path"]
    validation = validate_sql(sql, db_path)
    next_state = {**state, "validation": validation}
    if not validation["valid"]:
        error_history = list(state.get("error_history", []))
        error_history.append(validation.get("error", "unknown error"))
        next_state["error_history"] = error_history
        next_state["schema_info"] = {
            **state.get("schema_info", {}),
            "recent_errors": error_history[-3:],
        }
    if validation["valid"]:
        next_state["success"] = True
        next_state["result"] = validation["result"]
        next_state["final_sql"] = validation["sql"]
    return _append_step(
        next_state,
        "Validator",
        "done",
        {
            "valid": validation["valid"],
            "error": validation.get("error"),
            "row_count": validation["result"]["row_count"] if validation["valid"] else None,
        },
        "Checked the SQL and executed it on the selected Spider2-Lite database.",
    )


def refinement_node(state: PipelineState) -> PipelineState:
    question = state["question"]
    schema_info = state["schema_info"]
    plan = state["plan"]
    sql = state["sql"]
    error = state["validation"]["error"]
    attempt = state.get("refinement_count", 0) + 1
    refined_sql = _refine_sql(question, schema_info, plan, sql, error, attempt)
    return _append_step(
        {**state, "sql": refined_sql, "refinement_count": attempt},
        "Critic/Refinement",
        "done",
        {"sql": refined_sql, "attempt": attempt, "error": error},
        "Refined the SQL using the validator error message.",
    )


def _build_graph():
    workflow = StateGraph(PipelineState)
    workflow.add_node("schema_retrieval", schema_retrieval_node)
    workflow.add_node("query_planner", query_planner_node)
    workflow.add_node("sql_generation", sql_generation_node)
    workflow.add_node("validation", validation_node)
    workflow.add_node("refinement", refinement_node)

    workflow.add_edge(START, "schema_retrieval")
    workflow.add_edge("schema_retrieval", "query_planner")
    workflow.add_edge("query_planner", "sql_generation")
    workflow.add_edge("sql_generation", "validation")

    def _route_after_validation(state: PipelineState) -> str:
        validation = state.get("validation", {})
        if validation.get("valid"):
            return END
        if state.get("refinement_count", 0) >= state.get("max_refinements", 3):
            return END
        return "refinement"

    workflow.add_conditional_edges("validation", _route_after_validation)
    workflow.add_edge("refinement", "validation")
    return workflow.compile()


GRAPH = _build_graph()


def _finalize_state(state: PipelineState) -> dict:
    validation = state.get("validation", {})
    success = bool(validation.get("valid"))
    result = validation.get("result")
    return {
        "instance_id": state.get("instance_id"),
        "db": state.get("db"),
        "question": state["question"],
        "final_sql": state.get("final_sql", state.get("sql", "")),
        "success": success,
        "result": result,
        "refinement_count": state.get("refinement_count", 0),
        "steps": state.get("steps", []),
        "schema_info": state.get("schema_info", {}),
        "plan": state.get("plan", {}),
        "validation": validation,
    }


def run_pipeline(instance_id: Optional[str] = None, question: Optional[str] = None, max_refinements: int = 6) -> dict:
    case = _resolve_input(instance_id=instance_id, question=question)
    initial_state: PipelineState = {
        "instance_id": case["instance_id"],
        "db": case["db"],
        "db_path": case["db_path"],
        "question": case["question"],
        "case": case,
        "max_refinements": max_refinements,
        "refinement_count": 0,
        "steps": [],
    }
    final_state = GRAPH.invoke(initial_state)
    return _finalize_state(final_state)


def run_pipeline_steps(instance_id: Optional[str] = None, question: Optional[str] = None, max_refinements: int = 6):
    case = _resolve_input(instance_id=instance_id, question=question)
    state: PipelineState = {
        "instance_id": case["instance_id"],
        "db": case["db"],
        "db_path": case["db_path"],
        "question": case["question"],
        "case": case,
        "max_refinements": max_refinements,
        "refinement_count": 0,
        "steps": [],
    }

    yield {
        "type": "start",
        "message": f"Processing Spider2-Lite case {case['instance_id']} on {case['db']}",
        "instance_id": case["instance_id"],
        "db": case["db"],
    }

    yield {
        "type": "agent_start",
        "agent": "Schema Retrieval",
        "description": "Finding the most relevant tables and relationships from the selected Spider2-Lite database.",
        "step": 1,
    }
    state = schema_retrieval_node(state)
    yield {
        "type": "agent_done",
        "agent": "Schema Retrieval",
        "step": 1,
        "output": state["schema_info"],
    }

    yield {
        "type": "agent_start",
        "agent": "Query Planner",
        "description": "Planning the query before SQL generation.",
        "step": 2,
    }
    state = query_planner_node(state)
    yield {"type": "agent_done", "agent": "Query Planner", "step": 2, "output": state["plan"]}

    yield {
        "type": "agent_start",
        "agent": "SQL Generator",
        "description": "Generating the first SQL draft from the plan.",
        "step": 3,
    }
    state = sql_generation_node(state)
    yield {"type": "agent_done", "agent": "SQL Generator", "step": 3, "output": {"sql": state["sql"]}}

    yield {
        "type": "agent_start",
        "agent": "Validator",
        "description": "Checking the SQL and executing it on SQLite.",
        "step": 4,
    }
    state = validation_node(state)
    validation = state["validation"]
    yield {
        "type": "agent_done",
        "agent": "Validator",
        "step": 4,
        "output": {
            "valid": validation["valid"],
            "error": validation.get("error"),
            "row_count": validation["result"]["row_count"] if validation["valid"] else None,
        },
    }

    step = 5
    while not validation["valid"] and state.get("refinement_count", 0) < max_refinements:
        yield {
            "type": "agent_start",
            "agent": "Critic/Refinement",
            "description": f"Repairing SQL after validation error: {validation['error']}",
            "step": step,
        }
        state = refinement_node(state)
        yield {
            "type": "agent_done",
            "agent": "Critic/Refinement",
            "step": step,
            "output": {"sql": state["sql"], "attempt": state["refinement_count"], "error": validation["error"]},
        }
        step += 1

        yield {
            "type": "agent_start",
            "agent": "Validator",
            "description": "Re-validating the repaired SQL.",
            "step": step,
        }
        state = validation_node(state)
        validation = state["validation"]
        yield {
            "type": "agent_done",
            "agent": "Validator",
            "step": step,
            "output": {
                "valid": validation["valid"],
                "error": validation.get("error"),
                "row_count": validation["result"]["row_count"] if validation["valid"] else None,
            },
        }
        step += 1

    final = _finalize_state(state)
    if final["success"]:
        yield {
            "type": "result",
            "success": True,
            "instance_id": final["instance_id"],
            "db": final["db"],
            "final_sql": final["final_sql"],
            "refinement_count": final["refinement_count"],
            "columns": final["result"]["columns"],
            "rows": final["result"]["rows"],
            "row_count": final["result"]["row_count"],
        }
    else:
        yield {
            "type": "result",
            "success": False,
            "instance_id": final["instance_id"],
            "db": final["db"],
            "final_sql": final["final_sql"],
            "refinement_count": final["refinement_count"],
            "error": validation.get("error"),
        }


def sample_questions() -> dict:
    return {"questions": sample_cases()}


# Groq fallback is kept in this file on purpose so the cloud path stays
# easy to find and does not leak into the frontend.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_BASE_URL = os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_TIMEOUT = int(os.environ.get("GROQ_TIMEOUT", str(OLLAMA_TIMEOUT)))
ENABLE_GROQ_FALLBACK = os.environ.get("ENABLE_GROQ_FALLBACK", "1") == "1"
CLOUD_FALLBACK_AFTER_REFINEMENTS = int(os.environ.get("CLOUD_FALLBACK_AFTER_REFINEMENTS", "0"))


def call_groq_generate(prompt: str, *, temperature: float = 0.1, num_predict: int = 1024) -> str:
    if not ENABLE_GROQ_FALLBACK or not GROQ_API_KEY:
        return ""

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You write correct SQLite SQL only. Return only the SQL query, no markdown and no explanation.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        "temperature": temperature,
        "max_completion_tokens": num_predict,
        "n": 1,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        response = requests.post(f"{GROQ_BASE_URL}/chat/completions", headers=headers, json=payload, timeout=GROQ_TIMEOUT)
        response.raise_for_status()
    except requests.RequestException:
        return ""
    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        return ""
    message = choices[0].get("message") or {}
    return (message.get("content") or "").strip()


def call_sql_generation(
    prompt: str,
    local_generate_fn,
    *,
    temperature: float = 0.1,
    num_predict: int = 1024,
    prefer_groq: bool = False,
) -> str:
    if prefer_groq:
        groq_response = call_groq_generate(prompt, temperature=temperature, num_predict=num_predict)
        if groq_response:
            return groq_response

    local_response = local_generate_fn(prompt, temperature=temperature, num_predict=num_predict)
    if local_response:
        return local_response
    return ""


def should_use_groq_fallback(attempt: int) -> bool:
    return ENABLE_GROQ_FALLBACK and bool(GROQ_API_KEY) and attempt > CLOUD_FALLBACK_AFTER_REFINEMENTS
