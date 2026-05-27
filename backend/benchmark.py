import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
SPIDER2_DIR = ROOT_DIR / "spider2-lite"
DATASET_PATH = SPIDER2_DIR / "spider2-lite.jsonl"
EVAL_META_PATH = SPIDER2_DIR / "evaluation_suite" / "gold" / "spider2lite_eval.jsonl"
GOLD_SQL_DIR = SPIDER2_DIR / "evaluation_suite" / "gold" / "sql"
LOCAL_DB_DIR = SPIDER2_DIR / "resource" / "databases" / "spider2-localdb"
GITHUB_GOLD_SQL_BASE = "https://raw.githubusercontent.com/RelationalAI/xlang-spider2/main/spider2-lite/evaluation_suite/gold/sql"


def _read_jsonl(path: Path) -> List[dict]:
    items: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@lru_cache(maxsize=1)
def _dataset_rows() -> List[dict]:
    return _read_jsonl(DATASET_PATH)


@lru_cache(maxsize=1)
def _evaluation_meta() -> Dict[str, dict]:
    meta = {}
    for row in _read_jsonl(EVAL_META_PATH):
        meta[row["instance_id"]] = row
    return meta


@lru_cache(maxsize=1)
def _local_db_names() -> set[str]:
    return {path.stem for path in LOCAL_DB_DIR.glob("*.sqlite")}


@lru_cache(maxsize=1)
def _available_gold_ids() -> set[str]:
    return {path.stem for path in GOLD_SQL_DIR.glob("*.sql")}


def _fetch_gold_sql(instance_id: str) -> str:
    GOLD_SQL_DIR.mkdir(parents=True, exist_ok=True)
    sql_path = GOLD_SQL_DIR / f"{instance_id}.sql"
    if sql_path.exists():
        return sql_path.read_text(encoding="utf-8").strip()

    url = f"{GITHUB_GOLD_SQL_BASE}/{instance_id}.sql"
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    sql = response.text.strip()
    sql_path.write_text(sql + ("\n" if not sql.endswith("\n") else ""), encoding="utf-8")
    return sql


def _resolve_db_path(db_name: str) -> Path:
    direct = LOCAL_DB_DIR / f"{db_name}.sqlite"
    if direct.exists():
        return direct

    lower_map = {path.stem.lower(): path for path in LOCAL_DB_DIR.glob("*.sqlite")}
    if db_name.lower() in lower_map:
        return lower_map[db_name.lower()]

    raise FileNotFoundError(f"No local SQLite database found for '{db_name}'")


def _case_from_row(row: dict) -> dict:
    instance_id = row["instance_id"]
    db_name = row["db"]
    case = {
        "instance_id": instance_id,
        "db": db_name,
        "db_path": str(_resolve_db_path(db_name)),
        "question": row["question"],
        "external_knowledge": row.get("external_knowledge"),
        "gold_sql": _fetch_gold_sql(instance_id),
    }
    case.update(_evaluation_meta().get(instance_id, {}))
    return case


@lru_cache(maxsize=1)
def _local_cases() -> List[dict]:
    rows = [
        row
        for row in _dataset_rows()
        if row["db"] in _local_db_names() and row["instance_id"] in _available_gold_ids()
    ]
    rows.sort(key=lambda row: row["instance_id"])
    return [_case_from_row(row) for row in rows]


def list_cases(limit: Optional[int] = None) -> List[dict]:
    cases = _local_cases()
    return cases if limit is None else cases[:limit]


def sample_cases(limit: int = 3) -> List[dict]:
    return [
        {
            "instance_id": case["instance_id"],
            "db": case["db"],
            "question": case["question"],
            "ignore_order": case.get("ignore_order", False),
            "toks": case.get("toks"),
        }
        for case in list_cases(limit)
    ]


def find_case(instance_id: str) -> Optional[dict]:
    for case in _local_cases():
        if case["instance_id"] == instance_id:
            return case
    return None


def _token_overlap(left: str, right: str) -> float:
    left_tokens = set(re.findall(r"[a-z0-9_]+", left.lower()))
    right_tokens = set(re.findall(r"[a-z0-9_]+", right.lower()))
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def find_case_by_question(question: str) -> Optional[dict]:
    normalized = _normalize(question)
    cases = _local_cases()

    for case in cases:
        if _normalize(case["question"]) == normalized:
            return case

    for case in cases:
        if normalized in _normalize(case["question"]) or _normalize(case["question"]) in normalized:
            return case

    ranked = sorted(((_token_overlap(question, case["question"]), case) for case in cases), key=lambda item: item[0], reverse=True)
    if ranked and ranked[0][0] >= 0.2:
        return ranked[0][1]
    return None


def resolve_case(instance_id: Optional[str] = None, question: Optional[str] = None) -> dict:
    if instance_id:
        case = find_case(instance_id)
        if case is not None:
            return case
    if question:
        case = find_case_by_question(question)
        if case is not None:
            return case
    raise ValueError("Question not found in the Spider2-Lite local benchmark")


BENCHMARK = list_cases()
SAMPLE_CASES = sample_cases()
