import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agents import run_pipeline
from benchmark import BENCHMARK
from schema_meta import execute_query, introspect_schema


def _normalize_value(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    return value


def _canonical_rows(result: dict, order_sensitive: bool) -> Tuple[List[str], List[Tuple[Any, ...]]]:
    columns = list(result.get("columns", []))
    rows = result.get("rows", []) or []
    normalized: List[Tuple[Any, ...]] = []
    for row in rows:
        normalized.append(tuple(_normalize_value(row.get(column)) for column in columns))
    if not order_sensitive:
        normalized = sorted(normalized)
    return columns, normalized


def compare_result_sets(predicted: dict, gold: dict, order_sensitive: bool) -> bool:
    pred_columns, pred_rows = _canonical_rows(predicted, order_sensitive)
    gold_columns, gold_rows = _canonical_rows(gold, order_sensitive)
    return pred_columns == gold_columns and pred_rows == gold_rows


def _extract_targets_from_gold_sql(case: dict) -> Tuple[List[str], List[str]]:
    schema = introspect_schema(case["db_path"])
    gold_sql = case["gold_sql"].lower()
    expected_tables: List[str] = []
    expected_columns: List[str] = []

    for table in schema["tables"]:
        table_name = table["name"]
        if re.search(rf"\b{re.escape(table_name.lower())}\b", gold_sql):
            expected_tables.append(table_name)
            for column in table["columns"]:
                column_name = column["name"]
                if re.search(rf"\b{re.escape(column_name.lower())}\b", gold_sql):
                    expected_columns.append(f"{table_name}.{column_name}")

    return expected_tables, expected_columns


def score_schema_recall(schema_info: dict, expected_tables: List[str], expected_columns: List[str]) -> Dict[str, float]:
    retrieved_tables = set(schema_info.get("relevant_tables", []))
    retrieved_columns = set(schema_info.get("relevant_columns", []))
    table_recall = len(retrieved_tables & set(expected_tables)) / len(expected_tables) if expected_tables else 1.0
    column_recall = len(retrieved_columns & set(expected_columns)) / len(expected_columns) if expected_columns else 1.0
    return {
        "table_recall": round(table_recall, 4),
        "column_recall": round(column_recall, 4),
        "schema_recall": round((table_recall + column_recall) / 2.0, 4),
    }


def run_benchmark(limit: int | None = 20, max_refinements: int = 3) -> Dict[str, Any]:
    cases = BENCHMARK if limit is None else BENCHMARK[:limit]
    records: List[Dict[str, Any]] = []
    started = time.perf_counter()

    for case in cases:
        case_started = time.perf_counter()
        gold = execute_query(case["gold_sql"].rstrip(";"), case["db_path"])
        if not gold["success"]:
            raise RuntimeError(f"Gold SQL failed for {case['instance_id']}: {gold['error']}")

        run = run_pipeline(instance_id=case["instance_id"], max_refinements=max_refinements)
        predicted = run.get("result") or {"columns": [], "rows": []}
        exact_match = compare_result_sets(predicted, gold, not case.get("ignore_order", False)) if run["success"] else False
        expected_tables, expected_columns = _extract_targets_from_gold_sql(case)
        schema_scores = score_schema_recall(run.get("schema_info", {}), expected_tables, expected_columns)

        first_attempt_valid = False
        for step in run.get("steps", []):
            if step["agent"] == "Validator":
                first_attempt_valid = bool(step["output"].get("valid"))
                break

        records.append(
            {
                "instance_id": case["instance_id"],
                "db": case["db"],
                "question": case["question"],
                "ignore_order": bool(case.get("ignore_order", False)),
                "success": bool(run["success"]),
                "exact_match": exact_match,
                "refinement_count": run.get("refinement_count", 0),
                "first_attempt_valid": first_attempt_valid,
                "error_resolution": bool(run["success"] and not first_attempt_valid),
                "schema_recall": schema_scores["schema_recall"],
                "table_recall": schema_scores["table_recall"],
                "column_recall": schema_scores["column_recall"],
                "latency_seconds": round(time.perf_counter() - case_started, 4),
                "final_sql": run.get("final_sql", ""),
                "gold_sql": case["gold_sql"],
                "predicted_row_count": predicted.get("row_count", 0) if run["success"] else 0,
                "gold_row_count": gold.get("row_count", 0),
                "expected_tables": expected_tables,
                "expected_columns": expected_columns,
                "retrieved_tables": run.get("schema_info", {}).get("relevant_tables", []),
            }
        )

    total = len(records) or 1
    exact_matches = sum(1 for record in records if record["exact_match"])
    success_count = sum(1 for record in records if record["success"])
    first_attempt_valid_count = sum(1 for record in records if record["first_attempt_valid"])
    failed_first_attempts = [record for record in records if not record["first_attempt_valid"]]
    resolved_errors = sum(1 for record in failed_first_attempts if record["success"])
    avg_refinements = sum(record["refinement_count"] for record in records) / total
    avg_schema_recall = sum(record["schema_recall"] for record in records) / total

    summary = {
        "total_questions": total,
        "execution_accuracy": round(exact_matches / total, 4),
        "success_rate": round(success_count / total, 4),
        "first_attempt_validity": round(first_attempt_valid_count / total, 4),
        "refinement_efficiency": round(avg_refinements, 4),
        "schema_recall": round(avg_schema_recall, 4),
        "error_resolution_rate": round(resolved_errors / len(failed_first_attempts), 4) if failed_first_attempts else 1.0,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
    }

    return {"summary": summary, "records": records}


def write_outputs(result: Dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_results.json"
    csv_path = output_dir / "benchmark_results.csv"

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    fieldnames = [
        "instance_id",
        "db",
        "question",
        "ignore_order",
        "success",
        "exact_match",
        "refinement_count",
        "first_attempt_valid",
        "error_resolution",
        "schema_recall",
        "table_recall",
        "column_recall",
        "latency_seconds",
        "predicted_row_count",
        "gold_row_count",
        "final_sql",
        "gold_sql",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for record in result["records"]:
            writer.writerow({key: record.get(key, "") for key in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Spider2-Lite benchmark locally.")
    parser.add_argument("--limit", type=int, default=20, help="Run only the first N benchmark cases.")
    parser.add_argument("--max-refinements", type=int, default=3, help="Maximum refinement attempts per case.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "evaluation_outputs")
    args = parser.parse_args()

    limit = None if args.limit is not None and args.limit <= 0 else args.limit
    result = run_benchmark(limit=limit, max_refinements=args.max_refinements)
    write_outputs(result, args.output_dir)

    print(json.dumps(result["summary"], indent=2))
    print(f"Results written to: {args.output_dir}")


if __name__ == "__main__":
    main()

