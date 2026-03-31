import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

from lab_rag_sparql_gen import (
    DEFAULT_GRAPH,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    answer_no_rag,
    answer_with_sparql_generation,
    build_schema_summary,
    load_graph,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_QUESTIONS = PROJECT_ROOT / "data" / "evaluation_questions.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "evaluation_results.json"
DEFAULT_CSV = PROJECT_ROOT / "results" / "evaluation_results.csv"


def load_questions(path: Path) -> List[Dict[str, object]]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def execute_gold_query(graph, row: Dict[str, object]) -> List[List[str]]:
    gold_query = row.get("gold_sparql")
    if not gold_query:
        return []
    result = graph.query(gold_query)
    return [list(map(str, item)) for item in result]


def evaluate_row(row: Dict[str, object], rag_rows: List[List[str]], baseline_answer: str) -> Dict[str, object]:
    expected_contains = [normalize(item) for item in row.get("expected_contains", [])]
    joined_rag = normalize(" ".join(" ".join(cells) for cells in rag_rows))
    baseline_norm = normalize(baseline_answer)

    rag_ok = all(item in joined_rag for item in expected_contains) if expected_contains else None
    baseline_ok = all(item in baseline_norm for item in expected_contains) if expected_contains else None

    return {
        "baseline_correct": baseline_ok,
        "rag_correct": rag_ok,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation TD6 baseline vs SPARQL-generation RAG.")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--csv-output", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()

    graph = load_graph(args.graph)
    schema_summary = build_schema_summary(graph)
    questions = load_questions(args.questions)

    results = []
    for item in questions:
        question = str(item["question"])
        gold_rows = execute_gold_query(graph, item)
        try:
            baseline_answer = answer_no_rag(question, model=args.model, ollama_url=args.ollama_url)
        except Exception as exc:
            baseline_answer = f"[baseline error] {exc}"

        try:
            rag_result = answer_with_sparql_generation(
                graph,
                schema_summary,
                question,
                model=args.model,
                ollama_url=args.ollama_url,
                try_repair=True,
            )
        except Exception as exc:
            rag_result = {
                "query": "",
                "vars": [],
                "rows": [],
                "repaired": False,
                "error": str(exc),
            }

        judgement = evaluate_row(item, rag_result.get("rows", []), baseline_answer)
        results.append(
            {
                "id": item["id"],
                "question": question,
                "expected_contains": item.get("expected_contains", []),
                "gold_rows": gold_rows,
                "baseline_answer": baseline_answer,
                "sparql_query": rag_result.get("query", ""),
                "rag_rows": rag_result.get("rows", []),
                "rag_error": rag_result.get("error"),
                "repaired": rag_result.get("repaired", False),
                "baseline_correct": judgement["baseline_correct"],
                "rag_correct": judgement["rag_correct"],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    with args.csv_output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "id",
                "question",
                "baseline_answer",
                "sparql_query",
                "rag_error",
                "repaired",
                "baseline_correct",
                "rag_correct",
            ],
        )
        writer.writeheader()
        for row in results:
            writer.writerow({key: row.get(key) for key in writer.fieldnames})

    print(f"Evaluation sauvegardee dans {args.output}")
    print(f"Resume CSV sauvegarde dans {args.csv_output}")


if __name__ == "__main__":
    main()
