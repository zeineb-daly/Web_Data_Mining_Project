import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = ROOT / ".vendor_ui"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))

import altair as alt


RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"


def load_result_file(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def model_label(path: Path) -> str:
    return path.stem.replace("evaluation_results_", "")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    result_files = sorted(RESULTS_DIR.glob("evaluation_results_*.json"))
    result_files = [path for path in result_files if "summary" not in path.name and "gold" not in path.name]
    if not result_files:
        print("No evaluation result files found.")
        return

    summary_rows = []
    question_rows = []

    for path in result_files:
        data = load_result_file(path)
        label = model_label(path)
        summary_rows.append(
            {
                "model": label,
                "metric": "baseline_correct",
                "value": sum(1 for row in data if row.get("baseline_correct") is True),
            }
        )
        summary_rows.append(
            {
                "model": label,
                "metric": "rag_correct",
                "value": sum(1 for row in data if row.get("rag_correct") is True),
            }
        )
        for row in data:
            question_rows.append(
                {
                    "model": label,
                    "question": row["id"],
                    "rag_correct": 1 if row.get("rag_correct") is True else 0,
                }
            )

    chart1 = (
        alt.Chart(alt.Data(values=summary_rows))
        .mark_bar()
        .encode(
            x=alt.X("model:N", title="Modele"),
            y=alt.Y("value:Q", title="Nombre de bonnes reponses"),
            color=alt.Color("metric:N", title="Mesure"),
            xOffset="metric:N",
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("metric:N"), alt.Tooltip("value:Q")],
        )
        .properties(width=700, height=400, title="Comparaison Baseline vs RAG")
    )
    (FIGURES_DIR / "model_accuracy_comparison.html").write_text(chart1.to_html(), encoding="utf-8")

    chart2 = (
        alt.Chart(alt.Data(values=question_rows))
        .mark_rect()
        .encode(
            x=alt.X("question:N", title="Question"),
            y=alt.Y("model:N", title="Modele"),
            color=alt.Color("rag_correct:Q", scale=alt.Scale(domain=[0, 1], range=["#f4a261", "#2a9d8f"]), title="RAG correct"),
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("question:N"), alt.Tooltip("rag_correct:Q")],
        )
        .properties(width=700, height=220, title="Succes du RAG par question et par modele")
    )
    (FIGURES_DIR / "question_level_rag_success.html").write_text(chart2.to_html(), encoding="utf-8")

    print("Plots saved in", FIGURES_DIR)


if __name__ == "__main__":
    main()
