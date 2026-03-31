import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".vendor_ui"))
sys.path.insert(0, str(ROOT / "scripts"))

import streamlit as st

from lab_rag_sparql_gen import (
    DEFAULT_GRAPH,
    DEFAULT_MODEL,
    DEFAULT_OLLAMA_URL,
    answer_no_rag,
    answer_with_sparql_generation,
    build_schema_summary,
    load_graph,
    rows_to_text,
)


TD4_ROOT = ROOT.parent
TD5_ROOT = TD4_ROOT / "TD5(projet)"


def read_text(path: Path, fallback: str = "") -> str:
    if path.exists():
        return path.read_text(encoding="utf-8")
    return fallback


def read_json(path: Path, fallback=None):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return [] if fallback is None else fallback


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def humanize_value(value: str) -> str:
    if not isinstance(value, str):
        return str(value)
    token = value
    if "#" in token:
        token = token.rsplit("#", 1)[-1]
    elif "/" in token:
        token = token.rsplit("/", 1)[-1]
    token = token.replace("_", " ")
    token = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", token)
    return token.strip() or value


def format_rag_rows(variables: list[str], rows: list[tuple[str, ...]]) -> list[dict]:
    formatted = []
    for row in rows:
        item = {}
        for variable, value in zip(variables, row):
            item[variable] = humanize_value(value)
        formatted.append(item)
    return formatted


def extract_td4_stats() -> dict:
    content = read_text(TD4_ROOT / "reports" / "final_kb_strict_200_stats.txt")
    stats = {}
    for line in content.splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            stats[key.strip()] = value.strip()
    return stats


def render_metric_cards(metrics: list[tuple[str, str]]) -> None:
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, value)


def render_td4_tab() -> None:
    st.header("TD4 - Construction du Knowledge Graph")
    st.write(
        "Cette partie montre comment les donnees web ont ete transformées en un graphe RDF sur les troubles psychologiques, "
        "les symptomes, les traitements et les specialistes."
    )

    stats = extract_td4_stats()
    render_metric_cards(
        [
            ("Triplets", stats.get("Triples", "104066")),
            ("Entites", stats.get("Entities", "25282")),
            ("Relations", stats.get("Relations", "200")),
        ]
    )

    st.subheader("Approche")
    st.markdown(
        """
        - collecte d'informations dans le domaine de la sante mentale
        - construction d'un graphe RDF prive
        - alignement avec Wikidata
        - expansion controlee du graphe
        - export d'une version finale et d'une version KGE-ready
        """
    )

    st.subheader("Exemples de triplets du graphe prive")
    st.code(
        """\
:MajorDepressiveDisorder :treatedBy :Fluoxetine .
:Agoraphobia :hasSymptom :PanicAttack .
:SocialAnxietyDisorder :managedBy :Psychiatrist .
:Sertraline :belongsToClass :SelectiveSerotoninReuptakeInhibitor .
:CognitiveBehavioralTherapy :usedFor :AnxietyDisorder .
""",
        language="turtle",
    )

    st.subheader("Fichiers importants")
    st.markdown(
        """
        - `final_kb.ttl` : graphe final strict
        - `final_kb_kge_ready.ttl` : version pour les embeddings
        - `mental_health_ontology.ttl` : ontologie du domaine
        - `entity_alignment.ttl` / `predicate_alignment.ttl` : alignements semantiques
        """
    )


def render_td5_tab() -> None:
    st.header("TD5 - Raisonnement Symbolique et Embeddings")
    st.write(
        "Cette partie compare deux manieres de raisonner sur le graphe : une approche logique avec SWRL et une approche "
        "statistique avec les Knowledge Graph Embeddings."
    )

    swrl_text = read_text(TD5_ROOT / "reports" / "swrl_reasoning_results.txt")
    metrics_rows = read_csv(TD5_ROOT / "results" / "metrics_summary.csv")

    left, right = st.columns([1, 1.2])

    with left:
        st.subheader("Raisonnement SWRL")
        st.code(
            "Person(?p), age(?p, ?a), greaterThan(?a, 60) -> oldPerson(?p)",
            language="text",
        )
        st.text(swrl_text or "Resultat SWRL non disponible.")

        st.subheader("Interpretation")
        st.markdown(
            """
            - le raisonnement symbolique est exact et interpretable
            - une regle bien definie permet d'inferer directement de nouvelles instances
            """
        )

    with right:
        st.subheader("Resultats KGE")
        if metrics_rows:
            st.dataframe(metrics_rows, use_container_width=True)
        else:
            st.info("Le tableau de metriques KGE n'a pas ete trouve.")

        st.subheader("Lecture rapide")
        st.markdown(
            """
            - modeles testes : `TransE` et `ComplEx`
            - tailles comparees : `20k`, `50k`, `full`
            - meilleur resultat observe : `TransE` sur `20k`
            """
        )

    st.subheader("Visualisation t-SNE")
    tsne_path = TD5_ROOT / "figures" / "tsne_private_entities.png"
    if tsne_path.exists():
        st.image(str(tsne_path), caption="Projection t-SNE des entites privees")
    else:
        st.info("Image t-SNE non disponible.")


def run_baseline_and_rag(question: str, model: str, graph, schema_summary: str, ollama_url: str):
    baseline_answer = answer_no_rag(question, model=model, ollama_url=ollama_url)
    rag_result = answer_with_sparql_generation(
        graph=graph,
        schema_summary=schema_summary,
        question=question,
        model=model,
        ollama_url=ollama_url,
        try_repair=True,
    )
    return baseline_answer, rag_result


def render_td6_tab(graph, schema_summary: str) -> None:
    st.header("TD6 - RAG avec RDF/SPARQL et LLM local")
    st.write(
        "Le modele local repond d'abord sans graphe, puis genere une requete SPARQL pour interroger directement le knowledge graph."
    )

    summary_text = read_text(ROOT / "results" / "evaluation_summary_qwen15b_v3.txt")
    summary_lines = [line for line in summary_text.splitlines() if ":" in line]
    summary_map = {line.split(":", 1)[0].strip(): line.split(":", 1)[1].strip() for line in summary_lines}

    render_metric_cards(
        [
            ("Modele principal", summary_map.get("Model", DEFAULT_MODEL)),
            ("Baseline correct", summary_map.get("Baseline correct", "1")),
            ("RAG correct", summary_map.get("RAG correct", "3")),
        ]
    )

    questions_path = ROOT / "data" / "evaluation_questions.json"
    sample_questions = read_json(questions_path, [])

    with st.sidebar:
        st.header("Configuration Demo")
        model = st.text_input("Modele Ollama", value=DEFAULT_MODEL)
        ollama_url = st.text_input("Ollama URL", value=DEFAULT_OLLAMA_URL)
        selected_sample = st.selectbox(
            "Question exemple",
            [""] + [item["question"] for item in sample_questions],
            index=0,
            key="demo_sample_question",
        )

    question = st.text_input(
        "Question en langage naturel",
        value=selected_sample or "What symptoms are associated with agoraphobia?",
        key="demo_question",
    )

    col1, col2 = st.columns(2)
    if st.button("Lancer la demo", use_container_width=True):
        try:
            baseline_answer, rag_result = run_baseline_and_rag(question, model, graph, schema_summary, ollama_url)
            st.session_state["demo_baseline"] = baseline_answer
            st.session_state["demo_rag"] = rag_result
        except Exception as exc:
            st.session_state["demo_baseline"] = f"Erreur baseline: {exc}"
            st.session_state["demo_rag"] = {
                "query": "",
                "vars": [],
                "rows": [],
                "repaired": False,
                "error": str(exc),
            }

    with col1:
        st.subheader("Baseline sans RAG")
        st.write(st.session_state.get("demo_baseline", ""))

    with col2:
        st.subheader("RAG SPARQL")
        rag_result = st.session_state.get("demo_rag")
        if rag_result:
            st.code(rag_result.get("query", ""), language="sparql")
            st.write(f"Requete reparee : {rag_result.get('repaired', False)}")
            if rag_result.get("error"):
                st.error(rag_result["error"])
            vars_ = rag_result.get("vars", [])
            rows_ = rag_result.get("rows", [])
            formatted_rows = format_rag_rows(vars_, rows_)
            if formatted_rows:
                st.markdown("**Resultat lisible**")
                if len(vars_) == 1:
                    for row in formatted_rows:
                        st.write(f"- {row[vars_[0]]}")
                else:
                    st.dataframe(formatted_rows, use_container_width=True)

                with st.expander("Voir le resultat brut"):
                    st.text(rows_to_text(vars_, rows_))
            else:
                st.text(rows_to_text(vars_, rows_))

    st.subheader("Comparaison de modeles")
    comparison_rows = [
        {"modele": "qwen2.5:0.5b", "baseline": "0/5", "rag": "3/5"},
        {"modele": "qwen2.5:1.5b", "baseline": "1/5", "rag": "3/5"},
    ]
    st.dataframe(comparison_rows, use_container_width=True)

    st.subheader("Visualisations")
    st.markdown(
        """
        - `figures/model_accuracy_comparison.html`
        - `figures/question_level_rag_success.html`
        """
    )

    with st.expander("Afficher le schema resume utilise pour le prompt"):
        st.text(schema_summary)


def main() -> None:
    st.set_page_config(page_title="Mental Health KG Project Demo", layout="wide")

    graph_path = DEFAULT_GRAPH
    if "graph_cache" not in st.session_state:
        graph = load_graph(Path(graph_path))
        st.session_state["graph_cache"] = graph
        st.session_state["schema_summary"] = build_schema_summary(graph)
    else:
        graph = st.session_state["graph_cache"]

    schema_summary = st.session_state["schema_summary"]

    st.title("Mental Health Knowledge Graph Project")
    st.caption("De la collecte de donnees web jusqu'au RAG avec un LLM local")

    st.markdown(
        """
        Cette interface sert de demo du projet complet :
        **TD4** construit le knowledge graph,
        **TD5** etudie le raisonnement symbolique et les embeddings,
        **TD6** utilise le graphe dans un systeme de RAG avec SPARQL.
        """
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "TD4 - Knowledge Graph",
            "TD5 - Reasoning & Embeddings",
            "TD6 - RAG Demo",
        ]
    )

    with tab1:
        render_td4_tab()

    with tab2:
        render_td5_tab()

    with tab3:
        render_td6_tab(graph, schema_summary)


if __name__ == "__main__":
    main()
