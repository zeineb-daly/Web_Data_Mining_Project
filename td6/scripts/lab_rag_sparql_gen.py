import argparse
import json
import re
import sys
import textwrap
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

VENDOR_DIR = Path(__file__).resolve().parents[2] / ".vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))

from rdflib import Graph


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GRAPH = PROJECT_ROOT.parents[0] / "expanded" / "final_kb.ttl"
DEFAULT_OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "qwen2.5:1.5b"
MAX_PREDICATES = 80
MAX_CLASSES = 40
SAMPLE_TRIPLES = 20
MAX_ROWS_TO_PRINT = 20
PROJECT_NAMESPACE = "http://example.org/mental-health/"
STOPWORDS = {
    "the",
    "a",
    "an",
    "which",
    "what",
    "who",
    "are",
    "is",
    "by",
    "for",
    "of",
    "to",
    "used",
    "associated",
    "with",
    "belong",
    "belongs",
    "class",
}

SPARQL_INSTRUCTIONS = """
You are a SPARQL generator.
Convert the user question into a valid SPARQL 1.1 SELECT query for the RDF graph.

Rules:
- Use only prefixes, classes, predicates, and entity names visible in the schema summary.
- Do not invent new predicates or classes.
- Prefer simple SELECT queries with readable variable names.
- If labels are available, use them carefully. Do not assume every entity has an rdfs:label.
- Prefer project entities in the http://example.org/mental-health/ namespace when the question matches them.
- Do not use wd: entities unless the question explicitly asks about Wikidata.
- Your answer must begin with ```sparql and end with ```.
- Return only the SPARQL query, no explanation, no bullet points, no prose.
- Use the project namespace terms first when they fit the question.
""".strip()

REPAIR_INSTRUCTIONS = """
The previous SPARQL query failed.
Using the schema summary and the error message, correct the SPARQL query.

Rules:
- Keep the query simple.
- Use only known prefixes and terms from the schema summary.
- Your answer must begin with ```sparql and end with ```.
- Return only the corrected SPARQL query, with no explanation.
""".strip()

BASELINE_INSTRUCTIONS = """
Answer the question as best as you can.
If you are unsure, say that you are unsure.
Keep the answer short and direct.
""".strip()

CODE_BLOCK_RE = re.compile(r"```(?:sparql)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def ask_local_llm(prompt: str, model: str, ollama_url: str) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    request = Request(
        ollama_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            body = response.read().decode("utf-8")
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP error {exc.code}: {error_body}") from exc
    except URLError as exc:
        raise RuntimeError(
            "Impossible de joindre Ollama. Verifie que le serveur local tourne sur "
            f"{ollama_url}."
        ) from exc
    parsed = json.loads(body)
    return parsed.get("response", "").strip()


def extract_code_block(text: str) -> str:
    match = CODE_BLOCK_RE.search(text)
    if match:
        return match.group(1).strip()
    stripped = text.strip()
    upper = stripped.upper()
    candidates = []
    for token in ("PREFIX ", "SELECT "):
        idx = upper.find(token)
        if idx != -1:
            candidates.append(idx)
    if candidates:
        start = min(candidates)
        query = stripped[start:]
        end = query.rfind("}")
        if end != -1:
            return query[: end + 1].strip()
        return query.strip()
    return stripped


def load_graph(graph_path: Path) -> Graph:
    graph = Graph()
    graph.parse(graph_path, format=graph_path.suffix.lstrip(".") or "turtle")
    return graph


def local_name(uri: str) -> str:
    if "#" in uri:
        return uri.rsplit("#", 1)[-1]
    return uri.rsplit("/", 1)[-1]


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def split_words(text: str) -> List[str]:
    return [token for token in normalize_text(text).split() if token and token not in STOPWORDS]


def get_prefix_block(graph: Graph) -> str:
    defaults = {
        "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
        "rdfs": "http://www.w3.org/2000/01/rdf-schema#",
        "owl": "http://www.w3.org/2002/07/owl#",
        "xsd": "http://www.w3.org/2001/XMLSchema#",
    }
    namespaces = {prefix: str(uri) for prefix, uri in graph.namespace_manager.namespaces()}
    for prefix, uri in defaults.items():
        namespaces.setdefault(prefix, uri)
    lines = [f"PREFIX {prefix}: <{uri}>" for prefix, uri in sorted(namespaces.items()) if prefix]
    return "\n".join(lines)


def rows_from_query(graph: Graph, query: str) -> List[Tuple[str, ...]]:
    results = graph.query(query)
    return [tuple(str(cell) for cell in row) for row in results]


def list_distinct_predicates(graph: Graph, limit: int = MAX_PREDICATES) -> List[str]:
    query = textwrap.dedent(
        f"""
        SELECT DISTINCT ?p WHERE {{
          ?s ?p ?o .
        }}
        LIMIT {limit}
        """
    )
    return [row[0] for row in rows_from_query(graph, query)]


def list_distinct_classes(graph: Graph, limit: int = MAX_CLASSES) -> List[str]:
    query = textwrap.dedent(
        f"""
        SELECT DISTINCT ?cls WHERE {{
          ?s a ?cls .
        }}
        LIMIT {limit}
        """
    )
    return [row[0] for row in rows_from_query(graph, query)]


def sample_triples(graph: Graph, limit: int = SAMPLE_TRIPLES) -> List[Tuple[str, str, str]]:
    query = textwrap.dedent(
        f"""
        SELECT ?s ?p ?o WHERE {{
          ?s ?p ?o .
        }}
        LIMIT {limit}
        """
    )
    return rows_from_query(graph, query)


def collect_label_examples(graph: Graph, limit: int = 20) -> List[Tuple[str, str]]:
    query = textwrap.dedent(
        f"""
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?entity ?label WHERE {{
          ?entity rdfs:label ?label .
          FILTER (lang(?label) = "" || langMatches(lang(?label), "en"))
        }}
        LIMIT {limit}
        """
    )
    return rows_from_query(graph, query)


def list_project_predicates(graph: Graph, limit: int = 40) -> List[Tuple[str, str]]:
    query = textwrap.dedent(
        f"""
        SELECT ?p (COUNT(*) AS ?count) WHERE {{
          ?s ?p ?o .
          FILTER(STRSTARTS(STR(?p), "{PROJECT_NAMESPACE}") || STRSTARTS(STR(?s), "{PROJECT_NAMESPACE}"))
        }}
        GROUP BY ?p
        ORDER BY DESC(?count)
        LIMIT {limit}
        """
    )
    return rows_from_query(graph, query)


def list_project_classes(graph: Graph, limit: int = 20) -> List[Tuple[str, str]]:
    query = textwrap.dedent(
        f"""
        SELECT ?cls (COUNT(*) AS ?count) WHERE {{
          ?s a ?cls .
          FILTER(STRSTARTS(STR(?cls), "{PROJECT_NAMESPACE}"))
        }}
        GROUP BY ?cls
        ORDER BY DESC(?count)
        LIMIT {limit}
        """
    )
    return rows_from_query(graph, query)


def list_project_entities(graph: Graph, limit: int = 30) -> List[Tuple[str, str]]:
    query = textwrap.dedent(
        f"""
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?entity ?label WHERE {{
          ?entity rdfs:label ?label .
          FILTER(STRSTARTS(STR(?entity), "{PROJECT_NAMESPACE}"))
          FILTER (lang(?label) = "" || langMatches(lang(?label), "en"))
        }}
        LIMIT {limit}
        """
    )
    return rows_from_query(graph, query)


def collect_project_entity_catalog(graph: Graph) -> List[Tuple[str, str, str]]:
    query = textwrap.dedent(
        f"""
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?entity ?label WHERE {{
          ?entity rdfs:label ?label .
          FILTER(STRSTARTS(STR(?entity), "{PROJECT_NAMESPACE}"))
          FILTER (lang(?label) = "" || langMatches(lang(?label), "en"))
        }}
        """
    )
    return [(entity, label, local_name(entity)) for entity, label in rows_from_query(graph, query)]


def infer_entity_hints(graph: Graph, question: str, limit: int = 8) -> List[Tuple[str, str, str, int]]:
    question_words = set(split_words(question))
    if not question_words:
        return []
    scored = []
    question_norm = normalize_text(question)
    for entity, label, lname in collect_project_entity_catalog(graph):
        label_words = set(split_words(label))
        local_words = set(split_words(lname))
        overlap = len(question_words & (label_words | local_words))
        exact_bonus = 2 if normalize_text(label) in question_norm or normalize_text(lname) in question_norm else 0
        score = overlap + exact_bonus
        if score > 0:
            scored.append((entity, label, lname, score))
    scored.sort(key=lambda item: (-item[3], item[1]))
    return scored[:limit]


def infer_relation_hints(question: str) -> List[str]:
    question_norm = normalize_text(question)
    hints = []
    if "symptom" in question_norm:
        hints.append(":hasSymptom")
    if "treated" in question_norm or "therapy" in question_norm or "medication" in question_norm:
        hints.append(":treatedBy")
    if "used for" in question_norm:
        hints.append(":usedFor")
    if "managed" in question_norm or "psychiatrist" in question_norm:
        hints.append(":managedBy")
    if "belong" in question_norm or "class" in question_norm:
        hints.append(":belongsToClass")
    return hints


def build_schema_summary(graph: Graph, question: Optional[str] = None) -> str:
    prefix_block = get_prefix_block(graph)
    project_predicates = list_project_predicates(graph)
    project_classes = list_project_classes(graph)
    project_entities = list_project_entities(graph)
    triples = sample_triples(graph, limit=10)
    triple_lines = "\n".join(f"- {s} {p} {o}" for s, p, o in triples if PROJECT_NAMESPACE in s or PROJECT_NAMESPACE in p or PROJECT_NAMESPACE in o)
    project_predicate_lines = "\n".join(
        f"- {predicate} ({count}) [local name: {local_name(predicate)}]"
        for predicate, count in project_predicates
    )
    project_class_lines = "\n".join(
        f"- {cls} ({count}) [local name: {local_name(cls)}]"
        for cls, count in project_classes
    )
    project_entity_lines = "\n".join(
        f"- {entity} -> {label} [local name: {local_name(entity)}]"
        for entity, label in project_entities
    )
    entity_hints = infer_entity_hints(graph, question, limit=8) if question else []
    relation_hints = infer_relation_hints(question) if question else []
    entity_hint_lines = "\n".join(
        f"- {entity} -> {label} [prefer :{lname}]"
        for entity, label, lname, _score in entity_hints
    )
    relation_hint_lines = "\n".join(f"- {hint}" for hint in relation_hints)

    return textwrap.dedent(
        f"""
        {prefix_block}

        # Project focus
        The main project namespace is {PROJECT_NAMESPACE}

        # Important project predicates
        {project_predicate_lines}

        # Important project classes
        {project_class_lines}

        # Important project entities with labels
        {project_entity_lines}

        # Likely entities for this question
        {entity_hint_lines}

        # Likely project relations for this question
        {relation_hint_lines}

        # Sample triples
        {triple_lines}

        # Query style examples
        - To find treatments of a disorder:
          PREFIX : <http://example.org/mental-health/>
          SELECT ?treatment WHERE {{
            :SocialAnxietyDisorder :treatedBy ?treatment .
          }}
        - To find disorders treated by one medication:
          PREFIX : <http://example.org/mental-health/>
          SELECT ?disorder WHERE {{
            ?disorder :treatedBy :Fluoxetine .
          }}
        - To find symptoms of a disorder:
          PREFIX : <http://example.org/mental-health/>
          SELECT ?symptom WHERE {{
            :Agoraphobia :hasSymptom ?symptom .
          }}
        - To find medications in a medication class:
          PREFIX : <http://example.org/mental-health/>
          SELECT ?medication WHERE {{
            ?medication :belongsToClass :SelectiveSerotoninReuptakeInhibitor .
          }}
        - To find disorders managed by one specialist:
          PREFIX : <http://example.org/mental-health/>
          SELECT ?disorder WHERE {{
            ?disorder :managedBy :Psychiatrist .
          }}
        """
    ).strip()


def make_sparql_prompt(schema_summary: str, question: str) -> str:
    return textwrap.dedent(
        f"""
        {SPARQL_INSTRUCTIONS}

        SCHEMA SUMMARY:
        {schema_summary}

        QUESTION:
        {question}
        """
    ).strip()


def make_repair_prompt(schema_summary: str, question: str, bad_query: str, error_message: str) -> str:
    return textwrap.dedent(
        f"""
        {REPAIR_INSTRUCTIONS}

        SCHEMA SUMMARY:
        {schema_summary}

        QUESTION:
        {question}

        BAD QUERY:
        {bad_query}

        ERROR:
        {error_message}
        """
    ).strip()


def answer_no_rag(question: str, model: str, ollama_url: str) -> str:
    prompt = f"{BASELINE_INSTRUCTIONS}\n\nQuestion: {question}"
    return ask_local_llm(prompt, model=model, ollama_url=ollama_url)


def generate_sparql(question: str, schema_summary: str, model: str, ollama_url: str) -> str:
    raw = ask_local_llm(make_sparql_prompt(schema_summary, question), model=model, ollama_url=ollama_url)
    return extract_code_block(raw)


def repair_sparql(
    schema_summary: str,
    question: str,
    bad_query: str,
    error_message: str,
    model: str,
    ollama_url: str,
) -> str:
    raw = ask_local_llm(
        make_repair_prompt(schema_summary, question, bad_query, error_message),
        model=model,
        ollama_url=ollama_url,
    )
    return extract_code_block(raw)


def run_sparql(graph: Graph, query: str) -> Tuple[List[str], List[Tuple[str, ...]]]:
    result = graph.query(query)
    variables = [str(var) for var in result.vars]
    rows = [tuple(str(cell) for cell in row) for row in result]
    return variables, rows


def answer_with_sparql_generation(
    graph: Graph,
    schema_summary: str,
    question: str,
    model: str,
    ollama_url: str,
    try_repair: bool = True,
) -> Dict[str, object]:
    question_schema_summary = build_schema_summary(graph, question=question)
    query = generate_sparql(question, question_schema_summary, model=model, ollama_url=ollama_url)
    try:
        variables, rows = run_sparql(graph, query)
        if try_repair and not rows:
            repaired_query = repair_sparql(
                question_schema_summary,
                question,
                query,
                "The query executed but returned no rows. Likely wrong predicate, wrong entity, or wrong direction.",
                model=model,
                ollama_url=ollama_url,
            )
            try:
                variables, rows = run_sparql(graph, repaired_query)
                return {
                    "query": repaired_query,
                    "vars": variables,
                    "rows": rows,
                    "repaired": True,
                    "error": None,
                    "initial_error": "No rows returned",
                }
            except Exception as repaired_exc:
                return {
                    "query": repaired_query,
                    "vars": [],
                    "rows": [],
                    "repaired": True,
                    "error": str(repaired_exc),
                    "initial_error": "No rows returned",
                }
        return {
            "query": query,
            "vars": variables,
            "rows": rows,
            "repaired": False,
            "error": None,
        }
    except Exception as exc:
        first_error = str(exc)
        if not try_repair:
            return {
                "query": query,
                "vars": [],
                "rows": [],
                "repaired": False,
                "error": first_error,
            }

        repaired_query = repair_sparql(
            question_schema_summary,
            question,
            query,
            first_error,
            model=model,
            ollama_url=ollama_url,
        )
        try:
            variables, rows = run_sparql(graph, repaired_query)
            return {
                "query": repaired_query,
                "vars": variables,
                "rows": rows,
                "repaired": True,
                "error": None,
                "initial_error": first_error,
            }
        except Exception as repaired_exc:
            return {
                "query": repaired_query,
                "vars": [],
                "rows": [],
                "repaired": True,
                "error": str(repaired_exc),
                "initial_error": first_error,
            }


def rows_to_text(variables: Iterable[str], rows: Iterable[Tuple[str, ...]], max_rows: int = MAX_ROWS_TO_PRINT) -> str:
    rows = list(rows)
    variables = list(variables)
    if not rows:
        return "Aucun resultat."
    lines = [" | ".join(variables)]
    for row in rows[:max_rows]:
        lines.append(" | ".join(row))
    if len(rows) > max_rows:
        lines.append(f"... ({max_rows} lignes affichees sur {len(rows)})")
    return "\n".join(lines)


def pretty_print_result(result: Dict[str, object]) -> None:
    if result.get("error"):
        print("\n[Erreur d'execution]")
        print(result["error"])
    print("\n[SPARQL]")
    print(result["query"])
    print("\n[Requete reparee ?]")
    print(result.get("repaired", False))
    print("\n[Resultats]")
    print(rows_to_text(result.get("vars", []), result.get("rows", [])))


def cli_loop(graph: Graph, schema_summary: str, model: str, ollama_url: str) -> None:
    while True:
        question = input("\nQuestion (ou 'quit') : ").strip()
        if question.lower() == "quit":
            break

        print("\n--- Baseline sans RAG ---")
        try:
            print(answer_no_rag(question, model=model, ollama_url=ollama_url))
        except Exception as exc:
            print(f"Erreur baseline: {exc}")

        print("\n--- RAG SPARQL sur le graphe ---")
        try:
            result = answer_with_sparql_generation(
                graph,
                schema_summary,
                question,
                model=model,
                ollama_url=ollama_url,
                try_repair=True,
            )
            pretty_print_result(result)
        except Exception as exc:
            print(f"Erreur RAG: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description="TD6 - RAG avec RDF/SPARQL et un petit LLM local.")
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH, help="Chemin vers le graphe RDF.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Nom du modele Ollama.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Endpoint HTTP Ollama.")
    parser.add_argument("--dump-schema", action="store_true", help="Affiche seulement le schema resume.")
    parser.add_argument("--question", help="Pose une seule question puis quitte.")
    args = parser.parse_args()

    graph = load_graph(args.graph)
    print(f"Graphe charge: {len(graph)} triplets depuis {args.graph}")
    schema_summary = build_schema_summary(graph)

    if args.dump_schema:
        print(schema_summary)
        return

    if args.question:
        print("\n--- Baseline sans RAG ---")
        print(answer_no_rag(args.question, model=args.model, ollama_url=args.ollama_url))
        print("\n--- RAG SPARQL sur le graphe ---")
        result = answer_with_sparql_generation(
            graph,
            schema_summary,
            args.question,
            model=args.model,
            ollama_url=args.ollama_url,
            try_repair=True,
        )
        pretty_print_result(result)
        return

    cli_loop(graph, schema_summary, model=args.model, ollama_url=args.ollama_url)


if __name__ == "__main__":
    main()
