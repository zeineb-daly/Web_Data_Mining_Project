import sys
from collections import Counter
from pathlib import Path

VENDOR_DIR = Path(__file__).resolve().parents[1] / ".vendor"
if VENDOR_DIR.exists():
    sys.path.insert(0, str(VENDOR_DIR))

from rdflib import Graph, URIRef


ROOT = Path(__file__).resolve().parents[1]
INPUT_GRAPH = ROOT / "expanded" / "final_kb.ttl"
OUTPUT_TTL = ROOT / "expanded" / "final_kb_strict_200.ttl"
OUTPUT_NT = ROOT / "expanded" / "final_kb_strict_200.nt"
OUTPUT_REPORT = ROOT / "reports" / "final_kb_strict_200_stats.txt"
MAX_RELATIONS = 200


def is_uri_node(node) -> bool:
    return isinstance(node, URIRef)


def main() -> None:
    graph = Graph()
    graph.parse(INPUT_GRAPH, format="turtle")

    predicate_counts = Counter(str(p) for _, p, _ in graph)
    top_predicates = {URIRef(uri) for uri, _count in predicate_counts.most_common(MAX_RELATIONS)}

    filtered = Graph()
    for prefix, namespace in graph.namespace_manager.namespaces():
        filtered.bind(prefix, namespace)

    for s, p, o in graph:
        if p in top_predicates:
            filtered.add((s, p, o))

    entities = set()
    relations = set()
    for s, p, o in filtered:
        relations.add(str(p))
        if is_uri_node(s):
            entities.add(str(s))
        if is_uri_node(o):
            entities.add(str(o))

    filtered.serialize(destination=OUTPUT_TTL, format="turtle")
    filtered.serialize(destination=OUTPUT_NT, format="nt")

    OUTPUT_REPORT.write_text(
        "\n".join(
            [
                "TD4 strict graph (top 200 relations)",
                f"Input graph: {INPUT_GRAPH}",
                f"Triples: {len(filtered)}",
                f"Entities: {len(entities)}",
                f"Relations: {len(relations)}",
                f"TTL output: {OUTPUT_TTL}",
                f"NT output: {OUTPUT_NT}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Triples: {len(filtered)}")
    print(f"Entities: {len(entities)}")
    print(f"Relations: {len(relations)}")


if __name__ == "__main__":
    main()
