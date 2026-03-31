from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR_DIR = BASE_DIR / ".vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from rdflib import Graph, URIRef
from rdflib.namespace import RDF, RDFS, OWL

INPUT_PATH = BASE_DIR / "expanded" / "final_kb.ttl"
OUTPUT_TTL = BASE_DIR / "expanded" / "final_kb_kge_ready.ttl"
OUTPUT_NT = BASE_DIR / "expanded" / "final_kb_kge_ready.nt"
REPORT_PATH = BASE_DIR / "reports" / "kge_ready_stats.txt"

EXCLUDED_PREDICATES = {
    str(RDFS.label),
    "http://schema.org/description",
}


def main() -> None:
    graph = Graph()
    graph.parse(INPUT_PATH, format="turtle")

    cleaned = Graph()
    for subject, predicate, obj in graph:
        if not isinstance(subject, URIRef) or not isinstance(obj, URIRef):
            continue
        if str(predicate) in EXCLUDED_PREDICATES:
            continue
        cleaned.add((subject, predicate, obj))

    cleaned.serialize(destination=str(OUTPUT_TTL), format="turtle")
    cleaned.serialize(destination=str(OUTPUT_NT), format="nt")

    entities = set()
    relations = set()
    for subject, predicate, obj in cleaned:
        entities.add(str(subject))
        entities.add(str(obj))
        relations.add(str(predicate))

    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        handle.write(f"KGE-ready triplets: {len(cleaned)}\n")
        handle.write(f"KGE-ready entities: {len(entities)}\n")
        handle.write(f"KGE-ready relations: {len(relations)}\n")

    print(f"KGE-ready triplets: {len(cleaned)}")
    print(f"KGE-ready entities: {len(entities)}")
    print(f"KGE-ready relations: {len(relations)}")


if __name__ == "__main__":
    main()
