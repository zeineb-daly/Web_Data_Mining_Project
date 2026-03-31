from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable
from urllib.parse import quote
from urllib.request import Request, urlopen

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR_DIR = BASE_DIR / ".vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

MENTAL = Namespace("http://example.org/mental-health/")
WD = Namespace("http://www.wikidata.org/entity/")
WDT = Namespace("http://www.wikidata.org/prop/direct/")
SCHEMA = Namespace("http://schema.org/")

MAPPING_PATH = BASE_DIR / "alignments" / "entity_mapping.csv"
PRIVATE_KB_PATH = BASE_DIR / "data" / "private_kb.ttl"
ONTOLOGY_PATH = BASE_DIR / "ontology" / "mental_health_ontology.ttl"
ENTITY_ALIGNMENT_PATH = BASE_DIR / "alignments" / "entity_alignment.ttl"
PREDICATE_ALIGNMENT_PATH = BASE_DIR / "alignments" / "predicate_alignment.ttl"
EXPANDED_DIR = BASE_DIR / "expanded"
REPORTS_DIR = BASE_DIR / "reports"
ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {
    "Accept": "application/sparql-results+json",
    "User-Agent": "CodexTD4Project/1.0",
}

SELECTED_PROPERTIES = ["P780", "P2176", "P2175", "P1995"]
MAX_ENTITY_TO_ENTITY_TRIPLES = 80000
MAX_INCOMING_ENTITY_TRIPLES = 14000
CHUNK_SIZE = 25


def run_sparql(query: str) -> dict:
    url = f"{ENDPOINT}?query={quote(query)}"
    request = Request(url, headers=HEADERS)
    with urlopen(request, timeout=120) as response:
        return json.load(response)


def chunked(values: list[str], size: int) -> Iterable[list[str]]:
    for index in range(0, len(values), size):
        yield values[index:index + size]


def load_validated_mappings() -> tuple[dict[str, str], dict[str, str]]:
    qid_to_private: dict[str, str] = {}
    private_to_qid: dict[str, str] = {}
    with MAPPING_PATH.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("status") == "validated" and row.get("wikidata_id"):
                qid = row["wikidata_id"].strip()
                private_uri = row["private_entity"].strip()
                qid_to_private[qid] = private_uri
                private_to_qid[private_uri] = qid
    return qid_to_private, private_to_qid


def build_seed_query(qids: list[str]) -> str:
    subjects = " ".join(f"wd:{qid}" for qid in qids)
    props = " ".join(f"wdt:{pid}" for pid in SELECTED_PROPERTIES)
    return f"""
SELECT ?source ?p ?o WHERE {{
  VALUES ?source {{ {subjects} }}
  VALUES ?p {{ {props} }}
  ?source ?p ?o .
}}
""".strip()


def build_related_conditions_query(qids: list[str]) -> str:
    subjects = " ".join(f"wd:{qid}" for qid in qids)
    return f"""
SELECT DISTINCT ?related WHERE {{
  VALUES ?seed {{ {subjects} }}
  VALUES ?bridgeProperty {{ wdt:P780 wdt:P2176 }}
  ?seed ?bridgeProperty ?bridge .
  ?related ?bridgeProperty ?bridge .
  FILTER(?related != ?seed)
}}
LIMIT 3000
""".strip()


def build_all_entity_edges_query(qids: list[str]) -> str:
    subjects = " ".join(f"wd:{qid}" for qid in qids)
    return f"""
SELECT ?source ?p ?o WHERE {{
  VALUES ?source {{ {subjects} }}
  ?source ?p ?o .
  FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
  FILTER(isIRI(?o))
  FILTER(STRSTARTS(STR(?o), "http://www.wikidata.org/entity/"))
}}
""".strip()


def build_incoming_entity_edges_query(qids: list[str]) -> str:
    targets = " ".join(f"wd:{qid}" for qid in qids)
    return f"""
SELECT ?source ?p ?o WHERE {{
  VALUES ?o {{ {targets} }}
  ?source ?p ?o .
  FILTER(STRSTARTS(STR(?p), "http://www.wikidata.org/prop/direct/"))
  FILTER(isIRI(?source))
  FILTER(STRSTARTS(STR(?source), "http://www.wikidata.org/entity/"))
}}
""".strip()


def build_labels_query(qids: list[str]) -> str:
    subjects = " ".join(f"wd:{qid}" for qid in qids)
    return f"""
SELECT ?entity ?label ?description WHERE {{
  VALUES ?entity {{ {subjects} }}
  OPTIONAL {{ ?entity rdfs:label ?label FILTER(LANG(?label) = "en") }}
  OPTIONAL {{ ?entity schema:description ?description FILTER(LANG(?description) = "en") }}
}}
""".strip()


def extract_bindings(data: dict, *keys: str) -> list[tuple[str, ...]]:
    rows = []
    for binding in data.get("results", {}).get("bindings", []):
        rows.append(tuple(binding.get(key, {}).get("value", "") for key in keys))
    return rows


def uri_to_qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def add_expansion_triple(graph: Graph, source_uri: str, predicate_uri: str, object_uri: str, qid_to_private: dict[str, str]) -> None:
    source_qid = uri_to_qid(source_uri)
    subj = URIRef(qid_to_private.get(source_qid, source_uri))
    pred = URIRef(predicate_uri)
    obj_qid = uri_to_qid(object_uri)
    obj = URIRef(qid_to_private.get(obj_qid, object_uri))
    graph.add((subj, pred, obj))


def ensure_sameas_for_discovered(graph: Graph, qid: str, qid_to_private: dict[str, str]) -> None:
    if qid in qid_to_private:
        private_uri = URIRef(qid_to_private[qid])
        wd_uri = URIRef(f"http://www.wikidata.org/entity/{qid}")
        graph.add((private_uri, OWL.sameAs, wd_uri))


def main() -> None:
    EXPANDED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    qid_to_private, _ = load_validated_mappings()
    seed_qids = sorted(qid_to_private)

    graph = Graph()
    graph.parse(PRIVATE_KB_PATH, format="turtle")
    graph.parse(ONTOLOGY_PATH, format="turtle")
    graph.parse(ENTITY_ALIGNMENT_PATH, format="turtle")
    graph.parse(PREDICATE_ALIGNMENT_PATH, format="turtle")

    query_log: list[str] = []
    csv_rows: list[dict[str, str]] = []
    edge_counter: Counter[str] = Counter()

    seed_data = run_sparql(build_seed_query(seed_qids))
    query_log.append(build_seed_query(seed_qids))
    seed_rows = extract_bindings(seed_data, "source", "p", "o")

    discovered_qids = set(seed_qids)
    for source, predicate, obj in seed_rows:
        csv_rows.append({"source": source, "property": predicate, "object": obj, "phase": "seed"})
        edge_counter[predicate] += 1
        add_expansion_triple(graph, source, predicate, obj, qid_to_private)
        if obj.startswith("http://www.wikidata.org/entity/"):
            discovered_qids.add(uri_to_qid(obj))

    related_data = run_sparql(build_related_conditions_query(seed_qids))
    query_log.append(build_related_conditions_query(seed_qids))
    related_qids = sorted({uri_to_qid(uri) for (uri,) in extract_bindings(related_data, "related")})
    discovered_qids.update(related_qids)

    selected_related_qids = related_qids[:500]
    for chunk in chunked(selected_related_qids, CHUNK_SIZE):
        chunk_query = build_seed_query(chunk)
        query_log.append(chunk_query)
        chunk_data = run_sparql(chunk_query)
        for source, predicate, obj in extract_bindings(chunk_data, "source", "p", "o"):
            csv_rows.append({"source": source, "property": predicate, "object": obj, "phase": "related_seed_props"})
            edge_counter[predicate] += 1
            add_expansion_triple(graph, source, predicate, obj, qid_to_private)
            if obj.startswith("http://www.wikidata.org/entity/"):
                discovered_qids.add(uri_to_qid(obj))

    discovered_list = sorted(discovered_qids)
    entity_edge_total = 0
    for chunk in chunked(discovered_list, CHUNK_SIZE):
        if entity_edge_total >= MAX_ENTITY_TO_ENTITY_TRIPLES:
            break
        chunk_query = build_all_entity_edges_query(chunk)
        query_log.append(chunk_query)
        chunk_data = run_sparql(chunk_query)
        for source, predicate, obj in extract_bindings(chunk_data, "source", "p", "o"):
            csv_rows.append({"source": source, "property": predicate, "object": obj, "phase": "entity_to_entity"})
            edge_counter[predicate] += 1
            add_expansion_triple(graph, source, predicate, obj, qid_to_private)
            if obj.startswith("http://www.wikidata.org/entity/"):
                discovered_qids.add(uri_to_qid(obj))
            entity_edge_total += 1
            if entity_edge_total >= MAX_ENTITY_TO_ENTITY_TRIPLES:
                break

    incoming_edge_total = 0
    incoming_targets = sorted(discovered_qids)[:1200]
    for chunk in chunked(incoming_targets, CHUNK_SIZE):
        if incoming_edge_total >= MAX_INCOMING_ENTITY_TRIPLES:
            break
        chunk_query = build_incoming_entity_edges_query(chunk)
        query_log.append(chunk_query)
        chunk_data = run_sparql(chunk_query)
        for source, predicate, obj in extract_bindings(chunk_data, "source", "p", "o"):
            csv_rows.append({"source": source, "property": predicate, "object": obj, "phase": "incoming_entity_to_entity"})
            edge_counter[predicate] += 1
            add_expansion_triple(graph, source, predicate, obj, qid_to_private)
            if source.startswith("http://www.wikidata.org/entity/"):
                discovered_qids.add(uri_to_qid(source))
            incoming_edge_total += 1
            if incoming_edge_total >= MAX_INCOMING_ENTITY_TRIPLES:
                break

    label_qids = sorted(discovered_qids)
    for qid in label_qids:
        ensure_sameas_for_discovered(graph, qid, qid_to_private)

    for chunk in chunked(label_qids, 100):
        chunk_query = build_labels_query(chunk)
        query_log.append(chunk_query)
        chunk_data = run_sparql(chunk_query)
        for entity_uri, label, description in extract_bindings(chunk_data, "entity", "label", "description"):
            entity_ref = URIRef(entity_uri)
            if label:
                graph.add((entity_ref, RDFS.label, Literal(label, lang="en")))
            if description:
                graph.add((entity_ref, SCHEMA.description, Literal(description, lang="en")))

    csv_path = EXPANDED_DIR / "wikidata_expansion_full.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "property", "object", "phase"])
        writer.writeheader()
        writer.writerows(csv_rows)

    ttl_path = EXPANDED_DIR / "final_kb.ttl"
    nt_path = EXPANDED_DIR / "final_kb.nt"
    graph.serialize(destination=str(ttl_path), format="turtle")
    graph.serialize(destination=str(nt_path), format="nt")

    entities = set()
    relations = set()
    for subject, predicate, obj in graph:
        relations.add(str(predicate))
        if isinstance(subject, URIRef):
            entities.add(str(subject))
        if isinstance(obj, URIRef):
            entities.add(str(obj))

    stats = {
        "triples": len(graph),
        "entities": len(entities),
        "relations": len(relations),
        "validated_seed_entities": len(seed_qids),
        "related_entities_found": len(related_qids),
        "discovered_entities_total": len(discovered_qids),
        "raw_expansion_rows": len(csv_rows),
        "top_properties": edge_counter.most_common(20),
    }

    stats_txt = REPORTS_DIR / "final_stats_report.txt"
    with stats_txt.open("w", encoding="utf-8") as handle:
        handle.write(f"Number of triplets: {stats['triples']}\n")
        handle.write(f"Number of entities: {stats['entities']}\n")
        handle.write(f"Number of relations: {stats['relations']}\n")
        handle.write(f"Validated seed entities: {stats['validated_seed_entities']}\n")
        handle.write(f"Related entities found: {stats['related_entities_found']}\n")
        handle.write(f"Discovered entities total: {stats['discovered_entities_total']}\n")
        handle.write(f"Raw expansion rows: {stats['raw_expansion_rows']}\n\n")
        handle.write("Top predicates in expansion:\n")
        for predicate, count in stats["top_properties"]:
            handle.write(f"- {predicate}: {count}\n")

    methods_md = REPORTS_DIR / "methodological_report.md"
    with methods_md.open("w", encoding="utf-8") as handle:
        handle.write("# Methodological Report\n\n")
        handle.write("## Domain\n")
        handle.write("The private knowledge base focuses on psychological disorders, symptoms, therapies, medications, and mental-health specialists.\n\n")
        handle.write("## Alignment strategy\n")
        handle.write("Entity alignment was performed against Wikidata using a combination of exact-label matching, API candidate search, and manual validation of descriptions. Core disorders, therapies, medications, medication classes, and specialists were linked with `owl:sameAs`. Predicate alignment was carried out by comparing private relations with Wikidata direct properties and keeping only semantically safe mappings.\n\n")
        handle.write("## Expansion strategy\n")
        handle.write("The expansion started from validated seed entities. First, direct high-value medical relations were extracted using Wikidata properties for symptoms, treatments, conditions treated, and relevant specialties. Second, related conditions were discovered through shared symptoms and shared treatments. Third, a broader entity-to-entity expansion was performed over the discovered entity set to increase structural density for future knowledge graph embedding experiments. Labels and descriptions were also retrieved for discovered external entities.\n\n")
        handle.write("## Challenges encountered\n")
        handle.write("The main challenges were entity ambiguity, uneven Wikidata coverage for specialist roles, and balancing semantic relevance with graph size. Some concepts such as `belongsToClass` did not have a clean direct Wikidata equivalent and were therefore kept as private relations. API access also required explicit HTTP headers for stable querying.\n\n")
        handle.write("## Final KB statistics\n")
        handle.write(f"- Triples: {stats['triples']}\n")
        handle.write(f"- Entities: {stats['entities']}\n")
        handle.write(f"- Relations: {stats['relations']}\n")
        handle.write(f"- Validated seed entities: {stats['validated_seed_entities']}\n")
        handle.write(f"- Related entities found: {stats['related_entities_found']}\n")
        handle.write(f"- Discovered entities total: {stats['discovered_entities_total']}\n")
        handle.write(f"- Raw expansion rows: {stats['raw_expansion_rows']}\n\n")
        handle.write("## Files produced\n")
        handle.write("- expanded/final_kb.ttl\n")
        handle.write("- expanded/final_kb.nt\n")
        handle.write("- ontology/mental_health_ontology.ttl\n")
        handle.write("- alignments/entity_alignment.ttl\n")
        handle.write("- alignments/predicate_alignment.ttl\n")
        handle.write("- reports/final_stats_report.txt\n")

    queries_txt = REPORTS_DIR / "executed_queries.txt"
    with queries_txt.open("w", encoding="utf-8") as handle:
        for index, query in enumerate(query_log, start=1):
            handle.write(f"--- QUERY {index} ---\n{query}\n\n")

    print(json.dumps(stats, indent=2))
    print(f"Saved TTL to {ttl_path}")
    print(f"Saved NT to {nt_path}")
    print(f"Saved stats to {stats_txt}")


if __name__ == "__main__":
    main()
