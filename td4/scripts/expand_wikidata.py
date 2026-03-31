from __future__ import annotations

import csv
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parents[1]
MAPPING_PATH = BASE_DIR / "alignments" / "entity_mapping.csv"
OUTPUT_PATH = BASE_DIR / "expanded" / "wikidata_expansion.csv"
ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {
    "Accept": "application/sparql-results+json",
    "User-Agent": "CodexTD4Project/1.0"
}
ALLOWED_PROPERTIES = [
    "wdt:P780",   # symptom
    "wdt:P2176",  # drug or therapy used for treatment
    "wdt:P2175",  # medical condition treated
    "wdt:P1995",  # medical specialty
]


def load_validated_qids(path: Path) -> list[str]:
    qids = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("status") == "validated" and row.get("wikidata_id"):
                qids.append(row["wikidata_id"])
    return qids


def build_query(qids: list[str]) -> str:
    values = " ".join(f"wd:{qid}" for qid in qids)
    props = " ".join(ALLOWED_PROPERTIES)
    return f"""
SELECT ?source ?p ?o WHERE {{
  VALUES ?source {{ {values} }}
  VALUES ?p {{ {props} }}
  ?source ?p ?o .
}}
LIMIT 10000
""".strip()


def run_sparql(query: str) -> dict:
    url = f"{ENDPOINT}?query={quote(query)}"
    request = Request(url, headers=HEADERS)
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def extract_value(binding: dict, key: str) -> str:
    return binding.get(key, {}).get("value", "")


def main() -> None:
    qids = load_validated_qids(MAPPING_PATH)
    if not qids:
        print("No validated entity mappings found.")
        return

    query = build_query(qids)
    data = run_sparql(query)
    rows = []
    for binding in data.get("results", {}).get("bindings", []):
        rows.append(
            {
                "source": extract_value(binding, "source"),
                "property": extract_value(binding, "p"),
                "object": extract_value(binding, "o"),
            }
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "property", "object"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} expansion rows to {OUTPUT_PATH}")
    print("Query used:")
    print(query)


if __name__ == "__main__":
    main()
