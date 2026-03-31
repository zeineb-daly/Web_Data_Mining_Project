from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen


BASE_DIR = Path(__file__).resolve().parents[1]
KB_PATH = BASE_DIR / "data" / "private_kb.ttl"
OUTPUT_PATH = BASE_DIR / "alignments" / "entity_linking_candidates.csv"
WIKIDATA_SEARCH_URL = "https://www.wikidata.org/w/api.php"
HEADERS = {
    "User-Agent": "CodexTD4Project/1.0",
    "Accept": "application/json",
}
ENTITY_TYPES = {
    "PsychologicalDisorder",
    "Therapy",
    "Medication",
    "MedicationClass",
    "Specialist",
}


@dataclass
class EntityRecord:
    private_entity: str
    label: str
    entity_type: str


def extract_entities_from_ttl(path: Path) -> list[EntityRecord]:
    lines = path.read_text(encoding="utf-8").splitlines()
    records: list[EntityRecord] = []
    current_subject = None
    current_type = None
    current_label = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("@prefix"):
            continue

        if line.startswith(":"):
            current_subject = line.split(" ", 1)[0][1:]
            current_type = None
            current_label = None

        if "rdf:type" in line:
            for entity_type in ENTITY_TYPES:
                if f":{entity_type}" in line:
                    current_type = entity_type
                    break

        if "rdfs:label" in line and current_subject:
            start = line.find('"') + 1
            end = line.find('"', start)
            current_label = line[start:end]

        if line.endswith(".") and current_subject and current_type and current_label:
            records.append(
                EntityRecord(
                    private_entity=f"http://example.org/mental-health/{current_subject}",
                    label=current_label,
                    entity_type=current_type,
                )
            )
            current_subject = None
            current_type = None
            current_label = None

    unique = {}
    for record in records:
        unique[record.private_entity] = record
    return list(unique.values())


def search_wikidata(label: str, limit: int = 5) -> list[dict]:
    query = {
        "action": "wbsearchentities",
        "format": "json",
        "language": "en",
        "search": label,
        "limit": limit,
    }
    url = f"{WIKIDATA_SEARCH_URL}?{urlencode(query)}"
    request = Request(url, headers=HEADERS)
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    return payload.get("search", [])


def rows_from_results(record: EntityRecord, results: Iterable[dict]) -> list[dict[str, str]]:
    rows = []
    for rank, item in enumerate(results, start=1):
        match = item.get("match") or {}
        rows.append(
            {
                "private_entity": record.private_entity,
                "label": record.label,
                "entity_type": record.entity_type,
                "candidate_rank": str(rank),
                "wikidata_id": item.get("id", ""),
                "wikidata_uri": item.get("concepturi", ""),
                "matched_label": item.get("label", ""),
                "description": item.get("description", ""),
                "confidence": str(match.get("score", "")),
                "manual_validation": "pending",
            }
        )
    if not rows:
        rows.append(
            {
                "private_entity": record.private_entity,
                "label": record.label,
                "entity_type": record.entity_type,
                "candidate_rank": "",
                "wikidata_id": "",
                "wikidata_uri": "",
                "matched_label": "",
                "description": "",
                "confidence": "",
                "manual_validation": "not_found",
            }
        )
    return rows


def main() -> None:
    records = extract_entities_from_ttl(KB_PATH)
    fieldnames = [
        "private_entity",
        "label",
        "entity_type",
        "candidate_rank",
        "wikidata_id",
        "wikidata_uri",
        "matched_label",
        "description",
        "confidence",
        "manual_validation",
    ]

    all_rows: list[dict[str, str]] = []
    for record in records:
        try:
            results = search_wikidata(record.label)
        except Exception as exc:
            print(f"Search failed for {record.label}: {exc}")
            results = []
        all_rows.extend(rows_from_results(record, results))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Wrote {len(all_rows)} candidate rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
