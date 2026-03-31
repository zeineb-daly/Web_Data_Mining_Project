import json
import random
import re
import sys
import numpy as np
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR = BASE_DIR / '.vendor'
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from pykeen.triples import TriplesFactory

INPUT_NT = BASE_DIR.parent / 'expanded' / 'final_kb_kge_ready.nt'
DATA_DIR = BASE_DIR / 'data'
REPORT_PATH = BASE_DIR / 'reports' / 'data_preparation_report.txt'
METADATA_PATH = BASE_DIR / 'data' / 'dataset_metadata.json'
MAX_RELATIONS = 200
SEED = 42

LINE_RE = re.compile(r'^<([^>]+)>\s+<([^>]+)>\s+<([^>]+)>\s+\.$')


def parse_nt(path: Path):
    triples = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            match = LINE_RE.match(line)
            if match:
                triples.append(match.groups())
    return triples


def save_triples(path: Path, triples):
    with path.open('w', encoding='utf-8') as handle:
        for s, p, o in triples:
            handle.write(f'{s}\t{p}\t{o}\n')


def main() -> None:
    random.seed(SEED)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    triples = parse_nt(INPUT_NT)
    relation_counts = Counter(p for _, p, _ in triples)
    kept_relations = {relation for relation, _ in relation_counts.most_common(MAX_RELATIONS)}
    filtered = [triple for triple in triples if triple[1] in kept_relations]
    filtered = list(dict.fromkeys(filtered))

    entities = {s for s, _, _ in filtered} | {o for _, _, o in filtered}
    relations = {p for _, p, _ in filtered}

    full_array = np.asarray(filtered, dtype=str)
    tf = TriplesFactory.from_labeled_triples(
        triples=full_array,
        create_inverse_triples=False,
    )
    train_tf, test_tf, valid_tf = tf.split([0.8, 0.1, 0.1], random_state=SEED)

    train = [tuple(row) for row in train_tf.triples.tolist()]
    valid = [tuple(row) for row in valid_tf.triples.tolist()]
    test = [tuple(row) for row in test_tf.triples.tolist()]

    # Convert numpy strings to plain python strings
    train = [(str(s), str(p), str(o)) for s, p, o in train]
    valid = [(str(s), str(p), str(o)) for s, p, o in valid]
    test = [(str(s), str(p), str(o)) for s, p, o in test]

    save_triples(DATA_DIR / 'cleaned_full.txt', filtered)
    save_triples(DATA_DIR / 'train.txt', train)
    save_triples(DATA_DIR / 'valid.txt', valid)
    save_triples(DATA_DIR / 'test.txt', test)

    metadata = {
        'input_file': str(INPUT_NT),
        'seed': SEED,
        'max_relations_kept': MAX_RELATIONS,
        'triples_after_cleaning': len(filtered),
        'entities_after_cleaning': len(entities),
        'relations_after_cleaning': len(relations),
        'train_size': len(train),
        'valid_size': len(valid),
        'test_size': len(test),
        'top_relations': relation_counts.most_common(20),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

    with REPORT_PATH.open('w', encoding='utf-8') as handle:
        handle.write('Data preparation for KGE\n')
        handle.write(f'Input file: {INPUT_NT}\n')
        handle.write(f'Triples after cleaning: {len(filtered)}\n')
        handle.write(f'Entities after cleaning: {len(entities)}\n')
        handle.write(f'Relations after cleaning: {len(relations)}\n')
        handle.write(f'Train triples: {len(train)}\n')
        handle.write(f'Validation triples: {len(valid)}\n')
        handle.write(f'Test triples: {len(test)}\n')
        handle.write('\nTop 20 original relations by frequency:\n')
        for relation, count in relation_counts.most_common(20):
            handle.write(f'- {relation}: {count}\n')

    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
