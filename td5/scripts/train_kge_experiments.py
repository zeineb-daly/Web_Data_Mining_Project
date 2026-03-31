import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR = BASE_DIR / '.vendor'
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

from pykeen.pipeline import pipeline
from pykeen.triples import TriplesFactory

DATA_DIR = BASE_DIR / 'data'
RESULTS_DIR = BASE_DIR / 'results'
MODELS_DIR = BASE_DIR / 'models'
SEED = 42
MODELS = ['TransE', 'ComplEx']
SIZES = [20000, 50000, 'full']
CONFIG = {
    'embedding_dim': 100,
    'learning_rate': 1e-3,
    'batch_size': 1024,
    'num_epochs': 20,
    'num_negs_per_pos': 1,
}


def read_triples(path: Path):
    triples = []
    with path.open('r', encoding='utf-8') as handle:
        for line in handle:
            s, p, o = line.rstrip('\n').split('\t')
            triples.append((s, p, o))
    return triples


def save_triples(path: Path, triples):
    with path.open('w', encoding='utf-8') as handle:
        for s, p, o in triples:
            handle.write(f'{s}\t{p}\t{o}\n')


def create_factory(triples):
    arr = np.asarray(triples, dtype=str)
    return TriplesFactory.from_labeled_triples(arr, create_inverse_triples=False)


def sample_and_split(all_triples, sample_size: int, random_seed: int):
    rng = random.Random(random_seed)
    for attempt in range(30):
        sampled = rng.sample(all_triples, sample_size)
        tf = create_factory(sampled)
        try:
            train_tf, test_tf, valid_tf = tf.split([0.8, 0.1, 0.1], random_state=random_seed + attempt)
            return sampled, train_tf, valid_tf, test_tf
        except Exception:
            continue
    raise RuntimeError(f'Unable to create a valid split for sample size {sample_size}')


def tf_to_triples(tf):
    return [(str(s), str(p), str(o)) for s, p, o in tf.triples.tolist()]


def prepare_datasets():
    cleaned_full = read_triples(DATA_DIR / 'cleaned_full.txt')
    datasets = {}

    full_train = read_triples(DATA_DIR / 'train.txt')
    full_valid = read_triples(DATA_DIR / 'valid.txt')
    full_test = read_triples(DATA_DIR / 'test.txt')
    datasets['full'] = {
        'all': cleaned_full,
        'train': full_train,
        'valid': full_valid,
        'test': full_test,
    }

    for size in [20000, 50000]:
        sampled, train_tf, valid_tf, test_tf = sample_and_split(cleaned_full, size, SEED + size)
        datasets[size] = {
            'all': sampled,
            'train': tf_to_triples(train_tf),
            'valid': tf_to_triples(valid_tf),
            'test': tf_to_triples(test_tf),
        }
        subset_dir = DATA_DIR / str(size)
        subset_dir.mkdir(parents=True, exist_ok=True)
        save_triples(subset_dir / 'all.txt', datasets[size]['all'])
        save_triples(subset_dir / 'train.txt', datasets[size]['train'])
        save_triples(subset_dir / 'valid.txt', datasets[size]['valid'])
        save_triples(subset_dir / 'test.txt', datasets[size]['test'])

    return datasets


def train_one(model_name: str, size_key, dataset):
    train_tf = create_factory(dataset['train'])
    valid_tf = create_factory(dataset['valid'])
    test_tf = create_factory(dataset['test'])

    run_name = f"{model_name}_{size_key}"
    result = pipeline(
        training=train_tf,
        validation=valid_tf,
        testing=test_tf,
        model=model_name,
        random_seed=SEED,
        device='cpu',
        model_kwargs=dict(embedding_dim=CONFIG['embedding_dim']),
        optimizer='Adam',
        optimizer_kwargs=dict(lr=CONFIG['learning_rate']),
        negative_sampler='basic',
        negative_sampler_kwargs=dict(num_negs_per_pos=CONFIG['num_negs_per_pos']),
        training_kwargs=dict(
            num_epochs=CONFIG['num_epochs'],
            batch_size=CONFIG['batch_size'],
            use_tqdm_batch=False,
        ),
        evaluator_kwargs=dict(filtered=True),
    )

    run_dir = MODELS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    result.save_to_directory(run_dir)

    flat = result.metric_results.to_flat_dict()
    row = {
        'model': model_name,
        'dataset_size': str(size_key),
        'embedding_dim': CONFIG['embedding_dim'],
        'learning_rate': CONFIG['learning_rate'],
        'batch_size': CONFIG['batch_size'],
        'num_epochs': CONFIG['num_epochs'],
        'negative_sampler': 'basic',
        'num_negs_per_pos': CONFIG['num_negs_per_pos'],
        'triples': len(dataset['all']),
        'train_triples': len(dataset['train']),
        'valid_triples': len(dataset['valid']),
        'test_triples': len(dataset['test']),
        'mrr_both': flat.get('both.realistic.inverse_harmonic_mean_rank'),
        'hits1_both': flat.get('both.realistic.hits_at_1'),
        'hits3_both': flat.get('both.realistic.hits_at_3'),
        'hits10_both': flat.get('both.realistic.hits_at_10'),
        'mrr_head': flat.get('head.realistic.inverse_harmonic_mean_rank'),
        'mrr_tail': flat.get('tail.realistic.inverse_harmonic_mean_rank'),
        'run_dir': str(run_dir),
    }
    (run_dir / 'metrics_flat.json').write_text(json.dumps(flat, indent=2), encoding='utf-8')
    return row


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = prepare_datasets()
    rows = []
    for size_key in SIZES:
        dataset = datasets[size_key]
        for model_name in MODELS:
            print(f'Training {model_name} on {size_key}...')
            rows.append(train_one(model_name, size_key, dataset))

    csv_path = RESULTS_DIR / 'metrics_summary.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    json_path = RESULTS_DIR / 'metrics_summary.json'
    json_path.write_text(json.dumps(rows, indent=2), encoding='utf-8')

    best = max(rows, key=lambda row: row['mrr_both'])
    (RESULTS_DIR / 'best_run.json').write_text(json.dumps(best, indent=2), encoding='utf-8')
    print(json.dumps(best, indent=2))


if __name__ == '__main__':
    main()
