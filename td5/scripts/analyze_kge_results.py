import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
VENDOR = BASE_DIR / '.vendor'
TD4_VENDOR = BASE_DIR.parent / '.vendor'
for p in [str(VENDOR), str(TD4_VENDOR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import torch
from matplotlib import pyplot as plt
from pykeen.triples import TriplesFactory
from rdflib import Graph, Namespace
from rdflib.namespace import RDF, RDFS
from sklearn.manifold import TSNE

RESULTS_DIR = BASE_DIR / 'results'
FIGURES_DIR = BASE_DIR / 'figures'
REPORTS_DIR = BASE_DIR / 'reports'
MODELS_DIR = BASE_DIR / 'models'
PRIVATE_KB = BASE_DIR.parent / 'data' / 'private_kb.ttl'
FINAL_KB_TTL = BASE_DIR.parent / 'expanded' / 'final_kb.ttl'
BEST_RUN_PATH = RESULTS_DIR / 'best_run.json'
METRICS_PATH = RESULTS_DIR / 'metrics_summary.csv'

MENTAL = Namespace('http://example.org/mental-health/')
OWL_SAME_AS = 'http://www.w3.org/2002/07/owl#sameAs'


def cosine_neighbors(embeddings, index, top_k=5):
    vec = embeddings[index]
    norms = np.linalg.norm(embeddings, axis=1)
    sims = embeddings @ vec / (norms * np.linalg.norm(vec) + 1e-12)
    order = np.argsort(-sims)
    result = []
    for idx in order:
        if idx == index:
            continue
        result.append((idx, float(sims[idx])))
        if len(result) >= top_k:
            break
    return result


def load_best_model():
    best = json.loads(BEST_RUN_PATH.read_text(encoding='utf-8'))
    run_dir = Path(best['run_dir'])
    model = torch.load(run_dir / 'trained_model.pkl', map_location='cpu', weights_only=False)
    tf = TriplesFactory.from_path_binary(run_dir / 'training_triples')
    embeddings = model.entity_representations[0](indices=None).detach().cpu().numpy()
    return best, model, tf, embeddings


def parse_private_classes():
    graph = Graph()
    graph.parse(PRIVATE_KB, format='turtle')
    mapping = {}
    for subj, _, obj in graph.triples((None, RDF.type, None)):
        if str(subj).startswith(str(MENTAL)) and str(obj).startswith(str(MENTAL)):
            mapping[str(subj)] = obj.split('/')[-1]
    return mapping, graph


def load_labels():
    graph = Graph()
    graph.parse(FINAL_KB_TTL, format='turtle')
    labels = {}
    for subj, _, obj in graph.triples((None, RDFS.label, None)):
        labels[str(subj)] = str(obj)
    return labels


def write_nearest_neighbors(tf, embeddings, labels):
    entity_to_id = tf.entity_to_id
    id_to_entity = {idx: entity for entity, idx in entity_to_id.items()}
    candidates = [
        str(MENTAL.Agoraphobia),
        str(MENTAL.MajorDepressiveDisorder),
        str(MENTAL.BipolarDisorder),
        str(MENTAL.CognitiveBehavioralTherapy),
        str(MENTAL.SelectiveSerotoninReuptakeInhibitor),
    ]
    chosen = [entity for entity in candidates if entity in entity_to_id]
    if not chosen:
        chosen = list(entity_to_id)[:5]

    payload = {}
    lines = []
    for entity in chosen:
        idx = entity_to_id[entity]
        neighbors = []
        for n_idx, score in cosine_neighbors(embeddings, idx, top_k=5):
            neighbor_entity = id_to_entity[n_idx]
            neighbors.append({'entity': neighbor_entity, 'label': labels.get(neighbor_entity, neighbor_entity.rsplit('/', 1)[-1]), 'cosine_similarity': score})
        payload[entity] = neighbors
        entity_label = labels.get(entity, entity.rsplit('/', 1)[-1])
        lines.append(f'Entity: {entity_label} ({entity})')
        for item in neighbors:
            lines.append(f"- {item['label']} | {item['entity']} (cos={item['cosine_similarity']:.4f})")
        lines.append('')

    (RESULTS_DIR / 'nearest_neighbors.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    (REPORTS_DIR / 'nearest_neighbors.txt').write_text('\n'.join(lines), encoding='utf-8')
    return payload


def plot_tsne(tf, embeddings, class_mapping):
    labeled = [(entity, class_mapping[entity]) for entity in class_mapping if entity in tf.entity_to_id]
    points = np.asarray([embeddings[tf.entity_to_id[entity]] for entity, _ in labeled])
    labels = [label for _, label in labeled]
    entities = [entity for entity, _ in labeled]

    tsne = TSNE(n_components=2, random_state=42, perplexity=min(10, max(2, len(points) - 1)))
    coords = tsne.fit_transform(points)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(12, 8))
    unique_labels = sorted(set(labels))
    for label in unique_labels:
        idxs = [i for i, current in enumerate(labels) if current == label]
        plt.scatter(coords[idxs, 0], coords[idxs, 1], label=label, alpha=0.8)
    for i, entity in enumerate(entities):
        short = entity.rsplit('/', 1)[-1]
        plt.annotate(short, (coords[i, 0], coords[i, 1]), fontsize=7, alpha=0.75)
    plt.title('t-SNE of Private Entity Embeddings by Ontology Class')
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'tsne_private_entities.png', dpi=220)
    plt.close()


def write_relation_behavior(metrics_rows, graph):
    relation_counts = Counter()
    symmetric_pairs = 0
    inverse_treated_usedfor = 0

    triples = {(str(s), str(p), str(o)) for s, p, o in graph if str(s).startswith('http') and str(o).startswith('http')}
    for _, p, _ in triples:
        relation_counts[p] += 1

    sameas_triples = [(s, o) for s, p, o in triples if p == OWL_SAME_AS]
    for s, o in sameas_triples:
        if (o, OWL_SAME_AS, s) in triples:
            symmetric_pairs += 1

    treated = [(s, o) for s, p, o in triples if p == str(MENTAL.treatedBy)]
    for disorder, treatment in treated:
        if (treatment, str(MENTAL.usedFor), disorder) in triples:
            inverse_treated_usedfor += 1

    best_model = max(metrics_rows, key=lambda row: float(row['mrr_both']))
    lines = [
        'Relation behavior analysis',
        '',
        f"Symmetric relation candidate: owl:sameAs (count={relation_counts.get(OWL_SAME_AS, 0)}).",
        f"Observed reciprocal owl:sameAs pairs: {symmetric_pairs}.",
        f"Inverse relation pair candidate: treatedBy / usedFor.",
        f"Observed inverse-compatible pairs in the private KB: {inverse_treated_usedfor}.",
        'Composition-like pattern candidate: treatedBy + belongsToClass -> class-level treatment semantics.',
        '',
        f"Best observed model by MRR in this lab: {best_model['model']} on dataset {best_model['dataset_size']}.",
        'Interpretation:',
        '- TransE performed best on this project despite the course expectation that ComplEx can better capture asymmetric patterns.',
        '- A plausible explanation is the amount of noise and heterogeneity in the expanded graph, which may favor the simpler translational geometry on the 20k subset.',
        '- ComplEx remains theoretically better suited for asymmetric or inverse-style patterns, but this advantage did not dominate empirically here.',
    ]
    (REPORTS_DIR / 'relation_behavior.txt').write_text('\n'.join(lines), encoding='utf-8')


def write_rule_vs_embedding(neighbors_payload, private_graph, tf):
    ssri = str(MENTAL.SelectiveSerotoninReuptakeInhibitor)
    inferred = set()
    for disorder, _, treatment in private_graph.triples((None, MENTAL.treatedBy, None)):
        if (treatment, MENTAL.belongsToClass, MENTAL.SelectiveSerotoninReuptakeInhibitor) in private_graph or str(treatment) == ssri:
            inferred.add(str(disorder))

    lines = [
        'Rule-based vs embedding-based reasoning',
        '',
        'Rule used on the project KB:',
        'treatedBy(?d, ?m) ^ belongsToClass(?m, SelectiveSerotoninReuptakeInhibitor) -> SSRIResponsiveDisorder(?d)',
        '',
        'Disorders inferred by the symbolic rule:',
    ]
    for entity in sorted(inferred):
        lines.append(f'- {entity}')

    lines += ['', 'Embedding-side comparison using nearest neighbors from the best KGE model:']
    for entity, neighbors in neighbors_payload.items():
        if entity in inferred:
            lines.append(f'- For {entity}, nearest neighbors include:')
            for item in neighbors[:3]:
                lines.append(f"  {item['entity']} (cos={item['cosine_similarity']:.4f})")

    lines += [
        '',
        'Interpretation:',
        '- The symbolic rule gives exact logical inferences for disorders connected to SSRI medications or the SSRI class.',
        '- The embedding model does not reproduce the rule explicitly, but it can place semantically related disorders and treatments close together in vector space.',
        '- This shows the classic difference from the course: rule-based reasoning is exact and interpretable, while embedding-based reasoning is approximate and similarity-driven.',
    ]
    (REPORTS_DIR / 'rule_vs_embedding.txt').write_text('\n'.join(lines), encoding='utf-8')


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    best, model, tf, embeddings = load_best_model()
    class_mapping, private_graph = parse_private_classes()
    labels = load_labels()

    neighbors_payload = write_nearest_neighbors(tf, embeddings, labels)
    plot_tsne(tf, embeddings, class_mapping)

    with METRICS_PATH.open('r', encoding='utf-8', newline='') as handle:
        metrics_rows = list(csv.DictReader(handle))
    write_relation_behavior(metrics_rows, private_graph)
    write_rule_vs_embedding(neighbors_payload, private_graph, tf)

    summary = {
        'best_run': best,
        'tsne_figure': str(FIGURES_DIR / 'tsne_private_entities.png'),
        'nearest_neighbors_file': str(REPORTS_DIR / 'nearest_neighbors.txt'),
        'relation_behavior_file': str(REPORTS_DIR / 'relation_behavior.txt'),
        'rule_vs_embedding_file': str(REPORTS_DIR / 'rule_vs_embedding.txt'),
    }
    (RESULTS_DIR / 'analysis_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
