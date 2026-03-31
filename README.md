# Mental Health Knowledge Graph Project - v1.0-final

Ce depot correspond a la version finale propre du projet realise sur les TD4, TD5 et TD6.

Le projet porte sur un **graphe de connaissances en sante mentale**, avec un domaine centre sur :

- les troubles psychologiques
- les symptomes
- les therapies
- les medicaments
- les specialistes

## Structure

- `td4/` : construction, alignement et expansion du knowledge graph
- `td5/` : raisonnement symbolique et embeddings de graphe
- `td6/` : RAG avec RDF/SPARQL et petit LLM local
- `docs/` : rapport final et script de demo video

## Role de chaque partie

### TD4
Construction du graphe RDF prive, alignement avec Wikidata, puis expansion du graphe.

Version finale stricte a utiliser :

- `td4/final_kb.ttl`
- `td4/final_kb.nt`

Cette version respecte la borne de `200 relations`.

### TD5
Etude de deux approches de raisonnement :

- raisonnement symbolique avec SWRL
- raisonnement statistique avec les Knowledge Graph Embeddings

Modeles testes :

- `TransE`
- `ComplEx`

### TD6
Implementation d'un pipeline RAG ou un petit LLM local genere des requetes SPARQL a partir de questions en langage naturel, puis interroge le graphe RDF.

Bonus ajoutes :

- comparaison de plusieurs modeles locaux
- petite UI locale avec Streamlit
- visualisations HTML
- pipeline reproductible end-to-end

## Fichiers importants

### TD4
- `td4/final_kb.ttl`
- `td4/final_kb_kge_ready.ttl`
- `td4/mental_health_ontology.ttl`
- `td4/entity_alignment.ttl`
- `td4/predicate_alignment.ttl`

### TD5
- `td5/td5_report.md`
- `td5/results/metrics_summary.csv`
- `td5/results/family_with_oldperson.owl`
- `td5/figures/tsne_private_entities.png`

### TD6
- `td6/td6_report.md`
- `td6/results/evaluation_results_qwen15b_v3.json`
- `td6/results/evaluation_results_qwen05b_bonus.json`
- `td6/figures/model_accuracy_comparison.html`
- `td6/figures/question_level_rag_success.html`
- `td6/app.py`

## Resultats principaux

### TD4
- graphe final strict : `104066` triplets, `25282` entites, `200` relations

### TD5
- raisonnement SWRL correct sur `family.owl`
- meilleure experience KGE observee avec `TransE` sur `20k`

### TD6
Avec `qwen2.5:1.5b` :

- baseline : `1/5`
- RAG : `3/5`

Avec `qwen2.5:0.5b` :

- baseline : `0/5`
- RAG : `3/5`

## Reproduction rapide

Voir :

- `td6/README.md`

Pour la demo UI locale :

```powershell
C:\Users\Msi\AppData\Local\Programs\Python\Python311\python.exe -m streamlit run td6/app.py
```

## Remarque

Cette version finale ne contient volontairement **ni les dossiers de dependances locales**, **ni les poids de modeles inutiles au rendu**, **ni les essais intermediaires de travail**. L'objectif est d'avoir un depot propre, lisible et facilement partageable sur GitHub.
