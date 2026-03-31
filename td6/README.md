# TD6 - RAG avec RDF/SPARQL et un petit LLM local

Ce dossier correspond a la derniere partie du projet. Le but est de construire un mini chatbot qui repond a des questions en langage naturel en s'appuyant sur le graphe RDF construit au TD4.

## Contenu

- `scripts/lab_rag_sparql_gen.py` : script principal pour le mode CLI
- `scripts/evaluate_rag.py` : evaluation baseline vs RAG sur 5 questions
- `scripts/run_td6_pipeline.py` : pipeline end-to-end pour rejouer les evaluations
- `scripts/plot_td6_results.py` : generation des visualisations HTML
- `app.py` : petite UI web locale avec Streamlit
- `data/evaluation_questions.json` : questions de test
- `results/` : sorties d'evaluation
- `reports/` : rapport TD6

## Graphe utilise

Le script reutilise par defaut :

`../expanded/final_kb.ttl`

Il s'agit du graphe final du TD4 sur les troubles psychologiques, les symptomes, les traitements et les therapies.

## Prerequis

- Python 3.9+
- `rdflib`
- `Ollama` installe localement
- un petit modele local, par exemple :
  - `gemma:2b`
  - `deepseek-r1:1.5b`
  - `qwen2.5:1.5b`
  - `llama3.2:1b`

## Lancer Ollama

Exemple :

```powershell
ollama serve
```

Puis dans un autre terminal :

```powershell
ollama pull qwen2.5:1.5b
ollama run qwen2.5:1.5b
```

Si le serveur tourne, l'URL attendue est :

`http://localhost:11434`

## Lancer le mode interactif

```powershell
python scripts/lab_rag_sparql_gen.py --model qwen2.5:1.5b
```

## Poser une seule question

```powershell
python scripts/lab_rag_sparql_gen.py --model qwen2.5:1.5b --question "Which disorders are treated by fluoxetine?"
```

## Afficher le resume du schema

```powershell
python scripts/lab_rag_sparql_gen.py --dump-schema
```

## Lancer l'evaluation demandee par le sujet

```powershell
python scripts/evaluate_rag.py --model qwen2.5:1.5b
```

Les resultats seront sauves dans `results/evaluation_results.json` et `results/evaluation_results.csv`.

## Lancer le pipeline complet

```powershell
python scripts/run_td6_pipeline.py
```

Cela relance les evaluations sur plusieurs modeles puis regenere les visualisations.

## Lancer la UI de demo

```powershell
C:\Users\Msi\AppData\Local\Programs\Python\Python311\python.exe -m streamlit run app.py
```

Si besoin, tu peux aussi utiliser :

```powershell
C:\Users\Msi\AppData\Local\Programs\Python\Python311\python.exe -m streamlit run app.py --server.port 8501
```

## Visualisations

Les visualisations generees se trouvent dans `figures/` :

- `model_accuracy_comparison.html`
- `question_level_rag_success.html`

## Ce que fait le pipeline

1. Chargement du graphe RDF avec `rdflib`
2. Construction d'un petit resume du schema :
   - prefixes
   - predicates
   - classes
   - exemples de triplets
3. Baseline : question posee directement au LLM sans acces au graphe
4. Generation d'une requete SPARQL a partir de la question
5. Execution de la requete sur le graphe local
6. Boucle de reparation si la premiere requete SPARQL echoue
7. Comparaison baseline / RAG

## Remarque importante

Dans l'environnement actuel du projet, `Ollama` doit etre disponible localement pour executer les appels au LLM. Si `ollama` n'est pas installe ou si le serveur n'est pas demarre, le code reste valide mais la partie inference avec le modele ne pourra pas etre testee jusqu'au bout.
