# TD6 - RAG avec un graphe RDF et un petit LLM local

## 1. Objectif
Dans ce TD, il fallait construire un systeme de type `RAG` base sur un graphe de connaissances RDF. L'idee etait de prendre le graphe construit dans les TD precedents, puis de l'utiliser comme source verifiable pour aider un petit modele de langage local a repondre a des questions.

Le sujet demandait plus precisement :

- un baseline sans RAG
- une generation de requetes SPARQL a partir de questions en langage naturel
- l'execution de ces requetes sur le graphe RDF
- une boucle de reparation si la requete SPARQL generee echoue
- une petite evaluation comparative

## 2. Graphe utilise
J'ai reutilise le graphe final du TD4 sur le domaine des troubles psychologiques et des therapies associees.

Fichier utilise :

`../expanded/final_kb.ttl`

Ce choix suit directement la logique du projet global, puisque le TD6 est la suite du TD4 et du TD5.

## 2.bis Setup
Modele local utilise pour les essais finaux :

- `qwen2.5:1.5b` via `Ollama`

Modele supplementaire teste pour le bonus :

- `qwen2.5:0.5b`

Pour les caracteristiques machine, je n'ai pas pu recuperer automatiquement les informations completes depuis l'environnement de travail a cause des restrictions d'acces du terminal au moment de l'execution. En revanche, tout le pipeline a bien ete execute localement avec `Ollama` sur la machine Windows du projet.

## 3. Methode
Le pipeline implemente dans le script principal est le suivant :

1. chargement du graphe RDF avec `rdflib`
2. construction d'un resume du schema
3. question posee au modele en baseline, sans acces au graphe
4. nouvelle requete au modele pour produire du SPARQL
5. execution de la requete SPARQL sur le graphe
6. tentative de reparation si la requete echoue
7. affichage des resultats retournes par le graphe

Le resume du schema contient :

- les prefixes
- une liste de predicates
- une liste de classes
- quelques triplets d'exemple
- quelques labels presents dans le graphe

L'objectif est de donner au modele assez de contexte pour qu'il n'invente pas des proprietes absentes du graphe.

## 4. Scripts realises

- `scripts/lab_rag_sparql_gen.py`
- `scripts/evaluate_rag.py`

Le premier script permet une demonstration en ligne de commande.
Le second sert a lancer une evaluation sur un petit ensemble de questions fixes.

## 5. Questions d'evaluation
J'ai prepare 5 questions dans le fichier `data/evaluation_questions.json`, par exemple :

- quels troubles sont traites par la fluoxetine
- quels symptomes sont associes a l'agoraphobie
- quelles therapies sont utilisees pour le trouble d'anxiete sociale
- quels troubles sont pris en charge par les psychiatres
- quels medicaments appartiennent a la classe SSRI

Ce choix est coherent avec le domaine du projet et avec les informations presentes dans le graphe prive du TD4.

## 6. Baseline et comparaison attendue
Le baseline consiste a poser la question directement au modele local. Dans ce cas, le modele repond a partir de ses connaissances parametriques, sans verifier l'information dans le graphe.

Le mode RAG fonctionne autrement :

- le modele genere une requete SPARQL
- cette requete est executee sur le graphe local
- la reponse finale est donc fondee sur des triplets presents dans la base

En theorie, cela doit permettre d'avoir des reponses plus controlees et plus verifiables que le baseline, surtout pour des questions tres specifiques au projet.

## 7. Boucle de reparation
Le sujet demandait aussi une petite boucle de reparation. Elle a ete implemente dans le script principal :

- si la requete SPARQL generee echoue
- on renvoie au modele :
  - la question initiale
  - la mauvaise requete
  - le message d'erreur
  - le resume du schema
- le modele essaie alors de produire une requete corrigee

Cette partie est utile parce que les petits modeles font facilement des erreurs de syntaxe SPARQL ou utilisent des proprietes inexistantes.

## 8. Resultats obtenus
J'ai lance une evaluation sur `5 questions`, comme demande dans le sujet, avec comparaison entre :

- le baseline sans RAG
- le systeme RAG avec generation SPARQL

Resume observe avec `qwen2.5:1.5b` :

- questions evaluees : `5`
- baseline correct : `1 / 5`
- RAG correct : `3 / 5`
- requetes reparees automatiquement : `2`

Resultat supplementaire avec `qwen2.5:0.5b` :

- baseline correct : `0 / 5`
- RAG correct : `3 / 5`
- requetes reparees automatiquement : `1`

### Tableau synthetique

| Question | Baseline | RAG SPARQL | Correct ? |
|---|---|---|---:|
| Which disorders are treated by fluoxetine? | reponse partielle et non alignee sur le graphe | mauvaise entite dans la requete | non |
| What symptoms are associated with agoraphobia? | reponse generale | requete correcte, bons symptomes | oui |
| Which therapies are used for social anxiety disorder? | reponse partielle | mauvaise direction de relation | non |
| Which disorders are managed by psychiatrists? | reponse generale | requete correcte, bons resultats | oui |
| Which medications belong to the class SelectiveSerotoninReuptakeInhibitor? | baseline acceptable mais hors graphe | requete correcte, bons resultats | oui |

Les fichiers de sortie sont :

- `results/evaluation_results_qwen15b_v3.json`
- `results/evaluation_results_qwen15b_v3.csv`
- `results/evaluation_summary_qwen15b_v3.txt`
- `results/evaluation_results_qwen05b_bonus.json`
- `results/evaluation_results_qwen05b_bonus.csv`
- `figures/model_accuracy_comparison.html`
- `figures/question_level_rag_success.html`

## 9. Discussion
Cette partie du projet est interessante car elle relie plusieurs choses vues pendant les TD :

- la construction du graphe RDF
- le raisonnement et les relations semantiques
- l'utilisation d'un LLM
- la difference entre une reponse libre du modele et une reponse fondee sur une base de connaissances

Par rapport a un RAG classique base sur des chunks de texte, ici l'approche avec SPARQL a l'avantage d'etre plus structuree et plus explicable. En revanche, elle depend beaucoup de la qualite du schema et de la capacite du modele a generer une requete correcte.

Dans mes essais, on voit bien cette limite :

- quand le modele identifie correctement l'entite et la bonne propriete du graphe prive, le resultat RAG est tres bon
- quand il melange les URI privees avec Wikidata, ou inverse le sens d'une relation, la requete devient fausse ou vide

Donc le RAG apporte ici un vrai gain de controle, mais seulement si la generation SPARQL reste suffisamment precise.

## 9.bis Bonus ajoutes
Pour renforcer le projet et le rendre plus presentable, j'ai ajoute plusieurs elements bonus :

- une petite UI locale avec `Streamlit` dans `app.py`
- une comparaison multi-modeles (`qwen2.5:0.5b` et `qwen2.5:1.5b`)
- des visualisations HTML des resultats
- un pipeline reproductible de bout en bout avec `scripts/run_td6_pipeline.py`

Ces ajouts restent directement relies au sujet, car ils servent a mieux demonstrer le systeme RAG, a comparer plusieurs petits modeles locaux, et a rendre la reproduction plus simple.

## 10. Conclusion
Le TD6 a ete prepare comme derniere etape du projet.

Le travail realise couvre :

- le chargement du graphe du TD4
- la generation de SPARQL a partir d'une question naturelle
- la comparaison baseline / RAG
- la boucle de reparation
- le jeu de questions d'evaluation
- le README de reproduction

Le principal constat est que le systeme RAG fait mieux que le baseline sur les questions directement reliees au graphe prive du projet, mais qu'il reste sensible aux erreurs de generation SPARQL. Avec `qwen2.5:1.5b`, le meilleur resultat obtenu sur l'evaluation est `3 bonnes reponses sur 5`, contre `1 sur 5` pour le baseline.

Pour un rendu final, il restera surtout a ajouter une ou deux captures d'ecran de l'execution en terminal si l'enseignant les exige strictement sous forme d'image.
