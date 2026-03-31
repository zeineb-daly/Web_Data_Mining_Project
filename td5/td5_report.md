# TD5 - Raisonnement symbolique et Knowledge Graph Embedding

## 1. Introduction
Dans ce TD, il fallait traiter deux parties assez differentes mais complementaires.

La premiere partie porte sur le raisonnement symbolique avec des regles SWRL a partir de l'ontologie `family.owl`.

La deuxieme partie consiste a reutiliser la base de connaissances construite au TD4 afin de faire des experiences de `Knowledge Graph Embedding (KGE)`, puis d'analyser les resultats obtenus.

Le domaine de mon projet reste le meme que dans le TD4, c'est-a-dire les troubles psychologiques, leurs symptomes, leurs traitements et les therapies associees.

## 2. Partie 1 - Regle SWRL sur `family.owl`
Le sujet demandait d'utiliser `Owlready2` comme moteur de raisonnement et d'ajouter la regle suivante :

```text
Person(?p), age(?p, ?a), greaterThan(?a, 60) -> oldPerson(?p)
```

L'idee est simple : si une personne a un age strictement superieur a 60, alors on peut inferer qu'elle appartient a la classe `oldPerson`.

J'ai implemente cette partie dans un script Python avec `Owlready2` et `Pellet`. Le resultat du raisonnement est sauvegarde dans un nouveau fichier OWL.

### Resultat obtenu
Les individus infers comme appartenant a la classe `oldPerson` sont :

- `Marie`
- `Peter`

Ce resultat est coherent avec la regle demandee.

## 3. Partie 2 - Preparation des donnees pour le KGE
Pour cette partie, je suis reparti du graphe final produit au TD4, et plus precisement de la version `KGE-ready`, qui contient deja uniquement des relations entre entites.

Avant l'entrainement, j'ai fait un nettoyage minimal mais necessaire :

- suppression des doublons
- conservation des triplets URI-URI uniquement
- reduction du nombre de relations a `200`, en gardant les plus frequentes

Ce dernier point a ete fait pour rester dans une taille exploitable et aussi pour rester proche des contraintes du TD precedent.

### Statistiques du graphe nettoye

- Nombre de triplets : `58 549`
- Nombre d'entites : `25 260`
- Nombre de relations : `200`

## 4. Construction des jeux d'apprentissage
Le sujet demandait un decoupage `train / validation / test` en `80 / 10 / 10`, en faisant attention a ne pas mettre dans `valid` ou `test` des entites absentes de `train`.

Le split obtenu est le suivant :

- Train : `46 839` triplets
- Validation : `5 855` triplets
- Test : `5 855` triplets

J'ai egalement prepare deux sous-jeux supplementaires pour l'etude de sensibilite a la taille :

- un jeu de `20 000` triplets
- un jeu de `50 000` triplets
- le jeu complet de `58 549` triplets

## 5. Modeles testes
Le sujet demandait d'entrainer au moins deux modeles de KGE. J'ai choisi :

- `TransE`
- `ComplEx`

J'ai garde la meme configuration pour tous les essais, afin que la comparaison soit plus juste :

- dimension des embeddings : `100`
- learning rate : `0.001`
- batch size : `1024`
- nombre d'epochs : `20`
- negative sampler : `basic`
- nombre de negatifs par triplet positif : `1`
- execution sur `CPU`

## 6. Resultats d'evaluation
L'evaluation a ete faite en `filtered link prediction`, comme demande dans le sujet, avec les mesures :

- `MRR`
- `Hits@1`
- `Hits@3`
- `Hits@10`

Les valeurs ont ete relevees a la fois pour `head prediction` et `tail prediction`.

### Tableau des resultats

| Modele | Taille | MRR | Hits@1 | Hits@3 | Hits@10 | MRR head | MRR tail | Hits@10 head | Hits@10 tail |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TransE | 20 000 | 0.001757 | 0.001000 | 0.001000 | 0.001500 | 0.001624 | 0.001889 | 0.001000 | 0.002000 |
| ComplEx | 20 000 | 0.000649 | 0.000000 | 0.000000 | 0.000500 | 0.000600 | 0.000699 | 0.000000 | 0.001000 |
| TransE | 50 000 | 0.000458 | 0.000000 | 0.000200 | 0.000300 | 0.000334 | 0.000582 | 0.000000 | 0.000600 |
| ComplEx | 50 000 | 0.000388 | 0.000000 | 0.000000 | 0.000400 | 0.000395 | 0.000381 | 0.000600 | 0.000200 |
| TransE | complet | 0.000394 | 0.000000 | 0.000000 | 0.000427 | 0.000333 | 0.000454 | 0.000342 | 0.000512 |
| ComplEx | complet | 0.000390 | 0.000000 | 0.000171 | 0.000342 | 0.000358 | 0.000422 | 0.000342 | 0.000342 |

## 7. Comparaison des modeles
Le meilleur resultat obtenu dans ce TD est celui de `TransE` sur le sous-jeu `20 000`.

Le meilleur score est :

- `MRR = 0.0017566807800903916`

Honnetement, les scores restent tres faibles dans tous les cas. Donc il ne faut pas surinterpreter les performances. On peut quand meme tirer quelques observations :

- sur `20k`, `TransE` est meilleur que `ComplEx`
- sur `50k` et sur le jeu complet, les deux modeles restent faibles
- `ComplEx`, qui est souvent meilleur en theorie sur certaines relations asymetriques, ne prend pas ici un avantage clair

Je pense que cela vient surtout de la nature du graphe obtenu apres expansion au TD4. Le graphe est riche, mais il contient aussi beaucoup d'entites externes et des relations assez heterogenes. Donc meme si on a plus de donnees, on n'a pas forcement plus de structure utile pour l'apprentissage.

## 8. Influence de la taille du graphe
Le sujet demandait aussi d'etudier l'effet de la taille du KB.

Dans mon cas, le constat est assez net :

- le meilleur resultat est obtenu sur `20k`
- les performances baissent sur `50k`
- elles restent tres basses sur le jeu complet

Normalement, on pourrait s'attendre a ce qu'un plus grand graphe aide les embeddings. Mais ici, l'augmentation de taille semble surtout ajouter du bruit et de l'heterogeneite. Ce point est important, parce qu'il montre que la qualite du graphe compte au moins autant que sa taille.

## 9. Analyse des plus proches voisins
Le sujet demandait une analyse des voisins proches du meilleur modele.

J'ai donc calcule les voisins les plus proches pour quelques entites du domaine prive, par exemple :

- `Agoraphobia`
- `MajorDepressiveDisorder`
- `BipolarDisorder`
- `CognitiveBehavioralTherapy`
- `SelectiveSerotoninReuptakeInhibitor`

Le probleme est que les voisins obtenus sont souvent peu coherents du point de vue semantique. Par exemple, on retrouve parfois des maladies tres differentes, des substances, voire des entites assez eloignees du domaine mental.

Cela confirme les faibles scores de prediction de liens : l'espace vectoriel appris n'est pas tres propre dans cette experience.

## 10. Visualisation t-SNE
Une visualisation `t-SNE` a aussi ete produite pour observer si les entites privees du projet se regroupent selon leur classe ontologique.

L'image generee se trouve ici :

`figures/tsne_private_entities.png`

On observe quelques regroupements locaux, mais il n'y a pas de separation tres nette entre toutes les classes. La encore, cela reste coherent avec les autres resultats.

## 11. Comportement des relations
Le cours `KnowledgeInference` explique que certains modeles se comportent mieux selon le type de relation :

- relations symetriques
- relations inverses
- relations de composition
- relations asymetriques

Dans mon graphe, j'ai surtout regarde :

- une relation inverse possible : `treatedBy` / `usedFor`
- une structure de composition du type `treatedBy + belongsToClass`

J'ai observe `17` paires compatibles avec une logique inverse dans la partie privee du graphe.

Malgre cela, les resultats restent faibles. Donc dans ce projet, la difficulte ne vient pas seulement du choix du modele, mais surtout de la qualite et de l'homogeneite du graphe utilise.

## 12. Comparaison entre raisonnement symbolique et embeddings
Le cours fait une vraie difference entre :

- le raisonnement symbolique, qui applique des regles explicites
- le raisonnement par embeddings, qui repose sur des similarites apprises

Pour faire cette comparaison sur mon projet, j'ai defini la regle suivante :

```text
treatedBy(?d, ?m) ^ belongsToClass(?m, SelectiveSerotoninReuptakeInhibitor) -> SSRIResponsiveDisorder(?d)
```

Cette regle permet d'inferer plusieurs troubles :

- `Agoraphobia`
- `AnxietyDisorder`
- `MajorDepressiveDisorder`
- `ObsessiveCompulsiveDisorder`
- `PanicDisorder`
- `SocialAnxietyDisorder`

Ce point est interessant parce que la regle symbolique donne ici un resultat clair, explicable et directement justifiable.

A l'inverse, le modele d'embedding ne reconstruit pas explicitement cette regle. Il fournit seulement des proximités dans l'espace vectoriel, et dans mon cas ces proximités ne sont pas tres convaincantes.

Donc, sur ce projet, le raisonnement symbolique est nettement plus interpretable et plus fiable pour des motifs logiques simples.

## 13. Discussion critique
Avec le recul, plusieurs choix du TD4 ont eu un impact direct sur les resultats du TD5 :

- l'expansion Wikidata a apporte beaucoup d'information, mais aussi du bruit
- certaines relations sont tres utiles, d'autres beaucoup moins
- le graphe final est grand, mais pas toujours homogene
- la partie privee du graphe est plutot propre, alors que la partie ouverte est plus difficile a controler

Je pense que c'est la raison principale pour laquelle les resultats de KGE sont assez faibles. Le TD reste quand meme interessant, parce qu'il montre bien qu'un grand graphe n'est pas automatiquement un bon graphe pour l'apprentissage.

## 14. Conclusion
Dans ce TD, j'ai traite les deux parties demandees :

- le raisonnement SWRL sur `family.owl`
- les experiences de `Knowledge Graph Embedding` sur le graphe du TD4

La partie SWRL fonctionne correctement et permet bien d'inferer les individus `oldPerson`.

La partie KGE a aussi ete menee jusqu'au bout avec :

- le nettoyage des donnees
- le split `train/valid/test`
- l'entrainement de deux modeles
- l'evaluation filtrée
- l'etude selon la taille du graphe
- l'analyse des voisins
- la visualisation `t-SNE`
- la comparaison entre raisonnement symbolique et embeddings

Le principal resultat de ce TD est que, dans mon projet, le raisonnement symbolique donne des conclusions plus claires que les embeddings, tandis que les modeles KGE restent limites par le bruit et l'heterogeneite du graphe etendu.
