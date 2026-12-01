# Lab 3 : classification de textes arabes sur la santé (RNN, BiRNN, GRU, LSTM) et génération avec GPT-2

Master MBD - Deep Learning - Pr. Elaachak

## 1. Objectif

Prédire la pertinence d'un texte arabe pour le thème santé, notée de 0 à 10, puis discrétisée en 3 classes. Comparer quatre architectures récurrentes (RNN, BiRNN, GRU, LSTM) à une baseline linéaire, puis fine-tuner GPT-2 pour générer du texte santé.

## 2. Dataset

- **Sources** : Al Jazeera (rubrique santé, `/health/AAAA/M/J/...`) et Altibbi (rubriques nutrition, système digestif et dentaire). Pour la classe « faible », quelques articles d'actualité d'Al Jazeera (politique, sport, automobile, voyage) ont été ajoutés.
- **Collecte** : BeautifulSoup et requests, pause de 2 s entre requêtes, en-tête User-Agent d'étudiant. [Indique si tu as vérifié robots.txt et ce que tu y as trouvé.]
- **Annotation** : réalisée manuellement par l'étudiant selon la grille ci-dessous. Aucune note n'a été générée automatiquement.
- **Taille finale** : 123 textes notés.

### Grille de notation (en trois questions)

1. Le texte parle-t-il de santé ? Non : 0 à 2. Oui : question 2.
2. Traite-t-il de nutrition ? Oui : 7 à 10. Non : 3 à 6.
3. Est-il précis et informatif ? Détermine la note dans la fourchette.

### Discrétisation

| Classe | Scores | Nombre de textes |
|---|---|---|
| faible | 0 à 3 | 23 |
| moyen | 4 à 6 | 25 |
| élevé | 7 à 10 | 75 |

Le déséquilibre est important. Il s'explique par la grille : la classe « élevé » ne contient que les textes nutrition, qui ont été la majorité du corpus santé.

## 3. Prétraitement

Suppression des diacritiques et du tatweel, normalisation des alif et du ya, conservation des seules lettres arabes (la virgule arabe ne doit pas être gardée, sinon elle crée des doublons de mots), suppression des stop words NLTK normalisés de la même façon, filtrage des mots d'une lettre, stemming léger avec Tashaphyne. Longueur maximale : 200 tokens.

## 4. Protocole

- **Split simple** : 78 train / 20 validation / 25 test, stratifié. La configuration est choisie sur la validation, le test est utilisé une seule fois.
- **Validation croisée imbriquée** : 5 plis stratifiés. Dans chaque pli, la configuration est choisie sur une validation interne (20 % du train du pli), le test du pli n'est jamais utilisé pour ce choix.
- **Grille d'hyperparamètres** (volontairement petite, 4 configurations) : (emb, hid, lr, dropout) ∈ {(64,64,1e-3,0.5), (128,128,1e-3,0.5), (64,128,5e-4,0.3), (128,64,1e-3,0.3)}.
- **Entraînement** : Adam, perte pondérée par l'inverse de la fréquence des classes, early stopping (patience 5, 30 époques maximum), clip du gradient à 1.0.
- **Baseline** : TF-IDF + régression logistique avec pondération équilibrée, sur les mêmes données.
- **Graine** : 42.

## 5. Résultats

### Split simple (test de 25 textes)

| Modèle | Config retenue | F1 val | Accuracy test | F1 macro test |
|---|---|---|---|---|
| RNN | (128, 64, 1e-3, 0.3) | 0.493 | 0.36 | 0.321 |
| BiRNN | (64, 128, 5e-4, 0.3) | 0.502 | 0.52 | 0.380 |
| GRU | (64, 128, 5e-4, 0.3) | 0.480 | 0.32 | 0.221 |
| LSTM | (128, 64, 1e-3, 0.3) | 0.509 | 0.36 | 0.350 |
| **Baseline TF-IDF + LR** | - | - | 0.80 | **0.794** |

### Validation croisée imbriquée (5 plis, 123 textes)

| Modèle | Accuracy (moy ± é.t.) | F1 macro (moy ± é.t.) |
|---|---|---|
| RNN | 0.350 ± 0.062 | 0.263 ± 0.074 |
| BiRNN | 0.480 ± 0.044 | 0.402 ± 0.088 |
| GRU | 0.497 ± 0.156 | 0.432 ± 0.128 |
| LSTM | 0.414 ± 0.159 | 0.295 ± 0.108 |
| **TF-IDF + LR** | **0.789 ± 0.095** | **0.730 ± 0.124** |

La configuration retenue change d'un pli à l'autre (détails dans `data/cv_pli_*.csv`).

### Génération GPT-2

- Modèle : `aubmindlab/aragpt2-base`, fine-tuné 4 époques sur 2 074 paragraphes issus des textes notés 7 ou plus.
- Perte : 4.51 → 2.55.
- BLEU sur 10 paragraphes réservés (amorce de 8 mots, référence de 40 mots) : 0.006 avant, 0.035 après fine-tuning.

## 6. Analyse : pourquoi la baseline bat les RNN

Ce résultat ne confirme pas l'hypothèse de départ : les réseaux récurrents ne dépassent pas une régression logistique sur TF-IDF. Plusieurs causes sont probables, et je ne peux pas toutes les départager avec ce corpus.

1. **Corpus trop petit.** 123 textes, dont 78 en apprentissage dans le split simple. Les RNN ont besoin de beaucoup plus de données pour apprendre une représentation des mots à partir de zéro, alors que TF-IDF n'apprend qu'un poids par mot.
2. **Troncature.** Les textes font en moyenne plusieurs milliers de caractères. Les RNN ne lisent que les 200 premiers tokens, alors que TF-IDF utilise le texte entier.
3. **Classes déséquilibrées et frontière subjective.** La classe moyen est la plus difficile pour tous les modèles (F1 entre 0.12 et 0.61). Elle correspond à la frontière la plus subjective de la grille : « santé générale » ou « santé précise ».
4. **Effet de thème.** La classe faible contient surtout des articles politique, sport et automobile. La baseline peut donc séparer cette classe par le vocabulaire thématique, et pas seulement par la pertinence santé. [Si tu as lancé le test « santé seule », indique son résultat ici.]
5. **Tuning instable.** Avec 4 configurations et des validations internes de 20 textes, le meilleur choix d'hyperparamètres dépend du pli. Les écarts entre RNN (GRU, BiRNN, LSTM, RNN) sont à l'intérieur de l'écart-type : on ne peut pas dire que l'un est meilleur que les autres.

La classe élevé est la mieux reconnue par tous les modèles (F1 entre 0.49 et 0.87), car elle est la plus représentée.

## 7. Limites

- Très petit corpus, test de 25 textes dans le split simple : une seule prédiction modifie fortement le F1.
- Notation subjective, faite par un seul annotateur, sans accord inter-annotateurs.
- Déséquilibre entre classes, pondération utilisée comme correctif partiel.
- Grille d'hyperparamètres réduite faute de temps.
- Corpus limité à deux sites santé et quelques articles d'actualité.
- GPT-2 : modèle arabe utilisé, mais évaluation BLEU sur seulement 10 paragraphes. Le BLEU reste faible en génération libre ; la comparaison avant/après est la seule mesure significative.

## 8. Difficultés rencontrées

- Déconnexion de session Colab : les premières notes ont été perdues et l'annotation a dû être refaite.
- Chemins Drive et chargement de fichiers : plusieurs erreurs de dossier avant de stabiliser le notebook.
- Classe faible initialement vide (un seul texte), ce qui bloquait le split stratifié. Résolu par l'ajout d'articles hors santé.
- Scraping : sites à structure variable, pagination à repérer, contenus très longs.
- Temps de calcul de la validation croisée imbriquée (plusieurs dizaines de minutes sur GPU T4).

## 9. Utilisation d'outils d'assistance

Un assistant IA (Claude) a aidé à écrire la structure du code, à corriger des erreurs d'exécution et à rédiger certaines parties du README. **Les notes du dataset ont été attribuées par l'étudiant**, selon la grille décrite ci-dessus. L'analyse des résultats et la synthèse personnelle sont les miennes.

## 10. Synthèse personnelle

[À RÉDIGER PAR L'ÉTUDIANT : ce que tu as appris sur les RNN, GRU et LSTM, la difficulté du prétraitement arabe, le transfer learning avec GPT-2, les limites de la notation manuelle, et ce que tu changerais avec plus de temps.]

## 11. Reproduction

1. Ouvrir `notebooks/Lab3_NLP_arabe.ipynb` sur Kaggle ou Colab, avec GPU activé.
2. Placer `data/dataset.csv` dans le dossier de travail.
3. Exécuter les cellules dans l'ordre (le scraping est désactivé par défaut, `RUN_SCRAPING = False`).
