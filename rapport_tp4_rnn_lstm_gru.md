# Rapport TP4 : Comparaison de RNN, LSTM et GRU pour la classification de sentiment (IMDB)

**Auteur :** Halimi Mohamed Salah Eddine  
**Environnement d'exécution :** Google Colab, GPU NVIDIA Tesla T4 (`cuda`), PyTorch  
**Code source :** [tp4_rnn_lstm_gru.ipynb](file:///D:/TPs/NLP/TP4/tp4_rnn_lstm_gru.ipynb)

---

## 1. Protocole expérimental et hyperparamètres

Afin de garantir une comparaison équitable entre les trois architectures récurrentes (**Vanilla RNN**, **LSTM** et **GRU**), tous les modèles partagent strictement le même pipeline de données, le même vocabulaire, les mêmes dimensions et les mêmes hyperparamètres d'optimisation. Seule la couche récurrente varie.

### 1.1 Données et prétraitement
* **Jeu de données :** IMDB Movie Reviews (`stanfordnlp/imdb`, 50 000 critiques binaires équilibrées : Négatif = 0, Positif = 1).
* **Découpage :** 22 500 critiques d'entraînement, 2 500 critiques de validation (10 % du split d'entraînement, découpage stratifié avec `random_state=42`), et 25 000 critiques de test (évaluées uniquement à la fin).
* **Nettoyage et tokenisation :** suppression des balises HTML (`<[^>]+>`), passage en minuscules, extraction par expression régulière `[a-z']+|[!?.,]`.
* **Vocabulaire :** construit **exclusivement sur le split d'entraînement** afin d'éviter toute fuite de données (*data leakage*). Taille totale : **20 002 tokens** (les 20 000 mots les plus fréquents + `<pad>` à l'index 0 et `<unk>` à l'index 1).
* **Padding dynamique :** troncature à `max_len = 256` tokens (couvrant **66,0 %** des critiques d'entraînement sans troncature ; médiane = 194, 75e percentile = 313, 90e percentile = 505, 95e percentile = 657) et padding jusqu'à la longueur maximale du batch.

### 1.2 Architecture et hyperparamètres d'entraînement
| Paramètre | Valeur |
| :--- | :--- |
| Dimension d'embedding (`emb_dim`) | 128 (`padding_idx=0`) |
| Dimension cachée (`hidden_dim`) | 128 |
| Nombre de couches / Direction | 1 couche, unidirectionnel (sauf Expérience 4) |
| Tête de classification | Dernier état caché réel (`length - 1`) → couche linéaire (`128 → 2`) |
| Optimiseur | Adam (`lr = 1e-3`) |
| Fonction de perte | `CrossEntropyLoss` |
| Taille de batch (`batch_size`) | 64 |
| Nombre d'époques | 8 |
| Gradient clipping | Norme L2 maximale = `1.0` |
| Seeds (Expérience 1) | `42, 123, 456` |

### 1.3 Validation des cellules *from scratch*
Avant d'utiliser les couches natives PyTorch (`nn.RNN`, `nn.LSTM`, `nn.GRU` avec `pack_padded_sequence`), les cellules implémentées à la main ont été vérifiées par copie des poids sur un batch aléatoire :

* **RNNCellScratch vs `nn.RNN` :** écart maximal absolu = `0.00e+00` (< $10^{-5}$, validé).
* **LSTMCellScratch vs `nn.LSTM` :** écart maximal absolu = `8.94e-08` (< $10^{-5}$, validé après réordonnancement des portes `(i, f, o, g)` vers `(i, f, g, o)`).
* **GRUCellScratch vs `nn.GRU` :** écart observé = `6.68e-01` dû à une différence de convention sur la porte de mise à jour $z_t$ entre l'équation classique du sujet $h_t = (1 - z_t) h_{t-1} + z_t n_t$ et la convention interne de PyTorch `nn.GRU` $h_t = (1 - z_t) n_t + z_t h_{t-1}$ (le rôle de $z_t$ et $1 - z_t$ étant inversé).

---

## 2. Tableaux et figures

### Figure 1 : Distribution des longueurs des critiques (Train)
![Distribution des longueurs des critiques IMDB](figures/fig_1.png)  
*Figure 1 : Distribution des longueurs en tokens sur le jeu d'entraînement IMDB (médiane = 194 tokens ; 66,0 % des critiques ont une longueur $\le 256$ tokens).*

### Figure 2 : Courbes d'entraînement (Partie C, seed = 42)
![Courbes d'entraînement RNN, LSTM et GRU](figures/fig_2.png)  
*Figure 2 : Évolution de la perte (train/validation), de la précision en validation et de la norme moyenne du gradient avant clipping sur 8 époques (`seed = 42`).*

### Figure 3 : Matrices de confusion sur le jeu de test (Partie C, seed = 42)
![Matrices de confusion sur le jeu de test](figures/fig_3.png)  
*Figure 3 : Matrices de confusion sur les 25 000 critiques de test (`seed = 42`) pour RNN (Acc = 0,770), LSTM (Acc = 0,839) et GRU (Acc = 0,855).*

### Tableau 1 : Expérience 1 — Comparaison Baseline sur 3 seeds (`42, 123, 456`)
| Modèle | Paramètres | Test Accuracy (moy. ± std) | Test Macro F1 (moy. ± std) | Temps / époque (s) | Meilleure époque moy. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RNN** | 2 593 538 | 0,7604 ± 0,0085 | 0,7601 ± 0,0087 | 6,42 s | 6,33 |
| **LSTM** | 2 692 610 | 0,8410 ± 0,0027 | 0,8408 ± 0,0028 | 6,70 s | 6,00 |
| **GRU** | 2 659 586 | **0,8560 ± 0,0036** | **0,8559 ± 0,0037** | 7,05 s | 5,33 |

### Tableau 2 & Figure 4 : Expérience 2 — Sensibilité à la longueur maximale (`seed = 42`)
| Longueur max (`tokens`) | RNN Test Acc (F1) | LSTM Test Acc (F1) | GRU Test Acc (F1) |
| :---: | :---: | :---: | :---: |
| **50** | 0,6759 (0,6758) | 0,7384 (0,7382) | 0,7377 (0,7364) |
| **100** | 0,7139 (0,7137) | 0,7850 (0,7843) | 0,7993 (0,7990) |
| **200** | 0,7388 (0,7384) | 0,8302 (0,8297) | 0,8460 (0,8457) |
| **400** | 0,7785 (0,7784) | 0,8536 (0,8536) | **0,8676 (0,8676)** |

![Sensibilité à la longueur maximale](figures/fig_4.png)  
*Figure 4 : Évolution de la Test Accuracy en fonction de la longueur maximale (`50, 100, 200, 400` tokens) pour RNN, LSTM et GRU.*

### Tableau 3 : Expérience 4 — Unidirectionnel vs Bidirectionnel (`seed = 42`, `max_len = 256`)
| Modèle | Direction | Paramètres | Test Accuracy | Test Macro F1 | Temps / époque (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **RNN** | Unidirectionnel | 2 593 538 | **0,7703** | **0,7701** | 6,51 s |
| **RNN** | Bidirectionnel | 2 626 818 | 0,7645 | 0,7643 | 9,38 s |
| **LSTM** | Unidirectionnel | 2 692 610 | **0,8391** | **0,8389** | 6,92 s |
| **LSTM** | Bidirectionnel | 2 824 962 | 0,8308 | 0,8307 | 10,32 s |
| **GRU** | Unidirectionnel | 2 659 586 | **0,8550** | **0,8549** | 6,74 s |
| **GRU** | Bidirectionnel | 2 758 914 | 0,8471 | 0,8469 | 10,59 s |

---

## 3. Analyse et réponses aux questions

1. **Le Vanilla RNN s'est-il entraîné de manière fiable ? Que montrent les courbes de perte et de gradient ?**  
   Non, son apprentissage est nettement moins efficace et plus instable que celui du LSTM et du GRU. Sur la Figure 2 (`seed = 42`), la perte d'entraînement du RNN descend lentement (`0,6833 → 0,3081`) mais la perte de validation stagne autour de `0,588–0,616` dès l'époque 3, plafonnant à `0,7703` d'accuracy sur le test (moyenne de `0,7604 ± 0,0085` sur 3 seeds, soit le plus grand écart-type des trois modèles). De plus, la norme moyenne de son gradient reste élevée et instable tout au long de l'entraînement (`1,29` à `2,10`), alors que celle du GRU décroît régulièrement (`1,47 → 0,61`) à mesure qu'il converge. Sur l'Expérience 2, le RNN reste environ 7 à 11 points en dessous du LSTM et du GRU à toutes les longueurs, confirmant sa difficulté à propager l'information sur de longues séquences (*vanishing gradient*).

2. **La différence entre LSTM et GRU est-elle plus grande que la variation inter-seeds ?**  
   **Oui, nettement.** Sur l'Expérience 1 (3 seeds), le GRU atteint `0,8560 ± 0,0036` et le LSTM atteint `0,8410 ± 0,0027` en Test Accuracy. L'écart entre les deux architectures est de **+0,0150 (+1,50 point)** en faveur du GRU (et +1,51 point en Macro F1), ce qui est **4 à 5 fois supérieur** à l'écart-type inter-seeds de chacun des deux modèles (`0,0027` pour LSTM et `0,0036` pour GRU). La supériorité du GRU sur cette configuration est donc statistiquement cohérente et non due au hasard de l'initialisation.

3. **Comment le nombre de paramètres est-il lié au temps d'entraînement par époque ?**  
   Dans nos modèles, la grande majorité des paramètres se trouve dans la couche d'embedding (`20 002 × 128 = 2 560 256` paramètres, soit ~95–99 % du total), ce qui explique que les totaux soient proches : `2,59M` (RNN), `2,66M` (GRU) et `2,69M` (LSTM). Le temps par époque sur GPU T4 est également très proche : `6,42 s` (RNN), `6,70 s` (LSTM) et `7,05 s` (GRU). La différence de temps ne vient pas uniquement du nombre total de paramètres, mais du **coût séquentiel par pas de temps** et du degré de parallélisation/fusion des opérations dans les noyaux cuDNN (les 3 portes du GRU et les 4 portes du LSTM effectuent plus de multiplications matricielles séquentielles à chaque pas $t$ que le RNN). Lorsque l'on passe en mode **bidirectionnel** (Expérience 4), le nombre de pas séquentiels double effectivement, faisant passer le temps d'époque de ~`6,5–6,9 s` à ~`9,4–10,6 s` (+45 à +55 %).

4. **Quel modèle choisir pour un système en production avec un budget de latence strict, et pourquoi ?**  
   Pour un système en production avec une contrainte de latence stricte, le **GRU unidirectionnel** offre le meilleur compromis : il obtient la **meilleure précision (`85,60 %`)**, converge plus vite en nombre d'époques (`5,33` époques en moyenne contre `6,00` pour LSTM et `6,33` pour RNN), possède moins de paramètres récurrents que le LSTM (`2,66M` vs `2,69M`) et évite le surcoût de ~50 % du mode bidirectionnel. *(Si la contrainte de latence est extrême au point d'exiger le temps d'inférence minimal absolu et qu'une baisse de ~9 points de précision est acceptable, seul le RNN est légèrement plus rapide par pas de temps, mais un GRU avec `max_len` réduit à 200 reste déjà à `84,60 %` pour un coût réduit.)*

5. **Citer une limite de notre protocole expérimental.**  
   Notre protocole présente plusieurs limites, notamment :
   - **Absence de réglage d'hyperparamètres par modèle et entraînement court (8 époques sans régularisation/dropout) :** les trois architectures utilisent exactement le même `lr = 1e-3` et aucune couche de `Dropout`, ce qui pénalise par exemple les modèles bidirectionnels (qui surapprennent légèrement plus vite sur 8 époques : `84,71 %` vs `85,50 %` pour le GRU) et avantage potentiellement l'architecture la plus adaptée par défaut à ce learning rate.
   - **Jeu de données unique et troncature à 256 tokens :** 34,0 % des critiques IMDB dépassent 256 tokens et sont tronquées, ce qui peut masquer des nuances ou un verdict exprimé en fin de critique.

---

## 4. Analyse d'erreurs (5 critiques mal classées par modèle sur le Test)

### 4.1 Vanilla RNN
1. **[Index 4] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"First off let me say, If you haven't enjoyed a Van Damme movie since bloodsport, you probably will not like this movie. Most of these movies may not have the best plots or best actors but I enjoy these kinds of movies for what they are. This movie is much better than any of the m..."*  
   **Explication :** Le début contient des formulations positives (*"enjoy"*, *"much better"*), que le RNN retient mal ou sur-pondère sans saisir la restriction conditionnelle et la critique globale négative qui suit.
2. **[Index 11] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Blind Date (Columbia Pictures, 1934), was a decent film, but I have a few issues with this film. First of all, I don't fault the actors in this film at all, but more or less, I have a problem with the script..."*  
   **Explication :** Critique nuancée commençant par un compliment (*"decent film"*, *"don't fault the actors"*) suivi de critiques sur le scénario ; le RNN est trompé par le vocabulaire positif initial.
3. **[Index 18] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Ben, (Rupert Grint), is a deeply unhappy adolescent, the son of his unhappily married parents. His father, (Nicholas Farrell), is a vicar and his mother, (Laura Linney), is ... well, let's just say she's a somewhat hypocritical soldier in Jesus' army..."*  
   **Explication :** Synopsis long et descriptif qui consomme la majeure partie de la fenêtre de 256 tokens ; le RNN oublie le contexte initial ou manque d'informations sur le jugement final souvent placé après le résumé.
4. **[Index 21] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Dr Stephens (Micheal Harvey) runs a mental asylum. He has a different approach to the insane. He conducts unorthodox methods of treatment. He treats everyone like family..."*  
   **Explication :** Description de l'intrigue utilisant des termes apparemment positifs (*"like family"*) avant que la critique ne pointe les défauts du film plus loin dans le texte.
5. **[Index 22] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"The Forgotten (AKA: Don't Look In The Basement) is a very cheaply made and very old looking horror movie. The story is very slow and never really reaches anything worth getting excited about. The patients at the asylum are embarrassingly funny..."*  
   **Explication :** L'expression *"worth getting excited about"* (avec négation *"never"*) et le mot *"funny"* (précédé de *"embarrassingly"*) piègent le RNN qui ne gère pas bien la portée des négations et adverbes.

### 4.2 LSTM
1. **[Index 11] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Blind Date (Columbia Pictures, 1934), was a decent film, but I have a few issues with this film. First of all, I don't fault the actors..."*  
   **Explication :** Comme le RNN, le LSTM est piégé par la structure concessive (*"decent film, but..."*) où les éloges sur les acteurs contrebalancent les critiques sur le script.
2. **[Index 18] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Ben, (Rupert Grint), is a deeply unhappy adolescent..."*  
   **Explication :** Long résumé narratif avant l'avis réel ; la troncature à 256 tokens coupe probablement la conclusion négative de l'auteur.
3. **[Index 25] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"I of course saw the previews for this at the beginning of some other Lion's Gate extravaganza, so of course it was only the best parts and therefore looked intriguing. And it is, to a point..."*  
   **Explication :** Ironie et nuance (*"only the best parts"*, *"looked intriguing. And it is, to a point"*). Le modèle interprète *"best"* et *"intriguing"* comme des marques positives.
4. **[Index 28] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Four things intrigued me as to this film - firstly, it stars Carly Pope (of "Popular" fame), who is always a pleasure to watch. Secdonly, it features brilliant New Zealand actress Rena Owen..."*  
   **Explication :** L'auteur énumère d'abord quatre points très élogieux (*"intrigued"*, *"always a pleasure"*, *"brilliant"*) avant d'expliquer pourquoi le film l'a déçu par la suite (probablement après les 256 premiers tokens).
5. **[Index 36] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Beware, My Lovely (1952) Dir: Harry Horner ... Credulity-straining thriller from the pioneering producer team..."*  
   **Explication :** Style très descriptif/cinéphile avec des mots valorisants (*"pioneering"*, *"thriller"*) alors que le jugement est négatif (*"credulity-straining"* contient des mots rares possiblement mappés vers `<unk>`).

### 4.3 GRU
1. **[Index 4] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"First off let me say, If you haven't enjoyed a Van Damme movie since bloodsport, you probably will not like this movie... I enjoy these kinds of movies for what they are. This movie is much better than any of the m..."*  
   **Explication :** Critique ambiguë mêlant avertissement négatif et appréciation personnelle (*"I enjoy"*, *"much better"*), difficile à trancher même pour un lecteur humain sur les premiers mots.
2. **[Index 11] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Blind Date (Columbia Pictures, 1934), was a decent film, but I have a few issues..."*  
   **Explication :** Même erreur que RNN et LSTM : critique mitigée/nuancée avec début positif.
3. **[Index 20] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Low budget horror movie. If you don't raise your expectations too high, you'll probably enjoy this little flick. Beginning and end are pretty good, middle drags at times..."*  
   **Explication :** Critique très mitigée (*"you'll probably enjoy"*, *"pretty good"* vs *"middle drags"*), classée positive à cause du vocabulaire globalement indulgent malgré une note IMDB négative.
4. **[Index 25] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"I of course saw the previews for this... looked intriguing. And it is, to a point..."*  
   **Explication :** Même erreur que le LSTM : déception formulée de manière polie et nuancée après des termes positifs (*"best parts"*, *"intriguing"*).
5. **[Index 29] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Never ever take a film just for its good looking title. Although it all starts well, the film suffers the same imperfections you see in B-films..."*  
   **Explication :** Présence de mots positifs (*"good looking"*, *"starts well"*) dans une structure concessive (*"Although..."*) ; de plus, la faute de frappe/syntaxe (*"does not any more how to end"*) peut perturber la compréhension de la critique.
