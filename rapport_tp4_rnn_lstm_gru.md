# TP4 : Comparaison de RNN, LSTM et GRU pour la classification de sentiment (IMDB)

Halimi Mohamed Salah Eddine  
Environnement : Google Colab (GPU Tesla T4, PyTorch)  
Notebook : `tp4_rnn_lstm_gru.ipynb`

---

## 1. Protocole expérimental et hyperparamètres

Pour comparer équitablement les trois architectures récurrentes (Vanilla RNN, LSTM et GRU), tous les modèles utilisent exactement le même prétraitement, le même vocabulaire, les mêmes dimensions et les mêmes hyperparamètres d'entraînement. Seule la couche récurrente change d'un modèle à l'autre.

### 1.1 Données et prétraitement
* **Dataset :** IMDB Movie Reviews (`stanfordnlp/imdb`, 50 000 critiques équilibrées : 0 = Négatif, 1 = Positif).
* **Découpage :** 22 500 critiques pour l'entraînement, 2 500 pour la validation (10 % pris sur le train de façon stratifiée avec `random_state=42`) et 25 000 pour le test (utilisées uniquement pour l'évaluation finale).
* **Nettoyage et tokenisation :** suppression des balises HTML (`<[^>]+>`), mise en minuscules, puis découpage avec l'expression régulière `[a-z']+|[!?.,]`.
* **Vocabulaire :** construit uniquement sur les données d'entraînement pour éviter toute fuite de données (*data leakage*). Il contient **20 002 tokens** (les 20 000 mots les plus fréquents + `<pad>` à l'index 0 et `<unk>` à l'index 1).
* **Padding dynamique :** troncature à `max_len = 256` tokens (ce qui couvre **66,0 %** des critiques d'entraînement sans les couper ; médiane = 194, 75e percentile = 313, 90e percentile = 505, 95e percentile = 657) et padding jusqu'à la longueur max de chaque batch.

### 1.2 Architecture et hyperparamètres
| Paramètre | Valeur |
| :--- | :--- |
| Dimension d'embedding (`emb_dim`) | 128 (`padding_idx=0`) |
| Dimension cachée (`hidden_dim`) | 128 |
| Couches / Direction | 1 couche, unidirectionnel (sauf Expérience 4) |
| Classifieur | Dernier état caché réel (`length - 1`) → couche linéaire (`128 → 2`) |
| Optimiseur | Adam (`lr = 1e-3`) |
| Fonction de perte | `CrossEntropyLoss` |
| Taille de batch (`batch_size`) | 64 |
| Époques | 8 |
| Gradient clipping | Norme L2 max = `1.0` |
| Seeds (Expérience 1) | `42, 123, 456` |

### 1.3 Validation des cellules *from scratch*
Avant d'utiliser les couches natives PyTorch (`nn.RNN`, `nn.LSTM`, `nn.GRU` avec `pack_padded_sequence`), j'ai vérifié mes cellules codées à la main en copiant leurs poids dans les couches PyTorch sur un batch aléatoire :

* **RNNCellScratch vs `nn.RNN` :** écart max = `0.00e+00` (< $10^{-5}$, validé).
* **LSTMCellScratch vs `nn.LSTM` :** écart max = `8.94e-08` (< $10^{-5}$, validé après réordonnancement des portes `(i, f, o, g)` vers `(i, f, g, o)`).
* **GRUCellScratch vs `nn.GRU` :** écart = `6.68e-01`, qui vient de la différence de convention sur la porte de mise à jour $z_t$ entre la formule du sujet $h_t = (1 - z_t) h_{t-1} + z_t n_t$ et celle de PyTorch $h_t = (1 - z_t) n_t + z_t h_{t-1}$ (les poids de $z_t$ et $1 - z_t$ sont inversés).

---

## 2. Tableaux et figures

### Figure 1 : Distribution des longueurs des critiques (Train)
![Distribution des longueurs des critiques IMDB](figures/fig_1.png)  
*Figure 1 : Distribution des longueurs en tokens sur le train IMDB (médiane = 194 tokens, 66,0 % des critiques font $\le 256$ tokens).*

### Figure 2 : Courbes d'entraînement (Partie C, seed = 42)
![Courbes d'entraînement RNN, LSTM et GRU](figures/fig_2.png)  
*Figure 2 : Loss (train/validation), accuracy de validation et norme moyenne du gradient avant clipping sur 8 époques (`seed = 42`).*

### Figure 3 : Matrices de confusion sur le jeu de test (Partie C, seed = 42)
![Matrices de confusion sur le jeu de test](figures/fig_3.png)  
*Figure 3 : Matrices de confusion sur les 25 000 critiques de test (`seed = 42`) pour RNN (Acc = 0,770), LSTM (Acc = 0,839) et GRU (Acc = 0,855).*

### Tableau 1 : Expérience 1 : Comparaison Baseline sur 3 seeds (`42, 123, 456`)
| Modèle | Paramètres | Test Accuracy (moy. ± std) | Test Macro F1 (moy. ± std) | Temps / époque (s) | Meilleure époque moy. |
| :--- | :---: | :---: | :---: | :---: | :---: |
| RNN | 2 593 538 | 0,7604 ± 0,0085 | 0,7601 ± 0,0087 | 6,42 s | 6,33 |
| LSTM | 2 692 610 | 0,8410 ± 0,0027 | 0,8408 ± 0,0028 | 6,70 s | 6,00 |
| GRU | 2 659 586 | **0,8560 ± 0,0036** | **0,8559 ± 0,0037** | 7,05 s | 5,33 |

### Tableau 2 et Figure 4 : Expérience 2 : Sensibilité à la longueur maximale (`seed = 42`)
| Longueur max (`tokens`) | RNN Test Acc (F1) | LSTM Test Acc (F1) | GRU Test Acc (F1) |
| :---: | :---: | :---: | :---: |
| 50 | 0,6759 (0,6758) | 0,7384 (0,7382) | 0,7377 (0,7364) |
| 100 | 0,7139 (0,7137) | 0,7850 (0,7843) | 0,7993 (0,7990) |
| 200 | 0,7388 (0,7384) | 0,8302 (0,8297) | 0,8460 (0,8457) |
| 400 | 0,7785 (0,7784) | 0,8536 (0,8536) | **0,8676 (0,8676)** |

![Sensibilité à la longueur maximale](figures/fig_4.png)  
*Figure 4 : Test Accuracy en fonction de la longueur maximale (`50, 100, 200, 400` tokens) pour RNN, LSTM et GRU.*

### Tableau 3 : Expérience 4 : Unidirectionnel vs Bidirectionnel (`seed = 42`, `max_len = 256`)
| Modèle | Direction | Paramètres | Test Accuracy | Test Macro F1 | Temps / époque (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| RNN | Unidirectionnel | 2 593 538 | **0,7703** | **0,7701** | 6,51 s |
| RNN | Bidirectionnel | 2 626 818 | 0,7645 | 0,7643 | 9,38 s |
| LSTM | Unidirectionnel | 2 692 610 | **0,8391** | **0,8389** | 6,92 s |
| LSTM | Bidirectionnel | 2 824 962 | 0,8308 | 0,8307 | 10,32 s |
| GRU | Unidirectionnel | 2 659 586 | **0,8550** | **0,8549** | 6,74 s |
| GRU | Bidirectionnel | 2 758 914 | 0,8471 | 0,8469 | 10,59 s |

---

## 3. Analyse et réponses aux questions

1. **Le Vanilla RNN s'est-il entraîné de manière fiable ? Que montrent les courbes de perte et de gradient ?**  
   Non, son entraînement est beaucoup moins bon et plus instable que celui du LSTM et du GRU. Sur la Figure 2 (`seed = 42`), sa loss d'entraînement descend (`0,6833 → 0,3081`), mais la loss de validation stagne autour de `0,588–0,616` dès l'époque 3 et sa précision plafonne à `0,7703` sur le test (moyenne de `0,7604 ± 0,0085` sur 3 seeds, soit le plus fort écart-type des trois). On voit aussi que la norme moyenne de son gradient reste élevée et irrégulière tout au long des 8 époques (`1,29` à `2,10`), alors que celle du GRU diminue régulièrement (`1,47 → 0,61`) au fil de la convergence. Dans l'Expérience 2, le RNN reste toujours 7 à 11 points en dessous du LSTM et du GRU, ce qui montre sa difficulté à garder l'information sur de longues séquences (vanishing gradient).

2. **La différence entre LSTM et GRU est-elle plus grande que la variation inter-seeds ?**  
   Oui. Sur les 3 seeds de l'Expérience 1, le GRU obtient `0,8560 ± 0,0036` et le LSTM `0,8410 ± 0,0027` en Test Accuracy. L'écart entre les deux est de +0,0150 (+1,50 point) en faveur du GRU (et +1,51 point en Macro F1), ce qui représente 4 à 5 fois l'écart-type inter-seeds de chacun (`0,0027` pour LSTM et `0,0036` pour GRU). La différence entre GRU et LSTM est donc bien réelle et ne vient pas du hasard de l'initialisation.

3. **Comment le nombre de paramètres est-il lié au temps d'entraînement par époque ?**  
   Presque tous les paramètres viennent de la couche d'embedding (`20 002 × 128 = 2 560 256` paramètres, soit plus de 95 % du total), donc les trois modèles ont des tailles proches : 2,59M (RNN), 2,66M (GRU) et 2,69M (LSTM). Sur GPU T4, les temps par époque sont aussi proches : `6,42 s` (RNN), `6,70 s` (LSTM) et `7,05 s` (GRU). Le temps d'exécution dépend surtout du coût séquentiel à chaque pas de temps dans les noyaux cuDNN (calcul des portes du GRU et du LSTM à chaque token) plutôt que du total brut de paramètres. Quand on passe en bidirectionnel (Expérience 4), le traitement séquentiel double dans les deux sens, ce qui fait passer le temps par époque de `~6,5–6,9 s` à `~9,4–10,6 s` (+45 à +55 %).

4. **Quel modèle choisir pour un système en production avec un budget de latence strict, et pourquoi ?**  
   Le GRU unidirectionnel est le meilleur choix : il a la meilleure accuracy (`85,60 %`), converge en moins d'époques (`5,33` en moyenne contre `6,00` pour LSTM et `6,33` pour RNN), comporte moins de paramètres récurrents que le LSTM (`2,66M` vs `2,69M`) et évite le surcoût de ~50 % du bidirectionnel. Si la latence est vraiment critique, on peut aussi réduire `max_len` à `200`, où le GRU garde encore `84,60 %` de précision.

5. **Citer une limite de notre protocole expérimental.**  
   - **Pas de réglage d'hyperparamètres par modèle et pas de régularisation :** les trois modèles gardent le même `lr = 1e-3`, seulement 8 époques et aucun `Dropout`. On voit par exemple dans l'Expérience 4 que les modèles bidirectionnels surapprennent légèrement plus vite sans dropout, ce qui fait baisser leur score test (`84,71 %` contre `85,50 %` pour le GRU unidirectionnel).
   - **Un seul dataset et troncature à 256 tokens :** 34,0 % des critiques IMDB dépassent 256 tokens et sont coupées, donc une partie de la conclusion finale du spectateur peut être perdue.

---

## 4. Analyse d'erreurs (5 critiques mal classées par modèle sur le Test)

### 4.1 Vanilla RNN
1. **[Index 4] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"First off let me say, If you haven't enjoyed a Van Damme movie since bloodsport, you probably will not like this movie. Most of these movies may not have the best plots or best actors but I enjoy these kinds of movies for what they are. This movie is much better than any of the m..."*  
   *Explication :* Le début mélange des mots positifs ("enjoy", "much better") avec une mise en garde conditionnelle ; le RNN retient les mots positifs sans comprendre la nuance globale négative.
2. **[Index 11] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Blind Date (Columbia Pictures, 1934), was a decent film, but I have a few issues with this film. First of all, I don't fault the actors in this film at all, but more or less, I have a problem with the script..."*  
   *Explication :* La critique commence par des compliments ("decent film", "don't fault the actors") avant d'attaquer le scénario. Le RNN se laisse tromper par le début positif.
3. **[Index 18] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Ben, (Rupert Grint), is a deeply unhappy adolescent, the son of his unhappily married parents. His father, (Nicholas Farrell), is a vicar and his mother, (Laura Linney), is ... well, let's just say she's a somewhat hypocritical soldier in Jesus' army..."*  
   *Explication :* Long résumé de l'histoire qui occupe une grande partie des 256 tokens ; le verdict négatif arrive trop tard ou est mal mémorisé par le RNN.
4. **[Index 21] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Dr Stephens (Micheal Harvey) runs a mental asylum. He has a different approach to the insane. He conducts unorthodox methods of treatment. He treats everyone like family..."*  
   *Explication :* Description neutre/positive de l'intrigue ("like family") au début, alors que les défauts du film sont critiqués plus loin.
5. **[Index 22] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"The Forgotten (AKA: Don't Look In The Basement) is a very cheaply made and very old looking horror movie. The story is very slow and never really reaches anything worth getting excited about. The patients at the asylum are embarrassingly funny..."*  
   *Explication :* La négation devant "worth getting excited about" et l'adverbe devant "funny" ("embarrassingly funny") inversent le sens des mots positifs, ce que le RNN gère mal.

### 4.2 LSTM
1. **[Index 11] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Blind Date (Columbia Pictures, 1934), was a decent film, but I have a few issues with this film. First of all, I don't fault the actors..."*  
   *Explication :* Comme le RNN, le LSTM est trompé par la structure concessive ("decent film, but...") où les compliments sur les acteurs masquent la critique sur le script.
2. **[Index 18] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Ben, (Rupert Grint), is a deeply unhappy adolescent..."*  
   *Explication :* Long synopsis avant l'avis personnel ; la troncature à 256 tokens coupe probablement la conclusion négative.
3. **[Index 25] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"I of course saw the previews for this at the beginning of some other Lion's Gate extravaganza, so of course it was only the best parts and therefore looked intriguing. And it is, to a point..."*  
   *Explication :* Critique ironique/nuancée ("only the best parts", "looked intriguing. And it is, to a point"). Les mots "best" et "intriguing" poussent le modèle vers la classe positive.
4. **[Index 28] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Four things intrigued me as to this film - firstly, it stars Carly Pope (of "Popular" fame), who is always a pleasure to watch. Secdonly, it features brilliant New Zealand actress Rena Owen..."*  
   *Explication :* L'auteur liste quatre points positifs ("intrigued", "always a pleasure", "brilliant") avant d'expliquer pourquoi le film l'a déçu après coup.
5. **[Index 36] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Beware, My Lovely (1952) Dir: Harry Horner ... Credulity-straining thriller from the pioneering producer team..."*  
   *Explication :* Style très descriptif avec des termes valorisants ("pioneering", "thriller") tandis que des termes négatifs plus rares comme "credulity-straining" risquent de tomber dans `<unk>`.

### 4.3 GRU
1. **[Index 4] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"First off let me say, If you haven't enjoyed a Van Damme movie since bloodsport, you probably will not like this movie... I enjoy these kinds of movies for what they are. This movie is much better than any of the m..."*  
   *Explication :* Critique ambiguë qui mêle avertissement et appréciation personnelle ("I enjoy", "much better"), difficile à classer dès le début.
2. **[Index 11] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Blind Date (Columbia Pictures, 1934), was a decent film, but I have a few issues..."*  
   *Explication :* Même erreur que RNN et LSTM : critique nuancée commençant par des éloges.
3. **[Index 20] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Low budget horror movie. If you don't raise your expectations too high, you'll probably enjoy this little flick. Beginning and end are pretty good, middle drags at times..."*  
   *Explication :* Avis très mitigé ("you'll probably enjoy", "pretty good" vs "middle drags"), classé positif à cause du ton indulgent malgré une note finale négative sur IMDB.
4. **[Index 25] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"I of course saw the previews for this... looked intriguing. And it is, to a point..."*  
   *Explication :* Même erreur que le LSTM : déception formulée après des mots positifs ("best parts", "intriguing").
5. **[Index 29] Vrai : Négatif | Prédit : Positif**  
   *Extrait :* *"Never ever take a film just for its good looking title. Although it all starts well, the film suffers the same imperfections you see in B-films..."*  
   *Explication :* Présence de mots positifs ("good looking", "starts well") dans une phrase concessive ("Although..."), plus une faute de syntaxe ("does not any more how to end") qui brouille le sens.
