# Benchmark de temps d'entraînement : NumPy (from scratch) vs PyTorch

Ce projet compare les performances en temps d'entraînement d'un même perceptron multicouche (**MLP**) implémenté de deux manières différentes :
1. **NumPy (from scratch)** : propagation avant et rétropropagation codées manuellement.
2. **PyTorch** : implémentation via `nn.Module`, `nn.MSELoss`, autograd et `torch.optim.SGD`.

L'objectif est d'observer comment la taille du dataset inverse le classement en termes de vitesse d'exécution.

## Architecture et hyperparamètres

Les deux implémentations apprennent la fonction $y = x^2$ sur l'intervalle $[-2, 2]$ avec la même configuration :
- **Architecture** : `1` entrée → `1` couche cachée de `2` neurones (`ReLU`) → `1` sortie linéaire
- **Fonction de perte** : MSE (*Mean Squared Error*)
- **Optimiseur** : descente de gradient (`lr = 0.02`)
- **Époques** : `20 000` (à noter : la boucle NumPy utilise `range(epochs + 1)`, soit 20 001 itérations)
- **Initialisation** : bien que les deux scripts utilisent une seed fixée à `0`, les deux MLP n'ont **pas** les mêmes poids ni les mêmes biais initiaux lors de la comparaison (`torch.nn.Linear` et `np.random.default_rng.standard_normal` initialisent les paramètres différemment).

## Résultats

### 1. Petit dataset (`small_dataset.py` — 100 points)

![Comparaison du temps d'entraînement sur petit dataset](training-time-comparison-small-dataset.png)

- **Plus rapide** : **NumPy (from scratch)**
- **Plus lent** : **PyTorch**

### 2. Grand dataset (`large_dataset.py` — 100 000 points)

![Comparaison du temps d'entraînement sur grand dataset](training-time-comparison-large-dataset.png)

- **Plus rapide** : **PyTorch**
- **Plus lent** : **NumPy (from scratch)**

## Analyse des résultats

- **Sur petit dataset**, NumPy est plus rapide que PyTorch. À cette échelle, les calculs matriciels sont négligeables et c'est le surcoût (*overhead*) de PyTorch qui domine à chaque époque (construction du graphe de calcul pour l'autograd, appels à `zero_grad()`, `backward()` et `step()`).
- **Sur grand dataset**, la tendance s'inverse : PyTorch devient plus rapide que NumPy. Le coût des opérations sur les tenseurs dépasse largement l'overhead de l'autograd, et PyTorch tire pleinement parti de ses noyaux C++/ATen optimisés et du parallélisme multithread.

## Structure du dépôt

```text
.
├── small_dataset.py                           # Benchmark sur 100 points
├── large_dataset.py                           # Benchmark sur 100 000 points
├── training-time-comparison-small-dataset.png # Graphique généré (petit dataset)
├── training-time-comparison-large-dataset.png # Graphique généré (grand dataset)
└── README.md