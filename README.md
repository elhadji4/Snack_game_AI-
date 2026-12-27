# 🐍 Snake — Joueur contre IA

Un jeu Snake où **le joueur et l'IA s'affrontent en temps réel dans la
même arène** : un seul plateau, une seule pomme à la fois, deux serpents.
Premier arrivé à **12 pommes**… ou dernier serpent en vie.

![Capture du jeu](capture_jeu.png)

- 🟩 **Joueur** (vert) : flèches directionnelles ou ZQSD / WASD
- 🟧 **IA** (orange) : recherche de chemin (BFS) avec anticipation —
  aucun apprentissage, elle est redoutable dès la première partie
- 🍎 Manger une pomme : **+1 point, +1 segment**, et le jeu accélère
  légèrement (vitesse plafonnée)

## Règles

- Collision avec un **mur**, son **propre corps** ou le **corps de
  l'adversaire** : élimination.
- **Tête contre tête** (les deux têtes arrivent sur la même case, ou se
  croisent) : le serpent **le plus court** est éliminé ; à longueur
  égale, les deux sont éliminés (match nul).
- **Victoire** : éliminer l'adversaire ou atteindre 12 pommes.
- Écran de fin avec le vainqueur et les scores — **R** pour rejouer,
  **Échap** pour quitter. Les scores sont affichés en permanence dans
  le bandeau supérieur.

## Comment joue l'IA ?

L'IA (`ia.py`) décide à chaque pas en trois temps :

1. **BFS vers la pomme** — parcours en largeur : le chemin le plus
   court, en évitant les murs et les corps des deux serpents.
2. **Contrôle de sécurité** — avant de suivre ce chemin, l'IA simule
   la partie jusqu'à la pomme mangée et vérifie qu'ensuite sa tête peut
   encore **rejoindre sa propre queue**. Si ce n'est pas le cas, le
   chemin mène dans un piège : elle refuse de le suivre. C'est ce qui
   la rend très difficile à enfermer.
3. **Replis** — si le chemin est absent ou dangereux, l'IA suit sa
   propre queue pour temporiser en zone sûre ; en dernier recours,
   elle choisit le coup qui **maximise l'espace libre** accessible
   (flood fill / remplissage par diffusion).

Elle gère aussi l'affrontement : les deux serpents bougent en même
temps, donc elle **évite les cases où la tête adverse peut arriver au
prochain pas** (risque de tête-contre-tête) tant qu'elle n'est pas la
plus longue, et elle renonce au dernier pas sur une pomme que
l'adversaire peut manger au même tour dans les mêmes conditions.

## Pourquoi plus d'apprentissage par renforcement (RL) ?

La première version du projet entraînait un agent DQN
(`gym` + `stable_baselines3` + PyQt5) au lancement du jeu. Elle a été
remplacée, pour trois raisons :

- **Ce n'était pas le jeu voulu** : l'humain et l'IA jouaient des
  parties solo séparées, comparées après coup — jamais d'affrontement
  direct dans la même arène.
- **Entraînement trop lourd** : 5 × 20 000 pas d'entraînement au clic
  sur « Commencer », avec des dépendances énormes (torch, PyQt5…) —
  pour un modèle qui restait faible et se cognait partout.
- **La recherche de chemin est meilleure ici** : sur une grille, un BFS
  avec contrôle de sécurité est optimal, immédiat, sans entraînement,
  et tient en une seule dépendance : `pygame`.

## Installation et lancement

```bash
pip install -r requirements.txt   # pygame uniquement
python snake_vs_ai.py             # jouer
```

## Mode simulation (sans affichage)

Pour évaluer l'IA, un mode headless oppose l'IA du jeu (« prudente »)
à une IA « gourmande » (BFS direct vers la pomme, sans contrôle de
sécurité — elle fonce) :

```bash
python snake_vs_ai.py --simulate 20
```

Résultats réels (20 parties, grille 24 × 20, cible 12 pommes) :

```
Simulation : 20 parties (IA prudente contre IA gourmande)
Victoires IA prudente : 11 — Victoires IA gourmande : 9 — Nuls : 0
Pommes moyennes par partie — IA prudente : 8.6 — IA gourmande : 8.6
Durée moyenne d'une partie : 199 ticks
```

Le chiffre le plus parlant est ailleurs : sur 30 parties instrumentées,
l'IA prudente **n'a jamais été éliminée** (toutes les victoires de
l'IA gourmande sont au score, aucune par élimination), tandis que
l'IA gourmande est morte 10 fois en tête-contre-tête. Et en solo,
l'IA prudente mange en moyenne **94 pommes en 2 000 ticks sans
mourir** : le contrôle de sécurité change tout.

## Structure du code

- `snake_vs_ai.py` — logique de partie (classe `Partie`, indépendante
  de l'affichage), boucle de jeu pygame, modes `--simulate` et
  `--capture`.
- `ia.py` — le cerveau : BFS, contrôle de sécurité, replis flood fill,
  gestion de l'affrontement, et l'IA « gourmande » de simulation.
- `capture_jeu.png` — capture d'une vraie partie, générée par
  `python snake_vs_ai.py --capture`.

## Pistes d'amélioration

- Niveaux de difficulté de l'IA (vitesse de réaction, profondeur
  d'anticipation).
- Obstacles fixes ou arène qui se referme progressivement.
- Mode 2 joueurs humains sur le même clavier.
