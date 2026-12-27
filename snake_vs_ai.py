# -*- coding: utf-8 -*-
"""
snake_vs_ai.py — Snake : JOUEUR contre IA dans la MÊME arène.

Le joueur (serpent vert, flèches ou ZQSD/WASD) et l'IA (serpent orange)
s'affrontent en temps réel pour les pommes. L'IA joue par recherche de
chemin (BFS + contrôle de sécurité + repli flood fill, voir ia.py) :
aucun entraînement, aucune dépendance lourde, juste pygame.

Règles :
  - Manger une pomme : +1 point et +1 segment.
  - Collision avec un mur, son propre corps ou le corps de l'adversaire
    : élimination. Si les deux têtes arrivent sur la même case (ou se
    croisent), le serpent le plus court est éliminé ; à longueur égale,
    les deux sont éliminés (match nul).
  - Victoire : éliminer l'adversaire ou atteindre le score cible
    (12 pommes). R pour rejouer, Échap pour quitter.

Utilisation :
  python snake_vs_ai.py              # jouer
  python snake_vs_ai.py --simulate N # N parties IA prudente contre
                                     # IA gourmande, sans affichage
  python snake_vs_ai.py --capture    # génère capture_jeu.png
"""

import argparse
import os
import random
import sys

# En simulation ou capture, pas d'écran réel : driver vidéo factice
if "--simulate" in sys.argv or "--capture" in sys.argv:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import pygame

from ia import (HAUT, BAS, GAUCHE, DROITE, opposee,
                choisir_direction, choisir_direction_gourmande)

# --- Paramètres de l'arène -------------------------------------------------
COLS = 24            # largeur de la grille (cases)
LIGNES = 20          # hauteur de la grille (cases)
CASE = 28            # taille d'une case en pixels
BANDEAU = 56         # hauteur du bandeau des scores
CIBLE = 12           # pommes à atteindre pour gagner d'office
VITESSE_BASE = 8.0   # pas par seconde au départ
VITESSE_MAX = 16.0   # plafond de vitesse
VITESSE_PAR_POMME = 0.3

LARGEUR = COLS * CASE
HAUTEUR = BANDEAU + LIGNES * CASE

# --- Couleurs ---------------------------------------------------------------
FOND = (18, 18, 24)
FOND_BANDEAU = (28, 28, 38)
GRILLE = (30, 30, 42)
VERT = (46, 204, 113)
VERT_TETE = (130, 240, 180)
ORANGE = (230, 126, 34)
ORANGE_TETE = (250, 190, 120)
ROUGE_POMME = (231, 76, 60)
BLANC = (236, 240, 241)
GRIS = (149, 165, 166)


class Partie:
    """Logique pure d'une partie (aucun affichage) : testable en headless."""

    def __init__(self, graine=None):
        self.rng = random.Random(graine)
        ligne_j = LIGNES // 3
        ligne_i = 2 * LIGNES // 3
        # Corps : tête en premier. Le joueur part à gauche vers la droite,
        # l'IA part à droite vers la gauche.
        self.joueur = [(4, ligne_j), (3, ligne_j), (2, ligne_j)]
        self.ia = [(COLS - 5, ligne_i), (COLS - 4, ligne_i), (COLS - 3, ligne_i)]
        self.dir_joueur = DROITE
        self.dir_ia = GAUCHE
        self.score_joueur = 0
        self.score_ia = 0
        self.pomme = None
        self._placer_pomme()
        self.ticks = 0
        self.terminee = False
        self.vainqueur = None  # "joueur", "ia" ou "nul"

    # -- utilitaires ---------------------------------------------------------
    def _placer_pomme(self):
        """Place la pomme sur une case libre tirée au hasard."""
        occupees = set(self.joueur) | set(self.ia)
        libres = [(x, y) for x in range(COLS) for y in range(LIGNES)
                  if (x, y) not in occupees]
        self.pomme = self.rng.choice(libres) if libres else None

    @staticmethod
    def _valider(direction, actuelle, longueur):
        """Interdit le demi-tour (sauf serpent d'une seule case)."""
        if longueur > 1 and direction == opposee(actuelle):
            return actuelle
        return direction

    # -- cœur du jeu ---------------------------------------------------------
    def pas(self, dir_joueur, dir_ia):
        """Avance les deux serpents d'une case, en simultané."""
        if self.terminee:
            return
        self.dir_joueur = self._valider(dir_joueur, self.dir_joueur,
                                        len(self.joueur))
        self.dir_ia = self._valider(dir_ia, self.dir_ia, len(self.ia))

        tete_j = (self.joueur[0][0] + self.dir_joueur[0],
                  self.joueur[0][1] + self.dir_joueur[1])
        tete_i = (self.ia[0][0] + self.dir_ia[0],
                  self.ia[0][1] + self.dir_ia[1])
        mange_j = tete_j == self.pomme
        mange_i = tete_i == self.pomme

        mort_j = mort_i = False

        # Murs
        for tete, cote in ((tete_j, "j"), (tete_i, "i")):
            if not (0 <= tete[0] < COLS and 0 <= tete[1] < LIGNES):
                if cote == "j":
                    mort_j = True
                else:
                    mort_i = True

        # Tête contre tête sur la même case : le plus court est éliminé,
        # à longueur égale les deux.
        if tete_j == tete_i:
            if len(self.joueur) < len(self.ia):
                mort_j = True
            elif len(self.ia) < len(self.joueur):
                mort_i = True
            else:
                mort_j = mort_i = True

        # Nouveaux corps provisoires (la queue recule sauf si pomme mangée)
        nouveau_j = [tete_j] + (self.joueur if mange_j else self.joueur[:-1])
        nouveau_i = [tete_i] + (self.ia if mange_i else self.ia[:-1])

        # Corps : le sien (hors tête) ou celui de l'adversaire (hors tête).
        # Le croisement des têtes est couvert ici : l'ancienne tête de
        # l'adversaire devient le deuxième segment de son nouveau corps.
        if not mort_j and (tete_j in nouveau_j[1:] or tete_j in nouveau_i[1:]):
            mort_j = True
        if not mort_i and (tete_i in nouveau_i[1:] or tete_i in nouveau_j[1:]):
            mort_i = True

        # Application : seuls les survivants avancent et marquent
        if not mort_j:
            self.joueur = nouveau_j
            if mange_j:
                self.score_joueur += 1
        if not mort_i:
            self.ia = nouveau_i
            if mange_i:
                self.score_ia += 1
        if (mange_j and not mort_j) or (mange_i and not mort_i):
            self._placer_pomme()

        self.ticks += 1

        # Fin de partie
        if mort_j and mort_i:
            self.terminee, self.vainqueur = True, "nul"
        elif mort_j:
            self.terminee, self.vainqueur = True, "ia"
        elif mort_i:
            self.terminee, self.vainqueur = True, "joueur"
        elif self.score_joueur >= CIBLE:
            self.terminee, self.vainqueur = True, "joueur"
        elif self.score_ia >= CIBLE:
            self.terminee, self.vainqueur = True, "ia"

    # -- décisions automatiques (simulation / capture) -----------------------
    def direction_ia(self):
        return choisir_direction(self.ia, self.joueur, self.pomme,
                                 COLS, LIGNES)

    def direction_joueur_auto(self):
        """Adversaire automatique « gourmand » pour la simulation."""
        return choisir_direction_gourmande(self.joueur, self.ia, self.pomme,
                                           COLS, LIGNES)


# --- Affichage ---------------------------------------------------------------

def dessiner_serpent(ecran, corps, couleur, couleur_tete):
    for i, (x, y) in enumerate(corps):
        rect = pygame.Rect(x * CASE + 1, BANDEAU + y * CASE + 1,
                           CASE - 2, CASE - 2)
        pygame.draw.rect(ecran, couleur_tete if i == 0 else couleur,
                         rect, border_radius=6)


def dessiner(ecran, partie, police, police_petite):
    ecran.fill(FOND)
    # Grille discrète
    for x in range(COLS):
        for y in range(LIGNES):
            pygame.draw.rect(ecran, GRILLE,
                             (x * CASE, BANDEAU + y * CASE, CASE, CASE), 1)
    # Pomme
    if partie.pomme is not None:
        px, py = partie.pomme
        pygame.draw.circle(ecran, ROUGE_POMME,
                           (px * CASE + CASE // 2, BANDEAU + py * CASE + CASE // 2),
                           CASE // 2 - 3)
    # Serpents
    dessiner_serpent(ecran, partie.joueur, VERT, VERT_TETE)
    dessiner_serpent(ecran, partie.ia, ORANGE, ORANGE_TETE)
    # Bandeau des scores
    pygame.draw.rect(ecran, FOND_BANDEAU, (0, 0, LARGEUR, BANDEAU))
    texte_j = police.render(f"JOUEUR : {partie.score_joueur}", True, VERT)
    texte_i = police.render(f"IA : {partie.score_ia}", True, ORANGE)
    texte_c = police_petite.render(f"Premier à {CIBLE} pommes", True, GRIS)
    ecran.blit(texte_j, (12, BANDEAU // 2 - texte_j.get_height() // 2))
    ecran.blit(texte_i, (LARGEUR - texte_i.get_width() - 12,
                         BANDEAU // 2 - texte_i.get_height() // 2))
    ecran.blit(texte_c, (LARGEUR // 2 - texte_c.get_width() // 2,
                         BANDEAU // 2 - texte_c.get_height() // 2))


def dessiner_fin(ecran, partie, police, police_petite):
    voile = pygame.Surface((LARGEUR, HAUTEUR), pygame.SRCALPHA)
    voile.fill((0, 0, 0, 170))
    ecran.blit(voile, (0, 0))
    if partie.vainqueur == "joueur":
        message, couleur = "VICTOIRE !", VERT
    elif partie.vainqueur == "ia":
        message, couleur = "L'IA GAGNE", ORANGE
    else:
        message, couleur = "MATCH NUL", BLANC
    texte = police.render(message, True, couleur)
    scores = police_petite.render(
        f"Joueur {partie.score_joueur} — {partie.score_ia} IA", True, BLANC)
    aide = police_petite.render("R : rejouer    Échap : quitter", True, GRIS)
    ecran.blit(texte, (LARGEUR // 2 - texte.get_width() // 2, HAUTEUR // 2 - 60))
    ecran.blit(scores, (LARGEUR // 2 - scores.get_width() // 2, HAUTEUR // 2 - 10))
    ecran.blit(aide, (LARGEUR // 2 - aide.get_width() // 2, HAUTEUR // 2 + 30))


# --- Boucle de jeu interactive ----------------------------------------------

TOUCHES = {
    pygame.K_UP: HAUT, pygame.K_z: HAUT, pygame.K_w: HAUT,
    pygame.K_DOWN: BAS, pygame.K_s: BAS,
    pygame.K_LEFT: GAUCHE, pygame.K_q: GAUCHE, pygame.K_a: GAUCHE,
    pygame.K_RIGHT: DROITE, pygame.K_d: DROITE,
}


def jouer():
    pygame.init()
    ecran = pygame.display.set_mode((LARGEUR, HAUTEUR))
    pygame.display.set_caption("Snake — Joueur contre IA")
    police = pygame.font.Font(None, 36)
    police_petite = pygame.font.Font(None, 26)
    horloge = pygame.time.Clock()

    partie = Partie()
    direction_en_attente = DROITE
    en_cours = True

    while en_cours:
        for evenement in pygame.event.get():
            if evenement.type == pygame.QUIT:
                en_cours = False
            elif evenement.type == pygame.KEYDOWN:
                if evenement.key == pygame.K_ESCAPE:
                    en_cours = False
                elif partie.terminee and evenement.key == pygame.K_r:
                    partie = Partie()
                    direction_en_attente = DROITE
                elif evenement.key in TOUCHES:
                    direction_en_attente = TOUCHES[evenement.key]

        if not partie.terminee:
            partie.pas(direction_en_attente, partie.direction_ia())
            direction_en_attente = partie.dir_joueur

        dessiner(ecran, partie, police, police_petite)
        if partie.terminee:
            dessiner_fin(ecran, partie, police, police_petite)
        pygame.display.flip()

        total_pommes = partie.score_joueur + partie.score_ia
        vitesse = min(VITESSE_BASE + VITESSE_PAR_POMME * total_pommes,
                      VITESSE_MAX)
        horloge.tick(vitesse)

    pygame.quit()


# --- Simulation headless ------------------------------------------------------

def simuler(nb_parties):
    """IA prudente (à droite) contre IA gourmande (à gauche, rôle joueur)."""
    victoires_ia = victoires_adv = nuls = 0
    pommes_ia = pommes_adv = duree = 0
    for n in range(nb_parties):
        partie = Partie(graine=1000 + n)
        while not partie.terminee and partie.ticks < 5000:
            partie.pas(partie.direction_joueur_auto(), partie.direction_ia())
        if partie.vainqueur == "ia":
            victoires_ia += 1
        elif partie.vainqueur == "joueur":
            victoires_adv += 1
        else:
            nuls += 1
        pommes_ia += partie.score_ia
        pommes_adv += partie.score_joueur
        duree += partie.ticks
    print(f"Simulation : {nb_parties} parties "
          f"(IA prudente contre IA gourmande)")
    print(f"Victoires IA prudente : {victoires_ia} — "
          f"Victoires IA gourmande : {victoires_adv} — Nuls : {nuls}")
    print(f"Pommes moyennes par partie — IA prudente : "
          f"{pommes_ia / nb_parties:.1f} — IA gourmande : "
          f"{pommes_adv / nb_parties:.1f}")
    print(f"Durée moyenne d'une partie : {duree / nb_parties:.0f} ticks")


# --- Capture d'écran pour le README ------------------------------------------

def capturer():
    pygame.init()
    ecran = pygame.display.set_mode((LARGEUR, HAUTEUR))
    police = pygame.font.Font(None, 36)
    police_petite = pygame.font.Font(None, 26)
    # On cherche une partie photogénique : les deux serpents vivants
    # et déjà quelques pommes mangées.
    for graine in range(50):
        partie = Partie(graine=graine)
        while (not partie.terminee and partie.ticks < 400
               and partie.score_joueur + partie.score_ia < 6):
            partie.pas(partie.direction_joueur_auto(), partie.direction_ia())
        if not partie.terminee:
            break
    dessiner(ecran, partie, police, police_petite)
    pygame.display.flip()
    chemin = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "capture_jeu.png")
    pygame.image.save(ecran, chemin)
    print(f"Capture enregistrée : {chemin} "
          f"(scores Joueur {partie.score_joueur} — {partie.score_ia} IA, "
          f"tick {partie.ticks})")
    pygame.quit()


def main():
    parseur = argparse.ArgumentParser(description="Snake — Joueur contre IA")
    parseur.add_argument("--simulate", type=int, metavar="N",
                         help="joue N parties IA contre IA, sans affichage")
    parseur.add_argument("--capture", action="store_true",
                         help="génère capture_jeu.png et quitte")
    args = parseur.parse_args()
    if args.simulate:
        simuler(args.simulate)
    elif args.capture:
        capturer()
    else:
        jouer()


if __name__ == "__main__":
    main()
