# -*- coding: utf-8 -*-
"""
ia.py — Cerveau du serpent contrôlé par l'ordinateur.

Stratégie (recherche de chemin, aucun apprentissage) :
  1. BFS (parcours en largeur) vers la pomme : chemin le plus court en
     évitant les murs, les obstacles et les corps des deux serpents.
  2. CONTRÔLE DE SÉCURITÉ : avant de suivre ce chemin, on simule la
     partie jusqu'à la pomme mangée, puis on vérifie que la tête peut
     encore rejoindre sa propre queue. Si ce n'est pas le cas, le chemin
     mène dans un piège (impasse) : on refuse de le suivre.
  3. REPLIS : si le chemin vers la pomme est absent ou dangereux, l'IA
     suit sa propre queue (elle « gagne du temps » en se déplaçant dans
     une zone sûre) ; en dernier recours, elle choisit le coup qui
     maximise l'espace libre accessible (flood fill / remplissage).

  AFFRONTEMENT : les deux serpents bougent en même temps. L'IA évite
  les cases où la tête adverse peut arriver au prochain pas (risque
  de tête-contre-tête) tant qu'elle n'est pas la plus longue, et elle
  renonce au dernier pas sur une pomme que l'adversaire peut manger
  au même tour dans les mêmes conditions.

Une variante « gourmande » (BFS direct, sans contrôle de sécurité) est
aussi fournie : elle sert d'adversaire dans le mode simulation, pour
montrer concrètement l'apport du contrôle de sécurité.
"""

from collections import deque

# Directions possibles, en coordonnées de grille (dx, dy)
HAUT = (0, -1)
BAS = (0, 1)
GAUCHE = (-1, 0)
DROITE = (1, 0)
DIRECTIONS = (HAUT, BAS, GAUCHE, DROITE)


def opposee(direction):
    """Direction inverse (un serpent ne peut pas faire demi-tour)."""
    return (-direction[0], -direction[1])


def _direction_vers(depart, arrivee):
    """Direction unitaire pour aller d'une case à une case voisine."""
    return (arrivee[0] - depart[0], arrivee[1] - depart[1])


def bfs_chemin(depart, cible, bloquees, cols, lignes):
    """
    Plus court chemin (BFS) de `depart` vers `cible` sur la grille.

    `bloquees` : ensemble des cases interdites (murs implicites via les
    bords, corps des serpents, obstacles). La case `cible` doit être
    libre (ou retirée de `bloquees` par l'appelant).

    Retourne la liste des cases du chemin (départ exclu, cible incluse),
    ou None s'il n'existe aucun chemin.
    """
    if depart == cible:
        return []
    file = deque([depart])
    parent = {depart: None}
    while file:
        case = file.popleft()
        for d in DIRECTIONS:
            voisine = (case[0] + d[0], case[1] + d[1])
            if voisine in parent or voisine in bloquees:
                continue
            if not (0 <= voisine[0] < cols and 0 <= voisine[1] < lignes):
                continue
            parent[voisine] = case
            if voisine == cible:
                # Reconstruction du chemin en remontant les parents
                chemin = []
                courante = voisine
                while courante != depart:
                    chemin.append(courante)
                    courante = parent[courante]
                chemin.reverse()
                return chemin
            file.append(voisine)
    return None


def espace_libre(depart, bloquees, cols, lignes):
    """
    Nombre de cases accessibles depuis `depart` (flood fill / BFS).

    Sert à évaluer si un coup laisse assez de place pour manœuvrer :
    plus l'espace est grand, plus le coup est sûr.
    """
    if depart in bloquees:
        return 0
    vus = {depart}
    file = deque([depart])
    total = 0
    while file:
        case = file.popleft()
        total += 1
        for d in DIRECTIONS:
            voisine = (case[0] + d[0], case[1] + d[1])
            if voisine in vus or voisine in bloquees:
                continue
            if not (0 <= voisine[0] < cols and 0 <= voisine[1] < lignes):
                continue
            vus.add(voisine)
            file.append(voisine)
    return total


def _chemin_sur(mon_corps, autre_corps, chemin, cols, lignes):
    """
    Contrôle de sécurité : simule le trajet jusqu'à la pomme (le serpent
    grandit en la mangeant), puis vérifie que la tête peut encore
    atteindre sa propre queue. Si oui, le serpent garde toujours une
    porte de sortie : le chemin est sûr. Sinon, c'est un piège.
    """
    corps = list(mon_corps)
    for i, case in enumerate(chemin):
        corps.insert(0, case)
        if i < len(chemin) - 1:
            corps.pop()  # la queue avance, sauf au moment de manger
    # État après la pomme : on cherche une issue vers la queue
    bloquees = set(corps[:-1]) | set(autre_corps[:-1])
    return bfs_chemin(corps[0], corps[-1], bloquees, cols, lignes) is not None


def _zone_danger(mon_corps, autre_corps):
    """
    Cases où la tête adverse peut arriver au prochain pas (voisines de
    sa tête). Y entrer, c'est risquer le tête-contre-tête : si
    l'adversaire est au moins aussi long que moi, je perdrais (ou les
    deux serpents seraient éliminés). Si je suis le plus long, le
    tête-contre-tête élimine l'adversaire : la zone n'est pas dangereuse.
    """
    if len(autre_corps) < len(mon_corps):
        return set()
    tete_adv = autre_corps[0]
    return {(tete_adv[0] + d[0], tete_adv[1] + d[1]) for d in DIRECTIONS}


def _meilleur_espace(mon_corps, autre_corps, pomme, cols, lignes,
                     danger=frozenset()):
    """
    Repli « survie » : parmi les coups qui ne sont pas immédiatement
    mortels, choisit celui qui laisse le plus grand espace libre
    (à égalité, celui qui rapproche de la pomme). Les cases de la zone
    de danger adverse sont évitées tant qu'un autre coup existe.
    """
    tete = mon_corps[0]
    meilleur_dir = None
    meilleur_score = None
    for d in DIRECTIONS:
        cand = (tete[0] + d[0], tete[1] + d[1])
        if not (0 <= cand[0] < cols and 0 <= cand[1] < lignes):
            continue
        # Coup immédiatement mortel : corps (la queue va bouger, on
        # l'exclut) ou corps de l'adversaire (sa queue va bouger aussi)
        if cand in mon_corps[:-1] or cand in autre_corps[:-1]:
            continue
        nouveau_corps = [cand] + (list(mon_corps) if cand == pomme
                                  else list(mon_corps[:-1]))
        bloquees = (set(nouveau_corps) | set(autre_corps[:-1])) - {cand}
        espace = espace_libre(cand, bloquees, cols, lignes)
        distance = abs(cand[0] - pomme[0]) + abs(cand[1] - pomme[1])
        # Priorité : éviter la zone de danger, puis maximiser l'espace
        score = (cand not in danger, espace, -distance)
        if meilleur_score is None or score > meilleur_score:
            meilleur_score = score
            meilleur_dir = d
    if meilleur_dir is None:
        # Aucun coup sûr : on continue tout droit, la partie est
        # probablement perdue mais le jeu reste cohérent.
        if len(mon_corps) > 1:
            return (mon_corps[0][0] - mon_corps[1][0],
                    mon_corps[0][1] - mon_corps[1][1])
        return DROITE
    return meilleur_dir


def choisir_direction(mon_corps, autre_corps, pomme, cols, lignes):
    """
    Décision complète de l'IA « prudente » (celle du jeu) :

    1. Chemin BFS le plus court vers la pomme, validé par le contrôle
       de sécurité (la tête doit pouvoir rejoindre la queue après).
       Le trajet évite la zone de danger autour de la tête adverse,
       et le dernier pas sur la pomme est refusé si l'adversaire peut
       la manger au même tour en étant au moins aussi long que moi
       (tête-contre-tête perdant) : dans ce cas, on temporise.
    2. Sinon, suivre sa propre queue pour temporiser en zone sûre.
    3. Sinon, coup qui maximise l'espace libre (flood fill).
    """
    tete = mon_corps[0]
    # Les queues des deux serpents vont se libérer au prochain pas :
    # on les exclut des cases bloquées (sauf si la cible est la queue).
    bloquees = set(mon_corps[:-1]) | set(autre_corps[:-1])
    danger = _zone_danger(mon_corps, autre_corps)

    # 1) Aller vers la pomme, seulement si le trajet est sûr. Le trajet
    #    BFS évite la zone de danger adverse (sauf la pomme elle-même,
    #    case finale possible). S'approcher de la pomme est presque
    #    toujours bon : si l'adversaire la mange avant moi, une autre
    #    pomme apparaît et je suis bien placé. Le seul vrai danger est
    #    le dernier pas : si l'adversaire peut AUSSI manger la pomme à
    #    ce tour et qu'il est au moins aussi long que moi, le
    #    tête-contre-tête sur la pomme me serait fatal — je renonce
    #    alors à ce tour et je temporise (étape 2 ou 3).
    chemin = bfs_chemin(tete, pomme, bloquees | (danger - {pomme}),
                        cols, lignes)
    if chemin and _chemin_sur(mon_corps, autre_corps, chemin, cols, lignes):
        if len(chemin) == 1 and len(autre_corps) >= len(mon_corps):
            chemin_adv = bfs_chemin(autre_corps[0], pomme, bloquees,
                                    cols, lignes)
            if chemin_adv is not None and len(chemin_adv) == 1:
                chemin = None  # pomme contestée perdante : on temporise
        if chemin:
            return _direction_vers(tete, chemin[0])

    # 2) Temporiser en suivant sa queue (sans manger au passage :
    #    manger sans contrôle de sécurité peut enfermer le serpent),
    #    en évitant la zone de danger adverse
    chemin_queue = bfs_chemin(tete, mon_corps[-1],
                              bloquees | (danger - {mon_corps[-1]}),
                              cols, lignes)
    if chemin_queue and chemin_queue[0] != pomme:
        return _direction_vers(tete, chemin_queue[0])

    # 3) Survie : maximiser l'espace libre, hors zone de danger
    return _meilleur_espace(mon_corps, autre_corps, pomme, cols, lignes,
                            danger)


def choisir_direction_gourmande(mon_corps, autre_corps, pomme, cols, lignes):
    """
    IA « gourmande » : BFS direct vers la pomme, SANS contrôle de
    sécurité et sans se soucier de savoir si la pomme est gagnable.
    Elle fonce, mange vite… et finit souvent enfermée dans son propre
    corps ou dans un tête-contre-tête. Utilisée comme adversaire en
    mode simulation, pour montrer l'apport de la prudence.
    """
    tete = mon_corps[0]
    bloquees = set(mon_corps[:-1]) | set(autre_corps[:-1])
    chemin = bfs_chemin(tete, pomme, bloquees, cols, lignes)
    if chemin:
        return _direction_vers(tete, chemin[0])
    return _meilleur_espace(mon_corps, autre_corps, pomme, cols, lignes,
                            _zone_danger(mon_corps, autre_corps))
