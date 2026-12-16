"""Génère le catalogue pédagogique à côté de ce script."""
import csv
from pathlib import Path

colonnes = ['id', 'type', 'pop', 'theme', 'title', 'lesson', 'question', 'correct', 'wrong']

# Les identifiants, types et popularités initiales viennent du catalogue précédent.
cours = [
    [
        '882537', 'homepage', '39647', 'Python',
        'Python — Variables et types de données',
        'Une variable associe un nom à une valeur. Avec age = 20, Python mémorise un entier. Avec age = "20", il mémorise du texte. Pour faire un calcul sur ce texte, on peut écrire int(age).',
        'Quel est le type de la valeur "15" en Python ?',
        'Une chaîne de caractères',
        'Un entier',
    ],
    [
        '882545', 'forumng', '19235', 'Python',
        'Python — Conditions et opérateurs logiques',
        'Un bloc if s’exécute quand sa condition est vraie. Pour valider une note à partir de 10, on utilise note >= 10. Le signe égal inclut la valeur limite.',
        'Quelle note satisfait la condition note >= 10 ?',
        '10',
        '9',
    ],
    [
        '882573', 'oucontent', '3983', 'Python',
        'Python — Boucles for et listes',
        'La boucle for parcourt les éléments d’une liste dans l’ordre. Avec notes = [12, 15, 10], la boucle for note in notes exécute trois fois son bloc. La dernière valeur de note est 10.',
        'Combien de fois la boucle parcourt-elle le bloc pour [4, 4, 7, 8] ?',
        '4 fois',
        '3 fois',
    ],
    [
        '882629', 'oucontent', '3969', 'Python',
        'Python — Fonctions et valeurs de retour',
        'Une fonction regroupe un calcul réutilisable. Le mot-clé def introduit la fonction. Si la fonction double reçoit x et exécute return 2 * x, son résultat peut servir dans une autre opération.',
        'Combien vaut double(4) + 1 ?',
        '9',
        '10',
    ],
    [
        '882577', 'oucontent', '3773', 'Java',
        'Java — Types primitifs et variables',
        'En Java, int stocke un entier et double permet de représenter des valeurs décimales. Pour mémoriser une moyenne de 14,5, on écrit double moyenne = 14.5 en terminant la déclaration par un point-virgule.',
        'Quel type permet de stocker 12.75 ?',
        'double',
        'int',
    ],
    [
        '882547', 'forumng', '3350', 'Java',
        'Java — Classes et objets',
        'Une classe décrit les attributs et les méthodes de ses objets. À partir de la classe Etudiant, on peut créer deux objets avec new Etudiant(). Chacun peut avoir son propre nom.',
        'Que crée new Etudiant() ?',
        'Une instance de la classe Etudiant',
        'Une nouvelle définition de classe',
    ],
    [
        '882674', 'quiz', '3326', 'Java',
        'Java — Constructeurs et initialisation',
        'Un constructeur initialise un objet lors de sa création. Il porte le nom de la classe et ne déclare aucun type de retour. Un constructeur Livre(String titre) peut recevoir le titre du livre.',
        'Quel constructeur convient à la classe Cours ?',
        'Cours(String nom)',
        'void Cours(String nom)',
    ],
    [
        '882592', 'oucontent', '3201', 'Java',
        'Java — Héritage et redéfinition de méthodes',
        'Avec class Video extends Ressource, Video hérite de Ressource. Elle peut redéfinir une méthode publique non finale comme afficher() pour préciser la durée de la vidéo.',
        'Quelle classe est la classe mère de Video ?',
        'Ressource',
        'Video',
    ],
    [
        '882596', 'oucontent', '3100', 'SQL',
        'SQL — Sélection de données avec SELECT',
        'SELECT indique les colonnes à afficher et FROM précise la table. La requête SELECT nom FROM etudiants renvoie uniquement la colonne nom pour toutes les lignes.',
        'Comment afficher uniquement la colonne titre de la table cours ?',
        'SELECT titre FROM cours',
        'SELECT cours FROM titre',
    ],
    [
        '882581', 'oucontent', '2960', 'SQL',
        'SQL — Filtrage des résultats avec WHERE',
        'WHERE sélectionne les lignes selon une condition. SELECT nom FROM etudiants WHERE note >= 10 garde les étudiants qui ont obtenu au moins 10.',
        'Pour les notes 8, 10 et 14, combien de lignes satisfont note >= 10 ?',
        '2',
        '1',
    ],
    [
        '882654', '', '0', 'SQL',
        'SQL — Jointures entre deux tables',
        'INNER JOIN relie les lignes qui satisfont la condition ON. Si cours.id identifie un cours et inscriptions.cours_id le référence, ces deux colonnes permettent de retrouver le titre de chaque cours suivi.',
        'Quelle condition relie une inscription à son cours ?',
        'cours.id = inscriptions.cours_id',
        'cours.id = inscriptions.etudiant_id',
    ],
    [
        '882626', '', '0', 'SQL',
        'SQL — Agrégations avec GROUP BY',
        'GROUP BY regroupe les lignes qui partagent une même valeur. SELECT cours_id, COUNT(*) FROM inscriptions GROUP BY cours_id calcule le nombre d’inscriptions pour chaque cours.',
        'Quel calcul donne la moyenne des notes par cours avec GROUP BY cours_id ?',
        'AVG(note)',
        'COUNT(note)',
    ],
    [
        '882617', '', '0', 'Développement web',
        'Développement web — HTML — Structure d’une page web',
        'HTML organise le contenu. L’élément h1 présente le titre principal, h2 introduit une section et p contient un paragraphe. Cette hiérarchie facilite la lecture.',
        'Quel élément sert à écrire un paragraphe ?',
        'p',
        'h2',
    ],
    [
        '882551', '', '0', 'Développement web',
        'Développement web — CSS — Classes et sélecteurs',
        'Un sélecteur CSS désigne les éléments à mettre en forme. Le point désigne une classe et le signe dièse un identifiant. Plusieurs boutons peuvent partager la classe primaire.',
        'Quel sélecteur cible tous les éléments de classe primaire ?',
        '.primaire',
        '#primaire',
    ],
    [
        '882663', '', '0', 'Développement web',
        'Développement web — JavaScript — Variables et tableaux',
        'Un tableau JavaScript conserve des valeurs dans un ordre précis. Les indices commencent à zéro. Dans la liste ["HTML", "CSS", "JavaScript"], l’indice 1 correspond donc à CSS.',
        'Quel indice permet de retrouver JavaScript dans cette liste ?',
        '2',
        '3',
    ],
    [
        '882587', '', '0', 'Développement web',
        'Développement web — JavaScript — Gestion des événements',
        'La méthode addEventListener associe un événement à une fonction. Avec bouton.addEventListener("click", valider), le navigateur appelle valider quand on clique sur le bouton.',
        'Quel événement permet de réagir au clic sur un bouton ?',
        'click',
        'input',
    ],
    [
        '882549', '', '0', 'Machine learning',
        'Machine learning — Apprentissage supervisé',
        'Dans un apprentissage supervisé, chaque exemple d’entraînement est associé à une cible connue. Pour prédire la réussite à un examen, on utilise des exemples passés où le résultat est déjà renseigné.',
        'Quelle est la cible si on veut prédire la réussite à l’examen ?',
        'Le résultat de l’examen',
        'Le nombre d’heures de révision',
    ],
    [
        '882580', '', '0', 'Machine learning',
        'Machine learning — Régression linéaire',
        'La régression linéaire prédit une valeur numérique. Si le modèle estime une note par la formule 2 × heures + 5, trois heures de travail donnent une prédiction de 11.',
        'Quelle note le modèle prédit-il pour quatre heures ?',
        '13',
        '14',
    ],
    [
        '882670', '', '0', 'Machine learning',
        'Machine learning — Classification avec les k plus proches voisins',
        'Le classifieur k-NN attribue une classe à partir des voisins les plus proches. Avec trois voisins et un vote simple, deux votes pour A et un pour B donnent la classe A.',
        'Avec trois votes pour B et deux pour A, quelle classe gagne ?',
        'B',
        'A',
    ],
    [
        '883042', '', '0', 'Machine learning',
        'Machine learning — Évaluation et surapprentissage',
        'Un modèle peut mémoriser les exemples d’entraînement et mal généraliser. Une précision de 99 % à l’entraînement et de 62 % en validation peut signaler un surapprentissage. Le test final reste séparé du choix du modèle.',
        'Quel ensemble utilise-t-on pour choisir les hyperparamètres ?',
        'L’ensemble de validation',
        'L’ensemble de test final',
    ],
]

if __name__ == "__main__":
    chemin = Path(__file__).with_name("catalogue.csv")
    with chemin.open("w", encoding="utf-8", newline="") as fichier:
        writer = csv.writer(fichier, lineterminator="\n")
        writer.writerow(colonnes)
        writer.writerows(cours)
    print(len(cours), "cours enregistrés dans", chemin)
