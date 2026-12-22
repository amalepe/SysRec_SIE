import time
import csv
import io
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import TfidfVectorizer

torch.set_num_threads(1)
root = Path(__file__).resolve().parent

with (root / "catalogue.csv").open(encoding="utf-8", newline="") as fichier:
    items = list(csv.DictReader(fichier))

ids = [r["id"] for r in items]
themes = sorted({r["theme"] for r in items})
N = len(items)
K = 5
L = 10


# ==================================================
# 1. Similarité TF-IDF
# ==================================================

textes = []

for r in items:
    texte = (r["theme"] + " ") * 4
    texte += r["type"] + " " + r["title"] + " " + r["lesson"]
    textes.append(texte)

vecteurs = TfidfVectorizer().fit_transform(textes)
sim_tfidf = (vecteurs @ vecteurs.T).toarray()


# ==================================================
# 2. Similarité sémantique
# ==================================================

def charger_similarite_semantique():
    fichier = root / "embeddings.npz"

    if fichier.exists():
        try:
            with np.load(fichier, allow_pickle=False) as donnees:
                if donnees["ids"].tolist() == ids:
                    e = donnees["embeddings"]

                    if e.shape == (N, 384) and np.isfinite(e).all():
                        normes = np.linalg.norm(e, axis=1, keepdims=True)

                        if np.all(normes > 0):
                            e = e / normes
                            return np.clip(e @ e.T, 0, 1), "Sémantique"

            print("Embeddings incompatibles avec le catalogue.")

        except (OSError, ValueError, KeyError, TypeError) as erreur:
            print("Erreur embeddings :", erreur)

    else:
        print("Fichier embeddings.npz introuvable.")

    return sim_tfidf, "TF-IDF"


sim, methode_contenu = charger_similarite_semantique()

print("Méthode de contenu :", methode_contenu)


# ==================================================
# 3. Popularité
# ==================================================

prior = np.log1p([int(r["pop"]) for r in items])
prior /= max(prior.max(), 1)


# ==================================================
# 4. Architecture SASRec
# ==================================================

class SASRec(nn.Module):
    """Les noms des couches correspondent au fichier sasrec.pt."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(N + 3, 32)
        self.position = nn.Embedding(L, 32)
        self.transformer = nn.TransformerEncoderLayer(
            d_model=32,
            nhead=2,
            dim_feedforward=64,
            dropout=0.1,
            batch_first=True
        )
        self.sortie = nn.Linear(32, N)

    def forward(self, x):
        entree = self.embedding(x) + self.position(torch.arange(L))

        # Une position ne peut pas consulter les positions futures.
        masque = torch.ones(L, L, dtype=torch.bool).triu(1)

        contexte = self.transformer(entree, src_mask=masque)

        return self.sortie(contexte[:, -1])


def sequence(historique):
    """Décaler les indices de 1 pour réserver 0 au remplissage."""

    recents = [i + 1 for i in historique[-L:]]

    return [0] * (L - len(recents)) + recents


# ==================================================
# 5. Transfer Learning
# ==================================================

def transfert():
    torch.manual_seed(42)

    modele = SASRec()

    poids = torch.load(
        root / "sasrec.pt",
        weights_only=True,
        map_location="cpu"
    )

    for nom, couche in modele.named_children():
        if nom in ("position", "transformer"):
            source = {}

            for cle, valeur in poids.items():
                if cle.startswith(nom + "."):
                    source[cle.removeprefix(nom + ".")] = valeur

            couche.load_state_dict(source)
            couche.requires_grad_(False)

    modele.eval()

    return modele


# ==================================================
# 6. Entraînement sur les interactions réelles
# ==================================================

def entrainer(profils):
    """Construire une paire historique / prochaine fiche."""

    entrees, cibles = [], []

    for profil in profils:
        historique = profil["history"]

        for j in range(1, len(historique)):
            entrees.append(sequence(historique[:j]))
            cibles.append(historique[j])

    if len(cibles) < 10:
        return None, len(cibles)

    modele = transfert()

    parametres = [
        p for p in modele.parameters()
        if p.requires_grad
    ]

    optimiseur = torch.optim.Adam(parametres, lr=0.01)

    x = torch.tensor(entrees)
    y = torch.tensor(cibles)

    for _ in range(20):
        optimiseur.zero_grad()

        perte = nn.functional.cross_entropy(modele(x), y)

        perte.backward()
        optimiseur.step()

    fichier = io.BytesIO()
    torch.save(modele.state_dict(), fichier)

    return fichier.getvalue(), len(cibles)


def charger(donnees):

    if donnees is None:
        return None

    modele = SASRec()

    poids = torch.load(
        io.BytesIO(donnees),
        weights_only=True,
        map_location="cpu"
    )

    modele.load_state_dict(poids)

    return modele.eval()


# ==================================================
# 7. Normalisation
# ==================================================

def normaliser(valeurs):
    return (
        (valeurs - valeurs.min())
        / (np.ptp(valeurs) + 1e-9)
    )


# ==================================================
# 8. Diversification MMR
# ==================================================

def diversifier(candidats, scores, lam):
    """MMR pénalise les fiches proches de celles déjà retenues."""

    if lam == 1:
        # À poids de diversité nul, un tri stable conserve les mêmes égalités.
        return sorted(candidats, key=lambda i: scores[i], reverse=True)[:K]

    selection = []
    restants = candidats.copy()

    while restants and len(selection) < K:

        valeurs = {}

        for i in restants:

            similarite = max(
                (sim[i, j] for j in selection),
                default=0
            )

            valeurs[i] = (
                lam * scores[i]
                - (1 - lam) * similarite
            )

        meilleur = max(valeurs, key=valeurs.get)

        selection.append(meilleur)
        restants.remove(meilleur)

    return selection


# ==================================================
# 9. Moteur de recommandation hybride
# ==================================================

@torch.inference_mode()
def recommander(profil, modele, lam, pop, phases=None):

    historique = profil["history"]

    # Feedback négatif
    refuses = profil.get("refused", [])
    beta = 0.15

    # Exclure les fiches consultées et refusées
    libres = [
        i for i in range(N)
        if i not in historique and i not in refuses
    ]

    preferences = np.array(
        [r["theme"] in profil["topics"] for r in items],
        float
    )

    popularite = normaliser(prior + np.log1p(pop))

    # Calcul de la pénalité du feedback négatif
    penalite = np.zeros(N)

    if refuses:
        penalite = sim[refuses].max(axis=0)

    # Groupe A : préférences et popularité
    groupe_a = sorted(
        libres,
        key=lambda i: (preferences[i], popularite[i]),
        reverse=True
    )

    # Groupe B : recommandation hybride
    contenu = preferences

    mode = "Préférences et popularité + MMR"

    if historique:

        proximite = sim[historique[-L:]].mean(axis=0)

        contenu = 0.7 * proximite + 0.3 * preferences

        mode = methode_contenu + " et préférences + MMR"

    # Score de présélection avec feedback négatif
    scores = (
        0.85 * contenu
        + 0.15 * popularite
        - beta * penalite
    )

    candidats = sorted(
        libres,
        key=lambda i: scores[i],
        reverse=True
    )[:15]

    # Re-ranking avec SASRec
    if historique and modele is not None:

        depart = time.perf_counter()
        x = torch.tensor([sequence(historique)])

        prediction = modele(x)[0].numpy()
        if phases is not None:
            phases["sasrec"] = (time.perf_counter()-depart)*1000

        scores = (
            0.8 * normaliser(prediction)
            + 0.2 * contenu
            - beta * penalite
        )

        mode = "SASRec + " + methode_contenu + " + MMR"

    # Diversification finale
    depart = time.perf_counter()
    groupe_b = diversifier(candidats, scores, lam)
    if phases is not None:
        phases["mmr"] = (time.perf_counter()-depart)*1000

    # Calcul de la nouveauté
    probabilites = (np.array(pop) + 1) / (sum(pop) + N)

    return {
        "A": groupe_a[:K],
        "B": groupe_b,
        "mode": mode,
        "novelty": (-np.log2(probabilites)).tolist(),
    }
