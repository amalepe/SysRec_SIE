"""Evaluation offline exploratoire."""
import csv
import numpy as np
import torch
import moteur
import database as db
from moteur import SASRec, transfert, sequence, recommander, N
from indicateurs import qualite

def fit(profils, transfer, seed):

    torch.manual_seed(seed)

    model = transfert() if transfer else SASRec()

    # Même initialisation pour isoler le transfert
    torch.manual_seed(seed)

    model.embedding.reset_parameters()
    model.sortie.reset_parameters()

    for layer in (model.position, model.transformer):
        layer.requires_grad_(False)

    model.eval()

    x, y = [], []

    for u in profils:
        h = u["history"]

        for j in range(1, len(h)):
            x.append(sequence(h[:j]))
            y.append(h[j])

    if len(y) < 10:
        raise ValueError("Moins de 10 transitions d'entraînement.")

    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.01
    )

    x, y = torch.tensor(x), torch.tensor(y)

    for _ in range(20):

        opt.zero_grad()

        loss = torch.nn.functional.cross_entropy(model(x), y)

        loss.backward()
        opt.step()

    return model.eval()


def main():

    # Vérifier la disponibilité des embeddings
    if moteur.methode_contenu != "Sémantique":
        raise ValueError("Embeddings sémantiques non disponibles.")

    sim_semantique = moteur.sim.copy()
    sim_tfidf = moteur.sim_tfidf.copy()

    # Charger les interactions réelles
    db.pool.open(wait=True)

    try:
        with db.pool.connection() as c:
            users = db.profils(c)
    finally:
        db.pool.close()

    # Split temporel global 80% / 20%
    clicks = sorted(
        e["t"]
        for u in users
        for e in u["events"]
        if e["kind"] == "click"
    )

    if len(clicks) < 15:
        raise ValueError("Pas assez de clics.")

    cutoff = clicks[int(0.8 * len(clicks))]

    train, tests = [], []
    pop = np.zeros(N, dtype=int)

    for u in users:

        events = sorted(
            (e for e in u["events"] if e["kind"] == "click"),
            key=lambda e: e["t"]
        )

        h = [
            e["i"] for e in events
            if e["t"] < cutoff
        ]

        train.append(dict(history=h.copy()))

        for i in h:
            pop[i] += 1

        for e in events:

            if e["t"] >= cutoff:

                if h and e["i"] not in h:

                    tests.append((
                        dict(
                            topics=u["topics"],
                            history=h.copy()
                        ),
                        e["i"],
                        u["uid"]
                    ))

                h.append(e["i"])

    if not tests:
        raise ValueError("Aucune cible de test admissible.")

    print("Clics :", len(clicks))
    print("Tests :", len(tests))
    print("Etudiants test :", len({u for _, _, u in tests}))

    rows = []

    try:

        for seed in (42, 43, 44):

            scratch = fit(train, False, seed)
            transfer = fit(train, True, seed)

            configs = [
                ("Contenu TF-IDF",
                 None, 1.0, sim_tfidf, "TF-IDF"),

                ("Contenu semantique",
                 None, 1.0, sim_semantique, "Sémantique"),

                ("SASRec sans transfert",
                 scratch, 1.0, sim_semantique, "Sémantique"),

                ("SASRec transfert + TF-IDF",
                 transfer, 1.0, sim_tfidf, "TF-IDF"),

                ("SASRec transfert + semantique",
                 transfer, 1.0, sim_semantique, "Sémantique"),

                ("SASRec + TF-IDF + MMR",
                 transfer, 0.5, sim_tfidf, "TF-IDF"),

                ("SASRec + semantique + MMR",
                 transfer, 0.5, sim_semantique, "Sémantique")
            ]

            for name, model, lam, matrice, methode in configs:

                # Choisir la similarité à évaluer
                moteur.sim = matrice
                moteur.methode_contenu = methode

                metrics = []

                for profile, target, uid in tests:

                    liste = recommander(
                        profile, model, lam, pop
                    )["B"]

                    q = qualite(liste, {target})

                    # Même référence pour comparer la diversité
                    pairs = [
                        1 - sim_semantique[i, j]
                        for a, i in enumerate(liste)
                        for j in liste[a + 1:]
                    ]

                    q["ILD"] = (
                        float(np.mean(pairs)) if pairs else 0.
                    )

                    metrics.append(q)

                row = dict(
                    modele=name,
                    seed=seed,
                    tests=len(tests)
                )

                row.update({
                    k: round(
                        float(np.mean([m[k] for m in metrics])),
                        6
                    )
                    for k in metrics[0]
                })

                rows.append(row)

    finally:

        # Restaurer la configuration initiale
        moteur.sim = sim_semantique
        moteur.methode_contenu = "Sémantique"

    # Nouveau fichier pour conserver les anciens résultats
    with open(
        "evaluation_comparative.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Afficher les résultats moyens
    for name in dict.fromkeys(r["modele"] for r in rows):

        subset = [
            r for r in rows
            if r["modele"] == name
        ]

        print(name, {
            k: round(
                float(np.mean([r[k] for r in subset])),
                4
            )
            for k in (
                "Precision@5",
                "Recall@5",
                "nDCG@5",
                "MRR@5",
                "ILD"
            )
        })

    print("Résultats exploratoires, sans preuve causale.")


if __name__ == "__main__":
    main()
