"""Evaluation offline exploratoire."""
import csv
import copy
import os
from collections import Counter
import numpy as np
import torch
from moteur import SASRec, transfert, sequence, recommander, N, sim
from indicateurs import qualite
import database as db

def fit(profils, transfer, seed):
    torch.manual_seed(seed)
    model = transfert() if transfer else SASRec()
    # Même initialisation des couches nouvelles et même gel pour isoler le transfert.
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
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=.01)
    x, y = torch.tensor(x), torch.tensor(y)
    for _ in range(20):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
    return model.eval()

def main():
    db.pool.open(wait=True)
    try:
        with db.pool.connection() as c:
            users = db.profils(c)
    finally:
        db.pool.close()
    # Coupure globale: aucun clic futur ne contribue aux poids ni à la popularité.
    clicks = sorted(e["t"] for u in users for e in u["events"] if e["kind"] == "click")
    if len(clicks) < 15:
        raise ValueError("Pas assez de clics.")
    cutoff = clicks[int(.8 * len(clicks))]
    train, tests = [], []
    pop = np.zeros(N, dtype=int)
    for u in users:
        events = sorted((e for e in u["events"] if e["kind"] == "click"), key=lambda e:e["t"])
        h = [e["i"] for e in events if e["t"] < cutoff]
        train.append(dict(history=h))
        for i in h:
            pop[i] += 1
        for e in events:
            if e["t"] >= cutoff and h and e["i"] not in h:
                tests.append((dict(topics=u["topics"], history=h.copy()), e["i"], u["uid"]))
            if e["t"] >= cutoff:
                h.append(e["i"])
    if not tests:
        raise ValueError("Aucune cible de test admissible.")
    print("Clics:", len(clicks), "| Tests:", len(tests), "| Etudiants test:", len({u for _,_,u in tests}))
    rows = []
    for seed in (42, 43, 44):
        scratch = fit(train, False, seed)
        transfer = fit(train, True, seed)
        configs = [("Contenu", None, 1.0), ("SASRec sans transfert", scratch, 1.0),
                   ("SASRec transfert OULAD", transfer, 1.0),
                   ("SASRec transfert + MMR", transfer, .5)]
        for name, model, lam in configs:
            metrics = []
            for profile, target, uid in tests:
                liste = recommander(profile, model, lam, pop)["B"]
                q = qualite(liste, {target})
                pairs = [1-sim[i,j] for a,i in enumerate(liste) for j in liste[a+1:]]
                q["ILD"] = float(np.mean(pairs)) if pairs else 0.
                metrics.append(q)
            row = dict(modele=name, seed=seed, tests=len(tests))
            row.update({k:round(float(np.mean([m[k] for m in metrics])), 6) for k in metrics[0]})
            rows.append(row)
    with open("evaluation_resultats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for name, _, _ in configs:
        subset = [r for r in rows if r["modele"] == name]
        print(name, {k:round(float(np.mean([r[k] for r in subset])),4)
                     for k in ("Precision@5","Recall@5","nDCG@5","MRR@5","ILD")})
    print("Résultats exploratoires : clics observés sous les politiques A/B, pas de preuve causale.")

if __name__ == "__main__":
    main()
