import numpy as np
from scipy.stats import ttest_ind
from collections import Counter
from moteur import N, items, sim, K


def mean(a):
    return round(float(np.mean(a)), 4) if len(a) else None


def fraction(a, b):
    return round(a / b, 4) if b else None


def cohorte(users):
    events = [e for u in users for e in u["events"]]
    clicks = [e for e in events if e["kind"] == "click"]
    done = [e for e in events if e["kind"] == "done"]
    gains, traps, opportunities, hits = [], 0, 0, 0
    for u in users:
        for i in u["history"]:
            ev = [e for e in u["events"] if e["i"] == i]
            quiz = [e["v"] for e in ev if e["kind"] == "quiz"]
            if len(quiz) == 2:
                gains.append(quiz[1] - quiz[0])
            if any(e["kind"] == "rating" and e["v"] <= 2 for e in ev):
                traps += 1
            if any(e["kind"] == "rating" and e["v"] >= 4 for e in ev):
                opportunities += 1
                hits += int(any(e["kind"] == "done" for e in ev))
    return {
        "Inscrits": len(users),
        "Actifs": sum(bool(u["events"]) for u in users),
        "Interactions": len(events),
        "Clics": len(clicks),
        "Complétion / clic": fraction(len(done), len(clicks)),
        "Durée moyenne (s)": mean([e["v"] for e in done]),
        "Gain quiz (2e − 1er)": mean(gains),
        "Quiz appariés": len(gains),
        "Satisfaction / 5": mean([e["v"] for e in events if e["kind"] == "rating"]),
        "Disciplines par lecteur": mean(
            [
                len({items[i]["theme"] for i in u["history"]})
                for u in users
                if u["history"]
            ]
        ),
        "Clics avec note ≤ 2": traps,
        "Parité · au moins une fin": mean(
            [any(e["kind"] == "done" for e in u["events"]) for u in users]
        ),
        "Opportunité · fin si note ≥ 4": fraction(hits, opportunities),
    }


def qualite(liste, pertinents):
    """Rangs à partir de 1. Une fiche pertinente vaut un point."""
    positions = [rang for rang, i in enumerate(liste, 1) if i in pertinents]
    dcg = sum(1 / np.log2(rang + 1) for rang in positions)
    ideal = sum(1 / np.log2(rang + 1) for rang in range(1, min(K, len(pertinents)) + 1))
    return {
        "Precision@5": len(positions) / K,
        "Recall@5": fraction(len(positions), len(pertinents)),
        "nDCG@5": dcg / ideal if ideal else 0,
        "HR@5": int(bool(positions)),
        "MRR@5": 1 / positions[0] if positions else 0,
    }


def evaluer(profils, groupe):
    lignes, distances, nouveautes, taux = [], [], [], []
    exposes = set()
    for profil in profils:
        if profil["arm"] != groupe or not profil["logs"]:
            continue
        # Fiches terminées ou appréciées, avec leur date d'ouverture.
        positifs = set()
        fins = 0
        for e in profil["events"]:
            if e["kind"] == "done":
                fins += 1
                positifs.add(e["i"])
            if e["kind"] == "rating" and e["v"] >= 4:
                positifs.add(e["i"])
        taux.append(fins / max(1, len(profil["history"])))
        clics = [e for e in profil["events"] if e["kind"] == "click"]
        for log in profil["logs"]:
            liste = log[groupe]
            exposes.update(liste)
            for i in liste:
                nouveautes.append(log["novelty"][i])
                for j in liste:
                    if i < j:
                        distances.append(1 - sim[i, j])
            if len(liste) == K:
                futurs = {e["i"] for e in clics if e["t"] >= log["t"]}
                lignes.append(qualite(liste, futurs & positifs))

    bilan = {"Listes complètes": len(lignes)}
    for nom in qualite([], set()):
        valeurs = [l[nom] for l in lignes if l[nom] is not None]
        bilan[nom] = mean(valeurs)
    bilan["ILD"] = mean(distances)
    bilan["Couverture"] = fraction(len(exposes), N)
    bilan["Nouveauté (bits)"] = mean(nouveautes)
    bilan["Participants exposés"] = len(taux)
    bilan["Complétion moyenne"] = mean(taux)
    return bilan, taux


def comparer(a, b):
    t = p = d = None
    if min(len(a), len(b)) >= 2:
        somme = (len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)
        ecart = np.sqrt(somme / (len(a) + len(b) - 2))
        if ecart > 0:
            test = ttest_ind(b, a, equal_var=True)
            t, p = float(test.statistic), float(test.pvalue)
            d = float((np.mean(b) - np.mean(a)) / ecart)
    return {"t": t, "p bilatérale": p, "d de Cohen": d}


def derive(valeurs):
    """Comparer les deux dernières fenêtres de vingt observations."""
    if len(valeurs) < 40:
        return "Données insuffisantes"
    a = Counter(valeurs[-40:-20])
    b = Counter(valeurs[-20:])
    distance = sum(abs(a[k] - b[k]) for k in a.keys() | b.keys()) / 40
    statut = "Alerte" if distance > 0.3 else "Stable"
    return f"{statut} ({distance:.2f})"


def fenetres_latence(logs, cfg):
    """Les trois fenêtres sont indépendantes et limitées à 100 observations."""
    from math import isfinite

    def nombre(x):
        try:
            v = float(x)
        except (TypeError, ValueError, OverflowError):
            return None
        return v if isfinite(v) and v >= 0 else None

    debut = nombre(cfg.get("etl"))
    revision = cfg.get("rev")
    toutes, recentes, actives = [], [], []
    for trace in logs:
        t, ms = nombre(trace.get("t")), nombre(trace.get("ms"))
        if t is None or ms is None:
            continue
        toutes.append((t, ms))
        if not trace.get("phases"):
            continue
        recentes.append((t, ms))
        if (debut and t >= debut and revision is not None
                and str(trace.get("rev")) == str(revision)):
            actives.append((t, ms))

    def dernieres(lignes):
        lignes.sort(key=lambda ligne: ligne[0])
        return [ms for _, ms in lignes[-100:]]

    return dernieres(toutes), dernieres(recentes), dernieres(actives)


def resume_latence(ms):
    from statistics import mean as moyenne
    p95 = None
    if ms:
        valeurs = sorted(ms)
        i, reste = divmod(95 * (len(valeurs) - 1), 100)
        p95 = valeurs[i]
        if reste:
            p95 += (valeurs[i + 1] - valeurs[i]) * reste / 100
    return {
        "N": len(ms),
        "Moyenne ms": round(moyenne(ms), 2) if ms else None,
        "P95 ms": round(p95, 2) if ms else None,
        "P95 sous 100 ms": None if p95 is None else ("Oui" if p95 < 100 else "Non"),
    }


def indicateurs(users, cfg):
    from datetime import datetime, timezone

    result = {"Terrain": cohorte(users)}
    for nom in ["TN", "TA"]:
        result[nom] = cohorte([u for u in users if u["cohort"] == nom])
    result["A · Popularité thématique"], a = evaluer(users, "A")
    result["B · Hybride"], b = evaluer(users, "B")
    result["Student · B − A"] = comparer(a, b)

    exposition = Counter()
    logs, events = [], []
    for u in users:
        events.extend(u["events"])
        logs.extend(u["logs"])
        for ligne in u["logs"]:
            for i in ligne[u["arm"]]:
                exposition[items[i]["theme"]] += 1
    result["Expositions · français"] = dict(exposition)
    # Fenêtres séparées, sans modification des journaux.
    toutes, recentes, actives = fenetres_latence(logs, cfg)
    courant = resume_latence(actives)
    historique = resume_latence(recentes)
    classique = resume_latence(toutes)
    date = "Non lancé"
    if cfg["etl"]:
        date = datetime.fromtimestamp(cfg["etl"], timezone.utc).strftime("%d/%m %H:%M")
    result["Service"] = {
        "Listes": len(logs),
        "Depuis le dernier ETL · mesures (max. 100)": courant["N"],
        "Moyenne après ETL (ms)": courant["Moyenne ms"],
        "P95 après ETL (ms)": courant["P95 ms"],
        "P95 après ETL < 100 ms": courant["P95 sous 100 ms"],
        "Suivi ETL": (
            "ETL à relancer" if not cfg.get("etl") else
            "Modèle indisponible" if cfg.get("samples", 0) < 10 else
            "En attente de mesures" if not actives else
            "Échantillon partiel" if len(actives) < 100 else
            "100 dernières mesures"
        ),
        "Toutes révisions · mesures avec étapes": historique["N"],
        "Moyenne ms": historique["Moyenne ms"],
        "P95 ms": historique["P95 ms"],
        "P95 sous 100 ms": historique["P95 sous 100 ms"],
        "Diagnostic · mesures datées": classique["N"],
        "P95 diagnostic.py (ms)": classique["P95 ms"],
        "Cache": mean([l["hit"] for l in logs]),
        "λ": cfg["lam"],
        "Transitions ETL": cfg["samples"],
        "Dernier ETL (UTC)": date,
        "SASRec disponible": "Oui" if cfg["samples"] >= 10 else "Non",
    }
    events.sort(key=lambda e: e["t"])
    result["Dérive · indices"] = {
        "Données": derive([e["kind"] for e in events]),
        "Caractéristiques": derive(
            [items[e["i"]]["theme"] for e in events if e["kind"] == "click"]
        ),
        "Concept · proxy": derive(
            [e["v"] >= 4 for e in events if e["kind"] == "rating"]
        ),
    }
    return result
